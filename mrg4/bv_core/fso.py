import contextlib
import inspect
import os
import torch
from bv_core import gbench, levlog

FSO_ON = True
MIN_GAIN, REPEATS, HEADS, SLOTS = 1.02, 3, 12, 64
CASES = ((192, 5), (448, 5), (1024, 4), (1792, 2))
CHECKS = ((130, 4, False), (500, 3, False), (1400, 2, False), (64, 8, True), (120, 5, True), (700, 3, True))


class _S:
    ok = None
    eq = False
    why = ""
    served = 0
    cls = None
    cache = None
    traced = 0


def _classes():
    if _S.cls is None:
        from sglang.kernels.ops.attention.flash_attn.cute import flash_fwd_sm90 as sm90
        from sglang.kernels.ops.attention.flash_attn.cute import tile_scheduler as ts
        from cutlass import cute
        class SingleTileVarlenSplitFirst(ts.SingleTileVarlenScheduler):
            @staticmethod
            @cute.jit
            def create(params, clc=None, *, loc=None, ip=None):
                split_idx, tile_idx, _ = cute.arch.block_idx()
                return SingleTileVarlenSplitFirst(params, tile_idx, split_idx, loc=loc, ip=ip)

            @staticmethod
            def get_grid_shape(params, *, loc=None, ip=None):
                _S.traced += 1
                tiles, splits, one = ts.SingleTileVarlenScheduler.get_grid_shape(params)
                return splits, tiles, one
        class Fa4SplitFirst(sm90.FlashAttentionForwardSm90):
            pass
        _S.cls = (Fa4SplitFirst, SingleTileVarlenSplitFirst)
    return _S.cls


def _compile_cache():
    if _S.cache is None:
        from sglang.kernels.jit.cute_aot_cache import get_jit_cache
        from sglang.kernels.ops.attention.flash_attn.cute import flash_fwd_sm90 as sm90
        _S.cache = get_jit_cache("bv_fso", source_paths=(os.path.dirname(inspect.getsourcefile(sm90)), __file__))
    return _S.cache


@contextlib.contextmanager
def _swapped():
    from sglang.kernels.ops.attention.flash_attn.cute import flash_fwd_sm90 as sm90
    from sglang.kernels.ops.attention.flash_attn.cute import interface
    cls, sched = _classes()
    fwd, cache, stock = interface.FlashAttentionForwardSm90, interface._flash_attn_fwd.compile_cache, sm90.SingleTileVarlenScheduler
    interface.FlashAttentionForwardSm90, interface._flash_attn_fwd.compile_cache, sm90.SingleTileVarlenScheduler = cls, _compile_cache(), sched
    try:
        yield
    finally:
        interface.FlashAttentionForwardSm90, interface._flash_attn_fwd.compile_cache, sm90.SingleTileVarlenScheduler = fwd, cache, stock


def fits(kw):
    q = kw.get("q")
    return (isinstance(q, torch.Tensor) and q.dim() == 3 and tuple(q.shape[1:]) == (HEADS, 128) and q.dtype == torch.bfloat16 and (kw.get("num_splits") or 1) > 1 and kw.get("page_table") is not None and kw.get("cu_seqlens_q") is not None
            and tuple(kw.get("window_size") or (-1, -1)) == (-1, -1) and not kw.get("pack_gqa") and all(kw.get(n) is None for n in ("k", "v", "qv", "score_mod", "mask_mod", "sinks", "q_descale", "k_descale", "seqused_q")))


@contextlib.contextmanager
def routed(kw):
    arm = levlog.arm("FSO")
    on = FSO_ON and arm is not False and (_S.ok is True or (arm is True and _S.eq)) and fits(kw)
    levlog.count("FSO", on)
    if not on:
        yield
        return
    _S.served += 1
    with _swapped():
        yield


def _case(rows, device, seed, biased):
    g = torch.Generator(device=device).manual_seed(1330 + rows + seed)
    n = 1 if rows < 128 else 3
    cuts = sorted(torch.randint(1, rows, (n - 1,), generator=torch.Generator().manual_seed(seed + rows)).tolist()) if n > 1 else []
    ends = [0, *cuts, rows]
    ql = [b - a for a, b in zip(ends, ends[1:])] + [0] * (SLOTS - n)
    pre = ([20000, 0, 3000] if seed else [700, 12800, 5])[:n] + [0] * (SLOTS - n)
    sl = [a + b for a, b in zip(ql, pre)]
    pages = [max(1, -(-s // 128)) for s in sl]
    pt, used = torch.zeros((SLOTS, max(pages) + 8), dtype=torch.int32), 1
    for i in range(n):
        pt[i, :pages[i]] = torch.arange(used, used + pages[i], dtype=torch.int32)
        used += pages[i]
    rand = lambda *s: torch.randn(s, generator=g, device=device)
    i32 = lambda v: torch.tensor(v, dtype=torch.int32, device=device)
    kw = dict(q=(rand(rows, HEADS, 128) * 0.5).to(torch.bfloat16), k_cache=(rand(used + 1, 128, 4, 128) * 0.5).to(torch.bfloat16), v_cache=rand(used + 1, 128, 4, 128).to(torch.bfloat16), page_table=pt.to(device), cache_seqlens=i32(sl if biased else pre), cu_seqlens_q=i32([0, *torch.tensor(ql).cumsum(0).tolist()]),
              max_seqlen_q=rows, softmax_scale=128 ** -0.5, causal=biased, return_softmax_lse=True, pack_gqa=False, window_size=(-1, -1))
    if biased:
        kw.update(rel_bias=(rand(-(-rows // 128) * 128, HEADS, 1280) * 0.3).to(torch.bfloat16), rel_bias_presheared=True)
    return kw


def prepare(device, capturing):
    if _S.ok is not None or capturing():
        return
    ok, why, cases = False, "off", []
    try:
        if not FSO_ON:
            raise ValueError("off")
        from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_with_kvcache as fa
        new = lambda kw: torch.empty((kw["q"].shape[0], HEADS, 128), dtype=torch.float32, device=device).normal_()
        def impl(kw):
            with _swapped():
                return fa(**kw, out=new(kw))[:2]
        def bits(t):
            return t.contiguous().view(torch.int32)
        n = 0
        for rows, splits, biased in CHECKS:
            for seed in (0, 1):
                kw = dict(_case(rows, device, seed, biased), num_splits=splits)
                want = [x.clone() for x in fa(**kw, out=new(kw))[:2]]
                t = _S.traced
                for _ in range(REPEATS):
                    got = impl(kw)
                    dead = ~torch.isfinite(want[1].t() if want[1].shape[0] == HEADS else want[1])
                    lse = got[1].t() if got[1].shape[0] == HEADS else got[1]
                    if not (torch.equal(bits(got[1]), bits(want[1])) and torch.equal(bits(got[0])[~dead], bits(want[0])[~dead]) and torch.equal(~torch.isfinite(lse), dead)):
                        raise ValueError(f"{rows} rows, {splits} splits, {'biased' if biased else 'far'}, batch {seed}: differs from FA4's order")
                n += 1
                del kw, want, got, t
        if not _S.traced and not _S.cache:
            raise ValueError("the trace did not take the scheduler")
        _S.eq = True
        wins = 0
        for rows, splits in CASES:
            kw = dict(_case(rows, device, 0, False), num_splits=splits)
            a, b = gbench.graph_us(lambda: fa(**kw, out=new(kw)), device), gbench.graph_us(lambda: impl(kw), device)
            wins += a >= MIN_GAIN * b
            cases.append([[rows, splits], round(a, 1), round(b, 1), a >= MIN_GAIN * b])
            del kw
            gbench._empty()
        ok = wins >= len(CASES) - 1
        why = f"{n} batches equal to FA4's order (outputs and LSEs); (rows, splits): FA4 / own us " + ", ".join(f"{tuple(c[0])}: {c[1]} / {c[2]}" for c in cases)
        levlog.line("FSO", "timing", cases=cases, failed="")
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:240]}"
    _S.ok, _S.why = ok, why
    levlog.line("FSO", "verdict", ok=bool(ok), bits=_S.eq, why=why)
    print(f"[bv_fso] FSO {'ON' if ok else 'OFF (FA4 order)'}: {why}", flush=True)
