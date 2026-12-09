from __future__ import annotations
import contextlib
import types
import torch
from bv_core import gbench, levlog

RIK_ON = GSF_ON = NB_ON = True
EXTENT, DREL, HEADS = 1024, 16, 12
MIN_ROWS = 128
NEAR_ROWS = 512
NEAR_SIZES = (448, 704, 1024, 1792, 3840, 8192, 16384, 31744)
WINDOW = EXTENT - 1
MAX_ROWS = 32768
SIZES = (192, 448, 1024, 1792, 3840, 8192, 16384, 31744)
MIN_GAIN, REPEATS, STAGED_GAIN = 1.04, 3, 1.0


class _S:
    ok = None
    eq = False
    why = ""
    wins = ()
    served = 0
    stock_calls = 0
    nb = None
    nb_eq = False
    nb_wins = ()
    nb_why = ""
    nb_served = 0
    near = False
    gsf = None
    gsf_eq = False
    gsf_why = ""
    gsf_served = 0
    st = None
    st_wins = ()
    st_why = ""
    kernel = None
    said = set()
    table = None
    pending = None
    held = None
    gating = False


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_rik] {msg}", flush=True)


def table(proj):
    words = proj.t().contiguous().view(torch.int32)
    out = torch.zeros((1792, 8), dtype=torch.int32, device=proj.device)
    out[256: 256 + EXTENT] = words[:, [0, 4, 1, 5, 2, 6, 3, 7]]
    return out.view(torch.int64)


def _kernel():
    if _S.kernel is None:
        from bv_core import rik_kernel
        from sglang.kernels.ops.attention.flash_attn.cute import interface
        if not rik_kernel.source_ok():
            raise ValueError("FA4's source is not the text the kernel was written against")
        _S.kernel = (rik_kernel, interface)
    return _S.kernel


def dummy(rows, device):
    shape = (-(-rows // 128) * 128, HEADS, EXTENT + 256)
    numel = shape[0] * shape[1] * shape[2]
    try:
        from bv_base import prefill_split
        pool = prefill_split._fa_backend().token_to_kv_pool
        host = getattr(pool, "full_kv_pool", pool).k_buffer[0]
        if host.dtype == torch.bfloat16 and host.is_contiguous() and host.device == device and host.numel() >= numel:
            return host.view(-1)[:numel].view(shape)
    except Exception:
        pass
    return torch.empty(shape, dtype=torch.bfloat16, device=device)


def _staged(rows, gate):
    return gate is not None and _S.st is True and near(rows) in _S.st_wins and gate.data_ptr() % 16 == 0 and gate.stride(0) % 8 == 0


def call(kvcache, kw, r, tab, gate=None, sinks=None, near=False, staged=None):
    k, interface = _kernel()
    q = kw["q"]
    aux = [r.view(torch.int32), tab]
    y = None
    if gate is not None:
        y = torch.empty((q.shape[0], HEADS * 128), dtype=torch.bfloat16, device=q.device)
        aux += [gate.view(torch.int32), sinks.view(torch.int16), y.view(torch.int32)]
    staged = _staged(q.shape[0], gate) if staged is None else staged and gate is not None
    cls = k.Fa4RikNear if near else k.Fa4RikStaged if staged else k.Fa4Rik
    saved = interface.FlashAttentionForwardSm90, interface._flash_attn_fwd.compile_cache
    interface.FlashAttentionForwardSm90, interface._flash_attn_fwd.compile_cache = cls, k.cache(cls)
    try:
        res = kvcache(**kw, rel_bias=dummy(q.shape[0], q.device), rel_bias_presheared=True, aux_tensors=aux)
    finally:
        interface.FlashAttentionForwardSm90, interface._flash_attn_fwd.compile_cache = saved
    return res if gate is None else (y, res[1])


def fits(kw, r, near=False):
    q, cu, seqk = kw.get("q"), kw.get("cu_seqlens_q"), kw.get("cache_seqlens")
    return (isinstance(q, torch.Tensor) and q.dtype == torch.bfloat16 and q.dim() == 3 and tuple(q.shape[1:]) == (HEADS, 128) and MIN_ROWS <= q.shape[0] <= MAX_ROWS and (kw.get("max_seqlen_q") or 0) >= (NEAR_ROWS if near else MIN_ROWS) and r.dtype == torch.bfloat16 and tuple(r.shape) == (q.shape[0], HEADS, DREL)
            and r.is_contiguous() and r.data_ptr() % 16 == 0 and kw.get("num_splits") == 1 and kw.get("causal") is True and tuple(kw.get("window_size") or (-1, -1)) == ((-1, -1) if near else (WINDOW, 0))
            and kw.get("page_table") is not None and kw["page_table"].dtype == torch.int32 and isinstance(cu, torch.Tensor) and cu.dtype == torch.int32 and isinstance(seqk, torch.Tensor) and seqk.dtype == torch.int32
            and isinstance(kw.get("k_cache"), torch.Tensor) and kw["k_cache"].dim() == 4 and kw["k_cache"].shape[1] == 128 and not kw.get("pack_gqa") and not kw.get("softcap")
            and all(kw.get(n) is None for n in ("score_mod", "mask_mod", "aux_tensors", "qv", "k", "v", "sinks", "q_descale", "k_descale", "v_descale", "sfq", "sfk", "sfv", "attention_chunk")))


def near(rows):
    return min(SIZES, key=lambda s: abs(s - rows))


def _serves(rows):
    arm = levlog.arm("RIK")
    on = arm is not False and MIN_ROWS <= rows <= MAX_ROWS and ((_S.ok is True and near(rows) in _S.wins) or (arm is True and _S.eq))
    levlog.count("RIK", on)
    return on


def _serves_near(rows):
    arm = levlog.arm("NB")
    on = arm is not False and NEAR_ROWS <= rows <= MAX_ROWS and ((_S.nb is True and min(NEAR_SIZES, key=lambda s: abs(s - rows)) in _S.nb_wins) or (arm is True and _S.nb_eq))
    levlog.count("NB", on)
    return on


def _whole(out):
    base = getattr(out, "_base", None)
    return base is None or base.numel() == out.numel()


def _gates(kw):
    arm = levlog.arm("GSF")
    on = (_S.gating and arm is not False and (_S.gsf is True or (arm is True and _S.gsf_eq)) and isinstance(kw.get("out"), torch.Tensor) and kw["out"].dtype == torch.float32 and _whole(kw["out"]) and bool(kw.get("return_softmax_lse")))
    levlog.count("GSF", on)
    return on


def gate_fits(gate, sinks, rows):
    return (gate.dtype == sinks.dtype == torch.bfloat16 and tuple(gate.shape) == (rows, HEADS * 128) and tuple(sinks.shape) == (rows, HEADS) and gate.stride(1) == sinks.stride(1) == 1 and gate.stride(0) % 2 == 0 and gate.data_ptr() % 4 == 0)


def _same(a, b):
    return isinstance(a, torch.Tensor) and a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


def _gate_sink(stock, output, gate, lse, sinks, output_dtype, head_groups):
    held, _S.held = _S.held, None
    if held is None:
        return stock(output, gate, lse, sinks, output_dtype=output_dtype, head_groups=head_groups)
    run, out, rows = held
    if not _same(output, out) or output.shape[0] != rows:
        raise RuntimeError("RIK: gate_sink did not get the recorded attention's output")
    if head_groups is not None or output_dtype != torch.bfloat16 or not gate_fits(gate, sinks, rows):
        res = run(None, None)
        return stock(output, gate, res[1].T, sinks, output_dtype=output_dtype, head_groups=head_groups)
    _S.gsf_served += 1
    return run(gate, sinks)[0]


def sheared(r, psh, cu, seqk, window_left, make):
    if _S.table is None or window_left != (None if _S.near else WINDOW) or _S.pending is not None or not (_serves_near if _S.near else _serves)(r.shape[0]):
        return make(r, psh, cu, seqk, window_left=window_left)
    stand_in = torch.empty((), dtype=r.dtype, device=r.device).expand(-(-r.shape[0] // 128) * 128, r.shape[1], EXTENT + 256)
    _S.pending = (stand_in, r, lambda: make(r, psh, cu, seqk, window_left=window_left))
    return stand_in


def _is_stand_in(bias):
    return isinstance(bias, torch.Tensor) and _S.pending is not None and bias.stride() == (0, 0, 0) and bias.untyped_storage().data_ptr() == _S.pending[0].untyped_storage().data_ptr()


@contextlib.contextmanager
def routed(module, forward_batch):
    near = getattr(module, "is_local", None) is False
    ready = (NB_ON and (_S.nb is True or (levlog.AB_ON and _S.nb_eq))) if near else (_S.ok is True or (levlog.AB_ON and _S.eq))
    if (not RIK_ON or not ready or forward_batch is None or getattr(getattr(forward_batch, "forward_mode", None), "name", None) != "EXTEND" or getattr(module, "_bv_rik_table", None) is None):
        yield
        return
    from bv_base import prefill_split
    kernels = prefill_split._fa_backend()._fa_kernels
    if 4 not in kernels or getattr(kernels[4][1], "_bv_rik", False):
        yield
        return
    varlen, kvcache = kernels[4]
    from sglang.srt.models.inkling_common import inkling2_attn
    stock_gate, tab = inkling2_attn.gate_sink, module._bv_rik_table
    def serve(*args, **kw):
        bias = kw.get("rel_bias")
        if not _is_stand_in(bias):
            return kvcache(*args, **kw)
        _, r, make = _S.pending
        _S.pending = None
        rest = {k: v for k, v in kw.items() if k not in ("rel_bias", "rel_bias_presheared", "rel_bias_prep_cache")}
        if args or not kw.get("rel_bias_presheared") or not fits(rest, r, near):
            _S.stock_calls += 1
            say(f"a call outside the contract ({r.shape[0]} rows): the presheared tensor")
            return kvcache(*args, **dict(kw, rel_bias=make()))
        if near:
            _S.nb_served += 1
            from bv_core import fa8m
            return fa8m.near(lambda k: call(kvcache, k, r, tab, near=True), rest, r, tab)
        _S.served += 1
        if not _gates(rest):
            return call(kvcache, rest, r, tab)
        if _S.held is not None:
            raise RuntimeError("RIK: a second attention call before the first one's gate_sink")
        lse = torch.empty((HEADS, r.shape[0]), dtype=torch.float32, device=r.device)
        _S.held = (lambda gate, sinks: call(kvcache, rest, r, tab, gate, sinks), rest["out"], r.shape[0])
        return rest["out"], lse
    def gate_sink(output, gate, lse, sinks, *, output_dtype, head_groups=None):
        return _gate_sink(stock_gate, output, gate, lse, sinks, output_dtype, head_groups)
    serve._bv_rik = True
    kernels[4] = (varlen, serve)
    if not near:
        inkling2_attn.gate_sink = gate_sink
    _S.table, _S.gating, _S.held, _S.near = tab, GSF_ON and not near, None, near
    try:
        yield
        if _S.pending is not None or _S.held is not None:
            raise RuntimeError("RIK: a stand-in never reached FA4's kvcache kernel, or a recorded attention its gate_sink")
    finally:
        kernels[4] = (varlen, kvcache)
        inkling2_attn.gate_sink = stock_gate
        _S.table = _S.pending = _S.held = None
        _S.gating = _S.near = False


def bind(module):
    proj = getattr(getattr(module, "rel_logits_proj", None), "proj", None)
    if RIK_ON and getattr(module, "is_local", None) in ((True, False) if NB_ON else (True,)) and proj is not None and tuple(proj.shape) == (DREL, EXTENT) and proj.dtype == torch.bfloat16 and module.num_tp_heads == HEADS and getattr(module, "_bv_rik_table", None) is None:
        module._bv_rik_table = table(proj.detach())


def _case(rows, device, seed, slots=64, near=False):
    g = torch.Generator(device=device).manual_seed(660 + rows + seed)
    n = 3 if rows >= 192 else 1
    cuts = sorted(torch.randint(1, rows, (n - 1,), generator=torch.Generator().manual_seed(seed + rows)).tolist())
    real = rows - (rows // 16 if seed else 0)
    ends = [min(c, real) for c in (0, *cuts)] + [real]
    ql = [b - a for a, b in zip(ends, ends[1:])] + [0] * (slots - n)
    pre = ([700, 40000, 5] if seed else [20000, 0, 3000])[:n] + [0] * (slots - n)
    if near:
        pre = ([1100, 0, 1151] if seed else [1024, 700, 0])[:n] + [0] * (slots - n)
    sl = [a + b for a, b in zip(ql, pre)]
    pages = [max(1, -(-s // 128)) for s in sl]
    pt = torch.zeros((slots, max(pages) + 8), dtype=torch.int32)
    used = 1
    for i, p in enumerate(pages):
        lo = 0 if near else max(0, p - 12 - ql[i] // 128)
        pt[i, lo:p] = torch.arange(used, used + p - lo, dtype=torch.int32)
        used += p - lo
    rand = lambda *s: torch.randn(s, generator=g, device=device)
    i32 = lambda v: torch.tensor(v, dtype=torch.int32, device=device)
    cu = i32([0, *torch.tensor(ql).cumsum(0).tolist()])
    kw = dict(q=(rand(rows, HEADS, 128) * 0.5).to(torch.bfloat16), k_cache=(rand(used + 1, 128, 4, 128) * 0.5).to(torch.bfloat16), v_cache=rand(used + 1, 128, 4, 128).to(torch.bfloat16), page_table=pt.to(device), cache_seqlens=i32(sl), cu_seqlens_q=cu,
              max_seqlen_q=rows, softmax_scale=128 ** -0.5, causal=True, return_softmax_lse=True, pack_gqa=False, num_splits=1, window_size=(WINDOW, 0), out=torch.empty((rows, HEADS, 128), dtype=torch.float32, device=device))
    if near:
        kw["window_size"] = (-1, -1)
    return kw, (rand(rows, HEADS, DREL) * 0.5).to(torch.bfloat16), real


def prepare(module, make, capturing):
    bind(module)
    if getattr(module, "is_local", None) is False:
        return _prepare_near(module, make, capturing)
    tab, psh = getattr(module, "_bv_rik_table", None), getattr(module, "_bv_psh", None)
    if _S.ok is not None or not RIK_ON or capturing() or tab is None or psh is None or not tab.is_cuda:
        return
    ok, why, cases = False, "", []
    try:
        from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_with_kvcache as fa
        device, n = tab.device, 0
        impl = lambda kw, r: call(fa, kw, r, tab)
        stock = lambda kw, r: fa(**kw, rel_bias=make(r, psh, kw["cu_seqlens_q"], kw["cache_seqlens"], window_left=WINDOW), rel_bias_presheared=True)
        from sglang.kernels.ops.attention.inkling2_attn import gate_sink as stock_gate
        gate_why, gate_ok = "", GSF_ON
        for rows in (128, 192, 1000, 4096):
            for seed in (0, 1):
                kw, r, real = _case(rows, device, seed)
                want = [x.clone() for x in stock(kw, r)[:2]]
                for _ in range(REPEATS):
                    got = impl(dict(kw, out=torch.empty_like(kw["out"]).normal_()), r)
                    lse = (want[1][:, :real], got[1][:, :real]) if want[1].shape[0] == HEADS else (want[1][:real], got[1][:real])
                    if not (torch.equal(want[0][:real], got[0][:real]) and torch.equal(*lse)):
                        raise ValueError(f"{rows} rows, batch {seed}: differs from the presheared path")
                if gate_ok:
                    g = torch.Generator(device=device).manual_seed(rows + seed)
                    packed = (torch.randn((rows, HEADS * 128 + HEADS + 20), generator=g, device=device) * 2).to(torch.bfloat16)
                    gate, sinks = packed[:, :HEADS * 128], packed[:, HEADS * 128: HEADS * 128 + HEADS]
                    ref = stock_gate(want[0].reshape(rows, -1), gate, want[1].T.contiguous(), sinks, output_dtype=torch.bfloat16)[:real]
                    for _ in range(REPEATS):
                        y = call(fa, dict(kw, out=torch.empty_like(kw["out"])), r, tab, gate, sinks)[0][:real]
                        if gate_ok and not torch.equal(y.view(torch.int16), ref.view(torch.int16)):
                            gate_ok, gate_why = False, f"{rows} rows, batch {seed}: the gated rows differ"
                    del packed, gate, sinks, ref, y
                n += 1
                del kw, r, want, got, lse
        _S.eq = True
        wins = []
        for rows in SIZES:
            kw, r, _ = _case(rows, device, 0)
            a, b = gbench.graph_us(lambda: stock(kw, r), device), gbench.graph_us(lambda: impl(kw, r), device)
            wins += [rows] if a >= MIN_GAIN * b else []
            cases.append([[rows], round(a, 1), round(b, 1), rows in wins])
            del kw, r
            gbench._empty()
        _S.wins, ok = tuple(wins), bool(wins)
        _S.gsf = _S.gsf_eq = bool(gate_ok)
        _S.gsf_why = gate_why or "the gated rows equal stock's gate_sink of the same output"
        levlog.line("GSF", "verdict", ok=bool(gate_ok), bits=bool(gate_ok), why=_S.gsf_why)
        why = f"{n} batches equal to the presheared path (out and LSE); rows: shear + FA4 / RIK us " + ", ".join(f"{c[0][0]}: {c[1]} / {c[2]}" for c in cases) + f"; serves near {_S.wins}"
        levlog.line("RIK", "timing", cases=cases, failed="")
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:240]}"
    _S.ok, _S.why = ok, why
    levlog.line("RIK", "verdict", ok=bool(ok), bits=_S.eq, why=why)
    say(f"RIK {'ON' if ok else 'OFF (the presheared bias)'}: {why}")
    if ok and _S.gsf is True:
        _prepare_staged(tab, psh, make)


def _prepare_staged(tab, psh, make):
    ok, why, cases = False, "", []
    try:
        from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_with_kvcache as fa
        from sglang.kernels.ops.attention.inkling2_attn import gate_sink as stock_gate
        device = tab.device
        for rows in (128, 192, 1000, 4096):
            for seed in (0, 1):
                kw, r, real = _case(rows, device, seed)
                want = [x.clone() for x in fa(**kw, rel_bias=make(r, psh, kw["cu_seqlens_q"], kw["cache_seqlens"], window_left=WINDOW), rel_bias_presheared=True)[:2]]
                g = torch.Generator(device=device).manual_seed(rows + seed)
                packed = (torch.randn((rows, HEADS * 128 + HEADS + 20), generator=g, device=device) * 2).to(torch.bfloat16)
                gate, sinks = packed[:, :HEADS * 128], packed[:, HEADS * 128: HEADS * 128 + HEADS]
                ref = stock_gate(want[0].reshape(rows, -1), gate, want[1].T.contiguous(), sinks, output_dtype=torch.bfloat16)[:real]
                for _ in range(REPEATS):
                    y = call(fa, dict(kw, out=torch.empty_like(kw["out"])), r, tab, gate, sinks, staged=True)[0][:real]
                    if not torch.equal(y.view(torch.int16), ref.view(torch.int16)):
                        raise ValueError(f"{rows} rows, batch {seed}: the staged gated rows differ")
                del kw, r, want, packed, gate, sinks, ref, y
        wins = []
        for rows in SIZES:
            kw, r, _ = _case(rows, device, 0)
            g = torch.Generator(device=device).manual_seed(rows)
            packed = (torch.randn((rows, HEADS * 128 + HEADS + 20), generator=g, device=device) * 2).to(torch.bfloat16)
            gate, sinks = packed[:, :HEADS * 128], packed[:, HEADS * 128: HEADS * 128 + HEADS]
            a = gbench.graph_us(lambda: call(fa, kw, r, tab, gate, sinks, staged=False), device)
            b = gbench.graph_us(lambda: call(fa, kw, r, tab, gate, sinks, staged=True), device)
            wins += [rows] if a >= STAGED_GAIN * b else []
            cases.append([[rows], round(a, 1), round(b, 1), rows in wins])
            del kw, r, packed, gate, sinks
            gbench._empty()
        _S.st_wins, ok = tuple(wins), bool(wins)
        why = "gated rows equal to stock's gate_sink of the presheared path; rows: RIK / staged us " + ", ".join(f"{c[0][0]}: {c[1]} / {c[2]}" for c in cases) + f"; serves near {_S.st_wins}"
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:240]}"
    _S.st, _S.st_why = ok, why
    levlog.line("RIK", "staged", ok=bool(ok), cases=cases, why=why)
    say(f"RIK staged epilogue {'ON' if ok else 'OFF'}: {why}")


def _prepare_near(module, make, capturing):
    tab, psh = getattr(module, "_bv_rik_table", None), getattr(module, "_bv_psh", None)
    if _S.nb is not None or not RIK_ON or not NB_ON or capturing() or tab is None or psh is None or not tab.is_cuda:
        return
    ok, why, cases = False, "", []
    try:
        from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_with_kvcache as fa
        device, n = tab.device, 0
        impl = lambda kw, r: call(fa, kw, r, tab, near=True)
        stock = lambda kw, r: fa(**kw, rel_bias=make(r, psh, kw["cu_seqlens_q"], kw["cache_seqlens"], window_left=None), rel_bias_presheared=True)
        for rows in (512, 700, 1024, 2500, 6000):
            for seed in (0, 1):
                kw, r, real = _case(rows, device, seed, near=True)
                want = [x.clone() for x in stock(kw, r)[:2]]
                for _ in range(REPEATS):
                    got = impl(dict(kw, out=torch.empty_like(kw["out"]).normal_()), r)
                    if not (torch.equal(want[0][:real], got[0][:real]) and torch.equal(want[1][:, :real], got[1][:, :real])):
                        raise ValueError(f"{rows} rows, batch {seed}: differs from the presheared near call")
                n += 1
                del kw, r, want, got
        _S.nb_eq = True
        wins = []
        for rows in NEAR_SIZES:
            kw, r, _ = _case(rows, device, 0, near=True)
            a, b = gbench.graph_us(lambda: stock(kw, r), device), gbench.graph_us(lambda: impl(kw, r), device)
            wins += [rows] if a >= MIN_GAIN * b else []
            cases.append([[rows], round(a, 1), round(b, 1), rows in wins])
            del kw, r
            gbench._empty()
        _S.nb_wins, ok = tuple(wins), bool(wins)
        why = f"{n} batches equal to the presheared near call; rows: shear + FA4 / NB us " + ", ".join(f"{c[0][0]}: {c[1]} / {c[2]}" for c in cases) + f"; serves near {_S.nb_wins}"
        levlog.line("NB", "timing", cases=cases, failed="")
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:240]}"
    _S.nb, _S.nb_why = ok, why
    levlog.line("NB", "verdict", ok=bool(ok), bits=_S.nb_eq, why=why)
    say(f"NB {'ON' if ok else 'OFF (the presheared bias)'}: {why}")
