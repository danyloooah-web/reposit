import contextlib
import os
import threading
import types
import torch
from bv_core import gbench, levlog

PRE_ON = True
MIN_ROWS, MAX_ROWS = 8, 32768
SIZES = (64, 192, 320, 448, 768, 1024, 1792, 3840, 8192, 16384, 31744)
KINDS = ("m1", "m8", "m16", "m16u4")
_PREM = {"m8": (8, 2), "m16": (16, 2), "m16u4": (16, 4)}
MIN_GAIN, REPEATS = 1.05, 4
HEADS, KV_HEADS, DIM, DREL, WIDTH = 12, 4, 128, 16, 4
_CUH, _CUH_M = (os.path.join(os.path.dirname(os.path.abspath(__file__)), n) for n in ("pre.cuh", "prem.cuh"))
_TYPES = {torch.float32: "float", torch.bfloat16: "__nv_bfloat16"}


class _S:
    mods = {}
    thread = None
    ok = None
    eq = False
    why = ""
    pick = {}
    served = 0
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_pre] {msg}", flush=True)


def _load(kind, wt, st):
    from sglang.kernels.jit.utils import load_jit
    try:
        if kind == "m1":
            args, name, cuh = f"{HEADS}, {KV_HEADS}, {WIDTH}, {_TYPES[wt]}, {_TYPES[st]}", "bv_pre", _CUH
        else:
            rows, unroll = _PREM[kind]
            args, name, cuh = f"{HEADS}, {rows}, {unroll}", "bv_prem", _CUH_M
        _S.mods[(kind, wt, st)] = load_jit(name, args.replace(", ", "x"), cuda_files=[cuh], cuda_wrappers=[("run", f"{name}::run<{args}>")])
    except Exception as exc:
        _S.mods[(kind, wt, st)] = exc


def prebuild():
    if _S.thread is not None or not PRE_ON or not torch.cuda.is_available():
        return
    def _all():
        ts = [threading.Thread(target=_load, args=(k, torch.bfloat16, torch.bfloat16), daemon=True, name="bv_pre_build") for k in KINDS]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
    _S.thread = threading.Thread(target=_all, daemon=True, name="bv_pre_build")
    _S.thread.start()


def _module(kind, wt, st):
    if _S.thread is not None:
        _S.thread.join()
    if (kind, wt, st) not in _S.mods:
        _load(kind, wt, st)
    if isinstance(_S.mods[(kind, wt, st)], Exception):
        raise _S.mods[(kind, wt, st)]
    return _S.mods[(kind, wt, st)]


def fits(q, k, v, r, kw, vw, kc, vc, md, qs, rs):
    t = q.shape[0]
    return (MIN_ROWS <= t <= MAX_ROWS and tuple(q.shape) == (t, HEADS * DIM) and tuple(k.shape) == tuple(v.shape) == (t, KV_HEADS * DIM) and tuple(r.shape) == (t, HEADS * DREL)
            and all(x.dtype == torch.bfloat16 and x.stride(1) == 1 for x in (q, k, v, r)) and q.stride(0) == k.stride(0) == v.stride(0) == r.stride(0) and q.stride(0) % 8 == 0
            and all(x.data_ptr() % 16 == 0 for x in (q, k, v, r, kc, vc))
            and tuple(kw.shape) == tuple(vw.shape) == (KV_HEADS * DIM, WIDTH) and kw.dtype == vw.dtype and kw.dtype in _TYPES and kw.stride() == vw.stride()
            and kc.dtype == vc.dtype == torch.bfloat16 and kc.dim() == 3 and tuple(kc.shape[1:]) == tuple(vc.shape[1:]) == (WIDTH - 1, KV_HEADS * DIM) and kc.stride() == vc.stride() and kc.stride(2) == 1
            and kc.stride(0) % 8 == kc.stride(1) % 8 == 0
            and md["safe_idx"].dtype == torch.int64 and md["cache_mask"].dtype == torch.bool and md["cu"].dtype == torch.int64 and md["si"].dtype == torch.int32
            and all(md[n].is_contiguous() for n in ("safe_idx", "cache_mask", "cu", "si")) and md["si"].numel() >= t
            and qs is not None and rs is not None and qs.dtype == rs.dtype and qs.dtype in _TYPES and tuple(qs.shape) == (HEADS, DIM) and tuple(rs.shape) == (HEADS, DREL)
            and qs.is_contiguous() and rs.is_contiguous() and qs.data_ptr() % 16 == 0 and rs.data_ptr() % 16 == 0)


def launch(mod, q, k, v, r, kw, vw, kc, vc, md, qs, rs, qk_threshold, rel_threshold, clip_eps, norm_eps, outs=None):
    kind, mod = mod
    t, new = q.shape[0], lambda *s: torch.empty(s, dtype=torch.bfloat16, device=q.device)
    oq, okk, ov, orr = outs or (new(t, HEADS, DIM), new(t, KV_HEADS, DIM), new(t, KV_HEADS, DIM), new(t, HEADS, DREL))
    if kind != "m1":
        mod.run(q, k.data_ptr(), v.data_ptr(), r.data_ptr(), q.stride(0), kw.data_ptr(), vw.data_ptr(), kw.stride(0), kw.stride(1), kc.data_ptr(), vc.data_ptr(), kc.stride(0), kc.stride(1), md["safe_idx"].data_ptr(),
                md["cache_mask"].data_ptr(), md["cu"].data_ptr(), md["si"].data_ptr(), qs.data_ptr(), rs.data_ptr(), oq.data_ptr(), okk.data_ptr(), ov.data_ptr(), orr.data_ptr(), t, float(qk_threshold), float(rel_threshold), float(clip_eps), float(norm_eps))
        return oq, okk, ov, orr
    mod.run(q, k.data_ptr(), v.data_ptr(), r.data_ptr(), q.stride(0), kw.data_ptr(), vw.data_ptr(), kw.stride(0), kw.stride(1), 0, 0, 0, kc.data_ptr(), vc.data_ptr(), kc.stride(0), kc.stride(1),
            md["safe_idx"].data_ptr(), md["cache_mask"].data_ptr(), 0, 0, md["cu"].data_ptr(), md["si"].data_ptr(), 0, qs.data_ptr(), rs.data_ptr(), 0,
            oq.data_ptr(), okk.data_ptr(), ov.data_ptr(), orr.data_ptr(), 0, 0, 0, 0, 0, t, float(qk_threshold), float(rel_threshold), float(clip_eps), float(norm_eps), 0.0, 0.0, 0, -1, 0.0)
    return oq, okk, ov, orr


def eligible(module):
    return (bool(getattr(module, "is_local", False)) and module.num_tp_heads == HEADS and module.num_tp_kv_heads == KV_HEADS and module.head_dim == DIM and module.d_rel == DREL and module.v_norm is not None
            and getattr(module.v_norm, "weight", 0) is None and getattr(module.v_norm, "pre_weight", 0) is None and module.v_norm.output_dtype in (None, torch.bfloat16)
            and bool(module.fused_decode_prologue) and not module.k_sconv.is_dynamic and not module.v_sconv.is_dynamic and module.k_l2_clip.scale is None
            and module.q_l2_clip.eps == module.rel_l2_clip.eps == module.k_l2_clip.eps and module.q_l2_clip.threshold == module.k_l2_clip.threshold)


def near(rows):
    return min(SIZES, key=lambda s: abs(s - rows))


def _serves(rows):
    if not MIN_ROWS <= rows <= MAX_ROWS:
        return None
    arm = levlog.arm("PRE")
    kind = None if arm is False else _S.pick.get(near(rows)) if _S.ok is True else ("m1" if rows < 700 else "m8") if (arm is True and _S.eq) else None
    levlog.count("PRE", kind is not None)
    return kind


def _params(module):
    return (module.k_sconv._weight_2d(), module.v_sconv._weight_2d(), module.q_l2_clip.scale, module.rel_l2_clip.scale, module.q_l2_clip.threshold, module.rel_l2_clip.threshold, module.q_l2_clip.eps, module.v_norm.eps)


def _prologue(module, stock, q, k, v, r, sources, positions, forward_batch):
    from sglang.srt.models.inkling_common import inkling2_sconv
    kw, vw, qs, rs, qt, rt, ce, ne = _params(module)
    meta = module.k_sconv._conv_state(forward_batch)
    kc, vc, md = module.k_sconv._sconv_cache(), module.v_sconv._sconv_cache(), meta.precomputed
    kind = _serves(q.shape[0]) if fits(q, k, v, r, kw, vw, kc, vc, md, qs, rs) else None
    if kind is None:
        return stock(q, k, v, r, sources, positions, forward_batch)
    mod = (kind, _module(kind, kw.dtype, qs.dtype))
    if kind == "m1":  # r4s5: the prologue with both cache updates (and track copies) in one launch, extends up to 576 rows
        from bv_core import pree as _pree
        got = _pree.take(module, forward_batch, meta, q, k, v, r, kw, vw, kc, vc, md, qs, rs, qt, rt, ce, ne)
        if got is not None:
            _S.served += 1
            return got
    for conv, cache, x in ((module.k_sconv, kc, k), (module.v_sconv, vc, v)):
        conv._prepare_extend_sconv_cache(forward_batch, cache, x, meta.track_conv_indices)
    outs = launch(mod, q, k, v, r, kw, vw, kc, vc, md, qs, rs, qt, rt, ce, ne)
    for cache, x in ((kc, k), (vc, v)):
        inkling2_sconv.update_sconv_cache(x=x, sconv_cache=cache, cache_indices=meta.cache_indices, has_initial_state=meta.has_initial_state, query_start_loc=meta.query_start_loc)
    _S.served += 1
    return outs


@contextlib.contextmanager
def routed(module, forward_batch):
    mode = getattr(forward_batch, "forward_mode", None)
    if (not PRE_ON or not (_S.ok is True or (levlog.AB_ON and _S.eq)) or mode is None or mode.is_decode() or mode.is_target_verify() or not isinstance(module._prologue, types.MethodType) or not eligible(module)):
        yield
        return
    stock = module._prologue
    module._prologue = lambda *a: _prologue(module, stock, *a)
    try:
        yield
    finally:
        del module._prologue


def _case(module, rows, device, seed):
    g = torch.Generator(device=device).manual_seed(650 + rows + seed)
    cuts = sorted(torch.randint(1, rows, (2,), generator=torch.Generator().manual_seed(seed + rows)).tolist())
    ends = [0, *cuts, rows] + [rows] * 5
    si = torch.empty(rows, dtype=torch.int32)
    for i in range(3):
        si[ends[i]: ends[i + 1]] = i
    md = dict(safe_idx=torch.tensor([3, 0, 7] + [0] * 5, dtype=torch.int64, device=device), cache_mask=torch.tensor([True, True, seed % 2 == 0] + [False] * 5, device=device).view(-1, 1, 1),
              cu=torch.tensor(ends, dtype=torch.int64, device=device), si=si.to(device))
    n = HEADS * DIM + 2 * KV_HEADS * DIM + HEADS * DREL
    p = torch.randn((rows, n + 1552), generator=g, device=device) * torch.exp(torch.rand((rows, 1), generator=g, device=device) * 4 - 2)
    p = p.to(torch.bfloat16)
    a, b, c = HEADS * DIM, HEADS * DIM + KV_HEADS * DIM, HEADS * DIM + 2 * KV_HEADS * DIM
    caches = [torch.randn((16, WIDTH - 1, KV_HEADS * DIM), generator=g, device=device).to(torch.bfloat16) for _ in range(2)]
    return (p[:, :a], p[:, a:b], p[:, b:c], p[:, c:n]), caches, md


def _stock(module, x, caches, md):
    from sglang.kernels.ops.mamba.inkling2_sconv import short_convolution
    q, k, v, r = x
    t = q.shape[0]
    k = short_convolution(k, module.k_sconv._weight_2d(), caches[0], md)
    v = short_convolution(v, module.v_sconv._weight_2d(), caches[1], md)
    return (module.q_l2_clip(q.reshape(t, HEADS, DIM), output_scale=None), module.k_l2_clip(k.reshape(t, KV_HEADS, DIM)), module.v_norm(v.reshape(t, KV_HEADS, DIM)),
            module.rel_l2_clip(r.reshape(t, HEADS, DREL), output_scale=None))


def prepare(module, capturing):
    if _S.ok is not None or not PRE_ON or capturing() or not eligible(module):
        return
    ok, why, cases = False, "", []
    try:
        kw, vw, qs, rs, qt, rt, ce, ne = _params(module)
        device, n = qs.device, 0
        mods = {k: (k, _module(k, kw.dtype, qs.dtype)) for k in KINDS if k == "m1" or kw.dtype == qs.dtype == torch.bfloat16}
        for rows in (8, 15, 64, 320, 1024, 4099, 20000):
            for seed in (0, 1):
                x, caches, md = _case(module, rows, device, seed)
                if not fits(*x, kw, vw, *caches, md, qs, rs):
                    raise ValueError("the block's weights or scales are not laid out as read")
                want = _stock(module, x, caches, md)
                for kind, mod in mods.items():
                    for _ in range(REPEATS):
                        outs = tuple(torch.empty_like(w.contiguous()).normal_() for w in want)
                        got = launch(mod, *x, kw, vw, *caches, md, qs, rs, qt, rt, ce, ne, outs)
                        bad = [nm for nm, a, b in zip("qkvr", want, got) if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape) or not torch.equal(a.view(torch.int16), b.view(torch.int16))]
                        if bad:
                            raise ValueError(f"{kind} at {rows} rows: {bad} differ from stock's")
                    n += 1
                del x, caches, md, want, outs, got
        _S.eq = True
        pick = {}
        for rows in SIZES:
            x, caches, md = _case(module, rows, device, 0)
            a = gbench.graph_us(lambda: _stock(module, x, caches, md), device)
            t = {k: gbench.graph_us(lambda: launch(m, *x, kw, vw, *caches, md, qs, rs, qt, rt, ce, ne), device) for k, m in mods.items()}
            best = min(t, key=t.get)
            if a >= MIN_GAIN * t[best]:
                pick[rows] = best
            cases.append([[rows, best], round(a, 1), round(t[best], 1), rows in pick])
            del x, caches, md
            gbench._empty()
        _S.pick, ok = pick, bool(pick)
        why = f"{n} calls equal to stock's kernels; rows: stock's six / one us, kind " + ", ".join(f"{c[0][0]}: {c[1]} / {c[2]} {c[0][1]}" for c in cases) + f"; serves near {tuple(pick)}"
        levlog.line("PRE", "timing", cases=cases, failed="")
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:240]}"
    _S.ok, _S.why = ok, why
    levlog.line("PRE", "verdict", ok=bool(ok), bits=_S.eq, why=why)
    say(f"PRE {'ON' if ok else 'OFF (stock kernels)'}: {why}")
