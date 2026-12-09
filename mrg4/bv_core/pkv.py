import contextlib
import os
import threading
import time
import types
import torch
from bv_core import gbench, levlog

# PKV (r4x07, wave 4 #07): the attention prologue of a prefill visit of 1,024 .. 32,768 rows as two row-local launches,
# with the KV store folded into the second one.
#   today, local layers:  bv_prem (q / rel clip + k / v conv, clip, norm into scratch rows) + stock's store_kvcache
#          (reads the scratch K / V rows, writes the pool rows).
#   today, global layers: stock's six launches (two dynamic-tap convs, q / k / rel clips, v norm) + store_kvcache.
#   PKV: qr (q / rel: scale, L2 clip, the global layers' tau) at the prologue; kv (the conv with static or dynamic taps,
#        k clip, v norm) at the moment the backend calls store_cache, writing pool[loc[row]] itself (loc 0 and locs
#        outside (0, limit) are skipped, as stock's store skips its reserved slot 0). The two conv-cache updates run when the
#        attention call returns (nothing reads those caches in between; the conv reads the old rows).
# Every value is computed by the arithmetic of stock's kernels in stock's order (the local half is bv_prem's code);
# boot checks compare q, rel, K, V and both pools bit for bit with stock's launches (eager, repeated, CUDA-graph replay;
# int32 / int64 locs, skipped and out-of-range locs), ranks agree on the verdict, sizes are taken only where the graph
# timing wins. The store is folded only after one real store of a visit's K / V was seen with a pool layout the kernel
# writes, exactly once in that visit; any other layout gets the K / V rows computed into the scratch rows and stock's store,
# as today (a second store of a folded visit's K / V too: the rows are computed then, from the still unchanged caches).
PKV_ON = True
HEADS, KV_HEADS, DIM, DREL, WIDTH = 12, 4, 128, 16, 4
KW = KV_HEADS * DIM
MIN_ROWS, MAX_ROWS = 1024, 32768
SIZES = (2048, 3840, 8192, 16384, 24576, 31744)
QR_HOW = (4, 2)                    # (rows a block, rows a step) of the q / rel launch
KV_STEP, KV_BLOCKS, KV_PER = 4, 512, (8, 64)      # the k / v launch: rows a step; rows a block = rows / KV_BLOCKS, a multiple of the step inside KV_PER
CHECKS = ((8, None), (15, (5, 1, 0, 9)), (320, (300, 2, 0, 18)), (1024, None), (4099, None), (8200, (4090, 3, 0, 4107)), (16384, None), (20000, (1, 2, 3, 5, 0, 19989)), (32768, (11232, 21536)))
MIN_GAIN = 1.04
_CUH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pkv.cuh")
_NAME = {False: "local", True: "global"}


class _S:
    mods = {}
    thread = None
    eq = {}
    ok = {}
    why = {}
    pick = {}
    seen = {}
    off = {}
    watch = None
    pending = None
    done = None
    owner = None
    failed = False
    served = 0
    plain = 0
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_pkv] {msg}", flush=True)


def _keys(glob):
    return [("qr", *QR_HOW, glob, None), ("kv", KV_STEP, 0, glob, False), ("kv", KV_STEP, 0, glob, True)]


def per(rows):
    return min(KV_PER[1], max(KV_PER[0], -(-rows // (KV_BLOCKS * KV_STEP)) * KV_STEP))


def _load(key):
    from sglang.kernels.jit.utils import load_jit
    kind, a, b, c, d = key
    try:
        if kind == "qr":
            args, fn = f"{HEADS}, {a}, {b}, {str(bool(c)).lower()}", "run_qr"
        else:
            args, fn = f"{a}, {str(bool(c)).lower()}, {str(bool(d)).lower()}", "run_kv"
        _S.mods[key] = load_jit(f"bv_pkv_{kind}", args.replace(", ", "x"), cuda_files=[_CUH], cuda_wrappers=[("run", f"bv_pkv::{fn}<{args}>")])
    except Exception as exc:
        _S.mods[key] = exc


def prebuild():
    if _S.thread is not None or not PKV_ON or not torch.cuda.is_available():
        return
    def _all():
        ts = [threading.Thread(target=_load, args=(key,), daemon=True, name="bv_pkv_build") for glob in (False, True) for key in _keys(glob)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
    _S.thread = threading.Thread(target=_all, daemon=True, name="bv_pkv_build")
    _S.thread.start()


def _module(key):
    if _S.thread is not None:
        _S.thread.join()
    if key not in _S.mods:
        _load(key)
    if isinstance(_S.mods[key], Exception):
        raise _S.mods[key]
    return _S.mods[key]


def eligible(module):
    k, v = getattr(module, "k_sconv", None), getattr(module, "v_sconv", None)
    if (k is None or v is None or getattr(module, "is_local", None) not in (True, False) or getattr(module, "v_norm", None) is None
            or not bool(getattr(k, "use_residual", False)) or not bool(getattr(v, "use_residual", False))
            or getattr(getattr(module, "q_l2_clip", None), "scale", None) is None or getattr(getattr(module, "rel_l2_clip", None), "scale", None) is None):
        return False
    if module.is_local:
        from bv_core import pre
        return pre.eligible(module)
    return (module.num_tp_heads == HEADS and module.num_tp_kv_heads == KV_HEADS and module.head_dim == DIM and module.d_rel == DREL
            and getattr(module.v_norm, "weight", 0) is None and getattr(module.v_norm, "pre_weight", 0) is None and module.v_norm.output_dtype in (None, torch.bfloat16)
            and bool(module.fused_decode_prologue) and bool(k.is_dynamic) and bool(v.is_dynamic) and getattr(k, "n_heads", 0) == getattr(v, "n_heads", 0) == KV_HEADS
            and tuple(k.kernel_size) == tuple(v.kernel_size) == (WIDTH,) and module.k_l2_clip.scale is None and module.q_l2_clip.scale is not None and module.rel_l2_clip.scale is not None
            and module.q_l2_clip.eps == module.rel_l2_clip.eps == module.k_l2_clip.eps and module.q_l2_clip.threshold == module.k_l2_clip.threshold
            and getattr(module, "log_scaling_n_floor", None) is not None and getattr(module, "log_scaling_alpha", None) is not None)


def _params(module):
    if module.is_local:
        kw, vw = module.k_sconv._weight_2d(), module.v_sconv._weight_2d()
    else:
        kw, vw = module.k_sconv.static_w, module.v_sconv.static_w
    return kw, vw, module.q_l2_clip.scale, module.rel_l2_clip.scale, module.q_l2_clip.threshold, module.rel_l2_clip.threshold, module.q_l2_clip.eps, module.v_norm.eps


def fits(glob, q, k, v, r, kw, vw, kc, vc, md, qs, rs, dyn, tau):
    t = q.shape[0]
    idx = md["safe_idx"]
    n = idx.shape[0] if idx.dim() == 1 else 0
    return (0 < t <= MAX_ROWS and tuple(q.shape) == (t, HEADS * DIM) and tuple(k.shape) == tuple(v.shape) == (t, KW) and tuple(r.shape) == (t, HEADS * DREL)
            and all(x.dtype == torch.bfloat16 and x.stride(1) == 1 for x in (q, k, v, r)) and q.stride(0) == k.stride(0) == v.stride(0) == r.stride(0) and q.stride(0) % 8 == 0
            and all(x.data_ptr() % 16 == 0 for x in (q, k, v, r, kc, vc))
            and tuple(kw.shape) == tuple(vw.shape) == ((WIDTH, KW) if glob else (KW, WIDTH)) and kw.dtype == vw.dtype == torch.bfloat16 and kw.stride() == vw.stride()
            and kc.dtype == vc.dtype == torch.bfloat16 and kc.dim() == 3 and tuple(kc.shape) == tuple(vc.shape) and tuple(kc.shape[1:]) == (WIDTH - 1, KW) and kc.stride() == vc.stride() and kc.stride(2) == 1
            and kc.stride(0) % 8 == kc.stride(1) % 8 == 0
            and idx.dtype == torch.int64 and md["cache_mask"].dtype == torch.bool and md["cu"].dtype == torch.int64 and md["si"].dtype == torch.int32
            and all(md[x].is_contiguous() for x in ("safe_idx", "cache_mask", "cu", "si")) and md["si"].numel() >= t and n > 0 and md["cache_mask"].numel() >= n and md["cu"].numel() >= n
            and qs is not None and rs is not None and qs.dtype == rs.dtype == torch.bfloat16 and tuple(qs.shape) == (HEADS, DIM) and tuple(rs.shape) == (HEADS, DREL)
            and qs.is_contiguous() and rs.is_contiguous() and qs.data_ptr() % 16 == 0 and rs.data_ptr() % 16 == 0
            and (not glob or (dyn is not None and all(d.dtype == torch.bfloat16 and d.is_contiguous() and d.numel() == t * KV_HEADS * WIDTH and d.data_ptr() % 8 == 0 for d in dyn)
                              and tau is not None and tau.dtype == torch.float32 and tau.is_contiguous() and tau.numel() == t)))


def dest_fits(k, v, k_cache, v_cache, indices, limit, skip, rows):
    return (skip == 0 and tuple(k.shape) == tuple(v.shape) == (rows, KW) and k_cache.dim() == v_cache.dim() == 2 and k_cache.shape[1] == v_cache.shape[1] == KW
            and 0 < limit <= k_cache.shape[0] and limit <= v_cache.shape[0] and k.dtype == v.dtype == k_cache.dtype == v_cache.dtype == torch.bfloat16
            and k_cache.is_contiguous() and v_cache.is_contiguous() and k_cache.data_ptr() % 16 == 0 and v_cache.data_ptr() % 16 == 0
            and indices.dtype in (torch.int64, torch.int32) and indices.dim() == 1 and indices.shape[0] == rows and indices.is_contiguous()
            and indices.device == k.device and k_cache.device == k.device and v_cache.device == k.device)


def launch_qr(glob, q, r, qs, rs, tau, qt, rt, ce, outs=None):
    t = q.shape[0]
    oq, orr = outs or (torch.empty((t, HEADS, DIM), dtype=torch.bfloat16, device=q.device), torch.empty((t, HEADS, DREL), dtype=torch.bfloat16, device=q.device))
    _module(("qr", *QR_HOW, glob, None)).run(q, r.data_ptr(), q.stride(0), qs.data_ptr(), rs.data_ptr(), tau.data_ptr() if glob else 0, oq.data_ptr(), orr.data_ptr(), t, float(qt), float(rt), float(ce))
    return oq, orr


def launch_kv(glob, k, v, kw, vw, dyn, kc, vc, md, out_k, out_v, dest, qt, ce, ne):
    """dest None: K / V rows into out_k / out_v ([rows, 4, 128]); dest (k_cache, v_cache, indices, limit): into the pool rows."""
    store = dest is not None
    ok, ov = (dest[0], dest[1]) if store else (out_k, out_v)
    loc, limit = (dest[2], dest[3]) if store else (None, 0)
    rows = k.shape[0]
    _module(("kv", KV_STEP, 0, glob, store)).run(
        k, v.data_ptr(), k.stride(0), kw.data_ptr(), vw.data_ptr(), kw.stride(0), kw.stride(1), dyn[0].data_ptr() if glob else 0, dyn[1].data_ptr() if glob else 0,
        kc.data_ptr(), vc.data_ptr(), kc.stride(0), kc.stride(1), md["safe_idx"].data_ptr(), md["cache_mask"].data_ptr(), md["cu"].data_ptr(), md["si"].data_ptr(),
        ok.data_ptr(), ov.data_ptr(), loc.data_ptr() if store else 0, int(store and loc.dtype == torch.int64), int(limit), rows, md["safe_idx"].shape[0], kc.shape[0], per(rows),
        float(qt), float(ce), float(ne))


def near(rows):
    return min(SIZES, key=lambda s: abs(s - rows))


def _here():
    return _S.owner is not None and _S.owner == threading.get_ident()


def _serves(glob, rows):
    if _S.failed or glob in _S.off or not MIN_ROWS <= rows <= MAX_ROWS:
        return False
    arm = levlog.arm("PKV")
    return arm is not False and ((_S.ok.get(glob) is True and near(rows) in _S.pick.get(glob, ())) or (arm is True and bool(_S.eq.get(glob))))


def _dynamic(module, k, v, sources, positions):
    """the global layers' per-row taps and tau, by the stock module's own calls."""
    from sglang.srt.models.inkling_common import inkling2_attn, inkling2_sconv
    kd = inkling2_sconv.linear(sources.k.to(k.dtype), module.k_sconv.weight_proj.to(k.dtype))
    vd = inkling2_sconv.linear(sources.v.to(v.dtype), module.v_sconv.weight_proj.to(v.dtype))
    tau = inkling2_attn.compute_log_scaling_tau(positions, module.log_scaling_n_floor, module.log_scaling_alpha)
    return (kd, vd), tau


def _take(module, glob, q, k, v, r, sources, positions, forward_batch):
    kw, vw, qs, rs, qt, rt, ce, ne = _params(module)
    meta = module.k_sconv._conv_state(forward_batch)
    kc, vc, md = module.k_sconv._sconv_cache(), module.v_sconv._sconv_cache(), meta.precomputed
    if not fits(False, q, k, v, r, kw if not glob else kw.t(), vw if not glob else vw.t(), kc, vc, md, qs, rs, None, None) or (glob and (kw.stride() != (KW, 1) or not hasattr(sources, "k"))):
        return None
    for key in _keys(glob):
        _module(key)
    dyn = tau = None
    if glob:
        dyn, tau = _dynamic(module, k, v, sources, positions)
        if not fits(True, q, k, v, r, kw, vw, kc, vc, md, qs, rs, dyn, tau):
            return None
    for conv, cache, x in ((module.k_sconv, kc, k), (module.v_sconv, vc, v)):
        conv._prepare_extend_sconv_cache(forward_batch, cache, x, meta.track_conv_indices)
    oq, orr = launch_qr(glob, q, r, qs, rs, tau, qt, rt, ce)
    okk, ov = (torch.empty((q.shape[0], KV_HEADS, DIM), dtype=torch.bfloat16, device=q.device) for _ in range(2))
    _S.pending = (glob, k, v, kw, vw, dyn, kc, vc, md, okk, ov, meta, qt, ce, ne)
    return oq, okk, ov, orr


def _kv(p, dest):
    """a visit's k / v launch: into the pool rows (dest), or into its scratch rows (dest None)."""
    glob, k, v, kw, vw, dyn, kc, vc, md, okk, ov, meta, qt, ce, ne = p
    launch_kv(glob, k, v, kw, vw, dyn, kc, vc, md, okk, ov, dest, qt, ce, ne)


def _settle():
    """a visit's deferred work that is still open: its K / V rows (into the scratch rows, when no store took them), then
    the two conv-cache updates (they stay behind every k / v launch of the visit: the conv reads the old cache rows).
    True when the K / V rows were still open."""
    from sglang.srt.models.inkling_common import inkling2_sconv
    p, _S.pending = _S.pending, None
    if p is not None:
        _kv(p, None)
        _S.done = [p, True]
    d, _S.done = _S.done, None
    if d is not None:
        k, v, kc, vc, meta = d[0][1], d[0][2], d[0][6], d[0][7], d[0][11]
        for cache, x in ((kc, k), (vc, v)):
            inkling2_sconv.update_sconv_cache(x=x, sconv_cache=cache, cache_indices=meta.cache_indices, has_initial_state=meta.has_initial_state, query_start_loc=meta.query_start_loc)
    return p is not None


def _prologue(module, prev, q, k, v, r, sources, positions, forward_batch):
    glob, rows = not module.is_local, q.shape[0]
    if _S.pending is not None or _S.done is not None:
        if _settle():
            _S.failed = True
            say("PKV OFF: a second prologue before the first one's store (its K / V rows were computed late)")
    _S.watch = None
    if _here() and _serves(glob, rows):
        if not _S.seen.get(glob):
            out = prev(q, k, v, r, sources, positions, forward_batch)
            _S.watch = [glob, out[1].data_ptr(), out[2].data_ptr(), rows, 0, False]
            levlog.count("PKV", False)
            return out
        got = None
        try:
            got = _take(module, glob, q, k, v, r, sources, positions, forward_batch)
        except Exception as exc:
            if _S.pending is not None:
                raise
            _S.failed = True
            say(f"PKV OFF: {type(exc).__name__}: {str(exc)[:200]}")
        levlog.count("PKV", got is not None)
        if got is not None:
            return got
    return prev(q, k, v, r, sources, positions, forward_batch)


def _store(cur, k, v, k_cache, v_cache, indices, kw):
    if not _here():
        return cur(k, v, k_cache, v_cache, indices, **kw)
    p, _S.pending = _S.pending, None
    limit = kw.get("size_limit", 0) if kw.get("size_limit", 0) > 0 else k_cache.shape[0]
    skip = kw.get("reserved_skip_index", 0)
    if p is None:
        d, w = _S.done, _S.watch
        if d is not None and k.data_ptr() == d[0][9].data_ptr() and v.data_ptr() == d[0][10].data_ptr():
            # the visit's K / V stored a second time: the scratch rows are needed after all (the conv caches are still the
            # old ones, so the rows come out the same); this kind keeps today's launches from now on
            if not d[1]:
                _kv(d[0], None)
                d[1] = True
            _S.off[d[0][0]] = "a visit stored its K / V twice"
            say(f"PKV {_NAME[d[0][0]]} OFF: a visit stored its K / V twice")
        elif w is not None and w[1] == k.data_ptr() and w[2] == v.data_ptr():
            w[4] += 1
            w[5] = dest_fits(k, v, k_cache, v_cache, indices, limit, skip, w[3])
        return cur(k, v, k_cache, v_cache, indices, **kw)
    okk, ov = p[9], p[10]
    if k.data_ptr() == okk.data_ptr() and v.data_ptr() == ov.data_ptr() and dest_fits(k, v, k_cache, v_cache, indices, limit, skip, okk.shape[0]):
        _kv(p, (k_cache, v_cache, indices, limit))
        _S.done = [p, False]
        _S.served += 1
        return None
    _kv(p, None)
    _S.done = [p, True]
    _S.plain += 1
    _S.seen[p[0]] = False
    return cur(k, v, k_cache, v_cache, indices, **kw)


@contextlib.contextmanager
def routed(module, forward_batch):
    mode = getattr(forward_batch, "forward_mode", None)
    glob = getattr(module, "is_local", None) is False
    if (not PKV_ON or _S.failed or _S.owner is not None or mode is None or mode.is_decode() or mode.is_target_verify()
            or not (_S.ok.get(glob) is True or (levlog.AB_ON and _S.eq.get(glob))) or not eligible(module)):
        yield
        return
    from sglang.srt.mem_cache import memory_pool as m
    cur, prev = m.store_cache, module._prologue
    had = not isinstance(prev, types.MethodType)      # an instance attribute (PRE's wrapper) is put back, the class's method is uncovered
    module._prologue = lambda *a: _prologue(module, prev, *a)
    m.store_cache = lambda k, v, k_cache, v_cache, indices, **kw: _store(cur, k, v, k_cache, v_cache, indices, kw)
    _S.owner = threading.get_ident()
    try:
        yield
        w, _S.watch = _S.watch, None
        if w is not None and w[4] == 1 and w[5]:      # today's visit stored its K / V once, in a pool layout the kv launch writes
            _S.seen[w[0]] = True
        if _settle():
            _S.failed = True
            raise RuntimeError("bv_pkv: a prefill visit did not store its K / V")
    finally:
        m.store_cache = cur
        if had:
            module._prologue = prev
        else:
            del module._prologue
        try:
            if _S.pending is not None or _S.done is not None:      # left by an exception: the conv caches still get their updates
                _settle()
        finally:
            _S.owner, _S.pending, _S.done, _S.watch = None, None, None, None


# ---------------------------------------------------------------------------------------------------- boot check
def _case(rows, seed, device, lens=None, skip=False):
    g = torch.Generator(device=device).manual_seed(7070 + rows + seed)
    if lens is None:
        ends = [0, *sorted(torch.randint(1, rows, (2,), generator=torch.Generator().manual_seed(seed + rows)).tolist()), rows]
    else:
        ends = [0]
        for n in lens:
            ends.append(ends[-1] + n)
    nseq = len(ends) - 1
    si, pos = torch.empty(rows, dtype=torch.int32), torch.empty(rows, dtype=torch.int64)
    for i in range(nseq):
        si[ends[i]: ends[i + 1]] = i
        pos[ends[i]: ends[i + 1]] = torch.arange(ends[i + 1] - ends[i]) + (0 if i % 2 == 0 else 9000 * i)
    slots = [3, 0, 7, 5, 1, 9][:nseq] + [0] * 5
    masks = [True, True, seed % 2 == 0, True, False, True][:nseq] + [False] * 5
    md = dict(safe_idx=torch.tensor(slots, dtype=torch.int64, device=device), cache_mask=torch.tensor(masks, device=device).view(-1, 1, 1),
              cu=torch.tensor(ends + [rows] * 5, dtype=torch.int64, device=device), si=si.to(device))
    n = HEADS * DIM + 2 * KW + HEADS * DREL
    p = (torch.randn((rows, n + 1552), generator=g, device=device) * torch.exp(torch.rand((rows, 1), generator=g, device=device) * 4 - 2)).to(torch.bfloat16)
    a, b = HEADS * DIM, HEADS * DIM + KW
    c = types.SimpleNamespace(rows=rows, x=(p[:, :a], p[:, a:b], p[:, b:b + KW], p[:, b + KW:n]), md=md, pos=pos.to(device))
    c.caches = [torch.randn((16, WIDTH - 1, KW), generator=g, device=device).to(torch.bfloat16) for _ in range(2)]
    c.dyn = [(torch.randn((rows, KV_HEADS, WIDTH), generator=g, device=device) * 0.3).to(torch.bfloat16) for _ in range(2)]
    c.limit = rows + 4096
    pages = torch.randperm(c.limit // 128 - 1, generator=torch.Generator().manual_seed(seed))[: -(-rows // 128)] + 1
    loc = (pages[:, None] * 128 + torch.arange(128)[None, :]).reshape(-1)[:rows].contiguous()
    if skip:
        loc[torch.randint(0, rows, (max(1, rows // 50),), generator=torch.Generator().manual_seed(seed + 1))] = 0
    c.loc = loc.to(device)
    return c


def _stock(module, c):
    """the stock module's prologue kernels on the case: q, k, v, rel."""
    from sglang.kernels.ops.mamba.inkling2_sconv import short_convolution
    q, k, v, r = c.x
    t = c.rows
    if module.is_local:
        from bv_core import pre
        return pre._stock(module, c.x, c.caches, c.md)
    k = short_convolution(k, module.k_sconv.static_w, c.caches[0], c.md, dynamic_weights=c.dyn[0])
    v = short_convolution(v, module.v_sconv.static_w, c.caches[1], c.md, dynamic_weights=c.dyn[1])
    return (module.q_l2_clip(q.reshape(t, HEADS, DIM), output_scale=c.tau), module.k_l2_clip(k.reshape(t, KV_HEADS, DIM)), module.v_norm(v.reshape(t, KV_HEADS, DIM)),
            module.rel_l2_clip(r.reshape(t, HEADS, DREL), output_scale=c.tau))


def _today(module, c):
    """today's prologue launches: bv_prem where PRE serves the size (local), stock's kernels otherwise."""
    if module.is_local:
        from bv_core import pre
        kind = pre._S.pick.get(pre.near(c.rows)) if pre._S.ok is True else None
        if kind not in (None, "m1"):
            kw, vw, qs, rs, qt, rt, ce, ne = pre._params(module)
            return pre.launch((kind, pre._module(kind, kw.dtype, qs.dtype)), *c.x, kw, vw, *c.caches, c.md, qs, rs, qt, rt, ce, ne)
    return _stock(module, c)


def _stock_store(k, v, pk, pv, loc, limit):
    from sglang.kernels.ops.kvcache.kvcache import store_cache
    store_cache(k.reshape(-1, KW), v.reshape(-1, KW), pk, pv, loc, row_bytes=2 * KW, v_row_bytes=2 * KW, size_limit=limit)


def _new(module, c, pk, pv, loc=None, limit=None, plain=None):
    glob = not module.is_local
    kw, vw, qs, rs, qt, rt, ce, ne = _params(module)
    q, k, v, r = c.x
    if not fits(glob, q, k, v, r, kw, vw, *c.caches, c.md, qs, rs, c.dyn, c.tau):
        raise ValueError("the case is not laid out as read")
    oq, orr = launch_qr(glob, q, r, qs, rs, c.tau, qt, rt, ce)
    loc = c.loc if loc is None else loc
    if plain is None and not dest_fits(k, v, pk, pv, loc, c.limit, 0, c.rows):
        raise ValueError("the pools are not laid out as written")
    launch_kv(glob, k, v, kw, vw, c.dyn, *c.caches, c.md, *(plain or (None, None)), None if plain else (pk, pv, loc, c.limit if limit is None else limit), qt, ce, ne)
    return oq, orr


def _pools(c, fill=float("nan")):
    return [torch.full((c.limit, KW), fill, dtype=torch.bfloat16, device=c.loc.device) for _ in range(2)]


def _same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16))


def _replayed(fn, reset, device):
    from bv_core import gbench as _gb  # r4st: the device's one check stream
    s = _gb.stream(device)
    s.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(s):
        fn()
        s.synchronize()
        g = torch.cuda.CUDAGraph()
        g.capture_begin(capture_error_mode="thread_local")
        try:
            outs = fn()
        finally:
            g.capture_end()
        for _ in range(2):
            reset(outs)
            g.replay()
        s.synchronize()
    torch.cuda.current_stream(device).wait_stream(s)
    g.reset()
    return outs


def check(module, device, sizes=CHECKS):
    from sglang.kernels.ops.attention.inkling2_attn import compute_log_scaling_tau
    glob, n = not module.is_local, 0
    for key in _keys(glob):
        _module(key)
    for rows, lens in sizes:
        for seed in (0, 1):
            c = _case(rows, seed, device, lens, skip=bool(seed))
            c.tau = compute_log_scaling_tau(c.pos, module.log_scaling_n_floor, module.log_scaling_alpha) if glob else None
            pk, pv = _pools(c)
            wq, wk, wv, wr = _stock(module, c)
            bad = [name for name, a, b in zip(("q", "k", "v", "rel"), (wq, wk, wv, wr), _today(module, c)) if not _same(a, b)]
            if bad:
                raise ValueError(f"{rows} rows, case {seed}: today's {bad} differ from stock's")
            _stock_store(wk, wv, pk, pv, c.loc, c.limit)
            if not all(bool(torch.isfinite(x.float()).all()) for x in (wq, wk, wv, wr)):
                raise ValueError(f"{rows} rows: stock's rows are not finite, nothing to compare")
            for tag in ("eager", "repeat", "graph", "int32", "edge", "plain"):
                nk, nv = _pools(c)
                rk, rv, sk, sv = pk, pv, None, None
                if tag == "graph":
                    def reset(o):
                        for t in o:
                            t.view(torch.int16).fill_(-1)
                        nk.fill_(float("nan"))
                        nv.fill_(float("nan"))
                    gq, gr = _replayed(lambda: _new(module, c, nk, nv), reset, device)
                elif tag == "int32":
                    gq, gr = _new(module, c, nk, nv, loc=c.loc.to(torch.int32))
                elif tag == "edge":      # locs at / past the limit are skipped (stock would write past its bound): stock with those rows at loc 0
                    limit = c.limit - 2048
                    rk, rv = _pools(c)
                    _stock_store(wk, wv, rk, rv, torch.where(c.loc < limit, c.loc, torch.zeros_like(c.loc)), c.limit)
                    gq, gr = _new(module, c, nk, nv, limit=limit)
                elif tag == "plain":
                    sk, sv = (torch.full((rows, KV_HEADS, DIM), float("nan"), dtype=torch.bfloat16, device=device) for _ in range(2))
                    gq, gr = _new(module, c, nk, nv, plain=(sk, sv))
                    rk, rv = _pools(c)
                else:
                    gq, gr = _new(module, c, nk, nv)
                bad = [name for name, a, b in (("q", wq, gq), ("rel", wr, gr), ("K pool", rk, nk), ("V pool", rv, nv)) if not _same(a, b)]
                if sk is not None:
                    bad += [name for name, a, b in (("k", wk, sk), ("v", wv, sv)) if not _same(a, b)]
                if bad:
                    raise ValueError(f"{rows} rows, case {seed}, {tag}: {bad} differ from stock's")
                n += 1
            del c, pk, pv, wq, wk, wv, wr, nk, nv, rk, rv
        gbench._empty()
    return n


def _timed(module, rows, device):
    def make():
        from sglang.kernels.ops.attention.inkling2_attn import compute_log_scaling_tau
        c = _case(rows, 0, device)
        c.tau = None if module.is_local else compute_log_scaling_tau(c.pos, module.log_scaling_n_floor, module.log_scaling_alpha)
        pk, pv = _pools(c, 0.0)
        def old():
            q, k, v, r = _today(module, c)
            _stock_store(k, v, pk, pv, c.loc, c.limit)
        return old, (lambda: _new(module, c, pk, pv))
    return make


def prepare(module, agree, capturing):
    """once per kind (local / global), on the first attention module of that kind (every rank reaches the same module)."""
    from bv_core.ovl import agreed
    glob = getattr(module, "is_local", None) is False
    if not PKV_ON or glob in _S.ok or capturing() or not eligible(module):
        return
    t0, ok, why, lines = time.time(), False, "", []
    device = module.q_l2_clip.scale.device
    try:
        kw, vw = _params(module)[:2]
        if kw.dtype != torch.bfloat16 or tuple(kw.shape) != ((WIDTH, KW) if glob else (KW, WIDTH)) or (glob and not kw.is_contiguous()):
            raise ValueError(f"conv taps {tuple(kw.shape)} {kw.dtype}: not the layout read")
        with torch.no_grad():      # stock's clip with an output scale (tau) asserts no_grad
            n = check(module, device)
        ok, why = True, f"{n} comparisons bit-identical (q, rel, K / V pool rows, K / V rows; eager, repeat, graph replay, int32 locs, skipped and out-of-range locs)"
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:240]}"
    _S.eq[glob] = bool(ok)
    ok, why = agreed(ok, why, agree, device)
    _S.pick[glob] = set()
    if ok:
        with torch.no_grad():
            took, lines, _ = gbench.choose([((rows,), _timed(module, rows, device)) for rows in SIZES], agree, device, min_gain=MIN_GAIN, lever="PKV")
        _S.pick[glob] = {key[0] for key in took}
    _S.ok[glob], _S.why[glob] = bool(ok), why
    levlog.line("PKV", "verdict", ok=bool(ok and _S.pick[glob]), bits=bool(_S.eq[glob]), why=f"{_NAME[glob]}: {why}")
    say(f"PKV {_NAME[glob]} {'ON' if ok and _S.pick[glob] else 'OFF (today launches)'}: {why}; serves near {sorted(_S.pick[glob])} of {list(SIZES)}; rows: today's prologue + store / two launches us: {' '.join(lines)}; boot {time.time() - t0:.1f} s")


def status():
    return (f"on {PKV_ON and not _S.failed}, bits {dict((_NAME[g], v) for g, v in _S.eq.items())}, serves {dict((_NAME[g], sorted(v)) for g, v in _S.pick.items())}, "
            f"store seen {dict((_NAME[g], v) for g, v in _S.seen.items())}, visits with the store folded {_S.served}, with stock's store {_S.plain}, off {dict((_NAME[g], v) for g, v in _S.off.items())}, failed {_S.failed}")
