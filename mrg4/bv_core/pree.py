import os
import threading
import time
import torch
from bv_core import gbench, levlog

# PREE (r4s5, D1 S5): the local attention's prologue for plain extends of up to 576 rows, with the k / v conv-cache update
# and the mamba-track copies done inside the same launch (the last of a request's first rows, the only readers of its
# old cache rows, writes them after their reads; requests without rows copy their track in extra blocks). It replaces
# the prologue launch plus the paired cache-update launch. Every output, both caches included, is checked bit-equal to
# the stock launches at boot (eager and graph replay) and the verdict is agreed by every rank.
PREE_ON = True
HEADS, KV_HEADS, DIM, DREL, WIDTH = 12, 4, 128, 16, 4
BANDS = ((128, 96), (320, 288), (576, 576))
CHECK_LENS = ((5, 40, 2, 0, 1, 16), (64,), (1, 2, 3, 250), (300,), (2, 573), (0, 9), (8, 0, 0, 3))
MIN_GAIN = 1.02
COUNTERS = 4096
_CUH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pre_e.cuh")
_TYPES = {torch.float32: "float", torch.bfloat16: "__nv_bfloat16"}
# r4w4h: captured-shape extends whose last request has 1 or 2 rows, with padding rows mapped to it (si = B - 1)
PAD_CASES = (((40, 1), 7), ((40, 2), 6), ((9, 30, 1), 8), ((61, 2), 1), ((1,), 7), ((2,), 6), ((500, 1), 75), ((573, 2), 1), ((300, 200, 1), 75), ((3, 0, 0), 5), ((40, 1, 0, 0), 8))


class _S:
    ok = None
    eq = False
    why = ""
    take = {}
    mods = {}
    thread = None
    cnt = None
    fns = None
    served = 0
    later = None
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_pree] {msg}", flush=True)


def _load(wt, st):
    from sglang.kernels.jit.utils import load_jit
    args = f"{HEADS}, {KV_HEADS}, {WIDTH}, {_TYPES[wt]}, {_TYPES[st]}"
    try:
        _S.mods[(wt, st)] = load_jit("bv_pree", args.replace(", ", "x") + "e8", cuda_files=[_CUH], cuda_wrappers=[("run", f"bv_pree::run<{args}>")])
    except Exception as exc:
        _S.mods[(wt, st)] = exc


def prebuild():
    if _S.thread is not None or not PREE_ON or not torch.cuda.is_available():
        return
    _S.thread = threading.Thread(target=_load, args=(torch.bfloat16, torch.bfloat16), daemon=True, name="bv_pree_build")
    _S.thread.start()


def _module(wt, st):
    if _S.thread is not None:
        _S.thread.join()
    if (wt, st) not in _S.mods:
        _load(wt, st)
    if isinstance(_S.mods[(wt, st)], Exception):
        raise _S.mods[(wt, st)]
    return _S.mods[(wt, st)]


def _band(rows):
    return next((i for i, (top, _) in enumerate(BANDS) if rows <= top), None)


def _i64(t):
    if t is None or t.dtype is torch.int64:
        return t
    from bv_core import sci
    return sci._as(t, torch.int64) if t.dtype in (torch.int32, torch.int16, torch.uint8) else None


def _fits(rows, md, upd, track):
    n = md["safe_idx"].shape[0]
    return (0 < rows <= BANDS[-1][0] and md["cache_mask"].numel() == n and md["cu"].shape[0] == n + 1 and md["si"].numel() >= rows and n <= COUNTERS
            and tuple(t.dtype for t in upd) == (torch.int32, torch.bool, torch.int32) and all(t.is_contiguous() for t in upd)
            and upd[0].shape[0] == n and upd[1].shape[0] == n and upd[2].shape[0] == n + 1
            and (track is None or (track[0].dtype is torch.int64 and track[0].dim() == 2 and tuple(track[0].shape) == (n, WIDTH - 1) and track[1].dtype is torch.bool
                                   and track[1].shape[0] == n and track[2].dtype is torch.int64 and track[2].shape[0] == n)))


def launch(mod, q, k, v, r, kw, vw, kc, vc, md, qs, rs, qk_threshold, rel_threshold, clip_eps, norm_eps, upd, track, outs=None):
    t, new = q.shape[0], lambda *s: torch.empty(s, dtype=torch.bfloat16, device=q.device)
    oq, okk, ov, orr = outs or (new(t, HEADS, DIM), new(t, KV_HEADS, DIM), new(t, KV_HEADS, DIM), new(t, HEADS, DREL))
    ci, has, qsl = upd
    idx, tmask, dst = track if track is not None else (None, None, None)
    p = lambda x: 0 if x is None else x.data_ptr()
    mod.run(q, k.data_ptr(), v.data_ptr(), r.data_ptr(), q.stride(0), kw.data_ptr(), vw.data_ptr(), kw.stride(0), kw.stride(1), 0, 0, 0, kc.data_ptr(), vc.data_ptr(), kc.stride(0), kc.stride(1),
            md["safe_idx"].data_ptr(), md["cache_mask"].data_ptr(), 0, 0, md["cu"].data_ptr(), md["si"].data_ptr(), 0, qs.data_ptr(), rs.data_ptr(), 0,
            oq.data_ptr(), okk.data_ptr(), ov.data_ptr(), orr.data_ptr(), 0, 0, 0, 0, 0, t, float(qk_threshold), float(rel_threshold), float(clip_eps), float(norm_eps), 0.0, 0.0, 0, -1, 0.0,
            ci.data_ptr(), has.data_ptr(), qsl.data_ptr(), 0 if idx is None else ci.shape[0], p(idx), 0 if idx is None else idx.stride(0), 0 if idx is None else idx.stride(1), p(tmask), p(dst),
            0 if dst is None else dst.stride(0), _S.cnt.data_ptr())
    return oq, okk, ov, orr


def _same_state(a, b):
    same = lambda x, y: x is y or (x is not None and y is not None and x.data_ptr() == y.data_ptr() and x.shape == y.shape and x.dtype is y.dtype and x.stride() == y.stride())
    return all(same(x, y) for x, y in ((a.cache_indices, b.cache_indices), (a.has_initial_state, b.has_initial_state), (a.query_start_loc, b.query_start_loc),
                                       (a.track_conv_indices, b.track_conv_indices), (a.track_cache_indices, b.track_cache_indices)))


def take(module, forward_batch, meta, q, k, v, r, kw, vw, kc, vc, md, qs, rs, qt, rt, ce, ne):
    """serves the prologue and both cache updates in one launch, or returns None (nothing launched) for today's path."""
    rows = q.shape[0]
    arm = levlog.arm("PREE")
    on = PREE_ON and _S.cnt is not None and arm is not False and ((_S.ok is True and _band(rows) in _S.take) or (arm is True and _S.eq and _band(rows) is not None))
    if not on:
        levlog.count("PREE", False)
        return None
    try:
        track = None
        if meta.track_conv_indices is not None:
            track = (_i64(meta.track_conv_indices), forward_batch.mamba_track_mask, _i64(meta.track_cache_indices))
        upd = (meta.cache_indices, meta.has_initial_state, meta.query_start_loc)
        fits = (track is None or all(t is not None for t in track)) and _fits(rows, md, upd, track) and _same_state(meta, module.v_sconv._conv_state(forward_batch))
        if fits:
            from bv_core import sst
            sst.flush()
            outs = launch((_module(kw.dtype, qs.dtype)), q, k, v, r, kw, vw, kc, vc, md, qs, rs, qt, rt, ce, ne, upd, track)
    except Exception as exc:
        say(f"a call took today's launches: {type(exc).__name__}: {str(exc)[:160]}")
        fits = False
    levlog.count("PREE", fits)
    if not fits:
        return None
    _S.served += 1
    return outs


def _originals():
    """the stock functions as imported (captured at boot, outside any launch-time routing)."""
    from sglang.srt.models.inkling_common import sconv as sm
    from sglang.srt.models.inkling_common.kernels.sconv import update_sconv_cache
    return sm.fused_gather_scatter_to_sconv_cache, update_sconv_cache


def _case(module, lens, device, gen, tracked, alias=False, pad=0):
    b, real, slots = len(lens), sum(lens), 48
    rows = real + pad
    ci = torch.tensor([1 + 2 * i if i % 5 != 3 else -1 for i in range(b)], dtype=torch.int32, device=device)
    md = {"safe_idx": torch.where(ci >= 0, ci, torch.zeros_like(ci)).to(torch.int64), "cache_mask": ((torch.rand(b, generator=gen, device=device) < 0.8) & (ci >= 0)).view(b, 1, 1),
          "cu": torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], dtype=torch.int64, device=device),
          "si": torch.cat([torch.repeat_interleave(torch.arange(b, device=device), torch.tensor(lens, device=device)),
                          torch.full((pad,), b - 1, device=device, dtype=torch.int64)]).to(torch.int32)}
    upd = (ci, torch.rand(b, generator=gen, device=device) < 0.7, md["cu"].to(torch.int32))
    track = None
    if tracked:
        idx = (torch.rand((b, WIDTH - 1), generator=gen, device=device) * real).to(torch.int64).clamp(max=real - 1)
        dst = torch.arange(b, dtype=torch.int64, device=device) * 2 + 2
        if alias:  # every other request's track slot is its working slot (SST's order: the track copy, then the update)
            dst = torch.where((torch.arange(b, device=device) % 2 == 0) & (ci >= 0), ci.to(torch.int64), dst)
        track = (idx, torch.rand(b, generator=gen, device=device) < 0.6 if not alias else torch.ones(b, dtype=torch.bool, device=device), dst)
    n = HEADS * DIM + 2 * KV_HEADS * DIM + HEADS * DREL
    p = (torch.randn((rows, n + 1552), generator=gen, device=device) * torch.exp(torch.rand((rows, 1), generator=gen, device=device) * 4 - 2)).to(torch.bfloat16)
    a, bb, c = HEADS * DIM, HEADS * DIM + KV_HEADS * DIM, HEADS * DIM + 2 * KV_HEADS * DIM
    caches = [(torch.randn((slots, WIDTH - 1, KV_HEADS * DIM), generator=gen, device=device) * 2).to(torch.bfloat16) for _ in range(2)]
    return {"x": (p[:, :a], p[:, a:bb], p[:, bb:c], p[:, c:n]), "caches0": caches, "md": md, "upd": upd, "track": track, "rows": rows}


def _stock(module, c, kc, vc):
    """the stock module's extend launches in its order: track copies, prologue, cache updates."""
    from bv_core import pre
    gather, update = _S.fns or _originals()
    q, k, v, r = c["x"]
    if c["track"] is not None:
        for x, cache in ((k, kc), (v, vc)):
            gather(hidden_states=x, sconv_cache=cache, track_conv_indices=c["track"][0], mask=c["track"][1], dst_indices=c["track"][2])
    outs = pre._stock(module, c["x"], [kc, vc], c["md"])
    for x, cache in ((k, kc), (v, vc)):
        update(x=x, sconv_cache=cache, cache_indices=c["upd"][0], has_initial_state=c["upd"][1], query_start_loc=c["upd"][2])
    return outs


def _today(module, c, kc, vc):
    """today's launches: the m1 prologue, then SST's paired update (track copies included)."""
    from bv_core import pre, sst
    kw, vw, qs, rs, qt, rt, ce, ne = pre._params(module)
    q, k, v, r = c["x"]
    outs = pre.launch(("m1", pre._module("m1", kw.dtype, qs.dtype)), q, k, v, r, kw, vw, kc, vc, c["md"], qs, rs, qt, rt, ce, ne)
    ci, has, qsl = c["upd"]
    sst.launch((k, kc, ci, has, qsl, c["track"]), (v, vc))
    return outs


def _fused(module, c, kc, vc):
    from bv_core import pre
    kw, vw, qs, rs, qt, rt, ce, ne = pre._params(module)
    return launch(_module(kw.dtype, qs.dtype), *c["x"], kw, vw, kc, vc, c["md"], qs, rs, qt, rt, ce, ne, c["upd"], c["track"])


def _outputs(module, c, fn, graph=False):
    kc, vc = (t.clone() for t in c["caches0"])
    if not graph:
        return (*fn(module, c, kc, vc), kc, vc)
    device = kc.device
    from bv_core import gbench as _gb  # r4st: the device's one check stream
    s = _gb.stream(device)
    s.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(s):
        fn(module, c, kc, vc)
        s.synchronize()
        g = torch.cuda.CUDAGraph()
        g.capture_begin(capture_error_mode="thread_local")
        try:
            outs = fn(module, c, kc, vc)
        finally:
            g.capture_end()
        for _ in range(2):
            kc.copy_(c["caches0"][0])
            vc.copy_(c["caches0"][1])
            for o in outs:
                o.view(torch.int16).fill_(-1)
            g.replay()
        s.synchronize()
    torch.cuda.current_stream(device).wait_stream(s)
    g.reset()
    return (*outs, kc, vc)


def _differs(a, b, real=None):
    if real is not None:  # r4w4h: padded cases compare the real rows' outputs and both whole caches
        a, b = [x[:real] for x in a[:4]] + list(a[4:]), [x[:real] for x in b[:4]] + list(b[4:])
    return ", ".join(name for name, x, y in zip(("q", "k", "v", "rel", "k cache", "v cache"), a, b)
                     if not (x.shape == y.shape and x.dtype == y.dtype and torch.equal(x.contiguous().view(torch.int16), y.contiguous().view(torch.int16))))


def check(module, device):
    from bv_core import pre, sst
    if pre._S.ok is not True or not pre.eligible(module):
        return False, "PRE is off or the module is not PRE's"
    if sst._S.ok is not True:
        return False, "SST is off (today's paired update not in use)"
    kw, vw, qs, rs, qt, rt, ce, ne = pre._params(module)
    _module(kw.dtype, qs.dtype)
    gen, n = torch.Generator(device=device).manual_seed(5311), 0
    for lens in CHECK_LENS:
        for tracked in (False, True):
            c = _case(module, lens, device, gen, tracked)
            if not pre.fits(*c["x"], kw, vw, *c["caches0"], c["md"], qs, rs) or not _fits(c["rows"], c["md"], c["upd"], c["track"]):
                raise ValueError(f"lengths {lens}: the case is not laid out as read")
            want = _outputs(module, c, _stock)
            for tag, a, b in (("today", want, _outputs(module, c, _today)), ("eager", want, _outputs(module, c, _fused)), ("repeat", want, _outputs(module, c, _fused)),
                              ("graph", want, _outputs(module, c, _fused, True))):
                bad = _differs(a, b)
                if bad:
                    return False, f"lengths {lens}, track {tracked}, {tag}: {bad} differ"
                n += 1
            del c, want
        c = _case(module, lens, device, gen, True, alias=True)
        want = _outputs(module, c, _today)
        for tag, b in (("alias eager", _outputs(module, c, _fused)), ("alias graph", _outputs(module, c, _fused, True))):
            bad = _differs(want, b)
            if bad:
                return False, f"lengths {lens}, {tag}: {bad} differ from today's"
            n += 1
        del c, want
    for lens, pad in PAD_CASES:  # r4w4h: the padding rows of a captured extend map to its last request
        for tracked in (False, True):
            c = _case(module, lens, device, gen, tracked, pad=pad)
            if not pre.fits(*c["x"], kw, vw, *c["caches0"], c["md"], qs, rs) or not _fits(c["rows"], c["md"], c["upd"], c["track"]):
                raise ValueError(f"padded lengths {lens} + {pad}: the case is not laid out as read")
            real = sum(lens)
            if int(_S.cnt.abs().sum()) != 0:
                return False, "the counters are not at zero before the padded cases"
            want = _outputs(module, c, _stock)
            for tag, fn, graph in (("eager", _fused, False), ("repeat", _fused, False), ("graph", _fused, True)):
                bad = _differs(want, _outputs(module, c, fn, graph), real)
                if bad:
                    return False, f"padded lengths {lens} + {pad}, track {tracked}, {tag}: {bad} differ"
                if int(_S.cnt.abs().sum()) != 0:
                    return False, f"padded lengths {lens} + {pad}, track {tracked}, {tag}: the counters are not back at zero"
                n += 1
            del c, want
    if int(_S.cnt.abs().sum()) != 0:
        return False, "the counters are not back at zero"
    return True, f"{n} comparisons bit-identical (q, k, v, rel, both conv caches)"


def _timed(module, rows, device):
    def make():
        c = _case(module, (1, 2, rows - 3), device, torch.Generator(device=device).manual_seed(rows), False)
        kc, vc = (t.clone() for t in c["caches0"])
        return (lambda: _today(module, c, kc, vc)), (lambda: _fused(module, c, kc, vc))
    return make


def prepare(module, agree, capturing):
    """once, on the first local attention module PRE prepared (every rank reaches the same module)."""
    from bv_core import pre
    from bv_core.ovl import agreed
    if _S.ok is not None or capturing() or not bool(module.is_local) or not pre.eligible(module):
        return
    from bv_core import sst
    if sst.SST_ON and sst._S.ok is None:
        # r4f1c: SST prepares later (lpn._prepare_ovl) and the check compares with SST's paired update: wait for its verdict
        if _S.later is None:
            _S.later = (module, agree, capturing)
        return
    t0 = time.time()
    ok, why = False, "off"
    device = torch.device("cuda", torch.cuda.current_device())
    try:
        if PREE_ON:
            if _S.fns is None:
                _S.fns = _originals()
            if _S.cnt is None:
                _S.cnt = torch.zeros(COUNTERS, dtype=torch.int32, device=device)
            ok, why = check(module, device)
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
    _S.eq = bool(ok)
    _S.ok, _S.why = agreed(ok, why, agree, device)
    levlog.line("PREE", "verdict", ok=bool(_S.ok), bits=_S.eq, why=_S.why)
    lines = []
    if _S.ok:
        cases = [((b,), _timed(module, rows, device)) for b, (_, rows) in enumerate(BANDS)]
        took, lines, _ = gbench.choose(cases, agree, device, min_gain=MIN_GAIN, lever="PREE")
        _S.take = {key[0]: True for key in took}
    say(f"PREE {'ON' if _S.ok and _S.take else 'OFF (today launches)'}: {_S.why}; takes bands {sorted(_S.take)} of {[r for _, r in BANDS]} today / one us: {' '.join(lines)}; boot {time.time() - t0:.1f} s")


def after_sst():
    """r4f1c: lpn._prepare_ovl, right after sst.prepare (every rank at the same point): PREE's prepare, with SST's verdict."""
    if _S.later is None or _S.ok is not None:
        return
    module, agree, capturing = _S.later
    _S.later = None
    prepare(module, agree, capturing)


def status():
    return f"on {_S.ok is True and bool(_S.take)} {_S.why}, takes {sorted(_S.take)}, served {_S.served}"
