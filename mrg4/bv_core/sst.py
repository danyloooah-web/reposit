import contextlib
import torch
import triton
import triton.language as tl
from bv_core import gbench, levlog

SST_ON = True
MAX_ROWS = 16383
W1 = 3
MIN_GAIN, REPEATS = 1.1, 6
INTERPRET = False


class _S:
    ok = None
    eq = False
    why = ""
    served = 0
    tracks = []
    pending = None
    stock = None
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_sst] {msg}", flush=True)


@triton.jit
def _row(X, Old0, Old1, Old2, w, qlen, end, has, XS, cols, ok):
    if qlen >= 3 - w:
        v = tl.load(X + (end - 3 + w).to(tl.int64) * XS + cols, ok, other=0.0)
    else:
        src = w + qlen
        v = tl.where(src == 1, Old1, tl.where(src == 2, Old2, Old0))
        v = tl.where(has, v, tl.zeros_like(v))
    return v


@triton.jit
def _sst(XA, CA, XB, CB, Track, Mask, Dst, Ci, Has, Qsl, XSA, CSA, CWA, XSB, CSB, CWB, TSB, TSW, DSB, D, TWO: tl.constexpr, TRACK: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ok = cols < D
    if TRACK:
        if tl.load(Mask + b).to(tl.int32) != 0:
            dst = tl.load(Dst + b * DSB).to(tl.int64)
            for w in tl.static_range(3):
                t = tl.load(Track + b * TSB + w * TSW).to(tl.int64)
                tl.store(CA + dst * CSA + w * CWA + cols, tl.load(XA + t * XSA + cols, ok, other=0.0), ok)
                if TWO:
                    tl.store(CB + dst * CSB + w * CWB + cols, tl.load(XB + t * XSB + cols, ok, other=0.0), ok)
    ci = tl.load(Ci + b)
    end = tl.load(Qsl + b + 1)
    qlen = end - tl.load(Qsl + b)
    if (ci != -1) & (qlen > 0):
        has = tl.load(Has + b).to(tl.int32) != 0
        slot = CA + ci.to(tl.int64) * CSA + cols
        o0 = tl.load(slot, ok, other=0.0)
        o1 = tl.load(slot + CWA, ok, other=0.0)
        o2 = tl.load(slot + 2 * CWA, ok, other=0.0)
        n0 = _row(XA, o0, o1, o2, 0, qlen, end, has, XSA, cols, ok)
        n1 = _row(XA, o0, o1, o2, 1, qlen, end, has, XSA, cols, ok)
        n2 = _row(XA, o0, o1, o2, 2, qlen, end, has, XSA, cols, ok)
        tl.store(slot, n0, ok)
        tl.store(slot + CWA, n1, ok)
        tl.store(slot + 2 * CWA, n2, ok)
        if TWO:
            slot = CB + ci.to(tl.int64) * CSB + cols
            o0 = tl.load(slot, ok, other=0.0)
            o1 = tl.load(slot + CWB, ok, other=0.0)
            o2 = tl.load(slot + 2 * CWB, ok, other=0.0)
            n0 = _row(XB, o0, o1, o2, 0, qlen, end, has, XSB, cols, ok)
            n1 = _row(XB, o0, o1, o2, 1, qlen, end, has, XSB, cols, ok)
            n2 = _row(XB, o0, o1, o2, 2, qlen, end, has, XSB, cols, ok)
            tl.store(slot, n0, ok)
            tl.store(slot + CWB, n1, ok)
            tl.store(slot + 2 * CWB, n2, ok)


def launch(a, b=None):
    x, cache, ci, has, qsl, track = a
    y, dest = (x, cache) if b is None else b[:2]
    idx, mask, dst = (qsl, has, ci) if track is None else track
    rows, width = ci.shape[0], x.shape[1]
    block = min(triton.next_power_of_2(width), 512)
    _sst[(rows, triton.cdiv(width, block))](
        x, cache, y, dest, idx, mask, dst, ci, has, qsl, x.stride(0), cache.stride(0), cache.stride(1), y.stride(0), dest.stride(0), dest.stride(1),
        0 if track is None else idx.stride(0), 0 if track is None else idx.stride(1), 0 if track is None else dst.stride(0), width, b is not None, track is not None, block, num_warps=4)


def _fits(x, cache):
    return (x.dim() == 2 and x.dtype == torch.bfloat16 and cache.dtype == torch.bfloat16 and x.shape[1] == cache.shape[2] and x.shape[1] % 2 == 0 and x.stride(1) == 1 and cache.dim() == 3 and cache.shape[1] == W1
            and cache.stride(2) == 1 and x.shape[0] <= MAX_ROWS)


def _same(a, b):
    return a is b or (a is not None and b is not None and a.data_ptr() == b.data_ptr() and a.shape == b.shape and a.dtype is b.dtype)


def _pair(a, b):
    ta, tb = a[5] or (None,) * 3, b[5] or (None,) * 3
    return a[0].shape == b[0].shape and all(_same(p, q) for p, q in zip((*a[2:5], *ta), (*b[2:5], *tb)))


def flush():
    if _S.pending is not None:
        job, _S.pending = _S.pending, None
        launch(job)


def _arm():
    arm = levlog.arm("SST")
    return arm is not False and (_S.ok is True or (arm is True and _S.eq))


def _gather_scatter(hidden_states, sconv_cache, track_conv_indices, mask, dst_indices):
    on = _arm() and _fits(hidden_states, sconv_cache) and mask.shape[0] == track_conv_indices.shape[0] == dst_indices.shape[0] and track_conv_indices.shape[1] == W1
    levlog.count("SST", on)
    if on:
        _S.tracks.append((hidden_states, sconv_cache, track_conv_indices, mask, dst_indices))
        return None
    return _S.stock[0](hidden_states=hidden_states, sconv_cache=sconv_cache, track_conv_indices=track_conv_indices, mask=mask, dst_indices=dst_indices)


def _take_track(x, cache):
    for i, t in enumerate(_S.tracks):
        if t[0] is x and _same(t[1], cache):
            return _S.tracks.pop(i)[2:]
    return None


def _update(x, sconv_cache, cache_indices, has_initial_state, query_start_loc):
    track = _take_track(x, sconv_cache)
    rows = cache_indices.shape[0]
    if (not (_arm() and _fits(x, sconv_cache)) or cache_indices.dtype != torch.int32 or query_start_loc.dtype != torch.int32 or query_start_loc.shape[0] != rows + 1 or has_initial_state.shape[0] != rows
            or (track is not None and track[1].shape[0] != rows)):
        flush()
        if track is not None:
            _S.stock[0](hidden_states=x, sconv_cache=sconv_cache, track_conv_indices=track[0], mask=track[1], dst_indices=track[2])
        return _S.stock[1](x=x, sconv_cache=sconv_cache, cache_indices=cache_indices, has_initial_state=has_initial_state, query_start_loc=query_start_loc)
    job = (x, sconv_cache, cache_indices, has_initial_state, query_start_loc, track)
    _S.served += 1
    if _S.pending is not None and _pair(_S.pending, job):
        first, _S.pending = _S.pending, None
        launch(first, job)
    elif x.shape[1] != 2304:
        flush()
        _S.pending = job
    else:
        flush()
        launch(job)
    return None


def _modules():
    try:
        from sglang.srt.models.inkling_common import inkling2_sconv, sconv
    except Exception:
        return None
    return (sconv, inkling2_sconv) if hasattr(sconv, "fused_gather_scatter_to_sconv_cache") and hasattr(inkling2_sconv, "update_sconv_cache") else None


@contextlib.contextmanager
def routed(prefill, rows):
    m = _modules() if SST_ON and prefill and rows <= MAX_ROWS and (_S.ok is True or (levlog.AB_ON and _S.eq)) else None
    if m is None or m[0].fused_gather_scatter_to_sconv_cache is _gather_scatter:
        yield
        return
    saved = _S.stock = (m[0].fused_gather_scatter_to_sconv_cache, m[1].update_sconv_cache)
    m[0].fused_gather_scatter_to_sconv_cache, m[1].update_sconv_cache = _gather_scatter, _update
    try:
        yield
    finally:
        try:
            flush()
            for x, cache, idx, mask, dst in _S.tracks:
                saved[0](hidden_states=x, sconv_cache=cache, track_conv_indices=idx, mask=mask, dst_indices=dst)
        finally:
            _S.tracks.clear()
            _S.pending = None
            m[0].fused_gather_scatter_to_sconv_cache, m[1].update_sconv_cache = saved


def prepare(device, capturing):
    if _S.ok is not None or not SST_ON or capturing():
        return
    ok, why, times = False, "", []
    try:
        m = _modules()
        if m is None:
            raise ValueError("the convolution modules are not the ones read")
        gs, up = m[0].fused_gather_scatter_to_sconv_cache, m[1].update_sconv_cache
        g = torch.Generator(device=device).manual_seed(541)
        for width in (512, 2304):
            for lens in ((300,), (1, 2, 3, 5, 0, 40), (2,), (64, 1)):
                total, n = sum(lens), len(lens)
                qsl = torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], dtype=torch.int32, device=device)
                ci = torch.tensor([i if i != 2 else -1 for i in range(n)], dtype=torch.int32, device=device)
                has = torch.rand(n, generator=g, device=device) < 0.6
                mask = torch.rand(n, generator=g, device=device) < 0.6
                dst = torch.arange(n, dtype=torch.int64, device=device) + 8
                idx = (torch.rand((n, W1), generator=g, device=device) * max(total, 1)).to(torch.int64).clamp(max=max(total - 1, 0))
                xs = [(torch.randn((total, width), generator=g, device=device)).to(torch.bfloat16) for _ in range(2)]
                base = [(torch.randn((16, W1, width), generator=g, device=device)).to(torch.bfloat16) for _ in range(2)]
                for track in (None, (idx, mask, dst)):
                    want = [c.clone() for c in base]
                    for x, c in zip(xs, want):
                        if track is not None:
                            gs(hidden_states=x, sconv_cache=c, track_conv_indices=idx, mask=mask, dst_indices=dst)
                        up(x=x, sconv_cache=c, cache_indices=ci, has_initial_state=has, query_start_loc=qsl)
                    for _ in range(REPEATS):
                        got = [c.clone() for c in base]
                        launch((xs[0] + 0, got[0], ci, has, qsl, track), (xs[1] + 0, got[1], ci, has, qsl, track))
                        one = base[0].clone()
                        launch((xs[0] + 0, one, ci, has, qsl, track))
                        if not (torch.equal(got[0], want[0]) and torch.equal(got[1], want[1]) and torch.equal(one, want[0])):
                            raise ValueError(f"width {width}, lengths {lens}, track {track is not None}: the state differs from stock's")
        _S.eq = True
        qsl = torch.tensor([0, 448], dtype=torch.int32, device=device)
        ci, dst = torch.zeros(1, dtype=torch.int32, device=device), torch.ones(1, dtype=torch.int64, device=device)
        flags, idx = torch.ones(1, dtype=torch.bool, device=device), torch.zeros((1, W1), dtype=torch.int64, device=device)
        for width, two in ((512, True), (2304, False)):
            x = torch.randn((448, width), device=device).to(torch.bfloat16)
            c = torch.zeros((4, W1, width), dtype=torch.bfloat16, device=device)
            job = (x, c, ci, flags, qsl, (idx, flags, dst))
            def stock():
                for _ in range(2 if two else 1):
                    gs(hidden_states=x, sconv_cache=c, track_conv_indices=idx, mask=flags, dst_indices=dst)
                    up(x=x, sconv_cache=c, cache_indices=ci, has_initial_state=flags, query_start_loc=qsl)
            times.append((width, gbench.graph_us(stock, device), gbench.graph_us(lambda: launch(job, job if two else None), device)))
        ok = all(a >= MIN_GAIN * b for _, a, b in times)
        why = "stock's state; width: stock's launches / one us " + ", ".join(f"{w}: {a:.1f} / {b:.1f}" for w, a, b in times)
        levlog.line("SST", "timing", cases=[[[w], round(a, 2), round(b, 2), a >= MIN_GAIN * b] for w, a, b in times], failed="")
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
    _S.ok, _S.why = ok, why
    levlog.line("SST", "verdict", ok=bool(ok), bits=_S.eq, why=why)
    say(f"SST {'ON' if ok else 'OFF (stock launches)'} up to {MAX_ROWS} rows: {why}")
