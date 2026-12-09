import os
import threading
import time
import torch
from bv_core import gbench, levlog

AXC_ON = True
WIDTH, TAPS, QLEN = 2304, 4, 8
SCALE = (TAPS + 1) ** -0.5
LAYOUTS = tuple((n, add, 0) for n in (2, 3, 4, 5) for add in (False, True)) + tuple((n, add, 2) for n in (3, 4) for add in (False, True))
BANDS = ((128, 64), (512, 256))
CHECK_ROWS = (8, 56, 64, 256)
MIN_GAIN = 1.0
_HERE = os.path.dirname(os.path.abspath(__file__))
_CUH, _ARX = os.path.join(_HERE, "axc.cuh"), os.path.join(_HERE, "arx.cuh")


class _S:
    ok = None
    why = ""
    take = {}
    mods = {}
    threads = []
    pending = None
    seen = set()
    rows = set()
    served = 0
    flushed = 0
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_axc] {msg}", flush=True)


def _load(layout):
    from sglang.kernels.jit.utils import load_jit
    n, add, mode = layout
    args = f"{n}, 1, {str(add).lower()}, {mode}, 1, 0"
    try:
        _S.mods[layout] = load_jit("bv_axc", args.replace(", ", "x"), cuda_files=[_ARX, _CUH], cuda_wrappers=[("run", f"bv_axc::run<{args}>")])
    except Exception as exc:
        _S.mods[layout] = exc


def prebuild():
    if _S.threads or not AXC_ON or not torch.cuda.is_available():
        return
    for layout in LAYOUTS:
        t = threading.Thread(target=_load, args=(layout,), daemon=True, name="bv_axc_build")
        t.start()
        _S.threads.append(t)


def module(layout):
    m = _S.mods.get(layout)
    if m is None:
        prebuild()
        for t in _S.threads:
            t.join()
        if layout not in _S.mods:
            _load(layout)
        m = _S.mods[layout]
    if isinstance(m, Exception):
        raise m
    return m


def _capturing():
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _band(rows):
    return next((i for i, (top, _) in enumerate(BANDS) if rows <= top), None)


class Conv:
    __slots__ = ("x", "w", "cache", "window", "meta", "g")

    def __init__(self, x, w, cache, window, meta):
        self.x, self.w, self.cache, self.window, self.meta = x, w, cache, window, meta
        self.g = torch.empty_like(x, memory_format=torch.contiguous_format)


def _fits(x, w, cache, window, meta):
    ints = (meta["safe_idx"], meta["cache_mask"], meta["cu"], meta["si"])
    return (x.dim() == 2 and 0 < x.shape[0] <= BANDS[-1][0] and x.shape[1] == WIDTH and x.dtype is torch.bfloat16 and x.stride(1) == 1 and x.stride(0) % 8 == 0
            and w.dtype is torch.bfloat16 and tuple(w.shape) == (WIDTH, TAPS) and tuple(w.stride()) == (TAPS, 1)
            and cache.dtype is torch.bfloat16 and cache.dim() == 3 and tuple(cache.shape[1:]) == (TAPS - 1, WIDTH) and cache.stride(2) == 1 and cache.stride(0) % 8 == 0 and cache.stride(1) % 8 == 0
            and window.dtype is torch.bfloat16 and window.dim() == 4 and tuple(window.shape[2:]) == (TAPS - 1, WIDTH) and window.stride(3) == 1 and all(s % 8 == 0 for s in window.stride()[:3])
            and all(t.data_ptr() % 16 == 0 for t in (x, w, cache, window))
            and tuple(t.dtype for t in ints) == (torch.int64, torch.bool, torch.int64, torch.int32) and all(t.is_contiguous() for t in ints))


def defer(layer, x, forward_batch, consumer):
    _S.pending = None
    if not (consumer and _S.ok is True and _S.take) or not forward_batch.forward_mode.is_target_verify():
        return None
    try:
        if _capturing() and x.shape[0] not in _S.rows:
            return None
        conv = layer.attn_sconv
        if getattr(conv, "is_dynamic", True):
            return None
        args = (x, conv._weight_2d(), conv._sconv_cache(), conv._intermediate_window(), conv._conv_state(forward_batch).precomputed)
        if not _fits(*args):
            return None
        _S.pending = Conv(*args)
    except Exception as exc:
        say(f"defer: {type(exc).__name__}: {str(exc)[:160]} (stock's conv)")
        return None
    return _S.pending


def flush():
    c = _S.pending
    if c is None:
        return
    _S.pending = None
    _S.flushed += 1
    from sglang.kernels.ops.mamba import inkling2_sconv as sc
    if not sc._cuda_sconv(c.x, c.w, None, c.cache, c.meta, c.g, width=TAPS, head_dim=WIDTH, decode=False, residual=True, scale=SCALE, window=c.window):
        c.g.copy_(sc.short_convolution(c.x, c.w, c.cache, c.meta, window=c.window))


def _launch(layout, c, loaded, q, w, out, normed, rows, eps, neps):
    m = c.meta
    xs = [s.data_ptr() for s in loaded] + [0] * (5 - len(loaded))
    module(layout).run(c.x, *xs, q.data_ptr(), *w, out.data_ptr(), 0 if normed is None else normed.data_ptr(), rows, float(eps), float(neps), c.x.stride(0), c.w.data_ptr(),
                       c.cache.data_ptr(), c.cache.stride(0), c.cache.stride(1), c.window.data_ptr(), *c.window.stride()[:3], m["safe_idx"].data_ptr(), m["cache_mask"].data_ptr(),
                       m["cu"].data_ptr(), m["si"].data_ptr(), 0, 0, c.g.data_ptr(), SCALE)


def take(sources, addend, queries, out, w, normed, eps, neps, mode):
    c = _S.pending
    if c is None:
        return False
    try:
        rows, add = sources[0].shape[0], addend is not None
        layout = (len(sources), add, mode)
        loaded = list(sources) if add else list(sources[:-1])
        capturing = _capturing()
        fits = ((addend is c.g) if add else (sources[-1] is c.g)) and queries.shape[0] == 1 and rows == c.g.shape[0] and (normed is None or normed.shape[0] == 1) \
            and (_band(rows), *layout) in _S.take and (not capturing or (layout, rows) in _S.seen) \
            and all(s.dtype is torch.bfloat16 and s.is_contiguous() and tuple(s.shape) == (rows, WIDTH) and s.data_ptr() % 16 == 0 for s in loaded)
        if fits:
            _launch(layout, c, loaded, queries, w, out, normed, rows, eps, neps)
    except Exception as exc:
        say(f"a call took the two kernels: {type(exc).__name__}: {str(exc)[:160]}")
        fits = False
    if not fits:
        flush()
        return False
    _S.pending = None
    if not capturing:
        _S.seen.add((layout, rows))
        _S.rows.add(rows)
    _S.served += 1
    return True


def _case(layout, rows, w, norm, device, gen, odd):
    n, add, mode = layout
    bs, slots = rows // QLEN, 40
    meta = {"safe_idx": torch.randint(1, slots, (bs,), generator=gen, device=device), "cache_mask": torch.ones((bs, 1, 1), dtype=torch.bool, device=device),
            "cu": torch.arange(bs + 1, device=device) * QLEN, "si": (torch.arange(rows, device=device) // QLEN).to(torch.int32)}
    for i, slot, pooled in ((bs - 1, 0, True), (0, None, False), (1, 0, False)) if odd and bs >= 3 else ():
        if slot is not None:
            meta["safe_idx"][i] = slot
        meta["cache_mask"][i] = pooled
    wide = 256 if odd else 0
    cache = torch.randn((2, slots, TAPS - 1, WIDTH + wide), generator=gen, device=device).to(torch.bfloat16)[1, :, :, :WIDTH]
    x = (torch.randn((rows, WIDTH + wide // 4), generator=gen, device=device) * 3).to(torch.bfloat16)[:, :WIDTH]
    src = [(torch.randn((rows, WIDTH), generator=gen, device=device) * torch.exp(torch.rand((rows, 1), generator=gen, device=device) * 4.787 - 0.693)).to(torch.bfloat16)
           for _ in range(n if add else n - 1)]
    return {"layout": layout, "rows": rows, "x": x, "w": w, "cache": cache, "meta": meta, "src": src, "norm": norm,
            "q": torch.randn((1, WIDTH), generator=gen, device=device) * 0.02, "win0": torch.randn((bs + 2, QLEN, TAPS - 1, WIDTH), generator=gen, device=device).to(torch.bfloat16),
            "normed0": torch.randn((1, rows, 2 * WIDTH), generator=gen, device=device).to(torch.bfloat16) if mode == 2 else None}


def _chain(c, win, normed):
    from bv_core import ard, arn, arx
    from sglang.kernels.ops.mamba import inkling2_sconv as sc
    n, add, mode = c["layout"]
    g = sc.short_convolution(c["x"], c["w"], c["cache"], c["meta"], window=win)
    srcs, addend = (list(c["src"]), g) if add else ([*c["src"], g], None)
    return g, arx.launch(srcs, addend, c["q"], (c["norm"],), arn.EPS) if mode == 0 else arx.ard(srcs, addend, c["q"], normed, 1, ard.EPS)


def _fused(c, win, normed):
    from bv_core import ard, arn
    n, add, mode = c["layout"]
    conv, rows = Conv(c["x"], c["w"], c["cache"], win, c["meta"]), c["rows"]
    out = torch.empty((1, rows, WIDTH), dtype=torch.bfloat16 if mode == 0 else torch.float32, device=conv.g.device)
    w = (c["norm"].weight.data_ptr(),) * 3 if mode == 0 else (0, 0, 0)
    _launch(c["layout"], conv, c["src"], c["q"], w, out, normed, rows, arn.EPS if mode == 0 else ard.EPS, c["norm"].eps if mode == 0 else ard.EPS)
    return conv.g, out


def _outputs(c, fn, graph=False):
    win, normed = c["win0"].clone(), None if c["normed0"] is None else c["normed0"].clone()
    if not graph:
        return (*fn(c, win, normed), win, normed)
    device = win.device
    from bv_core import gbench as _gb  # r4st: the device's one check stream
    s = _gb.stream(device)
    s.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(s):
        fn(c, win, normed)
        s.synchronize()
        g = torch.cuda.CUDAGraph()
        g.capture_begin(capture_error_mode="thread_local")
        try:
            y, out = fn(c, win, normed)
        finally:
            g.capture_end()
        for _ in range(2):
            win.copy_(c["win0"])
            if normed is not None:
                normed.copy_(c["normed0"])
            y.view(torch.int16).fill_(-1)
            out.view(torch.int16).fill_(-1)
            g.replay()
        s.synchronize()
    torch.cuda.current_stream(device).wait_stream(s)
    g.reset()
    return y, out, win, normed


def _differs(a, b):
    bits = lambda t: t.view(torch.int16) if t.element_size() == 2 else t.view(torch.int32)
    return ", ".join(name for name, x, y in zip(("G", "out", "windows", "normed"), a, b)
                     if (x is None) != (y is None) or (x is not None and not (x.shape == y.shape and x.dtype == y.dtype and torch.equal(bits(x), bits(y)))))


def check(layer, device):
    from bv_core import arx
    conv, norm = layer.attn_sconv, layer.mlp_norm
    w = conv._weight_2d()
    if getattr(conv, "is_dynamic", True) or w.dtype is not torch.bfloat16 or tuple(w.shape) != (WIDTH, TAPS) or tuple(w.stride()) != (TAPS, 1) or w.data_ptr() % 16:
        return False, "the layer's conv is not the one fused"
    if norm.weight.dtype is not torch.bfloat16 or norm.weight.data_ptr() % 16:
        return False, "the layer's mlp_norm is not ARX's"
    if arx._S.bad:
        return False, f"ARX off: {arx._S.bad}"
    for layout in LAYOUTS:
        module(layout)
    gen, n = torch.Generator(device=device).manual_seed(146), 0
    for rows in CHECK_ROWS:
        for odd in (False, True):
            for layout in LAYOUTS:
                c = _case(layout, rows, w, norm, device, gen, odd)
                want, got = _outputs(c, _chain), _outputs(c, _fused)
                for tag, a, b in (("eager", want, got), ("repeat", got, _outputs(c, _fused)), ("graph", want, _outputs(c, _fused, True))):
                    bad = _differs(a, b)
                    if bad:
                        return False, f"{rows} rows, {layout}, odd {odd}, {tag}: {bad} differ"
                    n += 1
    return True, f"{n} comparisons bit-identical"


def _timed(layout, rows, w, norm, device):
    def make():
        c = _case(layout, rows, w, norm, device, torch.Generator(device=device).manual_seed(rows), False)
        win, normed = c["win0"].clone(), None if c["normed0"] is None else c["normed0"].clone()
        return (lambda: _chain(c, win, normed)), (lambda: _fused(c, win, normed))
    return make


def prepare(layer, device, agree, capturing, agreed):
    if _S.ok is not None or capturing():
        return
    t0 = time.time()
    ok, why = False, "off"
    try:
        if AXC_ON:
            ok, why = check(layer, device)
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
    _S.ok, _S.why = agreed(ok, why, agree, device)
    levlog.line("AXC", "verdict", ok=bool(_S.ok), bits=bool(_S.ok), why=_S.why)
    lines = []
    if _S.ok:
        w, norm = layer.attn_sconv._weight_2d(), layer.mlp_norm
        cases = [((b, *layout), _timed(layout, rows, w, norm, device)) for b, (_, rows) in enumerate(BANDS) for layout in LAYOUTS]
        took, lines, _ = gbench.choose(cases, agree, device, min_gain=MIN_GAIN, lever="AXC")
        _S.take = dict(took)
    say(f"AXC {'ON' if _S.ok and _S.take else 'OFF (the two kernels)'}: {_S.why}; takes {len(_S.take)} of {len(BANDS) * len(LAYOUTS)} (band, sources, addend, mode)"
        f" two kernels / one us: {' '.join(lines)}; boot {time.time() - t0:.1f} s")


def status():
    return f"on {_S.ok is True and bool(_S.take)} {_S.why}, takes {len(_S.take)}, built {sum(not isinstance(m, Exception) for m in _S.mods.values())} of {len(LAYOUTS)}, served {_S.served}, flushed {_S.flushed}"
