import os
import threading
import torch
from bv_core import gbench, levlog

SCN_ON = True
MIN_ROWS, MAX_ROWS = 2048, 32768
SIZES = (2048, 3840, 8192, 16384, 24576, 31744)
BITS_ROWS = (2048, 4099, 16384, 24576)
LAUNCHES = ((256, 4), (512, 4), (128, 4), (512, 8), (256, 8))
MIN_GAIN, REPEATS = 1.03, 3
TAPS = 4
STOCK_ROWS = 2048
LOW_FROM, LOW_LAUNCH, LOW_BITS = (1024, 640, 640), (128, 4), (643, 1027, 2047)
LOW_MIN = min(LOW_FROM)
_CUH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scn.cuh")


class _S:
    mods = {}
    thread = None
    eq = {}
    pick = {}
    low = {}
    served = 0
    said = []


def say(msg):
    if len(_S.said) < 24:
        _S.said.append(msg)
        print(f"[bv_scn] {msg}", flush=True)


def _load():
    from sglang.kernels.jit.utils import load_jit
    for unroll in sorted({u for _, u in LAUNCHES}):
        for epi in (0, 1, 2):
            try:
                _S.mods[(epi, unroll)] = load_jit("bv_scn", f"{epi}x{unroll}", cuda_files=[_CUH], cuda_wrappers=[("run", f"bv_scn::run<{epi}, {unroll}>")])
            except Exception as exc:
                _S.mods[(epi, unroll)] = exc


def prebuild():
    if _S.thread is not None or not SCN_ON or not torch.cuda.is_available():
        return
    _S.thread = threading.Thread(target=_load, daemon=True, name="bv_scn_build")
    _S.thread.start()


def module(epi, unroll):
    m = _S.mods.get((epi, unroll))
    if m is None:
        if _S.thread is None:
            prebuild()
        _S.thread.join()
        m = _S.mods[(epi, unroll)]
    if isinstance(m, Exception):
        raise m
    return m


def ready():
    prebuild()
    return all((e, LOW_LAUNCH[1]) in _S.mods for e in (0, 1, 2))


def _row16(t):
    return t.dtype == torch.bfloat16 and t.stride(-1) == 1 and t.data_ptr() % 16 == 0 and all(s % 8 == 0 for s in t.stride()[:-1])


def fits(args):
    (x, weight, dynamic, cache, idx, mask, cu, si, y, n, sx, sw0, sw1, sc0, sc1, sc2, d, w, head_dim, dyn, residual, scale, bm, bn) = args
    return (not dyn and dynamic is None and w == TAPS and bool(residual) and LOW_MIN <= n <= MAX_ROWS and d % 8 == 0 and x.dim() == 2 and tuple(x.shape) == (n, d) and _row16(x) and sx == x.stride(0)
            and weight.dtype == torch.bfloat16 and weight.dim() == 2 and tuple(weight.shape) == (d, TAPS) and (sw0, sw1) == tuple(weight.stride())
            and cache.dim() == 3 and tuple(cache.shape[1:]) == (TAPS - 1, d) and _row16(cache) and (sc0, sc1, sc2) == tuple(cache.stride()) and sc2 == 1
            and y.dtype == torch.bfloat16 and tuple(y.shape) == (n, d) and y.is_contiguous() and y.data_ptr() % 16 == 0
            and idx.dtype == torch.int64 and mask.dtype == torch.bool and cu.dtype == torch.int64 and all(t.is_contiguous() for t in (idx, mask, cu))
            and cu.numel() >= 2 and idx.numel() == mask.numel() == cu.numel() - 1)


def _rows16(t, y):
    return t.dtype == torch.bfloat16 and tuple(t.shape) == tuple(y.shape) and t.is_contiguous() and t.data_ptr() % 16 == 0


def launch(args, epi, partial, attention, blocks, unroll):
    (x, weight, dynamic, cache, idx, mask, cu, si, y, n, sx, sw0, sw1, sc0, sc1, sc2, d, w, head_dim, dyn, residual, scale, bm, bn) = args
    per = max(4, -(-n // (blocks * 4)) * 4)
    module(epi, unroll).run(x, sx, weight.data_ptr(), sw0, sw1, cache.data_ptr(), sc0, sc1, idx.data_ptr(), mask.data_ptr(), cu.data_ptr(), partial.data_ptr() if epi == 1 else 0,
                            attention.data_ptr() if epi else 0, y.data_ptr(), cu.numel() - 1, n, d, per, float(scale))


def near(rows):
    return min(SIZES, key=lambda s: abs(s - rows))


def serve(args, key, pending):
    small = args[9] < STOCK_ROWS
    if not SCN_ON or not (_S.low if small else _S.eq).get(key) or not fits(args):
        return False, False
    arm, epi = levlog.arm("SCN"), 0
    if pending is not None:
        partial, attention = pending
        epi = 2 if partial is None else 1
        if not _rows16(attention, args[8]) or (partial is not None and not _rows16(partial, args[8])):
            epi = 0
    if small:
        epi = epi if args[9] >= LOW_FROM[epi] else 0
        how = LOW_LAUNCH if arm is not False and args[9] >= LOW_FROM[epi] else None
    else:
        how = None if arm is False else _S.pick.get((key, epi, near(args[9]))) or ((256, 4) if arm is True else None)
    if how is None and epi and arm is not False and not small:
        from bv_core import scf
        if args[9] < scf.SCF_MIN_ROWS:
            epi, how = 0, _S.pick.get((key, 0, near(args[9])))
    levlog.count("SCN", how is not None)
    if how is None:
        return False, False
    launch(args, epi, pending[0] if epi else None, pending[1] if epi else None, *how)
    _S.served += 1
    return True, bool(epi)


def _case(args, T, d, seed, dev, B=None):
    x, weight, dynamic, cache, idx, mask, cu, si, y = args[:9]
    g = torch.Generator(device=dev).manual_seed(930 + seed + T)
    xs = (torch.randn(T, d, device=dev, generator=g) * 3).to(x.dtype)
    slots = max(2, min(8, cache.shape[0]))
    cs = (torch.randn(slots, TAPS - 1, d, device=dev, generator=g) * 3).to(cache.dtype)
    if B is None:
        ends = [0, T]
    else:
        mid = (T - 300) // 2
        lens = [5, 1, 0, mid, 2, 0, T - 300 - 8 - mid, 0]
        ends = [0]
        for n in lens:
            ends.append(ends[-1] + n)
    cus = torch.tensor(ends, dtype=cu.dtype, device=dev)
    nseq = len(ends) - 1
    sis = (torch.searchsorted(cus, torch.arange(T, device=dev), right=True) - 1).clamp(max=nseq - 1).to(si.dtype)
    ids = (torch.arange(1, nseq + 1, device=dev) % slots).to(idx.dtype)
    if B is not None:
        ids[3] = 0
    msk = torch.ones(nseq, dtype=torch.bool, device=dev)
    msk[nseq // 2] = B is None
    att, part = ((torch.randn(T, d, device=dev, generator=g) * 2).to(y.dtype) for _ in range(2))
    tail = args[11:16]
    return (lambda out: (xs, weight, None, cs, ids, msk.view(mask.shape if mask.numel() == nseq else (nseq,)), cus, sis, out, T, xs.stride(0), tail[0], tail[1], *cs.stride(), d, *args[17:24])), att, part


def gate(args, kw, key, stock, today, residual_add):
    import triton
    d, dev, why, cases = args[16], args[0].device, "", []
    _S.eq[key] = False
    try:
        n = 0
        for T in BITS_ROWS:
            for B in (None, 8):
                for seed in (0, 1):
                    make, att, part = _case(args, T, d, seed, dev, B)
                    y = torch.empty((T, d), dtype=args[8].dtype, device=dev)
                    full = make(y)
                    if not fits(full):
                        raise ValueError("the calls are not laid out as read")
                    stock[(triton.cdiv(T, full[22]), triton.cdiv(d, full[23]))](*full, **kw)
                    want = {0: y, 1: residual_add(part, att, y), 2: att + y}
                    for epi in (0, 1, 2):
                        for blocks, unroll in LAUNCHES:
                            for _ in range(REPEATS):
                                out = torch.full_like(y, float("nan"))
                                launch(make(out), epi, part, att, blocks, unroll)
                                if not torch.equal(out.view(torch.int16), want[epi].view(torch.int16)):
                                    raise ValueError(f"{T} rows, {B or 1} sequences, epilogue {epi}, launch {blocks, unroll}: {int((out.view(torch.int16) != want[epi].view(torch.int16)).sum())} values differ from stock's")
                        n += 1
                    del y, full, want, out, att, part, make
        _S.eq[key] = True
        for T in SIZES:
            make, att, part = _case(args, T, d, 7, dev)
            y = torch.empty((T, d), dtype=args[8].dtype, device=dev)
            full = make(y)
            for epi in (0, 1, 2) if d > 1024 else (0,):
                a = gbench.graph_us(lambda: today(full, epi, part if epi == 1 else None, att), dev)
                t = {how: gbench.graph_us(lambda: launch(full, epi, part, att, *how), dev) for how in LAUNCHES}
                best = min(t, key=t.get)
                if a >= MIN_GAIN * t[best]:
                    _S.pick[(key, epi, T)] = best
                cases.append([[d, T, epi, *best], round(a, 1), round(t[best], 1), (key, epi, T) in _S.pick])
            del y, full, att, part, make
            gbench._empty()
        why = f"width {d}: {n} calls equal to stock's; [rows, epilogue, launch] today / one launch us " + ", ".join(f"{c[0][1:]} {c[1]} / {c[2]}{'+' if c[3] else '-'}" for c in cases)
        levlog.line("SCN", "timing", cases=cases, failed="")
    except Exception as exc:
        _S.eq[key] = False
        for k in [k for k in _S.pick if k[0] == key]:
            del _S.pick[k]
        why = f"width {d}: {type(exc).__name__}: {str(exc)[:240]}"
    ok = _S.eq[key] and any(k[0] == key for k in _S.pick)
    levlog.line("SCN", "verdict", ok=bool(ok), bits=bool(_S.eq[key]), why=why)
    say(f"SCN {'ON' if ok else 'OFF (the kernels of before)'}: {why}")


def low(args, key, conv, residual_add):
    d, dev, n, why = args[16], args[0].device, 0, ""
    _S.low[key] = False
    try:
        for T in LOW_BITS:
            for B in (None, 8):
                make, att, part = _case(args, T, d, 3, dev, B)
                y = torch.empty((T, d), dtype=args[8].dtype, device=dev)
                conv(make(y))
                want = {0: y, 1: residual_add(part, att, y), 2: att + y}
                for epi in (0, 1, 2) if d > 1024 else (0,):
                    out = torch.full_like(y, float("nan"))
                    launch(make(out), epi, part, att, *LOW_LAUNCH)
                    n += 1
                    if not torch.equal(out.view(torch.int16), want[epi].view(torch.int16)):
                        raise ValueError(f"{T} rows, {B or 1} sequences, epilogue {epi}: {int((out.view(torch.int16) != want[epi].view(torch.int16)).sum())} values differ")
        _S.low[key] = True
        why = f"width {d}: {n} calls below {STOCK_ROWS} rows equal to stock's CUDA kernel (and its residual add)"
    except Exception as exc:
        why = f"width {d} below {STOCK_ROWS} rows: {type(exc).__name__}: {str(exc)[:200]}"
    levlog.line("SCN", "low", ok=_S.low[key], why=why)
    say(f"SCN below {STOCK_ROWS} rows {'ON' if _S.low[key] else 'OFF'}: {why}")


def epi_rows(otherwise):
    return LOW_FROM[1] if SCN_ON and any(_S.low.values()) else MIN_ROWS if SCN_ON and any(e for _, e, _ in _S.pick) else otherwise


def status():
    return f"bits {_S.eq and all(_S.eq.values())}, below {STOCK_ROWS} {_S.low}, sizes served {[(k[0], e, t, how) for (k, e, t), how in sorted(_S.pick.items(), key=lambda x: (x[0][0][0], x[0][1], x[0][2]))]}, calls {_S.served}"
