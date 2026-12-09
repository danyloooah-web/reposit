from __future__ import annotations
import contextlib
import threading
import torch
import triton
import triton.language as tl
from bv_core import levlog
from bv_core import scn

FIRST_SCONV = tuple(((4, 1, False, False, True, True, mode), *(torch.bfloat16,) * 5) for mode in (2, 1))
SCF_ON = True
SCF_R = 16
SCF_BN = 512
SCF_WARPS = 1
SCF_MIN_ROWS = 16384
SCF_MIN_GAIN = 1.05
SRF_MIN_GAIN = 1.02
SRF_ON = True


class _S:
    stock = None
    cuda = None
    ok = {}
    served = 0
    passed = 0
    said = []
    epi_ok = {}
    epi_eq = {}
    epi = 0
    builds = []


def prebuild():
    if _S.builds or not torch.cuda.is_available():
        return
    from sglang.kernels.ops.mamba import inkling2_sconv as m
    def build(key):
        try:
            m._sconv_module(*key)
        except Exception:
            pass
    for key in FIRST_SCONV:
        _S.builds.append(threading.Thread(target=build, args=(key,), daemon=True, name="bv_sconv_build"))
        _S.builds[-1].start()


def _say(msg):
    _S.said.append(msg)
    print(f"[bv_scf] {msg}", flush=True)


@triton.jit
def _hist(X, Cache, src, bos, slot, has, cols, ok, SX: tl.constexpr, SC0: tl.constexpr, SC1: tl.constexpr, SC2: tl.constexpr, BN: tl.constexpr):
    v = tl.zeros((BN,), tl.float32)
    if src >= bos:
        v = tl.load(X + src * SX + cols, ok, other=0).to(tl.float32)
    else:
        if has:
            v = tl.load(Cache + slot * SC0 + (src - bos + 3) * SC1 + cols * SC2, ok, other=0).to(tl.float32)
    return v


@triton.jit
def _tap4(p3, p2, p1, cur, w0, w1, w2, w3, RESIDUAL: tl.constexpr, SCALE: tl.constexpr):
    acc = tl.fma(p3, w0, tl.zeros_like(p3))
    acc = tl.fma(p2, w1, acc)
    acc = tl.fma(p1, w2, acc)
    acc = tl.fma(cur, w3, acc)
    if RESIDUAL:
        acc = acc + cur
    return acc * SCALE


@triton.jit
def _finish(y, P, At, at, ok, EPI: tl.constexpr):
    if EPI == 0:
        return y
    b = y.to(tl.bfloat16).to(tl.float32)
    if EPI == 1:
        r = tl.load(P + at, ok, other=0).to(tl.float32)
        r = r + tl.load(At + at, ok, other=0).to(tl.float32)
        return r + b
    return tl.load(At + at, ok, other=0).to(tl.float32) + b


@triton.jit
def _sconv_roll(X, Weight, Cache, Indices, Mask, Cu, Seq, Y, n_rows, SX: tl.constexpr, SW0: tl.constexpr, SW1: tl.constexpr, SC0: tl.constexpr, SC1: tl.constexpr, SC2: tl.constexpr, D: tl.constexpr,
                RESIDUAL: tl.constexpr, SCALE: tl.constexpr, R: tl.constexpr, BN: tl.constexpr, USE_PDL: tl.constexpr = False,
                Partial=None, Attn=None, EPI: tl.constexpr = 0):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    r0 = tl.program_id(0) * R
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    ok = cols < D
    w0 = tl.load(Weight + cols * SW0 + 0 * SW1, ok, other=0).to(X.dtype.element_ty).to(tl.float32)
    w1 = tl.load(Weight + cols * SW0 + 1 * SW1, ok, other=0).to(X.dtype.element_ty).to(tl.float32)
    w2 = tl.load(Weight + cols * SW0 + 2 * SW1, ok, other=0).to(X.dtype.element_ty).to(tl.float32)
    w3 = tl.load(Weight + cols * SW0 + 3 * SW1, ok, other=0).to(X.dtype.element_ty).to(tl.float32)
    end = tl.minimum(r0 + R, n_rows)
    seq = tl.load(Seq + r0)
    bos = tl.load(Cu + seq)
    slot = tl.load(Indices + seq).to(tl.int64)
    has = (tl.load(Mask + seq) != 0) & (slot > 0)
    p1 = _hist(X, Cache, r0 - 1, bos, slot, has, cols, ok, SX, SC0, SC1, SC2, BN)
    p2 = _hist(X, Cache, r0 - 2, bos, slot, has, cols, ok, SX, SC0, SC1, SC2, BN)
    p3 = _hist(X, Cache, r0 - 3, bos, slot, has, cols, ok, SX, SC0, SC1, SC2, BN)
    if (tl.load(Seq + end - 1) == seq) & (end - r0 == R):
        for row4 in range(r0, r0 + R, 4):
            c0 = tl.load(X + row4 * SX + cols, ok, other=0).to(tl.float32)
            c1 = tl.load(X + (row4 + 1) * SX + cols, ok, other=0).to(tl.float32)
            c2 = tl.load(X + (row4 + 2) * SX + cols, ok, other=0).to(tl.float32)
            c3 = tl.load(X + (row4 + 3) * SX + cols, ok, other=0).to(tl.float32)
            y0 = _tap4(p3, p2, p1, c0, w0, w1, w2, w3, RESIDUAL, SCALE)
            y1 = _tap4(p2, p1, c0, c1, w0, w1, w2, w3, RESIDUAL, SCALE)
            y2 = _tap4(p1, c0, c1, c2, w0, w1, w2, w3, RESIDUAL, SCALE)
            y3 = _tap4(c0, c1, c2, c3, w0, w1, w2, w3, RESIDUAL, SCALE)
            tl.store(Y + row4 * D + cols, _finish(y0, Partial, Attn, row4 * D + cols, ok, EPI), ok)
            tl.store(Y + (row4 + 1) * D + cols, _finish(y1, Partial, Attn, (row4 + 1) * D + cols, ok, EPI), ok)
            tl.store(Y + (row4 + 2) * D + cols, _finish(y2, Partial, Attn, (row4 + 2) * D + cols, ok, EPI), ok)
            tl.store(Y + (row4 + 3) * D + cols, _finish(y3, Partial, Attn, (row4 + 3) * D + cols, ok, EPI), ok)
            p3 = c1
            p2 = c2
            p1 = c3
    else:
        rows = r0 + tl.arange(0, R)
        valid = (rows < n_rows)[:, None] & ok[None, :]
        rows = tl.minimum(rows, n_rows - 1)
        seqs = tl.load(Seq + rows)
        boss = tl.load(Cu + seqs)
        slots = tl.load(Indices + seqs).to(tl.int64)
        has_cache = (tl.load(Mask + seqs) != 0) & (slots > 0)
        current = tl.load(X + rows[:, None] * SX + cols[None, :], valid, other=0).to(tl.float32)
        acc = tl.full((R, BN), 0, tl.float32)
        for tap in tl.static_range(4):
            lag = 3 - tap
            src = rows - lag
            from_x = (src >= boss)[:, None]
            value = tl.load(X + src[:, None] * SX + cols[None, :], valid & from_x, other=0).to(tl.float32)
            prefix = tl.load(Cache + slots[:, None] * SC0 + (src - boss + 3)[:, None] * SC1 + cols[None, :] * SC2, valid & ~from_x & has_cache[:, None], other=0).to(tl.float32)
            value = tl.where(from_x, value, prefix)
            weight = tl.load(Weight + cols * SW0 + tap * SW1, ok, other=0).to(X.dtype.element_ty).to(tl.float32)
            acc = tl.fma(value, weight[None, :], acc)
        if RESIDUAL:
            acc = acc + current
        acc = acc * SCALE
        tl.store(Y + rows[:, None] * D + cols[None, :], _finish(acc, Partial, Attn, rows[:, None] * D + cols[None, :], valid, EPI), valid)


class _E:
    pending = None
    done = False


def _take(args):
    y, d = args[8], args[16]
    if _E.pending is not None and SRF_ON and (_S.epi_ok.get(_key(args)) or (_S.epi_eq.get(_key(args)) and levlog.arm("SRF") is True)):
        partial, attn = _E.pending
        if attn.shape == y.shape and attn.dtype == y.dtype and attn.is_contiguous() and (partial is None or (partial.shape == y.shape and partial.dtype == y.dtype and partial.is_contiguous())):
            return (2 if partial is None else 1), (attn if partial is None else partial), attn
    return 0, y, y


def epilogue(module, hidden, positions, forward_batch, partial, attention):
    _E.pending, _E.done = (partial, attention), False
    try:
        out = module(hidden, positions, forward_batch)
        done = _E.done
        levlog.count("SRF", done)
    finally:
        _E.pending = None
        _E.done = False
    if done:
        return out
    if partial is None:
        return attention + out
    from sglang.kernels.ops.elementwise.inkling2_residual_add import residual_add
    return residual_add(partial, attention, out)


def _epi_gate(args, kw, key):
    from sglang.kernels.ops.elementwise.inkling2_residual_add import residual_add
    x, weight, dynamic, cache, idx, mask, cu, si, y, n, sx, sw0, sw1, sc0, sc1, sc2, d, w, head_dim, dyn, residual, scale, bm, bn = args
    dev, T = x.device, 24576
    g = torch.Generator(device=dev).manual_seed(43)
    xs = (torch.randn(T, d, device=dev, generator=g) * 3).to(x.dtype)
    cs = (torch.randn(min(8, cache.shape[0]), 3, d, device=dev, generator=g) * 3).to(cache.dtype)
    lens = torch.tensor([5, 4001, 130, T - 5 - 4001 - 130], device=dev)
    cus = torch.cat([torch.zeros(1, dtype=torch.int64, device=dev), lens.cumsum(0)]).to(cu.dtype)
    sis = torch.repeat_interleave(torch.arange(4, device=dev), lens).to(si.dtype)
    ids = torch.tensor([1, 2, 0, 3], device=dev, dtype=idx.dtype) % cs.shape[0]
    msk = torch.tensor([1, 0, 1, 1], device=dev).to(mask.dtype)
    part = (torch.randn(T, d, device=dev, generator=g) * 2).to(y.dtype)
    att = (torch.randn(T, d, device=dev, generator=g) * 2).to(y.dtype)
    a = torch.empty((T, d), dtype=y.dtype, device=dev)
    full = lambda out: (xs, weight, None, cs, ids, msk, cus, sis, out, T, xs.stride(0), sw0, sw1, *cs.stride(), d, w, head_dim, dyn, residual, scale, bm, bn)
    grid = (triton.cdiv(T, bm), triton.cdiv(d, bn))
    _S.stock[grid](*full(a), **kw)
    for partial, want in ((part, residual_add(part, att, a)), (None, att + a)):
        b = torch.empty((T, d), dtype=y.dtype, device=dev)
        _E.pending, _E.done = (partial, att), False
        _S.epi_ok[key] = True
        try:
            _launch(full(b), kw)
            ok = _E.done
        finally:
            _E.pending, _E.done = None, False
            _S.epi_ok[key] = False
        if not ok or not torch.equal(b.view(torch.int16), want.view(torch.int16)):
            return False, "bit difference with stock's conv + residual add"
    from bv_core import gbench
    cus = torch.tensor([0, T, T, T, T], device=dev).to(cu.dtype)
    sis = torch.zeros_like(sis)
    b = torch.empty((T, d), dtype=y.dtype, device=dev)
    def apart():
        _launch(full(a), kw)
        residual_add(part, att, a)
    def fused():
        _E.pending, _E.done = (part, att), False
        _S.epi_ok[key] = True
        try:
            _launch(full(b), kw)
        finally:
            _E.pending, _E.done = None, False
            _S.epi_ok[key] = False
    _S.epi_eq[key] = True
    ta, tf = gbench.eager_us(apart, dev), gbench.eager_us(fused, dev)
    levlog.line("SRF", "timing", cases=[[[T], round(ta, 1), round(tf, 1), ta >= SRF_MIN_GAIN * tf]], failed="")
    return ta >= SRF_MIN_GAIN * tf, f"bit-equal to conv + residual_add; {T} rows: apart {ta:.0f} us, one kernel {tf:.0f} us"


def _launch(args, kw):
    (x, weight, dynamic, cache, idx, mask, cu, si, y, n, sx, sw0, sw1, sc0, sc1, sc2, d, w, head_dim, dyn, residual, scale, bm, bn) = args
    if dyn or dynamic is not None or w != 4 or n < SCF_MIN_ROWS:
        return None
    pdl = bool(kw.get("USE_PDL", False))
    grid = (triton.cdiv(n, SCF_R), triton.cdiv(d, SCF_BN))
    extra = {"launch_pdl": True} if kw.get("launch_pdl") else {}
    epi, partial, attn = _take(args)
    _sconv_roll[grid](x, weight, cache, idx, mask, cu, si, y, n, sx, sw0, sw1, sc0, sc1, sc2, d, residual, scale, SCF_R, SCF_BN, pdl,
                      partial, attn, epi, num_warps=SCF_WARPS, enable_fp_fusion=False, **extra)
    if epi:
        _E.done = True
    return True


def _key(args):
    x, weight, cache = args[0], args[1], args[3]
    return (args[16], x.dtype, weight.dtype, cache.dtype)


def _capturing():
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _time(fn, reps=12):
    fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1000)
    return sorted(ts)[len(ts) // 2]


def _gate(args, kw, grid):
    try:
        x, weight, dynamic, cache, idx, mask, cu, si, y, n, sx, sw0, sw1, sc0, sc1, sc2, d, w, head_dim, dyn, residual, scale, bm, bn = args
        dev, T = x.device, 24576
        g = torch.Generator(device=dev).manual_seed(27)
        xs = (torch.randn(T, d, device=dev, generator=g) * 3).to(x.dtype)
        slots = min(8, cache.shape[0])
        cs = (torch.randn(slots, 3, d, device=dev, generator=g) * 3).to(cache.dtype)
        lens = torch.tensor([5, 4001, 130, T - 5 - 4001 - 130], device=dev)
        cus = torch.cat([torch.zeros(1, dtype=torch.int64, device=dev), lens.cumsum(0)]).to(cu.dtype)
        sis = torch.repeat_interleave(torch.arange(4, device=dev), lens).to(si.dtype)
        ids = torch.tensor([1, 2, 0, 3], device=dev, dtype=idx.dtype) % slots
        msk = torch.tensor([1, 0, 1, 1], device=dev).to(mask.dtype)
        a, b = torch.empty((T, d), dtype=y.dtype, device=dev), torch.empty((T, d), dtype=y.dtype, device=dev)
        full = lambda out: (xs, weight, None, cs, ids, msk, cus, sis, out, T, xs.stride(0), sw0, sw1, *cs.stride(), d, w, head_dim, dyn, residual, scale, bm, bn)
        g2 = (triton.cdiv(T, bm), triton.cdiv(d, bn))
        _S.stock[g2](*full(a), **kw)
        _launch(full(b), kw)
        same = torch.equal(a.view(torch.int16) if a.element_size() == 2 else a, b.view(torch.int16) if b.element_size() == 2 else b)
        if not same:
            _say(f"SCF OFF at width {d}: {int((a != b).sum())} of {a.numel()} values differ from stock")
            return False
        cus = torch.tensor([0, T, T, T, T], device=dev).to(cu.dtype)
        sis = torch.zeros_like(sis)
        ts, to = _time(lambda: _S.stock[g2](*full(a), **kw)), _time(lambda: _launch(full(b), kw))
        take = ts >= SCF_MIN_GAIN * to
        _say(f"SCF width {d} ({x.dtype}, weight {weight.dtype}, cache {cache.dtype}) at {T} rows: stock {ts:.0f} us, own {to:.0f} us -> {'ON x%.2f' % (ts / to) if take else 'stock'} (bit-equal)")
        return take
    except Exception as e:
        _say(f"SCF OFF at this width: {type(e).__name__}: {str(e)[:160]}")
        return False


def _today(args, epi, partial, attention, kw):
    from sglang.kernels.ops.elementwise.inkling2_residual_add import residual_add
    if _S.ok.get(_key(args)) and args[9] >= SCF_MIN_ROWS:
        _E.pending, _E.done = ((partial, attention), False) if epi else (None, False)
        try:
            _launch(args, kw)
            done = _E.done
        finally:
            _E.pending, _E.done = None, False
    else:
        _S.stock[(triton.cdiv(args[9], args[22]), triton.cdiv(args[16], args[23]))](*args, **kw)
        done = False
    if epi and not done:
        return attention + args[8] if partial is None else residual_add(partial, attention, args[8])
    return args[8]


class _Shim:
    def __getitem__(self, grid):
        def call(*args, **kw):
            try:
                key = _key(args)
                verdict = _S.ok.get(key)
                if verdict is None and not args[19] and args[17] == 4 and args[2] is None and not _capturing():
                    verdict = _S.ok[key] = _gate(args, kw, grid)
                    if verdict and SRF_ON:
                        try:
                            ok, why = _epi_gate(args, kw, key)
                        except Exception as exc:
                            ok, why = False, f"{type(exc).__name__}: {str(exc)[:120]}"
                        _S.epi_ok[key] = ok
                        levlog.line("SRF", "verdict", ok=bool(ok), bits=bool(_S.epi_eq.get(key)), why=why)
                        _say(f"SRF {'ON' if ok else 'OFF (residual add apart)'}: {why}")
                if not args[19] and args[17] == 4 and args[2] is None:
                    if scn.SCN_ON and key not in scn._S.eq and scn.fits(args) and not _capturing():
                        from sglang.kernels.ops.elementwise.inkling2_residual_add import residual_add
                        pending, _E.pending = _E.pending, None
                        try:
                            scn.gate(args, kw, key, _S.stock, lambda a, epi, p, at: _today(a, epi, p, at, kw), residual_add)
                        finally:
                            _E.pending, _E.done = pending, False
                    ok, fused = scn.serve(args, key, _E.pending)
                    if ok:
                        _E.done = fused
                        return None
                if verdict and _launch(args, kw):
                    _S.served += 1
                    return None
            except Exception as e:
                if len(_S.said) < 20:
                    _say(f"SCF call fell back to stock: {type(e).__name__}: {str(e)[:120]}")
            _S.passed += 1
            return _S.stock[grid](*args, **kw)
        return call


_SHIM = _Shim()


def _conv(args):
    x, weight, _, cache, idx, mask, cu, si, y = args[:9]
    if not _S.cuda(x, weight, None, cache, {"safe_idx": idx, "cache_mask": mask, "cu": cu, "si": si}, y, width=args[17], head_dim=args[18], decode=False, residual=args[20], scale=args[21]):
        raise ValueError("stock's CUDA kernel refused the layout")


def _small(*a, **kw):
    try:
        if len(a) == 6 and a[2] is None and a[5] is not None and not kw.get("decode") and kw.get("width") == 4 and all(kw.get(n) is None for n in ("window", "track_mask", "src2dst", "out", "attention", "partial")):
            x, weight, _, cache, md, y = a
            args = (x, weight, None, cache, md["safe_idx"], md["cache_mask"], md["cu"], md["si"], y, x.shape[0], x.stride(0), *weight.stride(), *cache.stride(), x.shape[1], 4, kw["head_dim"], False, kw["residual"], kw["scale"], 16, 128)
            key = _key(args)
            if scn.SCN_ON and key not in scn._S.low and scn.fits(args) and not _capturing() and scn.ready():
                from sglang.kernels.ops.elementwise.inkling2_residual_add import residual_add
                scn.low(args, key, _conv, residual_add)
            ok, fused = scn.serve(args, key, _E.pending)
            if ok:
                _E.done = fused
                return True
    except Exception as e:
        if len(_S.said) < 20:
            _say(f"SCN small call fell back to stock: {type(e).__name__}: {str(e)[:120]}")
    return _S.cuda(*a, **kw)


@contextlib.contextmanager
def routed():
    if not SCF_ON:
        yield
        return
    from sglang.kernels.ops.mamba import inkling2_sconv as m
    if m._sconv_prefill_kernel is _SHIM:
        yield
        return
    if _S.stock is None:
        _S.stock, _S.cuda = m._sconv_prefill_kernel, m._cuda_sconv
    if m._sconv_prefill_kernel is not _S.stock:
        raise RuntimeError("inkling2_sconv._sconv_prefill_kernel is not stock's at entry")
    small = m._cuda_sconv is _S.cuda
    m._sconv_prefill_kernel = _SHIM
    if small:
        m._cuda_sconv = _small
    try:
        yield
    finally:
        m._sconv_prefill_kernel = _S.stock
        if small:
            m._cuda_sconv = _S.cuda


def forward_sconv(module, *args, **kwargs):
    with routed():
        return module.forward(*args, **kwargs)
