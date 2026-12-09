"""UFC (w11_b, 2026-12-08), own code: the cold prefill's q / k / v source codes written by the kernel that makes the
sources, so F8D's DeepGEMM products start from codes instead of a separate quantize pass.

Where: the visits whose attention sources ARN makes with ARX's kernel (messages None: the 20 one-source local visits
of a 32K chunk and the global layers' 4 visits outside the loop passes 1-2). bv_dense/ufc.cuh is ARX's MODE-0 kernel
(the same BF16 rows, bit for bit) that also writes, for every 128-column group of every row it stores, the E4M3 codes
and the FP32 scale of sglang's per-token-group quantizer (the arithmetic F8D's quantize call runs today).

  q source (every served visit): EXACT. F8D's product reads the codes UFC wrote instead of quantizing the same BF16
      rows: the same codes and scales (checked bit for bit at boot), the same DeepGEMM call, the same output bits.
      Saves F8D's quantize pass (48 x 65.8 us a 32K chunk measured by w4_20; UFC serves 24 of the 48).
  K / V of the three-source visits ARN feeds (UFC_KV): LOSSY, declared. The K and V projections run on FP8 (DeepGEMM
      1d2d, F8D's weight codes, the k / v codes UFC wrote) instead of cuBLAS BF16: the F8D precision class. w4_20
      measured FP8 K / V in all 28 three-source visits with the contest's own per-row check on real text: no window
      moved (worst prefill window 0.951-0.953 against 0.949-0.955).

A note ties the codes to the BF16 rows they were made from: (attention module, rows, the data pointers of the BF16
planes, the visit (layer, pass, mode) levlog is in). The consumers (F8D's one_source, qkvr_split._q4) use the codes
only when every item matches; anything else runs today's path. Nothing is decided on a timing or on device data:
shapes, boot verdicts and the visit only, the same in eager calls and inside the prefill CUDA graphs.

Boot (k2nodes.prepare_attn, right after F8D's verdict at layer 23, every rank): the BF16 rows bit-equal to ARX's,
codes and scales bit-equal to sglang_per_token_group_quant_fp8 of those rows (every row, pad rows zero), repeats
and a CUDA-graph replay bit-equal, the q product bit-equal to F8D's own path, and the FP8 K / V products against
BF16 within F8D's bound (row error mean <= 8e-2, worst <= 1.6e-1); rank-agreed (two verdicts: UFC and UFC-KV).
"""
import functools
import os
import threading
import time
import traceback
import torch
import torch.nn.functional as F
from bv_core import dgjit, levlog

UFC_ON = True
UFC_KV = True             # LOSSY: K / V projections of the three-source ARN visits on FP8
W, GROUP = 2304, 128
TOL_KV = (8e-2, 1.6e-1)   # F8D's bound against BF16 (row error mean / worst)
REPEATS = 2
FLAGS = ["--use_fast_math"]   # the quantizer's flags (sglang get_activation_cuda_cflags): the same division instruction
_CUH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ufc.cuh")


class _S:
    ok = None
    kv = None
    why = ""
    kv_why = ""
    mods = {}
    threads = []
    plain = {}
    note = None
    token = None
    built = ""
    times = ""
    served = [0, 0, 0, 0]     # producer calls, one-source products, three-source products, of which K / V on FP8
    declined = 0
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_ufc] {msg}", flush=True)


def _builds():
    from bv_core import arx
    return tuple(sorted({(n, nq, arx.HOW[(n, nq, False)][2][0]) for n in (2, 3, 4, 5) for nq in (1, 3) if (n, nq, False) in arx.HOW}))


def _load(key):
    from sglang.kernels.jit.utils import load_jit
    n, nq, u = key
    try:
        _S.mods[key] = load_jit("bv_ufc", f"{n}x{nq}x{u}", cuda_files=[_CUH], cuda_wrappers=[("run", f"bv_ufc::run<{n}, {nq}, {u}>")], extra_cuda_cflags=list(FLAGS))
    except Exception as exc:
        _S.mods[key] = exc


def prebuild():
    if _S.threads or not UFC_ON or not torch.cuda.is_available():
        return
    keys = _builds()
    for j in range(len(keys)):
        t = threading.Thread(target=lambda j=j: _load(keys[j]), daemon=True, name="bv_ufc_build")
        t.start()
        _S.threads.append(t)


def module(key):
    prebuild()
    for t in _S.threads:
        t.join()
    if key not in _S.mods:
        _load(key)
    if isinstance(_S.mods[key], Exception):
        raise _S.mods[key]
    return _S.mods[key]


# ---------------------------------------------------------------------------------------------------- the producer
def launch(sources, queries, norms, eps, bufs=None):
    """ARX's attention-side call (no addend) + the codes: (out [nq, rows, W] BF16, codes [nq, pad, W] E4M3,
    scales [nq, W / 128, pad] FP32). The rows of each plane's codes / scales past `rows` are zero."""
    from bv_core import arx
    from bv_dense import f8d
    rows, width = sources[0].shape
    nq, n = queries.shape[0], len(sources)
    if width != W or (n, nq, False) not in arx.HOW or any(m.weight.dtype != torch.bfloat16 or m.weight.data_ptr() % 16 for m in norms) or queries.data_ptr() % 16:
        raise ValueError("operands are not UFC's")
    u, per = arx.how(rows, n, nq, False)
    pad = f8d.padded(rows)
    if bufs is None:
        out = torch.empty((nq, rows, W), dtype=torch.bfloat16, device=queries.device)
        codes = torch.empty((nq, pad, W), dtype=torch.float8_e4m3fn, device=queries.device)
        scales = torch.empty((nq, W // GROUP, pad), dtype=torch.float32, device=queries.device)
    else:
        out, codes, scales = bufs
    if pad > rows:
        codes[:, rows:].view(torch.uint8).zero_()
        scales[:, :, rows:].zero_()
    x = [s.data_ptr() for s in sources] + [0] * (5 - n)
    w = [m.weight.data_ptr() for m in norms]
    module((n, nq, u)).run(sources[0], *x[1:], queries.data_ptr(), w[0], w[len(w) // 2], w[-1], out.data_ptr(), codes.data_ptr(), scales.data_ptr(),
                           rows, pad, per, float(eps), float(norms[0].eps))
    return out, codes, scales


class Note:
    __slots__ = ("attn", "rows", "ptrs", "codes", "scales", "visit")


def _visit():
    s = levlog._S
    return (s.layer, s.pas, s.mode) if s.layer is not None else None


def _attention(layer, state):
    """arn.attention with UFC: ARX's call that also writes the codes, where UFC serves; else ARN as today."""
    _S.note = None
    got = _serve(layer, state)
    return _S.plain["attention"](layer, state) if got is None else got


def _serve(layer, state):
    from bv_core import arn, arx, axc
    from bv_dense import f8d
    if not (UFC_ON and _S.ok is True and state.blocks and state.attn_res.normalize_values):
        return None
    rows = state.partial.shape[0]
    nq = 1 if layer.is_local else 3
    if not (arn.on(rows) and f8d._S.ok is True and id(layer.attn) in f8d._S.w8 and (f8d.LINE1 if nq == 1 else f8d.LINE3) <= rows <= f8d.MAX_ROWS):
        return None
    if levlog.arm("UFC") is False or _visit() is None:
        return None
    queries = state.attn_res.scaled_query("attn", layer.layer_id)
    if queries is None:
        return None
    if queries.dim() == 1:
        queries = queries.view(1, -1)
    norms = (layer.attn_norm,) if layer.is_local else (layer.q_input_norm, layer.k_input_norm, layer.v_input_norm)
    sources = [*state.blocks, state.partial]
    n = len(sources)
    if queries.shape[0] != nq or not arn._fit(sources, None, queries, norms):
        return None
    key = (arn.band(rows), n, nq, False)
    arm = levlog.arm("ARN")
    if arm is False or (arm is None and key not in arn._S.take):
        return None
    if arn._kind(arn._S.take.get(key, arn._S.best.get(key, 1))) != 3 or arx._S.bad or not arx.ARX_ON or axc._S.pending is not None:
        return None
    try:
        out, codes, scales = launch(sources, queries.contiguous(), norms, arn.EPS)
    except Exception as exc:
        _S.declined += 1
        say(f"a call fell back to ARN, {type(exc).__name__}: {str(exc)[:160]}")
        return None
    arn._S.served += 1
    arn._S.by[key] = arn._S.by.get(key, 0) + 1
    arx._S.served += 1
    levlog.count("ARN", True)
    levlog.count("UFC", True)
    note = Note()
    note.attn, note.rows, note.codes, note.scales, note.visit = layer.attn, rows, codes, scales, _visit()
    note.ptrs = tuple(out[j].data_ptr() for j in range(nq))
    _S.note = note
    _S.served[0] += 1
    return out


def _codes(module, x, j, planes):
    """(codes [pad, W], scales [pad, W / 128] column-major) of plane j when x is that plane's BF16 rows, else None."""
    note = _S.note
    if (note is None or note.attn is not module or len(note.ptrs) != planes or note.visit != _visit() or not isinstance(x, torch.Tensor)
            or x.dim() != 2 or x.shape[0] != note.rows or x.dtype is not torch.bfloat16 or not x.is_contiguous() or x.data_ptr() != note.ptrs[j]):
        return None
    return note.codes[j], note.scales[j].t()


def _gemm(a, codes, scales, out, parts):
    """f8d._run with the activation's codes given (f8d._run quantizes x into exactly these)."""
    from bv_dense import f8d
    gemm, _ = f8d._ops()
    for lo, hi in parts:
        gemm(a, (codes[lo:hi], scales[lo // 128:-(-hi // 128)]), out if hi - lo == out.shape[1] else out[:, lo:hi])


def _one_source(module, x):
    """f8d.one_source with UFC's codes (same output bits)."""
    from bv_dense import f8d
    a = _codes(module, x, 0, 1)
    if a is None:
        return _S.plain["one_source"](module, x)
    _S.note = None
    dgjit.join(f8d._S.token)
    codes, scales = f8d._S.w8[id(module)]
    rows = x.shape[0]
    out = torch.empty((f8d.padded(rows), codes.shape[0]), dtype=torch.bfloat16, device=x.device)
    _gemm(a, codes, scales, out, f8d._parts(True))
    f8d._S.served[0] += 1
    _S.served[1] += 1
    return tuple(out[:rows].split(module.split_sizes, dim=-1)[:6])


def _q4(module, sources, fp8=True):
    """qkvr_split._q4 with UFC's codes: q (and rel / gate / sinks) from the q codes (same output bits as F8D's
    q_source); K / V on FP8 from the k / v codes when UFC-KV is on (LOSSY), else BF16 as today."""
    from bv_base import qkvr_split as qs
    from bv_dense import f8d
    a = _codes(module, sources.q, 0, 3) if fp8 else None
    if a is None or not f8d.takes(module, sources.q, 3):
        return _S.plain["q4"](module, sources, fp8)
    ak, av = _codes(module, sources.k, 1, 3), _codes(module, sources.v, 2, 3)
    _S.note = None
    w = module.qkvr.weight
    q, k, v, n = qs._ranges(module)
    rows = sources.q.shape[0]
    dgjit.join(f8d._S.token)
    codes, scales = f8d._S.w8[id(module)]
    out = torch.empty((f8d.padded(rows), n), dtype=w.dtype, device=w.device)
    _gemm(a, codes, scales, out, f8d._parts(False))
    f8d._S.served[1] += 1
    _S.served[2] += 1
    qs._late()
    b, c = q + k, q + k + v
    if UFC_KV and _S.kv is True and ak is not None and av is not None:
        dgjit.join(_S.token)
        _gemm(ak, codes, scales, out, ((q, b),))
        _gemm(av, codes, scales, out, ((b, c),))
        _S.served[3] += 1
        return out[:rows]
    out = out[:rows]
    for lo, hi, x in ((q, b, sources.k), (b, c, sources.v)):
        torch.mm(x, w[lo:hi].t(), out=out[:, lo:hi])
    return out


def _install():
    from bv_base import qkvr_split
    from bv_core import arn
    from bv_dense import f8d
    if "attention" not in _S.plain:
        _S.plain["attention"], arn.attention = arn.attention, _attention
        _S.plain["one_source"], f8d.one_source = f8d.one_source, _one_source
        _S.plain["q4"], qkvr_split._q4 = qkvr_split._q4, _q4


# ---------------------------------------------------------------------------------------------------- boot
def _build_kv(device):
    """DeepGEMM's kernels for the K / V shape (512 x 2304) at every padded row count F8D serves three-source visits
    at, on the dgjit thread (F8D's _build pattern), so no build ever runs inside a forward or a capture."""
    from bv_dense import f8d
    t0 = time.time()
    gemm, _ = f8d._ops()
    n, _, q, k, _ = f8d.SHAPE
    side, pool = torch.cuda.Stream(device), torch.cuda.MemPool()
    try:
        with torch.cuda.device(device), torch.cuda.stream(side), torch.cuda.use_mem_pool(pool, device):
            a = torch.zeros((f8d.MAX_ROWS, W), dtype=torch.float8_e4m3fn, device=device)
            wc = torch.zeros((k, W), dtype=torch.float8_e4m3fn, device=device)
            ws = torch.ones((k // 128, W // 128), dtype=torch.float32, device=device)
            out = torch.empty((f8d.MAX_ROWS, n), dtype=torch.bfloat16, device=device)
            for rows in range(f8d.MAX_ROWS, f8d.LINE3 - 1, -f8d.STEP):
                sa = torch.ones((W // 128, rows), dtype=torch.float32, device=device).t()
                gemm((a[:rows], sa), (wc, ws), out[:rows, q:q + k])
            side.synchronize()
            del a, wc, ws, out
    except BaseException as exc:
        traceback.clear_frames(exc.__traceback__)
        raise
    finally:
        side.synchronize()
        del pool
    _S.built = f"K / V kernels built on dgjit ({device}) in {time.time() - t0:.1f} s"


def _rows_of(rows, n, dev, g):
    return [(torch.randn((rows, W), generator=g, device=dev) * torch.exp(torch.rand((rows, 1), generator=g, device=dev) * 4.787 - 0.693)).to(torch.bfloat16)
            for _ in range(n)]


def _same16(a, b):
    return bool(torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)))


def _row_err(got, want):
    e = (got.float() - want.float()).norm(dim=-1) / want.float().norm(dim=-1).clamp_min(1e-30)
    return float(e.mean()), float(e.max())


def _check(dev, module, layers, kv_on):
    """(q ok, q why, kv ok, kv why). Raises on any bit difference of the exact part. kv_on: the K / V kernels were
    built (else the FP8 K / V products are not checked and stay off)."""
    from bv_core import arn, arx, gbench
    from bv_dense import f8d
    _, quant = f8d._ops()
    local = next((l for _, l in sorted(layers.items()) if getattr(l, "is_local", False)), None)
    glob = next((l for _, l in sorted(layers.items()) if not getattr(l, "is_local", True) and getattr(l, "q_input_norm", None) is not None), None)
    if local is None or glob is None:
        raise ValueError("no local / global layer to take the norms from")
    if id(module) not in f8d._S.w8:
        raise ValueError("F8D has no codes for this module")
    wq = module.qkvr.weight
    codes_w, scales_w = f8d._S.w8[id(module)]
    _, _, q_, k_, v_ = f8d.SHAPE
    nfull = codes_w.shape[0]
    cases = [((n, nq), f8d.LINE1 + 104) for n, nq, _ in _builds()] + [((2, 1), f8d.LINE3 + 40), ((3, 3), f8d.LINE3 + 40), ((4, 1), f8d.MAX_ROWS), ((4, 3), f8d.MAX_ROWS)]
    kv_err, said, graphs = [], 0, 0
    for (n, nq), rows in cases:
        g = torch.Generator(device=dev).manual_seed(1100 + rows + 10 * n + nq)
        src = _rows_of(rows, n, dev, g)
        q = (torch.randn((nq, W), generator=g, device=dev) * 0.02).contiguous()
        norms = (local.attn_norm,) if nq == 1 else (glob.q_input_norm, glob.k_input_norm, glob.v_input_norm)
        want = arx.launch(src, None, q, norms, arn.EPS)
        pad = f8d.padded(rows)
        first = None
        for rep in range(REPEATS):
            bufs = (torch.full((nq, rows, W), float("nan"), dtype=torch.bfloat16, device=dev),
                    torch.full((nq, pad, W), 0x7F, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn),
                    torch.full((nq, W // GROUP, pad), float("nan"), dtype=torch.float32, device=dev))
            out, codes, scales = launch(src, q, norms, arn.EPS, bufs)
            if not _same16(out, want):
                raise ValueError(f"{n} sources, {nq} planes, {rows} rows, repeat {rep}: {int((out.view(torch.int16) != want.view(torch.int16)).sum())} BF16 values differ from ARX's")
            if first is None:
                first = (codes.clone(), scales.clone())
            elif not (torch.equal(codes.view(torch.uint8), first[0].view(torch.uint8)) and torch.equal(scales.view(torch.int32), first[1].view(torch.int32))):
                raise ValueError(f"{n} sources, {nq} planes, {rows} rows: a repeat's codes / scales differ")
        for j in range(nq):
            rc, rs = quant(f8d._pad(want[j], pad), 128, column_major_scales=True, scale_tma_aligned=True)
            dc = int((codes[j][:rows].view(torch.uint8) != rc[:rows].view(torch.uint8)).sum())
            ds = int((scales[j][:, :rows].view(torch.int32) != rs[:rows].t().view(torch.int32)).sum())
            if dc or ds:
                raise ValueError(f"{n} sources, plane {j}, {rows} rows: {dc} codes / {ds} scales differ from sglang_per_token_group_quant_fp8")
            if pad > rows and (int(codes[j][rows:].view(torch.uint8).count_nonzero()) or int(scales[j][:, rows:].count_nonzero())):
                raise ValueError(f"{n} sources, plane {j}, {rows} rows: pad rows are not zero")
            said += 1
        if rows < (f8d.LINE1 if nq == 1 else f8d.LINE3):
            # below the rows F8D serves this kind at (its kernels are built from there): the producer only
            del src, want, out, codes, scales
            gbench._empty()
            continue
        # the q product: UFC's codes into F8D's call against F8D's own path (quantize + the same call), bits
        parts = f8d._parts(nq == 1)
        ref = torch.full((pad, nfull), float("nan"), dtype=torch.bfloat16, device=dev)
        f8d._run(f8d._pad(want[0], pad), codes_w, scales_w, ref, parts)
        got = torch.full_like(ref, float("nan"))
        _gemm((codes[0], scales[0].t()), codes_w, scales_w, got, parts)
        for lo, hi in parts:
            if not _same16(got[:rows, lo:hi], ref[:rows, lo:hi]):
                raise ValueError(f"{n} sources, {rows} rows: the q product from UFC's codes differs from F8D's (columns {lo}:{hi})")
        del ref, got
        if nq == 3 and kv_on:
            dgjit.join(_S.token)
            out8 = torch.full((pad, nfull), float("nan"), dtype=torch.bfloat16, device=dev)
            _gemm((codes[1], scales[1].t()), codes_w, scales_w, out8, ((q_, q_ + k_),))
            _gemm((codes[2], scales[2].t()), codes_w, scales_w, out8, ((q_ + k_, q_ + k_ + v_),))
            for lo, hi, x in ((q_, q_ + k_, want[1]), (q_ + k_, q_ + k_ + v_, want[2])):
                kv_err.append((rows,) + _row_err(out8[:rows, lo:hi], F.linear(x, wq[lo:hi])))
            del out8
        if (n, nq) in ((4, 1), (4, 3)) and rows == f8d.MAX_ROWS:
            # one CUDA-graph capture of the producer on gbench's stream, replayed twice into poisoned buffers
            bufs = (torch.empty_like(out), torch.empty_like(codes), torch.empty_like(scales))
            stream = gbench.stream(dev)
            stream.wait_stream(torch.cuda.current_stream(dev))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(stream):
                launch(src, q, norms, arn.EPS, bufs)
                stream.synchronize()
                graph.capture_begin(capture_error_mode="thread_local")
                try:
                    launch(src, q, norms, arn.EPS, bufs)
                finally:
                    graph.capture_end()
                for _ in range(2):
                    bufs[0].fill_(float("nan"))
                    bufs[1].view(torch.uint8).fill_(0x7F)
                    bufs[2].fill_(float("nan"))
                    graph.replay()
                    stream.synchronize()
                    if not (_same16(bufs[0], out) and torch.equal(bufs[1].view(torch.uint8), codes.view(torch.uint8)) and torch.equal(bufs[2].view(torch.int32), scales.view(torch.int32))):
                        raise ValueError(f"{n} sources, {nq} planes, {rows} rows: a graph replay differs from the eager call")
                    graphs += 1
            torch.cuda.current_stream(dev).wait_stream(stream)
            graph.reset()
            del graph, bufs
        del src, want, out, codes, scales
        gbench._empty()
    why = (f"{said} planes' BF16 rows bit-equal to ARX's and codes / scales bit-equal to the quantizer ({len(cases)} cases, {REPEATS} repeats, "
           f"{graphs} graph replays), q products bit-equal to F8D's own path")
    if not kv_err:
        return True, why, False, "the K / V kernels were not built" if not kv_on else "no three-source case"
    mean, worst = max(e[1] for e in kv_err), max(e[2] for e in kv_err)
    kv_ok = mean <= TOL_KV[0] and worst <= TOL_KV[1]
    kv_why = (f"K / V on FP8 against BF16, rows@rows mean/worst " + ", ".join(f"{r}: {m:.2e}/{x:.2e}" for r, m, x in kv_err)
              + ("" if kv_ok else f" (bound {TOL_KV[0]:.0e} / {TOL_KV[1]:.0e})"))
    return True, why, kv_ok, kv_why


def _timing(dev, module, layers, kv):
    """Logged only (nothing is decided on it): at 32,768 rows, today's producer + F8D quantize(s) + BF16 K / V against
    UFC's producer + FP8 K / V."""
    from bv_core import arn, arx, gbench
    from bv_dense import f8d
    _, quant = f8d._ops()
    local = next(l for _, l in sorted(layers.items()) if getattr(l, "is_local", False))
    glob = next(l for _, l in sorted(layers.items()) if not getattr(l, "is_local", True) and getattr(l, "q_input_norm", None) is not None)
    codes_w, scales_w = f8d._S.w8[id(module)]
    wq = module.qkvr.weight
    _, _, q_, k_, v_ = f8d.SHAPE
    rows = f8d.MAX_ROWS
    g = torch.Generator(device=dev).manual_seed(1190)
    src = _rows_of(rows, 4, dev, g)
    lines = []
    for nq in (1, 3):
        q = (torch.randn((nq, W), generator=g, device=dev) * 0.02).contiguous()
        norms = (local.attn_norm,) if nq == 1 else (glob.q_input_norm, glob.k_input_norm, glob.v_input_norm)
        out8 = torch.empty((rows, codes_w.shape[0]), dtype=torch.bfloat16, device=dev)

        def today():
            o = arx.launch(src, None, q, norms, arn.EPS)
            for j in range(nq):
                quant(o[j], 128, column_major_scales=True, scale_tma_aligned=True)
            if nq == 3:
                for lo, hi, j in ((q_, q_ + k_, 1), (q_ + k_, q_ + k_ + v_, 2)):
                    torch.mm(o[j], wq[lo:hi].t(), out=out8[:, lo:hi])

        def mine():
            o, c, s = launch(src, q, norms, arn.EPS)
            if nq == 3 and kv:
                _gemm((c[1], s[1].t()), codes_w, scales_w, out8, ((q_, q_ + k_),))
                _gemm((c[2], s[2].t()), codes_w, scales_w, out8, ((q_ + k_, q_ + k_ + v_),))
        a, b = gbench.eager_us(today, dev), gbench.eager_us(mine, dev)
        lines.append(f"{rows} rows, {nq} plane(s): today {a:.0f} / UFC {b:.0f} us")
        del out8
    del src
    gbench._empty()
    return "; ".join(lines)


def prepare_attn(module, reduce_sum, capturing):
    """k2nodes.prepare_attn, right after dg.prepare_attn (F8D's prepare): queue the K / V kernel builds; at the
    layer whose prepare gave F8D its verdict (layer 23), run the checks once, agree, install."""
    from bv_dense import f8d
    if not UFC_ON or _S.ok is not None or capturing():
        return
    if UFC_KV and _S.token is None and f8d._kv8_decided():
        try:
            _S.token = dgjit.submit(functools.partial(_build_kv, module.qkvr.weight.device))
            dgjit.start()
        except Exception as exc:
            _S.kv_why = f"{type(exc).__name__}: {str(exc)[:160]}"
    if f8d._S.ok is None:
        return
    from bv_core import gbench, lpn
    dev = module.qkvr.weight.device
    ok, why, kv, kv_why, t = False, "", False, _S.kv_why or "off", time.time()
    try:
        if f8d._S.ok is not True:
            raise ValueError("F8D is off")
        kv_on = bool(UFC_KV and _S.token is not None)
        if kv_on:
            try:
                dgjit.join(_S.token)
            except Exception as exc:
                kv_on, _S.kv_why = False, f"K / V build: {type(exc).__name__}: {str(exc)[:160]}"
        ok, why, kv, kv_why = _check(dev, module, lpn._LAYERS, kv_on)
        if not kv_on and _S.kv_why:
            kv_why = _S.kv_why
        kv = bool(kv and UFC_KV)
        try:
            _S.times = _timing(dev, module, lpn._LAYERS, kv)
        except Exception as exc:
            _S.times = f"timing failed: {type(exc).__name__}: {str(exc)[:120]}"
    except Exception as exc:
        ok, why, kv = False, f"{type(exc).__name__}: {str(exc)[:240]}", False
    total, world = reduce_sum(torch.tensor([0.0 if ok else 1.0, 0.0 if kv else 1.0, 1.0], dtype=torch.float32, device=dev))
    total = total.tolist()
    agreed = total[0] < 0.5 and total[2] > world - 0.5
    _S.ok = agreed
    _S.kv = bool(agreed and total[1] < 0.5)
    _S.why = why if agreed else f"{why}; a rank voted off (fail {total[0]:.0f} of {world})"
    _S.kv_why = kv_why if _S.kv else f"{kv_why}; off ({'a rank voted BF16' if kv else 'this rank'})"
    if _S.ok:
        _install()
    gbench._empty()
    took = time.time() - t
    levlog.line("UFC", "verdict", ok=bool(_S.ok), bits=True, why=_S.why, times=_S.times)
    levlog.line("UFCKV", "verdict", ok=bool(_S.kv), bits=False, why=_S.kv_why)
    say(f"UFC {'ON' if _S.ok else 'OFF (F8D quantizes)'} (q codes from ARX, bit-equal to the quantizer; checks {took:.1f} s; {_S.built}): {_S.why}; {_S.times}")
    say(f"UFC-KV {'ON (LOSSY: K / V projections of the three-source visits ARN feeds on FP8 e4m3)' if _S.kv else 'OFF (K / V on BF16)'}: {_S.kv_why}")


def status():
    return (f"on {_S.ok}, K/V FP8 {_S.kv} ({_S.why[:120]}); producer calls {_S.served[0]}, one-source products from codes {_S.served[1]}, "
            f"three-source {_S.served[2]} (K / V on FP8 {_S.served[3]}), declined {_S.declined}")
