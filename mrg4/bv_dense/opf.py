"""OPF (w11_b, 2026-12-08), own code: LOSSY. The o_proj of the cold prefill's reduce-scatter visits (SPF serves the
visit and AR1 the projection: the local layers' visits of 16,384+ rows) on FP8 e4m3 tensor cores inside the
exchange kernel (bv_dense/opf.cuh: bv_spf_ar1 with an e4m3 product; slots, tiles, sequence words and keys are
AR1's, so FP8 and BF16 calls interleave on the same slots). Layer 12 (KEEP_BF16) keeps the BF16 kernel: it is the
block-boundary layer whose MoE amplifies an o_proj error past the 15 % row bar (w4_20: FP8 o_proj took its prefill
window 0.949 -> 0.884-0.895; every other window stayed at 0.99).

Operands: the o_proj input as E4M3 codes of 32 * a (one static power-of-two scale: |a| <= sqrt(128) = 11.32 because the
values are RMS-normed per head without gain, softmax / merge weights are convex and the two gates are sigmoids, so
32 * 11.32 = 362 < 448: no code saturates and no amax pass is needed); the layer's wo_ud rank slice as E4M3 codes with
one per-tensor scale amax / 448 (made once at boot, 3.5 MB a layer). y = bf16(acc * scale_w / 32), then the
exchange as today. The activation quantize is one elementwise pass (opf.cuh quant(), ~39 us at 32,768 x 1,536);
codes written by the attention epilogues would remove it (not built here).

Boot (lpn._prepare_ovl, right after SPF's prepare, every rank alike): the quantize bit-equal to torch's E4M3
conversion of 32 * a; the FP8 product against FP32 math on the same codes (row error <= 1.5e-2: accumulation and the
BF16 output) and against the BF16 product (mean <= 6e-2, worst <= 1.2e-1); repeats and CUDA-graph replays bit-equal;
two ranks: the FP8 reduce-scatter's own rows bit-equal to the FP8 all-reduce, a BF16 AR1 reduce-scatter after the
FP8 calls bit-equal to AR1's all-reduce (slots and sequence words intact), every receive word empty after; the
verdict is agreed over the TP group; timings are logged only (a fixed rule: nothing is decided on a timing).
"""
import os
import threading
import torch
import torch.nn.functional as F
from bv_core import levlog

OPF_ON = True
CONV_ON = True                # the BF16 input converted inside the kernel (run_conv): no quantize pass
KEEP_BF16 = frozenset((12,))
MIN_ROWS = 16384
A_SCALE = 32.0
A_BOUND = 11.32
TOL = (6e-2, 1.2e-1)          # against the BF16 product: row error mean / worst
LOCAL_TOL = 1.5e-2            # against FP32 math on the same codes
PAIR_ROWS = (18432 + 40, 24576, 32768 - 8, 32768)
LOCAL_ROWS = (16384 + 40, 32768)
WIDTH = 2304
FLAGS = ["--use_fast_math"]   # bv_spf_ar1's flags
_CUH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "opf.cuh")


class _S:
    ok = None
    why = ""
    mod = None
    thread = None
    mods = {}
    w8 = {}
    plain = None
    conv = None
    served = 0
    times = ""
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_opf] {msg}", flush=True)


def _load():
    from sglang.kernels.jit.utils import load_jit
    try:
        _S.mod = load_jit("bv_opf", "e4m3", cuda_files=[_CUH], cuda_wrappers=[(f, f"bv_opf::{f}") for f in ("run", "run_conv", "run_local", "quant", "grid", "words")],
                          extra_cuda_cflags=list(FLAGS))
    except Exception as exc:
        _S.mod = exc


def prebuild():
    if _S.thread is not None or not OPF_ON or not torch.cuda.is_available():
        return
    _S.thread = threading.Thread(target=_load, daemon=True, name="bv_opf_build")
    _S.thread.start()


def module():
    prebuild()
    if _S.thread is not None:
        _S.thread.join()
    if _S.mod is None:
        _load()
    if isinstance(_S.mod, Exception):
        raise _S.mod
    return _S.mod


def _weights(w):
    """(E4M3 codes of w / s, the epilogue scale s / A_SCALE) with s = amax(|w|) / 448 (F8D's scale formula, one block)."""
    amax = float(w.abs().amax().float().clamp_min(1e-12))
    s = amax / 448.0
    codes = torch.empty(w.shape, dtype=torch.float8_e4m3fn, device=w.device)
    for i in range(0, w.shape[0], 512):
        codes[i:i + 512] = (w[i:i + 512].float() * (1.0 / s)).to(torch.float8_e4m3fn)
    return codes, s / A_SCALE


def quantize(x):
    a = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
    module().quant(x, a.data_ptr(), A_SCALE)
    return a


def register_attn(module_):
    """k2nodes.prepare_attn (every attention module): remember the projection; its codes are made once OPF is on."""
    wo = getattr(module_, "wo_ud", None)
    if not OPF_ON or wo is None or _S.ok is False or getattr(module_, "layer_id", None) in KEEP_BF16 or not getattr(module_, "is_local", False):
        return   # the global layers' projections go through the ZCA two-shot / reduce-scatter, never AR1's kernel
    from bv_core import arf
    w = wo.weight
    if not arf._wo_fits(wo) or w.shape[1] % 128 or w.shape[0] % 256 or torch.cuda.is_current_stream_capturing():
        return
    _S.mods[w.data_ptr()] = wo
    if _S.ok is True and w.data_ptr() not in _S.w8:
        _S.w8[w.data_ptr()] = _weights(w)


def _launch1(weight, x, y, site):
    """arf.launch1 with OPF (installed over SPF's dispatcher): an AR1 reduce-scatter SPF serves, on FP8."""
    from bv_core import arf, spf
    v = spf._S.active
    got = _S.w8.get(weight.data_ptr()) if _S.ok is True else None
    if (got is None or v is None or v.zrs or v.rs or v.layer.layer_id in KEEP_BF16 or v.rows < MIN_ROWS or x.dim() != 2 or x.shape[0] != v.rows
            or x.shape[1] != weight.shape[1] or x.dtype is not torch.bfloat16 or y.data_ptr() != spf._S.ybase or levlog.arm("OPF") is False):
        return _S.plain(weight, x, y, site)
    if not x.is_contiguous() or x.data_ptr() % 16:
        x = x.clone(memory_format=torch.contiguous_format)
    codes, scale = got
    ex = (y.data_ptr(), arf._S.recv["AR1"].data_ptr(), arf._S.peer["AR1"], arf._S.seq["AR1"].data_ptr(), arf._S.rank, int(site) % 250, arf._S.grid["AR1"], arf.TIMEOUT_MS, v.edge)
    if CONV_ON and _S.conv is True:
        module().run_conv(x, codes.view(torch.uint8), int(x.stride(0)), float(scale), *ex)
    else:
        a = quantize(x)
        module().run(a.view(torch.uint8), codes.view(torch.uint8), int(a.stride(0)), float(scale), *ex)
    v.rs = True
    spf._S.rs += 1
    _S.served += 1
    levlog.count("OPF", True)


# ---------------------------------------------------------------------------------------------------- boot
def _rand_attn(rows, k, g, dev):
    """Rows shaped like the o_proj input: per head RMS-normed values, heavy-tailed row scales, two gates, |a| <= A_BOUND."""
    h = torch.randn((rows, k // 128, 128), generator=g, device=dev)
    h = h / h.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
    gate = torch.sigmoid(torch.randn((rows, k // 128, 1), generator=g, device=dev) * 2.0)
    scale = torch.exp(torch.rand((rows, 1, 1), generator=g, device=dev) * 3.0 - 2.5)
    return (h * gate * scale).clamp(-A_BOUND, A_BOUND).reshape(rows, k).to(torch.bfloat16)


def _row_err(got, want):
    e = (got.float() - want.float()).norm(dim=-1) / want.float().norm(dim=-1).clamp_min(1e-30)
    return float(e.mean()), float(e.max())


def _same16(a, b):
    return bool(torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)))


def _local_check(w, dev, grid):
    from bv_core import gbench
    m = module()
    codes, scale = _weights(w)
    n, k = w.shape
    g = torch.Generator(device=dev).manual_seed(5530)
    errs, graphs = [], 0
    for rows in LOCAL_ROWS:
        x = _rand_attn(rows, k, g, dev)
        a = quantize(x)
        ref_a = (x.float() * A_SCALE).to(torch.float8_e4m3fn)
        d = int((a.view(torch.uint8) != ref_a.view(torch.uint8)).sum())
        if d:
            raise ValueError(f"{rows} rows: {d} activation codes differ from torch's E4M3 conversion of 32 * a")
        y = torch.full((rows, n), float("nan"), dtype=torch.bfloat16, device=dev)
        m.run_local(a.view(torch.uint8), codes.view(torch.uint8), k, float(scale), y.data_ptr(), grid, 0)
        ref = torch.empty((rows, n), dtype=torch.float32, device=dev)
        for i in range(0, rows, 4096):
            ref[i:i + 4096] = (a[i:i + 4096].float() @ codes.float().t()) * scale
        lm, lx = _row_err(y, ref)
        if not (bool(torch.isfinite(y).all()) and lx <= LOCAL_TOL):
            raise ValueError(f"{rows} rows: FP8 product against FP32 math on the same codes, row error mean {lm:.2e} worst {lx:.2e}")
        bm, bx = _row_err(y, F.linear(x, w))
        errs.append((rows, lm, lx, bm, bx))
        if not (bm <= TOL[0] and bx <= TOL[1]):
            raise ValueError(f"{rows} rows: FP8 product against BF16, row error mean {bm:.2e} worst {bx:.2e} (bound {TOL[0]:.0e} / {TOL[1]:.0e})")
        y2 = torch.full_like(y, float("nan"))
        m.run_local(a.view(torch.uint8), codes.view(torch.uint8), k, float(scale), y2.data_ptr(), grid, 0)
        if not _same16(y2, y):
            raise ValueError(f"{rows} rows: a repeat differs")
        if CONV_ON:
            y2.fill_(float("nan"))
            m.run_local(x, codes.view(torch.uint8), k, float(scale), y2.data_ptr(), grid, 1)
            if not _same16(y2, y):
                raise ValueError(f"{rows} rows: the in-kernel conversion differs from quantize + the codes kernel ({int((y2.view(torch.int16) != y.view(torch.int16)).sum())} values)")
        stream = gbench.stream(dev)
        stream.wait_stream(torch.cuda.current_stream(dev))
        graph = torch.cuda.CUDAGraph()
        held = torch.empty_like(a)
        with torch.cuda.stream(stream):
            step = (lambda: m.run_local(x, codes.view(torch.uint8), k, float(scale), y2.data_ptr(), grid, 1)) if CONV_ON else                 (lambda: (module().quant(x, held.data_ptr(), A_SCALE), m.run_local(held.view(torch.uint8), codes.view(torch.uint8), k, float(scale), y2.data_ptr(), grid, 0)))
            step()
            stream.synchronize()
            graph.capture_begin(capture_error_mode="thread_local")
            try:
                step()
            finally:
                graph.capture_end()
            for _ in range(2):
                held.view(torch.uint8).fill_(0x7F)
                y2.fill_(float("nan"))
                graph.replay()
                stream.synchronize()
                if not _same16(y2, y):
                    raise ValueError(f"{rows} rows: a graph replay differs from the eager call")
                graphs += 1
        torch.cuda.current_stream(dev).wait_stream(stream)
        graph.reset()
        del x, a, ref_a, y, y2, ref, held, graph
        gbench._empty()
    return errs, graphs


def _pair_check(w, dev):
    """Both ranks (each rank its own seeded rows): BF16 AR1 all-reduce, FP8 all-reduce, FP8 reduce-scatter (own rows
    bit-equal to the FP8 all-reduce), FP8 against BF16 within TOL, then a BF16 AR1 reduce-scatter bit-equal to AR1."""
    from bv_core import arf, spf, zca
    m = module()
    codes, scale = _weights(w)
    k = w.shape[1]
    ybuf = zca._S.buf[1]
    recv, peer, seq, grid = arf._S.recv["AR1"].data_ptr(), arf._S.peer["AR1"], arf._S.seq["AR1"].data_ptr(), arf._S.grid["AR1"]
    plain_ar1 = spf._S.plain.get("launch1", arf.launch1)
    barrier = lambda: spf._S.hdl.barrier(channel=spf.CH_B)
    errs = []
    for rows in PAIR_ROWS:
        g = torch.Generator(device=dev).manual_seed(5540 + rows + spf._S.rank)
        x = _rand_attn(rows, k, g, dev)
        a = quantize(x)
        view = ybuf[: rows * WIDTH].view(rows, WIDTH)
        edge = spf.own(rows, 0)[1]
        lo, hi = spf.own(rows, spf._S.rank)
        barrier()
        plain_ar1(w, x + 0, view, 7)
        bf = view.clone()
        barrier()
        m.run(a.view(torch.uint8), codes.view(torch.uint8), k, float(scale), view.data_ptr(), recv, peer, seq, spf._S.rank, 8, grid, arf.TIMEOUT_MS, -1)
        full = view.clone()
        view.view(torch.int16).fill_(0x7FC1)
        barrier()
        m.run(a.view(torch.uint8), codes.view(torch.uint8), k, float(scale), view.data_ptr(), recv, peer, seq, spf._S.rank, 9, grid, arf.TIMEOUT_MS, edge)
        torch.cuda.synchronize(dev)
        if not _same16(view[lo:hi], full[lo:hi]):
            raise ValueError(f"{rows} rows: the FP8 reduce-scatter's own rows differ from the FP8 all-reduce")
        if CONV_ON:
            view.view(torch.int16).fill_(0x7FC1)
            barrier()
            m.run_conv(x, codes.view(torch.uint8), k, float(scale), view.data_ptr(), recv, peer, seq, spf._S.rank, 13, grid, arf.TIMEOUT_MS, edge)
            torch.cuda.synchronize(dev)
            if not _same16(view[lo:hi], full[lo:hi]):
                raise ValueError(f"{rows} rows: the converting reduce-scatter's own rows differ from the FP8 all-reduce")
        bm, bx = _row_err(full, bf)
        errs.append((rows, bm, bx))
        if not (bm <= TOL[0] and bx <= TOL[1]):
            raise ValueError(f"{rows} rows: FP8 all-reduce against AR1 BF16, row error mean {bm:.2e} worst {bx:.2e}")
        view.view(torch.int16).fill_(0x7FC1)
        barrier()
        spf.ar1_rs(w, x + 0, view, 10, edge, arf._S.rank, recv, peer, seq, grid, arf.TIMEOUT_MS)
        torch.cuda.synchronize(dev)
        if not _same16(view[lo:hi], bf[lo:hi]):
            raise ValueError(f"{rows} rows: a BF16 reduce-scatter after the FP8 calls differs from AR1 (slots / sequence words)")
        barrier()
        del x, a, bf, full
    torch.cuda.synchronize(dev)
    left = int((arf._S.recv["AR1"] != -1).sum())
    if left:
        raise ValueError(f"{left} AR1 receive words are not empty after the FP8 checks")
    return errs


def _timing(w, dev):
    """Logged only: at 32,768 rows both ranks, AR1's BF16 reduce-scatter against quantize + the FP8 one."""
    from bv_core import arf, gbench, spf
    m = module()
    codes, scale = _weights(w)
    k = w.shape[1]
    rows = 32768
    g = torch.Generator(device=dev).manual_seed(5560 + spf._S.rank)
    x = _rand_attn(rows, k, g, dev)
    from bv_core import zca
    view = zca._S.buf[1][: rows * WIDTH].view(rows, WIDTH)
    edge = spf.own(rows, 0)[1]
    recv, peer, seq, grid = arf._S.recv["AR1"].data_ptr(), arf._S.peer["AR1"], arf._S.seq["AR1"].data_ptr(), arf._S.grid["AR1"]
    bf16 = lambda: spf.ar1_rs(w, x, view, 11, edge, arf._S.rank, recv, peer, seq, grid, arf.TIMEOUT_MS)
    fp8 = lambda: m.run(quantize(x).view(torch.uint8), codes.view(torch.uint8), k, float(scale), view.data_ptr(), recv, peer, seq, arf._S.rank, 12, grid, arf.TIMEOUT_MS, edge)
    spf._S.hdl.barrier(channel=spf.CH_B)
    a = gbench.eager_us(bf16, dev)
    conv = lambda: m.run_conv(x, codes.view(torch.uint8), k, float(scale), view.data_ptr(), recv, peer, seq, arf._S.rank, 14, grid, arf.TIMEOUT_MS, edge)
    spf._S.hdl.barrier(channel=spf.CH_B)
    b = gbench.eager_us(fp8, dev)
    spf._S.hdl.barrier(channel=spf.CH_B)
    c = gbench.eager_us(conv, dev) if CONV_ON else 0.0
    spf._S.hdl.barrier(channel=spf.CH_B)
    torch.cuda.synchronize(dev)
    return f"{rows} rows reduce-scatter: BF16 {a:.0f} / quantize + FP8 {b:.0f} / in-kernel conversion + FP8 {c:.0f} us"


def prepare(layer, agree, capturing, agreed):
    """Once per process, from lpn._prepare_ovl right after spf.prepare (every rank alike)."""
    if _S.ok is not None or capturing():
        return
    from bv_core import arf, gbench, spf
    dev = layer.controller_weights[0].device
    w = layer.attn.wo_ud.weight
    pre = [(OPF_ON, "OPF_ON is off"), (spf._S.ok is True, "SPF is off"), (arf._S.ok is True, "AR1 is off"),
           (layer.layer_id not in KEEP_BF16, "the checking layer is a BF16 one"), (tuple(w.shape) == (WIDTH, 1536) and w.dtype is torch.bfloat16, f"wo_ud {tuple(w.shape)} {w.dtype}")]
    state = [all(ok for ok, _ in pre), next((why for ok, why in pre if not ok), "")]
    out = {}

    def stage(name, fn):
        if not state[0]:
            state[0], state[1] = agreed(False, state[1], agree, dev)
            return
        try:
            out[name] = fn()
        except Exception as exc:
            state[0], state[1] = False, f"{name}: {type(exc).__name__}: {str(exc)[:240]}"
        state[0], state[1] = agreed(state[0], state[1], agree, dev)

    def kernels():
        m = module()
        if int(m.grid()) != arf._S.grid["AR1"] or int(m.words()) != arf._S.words["AR1"]:
            raise ValueError(f"grid / words {int(m.grid())} / {int(m.words())} are not AR1's")

    stage("kernels", kernels)
    stage("local", lambda: _local_check(w, dev, arf._S.grid["AR1"]))
    gbench._empty()
    stage("pair", lambda: _pair_check(w, dev))
    gbench._empty()
    if state[0]:
        try:
            _S.times = _timing(w, dev)
        except Exception as exc:
            _S.times = f"timing failed: {type(exc).__name__}: {str(exc)[:120]}"
        gbench._empty()
    _S.ok = bool(state[0])
    if _S.ok:
        le, graphs = out["local"]
        _S.why = ("FP8 product rows (rows: against FP32 on the codes mean/worst, against BF16 mean/worst) " + ", ".join(f"{r}: {a:.1e}/{b:.1e}, {c:.2e}/{d:.2e}" for r, a, b, c, d in le)
                  + f"; {graphs} graph replays bit-equal; two ranks against AR1 BF16 " + ", ".join(f"{r}: {a:.2e}/{b:.2e}" for r, a, b in out["pair"])
                  + "; reduce-scatter = all-reduce on own rows, AR1 intact after, slots empty; " + _S.times)
        for key, wo in list(_S.mods.items()):
            if key not in _S.w8:
                _S.w8[key] = _weights(wo.weight)
        _S.conv = bool(CONV_ON)
        _S.plain, arf.launch1 = arf.launch1, _launch1
    else:
        _S.why = state[1]
        _S.mods.clear()
    levlog.line("OPF", "verdict", ok=_S.ok, bits=False, why=_S.why, layers_bf16=sorted(KEEP_BF16), weight_mib=round(sum(c.numel() for c, _ in _S.w8.values()) / 2 ** 20, 1))
    say(f"OPF {'ON (LOSSY: o_proj on FP8 e4m3 inside the reduce-scatter from ' + str(MIN_ROWS) + ' rows; layer 12 BF16)' if _S.ok else 'OFF (AR1 BF16)'}: {_S.why}")


def status():
    return f"on {_S.ok} ({_S.why[:160]}); served {_S.served}, weight codes {len(_S.w8)} layers ({sum(c.numel() for c, _ in _S.w8.values()) / 2 ** 20:.0f} MiB)"
