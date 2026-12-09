import os
import threading
import time
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

SPX_ON = True
MIN_GAIN = 1.03
CANDS = ((256, 1), (256, 2), (512, 2), (512, 4), (1024, 4))
BANDS = ((1, 32, 16), (33, 96, 64), (97, 192, 128), (193, 512, 256))
TOP_K = 8
SEED = 20261127
INTERPRET = False
EX_ON = True
EX_TOKENS = tuple(range(8, 129, 8))
WIDTH, REGION = 2304, 128 * 5 * 128 * 4
TIMEOUT_MS = 120000
_CUH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "spx.cuh")


class _S:
    choice = {}
    gated = None
    said = []
    mod = None
    thread = None
    ex = None
    sites = {}


def _say(msg):
    _S.said.append(msg)
    print(f"[bv_spx] {msg}", flush=True)


def _load():
    from sglang.kernels.jit.utils import load_jit
    try:
        _S.mod = load_jit("bv_spx", "1", cuda_files=[_CUH], cuda_wrappers=[(f, f"bv_spx::{f}") for f in ("run", "resident")])
    except Exception as exc:
        _S.mod = exc


def prebuild():
    if _S.thread is not None or not EX_ON or not torch.cuda.is_available():
        return
    _S.thread = threading.Thread(target=_load, daemon=True, name="bv_spx_build")
    _S.thread.start()


@triton.jit
def _spx(X, Ids, XAmax, WAmax, WDenominator, Y, start, num_local, TOP_K: tl.constexpr, N: tl.constexpr,
         BLOCK: tl.constexpr, USE_PDL: tl.constexpr, INTERP: tl.constexpr = False, EVEN: tl.constexpr = False):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    token = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < N
    denominator = 1536.0 * tl.load(WDenominator)
    if INTERP:
        rcp = 1.0 / denominator
    else:
        rcp = libdevice.rcp_rn(denominator)
    total = tl.zeros((BLOCK,), tl.float32)
    for k in tl.static_range(TOP_K):
        row = token * TOP_K + k
        expert = tl.load(Ids + row) - start
        local = (expert >= 0) & (expert < num_local)
        if EVEN:
            x = tl.load(X + row * N + cols)
        else:
            x = tl.load(X + row * N + cols, mask, other=0)
        scale = (tl.load(XAmax + row) * tl.load(WAmax + tl.where(local, expert, 0))) * rcp
        x = (x * scale).to(tl.bfloat16)
        total = tl.where(local, total + x.to(tl.float32), total)
    if EVEN:
        tl.store(Y + token * N + cols, total)
    else:
        tl.store(Y + token * N + cols, total, mask)


def band(tokens):
    return next((i for i, b in enumerate(BANDS) if b[0] <= tokens <= b[1]), None)


def serves(x, ids, scales, top_k, out, pdl):
    g = _S.gated
    if (not SPX_ON or g is None or not _S.choice or scales[0] is None or top_k != TOP_K or x.dim() != 2
            or x.shape[1] != g[0] or pdl not in g[1] or not x.is_contiguous() or x.dtype != torch.bfloat16
            or x.shape[0] % TOP_K or ids.dtype != torch.int32 or not ids.is_contiguous()
            or out is None or out.dtype != torch.bfloat16 or not out.is_contiguous()
            or out.shape != (x.shape[0] // TOP_K, x.shape[1])):
        return None
    b = band(x.shape[0] // TOP_K)
    return None if b is None else _S.choice.get(b)


def source_partial(x, ids, scales, start, num_local, top_k, out, cfg, pdl=False):
    tokens = x.shape[0] // top_k
    block, warps = cfg
    if out.numel():
        opts = {"num_warps": warps, "enable_fp_fusion": False}
        if pdl:
            opts["launch_pdl"] = True
        _spx[(tokens, triton.cdiv(x.shape[1], block))](x, ids, *scales, out, start, num_local, top_k, x.shape[1],
                                                      block, bool(pdl), INTERPRET, x.shape[1] % block == 0, **opts)
    return out


def claims(tokens, x, ids, top_k):
    return (_S.ex is not None and tokens in EX_TOKENS and top_k == TOP_K and x.dim() == 2 and x.shape == (tokens * TOP_K, WIDTH)
            and x.dtype == torch.bfloat16 and ids.dtype == torch.int32 and ids.numel() == x.shape[0])


def combine(module, x, ids, scales, start, num_local, pdl):
    if not x.is_contiguous() or x.data_ptr() % 16:
        x = x.clone(memory_format=torch.contiguous_format)
    ids = ids.contiguous()
    scales = tuple(None if t is None else t.contiguous() for t in scales)
    out = torch.empty((x.shape[0] // TOP_K, WIDTH), dtype=torch.bfloat16, device=x.device)
    recv, peer, seq = _S.ex
    p = [0 if t is None else t.data_ptr() for t in scales]
    site = _S.sites.setdefault(id(getattr(module, "real", module)), len(_S.sites) % 256)
    _S.mod.run(x, ids.data_ptr(), *p, recv.data_ptr(), peer, seq.data_ptr(), out.data_ptr(), REGION, int(start), int(num_local), site, TIMEOUT_MS,
               int(scales[0] is not None), int(bool(pdl)))
    return out


def prepare_ex(module, group, stock, pdl=False):
    import torch.distributed as dist
    import torch.distributed._symmetric_memory as symm_mem
    from bv_core import symm
    dev = module._marlin["w13"][0].device
    flag, why, raw, hdl, launches, bad, ex = torch.tensor([0.0, 1.0], device=dev), "", None, None, 0, 0, None
    def agreed(step):
        nonlocal why
        total = flag.clone()
        dist.all_reduce(total, group=group.device_group)
        ok = total[0].item() < 0.5 and total[1].item() > group.world_size - 0.5
        why = why or ("" if ok else f"a peer rank refused at {step}")
        return ok
    try:
        if not EX_ON or group.world_size != 2 or module.output_sizes["w2"] != WIDTH or module.top_k != TOP_K:
            raise ValueError("switch EX_ON off, or not two ranks / top-8 x 2304")
        prebuild()
        if _S.thread is not None:
            _S.thread.join()
        if _S.mod is None:
            _load()
        if isinstance(_S.mod, Exception):
            raise _S.mod
        spare = int(_S.mod.resident(dev.index))
        if spare < 0:
            raise ValueError(f"{-spare} programs of a 128-token launch would not be resident")
        with torch.inference_mode(False), torch.no_grad():
            raw = symm_mem.empty(2 * REGION, dtype=torch.int32, device=dev)
    except Exception as exc:
        flag[0], why = 1.0, f"{type(exc).__name__}: {str(exc)[:200]}"
    if agreed("allocation"):
        try:
            with symm.no_multicast():
                hdl = symm_mem.rendezvous(raw, group=group.device_group)
            raw.zero_()
            torch.cuda.synchronize(dev)
            left = int(torch.count_nonzero(raw))
            if left:
                raise ValueError(f"{left} receive words non-zero")
            ex = (raw, hdl.get_buffer(1 - int(hdl.rank), (raw.numel(),), torch.int32).data_ptr(), torch.zeros(128 * 5, dtype=torch.int32, device=dev))
        except Exception as exc:
            flag[0], why = 1.0, f"{type(exc).__name__}: {str(exc)[:200]}"
    if agreed("the zeroed exchange"):
        _S.ex = ex
        try:
            num_local, rank = module.w13_weight.shape[0], int(hdl.rank)
            gen = torch.Generator(device=dev).manual_seed(SEED + 75)
            for tokens in EX_TOKENS:
                for nvfp4 in (True, False):
                    x, ids, scales, start, out = _inputs(tokens, WIDTH, num_local, torch.bfloat16, gen, dev, torch.int32, start=rank * num_local)
                    x = (x.float() * (1 + rank)).to(torch.bfloat16)
                    scales = scales if nvfp4 else (None, None, None)
                    own = stock(x, ids, scales, start, num_local, TOP_K, out=out).view(torch.int32)
                    ref = torch.where(own == 0, 0x8000, own).view(torch.bfloat16).float()
                    dist.all_reduce(ref, group=group.device_group)
                    ref = ref.to(torch.bfloat16).view(torch.int16)
                    for rep in range(2):
                        got = combine(module, x + 0, ids, scales, start, num_local, bool(pdl) and rep > 0)
                        launches += 1
                        bad += not torch.equal(got.view(torch.int16), ref)
            if bad:
                raise ValueError(f"{bad} of {launches} launches differ from stock's sums + the push's sum")
        except Exception as exc:
            flag[0], why = 1.0, f"{type(exc).__name__}: {str(exc)[:200]}"
    if not agreed("the bit checks"):
        _S.ex = None
    _say(f"SPX EX {'ON' if _S.ex else 'OFF'}: " + (why or f"{launches} launches (NVFP4 and MXFP8, {len(EX_TOKENS)} token counts) equal to stock's sums + the push's sum; exchange {4 * raw.numel()} bytes"))


def _inputs(tokens, width, num_local, dtype_out, gen, device, ids_dtype=torch.int32, start=None):
    rows = tokens * TOP_K
    x = (torch.randn((rows, width), generator=gen, device=device) * 8).to(torch.bfloat16)
    x[: max(1, rows // 16)] = 0.0
    x[rows // 16: rows // 8] = -0.0
    x[rows // 8: rows // 4] *= 1e4
    start = num_local if start is None else start
    ids = torch.randint(0, 2 * num_local, (rows,), generator=gen, device=device).to(ids_dtype)
    ids[:TOP_K] = start
    ids[TOP_K: 2 * TOP_K] = (start + num_local) % (2 * num_local)
    x_amax = torch.rand((rows,), generator=gen, device=device) * 30 + 0.01
    w_amax = torch.rand((num_local,), generator=gen, device=device) * 3 + 0.01
    w_den = torch.rand((1,), generator=gen, device=device) + 0.5
    out = torch.empty((tokens, width), dtype=dtype_out, device=device)
    return x, ids, (x_amax, w_amax, w_den), start, out


def _bits(t):
    return t.view(torch.int16) if t.element_size() == 2 else t.view(torch.int32)


def _graph_us(fn, device, reps=32):
    with torch.cuda.device(device):
        from bv_core import gbench as _gb  # r4st: the device's one check stream
        stream = _gb.stream(device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            fn()
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(capture_error_mode="thread_local")
            try:
                for _ in range(reps):
                    fn()
            finally:
                graph.capture_end()
            graph.replay()
            times = []
            for _ in range(5):
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(stream)
                graph.replay()
                b.record(stream)
                b.synchronize()
                times.append(a.elapsed_time(b) * 1000.0 / reps)
        torch.cuda.current_stream(device).wait_stream(stream)
        del graph
    return sorted(times)[2]


def prepare(module, *, stock, pdl=False):
    _S.choice, _S.gated = {}, None
    if not SPX_ON:
        _say("SPX OFF: switch SPX_ON off")
        return
    if torch.cuda.is_current_stream_capturing():
        _say("SPX OFF: first call under CUDA-graph capture")
        return
    t0 = time.monotonic()
    try:
        width = module.output_sizes["w2"]
        num_local = module.w13_weight.shape[0]
        device = module.w13_amax.device
        gen = torch.Generator(device=device).manual_seed(SEED)
        flavours = (False, True) if pdl else (False,)
        for lo, hi, bench in BANDS:
            for tokens in sorted({min(max(lo, 3), hi), bench}):
                for first in (0, num_local):
                    x, ids, scales, start, out = _inputs(tokens, width, num_local, torch.bfloat16, gen, device,
                                                         torch.int32, start=first)
                    want = _bits(stock(x, ids, scales, start, num_local, TOP_K, out=torch.empty_like(out))).clone()
                    for cfg in CANDS:
                        for f in flavours:
                            got = source_partial(x, ids, scales, start, num_local, TOP_K, torch.empty_like(out), cfg, f)
                            if not torch.equal(_bits(got), want):
                                raise ValueError(f"{tokens} tokens {cfg} PDL {f} start {first} differs from stock")
        lines, choice = [], {}
        for i, (lo, hi, bench) in enumerate(BANDS):
            x, ids, scales, start, out = _inputs(bench, width, num_local, torch.bfloat16, gen, device)
            base = _graph_us(lambda: stock(x, ids, scales, start, num_local, TOP_K, out=out), device)
            times = {cfg: _graph_us(lambda cfg=cfg: source_partial(x, ids, scales, start, num_local, TOP_K, out, cfg,
                                                                   pdl), device) for cfg in CANDS}
            best = min(times, key=times.get)
            take = base >= MIN_GAIN * times[best]
            if take:
                choice[i] = best
            lines.append(f"{lo}-{hi} tokens @ {bench}{' pdl' if pdl else ''}: stock {base:.2f} us, "
                         + ", ".join(f"{c[0]}x{c[1]}w {t:.2f}" for c, t in times.items())
                         + (f" -> {best} x{base / times[best]:.2f}" if take else " -> stock"))
        _S.gated, _S.choice = (width, set(flavours)), choice
        for line in lines:
            _say("SPX " + line)
        _say(f"SPX {'ON for bands ' + str(sorted(choice)) if choice else 'OFF (no band faster)'}: bit-equal to stock "
             f"(both EP rank layouts, every candidate and PDL flavour), {time.monotonic() - t0:.1f} s")
    except Exception as e:
        _S.choice, _S.gated = {}, None
        _say(f"SPX OFF: {type(e).__name__}: {str(e)[:200]}")
    finally:
        torch.cuda.empty_cache()
