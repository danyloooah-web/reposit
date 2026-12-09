import contextlib
import os
import threading
import torch
import triton
import triton.language as tl
from bv_core import levlog
from bv_moe import swq3
from bv_moe.swq3 import TILE, WARP, _block_max, _store_block

MSN_ON = True
LINE = 3584
MIN_TOKENS, MAX13, MAX2 = 384, 20480, 6144
MSN3_ON, MIN3, MAX3 = True, 320, 2560
SORTED = 513
CAPS = (4.0, 25.0)
SCALE_BYTES = (104, 246)
REPEATS = 3
TEST = ((513, 0.0), (1024, 0.5), (2048, 0.5), (4096, 0.0))
W2L_ON, W2L_MAX = True, 20480
MSNL_ON, MINL = True, 2560
TESTL = ((2560, 0.5), (4096, 0.0), (8192, 0.5))
TEST3 = ((320, 0.0), (448, 0.5), (1024, 1.0), (2048, 0.5))
N3N_ON, N3N_MAX, N3N_TIMES = True, 512, (320, 448)
N3N_PIN = True  # r4x19: N3N serves when its bit check passes on both ranks; its two timings are logged only (one rank's 448-token
                # run missed today's by a hair in 20 of 116 boots and switched it off; mean gain 1.17 at 320 tokens, 1.05 at 448)
MSNM_ON, MINM, MINLL = True, 1024, 2048
N3L_ON, N3L_SIZES, N3L_SKEWS, N3L_GAIN, TEST3L = True, (192, 224, 256, 288), (0.0, 1.0), 1.0, ((192, 0.5),)
MSNM_TIMES, LL_TIMES = (1024, 1536), (2048, 2304)
TESTM, TESTLL = ((1024, 0.5), (1536, 0.0), (1792, 1.0)), ((2048, 0.5), (2304, 0.0))
MSNM_FLAGS = ("-DMSNL_NS=bv_msnm", "-DMSNL_WGS=3", "-DMSNL_CMAX=2", "-DMSNL_CREG=152")
_CUH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "msn.cuh")
_CUH3 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "msn3.cuh")
_CUHL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "msnl.cuh")


class _S:
    mod = {}
    grid = {}
    thread = None
    mod3 = {}
    grid3 = {}
    thread3 = None
    ok3 = None
    eq3 = False
    why3 = ""
    narrow3 = False
    whyn = ""
    served3 = 0
    modl = {}
    gridl = {}
    threadl = None
    okl = None
    eql = False
    whyl = ""
    servedl = 0
    modm = {}
    gridm = {}
    threadm = None
    okm = False
    whym = ""
    lowl = False
    whyll = ""
    low3 = None
    whylow = ""
    servedm = 0
    ok = None
    eq = False
    why = ""
    mods = set()
    now = False
    now2 = False
    served = 0
    w2 = 0
    off = []
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_msn] {msg}", flush=True)


def _load():
    from sglang.kernels.jit.utils import load_jit
    for w13 in (True, False):
        try:
            c = "true" if w13 else "false"
            _S.mod[w13] = load_jit("bv_msn", c, cuda_files=[_CUH], cuda_wrappers=[("run", f"bv_msn::run<{c}>"), ("grid", f"bv_msn::grid<{c}>")])
        except Exception as exc:
            _S.mod[w13] = exc


def _load_lean(mods, ns, cuh, flags=()):
    from sglang.kernels.jit.utils import load_jit
    for w13 in (True, False):
        try:
            c = "true" if w13 else "false"
            extra = {"extra_cuda_cflags": list(flags)} if flags else {}
            mods[w13] = load_jit(ns, c, cuda_files=[cuh], cuda_wrappers=[("run", f"{ns}::run<{c}>"), ("grid", f"{ns}::grid<{c}>")], **extra)
        except Exception as exc:
            mods[w13] = exc


def _load3():
    _load_lean(_S.mod3, "bv_msn3", _CUH3)


def _loadl():
    _load_lean(_S.modl, "bv_msnl", _CUHL)


def _loadm():
    _load_lean(_S.modm, "bv_msnm", _CUHL, MSNM_FLAGS)


def prebuild():
    if MSN_ON and MSN3_ON and _S.thread3 is None and torch.cuda.is_available():
        _S.thread3 = threading.Thread(target=_load3, daemon=True, name="bv_msn3_build")
        _S.thread3.start()
    if MSN_ON and MSNM_ON and _S.threadm is None and torch.cuda.is_available():
        _S.threadm = threading.Thread(target=_loadm, daemon=True, name="bv_msnm_build")
        _S.threadm.start()
    if MSN_ON and MSNL_ON and _S.threadl is None and torch.cuda.is_available():
        _S.threadl = threading.Thread(target=_loadl, daemon=True, name="bv_msnl_build")
        _S.threadl.start()
    if _S.thread is not None or not MSN_ON or not torch.cuda.is_available():
        return
    _S.thread = threading.Thread(target=_load, daemon=True, name="bv_msn_build")
    _S.thread.start()


def build():
    prebuild()
    if _S.thread is not None:
        _S.thread.join()
    if not _S.mod:
        _load()
    for w13 in (True, False):
        if isinstance(_S.mod[w13], Exception):
            raise _S.mod[w13]
        n = int(_S.mod[w13].grid())
        if n < 2:
            raise ValueError(f"no cluster of two fits ({n})")
        _S.grid[w13] = n


def build_lean(kind):
    prebuild()
    thread, load, mods, grid = {"3": (_S.thread3, _load3, _S.mod3, _S.grid3), "l": (_S.threadl, _loadl, _S.modl, _S.gridl), "m": (_S.threadm, _loadm, _S.modm, _S.gridm)}[kind]
    if thread is not None:
        thread.join()
    if not mods:
        load()
    for w13 in (True, False):
        if isinstance(mods[w13], Exception):
            raise mods[w13]
        n = int(mods[w13].grid())
        if n < 2:
            raise ValueError(f"no thread block fits ({n})")
        grid[w13] = n


def first():
    return MIN3 if _S.ok3 is True else MIN_TOKENS


def low(tokens):
    return tokens in (_S.low3 or ()) and levlog.arm("N3L") is not False


def three(tokens):
    on = _S.ok3 is True and (MIN3 <= tokens < MAX3 or low(tokens)) and (tokens < MIN_TOKENS or levlog.arm("MSN3") is not False)
    if MIN3 <= tokens < MAX3:
        levlog.count("MSN3", on)
    return on


def large(tokens):
    on = _S.okl is True and tokens >= MINL and levlog.arm("MSNL") is not False
    if tokens >= MINL:
        levlog.count("MSNL", on)
    return on


def kind_of(tokens):
    if three(tokens):
        return "m" if _S.okm is True and MINM <= tokens < MINLL else "l" if _S.lowl is True and tokens >= MINLL else "3"
    return "l" if large(tokens) else ""


def takes(experts, tokens):
    return MSN_ON and _S.ok is True and (first() <= tokens < MAX13 or low(tokens)) and id(experts) in _S.mods and levlog.arm("MSN") is not False


def line(experts, tokens):
    return max(first(), SORTED) if takes(experts, tokens) else LINE


def long2(experts, tokens):
    return W2L_ON and MSN_ON and _S.ok is True and _S.okl is True and id(experts) in _S.mods and MAX2 <= tokens < W2L_MAX and levlog.arm("W2L") is not False


def skips(experts, name, tokens):
    return (takes(experts, tokens) and tokens < (MAX13 if name == "w13" else MAX2)) or (name == "w2" and long2(experts, tokens))


@contextlib.contextmanager
def active(experts, tokens):
    saved, _S.now = (_S.now, _S.now2), takes(experts, tokens)
    _S.now2 = long2(experts, tokens)
    if MSN_ON and id(experts) in _S.mods and first() <= tokens < MAX13:
        levlog.count("MSN", _S.now)
    if MSN_ON and id(experts) in _S.mods and tokens in (_S.low3 or ()):
        levlog.count("N3L", _S.now)
    if MSN_ON and id(experts) in _S.mods and MAX2 <= tokens < W2L_MAX:
        levlog.count("W2L", _S.now2)
    try:
        yield
    finally:
        _S.now, _S.now2 = saved


def here(tokens):
    return _S.now and (first() <= tokens < MAX13 or low(tokens))


def here2(tokens):
    return _S.now2 and MAX2 <= tokens < W2L_MAX


def arrays(marlin, plan, out_size, width):
    words, scales, _ = marlin
    ext = getattr(plan, "ext", None)
    if ext is None:
        return (words, scales), (words, scales), words.shape[0], words.shape[0]
    far = ext.remote[(out_size, width)]
    return ((words, scales), far, ext.num_local, ext.n) if ext.rank == 0 else (far, (words, scales), ext.k, ext.n)


class Deferred:
    __slots__ = ("xs", "marlin", "plan")

    def __init__(self, xs, marlin, plan):
        self.xs, self.marlin, self.plan = xs, marlin, plan


def defer(xs, marlin, out_size, plan):
    return torch.empty(1, dtype=torch.bfloat16, device=xs.device).expand(xs.shape[0], out_size), Deferred(xs, marlin, plan)


def _run(w13, xs, pair, pair2, n0, experts, plan, out=None, y=None, amax=None, gammas=None, scales=(None, None, None), top_k=1, kind=None, narrow=None):
    ptr = lambda t: 0 if t is None else t.data_ptr()
    kind = kind_of(xs.shape[0] // 8) if kind is None else kind
    _S.served3 += kind == "3"
    _S.servedl += kind == "l"
    _S.servedm += kind == "m"
    mod, grid = {"3": (_S.mod3, _S.grid3), "l": (_S.modl, _S.gridl), "m": (_S.modm, _S.gridm), "": (_S.mod, _S.grid)}[kind]
    tail = (int(_S.narrow3 is True and xs.shape[0] // 8 < N3N_MAX) if narrow is None else int(narrow),) if kind == "3" else ()
    mod[w13].run(xs, pair[0].data_ptr(), pair[1].data_ptr(), pair2[0].data_ptr(), pair2[1].data_ptr(), int(n0), int(experts), ptr(out), ptr(y), ptr(amax), plan.offsets.data_ptr(), plan.dst2src.data_ptr(), ptr(gammas), *(ptr(s) for s in scales), int(top_k), grid[w13], *tail)


def run(d, gammas, scales, num_local, top_k, caps):
    if tuple(float(c) for c in caps) != CAPS or gammas.dtype != torch.float32 or not gammas.is_contiguous() or any(t.dtype != torch.float32 or not t.is_contiguous() for t in scales):
        raise RuntimeError(f"ink MSN: caps {tuple(caps)} or the weights' layout")
    rows, width = d.xs.shape
    first, second, n0, experts = arrays(d.marlin, d.plan, 2304, width)
    if experts != num_local or d.plan.offsets.numel() != experts + 1:
        raise RuntimeError(f"ink MSN: {experts} experts, {num_local} asked, {d.plan.offsets.numel()} offsets")
    y = torch.empty((rows, 1152), dtype=torch.bfloat16, device=d.xs.device)
    from bv_moe import rfp as _rfp
    row_amax = _rfp.zeros(rows, d.xs.device)
    _run(True, d.xs, first, second, n0, experts, d.plan, y=y, amax=row_amax, gammas=gammas, scales=scales, top_k=top_k)
    _S.served += 1
    return quantize(y, row_amax, d.plan, num_local, caps)


def w2_rows(hidden, marlin, out_size, plan):
    rows, width = hidden.shape
    first, second, n0, experts = arrays(marlin, plan, out_size, width)
    out = torch.empty((rows, out_size), dtype=torch.bfloat16, device=hidden.device)
    _run(False, hidden, first, second, n0, experts, plan, out=out)
    _S.w2 += 1
    return out


def _low_arms(experts, tokens, skew, device):
    from bv_base import fake_quant2, fake_quant_sorted, moe_combine, swiglu_fq2
    from bv_moe import mdg3
    from sglang.kernels.ops.gemm import inkling2_marlin_sm90 as m90
    marlin, nl, ng = experts._marlin, int(experts.w13_weight.shape[0]), int(experts.num_global_experts)
    start = int(experts.ep_rank) * nl
    p, ids, _ = _plan(tokens, skew, 2, ng, start, nl, device)
    g = torch.Generator(device=device).manual_seed(774 + tokens)
    x = (torch.randn((tokens, 2304), generator=g, device=device) * 0.5).to(torch.bfloat16)
    gam = torch.rand(tokens * 8, generator=g, device=device)
    table = m90.route(p.counts, p.offsets, tokens * 8, tokens, p.dst2src, block_size=mdg3.BLOCK)
    def w13s(amax):
        return amax, experts.w13_amax, experts.w13_outer_scale_denominator
    def w2s(amax):
        return amax, experts.w2_amax, experts.w2_outer_scale_denominator
    def today():
        xq, xa = fake_quant2.fake_quantize(x, num_warps=4)
        h, ha = swiglu_fq2.swiglu_fake_quantize(mdg3.launch(marlin["w13"], "w13", xq, table, 8), ids, gam, w13s(xa), start, nl, 8, CAPS)
        return m90.source_partial(mdg3.launch(marlin["w2"], "w2", h, table, 1), ids, w2s(ha), start, nl, 8)
    def new():
        src2dst = moe_combine.inverse(p.dst2src)
        xs, xa = fake_quant_sorted.fake_quantize_sorted(x, p, src2dst)
        h, ha = run(Deferred(xs, marlin["w13"], p), gam, w13s(xa), nl, 8, CAPS)
        out = torch.empty((tokens, 2304), dtype=torch.float32, device=device)
        return moe_combine.sorted_partial(w2_rows(h, marlin["w2"], 2304, p), p, ids, w2s(ha), start, nl, 8, out, src2dst)
    return today, new


def prepare_low(experts, fmt, agree, capturing):
    if _S.low3 is not None or not MSN_ON or fmt != "nvfp4" or capturing():
        return
    from bv_core import gbench
    from bv_moe import mdg3
    from bv_base import moe_route
    wins, why, cases = set(), "off", []
    try:
        device, nl = experts.w13_amax.device, int(experts.w13_weight.shape[0])
        sizes = [t for t in N3L_SIZES if mdg3.would(t, fmt, nl)]
        if N3L_ON and _S.ok is True and _S.ok3 is True and id(experts) in _S.mods and sizes:
            narrow = int(_S.narrow3 is True)
            good, why = _check(experts, moe_route._SCRATCH[device], device, kind="3", narrow=narrow, cases=TEST3L)
            if good:
                _S.low3 = tuple(sizes)
                for t in sizes:
                    a = b = 0.0
                    for skew in N3L_SKEWS:
                        today, new = _low_arms(experts, t, skew, device)
                        a, b = a + gbench.graph_us(today, device), b + gbench.graph_us(new, device)
                    cases.append([[t], round(a / len(N3L_SKEWS), 1), round(b / len(N3L_SKEWS), 1), a >= N3L_GAIN * b])
                    if a >= N3L_GAIN * b:
                        wins.add(t)
                why += "; MDG3 / msn3 us (fake quantization .. partial sums) " + ", ".join(f"{c[0][0]}: {c[1]} / {c[2]}" for c in cases)
                gbench._empty()
    except Exception as exc:
        wins, why = set(), f"{type(exc).__name__}: {str(exc)[:240]}"
    _S.low3 = tuple(t for t in N3L_SIZES if agree(experts, t in wins))
    _S.whylow = why
    levlog.line("N3L", "timing", cases=cases, failed="")
    levlog.line("N3L", "verdict", ok=bool(_S.low3), bits=bool(cases), why=why)
    say(f"N3L {'ON' if _S.low3 else 'OFF'}: {why}; serves {_S.low3} tokens")


@triton.jit
def _y_quarter(Y, offset, QUARTER: tl.constexpr, live):
    ptr = Y + offset[:, None] + (4 * QUARTER + tl.arange(0, 4))[None, :]
    if live is None:
        values = tl.load(ptr)
    else:
        values = tl.load(ptr, mask=live[:, None], other=0)
    return values.to(tl.float32)


@triton.jit
def _quantize_sorted(Y, RowAmax, Dst2src, Offsets, Q, YAmax, num_local, N: tl.constexpr, ROWS: tl.constexpr):
    TAIL: tl.constexpr = WARP // ROWS
    first = tl.program_id(0).to(tl.int64) * ROWS
    lo = tl.load(Offsets).to(tl.int64)
    live = tl.load(Offsets + num_local).to(tl.int64) - lo - first
    if live <= 0:
        return
    lane = tl.arange(0, WARP)
    tail_row = lane // TAIL
    tail_amax = tl.zeros((WARP,), tl.float32)
    for r in range(ROWS):
        if r < live:
            row = first + r
            src = tl.load(Dst2src + lo + row).to(tl.int64)
            amax = tl.load(RowAmax + row)
            tl.store(YAmax + src, amax)
            tail_amax = tl.where(tail_row == r, amax, tail_amax)
            outer = amax * (1.0 / 1536.0)
            for half in tl.static_range(2):
                x = row * N + 16 * lane + half * TILE
                a0 = _y_quarter(Y, x, 0, None)
                a1 = _y_quarter(Y, x, 1, None)
                a2 = _y_quarter(Y, x, 2, None)
                a3 = _y_quarter(Y, x, 3, None)
                _store_block(Q, x, None, a0, a1, a2, a3, _block_max(a0, a1, a2, a3), amax, outer)
    tail_live = tail_row < live
    tail_x = (first + tail_row) * N + (N - 16 * TAIL) + 16 * (lane % TAIL)
    t0 = _y_quarter(Y, tail_x, 0, tail_live)
    t1 = _y_quarter(Y, tail_x, 1, tail_live)
    t2 = _y_quarter(Y, tail_x, 2, tail_live)
    t3 = _y_quarter(Y, tail_x, 3, tail_live)
    _store_block(Q, tail_x, tail_live, t0, t1, t2, t3, _block_max(t0, t1, t2, t3), tail_amax, (tail_amax * (1.0 / 1536.0))[:, None])


Q7_ON, Q7_ROWS, Q7_LANES, Q7_WARPS = True, 7, 512, 16     # r4mm1 MQ7: rows a program, lanes (>= 7 x 72), warps
Q7_TEST = ((96, 0.0), (288, 1.0), (512, 0.5), (1024, 0.0), (2560, 1.0))


class _Q7:
    ok = None
    why = ""
    served = 0


@triton.jit
def _quantize_rows7(Y, RowAmax, Dst2src, Offsets, Q, YAmax, num_local, N: tl.constexpr, RP: tl.constexpr,
                    LANES: tl.constexpr):
    """r4mm1 MQ7: _quantize_sorted's arithmetic with RP routed rows a program and one 16-column NVFP4 block a lane
    (RP * N / 16 <= LANES live lanes): a lane's four [., 4] quarters through _block_max and swq3._store_block, the
    row's amax and outer scale per lane (as _quantize_sorted's tail call passes them); YAmax[src] by the row's first
    lane. Each lane loads its own block before storing it: in place (Q = Y) as today."""
    BPR: tl.constexpr = N // 16
    first = tl.program_id(0).to(tl.int64) * RP
    lo = tl.load(Offsets).to(tl.int64)
    rows_live = tl.load(Offsets + num_local).to(tl.int64) - lo
    if first >= rows_live:
        return
    lane = tl.arange(0, LANES)
    row = first + lane // BPR
    live = (lane < RP * BPR) & (row < rows_live)
    amax = tl.load(RowAmax + row, mask=live, other=0.0)
    x = row * N + 16 * (lane % BPR)
    a0 = _y_quarter(Y, x, 0, live)
    a1 = _y_quarter(Y, x, 1, live)
    a2 = _y_quarter(Y, x, 2, live)
    a3 = _y_quarter(Y, x, 3, live)
    lead = live & (lane % BPR == 0)
    src = tl.load(Dst2src + lo + row, mask=lead, other=0).to(tl.int64)
    tl.store(YAmax + src, amax, mask=lead)
    _store_block(Q, x, live, a0, a1, a2, a3, _block_max(a0, a1, a2, a3), amax, (amax * (1.0 / 1536.0))[:, None])


def _q7_launch(y, row_amax, plan, num_local, q, amax):
    total, width = y.shape
    _quantize_rows7[(triton.cdiv(total, Q7_ROWS),)](y, row_amax, plan.dst2src, plan.offsets, q, amax, num_local, width,
                                                    Q7_ROWS, Q7_LANES, num_warps=Q7_WARPS, enable_fp_fusion=False)


def _prepare_q7(experts, agree):
    """r4mm1: MQ7 against _quantize_sorted at Q7_TEST (sizes / skews of this rank's plan), direct and CUDA-graph
    replayed: Q values of every row and YAmax of the routed rows, bit for bit; ranks agree; else today's kernel."""
    ok, why = False, "off"
    try:
        if not Q7_ON:
            raise ValueError("switch Q7_ON off")
        device, nl, ng = experts.w13_amax.device, int(experts.w13_weight.shape[0]), int(experts.num_global_experts)
        start, width, n = int(experts.ep_rank) * nl, 1152, 0
        rows = swq3.rows_a_program(width, CAPS)
        for tokens, skew in Q7_TEST:
            p, _, live = _plan(tokens, skew, 3, ng, start, nl, device)
            total = tokens * 8
            g = torch.Generator(device=device).manual_seed(990 + tokens)
            y = (torch.randn((total, width), generator=g, device=device) *
                 torch.exp(torch.randn((total, 1), generator=g, device=device))).to(torch.bfloat16)
            ra = y.float().abs().amax(dim=1).contiguous()
            want, want_a = y.clone(), torch.full((total,), float("nan"), dtype=torch.float32, device=device)
            _quantize_sorted[(triton.cdiv(total, rows),)](want, ra, p.dst2src, p.offsets, want, want_a, nl, width, rows, num_warps=1, enable_fp_fusion=False)
            got, got_a = y.clone(), torch.full_like(want_a, float("nan"))
            lo = int(p.offsets[0])
            src = p.dst2src[lo: lo + live].to(torch.int64)
            def same():
                torch.cuda.synchronize(device)
                return torch.equal(got.view(torch.int16), want.view(torch.int16)) and torch.equal(got_a[src].view(torch.int32), want_a[src].view(torch.int32))
            _q7_launch(got, ra, p, nl, got, got_a)
            if not same():
                raise ValueError(f"{tokens} tokens, skew {skew}: {int((got.view(torch.int16) != want.view(torch.int16)).sum())} values differ from _quantize_sorted")
            from bv_core import gbench as _gb  # r4st: the device's one check stream
            side = _gb.stream(device)
            side.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(side):
                _q7_launch(got, ra, p, nl, got, got_a)
            torch.cuda.current_stream(device).wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                _q7_launch(got, ra, p, nl, got, got_a)
            for _ in range(2):
                got.copy_(y)
                got_a.fill_(float("nan"))
                graph.replay()
                if not same():
                    raise ValueError(f"{tokens} tokens, skew {skew}: a graph replay differs from _quantize_sorted")
            del graph, got, got_a, want, want_a, y
            n += 1
        ok, why = True, f"{n} sizes / skews bit-equal to _quantize_sorted (direct and graph-replayed), {Q7_ROWS} rows / {Q7_LANES} lanes a program"
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:240]}"
    _Q7.ok, _Q7.why = bool(agree(experts, ok)), why
    levlog.line("MQ7", "verdict", ok=_Q7.ok, bits=ok, why=why)
    say(f"MQ7 {'ON' if _Q7.ok else 'OFF'}: {why}{'' if _Q7.ok or not ok else ' (a peer rank refused)'}")


def quantize(y, row_amax, plan, num_local, caps):
    total, width = y.shape
    rows = swq3.rows_a_program(width, caps)
    amax = torch.empty(total, dtype=torch.float32, device=y.device)
    if total:
        if _Q7.ok is True and width == 1152:
            _Q7.served += 1
            _q7_launch(y, row_amax, plan, num_local, y, amax)
        else:
            _quantize_sorted[(triton.cdiv(total, rows),)](y, row_amax, plan.dst2src, plan.offsets, y, amax, num_local, width, rows, num_warps=1, enable_fp_fusion=False)
    return y, amax


def _bytes_ok(t):
    b = t.view(torch.uint8)
    return not bool(((b < SCALE_BYTES[0]) | (b > SCALE_BYTES[1])).any())


def _plan(tokens, skew, seed, ng, start, n, device):
    from bv_base import grouped
    g = torch.Generator(device=device).manual_seed(770 + tokens + seed)
    logits = torch.randn((tokens, ng), generator=g, device=device) + skew * 4 * torch.randn((1, ng), generator=g, device=device)
    ids = torch.topk(logits, 8, dim=1).indices.flatten().to(torch.int32)
    d2s = torch.sort(ids, stable=True).indices.to(torch.int32)
    cnt = torch.bincount(ids.to(torch.int64), minlength=ng).to(torch.int32)
    off = torch.zeros(ng + 1, dtype=torch.int32, device=device)
    off[1:] = torch.cumsum(cnt, 0)
    p = grouped.Plan(cnt[start: start + n].contiguous(), off[start: start + n + 1].contiguous(), d2s)
    return p, ids, int(off[start + n] - off[start])


def _check(experts, scratch, device, kind="", narrow=None, cases=None):
    from bv_base import grouped
    marlin, nl, ng, start, n = experts._marlin, int(experts.w13_weight.shape[0]), int(experts.num_global_experts), int(experts.ep_rank) * int(experts.w13_weight.shape[0]), 0
    caps = (experts.gate_cap, experts.up_cap)
    for tokens, skew in cases if cases is not None else {"3": TEST3, "l": TESTL, "": TEST}[kind] if narrow is None else [c for c in TEST3 if c[0] < N3N_MAX]:
        p, ids, live = _plan(tokens, skew, 0, ng, start, nl, device)
        g = torch.Generator(device=device).manual_seed(771 + tokens)
        total = tokens * 8
        xs = (torch.randn((total, 2304), generator=g, device=device) * torch.exp(torch.randn((total, 1), generator=g, device=device))).to(torch.bfloat16)
        gam, xam = torch.rand(total, generator=g, device=device), torch.rand(tokens, generator=g, device=device) * 3 + 0.2
        scales = (xam, experts.w13_amax, experts.w13_outer_scale_denominator)
        offs = (p.offsets[1:] - p.offsets[:1]).to(torch.int32)
        acc = torch._grouped_mm(xs, grouped.unpack(*marlin["w13"][:2], scratch[: nl * 2304 * 2304].view(nl, 2304, 2304)).transpose(-2, -1), offs=offs, out_dtype=torch.bfloat16)
        want, want_a = swq3.swiglu_sorted(acc, p, ids, gam, scales, start, nl, 8, caps)
        del acc
        down = torch._grouped_mm(want, grouped.unpack(*marlin["w2"][:2], scratch[: nl * 2304 * 1152].view(nl, 2304, 1152)).transpose(-2, -1), offs=offs, out_dtype=torch.bfloat16)
        lo = int(p.offsets[0])
        src = p.dst2src[lo: lo + live].to(torch.int64)
        for cut in (nl, 8, nl - 8):
            for rep in range(REPEATS):
                noise = torch.empty(total * 256, dtype=torch.int32, device=device).random_()
                del noise
                two = lambda name: ((marlin[name][0][:cut], marlin[name][1][:cut]), ((marlin[name][0][cut:], marlin[name][1][cut:]) if cut < nl else marlin[name][:2]))
                y, ra = torch.full((total, 1152), float("nan"), dtype=torch.bfloat16, device=device), torch.zeros(total, dtype=torch.float32, device=device)
                a, b = two("w13")
                _run(True, xs + 0, a, b, cut, nl, p, y=y, amax=ra, gammas=gam, scales=scales, top_k=8, kind=kind, narrow=narrow)
                got, got_a = quantize(y, ra, p, nl, caps)
                if not (torch.equal(got[:live].view(torch.int16), want[:live].view(torch.int16)) and torch.equal(got_a[src].view(torch.int32), want_a[src].view(torch.int32))):
                    return False, f"w13 + SwiGLU at {tokens} tokens, {cut} experts in the first array: {int((got[:live].view(torch.int16) != want[:live].view(torch.int16)).sum())} values differ"
                out = torch.full((total, 2304), float("nan"), dtype=torch.bfloat16, device=device)
                a, b = two("w2")
                _run(False, got, a, b, cut, nl, p, out=out, kind=kind, narrow=narrow)
                if not torch.equal(out[:live].view(torch.int16), down[:live].view(torch.int16)):
                    return False, f"w2 at {tokens} tokens, {cut} experts in the first array: {int((out[:live].view(torch.int16) != down[:live].view(torch.int16)).sum())} values differ"
                n += 1
    return True, f"{n} calls equal to unpack + torch._grouped_mm + swiglu_fq3"


def _gate(experts, scratch, device, check, sizes, old, new, pin=False):
    from bv_core import gbench
    ok, why = _check(experts, scratch, device, **check)
    if not ok:
        return False, why
    w, w2, nl, ng = experts._marlin["w13"][:2], experts._marlin["w2"][:2], int(experts.w13_weight.shape[0]), int(experts.num_global_experts)
    times = []
    for tokens in sizes:
        p, _, _ = _plan(tokens, 0.0, 1, ng, int(experts.ep_rank) * nl, nl, device)
        g = torch.Generator(device=device).manual_seed(772 + tokens)
        xs = torch.randn((tokens * 8, 2304), generator=g, device=device).to(torch.bfloat16)
        scales = (torch.rand(tokens, generator=g, device=device) + 0.2, experts.w13_amax, experts.w13_outer_scale_denominator)
        gam, y, ra = torch.rand(tokens * 8, generator=g, device=device), torch.empty((tokens * 8, 1152), dtype=torch.bfloat16, device=device), torch.zeros(tokens * 8, dtype=torch.float32, device=device)
        out = torch.empty((tokens * 8, 2304), dtype=torch.bfloat16, device=device)
        def visit(arm, p=p, xs=xs, scales=scales, gam=gam, y=y, ra=ra, out=out):
            kind, narrow = arm
            return lambda: (_run(True, xs, w, w, nl, nl, p, y=y, amax=ra, gammas=gam, scales=scales, top_k=8, kind=kind, narrow=narrow), _run(False, y, w2, w2, nl, nl, p, out=out, kind=kind, narrow=narrow))
        times.append((tokens, gbench.graph_us(visit(old), device), gbench.graph_us(visit(new), device)))
    fast = bool(pin) or all(b <= a for _, a, b in times)
    return fast, ", ".join(f"{t} tokens {a:.1f} -> {b:.1f} us" for t, a, b in times) + (" (fixed rule: on when the bit check passes)" if pin else "")


def prepare(experts, fmt, agree, capturing):
    if not MSN_ON or fmt != "nvfp4" or capturing() or _S.ok is False:
        return
    from bv_moe import cut
    from bv_base import moe_route
    ok, why = False, ""
    try:
        marlin, device = experts._marlin, experts.w13_amax.device
        w, w2 = marlin["w13"], marlin["w2"]
        if not (w[0].shape[2] == 2 * 2304 and w2[0].shape[2] == 2 * 2304 and w[0].shape[1] * 16 == 2304 and w2[0].shape[1] * 16 == 1152 and w[0].shape[0] == w2[0].shape[0] <= 64 and tuple(float(c) for c in (experts.gate_cap, experts.up_cap)) == CAPS and all(t.is_contiguous() for m in (w, w2) for t in m[:2])):
            raise ValueError("the experts' shapes or caps are not the ones the kernel is written for")
        ext = cut._S.mods.get(id(experts))
        tensors = [w[1], w2[1]] + ([] if ext is None else [pair[1] for pair in ext.remote.values()])
        if not all(_bytes_ok(t) for t in tensors):
            raise ValueError("a scale byte is not a positive E4M3 scale")
        if _S.ok is None:
            build()
            ok, why = _check(experts, moe_route._SCRATCH[device], device)
        else:
            ok = True
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:240]}"
    ok = bool(agree(experts, ok))
    if _S.ok is None:
        for kind in ("3", "l"):
            good, said = False, "off"
            try:
                if (MSN3_ON if kind == "3" else MSNL_ON) and ok:
                    build_lean(kind)
                    good, said = _check(experts, moe_route._SCRATCH[device], device, kind=kind)
            except Exception as exc:
                good, said = False, f"{type(exc).__name__}: {str(exc)[:240]}"
            both = bool(agree(experts, bool(good)))
            if kind == "3":
                _S.eq3, _S.ok3, _S.why3 = bool(good), both, said
                fast, _S.whyn = False, "off"
                try:
                    if N3N_ON and both:
                        fast, _S.whyn = _gate(experts, moe_route._SCRATCH[device], device, {"kind": "3", "narrow": 1}, N3N_TIMES, ("3", 0), ("3", 1), pin=N3N_PIN)
                except Exception as exc:
                    fast, _S.whyn = False, f"{type(exc).__name__}: {str(exc)[:240]}"
                _S.narrow3 = bool(agree(experts, bool(fast)))
                levlog.line("N3N", "verdict", ok=_S.narrow3, bits=bool(fast), why=_S.whyn)
                say(f"N3N {'ON' if _S.narrow3 else 'OFF'}: {_S.whyn}{'' if _S.narrow3 or not fast else ' (a peer rank refused)'}; {MIN3} .. {N3N_MAX - 1} tokens")
            else:
                _S.eql, _S.okl, _S.whyl = bool(good), both, said
            name, sizes = ("MSN3", f"{MIN3} .. {MAX3 - 1}") if kind == "3" else ("MSNL", f"{MINL} and more")
            levlog.line(name, "verdict", ok=both, bits=bool(good), why=said)
            say(f"{name} {'ON' if both else 'OFF'}: {said}{'' if both or not good else ' (a peer rank refused)'}; {sizes} tokens")
        for kind, cases, sizes in (("m", TESTM, MSNM_TIMES), ("l", TESTLL, LL_TIMES)):
            fast, said = False, "off"
            try:
                if MSNM_ON and _S.ok3 is True and (kind == "m" or _S.okl is True):
                    if kind == "m":
                        build_lean("m")
                    fast, said = _gate(experts, moe_route._SCRATCH[device], device, {"kind": kind, "cases": cases}, sizes, ("3", 0), (kind, 0))
            except Exception as exc:
                fast, said = False, f"{type(exc).__name__}: {str(exc)[:240]}"
            on = bool(agree(experts, bool(fast)))
            if kind == "m":
                _S.okm, _S.whym = on, said
            else:
                _S.lowl, _S.whyll = on, said
            name, lo, hi = ("MSNM", MINM, MINLL) if kind == "m" else ("MSNLL", MINLL, MAX3)
            levlog.line(name, "verdict", ok=on, bits=bool(fast), why=said)
            say(f"{name} {'ON' if on else 'OFF'}: {said}{'' if on or not fast else ' (a peer rank refused)'}; {lo} .. {hi - 1} tokens")
    if _S.ok is None:
        _S.ok, _S.eq, _S.why = ok, ok, why or "a peer rank refused"
        levlog.line("MSN", "verdict", ok=ok, bits=ok, why=_S.why)
        say(f"MSN {'ON' if ok else 'OFF'}: {_S.why}")
        if ok:
            _prepare_q7(experts, agree)
        torch.cuda.empty_cache()
    if ok:
        _S.mods.add(id(experts))
    else:
        _S.off.append(why or "a peer rank refused")
        say(f"MSN OFF for a module: {_S.off[-1]}")
