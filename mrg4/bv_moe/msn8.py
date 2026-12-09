import contextlib
import os
import threading
import torch
import triton
import triton.language as tl
from bv_core import gbench, levlog
from sglang.kernels.ops.moe.inkling2_experts_sm90 import _ue8m0
from sglang.kernels.ops.moe.inkling2_moe import _mxfp8_block

MSN8_ON = True
SIZES = (384, 512, 768, 1024, 1792, 3840, 8192, 16384)
LINE = 3584
MIN_GAIN = 1.02
CAPS = (4.0, 25.0)
NN, K13, K2, TOP_K, MAX_EXPERTS = 2304, 2304, 1152, 8, 96
BLOCK = 256
REPEATS, PAD, POISON = 3, 37, 0x7FC1
TEST = (("uniform", 384), ("skew", 512), ("skew", 1024), ("uniform", 2048), ("edges", 3072), ("edges", 4096), ("skew", 4096))
EDGES = (0, 1, 63, 64, 65, 127, 128, 129, 0, 191, 192, 193, 255, 256, 2, 257, 383, 384, 385, 0, 320, 576)
_CUH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "msn8.cuh")


class _S:
    mod = {}
    grid = {}
    thread = None
    ok = None
    eq = False
    why = ""
    band = None
    mods = set()
    now = None
    failed = False
    fq = 0
    served = 0
    w2 = 0
    off = []
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_msn8] {msg}", flush=True)


def _load():
    from sglang.kernels.jit.utils import load_jit
    for w13 in (True, False):
        try:
            c = "true" if w13 else "false"
            _S.mod[w13] = load_jit("bv_msn8", c, cuda_files=[_CUH], cuda_wrappers=[("run", f"bv_msn8::run<{c}>"), ("grid", f"bv_msn8::grid<{c}>")])
        except Exception as exc:
            _S.mod[w13] = exc


def prebuild():
    if _S.thread is not None or not MSN8_ON or not torch.cuda.is_available():
        return
    _S.thread = threading.Thread(target=_load, daemon=True, name="bv_msn8_build")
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


def takes(experts, tokens):
    if not MSN8_ON or not _S.eq or id(experts) not in _S.mods or not SIZES[0] <= tokens <= SIZES[-1]:
        return False
    arm = levlog.arm("MSN8")
    return arm is not False and (arm is True or (_S.ok is True and _S.band[0] <= tokens < _S.band[1]))


def skips(experts, name, tokens):
    from bv_moe import f8m
    return takes(experts, tokens) or f8m.skips(experts, name, tokens)


@contextlib.contextmanager
def active(experts, tokens):
    saved, _S.now = _S.now, tokens if takes(experts, tokens) else None
    if MSN8_ON and _S.eq and id(experts) in _S.mods and SIZES[0] <= tokens <= SIZES[-1]:
        levlog.count("MSN8", _S.now is not None)
    try:
        yield
    finally:
        _S.now = saved


def here(tokens):
    return _S.now is not None and _S.now == tokens


def _plain(t, dtype, n):
    return t.dtype == dtype and t.is_contiguous() and t.numel() == n


def _fits(xs, plan, width, experts):
    return xs.dim() == 2 and xs.shape[1] == width and _plain(xs, torch.bfloat16, xs.shape[0] * width) and getattr(plan, "ext", None) is None and _plain(plan.offsets, torch.int32, experts + 1) and _plain(plan.dst2src, torch.int32, xs.shape[0])


def _run(w13, xs, pair, pair2, n0, experts, plan, out=None, y=None, gammas=None):
    ptr = lambda t: 0 if t is None else t.data_ptr()
    _S.mod[w13].run(xs, pair[0].data_ptr(), pair[1].data_ptr(), pair2[0].data_ptr(), pair2[1].data_ptr(), int(n0), int(experts), ptr(out), ptr(y), plan.offsets.data_ptr(), plan.dst2src.data_ptr(), ptr(gammas), _S.grid[w13])


def _w13(xs, marlin, plan, gammas, y=None):
    if y is None:
        y = torch.empty((xs.shape[0], NN // 2), dtype=torch.bfloat16, device=xs.device)
    pair = marlin[:2]
    _run(True, xs, pair, pair, pair[0].shape[0], pair[0].shape[0], plan, y=y, gammas=gammas)
    return y


def _w2(hidden, marlin, plan, out=None):
    if out is None:
        out = torch.empty((hidden.shape[0], NN), dtype=torch.bfloat16, device=hidden.device)
    pair = marlin[:2]
    _run(False, hidden, pair, pair, pair[0].shape[0], pair[0].shape[0], plan, out=out)
    return out


def _grouped(xs, marlin, plan, width, scratch):
    from bv_base import fp8_grouped
    words, scales, _ = marlin
    weights = fp8_grouped.weights8(words, scales, words.shape[0], NN, width, scratch)
    offs = (plan.offsets[1:] - plan.offsets[:1]).to(torch.int32)
    return torch._grouped_mm(xs, weights.transpose(-2, -1), offs=offs, out_dtype=torch.bfloat16)


def _fault(what, exc):
    _S.failed = True
    _S.off.append(f"{what}: {type(exc).__name__}: {str(exc)[:160]}")
    say(f"MSN8 falls back on this rank, {_S.off[-1]}")


@triton.jit
def _fake_quantize_mxfp8_sorted(X, XS, Src2dst, Offsets, num_local, xstride, K: tl.constexpr, TOP_K: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + token * xstride + cols).to(tl.float32)
    values, exponent = _mxfp8_block(tl.reshape(x, (BLOCK // 32, 32)))
    y = values.to(tl.float32) * _ue8m0(exponent)[:, None]
    y = tl.reshape(y, (BLOCK,)).to(tl.bfloat16)
    first = tl.load(Offsets).to(tl.int64)
    last = tl.load(Offsets + num_local).to(tl.int64)
    for k in tl.static_range(TOP_K):
        pos = tl.load(Src2dst + token * TOP_K + k).to(tl.int64)
        if (pos >= first) & (pos < last):
            tl.store(XS + (pos - first) * K + cols, y)


def _fq(x, plan, src2dst, xs=None):
    tokens, width = x.shape
    if xs is None:
        xs = torch.empty((src2dst.numel(), width), dtype=torch.bfloat16, device=x.device)
    _fake_quantize_mxfp8_sorted[(tokens, width // BLOCK)](x, xs, src2dst, plan.offsets, plan.offsets.numel() - 1, x.stride(0), width, src2dst.numel() // tokens, BLOCK, num_warps=4, enable_fp_fusion=False)
    return xs


def fake_quantize_sorted(x, plan, src2dst):
    if _S.failed or x.dim() != 2 or x.shape[1] != K13 or x.dtype != torch.bfloat16 or x.stride(1) != 1 or not _plain(plan.dst2src, torch.int32, x.shape[0] * TOP_K) or plan.offsets.dtype != torch.int32 or not plan.offsets.is_contiguous():
        return None
    try:
        xs = _fq(x, plan, src2dst)
    except Exception as exc:
        _fault("the input quantization", exc)
        return None
    _S.fq += 1
    return xs


class Deferred:
    __slots__ = ("xs", "marlin", "plan", "scratch")

    def __init__(self, xs, marlin, plan, scratch):
        self.xs, self.marlin, self.plan, self.scratch = xs, marlin, plan, scratch


def defer(xs, marlin, out_size, plan, scratch):
    return torch.empty(1, dtype=torch.bfloat16, device=xs.device).expand(xs.shape[0], out_size), Deferred(xs, marlin, plan, scratch)


def run(d, gammas, num_local, caps):
    words, rows = d.marlin[0], d.xs.shape[0]
    if not _S.failed and _fits(d.xs, d.plan, K13, words.shape[0]) and words.shape[0] == num_local and tuple(float(c) for c in caps) == CAPS and gammas.dtype == torch.float32 and gammas.is_contiguous() and gammas.numel() >= rows:
        try:
            y = _w13(d.xs, d.marlin, d.plan, gammas)
            _S.served += 1
            return y
        except Exception as exc:
            _fault("w13", exc)
    elif not _S.failed:
        say(f"a w13 call of {rows} rows, {words.shape[0]} experts is not laid out as read (torch._grouped_mm serves)")
    from bv_moe import f8s
    return f8s.swiglu(_grouped(d.xs, d.marlin, d.plan, K13, d.scratch), d.plan, gammas, num_local, caps)


def w2_rows(hidden, marlin, out_size, plan, scratch):
    words = marlin[0]
    if not _S.failed and out_size == NN and _fits(hidden, plan, K2, words.shape[0]):
        try:
            out = _w2(hidden, marlin, plan)
            _S.w2 += 1
            return out
        except Exception as exc:
            _fault("w2", exc)
    elif not _S.failed:
        say(f"a w2 call of {hidden.shape[0]} rows, {words.shape[0]} experts is not laid out as read (torch._grouped_mm serves)")
    return _grouped(hidden, marlin, plan, hidden.shape[1], scratch)


def _facts(experts):
    from bv_moe import f8s
    from bv_base import moe_route
    marlin, nl = experts._marlin, int(experts.w13_weight.shape[0])
    for name, k in (("w13", K13), ("w2", K2)):
        words, scales, rest = marlin[name]
        if not (rest is None and words.dtype == torch.int32 and tuple(words.shape) == (nl, k // 16, 4 * NN) and words.is_contiguous() and words.data_ptr() % 16 == 0
                and scales.dtype == torch.bfloat16 and tuple(scales.shape) == (nl, k // 32, NN) and scales.is_contiguous() and scales.data_ptr() % 16 == 0 and experts.output_sizes[name] == NN):
            raise ValueError(f"{name}: words {tuple(words.shape)} {words.dtype}, scales {tuple(scales.shape)} {scales.dtype} are not the layout read")
    if not (nl <= MAX_EXPERTS and tuple(float(c) for c in (experts.gate_cap, experts.up_cap)) == CAPS and int(experts.top_k) == TOP_K):
        raise ValueError("the experts' count, caps or top-k are not the ones the kernels are written for")
    if not (f8s.F8S_ON and f8s._S.ok is True):
        raise ValueError("F8S is off")
    if moe_route.MIN_TOKENS != LINE:
        raise ValueError(f"the grouped path starts at {moe_route.MIN_TOKENS} tokens, not {LINE}")
    if moe_route._SCRATCH[marlin["w13"][0].device].numel() < nl * NN * K13:
        raise ValueError("the scratch does not hold the experts")
    return nl, int(experts.num_global_experts)


def _ids(kind, tokens, ng, g, device):
    pairs = tokens * TOP_K
    if kind != "edges":
        logits = torch.randn((tokens, ng), generator=g, device=device) + (2.0 if kind == "skew" else 0.0) * torch.randn((1, ng), generator=g, device=device)
        return torch.topk(logits, TOP_K, dim=1).indices.flatten().to(torch.int32)
    ids = torch.repeat_interleave(torch.arange(ng, device=device), torch.tensor([EDGES[(e + tokens // 1024) % len(EDGES)] for e in range(ng)], device=device))[:pairs]
    ids = torch.cat([ids, torch.full((pairs - ids.numel(),), ng - 1, dtype=ids.dtype, device=device)])
    return ids[torch.randperm(pairs, generator=g, device=device)].to(torch.int32)


def _plan(ids, start, nl, ng, device):
    from bv_base import grouped
    d2s = torch.sort(ids, stable=True).indices.to(torch.int32)
    counts = torch.bincount(ids.to(torch.int64), minlength=ng).to(torch.int32)
    off = torch.zeros(ng + 1, dtype=torch.int32, device=device)
    off[1:] = torch.cumsum(counts, 0)
    p = grouped.Plan(counts[start: start + nl].contiguous(), off[start: start + nl + 1].contiguous(), d2s)
    return p, int(off[start + nl] - off[start])


def _bits(t):
    return t.view(torch.int16 if t.element_size() == 2 else torch.int32)


def _poisoned(shape, device):
    t = torch.empty(shape, dtype=torch.bfloat16, device=device)
    _bits(t).fill_(POISON)
    return t


def _rows(shape, g, device):
    x = (torch.randn(shape, generator=g, device=device) * torch.exp(2 * torch.randn((shape[0], 1), generator=g, device=device))).to(torch.bfloat16)
    x[3 % shape[0], :40] = 0
    x[5 % shape[0]] = 0
    return x


def _check(experts, scratch, device):
    from bv_moe import f8s
    from bv_base import fp8_grouped, grouped, moe_combine, moe_route
    nl, ng = _facts(experts)
    marlin, start, count = experts._marlin, int(experts.ep_rank) * nl, 0
    caps = (experts.gate_cap, experts.up_cap)
    weights = lambda name, k: fp8_grouped.unpack8(*marlin[name][:2], scratch[: nl * NN * k].view(nl, NN, k))
    mm = lambda a, w, p: torch._grouped_mm(a, w.transpose(-2, -1), offs=(p.offsets[1:] - p.offsets[:1]).to(torch.int32), out_dtype=torch.bfloat16)
    for kind, tokens in TEST:
        g = torch.Generator(device=device).manual_seed(1060 + tokens)
        ids = _ids(kind, tokens, ng, g, device)
        p, live = _plan(ids, start, nl, ng, device)
        total, what = ids.numel(), f"{kind} {tokens} tokens"
        x, gam = _rows((tokens, K13), g, device), torch.rand(total, generator=g, device=device)
        s2d = moe_combine.inverse(p.dst2src)
        xs = torch.empty((total, K13), dtype=torch.bfloat16, device=device)
        grouped._gather[(total,)](moe_route._STOCK_FAKE_QUANT8(x), p.dst2src, p.offsets, xs, TOP_K, nl, K13, 512, num_warps=4)
        for rep in range(REPEATS):
            got = _fq(x + 0, p, s2d, _poisoned((total, K13), device))
            if not torch.equal(_bits(got[:live]), _bits(xs[:live])) or bool((_bits(got[live:]) != POISON).any()):
                return False, f"the quantized input, {what}: differs from stock's + the gather"
            count += 1
        xs[live:] = float("nan")
        want = f8s.swiglu(mm(xs[:live], weights("w13", K13), p), p, gam, nl, caps)
        hidden = torch.full((total, K2), float("nan"), dtype=torch.bfloat16, device=device)
        hidden[:live] = want[:live]
        down = mm(hidden[:live], weights("w2", K2), p)
        for cut in (nl, 8, nl - 8):
            for rep in range(REPEATS):
                two = lambda name: (marlin[name][:2], marlin[name][:2]) if cut == nl else (tuple(t[:cut] for t in marlin[name][:2]), tuple(t[cut:] for t in marlin[name][:2]))
                a = xs if rep % 2 == 0 else xs[:live]
                noise = torch.empty(total * 64, dtype=torch.int32, device=device).random_()
                del noise
                y = _poisoned((total, K2), device)
                _run(True, a + 0, *two("w13"), cut, nl, p, y=y, gammas=gam)
                if not torch.equal(_bits(y[:live]), _bits(want[:live])) or bool((_bits(y[live:]) != POISON).any()):
                    return False, f"w13 + SwiGLU, {what}, {cut} experts in the first array: {int((_bits(y[:live]) != _bits(want[:live])).sum())} values differ"
                a = hidden if rep % 2 == 0 else hidden[:live]
                out = _poisoned((total, NN), device)
                _run(False, a + 0, *two("w2"), cut, nl, p, out=out)
                if not torch.equal(_bits(out[:live]), _bits(down[:live])) or bool((_bits(out[live:]) != POISON).any()):
                    return False, f"w2, {what}, {cut} experts in the first array: {int((_bits(out[:live]) != _bits(down[:live])).sum())} values differ"
                count += 2
        del x, xs, want, hidden, down
    return True, f"{count} calls equal to stock's quantization + gather, unpack8 + torch._grouped_mm + F8S's SwiGLU"


def _case(experts, scratch, device, tokens, hidden=False):
    from bv_moe import f8s, mxb
    from bv_base import block_route, fp8_grouped, grouped, moe_combine, moe_route
    nl, ng = _facts(experts)
    marlin, start, caps, total = experts._marlin, int(experts.ep_rank) * nl, (experts.gate_cap, experts.up_cap), tokens * TOP_K
    free = torch.cuda.mem_get_info(device)[0] + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    if free < (1 << 30) + 5 * total * NN * 2:
        raise MemoryError(f"{free >> 20} MiB free")
    ids = mxb.flat_ids(tokens, ng, 106, device)
    p, _ = _plan(ids, start, nl, ng, device)
    g = torch.Generator(device=device).manual_seed(1061 + tokens)
    x, gam, none = (torch.randn((tokens, K13), generator=g, device=device) * 0.6).to(torch.bfloat16), torch.rand(total, generator=g, device=device), (None, None, None)
    out = torch.empty((tokens, NN), dtype=torch.bfloat16 if tokens > 512 else torch.float32, device=device)
    def marlin_path():
        r = moe_route._stock_route(p.counts, p.offsets, total, tokens, p.dst2src, block_route._block_size(min(tokens, total) / nl))
        acc = moe_route._STOCK_GEMM(moe_route._STOCK_FAKE_QUANT8(x), marlin["w13"], NN, r, TOP_K)
        y = moe_route._STOCK_SWIGLU8(acc, ids, gam, start, nl, caps)
        return moe_route._STOCK_SOURCE_PARTIAL(moe_route._STOCK_GEMM(y, marlin["w2"], NN, r, 1), ids, none, start, nl, TOP_K, out=out)
    def rows(a, name, k):
        w = scratch[: nl * NN * k].view(nl, NN, k)
        if not hidden:
            fp8_grouped.unpack8(*marlin[name][:2], w)
        return torch._grouped_mm(a, w.transpose(-2, -1), offs=(p.offsets[1:] - p.offsets[:1]).to(torch.int32), out_dtype=torch.bfloat16)
    def grouped_path():
        xs = torch.empty((total, K13), dtype=torch.bfloat16, device=device)
        grouped._gather[(total,)](moe_route._STOCK_FAKE_QUANT8(x), p.dst2src, p.offsets, xs, TOP_K, nl, K13, 512, num_warps=4)
        y = f8s.swiglu(rows(xs, "w13", K13), p, gam, nl, caps)
        return moe_combine.sorted_partial(rows(y, "w2", K2), p, ids, none, start, nl, TOP_K, out)
    def impl():
        s2d = moe_combine.inverse(p.dst2src)
        y = _w13(_fq(x, p, s2d), marlin["w13"], p, gam)
        return moe_combine.sorted_partial(_w2(y, marlin["w2"], p), p, ids, none, start, nl, TOP_K, out, s2d)
    return marlin_path if tokens < LINE else grouped_path, impl


def _cases(experts, scratch, device):
    return [(t, lambda t=t: _case(experts, scratch, device, t)) for t in SIZES] + [(("unpacks hidden", t), lambda t=t: _case(experts, scratch, device, t, True)) for t in SIZES if t >= LINE]


def _band(take, total):
    runs, at = [], []
    for t in (*SIZES, None):
        if t is not None and take.get(t) is True:
            at.append(t)
        elif at:
            runs.append(at)
            at = []
    if not runs:
        return None
    best = max(runs, key=lambda r: sum(total[t][0] - total[t][1] for t in r))
    i = SIZES.index(best[-1])
    return best[0], SIZES[i] + 1 if i + 1 == len(SIZES) else (SIZES[i] + SIZES[i + 1] + 1) // 2


def prepare(experts, fmt, agree, capturing, group):
    if not MSN8_ON or fmt != "mxfp8" or capturing() or (_S.ok is False and not (levlog.AB_ON and _S.eq)):
        return
    ok, why, scratch, device = False, "", None, experts._marlin["w13"][0].device
    try:
        from bv_base import moe_route
        _facts(experts)
        scratch = moe_route._SCRATCH[device]
        if _S.ok is None:
            build()
            ok, why = _check(experts, scratch, device)
        else:
            ok = True
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:240]}"
    ok = bool(agree(experts, ok))
    if _S.ok is None:
        lines, band = [], None
        gbench._empty()
        if ok:
            take, lines, total = gbench.choose(_cases(experts, scratch, device), group, device, min_gain=MIN_GAIN, lever="MSN8")
            band = _band(take, total)
        _S.eq, _S.band = ok, band
        _S.ok, _S.why = ok and band is not None, "; ".join([why or ("a peer rank refused" if not ok else ""), *lines, *([f"serves {band[0]} .. {band[1] - 1} tokens"] if band else [])])
        levlog.line("MSN8", "verdict", ok=_S.ok, bits=_S.eq, why=_S.why, band=list(band) if band else None)
        say(f"MSN8 {'ON' if _S.ok else 'OFF'}: {_S.why}")
        gbench._empty()
    if ok:
        _S.mods.add(id(experts))
    else:
        _S.off.append(why or "a peer rank refused")
        say(f"MSN8 OFF for a module: {_S.off[-1]}")


def status():
    return f"{_S.ok} (bits {_S.eq}, band {_S.band}: {_S.why}), {len(_S.mods)} module(s), quantizations {_S.fq}, w13 {_S.served}, w2 {_S.w2} launches recorded{', off: ' + _S.off[0] if _S.off else ''}"
