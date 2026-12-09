import contextlib
import os
import threading
import torch
import triton
from bv_core import gbench, levlog, ovl
from bv_moe import msn, swq3

MGX_ON = True
MIN13, MIN2 = 20480, 6144
SIZES = (6144, 8192, 12288, 16384, 20480, 24576, 31744)
MIN_GAIN = 1.01
# r4x19: fixed takes for the sizes whose timed gain sits at the threshold (191 boots: old / new 1.040, 1.014, 1.000, 0.988,
# 0.960, 0.958 in this order; on the rank with more tokens 1.060, 0.987, 0.990, 0.961, 0.949, 0.967), so the verdict flipped
# between boots; the bits are the same either way.
PIN_ON = True
PIN_TAKE = {("w13", 20480): True, ("w2", 12288): False, ("w2", 16384): False, ("w2", 20480): False, ("w2", 24576): False, ("w2", 31744): False}
CAPS = (4.0, 25.0)
NN, K2, MAX_EXPERTS = 2304, 1152, 96
FLAGS = ["--use_fast_math"]
REPEATS, PAD, POISON = 4, 37, 0x7FC1
TEST = (("uniform", 1024, 0, False), ("skew", 3584, 1, True), ("edges", 3584, 1, False), ("edges", 3584, 0, True), ("uniform", 8192, 1, True), ("skew", 8192, 0, True))
EDGES = (0, 1, 63, 64, 65, 127, 128, 129, 0, 255, 256, 257, 383, 384, 2, 0, 511, 513, 320, 192)
_CUH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mgx.cuh")


class _S:
    mod = None
    grid = {}
    thread = None
    ok = None
    eq = False
    why = ""
    counts = ()
    timed = ()
    take = {}
    mods = set()
    now = None
    served = 0
    w2 = 0
    again = 0
    failed = False
    off = []
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_mgx] {msg}", flush=True)


def _load():
    from sglang.kernels.jit.utils import load_jit
    try:
        _S.mod = load_jit("bv_mgx", "1", cuda_files=[_CUH], cuda_wrappers=[("run", "bv_mgx::run"), ("grid", "bv_mgx::grid")], extra_cuda_cflags=list(FLAGS))
    except Exception as exc:
        _S.mod = exc


def prebuild():
    if _S.thread is not None or not MGX_ON or not torch.cuda.is_available():
        return
    _S.thread = threading.Thread(target=_load, daemon=True, name="bv_mgx_build")
    _S.thread.start()


def build():
    prebuild()
    if _S.thread is not None:
        _S.thread.join()
    if _S.mod is None:
        _load()
    if isinstance(_S.mod, Exception):
        raise _S.mod
    for swiglu in (True, False):
        n = int(_S.mod.grid(int(swiglu)))
        if n < 2:
            raise ValueError(f"no cluster of two fits ({n})")
        _S.grid[swiglu] = n


def _wins(name, tokens):
    sizes = [t for n, t in _S.timed if n == name]
    return bool(sizes) and _S.take.get((name, min(sizes, key=lambda t: abs(t - tokens))), False)


def takes(experts, name, tokens):
    if not MGX_ON or _S.failed or not _S.eq or id(experts) not in _S.mods or tokens < (MIN13 if name == "w13" else MIN2):
        return False
    arm = levlog.arm("MGX")
    return arm is not False and (arm is True or (_S.ok is True and _wins(name, tokens)))


@contextlib.contextmanager
def active(experts, tokens):
    saved, _S.now = _S.now, experts
    if MGX_ON and id(experts) in _S.mods and tokens >= min(MIN13, MIN2):
        levlog.count("MGX", any(here(tokens)))
    try:
        yield
    finally:
        _S.now = saved


def here(tokens):
    return (takes(_S.now, "w13", tokens), takes(_S.now, "w2", tokens)) if _S.now is not None else (False, False)


def _launch(swiglu, xs, w, plan, out=None, y=None, amax=None, gammas=None, scales=(None, None, None), top_k=1):
    ptr = lambda t: 0 if t is None else t.data_ptr()
    _S.mod.run(xs, w, ptr(out), ptr(y), ptr(amax), plan.offsets.data_ptr(), plan.dst2src.data_ptr() if swiglu else 0, ptr(gammas), *(ptr(s) for s in scales), int(top_k), int(swiglu), _S.grid[swiglu])


def _w13(xs, w, plan, gammas, scales, top_k, y=None):
    if y is None:
        y = torch.empty((xs.shape[0], NN // 2), dtype=torch.bfloat16, device=xs.device)
    amax = torch.zeros(xs.shape[0], dtype=torch.float32, device=xs.device)
    _launch(True, xs, w, plan, y=y, amax=amax, gammas=gammas, scales=scales, top_k=top_k)
    return y, amax


def _quantize(y, row_amax, plan, num_local, caps, amax=None):
    rows = swq3.rows_a_program(y.shape[1], caps)
    if amax is None:
        amax = torch.empty(plan.dst2src.numel(), dtype=torch.float32, device=y.device)
    if y.shape[0]:
        msn._quantize_sorted[(triton.cdiv(y.shape[0], rows),)](y, row_amax, plan.dst2src, plan.offsets, y, amax, num_local, y.shape[1], rows, num_warps=1, enable_fp_fusion=False)
    return y, amax


def _w2(hidden, w, plan, out=None):
    if out is None:
        out = torch.empty((hidden.shape[0], NN), dtype=torch.bfloat16, device=hidden.device)
    _launch(False, hidden, w, plan, out=out)
    return out


def _weights(marlin, out_size, width, plan, scratch):
    from bv_base import moe_sorted
    experts = marlin[0].shape[0] if getattr(plan, "ext", None) is None else plan.ext.n
    return moe_sorted._weights(marlin, experts, out_size, width, plan, scratch)


def _grouped(xs, w, plan):
    offs = (plan.offsets[1:] - plan.offsets[:1]).to(torch.int32)
    return torch._grouped_mm(xs, w.transpose(-2, -1), offs=offs, out_dtype=torch.bfloat16)


def _fits(xs, w, plan, width):
    bf16 = lambda t: t.dtype == torch.bfloat16 and t.is_contiguous()
    i32 = lambda t, n: t.dtype == torch.int32 and t.is_contiguous() and t.numel() == n
    return w.shape[0] in _S.counts and tuple(w.shape[1:]) == (NN, width) and xs.dim() == 2 and xs.shape[1] == width and bf16(xs) and bf16(w) and i32(plan.offsets, w.shape[0] + 1) and i32(plan.dst2src, xs.shape[0])


def _fault(what, exc):
    _S.failed = True
    _S.off.append(f"{what}: {type(exc).__name__}: {str(exc)[:160]}")
    say(f"MGX OFF, {_S.off[-1]}")


class Deferred:
    __slots__ = ("xs", "marlin", "weights", "plan", "scratch", "out_size")

    def __init__(self, xs, marlin, weights, plan, scratch, out_size):
        self.xs, self.marlin, self.weights, self.plan, self.scratch, self.out_size = xs, marlin, weights, plan, scratch, out_size


def defer(xs, marlin, out_size, plan, scratch):
    weights = _weights(marlin, out_size, xs.shape[1], plan, scratch)
    return torch.empty(1, dtype=torch.bfloat16, device=xs.device).expand(xs.shape[0], out_size), Deferred(xs, marlin, weights, plan, scratch, out_size)


def _overwritten(d):
    at = d.weights.untyped_storage().data_ptr()
    return any(j.key[0] == "unpack" and j.data["buf"].untyped_storage().data_ptr() == at for j in ovl._S.fired)


def run(d, ids, gammas, scales, start, num_local, top_k, caps):
    if _overwritten(d):
        _S.again += 1
        say("a fired job writes the deferred weights' scratch: joined, unpacked again")
        d.weights = _weights(d.marlin, d.out_size, d.xs.shape[1], d.plan, d.scratch)
    f32 = lambda t, n: t.dtype == torch.float32 and t.is_contiguous() and t.numel() >= n
    rows = d.xs.shape[0]
    if (_S.eq and not _S.failed and _fits(d.xs, d.weights, d.plan, NN) and d.weights.shape[0] == num_local and tuple(float(c) for c in caps) == CAPS
            and top_k >= 1 and f32(gammas, rows) and f32(scales[0], rows // top_k) and f32(scales[1], num_local) and f32(scales[2], 1)):
        try:
            y, amax = _w13(d.xs, d.weights, d.plan, gammas, scales, top_k)
            got = _quantize(y, amax, d.plan, num_local, caps)
            _S.served += 1
            return got
        except Exception as exc:
            _fault("w13", exc)
    else:
        say(f"a w13 call of {rows} rows, {d.weights.shape[0]} experts is not laid out as read (torch._grouped_mm serves)")
    from bv_base import swiglu_fq2
    return swiglu_fq2.swiglu_sorted(_grouped(d.xs, d.weights, d.plan), d.plan, ids, gammas, scales, start, num_local, top_k, caps)


def w2_rows(hidden, marlin, out_size, plan, scratch):
    weights = _weights(marlin, out_size, hidden.shape[1], plan, scratch)
    if _S.eq and not _S.failed and _fits(hidden, weights, plan, K2):
        try:
            out = _w2(hidden, weights, plan)
            _S.w2 += 1
            return out
        except Exception as exc:
            _fault("w2", exc)
    else:
        say(f"a w2 call of {hidden.shape[0]} rows, {weights.shape[0]} experts is not laid out as read (torch._grouped_mm serves)")
    return _grouped(hidden, weights, plan)


def _facts(experts, scratch):
    from bv_moe import cut
    marlin, nl = experts._marlin, int(experts.w13_weight.shape[0])
    w, w2 = marlin["w13"], marlin["w2"]
    k = int(cut.CUT_K)
    if not (w[0].shape[0] == w2[0].shape[0] == nl <= MAX_EXPERTS - k and w[0].shape[2] == w2[0].shape[2] == 2 * NN and w[0].shape[1] * 16 == NN and w2[0].shape[1] * 16 == K2
            and tuple(float(c) for c in (experts.gate_cap, experts.up_cap)) == CAPS and all(t.is_contiguous() for m in (w, w2) for t in m[:2])):
        raise ValueError("the experts' shapes or caps are not the ones the kernels are written for")
    return nl, int(experts.num_global_experts), k if cut.CUT_ON and scratch.numel() >= (nl + k) * NN * NN else 0


def _ids(kind, tokens, ng, g, device):
    pairs = tokens * 8
    if kind != "edges":
        logits = torch.randn((tokens, ng), generator=g, device=device) + (2.0 if kind == "skew" else 0.0) * torch.randn((1, ng), generator=g, device=device)
        return torch.topk(logits, 8, dim=1).indices.flatten().to(torch.int32)
    ids = torch.repeat_interleave(torch.arange(ng, device=device), torch.tensor([EDGES[e % len(EDGES)] for e in range(ng)], device=device))[:pairs]
    ids = torch.cat([ids, torch.full((pairs - ids.numel(),), ng - 1, dtype=ids.dtype, device=device)])
    return ids[torch.randperm(pairs, generator=g, device=device)].to(torch.int32)


def _plan(kind, tokens, side, nl, extra, ng, device, seed=0):
    from bv_base import grouped
    g = torch.Generator(device=device).manual_seed(880 + tokens + seed)
    ids = _ids(kind, tokens, ng, g, device)
    d2s = torch.sort(ids, stable=True).indices.to(torch.int32)
    off = torch.zeros(ng + 1, dtype=torch.int32, device=device)
    off[1:] = torch.cumsum(torch.bincount(ids.to(torch.int64), minlength=ng).to(torch.int32), 0)
    n = nl + extra
    start = 0 if side == 0 else ng - n
    offs = off[start: start + n + 1].contiguous()
    if extra:
        c = torch.minimum(torch.maximum(torch.tensor(ids.numel() // 2, dtype=torch.int32, device=device), off[nl - extra]), off[nl + extra])
        offs = torch.minimum(offs, c) if side == 0 else torch.maximum(offs, c)
    return grouped.Plan(None, offs, d2s), ids, start, int(offs[-1] - offs[0])


def _unpacked(experts, name, nl, extra, scratch):
    from bv_base import grouped
    words, scales, _ = experts._marlin[name]
    width = words.shape[1] * 16
    w = scratch[: (nl + extra) * NN * width].view(nl + extra, NN, width)
    grouped.unpack(words, scales, w[:nl])
    if extra:
        grouped.unpack(words[:extra], scales[:extra], w[nl:])
    return w


def _bits(t):
    return t.view(torch.int16 if t.element_size() == 2 else torch.int32)


def _scales(experts, tokens, extra, g, device):
    amax = experts.w13_amax
    return torch.rand(tokens, generator=g, device=device) * 3 + 0.2, (torch.cat([amax, amax[:extra]]) if extra else amax).contiguous(), experts.w13_outer_scale_denominator


def _today(x, w, p, ids, gam, scales, start, n, caps):
    acc = _grouped(x, w, p)
    y = torch.empty((acc.shape[0], NN // 2), dtype=torch.bfloat16, device=acc.device)
    amax = torch.empty(ids.numel(), dtype=torch.float32, device=acc.device)
    swq3.launch(acc, p, ids, gam, scales, start, n, 8, caps, y, amax)
    return y, amax


def _check(experts, scratch, device):
    nl, ng, k = _facts(experts, scratch)
    caps, count = (experts.gate_cap, experts.up_cap), 0
    for kind, tokens, side, cut_ in TEST:
        extra = k if cut_ else 0
        if cut_ and not k:
            continue
        n = nl + extra
        p, ids, start, live = _plan(kind, tokens, side, nl, extra, ng, device)
        g = torch.Generator(device=device).manual_seed(881 + tokens)
        rows = live + PAD
        x = (torch.randn((rows, NN), generator=g, device=device) * torch.exp(torch.randn((rows, 1), generator=g, device=device))).to(torch.bfloat16)
        x[live:] = float("nan")
        gam, scales = torch.rand(ids.numel(), generator=g, device=device), _scales(experts, tokens, extra, g, device)
        src = p.dst2src[int(p.offsets[0]): int(p.offsets[-1])].to(torch.int64)
        what = f"{kind} {tokens} tokens, {n} experts, rank {side}"
        w = _unpacked(experts, "w13", nl, extra, scratch)
        want, want_a = _today(x, w, p, ids, gam, scales, start, n, caps)
        for rep in range(REPEATS):
            xs = x if rep % 2 == 0 else x[:live]
            noise = torch.empty(tokens * 64, dtype=torch.int32, device=device).random_()
            del noise
            y, amax = torch.empty((xs.shape[0], NN // 2), dtype=torch.bfloat16, device=device), torch.full((ids.numel(),), float("nan"), device=device)
            _bits(y).fill_(POISON)
            got, got_a = _quantize(*_w13(xs + 0, w, p, gam, scales, 8, y), p, n, caps, amax)
            if not (torch.equal(_bits(got[:live]), _bits(want[:live])) and torch.equal(_bits(got_a[src]), _bits(want_a[src]))):
                return False, f"w13 + SwiGLU, {what}: {int((_bits(got[:live]) != _bits(want[:live])).sum())} values differ"
            if bool((_bits(got[live:]) != POISON).any()):
                return False, f"w13 + SwiGLU, {what}: rows behind the live ones were written"
            count += 1
        hidden = want.clone()
        hidden[live:] = float("nan")
        w = _unpacked(experts, "w2", nl, extra, scratch)
        down = _grouped(hidden, w, p)
        for rep in range(REPEATS):
            h = hidden if rep % 2 == 0 else hidden[:live]
            out = torch.empty((h.shape[0], NN), dtype=torch.bfloat16, device=device)
            _bits(out).fill_(POISON)
            _w2(h + 0, w, p, out)
            if not torch.equal(_bits(out[:live]), _bits(down[:live])):
                return False, f"w2, {what}: {int((_bits(out[:live]) != _bits(down[:live])).sum())} values differ"
            if bool((_bits(out[live:]) != POISON).any()):
                return False, f"w2, {what}: rows behind the live ones were written"
            count += 1
        _S.counts = tuple(sorted({*_S.counts, n}))
        del x, want, down, hidden
    return True, f"{count} calls equal to torch._grouped_mm + swiglu_fq3 ({' / '.join(str(c) for c in _S.counts)} experts)"


def _filled(rows, width, g, device):
    block = torch.randn((4096, width), generator=g, device=device).to(torch.bfloat16)
    x = torch.empty((rows, width), dtype=torch.bfloat16, device=device)
    for part in x.split(4096):
        part.copy_(block[: part.shape[0]])
    return x


def _case(experts, scratch, device, name, tokens):
    nl, ng, k = _facts(experts, scratch)
    extra = k if nl + k in _S.counts else 0
    n, caps, width = nl + extra, (experts.gate_cap, experts.up_cap), NN if name == "w13" else K2
    p, ids, start, live = _plan("skew", tokens, int(experts.ep_rank), nl, extra, ng, device, 1)
    free = torch.cuda.mem_get_info(device)[0] + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    if free < (1 << 30) + 5 * live * NN * 2:
        raise MemoryError(f"{free >> 20} MiB free")
    g = torch.Generator(device=device).manual_seed(882 + tokens)
    x, w = _filled(live, width, g, device), _unpacked(experts, name, nl, extra, scratch)
    if name == "w2":
        return lambda: _grouped(x, w, p), lambda: _w2(x, w, p)
    gam, scales = torch.rand(ids.numel(), generator=g, device=device), _scales(experts, tokens, extra, g, device)
    return (lambda: _today(x, w, p, ids, gam, scales, start, n, caps)), (lambda: _quantize(*_w13(x, w, p, gam, scales, 8), p, n, caps))


def _cases(experts, scratch, device):
    keys = [(name, t) for name, low in (("w13", MIN13), ("w2", MIN2)) for t in SIZES if t >= low]
    return [(key, lambda key=key: _case(experts, scratch, device, *key)) for key in keys]


def _pin(totals):
    # r4x19 (PIN_TAKE above). totals holds every rank's summed times, so the ranks decide alike; a size is pinned only when
    # both of its timed runs completed on every rank (a failed run leaves BIG in the sum and the size stays not taken).
    if not PIN_ON or not totals or not isinstance(_S.take, dict):
        return []
    moved = []
    for key, on in PIN_TAKE.items():
        t = totals.get(key)
        if t is None or not (0.0 < t[0] < gbench.BIG / 2 and 0.0 < t[1] < gbench.BIG / 2):
            continue
        if bool(_S.take.get(key, False)) != on:
            moved.append(f"{key[0]} {key[1]}{'+' if on else '-'}")
        if on:
            _S.take[key] = True
        else:
            _S.take.pop(key, None)
    levlog.line("MGX", "pin", pinned=[[list(k), v] for k, v in PIN_TAKE.items()], moved=moved)
    return [f"fixed takes for {len(PIN_TAKE)} sizes" + (f" (changed against this boot's timing: {', '.join(moved)})" if moved else "")]


def prepare(experts, fmt, agree, capturing, group):
    if not MGX_ON or fmt != "nvfp4" or capturing() or (_S.ok is False and not (levlog.AB_ON and _S.eq)):
        return
    from bv_base import moe_route
    device, ok, why, scratch = experts._marlin["w13"][0].device, False, "", None
    try:
        scratch = moe_route._SCRATCH[device]
        _facts(experts, scratch)
        if _S.ok is None:
            build()
            ok, why = _check(experts, scratch, device)
        else:
            ok = True
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:240]}"
    ok = bool(agree(experts, ok))
    if _S.ok is None:
        _S.eq, lines = ok, []
        gbench._empty()
        if ok:
            cases = _cases(experts, scratch, device)
            _S.take, lines, totals = gbench.choose(cases, group, device, min_gain=MIN_GAIN, lever="MGX")
            _S.timed = tuple(key for key, _ in cases)
            lines = lines + _pin(totals)
        _S.ok, _S.why = ok and bool(_S.take), "; ".join([why or ("a peer rank refused" if not ok else ""), *lines])
        levlog.line("MGX", "verdict", ok=_S.ok, bits=_S.eq, why=_S.why)
        say(f"MGX {'ON' if _S.ok else 'OFF'}: {_S.why}")
        gbench._empty()
    if ok:
        _S.mods.add(id(experts))
    else:
        _S.off.append(why or "a peer rank refused")
        say(f"MGX OFF for a module: {_S.off[-1]}")


def status():
    return f"{_S.ok} (bits {_S.eq}: {_S.why}), {len(_S.mods)} module(s), w13 {_S.served}, w2 {_S.w2} launches recorded, weights unpacked again {_S.again}{', off: ' + _S.off[0] if _S.off else ''}"
