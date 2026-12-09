import contextlib
import os
import threading
import types
import torch
from bv_core import gbench, levlog, ovl, symm

ARF_ON = True
WIDTH, TOP_K, EXPERTS = 2304, 8, 128
MIN_ROWS, MAX_ROWS = 3584, 32768
SIZES = (3840, 6144, 8192, 12288, 16384, 24576, 32768)
# mrg2: MP1 floor lowered to 513 (buckets 513 / 1024 / 2048), each still taken only when the boot bench's
# MIN_GAIN holds, and bit-checked at 513 as well.
MP1_MIN, LOW_SIZES = 513, (513, 1024, 2048)
BITS1, BITS2 = (3584, 5000, 16384, 32768), (513, 1537, 3584, 5000, 16384)
REPEATS, MIN_GAIN, BIG = 3, 1.02, 1e9
LAG = 1
RES_ROWS = 65536
TIMEOUT_MS = 120000
SITE2 = 254
FLAGS = ["--use_fast_math"]
NONE = (False, False)
ARRANGEMENTS = (NONE, (True, False), (False, True), (True, True))
_H = os.path.dirname(os.path.abspath(__file__))


class _S:
    ok = None
    eq = False
    why = ""
    mod = {}
    thread = None
    grid = {}
    words = {}
    recv = {}
    peer = {}
    seq = {}
    rank = 0
    raw = hdl = None
    attn = set()
    moe = set()
    off = []
    best = {}
    alt = {}
    now, rows, layer = NONE, 0, 0
    wo = view = out = None
    served = served2 = 0
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_arf] {msg}", flush=True)


def _load():
    from sglang.kernels.jit.utils import load_jit
    for name, spec, args in (("AR1", "ar1.cuh", ""), ("MP1", "mp1.cuh", f"<{LAG}>")):
        try:
            ns = name.lower()
            _S.mod[name] = load_jit(f"bv_{ns}", f"lag{LAG}" if args else "1", cuda_files=[os.path.join(_H, spec)], cuda_wrappers=[(f, f"bv_{ns}::{f}{args}") for f in ("run", "grid", "words")], extra_cuda_cflags=list(FLAGS))
        except Exception as exc:
            _S.mod[name] = exc


def prebuild():
    if _S.thread is not None or not ARF_ON or not torch.cuda.is_available():
        return
    _S.thread = threading.Thread(target=_load, daemon=True, name="bv_arf_build")
    _S.thread.start()


def build():
    prebuild()
    if _S.thread is not None:
        _S.thread.join()
    if not _S.mod:
        _load()
    for name in ("AR1", "MP1"):
        if isinstance(_S.mod[name], Exception):
            raise _S.mod[name]
        _S.grid[name], _S.words[name] = int(_S.mod[name].grid()), int(_S.mod[name].words())
        if _S.grid[name] < 2 or _S.words[name] % 32:
            raise ValueError(f"{name}: grid {_S.grid[name]}, {_S.words[name]} words a thread block")


def launch1(weight, x, y, site):
    if x.stride(1) != 1 or x.stride(0) % 8 or x.data_ptr() % 16:
        x = x.clone(memory_format=torch.contiguous_format)
    _S.mod["AR1"].run(x, weight, int(x.stride(0)), y.data_ptr(), _S.recv["AR1"].data_ptr(), _S.peer["AR1"], _S.seq["AR1"].data_ptr(), _S.rank, int(site) % 250, _S.grid["AR1"], TIMEOUT_MS)


def launch2(res, src2dst, offsets, ids, amax, w_amax, den, out, start, num):
    ptr = lambda t: 0 if t is None else t.data_ptr()
    _S.mod["MP1"].run(res, ids, src2dst.data_ptr(), offsets.data_ptr(), ptr(amax), ptr(None if amax is None else w_amax), ptr(None if amax is None else den), out.data_ptr(), int(start), int(num), _S.recv["MP1"].data_ptr(), _S.peer["MP1"], _S.seq["MP1"].data_ptr(), _S.rank, SITE2, _S.grid["MP1"], TIMEOUT_MS)


def near(tokens):
    return min(LOW_SIZES if tokens < MIN_ROWS else SIZES, key=lambda s: abs(s - tokens))


def _msn8_skips(experts, name, tokens):
    try:
        from bv_moe import msn8
    except ImportError:
        return False
    return msn8.skips(experts, name, tokens)


def _unpacks(experts, tokens):
    marlin = getattr(experts, "_marlin", None)
    if marlin is None or not ovl.UNPACK_ON or not ovl.on(tokens):
        return False, False
    from bv_moe import msn
    fp8 = marlin["w13"][2] is None
    return tuple(bool(fp8 or not msn.skips(experts, n, tokens)) and not (fp8 and _msn8_skips(experts, n, tokens)) for n in ("w13", "w2"))


def kind_of(experts, tokens, messages):
    return (bool(messages) and bool(ovl.on(tokens, ovl.MSG_MIN_ROWS)), *_unpacks(experts, tokens))


def _arrange(layer, tokens, messages, arm):
    experts = getattr(layer.mlp, "experts", None)
    key = (near(tokens), kind_of(experts, tokens, messages))
    if arm is False:
        return NONE
    a = _S.alt.get(key) if arm is True and _S.eq else _S.best.get(key) if _S.ok is True else None
    return NONE if a is None else (a[0] and id(layer.attn) in _S.attn, a[1] and experts is not None and id(experts) in _S.moe)


def _live(tokens):
    return ARF_ON and (_S.ok is True or (levlog.AB_ON and _S.eq)) and MP1_MIN <= tokens <= MAX_ROWS


def visit(layer, tokens, prefill, messages):
    _S.now, _S.rows, _S.layer, _S.out = NONE, tokens, layer.layer_id, None
    if prefill and _live(tokens):
        _S.now = _arrange(layer, tokens, messages, levlog.arm("AR1"))
        levlog.count("AR1", _S.now[0])
        levlog.count("MP1", _S.now[1])
    return _S.now


def ahead(nxt, tokens, messages):
    return bool(nxt is not None and _S.now[1] is False and _live(tokens) and _S.ok is True and levlog.arm("AR1") is None and _arrange(nxt, tokens, messages, None)[0])


def leave():
    _S.now, _S.out = NONE, None
    close()


@contextlib.contextmanager
def held():
    saved, _S.now = _S.now, NONE
    try:
        yield
    finally:
        _S.now = saved


def claim(module, group, rows, cols, dtype, tag, buf):
    if not _S.now[0] or module is None or tag or rows != _S.rows or cols != WIDTH or dtype != torch.bfloat16 or buf is None or buf[0] != cols or group.world_size != 2 or id(module) not in _S.attn:
        return None
    view, wo = buf[1][: rows * cols].view(rows, cols), module.wo_ud
    def forward(input_, *args, **kwargs):
        close()
        if tuple(input_.shape) != (rows, wo.weight.shape[1]) or input_.dtype != torch.bfloat16:
            return wo(input_, *args, **kwargs)
        launch1(wo.weight, input_, view, _S.layer)
        _S.view = view
        _S.served += 1
        return view, None
    close()
    wo.forward = forward
    _S.wo = wo
    return view


def close():
    wo, _S.wo, _S.view = _S.wo, None, None
    if wo is not None:
        del wo.forward


def done(x):
    if _S.view is not None and x is _S.view:
        _S.view = None
        return True
    return False


def combine(x, plan, ids, scales, start, num_local, top_k, out, src2dst):
    if not _S.now[1] or top_k != TOP_K or out is None:
        return False
    amax, w_amax, den = scales
    ext = getattr(plan, "ext", None)
    num = num_local
    if ext is not None:
        start, num, w_amax = ext.a, ext.n, ext.w2_amax
    tokens = ids.numel() // top_k
    i32 = lambda t, n: t.dtype == torch.int32 and t.is_contiguous() and t.numel() == n
    f32 = lambda t, n: t.dtype == torch.float32 and t.is_contiguous() and t.numel() >= n
    if not (tokens == _S.rows and out.dtype == torch.bfloat16 and tuple(out.shape) == (tokens, WIDTH) and out.is_contiguous() and x.dtype == torch.bfloat16 and x.dim() == 2 and x.shape[1] == WIDTH and x.is_contiguous()
            and i32(ids, tokens * TOP_K) and i32(plan.dst2src, tokens * TOP_K) and i32(plan.offsets, num + 1) and (amax is None or (f32(amax, tokens * TOP_K) and f32(w_amax, num) and f32(den, 1)))):
        say(f"MP1: a call of {tokens} tokens is not laid out as read (the pair serves)")
        return False
    if src2dst is None:
        from bv_base import moe_combine
        src2dst = moe_combine.inverse(plan.dst2src)
    launch2(x, src2dst, plan.offsets, ids, amax, w_amax, den, out, start, num)
    _S.out = out
    _S.served2 += 1
    return True


def reduced(x):
    if _S.out is not None and x is _S.out:
        _S.out = None
        return True
    return False


def _wo_fits(wo):
    w = wo.weight
    return (type(wo.quant_method).__name__ == "UnquantizedLinearMethod" and getattr(wo, "bias", None) is None and w.dtype == torch.bfloat16 and w.dim() == 2 and w.is_contiguous() and w.data_ptr() % 16 == 0 and w.shape[0] == WIDTH and w.shape[1] % 64 == 0
            and bool(getattr(wo, "input_is_parallel", True)) and not getattr(wo, "reduce_results", False))


def _device(*tensors):
    for t in tensors:
        if isinstance(t, torch.Tensor):
            return t.device
    return torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")


def register_attn(module, group_sum, capturing):
    ok, why, wo = False, "", getattr(module, "wo_ud", None)
    if not ARF_ON or wo is None or capturing():
        return
    try:
        ok = bool(_wo_fits(wo)) and not module.group_all_reduce
        why = "" if ok else "wo_ud is not the plain BF16 projection"
    except Exception as exc:
        why = f"{type(exc).__name__}: {str(exc)[:160]}"
    ok, why = ovl.agreed(ok, why, (group_sum,), _device(getattr(wo, "weight", None)))
    if ok:
        _S.attn.add(id(module))
    else:
        _S.off.append(why)


def register_moe(experts, gate, group_sum, capturing):
    if not ARF_ON or getattr(experts, "_marlin", None) is None or capturing():
        return
    ok, why = False, ""
    try:
        from bv_moe import f8s
        marlin = experts._marlin
        ok = (bool(experts.use_marlin) and bool(experts.multicast_combine) and experts.top_k == TOP_K and experts.output_sizes["w2"] == WIDTH and int(experts.num_global_experts) == EXPERTS
              and (marlin["w13"][2] is not None or (f8s.F8S_ON and f8s._S.ok is True)))
        why = "" if ok else "not a Marlin MoE block whose combine reads expert-order rows"
    except Exception as exc:
        why = f"{type(exc).__name__}: {str(exc)[:160]}"
    ok, why = ovl.agreed(ok, why, (group_sum,), _device(getattr(gate, "weight", None)))
    if ok:
        _S.moe.add(id(experts))
    else:
        _S.off.append(why)


def _parallel():
    from sglang.srt.models.inkling_common import inkling2_moe
    return inkling2_moe.get_parallel()


def _two_shot(view, name):
    torch.ops.symm_mem.two_shot_all_reduce_(view.view(-1), "sum", name)


class _Box:
    __slots__ = ("wo", "layer", "experts", "tp", "name", "device", "weights", "buf", "res")


def _facts(layer, weights):
    import torch.distributed as dist
    from bv_core import zca
    b = _Box()
    b.layer, b.weights, b.device = layer, weights, weights[0].device
    b.wo, b.experts = layer.attn.wo_ud, layer.mlp.experts
    p = _parallel()
    b.tp, b.name = p.attn_tp_group, p.attn_tp_group.device_group.group_name
    if p.attn_tp_group.world_size != 2 or p.moe_ep_group.world_size != 2 or p.moe_tp_size != 1:
        raise ValueError(f"TP {p.attn_tp_group.world_size}, EP {p.moe_ep_group.world_size}, MoE TP {p.moe_tp_size}: not the TP2 / EP2 topology this is written for")
    if sorted(dist.get_process_group_ranks(p.attn_tp_group.device_group)) != sorted(dist.get_process_group_ranks(p.moe_ep_group.device_group)):
        raise ValueError("the TP pair is not the EP pair")
    if not _wo_fits(b.wo) or b.wo.weight.shape[1] % 8:
        raise ValueError("wo_ud is not the plain BF16 projection")
    if torch.cuda.get_device_capability(b.device) != (9, 0) or not hasattr(torch.ops.symm_mem, "two_shot_all_reduce_"):
        raise ValueError("not SM90, or no two-shot")
    if not zca.ZCA_ON or zca._S.failed:
        raise ValueError("ZCA is off: no buffer for the rows")
    build()
    return b


def _allocate(b):
    import torch.distributed._symmetric_memory as symm_mem
    with torch.inference_mode(False), torch.no_grad():
        _S.raw = symm_mem.empty(sum(_S.grid[n] * _S.words[n] for n in ("AR1", "MP1")), dtype=torch.int32, device=b.device)


def _map(b):
    import torch.distributed._symmetric_memory as symm_mem
    with symm.no_multicast():
        _S.hdl = symm_mem.rendezvous(_S.raw, group=b.tp.device_group)
    _S.rank = int(_S.hdl.rank)
    peer = _S.hdl.get_buffer(1 - _S.rank, (_S.raw.numel(),), torch.int32).data_ptr()
    at = 0
    for n in ("AR1", "MP1"):
        size = _S.grid[n] * _S.words[n]
        _S.recv[n], _S.peer[n] = _S.raw[at: at + size], peer + 4 * at
        _S.seq[n] = torch.zeros(_S.grid[n], dtype=torch.int32, device=b.device)
        at += size


def _empty_slots(b):
    _S.raw.fill_(-1)
    torch.cuda.synchronize(b.device)
    left = int((_S.raw != -1).sum())
    if left:
        raise ValueError(f"{left} receive words are not empty")


def _same(a, b):
    return bool(torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)))


def routing(tokens, side, device, seed=79):
    g = torch.Generator(device="cpu").manual_seed(seed + tokens)
    draw = torch.rand((tokens, EXPERTS), generator=g) + 0.35 * torch.rand((1, EXPERTS), generator=g)
    ids = draw.topk(TOP_K, dim=1).indices.to(torch.int32).reshape(-1)
    order = torch.sort(ids.long(), stable=True).indices
    src2dst = torch.empty_like(ids)
    src2dst[order] = torch.arange(ids.numel(), dtype=torch.int32)
    off = torch.searchsorted(ids[order].contiguous(), torch.arange(EXPERTS + 1, dtype=torch.int32)).to(torch.int32)
    half, nl, k = ids.numel() // 2, EXPERTS // 2, 8
    if side == "cut":
        c = torch.clamp(torch.tensor(half, dtype=torch.int32), off[nl - k], off[nl + k])
        offsets, start, num = (torch.minimum(off[: nl + k + 1], c), 0, nl + k) if _S.rank == 0 else (torch.maximum(off[nl - k:], c), nl - k, nl + k)
    else:
        start, num = _S.rank * nl, nl
        offsets = off[start: start + nl + 1]
    to = lambda t: t.contiguous().to(device)
    return to(ids), to(src2dst), to(order.to(torch.int32)), to(offsets), start, num


def _bits(b):
    from bv_moe import cut
    from bv_base import moe_combine
    good, why, n, dev = True, "", 0, b.device
    poison = lambda t: t.view(torch.int16).fill_(0x7FC1)
    for rows in BITS1:
        g = torch.Generator(device=dev).manual_seed(790 + rows + _S.rank)
        x = (torch.randn((rows, b.wo.weight.shape[1]), generator=g, device=dev) * torch.exp(torch.randn((rows, 1), generator=g, device=dev))).to(torch.bfloat16)
        x[::97] = 0
        view = b.buf[: rows * WIDTH].view(rows, WIDTH)
        for rep in range(REPEATS):
            _S.hdl.barrier(channel=0)
            view.copy_(b.wo.quant_method.apply(b.wo, x, bias=None))
            _two_shot(view, b.name)
            _S.hdl.barrier(channel=0)
            ref = view.clone()
            poison(view)
            _S.hdl.barrier(channel=0)
            launch1(b.wo.weight, x + 0, view, rep)
            n += 1
            if not _same(view, ref):
                good, why = False, why or f"AR1 at {rows} rows, repeat {rep}: {int((view.view(torch.int16) != ref.view(torch.int16)).sum())} values differ from wo_ud + two-shot"
    for rows in BITS2:
        for side, scaled in (("cut", True), ("own", True), ("own", False)):
            ids, src2dst, dst2src, offsets, start, num = routing(rows, side, dev)
            g = torch.Generator(device=dev).manual_seed(791 + rows + 7 * _S.rank)
            live = int(offsets[-1] - offsets[0])
            res = (torch.randn((live, WIDTH), generator=g, device=dev) * 0.4).to(torch.bfloat16)
            amax, w_amax, den = (torch.rand(ids.numel(), generator=g, device=dev) * 3 + 0.5, torch.rand(num, generator=g, device=dev) + 0.5, torch.tensor([1.7], device=dev)) if scaled else (None, None, None)
            view = b.buf[: rows * WIDTH].view(rows, WIDTH)
            for rep in range(REPEATS):
                _S.hdl.barrier(channel=0)
                if side == "cut":
                    cut._sorted_partial_cut[(rows, 3)](res, src2dst, offsets, ids, amax, w_amax, den, view, start, num, TOP_K, WIDTH, 1024, enable_fp_fusion=False)
                else:
                    moe_combine._sorted_partial[(rows, 3)](res, src2dst, offsets, ids, amax, w_amax, den, view, start, num, TOP_K, WIDTH, 1024, enable_fp_fusion=False)
                _two_shot(view, b.name)
                _S.hdl.barrier(channel=0)
                ref = view.clone()
                poison(view)
                _S.hdl.barrier(channel=0)
                launch2(res + 0, src2dst, offsets, ids, amax, w_amax, den, view, start, num)
                n += 1
                if not _same(view, ref):
                    good, why = False, why or f"MP1 at {rows} tokens, {side}, scaled {scaled}, repeat {rep}: {int((view.view(torch.int16) != ref.view(torch.int16)).sum())} values differ from the combine + two-shot"
    torch.cuda.synchronize(dev)
    for name in ("AR1", "MP1"):
        left = int((_S.recv[name] != -1).sum())
        if left:
            good, why = False, why or f"{name}: {left} receive words are not empty after the checks"
    return good, why or f"{n} launches equal to the pairs, slots empty"


def _jobs(b, size):
    from bv_core import a6, lpn
    from bv_moe import cut
    from bv_base import moe_route
    out, marlin, dev = {}, b.experts._marlin, b.device
    ext = cut._S.mods.get(id(b.experts))
    for name in ("w13", "w2"):
        words, scales, _ = marlin[name]
        shape, pieces, count = ovl._parts(words, scales, ext, marlin["w13"][2] is None)
        buf = moe_route._SCRATCH.get(dev) if name == "w13" else ovl._S.buf2.get(dev)
        if ovl.UNPACK_ON and buf is not None and buf.numel() >= count * shape[0] * shape[1]:
            out[name] = ovl.Job(("unpack", name), ovl._start_unpack, dev, (), size=shape, pieces=pieces, count=count, buf=buf, fp8=marlin["w13"][2] is None, ext=ext, out=None)
    if a6._S.ok is True and ovl.MSG_ON:
        bank = types.SimpleNamespace(blocks=[b.res[:size], b.res[size: 2 * size]])
        g = torch.Generator(device=dev).manual_seed(792)
        for side, rows in (("attn", slice(0, 3)), ("mlp", slice(3, 4))):
            down = b.weights[0][rows]
            out[side] = lpn._a6_job(("msg", side), bank, torch.randn((down.shape[0], WIDTH), generator=g, device=dev) * 0.02, down, size)
    return out


def _places(kind, a):
    msgs, w13, w2 = kind
    mlp, attn = (["mlp"], ["attn"]) if msgs else ([], [])
    u13, u2 = (["w13"] if w13 else []), (["w2"] if w2 else [])
    if a == NONE:
        return [], mlp + (u13 if msgs else u2), attn + (u2 if msgs else u13)
    if a == (True, False):
        return [], [], attn + (u2 if msgs else u13) + mlp + u13 * bool(msgs) + u2 * (not msgs)
    if a == (False, True):
        return attn, mlp + u13 + u2, []
    return attn + mlp + u13 + u2, [], []


def _ops(b, size):
    from bv_moe import cut, spc3
    view, spc = b.buf[: size * WIDTH].view(size, WIDTH), getattr(getattr(spc3, "_S", None), "ok", True) is not False
    w = b.wo.weight
    x = b.res.reshape(-1)[: size * w.shape[1]].view(size, w.shape[1])
    ids, src2dst, _, offsets, start, num = routing(size, "cut", b.device)
    n = int(offsets[-1] - offsets[0])
    if n > RES_ROWS:
        lo = offsets[0]
        src2dst = torch.where((src2dst >= lo) & (src2dst < offsets[-1]), lo + (src2dst - lo) % RES_ROWS, src2dst).to(torch.int32)
    res = b.res[: min(n, RES_ROWS)]
    amax, w_amax, den = torch.ones(ids.numel(), device=b.device), torch.ones(num, device=b.device), torch.tensor([1.7], device=b.device)
    def project():
        b.wo.quant_method.apply_into(b.wo, x, view, bias=None)
    def combine_():
        if spc:
            spc3.launch(res, src2dst, offsets, ids, amax, w_amax, den, view, start, num, TOP_K)
        else:
            cut._sorted_partial_cut[(size, 3)](res, src2dst, offsets, ids, amax, w_amax, den, view, start, num, TOP_K, WIDTH, 1024, enable_fp_fusion=False)
    return project, combine_, lambda: _two_shot(view, b.name), lambda: launch1(w, x, view, 0), lambda: launch2(res, src2dst, offsets, ids, amax, w_amax, den, view, start, num)


def _visit_fn(ops, jobs, kind, a):
    project, combine_, reduce_, fused1, fused2 = ops
    inline, first, second = _places(kind, a)
    if any(j not in jobs for j in inline + first + second):
        return None
    def window(lead, names, fused):
        if fused is not None:
            fused()
            return
        lead()
        for j in names:
            ovl.arm(jobs[j])
        ovl.fire()
        reduce_()
        for j in names:
            if ovl.take(jobs[j].key) is None:
                jobs[j].start(jobs[j])
    def run():
        for j in inline:
            jobs[j].start(jobs[j])
        window(project, first, fused1 if a[0] else None)
        window(combine_, second, fused2 if a[1] else None)
    return run


def _kinds(b, size):
    low = size < MIN_ROWS
    sizes = LOW_SIZES if low else SIZES
    i = sizes.index(size)
    lo = (sizes[i - 1] + size) // 2 + 1 if i else (MP1_MIN if low else max(MIN_ROWS, 1))
    hi = (size + sizes[i + 1]) // 2 if i + 1 < len(sizes) else (MIN_ROWS - 1 if low else MAX_ROWS)
    out = [(False, False, False)]
    for t in (lo, size, hi):
        w13, w2 = _unpacks(b.experts, t)
        out += [(m, w13, w2) for m in (False, True) if not m or ovl.on(t, ovl.MSG_MIN_ROWS)]
    if ovl.UNPACK_ON and ovl.on(size):
        out.append((False, True, True))
    return list(dict.fromkeys(out))


def _time(b, agree):
    cases, local, why = [], [], ""
    for size in LOW_SIZES + SIZES:
        ops = jobs = None
        kinds = _kinds(b, size)
        try:
            ops, jobs = _ops(b, size), _jobs(b, size)
        except Exception as exc:
            why = why or f"{size}: {type(exc).__name__}: {str(exc)[:160]}"
        for kind in kinds:
            fns = [None] * 4 if ops is None else [_visit_fn(ops, jobs, kind, a) if size >= MIN_ROWS or not a[0] else None for a in ARRANGEMENTS]
            cases.append((size, kind))
            local.append(fns)
        have = gbench.agree_sum([0.0 if f is None else 1.0 for fns in local[-len(kinds):] for f in fns] + [1.0], agree, b.device)
        for k in range(len(kinds)):
            at, times = len(local) - len(kinds) + k, []
            for j in range(4):
                fine = have is not None and have[4 * k + j] >= have[-1] - 0.5
                try:
                    times.append(float(gbench.graph_us(local[at][j], b.device)) if fine else BIG)
                except Exception as exc:
                    times.append(BIG)
                    why = why or f"{size} {kinds[k]} {ARRANGEMENTS[j]}: {type(exc).__name__}: {str(exc)[:160]}"
            local[at] = times
        del ops, jobs
        ovl.settle()
        gbench._empty()
    total = gbench.agree_sum([t for times in local for t in times] + [1.0], agree, b.device)
    if total is None:
        return [], why or "no agreement on the times"
    lines = []
    for c, key in enumerate(cases):
        t = [x / total[-1] for x in total[4 * c: 4 * c + 4]]
        i = min(range(1, 4), key=lambda j: t[j])
        if not (0.0 < t[i] < BIG / 8 and 0.0 < t[0] < BIG / 8):
            continue
        take = t[0] >= MIN_GAIN * t[i]
        _S.alt[key], _S.best[key] = ARRANGEMENTS[i], ARRANGEMENTS[i] if take else NONE
        lines.append([[key[0], *(int(k) for k in key[1])], [round(x, 1) if x < BIG / 8 else None for x in t], "".join("01"[int(f)] for f in _S.best[key]), take])
    return lines, why


def prepare(layer, weights, agree, capturing):
    if _S.ok is not None or not ARF_ON or capturing():
        return
    dev, box, lines, state = weights[0].device, None, [], [True, ""]
    def stage(fn):
        ok, why, got = state[0], state[1], None
        if not ok:
            return None
        try:
            got = fn()
        except Exception as exc:
            ok, why = False, f"{type(exc).__name__}: {str(exc)[:240]}"
        state[0], state[1] = ovl.agreed(ok, why, agree, dev)
        return got
    def grids():
        g = [float(_S.grid["AR1"]), float(_S.grid["MP1"])]
        t = gbench.agree_sum([g[0], g[0] ** 2, g[1], g[1] ** 2, 1.0], agree, dev)
        if t is None or any(abs(t[i] ** 2 - t[i + 1] * t[4]) > 0.5 for i in (0, 2)):
            raise ValueError(f"the ranks' thread blocks differ ({g})")
    def buffer():
        from bv_core import zca
        if zca._S.buf is None:
            zca._build(box.tp, WIDTH, dev)
        if zca._S.buf is None or zca._S.buf[0] != WIDTH:
            raise ValueError("no ZCA buffer")
        box.buf = zca._S.buf[1]
    def bits():
        good, why = _bits(box)
        if not good:
            raise ValueError(why)
        return why
    box = stage(lambda: _facts(layer, weights))
    stage(grids)
    stage(buffer)
    stage(lambda: _allocate(box))
    stage(lambda: _map(box))
    stage(lambda: _empty_slots(box))
    said = stage(bits)
    _S.eq = state[0]
    if state[0]:
        def room():
            g = torch.Generator(device=dev).manual_seed(793)
            box.res = torch.empty((RES_ROWS, WIDTH), dtype=torch.bfloat16, device=dev)
            for part in box.res.split(8192):
                part.copy_(torch.randn(tuple(part.shape), generator=g, device=dev) * 0.4)
        stage(room)
    if state[0]:
        lines, why = _time(box, agree)
        state[1] = f"{said}; tokens (messages, w13, w2): today / AR1 / MP1 / both us a visit " + ", ".join(f"{c[0][0]} {c[0][1:]}: {' / '.join(str(x) for x in c[1])} -> {c[2]}" for c in lines) + (f" (failed: {why})" if why else "")
    _S.ok, _S.why = bool(state[0] and any(a != NONE for a in _S.best.values())), state[1]
    box = None
    gbench._empty()
    if not (_S.ok or (levlog.AB_ON and _S.eq)):
        _S.recv, _S.peer, _S.seq, _S.raw, _S.hdl = {}, {}, {}, None, None
    size = 0 if _S.raw is None else _S.raw.numel() * 4
    for name, i in (("AR1", 0), ("MP1", 1)):
        levlog.line(name, "timing", cases=[[c[0], c[1][0], c[1][1 + i], c[2][i] == "1"] for c in lines], failed="")
        levlog.line(name, "verdict", ok=_S.ok, bits=_S.eq, why=_S.why, receive_bytes=size)
    say(f"AR1 / MP1 {'ON' if _S.ok else 'OFF (the pairs serve)'}, {size / 2 ** 20:.1f} MiB of receive slots, multicast object {symm.bound(_S.hdl) if _S.hdl is not None else None}: {_S.why}")


def status():
    return (f"{_S.ok} ({_S.why}); attention modules {len(_S.attn)}, MoE modules {len(_S.moe)}, AR1 / MP1 launches recorded {_S.served} / {_S.served2}{', off: ' + _S.off[0] if _S.off else ''}")
