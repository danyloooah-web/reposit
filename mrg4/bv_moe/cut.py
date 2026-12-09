from __future__ import annotations
import contextlib
import torch
import triton
import triton.language as tl
from sglang.kernels.ops.gemm.inkling2_marlin_sm90 import _row_scale

CUT_ON = True
CUT_K = 8
CUT_MIN_FREE_GIB = 2.5
CUT_TOL = 4e-2
CUT_TEST_TOKENS = 4096


class _S:
    mods = {}
    current = None
    bytes = 0
    plans = 0
    tested = 0
    off = []
    worst = 0.0
    refused = ""


def say(msg):
    print(f"[bv_cut] {msg}", flush=True)


class Ext:
    def __init__(self, rank, num_local, remote, w13_amax, w2_amax):
        self.rank, self.num_local, self.remote = rank, num_local, remote
        self.k = CUT_K
        self.n = num_local + self.k
        self.a = 0 if rank == 0 else num_local - self.k
        self.w13_amax, self.w2_amax = w13_amax, w2_amax
        self.ok = None


@triton.jit
def _sorted_partial_cut(Res, Src2dst, Offsets, Ids, XAmax, WAmax, WDenominator, Y, start, num, TOP_K: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < N
    first = tl.load(Offsets).to(tl.int64)
    last = tl.load(Offsets + num).to(tl.int64)
    total = tl.zeros((BLOCK,), tl.float32)
    for k in tl.static_range(TOP_K):
        row = token * TOP_K + k
        pos = tl.load(Src2dst + row).to(tl.int64)
        if (pos >= first) & (pos < last):
            expert = tl.load(Ids + row) - start
            x = tl.load(Res + (pos - first) * N + cols, mask, other=0)
            scale = _row_scale(XAmax, WAmax, WDenominator, expert, row)
            x = (x * scale).to(tl.bfloat16)
            total += x.to(tl.float32)
    tl.store(Y + token * N + cols, total, mask)


@triton.jit
def _cut_offsets(Global, Out, half, lo, hi, a, n, RANK1: tl.constexpr, BLOCK: tl.constexpr):
    c = tl.minimum(tl.maximum(half, tl.load(Global + lo)), tl.load(Global + hi))
    j = tl.arange(0, BLOCK)
    ok = j < n
    v = tl.load(Global + a + j, ok, other=0)
    v = tl.maximum(v, c) if RANK1 else tl.minimum(v, c)
    tl.store(Out + j, v, ok)


@triton.jit
def _cost_units(rows, A: tl.constexpr, UA: tl.constexpr, B: tl.constexpr, UB: tl.constexpr):
    return A * ((rows + (UA - 1)) // UA) + B * ((rows + (UB - 1)) // UB)


@triton.jit
def _cost_offsets(Global, Out, lo, hi, a, n, A: tl.constexpr, UA: tl.constexpr, B: tl.constexpr, UB: tl.constexpr, STEPS: tl.constexpr, RANK1: tl.constexpr, NG: tl.constexpr, BLOCK: tl.constexpr):
    e = tl.arange(0, NG)
    first = tl.load(Global + e)
    end = tl.load(Global + e + 1)
    rows = end - first
    x = tl.load(Global + lo)
    y = tl.load(Global + hi)
    c_lo = x
    c_hi = y
    for _ in tl.static_range(STEPS):
        m = (x + y) // 2
        left = tl.minimum(tl.maximum(m - first, 0), rows)
        d = tl.sum(_cost_units(left, A, UA, B, UB) - _cost_units(rows - left, A, UA, B, UB), axis=0)
        more = d < 0
        x = tl.where(more & (x < y), m + 1, x)
        y = tl.where(more, y, m)
        y = tl.maximum(x, y)
    c = x
    begin = tl.max(tl.where((first <= c) & (rows > 0), first, 0), axis=0)
    stop = tl.min(tl.where(end > c, end, 0x7FFFFFFF), axis=0)
    c = begin + ((c - begin + UA // 2) // UA) * UA
    c = tl.minimum(tl.maximum(tl.minimum(c, stop), c_lo), c_hi)
    j = tl.arange(0, BLOCK)
    ok = j < n
    v = tl.load(Global + a + j, ok, other=0)
    v = tl.maximum(v, c) if RANK1 else tl.minimum(v, c)
    tl.store(Out + j, v, ok)


COST_MSN, COST_MGX = (3, 192, 2, 64), (16, 256, 1, 64)
COST_MSN3 = (0, 64, 1, 64)
COST_ON, COST_STEPS = True, 18


def _by_cost(tokens):
    from bv_core import levlog
    return COST_ON and levlog.arm("CCT") is not False


def ext_of(experts):
    ext = _S.mods.get(id(experts))
    return ext if CUT_ON and ext is not None and ext.ok else None


@contextlib.contextmanager
def active(ext):
    saved, _S.current = _S.current, ext
    try:
        yield
    finally:
        _S.current = saved


def plan(counts, offsets, dst2src, base_plan):
    ext = _S.current
    if ext is None:
        return None
    if offsets.numel() != ext.num_local + 1 or offsets.dtype != torch.int32:
        if not _S.refused:
            _S.refused = f"offsets {tuple(offsets.shape)} {offsets.dtype}"
            say(f"no cut plan: {_S.refused} (the base's split serves)")
        return None
    n_global = 2 * ext.num_local
    base = offsets.storage_offset() - ext.rank * ext.num_local
    if base < 0 or offsets.stride(0) != 1:
        return None
    everything = torch.as_strided(offsets, (n_global + 1,), (1,), base)
    mine = torch.empty(ext.n + 1, dtype=torch.int32, device=offsets.device)
    tokens = dst2src.numel() // 8
    if _by_cost(tokens):
        from bv_moe import msn
        _cost_offsets[(1,)](everything, mine, ext.num_local - ext.k, ext.num_local + ext.k, ext.a, ext.n + 1, *(COST_MSN3 if msn._S.ok3 is True and tokens < msn.MAX3 else COST_MSN if tokens < msn.MAX13 else COST_MGX), COST_STEPS, ext.rank == 1, n_global, triton.next_power_of_2(ext.n + 1),
                            num_warps=4)
    else:
        _cut_offsets[(1,)](everything, mine, dst2src.numel() // 2, ext.num_local - ext.k, ext.num_local + ext.k, ext.a, ext.n + 1, ext.rank == 1, triton.next_power_of_2(ext.n + 1), num_warps=4)
    out = base_plan(None, mine, dst2src)
    out.ext = ext
    _S.plans += 1
    return out


def _unpack_into(words, scales, dst, offsets):
    from bv_base import grouped
    experts, n, k = dst.shape
    grouped._unpack_live[(experts, n // 64, k // (16 * grouped.UNPACK_ROWS))](words, scales.view(torch.uint8), offsets, dst.view(torch.int32), n, k, grouped.UNPACK_ROWS, num_warps=4)


def weights(marlin, out_size, width, p, scratch, unpack):
    words, scales, _ = marlin
    ext = p.ext
    r_words, r_scales = ext.remote[(out_size, width)]
    full = scratch[: ext.n * out_size * width].view(ext.n, out_size, width)
    own = slice(0, ext.num_local) if ext.rank == 0 else slice(ext.k, ext.n)
    far = slice(ext.num_local, ext.n) if ext.rank == 0 else slice(0, ext.k)
    unpack(words, scales, full[own], p.offsets[own.start: own.stop + 1])
    unpack(r_words, r_scales, full[far], p.offsets[far.start: far.stop + 1])
    return full


def sorted_partial(res, p, ids, scales, top_k, out, src2dst):
    tokens = ids.numel() // top_k
    if out.numel():
        amax, _, den = scales
        from bv_moe import spc3
        if spc3.takes(out) and out.is_contiguous():
            from bv_core import spe
            if not spe.split_combine(out, tokens, lambda t0, n: spc3.launch(res, src2dst, p.offsets, ids, amax, p.ext.w2_amax, den, out, p.ext.a, p.ext.n, top_k, t0, n)):
                spc3.launch(res, src2dst, p.offsets, ids, amax, p.ext.w2_amax, den, out, p.ext.a, p.ext.n, top_k)
            return out
        _sorted_partial_cut[(tokens, triton.cdiv(out.shape[1], 1024))](
            res, src2dst, p.offsets, ids, amax, p.ext.w2_amax, den, out, p.ext.a, p.ext.n, top_k, out.shape[1], 1024, enable_fp_fusion=False)
    return out


def _bytes(t):
    return t.contiguous().reshape(-1).view(torch.uint8)


def _cksum(t):
    b = t.contiguous().reshape(-1)
    b = b.view(torch.uint8)
    n = b.numel() // 8 * 8
    return torch.stack([b[:n].view(torch.int64).sum(), b.sum(dtype=torch.int64)])


def prepare(experts, agree, capturing, parallel):
    if not CUT_ON or id(experts) in _S.mods or experts._marlin["w13"][2] is None:
        return
    group = parallel.moe_ep_group
    if capturing() or group.world_size != 2 or parallel.moe_tp_size != 1:
        return
    ok, why, rank = True, "", int(experts.ep_rank)
    try:
        marlin = experts._marlin
        num_local = int(experts.w13_weight.shape[0])
        device = marlin["w13"][0].device
        ok = (int(experts.num_global_experts) == 2 * num_local and marlin["w13"][2] is not None and CUT_K * 2 <= num_local
              and all(t.is_contiguous() and t.shape[0] == num_local for n in ("w13", "w2") for t in marlin[n][:2])
              and experts.w13_amax.numel() == num_local and experts.w2_amax.numel() == num_local)
        why = "" if ok else "not an NVFP4 64 + 64 Marlin module"
        free = torch.cuda.mem_get_info(device)[0] / 2 ** 30
        if ok and free < CUT_MIN_FREE_GIB + 0.3:
            ok, why = False, f"free {free:.1f} GiB"
    except Exception as e:
        ok, why = False, f"{type(e).__name__}: {str(e)[:120]}"
    if not agree(experts, ok):
        _S.off.append(why or "a peer rank declined")
        if len(_S.off) <= 2:
            say(f"CUT OFF for a module: {_S.off[-1]}")
        return
    pick = slice(num_local - CUT_K, num_local) if rank == 0 else slice(0, CUT_K)
    send, recv = [], []
    try:
        for n in ("w13", "w2"):
            send += [marlin[n][0][pick].contiguous(), marlin[n][1][pick].contiguous()]
        send += [experts.w13_amax[pick].contiguous(), experts.w2_amax[pick].contiguous()]
        recv = [torch.empty((2, *t.shape), dtype=t.dtype, device=t.device) for t in send]
        mine = torch.stack([_cksum(t) for t in send])
        both = torch.empty((2, *mine.shape), dtype=mine.dtype, device=mine.device)
    except Exception as e:
        ok, why = False, f"allocation: {type(e).__name__}: {str(e)[:120]}"
    if not agree(experts, ok):
        _S.off.append(why or "a peer rank could not allocate")
        return
    try:
        for out, inp in [(r, s) for r, s in zip(recv, send)] + [(both, mine)]:
            torch.distributed.all_gather_into_tensor(_bytes_out(out), _bytes(inp), group=group.device_group)
        peer = 1 - rank
        got = [r[peer].clone() for r in recv]
        if not torch.equal(torch.stack([_cksum(t) for t in got]), both[peer]):
            ok, why = False, "a gathered boundary expert differs from the peer's checksum"
        recv = None
        w13_w, w13_s, w2_w, w2_s, a13, a2 = got
        n13, k13 = marlin["w13"][0].shape[2] // 2, marlin["w13"][0].shape[1] * 16
        n2, k2 = marlin["w2"][0].shape[2] // 2, marlin["w2"][0].shape[1] * 16
        order = (lambda own, far: (own, far)) if rank == 0 else (lambda own, far: (far, own))
        ext = Ext(rank, num_local, {(n13, k13): (w13_w, w13_s), (n2, k2): (w2_w, w2_s)}, torch.cat(order(experts.w13_amax.contiguous(), a13)), torch.cat(order(experts.w2_amax.contiguous(), a2)))
        from bv_base import moe_route
        need = ext.n * max(n13 * k13, n2 * k2)
        dev = marlin["w13"][0].device
        if dev not in moe_route._SCRATCH or moe_route._SCRATCH[dev].numel() < need:
            moe_route._SCRATCH[dev] = torch.empty(need, dtype=torch.bfloat16, device=dev)
        if (n13, k13) == (n2, k2):
            ok, why = False, "w13 and w2 have one shape"
    except Exception as e:
        ok, why = False, f"{type(e).__name__}: {str(e)[:120]}"
    if not agree(experts, ok):
        _S.off.append(why or "a peer rank failed its exchange")
        say(f"CUT OFF for a module: {_S.off[-1]}")
        return
    _S.mods[id(experts)] = ext
    _S.bytes += sum(t.numel() * t.element_size() for t in (w13_w, w13_s, w2_w, w2_s))
    if len(_S.mods) in (1, 20):
        say(f"CUT exchange done for {len(_S.mods)} module(s): {CUT_K} boundary experts a rank, {_S.bytes / 2 ** 30:.2f} GiB")


def _bytes_out(t):
    return t.reshape(-1).view(torch.uint8)


def forward(module, x, forward_batch, combine, base_forward, agree, capturing, min_tokens):
    ext = _S.mods.get(id(module.experts)) if CUT_ON else None
    if ext is None or x.shape[0] < min_tokens or ext.ok is False:
        return base_forward(module, x, forward_batch, combine)
    if ext.ok is None:
        if capturing():
            return base_forward(module, x, forward_batch, combine)
        from bv_core import arf
        with arf.held():
            _test(module, x, forward_batch, combine, base_forward, agree, ext)
        if not ext.ok:
            return base_forward(module, x, forward_batch, combine)
    with active(ext):
        return base_forward(module, x, forward_batch, combine)


def _test(module, x, forward_batch, combine, base_forward, agree, ext):
    ok, why, err = True, "", float("nan")
    try:
        g = torch.Generator(device="cpu").manual_seed(1130 + len(_S.mods))
        probe = (torch.randn(CUT_TEST_TOKENS, x.shape[1], generator=g) * (torch.rand(CUT_TEST_TOKENS, 1, generator=g) * 2 + 0.1)).to(device=x.device, dtype=x.dtype)
        ref = base_forward(module, probe, forward_batch, combine)
        ref = (ref[0] if isinstance(ref, tuple) else ref).float().clone()
        with active(ext):
            got = base_forward(module, probe, forward_batch, combine)
        got = (got[0] if isinstance(got, tuple) else got).float()
        err = float(((got - ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-12)).max())
        ok = bool(torch.isfinite(got).all()) and err <= CUT_TOL
        why = "" if ok else f"max row rel err {err:.3e}"
    except Exception as e:
        ok, why = False, f"{type(e).__name__}: {str(e)[:160]}"
    ext.ok = bool(agree(module.experts, ok))
    _S.tested += 1
    _S.worst = max(_S.worst, err if err == err else 0.0)
    if not ext.ok:
        _S.off.append(why or "a peer rank failed its dual run")
        say(f"CUT OFF for module {_S.tested}: {_S.off[-1]}")
    elif _S.tested in (1, 20):
        say(f"CUT ON for {sum(1 for e in _S.mods.values() if e.ok)} module(s) so far: dual run max row rel err {_S.worst:.2e} (tol {CUT_TOL})")
