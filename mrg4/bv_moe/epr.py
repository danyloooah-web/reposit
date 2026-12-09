import torch
import triton
import triton.language as tl

EPR_ON = False
EPR_MAX_ROWS = 128
EPR_FORMATS = ("nvfp4",)
EPR_MIN_FREE_GIB = 14.0
EPR_CORE = range(6, 18)
EPR_TEST_TOKENS = (4, 16, 64, 128)
EPR_TEST_RTOL = 1e-4
EPR_SEED = 92653
EPR_SAY_EVERY = 5
EPRF_ON = True
EPRF_MAX_IDS = 1024
FUSED = True


class _S:
    proxies = {}
    said = set()
    prepared = 0
    bytes = 0
    checked = None


class _Shape:
    def __init__(self, n):
        self.shape = (n,)


class _Proxy:
    def __init__(self, module, marlin, w13_amax, w2_amax, n_local, ep_rank, n_global, rank):
        self.real = module
        self.rank = rank
        self._marlin = marlin
        self.w13_weight = _Shape(n_local)
        self.ep_rank = ep_rank
        self.num_global_experts = n_global
        self.w13_amax, self.w2_amax = w13_amax, w2_amax
        self.w13_outer_scale_denominator = module.w13_outer_scale_denominator
        self.w2_outer_scale_denominator = module.w2_outer_scale_denominator
        self.gate_cap, self.up_cap = module.gate_cap, module.up_cap
        self.output_sizes = module.output_sizes
        self.multicast_combine = module.multicast_combine
        self._identity = module._identity
        self.top_k = int(getattr(module, "top_k", 8))
        self.native_sm120 = False
        self.mdec = False


@triton.jit
def _epr_plan(Ids, Out, n, rank, E: tl.constexpr, BLOCK: tl.constexpr, BLOCK_N: tl.constexpr,
              USE_PDL: tl.constexpr = False):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    offs = tl.arange(0, BLOCK_N)
    mask = offs < n
    ids = tl.load(Ids + offs, mask, other=0)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    rows = tl.histogram(ids, E, mask=mask)
    cost = (rows + (BLOCK - 1)) // BLOCK
    prefix = tl.cumsum(cost, 0)
    total = tl.sum(cost, 0)
    below = prefix * 2 <= total
    s_a = tl.sum(below.to(tl.int32), 0)
    low = tl.max(tl.where(below, prefix, 0), 0)
    high = tl.min(tl.where(below, total, prefix), 0)
    s = tl.where(total - low <= high, s_a, s_a + 1)
    s = tl.minimum(s, E)
    mine = tl.where(rank == 0, ids < s, ids >= s)
    tl.store(Out + offs, tl.where(mine, ids, ids + E), mask)


def plan(ids, rank, block, n_experts, pdl=False):
    flat = ids.reshape(-1)
    if flat.dtype != torch.int32:
        flat = flat.to(torch.int32)
    flat = flat.contiguous()
    out = torch.empty_like(flat)
    if flat.numel():
        opts = {"launch_pdl": True} if pdl else {}
        block_n = max(triton.next_power_of_2(flat.numel()), 16)
        _epr_plan[(1,)](flat, out, flat.numel(), int(rank), int(n_experts), int(block), block_n, bool(pdl),
                        num_warps=max(4, min(16, block_n // 128)), **opts)
    return out.view(ids.shape)


def plan_ref(ids, rank, block, n_experts):
    flat = ids.reshape(-1).long()
    rows = torch.bincount(flat, minlength=n_experts)[:n_experts]
    cost = (rows + block - 1) // block
    prefix = torch.cumsum(cost, 0)
    total = int(cost.sum())
    below = prefix * 2 <= total
    s_a = int(below.sum())
    low = int(prefix[below].max()) if s_a else 0
    high = int(prefix[~below].min()) if s_a < n_experts else total
    s = min(s_a if total - low <= high else s_a + 1, n_experts)
    mine = (flat < s) if rank == 0 else (flat >= s)
    return torch.where(mine, flat, flat + n_experts).to(torch.int32).view(ids.shape), s


@triton.jit
def _eprf(Ids, Remap, Dst2Src, Counts, Offsets, SortedIds, ExpertIds, NumPadded, n, rank, max_blocks,
          E: tl.constexpr, COST: tl.constexpr, BLOCK_N: tl.constexpr, BSM: tl.constexpr, MB_POW2: tl.constexpr,
          MARLIN: tl.constexpr, USE_PDL: tl.constexpr = False):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    offs = tl.arange(0, BLOCK_N)
    mask = offs < n
    ids = tl.load(Ids + offs, mask, other=0)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    experts = tl.arange(0, E)
    rows = tl.histogram(ids, E, mask=mask)
    cost = (rows + (COST - 1)) // COST
    prefix = tl.cumsum(cost, 0)
    total = tl.sum(cost, 0)
    below = prefix * 2 <= total
    s_a = tl.sum(below.to(tl.int32), 0)
    low = tl.max(tl.where(below, prefix, 0), 0)
    high = tl.min(tl.where(below, total, prefix), 0)
    s = tl.minimum(tl.where(total - low <= high, s_a, s_a + 1), E)
    mine = tl.where(rank == 0, ids < s, ids >= s)
    remap = tl.where(mine, ids, ids + E)
    tl.store(Remap + offs, remap, mask)
    keys = tl.sort(tl.where(mask, (remap << 12) | offs, (65535 << 12) | offs))
    tl.store(Dst2Src + offs, keys & 0xFFF, mask)
    served = tl.where(rank == 0, experts < s, experts >= s)
    counts = tl.where(served, rows, 0)
    ends = tl.cumsum(counts, 0)
    tl.store(Counts + experts, counts)
    tl.store(Offsets + experts, ends - counts)
    tl.store(Offsets + E, tl.sum(counts, 0))
    if MARLIN:
        tl.debug_barrier()
        blocks = (counts + BSM - 1) // BSM
        bends = tl.cumsum(blocks, 0)
        bstarts = bends - blocks
        nblk = tl.sum(blocks, 0)
        b = tl.arange(0, MB_POW2)
        expert = tl.sum((bends[None, :] <= b[:, None]).to(tl.int32), 1)
        valid = b < nblk
        in_range = b < max_blocks
        tl.store(ExpertIds + b, tl.where(valid, expert, -1), in_range)
        hit = experts[None, :] == expert[:, None]
        start = tl.sum(tl.where(hit, bstarts[None, :], 0), 1)
        count = tl.sum(tl.where(hit, counts[None, :], 0), 1)
        offset = tl.load(Offsets + expert, valid, other=0)
        slots = tl.arange(0, BSM)
        local = (b - start)[:, None] * BSM + slots[None, :]
        used = valid[:, None] & (local < count[:, None])
        src = tl.load(Dst2Src + offset[:, None] + local, used, other=0)
        tl.store(SortedIds + b[:, None] * BSM + slots[None, :], tl.where(used, src, n), in_range[:, None])
        tl.store(NumPadded, nblk * BSM)


def route(ids, rank, cost, n_experts, marlin_block=None, pdl=False):
    flat = ids.reshape(-1)
    if flat.dtype != torch.int32:
        flat = flat.to(torch.int32)
    flat = flat.contiguous()
    n = flat.numel()
    dev = flat.device
    remap = torch.empty_like(flat)
    dst2src = torch.empty_like(flat)
    counts = torch.empty(n_experts, dtype=torch.int32, device=dev)
    offsets = torch.empty(n_experts + 1, dtype=torch.int32, device=dev)
    if marlin_block:
        max_blocks = triton.cdiv(n, marlin_block) + n_experts
        sorted_ids = torch.empty(max_blocks * marlin_block, dtype=torch.int32, device=dev)
        expert_ids = torch.empty(max_blocks, dtype=torch.int32, device=dev)
        num_padded = torch.empty(1, dtype=torch.int32, device=dev)
        bsm, mb = int(marlin_block), triton.next_power_of_2(max_blocks)
    else:
        max_blocks, sorted_ids, expert_ids, num_padded, bsm, mb = 0, dst2src, dst2src, dst2src, 16, 16
    block_n = max(triton.next_power_of_2(n), 16)
    opts = {"launch_pdl": True} if pdl else {}
    _eprf[(1,)](flat, remap, dst2src, counts, offsets, sorted_ids, expert_ids, num_padded, n, int(rank), max_blocks,
                int(n_experts), int(cost), block_n, bsm, mb, bool(marlin_block), bool(pdl),
                num_warps=16 if marlin_block else max(4, min(16, block_n // 64)), **opts)
    routing = (sorted_ids, expert_ids, num_padded, int(marlin_block)) if marlin_block else None
    return remap.view(ids.shape), (dst2src, counts, offsets, routing)


def marlin_route(m90, counts, offsets, rows, tokens, dst2src=None, block_size=None):
    experts = counts.numel()
    block_size = block_size or m90._block_size(min(tokens, rows) / experts)
    max_blocks = triton.cdiv(rows, block_size) + experts
    sorted_ids = torch.empty(max_blocks * block_size, dtype=torch.int32, device=counts.device)
    expert_ids = torch.empty(max_blocks, dtype=torch.int32, device=counts.device)
    num_padded = torch.empty(1, dtype=torch.int32, device=counts.device)
    blocks = min(m90.ROUTE_BLOCKS, triton.next_power_of_2(max_blocks))
    m90._marlin_route[(triton.cdiv(max_blocks, blocks),)](
        counts, offsets, dst2src, sorted_ids, expert_ids, num_padded, rows, max_blocks, experts,
        triton.next_power_of_2(experts), block_size, blocks, num_warps=16)
    return sorted_ids, expert_ids, num_padded, block_size


def cost_block(kind, tokens, mdec=True):
    if not isinstance(kind, str) and kind[0] == "block":
        return int(kind[1])
    if tokens <= 8 or (mdec and 49 <= tokens <= 64):
        return 64
    return 8


def proxy_of(module):
    return _S.proxies.get(id(module)) if EPR_ON else None


def _say_once(say, key, msg):
    if key not in _S.said:
        _S.said.add(key)
        say(msg)


def _nbytes(tensors):
    return sum(t.numel() * t.element_size() for t in tensors if t is not None)


def _bytes_view(t):
    return t.view(torch.uint8) if t.element_size() == 1 else t


def _same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(_bytes_view(a), _bytes_view(b))


def cksum(t):
    flat = t.contiguous().reshape(-1)
    words = flat.view(torch.int32) if flat.numel() * flat.element_size() % 4 == 0 else flat.view(torch.uint8)
    halves = words.view(torch.int16) if words.dtype == torch.int32 else words
    return torch.stack([words.sum(dtype=torch.int64), halves.sum(dtype=torch.int64)])


def prepare(module, fmt, order, agree, say, capturing, stock, mdk, forward_source, kind_of, marlin_block_of=None,
            pdl_of=lambda: False):
    if not EPR_ON or fmt not in EPR_FORMATS:
        return False
    par = stock.get_parallel()
    group = par.moe_ep_group
    if group.world_size != 2 or par.moe_tp_size != 1 or not module.multicast_combine:
        _say_once(say, "shape", f"EPR OFF: needs 2 EP ranks at moe_tp 1 (ep {group.world_size}, tp {par.moe_tp_size})")
        return False
    if capturing():
        _say_once(say, "capture", "EPR OFF for modules first called under CUDA-graph capture")
        return False
    marlin = module._marlin
    device = marlin["w13"][0].device
    num_local = int(module.w13_weight.shape[0])
    n_global = int(module.num_global_experts)
    rank = int(module.ep_rank)
    start = rank * num_local
    local = [t for name in ("w13", "w2") for t in marlin[name]] + [module.w13_amax, module.w2_amax]
    need = _nbytes(local)
    ok, why = True, ""
    if n_global != 2 * num_local or n_global > 128:
        ok, why = False, f"{num_local} local of {n_global} experts"
    elif not all(t is None or (t.is_contiguous() and t.shape[0] == num_local) for t in local):
        ok, why = False, "Marlin tensors not [local experts, ...] contiguous"
    elif kind_of(EPR_TEST_TOKENS[0]) is None:
        ok, why = False, "the node's decode path is off for this format"
    if ok:
        free = torch.cuda.mem_get_info(device)[0]
        reserve = need * (len(EPR_CORE) + 1) if order is not None and order < EPR_CORE.start else 0
        if free - 2 * need - reserve < EPR_MIN_FREE_GIB * 2 ** 30:
            ok, why = False, (f"free {free / 2 ** 30:.1f} GiB - stack {2 * need / 2 ** 30:.2f} - core reserve "
                              f"{reserve / 2 ** 30:.2f} < {EPR_MIN_FREE_GIB} GiB")
    if not agree(module, ok):
        say(f"EPR OFF for block {order}: {why or 'a peer rank declined'}")
        return False
    pairs, full, views, ok, why = [], {}, [], True, ""
    try:
        for name in ("w13", "w2"):
            full[name] = tuple(None if t is None else torch.empty((2 * num_local, *t.shape[1:]), dtype=t.dtype,
                                                                  device=device) for t in marlin[name])
        full["amax"] = tuple(torch.empty(2 * t.shape[0], dtype=t.dtype, device=device)
                             for t in (module.w13_amax, module.w2_amax))
        full["den"] = tuple(torch.empty(2, dtype=t.dtype, device=device)
                            for t in (module.w13_outer_scale_denominator, module.w2_outer_scale_denominator))
        pairs = [(f, t.contiguous()) for name in ("w13", "w2") for f, t in zip(full[name], marlin[name])
                 if t is not None]
        pairs += list(zip(full["amax"], (module.w13_amax.contiguous(), module.w2_amax.contiguous())))
        pairs += list(zip(full["den"], (module.w13_outer_scale_denominator.reshape(1).contiguous(),
                                        module.w2_outer_scale_denominator.reshape(1).contiguous())))
        mine = torch.stack([cksum(t) for _, t in pairs[:-2]])
        every = torch.empty((2 * mine.shape[0], 2), dtype=torch.int64, device=device)
        views = [(_bytes_view(f), _bytes_view(t)) for f, t in pairs] + [(every, mine)]
    except Exception as e:
        pairs, full, views, ok, why = [], {}, [], False, f"allocation / checksums: {type(e).__name__}: {str(e)[:160]}"
    if not agree(module, ok):
        say(f"EPR OFF for block {order}: {why or 'a peer rank could not allocate'}")
        pairs = full = views = None
        _release(capturing)
        return False
    ok, why = True, ""
    try:
        for out, inp in views:
            torch.distributed.all_gather_into_tensor(out, inp, group=group.device_group)
    except Exception as e:
        ok, why = False, f"gather: {type(e).__name__}: {str(e)[:160]}"
    if ok:
        try:
            for f, t in pairs[:-2]:
                if not _same(f[start:start + num_local], t):
                    ok, why = False, "a gathered local half differs from the module's tensor"
            for f, _ in pairs[-2:]:
                if not _same(f[0:1], f[1:2]):
                    ok, why = False, "outer scale denominators differ across ranks"
            peer = 1 - rank
            theirs = every[peer * mine.shape[0]:(peer + 1) * mine.shape[0]]
            arrived = torch.stack([cksum(f[peer * num_local:(peer + 1) * num_local]) for f, _ in pairs[:-2]])
            if not torch.equal(arrived, theirs):
                ok, why = False, "a gathered peer half fails the peer's checksum"
        except Exception as e:
            ok, why = False, f"checks: {type(e).__name__}: {str(e)[:160]}"
    if not agree(module, ok):
        say(f"EPR OFF for block {order}: {why or 'a peer rank failed its gather'}")
        pairs = full = views = None
        _release(capturing)
        return False
    a13, a2 = full["amax"]
    proxy = _Proxy(module, {n: full[n] for n in ("w13", "w2")}, a13, a2, 2 * num_local, 0, 2 * n_global, rank)
    note = ""
    proxy.mdec = bool(mdk.prepare(proxy, agree, say, capturing, stock))
    if not proxy.mdec:
        note = "MDEC not gated on the proxy: Marlin serves its band"
    budget = (mdk._S.checks_left, mdk._S.checks_done, mdk._S.rows_checked)
    ok, why = True, ""
    try:
        if _S.checked is None:
            _S.checked = _check_kernels(proxy, kind_of, marlin_block_of, stock, pdl_of())
        if _S.checked:
            raise RuntimeError(f"integer kernel check: {_S.checked}")
        why = _self_test(module, proxy, fmt, forward_source, kind_of, num_local, n_global,
                         marlin_block_of)
        ok = not why
    except Exception as e:
        ok, why = False, f"self-test: {type(e).__name__}: {str(e)[:200]}"
    mdk._S.checks_left, mdk._S.checks_done, mdk._S.rows_checked = budget
    if not agree(module, ok):
        say(f"EPR OFF for block {order}: {why or 'a peer rank failed its self-test'} "
                               "(the module keeps its own tensors; the stack is released)")
        mdk._S.verdict.pop(proxy, None)
        proxy = pairs = full = views = None
        _release(capturing)
        return False
    for name in ("w13", "w2"):
        marlin[name] = tuple(None if f is None else f[start:start + num_local] for f in full[name])
    local = pairs = views = None
    _release(capturing)
    _S.proxies[id(module)] = proxy
    _S.prepared += 1
    _S.bytes += need
    if _S.prepared == 1 or note or _S.prepared % EPR_SAY_EVERY == 0:
        free = torch.cuda.mem_get_info(device)[0]
        say(f"EPR ON (block {order}): 128-expert stack, balanced split per call <= {EPR_MAX_ROWS} rows, "
            f"+{need / 2 ** 30:.2f} GiB a module; {_S.prepared} module(s) so far (+{_S.bytes / 2 ** 30:.2f} GiB), "
            f"driver free {free / 2 ** 30:.1f} GiB{'; ' + note if note else ''}")
    return True


def _release(capturing):
    if torch.cuda.is_available() and not capturing():
        torch.cuda.empty_cache()


def _check_kernels(proxy, kind_of, marlin_block_of, stock, pdl):
    device = proxy._marlin["w13"][0].device
    n = proxy.w13_weight.shape[0]
    top_k = proxy.top_k
    m90 = stock.marlin_sm90
    g = torch.Generator(device="cpu").manual_seed(EPR_SEED + 1)
    for tokens in range(1, EPR_MAX_ROWS + 1):
        kind = kind_of(tokens)
        if kind is None:
            continue
        ids = torch.rand(tokens, n, generator=g).topk(top_k, dim=1).indices.to(torch.int32).to(device)
        cost = cost_block(kind, tokens, proxy.mdec)
        for rank in (0, 1):
            want, _ = plan_ref(ids, rank, cost, n)
            got = plan(ids, rank, cost, n, pdl)
            if not torch.equal(got, want):
                return f"_epr_plan at {tokens} rows, rank {rank}"
            if FUSED and EPRF_ON and marlin_block_of is not None and ids.numel() <= EPRF_MAX_IDS:
                mb = marlin_block_of(proxy, kind, tokens, ids.numel())
                remap, (d2s, counts, offsets, rt) = route(ids, rank, cost, n, mb, pdl)
                flat = want.reshape(-1)
                _, w_d2s, _, w_counts, w_offsets, *_ = stock.route_metadata(
                    flat, torch.ones(flat.numel(), dtype=torch.float32, device=device), 0, n, 2 * n)
                ok = (torch.equal(remap, want) and torch.equal(d2s, w_d2s) and torch.equal(counts, w_counts)
                      and torch.equal(offsets, w_offsets) and (rt is None) == (mb is None))
                if ok and mb:
                    w_rt = marlin_route(m90, w_counts, w_offsets, flat.numel(), tokens, w_d2s, block_size=mb)
                    ok = all(torch.equal(a, b) for a, b in zip(rt[:3], w_rt[:3])) and rt[3] == w_rt[3]
                if not ok:
                    return f"_eprf at {tokens} rows, rank {rank}, Marlin block {mb}"
    return ""


def _self_test(module, proxy, fmt, forward_source, kind_of, num_local, n_global, marlin_block_of=None):
    device = module._marlin["w13"][0].device
    hidden = module.output_sizes["w2"]
    top_k = proxy.top_k
    full = proxy._marlin
    halves = []
    for r in range(2):
        lo, hi = r * num_local, (r + 1) * num_local
        marlin = {name: tuple(None if f is None else f[lo:hi] for f in full[name]) for name in ("w13", "w2")}
        halves.append(_Proxy(module, marlin, proxy.w13_amax[lo:hi], proxy.w2_amax[lo:hi], num_local, r, n_global, r))
    g = torch.Generator(device="cpu").manual_seed(EPR_SEED)
    mdec = bool(proxy.mdec)
    for tokens in EPR_TEST_TOKENS:
        if tokens > EPR_MAX_ROWS:
            continue
        kind = kind_of(tokens)
        if kind is None:
            continue
        x = (torch.randn(tokens, hidden, generator=g) * 0.5).to(torch.bfloat16).to(device)
        ids = torch.rand(tokens, n_global, generator=g).topk(top_k, dim=1).indices.to(torch.int32).to(device)
        weights = torch.rand(tokens, top_k, generator=g).to(torch.float32).to(device)
        want = sum(forward_source(h, fmt, x, weights, ids, True, kind, partial_only=True) for h in halves)
        got = 0
        for r in range(2):
            got = got + forward_source(proxy, fmt, x, weights, plan(ids, r, cost_block(kind, tokens, mdec), n_global),
                                       True, kind, partial_only=True)
        ref = want.abs().max().item()
        err = (got - want).abs().max().item()
        if not bool(torch.isfinite(got).all()) or err > EPR_TEST_RTOL * max(ref, 1e-6):
            return f"{tokens} rows ({kind if isinstance(kind, str) else kind[0]}): max |EPR - EP| {err:.3e}, max |EP| {ref:.3e}"
        if EPRF_ON and marlin_block_of is not None and ids.numel() <= EPRF_MAX_IDS:
            fused = 0
            for r in range(2):
                ids2, meta = route(ids, r, cost_block(kind, tokens, mdec), n_global,
                                   marlin_block_of(proxy, kind, tokens, ids.numel()))
                fused = fused + forward_source(proxy, fmt, x, weights, ids2, True, kind, partial_only=True, meta=meta)
            if not torch.equal(fused, got):
                d = (fused - got).abs().max().item()
                return f"{tokens} rows: EPRF partial sums differ from EPR's (max {d:.3e})"
    return ""
