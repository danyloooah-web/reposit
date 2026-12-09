from __future__ import annotations
import torch
from bv_core import gbench, kv8a, kv8m, levlog
from bv_core import mgc
from bv_core import kv8x

KV8_ON = True
PAGE, CACHES = kv8m.PAGE, kv8m.CACHES
FIRST_LAYER, LAST_LAYER = 5, 23
RESERVE_BYTES = int(16.5 * 2 ** 30)
MARGIN_BYTES = int(1.0 * 2 ** 30)
MAX_WORK, EXTEND_WORK, VERIFY_WORK = 512, 512, 512
GROWTH_MARGIN = 64
LEVEL_ON = True
MAX_ROWS = 512
REQUEST_TOKENS = 57344
REQUEST_PAGES = REQUEST_TOKENS // PAGE
MIN_PAGES = REQUEST_PAGES + GROWTH_MARGIN
TOL = 1e-2
BOOT_LENS = ((20000,), (4100, 9000, 1031, 600, 9, 2500, 12345, 130))
TIME_REQUESTS = (8, 4, 1)
MIN_GAIN = 1.03


class _S:
    ok = None
    why = ""
    radix = {}
    arena = None
    pages = 0
    heads = 0
    reading = 0
    peak0 = 0
    arena_bytes = 0
    budget = None
    allocated = 0
    boot_bytes = 0
    st = None
    fused = None
    table = None
    cache_of = None
    k5 = None
    spt = None
    prefix = None
    cov_len = None
    active = False
    view = None
    served = 0
    plans = 0
    quants = 0
    faults = 0
    noted = 0.0
    said = set()
    early = ""


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_kv8] {msg}", flush=True)


def _fault(where, exc):
    _S.active = False
    _S.faults += 1
    say(f"KV8: {where} raised {type(exc).__name__}: {str(exc)[:240]} - this forward's global visits are G1's")


def _need(ok, why):
    if not ok:
        raise RuntimeError(why)


def page_bytes(heads: int, dim: int) -> int:
    return sum(PAGE * heads * (dim // 2 + kv8x.k_cols(dim, kv8x.bits_of(c, CACHES))) + 2 * PAGE * heads * 4 for c in range(CACHES))


def arena_pages(free: int, cached: int, heads: int, dim: int) -> int:
    return max(0, (int(free) + int(cached) - RESERVE_BYTES - MARGIN_BYTES) // page_bytes(heads, dim))


def requests(pages: int) -> int:
    return max(0, pages - GROWTH_MARGIN) // REQUEST_PAGES


def _agree_min(value: int) -> int:
    import torch.distributed as dist
    from sglang.srt.models.inkling_common import inkling2_moe
    try:
        group = inkling2_moe.get_parallel().attn_tp_group
        if group.world_size == 1:
            return int(value)
        t = torch.tensor([int(value)], dtype=torch.int64)
        dist.all_reduce(t, op=dist.ReduceOp.MIN, group=group.cpu_group)
        return int(t.item())
    except Exception as exc:
        say(f"KV8: the agreement failed ({type(exc).__name__}: {str(exc)[:160]})")
        return 0


def _off(why):
    _S.ok, _S.why, _S.active = False, why, False
    _S.arena = _S.table = _S.cache_of = _S.view = None
    _S.st = _S.fused = _S.k5 = _S.spt = _S.prefix = _S.cov_len = None
    gbench._empty()
    levlog.line("KV8", "verdict", ok=False, why=why)
    say(f"KV8 OFF (G1 serves): {why}")


def prebuild():
    if KV8_ON and _S.ok is None:
        kv8a.prebuild()


def _backend():
    from sglang.srt.model_executor.forward_context import get_attn_backend
    backend = get_attn_backend()
    if not hasattr(backend, "_fa_kernels"):
        backend = getattr(backend, "full_attn_backend", None)
    _need(backend is not None and hasattr(backend, "get_paged_mha_kv_cache"), "the attention backend has no paged FA4 KV cache")
    return backend


def _metadata():
    md = _backend().forward_metadata
    return md.page_table, md.cache_seqlens_int32


def prepare(module, capturing, g1_ok):
    if not KV8_ON or getattr(module, "is_local", True):
        return
    try:
        _prepare(module, capturing, g1_ok)
    except Exception as exc:
        _off(f"prepare raised {type(exc).__name__}: {str(exc)[:240]}")


def _prepare(module, capturing, g1_ok):
    try:
        for layer in (module.attn if isinstance(module.attn, torch.nn.ModuleList) else [module.attn]):
            _S.radix[layer.layer_id] = layer
    except Exception as exc:
        say(f"KV8: layer {getattr(module, 'layer_id', '?')}'s caches: {type(exc).__name__}: {str(exc)[:160]}")
    if _S.ok is not None or _S.arena is not None:
        return
    if capturing():
        _off("the first global block was prepared inside a graph capture")
        return
    pages, why, free, cached, dev = 0, "", 0, 0, None
    try:
        _need(g1_ok, "G1 is off on this rank")
        _need(module.layer_id == FIRST_LAYER, f"the first global block prepared is layer {module.layer_id}, not {FIRST_LAYER}")
        _need(module.num_tp_kv_heads == 4 and module.num_tp_heads == 12 and module.head_dim == 128 and module.rel_extent == kv8a.EXTENT and module.fused_decode_prologue,
              f"{module.num_tp_heads} / {module.num_tp_kv_heads} heads, d {module.head_dim}, extent {module.rel_extent}, fused prologue {module.fused_decode_prologue}")
        _need(torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0), "not sm90")
        dev = torch.device("cuda", torch.cuda.current_device())
        free = torch.cuda.mem_get_info(dev)[0]
        cached = torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev)
        _S.reading, _S.peak0 = free + cached, torch.cuda.max_memory_reserved(dev)
        _S.allocated = torch.cuda.memory_allocated(dev)
        pages = arena_pages(free, cached, 4, 128)
    except Exception as exc:
        pages, why = 0, f"{type(exc).__name__}: {str(exc)[:200]}"
    mine, pages = pages, _agree_min(pages)
    gib = 2 ** 30
    levlog.line("KV8", "arena", free_gib=round(free / gib, 2), cached_gib=round(cached / gib, 2), reading_gib=round((free + cached) / gib, 2), allocated_gib=round(_S.allocated / gib, 2), reserve_gib=round(RESERVE_BYTES / gib, 2), margin_gib=round(MARGIN_BYTES / gib, 2), pages=pages, pages_this_rank=mine,
                arena_gib=round(pages * page_bytes(4, 128) / gib, 2), page_mib=round(page_bytes(4, 128) / 2 ** 20, 3), request_tokens=REQUEST_TOKENS, requests=requests(pages))
    if pages < MIN_PAGES:
        _off(why or f"no room: {free / gib:.2f} GiB free + {cached / gib:.2f} cached at prepare - reserve {RESERVE_BYTES / gib:.2f} - margin {MARGIN_BYTES / gib:.2f} = {mine} pages on this rank, {pages} on the smaller; one {REQUEST_TOKENS}-token request needs {MIN_PAGES}")
        return
    good, cases = False, []
    try:
        _allocate(pages, dev)
        good, why, cases = _boot(dev)
    except Exception as exc:
        good, why = False, f"{type(exc).__name__}: {str(exc)[:240]}"
    levlog.line("KV8", "timing", cases=cases, failed="" if good else why)
    if not _agree_min(int(good)):
        _off(why if not good else "the other rank's boot check failed")
        return
    gbench._empty()
    _S.why = why
    say(f"KV8: arena {pages} shadow pages ({_S.arena_bytes / gib:.2f} GiB, {requests(pages)} requests of {REQUEST_TOKENS} tokens); {why}; the table at the end of this forward")


def _arena(pages, dev, heads=4, dim=128):
    return ([torch.empty((pages, PAGE, heads, kv8x.k_cols(dim, kv8x.bits_of(c, CACHES))), dtype=torch.int8, device=dev) for c in range(CACHES)],
            [torch.empty((pages, heads, dim, PAGE // 2), dtype=torch.int8, device=dev) for _ in range(CACHES)],
            [torch.empty((pages, heads, PAGE), dtype=torch.float32, device=dev) for _ in range(CACHES)],
            [torch.empty((pages, heads, PAGE), dtype=torch.float32, device=dev) for _ in range(CACHES)])


def _allocate(pages, dev):
    heads, dim = 4, 128
    _S.arena = _arena(pages, dev, heads, dim)
    _S.pages, _S.heads, _S.arena_bytes = pages, heads, pages * page_bytes(heads, dim)
    _S.boot_bytes = _S.arena_bytes
    from sglang.srt.model_executor.forward_context import get_req_to_token_pool
    k5, _ = _backend().get_paged_mha_kv_cache(_S.radix[FIRST_LAYER])
    _need(k5.dtype == torch.bfloat16 and tuple(k5.shape[1:]) == (PAGE, heads, dim), f"cache {FIRST_LAYER}'s K is {tuple(k5.shape)} {k5.dtype}")
    rows, width = get_req_to_token_pool().req_to_token.shape
    maxp = -(-width // PAGE)
    _need(rows <= MAX_ROWS, f"{rows} request rows: the manager's one sequential program holds the batch in registers")
    st = kv8m.ShadowState.create(k5.shape[0], pages, rows, MAX_WORK, device=dev, live=pages)
    _S.budget = torch.full((1,), max(MIN_PAGES, pages) - GROWTH_MARGIN, dtype=torch.int32, device=dev)
    _S.st, _S.fused, _S.k5 = st, kv8m.Fused(st, max_bs=rows, max_pages=maxp), k5
    _S.spt = torch.full((rows, maxp), -1, dtype=torch.int32, device=dev)
    _S.prefix = torch.zeros((rows,), dtype=torch.int32, device=dev)
    _S.cov_len = torch.zeros((rows,), dtype=torch.int32, device=dev)
    kv8a.warm(dev)
    mgc.prepare(dev)
    _S.fused.warmup(k5, _S.spt, _S.prefix, _S.cov_len)
    say(f"KV8 manager: {k5.shape[0]} pool pages, {pages} shadow pages, {rows} req rows, {maxp} page-table columns")


def _case(lens, g, dev):
    batch, heads, group, d = len(lens), 4, 3, 128
    per = [-(-s // PAGE) for s in lens]
    num = sum(per) + 1
    perm, pt, at = torch.randperm(num, generator=g), torch.zeros((batch, max(per)), dtype=torch.int32), 0
    for b, n in enumerate(per):
        pt[b, :n] = perm[at: at + n].to(torch.int32)
        at += n
    kc = (torch.randn(num, PAGE, heads, d, generator=g) * 0.5).to(torch.bfloat16)
    vc = torch.randn(num, PAGE, heads, d, generator=g).to(torch.bfloat16)
    kc[0, 3, 1], vc[0, 5, 2] = 0, 0
    tokens, hq = batch * 8, heads * group
    q = (torch.randn(tokens, hq, d, generator=g) * 0.5).to(torch.bfloat16)
    rb = (torch.randn(tokens, hq, kv8a.EXTENT, generator=g) * 0.7).to(torch.bfloat16)
    proj = torch.randn(tokens, hq * d + hq + 8, generator=g).to(torch.bfloat16)
    return dict(q=q.to(dev), kc=kc.to(dev), vc=vc.to(dev), pt=pt.to(dev), rb=rb.to(dev), proj=proj.to(dev), seq=torch.tensor(lens, dtype=torch.int32, device=dev), lens=lens, num=num)


def _table_of(kc, vc, arena, pages):
    return kv8a.make_table([kc] * CACHES, [vc] * CACHES, *([x[:pages] for x in part] for part in arena))


def _quantize(table, kc, pool, shadow, fp, dev):
    n = pool.numel()
    wp, ws = (torch.full((MAX_WORK + 1,), -1, dtype=torch.int32, device=dev) for _ in range(2))
    wp[:n], ws[:n] = pool, shadow
    kv8a.quantize_pages(table, kc, wp, ws, torch.tensor([n], dtype=torch.int32, device=dev), fp, max_work=MAX_WORK)


def check_quantize(c, arena, dev):
    n, kc, vc = c["num"], c["kc"], c["vc"]
    table = _table_of(kc, vc, arena, n)
    shadow = torch.arange(n - 1, -1, -1, dtype=torch.int32, device=dev)
    fp = torch.zeros((n + 1, kv8m.fp_words()), dtype=torch.int32, device=dev)
    _quantize(table, kc, torch.arange(n, dtype=torch.int32, device=dev), shadow, fp, dev)
    sp = shadow.long()
    for which, x in enumerate((kc, vc)):
        f = torch.stack([x[:, 0, 0, :8], x[:, PAGE - 1, 0, :8]], 1).contiguous().view(torch.int32).reshape(n, -1)
        for i in range(CACHES):
            deq = (kv8a.dequant_k(arena[0][i][sp], arena[2][i][sp], kv8x.bits_of(i, CACHES)) if which == 0
                   else kv8a.dequant_v(arena[1][i][sp], arena[3][i][sp]))
            err = ((deq - x.float()).norm(dim=-1) / x.float().norm(dim=-1).clamp_min(1e-6)).max().item()
            if not err < 0.35:
                return f"cache {i} {'KV'[which]}: row rel err {err:.3f} after the {kv8x.bits_of(i, CACHES) if which == 0 else 4}-bit round trip"
            a = (2 * i + which) * kv8m.FP_UNIT
            if not torch.equal(fp[sp][:, a: a + kv8m.FP_UNIT], f):
                return f"cache {i} {'KV'[which]}: fingerprint words differ"
    return ""


def float_attention(c, arena, cache, spt, prefix, cov):
    d, outs, scale = 128, [], 128 ** -0.5
    gate, sinks = _gate(c)
    for b, n in enumerate(c["lens"]):
        pages = -(-n // PAGE)
        pp = c["pt"][b, :pages].long()
        k, v = c["kc"][pp].float(), c["vc"][pp].float()
        t8 = min(max(n - 8 - kv8a.EXTENT + 1, 0) // PAGE, int(prefix[b]) // PAGE, int(cov[b]))
        if t8:
            sp = spt[b, :t8].long()
            k[:t8] = kv8a.dequant_k(arena[0][cache][sp], arena[2][cache][sp], kv8x.bits_of(cache, CACHES))
            v[:t8] = kv8a.dequant_v(arena[1][cache][sp], arena[3][cache][sp])
        k, v = (x.reshape(-1, 4, d)[:n].transpose(0, 1).repeat_interleave(3, 0) for x in (k, v))
        q = c["q"][b * 8: b * 8 + 8].float().transpose(0, 1)
        s = torch.einsum("hqd,hnd->hqn", q, k) * scale
        dist = (torch.arange(n - 8, n, device=q.device)[:, None] - torch.arange(n, device=q.device)[None, :])
        rb = c["rb"][b * 8: b * 8 + 8].float().transpose(0, 1)
        bias = torch.gather(rb, 2, dist.clamp(0, kv8a.EXTENT - 1)[None].expand(12, -1, -1))
        s = torch.where(dist < 0, float("-inf"), s + torch.where((dist >= 0) & (dist < kv8a.EXTENT), bias, 0.0))
        lse = torch.logsumexp(s, 2)
        outs.append((torch.einsum("hqn,hnd->hqd", torch.softmax(s, 2), v), lse))
    o = torch.cat([x.transpose(0, 1) for x, _ in outs])
    lse = torch.cat([x.transpose(0, 1) for _, x in outs])
    out = o * torch.sigmoid(gate.float().view(o.shape)) * torch.sigmoid(lse - sinks.float())[..., None]
    return out


def _gate(c):
    return c["proj"][:, : 12 * 128], c["proj"][:, 12 * 128: 12 * 128 + 12]


def _run(c, table, cache, spt, prefix, cov):
    import functools
    from sglang.kernels.ops.attention import inkling2_attn
    gate, sinks = _gate(c)
    parts = kv8a.verify_partials(c["q"], c["kc"], c["vc"], c["pt"], c["seq"], c["rb"], 128 ** -0.5, spt, prefix, cov, table=table, cache=cache)
    return kv8a.combine(functools.partial(inkling2_attn.combine_gate_sink, gate=gate, sinks=sinks), parts)


def row_err(a, b):
    a, b = a.float().view(-1, 128), b.float().view(-1, 128)
    return ((a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-6)).max().item()


def coverages(c, dev):
    prefix = (c["seq"] - 8).contiguous()
    full = (prefix // PAGE).to(torch.int32).contiguous()
    spt = (c["num"] - 1 - c["pt"]).to(torch.int32).contiguous()
    part = torch.tensor([(int(x) * ((i + 1) % 4)) // 3 for i, x in enumerate(full.tolist())], dtype=torch.int32, device=dev)
    hole = torch.where(torch.arange(spt.shape[1], device=dev)[None, :] < part[:, None], spt, torch.full_like(spt, -1))
    return (("full", spt, prefix, full), ("none", torch.full_like(spt, -1), prefix, torch.zeros_like(full)), ("part", hole, prefix, part))


def _boot_caches(name):
    """r4kw48: each coverage case on its usual cache, and the full / part cases also on the first cache of every other
    shadow key width (so every width's reader and quantizer face the float reference at boot)."""
    base = {"full": 0, "none": 3, "part": CACHES - 1}[name]
    if name == "none":
        return [base]
    return [base] + [next(c for c in range(CACHES) if kv8x.bits_of(c, CACHES) == w) for w in kv8x.widths() if w != kv8x.bits_of(base, CACHES)]


def _check_early(dev):
    """r4kvp EARLY: the INT8 partials kernel with its PDL wait below the prologue against the one with the wait first, on
    fresh boot cases (quantized into the arena first) at every coverage: every output bit-equal, or the wait stays first."""
    kv8a._N.early = False
    if not kv8a.EARLY_ON:
        return "off"
    g, n = torch.Generator(device="cpu").manual_seed(75), 0
    try:
        for lens in BOOT_LENS:
            c = _case(lens, g, dev)
            bad = check_quantize(c, _S.arena, dev)
            if bad:
                return f"OFF (quantize: {bad})"
            table = _table_of(c["kc"], c["vc"], _S.arena, c["num"])
            for name, spt, prefix, cov, cache in ((nm, s, p, cv, ca) for nm, s, p, cv in coverages(c, dev) for ca in _boot_caches(nm)):
                outs = []
                for early in (False, True, False, True):
                    kv8a._N.early = early
                    outs.append(_run(c, table, cache, spt, prefix, cov))
                kv8a._N.early = False
                torch.cuda.synchronize(dev)
                if not all(torch.equal(outs[0].view(torch.int16), o.view(torch.int16)) for o in outs[1:]):
                    return f"OFF ({len(lens)} requests, {name} coverage: the early-wait kernel's output differs)"
                n += 1
    except Exception as exc:
        kv8a._N.early = False
        return f"OFF ({type(exc).__name__}: {str(exc)[:200]})"
    kv8a._N.early = True
    return f"ON ({n} boot cases bit-equal, twice each)"


def _boot(dev):
    from sglang.kernels.ops.attention import inkling2_attn
    from sglang.kernels.ops.attention.inkling2_decode_attention_sm90 import decode_partials
    g, worst, stockw = torch.Generator(device="cpu").manual_seed(73), 0.0, 0.0
    for lens in BOOT_LENS:
        c = _case(lens, g, dev)
        bad = check_quantize(c, _S.arena, dev)
        if bad:
            return False, f"quantize: {bad}", []
        table = _table_of(c["kc"], c["vc"], _S.arena, c["num"])
        gate, sinks = _gate(c)
        stock = inkling2_attn.combine_gate_sink(*decode_partials(c["q"], c["kc"], c["vc"], c["pt"], c["seq"], c["rb"], 128 ** -0.5), gate=gate, sinks=sinks)
        for name, spt, prefix, cov, cache in ((nm, s, p, cv, ca) for nm, s, p, cv in coverages(c, dev) for ca in _boot_caches(nm)):
            got = _run(c, table, cache, spt, prefix, cov)
            torch.cuda.synchronize(dev)
            if not bool(torch.isfinite(got.float()).all()):
                return False, f"{len(lens)} requests, {name} coverage: non-finite output", []
            err = row_err(got, float_attention(c, _S.arena, cache, spt, prefix, cov))
            worst = max(worst, err)
            if name == "none":
                stockw = max(stockw, row_err(got, stock))
            if not err <= TOL or not stockw <= TOL:
                return False, f"{len(lens)} requests, {name} coverage: row rel err {err:.2e} vs float attention, {stockw:.2e} vs stock (nothing covered) > {TOL:g}", []
    _S.early = _check_early(dev)
    say(f"KV8 early wait: {_S.early}")
    cases = _times(dev)
    why = f"quantize = the formula bit for bit, row rel err {worst:.1e} vs float attention on the INT8 values, {stockw:.1e} vs stock uncovered"
    full = [t for t in cases if t[0][1] == "full"]
    why += "; G1 / KV8 us a visit " + ", ".join(f"{t[0][0]} x {REQUEST_TOKENS} {t[0][1]}: {t[1]} / {t[2]}" for t in cases if t[0][1] != "quantize") + "; quantize us a page " + ", ".join(str(t[2]) for t in cases if t[0][1] == "quantize")
    good = bool(full) and all(t[3] for t in full)
    return good, why if good else f"not faster than G1 at full coverage: {why}", cases


def _times(dev):
    from bv_core import gattn_kernels as gk
    from bv_core import nodes
    k5, v5 = _backend().get_paged_mha_kv_cache(_S.radix[FIRST_LAYER])
    n = next((r for r in TIME_REQUESTS if r * REQUEST_PAGES <= min(_S.pages, k5.shape[0] - 1)), 0)
    if not n:
        return []
    g, cases = torch.Generator(device="cpu").manual_seed(74), []
    pt = (torch.arange(n * REQUEST_PAGES, dtype=torch.int32, device=dev).view(n, -1) + 1).contiguous()
    spt = torch.arange(n * REQUEST_PAGES, dtype=torch.int32, device=dev).view(n, -1).contiguous()
    tokens = n * 8
    c = dict(q=(torch.randn(tokens, 12, 128, generator=g) * 0.5).to(torch.bfloat16).to(dev), rb=(torch.randn(tokens, 12, kv8a.EXTENT, generator=g) * 0.7).to(torch.bfloat16).to(dev), proj=torch.randn(tokens, 12 * 129 + 8, generator=g).to(torch.bfloat16).to(dev),
             kc=k5, vc=v5, pt=pt, seq=torch.full((n,), REQUEST_TOKENS, dtype=torch.int32, device=dev))
    gate, sinks = _gate(c)
    table = kv8a.make_table([k5] * CACHES, [v5] * CACHES, *_S.arena)
    prefix = (c["seq"] - 8).contiguous()
    full = (prefix // PAGE).to(torch.int32).contiguous()
    none = torch.zeros_like(full)
    g1 = gbench.graph_us(lambda: gk.balanced_rel_bias_attention(c["q"], k5, v5, pt, c["seq"], c["rb"], 128 ** -0.5, gate, sinks, sms=nodes._State.sms, cfg=nodes._cfg(n)), dev)
    for name, cov in (("full", full), ("none", none)):
        t = gbench.graph_us(lambda cov=cov: _run(c, table, 0, spt, prefix, cov), dev)
        cases.append([[n, name], round(g1, 1), round(t, 1), g1 >= MIN_GAIN * t])
        gbench._empty()
    work, shadow = torch.arange(1, MAX_WORK + 1, dtype=torch.int32, device=dev) % k5.shape[0], torch.arange(MAX_WORK, dtype=torch.int32, device=dev) % _S.pages
    count = torch.tensor([MAX_WORK], dtype=torch.int32, device=dev)
    fp = torch.zeros((_S.pages + 1, kv8m.fp_words()), dtype=torch.int32, device=dev)
    t = gbench.graph_us(lambda: kv8a.quantize_pages(table, k5, work, shadow, count, fp, max_work=MAX_WORK), dev)
    cases.append([[MAX_WORK, "quantize"], 0, round(t / MAX_WORK, 3), True])
    gbench._empty()
    return cases


def _decide():
    good, why, table, cache_of = False, "", None, None
    try:
        ids = sorted(_S.radix)
        _need(len(ids) == CACHES and ids[0] == FIRST_LAYER, f"global caches {ids}")
        pools = [_backend().get_paged_mha_kv_cache(_S.radix[c]) for c in ids]
        table = kv8a.make_table([k for k, _ in pools], [v for _, v in pools], *_S.arena)
        cache_of = {k.data_ptr(): c for c, (k, _) in enumerate(pools)}
        _need(len(cache_of) == CACHES and pools[0][0].data_ptr() == _S.k5.data_ptr(), "the 8 caches are not 8 pools, cache 5's first")
        st = _S.st
        kv8a.quantize_pages(table, _S.k5, st.work_pool, st.work_shadow, torch.zeros(1, dtype=torch.int32, device=_S.k5.device), st.fp, max_work=st.max_work)
        torch.cuda.synchronize(_S.k5.device)
        good = True
    except Exception as exc:
        why = f"{type(exc).__name__}: {str(exc)[:240]}"
    if not _agree_min(int(good)):
        _off(f"the cache table: {why}" if not good else "the cache table: the other rank's failed")
        return
    _S.table, _S.cache_of, _S.ok = table, cache_of, True
    levlog.line("KV8", "verdict", ok=True, why=_S.why, pages=_S.pages, requests=requests(_S.pages), caches=sorted(_S.radix))
    say(f"KV8 ON: {_S.pages} shadow pages of caches {sorted(_S.radix)}")


def begin_forward(module, fb, pass_idx):
    if getattr(module, "layer_id", None) != FIRST_LAYER or pass_idx != 0:
        return
    _S.active = False
    if _S.ok is False or _S.st is None:
        return
    try:
        _begin(fb)
    except Exception as exc:
        _fault("begin_forward", exc)


def _begin(fb):
    mode = getattr(fb, "forward_mode", None)
    if mode is None or mode.is_idle():
        return
    _S.fused.invalidate(fb.out_cache_loc)
    if not mode.is_target_verify() or _S.table is None:
        return
    page_table, seqlens = _metadata()
    bs, cols = page_table.shape
    qlen = fb.input_ids.shape[0] // bs
    _need(qlen * bs == fb.input_ids.shape[0], f"{fb.input_ids.shape[0]} verify tokens for {bs} requests")
    prefix, spt, cov_len = _S.prefix[:bs], _S.spt[:bs, :cols], _S.cov_len[:bs]
    _S.fused.plan(page_table, seqlens, fb.req_pool_indices, _S.k5, True, GROWTH_MARGIN, spt, sub=qlen, prefix_out=prefix, cap=VERIFY_WORK, cov_len=cov_len, desc=_S.table, budget=_S.budget if LEVEL_ON else None)
    _S.plans += 1
    _S.active, _S.view = True, (page_table.data_ptr(), bs, cols, spt, prefix, cov_len)


def active():
    return _S.active


def attention(q, k_cache, v_cache, page_table, seqused_k, rel_bias, softmax_scale, epilogue):
    if not _S.active:
        return None
    arm = levlog.arm("KV8")
    levlog.count("KV8", arm is not False)
    if arm is False:
        return None
    try:
        ptr, bs, cols, spt, prefix, cov_len = _S.view
        _need(page_table.data_ptr() == ptr and tuple(page_table.shape) == (bs, cols), "a verify call's page table is not the one this forward's SPT was planned on")
        cache = _S.cache_of.get(k_cache.data_ptr())
        _need(cache is not None, "a verify call on a KV cache outside the 8 global caches")
        fused = mgc.takes(q.shape[0], bs, epilogue)
        parts = kv8a.verify_partials(q, k_cache, v_cache, page_table, seqused_k, rel_bias, softmax_scale, spt, prefix, cov_len, table=_S.table, cache=cache, merge=not fused)
        out = mgc.combine(epilogue, parts) if fused else kv8a.combine(epilogue, parts)
        _S.served += 1
        return out
    except Exception as exc:
        _S.faults += 1
        say(f"KV8: a verify call raised {type(exc).__name__}: {str(exc)[:240]} - G1 serves it")
        return None


def end_forward(module, fb):
    if getattr(module, "layer_id", None) != LAST_LAYER:
        return
    planned, _S.active = _S.active, False
    if _S.ok is False or _S.st is None:
        return
    try:
        _end(fb, planned)
    except Exception as exc:
        _fault("end_forward", exc)


def _end(fb, planned):
    mode = getattr(fb, "forward_mode", None)
    if mode is None or mode.is_idle():
        return
    if _S.table is None:
        if torch.cuda.is_current_stream_capturing():
            _off("the first layer-23 exit is inside a graph capture")
            return
        _decide()
        if _S.ok is not True:
            return
    st = _S.st
    if mode.is_target_verify():
        if not planned:
            return
    elif mode.is_extend():
        page_table, seqlens = _metadata()
        bs, cols = page_table.shape
        _S.fused.plan(page_table, seqlens, fb.req_pool_indices, _S.k5, False, GROWTH_MARGIN, _S.spt[:bs, :cols], cap=EXTEND_WORK, desc=_S.table)
        _S.plans += 1
    else:
        return
    kv8a.quantize_pages(_S.table, _S.k5, st.work_pool, st.work_shadow, st.work_count, st.fp, max_work=st.max_work)
    _S.quants += 1


def note():
    if not _S.reading:
        return
    dev = torch.cuda.current_device()
    gib, free, reserved, peak = 2 ** 30, torch.cuda.mem_get_info(dev)[0], torch.cuda.memory_reserved(dev), torch.cuda.max_memory_reserved(dev)
    lowest = min(free, free + reserved - peak) if peak != _S.peak0 else free
    growth = (_S.reading - (_S.boot_bytes if _S.arena is not None else 0) - lowest) / gib
    if growth < _S.noted + 0.1 and _S.noted:
        return
    _S.noted = growth
    levlog.line("KV8", "memory", reading_gib=round(_S.reading / gib, 2), arena_gib=round(_S.arena_bytes / gib, 2) if _S.arena is not None else 0, free_gib=round(free / gib, 2), reserved_gib=round(reserved / gib, 2), reserved_peak_gib=round(peak / gib, 2),
                lowest_free_gib=round(lowest / gib, 2), growth_gib=round(growth, 2), reserve_gib=round(RESERVE_BYTES / gib, 2))


def status():
    s = _S
    if not s.ok:
        return f"on {s.ok} ({s.why})"
    return f"on {s.ok}: {s.pages} pages ({s.arena_bytes / 2 ** 30:.2f} GiB, {requests(s.pages)} requests of {REQUEST_TOKENS} tokens); recorded / served verify calls {s.served}, plans {s.plans}, quantizes {s.quants}, faults {s.faults}; {s.why}"
