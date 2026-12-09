import functools
import torch
import triton
import triton.language as tl

INTERPRET = False
L1_LOCAL = True
L1_MAX_SPLITS = 64
L1_CFG = dict(prefetch=3, num_stages=3)
L1_EAGER_CHECKS = 4
L2_WAVE_SPLITS = True
L2_CTAS_PER_SM = 2
L2_CTA_OVERHEAD = 1.2
L2_MAX_SPLITS = 8
L2_MIN_GAIN = 0.10
L2_TOL = 1e-2
L1_MIN_REQUESTS = 8
L1_FALLBACK_PREFETCH = (3, 4)


class _State:
    ok = None
    reason = ""
    sms = None
    pdl = False
    cfg = None
    served = 0
    declined = 0
    checks_left = L1_EAGER_CHECKS
    l2 = False
    l2_served = 0


@triton.jit
def _kvb(K, V, Bias, pages, pj, pg0, hk, tile, tile_hi, seqlen, first, token, qh, q_pos, head_mask, cols, d,
         SK0: tl.constexpr, SK1: tl.constexpr, SK2: tl.constexpr, SB0: tl.constexpr, SB1: tl.constexpr,
         PAGE: tl.constexpr, EXTENT: tl.constexpr, WINDOW: tl.constexpr, BLOCK_N: tl.constexpr):
    TPP: tl.constexpr = PAGE // BLOCK_N
    pos = tile * BLOCK_N + cols
    valid = (pos < seqlen) & (pos >= first) & (pos < tile_hi * BLOCK_N)
    page = tl.sum(tl.where(pj == tile // TPP - pg0, pages, 0), 0)
    slot = (tile * BLOCK_N) % PAGE + cols
    kv_offset = page * SK0 + slot[:, None] * SK1 + hk * SK2 + d[None, :]
    k = tl.load(K + kv_offset, valid[:, None], other=0)
    v = tl.load(V + kv_offset, valid[:, None], other=0)
    dist = q_pos[:, None] - pos[None, :]
    keep = valid[None, :] & (dist >= 0)
    if WINDOW >= 0:
        keep &= dist <= WINDOW
    bias = tl.load(Bias + token[:, None] * SB0 + qh[:, None] * SB1 + dist,
                   head_mask[:, None] & keep & (dist < EXTENT), other=0).to(tl.float32)
    return k, v, bias


@triton.jit
def _step(q, k, v, bias, m, l, acc, tile, seqlen, first, q_pos, cols, scale, WINDOW: tl.constexpr,
          BLOCK_N: tl.constexpr):
    pos = tile * BLOCK_N + cols
    valid = (pos < seqlen) & (pos >= first)
    s = tl.dot(q, tl.trans(k)) * scale
    dist = q_pos[:, None] - pos[None, :]
    keep = valid[None, :] & (dist >= 0)
    if WINDOW >= 0:
        keep &= dist <= WINDOW
    s = tl.where(keep, s + bias, float("-inf"))
    m_new = tl.maximum(m, tl.max(s, 1))
    m_ref = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = tl.exp2((m - m_ref) * 1.4426950408889634)
    p = tl.exp2((s - m_ref[:, None]) * 1.4426950408889634)
    l = l * alpha + tl.sum(p, 1)
    acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
    return m_new, l, acc


@triton.jit
def _step3(q, k, v, Bias, m, l, acc, tile, seqlen, first, q_pos, cols, scale, token, qh, head_mask,
           SB0: tl.constexpr, SB1: tl.constexpr, EXTENT: tl.constexpr, WINDOW: tl.constexpr, BLOCK_N: tl.constexpr):
    pos = tile * BLOCK_N + cols
    valid = (pos < seqlen) & (pos >= first)
    s = tl.dot(q, tl.trans(k)) * scale
    dist = q_pos[:, None] - pos[None, :]
    keep = valid[None, :] & (dist >= 0)
    if WINDOW >= 0:
        keep &= dist <= WINDOW
    bias = tl.load(Bias + token[:, None] * SB0 + qh[:, None] * SB1 + dist,
                   head_mask[:, None] & keep & (dist < EXTENT), other=0).to(tl.float32)
    s = tl.where(keep, s + bias, float("-inf"))
    m_new = tl.maximum(m, tl.max(s, 1))
    m_ref = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = tl.exp2((m - m_ref) * 1.4426950408889634)
    p = tl.exp2((s - m_ref[:, None]) * 1.4426950408889634)
    l = l * alpha + tl.sum(p, 1)
    acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
    return m_new, l, acc


@triton.jit
def _l1_partials(Q, K, V, PageTable, SeqLens, Bias, OPartial, MPartial, LPartial, scale, batch,
                 SQ0: tl.constexpr, SQ1: tl.constexpr, SK0: tl.constexpr, SK1: tl.constexpr, SK2: tl.constexpr,
                 SP: tl.constexpr, SB0: tl.constexpr, SB1: tl.constexpr, HEADS_K: tl.constexpr, QLEN: tl.constexpr,
                 GROUP: tl.constexpr, ROWS: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr,
                 EXTENT: tl.constexpr, WINDOW: tl.constexpr, BLOCK_N: tl.constexpr, NPG: tl.constexpr,
                 PREFETCH: tl.constexpr, USE_PDL: tl.constexpr):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    b = tl.program_id(0) // HEADS_K
    hk = tl.program_id(0) % HEADS_K
    split = tl.program_id(1)
    splits = tl.num_programs(1)
    seqlen = tl.load(SeqLens + b)
    first = 0
    if WINDOW >= 0:
        first = tl.maximum(seqlen - QLEN - WINDOW, 0)
    tiles = tl.cdiv(seqlen - first // BLOCK_N * BLOCK_N, BLOCK_N)
    per_split = tl.cdiv(tiles, splits)
    tile_lo = first // BLOCK_N + split * per_split
    tile_hi = tl.minimum(tile_lo + per_split, first // BLOCK_N + tiles)
    rows = tl.arange(0, ROWS)
    head_mask = rows < QLEN * GROUP
    token = b * QLEN + rows // GROUP
    qh = hk * GROUP + rows % GROUP
    q_pos = seqlen - QLEN + rows // GROUP
    d = tl.arange(0, D)
    q = tl.load(Q + token[:, None] * SQ0 + qh[:, None] * SQ1 + d[None, :], head_mask[:, None], other=0)
    m = tl.full((ROWS,), float("-inf"), tl.float32)
    l = tl.zeros((ROWS,), tl.float32)
    acc = tl.zeros((ROWS, D), tl.float32)
    cols = tl.arange(0, BLOCK_N)
    TPP: tl.constexpr = PAGE // BLOCK_N
    pg0 = tile_lo // TPP
    pj = tl.arange(0, NPG)
    pages = tl.load(PageTable + b * SP + pg0 + pj, (pg0 + pj) * TPP < tile_hi, other=0).to(tl.int64)
    if PREFETCH == 1:
        k, v, bias = _kvb(K, V, Bias, pages, pj, pg0, hk, tile_lo, tile_hi, seqlen, first, token, qh,
                          q_pos, head_mask, cols, d, SK0, SK1, SK2, SB0, SB1, PAGE, EXTENT, WINDOW, BLOCK_N)
        for tile in range(tile_lo, tile_hi):
            k_nx, v_nx, b_nx = _kvb(K, V, Bias, pages, pj, pg0, hk, tile + 1, tile_hi, seqlen, first,
                                    token, qh, q_pos, head_mask, cols, d, SK0, SK1, SK2, SB0, SB1, PAGE, EXTENT,
                                    WINDOW, BLOCK_N)
            m, l, acc = _step(q, k, v, bias, m, l, acc, tile, seqlen, first, q_pos, cols, scale, WINDOW, BLOCK_N)
            k = k_nx
            v = v_nx
            bias = b_nx
    elif PREFETCH == 2:
        k, v, bias = _kvb(K, V, Bias, pages, pj, pg0, hk, tile_lo, tile_hi, seqlen, first, token, qh,
                          q_pos, head_mask, cols, d, SK0, SK1, SK2, SB0, SB1, PAGE, EXTENT, WINDOW, BLOCK_N)
        for tile in range(tile_lo, tile_hi):
            k_now, v, b_now = _kvb(K, V, Bias, pages, pj, pg0, hk, tile, tile_hi, seqlen, first, token, qh,
                                   q_pos, head_mask, cols, d, SK0, SK1, SK2, SB0, SB1, PAGE, EXTENT, WINDOW, BLOCK_N)
            k_nx, v_nx, b_nx = _kvb(K, V, Bias, pages, pj, pg0, hk, tile + 1, tile_hi, seqlen, first,
                                    token, qh, q_pos, head_mask, cols, d, SK0, SK1, SK2, SB0, SB1, PAGE, EXTENT,
                                    WINDOW, BLOCK_N)
            m, l, acc = _step(q, k, v, bias, m, l, acc, tile, seqlen, first, q_pos, cols, scale, WINDOW, BLOCK_N)
            k = k_nx
            bias = b_nx
    elif PREFETCH == 3:
        k, v, bias = _kvb(K, V, Bias, pages, pj, pg0, hk, tile_lo, tile_hi, seqlen, first, token, qh,
                          q_pos, head_mask, cols, d, SK0, SK1, SK2, SB0, SB1, PAGE, EXTENT, WINDOW, BLOCK_N)
        for tile in range(tile_lo, tile_hi):
            k_nx, v_nx, b_nx = _kvb(K, V, Bias, pages, pj, pg0, hk, tile + 1, tile_hi, seqlen, first,
                                    token, qh, q_pos, head_mask, cols, d, SK0, SK1, SK2, SB0, SB1, PAGE, EXTENT,
                                    WINDOW, BLOCK_N)
            m, l, acc = _step3(q, k, v, Bias, m, l, acc, tile, seqlen, first, q_pos, cols, scale, token, qh,
                               head_mask, SB0, SB1, EXTENT, WINDOW, BLOCK_N)
            k = k_nx
            v = v_nx
    elif PREFETCH == 4:
        k, v, bias = _kvb(K, V, Bias, pages, pj, pg0, hk, tile_lo, tile_hi, seqlen, first, token, qh,
                          q_pos, head_mask, cols, d, SK0, SK1, SK2, SB0, SB1, PAGE, EXTENT, WINDOW, BLOCK_N)
        for tile in range(tile_lo, tile_hi):
            k_nx, v_nx, b_nx = _kvb(K, V, Bias, pages, pj, pg0, hk, tile + 1, tile_hi, seqlen, first,
                                    token, qh, q_pos, head_mask, cols, d, SK0, SK1, SK2, SB0, SB1, PAGE, EXTENT,
                                    WINDOW, BLOCK_N)
            k_c, v_c, b_c = _kvb(K, V, Bias, pages, pj, pg0, hk, tile, tile_hi, seqlen, first, token, qh,
                                 q_pos, head_mask, cols, d, SK0, SK1, SK2, SB0, SB1, PAGE, EXTENT, WINDOW, BLOCK_N)
            m, l, acc = _step3(q, k, v_c, Bias, m, l, acc, tile, seqlen, first, q_pos, cols, scale, token, qh,
                               head_mask, SB0, SB1, EXTENT, WINDOW, BLOCK_N)
            k = k_nx
    else:
        for tile in range(tile_lo, tile_hi):
            k, v, bias = _kvb(K, V, Bias, pages, pj, pg0, hk, tile, tile_hi, seqlen, first, token, qh,
                              q_pos, head_mask, cols, d, SK0, SK1, SK2, SB0, SB1, PAGE, EXTENT, WINDOW, BLOCK_N)
            m, l, acc = _step(q, k, v, bias, m, l, acc, tile, seqlen, first, q_pos, cols, scale, WINDOW, BLOCK_N)
    stat = (split * batch * QLEN + token) * (HEADS_K * GROUP) + qh
    tl.store(MPartial + stat, m, head_mask)
    tl.store(LPartial + stat, l, head_mask)
    tl.store(OPartial + stat[:, None] * D + d[None, :], acc, head_mask[:, None])


def l2_splits(batch, heads_k, max_tiles, stock_splits, sms):
    slots = max(1, L2_CTAS_PER_SM * sms)
    def cost(s):
        return triton.cdiv(batch * heads_k * s, slots) * (triton.cdiv(max_tiles, s) + L2_CTA_OVERHEAD)
    best = min(range(1, max(1, min(L2_MAX_SPLITS, max_tiles)) + 1), key=lambda s: (cost(s), s))
    return best if cost(best) <= (1.0 - L2_MIN_GAIN) * cost(stock_splits) else stock_splits


def plan(tokens, batch, heads_k, page_size, window_size_left, sms, l2=None):
    qlen = tokens // max(batch, 1)
    span = window_size_left + qlen
    max_splits = max(1, min(2 * sms // max(1, batch * heads_k), L1_MAX_SPLITS))
    block_n = 128 if qlen == 1 and span >= 128 * max_splits else 32
    splits = min(triton.cdiv(span, block_n), max_splits)
    max_tiles = triton.cdiv(span + block_n - 1, block_n)
    use_l2 = (L2_WAVE_SPLITS and _State.l2) if l2 is None else bool(l2)
    if use_l2 and qlen > 1 and block_n == 32:
        splits = min(l2_splits(batch, heads_k, max_tiles, splits, sms), triton.cdiv(span, block_n))
    per_split = triton.cdiv(max_tiles, splits)
    npg = triton.next_power_of_2(triton.cdiv(per_split, max(1, page_size // block_n)) + 2)
    return qlen, block_n, splits, npg


def local_partials(q, k_cache, v_cache, page_table, seqused_k, rel_bias, softmax_scale, *, window_size_left, sms,
                   cfg=None, pdl=False, l2=None):
    c = dict(L1_CFG)
    c.update(cfg or {})
    tokens, heads_q, head_dim = q.shape
    batch = seqused_k.shape[0]
    _, page_size, heads_k, _ = k_cache.shape
    if window_size_left is None or window_size_left < 0:
        raise ValueError("L1 serves windowed (local) layers only")
    qlen, block_n, splits, npg = plan(tokens, batch, heads_k, page_size, window_size_left, sms, l2=l2)
    if qlen * batch != tokens or page_size % block_n:
        raise ValueError(f"L1 shape: tokens {tokens}, batch {batch}, page {page_size}, block_n {block_n}")
    if q.stride(2) != 1 or k_cache.stride(3) != 1 or v_cache.stride(3) != 1 or rel_bias.stride(2) != 1:
        raise ValueError("L1 needs unit-stride head dims")
    if k_cache.stride() != v_cache.stride():
        raise ValueError("L1 reads K and V at one offset")
    group = heads_q // heads_k
    o = torch.empty((splits, tokens, 1, heads_q, head_dim), dtype=torch.float32, device=q.device)
    m = torch.empty((splits, tokens, 1, heads_q), dtype=torch.float32, device=q.device)
    l = torch.empty_like(m)
    opts = {} if INTERPRET else dict(num_warps=4, num_stages=int(c["num_stages"]))
    if pdl:
        opts["launch_pdl"] = True
    _l1_partials[(batch * heads_k, splits)](
        q, k_cache, v_cache, page_table, seqused_k, rel_bias, o, m, l, softmax_scale, batch,
        q.stride(0), q.stride(1), k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), page_table.stride(0),
        rel_bias.stride(0), rel_bias.stride(1), heads_k, qlen, group, max(16, triton.next_power_of_2(qlen * group)),
        head_dim, page_size, rel_bias.shape[-1], window_size_left, block_n, npg, int(c["prefetch"]), bool(pdl),
        **opts)
    return o, m, l


def _say(msg):
    print(f"[bv_lattn] {msg}", flush=True)


def _capturing():
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _self_test(device):
    from sglang.kernels.ops.attention.inkling2_decode_attention_sm90 import decode_partials
    g = torch.Generator(device="cpu").manual_seed(4321)
    qlen, heads_k, group, d, page, extent, window = 8, 4, 3, 128, 128, 1024, 1023
    heads_q = heads_k * group
    num_pages = 96
    for batch in (1, 2, 8, 16, 32, 40, 66):
        seqlens = [int(x) for x in torch.randint(9, 40000, (batch,), generator=g)]
        seqlens[0] = 9 + int(torch.randint(0, 1100, (1,), generator=g))
        if batch > 1:
            seqlens[1] = 1031 + 128 * int(torch.randint(0, 4, (1,), generator=g))
        tokens = batch * qlen
        max_pages = max(-(-s // page) for s in seqlens)
        page_table = torch.randint(0, num_pages, (batch, max_pages), generator=g, dtype=torch.int32).to(device)
        kc = (torch.randn(num_pages, page, heads_k, d, generator=g) * 0.5).to(torch.bfloat16).to(device)
        vc = torch.randn(num_pages, page, heads_k, d, generator=g).to(torch.bfloat16).to(device)
        q = (torch.randn(tokens, heads_q, d, generator=g) * 0.5).to(torch.bfloat16).to(device)
        rb = (torch.randn(tokens, heads_q, extent, generator=g) * 0.7).to(torch.bfloat16).to(device)
        seq = torch.tensor(seqlens, dtype=torch.int32, device=device)
        scale = d ** -0.5
        want = decode_partials(q, kc, vc, page_table, seq, rb, scale, window_size_left=window)
        got = local_partials(q, kc, vc, page_table, seq, rb, scale, window_size_left=window, sms=_State.sms,
                             cfg=_State.cfg, pdl=_State.pdl, l2=False)
        torch.cuda.synchronize(device)
        for name, a, b in zip("oml", got, want):
            if a.shape != b.shape:
                return False, f"batch {batch}: {name} shape {tuple(a.shape)} vs stock {tuple(b.shape)}"
            if not torch.equal(a, b):
                diff = (a - b).abs().nan_to_num(0.0).max().item()
                return False, f"batch {batch}: {name} differs from stock (max {diff:.3e})"
    return True, "bitwise equal to stock decode_partials (o, m, l) at 7 batch sizes"


def _row_rel_err(a, b, d):
    a = a.float().view(a.shape[0], -1, d)
    b = b.float().view(b.shape[0], -1, d)
    return ((a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-6)).max().item()


def _l2_self_test(device):
    from sglang.kernels.ops.attention.inkling2_attn import combine_gate_sink
    from sglang.kernels.ops.attention.inkling2_decode_attention_sm90 import decode_partials
    g = torch.Generator(device="cpu").manual_seed(8765)
    qlen, heads_k, group, d, page, extent, window = 8, 4, 3, 128, 128, 1024, 1023
    heads_q = heads_k * group
    num_pages, worst, moved = 160, 0.0, 0
    for batch in (30, 34, 40, 48, 56):
        seqlens = [int(x) for x in torch.randint(9, 40000, (batch,), generator=g)]
        seqlens[0] = 9 + int(torch.randint(0, 1100, (1,), generator=g))
        seqlens[1] = 1031 + 128 * int(torch.randint(0, 4, (1,), generator=g))
        tokens = batch * qlen
        max_pages = max(-(-s // page) for s in seqlens)
        page_table = torch.randint(0, num_pages, (batch, max_pages), generator=g, dtype=torch.int32).to(device)
        kc = (torch.randn(num_pages, page, heads_k, d, generator=g) * 0.5).to(torch.bfloat16).to(device)
        vc = torch.randn(num_pages, page, heads_k, d, generator=g).to(torch.bfloat16).to(device)
        q = (torch.randn(tokens, heads_q, d, generator=g) * 0.5).to(torch.bfloat16).to(device)
        rb = (torch.randn(tokens, heads_q, extent, generator=g) * 0.7).to(torch.bfloat16).to(device)
        proj = torch.randn(tokens, heads_q * d + heads_q, generator=g).to(torch.bfloat16).to(device)
        gate, sinks = proj[:, : heads_q * d], proj[:, heads_q * d:]
        seq = torch.tensor(seqlens, dtype=torch.int32, device=device)
        scale = d ** -0.5
        want = combine_gate_sink(*decode_partials(q, kc, vc, page_table, seq, rb, scale, window_size_left=window),
                                 gate=gate, sinks=sinks)
        parts = local_partials(q, kc, vc, page_table, seq, rb, scale, window_size_left=window, sms=_State.sms,
                               cfg=_State.cfg, pdl=_State.pdl, l2=True)
        moved += parts[0].shape[0] != plan(tokens, batch, heads_k, page, window, _State.sms, l2=False)[2]
        got = combine_gate_sink(*parts, gate=gate, sinks=sinks)
        torch.cuda.synchronize(device)
        if not torch.isfinite(got.float()).all():
            return False, f"batch {batch}: non-finite output"
        worst = max(worst, _row_rel_err(got, want, d))
    return worst <= L2_TOL, f"row rel err {worst:.2e} vs stock at 5 batches ({moved} with a moved split count)"


def ensure(device, *, pdl=False):
    if _State.ok is None:
        _State.cfg = dict(L1_CFG)
        if not L1_LOCAL:
            _State.ok, _State.reason = False, "switch L1_LOCAL off"
        elif _capturing():
            _State.ok, _State.reason = False, "first call under CUDA-graph capture"
        else:
            try:
                if torch.cuda.get_device_capability(device) != (9, 0):
                    _State.ok, _State.reason = False, "not sm90"
                else:
                    _State.sms = torch.cuda.get_device_properties(device).multi_processor_count
                    _State.pdl = bool(pdl)
                    try:
                        _State.ok, _State.reason = _self_test(device)
                    except Exception as e:
                        if not _State.pdl:
                            raise
                        _State.ok, _State.reason = False, f"PDL self-test raised {type(e).__name__}"
                    if not _State.ok and _State.pdl:
                        _State.pdl = False
                        _State.ok, _State.reason = _self_test(device)
                        _State.reason += " (PDL off: the PDL self-test failed)"
                    first = _State.cfg["prefetch"]
                    for mode in L1_FALLBACK_PREFETCH:
                        if _State.ok or mode == first:
                            continue
                        _State.cfg = dict(_State.cfg, prefetch=mode)
                        miss = _State.reason
                        _State.ok, _State.reason = _self_test(device)
                        _State.reason += f" (prefetch {mode}; prefetch {first}: {miss})"
                    if _State.ok and L2_WAVE_SPLITS:
                        try:
                            _State.l2, msg = _l2_self_test(device)
                        except Exception as e:
                            _State.l2, msg = False, f"raised {type(e).__name__}: {str(e)[:120]}"
                        _State.reason += f"; L2 wave splits {'ON' if _State.l2 else 'OFF'}: {msg}"
            except Exception as e:
                _State.ok, _State.l2 = False, False
                _State.reason = f"self-test raised {type(e).__name__}: {str(e)[:160]}"
        _say(f"L1 local-window verify attention {'ON' if _State.ok else 'OFF'}: {_State.reason}; cfg {_State.cfg}, "
             f"PDL {'ON' if _State.ok and _State.pdl else 'OFF'}, eager dual-run checks {L1_EAGER_CHECKS}")
    return _State.ok


def _full_backend(backend):
    return getattr(backend, "full_attn_backend", backend)


def _tables(fa, layer, forward_batch):
    meta = getattr(fa, "forward_metadata", None)
    if meta is None or not hasattr(fa, "kv_layers") or not hasattr(fa, "get_paged_mha_kv_cache"):
        return None
    if getattr(fa, "use_mla", False) or getattr(fa, "fa_skip_kv_cache", False):
        return None
    if getattr(fa, "kv_cache_dtype_str", None) != "auto" or getattr(fa, "kv_cache_is_mxfp8", False):
        return None
    if getattr(fa, "topk", 1) > 1 or getattr(fa, "local_attn_builder", None) is not None:
        return None
    if getattr(meta, "image_token_ranges", None) is not None or getattr(meta, "swa_spec_metadata", None) is not None:
        return None
    if getattr(forward_batch, "dcp_kv_mask", None) is not None:
        return None
    window = getattr(layer, "sliding_window_size", -1)
    if window is None or window < 0:
        return None
    if getattr(layer, "window_anchor_at_start", False) or getattr(layer, "is_cross_attention", False):
        return None
    pool = getattr(fa, "use_sliding_window_kv_pool", None)
    if pool is True:
        page_table = getattr(meta, "swa_page_table", None)
    elif pool is False:
        page_table = getattr(meta, "page_table", None)
    else:
        return None
    seqlens = getattr(meta, "cache_seqlens_int32", None)
    if page_table is None or seqlens is None or page_table.dtype != torch.int32:
        return None
    return page_table, seqlens, int(window)


class LocalAttn:
    _COMPACT_KEYS = frozenset(("rel_bias", "rel_bias_compact_decode", "rel_bias_decode_epilogue"))

    def __init__(self, attn, stock=None):
        self.attn = attn
        self.stock = attn if stock is None else stock

    def __call__(self, q, k, v, forward_batch, **kwargs):
        layer = self.attn
        if not _State.ok:
            return self.stock(q, k, v, forward_batch, **kwargs)
        epilogue = kwargs.get("rel_bias_decode_epilogue")
        if not (kwargs.get("rel_bias_compact_decode") and set(kwargs) == self._COMPACT_KEYS
                and forward_batch.forward_mode.is_target_verify() and k is not None
                and isinstance(epilogue, functools.partial) and getattr(epilogue.func, "__name__", "") ==
                "combine_gate_sink" and set(epilogue.keywords) == {"gate", "sinks"} and not epilogue.args):
            _State.declined += 1
            return self.stock(q, k, v, forward_batch, **kwargs)
        try:
            from sglang.srt.mem_cache.memory_pool import KVWriteLoc, window_write_locs
            from sglang.srt.model_executor.forward_context import get_attn_backend
            fa = _full_backend(get_attn_backend())
            tables = _tables(fa, layer, forward_batch)
            if tables is not None:
                store = fa.kv_layers.layer(layer.layer_id).store
                loc = KVWriteLoc.for_layer(
                    forward_batch, layer,
                    window_locs=window_write_locs(fa.runner_ids, fa.forward_metadata.swa_out_cache_loc))
                key_cache, value_cache = fa.get_paged_mha_kv_cache(layer)
        except (ImportError, AttributeError, TypeError) as e:
            _State.ok, _State.reason = False, f"backend API: {type(e).__name__}: {e}"
            _say(f"L1 OFF: {_State.reason}")
            tables = None
        if tables is None:
            _State.declined += 1
            return self.stock(q, k, v, forward_batch, **kwargs)
        page_table, seqlens, window = tables
        if seqlens.shape[0] < L1_MIN_REQUESTS:
            _State.declined += 1
            return self.stock(q, k, v, forward_batch, **kwargs)
        want = None
        if _State.checks_left > 0 and not _capturing():
            want = self.stock(q, k, v, forward_batch, **kwargs)
        k = k.view(-1, layer.tp_k_head_num, layer.qk_head_dim)
        v = v.view(-1, layer.tp_v_head_num, layer.v_head_dim)
        store(layer, loc, k, v, layer.k_scale, layer.v_scale)
        qv = q.view(-1, layer.tp_q_head_num, layer.head_dim)
        parts = local_partials(qv, key_cache, value_cache, page_table, seqlens, kwargs["rel_bias"], layer.scaling,
                               window_size_left=window, sms=_State.sms, cfg=_State.cfg, pdl=_State.pdl)
        moved = _State.l2 and parts[0].shape[0] != plan(qv.shape[0], seqlens.shape[0], key_cache.shape[2],
                                                        key_cache.shape[1], window, _State.sms, l2=False)[2]
        _State.l2_served += bool(moved)
        got = epilogue(*parts)
        if want is not None:
            _State.checks_left -= 1
            if moved:
                err = _row_rel_err(got, want, layer.head_dim)
                if not (err <= L2_TOL and torch.isfinite(got.float()).all()):
                    _State.l2 = False
                    _say(f"L2 OFF: eager dual-run row rel err {err:.2e} vs stock (layer {layer.layer_id})")
                    return want
            elif not torch.equal(got, want):
                _State.ok, _State.reason = False, f"eager dual-run differs from stock (layer {layer.layer_id})"
                _say(f"L1 OFF: {_State.reason}")
                return want
            if _State.checks_left == 0:
                _say(f"L1 eager dual-run checks passed ({L1_EAGER_CHECKS} calls: bitwise to stock, or within L2_TOL "
                     f"where L2 moved the split count)")
        _State.served += 1
        return got


def attention_forward(attn_mod, hidden_states, positions, forward_batch, pass_idx):
    index = attn_mod.pass_attn_index[pass_idx]
    attn = attn_mod.attn[index] if isinstance(attn_mod.attn, torch.nn.ModuleList) else attn_mod.attn
    attn_padded = None if attn_mod.attn_padded is None else attn_mod.attn_padded[index]
    conv_layer_id = attn_mod.conv_layer_ids[pass_idx]
    with (
        attn_mod.k_sconv.state_layer_override(conv_layer_id),
        attn_mod.v_sconv.state_layer_override(conv_layer_id),
    ):
        return attn_mod._forward(hidden_states, positions, forward_batch, attn=LocalAttn(attn),
                                 attn_padded=attn_padded)
