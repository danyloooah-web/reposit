import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

LOG2E = 1.4426950408889634


@triton.jit
def _plan_kernel(SeqLens, NSplit, Prefix, batch, HEADS_K: tl.constexpr, BLOCK_N: tl.constexpr,
                 TARGET: tl.constexpr, MIN_CHUNK: tl.constexpr, MAX_SPLITS: tl.constexpr,
                 BLOCK_B: tl.constexpr, USE_PDL: tl.constexpr = False):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    offs = tl.arange(0, BLOCK_B)
    live = offs < batch
    seqlen = tl.load(SeqLens + offs, live, other=0)
    seqlen = tl.maximum(seqlen, 0)
    tiles = (seqlen + BLOCK_N - 1) // BLOCK_N
    total = tl.sum(tiles, 0) * HEADS_K
    chunk = tl.maximum((total + TARGET - 1) // TARGET, MIN_CHUNK)
    n = (tiles + chunk - 1) // chunk
    n = tl.minimum(tl.maximum(n, 1), MAX_SPLITS)
    n = tl.where(live, n, 0)
    items = n * HEADS_K
    incl = tl.cumsum(items, 0)
    tl.store(NSplit + offs, n, live)
    tl.store(Prefix + offs, incl - items, live)
    tl.store(Prefix + batch, tl.sum(items, 0))


@triton.jit
def _tile_scores(q, k, s_extra, scale, DOT_F32: tl.constexpr):
    if DOT_F32:
        return tl.dot(q.to(tl.float32), tl.trans(k.to(tl.float32))) * scale + s_extra
    return tl.dot(q, tl.trans(k)) * scale + s_extra


@triton.jit
def _tile_update(q, k, v, s_extra, m, l, acc, scale, DOT_F32: tl.constexpr):
    s = _tile_scores(q, k, s_extra, scale, DOT_F32)
    return _tile_update_s(s, v, m, l, acc, DOT_F32)


@triton.jit
def _tile_update_s(s, v, m, l, acc, DOT_F32: tl.constexpr):
    m_new = tl.maximum(m, tl.max(s, 1))
    m_ref = tl.where(m_new == float("-inf"), 0.0, m_new)
    alpha = tl.exp2((m - m_ref) * 1.4426950408889634)
    p = tl.exp2((s - m_ref[:, None]) * 1.4426950408889634)
    l = l * alpha + tl.sum(p, 1)
    if DOT_F32:
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16).to(tl.float32), v.to(tl.float32))
    else:
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
    return m_new, l, acc


@triton.jit
def _bal_partials(Q, K, V, PageTable, SeqLens, Bias, NSplit, Prefix, OPart, MPart, LPart, scale, batch,
                  SQ0, SQ1, SK0, SK1, SK2, SV0, SV1, SV2, SP, SB0, SB1,
                  HEADS_K: tl.constexpr, QLEN: tl.constexpr, GROUP: tl.constexpr, ROWS: tl.constexpr,
                  D: tl.constexpr, PAGE: tl.constexpr, EXTENT: tl.constexpr, BLOCK_N: tl.constexpr,
                  BLOCK_B: tl.constexpr, DOT_F32: tl.constexpr = False, BF16P: tl.constexpr = False,
                  USE_PDL: tl.constexpr = False, G8_T: tl.constexpr = 0.0):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    pid = tl.program_id(0)
    total = tl.load(Prefix + batch)
    if pid < total:
        offs = tl.arange(0, BLOCK_B)
        nxt = tl.load(Prefix + 1 + offs, offs < batch, other=2147483647)
        b = tl.sum(tl.where((offs < batch) & (nxt <= pid), 1, 0), 0)
        base = tl.load(Prefix + b)
        n = tl.load(NSplit + b)
        local = pid - base
        hk = local // n
        split = local % n
        seqlen = tl.maximum(tl.load(SeqLens + b), 0)
        tiles = (seqlen + BLOCK_N - 1) // BLOCK_N
        per = (tiles + n - 1) // n
        tile_lo = split * per
        tile_hi = tl.minimum(tile_lo + per, tiles)
        bulk_end = (seqlen - QLEN - EXTENT + 1) // BLOCK_N
        bulk_hi = tl.minimum(tl.maximum(bulk_end, tile_lo), tile_hi)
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
        zero = tl.zeros((ROWS, BLOCK_N), tl.float32)
        if G8_T > 0:
            ptile = (seqlen - 1) // BLOCK_N
            ppos = ptile * BLOCK_N + cols
            pvalid = ppos < seqlen
            ppage = tl.load(PageTable + b * SP + (ptile * BLOCK_N) // PAGE).to(tl.int64)
            pslot = (ptile * BLOCK_N) % PAGE + cols
            pk = tl.load(K + ppage * SK0 + pslot[:, None] * SK1 + hk * SK2 + d[None, :], pvalid[:, None], other=0)
            pdist = q_pos[:, None] - ppos[None, :]
            pkeep = pvalid[None, :] & (pdist >= 0)
            pbias = tl.load(Bias + token[:, None] * SB0 + qh[:, None] * SB1 + pdist,
                            head_mask[:, None] & pkeep & (pdist < EXTENT), other=0).to(tl.float32)
            ps = _tile_scores(q, pk, tl.where(pkeep, pbias, float("-inf")), scale, DOT_F32)
            m = tl.max(ps, 1)
        for tile in range(tile_lo, bulk_hi):
            page = tl.load(PageTable + b * SP + (tile * BLOCK_N) // PAGE).to(tl.int64)
            slot = (tile * BLOCK_N) % PAGE + cols
            k = tl.load(K + page * SK0 + slot[:, None] * SK1 + hk * SK2 + d[None, :])
            if G8_T > 0:
                s = _tile_scores(q, k, zero, scale, DOT_F32)
                gap = tl.max(tl.where(head_mask, tl.max(s, 1) - m, float("-inf")), 0)
                if gap >= -G8_T:
                    v = tl.load(V + page * SV0 + slot[:, None] * SV1 + hk * SV2 + d[None, :])
                    m, l, acc = _tile_update_s(s, v, m, l, acc, DOT_F32)
            else:
                v = tl.load(V + page * SV0 + slot[:, None] * SV1 + hk * SV2 + d[None, :])
                m, l, acc = _tile_update(q, k, v, zero, m, l, acc, scale, DOT_F32)
        for tile in range(bulk_hi, tile_hi):
            pos = tile * BLOCK_N + cols
            valid = pos < seqlen
            page = tl.load(PageTable + b * SP + (tile * BLOCK_N) // PAGE).to(tl.int64)
            slot = (tile * BLOCK_N) % PAGE + cols
            k = tl.load(K + page * SK0 + slot[:, None] * SK1 + hk * SK2 + d[None, :], valid[:, None], other=0)
            v = tl.load(V + page * SV0 + slot[:, None] * SV1 + hk * SV2 + d[None, :], valid[:, None], other=0)
            dist = q_pos[:, None] - pos[None, :]
            keep = valid[None, :] & (dist >= 0)
            bias = tl.load(Bias + token[:, None] * SB0 + qh[:, None] * SB1 + dist,
                           head_mask[:, None] & keep & (dist < EXTENT), other=0).to(tl.float32)
            extra = tl.where(keep, bias, float("-inf"))
            if G8_T > 0:
                s = _tile_scores(q, k, extra, scale, DOT_F32)
                gap = tl.max(tl.where(head_mask, tl.max(s, 1) - m, float("-inf")), 0)
                if gap >= -G8_T:
                    m, l, acc = _tile_update_s(s, v, m, l, acc, DOT_F32)
            else:
                m, l, acc = _tile_update(q, k, v, extra, m, l, acc, scale, DOT_F32)
        stat = pid * ROWS + rows
        if BF16P:
            live = l > 0
            tl.store(MPart + stat, tl.where(live, m + tl.log(tl.where(live, l, 1.0)), float("-inf")), head_mask)
            o = acc / tl.where(live, l, 1.0)[:, None]
            tl.store(OPart + stat[:, None] * D + d[None, :], o.to(tl.bfloat16), head_mask[:, None])
        else:
            tl.store(MPart + stat, m, head_mask)
            tl.store(LPart + stat, l, head_mask)
            tl.store(OPart + stat[:, None] * D + d[None, :], acc, head_mask[:, None])


@triton.jit
def _ex2(x, APPROX: tl.constexpr):
    if APPROX:
        return tl.inline_asm_elementwise("ex2.approx.ftz.f32 $0, $1;", constraints="=f,f", args=[x],
                                         dtype=tl.float32, is_pure=True, pack=1)
    else:
        return tl.exp2(x)


@triton.jit
def _rcp(x, APPROX: tl.constexpr):
    if APPROX:
        return tl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;", constraints="=f,f", args=[x],
                                         dtype=tl.float32, is_pure=True, pack=1)
    else:
        return 1.0 / x


@triton.jit
def _sigmoid(x, APPROX: tl.constexpr):
    exponent = -x * 1.4426950408889634
    if APPROX:
        e = tl.inline_asm_elementwise("ex2.approx.f32 $0, $1;", constraints="=f,f", args=[exponent],
                                      dtype=tl.float32, is_pure=True, pack=1)
        return tl.inline_asm_elementwise("rcp.approx.f32 $0, $1;", constraints="=f,f", args=[e + 1.0],
                                         dtype=tl.float32, is_pure=True, pack=1)
    else:
        return 1.0 / (tl.exp2(exponent) + 1.0)


@triton.jit
def _bal_combine(OPart, MPart, LPart, NSplit, Prefix, Gate, Sink, Y, SG, SS, SY,
                 QLEN: tl.constexpr, GROUP: tl.constexpr, ROWS: tl.constexpr, H: tl.constexpr,
                 D: tl.constexpr, APPROX: tl.constexpr, SB: tl.constexpr, BF16P: tl.constexpr = False,
                 USE_PDL: tl.constexpr = False):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    token = tl.program_id(0)
    head = tl.program_id(1)
    b = token // QLEN
    row = (token % QLEN) * GROUP + head % GROUP
    n = tl.load(NSplit + b)
    first = tl.load(Prefix + b) + (head // GROUP) * n
    cols = tl.arange(0, D)
    sb = tl.arange(0, SB)
    max_final = tl.full((), float("-inf"), tl.float32)
    for c0 in range(0, n, SB):
        live = c0 + sb < n
        mv = tl.load(MPart + (first + c0 + sb) * ROWS + row, live, other=float("-inf"))
        max_final = tl.maximum(max_final, tl.max(mv, 0))
    total = tl.zeros((), tl.float32)
    out = tl.zeros((D,), tl.float32)
    for c0 in range(0, n, SB):
        live = c0 + sb < n
        stat = (first + c0 + sb) * ROWS + row
        mv = tl.load(MPart + stat, live, other=float("-inf"))
        active = mv > float("-inf")
        correction = tl.where(active, _ex2((mv - max_final) * 1.4426950408889634, APPROX), 0.0)
        ov = tl.load(OPart + stat[:, None] * D + cols[None, :], active[:, None], other=0.0).to(tl.float32)
        if BF16P:
            total += tl.sum(correction, 0)
        else:
            lv = tl.load(LPart + stat, active, other=0.0)
            total += tl.sum(correction * lv, 0)
        out += tl.sum(correction[:, None] * ov, 0)
    out = tl.where(max_final > float("-inf"), out * _rcp(total, APPROX), out)
    if APPROX:
        lse = max_final + libdevice.log(total)
    else:
        lse = max_final + tl.log(total)
    gate = tl.load(Gate + token * SG + head * D + cols).to(tl.float32)
    sink = tl.load(Sink + token * SS + head).to(tl.float32)
    result = out * _sigmoid(gate, APPROX)
    result = result * _sigmoid(lse - sink, APPROX)
    tl.store(Y + token * SY + head * D + cols, result)


DEFAULT_CFG = dict(block_n=64, num_warps=4, num_stages=3, ctas_per_sm=8, min_chunk=8, max_splits=256,
                   combine_warps=4, combine_sb=16, bf16_partials=False, pdl=False, g8_t=0.0)


def _block_b(batch):
    return max(16, triton.next_power_of_2(max(batch, 1)))


def balanced_rel_bias_attention(q, k_cache, v_cache, page_table, seqused_k, rel_bias, softmax_scale, gate,
                                sinks, *, sms, cfg=None, approx=True, workspace=None):
    c = dict(DEFAULT_CFG)
    if cfg:
        c.update(cfg)
    tokens, heads_q, head_dim = q.shape
    batch = seqused_k.shape[0]
    qlen = tokens // max(batch, 1)
    assert qlen * batch == tokens and qlen >= 1
    _, page_size, heads_k, _ = k_cache.shape
    group = heads_q // heads_k
    assert group * heads_k == heads_q
    rows = max(16, triton.next_power_of_2(qlen * group))
    block_n = c["block_n"]
    assert page_size % block_n == 0, "a tile must stay inside one page"
    target = max(1, int(c["ctas_per_sm"] * sms))
    grid_max = target + batch * heads_k
    block_b = _block_b(batch)
    dev = q.device
    nsplit = torch.empty((block_b,), dtype=torch.int32, device=dev)
    prefix = torch.empty((block_b + 1,), dtype=torch.int32, device=dev)
    bf16p = bool(c["bf16_partials"])
    o_part = torch.empty((grid_max * rows, head_dim), dtype=torch.bfloat16 if bf16p else torch.float32, device=dev)
    m_part = torch.empty((grid_max * rows,), dtype=torch.float32, device=dev)
    l_part = torch.empty_like(m_part)
    out = torch.empty((tokens, heads_q * head_dim), dtype=gate.dtype, device=dev)
    if tokens == 0:
        return out
    pdl = bool(c["pdl"])
    launch = {"launch_pdl": True} if pdl else {}
    _plan_kernel[(1,)](seqused_k, nsplit, prefix, batch, heads_k, block_n, target, c["min_chunk"],
                       c["max_splits"], block_b, pdl, **launch)
    _bal_partials[(grid_max,)](
        q, k_cache, v_cache, page_table, seqused_k, rel_bias, nsplit, prefix, o_part, m_part, l_part,
        softmax_scale, batch,
        q.stride(0), q.stride(1), k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2), page_table.stride(0),
        rel_bias.stride(0), rel_bias.stride(1),
        heads_k, qlen, group, rows, head_dim, page_size, rel_bias.shape[-1], block_n, block_b, not approx, bf16p, pdl,
        G8_T=float(c.get("g8_t", 0.0)), num_warps=c["num_warps"], num_stages=c["num_stages"], **launch)
    _bal_combine[(tokens, heads_q)](
        o_part, m_part, l_part, nsplit, prefix, gate, sinks, out, gate.stride(0), sinks.stride(0), out.stride(0),
        qlen, group, rows, heads_q, head_dim, approx, c["combine_sb"], bf16p, pdl, num_warps=c["combine_warps"],
        **({"enable_fp_fusion": False} if approx else {}), **launch)
    return out
