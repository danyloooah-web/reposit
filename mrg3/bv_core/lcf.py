import contextlib
import time
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
from bv_core import ws1

LCF_ON = True
MIN_GAIN = 1.03
CNT_ROWS = 4096
LCF_MAX_SPLITS = 32
INTERPRET = False


class _S:
    ctx = None
    verdict = {}
    counters = {}
    said = []


def _say(msg):
    _S.said.append(msg)
    print(f"[bv_lcf] {msg}", flush=True)


@triton.jit
def _ex2(x, FTZ: tl.constexpr, INTERP: tl.constexpr):
    if INTERP:
        return tl.exp2(x)
    elif FTZ:
        return tl.inline_asm_elementwise("ex2.approx.ftz.f32 $0, $1;", constraints="=f,f", args=[x],
                                         dtype=tl.float32, is_pure=True, pack=1)
    else:
        return tl.inline_asm_elementwise("ex2.approx.f32 $0, $1;", constraints="=f,f", args=[x],
                                         dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _rcp(x, FTZ: tl.constexpr, INTERP: tl.constexpr):
    if INTERP:
        return 1.0 / x
    elif FTZ:
        return tl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;", constraints="=f,f", args=[x],
                                         dtype=tl.float32, is_pure=True, pack=1)
    else:
        return tl.inline_asm_elementwise("rcp.approx.f32 $0, $1;", constraints="=f,f", args=[x],
                                         dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _sigmoid(x, INTERP: tl.constexpr):
    exponent = -x * 1.4426950408889634
    exp = _ex2(exponent, False, INTERP)
    denominator = exp + 1.0
    return _rcp(denominator, False, INTERP)


@triton.jit
def _lcf_partials(
    Q, K, V, PageTable, SeqLens, Bias, OPartial, MPartial, LPartial, scale, batch,
    SQ0: tl.constexpr, SQ1: tl.constexpr, SK0: tl.constexpr, SK1: tl.constexpr, SK2: tl.constexpr, SP: tl.constexpr,
    SB0: tl.constexpr, SB1: tl.constexpr, HEADS_K: tl.constexpr, QLEN: tl.constexpr, GROUP: tl.constexpr,
    ROWS: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr, EXTENT: tl.constexpr, WINDOW: tl.constexpr,
    BLOCK_N: tl.constexpr,
    Gate, Sink, Y, Cnt, SG, SS, SY, SPLITS_P: tl.constexpr, INTERP: tl.constexpr = False,
):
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
    q = tl.load(
        Q + token[:, None] * SQ0 + qh[:, None] * SQ1 + d[None, :],
        head_mask[:, None],
        other=0,
    )
    m = tl.full((ROWS,), float("-inf"), tl.float32)
    l = tl.zeros((ROWS,), tl.float32)
    acc = tl.zeros((ROWS, D), tl.float32)
    cols = tl.arange(0, BLOCK_N)
    for tile in range(tile_lo, tile_hi):
        pos = tile * BLOCK_N + cols
        valid = (pos < seqlen) & (pos >= first)
        if PAGE % BLOCK_N == 0:
            page = tl.load(PageTable + b * SP + (tile * BLOCK_N) // PAGE).to(tl.int64)
            slot = (tile * BLOCK_N) % PAGE + cols
            kv_offset = page * SK0 + slot[:, None] * SK1 + hk * SK2 + d[None, :]
        else:
            page = tl.load(PageTable + b * SP + pos // PAGE, valid, other=0)
            slot = pos % PAGE
            kv_offset = (
                page.to(tl.int64)[:, None] * SK0
                + slot[:, None] * SK1
                + hk * SK2
                + d[None, :]
            )
        k = tl.load(K + kv_offset, valid[:, None], other=0)
        s = tl.dot(q, tl.trans(k)) * scale
        dist = q_pos[:, None] - pos[None, :]
        keep = valid[None, :] & (dist >= 0)
        if WINDOW >= 0:
            keep &= dist <= WINDOW
        bias = tl.load(
            Bias + token[:, None] * SB0 + qh[:, None] * SB1 + dist,
            head_mask[:, None] & keep & (dist < EXTENT),
            other=0,
        ).to(tl.float32)
        s = tl.where(keep, s + bias, float("-inf"))
        m_new = tl.maximum(m, tl.max(s, 1))
        m_ref = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2((m - m_ref) * 1.4426950408889634)
        p = tl.exp2((s - m_ref[:, None]) * 1.4426950408889634)
        l = l * alpha + tl.sum(p, 1)
        v = tl.load(V + kv_offset, valid[:, None], other=0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m = m_new
    stat = (split * batch * QLEN + token) * (HEADS_K * GROUP) + qh
    tl.store(MPartial + stat, m, head_mask)
    tl.store(LPartial + stat, l, head_mask)
    tl.store(OPartial + stat[:, None] * D + d[None, :], acc, head_mask[:, None])
    tl.debug_barrier()
    arrived = tl.atomic_add(Cnt + tl.program_id(0), 1, sem="acq_rel", scope="gpu")
    if arrived == splits - 1:
        tl.debug_barrier()
        step = batch * QLEN * (HEADS_K * GROUP)
        stat0 = token * (HEADS_K * GROUP) + qh
        sp = tl.arange(0, SPLITS_P)
        maxes = tl.load(MPartial + sp[None, :] * step + stat0[:, None], head_mask[:, None] & (sp[None, :] < splits),
                        other=float("-inf"), cache_modifier=".cg")
        max_final = tl.max(maxes, 1)
        total = tl.zeros((ROWS,), tl.float32)
        out = tl.zeros((ROWS, D), tl.float32)
        for si in tl.static_range(SPLITS_P):
            max_partial = tl.load(MPartial + si * step + stat0, rows < tl.where(si < splits, QLEN * GROUP, 0),
                                  other=float("-inf"), cache_modifier=".cg")
            active = max_partial > float("-inf")
            correction = _ex2((max_partial - max_final) * 1.4426950408889634, True, INTERP)
            partial_sum = tl.load(LPartial + si * step + stat0, active, other=0, cache_modifier=".cg")
            partial_out = tl.load(OPartial + (si * step + stat0)[:, None] * D + d[None, :], active[:, None], other=0,
                                  cache_modifier=".cg")
            total = tl.where(active, tl.fma(correction, partial_sum, total), total)
            out = tl.where(active[:, None], tl.fma(correction[:, None], partial_out, out), out)
        out = tl.where((max_final > float("-inf"))[:, None], out * _rcp(total, True, INTERP)[:, None], out)
        if INTERP:
            lse = max_final + tl.log(total)
        else:
            lse = max_final + libdevice.log(total)
        gate = tl.load(Gate + token[:, None] * SG + qh[:, None] * D + d[None, :], head_mask[:, None],
                       other=0).to(tl.float32)
        sink = tl.load(Sink + token * SS + qh, head_mask, other=0).to(tl.float32)
        result = out * _sigmoid(gate, INTERP)
        result = result * _sigmoid(lse - sink, INTERP)[:, None]
        tl.store(Y + token[:, None] * SY + qh[:, None] * D + d[None, :], result, head_mask[:, None])
        tl.atomic_xchg(Cnt + tl.program_id(0), 0, sem="relaxed", scope="gpu")


class Context:
    def __init__(self, gate, sinks, stock_combine):
        self.gate, self.sinks, self.stock_combine = gate, sinks, stock_combine
        self.result = None

    def epilogue(self, *parts):
        if len(parts) == 1 and parts[0] is self:
            out, self.result = self.result, None
            return out
        return self.stock_combine(*parts, gate=self.gate, sinks=self.sinks)


def current():
    return _S.ctx


@contextlib.contextmanager
def active(ctx):
    prev, _S.ctx = _S.ctx, ctx
    try:
        yield
    finally:
        _S.ctx = prev


def _capturing():
    try:
        return torch.cuda.is_current_stream_capturing()
    except Exception:
        return False


def _counter(device):
    c = _S.counters.get(device.index)
    if c is None:
        c = _S.counters[device.index] = torch.zeros(CNT_ROWS, dtype=torch.int32, device=device)
    return c


def launch(ctx, q, k_cache, v_cache, page_table, seqused_k, rel_bias, softmax_scale, window, block_n, splits, stages,
           counter):
    tokens, heads_q, head_dim = q.shape
    batch = seqused_k.shape[0]
    qlen = tokens // max(batch, 1)
    _, page_size, heads_k, _ = k_cache.shape
    group = heads_q // heads_k
    o = torch.empty((splits, tokens, 1, heads_q, head_dim), dtype=torch.float32, device=q.device)
    m = torch.empty((splits, tokens, 1, heads_q), dtype=torch.float32, device=q.device)
    l = torch.empty_like(m)
    y = torch.empty((tokens, heads_q * head_dim), dtype=ctx.gate.dtype, device=q.device)
    _lcf_partials[(batch * heads_k, splits)](
        q, k_cache, v_cache, page_table, seqused_k, rel_bias, o, m, l, softmax_scale, batch,
        q.stride(0), q.stride(1), k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), page_table.stride(0),
        rel_bias.stride(0), rel_bias.stride(1), heads_k, qlen, group, max(16, triton.next_power_of_2(qlen * group)),
        head_dim, page_size, rel_bias.shape[-1], window, block_n,
        ctx.gate, ctx.sinks, y, counter, ctx.gate.stride(0), ctx.sinks.stride(0), y.stride(0),
        triton.next_power_of_2(splits), INTERPRET,
        num_warps=4, num_stages=stages, launch_pdl=True)
    return y


def _eligible(ctx, q, k_cache, v_cache, seqused_k, splits):
    g, s = ctx.gate, ctx.sinks
    tokens, heads_q, head_dim = q.shape
    return (LCF_ON and q.dtype == torch.bfloat16 and g.dim() == 2 and g.shape == (tokens, heads_q * head_dim)
            and g.stride(1) == 1 and s.dim() == 2 and s.shape == (tokens, heads_q) and s.stride(1) == 1
            and seqused_k.shape[0] * k_cache.shape[2] <= CNT_ROWS and 1 <= splits <= LCF_MAX_SPLITS
            and head_dim == triton.next_power_of_2(head_dim) and heads_q % k_cache.shape[2] == 0
            and v_cache.stride() == k_cache.stride() and v_cache.dtype == k_cache.dtype)


def _bits(t):
    return t.view(torch.int16) if t.element_size() == 2 else t.view(torch.int32)


def _graph_us(fn, device, reps=16):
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


def fused(ctx, q, k_cache, v_cache, page_table, seqused_k, rel_bias, softmax_scale, window, cfg):
    block_n, splits, stages = cfg
    if not _eligible(ctx, q, k_cache, v_cache, seqused_k, splits):
        return None
    tokens, heads_q, _ = q.shape
    key = (tokens, heads_q, k_cache.shape[1], k_cache.shape[2], block_n, splits, stages, window, seqused_k.shape[0],
           q.dtype, k_cache.dtype, rel_bias.dtype, ctx.gate.dtype, ctx.sinks.dtype, seqused_k.dtype, page_table.dtype,
           q.stride(), k_cache.stride(), page_table.stride(0), rel_bias.stride(), rel_bias.shape[-1],
           ctx.gate.stride(), ctx.sinks.stride())
    verdict = _S.verdict.get(key)
    if verdict is None:
        if _capturing():
            return None
        verdict = _S.verdict[key] = _gate(ctx, q, k_cache, rel_bias, page_table, softmax_scale, window, cfg,
                                          seqused_k.shape[0])
    if not verdict:
        return None
    ctx.result = launch(ctx, q, k_cache, v_cache, page_table, seqused_k, rel_bias, softmax_scale, window, block_n,
                        splits, stages, _counter(q.device))
    return (ctx,)


def _gate(ctx, q, k_cache, rel_bias, page_table, softmax_scale, window, cfg, batch):
    block_n, splits, stages = cfg
    t0 = time.monotonic()
    tokens = q.shape[0]
    try:
        gen = torch.Generator(device=q.device).manual_seed(ws1.SEED)
        qs, ks, vs, pts, seqs, biass = ws1._inputs(batch, (q, k_cache, rel_bias, page_table), tokens // batch, gen)
        cs = Context(ws1._like(ctx.gate, tuple(ctx.gate.shape), gen), ws1._like(ctx.sinks, tuple(ctx.sinks.shape), gen),
                     ctx.stock_combine)
        counter = _counter(q.device)
        scale = float(softmax_scale)
        def unfused():
            return cs.stock_combine(*ws1.launch(qs, ks, vs, pts, seqs, biass, scale, window, block_n, splits, stages),
                                    gate=cs.gate, sinks=cs.sinks)
        def impl():
            return launch(cs, qs, ks, vs, pts, seqs, biass, scale, window, block_n, splits, stages, counter)
        ref = unfused().clone()
        got = impl()
        if not torch.equal(_bits(got), _bits(ref)):
            _say(f"LCF OFF at {tokens} rows {cfg}: differs from stock partials + stock combine "
                 f"(max |d| {(got.float() - ref.float()).abs().max().item():.3e})")
            return False
        if int(counter.abs().sum().item()):
            _say(f"LCF OFF at {tokens} rows {cfg}: an arrival counter was not reset")
            return False
        base = _graph_us(unfused, q.device)
        fast = _graph_us(impl, q.device)
        take = base >= MIN_GAIN * fast
        _say(f"LCF {tokens} rows {cfg}: unfused + combine {base:.2f} us, fused {fast:.2f} us -> "
             f"{'fused x%.2f' % (base / fast) if take else 'unfused'} (bit-equal, synthetic full windows), "
             f"{time.monotonic() - t0:.2f} s")
        return take
    except Exception as e:
        _say(f"LCF OFF at {tokens} rows {cfg}: {type(e).__name__}: {str(e)[:160]}")
        return False
