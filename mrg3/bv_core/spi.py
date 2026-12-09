import contextlib
import types
import torch
from bv_core import a6, dn1, gbench, levlog, ovl, symm

SPI_ON = True
MIN_ROWS, MAX_ROWS = 16384, 32768
SIZES = (16384, 24576, 31744)
FRACTIONS = (((0.5, 0.5), (0.6, 0.4), (0.7, 0.3)), ((0.7, 0.3), (0.5, 0.5), (0.8, 0.2)))
PIN_ON = True               # r4fin3: the good boot's (r691b) parts and takes, whatever this boot's timings say
PIN_FRAC = ((0.5, 0.5), (0.8, 0.2))
PIN_TAKE = {16384: False, 24576: True, 31744: True}
MAX_PARTS = 8
SPG_ON = True               # r4f1b: the global loop visits split too (attention side: attn_res 3 queries, own destinations, q / k / v norms)
SPG_TAKE = {24576: True, 31744: True}   # r4f1b: fixed rule, the sizes SPI's pinned rule splits local visits at
ONE_PART = True             # r4f1a: the MLP side without its push (SPF's split visits) in one part (the parts only serve the push)
MIN_GAIN, REPEATS = 1.03, 3
WIDTH = a6.WIDTH


class _S:
    ok = None
    eq = False
    why = ""
    take = {}
    frac = {}
    buf = peer = hdl = side = None
    rank = 0
    served = 0
    pending = None
    lates = 0
    g_ok = None
    g_ok_by = {}
    g_why = ""
    g_served = 0
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_spi] {msg}", flush=True)


def near(rows):
    return min(SIZES, key=lambda s: abs(s - rows))


def _fits(layer, rows):
    if not bool(getattr(layer, "is_local", False)):
        return _fits_g(layer, rows)
    return (SPI_ON and _S.buf is not None and MIN_ROWS <= rows <= MAX_ROWS and bool(getattr(layer, "is_local", False)) and getattr(layer, "controller_weights", None) is not None
            and getattr(layer.attn_norm, "pre_weight", 0) is None and layer.attn_norm.output_dtype is torch.bfloat16 and layer.mlp_norm.output_dtype is torch.bfloat16)


def _fits_g(layer, rows):
    """r4f1b SPG: a global core layer whose attention side SPG's boot check covered."""
    norms = (getattr(layer, "q_input_norm", None), getattr(layer, "k_input_norm", None), getattr(layer, "v_input_norm", None))
    return (SPG_ON and SPI_ON and _S.g_ok is True and _S.g_ok_by.get(layer.layer_id) is True and a6._S.ok is True and _S.buf is not None and MIN_ROWS <= rows <= MAX_ROWS and getattr(layer, "controller_weights", None) is not None
            and all(n is not None and getattr(n, "pre_weight", 0) is None and n.output_dtype is torch.bfloat16 for n in norms)
            and layer.mlp_norm.output_dtype is torch.bfloat16)


def takes(layer, rows, prefill, messages, arm):
    if not (prefill and messages and _S.eq and _S.ok is not None and _fits(layer, rows)):
        return False
    if not bool(getattr(layer, "is_local", False)):
        return arm is not False and _S.ok is True and SPG_TAKE.get(near(rows), False)
    return arm is True or (arm is None and _S.ok is True and _S.take.get(near(rows), False))


def next_arm(nxt):
    if levlog.arm("SPI") is None or nxt is None or levlog._S.layer is None:
        return None
    pas = levlog._S.pas + (nxt.layer_id < levlog._S.layer)
    return (nxt.layer_id + pas) % 2 == 0


def own(rows, rank):
    edge = rows // 2 // 16 * 16
    return (0, edge) if rank == 0 else (edge, rows)


def cuts(lo, hi, kind, rows):
    edges, acc = [lo], 0.0
    for f in _S.frac.get((near(rows), kind), FRACTIONS[kind][0])[:-1]:
        acc += f
        edge = lo + int(acc * (hi - lo)) // 16 * 16
        if edges[-1] < edge < hi:
            edges.append(edge)
    return edges + [hi]


LATE = MAX_PARTS - 1


def _gather(kind, dst, produce, push=True):
    n, rows, _ = dst.shape
    main, peer = torch.cuda.current_stream(dst.device), 1 - _S.rank
    lo_hi = own(rows, _S.rank)
    edges = list(lo_hi) if ONE_PART and not push and kind == 1 else cuts(*lo_hi, kind, rows)
    base = (dst.data_ptr() - _S.buf.data_ptr()) // 2
    last = len(edges) - 2
    for part in range(last + 1):
        a, b = edges[part], edges[part + 1]
        def sent(s, a=a, b=b, part=part):
            if not push:
                return
            _S.side.wait_stream(main)
            with torch.cuda.stream(_S.side):
                i, j = base + (s * rows + a) * WIDTH, base + (s * rows + b) * WIDTH
                _S.peer[i:j].copy_(_S.buf[i:j])
                if part == last and n > 1:
                    if s in (0, n - 1):
                        _S.hdl.put_signal(peer, part if s == 0 else LATE)
                elif s == n - 1:
                    _S.hdl.put_signal(peer, kind * MAX_PARTS + part)
        produce(a, b, sent)
    if not push:
        return
    parts = range(len(cuts(*own(rows, peer), kind, rows)) - 1)
    if kind == 0:
        for part in parts:
            _S.hdl.wait_signal(peer, part)
        waits = (LATE,)
    else:
        waits = tuple(kind * MAX_PARTS + part for part in parts)
    _S.pending = (kind, main, waits, peer)


def late():
    if _S.pending is None:
        return
    _, main, waits, peer = _S.pending
    _S.pending = None
    main.wait_stream(_S.side)
    for slot in waits:
        _S.hdl.wait_signal(peer, slot)
    _S.lates += 1


@contextlib.contextmanager
def gate_split(gate):
    if _S.pending is None or _S.pending[0] != 1:
        yield
        return
    plain = gate.forward
    def forward(x):
        if _S.pending is None:
            return plain(x)
        rows = x.shape[0]
        lo, hi = own(rows, _S.rank)
        if x.data_ptr() != _S.buf.data_ptr() or x.dim() != 2 or not 0 < hi - lo < rows:
            late()
            return plain(x)
        mine = plain(x[lo:hi])
        late()
        rest = plain(x[hi:] if lo == 0 else x[:lo])
        pair = (mine, rest) if lo == 0 else (rest, mine)
        return tuple(torch.cat([a, b]) for a, b in zip(*pair))
    gate.forward = forward
    try:
        yield
    finally:
        del gate.forward
        if _S.pending is not None:
            late()


def _controllers(sources, addend, query, blocks, queries, weights, norm, outs, sent=lambda s: None):
    from bv_core import lpn
    from sglang.kernels.ops.attention.inkling2_attn_res import attn_res
    down, gain, forget = weights
    rows, num, pdl = sources[0].shape[0], down.shape[0], lpn._pdl()
    c = lpn._cfg(lpn.A3_CFG, rows)
    p, ss, coef = a6.buffers(num, c["split"], rows, query.device)
    a6.side(blocks, queries, down, p, ss, coef, c["split"], pdl)
    if dn1._S.ok is True and c["split"] == 1 and (len(sources), addend is not None, num) in dn1.LAYOUTS and dn1.fits(sources, addend, query):
        dest, rs = dn1.dest(sources, addend, query)
        dn1.down(dest, rs, down, p, pdl)
    else:
        dest = attn_res(sources, addend, query, normalize_values=True)[0]
        lpn._dest_down(dest, 0, down, p, ss, rows, c, pdl)
    mixed = (a6.mix3 if num == 3 else a6.mix)(dest, 0, blocks, gain, forget, p, ss, coef, c["split"], pdl)
    for s in range(num):
        norm(mixed[s], out=outs[s])
        sent(s)


def _attention(sources, query, blocks, queries, weights, norm, push=True):
    rows = sources[0].shape[0]
    dst = _S.buf[: 3 * rows * WIDTH].view(3, rows, WIDTH)
    cut = lambda xs, a, b: [x[a:b] for x in xs]
    _gather(0, dst, lambda a, b, sent: _controllers(cut(sources, a, b), None, query, cut(blocks, a, b), queries, weights, norm, [dst[s, a:b] for s in range(3)], sent), push)
    return dst


def _controllers_g(sources, query, blocks, queries, weights, norms, outs, sent=lambda s: None):
    """r4f1b SPG: a global loop visit's attention side on rows of a part, as today's path makes every row: the stock
    attn_res of the attention queries (3 destinations, as state.attention_input), a6_controllers on their FP32 copies
    (lpn._mix), then the q / k / v input norms (lpn._mixed_sources)."""
    from bv_core import lpn
    from sglang.kernels.ops.attention.inkling2_attn_res import attn_res
    rows = sources[0].shape[0]
    streams = attn_res(sources, None, query, normalize_values=True)
    mixed = lpn.a6_controllers(tuple(d.float() for d in streams), types.SimpleNamespace(blocks=list(blocks)), queries, weights, rows)
    for s in range(3):
        norms[s](mixed[s], out=outs[s])
        sent(s)


def _attention_g(sources, query, blocks, queries, weights, norms, push=True):
    rows = sources[0].shape[0]
    dst = _S.buf[: 3 * rows * WIDTH].view(3, rows, WIDTH)
    cut = lambda xs, a, b: [x[a:b] for x in xs]
    _gather(0, dst, lambda a, b, sent: _controllers_g(cut(sources, a, b), query, cut(blocks, a, b), queries, weights, norms, [dst[s, a:b] for s in range(3)], sent), push)
    return dst


def _mlp(sources, addend, query, blocks, queries, weights, norm, push=True):
    rows = sources[0].shape[0]
    dst = _S.buf[: rows * WIDTH].view(1, rows, WIDTH)
    cut = lambda xs, a, b: [x[a:b] for x in xs]
    _gather(1, dst, lambda a, b, sent: _controllers(cut(sources, a, b), None if addend is None else addend[a:b], query, cut(blocks, a, b), queries, weights, norm, [dst[0, a:b]], sent), push)
    return dst


def _bank(layer, bank, side):
    from bv_core import lpn
    rows = lpn._side_rows(side)
    return list(bank.blocks), bank.scaled_queries[layer.layer_id - layer.config.loop_core_layers.start, rows].contiguous(), tuple(w[rows] for w in layer.controller_weights)


def attention(layer, state, bank):
    sources = [x.contiguous() for x in (*state.blocks, state.partial)]
    if not bool(getattr(layer, "is_local", False)):
        query = state.attn_res.scaled_query("attn", layer.layer_id).view(3, WIDTH).contiguous()
        dst = _attention_g(sources, query, *_bank(layer, bank, "attn"), (layer.q_input_norm, layer.k_input_norm, layer.v_input_norm))
        _S.served += 1
        _S.g_served += 1
        return dst.unbind(0)
    dst = _attention(sources, state.attn_res.scaled_query("attn", layer.layer_id).view(1, -1).contiguous(), *_bank(layer, bank, "attn"), layer.attn_norm)
    _S.served += 1
    return dst.unbind(0)


def mlp(layer, state, attention_output, bank):
    if state.attn_res.is_block_boundary(layer.layer_id):
        sources, addend = [*state.blocks, state.partial, attention_output], None
    else:
        sources, addend = [*state.blocks, state.partial], attention_output.contiguous()
    query = state.attn_res.scaled_query("mlp", layer.layer_id).view(1, -1).contiguous()
    return _mlp([x.contiguous() for x in sources], addend, query, *_bank(layer, bank, "mlp"), layer.mlp_norm)[0]


class _Case:
    def __init__(self, layer, weights, rows, sources, device, seed):
        g = torch.Generator(device=device).manual_seed(980 + rows + seed)
        rnd = lambda: (torch.randn((rows, WIDTH), generator=g, device=device) * torch.exp(torch.rand((rows, 1), generator=g, device=device) * 4.787 - 0.693)).to(torch.bfloat16)
        self.sources, self.att, self.blocks = [rnd() for _ in range(sources)], rnd(), [rnd(), rnd()]
        q = torch.randn((6, WIDTH), generator=g, device=device) * 0.02
        self.qa, self.qm, self.queries = q[:1].contiguous(), q[1:2].contiguous(), q[2:].contiguous()
        self.wa, self.wm = tuple(w[:3] for w in weights), tuple(w[3:4] for w in weights)
        self.layer, self.rows = layer, rows

    def today(self):
        a = torch.empty((3, self.rows, WIDTH), dtype=torch.bfloat16, device=self.att.device)
        m = torch.empty((self.rows, WIDTH), dtype=torch.bfloat16, device=self.att.device)
        _controllers(self.sources, None, self.qa, self.blocks, self.queries[:3], self.wa, self.layer.attn_norm, list(a.unbind(0)))
        _controllers(self.sources, self.att, self.qm, self.blocks, self.queries[3:4].contiguous(), self.wm, self.layer.mlp_norm, [m])
        return a, m

    def consume(self, kind, x):
        from bv_base import qkvr_split
        if kind == 0:
            return qkvr_split._q4(self.layer.attn, types.SimpleNamespace(q=x[0], k=x[1], v=x[2]))
        with gate_split(self.layer.mlp.gate):
            return self.layer.mlp.gate(x)

    def chain(self, kind):
        from bv_core import lpn
        from sglang.kernels.ops.attention.inkling2_attn_res import attn_res
        c, pdl = lpn._cfg(lpn.A3_CFG, self.rows), lpn._pdl()
        num, query, weights, norm, addend = ((3, self.qa, self.wa, self.layer.attn_norm, None), (1, self.qm, self.wm, self.layer.mlp_norm, self.att))[kind]
        p, ss, coef = self.sided[num]
        if dn1._S.ok is True and dn1._S.take.get((dn1.near(self.rows), len(self.sources), addend is not None, num), False):
            dest, rs = dn1.dest(self.sources, addend, query)
            dn1.down(dest, rs, weights[0], p, pdl)
        else:
            dest = attn_res(self.sources, addend, query, normalize_values=True)[0]
            lpn._dest_down(dest, 0, weights[0], p, ss, self.rows, c, pdl)
        x = (a6.mix3 if num == 3 else a6.mix)(dest, 0, self.blocks, weights[1], weights[2], p, ss, coef, c["split"], pdl)
        self.consume(kind, norm(x if num == 3 else x[0]))

    def make_sides(self):
        from bv_core import lpn
        c, self.sided = lpn._cfg(lpn.A3_CFG, self.rows), {}
        for num, queries, weights in ((3, self.queries[:3], self.wa), (1, self.queries[3:4].contiguous(), self.wm)):
            self.sided[num] = a6.buffers(num, c["split"], self.rows, self.blocks[0].device)
            a6.side(self.blocks, queries, weights[0], *self.sided[num], c["split"], lpn._pdl())

    def split_attention(self, push=True):
        x = _attention(self.sources, self.qa, self.blocks, self.queries[:3], self.wa, self.layer.attn_norm, push)
        late()
        return x

    def split_mlp(self, push=True):
        x = _mlp(self.sources, self.att, self.qm, self.blocks, self.queries[3:4].contiguous(), self.wm, self.layer.mlp_norm, push)[0]
        late()
        return x

    def split(self, kind, push=True):
        if kind == 0:
            self.consume(0, _attention(self.sources, self.qa, self.blocks, self.queries[:3], self.wa, self.layer.attn_norm, push))
        else:
            self.consume(1, _mlp(self.sources, self.att, self.qm, self.blocks, self.queries[3:4].contiguous(), self.wm, self.layer.mlp_norm, push)[0])


def _group():
    from bv_core import arf
    p = arf._parallel()
    if p.attn_tp_group.world_size != 2:
        raise ValueError(f"TP {p.attn_tp_group.world_size}: not the TP2 / EP2 topology this is written for")
    return p.attn_tp_group


def _allocate(group, device):
    import torch.distributed._symmetric_memory as symm_mem
    with torch.inference_mode(False), torch.no_grad():
        _S.buf = symm_mem.empty(3 * MAX_ROWS * WIDTH, dtype=torch.bfloat16, device=device)
    with torch.cuda.device(device):
        from bv_core import gbench as _gb  # r4st: a registered side stream
        _S.side = _gb.side(device, "SPI", priority=-100)


def _map(group):
    import torch.distributed._symmetric_memory as symm_mem
    with symm.no_multicast():
        _S.hdl = symm_mem.rendezvous(_S.buf, group=group.device_group)
    _S.rank = int(_S.hdl.rank)
    _S.peer = _S.hdl.get_buffer(1 - _S.rank, (_S.buf.numel(),), torch.bfloat16)


def _free():
    _S.buf = _S.peer = _S.hdl = None


def _check_g(dev, norms, w3, cases, seed):
    """r4w3g: SPG's split global attention side against the unsplit chain, every row's int16 bits on both ranks, for
    each (rows, sources) case: REPEATS eager runs, then one CUDA-graph capture of the split side (as the prefill graphs
    take it) replayed twice; the output buffer is NaN-poisoned before every run. Raises on any difference; returns
    (eager runs, graph replays)."""
    from bv_core import lpn
    from sglang.kernels.ops.attention.inkling2_attn_res import attn_res
    gen = torch.Generator(device=dev).manual_seed(seed)
    n = g = 0

    def fence():
        torch.cuda.synchronize(dev)
        _S.hdl.barrier(30)
        torch.cuda.synchronize(dev)

    def differ(got, want):
        return int((got.view(torch.int16) != want.view(torch.int16)).sum())

    for rows, sources in cases:
        rnd = lambda: (torch.randn((rows, WIDTH), generator=gen, device=dev) * torch.exp(torch.rand((rows, 1), generator=gen, device=dev) * 4.787 - 0.693)).to(torch.bfloat16)
        src, blocks = [rnd() for _ in range(sources)], [rnd(), rnd()]
        q = (torch.randn((6, WIDTH), generator=gen, device=dev) * 0.02).contiguous()
        q3, queries = q[:3].contiguous(), q[3:].contiguous()
        mixed = lpn.a6_controllers(tuple(d.float() for d in attn_res(src, None, q3, normalize_values=True)), types.SimpleNamespace(blocks=list(blocks)), queries, w3, rows)
        want = torch.stack([norms[s](mixed[s]) for s in range(3)])
        del mixed
        for rep in range(REPEATS):
            _S.buf.fill_(float("nan"))
            fence()
            got = _attention_g(src, q3, blocks, queries, w3, norms)
            late()
            got = got.clone()
            fence()
            d = differ(got, want)
            if d:
                raise ValueError(f"SPG {rows} rows, {sources} sources, eager repeat {rep}: {d} of {got.numel()} values differ from the unsplit chain")
            n += 1
        del got
        from bv_core import gbench as _gb  # r4st: the device's one check stream
        stream = _gb.stream(dev)
        stream.wait_stream(torch.cuda.current_stream(dev))
        graph = torch.cuda.CUDAGraph()
        fence()
        with torch.cuda.stream(stream):
            graph.capture_begin(capture_error_mode="thread_local")
            try:
                out = _attention_g(src, q3, blocks, queries, w3, norms)
                late()
            finally:
                graph.capture_end()
        torch.cuda.current_stream(dev).wait_stream(stream)
        _S.pending = None
        try:
            for rep in range(2):
                _S.buf.fill_(float("nan"))
                fence()
                graph.replay()
                fence()
                d = differ(out, want)
                if d:
                    raise ValueError(f"SPG {rows} rows, {sources} sources, graph replay {rep}: {d} of {out.numel()} values differ from the unsplit chain")
                g += 1
        finally:
            graph.reset()
            del graph, out
        del src, blocks, want
        gbench._empty()
    return n, g


def prepare_g(layer, agree, capturing):
    """r4w3g: from lpn.prepare of every layer (every rank alike): a global core layer is checked again with its own
    q / k / v input norms and controller weights (eager and graph-replayed, 32,768 rows, both ranks' rows); SPG serves
    only the layers whose own check passed."""
    weights = getattr(layer, "controller_weights", None)
    if (not SPG_ON or _S.g_ok is not True or capturing() or bool(getattr(layer, "is_local", True)) or weights is None
            or layer.layer_id in _S.g_ok_by or _S.buf is None):
        return
    dev = weights[0].device
    norms = (getattr(layer, "q_input_norm", None), getattr(layer, "k_input_norm", None), getattr(layer, "v_input_norm", None))
    ok, why = True, ""
    try:
        if not all(m is not None for m in norms):
            raise ValueError("the layer has no q / k / v input norms")
        n, g = _check_g(dev, norms, tuple(w[0:3] for w in weights), ((32768, 4),), 1700 + int(layer.layer_id))
        why = f"{n} eager and {g} graph-replayed global attention sides equal to the unsplit chain with the layer's own q / k / v norms and controllers (32,768 rows, both ranks' rows)"
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:240]}"
    _S.pending = None
    ok, why = ovl.agreed(ok, why, agree, dev)
    _S.g_ok_by[layer.layer_id] = bool(ok)
    gbench._empty()
    levlog.line("SPG", "layer", layer=int(layer.layer_id), ok=bool(ok), why=why)
    say(f"SPG layer {layer.layer_id} {'ON' if ok else 'OFF (this layer: every rank makes every row)'}: {why}")


def prepare(layer, weights, agree, capturing):
    if _S.ok is not None or not SPI_ON or capturing():
        return
    dev, state, lines = weights[0].device, [a6._S.ok is True, "" if a6._S.ok is True else "A6 is off"], []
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
    def rehearse():
        for rows, sources in ((MIN_ROWS + 24, 2), (MAX_ROWS - 1024, 4)):
            c = _Case(layer, weights, rows, sources, dev, 0)
            c.today()
            for kind in (0, 1):
                c.split(kind, push=False)
            del c
            gbench._empty()
    def bits():
        for rows, sources in ((MIN_ROWS + 24, 3), (24576, 4), (31744, 4)):
            c = _Case(layer, weights, rows, sources, dev, 1)
            want = c.today()
            for rep in range(REPEATS):
                for fn, ref in ((c.split_attention, want[0]), (c.split_mlp, want[1])):
                    _S.buf.fill_(float("nan"))
                    torch.cuda.synchronize(dev)
                    _S.hdl.barrier(30)
                    torch.cuda.synchronize(dev)
                    got = fn().clone()
                    torch.cuda.synchronize(dev)
                    _S.hdl.barrier(30)
                    n = int((got.view(torch.int16) != ref.contiguous().view(torch.int16)).sum())
                    if n:
                        raise ValueError(f"{rows} rows, {sources} sources, repeat {rep}: {n} of {got.numel()} values differ from the unsplit steps'")
            del c, want
            gbench._empty()
        return f"{3 * REPEATS} visits equal to the unsplit steps'"
    def times():
        for rows in SIZES:
            arms = [(kind, f) for kind in (0, 1) for f in FRACTIONS[kind]]
            t, c = [0.0, 0.0] + [gbench.BIG] * len(arms), None
            try:
                c = _Case(layer, weights, rows, 4, dev, 2)
                c.make_sides()
                have = 1.0
            except Exception:
                c, have = None, 0.0
            have = gbench.agree_sum([have, 1.0], agree, dev)
            if have is not None and have[0] >= have[1] - 0.5:
                t[:2] = [gbench.graph_us(lambda k=k: c.chain(k), dev) for k in (0, 1)]
                for i, (kind, f) in enumerate(arms):
                    _S.frac[near(rows), kind] = f
                    t[2 + i] = gbench.graph_us(lambda k=kind: c.split(k), dev)
            del c
            gbench._empty()
            total = gbench.agree_sum([*t, 1.0], agree, dev)
            if total is None or not all(0.0 < x < gbench.BIG / 2 for x in total[2:-1]):
                for kind in (0, 1):
                    _S.frac.pop((near(rows), kind), None)
                continue
            best = []
            for kind in (0, 1):
                us, f = min((total[2 + i], g) for i, (k, g) in enumerate(arms) if k == kind)
                _S.frac[near(rows), kind] = f
                best.append(us)
            _S.take[rows] = total[0] + total[1] >= MIN_GAIN * sum(best)
            if PIN_ON and rows in PIN_TAKE:
                for kind in (0, 1):
                    _S.frac[near(rows), kind] = PIN_FRAC[kind]
                _S.take[rows] = PIN_TAKE[rows]
            lines.append([[rows, *(_S.frac[near(rows), k][0] for k in (0, 1))], round((total[0] + total[1]) / total[-1], 1), round(sum(best) / total[-1], 1), _S.take[rows]])
    group = stage(_group)
    stage(lambda: _allocate(group, dev))
    stage(lambda: _map(group))
    stage(rehearse)
    said = stage(bits)
    _S.eq = bool(state[0])
    if state[0]:
        stage(times)
    def bits_g():
        # r4f1b SPG / r4w3g: the split attention side of a global loop visit against the unsplit chain, every row, both
        # ranks, eager and graph-replayed (_check_g); stand-in norms here, each global core layer's own modules at its
        # prepare (prepare_g)
        norms = (layer.attn_norm, layer.mlp_norm, layer.attn_norm)   # the layer's own RMSNorm modules (the global q / k / v norms' class)
        n, g = _check_g(dev, norms, tuple(w[0:3] for w in weights), ((24576, 3), (32768, 4), (32768 - 16, 2)), 1195)
        return f"{n} global attention sides eager and {g} graph replays equal to the unsplit chain (24,576 / 32,768 / 32,752 rows, both ranks' rows)"
    if state[0] and SPG_ON:
        gok, gwhy = True, ""
        try:
            gwhy = bits_g()
        except Exception as exc:
            gok, gwhy = False, f"{type(exc).__name__}: {str(exc)[:240]}"
        _S.pending = None
        _S.g_ok, _S.g_why = ovl.agreed(gok, gwhy, agree, dev)
        gbench._empty()
        levlog.line("SPG", "verdict", ok=bool(_S.g_ok), why=_S.g_why)
        say(f"SPG {'ON' if _S.g_ok else 'OFF (global loop visits: every rank makes every row)'}: {_S.g_why}")
    _S.ok = bool(state[0] and any(_S.take.values()))
    _S.why = state[1] if not state[0] else f"{said}; rows (first parts): today's two producers with their readers (the message side hidden) / split us a visit " + ", ".join(f"{c[0][0]} ({c[0][1]}, {c[0][2]}): {c[1]} / {c[2]}{'+' if c[3] else '-'}" for c in lines)
    gbench._empty()
    if not (_S.ok or (levlog.AB_ON and _S.eq)):
        _free()
    levlog.line("SPI", "timing", cases=lines, failed="")
    levlog.line("SPI", "verdict", ok=_S.ok, bits=_S.eq, why=_S.why, buffer_bytes=0 if _S.buf is None else _S.buf.numel() * 2)
    say(f"SPI {'ON' if _S.ok else 'OFF (every rank makes every row)'}, multicast object {symm.bound(_S.hdl) if _S.hdl is not None else None}: {_S.why}")


def status():
    return (f"on {_S.ok} ({_S.why}); visits recorded / served {_S.served}, late waits {_S.lates}; parts {sorted((k, v[0]) for k, v in _S.frac.items())}"
            f"; SPG {_S.g_ok} ({_S.g_why[:120]}), layers {sorted(_S.g_ok_by.items())}, global visits {_S.g_served}")
