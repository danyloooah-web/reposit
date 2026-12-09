import contextlib
import torch
from bv_core import gbench, levlog
from bv_moe import mrt, rfu

RFP_ON = True
MIN_TOKENS, MAX_TOKENS = 17, 512
SIZES = (64, 128, 192, 256, 320, 384, 448, 512)
MIN_GAIN, REPEATS = 1.05, 4


class _S:
    ok = None
    eq = False
    why = ""
    wins = ()
    call = None
    served = 0
    tables = 0
    inv = None
    zbuf = None
    inv_ok = None
    inv_eq = False
    inv_why = ""
    inv_served = 0
    zeros_served = 0
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_rfp] {msg}", flush=True)


def near(tokens):
    return min(SIZES, key=lambda s: abs(s - tokens))


def claims(tokens, block):
    if not (RFP_ON and _S.ok is not None and rfu._S.mod is not None and MIN_TOKENS <= tokens <= MAX_TOKENS and block in (8, 16, 32, 64)):
        return False
    arm = levlog.arm("RFP")
    on = arm is not False and ((_S.ok is True and near(tokens) in _S.wins) or (arm is True and _S.eq))
    levlog.count("RFP", on)
    return on


def table(counts, offsets, dst2src, block):
    c = _S.call
    if c is None or c[0] is not counts or c[1] is not offsets or c[2] is not dst2src or c[3][3] != block:
        return None
    _S.tables += 1
    return c[3]


@contextlib.contextmanager
def routed(m, start, num_local, num_global, tokens, block):
    if num_global > 128 or not claims(tokens, block):
        yield
        return
    real_topk, real_meta, got = m.route_topk, m.route_metadata, []
    def route_topk(partials, bias, topk, route_scale=None, global_scale=None):
        if (topk == rfu.TOP_K and not got and route_scale is not None and global_scale is not None and partials.dim() == 3 and tuple(partials.shape[1:]) == (tokens, num_global)
                and partials.dtype == torch.float32 and partials.is_contiguous() and (bias is None or bias.is_contiguous()) and partials.device in _devices()):
            if _S.inv_ok is True and levlog.arm("S4") is not False:
                ids, weights, meta, s2d = rfu.launch_inv(partials, bias, route_scale, global_scale, start, num_local, block)
                _S.inv = (meta[0], s2d)
            else:
                ids, weights, meta = rfu.launch(partials, bias, route_scale, global_scale, start, num_local, block)
            got.append((ids.data_ptr(), meta))
            _S.served += 1
            return None, ids, weights
        return real_topk(partials, bias, topk, route_scale, global_scale)
    def route_metadata(flat, gammas, start_, local_, global_, *args, **kwargs):
        if got and flat.data_ptr() == got[0][0] and flat.numel() == tokens * rfu.TOP_K and (start_, local_, global_) == (start, num_local, num_global):
            d2s, counts, offsets, blocks = got[0][1]
            _S.call = (counts, offsets, d2s, blocks)
            return None, d2s, None, counts, offsets
        return real_meta(flat, gammas, start_, local_, global_, *args, **kwargs)
    m.route_topk, m.route_metadata = route_topk, route_metadata
    try:
        yield
    finally:
        m.route_topk, m.route_metadata, _S.call = real_topk, real_meta, None


def _devices():
    return {torch.device(d) for d in rfu._S.ticket}


def _chain(stock, partials, bias, scale, one, start, nl, ng, block):
    m = partials.shape[1]
    _, ids, weights = stock.route_topk(partials, bias, rfu.TOP_K, scale, one)
    _, d2s, _, counts, offsets, *_ = stock.route_metadata(ids.flatten(), weights.flatten(), start, nl, ng)
    return ids, weights, (d2s, counts, offsets, mrt.route(stock.marlin_sm90.route, counts, offsets, m * rfu.TOP_K, m, d2s, block))


def prepare(stock, gate, experts, capturing):
    if _S.ok is not None or not RFP_ON or capturing():
        return
    ok, why, local = False, "", []
    try:
        device, nl, ng = gate.weight.device, int(experts.w13_weight.shape[0]), int(experts.num_global_experts)
        if not rfu._S.eq or rfu._S.mod is None or ng > 128:
            raise ValueError("RFU did not pass")
        g = torch.Generator(device=device).manual_seed(620)
        one, scale, n = gate._one, gate.route_scale, 0
        for tokens in (17, 100, 160, 320, 448, 512):
            for kind in (0, 1, 2):
                p = torch.randn((1, tokens, ng), generator=g, device=device) * (100.0 if kind == 2 else 3.0)
                if kind == 1:
                    p = p[:, ::8].repeat_interleave(8, 1)[:, :tokens].contiguous()
                for start in range(0, ng, nl):
                    for block in (8, 16, 32):
                        want = _chain(stock, p, gate.bias, scale, one, start, nl, ng, block)
                        runs = []
                        for _ in range(REPEATS):
                            noise = torch.empty(tokens * 64, dtype=torch.int32, device=device).random_()
                            del noise
                            runs.append(rfu.launch(p + 0.0, gate.bias, scale, one, start, nl, block))
                        if not all(rfu._same(r, want) for r in runs):
                            raise ValueError(f"{tokens} tokens, experts from {start}, block {block}: differs from stock's chain")
                        n += 1
        if int(rfu._S.ticket[str(device)].item()) != 0:
            raise ValueError("the ticket is not zero after the launches")
        _S.eq = True
        start = int(experts.ep_rank) * nl
        for tokens in SIZES:
            block = 16 if tokens > 88 else 8
            p = torch.randn((1, tokens, ng), generator=g, device=device) * 3.0
            local.append((tokens, gbench.graph_us(lambda: _chain(stock, p, gate.bias, scale, one, start, nl, ng, block), device),
                          gbench.graph_us(lambda: rfu.launch(p, gate.bias, scale, one, start, nl, block), device)))
        _S.wins = tuple(t for t, a, b in local if a >= MIN_GAIN * b)
        ok = bool(_S.wins)
        why = f"{n} cases equal to stock's chain; tokens: stock's two + MRT's table / one us " + ", ".join(f"{t}: {a:.1f} / {b:.1f}" for t, a, b in local) + f"; serves near {_S.wins}"
        levlog.line("RFP", "timing", cases=[[[t], round(a, 2), round(b, 2), t in _S.wins] for t, a, b in local], failed="")
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:240]}"
    _S.ok, _S.why = ok, why
    levlog.line("RFP", "verdict", ok=bool(ok), bits=_S.eq, why=why)
    say(f"RFP {'ON' if ok else 'OFF (stock chain)'}: {why}")


# ---- r4s4 (D1 S4): src2dst from RFU's own launch; the w13 row-amax buffer zeroed by the sorted fake-quant launch
INV_ON = True
INV_CHECK = (17, 40, 96, 128, 288, 333, 512)
INV_TIMED = (96, 288, 512)


def inverse(dst2src):
    """src2dst of a routing: RFU's own when dst2src is the one it just wrote, else the _inverse launch."""
    inv = _S.inv
    if inv is not None and inv[0] is dst2src:
        _S.inv_served += 1
        return inv[1]
    from bv_base import moe_combine
    return moe_combine.inverse(dst2src)


def fake_quantize(x, plan, src2dst):
    """moe_route's sorted fake-quant: with S4 on, the launch that also zeroes the w13 row-amax buffer (kept for msn)."""
    from bv_base import fake_quant_sorted
    if not (_S.inv_ok is True and levlog.arm("S4") is not False):
        return fake_quant_sorted.fake_quantize_sorted(x, plan, src2dst)
    xs, amax, zero = fake_quant_sorted.fake_quantize_sorted_z(x, plan, src2dst)
    _S.zbuf = zero
    return xs, amax


def zeros(rows, device):
    """the w13 GEMM's zeroed row-amax buffer: the fake-quant's (one use) when it matches, else torch.zeros."""
    z, _S.zbuf = _S.zbuf, None
    if z is not None and z.numel() == rows and z.device == device:
        _S.zeros_served += 1
        return z
    return torch.zeros(rows, dtype=torch.float32, device=device)


def _plan(meta):
    import types
    return types.SimpleNamespace(offsets=meta[2], dst2src=meta[0])


def _inv_today(p, x, gate, start, nl, block):
    from bv_base import fake_quant_sorted, moe_combine
    ids, weights, meta = rfu.launch(p, gate.bias, gate.route_scale, gate._one, start, nl, block)
    s2d = moe_combine.inverse(meta[0])
    xs, amax = fake_quant_sorted.fake_quantize_sorted(x, _plan(meta), s2d)
    return ids, weights, meta, s2d, xs, amax, torch.zeros(meta[0].numel(), dtype=torch.float32, device=p.device)


def _inv_new(p, x, gate, start, nl, block):
    from bv_base import fake_quant_sorted
    ids, weights, meta, s2d = rfu.launch_inv(p, gate.bias, gate.route_scale, gate._one, start, nl, block)
    xs, amax, zero = fake_quant_sorted.fake_quantize_sorted_z(x, _plan(meta), s2d)
    return ids, weights, meta, s2d, xs, amax, zero


def _inv_same(a, b):
    """every output equal; of the sorted rows only the local experts' (the rows any launch writes and the GEMM reads)."""
    bits = lambda t: t.view(torch.int16) if t.element_size() == 2 else t.view(torch.int32)
    if b[6] is None or not rfu._same(a[:3], b[:3]):
        return False
    rows = int(a[2][2][-1]) - int(a[2][2][0])
    pairs = ((a[3], b[3]), (a[4][:rows], b[4][:rows]), (a[5], b[5]), (a[6], b[6]))
    return all(torch.equal(bits(u), bits(v)) for u, v in pairs)


def _inv_graph(p, x, gate, start, nl, block):
    device = p.device
    from bv_core import gbench as _gb  # r4st: the device's one check stream
    s = _gb.stream(device)
    s.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(s):
        _inv_new(p, x, gate, start, nl, block)
        s.synchronize()
        g = torch.cuda.CUDAGraph()
        g.capture_begin(capture_error_mode="thread_local")
        try:
            got = _inv_new(p, x, gate, start, nl, block)
        finally:
            g.capture_end()
        for _ in range(2):
            got[3].fill_(-1)
            got[4].view(torch.int16).fill_(-1)
            if got[6] is not None:
                got[6].fill_(float("nan"))
            g.replay()
        s.synchronize()
    torch.cuda.current_stream(device).wait_stream(s)
    g.reset()
    return got


def check_inv(gate, start, nl, ng, device):
    g, n = torch.Generator(device=device).manual_seed(1404), 0
    for tokens in INV_CHECK:
        x = (torch.randn((tokens, 2304), generator=g, device=device) * torch.exp(torch.randn((tokens, 1), generator=g, device=device))).to(torch.bfloat16)
        for kind in (0, 1, 2):
            p = torch.randn((1, tokens, ng), generator=g, device=device) * (100.0 if kind == 2 else 3.0)
            if kind == 1:
                p = p[:, ::8].repeat_interleave(8, 1)[:, :tokens].contiguous()
            for block in (8, 16, 32, 64):
                want = _inv_today(p, x, gate, start, nl, block)
                for rep in range(3):
                    torch.empty(tokens * 8 * 2304, dtype=torch.int16, device=device).fill_(-1)  # stale bits in the allocator's blocks
                    if not _inv_same(want, _inv_new(p + 0.0, x, gate, start, nl, block)):
                        return False, f"{tokens} tokens, kind {kind}, block {block}, repeat {rep}: differs from RFU + _inverse + fake-quant + zeros"
                    n += 1
                if block == 16 and not _inv_same(want, _inv_graph(p, x, gate, start, nl, block)):
                    return False, f"{tokens} tokens, kind {kind}: graph replay differs"
    if int(rfu._S.ticket[str(device)].item()) != 0:
        return False, "the ticket is not zero after the launches"
    return True, f"{n} launches + graph replays bit-equal to RFU + _inverse + fake-quant + zeros (every output, src2dst and the zeroed buffer too)"


def prepare_inv(layer, device, agree, capturing, agreed):
    if _S.inv_ok is not None or capturing():
        return
    ok, why, local = False, "off", []
    try:
        gate, experts = layer.mlp.gate, layer.mlp.experts
        nl, ng = int(experts.w13_weight.shape[0]), int(experts.num_global_experts)
        if not (INV_ON and _S.ok is True and rfu._S.mod is not None and str(device) in rfu._S.ticket and ng <= 128 and gate.route_scale is not None):
            raise ValueError("RFP is off")
        start = int(experts.ep_rank) * nl
        ok, why = check_inv(gate, start, nl, ng, device)
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:240]}"
    ok, why = agreed(ok, why, agree, device)
    _S.inv_eq = bool(ok)
    if ok:
        g = torch.Generator(device=device).manual_seed(1405)
        for tokens in INV_TIMED:
            block = 16 if tokens > 88 else 8
            p = torch.randn((1, tokens, ng), generator=g, device=device) * 3.0
            x = torch.randn((tokens, 2304), generator=g, device=device).to(torch.bfloat16)
            local.append((tokens, gbench.graph_us(lambda: _inv_today(p, x, gate, start, nl, block), device),
                          gbench.graph_us(lambda: _inv_new(p, x, gate, start, nl, block), device)))
        total = gbench.agree_sum([v for _, a, b in local for v in (a, b)] + [1.0], agree, device)
        ok = total is not None and all(total[2 * i] >= total[2 * i + 1] for i in range(len(local)))
        why += "; tokens: RFU + _inverse + fake-quant + zeros / S4's two launches us " + ", ".join(f"{t}: {a:.1f} / {b:.1f}" for t, a, b in local)
        levlog.line("S4", "timing", cases=[[[t], round(a, 2), round(b, 2), ok] for t, a, b in local], failed="")
    _S.inv_ok, _S.inv_why = bool(ok), why
    levlog.line("S4", "verdict", ok=bool(ok), bits=_S.inv_eq, why=why)
    say(f"S4 {'ON' if ok else 'OFF (RFU + _inverse + fake-quant + zeros)'}: {why}")
