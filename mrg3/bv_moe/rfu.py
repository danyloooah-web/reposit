import contextlib
import os
import torch
from bv_core import gbench, levlog

RFU_ON = True
TOP_K, MAX_TOKENS, THREADS = 8, 128, 512
TIMED = (16, 40, 64, 96, 128)
MIN_GAIN, REPEATS = 1.03, 8
_CUH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rfu.cuh")


class _S:
    mod = None
    ok = None
    eq = False
    why = ""
    wins = ()
    ticket = {}
    call = None
    served = 0
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_rfu] {msg}", flush=True)


def build():
    from sglang.kernels.jit.utils import load_jit
    if _S.mod is None:
        _S.mod = load_jit("bv_rfu", f"{THREADS}s4c", cuda_files=[_CUH], cuda_wrappers=[("run", f"bv_rfu::run<{THREADS}>")])
    return _S.mod


def launch(partials, bias, route_scale, global_scale, start, num_local, block):
    m, dev = partials.shape[1], partials.device
    new = lambda *s, dtype=torch.int32: torch.empty(s, dtype=dtype, device=dev)
    blocks = -(-m * TOP_K // block) + num_local
    ids, weights, d2s, counts, offsets = new(m, TOP_K), new(m, TOP_K, dtype=torch.float32), new(m * TOP_K), new(num_local), new(num_local + 1)
    sorted_ids, expert_ids, num_padded = new(blocks * block), new(blocks), new(1)
    one = global_scale.view(1)
    _S.mod.run(partials, one if bias is None else bias, one, ids, weights, d2s, counts, offsets, sorted_ids, expert_ids, num_padded, _S.ticket[str(dev)], float(route_scale), int(bias is not None), int(start), int(block), 0, 0)
    return ids, weights, (d2s, counts, offsets, (sorted_ids, expert_ids, num_padded, int(block)))


def launch_inv(partials, bias, route_scale, global_scale, start, num_local, block):
    """r4s4: launch() that also writes src2dst, the inverse of dst2src."""
    m, dev = partials.shape[1], partials.device
    new = lambda *s, dtype=torch.int32: torch.empty(s, dtype=dtype, device=dev)
    blocks = -(-m * TOP_K // block) + num_local
    ids, weights, d2s, counts, offsets = new(m, TOP_K), new(m, TOP_K, dtype=torch.float32), new(m * TOP_K), new(num_local), new(num_local + 1)
    sorted_ids, expert_ids, num_padded, s2d = new(blocks * block), new(blocks), new(1), new(m * TOP_K)
    one = global_scale.view(1)
    _S.mod.run(partials, one if bias is None else bias, one, ids, weights, d2s, counts, offsets, sorted_ids, expert_ids, num_padded, _S.ticket[str(dev)],
               float(route_scale), int(bias is not None), int(start), int(block), 0, s2d.data_ptr())
    return ids, weights, (d2s, counts, offsets, (sorted_ids, expert_ids, num_padded, int(block))), s2d


def takes(tokens):
    return min(TIMED, key=lambda t: abs(t - tokens)) in _S.wins


def claims(tokens, block):
    if not (RFU_ON and _S.mod is not None and 8 <= tokens <= MAX_TOKENS and block in (8, 16, 32, 64)):
        return False
    arm = levlog.arm("RFU")
    on = arm is not False and ((_S.ok is True and takes(tokens)) or (arm is True and _S.eq))
    levlog.count("RFU", on)
    return on


@contextlib.contextmanager
def routed(stock, start, num_local, block):
    got, real = [], stock.route_topk
    def route_topk(partials, bias, topk, route_scale=None, global_scale=None):
        if topk == TOP_K and route_scale is not None and global_scale is not None and partials.dim() == 3 and partials.is_contiguous() and (bias is None or bias.is_contiguous()) and not got:
            ids, weights, meta = launch(partials, bias, route_scale, global_scale, start, num_local, block)
            got.append(meta)
            _S.served += 1
            return None, ids, weights
        return real(partials, bias, topk, route_scale, global_scale)
    stock.route_topk = route_topk
    try:
        yield got
    finally:
        stock.route_topk = real


def _chain(stock, partials, bias, scale, one, start, nl, ng, block):
    m = partials.shape[1]
    _, ids, weights = stock.route_topk(partials, bias, TOP_K, scale, one)
    _, d2s, _, counts, offsets, *_ = stock.route_metadata(ids.flatten(), weights.flatten(), start, nl, ng)
    return ids, weights, (d2s, counts, offsets, stock.marlin_sm90.route(counts, offsets, m * TOP_K, m, d2s, block_size=block))


def _same(a, b):
    flat = lambda t: (t[0], t[1], *t[2][:3], *t[2][3][:3])
    return all(torch.equal(x, y) for x, y in zip(flat(a), flat(b))) and a[2][3][3] == b[2][3][3]


def check(stock, gate, nl, ng, block_of, device):
    g = torch.Generator(device=device).manual_seed(490)
    one, scale, n = gate._one, gate.route_scale, 0
    for tokens in (8, 16, 24, 40, 56, 64, 72, 88, 96, 128):
        for groups in (1, 3):
            for kind in (0, 1, 2):
                p = torch.randn((groups, tokens, ng), generator=g, device=device) * ((100.0 if kind == 2 else 3.0) / groups)
                if kind == 1:
                    p = p[:, ::8].repeat_interleave(8, 1)[:, :tokens].contiguous() if tokens >= 8 else p
                for start in range(0, ng, nl):
                    for block in sorted({block_of(tokens) or 8, 8, 16, 32}):
                        want = _chain(stock, p, gate.bias, scale, one, start, nl, ng, block)
                        if not _same(launch(p, gate.bias, scale, one, start, nl, block), want):
                            return False, f"{tokens} tokens, {groups} groups, experts from {start}, block {block}: differs from stock's chain"
                        runs = []
                        for _ in range(REPEATS):
                            noise = torch.empty(tokens * 64, dtype=torch.int32, device=device).random_()
                            del noise
                            q = p + 0.0
                            runs.append(launch(q, gate.bias, scale, one, start, nl, block))
                        if not all(_same(r, want) for r in runs):
                            return False, f"{tokens} tokens, block {block}: repeated launches differ"
                        n += 1
    if int(_S.ticket[str(device)].item()) != 0:
        return False, "the ticket is not zero after the launches"
    return True, f"{n} cases equal to stock's chain"


def prepare(stock, gate, experts, block_of, capturing):
    if _S.ok is not None or not RFU_ON or capturing():
        return
    ok, why, local = False, "", []
    try:
        device, nl, ng = gate.weight.device, int(experts.w13_weight.shape[0]), int(experts.num_global_experts)
        if gate.topk != TOP_K or ng > 128 or gate.route_scale is None:
            raise ValueError(f"top-{gate.topk} of {ng}")
        build()
        _S.ticket[str(device)] = torch.zeros(1, dtype=torch.int32, device=device)
        ok, why = check(stock, gate, nl, ng, block_of, device)
        _S.eq = bool(ok)
        if ok:
            start = int(experts.ep_rank) * nl
            for tokens in TIMED:
                block = block_of(tokens) or 8
                p = torch.randn((1, tokens, ng), device=device)
                local.append((tokens, gbench.graph_us(lambda: _chain(stock, p, gate.bias, gate.route_scale, gate._one, start, nl, ng, block), device),
                              gbench.graph_us(lambda: launch(p, gate.bias, gate.route_scale, gate._one, start, nl, block), device)))
            _S.wins = tuple(t for t, a, b in local if a >= MIN_GAIN * b)
            why += "; tokens: stock's three / one us " + ", ".join(f"{t}: {a:.1f} / {b:.1f}" for t, a, b in local) + f"; serves near {_S.wins}"
            levlog.line("RFU", "timing", cases=[[[t], round(a, 2), round(b, 2), t in _S.wins] for t, a, b in local], failed="")
            ok = bool(_S.wins)
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:240]}"
    _S.ok, _S.why = ok, why
    levlog.line("RFU", "verdict", ok=bool(ok), bits=_S.eq, why=why)
    say(f"RFU {'ON' if ok else 'OFF (stock route_topk + route_metadata + route)'}: {why}")
