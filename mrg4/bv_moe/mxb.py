import torch
from bv_core import gbench, levlog

MXB_ON = True
FMT = "mxfp8"
SIZES = (24, 40, 64, 96, 128, 192, 256)
MIN_TOKENS, MAX_TOKENS = 17, 288
BLOCKS = (8, 16, 32)
DRAWS = (0.35, 1.0)
MIN_GAIN, MAX_ROW, MEAN_ROW = 1.02, 3e-3, 2e-4


class _S:
    table = {}
    ok = None
    eq = False
    why = ""
    served = 0
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_mxb] {msg}", flush=True)


def flat_ids(tokens, experts, seed, device):
    g = torch.Generator(device="cpu").manual_seed(6100 + seed)
    weight = torch.randn(experts, generator=g) * 1.6
    noise = -torch.log(-torch.log(torch.rand((tokens, experts), generator=g).clamp(1e-9, 1 - 1e-9)))
    return (weight + noise).topk(8, dim=1).indices.to(torch.int32).to(device).reshape(-1)


def case(stock, module, tokens, draw, device, inputs=False):
    m90, nl, ng = stock.marlin_sm90, module.w13_weight.shape[0], int(module.num_global_experts)
    start = int(module.ep_rank) * nl
    flat = flat_ids(tokens, ng, tokens + int(1000 * draw), device)
    perm = torch.sort(flat.long(), stable=True).indices.to(torch.int32)
    counts = torch.bincount(flat.long(), minlength=ng).to(torch.int32)
    off = torch.zeros(ng + 1, dtype=torch.int32, device=device)
    off[1:] = torch.cumsum(counts, 0)
    c, o = counts[start:start + nl].contiguous(), off[start:start + nl + 1].contiguous()
    gd = torch.Generator(device=device).manual_seed(62 + tokens)
    x13 = (torch.randn((tokens, 2304), generator=gd, device=device) * 0.6).to(torch.bfloat16)
    x2 = (torch.randn((tokens * 8, 1152), generator=gd, device=device) * 0.4).to(torch.bfloat16)
    n13, n2 = module.output_sizes["w13"], module.output_sizes["w2"]
    route = lambda block: m90.route(c, o, flat.numel(), tokens, perm, block_size=block)
    run = lambda r: (m90.gemm(x13, module._marlin["w13"], n13, r, 8), m90.gemm(x2, module._marlin["w2"], n2, r, 1))
    live = (flat >= start) & (flat < start + nl)
    return (route, run, live, x13, x2) if inputs else (route, run, live)


def near(tokens):
    return min(SIZES, key=lambda s: abs(s - tokens))


def size(fmt, tokens, count=True):
    if not MXB_ON or fmt != FMT or not MIN_TOKENS <= tokens <= MAX_TOKENS:
        return None
    block = _S.table.get(near(tokens))
    if count and block is not None:
        levlog.count("MXB", True)
        _S.served += 1
    return block


def prepare(stock, module, fmt, agree, group_sum, capturing, served):
    if _S.ok is not None or fmt != FMT or not MXB_ON or capturing():
        return
    ok, why, times, worst, mean, device = True, "", [], 0.0, 0.0, module._marlin["w13"][0].device
    try:
        for tokens in (24, 64, 256):
            for draw in DRAWS:
                route, run, live = case(stock, module, tokens, draw, device)
                want = [x[live].float() for x in run(route(served(tokens)))]
                for block in BLOCKS:
                    for a, b in zip([x[live].float() for x in run(route(block))], want):
                        if not bool(torch.isfinite(a).all()):
                            raise ValueError("non-finite rows")
                        rel = (a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-12)
                        worst, mean = max(worst, float(rel.max())), max(mean, float(rel.mean()))
        ok = worst <= MAX_ROW and mean <= MEAN_ROW
        why = f"row rel err against the served block: worst {worst:.1e} (tol {MAX_ROW:g}), mean {mean:.1e} (tol {MEAN_ROW:g})"
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
    ok = bool(agree(module, ok))
    _S.eq = ok
    table, cases = {}, []
    if ok:
        for tokens in SIZES:
            for block in BLOCKS:
                t = 0.0
                try:
                    for draw in DRAWS:
                        route, run, _ = case(stock, module, tokens, draw, device)
                        r = route(block)
                        t += gbench.graph_us(lambda: run(r), device)
                except Exception as exc:
                    t, why = 1e6, why + f"; {tokens}/{block}: {type(exc).__name__}"
                times.append(t)
            gbench._empty()
        total = gbench.agree_sum(times, (group_sum,), device)
        if total is None:
            why += "; no agreement"
        else:
            for i, tokens in enumerate(SIZES):
                row = dict(zip(BLOCKS, total[i * len(BLOCKS):(i + 1) * len(BLOCKS)]))
                base, best = served(tokens), min(BLOCKS, key=row.get)
                take = best != base and row.get(base, 0.0) >= MIN_GAIN * row[best]
                if take:
                    table[tokens] = best
                cases.append([[tokens, base, best], round(row.get(base, 0.0) / 2 / len(DRAWS), 1), round(row[best] / 2 / len(DRAWS), 1), take])
    _S.table, _S.ok = table, bool(table)
    _S.why = why + "; (tokens, the served block, best) served / best us " + " ".join(f"({c[0][0]}, {c[0][1]}, {c[0][2]}) {c[1]}/{c[2]}{'+' if c[3] else ''}" for c in cases) + f"; tokens -> block {table}"
    levlog.line("MXB", "timing", cases=cases, failed="")
    levlog.line("MXB", "verdict", ok=_S.ok, bits=_S.eq, why=_S.why)
    say(f"MXB {'ON' if _S.ok else 'OFF (the served rule)'}: {_S.why}")
