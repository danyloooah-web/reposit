import contextlib
import torch
from bv_core import gbench, levlog

BLK_ON = False
SIZES = (96, 128, 192, 256, 320, 448, 576, 768, 1024)
MIN_TOKENS, MAX_TOKENS = 96, 1151
BLOCKS = (8, 16, 32, 64)
SKEWS = (0.0, 0.5)
MIN_GAIN, MAX_ROW, MEAN_ROW = 1.03, 3e-3, 2e-4


class _S:
    tables = {}
    ok = None
    eq = {}
    why = ""
    fmt = None
    served = 0
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_blk] {msg}", flush=True)


@contextlib.contextmanager
def active(fmt):
    saved, _S.fmt = _S.fmt, fmt
    try:
        yield
    finally:
        _S.fmt = saved


def near(tokens):
    return min(SIZES, key=lambda s: abs(s - tokens))


def size(tokens, counts):
    if not BLK_ON or _S.fmt is None or not MIN_TOKENS <= tokens <= MAX_TOKENS or counts.numel() > 64:
        return None
    block = _S.tables.get(_S.fmt, {}).get(near(tokens))
    if block is None:
        return None
    on = levlog.arm("BLK") is not False
    levlog.count("BLK", on)
    _S.served += on
    return block if on else None


def _case(stock, module, tokens, skew, device, inputs=False):
    m90, nl, ng = stock.marlin_sm90, module.w13_weight.shape[0], int(module.num_global_experts)
    start = int(module.ep_rank) * nl
    g = torch.Generator(device="cpu").manual_seed(5100 + tokens)
    flat = (torch.rand((tokens, ng), generator=g) + skew * torch.rand((1, ng), generator=g)).topk(8, dim=1).indices.to(torch.int32).to(device).reshape(-1)
    perm = torch.sort(flat.long(), stable=True).indices.to(torch.int32)
    counts = torch.bincount(flat.long(), minlength=ng).to(torch.int32)
    off = torch.zeros(ng + 1, dtype=torch.int32, device=device)
    off[1:] = torch.cumsum(counts, 0)
    c, o = counts[start:start + nl].contiguous(), off[start:start + nl + 1].contiguous()
    gd = torch.Generator(device=device).manual_seed(51 + tokens)
    x13 = (torch.randn((tokens, 2304), generator=gd, device=device) * 0.6).to(torch.bfloat16)
    x2 = (torch.randn((tokens * 8, 1152), generator=gd, device=device) * 0.4).to(torch.bfloat16)
    n13, n2 = module.output_sizes["w13"], module.output_sizes["w2"]
    route = lambda block: m90.route(c, o, flat.numel(), tokens, perm, block_size=block)
    run = lambda r: (m90.gemm(x13, module._marlin["w13"], n13, r, 8), m90.gemm(x2, module._marlin["w2"], n2, r, 1))
    live = (flat >= start) & (flat < start + nl)
    return (route, run, live, x13, x2) if inputs else (route, run, live)


def base_block(stock, tokens, experts):
    from bv_base import block_route
    return block_route._block_size(tokens / experts)


def prepare(stock, module, fmt, agree, group_sum, capturing):
    if fmt in _S.eq or fmt is None or not BLK_ON or capturing():
        return
    ok, why, times, worst, mean, device = True, "", [], 0.0, 0.0, module.w13_amax.device if fmt == "nvfp4" else module._marlin["w13"][0].device
    served = lambda t: base_block(stock, t, module.w13_weight.shape[0])
    try:
        for tokens in (96, 320, 1024):
            route, run, live = _case(stock, module, tokens, SKEWS[-1], device)
            want = [x[live].float() for x in run(route(served(tokens)))]
            for block in BLOCKS:
                got = [x[live].float() for x in run(route(block))]
                for a, b in zip(got, want):
                    rel = (a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-12)
                    worst, mean = max(worst, float(rel.max())), max(mean, float(rel.mean()))
                    if not bool(torch.isfinite(a).all()):
                        raise ValueError("non-finite rows")
            del want, got, route, run
        ok = worst <= MAX_ROW and mean <= MEAN_ROW
        why = f"row rel err worst {worst:.1e} (tol {MAX_ROW:g}), mean {mean:.1e} (tol {MEAN_ROW:g})"
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
    ok = bool(agree(module, ok))
    _S.eq[fmt] = ok
    table, cases = {}, []
    if ok:
        for tokens in SIZES:
            for block in BLOCKS:
                t = 0.0
                try:
                    for skew in SKEWS:
                        route, run, _ = _case(stock, module, tokens, skew, device)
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
                take = best != base and row[base] >= MIN_GAIN * row[best]
                if take:
                    table[tokens] = best
                cases.append([[tokens, base, best], round(row[base] / 2 / len(SKEWS), 1), round(row[best] / 2 / len(SKEWS), 1), take])
    _S.tables[fmt] = table
    _S.ok, _S.why = bool(_S.ok or table), (_S.why + " | " if _S.why else "") + f"{fmt}: {why}; tokens -> block {table}"
    levlog.line("BLK", "timing", cases=cases, failed="", fmt=fmt)
    levlog.line("BLK", "verdict", ok=bool(table), bits=ok, why=f"{fmt}: {why}; tokens -> block {table}")
    say(f"BLK {fmt} {'ON' if table else 'OFF (stock rule)'}: {why}; (tokens, the base's block, best) the base's / best us " + " ".join(f"({c[0][0]}, {c[0][1]}, {c[0][2]}) {c[1]}/{c[2]}{'+' if c[3] else '-'}" for c in cases))
