import torch
import triton
from bv_core import gbench, levlog

MRT_ON = True
BLOCKS, WARPS, MIN_GAIN, REPEATS = 4, 1, 1.05, 6
SIZES = ((40, 8), (64, 8), (128, 16), (448, 16), (1024, 32), (2048, 64))


class _S:
    ok = None
    eq = False
    why = ""
    mod = None
    served = 0
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_mrt] {msg}", flush=True)


def launch(m90, counts, offsets, rows, tokens, dst2src=None, block_size=None):
    experts = counts.numel()
    block_size = block_size or m90._block_size(min(tokens, rows) / experts)
    max_blocks = triton.cdiv(rows, block_size) + experts
    sorted_ids = torch.empty(max_blocks * block_size, dtype=torch.int32, device=counts.device)
    expert_ids = torch.empty(max_blocks, dtype=torch.int32, device=counts.device)
    num_padded = torch.empty(1, dtype=torch.int32, device=counts.device)
    m90._marlin_route[(triton.cdiv(max_blocks, BLOCKS),)](
        counts, offsets, dst2src, sorted_ids, expert_ids, num_padded, rows, max_blocks, experts, triton.next_power_of_2(experts), block_size, BLOCKS, num_warps=WARPS)
    return sorted_ids, expert_ids, num_padded, block_size


def route(stock_route, counts, offsets, rows, tokens, dst2src=None, block_size=None):
    if MRT_ON and _S.mod is not None and counts.numel() <= 64 and rows > 0:
        arm = levlog.arm("MRT")
        on = arm is not False and (_S.ok is True or (arm is True and _S.eq))
        levlog.count("MRT", on)
        if on:
            _S.served += 1
            return launch(_S.mod, counts, offsets, rows, tokens, dst2src, block_size)
    return stock_route(counts, offsets, rows, tokens, dst2src, block_size)


def prepare(stock, experts, capturing, top_k=8):
    if _S.ok is not None or not MRT_ON or capturing():
        return
    ok, why, times = False, "", []
    try:
        m90, device, num_local = stock.marlin_sm90, experts.w13_amax.device, int(experts.w13_weight.shape[0])
        g = torch.Generator(device=device).manual_seed(504)
        for tokens, block in SIZES:
            flat = torch.rand((tokens, 2 * num_local), generator=g, device=device).topk(top_k, dim=1).indices.to(torch.int32).reshape(-1)
            perm = torch.sort(flat.long(), stable=True).indices.to(torch.int32)
            counts = torch.bincount(flat.long(), minlength=2 * num_local).to(torch.int32)
            off = torch.zeros(2 * num_local + 1, dtype=torch.int32, device=device)
            off[1:] = torch.cumsum(counts, 0)
            for start in (0, num_local):
                c, o = counts[start:start + num_local].contiguous(), off[start:start + num_local + 1].contiguous()
                a = m90.route(c, o, flat.numel(), tokens, perm, block_size=block)
                for _ in range(REPEATS):
                    b = launch(m90, c + 0, o, flat.numel(), tokens, perm, block)
                    n = int(a[2])
                    if not (int(b[2]) == n and b[3] == a[3] and torch.equal(a[0][:n], b[0][:n]) and torch.equal(a[1][:n // block], b[1][:n // block])):
                        raise ValueError(f"{tokens} tokens, block {block}, experts from {start}: the table differs from stock's")
            times.append((tokens, gbench.graph_us(lambda: m90.route(c, o, flat.numel(), tokens, perm, block_size=block), device), gbench.graph_us(lambda: launch(m90, c, o, flat.numel(), tokens, perm, block), device)))
        _S.eq = True
        ok = all(a >= MIN_GAIN * b for _, a, b in times)
        why = "stock's table; tokens: stock / own us " + ", ".join(f"{t}: {a:.2f} / {b:.2f}" for t, a, b in times)
        levlog.line("MRT", "timing", cases=[[[t], round(a, 2), round(b, 2), a >= MIN_GAIN * b] for t, a, b in times], failed="")
        _S.mod = m90
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
    _S.ok, _S.why = ok, why
    levlog.line("MRT", "verdict", ok=bool(ok), bits=_S.eq, why=why)
    say(f"MRT {'ON' if ok else 'OFF (stock route)'}: {why}")
