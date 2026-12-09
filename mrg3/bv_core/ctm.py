import torch
import triton
from bv_core import gbench, levlog

CTM_ON = True
BANDS = ((17, 128, 64), (129, 320, 256), (321, 768, 448), (769, 1024, 1024), (1025, 1535, 1280))
MIX = ((1, 3, 8), (2, 3, 8), (4, 3, 8), (1, 1, 8))
DOWN = (64, 32)
MIN_GAIN, REPEATS = 1.03, 6


class _S:
    ok = None
    eq = False
    why = ""
    take = {}
    served = 0
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_ctm] {msg}", flush=True)


def _loop():
    from sglang.kernels.ops.elementwise import inkling2_loop
    return inkling2_loop


def band(tokens):
    return next((i for i, (lo, hi, _) in enumerate(BANDS) if lo <= tokens <= hi), None)


def stock_cfg(tokens, width, num, device):
    col_tiles, row_blocks = triton.cdiv(width, 64), triton.cdiv(tokens, 32)
    return 64, (max(1, col_tiles * row_blocks * num // (12 * _loop()._sm_count(device.index))), 3, 8)


def cfg(tokens, width, num, device):
    base = stock_cfg(tokens, width, num, device)
    b = band(tokens)
    if not CTM_ON or _S.ok is None or b is None:
        return base
    arm = levlog.arm("CTM")
    pick = _S.take.get((b, num))
    on = arm is not False and pick is not None
    levlog.count("CTM", on)
    _S.served += on
    return pick if on else base


def down(normed, weight, tokens, rank, k, groups, block_n, pdl):
    loop = _loop()
    num = weight.shape[0]
    block_k = 256 if tokens <= 1024 else 64
    if block_k == 256 and loop._max_shared_mem(normed.device.index) < 1 << 17:
        block_k = 128
    partials = torch.empty((num, groups, tokens, rank), dtype=torch.float32, device=normed.device)
    loop._controller_down[(triton.cdiv(tokens, 64), triton.cdiv(rank, block_n), num * groups)](
        normed, weight, partials, tokens, rank, k, True, 64, block_n, block_k, pdl, num_warps=4, num_stages=3, enable_fp_fusion=False, **({"launch_pdl": True} if pdl else {}))
    return partials


def mix(partials, gain, forget, dest, messages, out, tokens, ds, ms, width, rank, groups, shape, pdl):
    tiles, stages, warps = shape
    num = gain.shape[0]
    _loop()._controller_mix[(triton.cdiv(tokens, 32), num, triton.cdiv(triton.cdiv(width, 64), tiles))](
        partials, gain, forget, dest, messages, out, tokens, ds, ms, width, rank, max(16, triton.next_power_of_2(rank)), groups, 32, 64, tiles * 64, stages, pdl,
        num_warps=warps, enable_fp_fusion=False, **({"launch_pdl": True} if pdl else {}))
    return out


def serves(tokens, down_w):
    return CTM_ON and _S.ok is True and band(tokens) is not None and tuple(down_w.shape[1:]) == (64, 4608)


def controllers(dests, messages, down_w, gain, forget, eps=1e-6):
    loop = _loop()
    num, rank, k = down_w.shape
    dest, ds = loop._stacked(tuple(dests))
    message, ms = loop._stacked(tuple(messages))
    tokens, width = dests[0].shape
    from sglang.kernels.jit.utils import is_arch_support_pdl
    pdl = bool(is_arch_support_pdl())
    out = torch.empty((num, tokens, width), dtype=torch.float32, device=dest.device)
    normed = torch.empty((num, tokens, k), dtype=torch.bfloat16, device=dest.device)
    loop._controller_norm[(tokens, num)](dest, message, normed, tokens, ds, ms, eps, width, triton.next_power_of_2(width), pdl, num_warps=8, enable_fp_fusion=False, **({"launch_pdl": True} if pdl else {}))
    groups = triton.cdiv(k, 1024)
    block_n, shape = cfg(tokens, width, num, dest.device)
    partials = down(normed, down_w, tokens, rank, k, groups, block_n, pdl)
    return mix(partials, gain, forget, dest, message, out, tokens, ds, ms, width, rank, groups, shape, pdl)


def _case(weights, rows, part, device, g):
    from sglang.kernels.jit.utils import is_arch_support_pdl
    pdl, loop = bool(is_arch_support_pdl()), _loop()
    w = tuple(x[part] for x in weights)
    num, rank, k = w[0].shape
    width, groups = k // 2, triton.cdiv(k, 1024)
    dest, msgs = (torch.randn((num, rows, width), generator=g, device=device) for _ in range(2))
    stride = rows * width if num > 1 else 0
    def chain(block_n, shape, poison=False):
        if poison:
            junk = [torch.empty((num, rows, k), dtype=torch.bfloat16, device=device).normal_(), torch.empty((num, groups, rows, rank), dtype=torch.float32, device=device).normal_(), torch.empty((num, rows, width), dtype=torch.float32, device=device).normal_()]
            del junk
        normed = torch.empty((num, rows, k), dtype=torch.bfloat16, device=device)
        loop._controller_norm[(rows, num)](dest, msgs, normed, rows, stride, stride, 1e-6, width, triton.next_power_of_2(width), pdl, num_warps=8, enable_fp_fusion=False, **({"launch_pdl": True} if pdl else {}))
        p = down(normed, w[0], rows, rank, k, groups, block_n, pdl)
        out = torch.empty((num, rows, width), dtype=torch.float32, device=device)
        return mix(p, w[1], w[2], dest, msgs, out, rows, stride, stride, width, rank, groups, shape, pdl)
    return chain, stock_cfg(rows, width, num, device), (rank, k)


def prepare(weights, device, capturing, agree):
    if _S.ok is not None or not CTM_ON or capturing():
        return
    ok, why, keys, times = True, "", [], []
    grid = [(n, shape) for shape in MIX for n in DOWN]
    try:
        g = torch.Generator(device=device).manual_seed(505)
        for b, (lo, hi, rows) in enumerate(BANDS):
            for part in (slice(0, 3), slice(3, 4)):
                chain, base, dims = _case(weights, rows, part, device, g)
                if dims != (64, 4608):
                    raise ValueError(f"controllers of rank, k {dims}")
                torch.cuda.synchronize(device)
                want = chain(*base)
                torch.cuda.synchronize(device)
                row = [gbench.graph_us(lambda: chain(*base), device)]
                for n, shape in grid:
                    for _ in range(REPEATS):
                        if not torch.equal(chain(n, shape, True), want):
                            raise ValueError(f"{rows} rows, {part.stop - part.start} controllers, down n {n}, mix {shape}: bits differ from stock's")
                    row.append(gbench.graph_us(lambda: chain(n, shape), device))
                for edge in {lo, hi} - {rows}:
                    echain, ebase, _ = _case(weights, edge, part, device, g)
                    ewant = echain(*ebase)
                    for n, shape in grid:
                        if not torch.equal(echain(n, shape, True), ewant):
                            raise ValueError(f"{edge} rows, {part.stop - part.start} controllers, down n {n}, mix {shape}: bits differ from stock's")
                keys.append((b, part.stop - part.start, rows))
                times += row
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
    cols, full = 1 + len(grid), [(b, n, rows) for b, (_, _, rows) in enumerate(BANDS) for n in (3, 1)]
    times = (times + [0.0] * (cols * len(full)))[: cols * len(full)]
    total = gbench.agree_sum([1.0 if ok else 0.0, 1.0, *times], agree, device)
    _S.eq, cases = ok, []
    if total is None or total[0] < total[1] - 0.5:
        ok, why = False, why or "a peer rank refused"
    else:
        for i, (b, n, rows) in enumerate(full):
            row = total[2 + i * cols: 2 + (i + 1) * cols]
            j = min(range(1, cols), key=lambda j: row[j])
            take = row[0] >= MIN_GAIN * row[j]
            if take:
                _S.take[(b, n)] = grid[j - 1]
            mean = row[0] / total[1], row[j] / total[1]
            cases.append([[rows, n], round(mean[0], 2), round(mean[1], 2), take])
            why += f"; {rows} x{n}: {mean[0]:.1f} -> {mean[1]:.1f} {grid[j - 1] if take else None}"
        ok = bool(_S.take)
        levlog.line("CTM", "timing", cases=cases, failed="")
    _S.ok, _S.why = ok, why
    levlog.line("CTM", "verdict", ok=bool(ok), bits=_S.eq, why=why)
    say(f"CTM {'ON' if ok else 'OFF (stock tiles)'}: the bits are stock's, the picks every rank's{why}")
