import torch
import triton
import triton.language as tl
from bv_core import arx, axc, gbench, levlog, mb
from bv_core import ctm
from bv_core import cmn
from bv_core import cmc
from bv_core import r4rc

ARD_ON = True
WIDTH, RANK = 2304, 64
EPS = 1e-6
TOL, MEAN_TOL, REPEATS = 6e-3, 1e-4, 12
WARPS, LANES = 4, 128
MIN_PASS_GAIN = 1.5
BANDS = ((128, 64), (256, 256), (576, 448)) + r4rc.BANDS
LAYOUTS = ((2, 1, False, 3), (3, 1, False, 3), (4, 1, False, 3), (3, 3, False, 1), (4, 3, False, 1), (3, 1, False, 1), (4, 1, False, 1), (3, 1, True, 1), (4, 1, True, 1))
INTERPRET = False


class _S:
    ok = None
    why = ""
    take = {}
    fast = {}
    by = {}
    served = 0
    declined = 0
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_ard] {msg}", flush=True)


@triton.jit(do_not_specialize=["eps", "T"])
def _ard(X0, X1, X2, X3, Add, Q, Out, Normed, eps, T, N: tl.constexpr, NQ: tl.constexpr, ADD: tl.constexpr, REP: tl.constexpr, W: tl.constexpr, C: tl.constexpr, K: tl.constexpr, USE_PDL: tl.constexpr):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, K)[:, None] * C + tl.arange(0, C)[None, :]
    ok = cols < W
    at = row * W + cols
    x0 = tl.load(X0 + at, ok, other=0.0).to(tl.float32)
    r0 = tl.rsqrt(tl.sum(x0 * x0) * (1.0 / W) + eps)
    x1 = tl.load(X1 + at, ok, other=0.0).to(tl.float32)
    if ADD and N == 2:
        x1 = x1 + tl.load(Add + at, ok, other=0.0).to(tl.float32)
    r1 = tl.rsqrt(tl.sum(x1 * x1) * (1.0 / W) + eps)
    if N > 2:
        x2 = tl.load(X2 + at, ok, other=0.0).to(tl.float32)
        if ADD and N == 3:
            x2 = x2 + tl.load(Add + at, ok, other=0.0).to(tl.float32)
        r2 = tl.rsqrt(tl.sum(x2 * x2) * (1.0 / W) + eps)
    if N > 3:
        x3 = tl.load(X3 + at, ok, other=0.0).to(tl.float32)
        if ADD and N == 4:
            x3 = x3 + tl.load(Add + at, ok, other=0.0).to(tl.float32)
        r3 = tl.rsqrt(tl.sum(x3 * x3) * (1.0 / W) + eps)
    for j in tl.static_range(NQ):
        q = tl.load(Q + j * W + cols, ok, other=0.0)
        l0 = tl.sum(q * x0) * r0
        l1 = tl.sum(q * x1) * r1
        top = tl.maximum(l0, l1)
        if N > 2:
            l2 = tl.sum(q * x2) * r2
            top = tl.maximum(top, l2)
        if N > 3:
            l3 = tl.sum(q * x3) * r3
            top = tl.maximum(top, l3)
        e0 = tl.exp(l0 - top)
        e1 = tl.exp(l1 - top)
        total = e0 + e1
        y = (e0 * r0) * x0 + (e1 * r1) * x1
        if N > 2:
            e2 = tl.exp(l2 - top)
            total += e2
            y += (e2 * r2) * x2
        if N > 3:
            e3 = tl.exp(l3 - top)
            total += e3
            y += (e3 * r3) * x3
        y = y * (1.0 / total)
        tl.store(Out + (j * T + row) * W + cols, y, ok)
        z = (y * tl.rsqrt(tl.sum(y * y) * (1.0 / W) + eps)).to(tl.bfloat16)
        for r in tl.static_range(REP):
            tl.store(Normed + ((j + r) * T + row) * (2 * W) + cols, z, ok)


def _pdl():
    if INTERPRET:
        return False
    from sglang.kernels.jit.utils import is_arch_support_pdl
    return bool(is_arch_support_pdl())


def dests(sources, addend, queries, normed, rep, fast=False):
    if fast:
        return arx.ard(sources, addend, queries, normed, rep, EPS)
    axc.flush()
    rows, width = sources[0].shape
    nq, n, pdl = queries.shape[0], len(sources), _pdl()
    out = torch.empty((nq, rows, width), dtype=torch.float32, device=queries.device)
    x = list(sources) + [sources[-1]] * (4 - n)
    _ard[(rows,)](*x, sources[0] if addend is None else addend, queries, out, normed, EPS, rows, n, nq, addend is not None, rep, width, LANES, triton.next_power_of_2(triton.cdiv(width, LANES)), pdl,
                  num_warps=WARPS, enable_fp_fusion=False, **({"launch_pdl": True} if pdl else {}))
    return out


def _loop():
    from sglang.kernels.ops.elementwise import inkling2_loop
    return inkling2_loop


def controllers(dest, rep, messages, normed, down, gain, forget):
    loop, pdl = _loop(), _pdl()
    num, rank, k = down.shape
    tokens, width = dest.shape[1:]
    launch = {"launch_pdl": True} if pdl else {}
    out = torch.empty((num, tokens, width), dtype=torch.float32, device=dest.device)
    groups = triton.cdiv(k, 1024)
    decode = tokens <= 16
    block_m = block_n = 16 if decode else 64
    block_k = 256 if tokens <= 1024 else 64
    if not decode and block_k == 256 and loop._max_shared_mem(dest.device.index) < 1 << 17:
        block_k = 128
    partials = torch.empty((num, groups, tokens, rank), dtype=torch.float32, device=dest.device)
    if not decode and ctm.band(tokens) is not None and rank == 64 and ctm._S.ok:
        down_n, shape = ctm.cfg(tokens, width, num, dest.device)
        partials = ctm.down(normed, down, tokens, rank, k, groups, down_n, pdl)
        stride = tokens * width
        return ctm.mix(partials, gain, forget, dest, messages, out, tokens, 0 if rep == 3 or num == 1 else stride, 0 if num == 1 else stride, width, rank, groups, shape, pdl)
    loop._controller_down[(triton.cdiv(tokens, block_m), triton.cdiv(rank, block_n), num * groups)](
        normed, down, partials, tokens, rank, k, True, block_m, block_n, block_k, pdl, num_warps=4, num_stages=3, enable_fp_fusion=False, **launch)
    mix_m, mix_n = (16, 64) if decode else (32, 64)
    row_blocks, col_tiles = triton.cdiv(tokens, mix_m), triton.cdiv(width, mix_n)
    tiles = 1 if decode else max(1, col_tiles * row_blocks * num // (12 * loop._sm_count(dest.device.index)))
    stride = tokens * width
    loop._controller_mix[(row_blocks, num, triton.cdiv(col_tiles, tiles))](
        partials, gain, forget, dest, messages, out, tokens, 0 if rep == 3 or num == 1 else stride, 0 if num == 1 else stride, width, rank, max(16, triton.next_power_of_2(rank)), groups, mix_m, mix_n, tiles * mix_n,
        1 if decode else 3, pdl, num_warps=4 if decode else 8, enable_fp_fusion=False, **launch)
    return out


def band(rows):
    return next((i for i, (top, _) in enumerate(BANDS) if rows <= top), None)


def on(bank, rows):
    return ARD_ON and _S.ok is True and (bool(_S.take) or levlog.AB_ON) and band(rows) is not None and (mb.serves(bank, rows) or r4rc.serves(bank, rows))


def _rows_fit(sources, addend, queries):
    s = sources[0]
    return (2 <= len(sources) <= 4 and queries is not None and queries.dtype is torch.float32 and queries.is_contiguous() and queries.shape[0] in (1, 3) and queries.shape[1] == WIDTH
            and all(x.dim() == 2 and x.shape == s.shape and x.shape[1] == WIDTH and x.dtype is torch.bfloat16 and x.is_contiguous() and x.data_ptr() % 16 == 0
                    for x in (*sources, *(() if addend is None else (addend,)))))


def _inputs(layer, state, side, attention):
    if not state.blocks or not state.attn_res.normalize_values:
        return None
    if side == "attn":
        sources, addend = [*state.blocks, state.partial], None
    elif state.attn_res.is_block_boundary(layer.layer_id):
        sources, addend = [*state.blocks, state.partial, attention], None
    else:
        sources, addend = [*state.blocks, state.partial], attention
    q = state.attn_res.scaled_query(side, layer.layer_id)
    return sources, addend, None if q is None else q.view(-1, q.shape[-1])


def mix(layer, state, bank, side, attention=None):
    rows = (state.partial if attention is None else attention).shape[0]
    if not on(bank, rows):
        return None
    got = _inputs(layer, state, side, attention)
    weights = layer.controller_weights
    if got is None or weights is None or not _rows_fit(*got):
        _S.declined += 1
        return None
    sources, addend, queries = got
    num = 3 if side == "attn" else 1
    rep = num // queries.shape[0]
    key = (band(rows), len(sources), queries.shape[0], addend is not None, rep)
    arm = levlog.arm("ARD")
    if arm is False or (arm is None and key not in _S.take) or num % queries.shape[0] or (num == 1 and queries.shape[0] != 1):
        levlog.count("ARD", False)
        return None
    core = layer.config.loop_core_layers
    part = slice(0, 3) if side == "attn" else slice(3, 4)
    taken = (mb.pair if rows <= mb.MB_MAX else r4rc.pair)(bank, layer.layer_id - core.start, part, rows, side == "mlp" and layer.layer_id == core.stop - 1)
    if taken is None:
        return None
    messages, normed = taken
    try:
        dest = dests(sources, addend, queries.contiguous(), normed, rep, _S.fast.get(key, False))
        w = tuple(w[part] for w in weights)
        out = cmc.serve(layer, side, dest, messages, normed, *w)
        if out is None:
            out = cmn.serve(layer, side, dest, messages, normed, *w)
        if out is None:
            out = controllers(dest, rep, messages, normed, *w)
    except Exception as exc:
        say(f"a call fell back, {type(exc).__name__}: {str(exc)[:160]}")
        return None
    _S.served += 1
    _S.by[key] = _S.by.get(key, 0) + 1
    levlog.count("ARD", True)
    return out


PER_PASS = {(2, 1, False, 3): 1, (3, 1, False, 3): 5, (4, 1, False, 3): 4, (3, 3, False, 1): 1, (4, 3, False, 1): 1, (3, 1, False, 1): 1, (4, 1, False, 1): 1, (3, 1, True, 1): 5, (4, 1, True, 1): 5}


def _data(weights, queries, rows, layout, device, seed):
    n, nq, add, rep = layout
    gen = torch.Generator(device=device).manual_seed(seed)
    blocks = lambda k: [(torch.randn((rows, WIDTH), generator=gen, device=device)
                         * torch.exp(torch.rand((rows, 1), generator=gen, device=device) * 4.787 - 0.693)).to(torch.bfloat16) for _ in range(k)]
    src, bank = blocks(n + 1), blocks(2)
    part = slice(0, 3) if nq * rep == 3 else slice(3, 4)
    return src, bank, torch.randn((nq, WIDTH), generator=gen, device=device) * 0.02, part, tuple(x[part] for x in weights), gen


def _case(weights, queries, rows, layout, device, seed=46, fast=False):
    from sglang.kernels.ops.attention.inkling2_attn_res import attn_res
    n, nq, add, rep = layout
    src, bank, q, part, w, _ = _data(weights, queries, rows, layout, device, seed)
    addend = src[n] if add else None
    allm, alln = mb.batch(bank, queries.reshape(-1, WIDTH).contiguous(), normed=True)
    messages, normed = allm[part], alln[part]
    def stock():
        y = attn_res(src[:n], addend, q, normalize_values=True)
        return (ctm.controllers if ctm.serves(rows, w[0]) else _loop().message_controllers)((y[0],) * 3 if rep == 3 else tuple(y), tuple(messages.unbind(0)), *w)
    def impl():
        return controllers(dests(src[:n], addend, q, normed, rep, fast), rep, messages, normed, *w)
    return stock, impl


def _chain(weights, queries, rows, layout, device, seed, norm, fast=False):
    from sglang.kernels.ops.attention.inkling2_attn_res import attn_res
    n, nq, add, rep = layout
    src, bank, q, part, w, gen = _data(weights, queries, rows, layout, device, seed)
    flat, last = queries.reshape(-1, WIDTH).contiguous(), n if add else n - 1
    raw = src[last].float()
    src[last] = norm(raw)
    def stock():
        y = attn_res(src[:n], src[n] if add else None, q, normalize_values=True)
        m = attn_res(bank, None, flat[part].contiguous(), normalize_values=True)
        return _loop().message_controllers((y[0],) * 3 if rep == 3 else tuple(y), tuple(m), *w)
    def impl():
        noise = [torch.empty(s, dtype=t, device=device).normal_(generator=gen) for s, t in (((flat.shape[0], rows, 2 * WIDTH), torch.bfloat16), ((flat.shape[0], rows, WIDTH), torch.float32), ((nq, rows, WIDTH), torch.float32))]
        del noise
        buf = torch.empty((rows, WIDTH), dtype=torch.bfloat16, device=device).normal_(generator=gen)
        norm(raw, out=buf)
        s = list(src)
        s[last] = buf
        allm, alln = mb.batch(bank, flat, normed=True)
        return controllers(dests(s[:n], s[n] if add else None, q, alln[part], rep, fast), rep, allm[part], alln[part], *w)
    return stock, impl


def _rel(got, want):
    return (got - want).norm(dim=-1) / want.norm(dim=-1).clamp_min(1e-12)


def check(weights, queries, norm):
    device, worst, means = weights[0].device, 0.0, 0.0
    if tuple(weights[0].shape[1:]) != (RANK, 2 * WIDTH):
        return False, f"controller shape {tuple(weights[0].shape)}"
    for rows in (8, 64, 256, 448) + r4rc.CHECK_ROWS:
        pooled = []
        for layout in LAYOUTS:
            stock, impl = _chain(weights, queries, rows, layout, device, 46 + rows, norm)
            want, got = stock(), impl()
            if got.shape != want.shape or not bool(torch.isfinite(got).all()):
                return False, f"{rows} rows, {layout}: shape / non-finite"
            rel = _rel(got, want)
            worst = max(worst, float(rel.max()))
            pooled.append(rel.reshape(-1))
            if not float(rel.max()) <= TOL:
                return False, f"{rows} rows, {layout}: row rel err max {float(rel.max()):.2e} (tol {TOL:g})"
            runs = [impl() for _ in range(REPEATS)]
            if not all(torch.equal(r, got) for r in runs):
                return False, f"{rows} rows, {layout}: repeated chains differ"
            if not arx._S.bad:
                try:
                    _, quick = _chain(weights, queries, rows, layout, device, 46 + rows, norm, True)
                    got = quick()
                    rel = _rel(got, want)
                    if not (float(rel.max()) <= TOL and float(rel.mean()) <= 2 * MEAN_TOL and all(torch.equal(quick(), got) for _ in range(REPEATS))):
                        arx.off(f"ARD {rows} rows, {layout}: row rel err {float(rel.max()):.2e}, mean {float(rel.mean()):.2e}, or repeated chains differ")
                except Exception as exc:
                    arx.off(f"ARD {rows} rows, {layout}: {type(exc).__name__}: {str(exc)[:160]}")
        mean = float(torch.cat(pooled).mean())
        means = max(means, mean)
        if not mean <= MEAN_TOL:
            return False, f"{rows} rows: mean row rel err {mean:.2e} over the layouts (tol {MEAN_TOL:g})"
    return True, f"row rel err vs stock: worst {worst:.1e}, mean {means:.1e}; {REPEATS} repeats bit-identical"


def tune(weights, queries, agree):
    device = weights[0].device
    r4rc.prepare(device, agree)
    def batches(rows):
        gen = torch.Generator(device=device).manual_seed(48)
        bank, flat = [torch.randn((rows, WIDTH), generator=gen, device=device).to(torch.bfloat16) for _ in range(2)], queries.reshape(-1, WIDTH).contiguous()
        return lambda: mb.batch(bank, flat), lambda: mb.batch(bank, flat, normed=True)
    cases = [((b, *layout), lambda r=rows, l=layout: _case(weights, queries, r, l, device)) for b, (_, rows) in enumerate(BANDS) for layout in LAYOUTS]
    cases += [((b, *layout, "arx"), lambda r=rows, l=layout: _case(weights, queries, r, l, device, fast=True)) for b, (_, rows) in enumerate(BANDS) for layout in LAYOUTS]
    cases += [(("mb", b), lambda r=rows: batches(r)) for b, (_, rows) in enumerate(BANDS)]
    take, lines, total = gbench.choose(cases, agree, device, lever="ARD")
    fast = {k[:-1]: True for k in take if k[-1] == "arx" and total[k][1] < total[k[:-1]][1]}
    for k in fast:
        total[k] = (total[k][0], total[(*k, "arx")][1])
    take = {k: True for k in [*take, *fast] if k[0] != "mb" and k[-1] != "arx"}
    for b, _ in enumerate(BANDS):
        plain, normed = total.get(("mb", b), (0.0, gbench.BIG))
        gain = sum(PER_PASS[k[1:]] * (total[k][0] - total[k][1]) for k in take if k[0] == b)
        if not gain > MIN_PASS_GAIN * (normed - plain):
            take = {k: True for k in take if k[0] != b}
        say(f"ARD band {b}: a pass gains {gain:.1f} us in its mixes, MB's normalized rows cost {normed - plain:.1f} us (summed over the ranks)")
    _S.take, _S.fast = take, {k: True for k in fast if k in take}
    say(f"ARD takes ARX's kernel in {len(_S.fast)}; takes {len(_S.take)} of {len(cases) - len(BANDS)}; (band, sources, queries, addend, controllers) stock/own us: " + " ".join(lines))
