import torch
import triton
import triton.language as tl
from bv_core import arx, axc, gbench, levlog

ARN_ON = True
BANDS = ((128, 64), (512, 256), (2048, 1024), (1 << 62, 8192))
LAYOUTS = tuple((n, nq, add) for n in (2, 3, 4, 5) for nq, add in ((1, False), (1, True), (3, False)))
MAX_SOURCES = 6
WIDTH = 2304
EPS = 1e-6
TOL = 2e-3
MEAN_TOL = 1e-4
REPEATS = 12
INTERPRET = False
EXACT = {1: (2, 64), 3: (4, 128)}
EXACT_FROM = 1
WARPS, LANES = 4, 128


class _S:
    ok = None
    why = ""
    served = 0
    declined = 0
    take = {}
    best = {}
    by = {}
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_arn] {msg}", flush=True)


@triton.jit(do_not_specialize=["eps", "neps", "size"])
def _arn(X0, X1, X2, X3, X4, X5, Add, Q, W0, W1, W2, Out, eps, neps, size, N: tl.constexpr, NQ: tl.constexpr, ADD: tl.constexpr,
         W: tl.constexpr, C: tl.constexpr, K: tl.constexpr, USE_PDL: tl.constexpr):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, K)[:, None] * C + tl.arange(0, C)[None, :]
    ok = cols < W
    at = row * W + cols
    x0 = tl.load(X0 + at, ok, other=0.0).to(tl.float32)
    if ADD and N == 1:
        x0 = x0 + tl.load(Add + at, ok, other=0.0).to(tl.float32)
    r0 = tl.rsqrt(tl.sum(x0 * x0) * (1.0 / W) + eps)
    if N > 1:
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
    if N > 4:
        x4 = tl.load(X4 + at, ok, other=0.0).to(tl.float32)
        if ADD and N == 5:
            x4 = x4 + tl.load(Add + at, ok, other=0.0).to(tl.float32)
        r4 = tl.rsqrt(tl.sum(x4 * x4) * (1.0 / W) + eps)
    if N > 5:
        x5 = tl.load(X5 + at, ok, other=0.0).to(tl.float32)
        if ADD and N == 6:
            x5 = x5 + tl.load(Add + at, ok, other=0.0).to(tl.float32)
        r5 = tl.rsqrt(tl.sum(x5 * x5) * (1.0 / W) + eps)
    for j in tl.static_range(NQ):
        q = tl.load(Q + j * W + cols, ok, other=0.0)
        l0 = tl.sum(q * x0) * r0
        top = l0
        if N > 1:
            l1 = tl.sum(q * x1) * r1
            top = tl.maximum(top, l1)
        if N > 2:
            l2 = tl.sum(q * x2) * r2
            top = tl.maximum(top, l2)
        if N > 3:
            l3 = tl.sum(q * x3) * r3
            top = tl.maximum(top, l3)
        if N > 4:
            l4 = tl.sum(q * x4) * r4
            top = tl.maximum(top, l4)
        if N > 5:
            l5 = tl.sum(q * x5) * r5
            top = tl.maximum(top, l5)
        e = tl.exp(l0 - top)
        total = e
        y = (e * r0) * x0
        if N > 1:
            e = tl.exp(l1 - top)
            total += e
            y += (e * r1) * x1
        if N > 2:
            e = tl.exp(l2 - top)
            total += e
            y += (e * r2) * x2
        if N > 3:
            e = tl.exp(l3 - top)
            total += e
            y += (e * r3) * x3
        if N > 4:
            e = tl.exp(l4 - top)
            total += e
            y += (e * r4) * x4
        if N > 5:
            e = tl.exp(l5 - top)
            total += e
            y += (e * r5) * x5
        y = y * (1.0 / total)
        n = tl.rsqrt(tl.sum(y * y) * (1.0 / W) + neps)
        if j == 0:
            w = tl.load(W0 + cols, ok, other=0.0).to(tl.float32)
        elif j == 1:
            w = tl.load(W1 + cols, ok, other=0.0).to(tl.float32)
        else:
            w = tl.load(W2 + cols, ok, other=0.0).to(tl.float32)
        tl.store(Out + j * size + at, (y * n * w).to(tl.bfloat16), ok)


@triton.jit(do_not_specialize=["eps", "neps", "size"])
def _arn2(X0, X1, X2, X3, X4, Add, Q, W0, W1, W2, Out, eps, neps, size, N: tl.constexpr, NQ: tl.constexpr, ADD: tl.constexpr, W: tl.constexpr, C: tl.constexpr, KA: tl.constexpr, KB: tl.constexpr, USE_PDL: tl.constexpr):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    row = tl.program_id(0).to(tl.int64)
    ca = tl.arange(0, KA)[:, None] * C + tl.arange(0, C)[None, :]
    cb = KA * C + tl.arange(0, KB)[:, None] * C + tl.arange(0, C)[None, :]
    ra = row * W + ca
    rb = row * W + cb
    a0 = tl.load(X0 + ra).to(tl.float32)
    b0 = tl.load(X0 + rb).to(tl.float32)
    r0 = tl.rsqrt((tl.sum(a0 * a0) + tl.sum(b0 * b0)) * (1.0 / W) + eps)
    a1 = tl.load(X1 + ra).to(tl.float32)
    b1 = tl.load(X1 + rb).to(tl.float32)
    if ADD and N == 2:
        a1 = a1 + tl.load(Add + ra).to(tl.float32)
        b1 = b1 + tl.load(Add + rb).to(tl.float32)
    r1 = tl.rsqrt((tl.sum(a1 * a1) + tl.sum(b1 * b1)) * (1.0 / W) + eps)
    if N > 2:
        a2 = tl.load(X2 + ra).to(tl.float32)
        b2 = tl.load(X2 + rb).to(tl.float32)
        if ADD and N == 3:
            a2 = a2 + tl.load(Add + ra).to(tl.float32)
            b2 = b2 + tl.load(Add + rb).to(tl.float32)
        r2 = tl.rsqrt((tl.sum(a2 * a2) + tl.sum(b2 * b2)) * (1.0 / W) + eps)
    if N > 3:
        a3 = tl.load(X3 + ra).to(tl.float32)
        b3 = tl.load(X3 + rb).to(tl.float32)
        if ADD and N == 4:
            a3 = a3 + tl.load(Add + ra).to(tl.float32)
            b3 = b3 + tl.load(Add + rb).to(tl.float32)
        r3 = tl.rsqrt((tl.sum(a3 * a3) + tl.sum(b3 * b3)) * (1.0 / W) + eps)
    if N > 4:
        a4 = tl.load(X4 + ra).to(tl.float32)
        b4 = tl.load(X4 + rb).to(tl.float32)
        if ADD and N == 5:
            a4 = a4 + tl.load(Add + ra).to(tl.float32)
            b4 = b4 + tl.load(Add + rb).to(tl.float32)
        r4 = tl.rsqrt((tl.sum(a4 * a4) + tl.sum(b4 * b4)) * (1.0 / W) + eps)
    for j in tl.static_range(NQ):
        qa = tl.load(Q + j * W + ca)
        qb = tl.load(Q + j * W + cb)
        l0 = (tl.sum(qa * a0) + tl.sum(qb * b0)) * r0
        top = l0
        l1 = (tl.sum(qa * a1) + tl.sum(qb * b1)) * r1
        top = tl.maximum(top, l1)
        if N > 2:
            l2 = (tl.sum(qa * a2) + tl.sum(qb * b2)) * r2
            top = tl.maximum(top, l2)
        if N > 3:
            l3 = (tl.sum(qa * a3) + tl.sum(qb * b3)) * r3
            top = tl.maximum(top, l3)
        if N > 4:
            l4 = (tl.sum(qa * a4) + tl.sum(qb * b4)) * r4
            top = tl.maximum(top, l4)
        e0 = tl.exp(l0 - top)
        total = e0
        ya = (e0 * r0) * a0
        yb = (e0 * r0) * b0
        e1 = tl.exp(l1 - top)
        total += e1
        ya += (e1 * r1) * a1
        yb += (e1 * r1) * b1
        if N > 2:
            e2 = tl.exp(l2 - top)
            total += e2
            ya += (e2 * r2) * a2
            yb += (e2 * r2) * b2
        if N > 3:
            e3 = tl.exp(l3 - top)
            total += e3
            ya += (e3 * r3) * a3
            yb += (e3 * r3) * b3
        if N > 4:
            e4 = tl.exp(l4 - top)
            total += e4
            ya += (e4 * r4) * a4
            yb += (e4 * r4) * b4
        inv = 1.0 / total
        ya = ya * inv
        yb = yb * inv
        n = tl.rsqrt((tl.sum(ya * ya) + tl.sum(yb * yb)) * (1.0 / W) + neps)
        if j == 0:
            wa = tl.load(W0 + ca).to(tl.float32)
            wb = tl.load(W0 + cb).to(tl.float32)
        elif j == 1:
            wa = tl.load(W1 + ca).to(tl.float32)
            wb = tl.load(W1 + cb).to(tl.float32)
        else:
            wa = tl.load(W2 + ca).to(tl.float32)
            wb = tl.load(W2 + cb).to(tl.float32)
        tl.store(Out + j * size + ra, (ya * n * wa).to(tl.bfloat16))
        tl.store(Out + j * size + rb, (yb * n * wb).to(tl.bfloat16))


def _pdl():
    if INTERPRET:
        return False
    from sglang.kernels.jit.utils import is_arch_support_pdl
    return bool(is_arch_support_pdl())


def launch(sources, addend, queries, norms, warps=WARPS, pdl=None, exact=False):
    rows, width = sources[0].shape
    nq, n = queries.shape[0], len(sources)
    pdl = _pdl() if pdl is None else pdl
    out = torch.empty((nq, rows, width), dtype=torch.bfloat16, device=queries.device)
    if exact == 3:
        return arx.launch(sources, addend, queries, norms, EPS)
    axc.flush()
    x = list(sources) + [sources[-1]] * (MAX_SOURCES - n)
    w = [m.weight for m in norms]
    if exact:
        warps, c = EXACT[nq]
        ka = 2048 // c
        _arn2[(rows,)](*x[:5], sources[0] if addend is None else addend, queries, w[0], w[len(w) // 2], w[-1], out, EPS, norms[0].eps, rows * width,
                       n, nq, addend is not None, width, c, ka, (width - ka * c) // c, pdl, num_warps=warps, enable_fp_fusion=False, **({"launch_pdl": True} if pdl else {}))
        return out
    _arn[(rows,)](*x, sources[0] if addend is None else addend, queries, w[0], w[len(w) // 2], w[-1], out, EPS, norms[0].eps, rows * width,
                  n, nq, addend is not None, width, LANES, triton.next_power_of_2(triton.cdiv(width, LANES)), pdl, num_warps=warps,
                  enable_fp_fusion=False, **({"launch_pdl": True} if pdl else {}))
    return out


def _norms_fit(norms):
    return all(getattr(n, "pre_weight", 0) is None and isinstance(n.weight, torch.Tensor) and n.weight.shape == (WIDTH,) and n.weight.is_contiguous()
               and n.weight.dtype in (torch.float32, torch.bfloat16) and n.output_dtype is torch.bfloat16 and n.eps == norms[0].eps
               and n.weight.dtype == norms[0].weight.dtype for n in norms)


def _fit(sources, addend, queries, norms):
    s = sources[0]
    return (1 <= len(sources) <= MAX_SOURCES and queries is not None and queries.dtype is torch.float32 and queries.is_contiguous()
            and queries.shape[0] in (1, 3) and queries.shape[1] == WIDTH and len(norms) == queries.shape[0] and _norms_fit(norms)
            and all(x.dim() == 2 and x.shape == s.shape and x.shape[1] == WIDTH and x.dtype is torch.bfloat16 and x.is_contiguous()
                    and x.data_ptr() % 16 == 0 for x in (*sources, *(() if addend is None else (addend,)))))


def _serve(sources, addend, queries, norms):
    if queries is not None and queries.dim() == 1:
        queries = queries.view(1, -1)
    if not _fit(sources, addend, queries, norms):
        _S.declined += 1
        return None
    key = (band(sources[0].shape[0]), len(sources), queries.shape[0], addend is not None)
    arm = levlog.arm("ARN")
    if arm is False or (arm is None and key not in _S.take):
        levlog.count("ARN", False)
        return None
    try:
        out = launch(sources, addend, queries.contiguous(), norms, exact=_kind(_S.take.get(key, _S.best.get(key, 1))))
    except Exception as exc:
        say(f"a call fell back, {type(exc).__name__}: {str(exc)[:160]}")
        return None
    _S.served += 1
    _S.by[key] = _S.by.get(key, 0) + 1
    levlog.count("ARN", True)
    return out


def _kind(v):
    return 3 if v == 3 else v == 2


def band(rows):
    return next(i for i, (top, _) in enumerate(BANDS) if rows <= top)


def on(rows):
    return ARN_ON and _S.ok is True and (bool(_S.take) or levlog.AB_ON) and rows > 0


def _case(layer, rows, n, nq, add, device, exact=False):
    from sglang.kernels.ops.attention.inkling2_attn_res import attn_res
    gen = torch.Generator(device=device).manual_seed(44)
    src = [(torch.randn((rows, WIDTH), generator=gen, device=device)).to(torch.bfloat16) for _ in range(n + 1)]
    q = torch.randn((nq, WIDTH), generator=gen, device=device) * 0.02
    norms = (layer.mlp_norm,) * nq
    addend = src[n] if add else None
    def two():
        return [norm(x) for norm, x in zip(norms, attn_res(src[:n], addend, q, normalize_values=True))]
    return two, lambda: launch(src[:n], addend, q, norms, exact=exact)


def tune(layer, device, agree):
    cases = []
    for b, (_, rows) in enumerate(BANDS):
        for n, nq, add in LAYOUTS:
            cases.append(((b, n, nq, add), lambda r=rows, n=n, nq=nq, add=add: _case(layer, r, n, nq, add, device)))
            if b >= EXACT_FROM:
                cases.append(((b, n, nq, add, 2), lambda r=rows, n=n, nq=nq, add=add: _case(layer, r, n, nq, add, device, True)))
            cases.append(((b, n, nq, add, 3), lambda r=rows, n=n, nq=nq, add=add: _case(layer, r, n, nq, add, device, 3)))
    won, lines, totals = gbench.choose(cases, agree, device, lever="ARN")
    for key in totals:
        if len(key) == 4:
            keys = {1: key, 2: (*key, 2), 3: (*key, 3)}
            v = min((k for k in keys if keys[k] in totals), key=lambda k: totals[keys[k]][1])
            _S.best[key] = v
            if keys[v] in won:
                _S.take[key] = v
    for b, (_, rows) in enumerate(BANDS):
        head = f"({b}, "
        say(f"ARN timing at {rows} rows, (band, sources, queries, addend) stock/own us: " + " ".join(x for x in lines if x.startswith(head)))
    say(f"ARN takes {len(_S.take)} of {len(_S.best)} layouts, exact tiles in {sum(v == 2 for v in _S.take.values())}, ARX in {sum(v == 3 for v in _S.take.values())}" + "".join(f"; {x}" for x in lines if not x.startswith("(") or x.startswith("(failed")))


def attention(layer, state):
    if not state.blocks or not on(state.partial.shape[0]) or not state.attn_res.normalize_values:
        return None
    norms = (layer.attn_norm,) if layer.is_local else (layer.q_input_norm, layer.k_input_norm, layer.v_input_norm)
    return _serve([*state.blocks, state.partial], None, state.attn_res.scaled_query("attn", layer.layer_id), norms)


def mlp(layer, state, attention_output):
    if not on(attention_output.shape[0]) or not state.attn_res.normalize_values:
        return None
    if state.attn_res.is_block_boundary(layer.layer_id):
        sources, addend = [*state.blocks, state.partial, attention_output], None
    else:
        sources, addend = [*state.blocks, state.partial], attention_output
    return _serve(sources, addend, state.attn_res.scaled_query("mlp", layer.layer_id), (layer.mlp_norm,))


def check(layer, device):
    from sglang.kernels.ops.attention.inkling2_attn_res import attn_res
    if not ARN_ON:
        return False, "off"
    norm, worst = layer.mlp_norm, 0.0
    if not _norms_fit((norm,)):
        return False, "the layer's RMSNorm is not the one fused"
    gen = torch.Generator(device=device).manual_seed(39)
    rows = 264
    for n in sorted({x[0] for x in LAYOUTS}):
        src = [(torch.randn((rows, WIDTH), generator=gen, device=device)
                * torch.exp(torch.rand((rows, 1), generator=gen, device=device) * 4.787 - 0.693)).to(torch.bfloat16) for _ in range(n + 1)]
        for nq, add in ((1, True), (1, False), (3, False)):
            q = torch.randn((nq, WIDTH), generator=gen, device=device) * 0.02
            y = attn_res(src[:n], src[n] if add else None, q, normalize_values=True)
            want = torch.stack([norm(x) for x in y])
            for exact in (False, True, 3):
                if exact == 3 and arx._S.bad:
                    continue
                try:
                    got = launch(src[:n], src[n] if add else None, q, (norm,) * nq, exact=exact)
                except Exception as exc:
                    if exact != 3:
                        raise
                    arx.off(f"{n} sources, {nq} queries, addend {add}: {type(exc).__name__}: {str(exc)[:160]}")
                    continue
                rel = (got.float() - want.float()).norm(dim=-1) / want.float().norm(dim=-1).clamp_min(1e-12)
                err, mean = float(rel.max()), float(rel.mean())
                if exact == 3 and not (err <= TOL and mean <= MEAN_TOL):
                    arx.off(f"{n} sources, {nq} queries, addend {add}: row rel err {err:.2e}, mean {mean:.2e}")
                    continue
                if not (err <= TOL and mean <= MEAN_TOL):
                    return False, f"{n} sources, {nq} queries, addend {add}, exact {exact}: row rel err {err:.2e} > {TOL:g} or mean {mean:.2e} > {MEAN_TOL:g}"
                worst = max(worst, err)
            raw = src[-1 if add else n - 1].float()
            def fresh(exact):
                buf = torch.empty((rows, WIDTH), dtype=torch.bfloat16, device=device).normal_(generator=gen)
                norm(raw, out=buf)
                chain = list(src)
                chain[n if add else n - 1] = buf
                return launch(chain[:n], chain[n] if add else None, q, (norm,) * nq, exact=exact)
            chain = list(src)
            chain[n if add else n - 1] = norm(raw)
            for exact in (False, True, 3):
                if exact == 3 and arx._S.bad:
                    continue
                torch.cuda.synchronize(device)
                first = launch(chain[:n], chain[n] if add else None, q, (norm,) * nq, exact=exact)
                torch.cuda.synchronize(device)
                runs = [fresh(exact) for _ in range(REPEATS)]
                if exact == 3 and not all(torch.equal(r, first) for r in runs):
                    arx.off(f"{n} sources, {nq} queries, addend {add}: repeated calls differ")
                    continue
                if not all(torch.equal(r, first) for r in runs):
                    return False, f"{n} sources, {nq} queries, addend {add}, exact {exact}: repeated calls differ"
    arx.check(norm, device, EPS, TOL, MEAN_TOL)
    return True, f"worst row rel err vs stock {worst:.1e}"
