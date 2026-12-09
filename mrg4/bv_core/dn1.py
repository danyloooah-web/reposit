import torch
import triton
import triton.language as tl
from bv_core import a6, arx, gbench, levlog
from bv_core import mxa
from bv_core.a6 import _bf16, _bf16_in

DN1_ON = True
MIN_ROWS = 1536
SIZES = (1536, 2048, 4096, 8192, 16384, 24576, 31744)
LAYOUTS = ((2, False, 3), (3, False, 3), (4, False, 3), (3, False, 1), (4, False, 1), (3, True, 1), (4, True, 1))
MIN_GAIN, REPEATS, TOL, MEAN_TOL = 1.02, 4, 6e-3, 1e-4
WIDTH, RANK = a6.WIDTH, a6.RANK
EPS = 1e-6
INTERPRET = False


class _S:
    ok = None
    why = ""
    take = {}
    last = None
    served = 0
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_dn1] {msg}", flush=True)


@triton.jit(do_not_specialize=["T"])
def _down1(Dest, Rs, Down, P, T, NUM: tl.constexpr, W: tl.constexpr, R: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, STAGES: tl.constexpr, USE_PDL: tl.constexpr, INTERP: tl.constexpr):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    rank = tl.arange(0, R)
    ks = tl.arange(0, BLOCK_K)
    ok = rows < T
    x_rows = rows[:, None].to(tl.int64) * W
    rd = tl.load(Rs + rows, ok, other=0.0)[:, None]
    a0 = tl.zeros((BLOCK_M, R), tl.float32)
    a1 = tl.zeros((BLOCK_M, R), tl.float32)
    a2 = tl.zeros((BLOCK_M, R), tl.float32)
    for i in tl.range(0, W // BLOCK_K, num_stages=STAGES):
        k0 = (W // BLOCK_K - 1 - i) * BLOCK_K
        x = tl.load(Dest + x_rows + (k0 + ks)[None, :], ok[:, None], other=0.0)
        xb = _bf16(x * rd, INTERP)
        w = Down + rank[None, :] * (2 * W) + (k0 + ks)[:, None]
        a0 = tl.dot(xb, _bf16_in(tl.load(w), INTERP), a0)
        if NUM == 3:
            a1 = tl.dot(xb, _bf16_in(tl.load(w + R * 2 * W), INTERP), a1)
            a2 = tl.dot(xb, _bf16_in(tl.load(w + 2 * R * 2 * W), INTERP), a2)
    at = rows[:, None].to(tl.int64) * R + rank[None, :]
    tl.store(P + at, a0, ok[:, None])
    if NUM == 3:
        tl.store(P + 2 * T.to(tl.int64) * R + at, a1, ok[:, None])
        tl.store(P + 4 * T.to(tl.int64) * R + at, a2, ok[:, None])


def how(rows, num):
    big = mxa.dn1_how(rows, num)
    if big is not None:
        return big
    return (32, 64, 4, 2) if rows > 12288 else (16, 64, 4, 3)


def down(d, rs, weights, p, pdl):
    m, k, w, st = how(d.shape[0], weights.shape[0])
    _down1[(triton.cdiv(d.shape[0], m),)](d, rs, weights, p, d.shape[0], weights.shape[0], WIDTH, RANK, m, k, st, pdl, INTERPRET, num_warps=w, enable_fp_fusion=True, **({"launch_pdl": True} if pdl else {}))


def dest(sources, addend, query):
    return arx.dest(sources, addend, query, EPS)


def fits(sources, addend, query):
    s = sources[0]
    return (len(sources) in (2, 3, 4) and query.dtype is torch.float32 and tuple(query.shape) == (1, WIDTH) and query.is_contiguous()
            and all(x.dim() == 2 and x.shape == s.shape and x.shape[1] == WIDTH and x.dtype is torch.bfloat16 and x.is_contiguous() and x.data_ptr() % 16 == 0 for x in (*sources, *(() if addend is None else (addend,)))))


def near(rows):
    return min(SIZES, key=lambda s: abs(s - rows))


def _make(sources, addend, query, num):
    rows = sources[0].shape[0]
    arm = levlog.arm("DN1")
    key = (near(rows), len(sources), addend is not None, num)
    serve = _S.ok is True and rows >= MIN_ROWS and key[1:] in LAYOUTS and fits(sources, addend, query) and (arm is True or (arm is None and _S.take.get(key, False)))
    levlog.count("DN1", serve)
    if not serve:
        return None
    try:
        d, rs = dest(sources, addend, query)
    except Exception as exc:
        say(f"a call fell back, {type(exc).__name__}: {str(exc)[:160]}")
        return None
    _S.last = (d.data_ptr(), rows, rs)
    _S.served += 1
    return d


def attention(layer, state):
    if not DN1_ON or _S.ok is not True or not getattr(layer, "is_local", False) or not state.blocks or not state.attn_res.normalize_values:
        return None
    q = state.attn_res.scaled_query("attn", layer.layer_id)
    d = None if q is None else _make([x.contiguous() for x in (*state.blocks, state.partial)], None, q.view(1, -1).contiguous(), 3)
    return None if d is None else (d,)


def mlp(layer, state, attention_output):
    if not DN1_ON or _S.ok is not True or not state.blocks or not state.attn_res.normalize_values:
        return None
    if state.attn_res.is_block_boundary(layer.layer_id):
        sources, addend = [*state.blocks, state.partial, attention_output], None
    else:
        sources, addend = [*state.blocks, state.partial], attention_output.contiguous()
    q = state.attn_res.scaled_query("mlp", layer.layer_id)
    return None if q is None else _make([x.contiguous() for x in sources], addend, q.view(1, -1).contiguous(), 1)


def clear():
    _S.last = None


def take_down(d, ds, weights, p, pdl):
    last, _S.last = _S.last, None
    num = weights.shape[0]
    if last is None or last[0] != d.data_ptr() or last[1] != d.shape[0] or (ds != 0 and num != 1) or num not in (1, 3) or p.shape[2] != 1:
        return False
    down(d, last[2], weights, p, pdl)
    return True


def _rows(g, device, n, rows):
    return [(torch.randn((rows, WIDTH), generator=g, device=device) * torch.exp(torch.rand((rows, 1), generator=g, device=device) * 4.787 - 0.693)).to(torch.bfloat16) for _ in range(n)]


def _case(weights, layout, rows, device, seed):
    n, add, num = layout
    g = torch.Generator(device=device).manual_seed(1010 + seed + rows)
    src, blocks = _rows(g, device, n + 1, rows), _rows(g, device, 2, rows)
    part = slice(0, 3) if num == 3 else slice(3, 4)
    q = torch.randn((4, WIDTH), generator=g, device=device) * 0.02
    return src[:n], (src[n] if add else None), q[:1].contiguous(), blocks, q[1: 1 + num].contiguous(), tuple(w[part] for w in weights)


def _chain(case, num, fast, p=None):
    from bv_core import lpn
    from sglang.kernels.ops.attention.inkling2_attn_res import attn_res
    src, addend, q, blocks, queries, (dn, gain, forget) = case
    rows, pdl = src[0].shape[0], lpn._pdl()
    p, ss, coef = a6.buffers(num, 1, rows, q.device)
    a6.side(blocks, queries, dn, p, ss, coef, 1, pdl)
    if fast:
        d, rs = dest(src, addend, q)
        down(d, rs, dn, p, pdl)
    else:
        d = attn_res(src, addend, q, normalize_values=True)[0]
        lpn._dest_down(d, 0, dn, p, ss, rows, lpn._cfg(lpn.A3_CFG, rows), pdl)
    return (a6.mix3 if num == 3 else a6.mix)(d, 0, blocks, gain, forget, p, ss, coef, 1, pdl)


def check(weights):
    from bv_core import lpn
    from sglang.kernels.ops.attention.inkling2_attn_res import attn_res
    device, worst, means, today = weights[0].device, 0.0, 0.0, 0.0
    for rows in (1536 + 24, 8192 - 8, 16384 + 24):
        for layout in LAYOUTS:
            case, num = _case(weights, layout, rows, device, 0), layout[2]
            src, addend, q, blocks, queries, w = case
            y = attn_res(src, addend, q, normalize_values=True)[0]
            m = attn_res(blocks, None, queries, normalize_values=True)
            want = lpn._loop().message_controllers((y,) * num, tuple(m), *w)
            got = _chain(case, num, True)
            if not bool(torch.isfinite(got).all()):
                return False, f"{rows} rows, {layout}: non-finite"
            for _ in range(REPEATS):
                torch.empty_like(got).fill_(float("nan"))
                if not torch.equal(_chain(case, num, True).view(torch.int32), got.view(torch.int32)):
                    return False, f"{rows} rows, {layout}: repeated chains differ"
            e, a = lpn._row_error(got, want), lpn._row_mean(got, want)
            worst, means, today = max(worst, e), max(means, a), max(today, lpn._row_mean(_chain(case, num, False), want))
            if not (e <= TOL and a <= MEAN_TOL):
                return False, f"{rows} rows, {layout}: row rel err {e:.2e} > {TOL:g} or mean {a:.2e} > {MEAN_TOL:g}"
            del case, src, y, m, want, got
    return True, f"row rel err vs stock worst {worst:.2e}, mean {means:.2e} (A6's kernels {today:.2e})"


def _timed(weights, layout, rows, device):
    from bv_core import lpn
    from sglang.kernels.ops.attention.inkling2_attn_res import attn_res
    src, addend, q, blocks, queries, (dn, _, _) = _case(weights, layout, rows, device, 1)
    p, ss, coef = a6.buffers(layout[2], 1, rows, device)
    c, pdl = lpn._cfg(lpn.A3_CFG, rows), lpn._pdl()
    def old():
        lpn._dest_down(attn_res(src, addend, q, normalize_values=True)[0], 0, dn, p, ss, rows, c, pdl)
    def new():
        d, rs = dest(src, addend, q)
        down(d, rs, dn, p, pdl)
    return old, new


def prepare(weights, agree):
    from bv_core import ovl
    mxa.prepare(weights, agree)
    ok, why, device = False, "off" if not DN1_ON else "A6 off", weights[0].device
    if DN1_ON and a6._S.ok and not arx._S.bad:
        try:
            ok, why = check(weights)
        except Exception as exc:
            ok, why = False, f"{type(exc).__name__}: {str(exc)[:240]}"
    ok, why = ovl.agreed(ok, why, agree, device)
    if ok:
        cases = [((size, *layout), lambda s=size, l=layout: _timed(weights, l, s, device)) for size in SIZES for layout in LAYOUTS]
        _S.take, lines, _ = gbench.choose(cases, agree, device, min_gain=MIN_GAIN, lever="DN1")
        why += "; (rows, sources, addend, controllers) today/own us: " + " ".join(lines)
        ok = bool(_S.take) or levlog.AB_ON
    _S.ok, _S.why = ok, why
    levlog.line("DN1", "verdict", ok=bool(ok and _S.take), why=why)
    say(f"DN1 {'ON' if ok and _S.take else 'OFF (A6 reads the destination twice)'}: {why}")


def status():
    return f"on {_S.ok} ({_S.why[:120]}); layouts {len(_S.take)}, calls {_S.served}"
