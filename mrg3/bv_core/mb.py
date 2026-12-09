import torch
import triton
import triton.language as tl

MB_ON = True
MB_MAX = 576
WIDTH, QUERIES = 2304, 4
BLOCK_COUNTS = (2, 3)
EPS = 1e-6
TOL = 2e-5
NTOL = 1e-3
REPEATS = 12
INTERPRET = False


class _S:
    ok = None
    why = ""
    bank = None
    out = None
    normed = None
    pairs = False
    batches = 0
    used = 0
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_mb] {msg}", flush=True)


@triton.jit(do_not_specialize=["T", "eps"])
def _messages(X0, X1, X2, Q, Out, Normed, T, eps, W: tl.constexpr, NQ: tl.constexpr, C: tl.constexpr, N3: tl.constexpr, NORM: tl.constexpr, USE_PDL: tl.constexpr):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    row = tl.program_id(0).to(tl.int64)
    q0 = tl.program_id(1) * NQ
    qs = q0 + tl.arange(0, NQ)
    cols = tl.arange(0, C)
    n0 = tl.zeros((C,), tl.float32)
    n1 = tl.zeros((C,), tl.float32)
    n2 = tl.zeros((C,), tl.float32)
    k01 = tl.zeros((C,), tl.float32)
    k02 = tl.zeros((C,), tl.float32)
    k12 = tl.zeros((C,), tl.float32)
    s0 = tl.zeros((NQ, C), tl.float32)
    s1 = tl.zeros((NQ, C), tl.float32)
    s2 = tl.zeros((NQ, C), tl.float32)
    for c in range(0, W, C):
        x0 = tl.load(X0 + row * W + c + cols).to(tl.float32)
        x1 = tl.load(X1 + row * W + c + cols).to(tl.float32)
        q = tl.load(Q + qs[:, None] * W + c + cols[None, :])
        n0 += x0 * x0
        n1 += x1 * x1
        s0 += q * x0[None, :]
        s1 += q * x1[None, :]
        if NORM:
            k01 += x0 * x1
        if N3:
            x2 = tl.load(X2 + row * W + c + cols).to(tl.float32)
            n2 += x2 * x2
            s2 += q * x2[None, :]
            if NORM:
                k02 += x0 * x2
                k12 += x1 * x2
    r0 = tl.rsqrt(tl.sum(n0, axis=0) * (1.0 / W) + eps)
    r1 = tl.rsqrt(tl.sum(n1, axis=0) * (1.0 / W) + eps)
    r2 = tl.rsqrt(tl.sum(n2, axis=0) * (1.0 / W) + eps) if N3 else 0.0
    l0 = tl.sum(s0, axis=1) * r0
    l1 = tl.sum(s1, axis=1) * r1
    top = tl.maximum(l0, l1)
    if N3:
        l2 = tl.sum(s2, axis=1) * r2
        top = tl.maximum(top, l2)
    e0 = tl.exp(l0 - top)
    e1 = tl.exp(l1 - top)
    total = e0 + e1
    if N3:
        e2 = tl.exp(l2 - top)
        total += e2
    inv = 1.0 / total
    w0 = (e0 * r0 * inv)[:, None]
    w1 = (e1 * r1 * inv)[:, None]
    if N3:
        w2 = (e2 * r2 * inv)[:, None]
    if NORM:
        ss = (w0 * w0) * tl.sum(n0, axis=0) + (w1 * w1) * tl.sum(n1, axis=0) + (2.0 * w0 * w1) * tl.sum(k01, axis=0)
        if N3:
            ss += (w2 * w2) * tl.sum(n2, axis=0) + (2.0 * w0 * w2) * tl.sum(k02, axis=0) + (2.0 * w1 * w2) * tl.sum(k12, axis=0)
        rm = tl.rsqrt(tl.maximum(ss, 0.0) * (1.0 / W) + eps)
    for c in range(0, W, C):
        x0 = tl.load(X0 + row * W + c + cols).to(tl.float32)
        x1 = tl.load(X1 + row * W + c + cols).to(tl.float32)
        out = w0 * x0[None, :] + w1 * x1[None, :]
        if N3:
            x2 = tl.load(X2 + row * W + c + cols).to(tl.float32)
            out += w2 * x2[None, :]
        tl.store(Out + (qs[:, None].to(tl.int64) * T + row) * W + c + cols[None, :], out)
        if NORM:
            tl.store(Normed + (qs[:, None].to(tl.int64) * T + row) * (2 * W) + W + c + cols[None, :], (out * rm).to(tl.bfloat16))


def _pdl():
    if INTERPRET:
        return False
    from sglang.kernels.jit.utils import is_arch_support_pdl
    return bool(is_arch_support_pdl())


def batch(blocks, queries, warps=8, normed=False):
    rows, width = blocks[0].shape
    n, pdl = queries.shape[0], _pdl()
    out = torch.empty((n, rows, width), dtype=torch.float32, device=queries.device)
    nq = 8 if n % 8 == 0 else 4
    pair = torch.empty((n, rows, 2 * width), dtype=torch.bfloat16, device=queries.device) if normed else out
    _messages[(rows, n // nq)](blocks[0], blocks[1], blocks[-1], queries, out, pair, rows, EPS, width, nq, 128, len(blocks) == 3, bool(normed), pdl, num_warps=warps, enable_fp_fusion=False,
                               **({"launch_pdl": True} if pdl else {}))
    return (out, pair) if normed else out


def _fits(bank, rows):
    b, q = bank.blocks, bank.scaled_queries
    return (0 < rows <= MB_MAX and len(b) in BLOCK_COUNTS and all(x.dtype == torch.bfloat16 and x.is_contiguous() and x.shape == (rows, WIDTH) for x in b)
            and q.dim() == 3 and q.shape[1:] == (QUERIES, WIDTH) and q.dtype == torch.float32 and q.is_contiguous() and q.shape[0] % 2 == 0)


def serves(bank, rows):
    return MB_ON and _S.ok is True and _fits(bank, rows)


def _ensure(bank, rows):
    if _S.bank is not bank:
        q = bank.scaled_queries
        got = batch(bank.blocks, q.view(-1, WIDTH), normed=True) if _S.pairs else (batch(bank.blocks, q.view(-1, WIDTH)), None)
        _S.out = got[0].view(q.shape[0], QUERIES, rows, WIDTH)
        _S.normed = None if got[1] is None else got[1].view(q.shape[0], QUERIES, rows, 2 * WIDTH)
        _S.bank = bank
        _S.batches += 1


def _drop():
    _S.bank = _S.out = _S.normed = None


def pair(bank, index, side, rows, last):
    if not (_S.pairs and serves(bank, rows)):
        return None
    _ensure(bank, rows)
    if _S.normed is None:
        return None
    out, normed = _S.out[index, side], _S.normed[index, side]
    _S.used += 1
    if last:
        _drop()
    return out, normed


def messages(bank, index, side, rows, last):
    if not (MB_ON and _S.ok is True and _fits(bank, rows)):
        if _S.bank is not None:
            _drop()
        return None
    _ensure(bank, rows)
    out = _S.out[index, side]
    _S.used += 1
    if last:
        _drop()
    return tuple(out.unbind(0))


def check(queries):
    from sglang.kernels.ops.attention.inkling2_attn_res import attn_res
    device, flat = queries.device, queries.reshape(-1, WIDTH).contiguous()
    gen = torch.Generator(device=device).manual_seed(32)
    worst = worst_n = 0.0
    rel = lambda a, b: float(((a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-12)).max())
    def poisoned(blocks, normed, rows):
        x = [torch.empty(s, dtype=t, device=device).normal_(generator=gen) for s, t in (((flat.shape[0], rows, WIDTH), torch.float32), ((flat.shape[0], rows, 2 * WIDTH), torch.bfloat16))]
        del x
        return batch(blocks, flat, normed=normed)
    for rows, count in ((1, 2), (8, 2), (64, 2), (64, 3), (256, 2), (448, 2)):
        blocks = [(torch.randn((rows, WIDTH), generator=gen, device=device)
                   * torch.exp(torch.rand((rows, 1), generator=gen, device=device) * 4.787 - 0.693)).to(torch.bfloat16) for _ in range(count)]
        blocks[-1] = (blocks[-1].float() + 0.5 * blocks[0].float()).to(torch.bfloat16)
        plain, (got, pair) = poisoned(blocks, False, rows), poisoned(blocks, True, rows)
        if not torch.equal(plain, got):
            return False, f"{rows} rows: the messages change with the normalized rows"
        for i in range(0, queries.shape[0]):
            want = torch.stack(attn_res(blocks, None, queries[i, 0:3].contiguous(), normalize_values=True)
                               + attn_res(blocks, None, queries[i, 3:4].contiguous(), normalize_values=True))
            at = slice(i * QUERIES, (i + 1) * QUERIES)
            worst = max(worst, rel(got[at], want))
            exact = (want * torch.rsqrt(want.pow(2).mean(dim=-1, keepdim=True) + EPS)).to(torch.bfloat16).float()
            worst_n = max(worst_n, rel(pair[at, :, WIDTH:].float(), exact))
        for _ in range(0, REPEATS, 4):
            for out, half in [poisoned(blocks, True, rows) for _ in range(4)]:
                if not (torch.equal(out, got) and torch.equal(half[:, :, WIDTH:], pair[:, :, WIDTH:])):
                    return False, f"{rows} rows, {count} blocks: repeated batches differ"
    return worst <= TOL and worst_n <= NTOL, f"worst row rel err vs stock {worst:.1e} (tol {TOL:g}), normalized rows {worst_n:.1e} (tol {NTOL:g}); {REPEATS} repeats bit-identical"
