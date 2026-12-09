import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _e2m1(code):
    e = (code >> 1) & 3
    m = (code & 1).to(tl.float32)
    normal = tl.exp2((e - 1).to(tl.float32)) * (1.0 + 0.5 * m)
    return tl.where(e == 0, 0.5 * m, normal)


@triton.jit
def _unpack_nvfp4(Words, Scales, Out, N: tl.constexpr, K: tl.constexpr, KT_PER: tl.constexpr,
                  USE_PDL: tl.constexpr = False):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    e = tl.program_id(0).to(tl.int64)
    kb = tl.program_id(1)
    nt = tl.program_id(2)
    KT: tl.constexpr = K // 16
    NTILES: tl.constexpr = N // 64
    kk = tl.arange(0, KT_PER)
    lane = tl.arange(0, 32)
    w = tl.arange(0, 4)
    j = tl.arange(0, 8)
    g = lane // 4
    kt = kb * KT_PER + kk
    base = (e * KT + kt) * NTILES + nt
    words = tl.load(Words + base[:, None, None] * 128 + lane[None, :, None] * 4 + w[None, None, :])
    nib = (words[:, :, :, None] >> (4 * j[None, None, None, :])) & 15
    e2 = (nib >> 1) & 3
    m1 = nib & 1
    bits = tl.where(e2 == 0, m1 * 0x3F000000, ((e2 + 126) << 23) | (m1 << 22)) | ((nib & 8) << 28)
    val = bits.to(tl.float32, bitcast=True)
    h = (j >> 1) & 1
    byte = (8 * g[None, :, None, None] + 4 * (w[None, None, :, None] >> 1) + (w[None, None, :, None] & 1)
            + 2 * h[None, None, None, :])
    sbyte = tl.load(Scales + ((e * KT + kt) * N + nt * 64)[:, None, None, None] + byte).to(tl.int32)
    sbits = (0x6F80 + 16 * sbyte) << 16
    scale = sbits.to(tl.float32, bitcast=True) * 3.009265538105056e-36
    v = (val * scale).to(tl.bfloat16)
    v = tl.reshape(v, (KT_PER, 8, 4, 4, 2, 2, 2))
    v = tl.permute(v, (3, 5, 1, 0, 6, 2, 4))
    v = tl.reshape(v, (64, 16 * KT_PER))
    n = nt * 64 + tl.arange(0, 64)
    k = kb * (16 * KT_PER) + tl.arange(0, 16 * KT_PER)
    tl.store(Out + e * N * K + n[:, None] * K + k[None, :], v)


UNPACK_CFG = (2, 1)


def _launch(pdl):
    return {"launch_pdl": True} if pdl else {}


def unpack_nvfp4(marlin_weight, marlin_scales, n, k, out, cfg=None, pdl=False):
    experts = out.shape[0]
    kt_per, warps = cfg or UNPACK_CFG
    while (k // 16) % kt_per:
        kt_per //= 2
    grid = (experts, (k // 16) // kt_per, n // 64)
    _unpack_nvfp4[grid](marlin_weight, marlin_scales.view(torch.uint8), out, n, k, kt_per, bool(pdl), num_warps=warps,
                        **_launch(pdl))
    return out


@triton.jit
def _unpack_mxfp8(Words, Scales, Out, N: tl.constexpr, K: tl.constexpr, KT_PER: tl.constexpr,
                  USE_PDL: tl.constexpr = False):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    e = tl.program_id(0).to(tl.int64)
    kb = tl.program_id(1)
    nt = tl.program_id(2)
    KT: tl.constexpr = K // 16
    NTILES: tl.constexpr = N // 64
    kk = tl.arange(0, KT_PER)
    lane = tl.arange(0, 32)
    w = tl.arange(0, 4)
    h = tl.arange(0, 2)
    b = tl.arange(0, 4)
    g = lane // 4
    kt = kb * KT_PER + kk
    base = (e * KT + kt) * NTILES + nt
    words = tl.load(Words + base[:, None, None, None] * 256 + lane[None, :, None, None] * 8
                    + 2 * w[None, None, :, None] + h[None, None, None, :])
    byte = ((words[:, :, :, :, None] >> (8 * b[None, None, None, None, :])) & 255).to(tl.uint8)
    val = byte.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    sidx = (((e * (KT // 2) + kt // 2) * N + nt * 64)[:, None, None, None] + 8 * g[None, :, None, None]
            + 2 * w[None, None, :, None] + h[None, None, None, :])
    sval = tl.load(Scales + sidx).to(tl.float32) * 7.52316384526264e-37
    v = (val * sval[:, :, :, :, None]).to(tl.bfloat16)
    v = tl.reshape(v, (KT_PER, 8, 4, 4, 2, 2, 2))
    v = tl.permute(v, (3, 4, 1, 0, 6, 2, 5))
    v = tl.reshape(v, (64, 16 * KT_PER))
    n = nt * 64 + tl.arange(0, 64)
    k = kb * (16 * KT_PER) + tl.arange(0, 16 * KT_PER)
    tl.store(Out + e * N * K + n[:, None] * K + k[None, :], v)


def unpack_mxfp8(marlin_weight, marlin_scales, n, k, out, cfg=None, pdl=False):
    experts = out.shape[0]
    kt_per, warps = cfg or UNPACK_CFG
    kt_per = max(2, kt_per)
    while (k // 16) % kt_per:
        kt_per //= 2
    grid = (experts, (k // 16) // kt_per, n // 64)
    _unpack_mxfp8[grid](marlin_weight, marlin_scales, out, n, k, kt_per, bool(pdl), num_warps=warps, **_launch(pdl))
    return out


@triton.jit
def _local_key(Ids, Key, start, E: tl.constexpr, n, BLOCK: tl.constexpr, USE_PDL: tl.constexpr = False):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    ids = tl.load(Ids + i, m, other=0)
    tl.store(Key + i, ((ids - start + E) % E).to(tl.int16), m)


def local_first_order(flat_ids, start, num_global, pdl=False):
    n = flat_ids.numel()
    key = torch.empty(n, dtype=torch.int16, device=flat_ids.device)
    _local_key[(triton.cdiv(n, 1024),)](flat_ids, key, start, num_global, n, 1024, bool(pdl), **_launch(pdl))
    sorted_key, perm = torch.sort(key, stable=True)
    return sorted_key, perm


@triton.jit
def _row_scale(XAmax, WAmax, WDenominator, expert, amax_row):
    denominator = 1536.0 * tl.load(WDenominator)
    return (tl.load(XAmax + amax_row) * tl.load(WAmax + expert)) * libdevice.rcp_rn(denominator)


@triton.jit
def _sorted_source_partial(X, Inv, Ids, XAmax, WAmax, WDenominator, Y, start, num_local,
                           TOP_K: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr, USE_PDL: tl.constexpr = False):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    token = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < N
    total = tl.zeros((BLOCK,), tl.float32)
    for kk in tl.static_range(TOP_K):
        src = token * TOP_K + kk
        expert = tl.load(Ids + src) - start
        if (expert >= 0) & (expert < num_local):
            row = tl.load(Inv + src).to(tl.int64)
            x = tl.load(X + row * N + cols, mask, other=0)
            if XAmax is not None:
                scale = _row_scale(XAmax, WAmax, WDenominator, expert, row)
                x = (x * scale).to(tl.bfloat16)
            total += x.to(tl.float32)
    tl.store(Y + token * N + cols, total, mask)


def sorted_source_partial(down_sorted, inv, flat_ids, scales, start, num_local, top_k, out, pdl=False):
    tokens = out.shape[0]
    if out.numel():
        _sorted_source_partial[(tokens, triton.cdiv(out.shape[1], 1024))](
            down_sorted, inv, flat_ids, *scales, out, start, num_local, top_k, out.shape[1], 1024, bool(pdl),
            enable_fp_fusion=False, **_launch(pdl))
    return out


@triton.jit
def _gather_local_rows(X, Src, Y, Rows, K: tl.constexpr, BLOCK_K: tl.constexpr, USE_PDL: tl.constexpr = False):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    r = tl.program_id(0).to(tl.int64)
    if r >= tl.load(Rows):
        return
    src = tl.load(Src + r).to(tl.int64)
    for k0 in tl.static_range(0, K, BLOCK_K):
        cols = k0 + tl.arange(0, BLOCK_K)
        m = cols < K
        tl.store(Y + r * K + cols, tl.load(X + src * K + cols, m), m)


def gather_local_rows(x, src, rows_dev, out, pdl=False):
    n, k = out.shape
    if n:
        _gather_local_rows[(n,)](x, src, out, rows_dev, k, 1024, bool(pdl), num_warps=4, **_launch(pdl))
    return out


@triton.jit
def _sorted_meta(Perm, Flat, Gam, XAmax, Src, IdsS, GamS, XAmaxS, Inv, n, TOP_K: tl.constexpr,
                 HAS_AMAX: tl.constexpr, BLOCK: tl.constexpr, USE_PDL: tl.constexpr = False):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = r < n
    p = tl.load(Perm + r, live, other=0)
    src = p // TOP_K
    tl.store(Src + r, src, live)
    tl.store(IdsS + r, tl.load(Flat + p, live, other=0), live)
    tl.store(GamS + r, tl.load(Gam + p, live, other=0), live)
    if HAS_AMAX:
        tl.store(XAmaxS + r, tl.load(XAmax + src, live, other=0), live)
    tl.store(Inv + p, r.to(tl.int64), live)


def sorted_meta(perm, flat, gam, x_amax, top_k, pdl=False):
    n = perm.numel()
    src = torch.empty_like(perm)
    ids_s = torch.empty_like(flat)
    gam_s = torch.empty_like(gam)
    inv = torch.empty_like(perm)
    xamax_s = torch.empty(n, dtype=x_amax.dtype, device=x_amax.device) if x_amax is not None else None
    if n:
        block = 1024
        _sorted_meta[(triton.cdiv(n, block),)](
            perm, flat, gam, x_amax if x_amax is not None else perm, src, ids_s, gam_s,
            xamax_s if xamax_s is not None else perm, inv, n, top_k, x_amax is not None, block, bool(pdl),
            num_warps=4, **_launch(pdl))
    return src, ids_s, gam_s, xamax_s, inv
