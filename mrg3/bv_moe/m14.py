import torch
import triton
import triton.language as tl

INTERPRET = False
_DECODE_ASM = tl.constexpr("""
{
.reg .b32 p, q, r, s0, s1, nz;
mov.b32 s0, {$9, $9};
mov.b32 s1, {$10, $10};
mov.b32 nz, 0x80008000;
and.b32 q, $8, 0x00070007;
shl.b32 q, q, 6;
and.b32 r, $8, 0x00080008;
shl.b32 r, r, 12;
or.b32 q, q, r;
fma.rn.bf16x2 q, q, s0, nz;
mov.b32 {$0, $4}, q;
shr.b32 p, $8, 4;
and.b32 q, p, 0x00070007;
shl.b32 q, q, 6;
and.b32 r, p, 0x00080008;
shl.b32 r, r, 12;
or.b32 q, q, r;
fma.rn.bf16x2 q, q, s0, nz;
mov.b32 {$1, $5}, q;
shr.b32 p, $8, 8;
and.b32 q, p, 0x00070007;
shl.b32 q, q, 6;
and.b32 r, p, 0x00080008;
shl.b32 r, r, 12;
or.b32 q, q, r;
fma.rn.bf16x2 q, q, s1, nz;
mov.b32 {$2, $6}, q;
shr.b32 p, $8, 12;
and.b32 q, p, 0x00070007;
shl.b32 q, q, 6;
and.b32 r, p, 0x00080008;
shl.b32 r, r, 12;
or.b32 q, q, r;
fma.rn.bf16x2 q, q, s1, nz;
mov.b32 {$3, $7}, q;
}
""")
CFG = ((1 << 62, (16, 1, 4, 4, 3)),)


@triton.jit
def _decode_word(word, s0, s1, INTERP: tl.constexpr):
    if INTERP:
        f0 = s0.to(tl.float32) * 1.1754943508222875e-38
        f1 = s1.to(tl.float32) * 1.1754943508222875e-38
        return (_nib_v(word, 0, f0), _nib_v(word, 1, f0), _nib_v(word, 2, f1), _nib_v(word, 3, f1),
                _nib_v(word, 4, f0), _nib_v(word, 5, f0), _nib_v(word, 6, f1), _nib_v(word, 7, f1))
    else:
        return tl.inline_asm_elementwise(
            _DECODE_ASM, "=h,=h,=h,=h,=h,=h,=h,=h,r,h,h", [word, s0, s1],
            dtype=(tl.bfloat16, tl.bfloat16, tl.bfloat16, tl.bfloat16, tl.bfloat16, tl.bfloat16, tl.bfloat16,
                   tl.bfloat16),
            is_pure=True, pack=1)


@triton.jit
def _nib_v(word, j: tl.constexpr, f):
    nib = (word >> (4 * j)) & 15
    e = (nib >> 1) & 3
    m = (nib & 1).to(tl.float32)
    mag = tl.where(e == 0, m * 0.5, tl.exp2((e - 1).to(tl.float32)) * (1.0 + 0.5 * m))
    val = tl.where((nib & 8) != 0, -mag, mag)
    return (val * f).to(tl.bfloat16)


@triton.jit
def _m14_gemm(X, Words, Scales, Out, Dst2Src, Offsets, XS, TOP_K: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
              BLOCK_M: tl.constexpr, NT_PER: tl.constexpr, KT_PER: tl.constexpr, INTERP: tl.constexpr,
              USE_PDL: tl.constexpr):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    e = tl.program_id(0)
    nb = tl.program_id(1)
    lo = tl.load(Offsets + e)
    count = tl.load(Offsets + e + 1) - lo
    KT: tl.constexpr = K // 16
    NTILES: tl.constexpr = N // 64
    BK: tl.constexpr = 16 * KT_PER
    BN: tl.constexpr = 64 * NT_PER
    kk = tl.arange(0, KT_PER)
    ntt = tl.arange(0, NT_PER)
    g = tl.arange(0, 8)
    t = tl.arange(0, 4)
    w = tl.arange(0, 4)
    nt = nb * NT_PER + ntt
    lane = g[:, None] * 4 + t[None, :]
    e64 = e.to(tl.int64)
    tiles0 = (e64 * KT + kk)[:, None] * NTILES + nt[None, :]
    w_ptrs0 = (Words + tiles0[:, :, None, None, None] * 128 + lane[None, None, :, :, None] * 4
               + w[None, None, None, None, :])
    s_ptrs0 = Scales + ((e64 * KT + kk)[:, None] * N + nt[None, :] * 64)[:, :, None] + tl.arange(0, 64)[None, None, :]
    W_STEP: tl.constexpr = KT_PER * NTILES * 128
    S_STEP: tl.constexpr = KT_PER * N
    for m0 in range(0, count, BLOCK_M):
        rows = m0 + tl.arange(0, BLOCK_M)
        live = rows < count
        src = tl.load(Dst2Src + lo + rows, live, other=0).to(tl.int64)
        xrow = src // TOP_K
        acc = tl.zeros((BLOCK_M, BN), tl.float32)
        x_ptrs = X + xrow[:, None] * XS + tl.arange(0, BK)[None, :]
        w_ptrs = w_ptrs0
        s_ptrs = s_ptrs0
        for kt0 in range(0, KT, KT_PER):
            x = tl.load(x_ptrs, live[:, None], other=0)
            words = tl.load(w_ptrs)
            sb = tl.reshape(tl.load(s_ptrs).to(tl.int32), (KT_PER, NT_PER, 8, 2, 2, 2))
            sb0, sb1 = tl.split(tl.permute(sb, (0, 1, 2, 3, 5, 4)))
            s0 = (tl.reshape(sb0, (KT_PER, NT_PER, 8, 4)) * 16 + 0x6F80).to(tl.int16).to(tl.bfloat16, bitcast=True)
            s1 = (tl.reshape(sb1, (KT_PER, NT_PER, 8, 4)) * 16 + 0x6F80).to(tl.int16).to(tl.bfloat16, bitcast=True)
            s0 = tl.broadcast_to(s0[:, :, :, None, :], (KT_PER, NT_PER, 8, 4, 4))
            s1 = tl.broadcast_to(s1[:, :, :, None, :], (KT_PER, NT_PER, 8, 4, 4))
            v0, v1, v2, v3, v4, v5, v6, v7 = _decode_word(words, s0, s1, INTERP)
            v = tl.join(tl.join(tl.join(v0, v1), tl.join(v2, v3)), tl.join(tl.join(v4, v5), tl.join(v6, v7)))
            v = tl.permute(v, (0, 5, 3, 7, 1, 4, 6, 2))
            v = tl.reshape(v, (BK, BN))
            if INTERP:
                acc = tl.dot(x.to(tl.float32), v.to(tl.float32), acc)
            else:
                acc = tl.dot(x, v, acc)
            x_ptrs += BK
            w_ptrs += W_STEP
            s_ptrs += S_STEP
        n = nb * BN + tl.arange(0, BN)
        if INTERP:
            bits = (acc * 256.0).to(tl.int32, bitcast=True)
            bits = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
            out = bits.to(tl.int16).to(tl.bfloat16, bitcast=True)
        else:
            out = (acc * 256.0).to(tl.bfloat16)
        tl.store(Out + src[:, None] * N + n[None, :], out, live[:, None])


def _cfg(rows):
    return next(c for top, c in CFG if rows <= top)


def gemm(xq, marlin, out_size, dst2src, offsets, top_k, pdl=False, cfg=None):
    weight, scales, _ = marlin
    rows, width = xq.shape
    out = torch.empty((rows * top_k, out_size), dtype=torch.bfloat16, device=xq.device)
    num_local = offsets.numel() - 1
    if rows == 0 or num_local <= 0:
        return out
    block_m, nt_per, kt_per, warps, stages = cfg or _cfg(rows * top_k)
    if out_size % (64 * nt_per) or width % (16 * kt_per) or xq.stride(1) != 1:
        raise ValueError(f"M14 shape: n {out_size}, k {width}, cfg {cfg}")
    grid = (num_local, out_size // (64 * nt_per))
    opts = {} if INTERPRET else dict(num_warps=warps, num_stages=stages)
    if pdl:
        opts["launch_pdl"] = True
    _m14_gemm[grid](xq, weight, scales.view(torch.uint8), out, dst2src, offsets, xq.stride(0), top_k, out_size, width,
                    block_m, nt_per, kt_per, INTERPRET, bool(pdl), **opts)
    return out


def supported(marlin, out_size, width):
    return marlin[2] is not None and out_size % 64 == 0 and width % 64 == 0
