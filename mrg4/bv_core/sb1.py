import torch
import triton
import triton.language as tl

SB1_BLOCK_R = 16
SB1_WARPS = 4


@triton.jit
def _placement(rows, Cu, SeqK, n_seq, B_P2: tl.constexpr, E: tl.constexpr):
    b = tl.arange(0, B_P2)
    nxt = tl.load(Cu + 1 + b, mask=b < n_seq, other=2147483647)
    seq = tl.sum((nxt[None, :] <= rows[:, None]).to(tl.int32), 1)
    seq = tl.minimum(seq, n_seq - 1)
    bos = tl.load(Cu + seq)
    qlen = tl.load(Cu + seq + 1) - bos
    seqlen = tl.load(SeqK + seq)
    j = rows - bos
    m = j // 128
    n_right = j + 1 + seqlen - qlen
    vals = tl.minimum(n_right, E)
    n_block_max = tl.minimum((seqlen + 127) // 128, ((m + 1) * 128 + seqlen - qlen + 127) // 128)
    tiles: tl.constexpr = (E + 256) // 128
    right = tl.where(vals > 0,
                     tl.maximum(tiles - (n_block_max - (n_right - 1) // 128), 0) * 128 + (n_right - 1) % 128 + 1, 0)
    left = tl.maximum(right - vals, 0)
    return right, left


@triton.jit
def _fill(Out, rows, valid, h, right, left, so0, so1, LEFT_PAD: tl.constexpr, E: tl.constexpr):
    tiles: tl.constexpr = (E + 256) // 128
    for t in tl.range(0, tiles):
        col = t * 128 + tl.arange(0, 128)
        fill = tl.where(col[None, :] >= right[:, None], float("-inf"), LEFT_PAD)
        m = valid[:, None] & ((col[None, :] >= right[:, None]) | (col[None, :] < left[:, None]))
        tl.store(Out + rows[:, None].to(tl.int64) * so0 + h * so1 + col[None, :],
                 (tl.zeros((rows.shape[0], 128), tl.float32) + fill).to(Out.dtype.element_ty), m)


@triton.jit
def _proj_sheared_kernel(R, Proj, Out, Cu, SeqK, n_seq, total, sr0, sr1, so0, so1,
                         D: tl.constexpr, E: tl.constexpr, B_P2: tl.constexpr, BLOCK_R: tl.constexpr,
                         LEFT_PAD: tl.constexpr):
    h = tl.program_id(1)
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    valid = rows < total
    right, left = _placement(rows, Cu, SeqK, n_seq, B_P2, E)
    d = tl.arange(0, D)
    r = tl.load(R + rows[:, None].to(tl.int64) * sr0 + h * sr1 + d[None, :], valid[:, None], other=0)
    for c in tl.range(0, E // 128):
        ext = c * 128 + tl.arange(0, 128)
        p = tl.load(Proj + d[:, None] * E + ext[None, :])
        rel = tl.dot(r, p).to(Out.dtype.element_ty)
        col = right[:, None] - 1 - ext[None, :]
        tl.store(Out + rows[:, None].to(tl.int64) * so0 + h * so1 + col, rel, valid[:, None] & (col >= left[:, None]))
    _fill(Out, rows, valid, h, right, left, so0, so1, LEFT_PAD, E)


@triton.jit
def _shear_only_kernel(Rel, Out, Cu, SeqK, n_seq, total, s0, s1, so0, so1,
                       E: tl.constexpr, B_P2: tl.constexpr, BLOCK_R: tl.constexpr, LEFT_PAD: tl.constexpr):
    h = tl.program_id(1)
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    valid = rows < total
    right, left = _placement(rows, Cu, SeqK, n_seq, B_P2, E)
    for c in tl.range(0, E // 128):
        ext = c * 128 + tl.arange(0, 128)
        v = tl.load(Rel + rows[:, None].to(tl.int64) * s0 + h * s1 + ext[None, :], valid[:, None], other=0)
        col = right[:, None] - 1 - ext[None, :]
        tl.store(Out + rows[:, None].to(tl.int64) * so0 + h * so1 + col, v, valid[:, None] & (col >= left[:, None]))
    _fill(Out, rows, valid, h, right, left, so0, so1, LEFT_PAD, E)


def _out(total, heads, extent, dtype, device, out=None):
    shape = (triton.cdiv(total, 128) * 128, heads, extent + 256)
    if out is None:
        return torch.empty(shape, dtype=dtype, device=device)
    assert tuple(out.shape) == shape and out.is_contiguous()
    return out


def proj_sheared(r, proj, cu_seqlens_q, seqlens_k, local, out=None, block_r=None, warps=None):
    t, h, d = r.shape
    e = proj.shape[1]
    assert r.stride(2) == 1 and proj.is_contiguous() and e % 128 == 0
    out = _out(t, h, e, r.dtype, r.device, out)
    n_seq = seqlens_k.shape[0]
    block_r = block_r or SB1_BLOCK_R
    _proj_sheared_kernel[(triton.cdiv(t, block_r), h)](
        r, proj, out, cu_seqlens_q, seqlens_k, n_seq, t, r.stride(0), r.stride(1), out.stride(0), out.stride(1),
        d, e, max(2, triton.next_power_of_2(n_seq)), block_r, float("-inf") if local else 0.0,
        num_warps=warps or SB1_WARPS)
    return out


def shear_only(rel, cu_seqlens_q, seqlens_k, local, out=None, block_r=32, warps=4):
    t, h, e = rel.shape
    assert rel.stride(2) == 1 and e % 128 == 0
    out = _out(t, h, e, rel.dtype, rel.device, out)
    n_seq = seqlens_k.shape[0]
    _shear_only_kernel[(triton.cdiv(t, block_r), h)](
        rel, out, cu_seqlens_q, seqlens_k, n_seq, t, rel.stride(0), rel.stride(1), out.stride(0), out.stride(1),
        e, max(2, triton.next_power_of_2(n_seq)), block_r, float("-inf") if local else 0.0, num_warps=warps)
    return out
