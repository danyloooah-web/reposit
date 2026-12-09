from __future__ import annotations
import torch
import triton
import triton.language as tl

EXTENT, PAD, TILE = 1024, 256, 128


@triton.jit
def _proj_shear(R, PSH, OUT, ROW_REQ, CU_Q, SEQK, R_S0, R_S1, O_S0, O_S1, total_q, nreq, window_left,
                HAS_WINDOW: tl.constexpr, HP: tl.constexpr, HEADS: tl.constexpr, DREL: tl.constexpr,
                EXT: tl.constexpr, NCB: tl.constexpr, ROWS: tl.constexpr, PW: tl.constexpr):
    hh = tl.arange(0, HP)
    kk = tl.arange(0, DREL)
    n = tl.arange(0, 128)
    real = tl.load(CU_Q + nreq)
    for rr in range(ROWS):
        row = tl.program_id(0) * ROWS + rr
        ok = (row < total_q) & (row < real)
        # r4w4h: row_requests leaves the entries of padding rows (>= cu[-1]) unset: read only real rows' entries, keep
        # the request in range whatever they hold, and store real rows only (as pbc does)
        rc = tl.maximum(tl.minimum(tl.minimum(row, real - 1), total_q - 1), 0)
        req = tl.minimum(tl.maximum(tl.load(ROW_REQ + rc), 0), nreq - 1)
        q0 = tl.load(CU_Q + req)
        q_len = tl.load(CU_Q + req + 1) - q0
        k_len = tl.load(SEQK + req)
        offset = k_len - q_len
        p = rc - q0 + offset
        m_block = (rc - q0) // 128
        nbm = tl.minimum((k_len + 127) // 128, ((m_block + 1) * 128 + offset + 127) // 128)
        right = (EXT // 128 + 2 - nbm) * 128 + p + 1
        if HAS_WINDOW:
            reach = tl.minimum(p + 1 - tl.maximum(p - window_left, 0), EXT)
            left_pad = float("-inf")
        else:
            reach = tl.minimum(p + 1, EXT)
            left_pad = 0.0
        a = tl.load(R + rc * R_S0 + hh[:, None] * R_S1 + kk[None, :], mask=hh[:, None] < HEADS, other=0.0)
        out_row = OUT + rc * O_S0 + hh[:, None] * O_S1
        smask = (hh[:, None] < HEADS) & ok
        for cb in range(NCB):
            c0 = cb * 128
            x0 = tl.minimum(tl.maximum(EXT - right + c0 + 256, 0), PW - 136)  # r4w4h: real rows give [c0, c0 + 254]
            sh = x0 % 8
            base = tl.multiple_of(x0 - sh, 8)
            b = tl.load(PSH + sh * (DREL * PW) + kk[:, None] * PW + base + n[None, :])
            val = tl.dot(a, b, out_dtype=tl.float32).to(tl.bfloat16).to(tl.float32)
            d = right - 1 - c0 - n
            res = tl.where(d[None, :] < 0, float("-inf"), tl.where(d[None, :] >= reach, left_pad, val))
            tl.store(out_row + (c0 + n)[None, :], res.to(tl.bfloat16), mask=smask)


def row_requests(cu_seqlens_q: torch.Tensor, total_q: int) -> torch.Tensor:
    # r4w4h: repeat_interleave with output_size above sum(q_lens) (a padded capture shape) device-asserts in this torch
    # build; find every row's request by search instead (the same request for every real row; padding rows on the last)
    rows = torch.arange(total_q, device=cu_seqlens_q.device, dtype=cu_seqlens_q.dtype)
    last = max(cu_seqlens_q.numel() - 2, 0)
    return torch.searchsorted(cu_seqlens_q[1:].contiguous(), rows, right=True).clamp_(max=last).to(torch.int32)


SHIFT_PAD = 256
SHIFT_W = SHIFT_PAD + EXTENT + PAD + 128


def reversed_proj(proj: torch.Tensor) -> torch.Tensor:
    rev = proj.flip(-1)
    d_rel = rev.shape[0]
    out = torch.zeros((8, d_rel, SHIFT_W), dtype=proj.dtype, device=proj.device)
    for s in range(8):
        lo = SHIFT_PAD - s
        out[s, :, lo:lo + EXTENT] = rev
    return out.contiguous()


def proj_presheared(r: torch.Tensor, prev: torch.Tensor, cu_seqlens_q: torch.Tensor, cache_seqlens: torch.Tensor,
                    row_req: torch.Tensor, window_left: int | None = None, rows: int = 1,
                    warps: int = 2) -> torch.Tensor:
    total_q, heads, d_rel = r.shape
    assert prev.shape == (8, d_rel, SHIFT_W) and prev.is_contiguous() and r.stride(-1) == 1
    out = torch.empty((-(-total_q // TILE) * TILE, heads, EXTENT + PAD), dtype=r.dtype, device=r.device)
    _proj_shear[(triton.cdiv(total_q, rows),)](
        r, prev, out, row_req, cu_seqlens_q, cache_seqlens, r.stride(0), r.stride(1), out.stride(0), out.stride(1),
        total_q, cu_seqlens_q.numel() - 1, -1 if window_left is None else window_left, HAS_WINDOW=window_left is not None,
        HP=max(16, triton.next_power_of_2(heads)), HEADS=heads, DREL=d_rel, EXT=EXTENT, NCB=(EXTENT + PAD) // 128,
        ROWS=rows, PW=SHIFT_W, num_warps=warps)
    return out
