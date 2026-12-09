import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

_TWO_OVER_LN2 = tl.constexpr(2.8853900817779268)
_C = dict
CFG_BY_NUM = {
    3: (
        (8, _C(dm=16, split=9, bk=128, dw=4, ds=3, mm=64, bn=128, cols=128, mw=4, ms=3)),
        (16, _C(dm=16, split=9, bk=128, dw=4, ds=3, mm=64, bn=64, cols=64, mw=8, ms=1)),
        (64, _C(dm=16, split=9, bk=128, dw=4, ds=2, mm=32, bn=64, cols=64, mw=8, ms=1)),
        (128, _C(dm=64, split=9, bk=64, dw=4, ds=3, mm=32, bn=64, cols=64, mw=8, ms=2)),
        (256, _C(dm=64, split=3, bk=64, dw=4, ds=3, mm=16, bn=64, cols=64, mw=8, ms=2)),
        (512, _C(dm=64, split=3, bk=64, dw=4, ds=3, mm=32, bn=64, cols=256, mw=4, ms=3)),
        (1024, _C(dm=64, split=3, bk=64, dw=4, ds=3, mm=64, bn=64, cols=256, mw=8, ms=3)),
        (4096, _C(dm=64, split=3, bk=64, dw=4, ds=2, mm=64, bn=128, cols=768, mw=4, ms=2)),
        (1 << 30, _C(dm=64, split=1, bk=64, dw=4, ds=3, mm=64, bn=64, cols=768, mw=8, ms=2)),
    ),
    1: (
        (8, _C(dm=16, split=9, bk=128, dw=4, ds=3, mm=16, bn=64, cols=64, mw=8, ms=1)),
        (16, _C(dm=16, split=9, bk=128, dw=4, ds=3, mm=16, bn=128, cols=128, mw=8, ms=3)),
        (64, _C(dm=16, split=9, bk=128, dw=4, ds=3, mm=16, bn=64, cols=64, mw=8, ms=2)),
        (128, _C(dm=16, split=9, bk=128, dw=4, ds=2, mm=32, bn=64, cols=64, mw=8, ms=1)),
        (256, _C(dm=16, split=3, bk=128, dw=4, ds=3, mm=32, bn=64, cols=64, mw=4, ms=1)),
        (512, _C(dm=32, split=3, bk=64, dw=4, ds=3, mm=16, bn=64, cols=64, mw=4, ms=2)),
        (1024, _C(dm=16, split=1, bk=128, dw=4, ds=3, mm=32, bn=64, cols=64, mw=4, ms=2)),
        (4096, _C(dm=64, split=1, bk=128, dw=4, ds=3, mm=32, bn=64, cols=256, mw=4, ms=3)),
        (1 << 30, _C(dm=64, split=1, bk=64, dw=4, ds=3, mm=64, bn=64, cols=768, mw=4, ms=3)),
    ),
}
CFG = CFG_BY_NUM[3]
INTERPRET = False
EXACT = True


def cfg_for(tokens, num=3):
    table = CFG if CFG is not CFG_BY_NUM[3] else CFG_BY_NUM.get(num, CFG_BY_NUM[3])
    for top, cfg in table:
        if tokens <= top:
            return cfg
    return table[-1][1]


@triton.jit
def _lhs(a, INTERP: tl.constexpr):
    if INTERP:
        return a.to(tl.bfloat16).to(tl.float32)
    else:
        return a.to(tl.bfloat16)


@triton.jit
def _rhs(b_bf16, INTERP: tl.constexpr):
    if INTERP:
        return b_bf16.to(tl.float32)
    else:
        return b_bf16


@triton.jit
def _c1_mix(P, Gain, Forget, Dest, Message, Out, T, DEST_STRIDE, MESSAGE_STRIDE,
            W: tl.constexpr, R: tl.constexpr, GROUPS: tl.constexpr,
            BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, COLS: tl.constexpr, STAGES: tl.constexpr,
            USE_PDL: tl.constexpr, INTERP: tl.constexpr, EXACT_MIX: tl.constexpr = False):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    m = tl.program_id(0).to(tl.int64)
    first = tl.program_id(1) * COLS
    rows = tl.program_id(2) * BLOCK_M + tl.arange(0, BLOCK_M)
    rank = tl.arange(0, R)
    row_ok = rows < T
    hidden_ok = row_ok[:, None] & (rank[None, :] < R)
    p = P + (m * GROUPS * T + rows[:, None]) * R + rank[None, :]
    hidden = tl.load(p, hidden_ok, other=0)
    for group in tl.static_range(1, GROUPS):
        hidden = hidden + tl.load(p + group * T * R, hidden_ok, other=0)
    hidden = _lhs(hidden, INTERP)
    x_rows = rows[:, None].to(tl.int64) * W
    for start in tl.range(first, first + COLS, BLOCK_N, num_stages=STAGES):
        cols = start + tl.arange(0, BLOCK_N)
        col_ok = cols < W
        mask = row_ok[:, None] & col_ok[None, :]
        offsets = x_rows + cols[None, :]
        dest = tl.load(Dest + m * DEST_STRIDE + offsets, mask, other=0.0)
        message = tl.load(Message + m * MESSAGE_STRIDE + offsets, mask, other=0.0)
        weights = m * (W * R) + cols[None, :] * R + rank[:, None]
        gain = tl.dot(hidden, _rhs(tl.load(Gain + weights, col_ok[None, :], other=0.0), INTERP))
        forget = tl.dot(hidden, _rhs(tl.load(Forget + weights, col_ok[None, :], other=0.0), INTERP))
        if EXACT_MIX and not INTERP:
            output = (1.0 - libdevice.tanh(forget)) * dest + libdevice.tanh(gain) * message
        else:
            keep = 2.0 / (tl.exp2(forget * _TWO_OVER_LN2) + 1.0)
            take = 1.0 - 2.0 / (tl.exp2(gain * _TWO_OVER_LN2) + 1.0)
            output = keep * dest + take * message
        tl.store(Out + m * T * W + offsets, output, mask)


def stacked(rows):
    base = rows[0]
    if base.dtype != torch.float32 or base.ndim != 2 or not base.is_contiguous():
        raise ValueError("controller rows must be contiguous 2-D fp32")
    for r in rows:
        if r.shape != base.shape or r.dtype != base.dtype or not r.is_contiguous():
            raise ValueError("controller rows must share one shape")
    if len(rows) == 1:
        return base, 0
    step = rows[1].data_ptr() - base.data_ptr()
    if step % 4 == 0 and all(r.data_ptr() == base.data_ptr() + i * step for i, r in enumerate(rows)):
        return base, step // 4
    return torch.stack(rows), base.numel()


def supported(width, rank):
    return width > 0 and 16 <= rank <= 128 and not rank & (rank - 1)


def _stock_loop():
    from sglang.kernels.ops.elementwise import inkling2_loop
    return inkling2_loop


def controllers(dests, messages, down, gain, forget, eps=1e-6, pdl=False):
    sk = _stock_loop()
    num, rank, k = down.shape
    if len(dests) != num or len(messages) != num:
        raise ValueError("one destination and one message per controller")
    dest, dest_stride = stacked(tuple(dests))
    message, message_stride = stacked(tuple(messages))
    tokens, width = dests[0].shape
    out = torch.empty((num, tokens, width), dtype=torch.float32, device=dest.device)
    if not tokens:
        return out
    launch = {"launch_pdl": True} if pdl else {}
    normed = torch.empty((num, tokens, k), dtype=torch.bfloat16, device=dest.device)
    sk._controller_norm[(tokens, num)](
        dest, message, normed, tokens, dest_stride, message_stride, eps, width, triton.next_power_of_2(width), pdl,
        num_warps=8, enable_fp_fusion=False, **launch)
    groups = triton.cdiv(k, 1024)
    decode = tokens <= 16
    split = tokens <= 4096
    block_m = 16 if decode else 64
    block_n = 16 if decode else 64
    block_k = 256 if tokens <= 1024 else 64
    if not decode and block_k == 256 and sk._max_shared_mem(dest.device.index) < 1 << 17:
        block_k = 128
    partial_groups = groups if split else 1
    partials = torch.empty((num, partial_groups, tokens, rank), dtype=torch.float32, device=dest.device)
    sk._controller_down[(triton.cdiv(tokens, block_m), triton.cdiv(rank, block_n), num * partial_groups)](
        normed, down, partials, tokens, rank, k, split, block_m, block_n, block_k, pdl,
        num_warps=4, num_stages=3, enable_fp_fusion=False, **launch)
    c = dict(cfg_for(tokens, num))
    opts = {}
    if EXACT:
        c["mm"], c["bn"], c["mw"] = (16 if decode else 32), 64, (4 if decode else 8)
        c["cols"] = max(64, c["cols"] // 64 * 64)
        opts["enable_fp_fusion"] = False
    _c1_mix[(num, triton.cdiv(width, c["cols"]), triton.cdiv(tokens, c["mm"]))](
        partials, gain, forget, dest, message, out, tokens, dest_stride, message_stride,
        width, rank, partial_groups, c["mm"], c["bn"], c["cols"], c["ms"], pdl, INTERPRET, EXACT,
        num_warps=c["mw"], **opts, **launch)
    return out
