"""MX8Q (ink2x, r4mx8, 2026-12-04): faster, bit-identical activation kernels of the base's MXFP8 MoE path (bv_moe/f8m.py,
the coda layers' experts on DeepGEMM FP8):
  _quantize2  f8m._quantize's arithmetic (stock _mxfp8_block per 32 columns, f8m._rebase to one power-of-two scale per
              128) with one program per token over its 9 tiles of 256 columns, the token's TOP_K destination rows read
              once as a vector and written with masks (f8m: 9 programs a token, each re-reading the 8 routes).
  _swiglu2    f8m._swiglu's arithmetic (stock _capped_swiglu, bf16 rounding, _mxfp8_block, _rebase) with each 128-column
              chunk's gate / up pairs read as one contiguous 256-value load split in registers (f8m: two stride-2
              loads), ROWS sorted rows a program. H200, 32K tokens: 190 vs 444 us (quantize), 471 vs 486 us (SwiGLU).
prepare() (from f8m.prepare, model load, before the watchdog) builds both and checks them bit for bit against f8m's
kernels on random rows and routes; the ranks agree (f8m's own agreement); else f8m's kernels serve. MX8Q_ON False is the
off-switch.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.moe.inkling2_moe import _capped_swiglu, _mxfp8_block
from bv_moe.f8m import _rebase

MX8Q_ON = True
ROWS = 2
Q_WARPS, S_WARPS = 2, 2   # H200 32K tokens: _quantize2 190 vs f8m 444 us; _swiglu2 471 vs 486 us
CHECK_TOKENS = (3584 + 8, 8192 + 24, 16384 + 8)


class _S:
    ok = None
    why = ""
    keys = set()
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[ink2x mx8q] {msg}", flush=True)


@triton.jit(do_not_specialize=("xstride",))
def _quantize2(X, Src2dst, Offsets, Pos, Codes, Scales, xstride, NL: tl.constexpr, K: tl.constexpr,
               TOPK: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(0).to(tl.int64)
    first = tl.load(Offsets)
    last = tl.load(Offsets + NL)
    kk = tl.arange(0, TOPK)
    g = tl.load(Src2dst + token * TOPK + kk)
    on = (g >= first) & (g < last)
    o = tl.load(Pos + (g - first), mask=on, other=0).to(tl.int64)
    for tile in tl.static_range(K // BLOCK):
        cols = tile * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(X + token * xstride + cols).to(tl.float32)
        vals, ex = _mxfp8_block(tl.reshape(x, (BLOCK // 32, 32)))
        q, s = _rebase(vals, ex, BLOCK)
        sc = tile * (BLOCK // 128) + tl.arange(0, BLOCK // 128)
        for k in tl.static_range(TOPK):
            sel = kk == k
            ok = tl.sum(tl.where(sel & on, 1, 0), 0) > 0
            at = tl.sum(tl.where(sel, o, 0), 0)
            tl.store(Codes + at * K + cols, q, mask=ok & (cols >= 0))
            tl.store(Scales + at * (K // 128) + sc, s, mask=ok & (sc >= 0))


@triton.jit
def _swiglu2(X, Dst2src, Offsets, Pos, Gammas, Codes, Scales, NL: tl.constexpr, N: tl.constexpr,
             GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr, DENSE: tl.constexpr, ROWS: tl.constexpr):
    lo = tl.load(Offsets)
    hi = tl.load(Offsets + NL)
    for rr in tl.static_range(ROWS):
        i = tl.program_id(0).to(tl.int64) * ROWS + rr
        if lo + i < hi:
            gamma = tl.load(Gammas + tl.load(Dst2src + lo + i).to(tl.int64))
            r = tl.load(Pos + i).to(tl.int64)
            src = i if DENSE else r
            for c in tl.static_range(0, N // 128):
                pairs = tl.load(X + src * 2 * N + c * 256 + tl.arange(0, 256)).to(tl.float32)
                gate, up = tl.split(tl.reshape(pairs, (128, 2)))
                y = _capped_swiglu(gate, up, gamma, GATE_CAP, UP_CAP)
                y = y.to(tl.bfloat16).to(tl.float32)
                vals, ex = _mxfp8_block(tl.reshape(y, (4, 32)))
                q, s = _rebase(vals, ex, 128)
                tl.store(Codes + r * N + c * 128 + tl.arange(0, 128), q)
                tl.store(Scales + r * (N // 128) + c + tl.arange(0, 1), s)


def _launch_q(x, src2dst, offsets, c, width):
    from bv_moe import f8m
    _quantize2[(x.shape[0],)](x, src2dst, offsets, c.pos, c.xs, c.xsc, x.stride(0), c.nl, width, f8m.TOP_K, 256,
                              num_warps=Q_WARPS, enable_fp_fusion=False)


def _launch_s(acc, c, gammas, caps, dense, n_half):
    _swiglu2[(triton.cdiv(c.n, ROWS),)](acc, c.plan.dst2src, c.plan.offsets, c.pos, gammas, c.hidden, c.hsc, c.nl, n_half,
                                        *caps, dense, ROWS, num_warps=S_WARPS, enable_fp_fusion=False)


def quantize(x, src2dst, offsets, c, width):
    """f8m.quantize's kernel; False when not served (f8m's kernel runs)."""
    if not (MX8Q_ON and _S.ok is True and ("q", c.nl, width) in _S.keys):
        return False
    _launch_q(x, src2dst, offsets, c, width)
    return True


def swiglu(acc, c, gammas, caps, dense, n_half):
    if not (MX8Q_ON and _S.ok is True and ("s", c.nl, n_half, tuple(float(v) for v in caps), bool(dense)) in _S.keys):
        return False
    _launch_s(acc, c, gammas, caps, dense, n_half)
    return True


def _checks(experts, device):
    from bv_base import grouped
    from bv_moe import f8m
    nl, ng = experts._marlin["w13"][0].shape[0], int(experts.num_global_experts)
    caps = (float(getattr(experts, "gate_cap", 4.0)), float(getattr(experts, "up_cap", 25.0)))
    gen = torch.Generator(device=device).manual_seed(8808)
    lines = []
    for tokens in CHECK_TOKENS:
        logits = torch.randn((tokens, ng), generator=gen, device=device) + 2 * torch.randn((1, ng), generator=gen, device=device)
        ids = logits.topk(f8m.TOP_K, dim=1).indices.to(torch.int32).flatten()
        perm = torch.sort(ids.long(), stable=True).indices.to(torch.int32)
        off = torch.zeros(ng + 1, dtype=torch.int32, device=device)
        off[1:] = torch.bincount(ids.long(), minlength=ng).cumsum(0).to(torch.int32)
        for start in (0, ng - nl):
            plan = grouped.Plan(None, off[start:start + nl + 1].contiguous(), perm)
            src2dst = torch.empty_like(perm)
            src2dst[perm.long()] = torch.arange(perm.numel(), dtype=torch.int32, device=device)
            x = (torch.randn((tokens, f8m.K13), generator=gen, device=device)
                 * torch.exp(torch.randn((tokens, 1), generator=gen, device=device))).to(torch.bfloat16)
            outs = []
            for mine in (False, True):
                c = f8m.Call(None, plan, src2dst, tokens, device)
                c.xs = torch.zeros((c.mp, f8m.K13), dtype=torch.float8_e4m3fn, device=device)
                c.xsc = torch.zeros((c.mp, f8m.K13 // 128), dtype=torch.float32, device=device)
                if mine:
                    _launch_q(x, src2dst, plan.offsets, c, f8m.K13)
                else:
                    f8m._quantize[(tokens, f8m.K13 // 256)](x, src2dst, plan.offsets, c.pos, c.xs, c.xsc, x.stride(0), c.nl,
                                                            f8m.K13, f8m.TOP_K, 256, num_warps=4, enable_fp_fusion=False)
                outs.append((c.xs, c.xsc))
            if not (torch.equal(outs[0][0].view(torch.uint8), outs[1][0].view(torch.uint8)) and torch.equal(outs[0][1], outs[1][1])):
                return False, f"_quantize2 differs ({tokens} tokens, groups from {start})"
            _S.keys.add(("q", nl, f8m.K13))
            n_half = f8m.NN // 2
            for dense in (False,):
                acc = (torch.randn((outs[0][0].shape[0], f8m.NN), generator=gen, device=device) * 3).to(torch.bfloat16)
                gam = torch.rand(tokens * f8m.TOP_K, generator=gen, device=device)
                outs2 = []
                for mine in (False, True):
                    c = f8m.Call(None, plan, src2dst, tokens, device)
                    c.hidden = torch.zeros((c.mp, n_half), dtype=torch.float8_e4m3fn, device=device)
                    c.hsc = torch.zeros((c.mp, f8m.NN // 256), dtype=torch.float32, device=device)
                    if mine:
                        _launch_s(acc, c, gam, caps, dense, n_half)
                    else:
                        f8m._swiglu[(c.n,)](acc, c.plan.dst2src, c.plan.offsets, c.pos, gam, c.hidden, c.hsc, c.nl, n_half,
                                            *caps, dense, num_warps=2, enable_fp_fusion=False)
                    outs2.append((c.hidden, c.hsc))
                if not (torch.equal(outs2[0][0].view(torch.uint8), outs2[1][0].view(torch.uint8)) and torch.equal(outs2[0][1], outs2[1][1])):
                    return False, f"_swiglu2 differs ({tokens} tokens, groups from {start})"
                _S.keys.add(("s", nl, n_half, caps, dense))
        lines.append(str(tokens))
    torch.cuda.synchronize(device)
    return True, f"_quantize2 and _swiglu2 bit for bit f8m's kernels at {', '.join(lines)} tokens (both group ranges)"


def prepare(experts, agree, f8m_ok):
    """Once per process from f8m.prepare, after its agreement, on every rank alike (one agreement of its own)."""
    if _S.ok is not None:
        return
    ok, why = False, "f8m is off for this module" if not f8m_ok else "MX8Q_ON is off"
    if f8m_ok and MX8Q_ON:
        try:
            ok, why = _checks(experts, experts._marlin["w13"][0].device)
        except Exception as exc:
            ok, why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
    _release(experts._marlin["w13"][0].device)
    ok = bool(agree(experts, ok))
    _S.ok, _S.why = ok, why if ok else (why or "a peer rank refused")
    if not ok:
        _S.keys = set()
    say(f"MX8Q {'ON' if ok else 'OFF (f8m kernels)'}: {_S.why}")


def _release(device):
    """Return the check tensors' blocks to the driver (the caching allocator would otherwise keep them reserved in the
    default pool, outside the CUDA-graph pool, through the captures); as f8e_ink.prebuild does."""
    try:
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
    except Exception:
        pass
