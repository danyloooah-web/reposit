"""MXA (ink2x, r4mixa, 2026-12-04): faster launch configurations of two loop-pass attention-residual kernels of the base,
bit for bit their outputs (same BLOCK_K = 64 and the same K order of every dot and accumulation: only rows a program,
warps and software-pipeline stages change).

  _down1   (bv_core/dn1.py, the destination half of the message controllers' down projection), rows > 12,288:
           (BLOCK_M 64, BLOCK_K 64, 4 warps, 3 stages) in place of (32, 64, 4, 2). H200, real layer-6 weights:
           3 controllers 161 -> 79 us at 16K rows, 301 -> 138 at 32K; 1 controller 64 -> 43, 87 -> 57.
  _a6_side (bv_core/a6.py, the loop bank's message logits + message down projection), rows > 12,288: 3 queries
           4 stages in place of 3 (173 -> 164 us at 16K, 317 -> 300 at 32K); 1 query BLOCK_M 64, 4 stages
           (125 -> 98 us at 16K, 193 -> 169 at 32K).
prepare() (called once from dn1.prepare, after model load, before the watchdog and capture) builds every new
specialisation and checks it bit for bit against the base's configuration on random rows; the ranks agree on the
verdict; any difference or error leaves the base's configurations in place (MXA_ON False is the off-switch).
"""
from __future__ import annotations

import torch
import triton

MXA_ON = True
MIN_ROWS = 12289                      # the base switches to its large-row configurations above 12,288 rows
SMALL_LO, SIDE3_HI = 4097, 9216       # r4f1a MXA8: _down1 x3 from SMALL_LO, _a6_side x3 in [SMALL_LO, SIDE3_HI] (SPI's 8K parts)
DN1_BIG = (64, 64, 4, 3)              # (BLOCK_M, BLOCK_K, warps, stages) of _down1
SIDE3 = dict(m=32, k=64, sw=4, ss=4)  # _a6_side, 3 queries
SIDE1 = dict(m=64, k=64, sw=4, ss=4)  # _a6_side, 1 query
CHECK_ROWS = (4096 + 8, 8192, 9216 - 8, 12288 + 8, 16384 + 24, 32768)


class _S:
    ok = None
    why = ""
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[ink2x mxa] {msg}", flush=True)


def dn1_how(rows, num=None):
    return DN1_BIG if MXA_ON and _S.ok is True and (rows >= MIN_ROWS or (num == 3 and rows >= SMALL_LO)) else None


def side_cfg(tokens, nq, c):
    if not (MXA_ON and _S.ok is True and nq in (1, 3) and (tokens >= MIN_ROWS or (nq == 3 and SMALL_LO <= tokens <= SIDE3_HI))):
        return c
    d = dict(c)
    d.update(SIDE1 if nq == 1 else SIDE3)
    return d


def _checks(weights, device, pdl):
    from bv_core import a6, dn1
    W, R = a6.WIDTH, a6.RANK
    gen = torch.Generator(device=device).manual_seed(2026)
    rows_of = lambda t: (torch.randn((t, W), generator=gen, device=device)
                         * torch.exp(torch.rand((t, 1), generator=gen, device=device) * 4.787 - 0.693)).to(torch.bfloat16)
    lines = []
    for t in CHECK_ROWS:
        d, x0, x1 = rows_of(t), rows_of(t), rows_of(t)
        rs = (torch.rand(t, generator=gen, device=device) + 0.5).float()
        for num, part in ((3, slice(0, 3)), (1, slice(3, 4))):
            down = weights[0][part].contiguous()
            base = (32, 64, 4, 2) if t > 12288 else (16, 64, 4, 3)
            outs = []
            for m, k, w, s in (base, DN1_BIG):
                p = torch.zeros((num, 2, 1, t, R), dtype=torch.float32, device=device)
                dn1._down1[(triton.cdiv(t, m),)](d, rs, down, p, t, num, W, R, m, k, s, pdl, dn1.INTERPRET, num_warps=w,
                                                 enable_fp_fusion=True, **({"launch_pdl": True} if pdl else {}))
                outs.append(p)
            if not torch.equal(outs[0].view(torch.int32), outs[1].view(torch.int32)):
                return False, f"_down1 {t} rows, {num} controllers: the new configuration differs"
            q = (torch.randn((num, W), generator=gen, device=device) * 0.02).contiguous()
            c0 = a6.cfg(t)
            outs = []
            for c in (c0, side_cfg_forced(c0, num)):
                p = torch.zeros((num, 2, 1, t, R), dtype=torch.float32, device=device)
                coef = torch.zeros((num, t, 2), dtype=torch.float32, device=device)
                a6._a6_side[(triton.cdiv(t, c["m"]),)](
                    x0, x1, q, down, coef, p, p, t, 1, a6.EPS, num, W, R, c["m"], c["k"], c.get("ss", 1), pdl, a6.INTERPRET,
                    num_warps=c["sw"], num_stages=c.get("ss", 1), enable_fp_fusion=True, **({"launch_pdl": True} if pdl else {}))
                outs.append((p, coef))
            if not (torch.equal(outs[0][0].view(torch.int32), outs[1][0].view(torch.int32))
                    and torch.equal(outs[0][1].view(torch.int32), outs[1][1].view(torch.int32))):
                return False, f"_a6_side {t} rows, {num} queries: the new configuration differs"
            del outs, p, coef
        lines.append(str(t))
        del d, x0, x1, rs
    torch.cuda.synchronize(device)
    return True, f"_down1 and _a6_side new configurations bit for bit the base's at {', '.join(lines)} rows"


def side_cfg_forced(c, nq):
    d = dict(c)
    d.update(SIDE1 if nq == 1 else SIDE3)
    return d


def prepare(weights, agree):
    """Once per process (dn1.prepare calls it for every core layer on every rank alike)."""
    if _S.ok is not None:
        return
    from bv_core import lpn, ovl
    device = weights[0].device
    ok, why = False, "MXA_ON is off"
    if MXA_ON:
        try:
            ok, why = _checks(weights, device, lpn._pdl())
        except Exception as exc:
            ok, why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
    _release(device)
    ok, why = ovl.agreed(ok, why, agree, device)
    _S.ok, _S.why = bool(ok), why
    say(f"MXA {'ON' if _S.ok else 'OFF (the base configurations)'}: {why}")


def _release(device):
    """Return the check tensors' blocks to the driver (the caching allocator would otherwise keep them reserved in the
    default pool, outside the CUDA-graph pool, through the captures); as f8e_ink.prebuild does."""
    try:
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
    except Exception:
        pass
