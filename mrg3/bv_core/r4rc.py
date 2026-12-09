"""R4R-C: the fused controller path (ARD) for loop message visits of 577 .. 1,280 rows.

The record serves a message visit's attention residual + controllers with ARD (bv_core/ard.py: one destination kernel
that also writes the normalized destination rows, MB's batched messages with their normalized rows, then the controller
down / mix) only up to 576 rows, because MB (bv_core/mb.py) batches the messages of all 12 loop layers of a pass at once
(48 queries x rows x 2,304 x 8 B: 1.1 GB at 1,280 rows). From 577 to 1,535 rows every message side runs stock's steps
apart: attn_res for the destination, attn_res for the messages, the controllers' own norm kernel, down, mix.

R4R-C adds ARD bands up to 1,280 rows (a capture size; 1,281 .. 1,535-row forwards replay the 1,536 graph, which the
record serves with its LPN path) and feeds them with MB's own kernel run per layer (the layer's 4 queries, messages +
normalized rows for both sides, ~0.1 GB at 1,280 rows), held from the attention side to the MLP side of the same layer.
Everything else is ARD's: its tolerance check (ard.check, now also at 1,024 rows), its boot timing per band and layout
against the stock steps (ard.tune), its pass-gain gate, its rank agreement. R4R-C's own boot check: the per-layer
batches against stock attn_res (MB's tolerances) at 577 .. 1,280 rows with 2 and 3 blocks, repeats bit-identical, which
also compiles the per-layer kernel variants before any forward.
"""
from __future__ import annotations

import torch

from bv_core import mb

R4RC_ON = True
MAX_ROWS = 1280
BANDS = ((1024, 768), (1280, 1152)) if R4RC_ON else ()
CHECK_ROWS = (1024,) if R4RC_ON else ()
CASES = ((577, 3), (640, 2), (1024, 3), (1280, 2))
REPEATS = 4


class _S:
    ok = None
    why = ""
    bank = None
    index = None
    out = None
    normed = None
    batches = 0
    used = 0
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_r4rc] {msg}", flush=True)


def _fits(bank, rows):
    b, q = bank.blocks, bank.scaled_queries
    return (mb.MB_MAX < rows <= MAX_ROWS and len(b) in mb.BLOCK_COUNTS
            and all(x.dtype == torch.bfloat16 and x.is_contiguous() and x.shape == (rows, mb.WIDTH) for x in b)
            and q.dim() == 3 and q.shape[1:] == (mb.QUERIES, mb.WIDTH) and q.dtype == torch.float32 and q.is_contiguous())


def serves(bank, rows):
    return R4RC_ON and _S.ok is True and mb._S.ok is True and bool(mb._S.pairs) and _fits(bank, rows)


def _drop():
    _S.bank = _S.index = _S.out = _S.normed = None


def pair(bank, index, side, rows, last):
    """(messages, normalized rows) of one side of one loop layer, like mb.pair, from a per-layer MB batch."""
    if not serves(bank, rows):
        return None
    if _S.bank is not bank or _S.index != index:
        _S.out, _S.normed = mb.batch(bank.blocks, bank.scaled_queries[index], normed=True)
        _S.bank, _S.index = bank, index
        _S.batches += 1
    out, normed = _S.out[side], _S.normed[side]
    _S.used += 1
    if last or side.start == mb.QUERIES - 1:
        _drop()
    return out, normed


def _rel(a, b):
    return float(((a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-12)).max())


def check(device):
    from sglang.kernels.ops.attention.inkling2_attn_res import attn_res
    width, gen = mb.WIDTH, torch.Generator(device=device).manual_seed(35)
    queries = torch.randn((12, mb.QUERIES, width), generator=gen, device=device) * 0.02
    worst = worst_n = 0.0
    same = True
    for rows, count in CASES:
        blocks = [(torch.randn((rows, width), generator=gen, device=device)
                   * torch.exp(torch.rand((rows, 1), generator=gen, device=device) * 4.787 - 0.693)).to(torch.bfloat16) for _ in range(count)]
        blocks[-1] = (blocks[-1].float() + 0.5 * blocks[0].float()).to(torch.bfloat16)
        full = mb.batch(blocks, queries.view(-1, width), normed=True) if rows <= 640 else None
        for index in (0, 5, 11):
            q = queries[index]
            junk = [torch.empty((mb.QUERIES, rows, 2 * width), dtype=torch.bfloat16, device=device).normal_(generator=gen)]
            del junk
            got, pair_ = mb.batch(blocks, q, normed=True)
            if full is not None:
                at = slice(index * mb.QUERIES, (index + 1) * mb.QUERIES)
                same = same and torch.equal(got, full[0][at]) and torch.equal(pair_[:, :, width:], full[1][at, :, width:])
            want = torch.stack(attn_res(blocks, None, q[0:3].contiguous(), normalize_values=True)
                               + attn_res(blocks, None, q[3:4].contiguous(), normalize_values=True))
            worst = max(worst, _rel(got, want))
            exact = (want * torch.rsqrt(want.pow(2).mean(dim=-1, keepdim=True) + mb.EPS)).to(torch.bfloat16).float()
            worst_n = max(worst_n, _rel(pair_[:, :, width:].float(), exact))
            for _ in range(REPEATS):
                junk = [torch.empty((mb.QUERIES, rows, 2 * width), dtype=torch.bfloat16, device=device).normal_(generator=gen)]
                del junk
                again, half = mb.batch(blocks, q, normed=True)
                if not (torch.equal(again, got) and torch.equal(half[:, :, width:], pair_[:, :, width:])):
                    return False, f"{rows} rows, {count} blocks: repeated per-layer batches differ"
    ok = worst <= mb.TOL and worst_n <= mb.NTOL
    return ok, (f"per-layer MB vs stock attn_res: worst row rel err {worst:.1e} (tol {mb.TOL:g}), normalized rows {worst_n:.1e} "
                f"(tol {mb.NTOL:g}); equal to the pass batch: {same}; {REPEATS} repeats bit-identical; rows {[c[0] for c in CASES]}")


def prepare(device, agree):
    if _S.ok is not None or not R4RC_ON or (torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()):
        return
    try:
        ok, why = check(device) if mb._S.ok is True else (False, "MB off")
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
    try:
        from bv_core import ovl
        ok, why = ovl.agreed(ok, why, agree, device)
    except Exception as exc:
        ok, why = False, f"agreement: {type(exc).__name__}: {str(exc)[:160]}"
    _S.ok, _S.why = bool(ok), why
    say(f"R4RC {'ON' if _S.ok else 'OFF (stock steps from 577 rows)'}: ARD bands {[b[0] for b in BANDS]} with per-layer MB; {why}")


def status():
    return f"on {_S.ok} {mb.MB_MAX + 1} .. {MAX_ROWS} rows ({_S.why}); per-layer batches {_S.batches}, sides served {_S.used}"
