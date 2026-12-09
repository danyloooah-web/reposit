"""ink2x provenance of this bundle (r4f8e, 2026-12-04). Docstring only: no code.

BASE
  The public record bundle 4bc1c136 of the Cacheon SN14 arena inkling2mini (Inkling 2 Mini, TP2 / EP2 on 2 x H200,
  SGLang), published by 5HTEui, score 2.3009 at publication. The base's files are edited only where this file and
  bv_sched/ink2x_provenance.py say (its FILES section lists every file that differs from the base).

WHAT WE ADDED: F8E (our own lever, our own code)
  bv_moe/f8e_ink.py - the NVFP4 expert products of large prefill MoE calls (tokens in [MIN_TOKENS 8,192, MAX_TOKENS
  32,768]: cold 32K chunks, SP-like and mid-size returning turns) on FP8 tensor cores: DeepGEMM's m-grouped FP8 GEMM
  (psum layout, a constant M = 271,360 rows, 72 groups, a constant hint), inside the base's own sorted MoE flow
  (bv_base.moe_route): its routing, CUT's EP split (64 own + 8 boundary experts a rank), the combine and the EP sum stay
  the base's. Weights: the base's own NVFP4 -> BF16 unpack arithmetic, then x 2^-e of the 128 x 128 tile and E4M3 (RNE),
  decoded per call into the base's MoE scratch (no persistent copies: only ~140 KB of tile scales a layer). Activations:
  the base's NVFP4 fake quantization, then E4M3 with a power-of-two scale per 1 x 128. SwiGLU: stock _scaled_swiglu +
  _nvfp4_values (the base's _swiglu_fq_sorted arithmetic), then E4M3 1 x 128. Lossy by FP8 rounding (2-3 % row error
  on the products, numbers below). Off-switch: f8e_ink.F8E_ON.
  bv_moe/ink2x_provenance.py - this note.

ROUND 2 (2026-12-04, measured on one H200)
  Real-weight error (layers 0, 6, 19; real NVFP4 experts, routing by the real gate, real-embedding and Gaussian inputs):
  FP8 weights 2.1 % / activations 2.0 % / w13 product 2.9 % row error, but the hidden's NVFP4 re-quantization amplifies
  it to 9.5-10 % (SwiGLU + FQ), so the MoE partial sums are ~10 % off (mean 0.096-0.103, p99 0.11-0.115, max 0.13-0.14)
  with w13 + w2 on FP8; w2 only on FP8: 3.0 % (mean 0.030, max 0.037). The kernels match the torch emulation.
  Changes: the per-call weight decode is an ovl side-stream job armed in place of the base's BF16 unpack job (same key,
  so the base's guard / settle / overwrite checks cover it; w13 codes in the MoE scratch, w2 codes in ovl's buf2);
  _fq8 / _sw8 use the base's swq3._e2m1 rounding (bit-identical, faster); F8E_W13 False = w2-only mode (_h8 converts the
  base's BF16 hidden; measured no speed gain: +1.3..+5 % at 32K); MIN_TOKENS 18432. Per visit (decode on ovl, H200):
  32K -13..-15 %, 24K -16..-20 %, 20K -18 %, 18K -13 %, 16K +7..-5 %, 12K -1..+3 %, 8K +8 %.

ROUND 3 (2026-12-04, H200): _sw9 replaces _sw8 (SW9): the same SwiGLU + stock NVFP4 re-quantization + E4M3 1 x 128 in
  one pass, laid out as the base's swq3 kernel (one warp, 4 rows a program, a lane = a 16-column NVFP4 block, swq3's own
  _quarter / _candidate arithmetic); prebuild checks it bit for bit against _sw8 and the stock reference. Kernel 475 us
  against 720 at 32K (350 / 533 at 24K, 274 / 405 at 18K). One visit with the side-stream overlap, vs the base: 32K
  -21.7 %, 24K -22.8 %, 18K -11.0 % (v2 -17.7 / -19.1 / -8.7 %). A fused FP8 GEMM epilogue was not built.

EDITS to the base's files (each a minimal insertion where F8E plugs in; r4_work/r4f8e_apply.py applies them by code
anchor to a base tree and refuses if an anchor is missing)
  bv_base/moe_route.py  import of f8e_ink; _route marks a call F8E claims (and clears MSN / W2L / MGX for it);
                        _Sorted.e8; _fake_quantize -> f8e_ink.quantize; _gemm w13 -> f8e_ink.w13, w2 -> f8e_ink.w2 and
                        the combine plan through the padded rows; _swiglu -> f8e_ink.swiglu; e8 reset in routed().
  bv_core/ovl.py        arm_unpack: a weight F8E serves gets f8e_ink.arm (its E4M3 decode job) instead of the BF16 job.
  bv_node/k2nodes.py    import of f8e_ink; f8e_ink.prepare after f8m.prepare (CUT's plan exists by then);
                        f8e_ink.active in forward_moe's context list.
  bv_sched/tcache.py    f8e_ink.prebuild() in the tree-cache factory (after model load, before the watchdog).

MXA (r4mixa, 2026-12-04, our code; one H200, real layer-6 controller weights)
  bv_core/mxa.py - faster launch configurations of two loop-pass attention-residual kernels of the base, bit for bit
  their outputs (same BLOCK_K and K order; rows a program / warps / stages only): _down1 (rows > 12,288: 64 rows, 3
  stages; 161 -> 79 us at 16K rows, 301 -> 138 at 32K, 3 controllers) and _a6_side (4 stages; 1 query 64 rows).
  Checked bit for bit against the base's configuration in dn1.prepare (ranks agree), else the base's configurations.

MX8Q (r4mx8, 2026-12-04, our code; one H200)
  bv_moe/mx8q.py - the base's MXFP8 MoE path (f8m, coda layers 20-23): its activation quantization and SwiGLU kernels
  re-laid out with the same arithmetic (one program a token with the routes read once; contiguous gate / up loads,
  several rows a program), bit for bit f8m's kernels (checked in f8m.prepare, ranks agree), else f8m's kernels.

PT (r4pt, 2026-12-04, our code; one H200, real weights of layers 6 / 19, 32K-token visit, rank 0 plan)
  bv_moe/f8e_ink.py - bit-identical faster kernels of the FP8E tail: _fq8v (w13 operand: 188 vs 206 us), _dec8f (weight
  decode: one multiply by 128 x 2^-e and a packed E4M3 convert in place of the exact BF16 round trip; 292 vs 333 us a
  visit; exhaustive scale byte x nibble check and real weights), optional _dec8pf (--side MULT, r4ptd: the side-stream
  decode jobs on a persistent grid so the EP sum's exchange kernels run beside them). Prebuild checks each against the
  r4sp kernel bit for bit and switches it off on a rank where it differs; the layer probe checks _dec8f on real weights.
  Measured and dropped: _sw9 compile variants (maxnreg / num_stages: 0 %, ALU-bound), the decode beside _sw9 (no
  overlap: both ALU-bound).

r4fin3 (2026-12-04): FPB (FP8E's M_CAP buffers persistent, allocated in prebuild: 1.90 GB in two lifetime-shared
  regions instead of ~3.4 GB of per-visit graph-pool allocations), the base's SPI / FT / A3S timing gates pinned to
  fixed choices, LOW_ON. See r4fin3_apply.py.

SPF (r4spf1, 2026-12-04): bv_core/spf.py, spf_ar1.cuh, spf_scn.cuh - the front of a pass-1 local FP8E prefill visit
  on each rank's own rows: the o_proj all-reduce as a reduce-scatter (bv_ar1's tiles / slots with the pushed and
  summed rows cut at SPE's edge), the conv's edge / cache rows from the peer, the conv, ARX, the router and FP8E's
  quantize on own rows, the routes and E4M3 codes exchanged. Bit for bit; prepare checks kernels + two-rank
  protocol against today's path, ranks agree, else today's path.

SPF phase 2 (r4spf2, 2026-12-04): bv_core/spf.py begin_split / _spi_mlp - loop visits SPI splits keep their rows
  too: the reduce-scatter, conv rows and window, SPI's MLP side without its BF16 push, the router on own rows with
  the routes exchanged, FP8E's quantize split. Bit for bit; prepare-checked, ranks agree, else SPI as today.

SPF phase 3 (r4spf3, 2026-12-05): bv_core/spf.py zca_rs / _zca_reduce - visits whose o_proj all-reduce is the ZCA
  two-shot (the global layers) get a reduce-scatter instead (this rank's rows and the conv rows summed from both
  partials into a fresh tensor) and SPF's own-row front. Bit for bit; prepare-checked against the two-shot on both
  ranks, ranks agree, else the two-shot.

AR1A (r4ar1a, 2026-12-05): bv_core/spf_ar1.cuh - the reduce-scatter's tiles in an alternating top / bottom row-pair
  order (pushes spread over both ranks instead of one half back to back). Bit for bit; prepare-checked.

SPX (r4spx, 2026-12-05): SPE's MoE-sum exchange. bv_core/spe.py - the peer's partial rows arrive by a copy-engine push
  into a receive buffer instead of SM pulls over NVLink (the roll reads them locally); and on visits SPE takes, cut.py's
  _spc3 combines the tokens the peer needs first (bv_moe/spc3.py: a token offset argument) so their push overlaps the
  rest of the combine. Bit for bit; both prepare-checked on both ranks (push, then the split combine), else the pull /
  the unsplit combine.

OUR SOURCES (ideas and code are ours)
  cacheon-work/inkling2/own_fp8p (FP8E_EMU / FP8E_FAST, 2026-12-03 / 04: NVFP4 experts as FP8 on DeepGEMM's grouped GEMM,
  psum layout, power-of-two tile scales, the per-layer decode / product probes, the prebuild-before-the-watchdog rule,
  the constant DeepGEMM hint, unspecialised Triton ints); written anew here for the base's sorted flow. The levers named
  in this file (F8E, MXA, MX8Q, PT, SPF, AR1A, SPX) are our own code. The few lines they share with other public
  bundles are listed, with dates, under SHARED LINES in bv_sched/ink2x_provenance.py.
"""
