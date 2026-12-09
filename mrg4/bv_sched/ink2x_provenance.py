"""Provenance (ink2x team, 2026-12-04).

Base: the public record bundle 4bc1c136 (miner 5HTEui, inkling2mini, content hash 28a1cd06...), unchanged except below.

Our change: bv_sched/tcache.py, lever A1 from our own tree-cache keeper (ink2x_own/keeper.py, SYNC_EVERY): the per-step
HiCache ready-count exchange between the two ranks runs on every 8th scheduler step only (exact; which steps exchange
depends on the step count alone). Added the SYNC_EVERY constant and a `_sync_hicache_ready_counts` override on the
cache class.

r4kvp (2026-12-05), one exact KV8 latency move, our own code: the INT8 verify-partials kernel (bv_core/kv8.cuh,
kv8x.cuh) gets a kEarly instance with its PDL wait below the prologue and the first pages' copies, served only where
KV8's boot check (kv8._check_early) finds it bit-equal to the wait-first instance. The idea of an earlier wait was
seen in the public bundle aeca4286 (5EFNiX); its code shares no line with ours. r4kvp's second move, the step's KV8
plan on a side stream (PLAN_SIDE / FORK_LAYER, ported from aeca4286's kv8.py), was removed on 2026-12-06.

r4mm1 (2026-12-06), own code: bv_moe/msn.py quantize(). MQ7: the extend MoE's NVFP4 re-quantization of the SwiGLU rows
  (between msn3 / msn w13 and w2) with one 16-column block a lane and seven routed rows a program (_quantize_rows7)
  instead of one warp per four rows: the same swq3._store_block arithmetic, bit-equal Q and YAmax (prepare checks five
  sizes direct and graph-replayed, ranks agree, else today's _quantize_sorted). H200 graph replay 288 tokens
  7.9 -> 4.8 us, 512 tokens 9.5 -> 6.8, 1,024 tokens 12.5 -> 10.3 a visit.

r4f1a (2026-12-06), own code: bv_core/mxa.py, dn1.py, spi.py. (1) MXA's large-row launch configurations of _down1
(3 controllers, from 4,097 rows) and _a6_side (3 queries, 4,097..9,216 rows) also below 12,289 rows, where SPI's
attention parts run (8,192 rows a part at a 32K chunk): same BLOCK_K and K order, bit for bit the base's (mxa's boot
check now covers 4,104 / 8,192 / 9,208 rows too). (2) SPI's MLP side without its push (SPF's split visits) makes the
rank's own rows in one part instead of 0.8 / 0.2 parts; SPF's boot check compares it with the unsplit steps.
H200, real layer-8 weights: two 8K attention parts 1,062 -> 884 us, MLP side 538 -> 454 us a loop visit.

r4f1b (2026-12-06), own code: bv_core/spi.py (SPG). The global loop visits (global core layers, passes 2-3) split
like SPI's local loop visits: each rank makes the attention side (stock attn_res of the 3 attention queries,
a6_controllers with own destinations, q / k / v input norms) on its own rows in SPI's parts and pushes them, and SPF's
begin_split takes the MLP side, router and reduce-scatter on own rows. Same kernels on row slices: boot-checked bit for
bit against the unsplit chain (3 sizes, both ranks, repeats), rank-agreed; fixed serving rule (SPG_TAKE).

r4f1c (2026-12-06), own code: bv_core/pree.py, lpn.py. PREE (r4s5) prepared from the first local attention module's
prepare, before SST had a verdict, so its boot check always read "SST is off" and PREE never served. Its prepare now
waits for SST (lpn calls pree.after_sst() right after sst.prepare, every rank alike); the check itself is unchanged.

r4kw48 (2026-12-06), own code: a per-cache key width for the far-KV shadow (bv_core/kv8x.py KBITS_BY_CACHE). The
global cache of layer 11's first pass keeps 8-bit keys; the other seven store 4-bit keys; values stay 4-bit. The quantizer
takes a per-cache mask (each width's arithmetic unchanged), each cache's arena and reader follow its width, and the boot
checks run on a cache of every width. Why cache 1: with 4-bit keys our own warm checks of 2026-12-04 failed at layer
11 (checks c31p / c32p worst 0.6988, r4fb worst 0.7227 at layer 11) and 8-bit keys passed (r4fk worst 0.9382). The
per-cache form was written on 2026-12-06, after we had read the BITS table in the kv8.py of the public bundle
aeca4286 (5EFNiX), whose cache choice is the same (it widens keys and values of that cache; we widen keys only).

r4w3g (2026-12-06), own code: bv_core/spi.py, lpn.py. SPG's boot check also captures the split global attention side
in a CUDA graph and replays it twice into a NaN-poisoned buffer (the prefill graphs serve these visits), bit for bit
against the unsplit chain; and every global core layer is checked again at its prepare with its own q / k / v norms
and controllers (eager and graph-replayed). SPG serves only layers whose own check passed; any failure: today's path.

r4w4g (2026-12-06): r4w3g without r4d1a2 / r4d1c (RIK as in r4kw, no RKS / RKN).

r4x19 (2026-12-06), own code: bv_moe/mfr.py, frc.py, mgx.py, msn.py, bv_dense/pg.py. Fixed serving rules where a boot's
timing verdict flipped between boots of the same code (189 lane boots tabulated). FRONT: MFR claims verify batches of
16 / 24 / 32 rows whenever FRC is on and serves them (before, only when MFR's own kernel won a tie against today's
chain), with its own check there: FRC's reference check at 32 rows, repeats and CUDA-graph replays bit-equal to the
eager launch, rank-agreed. MGX PIN_TAKE, N3N_PIN and PG PIN fix the takes of sizes whose measured gain sits at the
threshold. No new kernel; every earlier bit check and agreement stays; any failure leaves the timed verdict.

r4w4h (2026-12-06), own code, memory-safety fixes: (a) PREE (bv_core/pre_e.cuh, pree.py): a captured shape's
padding rows, which the engine maps to the last request, no longer count as readers of its old conv-cache rows (they
made the counter drift when that request had 1-2 rows); PREE's boot check adds such padded cases, eager, repeat and
graph replay, with the counters back at zero after each. (b) bounded reads in rel_proj_shear (padding rows' request
index) and pbc (shear window at an empty batch). (c) pure bounds: MP1 w_amax index, RFU / RFX / MFR / FRC expert ids,
SCN last end, moe_combine position range, CMN dest shape. Every change is the identity for the metadata served today.

r4s4 (2026-12-06), own code: bv_moe/rfp.py, rfu.cuh, rfu.py, bv_base/fake_quant_sorted.py. The route kernel also
writes src2dst and the sorted fake-quant launch zeroes the w13 row-amax buffer: two launches instead of four, bit for
bit (252 launches + graph replays at boot).

r4s5 (2026-12-06), own code: bv_core/pree.py, pre_e.cuh. PREE: the record's m1 prologue with both conv-cache updates
and the track copies in the same launch, extends up to 576 rows, bit for bit against stock's launches (70
comparisons, eager and graph-replayed).

r4w6 (2026-12-07): WBP and PEV removed (bv_sched/wbp.py deleted, its install lines in tcache.py removed); r4kvp's
plan side stream removed (bv_core/kv8.py); the BV_KV4_CFG environment read removed (bv_core/kv8a.py); LMQ serves by
a fixed rule once its row-error check passes, its boot timings logged only (bv_core/lmq.py); provenance corrected.

r4w7 (2026-12-07), own edits: KV8's shadow arena is sized once, from the free memory at the first global block's
prepare, by one rule in every engine (bv_core/kv8.py); the record's later growth step (grow(), run at the first
scheduler checkpoint and only in an engine that had captured a graph) is removed with its call in bv_sched/tcache.py.
The arena's size follows the free memory at that prepare, so it can differ between engines. Comment wording in
spe.py, arf.py, spi.py, tcache.py; kv8x.py states why cache 1 keeps 8-bit keys.

r4x07 (2026-12-06), own code: bv_core/pkv.cuh, bv_core/pkv.py (PKV), k2nodes.py, status.py, spf.py (SCW). PKV: the attention
prologue of a prefill visit of 1,024 .. 32,768 rows as two row-local launches: qr (q / rel scale + L2 clip, the global
layers' tau) and kv (the k / v short convolution with static or dynamic taps, k clip, v RMS norm), the second one
launched when the backend stores the visit's K / V and writing the pool rows itself (stock's store_kvcache launch,
and the global layers' six stock launches, go away). The record's bv_prem arithmetic for the local half, stock's
_sconv_prefill_kernel / QKL2ClipFwd / RMSNorm order for the global half. Boot: bits against stock's launches and
today's, eager, repeated and graph-replayed, rank-agreed; sizes by graph timing; today's launches otherwise. SCW: SPF's
attention-conv window launch takes the rows a block of a launch of the window's size (same kernel, same rows).

r4w8 (2026-12-07), own code: the node levers' native builds, and four stock JIT kernels a cold engine otherwise
builds at their first use (the MoE marlin GEMM, the route metadata, one sconv form, the custom all-reduce; k2nodes.py
_warm_stock), start at import and are joined in the tree-cache factory (k2nodes.py prebuild_wait, called from
bv_sched/tcache.py next to F8E's prebuild) inside the scheduler's init; an engine without CUDA graphs no longer runs
them inside its first forward. No lever, check or served path changes.

w8_c (2026-12-07), own code: bv_core/lmq.cuh, one fence.proxy.async.shared::cta before the consumer warps release a
W slot. The slot is read with generic loads and refilled by TMA; the fence orders the reads before the refill
(one-GPU slow-sink stress: today's kernel wrong in 92 % of 64-row launches, the fenced kernel exact in all).

BWA (w11_a, 2026-12-08), own code: bv_base/bootwarm.py and bv_base/bootwarm_table.py, called from k2nodes.py
prebuild_wait in the tree-cache factory (scheduler init, every rank, the audit engine and the timed engine alike).
It builds at boot the kernel variants the served path otherwise compiles at its first use in the first timed
window: stock's graph-buffer copy kernel for every count class of its two field layouts (small_copy), stock's
SWA page release for int32 and int64 page representatives, and a table of recorded Triton specialisations
handed to Triton's own preload (no sampling, speculative or scheduler module is imported). Every call
runs the stock function on scratch tensors of its own (no engine object read or written, no thread, no
collective, no file of its own); the served calls then find the same compiled variants. No lever, check or
served value changes.

SHARED LINES (lines this tree adds over the record that also stand verbatim in another public bundle, checked on
2026-12-06 against the 26 other public trees we hold):
  bv_sched/tcache.py, F2 (_shm_count_exchange and its install): the conditions and imports are stock SGLang's own
    (UnifiedRadixCache._shm_count_exchange, which opens the engine's ShmTagExchange); F2 was written 2026-11-30 in
    our own fast_paths.py. The public bundles be1dd633, aeca4286 and e9ee5bf9 (grs.py) hold the same stock lines.
  bv_moe/f8e_ink.py: the swiglu() wrapper's signature equals swiglu() in decode_gemm2.py of the public bundle
    0b61d32e (5CDMUf, v75b), which we had read on 2026-12-01; the code is ours. Fifteen of its FP8 store / load lines
    and kv8x.cuh's three 8-bit key-pack lines (the 8-bit form of the record's own 4-bit lines) also stand in
    aeca4286 / be1dd633 / e9ee5bf9; ours were in our tree of 2026-12-04 07:03 UTC, while those bundles were not
    public yet (be1dd633 and aeca4286 were still pending, i.e. sealed, on 2026-12-05 03:36 UTC; e9ee5bf9 came later).
  The other shared lines are API calls, imports and asm idioms common to many bundles (moe_route.py, k2nodes.py, rel_proj_shear.py, pree.py,
    pre_e.cuh, lmq.cuh, rfu.cuh, spe.py, r4r.py, p1_ink.py, pkv.py).
  bv_core/lmq.cuh, w8_c's W-slot fence: asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); also stands in
    the public bundle 7c4a6e6c (5Do2mv). It is one PTX instruction in its canonical inline-asm form (PTX ISA, memory
    consistency model, proxies: a proxy fence is required between generic-proxy and async-proxy accesses of the same
    location; CUTLASS's fence_view_async_shared emits the same line), added from w8_c's own root-cause analysis of the
    LMQ W-slot reuse (our report wave8/03, 2026-12-07), not taken from any bundle.
  bv_core/kv8.py note(): two lines are the record's own with its growth clause taken out (r4w7); the public bundle
    852fd485 (5DtG7a) holds the same two lines.

FILES that differ from the public record 4bc1c136 (163 files), generated from this tree when it was built; every
other file of the record is unchanged:
  changed  manifest.toml                    the bundle id and the CUDA sources the levers below add
  new      bv_base/bootwarm.py              BWA (w11_a): the boot warm-all step
  new      bv_base/bootwarm_table.py        BWA (w11_a): the recorded Triton preload table
  changed  bv_base/fa4_split.py             its stream from gbench (r4st)
  changed  bv_base/fake_quant_sorted.py     S4 (r4s4)
  changed  bv_base/moe_combine.py           r4w4h (position range bounded)
  changed  bv_base/moe_route.py             F8E (r4f8e), R4R-1 (bv_moe/r4r.py), S4 (r4s4)
  changed  bv_base/rel_proj_shear.py        r4w4h (padding rows' request index bounded)
  changed  bv_base/twoshot_prefill.py       SPE's hook (bv_core/spe.py)
  changed  bv_core/a6.py                    MXA's hook (r4mixa)
  changed  bv_core/ard.py                   R4R-C (bv_core/r4rc.py)
  changed  bv_core/arf.py                   r4w7 (message wording)
  changed  bv_core/axc.py                   its stream from gbench (r4st)
  changed  bv_core/cmn.py                   r4w4h (CMN dest shape checked)
  changed  bv_core/dn1.py                   MXA (r4mixa), MXA8 (r4f1a)
  new      bv_core/fa8m.cuh                 FA8M (w11_c): FP8 far + near attention kernel (described in bv_core/fa8m.py)
  new      bv_core/fa8m.py                  FA8M (w11_c; replaces FA8G's fa8g.py / fa8g.cuh), declared LOSSY
  changed  bv_core/gbench.py                r4st (stream(): one check stream a device; side(): registered side streams)
  changed  bv_core/gfa.py                   r4fin3; FTW (r4x09); its stream from gbench (r4st)
  changed  bv_core/kv8.cuh                  r4kvp (kEarly instance)
  changed  bv_core/kv8.py                   r4kvp (kEarly's boot check), r4kw48; r4w7 (no arena growth)
  changed  bv_core/kv8a.py                  r4kvp, r4kw48; r4w6 (environment read removed)
  new      bv_core/kv8x.cuh                 KV8X (the far-KV shadow reader, described in bv_core/kv8x.py), r4kvp (kEarly instance)
  new      bv_core/kv8x.py                  KV8X, r4kw48
  changed  bv_core/lcf.py                   its stream from gbench (r4st)
  changed  bv_core/lhp.py                   LMQ's hook (r4lmt)
  new      bv_core/lmq.cuh                  LMQ (r4lmt, described in bv_core/lmq.py)
  new      bv_core/lmq.py                   LMQ (r4lmt); r4w6 (fixed serving rule)
  changed  bv_core/logits.py                LMQ's prebuild (r4lmt)
  changed  bv_core/lpn.py                   r4fin3, SPG (r4f1b, r4w3g), PREE's prepare order (r4f1c)
  changed  bv_core/mp1.cuh                  r4w4h (MP1 w_amax index bounded)
  new      bv_core/mxa.py                   MXA (r4mixa), MXA8 (r4f1a)
  changed  bv_core/ovl.py                   F8E (r4f8e); its stream from gbench (r4st)
  changed  bv_core/pbc.py                   r4w4h (shear window bounded at an empty batch)
  new      bv_core/pkv.cuh                  PKV (r4x07)
  new      bv_core/pkv.py                   PKV (r4x07); its stream from gbench (r4st)
  changed  bv_core/pre.py                   PREE (r4s5)
  new      bv_core/pre_e.cuh                PREE (r4s5); r4w4h (padding rows no longer count as conv-cache readers)
  new      bv_core/pree.py                  PREE (r4s5, r4f1c); r4w4h (padding rows no longer count as conv-cache readers, padded boot cases); its stream from gbench (r4st)
  changed  bv_core/pro4.py                  its stream from gbench (r4st)
  new      bv_core/r4rc.py                  R4R-C (described in its docstring)
  changed  bv_core/scn.cuh                  r4w4h (SCN last end bounded)
  changed  bv_core/scp.py                   its stream from gbench (r4st)
  new      bv_core/spe.py                   SPE / SPX (r4spx); its stream from gbench (r4st)
  new      bv_core/spf.py                   SPF (r4spf1, r4spf2, r4spf3), SCW (r4x07); R4C1S (r4x02); SPF_ARN2 (r4x05)
  new      bv_core/spf_ar1.cuh              SPF (r4spf1), AR1A (r4ar1a)
  new      bv_core/spf_scn.cuh              SPF (r4spf1)
  changed  bv_core/spi.py                   r4fin3 (fixed timing choices), one-part MLP side (r4f1a), SPG (r4f1b, r4w3g); its stream from gbench (r4st)
  changed  bv_core/status.py                PKV's status line (r4x07)
  changed  bv_core/ws1.py                   its stream from gbench (r4st)
  changed  bv_dense/dg.py                   its stream from gbench (r4st)
  new      bv_dense/opf.cuh                 OPF (w11_b): FP8 o_proj inside the reduce-scatter (described in bv_dense/opf.py)
  new      bv_dense/opf.py                  OPF (w11_b), declared LOSSY
  changed  bv_dense/pg.py                   PIN (r4x19); its stream from gbench (r4st)
  new      bv_dense/ufc.cuh                 UFC / UFC-KV (w11_b): fused q codes, FP8 K / V (described in bv_dense/ufc.py)
  new      bv_dense/ufc.py                  UFC (exact q part) / UFC-KV (w11_b), UFC-KV declared LOSSY
  changed  bv_moe/cut.py                    SPX (r4spx)
  new      bv_moe/f8e_ink.py                F8E, PT (r4pt), r4fin3; R4C1S + LAY2 (r4x02); its stream from gbench (r4st)
  changed  bv_moe/f8m.py                    MX8Q's hooks (r4mx8)
  changed  bv_moe/fnv.py                    its stream from gbench (r4st)
  changed  bv_moe/frc.cuh                   r4w4h (expert ids bounded)
  changed  bv_moe/frc.py                    FRONT (r4x19)
  new      bv_moe/ink2x_provenance.py       this provenance
  changed  bv_moe/mfr.cuh                   r4w4h (expert ids bounded)
  changed  bv_moe/mfr.py                    FRONT (r4x19); its stream from gbench (r4st)
  changed  bv_moe/mgx.py                    PIN_TAKE (r4x19)
  changed  bv_moe/msn.py                    MQ7 (r4mm1); N3N_PIN (r4x19); its stream from gbench (r4st)
  new      bv_moe/mx8q.py                   MX8Q (r4mx8)
  changed  bv_moe/nodes.py                  its stream from gbench (r4st)
  new      bv_moe/r4dm.py                   R4DM (described in its docstring); NO_LOSS (r4r0)
  new      bv_moe/r4dm_g13.cuh              R4DM
  new      bv_moe/r4r.py                    R4R-1 (described in its docstring)
  changed  bv_moe/rfp.py                    S4 (r4s4); its stream from gbench (r4st)
  changed  bv_moe/rfu.cuh                   S4 (r4s4); r4w4h (expert ids bounded)
  changed  bv_moe/rfu.py                    S4 (r4s4)
  changed  bv_moe/rfx.cuh                   r4w4h (expert ids bounded)
  changed  bv_moe/spc3.py                   SPX (r4spx)
  changed  bv_moe/spx.py                    its stream from gbench (r4st)
  changed  bv_moe/vcut.py                   R4DM's hook
  changed  bv_moe/w4.py                     r4fin3 (LOW_ON)
  changed  bv_node/k2nodes.py               the prepare / prebuild / forward hooks of F8E, R4DM, PREE and the other levers named here; r4w8 (prebuild_wait, _warm_stock); PKV / SCW (r4x07); FTW (r4x09); its stream from gbench (r4st); BWA (bootwarm.warm_all in prebuild_wait)
  new      bv_sched/ink2x_provenance.py     this provenance
  new      bv_sched/p1_ink.py               P1
  new      bv_sched/p2_ink.py               P2 (joint-forward hold, asked before P1)
  changed  bv_sched/rf2.py                  P1's hook, P2's hook; r4st (stream handles in RF2's line)
  changed  bv_sched/tcache.py               A1 and F2 (our tree-cache keeper, entries above), F8E's prebuild; r4w7 (growth call removed); r4w8 (node builds joined in the factory)

R4C1S (2026-12-06, H200): FP8E's activation scales of both DeepGEMM products (w13's operand: _fq8v / _fq8 and SPF's
  _fq8o / _fq8p; w2's: _sw9 / _sw8 / _y8 / _h8) written column-major ([K / 128, M_CAP] memory, the [M_CAP, K / 128]
  view handed to DeepGEMM), so DeepGEMM's m_grouped_fp8_gemm_nt_contiguous skips its per-call transpose_fp32 (measured
  15 us w13 + 12 us w2 a 32K visit; w13 + w2 -27..-31 us duty-cycled, ~-1.2 ms a 32K chunk). Same values -> the same
  products bit for bit (prebuild compares DeepGEMM with column- vs row-major scales; failure -> row-major as before).

r4x02 (2026-12-06), own code: r4c1s (column-major FP8E activation scales, see its note) + LAY2: the FP8E call's
  padded layout by _lay2 (Pos filled per expert group, coalesced; ends / poffs) and _s2p (each route's padded row
  gathered from Pos) in place of the p2s fill + _lay (a 128-group search per route); the same int32 layout, checked
  bit for bit against _lay on 34 plans (eager + repeat at prebuild, a CUDA graph replay at the first prepare, both
  ranks agree; else _lay). H200, real prefill routing, a 32K visit: layout 53.5 -> 4.6 us (-49..-50 us).

r4r0 (2026-12-06), own flag: bv_moe/r4dm.py NO_LOSS 1.01 -> 1e9 (R4DM's core-expert L2 prefetch beside the router served
  whenever its bit checks pass on both ranks; its isolated boot timing, which has no router to overlap, no longer gates).

r4x09 (2026-12-06), own code: bv_core/gfa.py (FTW). The far call of the cold global attention runs on FA4's 192-row
query tiles (FT, in the base for the classes near 4,096 .. 25,344 rows) for the full chunk's class as well (28,544
rows and more). Same FA4 kernel and bits; the class is boot-checked at the engine's shape (64 slots, query blocks of
8,192 rows, a block without far keys) against the 128-row tiles, bit for bit, eager with repeats and captured in a
CUDA graph and replayed twice; rank-agreed; any failure leaves the 128-row tiles. No timing gate (fixed rule).

r4x05 (2026-12-06), own code: bv_core/spf.py (SPF_ARN2). SPF served a prefill visit only when ARN's boot race had picked
ARX for the visit's mix layout. For the layout of prelude layers 1-5 (2 sources, 1 query, addend) the race picks ARN's
exact-tile kernel _arn2 by about 1 % (42.0 vs 42.4 us at 8,192 rows), and then those 5 visits of every 18,432 ..
32,768-row chunk ran the full-row path: the o_proj all-reduce instead of the reduce-scatter, and the conv, mix, router
and quantize on every row on both ranks. SPF now also serves them, with the same _arn2 kernel launched on this rank's
rows (one program a row, so each row gets the bits of the full-row call). Boot check on each rank for both ranks' row
ranges (7 layouts / sizes, 18,432 .. 32,768 rows): eager, repeated into a poisoned output and CUDA-graph replayed, bit
for bit against ARN's exact call on every row, nothing written outside the rows; rank-agreed; any failure leaves
today's path. Measured: 39 SPF visits a 29K-row forward in the boots that lost the race, 44 in those that won (the
engine's SPF counters, 2026-12-06 lane boots); a declined visit costs 226 us = about 1.1 ms a 32K chunk (cold-chunk
trace).

r4st (2026-12-07), own code: bv_core/gbench.py (stream, side), bv_sched/rf2.py (stream handles in RF2's line) and the
stream lines of the boot checks and side streams in 22 other files. torch hands out the streams of one priority round-robin from a pool
of 32. The scheduler's forward stream and, later, its copy stream come from that pool, and our boot checks took a new
pool stream at every call, so the number taken between the two was arbitrary: in r4s0's two lanes (2026-12-07) the copy
stream was the forward stream and RF2 logged OFF. Now every boot check and timing of ours uses one stream a device, made
once, and every lever that keeps a side stream (OVL, SPE, PG, FQO, FA4S, PFX, M15, SPI) takes a registered one, made with
bounded tries until it is none of ours and not the current stream. Every stream of ours is logged with its handle, and
RF2's line at the scheduler's first call also logs the forward and copy stream handles, so a boot log shows whether any
two coincide. No kernel or arithmetic changes.

r4sub1 (2026-12-07): r4w7 + 8 riders, applied in this order by our assembly script (every edit anchor-checked), each
described in its entry above; their measured effects, each alone:
  r4x02 (2026-12-06): FP8E's layout 53.5 -> 4.6 us a 32K visit (H200, real prefill routing) and DeepGEMM's per-call
    scale transposes gone (-27..-31 us a visit): about -3.4 ms a 32K chunk (sum of the measured parts).
  r4r0 (2026-12-06): +0.55 % score against r4kw, its base then, on two scoring lanes.
  r4x19 (2026-12-06): verify batches of 16 / 24 / 32 rows on FRC's one-launch MoE front in every boot (6.7 vs 10.3 us a
    visit); the lanes whose boot had picked it by chance decoded +0.47 % faster at load 6 (19 against 92 runs).
  r4x07 (2026-12-06): H200, CUDA-graph replay: attention prologue + KV store -2.92 ms and SCW -0.22 ms a 32K chunk
    (-1.65 ms a 16K chunk), bit-identical.
  r4x09 (2026-12-06): the cold far attention on 192-row tiles: -1.7 / -4.6 / -9.0 ms a 32K chunk at prefix 0 / 32K / 64K
    (measured in context).
  r4x05 (2026-12-06): SPF serves 44 visits of a large prefill forward in every boot (39 in the boots that lost ARN's
    race): about -1.1 ms a 32K chunk in those boots.
  r4st (2026-12-07): the boot takes a fixed, small number of pool streams, whatever riders are present; without it
    r4s0's two lanes booted with the scheduler's copy stream equal to its forward stream (RF2 OFF) and scored +2.63 %,
    the same as r4x02 alone; with it r4s2's two lanes booted with RF2 ON and seven streams of ours per device, none of
    them the forward or the copy stream (every handle is in the boot log).
  r4w8 (2026-12-07): bench pair 67, every cache empty: an engine without CUDA graphs reaches its first checkpoint 353 s
    after it is ready, against 576 s for r4w6 and 590 s for r4top2; the wait was one lazily built stock SGLang kernel
    (moe_wna16_marlin) and three smaller stock kernels, now built by threads started at import and joined in the
    tree-cache factory before serving; nothing is served differently and no lever check moved.

r4sub1l (2026-12-07), own code: bv_core/fa8g.py + fa8g.cuh (FA8G). THIS LEVER IS LOSSY: the far call of the cold
global attention computes QK^T and P.V on FP8 e4m3 tensor cores (r4fa8's kernel; Q, K, V and P rounded to a 3-bit
mantissa, FP32 softmax and sums) instead of FA4 BF16, and is not bit-identical to the base. A measurement tree;
it ships only on the owner's word. Measured 2026-12-06 (one real-text request of 100,000 tokens, every layer call
compared with stock on both ranks, 48 served far calls): far output row error mean 2.5-4.4 % (p99 5-12 %); attention
output after the merge with the exact near part and the gate mean 1.1-2.1 %, p99 3.2-6.6 %, at most 0.024 % of rows
over 15 %. Measured 2026-12-07 with and without the lever on the same real-text request of 70,000 tokens (r4s2,
16 served far calls a rank): the global layers' token rows are 1.5-5.0 % off stock without the lever and 1.7-5.2 %
with it (+0.1 to +0.5 points a call); the share of rows inside 15 % is at most 0.0016 lower (0.9953 against 0.9969
at the lowest call). Random data: 3.9 %. On real Q / K / V the logits (QK) carry 93-96 % of the far error, P.V
26-31 % (emulation, layer 23).
It serves inside the prefill CUDA graphs: a device-side plan decides per call (one request, its query blocks in
order, the deepest block between 16,384 and 131,072 far keys); FA4 serves every other call as before, bit for bit.
Persistent buffers (184 MB a rank, made after the decode far-KV shadow has sized its arena, so decode's shadow is
the base's), every index from engine tensors clamped on the device, no stream and no thread of its own (gbench.stream
for the boot check), boot checks on every rank (row error against FA4 BF16: mean <= 0.06, max <= 0.12, LSE <= 0.05; a
declined call bit-equal to today's, eager and graph-replayed), rank-agreed verdict, a fixed rule (nothing decided
on a timing); any failure leaves FA4. Same precision class as F8D / F8E.

P2 (2026-12-07; rule by w7_c, code by w8_b; r4x522), own code: bv_sched/p2_ink.py, asked by rf2.py after the record's
decision and before P1 (P1 is kept and asked only when P2_ON is False). While one request is queued, it holds it (a
decode step runs instead of the prefill pass) for at most 16 passes as long as a request that left the running batch
has not yet been matched by a newly queued one (an unmatched departure counts for 24 passes) and at least 3 requests
decode; stock then admits the queued requests into one prefill forward, whose fixed cost is paid once. Written from
the engine source at the contest pin (managers/scheduler.py get_next_batch_to_run and _should_defer_prefill,
managers/schedule_batch.py) and our own P1. It reads the running batch's and the queue's requests only as members of
sets (no field of any request: no token ids, lengths or generation settings), the queue length, whether a chunked
request is in flight, and a pass counter: the same on every tensor-parallel process, no clock. Exact: the same
requests with the same tokens; only which requests share a prefill forward changes. No guard of its own: a fault in it
takes the engine down.

r4x524b (2026-12-08; w11_b), own code. THESE LEVERS ARE LOSSY (declared, the F8D / F8E / FA8G precision class): UFC:
bv_dense/ufc.py + ufc.cuh. ARX's attention-side kernel (bv_core/arx.cuh MODE 0, the same BF16 rows bit for bit) also
writes the E4M3 codes and FP32 scales of every 128-column group of the rows it stores, with the arithmetic of sglang's
per-token-group quantizer (bit-equal, checked at boot on every row); F8D's DeepGEMM products of the visits ARN feeds
(from 5,632 / 9,728 rows) read them instead of a quantize pass: the q part is EXACT (the same output bits). LOSSY part
(UFC_KV): the K / V projections of the three-source visits ARN feeds (global layers outside loop passes 1-2) run on
FP8 from the k / v codes with F8D's weight codes, F8D's precision class (boot bound: row error mean <= 8e-2, worst <=
1.6e-1 against BF16; w4_20 measured FP8 K / V in all 28 three-source visits with the contest's per-row check on real
text: no window moved). OPF: bv_dense/opf.py + opf.cuh. LOSSY: the o_proj product of the cold reduce-scatter visits
(SPF + AR1, 16,384+ rows, every local layer but 12) on FP8 e4m3 tensor cores inside bv_spf_ar1's exchange kernel (same
tiles, slots, sequence words and keys; BF16 partial sums on the link as before): the input as E4M3 of 32 * a (|a| <=
sqrt(128) by the value norm, convex attention weights and sigmoid gates), the weights E4M3 with one scale a layer (3.5
MB a layer). Layer 12 keeps BF16 (w4_20: FP8 o_proj moved only its prefill window, 0.949 -> 0.884-0.895). Boot:
quantize bit-equal to torch's E4M3 cast, product against FP32 on the codes <= 1.5e-2 and against BF16 mean <= 6e-2 /
worst <= 1.2e-1, repeats and graph replays bit-equal, two-rank reduce-scatter = all-reduce on own rows, AR1 intact
after, slots empty, rank-agreed. SHARED LINES: six lines of opf.cuh also stand in the public bundle e1c6b51c (5DtG7a):
the e4m3 wgmma instruction string and its operand list, the stage-bytes constant, the descriptor line, the k32 loop
and one Params store. opf.cuh is our own bv_spf_ar1 (bv_core/spf_ar1.cuh, in our bundles since r4spf1) with the
minimal edits any e4m3 port of it makes (PTX ISA wgmma.mma_async .e4m3 form, BK = 128 bytes, +2 descriptor units a k32
step), written by w11_b from that file and the PTX ISA; no other bundle was opened. Nothing is decided on a timing or
on device data (shapes, boot verdicts, the visit); eager calls and the prefill CUDA graphs take the same path; any
failed check leaves today's path.

FA8M (2026-12-08, w11_c), own code: bv_core/fa8m.py + fa8m.cuh replace bv_core/fa8g.py + fa8g.cuh. THIS LEVER IS
LOSSY (declared; the precision class of FA8G, F8D, F8E): (1) the far call of the cold global attention runs FA8G's FP8
e4m3 kernel with a softmax that keeps no running max: the first tile sets each row's reference from its exact max,
later tiles are exponentiated against it, and a tile whose packed P codes reach e4m3's top code moves the reference
by an exact power of two (P, O and the sums scaled by 2^-k) or, for a logit beyond 120 binades, is recomputed and
taken with its exact max; no P saturates in a P.V product. (2) The near call of the same split (causal, the relative
bias of distances 0..1023) runs on the same e4m3 Q and K / V^T instead of RIK near BF16, the bias made in the kernel
from the rel-logit inputs and RIK's projection table (bf16 products, as the presheared path stores them). A
device-side plan decides per call: the far call as FA8G (one request, its query blocks in order, the deepest block
between 16,384 and 131,072 far keys), the near call only where the far call is FP8 and every block starts on a
128-key tile; FA4 and RIK near serve every other call as before, bit for bit. Boot checks on every rank against FA4
(far) and RIK near (near): row error mean <= 0.06, max <= 0.12, LSE <= 0.05; graph replays bit-equal to the eager
runs; declined calls bit-equal to today's; rank-agreed verdicts; a fixed rule. Buffers 195 MB a rank (FA8G: 184),
made after the decode far-KV shadow has sized its arena. Error on synthetic data (a CPU emulation of the kernels'
arithmetic, 2026-12-08, no GPU run yet): the far call's softmax without the running max adds 0.2-2 % (relative)
to FA8G's own row error; the near call on FP8 brings rows whose mass sits in the near keys into FA8G's class
(merged attention output 2-5 % row error on synthetic data where FA8G alone left them exact). Measured 2026-12-08 on
one H200 at the cold chunk's far / near call shapes (32,768 rows, 64 slots, prefix 0 / 32K / 64K, synthetic data):
far row error +0.6-1 % relative over FA8G's; near against RIK near 0.039 mean (unit data) / 0.10-0.11 (peaky data,
where FA8G's far is 0.105-0.122); the split 3-12 % shorter in a power-capped mix. Not measured on real text.
Ships only on the owner's word. Shared lines: fa8m.cuh / fa8m.py keep three lines of FA8G's own files that
also stand in other public bundles (a wgmma inline-asm idiom, a loop header, a torch.Generator call); they were in
this tree's fa8g.cuh / fa8g.py before and moved with the code.
"""
