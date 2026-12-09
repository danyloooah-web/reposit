#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>

// FA8M (w11_c, 2026-12-08): LOSSY, FA8G's precision class (declared). FA8G's FP8 e4m3 far kernel (bv_core/fa8g.cuh of
// r4sub1l) with two changes, plus the near call of the same split on the same FP8 operands:
//  1. Softmax without the running max (MXF). Tile 0 takes its exact row max and sets the reference b = max - SET (log2
//     units; P = 2^(x - b), so P <= 2^SET there). Every later tile computes P = 2^(x - b) against that reference with
//     no max, no shuffle and no rescale. Saturation is detected on the packed e4m3 codes themselves: P >= 432 rounds
//     to 448 (code 0x7E), and code + 0x02 has bit 7 set exactly for codes 0x7E / 0x7F (two integer ops a word). Only
//     when a warp sees such a code (__any_sync; FA8M_RECOMPUTE 1: the warpgroup, bar.red.or) does the tile take the
//     slow path: each row's P max, k = ceil(log2 Pmax) - SET, and P, O, l scaled by 2^-k (exact powers of two) with
//     b += k; then the tile is packed again. P that would not fit an FP32 (a logit more than 120 binades above the
//     reference) cannot be rescaled: then the tile's S is recomputed from its e4m3 tiles, still in shared memory
//     (scalar fp32; FA8M_RECOMPUTE 1: the tensor cores), and the tile is taken FA8G's way (exact row max). Never on
//     real logit ranges; it keeps every input safe. So no P ever saturates in a P.V product, O and l only ever move by
//     exact powers of two on the common path, and the top of every row stays in 2^(SET-1) .. 2^8.75 (SET = 8: FA8G's
//     low-end headroom exactly; fa8m.py's 7 gives one binade of it for fewer slow tiles: the w11_c emulation found the
//     same error at SET 5..8 on every synthetic set). Far tile order: tile 0 (the oldest keys, where sink keys live), then from
//     the newest far keys down (ORDER = 1), so the rows' maxima are met in the first tiles and the slow path is rare.
//  2. NEAR = true: the near call of the split (keys [far_b, len_b) of each query block, causal, with the relative
//     bias of distances 0..1023 made in the kernel; RIK near's job) on the same e4m3 Q (FA8G's qprep) and K / V^T
//     (FA8G's prep, extended to the near keys of the deepest block). Tiles go from the diagonal down (tile n =
//     keys [pq0 - 128 n, +128), D0 = 128 n): tiles 0..8 carry the bias, tile 0 the causal mask. Producer warps 1-3
//     make each bias tile with mma.sync bf16 (R rows of 16 x the projection table of RIK, rel_proj in bf16, FP32
//     products rounded to bf16, the values the presheared path stores) and store it sheared (row i, column j = the
//     value for distance D0 + i - j) into a two-slot ring; the consumers add it in FP32.
// The plan kernel decides on the device per call: far as FA8G (one request, its blocks in order, the deepest block
// between MIN_KEYS and CAP_KEYS far keys); near only where the far serves and every block starts on a key tile
// (block start and near start multiples of 128). Every other kernel reads its plan word first and returns on 0; FA4
// (far) and RIK (near) then get the real query rows, on 1 none. Rows, keys, page ids and table indices are clamped on
// the device. plan[6..9] count slow / recompute events (far, near) of the call, for the boot check and the bench.
// Also from w8_a's FA8G v2 (measured error-neutral there): P.V accumulated over kPR = 8 tiles in the tensor cores
// before the fp32 add (FA8G: every tile).
namespace sglang::bv_fa8m {
#define DEV static __device__ __forceinline__

constexpr int kD = 128, kBM = 64, kBN = 128, kWG = 128;
constexpr int kTile = kBN * 128;  // bytes of a K or V^T tile (128 x 128 e4m3)
constexpr int kQ = kBM * 128;     // bytes of one warpgroup's Q tile
constexpr int kPB = 200;          // bias tile row pitch (bf16): 32 columns of store padding, the 128 read, 40 padding
constexpr int kBiasBytes = 128 * kPB * 2;
constexpr int kBiasTiles = 9;     // near tiles D0 = 0, 128, .., 1024 meet distances <= 1023 (the bias); D0 >= 1152 do not
constexpr int kTabLo = 256, kTabRows = 1792;  // RIK's table: row d + 256 = distance d (zero outside 0..1023)
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kLn2 = 0.6931471805599453f;
constexpr float kEvent = 432.0f;          // P >= 432 rounds to e4m3 448 = code 0x7E: the reference has to move
constexpr float kBadP = 1.329228e36f;     // 2^120: a P beyond this is not rescaled, the tile is recomputed
constexpr float kMasked = -1.0e30f;       // the bias of a key after the row (finite: no inf enters the tensor cores)
#ifndef FA8M_PREG
#define FA8M_PREG 40
#endif
#ifndef FA8M_CREG
#define FA8M_CREG 232
#endif
#ifndef FA8N_PREG
#define FA8N_PREG 56
#endif
#ifndef FA8N_CREG
#define FA8N_CREG 224
#endif
#ifndef FA8M_PR
#define FA8M_PR 8
#endif
// the tile recompute of the rare path: 0 = scalar fp32 from the e4m3 tiles in shared memory, event votes per warp
// (__any_sync; no wgmma outside the main pipeline, so ptxas has no reason to serialise it); 1 = the tensor cores,
// event votes per consumer warpgroup (bar.red: the wgmma is warpgroup-collective)
#ifndef FA8M_RECOMPUTE
#define FA8M_RECOMPUTE 0
#endif
#define FA8M_STR2(x) #x
#define FA8M_STR(x) FA8M_STR2(x)
// P.V tiles a wgmma accumulator holds before it is added into the fp32 output (FA8G: 1; w8_a measured 8 error-neutral:
// row difference to FA8G 4-6e-4, DeepSeek-V3's fixed-interval FP32 promotion); saves 7 of 8 of the 64 FADD a tile
constexpr int kPR = FA8M_PR;

DEV uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
DEV void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
DEV void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
DEV void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}
DEV void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}"
               ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
DEV void tma_2d(void* dst, const CUtensorMap* map, int x, int y, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               ::"r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(x), "r"(y) : "memory");
}
DEV void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
template <int N> DEV void fence_regs(float (&d)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i])::"memory");
}
DEV uint64_t desc_of(const void* p) {
  return (static_cast<uint64_t>((smem_u32(p) & 0x3FFFF) >> 4)) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
DEV float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEV uint32_t pack4(float v0, float v1, float v2, float v3) {
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(v1), "f"(v0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(v3), "f"(v2));
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}
DEV float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
DEV float bf_hi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
// bf16x2 word: hi in the upper half, lo in the lower half (PTX: the first source goes to the upper half)
DEV uint32_t bf16x2(float hi, float lo) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
// C (16 x 8 fp32) = A (16 x 16 bf16, row) . B (16 x 8 bf16, col)
DEV void mma_bf16(float& c0, float& c1, float& c2, float& c3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  const float z = 0.0f;
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
      : "=f"(c0), "=f"(c1), "=f"(c2), "=f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(z), "f"(z), "f"(z), "f"(z));
}
// 32-bit shared-memory word load / store by shared address (no generic 64-bit addressing)
DEV uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(a) : "memory"); return v; }
DEV void sts32(uint32_t a, uint32_t v) { asm volatile("st.shared.b32 [%0], %1;" ::"r"(a), "r"(v) : "memory"); }
// true on every thread of the 128-thread consumer warpgroup when v is true on any of them (named barrier `id`)
DEV bool wg_any(bool v, uint32_t id) {
  uint32_t r;
  asm volatile("{\n.reg .pred q, p;\nsetp.ne.u32 q, %1, 0;\nbar.red.or.pred p, %2, 128, q;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(r) : "r"(static_cast<uint32_t>(v)), "r"(id) : "memory");
  return r != 0u;
}
// two e4m3 bytes (low, high) -> fp32 (exact: e4m3 -> f16 is exact)
DEV float2 e4m3x2_f32(uint16_t v) {
  uint32_t h;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(v));
  float a, b;
  asm("{\n.reg .f16 lo, hi;\nmov.b32 {lo, hi}, %2;\ncvt.f32.f16 %0, lo;\ncvt.f32.f16 %1, hi;\n}" : "=f"(a), "=f"(b) : "r"(h));
  return make_float2(a, b);
}
DEV int ceil_log2(float p) {  // p normal, > 0
  const int b = __float_as_int(p);
  return ((b >> 23) & 0xFF) - 127 + ((b & 0x7FFFFF) != 0);
}

#define FA8M_ACC8(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3]), "+f"(d[i + 4]), "+f"(d[i + 5]), "+f"(d[i + 6]), "+f"(d[i + 7])
#define FA8M_ACC64 FA8M_ACC8(0), FA8M_ACC8(8), FA8M_ACC8(16), FA8M_ACC8(24), FA8M_ACC8(32), FA8M_ACC8(40), FA8M_ACC8(48), FA8M_ACC8(56)
#define FA8M_D64 "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, " \
  "%24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, "      \
  "%48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}"

// d (64 x 128 fp32) (+)= A (64 x 32 e4m3, smem) . B^T (128 x 32 e4m3, smem)
DEV void wgmma_ss(float (&d)[64], uint64_t a, uint64_t b, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 " FA8M_D64 ", %64, %65, p, 1, 1;\n}\n"
               : FA8M_ACC64 : "l"(a), "l"(b), "r"(scale_d));
}
// d (64 x 128 fp32) += A (64 x 32 e4m3, registers) . B^T (128 x 32 e4m3, smem)
DEV void wgmma_rs(float (&d)[64], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 " FA8M_D64 ", {%64, %65, %66, %67}, %68, p, 1, 1;\n}\n"
               : FA8M_ACC64 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b), "r"(scale_d));
}
#undef FA8M_ACC8
#undef FA8M_ACC64
#undef FA8M_D64

struct Params {
  float* out;          // (tokens, heads, 128)
  float* lse;          // (heads, tokens)
  const int* cu;       // nb + 1: the query blocks' rows
  const int* far;      // nb: far keys of each block (= the near call's first key)
  const int* nlen;     // nb: near keys of each block (near only: key end = far + nlen)
  const float* qd;     // heads: Q descale
  const float* kd;     // kv heads
  const float* vd;     // kv heads
  const int* plan;     // [0] far serves [1] max far keys [2] first row [3] end row [4] near serves [5] keys converted
  int* count;          // plan + 6: [0] far slow tiles [1] far recomputed tiles [2] near slow [3] near recomputed
  const uint32_t* r;   // near: rel-logit inputs (tokens, heads, 16) bf16, as words
  const uint2* tab;    // near: RIK's table (1792 rows of 16 bf16, word order 0 4 1 5 2 6 3 7), as 4 x uint2 a row
  int tokens, heads, group, fpad, tiles_per_block, nb_run;
  float scale_log2;    // softmax scale x log2(e)
};

template <bool NEAR, int ST>
struct Layout {
  static constexpr int Q_OFF = 0, K_OFF = 2 * kQ, V_OFF = K_OFF + ST * kTile, B_OFF = V_OFF + ST * kTile;
  static constexpr int BAR_OFF = B_OFF + (NEAR ? 2 * kBiasBytes : 0);
  static constexpr int NBAR = 1 + 2 * ST + (NEAR ? 4 : 0);
  static constexpr int BYTES = BAR_OFF + NBAR * 8 + 1024;
  static_assert(BYTES <= 227 * 1024, "shared memory");
};

template <bool NEAR, int ST, int SET, int ORDER>
__global__ void __launch_bounds__(3 * kWG, 1)
fa8m_kernel(const __grid_constant__ CUtensorMap qmap, const __grid_constant__ CUtensorMap kmap,
            const __grid_constant__ CUtensorMap vmap, const Params p) {
  static_assert(SET >= 4 && SET <= 8, "the reference keeps P <= 2^SET after a move; codes saturate above 2^8.8");
  using L = Layout<NEAR, ST>;
  extern __shared__ uint8_t raw[];
  uint8_t* base = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(raw) + 1023) & ~static_cast<uintptr_t>(1023));
  uint64_t* qfull = reinterpret_cast<uint64_t*>(base + L::BAR_OFF);
  uint64_t* full = qfull + 1;
  uint64_t* empty = full + ST;
  uint64_t* bfull = empty + ST;   // near: bias slot made (3 producer warps)
  uint64_t* bempty = bfull + 2;   // near: bias slot read (8 consumer warps)
  if (__ldg(p.plan + (NEAR ? 4 : 0)) == 0) return;
  int blk, qt, h;
  if constexpr (NEAR) {
    // grid (heads, query tiles x blocks): the last query tiles (the longest causal rows) first, all heads of a tile together
    const int nbr = max(p.nb_run, 1);
    h = blockIdx.x;
    blk = static_cast<int>(blockIdx.y) % nbr;
    qt = p.tiles_per_block - 1 - static_cast<int>(blockIdx.y) / nbr;
  } else {
    blk = blockIdx.x / p.tiles_per_block;
    qt = blockIdx.x % p.tiles_per_block;
    h = blockIdx.y;
  }
  if (qt < 0 || h >= p.heads) return;
  const int hk = h / p.group;
  // rows clamped to [0, tokens] before any arithmetic (no int overflow whatever the engine's tensors hold)
  const int r0 = min(max(__ldg(p.cu + blk), 0), p.tokens), r1 = min(max(__ldg(p.cu + blk + 1), 0), p.tokens);
  const int row0 = r0 + qt * 2 * kBM;
  if (row0 >= r1) return;
  int keys = 0, ntiles = 0, pq0 = 0;  // far: keys [0, keys); near: tile n = keys [pq0 - 128 n, pq0 - 128 n + 128)
  if constexpr (NEAR) {
    const int conv = min(max(__ldg(p.plan + 5), 0), p.fpad);  // keys [0, conv) were converted by prep
    const int fb = __ldg(p.far + blk), nl = __ldg(p.nlen + blk);
    if (fb < 0 || fb > p.fpad || nl < 0 || nl > p.fpad) return;
    const int len = fb + nl;
    pq0 = len - (r1 - r0) + (row0 - r0);  // the absolute position of row0
    // the plan checked all of this; here it only keeps every tile inside the converted keys
    if ((fb & (kBN - 1)) != 0 || (pq0 & (kBN - 1)) != 0 || pq0 < fb || len > conv || pq0 + kBN > ((conv + kBN - 1) & ~(kBN - 1)))
      return;
    ntiles = (pq0 - fb) / kBN + 1;
    keys = len;
  } else {
    const int kmax = min(max(__ldg(p.plan + 1), 0), p.fpad);
    keys = min(max(__ldg(p.far + blk), 0), kmax);
    ntiles = (keys + kBN - 1) / kBN;
  }
  const int nbias = NEAR ? min(ntiles, kBiasTiles) : 0;
  const int wg = threadIdx.x / kWG, t = threadIdx.x % kWG;
  if (threadIdx.x == 0) {
    mbar_init(qfull, 1);
    for (int s = 0; s < ST; ++s) { mbar_init(full + s, 1); mbar_init(empty + s, 2); }
    if (NEAR) {
      for (int s = 0; s < 2; ++s) { mbar_init(bfull + s, 3); mbar_init(bempty + s, 8); }
    }
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  __syncthreads();
  if (wg == 0) {
    if constexpr (NEAR) asm volatile("setmaxnreg.dec.sync.aligned.u32 " FA8M_STR(FA8N_PREG) ";\n" ::: "memory");
    else asm volatile("setmaxnreg.dec.sync.aligned.u32 " FA8M_STR(FA8M_PREG) ";\n" ::: "memory");
    if (t == 0) {
      mbar_expect_tx(qfull, 2 * kQ);
      tma_2d(base + L::Q_OFF, &qmap, h * kD, row0, qfull);
      tma_2d(base + L::Q_OFF + kQ, &qmap, h * kD, row0 + kBM, qfull);
      for (int n = 0; n < ntiles; ++n) {
        const int s = n % ST;
        if (n >= ST) mbar_wait(empty + s, ((n / ST) - 1) & 1);
        const int key0 = NEAR ? pq0 - n * kBN : ((ORDER && n > 0) ? ntiles - n : n) * kBN;
        mbar_expect_tx(full + s, 2 * kTile);
        tma_2d(base + L::K_OFF + s * kTile, &kmap, 0, hk * p.fpad + key0, full + s);
        tma_2d(base + L::V_OFF + s * kTile, &vmap, key0, hk * kD, full + s);
      }
    } else {
      if constexpr (NEAR) {
        if (t >= 32) {
          // bias tiles: warp pw (0..2) makes row sets pw, pw + 3, pw + 6; set s = rows 32 (s >> 1) + (s & 1) + 2 m,
          // m = 0..15 (one parity, so that both halves of every stored word belong to one row). For a set the
          // distances run from dbase = D0 + rs - 127 in 20 chunks of 8; lane (g, t4) gets C[m = g, g + 8][distance
          // dbase + 8 c + 2 t4 (+1)] = columns j, j - 1 with j = 2 m + 127 - 8 c - 2 t4: one aligned bf16x2 word.
          const int pw = t / 32 - 1, lane = t % 32, g = lane / 4, t4 = lane % 4;
          uint32_t A[3][4];
#pragma unroll
          for (int u = 0; u < 3; ++u) {
            const int set = min(pw + 3 * u, 7);
            const int rs = 32 * (set >> 1) + (set & 1);
            const int ra = min(row0 + rs + 2 * g, r1 - 1), rb = min(row0 + rs + 2 * g + 16, r1 - 1);
            const uint32_t* pa_ = p.r + (static_cast<int64_t>(ra) * p.heads + h) * 8;
            const uint32_t* pb_ = p.r + (static_cast<int64_t>(rb) * p.heads + h) * 8;
            A[u][0] = __ldg(pa_ + t4);
            A[u][1] = __ldg(pb_ + t4);
            A[u][2] = __ldg(pa_ + t4 + 4);
            A[u][3] = __ldg(pb_ + t4 + 4);
          }
          for (int n = 0; n < nbias; ++n) {
            const int slot = n & 1;
            if (n >= 2) mbar_wait(bempty + slot, ((n >> 1) - 1) & 1);
            const uint32_t sw = smem_u32(base + L::B_OFF + slot * kBiasBytes);
#pragma unroll
            for (int u = 0; u < 3; ++u) {
              const int set = pw + 3 * u;
              if (set < 8) {
                const int rs = 32 * (set >> 1) + (set & 1);
                const int dbase = n * kBN + rs - 127;
                const uint32_t w0 = sw + ((rs + 2 * g) * kPB + 32 + 2 * g + 126 - 2 * t4) * 2;  // byte address, chunk 0
                const uint32_t w1 = sw + ((rs + 2 * g + 16) * kPB + 32 + 2 * g + 142 - 2 * t4) * 2;
#pragma unroll 4
                for (int cc = 0; cc < 20; ++cc) {
                  const int idx = min(max(dbase + 8 * cc + g + kTabLo, 0), kTabRows - 1);
                  const uint2 bw = __ldg(p.tab + idx * 4 + t4);
                  float c0, c1, c2, c3;
                  mma_bf16(c0, c1, c2, c3, A[u][0], A[u][1], A[u][2], A[u][3], bw.x, bw.y);
                  if (n == 0) {  // the diagonal tile: keys after the row are masked
                    const int e = dbase + 8 * cc + 2 * t4;
                    if (e < 0) { c0 = kMasked; c2 = kMasked; }
                    if (e + 1 < 0) { c1 = kMasked; c3 = kMasked; }
                  }
                  sts32(w0 - 16 * cc, bf16x2(c0, c1));
                  sts32(w1 - 16 * cc, bf16x2(c2, c3));
                }
              }
            }
            __syncwarp();
            if (lane == 0) mbar_arrive(bfull + slot);
          }
        }
      }
    }
    return;
  }
  if constexpr (NEAR) asm volatile("setmaxnreg.inc.sync.aligned.u32 " FA8M_STR(FA8N_CREG) ";\n" ::: "memory");
  else asm volatile("setmaxnreg.inc.sync.aligned.u32 " FA8M_STR(FA8M_CREG) ";\n" ::: "memory");
  const int c = wg - 1, warp = t / 32, lane = t % 32, g = lane / 4, t4 = lane % 4;
  const uint32_t bar = 1 + c;  // named barrier of this consumer warpgroup (the event vote with FA8M_RECOMPUTE 1)
  (void)bar;
  const float sc = __ldg(p.qd + h) * __ldg(p.kd + hk) * p.scale_log2;
  const float neg = __int_as_float(0xff800000);
  float o[64], s[64], ot[64];  // ot: up to kPR tiles' P.V from the tensor cores, added into o in fp32 every kPR tiles
#pragma unroll
  for (int i = 0; i < 64; ++i) o[i] = 0.0f;
  float b0 = 0.0f, b1 = 0.0f, l0 = 0.0f, l1 = 0.0f;  // reference (P = 2^(x - b), x the logit in log2 units), row sums
  mbar_wait(qfull, 0);
  const uint64_t dq = desc_of(base + L::Q_OFF + c * kQ);
  uint32_t pa[16];
  // near: tile n's bias straight into the S accumulator, in accumulator units (x log2e / sc), before its QK wgmma
  // (scale_d = 1 then: S = bias + Q K^T, and the softmax treats the tile as a plain one). The words of this thread in a
  // slot: CTA rows c 64 + 16 warp + g (s[4k], s[4k+1]) and + 8 (s[4k+2], s[4k+3]), columns 8k + 2 t4 (+1)
  const int brow = c * kBM + 16 * warp + g;
  const uint32_t bsm = smem_u32(base + L::B_OFF) + (brow * kPB + 32 + 2 * t4) * 2;
  constexpr uint32_t kRow8 = 8 * kPB * 2;  // bytes from row brow to brow + 8
  const float binv = kLog2e / sc;
  auto bias_init = [&](int n) {
    mbar_wait(bfull + (n & 1), (n >> 1) & 1);
    const uint32_t a = bsm + (n & 1) * kBiasBytes;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const uint32_t w0 = lds32(a + 16 * k), w1 = lds32(a + 16 * k + kRow8);
      s[4 * k] = bf_lo(w0) * binv;
      s[4 * k + 1] = bf_hi(w0) * binv;
      s[4 * k + 2] = bf_lo(w1) * binv;
      s[4 * k + 3] = bf_hi(w1) * binv;
    }
  };
  auto biased = [&](int n) -> int { return (NEAR && n < nbias) ? 1 : 0; };
  // the event vote: per warp (FA8M_RECOMPUTE 0) or per consumer warpgroup (1, the recompute uses the tensor cores)
  auto vote = [&](bool v) -> bool {
#if FA8M_RECOMPUTE
    return wg_any(v, bar);
#else
    return __any_sync(0xffffffffu, v) != 0;
#endif
  };
  // S of tile n (K in stage st) again: tensor cores (warpgroup-uniform) or scalar fp32 from the 128B-swizzled e4m3
  // tiles in shared memory (this warp's rows only: byte (row, d) of a tile at row 128 + ((d / 16) ^ (row % 8)) 16 + d % 16)
  auto qk_again = [&](int n, int st) {
    const int bi = biased(n);
    if (bi) bias_init(n);
#if FA8M_RECOMPUTE
    const uint64_t dk = desc_of(base + L::K_OFF + st * kTile);
    fence_regs(s);
    wgmma_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) wgmma_ss(s, dq + 2 * kk, dk + 2 * kk, kk | bi);
    wgmma_commit();
    wgmma_wait<0>();
    fence_regs(s);
#else
    const uint8_t* qs = base + L::Q_OFF + c * kQ;
    const uint8_t* ks = base + L::K_OFF + st * kTile;
    const int qa = 16 * warp + g, qb = qa + 8;
    if (!bi) {
#pragma unroll
      for (int i = 0; i < 64; ++i) s[i] = 0.0f;
    }
#pragma unroll 1
    for (int d = 0; d < kD; d += 2) {
      const int ch = d >> 4, off = d & 15;
      const float2 xa = e4m3x2_f32(*reinterpret_cast<const uint16_t*>(qs + qa * 128 + ((ch ^ (qa & 7)) << 4) + off));
      const float2 xb = e4m3x2_f32(*reinterpret_cast<const uint16_t*>(qs + qb * 128 + ((ch ^ (qb & 7)) << 4) + off));
#pragma unroll
      for (int i = 0; i < 64; i += 4) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int key = 8 * (i / 4) + 2 * t4 + e;
          const float2 kv = e4m3x2_f32(*reinterpret_cast<const uint16_t*>(ks + key * 128 + ((ch ^ (key & 7)) << 4) + off));
          s[i + e] = fmaf(xa.x, kv.x, fmaf(xa.y, kv.y, s[i + e]));
          s[i + 2 + e] = fmaf(xb.x, kv.x, fmaf(xb.y, kv.y, s[i + 2 + e]));
        }
      }
    }
#endif
  };
  auto mask_far = [&](int n) {
    if constexpr (!NEAR) {
      const int tt = (ORDER && n > 0) ? ntiles - n : n;
      if (tt == ntiles - 1 && (keys % kBN) != 0) {
        const int lim = keys - tt * kBN;
#pragma unroll
        for (int i = 0; i < 64; ++i) {
          const int col = 8 * (i / 4) + 2 * t4 + (i & 1);
          if (col >= lim) s[i] = neg;
        }
      }
    }
  };
  // tile n's logits in log2 units, in place (tile 0 and the recompute path)
  auto logits = [&](int n) {
    mask_far(n);
#pragma unroll
    for (int i = 0; i < 64; ++i) s[i] *= sc;
  };
  // row max: four independent chains a row, then the quad (FA8G's code)
  auto rowmax = [&](float& x0, float& x1) {
    float pa0 = s[0], pb0 = s[4], pc0 = s[8], pd0 = s[12], pa1 = s[2], pb1 = s[6], pc1 = s[10], pd1 = s[14];
#pragma unroll
    for (int i = 0; i < 64; i += 16) {
      pa0 = fmaxf(pa0, fmaxf(s[i], s[i + 1]));
      pb0 = fmaxf(pb0, fmaxf(s[i + 4], s[i + 5]));
      pc0 = fmaxf(pc0, fmaxf(s[i + 8], s[i + 9]));
      pd0 = fmaxf(pd0, fmaxf(s[i + 12], s[i + 13]));
      pa1 = fmaxf(pa1, fmaxf(s[i + 2], s[i + 3]));
      pb1 = fmaxf(pb1, fmaxf(s[i + 6], s[i + 7]));
      pc1 = fmaxf(pc1, fmaxf(s[i + 10], s[i + 11]));
      pd1 = fmaxf(pd1, fmaxf(s[i + 14], s[i + 15]));
    }
    x0 = fmaxf(fmaxf(pa0, pb0), fmaxf(pc0, pd0));
    x1 = fmaxf(fmaxf(pa1, pb1), fmaxf(pc1, pd1));
    x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 1));
    x0 = fmaxf(x0, __shfl_xor_sync(0xffffffffu, x0, 2));
    x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 1));
    x1 = fmaxf(x1, __shfl_xor_sync(0xffffffffu, x1, 2));
  };
  // this thread's part of the row sums of the fp32 P in s: four independent chains a row
  auto sums = [&](float& u0, float& u1) {
    float qa0 = 0.0f, qb0 = 0.0f, qc0 = 0.0f, qd0 = 0.0f, qa1 = 0.0f, qb1 = 0.0f, qc1 = 0.0f, qd1 = 0.0f;
#pragma unroll
    for (int i = 0; i < 64; i += 16) {
      qa0 += s[i] + s[i + 1];
      qb0 += s[i + 4] + s[i + 5];
      qc0 += s[i + 8] + s[i + 9];
      qd0 += s[i + 12] + s[i + 13];
      qa1 += s[i + 2] + s[i + 3];
      qb1 += s[i + 6] + s[i + 7];
      qc1 += s[i + 10] + s[i + 11];
      qd1 += s[i + 14] + s[i + 15];
    }
    u0 = (qa0 + qb0) + (qc0 + qd0);
    u1 = (qa1 + qb1) + (qc1 + qd1);
  };
  // the exact step (FA8G's): logits, row max; the reference moves to max - SET where that is higher (first: is set);
  // P = 2^(x - b) left in s; a0 / a1 = the factors O and the old sums must be scaled by
  auto exact = [&](int n, bool first, float& a0, float& a1) {
    logits(n);
    float x0, x1;
    rowmax(x0, x1);
    const float n0 = first ? (x0 == neg ? 0.0f : x0 - SET) : fmaxf(b0, x0 - SET);
    const float n1 = first ? (x1 == neg ? 0.0f : x1 - SET) : fmaxf(b1, x1 - SET);
    a0 = first ? 0.0f : ex2(b0 - n0);
    a1 = first ? 0.0f : ex2(b1 - n1);
    b0 = n0;
    b1 = n1;
#pragma unroll
    for (int i = 0; i < 64; i += 4) {
      s[i] = ex2(s[i] - b0);
      s[i + 1] = ex2(s[i + 1] - b0);
      s[i + 2] = ex2(s[i + 2] - b1);
      s[i + 3] = ex2(s[i + 3] - b1);
    }
  };
  // the common step: P = 2^(acc sc + bias log2e - b) against the standing reference; no max, no shuffle, no rescale
  auto expo = [&](int n) {
    mask_far(n);
    const float nb0 = -b0, nb1 = -b1;
#pragma unroll
    for (int i = 0; i < 64; i += 4) {
      s[i] = ex2(fmaf(s[i], sc, nb0));
      s[i + 1] = ex2(fmaf(s[i + 1], sc, nb0));
      s[i + 2] = ex2(fmaf(s[i + 2], sc, nb1));
      s[i + 3] = ex2(fmaf(s[i + 3], sc, nb1));
    }
  };
  // P -> e4m3 into the A registers of the next P.V; returns the bytes whose code is 0x7E / 0x7F (bit 7 of code + 2)
  auto pack = [&]() -> uint32_t {
    uint32_t f = 0u;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const int b = 16 * m;
      pa[4 * m + 0] = pack4(s[b + 0], s[b + 1], s[b + 4], s[b + 5]);
      pa[4 * m + 1] = pack4(s[b + 2], s[b + 3], s[b + 6], s[b + 7]);
      pa[4 * m + 2] = pack4(s[b + 8], s[b + 9], s[b + 12], s[b + 13]);
      pa[4 * m + 3] = pack4(s[b + 10], s[b + 11], s[b + 14], s[b + 15]);
      f |= (pa[4 * m + 0] + 0x02020202u) | (pa[4 * m + 1] + 0x02020202u) | (pa[4 * m + 2] + 0x02020202u) | (pa[4 * m + 3] + 0x02020202u);
    }
    return f & 0x80808080u;
  };
  auto release_bias = [&](int n) {
    if (NEAR && n < nbias) {
      __syncwarp();
      if (lane == 0) mbar_arrive(bempty + (n & 1));
    }
  };
  // the slow path of tile n (uniform over the vote's threads): o (+ ot when both: the tiles since the last flush) holds
  // P.V up to tile n - 1, l includes tile n's sums (lp0 / lp1 = the sums before tile n); s holds tile n's fp32 P
  // against the old reference. Counters: one count a warp.
  auto slow = [&](int n, int st, float lp0, float lp1, bool both) {
    float p0 = 0.0f, p1 = 0.0f;
#pragma unroll
    for (int i = 0; i < 64; i += 4) {
      p0 = fmaxf(p0, fmaxf(s[i], s[i + 1]));
      p1 = fmaxf(p1, fmaxf(s[i + 2], s[i + 3]));
    }
    p0 = fmaxf(p0, __shfl_xor_sync(0xffffffffu, p0, 1));
    p0 = fmaxf(p0, __shfl_xor_sync(0xffffffffu, p0, 2));
    p1 = fmaxf(p1, __shfl_xor_sync(0xffffffffu, p1, 1));
    p1 = fmaxf(p1, __shfl_xor_sync(0xffffffffu, p1, 2));
    const bool bad = !(p0 <= kBadP) || !(p1 <= kBadP);
    if (vote(bad)) {
      // a P too large to rescale (or not finite): S of the tile again (K of tile n is still in stage st, released
      // only after P.V of tile n), then FA8G's exact step
      if (lane == 0) atomicAdd(p.count + (NEAR ? 3 : 1), 1);
      qk_again(n, st);
      float a0, a1, u0, u1;
      exact(n, false, a0, a1);
#pragma unroll
      for (int i = 0; i < 64; i += 4) { o[i] *= a0; o[i + 1] *= a0; o[i + 2] *= a1; o[i + 3] *= a1; }
      if (both) {
#pragma unroll
        for (int i = 0; i < 64; i += 4) { ot[i] *= a0; ot[i + 1] *= a0; ot[i + 2] *= a1; ot[i + 3] *= a1; }
      }
      sums(u0, u1);
      l0 = fmaf(lp0, a0, u0);
      l1 = fmaf(lp1, a1, u1);
    } else {
      if (lane == 0) atomicAdd(p.count + (NEAR ? 2 : 0), 1);
      // exact powers of two: k = ceil(log2 Pmax) - SET >= 1 where Pmax >= 432, else 0 (that row stays)
      const int k0 = p0 >= kEvent ? ceil_log2(p0) - SET : 0, k1 = p1 >= kEvent ? ceil_log2(p1) - SET : 0;
      const float f0 = __int_as_float((127 - k0) << 23), f1 = __int_as_float((127 - k1) << 23);
      b0 += static_cast<float>(k0);
      b1 += static_cast<float>(k1);
      l0 *= f0;
      l1 *= f1;
#pragma unroll
      for (int i = 0; i < 64; i += 4) {
        s[i] *= f0; s[i + 1] *= f0; s[i + 2] *= f1; s[i + 3] *= f1;
        o[i] *= f0; o[i + 1] *= f0; o[i + 2] *= f1; o[i + 3] *= f1;
      }
      if (both) {
#pragma unroll
        for (int i = 0; i < 64; i += 4) { ot[i] *= f0; ot[i + 1] *= f0; ot[i + 2] *= f1; ot[i + 3] *= f1; }
      }
    }
    pack();  // every code now <= 2^SET
  };
  if (ntiles > 0) {
    const int bi0 = biased(0);
    if (bi0) bias_init(0);
    mbar_wait(full, 0);
    fence_regs(s);
    wgmma_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) wgmma_ss(s, dq + 2 * kk, desc_of(base + L::K_OFF) + 2 * kk, kk | bi0);
    wgmma_commit();
    wgmma_wait<0>();
    fence_regs(s);
    {
      float a0, a1;
      exact(0, true, a0, a1);
      sums(l0, l1);
    }
    pack();
    release_bias(0);
    for (int n = 1; n < ntiles; ++n) {
      const int st = n % ST, sp = (n - 1) % ST;
      const int bi = biased(n);
      if (bi) bias_init(n);  // s is free: tile n - 1's P is packed in pa
      mbar_wait(full + st, (n / ST) & 1);
      const uint64_t dk = desc_of(base + L::K_OFF + st * kTile), dv = desc_of(base + L::V_OFF + sp * kTile);
      fence_regs(s);
      fence_regs(o);
      fence_regs(ot);
      wgmma_fence();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) wgmma_ss(s, dq + 2 * kk, dk + 2 * kk, kk | bi);
      wgmma_commit();
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) wgmma_rs(ot, pa[4 * kk], pa[4 * kk + 1], pa[4 * kk + 2], pa[4 * kk + 3], dv + 2 * kk, kk | ((n - 1) % kPR));
      wgmma_commit();
      wgmma_wait<1>();
      fence_regs(s);
      const float lp0 = l0, lp1 = l1;
      expo(n);
      {
        float u0, u1;
        sums(u0, u1);
        l0 += u0;
        l1 += u1;
      }
      wgmma_wait<0>();
      fence_regs(ot);
      if (t == 0) mbar_arrive(empty + sp);
      const bool flush = (n - 1) % kPR == kPR - 1;  // ot holds kPR tiles: add it into o in fp32
      if (flush) {
#pragma unroll
        for (int i = 0; i < 64; ++i) o[i] += ot[i];
      }
      if (vote(pack() != 0u)) slow(n, st, lp0, lp1, !flush);
      release_bias(n);
    }
    const uint64_t dv = desc_of(base + L::V_OFF + ((ntiles - 1) % ST) * kTile);
    fence_regs(o);
    fence_regs(ot);
    wgmma_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) wgmma_rs(ot, pa[4 * kk], pa[4 * kk + 1], pa[4 * kk + 2], pa[4 * kk + 3], dv + 2 * kk, kk | ((ntiles - 1) % kPR));
    wgmma_commit();
    wgmma_wait<0>();
    fence_regs(ot);
#pragma unroll
    for (int i = 0; i < 64; ++i) o[i] += ot[i];
  }
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  const float vdh = __ldg(p.vd + hk);
  const float i0 = l0 > 0.0f ? vdh / l0 : 0.0f, i1 = l1 > 0.0f ? vdh / l1 : 0.0f;
  const int ra = row0 + c * kBM + 16 * warp + g, rb = ra + 8;
  if (ra < r1) {
    float* dst = p.out + (static_cast<int64_t>(ra) * p.heads + h) * kD + 2 * t4;
#pragma unroll
    for (int j = 0; j < 16; ++j) *reinterpret_cast<float2*>(dst + 8 * j) = make_float2(o[4 * j] * i0, o[4 * j + 1] * i0);
    if (t4 == 0) p.lse[static_cast<int64_t>(h) * p.tokens + ra] = l0 > 0.0f ? (b0 + log2f(l0)) * kLn2 : neg;
  }
  if (rb < r1) {
    float* dst = p.out + (static_cast<int64_t>(rb) * p.heads + h) * kD + 2 * t4;
#pragma unroll
    for (int j = 0; j < 16; ++j) *reinterpret_cast<float2*>(dst + 8 * j) = make_float2(o[4 * j + 2] * i1, o[4 * j + 3] * i1);
    if (t4 == 0) p.lse[static_cast<int64_t>(h) * p.tokens + rb] = l1 > 0.0f ? (b1 + log2f(l1)) * kLn2 : neg;
  }
}

// ---------------------------------------------------------------------------------------------- operand preparation
// FA8G's prep, over keys [0, plan[5]): the far keys of the deepest block, or (near served) the key end of the deepest
// block. phase 0: max |K|, max |V| per kv head (float bits, atomicMax into amax[0..2hk)); phase 1: K e4m3 (hk, fpad,
// 128) x 2^ek and V^T e4m3 (hk, 128, fpad) x 2^ev, keys of V^T permuted by pi inside every 32-key group, keys >= n of
// the last page zero; 2^ek, 2^ev the largest powers of two keeping the max <= 448; kd, vd get their inverses.
// grid (fpad / 128, kv heads), 256 threads.
constexpr int kPrepThreads = 256;
DEV int pi32(int p) { return (p & 16) + 2 * ((p & 15) >> 2) + (p & 1) + 8 * ((p >> 1) & 1); }
DEV float p2scale(float amax) {
  if (!(amax > 0.0f)) return 1.0f;
  int e = (__float_as_int(448.0f / amax) >> 23) - 127;
  e = e < -126 ? -126 : (e > 126 ? 126 : e);
  return __int_as_float((e + 127) << 23);
}
DEV uint32_t fp8x4(float a, float b, float c, float d) { return pack4(a, b, c, d); }
DEV uint32_t absmax_bf16x2(uint32_t w, uint32_t m) {
  const uint32_t lo = w & 0x7FFFu, hi = (w >> 16) & 0x7FFFu;
  return max(m, max(lo, hi));
}

struct PrepParams {
  const uint16_t* k;
  const uint16_t* v;
  const int* table;  // the request's page ids
  uint8_t* k8;
  uint8_t* vt8;
  unsigned* amax;    // 2 x kv heads (float bits), zeroed before phase 0
  float* kd;
  float* vd;
  long long s_page, s_slot, s_head;  // element strides of the cache (pages, 128, kv heads, 128)
  int fpad, phase;
  const int* plan;
  int table_pages, pool_pages;  // width of the page-table row, pages of the cache
};

__global__ void __launch_bounds__(kPrepThreads) prep_kernel(const PrepParams p) {
  __shared__ uint16_t sv[128][136];
  __shared__ unsigned red[2][kPrepThreads / 32];
  const int kt = blockIdx.x, hk = blockIdx.y, tid = threadIdx.x;
  if (__ldg(p.plan) == 0 || kt >= p.table_pages) return;
  const int n = min(max(__ldg(p.plan + 5), 0), p.fpad);
  const int key0 = kt * 128;
  if (key0 >= n) return;
  const int page = min(max(__ldg(p.table + kt), 0), p.pool_pages - 1);
  const uint16_t* kb = p.k + page * p.s_page + hk * p.s_head;
  const uint16_t* vb = p.v + page * p.s_page + hk * p.s_head;
  if (p.phase == 0) {
    uint32_t mk = 0, mv = 0;
    for (int it = tid; it < 128 * 16; it += kPrepThreads) {
      const int key = it / 16, c = it % 16;
      if (key0 + key >= n) continue;
      const uint4 a = *reinterpret_cast<const uint4*>(kb + key * p.s_slot + 8 * c);
      const uint4 b = *reinterpret_cast<const uint4*>(vb + key * p.s_slot + 8 * c);
      mk = absmax_bf16x2(a.x, absmax_bf16x2(a.y, absmax_bf16x2(a.z, absmax_bf16x2(a.w, mk))));
      mv = absmax_bf16x2(b.x, absmax_bf16x2(b.y, absmax_bf16x2(b.z, absmax_bf16x2(b.w, mv))));
    }
    for (int o = 16; o; o >>= 1) { mk = max(mk, __shfl_xor_sync(0xffffffffu, mk, o)); mv = max(mv, __shfl_xor_sync(0xffffffffu, mv, o)); }
    if (tid % 32 == 0) { red[0][tid / 32] = mk; red[1][tid / 32] = mv; }
    __syncthreads();
    if (tid == 0) {
      for (int w = 1; w < kPrepThreads / 32; ++w) { mk = max(mk, red[0][w]); mv = max(mv, red[1][w]); }
      atomicMax(p.amax + hk, mk << 16);
      atomicMax(p.amax + 4 + hk, mv << 16);
    }
    return;
  }
  const float ks = p2scale(__uint_as_float(p.amax[hk])), vs = p2scale(__uint_as_float(p.amax[4 + hk]));
  if (kt == 0 && tid == 0) { p.kd[hk] = 1.0f / ks; p.vd[hk] = 1.0f / vs; }
  for (int it = tid; it < 128 * 16; it += kPrepThreads) {
    const int key = it / 16, c = it % 16;
    const bool live = key0 + key < n;
    uint4 a = make_uint4(0, 0, 0, 0), b = make_uint4(0, 0, 0, 0);
    if (live) {
      a = *reinterpret_cast<const uint4*>(kb + key * p.s_slot + 8 * c);
      b = *reinterpret_cast<const uint4*>(vb + key * p.s_slot + 8 * c);
    }
    *reinterpret_cast<uint4*>(&sv[key][8 * c]) = b;
    // K: an even-chunk thread writes 16 bytes = d 8c..8c+15 of its key, the next 8 d from its neighbour lane
    const uint4 a2 = make_uint4(__shfl_down_sync(0xffffffffu, a.x, 1), __shfl_down_sync(0xffffffffu, a.y, 1),
                                __shfl_down_sync(0xffffffffu, a.z, 1), __shfl_down_sync(0xffffffffu, a.w, 1));
    if ((c & 1) == 0) {
      uint4 o;
      o.x = fp8x4(bf_lo(a.x) * ks, bf_hi(a.x) * ks, bf_lo(a.y) * ks, bf_hi(a.y) * ks);
      o.y = fp8x4(bf_lo(a.z) * ks, bf_hi(a.z) * ks, bf_lo(a.w) * ks, bf_hi(a.w) * ks);
      o.z = fp8x4(bf_lo(a2.x) * ks, bf_hi(a2.x) * ks, bf_lo(a2.y) * ks, bf_hi(a2.y) * ks);
      o.w = fp8x4(bf_lo(a2.z) * ks, bf_hi(a2.z) * ks, bf_lo(a2.w) * ks, bf_hi(a2.w) * ks);
      *reinterpret_cast<uint4*>(p.k8 + (static_cast<long long>(hk) * p.fpad + key0 + key) * 128 + 8 * c) = o;
    }
  }
  __syncthreads();
  // V^T: output row d, 16 permuted keys p0..p0+15 a thread
  for (int it = tid; it < 128 * 8; it += kPrepThreads) {
    const int d = it % 128, p0 = 16 * (it / 128);
    float x[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int pp = p0 + i, key = (pp & ~31) + pi32(pp & 31);
      x[i] = __uint_as_float(static_cast<uint32_t>(sv[key][d]) << 16) * vs;
    }
    uint4 o;
    o.x = fp8x4(x[0], x[1], x[2], x[3]); o.y = fp8x4(x[4], x[5], x[6], x[7]);
    o.z = fp8x4(x[8], x[9], x[10], x[11]); o.w = fp8x4(x[12], x[13], x[14], x[15]);
    *reinterpret_cast<uint4*>(p.vt8 + (static_cast<long long>(hk) * 128 + d) * p.fpad + key0 + p0) = o;
  }
}

// Q (tokens, heads, 128) bf16 -> q8 e4m3 x 2^eq[head] (FA8G's qprep): phase 0 max |q| per head over the plan's rows
// (atomicMax into amax[8 + head]), phase 1 convert and qd[head] = 2^-eq. 8 elements a thread, 256 threads a block.
__global__ void __launch_bounds__(kPrepThreads) qprep_kernel(const uint16_t* q, uint8_t* q8, unsigned* amax, float* qd, long long chunks, int heads, int phase, const int* plan) {
  if (__ldg(plan) == 0) return;
  const long long per_row = static_cast<long long>(heads) * 16, lo = static_cast<long long>(max(__ldg(plan + 2), 0)) * per_row, hi = static_cast<long long>(__ldg(plan + 3)) * per_row;
  long long i = static_cast<long long>(blockIdx.x) * kPrepThreads + threadIdx.x;
  const int head = static_cast<int>((i / 16) % heads);
  if (phase == 0) {
    __shared__ unsigned sm[16];
    if (threadIdx.x < 16) sm[threadIdx.x] = 0u;
    __syncthreads();
    unsigned m = 0u;
    for (; i < chunks; i += static_cast<long long>(gridDim.x) * kPrepThreads) {
      if (i < lo || i >= hi) continue;  // rows of no block (padding) do not set the scale
      const uint4 a = *reinterpret_cast<const uint4*>(q + 8 * i);
      m = absmax_bf16x2(a.x, absmax_bf16x2(a.y, absmax_bf16x2(a.z, absmax_bf16x2(a.w, m))));
    }
    for (int o = 8; o; o >>= 1) m = max(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (threadIdx.x % 16 == 0) atomicMax(sm + head, m);
    __syncthreads();
    if (threadIdx.x < heads) atomicMax(amax + 8 + threadIdx.x, sm[threadIdx.x] << 16);
    return;
  }
  uint4 a = make_uint4(0, 0, 0, 0);
  if (i < chunks) a = *reinterpret_cast<const uint4*>(q + 8 * i);
  const float s = p2scale(__uint_as_float(amax[8 + head]));
  if (i < heads && blockIdx.x == 0) qd[i] = 1.0f / p2scale(__uint_as_float(amax[8 + i]));
  if (i >= chunks) return;
  uint2 o;
  o.x = fp8x4(bf_lo(a.x) * s, bf_hi(a.x) * s, bf_lo(a.y) * s, bf_hi(a.y) * s);
  o.y = fp8x4(bf_lo(a.z) * s, bf_hi(a.z) * s, bf_lo(a.w) * s, bf_hi(a.w) * s);
  *reinterpret_cast<uint2*>(q8 + 8 * i) = o;
}

void qprep(tvm::ffi::TensorView q, int64_t q8, int64_t amax, int64_t qd, int64_t plan) {
  const int64_t tokens = q.shape()[0], heads = q.shape()[1];
  if (q.shape()[2] != 128 || heads > 16) throw std::runtime_error("bv_fa8m: qprep shape");
  const long long chunks = tokens * heads * 16;
  for (int phase = 0; phase < 2; ++phase)
    host::LaunchKernel(dim3(phase == 0 ? static_cast<uint32_t>(22 * heads) : static_cast<uint32_t>((chunks + kPrepThreads - 1) / kPrepThreads)), kPrepThreads, q.device(), 0)(
        qprep_kernel, static_cast<const uint16_t*>(q.data_ptr()), reinterpret_cast<uint8_t*>(q8), reinterpret_cast<unsigned*>(amax),
        reinterpret_cast<float*>(qd), chunks, int(heads), phase, reinterpret_cast<const int*>(plan));
}

void prep(tvm::ffi::TensorView k_cache, int64_t v_cache, int64_t table, int64_t k8, int64_t vt8, int64_t amax, int64_t kd, int64_t vd,
          int64_t s_page, int64_t s_slot, int64_t s_head, int64_t kv_heads, int64_t fpad, int64_t plan, int64_t table_pages) {
  if (fpad % 128 || fpad <= 0 || kv_heads != 4 || s_slot % 8 || s_head % 8 || k_cache.shape()[k_cache.ndim() - 1] != 128 || table_pages < 1 || k_cache.shape()[0] < 1)
    throw std::runtime_error("bv_fa8m: prep shape");
  auto ptr = [](int64_t a) { return reinterpret_cast<void*>(a); };
  PrepParams p = {};
  p.k = static_cast<const uint16_t*>(k_cache.data_ptr()); p.v = static_cast<const uint16_t*>(ptr(v_cache));
  p.table = static_cast<const int*>(ptr(table)); p.k8 = static_cast<uint8_t*>(ptr(k8));
  p.vt8 = static_cast<uint8_t*>(ptr(vt8)); p.amax = static_cast<unsigned*>(ptr(amax)); p.kd = static_cast<float*>(ptr(kd));
  p.vd = static_cast<float*>(ptr(vd)); p.s_page = s_page; p.s_slot = s_slot; p.s_head = s_head; p.fpad = int(fpad);
  p.plan = static_cast<const int*>(ptr(plan)); p.table_pages = int(table_pages); p.pool_pages = int(k_cache.shape()[0]);
  for (int phase = 0; phase < 2; ++phase) {
    p.phase = phase;
    host::LaunchKernel(dim3(static_cast<uint32_t>(fpad / 128), static_cast<uint32_t>(kv_heads)), kPrepThreads, k_cache.device(), 0)(prep_kernel, p);
  }
}

// The call's plan, on the device (one thread). cu / batch: the call's requests before the split into query blocks;
// cu_b / far_b / near_b: the nb query blocks (rows [cu_b[j], cu_b[j+1]), far keys far_b[j], near keys near_b[j]).
// Far (FA8G's rule): exactly one request has rows, its blocks are the first ones, in order, each of at most max_rows
// rows inside [0, tokens), the blocks fit the nb_run blocks the kernels are launched for, and the far keys lie in
// [min_keys, cap_keys] and inside the page-table row. Near (near_on): the far serves, and every block of the request
// starts on a key tile with its near keys too (far_b % 128 == 0, start = far_b + near_b - rows, start % 128 == 0,
// far_b <= start), its key end inside the page-table row and the buffers. cu4 / cu4n = FA4's / RIK's query rows: none
// where FA8M serves. plan[5] = keys prep converts; plan[6..9] (event counters) zeroed.
struct PlanParams {
  const int* cu;
  const int* cu_b;
  const int* far_b;
  const int* near_b;
  int* plan;
  int* cu4;
  int* cu4n;
  int batch, nb, nb_run, tokens, max_rows, min_keys, cap_keys, min_rows, table_keys, near_on, fpad;
};

__global__ void plan_kernel(const PlanParams p) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  int nreq = 0;
  for (int b = 0; b < p.batch; ++b) nreq += (p.cu[b + 1] - p.cu[b]) > 0;
  bool ok = nreq == 1;
  int maxfar = 0, rows = 0, last = -1, lo = 0, hi = 0;
  for (int j = 0; j < p.nb; ++j) {
    const int a = p.cu_b[j], b = p.cu_b[j + 1], f = p.far_b[j];
    if (b <= a) continue;
    ok = ok && j == last + 1 && j < p.nb_run && a >= 0 && b <= p.tokens && b - a <= p.max_rows && (j == 0 || a == hi) && f >= 0 && f <= p.cap_keys && f <= p.table_keys;
    if (j == 0) lo = a;
    hi = b;
    last = j;
    rows += b - a;
    maxfar = max(maxfar, f);
  }
  ok = ok && last >= 0 && rows >= p.min_rows && maxfar >= p.min_keys;
  bool nok = ok && p.near_on != 0;
  int nend = 0;
  for (int j = 0; j < p.nb && nok; ++j) {
    const int a = p.cu_b[j], b = p.cu_b[j + 1];
    if (b <= a) continue;
    const long long f = p.far_b[j], len = f + p.near_b[j], st = len - (static_cast<long long>(b) - a);
    nok = f >= 0 && (f & 127) == 0 && st >= f && (st & 127) == 0 && len <= p.table_keys && len <= p.fpad;
    nend = nok ? max(nend, static_cast<int>(len)) : nend;
  }
  p.plan[0] = ok ? 1 : 0;
  p.plan[1] = ok ? maxfar : 0;
  p.plan[2] = ok ? lo : 0;
  p.plan[3] = ok ? hi : 0;
  p.plan[4] = nok ? 1 : 0;
  p.plan[5] = nok ? nend : (ok ? maxfar : 0);
  for (int i = 6; i < 10; ++i) p.plan[i] = 0;
  for (int j = 0; j <= p.nb; ++j) {
    p.cu4[j] = ok ? 0 : p.cu_b[j];
    p.cu4n[j] = nok ? 0 : p.cu_b[j];
  }
}

void plan(tvm::ffi::TensorView cu, int64_t cu_b, int64_t far_b, int64_t near_b, int64_t plan_out, int64_t cu4, int64_t cu4n, int64_t nb, int64_t nb_run,
          int64_t tokens, int64_t max_rows, int64_t min_keys, int64_t cap_keys, int64_t min_rows, int64_t table_keys, int64_t near_on, int64_t fpad) {
  const int64_t batch = cu.shape()[0] - 1;
  if (batch < 1 || nb < 1 || nb_run < 1 || nb_run > nb || tokens < 1 || max_rows < 1 || cap_keys < 1 || fpad < cap_keys)
    throw std::runtime_error("bv_fa8m: plan shape");
  auto ptr = [](int64_t a) { return reinterpret_cast<void*>(a); };
  PlanParams p = {};
  p.cu = static_cast<const int*>(cu.data_ptr()); p.cu_b = static_cast<const int*>(ptr(cu_b)); p.far_b = static_cast<const int*>(ptr(far_b));
  p.near_b = static_cast<const int*>(ptr(near_b)); p.plan = static_cast<int*>(ptr(plan_out)); p.cu4 = static_cast<int*>(ptr(cu4));
  p.cu4n = static_cast<int*>(ptr(cu4n)); p.batch = int(batch); p.nb = int(nb); p.nb_run = int(nb_run); p.tokens = int(tokens);
  p.max_rows = int(max_rows); p.min_keys = int(min_keys); p.cap_keys = int(cap_keys); p.min_rows = int(min_rows);
  p.table_keys = int(table_keys); p.near_on = int(near_on); p.fpad = int(fpad);
  host::LaunchKernel(dim3(1), 32, cu.device(), 0)(plan_kernel, p);
}

static inline PFN_cuTensorMapEncodeTiled_v12000 encode_tiled() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = [] {
    void* ptr = nullptr;
    cudaDriverEntryPointQueryResult result;
    const auto err = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &result);
    if (err != cudaSuccess || result != cudaDriverEntryPointSuccess || ptr == nullptr)
      throw std::runtime_error("bv_fa8m: cuTensorMapEncodeTiled entry point unavailable");
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
  }();
  return fn;
}

// a 2D e4m3 (byte) map: rows x cols, row pitch `pitch` bytes, boxes of 128 bytes x box_rows, 128-byte swizzle
static inline CUtensorMap byte_map(const void* base, uint64_t cols, uint64_t rows, uint64_t pitch, uint32_t box_rows) {
  CUtensorMap map;
  const cuuint64_t dims[2] = {cols, rows};
  const cuuint64_t strides[1] = {pitch};
  const cuuint32_t box[2] = {128, box_rows};
  const cuuint32_t elem[2] = {1, 1};
  const CUresult r = encode_tiled()(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(base), dims, strides, box, elem,
                                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) throw std::runtime_error("bv_fa8m: cuTensorMapEncodeTiled failed " + std::to_string(r));
  return map;
}

// far: FA8G's run with the MXF softmax and the tile order ORDER
template <int ST, int SET, int ORDER>
void run(tvm::ffi::TensorView q8, int64_t k8, int64_t vt8, int64_t out, int64_t lse, int64_t cu, int64_t far, int64_t qd, int64_t kd,
         int64_t vd, int64_t nb, int64_t max_rows, int64_t kv_heads, int64_t fpad, double scale_log2, int64_t plan) {
  using L = Layout<false, ST>;
  const int64_t tokens = q8.shape()[0], heads = q8.shape()[1];
  if (q8.shape()[2] != kD || heads % kv_heads || fpad % kBN || fpad <= 0 || nb < 1 || max_rows < 1 || tokens < 1)
    throw std::runtime_error("bv_fa8m: shape");
  auto ptr = [](int64_t a) { return reinterpret_cast<void*>(a); };
  const CUtensorMap qmap = byte_map(q8.data_ptr(), heads * kD, tokens, heads * kD, kBM);
  const CUtensorMap kmap = byte_map(ptr(k8), kD, kv_heads * fpad, kD, kBN);
  const CUtensorMap vmap = byte_map(ptr(vt8), fpad, kv_heads * kD, fpad, kD);
  Params p = {};
  p.out = static_cast<float*>(ptr(out)); p.lse = static_cast<float*>(ptr(lse)); p.cu = static_cast<const int*>(ptr(cu));
  p.far = static_cast<const int*>(ptr(far)); p.nlen = nullptr; p.qd = static_cast<const float*>(ptr(qd)); p.kd = static_cast<const float*>(ptr(kd));
  p.vd = static_cast<const float*>(ptr(vd)); p.plan = static_cast<const int*>(ptr(plan)); p.count = static_cast<int*>(ptr(plan)) + 6;
  p.r = nullptr; p.tab = nullptr; p.tokens = int(tokens); p.heads = int(heads); p.group = int(heads / kv_heads);
  p.fpad = int(fpad); p.tiles_per_block = int((max_rows + 2 * kBM - 1) / (2 * kBM)); p.nb_run = int(nb); p.scale_log2 = float(scale_log2);
  auto* fn = fa8m_kernel<false, ST, SET, ORDER>;
  static const bool set = (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, L::BYTES), true); (void)set;
  host::LaunchKernel(dim3(static_cast<uint32_t>(nb * p.tiles_per_block), static_cast<uint32_t>(heads)), 3 * kWG, q8.device(), L::BYTES)(fn, qmap, kmap, vmap, p);
}

// near: the split's near call (causal, in-kernel relative bias) on the far call's e4m3 operands
template <int ST, int SET>
void run_near(tvm::ffi::TensorView q8, int64_t k8, int64_t vt8, int64_t out, int64_t lse, int64_t cu, int64_t far, int64_t nlen, int64_t qd,
              int64_t kd, int64_t vd, int64_t r, int64_t tab, int64_t nb, int64_t max_rows, int64_t kv_heads, int64_t fpad, double scale_log2,
              int64_t plan) {
  using L = Layout<true, ST>;
  const int64_t tokens = q8.shape()[0], heads = q8.shape()[1];
  if (q8.shape()[2] != kD || heads % kv_heads || fpad % kBN || fpad <= 0 || nb < 1 || max_rows < 1 || tokens < 1 || r == 0 || tab == 0)
    throw std::runtime_error("bv_fa8m: near shape");
  auto ptr = [](int64_t a) { return reinterpret_cast<void*>(a); };
  const CUtensorMap qmap = byte_map(q8.data_ptr(), heads * kD, tokens, heads * kD, kBM);
  const CUtensorMap kmap = byte_map(ptr(k8), kD, kv_heads * fpad, kD, kBN);
  const CUtensorMap vmap = byte_map(ptr(vt8), fpad, kv_heads * kD, fpad, kD);
  Params p = {};
  p.out = static_cast<float*>(ptr(out)); p.lse = static_cast<float*>(ptr(lse)); p.cu = static_cast<const int*>(ptr(cu));
  p.far = static_cast<const int*>(ptr(far)); p.nlen = static_cast<const int*>(ptr(nlen)); p.qd = static_cast<const float*>(ptr(qd));
  p.kd = static_cast<const float*>(ptr(kd)); p.vd = static_cast<const float*>(ptr(vd)); p.plan = static_cast<const int*>(ptr(plan));
  p.count = static_cast<int*>(ptr(plan)) + 6; p.r = static_cast<const uint32_t*>(ptr(r)); p.tab = static_cast<const uint2*>(ptr(tab));
  p.tokens = int(tokens); p.heads = int(heads); p.group = int(heads / kv_heads); p.fpad = int(fpad);
  p.tiles_per_block = int((max_rows + 2 * kBM - 1) / (2 * kBM)); p.nb_run = int(nb); p.scale_log2 = float(scale_log2);
  auto* fn = fa8m_kernel<true, ST, SET, 0>;
  static const bool set = (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, L::BYTES), true); (void)set;
  host::LaunchKernel(dim3(static_cast<uint32_t>(heads), static_cast<uint32_t>(nb * p.tiles_per_block)), 3 * kWG, q8.device(), L::BYTES)(fn, qmap, kmap, vmap, p);
}
}  // namespace sglang::bv_fa8m
