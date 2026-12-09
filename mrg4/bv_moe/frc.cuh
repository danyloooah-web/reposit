#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace sglang::bv_frc {
#define WGT_DEV static __device__ __forceinline__
#define WGT_SPEC __device__ __forceinline__

WGT_DEV uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
WGT_DEV void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}

WGT_DEV void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}

WGT_DEV void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}

WGT_DEV void mbar_arrive_if(uint64_t* bar, bool pred) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %1, 0;\n@p mbarrier.arrive.shared::cta.b64 _, [%0];\n}"
               ::"r"(smem_u32(bar)), "r"(static_cast<uint32_t>(pred)) : "memory");
}

WGT_DEV void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}"
               ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}

WGT_DEV void tma_3d(void* dst, const CUtensorMap* map, int row, int chunk, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], "
               "[%2];" ::"r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(0), "r"(row), "r"(chunk) : "memory");
}

WGT_DEV void prefetch_box_l2(const CUtensorMap* map, int row, int chunk) {
  asm volatile("cp.async.bulk.prefetch.tensor.3d.L2.global.tile [%0, {%1, %2, %3}];"
               ::"l"(map), "r"(0), "r"(row), "r"(chunk) : "memory");
}

WGT_DEV void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
WGT_DEV void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> WGT_DEV void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
template <int N> WGT_DEV void fence_acc(float (&d)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i])::"memory");
}

WGT_DEV uint64_t desc_of(const void* p) {
  return (static_cast<uint64_t>((smem_u32(p) & 0x3FFFF) >> 4)) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}

#define WGT_ACC4(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])

template <int N> WGT_DEV void wgmma(float (&d)[N / 2], uint64_t a, uint64_t b, int scale_d);
template <> WGT_SPEC void wgmma<8>(float (&d)[4], uint64_t a, uint64_t b, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
               "{%0, %1, %2, %3}, %4, %5, p, 1, 1, 0, 0;\n}\n"
               : WGT_ACC4(0)
               : "l"(a), "l"(b), "r"(scale_d));
}

#undef WGT_ACC4
#undef WGT_DEV
#undef WGT_SPEC

static inline PFN_cuTensorMapEncodeTiled_v12000 encode_tiled() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = [] {
    void* ptr = nullptr;
    cudaDriverEntryPointQueryResult result;
    const auto err =
        cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &result);
    if (err != cudaSuccess || result != cudaDriverEntryPointSuccess || ptr == nullptr)
      throw std::runtime_error("wgt_helpers: cuTensorMapEncodeTiled entry point unavailable");
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
  }();
  return fn;
}

static inline CUtensorMap bf16_map(const void* base, uint64_t rows, uint64_t k, uint32_t box_rows,
                                   uint32_t box_chunks) {
  CUtensorMap map;
  const cuuint64_t dims[3] = {64, rows, k / 64};
  const cuuint64_t strides[2] = {k * 2, 128};
  const cuuint32_t box[3] = {64, box_rows, box_chunks};
  const cuuint32_t elem[3] = {1, 1, 1};
  const CUresult r = encode_tiled()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(base), dims, strides,
                                    box, elem, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                    CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) throw std::runtime_error("wgt_helpers: cuTensorMapEncodeTiled failed " + std::to_string(r));
  return map;
}

__device__ __forceinline__ float bits(uint32_t v) { return __uint_as_float(v); }
__device__ __forceinline__ float add_rn(float a, float b) {
  float r;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ float sub_rn(float a, float b) {
  float r;
  asm("sub.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ float mul_rn(float a, float b) {
  float r;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ float div_rn(float a, float b) {
  float r;
  asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ float min_f(float a, float b) {
  float r;
  asm("min.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ float max_f(float a, float b) {
  float r;
  asm("max.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ float abs_f(float a) {
  float r;
  asm("abs.f32 %0, %1;" : "=f"(r) : "f"(a));
  return r;
}

__device__ __forceinline__ float neg_f(float a) {
  float r;
  asm("neg.f32 %0, %1;" : "=f"(r) : "f"(a));
  return r;
}

__device__ __forceinline__ uint32_t lt_f(float a, float b) {
  uint32_t r;
  asm("{ .reg .pred p; setp.lt.f32 p, %1, %2; selp.u32 %0, 1, 0, p; }" : "=r"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ uint32_t le_f(float a, float b) {
  uint32_t r;
  asm("{ .reg .pred p; setp.le.f32 p, %1, %2; selp.u32 %0, 1, 0, p; }" : "=r"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ uint32_t to_bf16(float a) {
  uint16_t r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(a));
  return r;
}

__device__ __forceinline__ float from_bf16(uint32_t h) { return __uint_as_float((h & 0xFFFFu) << 16); }
__device__ __forceinline__ float e4m3_rt(float a) {
  float r;
  asm("{ .reg .b16 q, lo, hi; .reg .b32 h; cvt.rn.satfinite.e4m3x2.f32 q, %2, %1; cvt.rn.f16x2.e4m3x2 h, q; "
      "mov.b32 {lo, hi}, h; cvt.f32.f16 %0, lo; }"
      : "=f"(r)
      : "f"(a), "f"(0.0f));
  return r;
}

__device__ __forceinline__ float e2m1_round(float x) {
  const uint32_t u = __float_as_uint(x) & 0x7FFFFFFFu;
  uint32_t e = u & 0x7F800000u;
  e = e > 0x3F800000u ? e : 0x3F800000u;
  e = e < 0x41000000u ? e : 0x41000000u;
  const float c = __uint_as_float(e + 0x0B400000u);
  const float r = min_f(sub_rn(add_rn(__uint_as_float(u), c), c), bits(0x40C00000u));
  return lt_f(x, bits(0u)) ? neg_f(r) : r;
}

struct NvRow {
  float enc, dec, outer;
};

__device__ __forceinline__ NvRow nv_row(float amax) {
  NvRow s;
  s.enc = min_f(div_rn(bits(0x44C00000u), amax), bits(0x7F7FFFFFu));
  s.dec = div_rn(bits(0x3F800000u), s.enc);
  s.outer = mul_rn(amax, bits(0x3A2AAAABu));
  return s;
}

__device__ __forceinline__ float nv_value(float x, float i, float q) { return mul_rn(e2m1_round(mul_rn(i, x)), q); }
__device__ __forceinline__ float nv_error(float x, float i, float q, float outer) {
  return __uint_as_float(__float_as_uint(sub_rn(mul_rn(outer, nv_value(x, i, q)), x)) & 0x7FFFFFFFu);
}

__device__ __forceinline__ void nvfp4_pair(const float* x, const NvRow& s, uint32_t* y) {
  float bm = abs_f(x[0]);
#pragma unroll
  for (int i = 1; i < 8; ++i) bm = max_f(bm, abs_f(x[i]));
  bm = max_f(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 1));
  const float q6 = e4m3_rt(min_f(mul_rn(mul_rn(s.enc, bits(0x3E2AAAABu)), bm), bits(0x43E00000u)));
  const float q4 = e4m3_rt(min_f(mul_rn(mul_rn(s.enc, bits(0x3E800000u)), bm), bits(0x43E00000u)));
  const float i6 = min_f(div_rn(bits(0x3F800000u), mul_rn(s.dec, q6)), bits(0x7F7FFFFFu));
  const float i4 = min_f(div_rn(bits(0x3F800000u), mul_rn(s.dec, q4)), bits(0x7F7FFFFFu));
  float v4[8], v6[8], d4[8], d6[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    v4[k] = nv_value(x[k], i4, q4);
    v6[k] = nv_value(x[k], i6, q6);
    d4[k] = __uint_as_float(__float_as_uint(sub_rn(mul_rn(s.outer, v4[k]), x[k])) & 0x7FFFFFFFu);
    d6[k] = __uint_as_float(__float_as_uint(sub_rn(mul_rn(s.outer, v6[k]), x[k])) & 0x7FFFFFFFu);
  }
  float t4[2], t6[2];
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    t4[p] = add_rn(add_rn(d4[4 * p], d4[4 * p + 1]), add_rn(d4[4 * p + 2], d4[4 * p + 3]));
    t6[p] = add_rn(add_rn(d6[4 * p], d6[4 * p + 1]), add_rn(d6[4 * p + 2], d6[4 * p + 3]));
  }
  const float h4 = add_rn(t4[0], t4[1]), h6 = add_rn(t6[0], t6[1]);
  const float e4 = add_rn(h4, __shfl_xor_sync(0xFFFFFFFFu, h4, 1));
  const float e6 = add_rn(h6, __shfl_xor_sync(0xFFFFFFFFu, h6, 1));
  const bool four = lt_f(e4, e6);
#pragma unroll
  for (int k = 0; k < 4; ++k) y[k] = to_bf16(four ? v4[2 * k] : v6[2 * k]) | (to_bf16(four ? v4[2 * k + 1] : v6[2 * k + 1]) << 16);
}

constexpr int kTopK = 8;
constexpr int kCols = 128;
constexpr int kRouteMaxTokens = 384;
constexpr int kRouteMaxIds = kRouteMaxTokens * kTopK;
constexpr int kWords = kRouteMaxTokens / 32;
constexpr int kRouteMaxBlocks = kRouteMaxIds / 8 + kCols;
constexpr int kRouteThreads = 512;
constexpr int kParts = kRouteThreads / kCols;
constexpr int kPer = kCols / kParts;
constexpr int kRole = kRouteThreads - kCols;

struct alignas(16) RouteSmem {
  uint64_t key[kCols];
  uint64_t cand[4 * kTopK];
  float lp[kCols];
  uint8_t above[kParts * kCols];
  int32_t top[kTopK];
  uint32_t mask[kWords * kCols];
  uint32_t rows[kCols];
  uint16_t pre[kWords * kCols];
  int32_t first_row[kCols];
  int32_t first_block[kCols];
  int32_t total;
  int32_t below[4];
  int32_t last;
  uint16_t d2s[kRouteMaxIds];
  uint8_t bexp[kRouteMaxBlocks];
  uint8_t id[kRouteMaxIds];
};

struct RouteArgs {
  const float* logits;
  const float* bias;
  const float* global_scale;
  float route_scale;
  int32_t* ids;
  float* weights;
  int32_t* dst2src;
  int32_t* counts;
  int32_t* offsets;
  int32_t* sorted_ids;
  int32_t* expert_ids;
  int32_t* num_padded;
  unsigned* ticket;
  int32_t* ids2;
  int m, block_n, start, num_local, block_log2, max_blocks;
  int cut_rank, cut_lo, cut_hi, outside;
};

__device__ __forceinline__ float fma_rn_ftz(float a, float b, float c) {
  float r;
  asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
  return r;
}

__device__ __forceinline__ float fma_rm_ftz(float a, float b, float c) {
  float r;
  asm("fma.rm.ftz.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
  return r;
}

__device__ __forceinline__ float add_rz_ftz(float a, float b) {
  float r;
  asm("add.rz.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ float sat_ftz(float a) {
  float r;
  asm("cvt.ftz.sat.f32.f32 %0, %1;" : "=f"(r) : "f"(a));
  return r;
}

__device__ __forceinline__ float ex2_ftz(float a) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
  return r;
}

__device__ __forceinline__ float cvt_rn_s32(int32_t a) {
  float r;
  asm("cvt.rn.f32.s32 %0, %1;" : "=f"(r) : "r"(a));
  return r;
}

__device__ __forceinline__ float exp_(float x) {
  const float t = sat_ftz(fma_rn_ftz(x, bits(0x3BBB989Du), bits(0x3F000000u)));
  const float j = fma_rm_ftz(t, bits(0x437C0000u), bits(0x4B400001u));
  float r = fma_rn_ftz(x, bits(0x3FB8AA3Bu), neg_f(add_rn(j, bits(0xCB40007Fu))));
  r = fma_rn_ftz(x, bits(0x32A57060u), r);
  return mul_rn(ex2_ftz(r), bits(__float_as_uint(j) << 23));
}

__device__ __forceinline__ float log1p_(float x) {
  const uint32_t xb = __float_as_uint(x);
  const uint32_t i = (__float_as_uint(add_rz_ftz(x, bits(0x3F800000u))) + 0xC0C00000u) & 0xFF800000u;
  const float f = add_rn(fma_rn_ftz(bits(0x3E800000u), bits(0x40800000u - i), bits(0xBF800000u)), bits(xb - i));
  const float k = mul_rn(cvt_rn_s32(static_cast<int32_t>(i)), bits(0x34000000u));
  float p = fma_rn_ftz(bits(0xBD39BF78u), f, bits(0x3DD80012u));
  p = fma_rn_ftz(p, f, bits(0xBE0778E0u));
  p = fma_rn_ftz(p, f, bits(0x3E146475u));
  p = fma_rn_ftz(p, f, bits(0xBE2A68DDu));
  p = fma_rn_ftz(p, f, bits(0x3E4CAF9Eu));
  p = fma_rn_ftz(p, f, bits(0xBE800042u));
  p = fma_rn_ftz(p, f, bits(0x3EAAAAE6u));
  p = fma_rn_ftz(p, f, bits(0xBF000000u));
  float res = fma_rn_ftz(k, bits(0x3F317218u), fma_rn_ftz(mul_rn(f, p), f, f));
  if (xb >= 0x7F800000u) {
    if (static_cast<int32_t>(xb) >= static_cast<int32_t>(0xBF800001u))
      res = fma_rn_ftz(x, bits(0x7F800000u), bits(0x7F800000u));
    if ((xb & 0x7FFFFFFFu) == 0u) res = bits(0x80000000u);
  }
  return res;
}

__device__ __forceinline__ float log_(float x) {
  const uint32_t small = lt_f(x, bits(0x00800000u));
  const uint32_t b = small ? __float_as_uint(mul_rn(x, bits(0x4B000000u))) : __float_as_uint(x);
  const uint32_t i = (b + 0xC0D55555u) & 0xFF800000u;
  const float k = fma_rn_ftz(cvt_rn_s32(static_cast<int32_t>(i)), bits(0x34000000u), bits(small ? 0xC1B80000u : 0u));
  const float f = add_rn(bits(b - i), bits(0xBF800000u));
  float p = fma_rn_ftz(bits(0xBE055027u), f, bits(0x3E1039F6u));
  p = fma_rn_ftz(p, f, bits(0xBDF8CDCCu));
  p = fma_rn_ftz(p, f, bits(0x3E0F2955u));
  p = fma_rn_ftz(p, f, bits(0xBE2AD8B9u));
  p = fma_rn_ftz(p, f, bits(0x3E4CED0Bu));
  p = fma_rn_ftz(p, f, bits(0xBE7FFF22u));
  p = fma_rn_ftz(p, f, bits(0x3EAAAA78u));
  p = fma_rn_ftz(p, f, bits(0xBF000000u));
  float res = fma_rn_ftz(k, bits(0x3F317218u), fma_rn_ftz(mul_rn(f, p), f, f));
  if (b >= 0x7F800000u) res = fma_rn_ftz(bits(b), bits(0x7F800000u), bits(0x7F800000u));
  if ((b & 0x7FFFFFFFu) == 0u) res = bits(0xFF800000u);
  return res;
}

__device__ __forceinline__ float selection(float logit) {
  return div_rn(bits(0x3F800000u), add_rn(exp_(bits(__float_as_uint(logit) ^ 0x80000000u)), bits(0x3F800000u)));
}

__device__ __forceinline__ float log_prob(float logit) {
  return sub_rn(min_f(logit, bits(0u)), log1p_(exp_(neg_f(abs_f(logit)))));
}

__device__ __forceinline__ float ld_cg_f32(const float* p) { return __ldcg(p); }
__device__ __forceinline__ void named_sync(int id, int threads) {
  asm volatile("bar.sync %0, %1;" : : "r"(id), "r"(threads) : "memory");
}

__device__ __forceinline__ void route_token(const RouteArgs& p, RouteSmem& s, int row, float bias_col, float global, float logit) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, col = tid & (kCols - 1);
  if (tid < kCols) {
    const bool real = col < kCols;
      float score = selection(logit);
      if (p.bias != nullptr) score = add_rn(score, real ? bias_col : bits(0u));
      const uint32_t b = real ? __float_as_uint(score) : 0xFF800000u;
      const uint32_t ordered = b ^ (static_cast<int32_t>(b) > -1 ? 0x80000000u : 0xFFFFFFFFu);
      s.key[col] =
          col < p.block_n ? (static_cast<uint64_t>(ordered) << 16) | static_cast<uint32_t>(p.block_n - col) : 0ull;
  } else {
    s.lp[col] = log_prob(logit);
  }
  named_sync(2, 256);
  if (tid < kCols) {
    const uint64_t mine = s.key[col];
    const ulonglong2* own = reinterpret_cast<const ulonglong2*>(s.key + 32 * warp);
    int rank = 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const ulonglong2 k = own[j];
      rank += (k.x > mine ? 1 : 0) + (k.y > mine ? 1 : 0);
    }
    if (rank < kTopK) s.cand[kTopK * warp + rank] = mine;
    named_sync(3, kCols);
    int place = rank;
#pragma unroll
    for (int w = 1; w < 4; ++w) {
      const ulonglong2* theirs = reinterpret_cast<const ulonglong2*>(s.cand + kTopK * ((warp + w) & 3));
#pragma unroll
      for (int j = 0; j < kTopK / 2; ++j) {
        const ulonglong2 k = theirs[j];
        place += (k.x > mine ? 1 : 0) + (k.y > mine ? 1 : 0);
      }
    }
    if (place < kTopK) s.top[place] = col;
  }
  named_sync(2, 256);
  if (warp == 0) {
    if (lane < kTopK) p.ids[row * kTopK + lane] = s.top[lane];
    __syncwarp();
    if (lane == 0) {
      unsigned prior;
      asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(prior) : "l"(p.ticket) : "memory");
      s.last = prior == static_cast<unsigned>(p.m - 1);
    }
  } else if (warp == 1) {
    const int id = lane < kTopK ? s.top[lane] : 0;
    const float lp = s.lp[id];
    float top = lp;
#pragma unroll
    for (int sh = 4; sh > 0; sh >>= 1) top = max_f(top, __shfl_xor_sync(0xFFFFFFFFu, top, sh));
    const float shifted = exp_(sub_rn(lp, top));
    float total = add_rn(shifted, __shfl_xor_sync(0xFFFFFFFFu, shifted, 2));
    total = add_rn(total, __shfl_xor_sync(0xFFFFFFFFu, total, 1));
    total = add_rn(total, __shfl_xor_sync(0xFFFFFFFFu, total, 4));
    float weight = exp_(sub_rn(lp, add_rn(top, log_(total))));
    weight = mul_rn(weight, p.route_scale);
    weight = mul_rn(weight, global);
    if (lane < kTopK) p.weights[row * kTopK + lane] = weight;
  }
}

__device__ __forceinline__ void route_last(const RouteArgs& p, RouteSmem& s) {
  const int tid = threadIdx.x, lane = tid & 31, all = static_cast<int>(blockDim.x);
  const int log2 = p.block_log2, block = 1 << log2;
  const bool router = tid < kRouteThreads;
  const int ids = p.m * kTopK, words = (p.m + 31) >> 5;
  for (int i = tid; i < ids; i += all) {
    const int e = __ldcg(p.ids + i) & (kCols - 1), t = i >> 3;  // r4w4h: ids are 0..127; bound the shared index
    s.id[i] = static_cast<uint8_t>(e);
    atomicOr(&s.mask[(t >> 5) * kCols + e], 1u << (t & 31));
    atomicAdd(&s.rows[e], 1u);
  }
  __syncthreads();
  const int e = tid - kRole;
  const bool expert = router && e >= 0;
  int first_block = 0, blocks = 0;
  if (expert) {
    const int rows = static_cast<int>(s.rows[e]);
    for (int w = 0, before = 0; w < words; ++w) {
      s.pre[w * kCols + e] = static_cast<uint16_t>(before);
      before += __popc(s.mask[w * kCols + e]);
    }
    blocks = (rows + block - 1) >> log2;
    int scan_rows = rows, scan_blocks = blocks, prior_rows = 0, prior_blocks = 0;
#pragma unroll
    for (int sh = 1; sh < 32; sh <<= 1) {
      const int below_rows = __shfl_up_sync(0xFFFFFFFFu, scan_rows, sh);
      const int below_blocks = __shfl_up_sync(0xFFFFFFFFu, scan_blocks, sh);
      if (lane >= sh) {
        scan_rows += below_rows;
        scan_blocks += below_blocks;
      }
    }
    for (int other = lane; other < (e & ~31); other += 32) {
      const int theirs = static_cast<int>(s.rows[other]);
      prior_rows += theirs;
      prior_blocks += (theirs + block - 1) >> log2;
    }
#pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) {
      prior_rows += __shfl_xor_sync(0xFFFFFFFFu, prior_rows, sh);
      prior_blocks += __shfl_xor_sync(0xFFFFFFFFu, prior_blocks, sh);
    }
    first_block = prior_blocks + scan_blocks - blocks;
    s.first_row[e] = prior_rows + scan_rows - rows;
    s.first_block[e] = first_block;
    if (e == kCols - 1) s.total = first_block + blocks;
  }
  __syncthreads();
  if (tid >= kRole && tid < kRouteThreads) {
    const unsigned below = __ballot_sync(0xFFFFFFFFu, e >= p.cut_lo && e < p.cut_hi && 2 * first_block + blocks <= s.total);
    if (lane == 0) s.below[(tid - kRole) >> 5] = __popc(below);
  }
  __syncthreads();
  const int at = p.cut_lo + s.below[0] + s.below[1] + s.below[2] + s.below[3], at_block = s.first_block[at];
  const int base = p.cut_rank ? at_block : 0;
  const int total = p.cut_rank ? s.total - at_block : at_block;
  if (expert) {
    if (p.cut_rank ? e < at : e >= at) blocks = 0;
    first_block -= base;
  }
  for (int i = tid; i < ids; i += all) {
    const int x = s.id[i], t = i >> 3, w = t >> 5;
    const int rank = s.pre[w * kCols + x] + __popc(s.mask[w * kCols + x] & ((1u << (t & 31)) - 1u));
    s.d2s[s.first_row[x] + rank] = static_cast<uint16_t>(i);
  }
  if (expert)
    for (int b = first_block; b < first_block + blocks; ++b) s.bexp[b] = static_cast<uint8_t>(e);
  __syncthreads();
  for (int d = tid; d < ids; d += all) {
    const int x = s.id[d];
    p.dst2src[d] = s.d2s[d];
    p.ids2[d] = (p.cut_rank ? x >= at : x < at) ? x : p.outside;
  }
  for (int j = tid; j < (p.max_blocks << log2); j += all) {
    const int b = j >> log2;
    int source = ids;
    if (b < total) {
      const int x = s.bexp[b], within = ((b + base - s.first_block[x]) << log2) + (j & (block - 1));
      if (within < static_cast<int>(s.rows[x])) source = s.d2s[s.first_row[x] + within];
    }
    p.sorted_ids[j] = source;
  }
  for (int b = tid; b < p.max_blocks; b += all) p.expert_ids[b] = b < total ? static_cast<int>(s.bexp[b]) - p.start : -1;
  if (tid <= p.num_local) {
    const int x = p.start + tid;
    p.offsets[tid] = x < kCols ? s.first_row[x] : ids;
    if (tid < p.num_local) p.counts[tid] = (p.cut_rank ? x >= at : x < at) ? static_cast<int>(s.rows[x]) : 0;
  }
  if (tid == 0) *p.num_padded = total << log2;
}

constexpr int kThreads = 544;
constexpr int kHidden = 2304, kKc = kHidden / 64;
constexpr int kN = 8, kBlocks = 9, kKb = kKc / kBlocks;
constexpr int kAChunk = 64 * 128, kBChunk = kN * 128;
constexpr int kMaxGroups = 16;
constexpr int kFqLanes = 2 * (kHidden / 16);
constexpr int kFqThread = 256;
static_assert(kKb == 4 && kFqLanes == 9 * 32, "the k cut and the fq's warps");

constexpr int kP = 2 * kKb * kAChunk + kKb * kBChunk, kBars = kP + kBlocks * kCols * 4, kRoute = kBars + 64, kSmem = kRoute + static_cast<int>(sizeof(RouteSmem)) + 1024;
static_assert(kSmem <= 227 * 1024, "shared memory");
struct Params {
  const uint16_t* x;
  const float* gate_bias;
  const float* gate_one;
  float route_scale;
  float* logits;
  int32_t* ids;
  float* weights;
  int32_t* dst2src;
  int32_t* counts;
  int32_t* offsets;
  int32_t* sorted_ids;
  int32_t* expert_ids;
  int32_t* num_padded;
  uint16_t* xq;
  float* x_amax;
  int* counters;
  int32_t* ids2;
  int T, start, num_local, block_log2, max_blocks;
  int cut_rank, cut_lo, cut_hi, outside;
};

__device__ __forceinline__ void mbar_init_fence() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
__device__ __forceinline__ uint32_t cluster_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
__device__ __forceinline__ float* remote(const float* local, uint32_t rank) {
  uint64_t a;
  asm volatile("mapa.u64 %0, %1, %2;" : "=l"(a) : "l"(local), "r"(rank));
  return reinterpret_cast<float*>(a);
}

__global__ void __launch_bounds__(kThreads, 1) __cluster_dims__(kBlocks, 1, 1)
    front_kernel(const __grid_constant__ CUtensorMap gate_map, const __grid_constant__ CUtensorMap x_map, const __grid_constant__ Params p) {
  extern __shared__ uint8_t raw[];
  uint8_t* base = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(raw) + 1023) & ~static_cast<uintptr_t>(1023));
  uint8_t *Gs = base, *Xs = Gs + 2 * kKb * kAChunk;
  float* Ps = reinterpret_cast<float*>(base + kP);
  uint64_t* bars = reinterpret_cast<uint64_t*>(base + kBars);
  RouteSmem& rs = *reinterpret_cast<RouteSmem*>(base + kRoute);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int b = static_cast<int>(cluster_rank()), t0 = static_cast<int>(blockIdx.x) / kBlocks * kN, tok = t0 + b;
  const bool owner = b < kN && tok < p.T;
  if (tid == 0) {
    mbar_init(bars, 1);
    mbar_init(bars + 1, 1);
    mbar_init_fence();
    mbar_expect_tx(bars, 2 * kKb * kAChunk);
    tma_3d(Gs, &gate_map, 0, b * kKb, bars);
    tma_3d(Gs + kKb * kAChunk, &gate_map, 64, b * kKb, bars);
  }
  __syncthreads();
  cluster_arrive();
  const float bias_col = tid < kCols && p.gate_bias != nullptr ? p.gate_bias[tid] : 0.0f;
  const float global = *p.gate_one;
  for (int i = tid; i < kCols * ((p.T + 31) >> 5); i += kThreads) rs.mask[i] = 0u;
  for (int i = tid; i < kCols; i += kThreads) rs.rows[i] = 0u;
  pdl_wait();
  asm volatile("griddepcontrol.launch_dependents;");
  if (tid == 0) {
    mbar_expect_tx(bars + 1, kKb * kBChunk);
    tma_3d(Xs, &x_map, t0, b * kKb, bars + 1);
  }
  if (warp < 8) {
    const int half = warp >> 2, q = warp & 3, c = lane >> 2, n2 = 2 * (lane & 3);
    float d[kN / 2];
#pragma unroll
    for (int i = 0; i < kN / 2; ++i) d[i] = 0.0f;
    mbar_wait(bars, 0);
    mbar_wait(bars + 1, 0);
#pragma unroll 1
    for (int ch = 0; ch < kKb; ++ch) {
      fence_acc(d);
      wgmma_fence();
      const uint64_t da = desc_of(Gs + (half * kKb + ch) * kAChunk), db = desc_of(Xs + ch * kBChunk);
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) wgmma<kN>(d, da + 2 * kk, db + 2 * kk, (ch | kk) != 0);
      wgmma_commit();
      fence_acc(d);
    }
    wgmma_wait<0>();
    fence_acc(d);
    cluster_wait();
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int r = 0; r < 2; ++r) remote(Ps, n2 + r)[b * kCols + 64 * half + 16 * q + c + 8 * i] = d[2 * i + r];
    cluster_arrive();
    cluster_wait();
    if (owner) {
      const int col = tid & (kCols - 1);
      float logit = Ps[col];
#pragma unroll
      for (int g = 1; g < kBlocks; ++g) logit = add_rn(logit, Ps[g * kCols + col]);
      if (tid < kCols && p.logits != nullptr) p.logits[tok * kCols + col] = logit;
      RouteArgs ra;
      ra.logits = p.logits;
      ra.bias = p.gate_bias;
      ra.global_scale = p.gate_one;
      ra.route_scale = p.route_scale;
      ra.ids = p.ids;
      ra.weights = p.weights;
      ra.dst2src = p.dst2src;
      ra.counts = p.counts;
      ra.offsets = p.offsets;
      ra.sorted_ids = p.sorted_ids;
      ra.expert_ids = p.expert_ids;
      ra.num_padded = p.num_padded;
      ra.ticket = reinterpret_cast<unsigned*>(p.counters + kMaxGroups);
      ra.m = p.T;
      ra.block_n = kCols;
      ra.start = p.start;
      ra.num_local = p.num_local;
      ra.block_log2 = p.block_log2;
      ra.max_blocks = p.max_blocks;
      ra.ids2 = p.ids2;
      ra.cut_rank = p.cut_rank;
      ra.cut_lo = p.cut_lo;
      ra.cut_hi = p.cut_hi;
      ra.outside = p.outside;
      route_token(ra, rs, tok, bias_col, global, logit);
    }
  } else {
    cluster_wait();
    cluster_arrive();
    if (owner) {
      __shared__ float s_max[9];
      const int gi = (tid - kFqThread) >> 1, part = tid & 1;
      const uint4 a = *reinterpret_cast<const uint4*>(p.x + static_cast<int64_t>(tok) * kHidden + gi * 16 + part * 8);
      const uint32_t w[4] = {a.x, a.y, a.z, a.w};
      float x[8];
      float mx = 0.0f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        x[2 * j] = from_bf16(w[j] & 0xFFFFu);
        x[2 * j + 1] = from_bf16(w[j] >> 16);
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) mx = max_f(mx, abs_f(x[j]));
#pragma unroll
      for (int sh = 16; sh > 0; sh >>= 1) mx = max_f(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, sh));
      if (lane == 0) s_max[warp - 8] = mx;
      named_sync(1, kFqLanes);
      float amax = s_max[0];
#pragma unroll
      for (int i = 1; i < 9; ++i) amax = max_f(amax, s_max[i]);
      uint32_t qv[4];
      nvfp4_pair(x, nv_row(amax), qv);
      *reinterpret_cast<uint4*>(p.xq + static_cast<int64_t>(tok) * kHidden + gi * 16 + part * 8) = make_uint4(qv[0], qv[1], qv[2], qv[3]);
      if (tid == kFqThread) p.x_amax[tok] = amax;
    }
    cluster_wait();
  }
  if (!owner) return;
  __syncthreads();
  if (rs.last) {
    RouteArgs ra;
      ra.logits = p.logits;
      ra.bias = p.gate_bias;
      ra.global_scale = p.gate_one;
      ra.route_scale = p.route_scale;
      ra.ids = p.ids;
      ra.weights = p.weights;
      ra.dst2src = p.dst2src;
      ra.counts = p.counts;
      ra.offsets = p.offsets;
      ra.sorted_ids = p.sorted_ids;
      ra.expert_ids = p.expert_ids;
      ra.num_padded = p.num_padded;
      ra.ticket = reinterpret_cast<unsigned*>(p.counters + kMaxGroups);
      ra.m = p.T;
      ra.block_n = kCols;
      ra.start = p.start;
      ra.num_local = p.num_local;
      ra.block_log2 = p.block_log2;
      ra.max_blocks = p.max_blocks;
      ra.ids2 = p.ids2;
      ra.cut_rank = p.cut_rank;
      ra.cut_lo = p.cut_lo;
      ra.cut_hi = p.cut_hi;
      ra.outside = p.outside;
    route_last(ra, rs);
    __syncthreads();
    if (tid == 0) p.counters[kMaxGroups] = 0;
  }
}

inline int64_t ints() { return kMaxGroups + 1; }
static inline void allow() {
  static const bool done = [] {
    if (cudaFuncSetAttribute(front_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess) throw std::runtime_error("bv_frc: cluster of nine refused");
    if (cudaFuncSetAttribute(front_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem) != cudaSuccess) throw std::runtime_error("bv_frc: shared memory");
    return true;
  }();
  (void)done;
}

inline int64_t fit() {
  allow();
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(kBlocks);
  config.blockDim = dim3(kThreads);
  config.dynamicSmemBytes = kSmem;
  cudaLaunchAttribute attr[1] = {};
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = kBlocks;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  config.attrs = attr;
  config.numAttrs = 1;
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, front_kernel, &config) != cudaSuccess) return -1;
  return n;
}

inline void run(tvm::ffi::TensorView x, int64_t gate, int64_t bias, int64_t one, int64_t logits, int64_t ids, int64_t weights, int64_t dst2src, int64_t counts, int64_t offsets, int64_t sorted_ids, int64_t expert_ids, int64_t num_padded, int64_t ids2, int64_t xq, int64_t amax,
                int64_t counters, double route_scale, int64_t start, int64_t num_local, int64_t block, int64_t cut_rank, int64_t cut_lo, int64_t cut_hi, int64_t outside, int64_t sms, int64_t pdl) {
  const int64_t T = x.shape()[0];
  if (x.shape()[1] != kHidden || T < 1 || T > kRouteMaxTokens || reinterpret_cast<uintptr_t>(x.data_ptr()) % 16) throw std::runtime_error("bv_frc: x");
  int log2 = 0;
  while ((int64_t{1} << log2) < block) ++log2;
  if ((int64_t{1} << log2) != block || block < 8 || block > 64) throw std::runtime_error("bv_frc: block");
  if (num_local < 1 || start < 0 || start + num_local > kCols || cut_rank < 0 || cut_rank > 1 || cut_lo < 1 || cut_lo > cut_hi || cut_hi >= kCols) throw std::runtime_error("bv_frc: experts");
  const int grid = kBlocks * static_cast<int>((T + kN - 1) / kN);
  (void)sms;
  auto ptr = [](int64_t a) { return reinterpret_cast<void*>(a); };
  Params p = {};
  p.x = static_cast<const uint16_t*>(x.data_ptr());
  p.gate_bias = static_cast<const float*>(ptr(bias));
  p.gate_one = static_cast<const float*>(ptr(one));
  p.route_scale = static_cast<float>(route_scale);
  p.logits = static_cast<float*>(ptr(logits));
  p.ids = static_cast<int32_t*>(ptr(ids));
  p.weights = static_cast<float*>(ptr(weights));
  p.dst2src = static_cast<int32_t*>(ptr(dst2src));
  p.counts = static_cast<int32_t*>(ptr(counts));
  p.offsets = static_cast<int32_t*>(ptr(offsets));
  p.sorted_ids = static_cast<int32_t*>(ptr(sorted_ids));
  p.expert_ids = static_cast<int32_t*>(ptr(expert_ids));
  p.num_padded = static_cast<int32_t*>(ptr(num_padded));
  p.ids2 = static_cast<int32_t*>(ptr(ids2));
  p.xq = static_cast<uint16_t*>(ptr(xq));
  p.x_amax = static_cast<float*>(ptr(amax));
  p.counters = static_cast<int*>(ptr(counters));
  p.T = static_cast<int>(T);
  p.start = static_cast<int>(start);
  p.num_local = static_cast<int>(num_local);
  p.block_log2 = log2;
  p.max_blocks = static_cast<int>((T * kTopK + block - 1) / block + num_local);
  p.cut_rank = static_cast<int>(cut_rank);
  p.cut_lo = static_cast<int>(cut_lo);
  p.cut_hi = static_cast<int>(cut_hi);
  p.outside = static_cast<int>(outside);
  const CUtensorMap gate_map = bf16_map(ptr(gate), kCols, kHidden, 64, kKb);
  const CUtensorMap x_map = bf16_map(x.data_ptr(), static_cast<uint64_t>(T), kHidden, kN, kKb);
  allow();
  host::LaunchKernel(dim3(static_cast<unsigned>(grid)), kThreads, x.device(), kSmem).enable_pdl(pdl != 0)(front_kernel, gate_map, x_map, p);
}
}
