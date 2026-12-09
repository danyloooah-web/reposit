#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace sglang::bv_cmc {

constexpr int kW = 2304, kR = 64, kK = 2 * kW, kWG = 2, kDG = 2, kThreads = 128 * kWG, kBlocks = 9, kCols = kW / kBlocks, kTiles = kCols / 64, kChunks = kK / kBlocks / 64;
static_assert(kCols == 256 && kTiles == 4 && kChunks == 8, "split");

constexpr int kTile = 64 * 128;
#define CMC_DEV static __device__ __forceinline__

CMC_DEV uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
CMC_DEV void mbar_init(uint64_t* bar, uint32_t count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count) : "memory"); }
CMC_DEV void mbar_expect_tx(uint64_t* bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory"); }
CMC_DEV void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}" ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}

CMC_DEV void tma_3d(void* dst, const CUtensorMap* map, int row, int chunk, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];" ::"r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(0), "r"(row), "r"(chunk) : "memory");
}

CMC_DEV void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
CMC_DEV void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
CMC_DEV void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
CMC_DEV uint8_t* remote(const void* local, uint32_t rank) {
  uint64_t a;
  asm volatile("mapa.u64 %0, %1, %2;" : "=l"(a) : "l"(local), "r"(rank));
  return reinterpret_cast<uint8_t*>(a);
}

CMC_DEV uint32_t cluster_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
CMC_DEV void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
CMC_DEV void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int M> CMC_DEV void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(M) : "memory"); }
template <int D> CMC_DEV void fence_acc(float (&d)[D]) {
#pragma unroll
  for (int i = 0; i < D; ++i) asm volatile("" : "+f"(d[i])::"memory");
}

CMC_DEV uint64_t desc_of(const void* p) { return (static_cast<uint64_t>((smem_u32(p) & 0x3FFFF) >> 4)) | (1ull << 16) | (64ull << 32) | (1ull << 62); }
CMC_DEV void wgmma(float (&d)[8], uint64_t a, uint64_t b, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "l"(a), "l"(b), "r"(scale_d));
}

CMC_DEV void wgmma(float (&d)[12], uint64_t a, uint64_t b, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %14, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, %12, %13, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
               : "l"(a), "l"(b), "r"(scale_d));
}

CMC_DEV void wgmma(float (&d)[4], uint64_t a, uint64_t b, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, %4, %5, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "l"(a), "l"(b), "r"(scale_d));
}

CMC_DEV float add_rn(float a, float b) { float r; asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
CMC_DEV float mul_rn(float a, float b) { float r; asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
CMC_DEV float fma_rn(float a, float b, float c) { float r; asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c)); return r; }
CMC_DEV float neg(float a) { float r; asm("neg.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
CMC_DEV float rsqrt_approx(float a) { float r; asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
CMC_DEV float rcp_approx(float a) { float r; asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
CMC_DEV float ex2_approx(float a) { float r; asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
CMC_DEV float min_f(float a, float b) { float r; asm("min.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
CMC_DEV uint32_t bf16_bits(float x) { uint16_t h; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x)); return h; }
CMC_DEV uint32_t pack_bf16x2(float lo, float hi) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
CMC_DEV float from_bf16(uint32_t h) { return __uint_as_float(h << 16); }
template <int V> struct Int { static constexpr int value = V; };
struct Params {
  const float* dest;
  const float* message;
  const uint16_t* weight[3];
  uint16_t* out;
  int64_t dest_stride;
  float eps;
  int T, num, parts;
};

constexpr int smem_bytes(int n) { return kChunks * kTile + 2 * kTiles * kTile + kChunks * n * 128 + 2 * n * 1024 + n * 128 + kDG * kBlocks * n * 32 + n * 128 + (4 * kWG + kBlocks + 1) * n * 4 + 64 + 1024; }

template <int N>
__global__ void __launch_bounds__(kThreads, 1) __cluster_dims__(kBlocks, 1, 1)
    cmc_kernel(const __grid_constant__ CUtensorMap x_map, const __grid_constant__ CUtensorMap w_map, const __grid_constant__ CUtensorMap g_map, const __grid_constant__ CUtensorMap f_map, const __grid_constant__ CUtensorMap d_map,
               const __grid_constant__ CUtensorMap m_map, const __grid_constant__ Params p) {
  extern __shared__ uint8_t raw[];
  constexpr int kD = N / 2, kJ = N / 8;
  static_assert(N == 8 || N == 16 || N == 24, "rows");
  uint8_t* base = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(raw) + 1023) & ~static_cast<uintptr_t>(1023));
  uint8_t *Ws = base, *Gs = Ws + kChunks * kTile, *Fs = Gs + kTiles * kTile, *Xs = Fs + kTiles * kTile, *Ds = Xs + kChunks * N * 128, *Ms = Ds + N * 1024, *Hs = Ms + N * 1024;
  float* Rs = reinterpret_cast<float*>(Hs + N * 128);
  uint32_t* Hr = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(Rs) + kDG * kBlocks * N * 32);
  float* Sw = reinterpret_cast<float*>(Hr + 8 * kJ * 32);
  float *Sb = Sw + 4 * kWG * N, *Sr = Sb + kBlocks * N;
  uint64_t* bars = reinterpret_cast<uint64_t*>(Sr + N);
  const int tid = threadIdx.x, wg = tid >> 7, warp = (tid >> 5) & 3, lane = tid & 31;
  constexpr int kT = kTiles / kWG, kC = kChunks / kDG;
  const uint32_t b = cluster_rank();
  const int cl = blockIdx.x / kBlocks, m = cl / p.parts, r0 = (cl % p.parts) * N;
  if (tid == 0) {
#pragma unroll
    for (int i = 0; i < 4; ++i) mbar_init(bars + i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(bars + 2, kChunks * kTile);
    tma_3d(Ws, &w_map, m * kR, b * kChunks, bars + 2);
    mbar_expect_tx(bars + 1, 2 * kTiles * kTile);
#pragma unroll 1
    for (int t = 0; t < kTiles; ++t) {
      tma_3d(Gs + t * kTile, &g_map, m * kW + kCols * b + 64 * t, 0, bars + 1);
      tma_3d(Fs + t * kTile, &f_map, m * kW + kCols * b + 64 * t, 0, bars + 1);
    }
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (tid == 0) {
    mbar_expect_tx(bars, kChunks * N * 128);
    tma_3d(Xs, &x_map, m * p.T + r0, b * kChunks, bars);
  }
  __syncthreads();
  cluster_arrive();
  const int c = lane >> 2, q2 = lane & 3;
  const uint16_t* weight = p.weight[m];
  float wv[2 * kT];
#pragma unroll
  for (int t = 0; t < 2 * kT; ++t) wv[t] = weight ? from_bf16(weight[kCols * b + 64 * (wg * kT + (t >> 1)) + 16 * warp + c + 8 * (t & 1)]) : 1.0f;
  mbar_wait(bars + 2, 0);
  mbar_wait(bars, 0);
  if (tid == 0) {
    mbar_expect_tx(bars + 3, 2 * N * 1024);
    tma_3d(Ds, &d_map, (p.dest_stride ? m * p.T : 0) + r0, b * 8, bars + 3);
    tma_3d(Ms, &m_map, m * p.T + r0, b * 8, bars + 3);
  }
  if (wg < kDG) {
    float d[kD];
#pragma unroll
    for (int i = 0; i < kD; ++i) d[i] = 0.0f;
#pragma unroll 1
    for (int ch = 0; ch < kC; ++ch) {
      fence_acc(d);
      wgmma_fence();
      const uint64_t da = desc_of(Ws + (wg * kC + ch) * kTile), db = desc_of(Xs + (wg * kC + ch) * N * 128);
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) wgmma(d, da + 2 * kk, db + 2 * kk, (ch | kk) != 0);
      wgmma_commit();
      fence_acc(d);
    }
    wgmma_wait<0>();
    fence_acc(d);
    cluster_wait();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      float* dst = reinterpret_cast<float*>(remote(Rs, 2 * warp + i)) + ((kDG * b + wg) * 2 * kJ) * 32 + lane;
#pragma unroll
      for (int j = 0; j < kJ; ++j)
#pragma unroll
        for (int r = 0; r < 2; ++r) dst[(2 * j + r) * 32] = d[4 * j + 2 * i + r];
    }
  } else {
    cluster_wait();
  }
  cluster_arrive();
  cluster_wait();
  if (b < 8 && tid < 32 * kJ) {
    const float* src = Rs + 2 * (tid >> 5) * 32 + lane;
    float v0 = src[0], v1 = src[32];
#pragma unroll
    for (int g = 1; g < kDG * kBlocks; ++g) {
      v0 = add_rn(v0, src[g * 2 * kJ * 32]);
      v1 = add_rn(v1, src[g * 2 * kJ * 32 + 32]);
    }
    const uint32_t bits = pack_bf16x2(v0, v1);
#pragma unroll
    for (int dst = 0; dst < kBlocks; ++dst) reinterpret_cast<uint32_t*>(remote(Hr, dst))[b * kJ * 32 + tid] = bits;
  }
  cluster_arrive();
  cluster_wait();
#pragma unroll
  for (int k = 0; k < (32 * N + kThreads - 1) / kThreads; ++k) {
    const int at = tid + kThreads * k, ch = at / (kJ * 32), j = (at % (kJ * 32)) >> 5;
    if (at >= 32 * N) break;
    const uint32_t v = Hr[at];
    const int n = 8 * j + 2 * q2;
    *reinterpret_cast<uint16_t*>(Hs + n * 128 + ((ch ^ (n & 7)) << 4) + 2 * c) = static_cast<uint16_t>(v);
    *reinterpret_cast<uint16_t*>(Hs + (n + 1) * 128 + ((ch ^ ((n + 1) & 7)) << 4) + 2 * c) = static_cast<uint16_t>(v >> 16);
  }
  fence_proxy_async();
  __syncthreads();
  mbar_wait(bars + 1, 0);
  mbar_wait(bars + 3, 0);
  float gd[kT][kD], fd[kT][kD], y[kT * kD], sq[2 * kJ];
#pragma unroll
  for (int i = 0; i < 2 * kJ; ++i) sq[i] = 0.0f;
  const uint64_t dh = desc_of(Hs);
#pragma unroll
  for (int t = 0; t < kT; ++t) {
#pragma unroll
    for (int i = 0; i < kD; ++i) gd[t][i] = fd[t][i] = 0.0f;
    fence_acc(gd[t]);
    fence_acc(fd[t]);
    wgmma_fence();
    const uint64_t dg = desc_of(Gs + (wg * kT + t) * kTile), df = desc_of(Fs + (wg * kT + t) * kTile);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      wgmma(gd[t], dg + 2 * kk, dh + 2 * kk, kk != 0);
      wgmma(fd[t], df + 2 * kk, dh + 2 * kk, kk != 0);
    }
    wgmma_commit();
    fence_acc(gd[t]);
    fence_acc(fd[t]);
  }
  auto mix = [&](auto tile) {
    constexpr int t = decltype(tile)::value;
    wgmma_wait<kT - 1 - t>();
    fence_acc(gd[t]);
    fence_acc(fd[t]);
#pragma unroll
    for (int j = 0; j < kJ; ++j)
#pragma unroll
      for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int e = 4 * j + 2 * i + r, n = 8 * j + 2 * q2 + r, col = 64 * (wg * kT + t) + 16 * warp + c + 8 * i;
          const int at = (col >> 5) * N * 128 + n * 128 + (((col & 31) >> 2) ^ (n & 7)) * 16 + (col & 3) * 4;
          const float dv = *reinterpret_cast<const float*>(Ds + at), mv = *reinterpret_cast<const float*>(Ms + at);
          const float A = add_rn(ex2_approx(mul_rn(min_f(fd[t][e], 10.0f), 2.885390081777927f)), 1.0f), B = add_rn(ex2_approx(mul_rn(min_f(gd[t][e], 10.0f), 2.885390081777927f)), 1.0f);
          const float inv2 = mul_rn(rcp_approx(mul_rn(A, B)), 2.0f);
          const float keep = mul_rn(B, inv2), take = fma_rn(neg(A), inv2, 1.0f);
          const float v = add_rn(mul_rn(keep, dv), mul_rn(take, mv));
          y[t * kD + e] = v;
          sq[2 * j + r] = fma_rn(v, v, sq[2 * j + r]);
        }
  };
  mix(Int<0>{});
  if constexpr (kT > 1) mix(Int<1>{});
#pragma unroll
  for (int k = 0; k < 2 * kJ; ++k) {
    float v = sq[k];
    v = add_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 4));
    v = add_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 8));
    v = add_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
    if (lane < 4) Sw[(4 * wg + warp) * N + 8 * (k >> 1) + 2 * q2 + (k & 1)] = v;
  }
  __syncthreads();
  if (tid < N) {
    float v = Sw[tid];
#pragma unroll
    for (int q = 1; q < 4 * kWG; ++q) v = add_rn(v, Sw[q * N + tid]);
#pragma unroll
    for (int dst = 0; dst < kBlocks; ++dst) reinterpret_cast<float*>(remote(Sb, dst))[b * N + tid] = v;
  }
  cluster_arrive();
  cluster_wait();
  if (tid < N) {
    float v = Sb[tid];
#pragma unroll
    for (int g = 1; g < kBlocks; ++g) v = add_rn(v, Sb[g * N + tid]);
    Sr[tid] = rsqrt_approx(add_rn(mul_rn(v, 1.0f / kW), p.eps));
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < kJ; ++j)
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int n = 8 * j + 2 * q2 + r;
      const float rstd = Sr[n];
#pragma unroll
      for (int t = 0; t < kT; ++t)
#pragma unroll
        for (int i = 0; i < 2; ++i)
          *reinterpret_cast<uint16_t*>(Ds + n * 512 + (((8 * (wg * kT + t) + 2 * warp + i) ^ (n & 7)) << 4) + 2 * c) = static_cast<uint16_t>(bf16_bits(mul_rn(mul_rn(y[t * kD + 4 * j + 2 * i + r], rstd), wv[2 * t + i])));
    }
  __syncthreads();
  uint16_t* out = p.out + (static_cast<int64_t>(m) * p.T + r0) * kW + kCols * b;
#pragma unroll
  for (int e = 0; e < (32 * N + kThreads - 1) / kThreads; ++e) {
    const int at = tid + kThreads * e, n = at >> 5, ch = at & 31;
    if (at >= 32 * N) break;
    if (r0 + n < p.T) *reinterpret_cast<uint4*>(out + static_cast<int64_t>(n) * kW + 8 * ch) = *reinterpret_cast<const uint4*>(Ds + n * 512 + ((ch ^ (n & 7)) << 4));
  }
}

static inline PFN_cuTensorMapEncodeTiled_v12000 encode_tiled() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = [] {
    void* ptr = nullptr;
    cudaDriverEntryPointQueryResult result;
    const auto err = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &result);
    if (err != cudaSuccess || result != cudaDriverEntryPointSuccess || ptr == nullptr) throw std::runtime_error("bv_cmc: cuTensorMapEncodeTiled entry point unavailable");
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
  }();
  return fn;
}

static inline CUtensorMap bf16_map(const void* ptr, uint64_t rows, uint64_t k, uint32_t box_rows, uint32_t box_chunks) {
  CUtensorMap map;
  const cuuint64_t dims[3] = {64, rows, k / 64};
  const cuuint64_t strides[2] = {k * 2, 128};
  const cuuint32_t box[3] = {64, box_rows, box_chunks};
  const cuuint32_t elem[3] = {1, 1, 1};
  const CUresult r = encode_tiled()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(ptr), dims, strides, box, elem, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                    CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) throw std::runtime_error("bv_cmc: cuTensorMapEncodeTiled failed " + std::to_string(r));
  return map;
}

static inline CUtensorMap fp32_map(const void* ptr, uint64_t rows, uint32_t box_rows) {
  CUtensorMap map;
  const cuuint64_t dims[3] = {32, rows, kW / 32};
  const cuuint64_t strides[2] = {kW * 4, 128};
  const cuuint32_t box[3] = {32, box_rows, 8};
  const cuuint32_t elem[3] = {1, 1, 1};
  const CUresult r = encode_tiled()(&map, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 3, const_cast<void*>(ptr), dims, strides, box, elem, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                    CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) throw std::runtime_error("bv_cmc: cuTensorMapEncodeTiled (FP32) failed " + std::to_string(r));
  return map;
}

template <int N>
static inline void allow() {
  static const bool done = [] {
    if (cudaFuncSetAttribute(cmc_kernel<N>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess) throw std::runtime_error("bv_cmc: cluster of nine refused");
    if (cudaFuncSetAttribute(cmc_kernel<N>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes(N)) != cudaSuccess) throw std::runtime_error("bv_cmc: shared memory");
    return true;
  }();
  (void)done;
}

template <int N>
inline int64_t clusters() {
  allow<N>();
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(kBlocks);
  config.blockDim = dim3(kThreads);
  config.dynamicSmemBytes = smem_bytes(N);
  cudaLaunchAttribute attr[1] = {};
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = kBlocks;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  config.attrs = attr;
  config.numAttrs = 1;
  int n = 0;
  if (cudaOccupancyMaxActiveClusters(&n, cmc_kernel<N>, &config) != cudaSuccess) return -1;
  return n;
}

template <int N>
inline void run(tvm::ffi::TensorView normed, int64_t down, int64_t gain, int64_t forget, int64_t dest, int64_t dest_stride, int64_t message, int64_t w0, int64_t w1, int64_t w2, int64_t out, double eps, int64_t pdl) {
  const int64_t num = normed.shape()[0], T = normed.shape()[1];
  if (normed.ndim() != 3 || normed.shape()[2] != kK || num < 1 || num > 3 || T < 1 || T > 256) throw std::runtime_error("bv_cmc: shape");
  if (!down || !gain || !forget || !dest || !message || !out || reinterpret_cast<uintptr_t>(normed.data_ptr()) % 16) throw std::runtime_error("bv_cmc: operands");
  auto ptr = [](int64_t a) { return reinterpret_cast<void*>(a); };
  allow<N>();
  Params p = {};
  p.dest = static_cast<const float*>(ptr(dest));
  p.message = static_cast<const float*>(ptr(message));
  p.weight[0] = static_cast<const uint16_t*>(ptr(w0));
  p.weight[1] = static_cast<const uint16_t*>(ptr(w1));
  p.weight[2] = static_cast<const uint16_t*>(ptr(w2));
  p.out = static_cast<uint16_t*>(ptr(out));
  p.dest_stride = dest_stride;
  p.eps = static_cast<float>(eps);
  p.T = static_cast<int>(T);
  p.num = static_cast<int>(num);
  p.parts = static_cast<int>((T + N - 1) / N);
  const CUtensorMap x_map = bf16_map(normed.data_ptr(), static_cast<uint64_t>(num * T), kK, N, kChunks);
  const CUtensorMap w_map = bf16_map(ptr(down), static_cast<uint64_t>(num * kR), kK, 64, kChunks);
  const CUtensorMap g_map = bf16_map(ptr(gain), static_cast<uint64_t>(num * kW), kR, 64, 1);
  const CUtensorMap f_map = bf16_map(ptr(forget), static_cast<uint64_t>(num * kW), kR, 64, 1);
  const CUtensorMap d_map = fp32_map(p.dest, static_cast<uint64_t>((dest_stride ? num : 1) * T), N);
  const CUtensorMap m_map = fp32_map(p.message, static_cast<uint64_t>(num * T), N);
  if (dest_stride && dest_stride != T * kW) throw std::runtime_error("bv_cmc: destination stride");
  auto kernel = cmc_kernel<N>;
  host::LaunchKernel(dim3(static_cast<uint32_t>(num * p.parts * kBlocks)), kThreads, normed.device(), smem_bytes(N)).enable_pdl(pdl != 0)(kernel, x_map, w_map, g_map, f_map, d_map, m_map, p);
}
}
