#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace sglang::bv_cmn {

constexpr int kW = 2304, kR = 64, kK = 2 * kW, kRows = 64, kThreads = 128;
constexpr int kTiles = kW / 64, kGroups = 9, kChunks = 8;
static_assert(kGroups * kChunks * 64 == kK && kGroups <= kTiles, "down groups");

constexpr int kTile = 64 * 128;
constexpr int kSmem = (2 * kChunks + 3) * kTile + 64 + 1024;
constexpr int kCounts = 3;
#define CMN_DEV static __device__ __forceinline__

CMN_DEV uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
CMN_DEV void mbar_init(uint64_t* bar, uint32_t count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count) : "memory"); }
CMN_DEV void mbar_expect_tx(uint64_t* bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory"); }
CMN_DEV void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}" ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}

CMN_DEV void tma_3d(void* dst, const CUtensorMap* map, int row, int chunk, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];" ::"r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(0), "r"(row), "r"(chunk) : "memory");
}

CMN_DEV void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
CMN_DEV void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
CMN_DEV void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> CMN_DEV void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
CMN_DEV void fence_acc(float (&d)[32]) {
#pragma unroll
  for (int i = 0; i < 32; ++i) asm volatile("" : "+f"(d[i])::"memory");
}

CMN_DEV uint64_t desc_of(const void* p) { return (static_cast<uint64_t>((smem_u32(p) & 0x3FFFF) >> 4)) | (1ull << 16) | (64ull << 32) | (1ull << 62); }
CMN_DEV void wgmma64(float (&d)[32], uint64_t a, uint64_t b, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
               "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
                 "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "l"(a), "l"(b), "r"(scale_d));
}

CMN_DEV float add_rn(float a, float b) { float r; asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
CMN_DEV float mul_rn(float a, float b) { float r; asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
CMN_DEV float neg(float a) { float r; asm("neg.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
CMN_DEV float rsqrt_approx(float a) { float r; asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
CMN_DEV uint32_t bf16_bits(float x) { uint16_t h; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x)); return h; }
CMN_DEV uint32_t pack_bf16x2(float lo, float hi) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
CMN_DEV float from_bf16(uint32_t h) { return __uint_as_float(h << 16); }
CMN_DEV void spin_ge(const int* p, int target) {
  int v;
  do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); } while (v < target);
}

CMN_DEV void release_count(int* p) { asm volatile("red.release.gpu.global.add.s32 [%0], 1;" : : "l"(p) : "memory"); }
struct Params {
  const float* dest;
  const float* message;
  const uint16_t* weight[3];
  uint16_t* out;
  float* partials;
  float* ss;
  int* counts;
  int64_t dest_stride;
  float eps;
  int T, num;
};

__global__ void __launch_bounds__(kThreads, 1)
    cmn_kernel(const __grid_constant__ CUtensorMap x_map, const __grid_constant__ CUtensorMap w_map, const __grid_constant__ CUtensorMap g_map, const __grid_constant__ CUtensorMap f_map, const __grid_constant__ Params p) {
  extern __shared__ uint8_t raw[];
  uint8_t* base = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(raw) + 1023) & ~static_cast<uintptr_t>(1023));
  uint8_t *Xs = base, *Ws = base + kChunks * kTile, *Gs = base + 2 * kChunks * kTile, *Fs = Gs + kTile, *Hs = Fs + kTile;
  uint64_t* bars = reinterpret_cast<uint64_t*>(Hs + kTile);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int m = blockIdx.x / kTiles, c = blockIdx.x % kTiles;
  const bool down = c < kGroups;
  int* counts = p.counts + m * kCounts;
  if (tid == 0) {
    mbar_init(bars, 1);
    mbar_init(bars + 1, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(bars + 1, 2 * kTile);
    tma_3d(Gs, &g_map, m * kW + 64 * c, 0, bars + 1);
    tma_3d(Fs, &f_map, m * kW + 64 * c, 0, bars + 1);
    if (down) tma_3d(Ws, &w_map, m * kR, c * kChunks, bars);
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (tid == 0 && down) {
    mbar_expect_tx(bars, 2 * kChunks * kTile);
    tma_3d(Xs, &x_map, m * p.T, c * kChunks, bars);
  }
  __syncthreads();
  const int row0 = 16 * warp + (lane >> 2), col0 = 2 * (lane & 3);
  const float* dest = p.dest + m * p.dest_stride;
  const float* msg = p.message + static_cast<int64_t>(m) * p.T * kW;
  float dv[32], mv[32];
#pragma unroll
  for (int j = 0; j < 8; ++j)
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int row = row0 + 8 * i, col = 64 * c + 8 * j + col0;
      float2 a = {0.0f, 0.0f}, b = {0.0f, 0.0f};
      if (row < p.T) {
        a = *reinterpret_cast<const float2*>(dest + static_cast<int64_t>(row) * kW + col);
        b = *reinterpret_cast<const float2*>(msg + static_cast<int64_t>(row) * kW + col);
      }
      dv[4 * j + 2 * i] = a.x; dv[4 * j + 2 * i + 1] = a.y;
      mv[4 * j + 2 * i] = b.x; mv[4 * j + 2 * i + 1] = b.y;
    }
  if (down) {
    mbar_wait(bars, 0);
    float d[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) d[i] = 0.0f;
#pragma unroll 1
    for (int ch = 0; ch < kChunks; ++ch) {
      fence_acc(d);
      wgmma_fence();
      const uint64_t da = desc_of(Xs + ch * kTile), db = desc_of(Ws + ch * kTile);
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) wgmma64(d, da + 2 * kk, db + 2 * kk, (ch | kk) != 0);
      wgmma_commit();
      fence_acc(d);
    }
    wgmma_wait<0>();
    fence_acc(d);
    float* out = p.partials + (static_cast<int64_t>(m) * kGroups + c) * kRows * kR;
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int i = 0; i < 2; ++i)
        if (row0 + 8 * i < p.T) *reinterpret_cast<float2*>(out + (row0 + 8 * i) * kR + 8 * j + col0) = make_float2(d[4 * j + 2 * i], d[4 * j + 2 * i + 1]);
    __syncthreads();
    if (tid == 0) release_count(counts);
  }
  if (tid == 0) spin_ge(counts, kGroups);
  __syncthreads();
  {
    const float* part = p.partials + static_cast<int64_t>(m) * kGroups * kRows * kR;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int at = tid + 128 * q, row = at >> 3, ch = at & 7;
      uint4 h = make_uint4(0u, 0u, 0u, 0u);
      if (row < p.T) {
        const float* src = part + row * kR + 8 * ch;
        float4 a = *reinterpret_cast<const float4*>(src), b = *reinterpret_cast<const float4*>(src + 4);
        float sum[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int g = 1; g < kGroups; ++g) {
          a = *reinterpret_cast<const float4*>(src + g * kRows * kR);
          b = *reinterpret_cast<const float4*>(src + g * kRows * kR + 4);
          const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
          for (int k = 0; k < 8; ++k) sum[k] = add_rn(sum[k], v[k]);
        }
        h = make_uint4(pack_bf16x2(sum[0], sum[1]), pack_bf16x2(sum[2], sum[3]), pack_bf16x2(sum[4], sum[5]), pack_bf16x2(sum[6], sum[7]));
      }
      *reinterpret_cast<uint4*>(Hs + row * 128 + ((ch ^ (row & 7)) << 4)) = h;
    }
  }
  fence_proxy_async();
  __syncthreads();
  mbar_wait(bars + 1, 0);
  float gd[32], fd[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) gd[i] = fd[i] = 0.0f;
  fence_acc(gd);
  fence_acc(fd);
  wgmma_fence();
  {
    const uint64_t dh = desc_of(Hs), dg = desc_of(Gs), df = desc_of(Fs);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) wgmma64(gd, dh + 2 * kk, dg + 2 * kk, kk != 0);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) wgmma64(fd, dh + 2 * kk, df + 2 * kk, kk != 0);
  }
  wgmma_commit();
  fence_acc(gd);
  fence_acc(fd);
  wgmma_wait<0>();
  fence_acc(gd);
  fence_acc(fd);
  float y[32], sq[2] = {0.0f, 0.0f};
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int e = 4 * j + 2 * i + r;
        const float keep = add_rn(1.0f, neg(tanhf(fd[e])));
        y[e] = add_rn(mul_rn(keep, dv[e]), mul_rn(tanhf(gd[e]), mv[e]));
        sq[i] = add_rn(sq[i], mul_rn(y[e], y[e]));
      }
  float* ss = p.ss + static_cast<int64_t>(m) * kRows * kTiles;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    float v = sq[i];
    v = add_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    v = add_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    if ((lane & 3) == 0 && row0 + 8 * i < p.T) ss[(row0 + 8 * i) * kTiles + c] = v;
  }
  __syncthreads();
  if (tid == 0) {
    release_count(counts + 1);
    spin_ge(counts + 1, kTiles);
  }
  __syncthreads();
  float rstd[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int row = row0 + 8 * i;
    float v = 0.0f;
    if (row < p.T) {
#pragma unroll
      for (int t = 0; t < kTiles / 4; ++t) v = add_rn(v, ss[row * kTiles + 4 * t + (lane & 3)]);
    }
    v = add_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    v = add_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    rstd[i] = rsqrt_approx(add_rn(mul_rn(v, 1.0f / kW), p.eps));
  }
  const uint16_t* weight = p.weight[m];
  uint16_t* out = p.out + static_cast<int64_t>(m) * p.T * kW;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int col = 64 * c + 8 * j + col0;
    uint32_t w = 0x3F803F80u;
    if (weight) w = *reinterpret_cast<const uint32_t*>(weight + col);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int row = row0 + 8 * i;
      float a = mul_rn(y[4 * j + 2 * i], rstd[i]), b = mul_rn(y[4 * j + 2 * i + 1], rstd[i]);
      a = mul_rn(a, from_bf16(w & 0xFFFFu));
      b = mul_rn(b, from_bf16(w >> 16));
      if (row < p.T) *reinterpret_cast<uint32_t*>(out + static_cast<int64_t>(row) * kW + col) = pack_bf16x2(a, b);
    }
  }
  __syncthreads();
  if (tid == 0) {
    int prior;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(prior) : "l"(counts + 2) : "memory");
    if (prior == kTiles - 1) {
      *const_cast<volatile int*>(counts) = 0;
      *const_cast<volatile int*>(counts + 1) = 0;
      *const_cast<volatile int*>(counts + 2) = 0;
    }
  }
}

static inline PFN_cuTensorMapEncodeTiled_v12000 encode_tiled() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = [] {
    void* ptr = nullptr;
    cudaDriverEntryPointQueryResult result;
    const auto err = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &result);
    if (err != cudaSuccess || result != cudaDriverEntryPointSuccess || ptr == nullptr) throw std::runtime_error("bv_cmn: cuTensorMapEncodeTiled entry point unavailable");
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
  }();
  return fn;
}

static inline CUtensorMap bf16_map(const void* ptr, uint64_t rows, uint64_t k, uint32_t box_chunks) {
  CUtensorMap map;
  const cuuint64_t dims[3] = {64, rows, k / 64};
  const cuuint64_t strides[2] = {k * 2, 128};
  const cuuint32_t box[3] = {64, kRows, box_chunks};
  const cuuint32_t elem[3] = {1, 1, 1};
  const CUresult r = encode_tiled()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(ptr), dims, strides, box, elem, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                    CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) throw std::runtime_error("bv_cmn: cuTensorMapEncodeTiled failed " + std::to_string(r));
  return map;
}

inline int64_t partials() { return 3ll * kGroups * kRows * kR; }
inline int64_t squares() { return 3ll * kRows * kTiles; }
inline int64_t counters() { return 3 * kCounts; }
inline int64_t fit() {
  int n = 0;
  if (cudaFuncSetAttribute(cmn_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem) != cudaSuccess) return -1;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, cmn_kernel, kThreads, kSmem) != cudaSuccess) return -1;
  return n;
}

inline void run(tvm::ffi::TensorView normed, int64_t down, int64_t gain, int64_t forget, int64_t dest, int64_t dest_stride, int64_t message, int64_t w0, int64_t w1, int64_t w2, int64_t out, int64_t partials_, int64_t ss,
                int64_t counts, double eps, int64_t sms, int64_t pdl) {
  const int64_t num = normed.shape()[0], T = normed.shape()[1];
  if (normed.ndim() != 3 || normed.shape()[2] != kK || num < 1 || num > 3 || T < 1 || T > kRows || num * kTiles > sms) throw std::runtime_error("bv_cmn: shape");
  if (!down || !gain || !forget || !dest || !message || !out || !partials_ || !ss || !counts || reinterpret_cast<uintptr_t>(normed.data_ptr()) % 16) throw std::runtime_error("bv_cmn: operands");
  auto ptr = [](int64_t a) { return reinterpret_cast<void*>(a); };
  Params p = {};
  p.dest = static_cast<const float*>(ptr(dest));
  p.message = static_cast<const float*>(ptr(message));
  p.weight[0] = static_cast<const uint16_t*>(ptr(w0));
  p.weight[1] = static_cast<const uint16_t*>(ptr(w1));
  p.weight[2] = static_cast<const uint16_t*>(ptr(w2));
  p.out = static_cast<uint16_t*>(ptr(out));
  p.partials = static_cast<float*>(ptr(partials_));
  p.ss = static_cast<float*>(ptr(ss));
  p.counts = static_cast<int*>(ptr(counts));
  p.dest_stride = dest_stride;
  p.eps = static_cast<float>(eps);
  p.T = static_cast<int>(T);
  p.num = static_cast<int>(num);
  const CUtensorMap x_map = bf16_map(normed.data_ptr(), static_cast<uint64_t>(num * T), kK, kChunks);
  const CUtensorMap w_map = bf16_map(ptr(down), static_cast<uint64_t>(num * kR), kK, kChunks);
  const CUtensorMap g_map = bf16_map(ptr(gain), static_cast<uint64_t>(num * kW), kR, 1);
  const CUtensorMap f_map = bf16_map(ptr(forget), static_cast<uint64_t>(num * kW), kR, 1);
  host::LaunchKernel(dim3(static_cast<uint32_t>(num * kTiles)), kThreads, normed.device(), kSmem).enable_pdl(pdl != 0)(cmn_kernel, x_map, w_map, g_map, f_map, p);
}
}
