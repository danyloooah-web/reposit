#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>

namespace sglang::bv_spx {

constexpr int kHidden = 2304, kTopK = 8, kThreads = 128, kCols = 4;
constexpr int kChunks = (kHidden + kThreads * kCols - 1) / (kThreads * kCols);
constexpr int kMaxTokens = 128;
constexpr long long kRegion = 1ll * kMaxTokens * kChunks * kThreads * 4;

struct Params {
  const uint16_t* x;
  const int32_t* ids;
  const float* x_amax;
  const float* w_amax;
  const float* w_den;
  uint32_t* recv;
  uint32_t* peer;
  int32_t* seq;
  uint16_t* out;
  int start, num_local, site;
  unsigned long long timeout_ns;
};

#define DEV __device__ __forceinline__

DEV float bf16_f32(uint32_t h) { return __uint_as_float(h << 16); }
DEV uint32_t f32_bf16(float x) { uint16_t r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x)); return r; }
DEV float mul_rn(float a, float b) { float r; asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
DEV float add_rn(float a, float b) { float r; asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
DEV float rcp_rn_ftz(float a) { float r; asm("rcp.rn.ftz.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
DEV unsigned long long now_ns() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEV void st_sys_v4(uint32_t* p, uint4 v) {
  asm volatile("st.relaxed.sys.global.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

DEV uint4 ld_sys_v4(const uint32_t* p) {
  uint4 v;
  asm volatile("ld.relaxed.sys.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  return v;
}

DEV uint32_t sendable(uint32_t w) { return w == 0u ? 0x00008000u : w; }
DEV uint32_t sum2(uint32_t a, uint32_t b) { return f32_bf16(add_rn(bf16_f32(a & 0xFFFFu), bf16_f32(b & 0xFFFFu))) | f32_bf16(add_rn(bf16_f32(a >> 16), bf16_f32(b >> 16))) << 16; }
template <bool kScale>
__global__ void __launch_bounds__(kThreads) exchange_kernel(const __grid_constant__ Params p) {
  const int tile = blockIdx.x, token = tile / kChunks;
  const int c0 = (tile % kChunks) * kThreads * kCols + threadIdx.x * kCols;
  const bool cols = c0 < kHidden;
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;");
  const uint32_t use = static_cast<uint32_t>(p.seq[tile]) + 1u, key = use << 8 | static_cast<uint32_t>(p.site);
  if (cols) {
    const float rcp = kScale ? rcp_rn_ftz(mul_rn(1536.0f, *p.w_den)) : 0.0f;
    bool local[kTopK];
    float scale[kTopK];
    uint2 raw[kTopK];
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
      const int row = token * kTopK + k, e = p.ids[row] - p.start;
      local[k] = e >= 0 && e < p.num_local;
      scale[k] = kScale ? mul_rn(mul_rn(p.x_amax[row], p.w_amax[local[k] ? e : 0]), rcp) : 0.0f;
      raw[k] = local[k] ? *reinterpret_cast<const uint2*>(p.x + static_cast<int64_t>(row) * kHidden + c0) : make_uint2(0u, 0u);
    }
    float total[kCols] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < kTopK; ++k)
#pragma unroll
      for (int j = 0; j < kCols; ++j) {
        float v = bf16_f32(((j < 2 ? raw[k].x : raw[k].y) >> (16 * (j & 1))) & 0xFFFFu);
        if (kScale) v = bf16_f32(f32_bf16(mul_rn(v, scale[k])));
        if (local[k]) total[j] = add_rn(total[j], v);
      }
    const uint32_t mine[2] = {sendable(f32_bf16(total[0]) | f32_bf16(total[1]) << 16), sendable(f32_bf16(total[2]) | f32_bf16(total[3]) << 16)};
    const long long at = (use & 1u) * kRegion + (1ll * tile * kThreads + threadIdx.x) * 4;
    st_sys_v4(p.peer + at, make_uint4(mine[0], mine[1], key, key));
    uint4 v;
    const unsigned long long t0 = now_ns();
    for (;;) {
      v = ld_sys_v4(p.recv + at);
      if (v.x != 0u && v.y != 0u && v.z == key && v.w == key) break;
      if (now_ns() - t0 > p.timeout_ns) asm volatile("trap;");
    }
    *reinterpret_cast<uint4*>(p.recv + at) = make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint2*>(p.out + static_cast<int64_t>(token) * kHidden + c0) = make_uint2(sum2(mine[0], v.x), sum2(mine[1], v.y));
  }
  __syncthreads();
  if (threadIdx.x == 0) p.seq[tile] = static_cast<int32_t>(use);
}

int64_t resident(int64_t device) {
  int fit[2] = {0, 0}, sms = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&fit[0], exchange_kernel<false>, kThreads, 0) != cudaSuccess ||
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&fit[1], exchange_kernel<true>, kThreads, 0) != cudaSuccess ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, static_cast<int>(device)) != cudaSuccess)
    throw std::runtime_error("bv_spx: occupancy");
  return static_cast<int64_t>(fit[0] < fit[1] ? fit[0] : fit[1]) * sms - kMaxTokens * kChunks;
}

void run(tvm::ffi::TensorView x, int64_t ids, int64_t x_amax, int64_t w_amax, int64_t w_den, int64_t recv, int64_t peer, int64_t seq, int64_t out,
         int64_t region, int64_t start, int64_t num_local, int64_t site, int64_t timeout_ms, int64_t scale, int64_t pdl) {
  const int64_t tokens = x.shape()[0] / kTopK;
  if (x.shape()[1] != kHidden || x.shape()[0] % kTopK || tokens < 1 || tokens > kMaxTokens || region != kRegion || !ids || !recv || !peer || !seq || !out ||
      (scale && (!x_amax || !w_amax || !w_den)) || num_local < 1 || site < 0 || site > 255 || timeout_ms <= 0)
    throw std::runtime_error("bv_spx: exchange");
  Params p = {};
  p.x = static_cast<const uint16_t*>(x.data_ptr()); p.ids = reinterpret_cast<const int32_t*>(ids);
  p.x_amax = reinterpret_cast<const float*>(x_amax); p.w_amax = reinterpret_cast<const float*>(w_amax); p.w_den = reinterpret_cast<const float*>(w_den);
  p.recv = reinterpret_cast<uint32_t*>(recv); p.peer = reinterpret_cast<uint32_t*>(peer); p.seq = reinterpret_cast<int32_t*>(seq); p.out = reinterpret_cast<uint16_t*>(out);
  p.start = int(start); p.num_local = int(num_local); p.site = int(site); p.timeout_ns = static_cast<unsigned long long>(timeout_ms) * 1000000ull;
  const dim3 grid(static_cast<uint32_t>(tokens * kChunks));
  if (scale)
    host::LaunchKernel(grid, kThreads, x.device()).enable_pdl(pdl != 0)(exchange_kernel<true>, p);
  else
    host::LaunchKernel(grid, kThreads, x.device()).enable_pdl(pdl != 0)(exchange_kernel<false>, p);
}
}
