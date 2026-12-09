#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>

namespace sglang::bv_mp1 {

constexpr int N = 2304, NV = N / 8, TOPK = 8, THREADS = NV;
constexpr int TB = 8;
constexpr int TILE_WORDS = TB * N / 2;
constexpr int SLOT_WORDS = TILE_WORDS + 32;
constexpr int KT = THREADS - 1;
constexpr uint32_t EMPTY = 0xFFFFFFFFu;

template <int LAG> struct Slots { static constexpr int value = 2 * LAG + 2; };
struct Params {
  const uint16_t* res;
  const int* src2dst;
  const int* offsets;
  const int* ids;
  const float* x_amax;
  const float* w_amax;
  const float* w_den;
  uint16_t* out;
  uint32_t* recv;
  uint32_t* peer;
  int* seq;
  unsigned long long timeout_ns;
  int tokens, start, num, rank, site;
};

#define DEV __device__ __forceinline__

DEV float mul_rn(float a, float b) { float r; asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
DEV float add_rn(float a, float b) { float r; asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
DEV float rcp_rn(float a) { float r; asm("rcp.rn.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
DEV float bf16_round(float x) {
  uint16_t h; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x)); return __uint_as_float(static_cast<uint32_t>(h) << 16);
}

DEV uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}

DEV uint32_t sum2(uint32_t a, uint32_t b) {
  return pack_bf16x2(add_rn(__uint_as_float(a << 16), __uint_as_float(b << 16)),
                     add_rn(__uint_as_float(a & 0xFFFF0000u), __uint_as_float(b & 0xFFFF0000u)));
}

DEV uint4 ld_v4(const void* p) {
  uint4 v;
  asm volatile("ld.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)
               : "memory");
  return v;
}

DEV uint4 ld_nc_v4(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}

DEV void st_v4(void* p, uint4 v) {
  asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

DEV uint4 ld_sys_v4(const void* p) {
  uint4 v;
  asm volatile("ld.relaxed.sys.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p) : "memory");
  return v;
}

DEV uint4 ld_acquire_v4(const void* p) {
  uint4 v;
  asm volatile("ld.acquire.sys.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p) : "memory");
  return v;
}

DEV void st_sys_v4(void* p, uint4 v) {
  asm volatile("st.relaxed.sys.global.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

DEV void fence_acq_rel_sys() { asm volatile("fence.acq_rel.sys;" ::: "memory"); }
DEV uint64_t now_ns() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEV void bound(uint64_t t0, unsigned long long timeout_ns) {
  if (now_ns() - t0 > timeout_ns) asm volatile("trap;");
}

DEV uint32_t sendable(uint32_t w) { return w == EMPTY ? 0x7FFF7FFFu : w; }
DEV bool same(uint4 a, uint4 b) { return (a.x == b.x) & (a.y == b.y) & (a.z == b.z) & (a.w == b.w); }
DEV bool unarrived(uint4 v) { return (v.x == EMPTY) | (v.y == EMPTY) | (v.z == EMPTY) | (v.w == EMPTY); }
template <bool SCALED>
DEV void combine_push(const Params& p, int tile, uint32_t* slot, uint4 key, const int* pos, const float* scale) {
  const int t = threadIdx.x;
  for (int j = 0; j < TB; ++j) {
    const int token = tile * TB + j;
    if (token >= p.tokens) break;
    uint4 v[TOPK];
#pragma unroll
    for (int k = 0; k < TOPK; ++k)
      if (pos[j * TOPK + k] >= 0) v[k] = ld_nc_v4(p.res + static_cast<int64_t>(pos[j * TOPK + k]) * N + 8 * t);
    float acc[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[e] = 0.0f;
#pragma unroll
    for (int k = 0; k < TOPK; ++k) {
      if (pos[j * TOPK + k] < 0) continue;
      const uint32_t w[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
      const float sc = scale[j * TOPK + k];
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        float x = __uint_as_float(e & 1 ? w[e / 2] & 0xFFFF0000u : w[e / 2] << 16);
        if (SCALED) x = bf16_round(mul_rn(x, sc));
        acc[e] = add_rn(acc[e], x);
      }
    }
    const uint4 mine = make_uint4(pack_bf16x2(acc[0], acc[1]), pack_bf16x2(acc[2], acc[3]),
                                  pack_bf16x2(acc[4], acc[5]), pack_bf16x2(acc[6], acc[7]));
    st_v4(p.out + static_cast<int64_t>(token) * N + 8 * t, mine);
    st_sys_v4(slot + (j * NV + t) * 4, make_uint4(sendable(mine.x), sendable(mine.y), sendable(mine.z), sendable(mine.w)));
  }
  if (t == KT) st_sys_v4(slot + TILE_WORDS, key);
}

DEV void consume(const Params& p, int tile, uint32_t* slot, uint4 key) {
  constexpr int HB = TB / 2;
  const int t = threadIdx.x;
  uint4 seen = ld_acquire_v4(slot + TILE_WORDS);
  if (!same(seen, key)) {
    const uint64_t t0 = now_ns();
    do {
      bound(t0, p.timeout_ns);
      seen = ld_acquire_v4(slot + TILE_WORDS);
    } while (!same(seen, key));
  }
#pragma unroll
  for (int h = 0; h < TB; h += HB) {
    uint4 peer[HB], own[HB];
    bool missing = false;
#pragma unroll
    for (int j = 0; j < HB; ++j) {
      const int token = tile * TB + h + j;
      if (token < p.tokens) {
        peer[j] = ld_sys_v4(slot + ((h + j) * NV + t) * 4);
        own[j] = ld_v4(p.out + static_cast<int64_t>(token) * N + 8 * t);
        missing |= unarrived(peer[j]);
      }
    }
    if (missing) {
      const uint64_t t0 = now_ns();
      do {
        bound(t0, p.timeout_ns);
        missing = false;
#pragma unroll
        for (int j = 0; j < HB; ++j) {
          const int token = tile * TB + h + j;
          if (token < p.tokens && unarrived(peer[j])) {
            peer[j] = ld_sys_v4(slot + ((h + j) * NV + t) * 4);
            missing |= unarrived(peer[j]);
          }
        }
      } while (missing);
    }
#pragma unroll
    for (int j = 0; j < HB; ++j) {
      const int token = tile * TB + h + j;
      if (token < p.tokens) {
        const uint4 a = p.rank == 0 ? own[j] : peer[j], b = p.rank == 0 ? peer[j] : own[j];
        st_v4(p.out + static_cast<int64_t>(token) * N + 8 * t,
              make_uint4(sum2(a.x, b.x), sum2(a.y, b.y), sum2(a.z, b.z), sum2(a.w, b.w)));
        st_v4(slot + ((h + j) * NV + t) * 4, make_uint4(EMPTY, EMPTY, EMPTY, EMPTY));
      }
    }
  }
}

template <bool SCALED, int LAG>
__global__ void __launch_bounds__(THREADS, 2) kernel(const Params p) {
  constexpr int S = Slots<LAG>::value;
  __shared__ int pos[TB * TOPK];
  __shared__ float scale[TB * TOPK];
  const int t = threadIdx.x;
  const int tiles = (p.tokens + TB - 1) / TB;
  const uint32_t u0 = static_cast<uint32_t>(p.seq[blockIdx.x]);
  uint32_t* own = p.recv + static_cast<int64_t>(blockIdx.x) * S * SLOT_WORDS;
  uint32_t* peer = p.peer + static_cast<int64_t>(blockIdx.x) * S * SLOT_WORDS;
  const int n = static_cast<int>(blockIdx.x) < tiles ? (tiles - static_cast<int>(blockIdx.x) + gridDim.x - 1) / gridDim.x : 0;
  const uint32_t k1 = static_cast<uint32_t>(p.tokens);
  const uint32_t k2 = static_cast<uint32_t>(N) | static_cast<uint32_t>(LAG) << 16 | static_cast<uint32_t>(SCALED) << 20;
  for (int i = 0; i < n + LAG; ++i) {
    if (i < n) {
      const int tile = blockIdx.x + i * gridDim.x;
      __syncthreads();
      if (t == KT && (i == 0 || i > LAG)) fence_acq_rel_sys();
      if (t < TB * TOPK) {
        const int token = tile * TB + t / TOPK, row = token * TOPK + t % TOPK;
        int ps = -1;
        float sc = 0.0f;
        if (token < p.tokens) {
          const int q = __ldg(p.src2dst + row), first = __ldg(p.offsets);
          if (q >= first && q < __ldg(p.offsets + p.num)) {
            ps = q - first;
            const float rcp = SCALED ? rcp_rn(mul_rn(1536.0f, __ldg(p.w_den))) : 0.0f;
            if (SCALED) sc = mul_rn(mul_rn(__ldg(p.x_amax + row), __ldg(p.w_amax + min(max(__ldg(p.ids + row) - p.start, 0), p.num - 1))), rcp);
          }
        }
        pos[t] = ps;
        scale[t] = sc;
      }
      __syncthreads();
      const uint32_t u = u0 + static_cast<uint32_t>(i);
      combine_push<SCALED>(p, tile, peer + (u % S) * SLOT_WORDS, make_uint4(u << 8 | p.site, k1, k2, gridDim.x), pos,
                           scale);
    }
    const int c = i - LAG;
    if (c >= 0) {
      const uint32_t uc = u0 + static_cast<uint32_t>(c);
      uint32_t* slot = own + (uc % S) * SLOT_WORDS;
      consume(p, blockIdx.x + c * gridDim.x, slot, make_uint4(uc << 8 | p.site, k1, k2, gridDim.x));
      __syncthreads();
      if (t == KT) st_v4(slot + TILE_WORDS, make_uint4(EMPTY, EMPTY, EMPTY, EMPTY));
    }
  }
  if (t == 0) p.seq[blockIdx.x] = static_cast<int>(u0 + static_cast<uint32_t>(n));
}

#undef DEV

template <int LAG>
int64_t grid() {
  int device = 0, sms = 0, a = 0, b = 0;
  if (cudaGetDevice(&device) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) return -1;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&a, kernel<true, LAG>, THREADS, 0) != cudaSuccess || cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, kernel<false, LAG>, THREADS, 0) != cudaSuccess) return -2;
  const int m = a < b ? a : b;
  return m < 1 ? -3 : static_cast<int64_t>(m < 2 ? m : 2) * sms;
}

template <int LAG>
int64_t words() { return static_cast<int64_t>(Slots<LAG>::value) * SLOT_WORDS; }
template <int LAG>
void run(tvm::ffi::TensorView res, tvm::ffi::TensorView ids, int64_t src2dst, int64_t offsets, int64_t x_amax, int64_t w_amax, int64_t w_den, int64_t out, int64_t start, int64_t num, int64_t recv, int64_t peer, int64_t seq, int64_t rank, int64_t site, int64_t ctas, int64_t timeout_ms) {
  const int64_t rows = ids.shape()[0], tokens = rows / TOPK;
  auto at = [](const void* p) { return reinterpret_cast<uintptr_t>(p); };
  if (tokens < 1 || rows % TOPK || tokens > 32768 || res.shape()[1] != N || at(res.data_ptr()) % 16 || !src2dst || !offsets || !out || out % 16 || num < 1 || (x_amax != 0) != (w_amax != 0) || (x_amax != 0) != (w_den != 0)) throw std::runtime_error("bv_mp1: operands");
  if (!recv || recv % 128 || !peer || peer % 128 || !seq || (rank != 0 && rank != 1) || site < 0 || site >= 255 || ctas < 1 || timeout_ms < 1 || timeout_ms > 3600000) throw std::runtime_error("bv_mp1: receive memory");
  auto ptr = [](int64_t p) { return reinterpret_cast<void*>(p); };
  Params p = {};
  p.res = static_cast<const uint16_t*>(res.data_ptr());
  p.src2dst = static_cast<const int*>(ptr(src2dst));
  p.offsets = static_cast<const int*>(ptr(offsets));
  p.ids = static_cast<const int*>(ids.data_ptr());
  p.x_amax = static_cast<const float*>(ptr(x_amax));
  p.w_amax = static_cast<const float*>(ptr(w_amax));
  p.w_den = static_cast<const float*>(ptr(w_den));
  p.out = static_cast<uint16_t*>(ptr(out));
  p.recv = static_cast<uint32_t*>(ptr(recv));
  p.peer = static_cast<uint32_t*>(ptr(peer));
  p.seq = static_cast<int*>(ptr(seq));
  p.timeout_ns = static_cast<unsigned long long>(timeout_ms) * 1000000ull;
  p.tokens = static_cast<int>(tokens);
  p.start = static_cast<int>(start);
  p.num = static_cast<int>(num);
  p.rank = static_cast<int>(rank);
  p.site = static_cast<int>(site);
  host::LaunchKernel launch(dim3(static_cast<uint32_t>(ctas)), THREADS, res.device());
  if (x_amax != 0) launch(kernel<true, LAG>, p); else launch(kernel<false, LAG>, p);
}
}
