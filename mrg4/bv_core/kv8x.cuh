#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>

#ifndef KV8X_BIAS
#define KV8X_BIAS 1
#endif
#ifndef KV8X_KBITS
#define KV8X_KBITS 4
#endif

namespace sglang::bv_kv8x {

// KV8X: the record's far-KV verify reader (kv8.cuh, 4-bit Hadamard shadow) with exact changes only:
// (1) KV8X_BIAS: the INT8 QK accumulators start at the bits of 1.5 * 2^23, so the s32 dot (|dot| < 2^22)
//     reads back as a float with one FADD (exactly float(dot)) instead of a quarter-rate I2F conversion;
// (2) CTAs a SM / ring stages / split table as build and launch parameters for the sweep.
// Same smem layout, same op order for every float result: bit-identical to kv8.cuh at the same split count.
// (3) KV8X_KBITS 8: the shadow keys are 8-bit (Hadamard-rotated as the record's, scale max-abs / 127, one byte a
//     dimension in natural order); the K tile is 128 keys x 128 bytes (16-byte chunks swizzled by row parity so the
//     two 16-byte reads of a key row by the 8 threads of a quarter-warp hit distinct banks); q is packed in natural
//     dimension order to match; the QK MMA is the same INT8 m16n8k32 with no nibble unpack and no 1/16 factor.
//     Values (4-bit, dim-major) and everything after the scores are unchanged.

constexpr int kD = 128;
constexpr int kPage = 128;
constexpr int kHeadsK = 4;
constexpr int kGroup = 3;
constexpr int kQlen = 8;
constexpr int kRows = kQlen * kGroup;
constexpr int kNT = kRows / 8;
constexpr int kExtent = 1024;
constexpr int kRowB = kD / 2;
constexpr int kTileBytes = kPage * kRowB;
constexpr float kInvSqrtD = 0.08838834764831845f;
constexpr int kScaleBytes = kPage * 4;
constexpr int kRowBK = KV8X_KBITS == 8 ? kD : kD / 2;
constexpr int kTileBytesK = kPage * kRowBK;
constexpr int kStageBytes = kTileBytesK + kTileBytes + 2 * kScaleBytes;
static_assert(KV8X_KBITS == 4 || KV8X_KBITS == 8, "4- or 8-bit shadow keys");
constexpr int kPtRow = kRows * 2;
constexpr int kPtBytes = kPage * kPtRow;
constexpr int kQfBytes = 3 * 32 * 8 * 4 + 128;
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kPMax = 8.f;
constexpr float kHead = 6.f;

struct Params {
  const __nv_bfloat16* q;
  long long sq0, sq1;
  const int8_t* k8;
  const int8_t* v8t;
  const float* ks;
  const float* vs;
  const long long* table;
  int cache;
  const int* spt;
  long long spt_stride;
  const int* prefix;
  const int* seqlens;
  const int* cov;
  float* o;
  float* m;
  float* l;
  int batch;
  int smax;
  int s8;
  int list_cap;
  float scale;
  unsigned kx;
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

__device__ __forceinline__ void lds128(uint32_t addr, uint32_t* r) {
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr)
               : "memory");
}

__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr)
               : "memory");
}

__device__ __forceinline__ void ldsm_x2_t(uint32_t addr, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r0), "=r"(r1)
               : "r"(addr)
               : "memory");
}

__device__ __forceinline__ void unpack_k(uint32_t w, uint32_t kx, uint32_t& lo, uint32_t& hi) {
  const uint32_t s = w ^ kx;
  lo = (s << 4) & 0xF0F0F0F0u;
  hi = s & 0xF0F0F0F0u;
}

__device__ __forceinline__ void cvt_v4(uint32_t w, uint32_t& x04, uint32_t& x15, uint32_t& x26, uint32_t& x37) {
  const uint32_t w8 = w >> 8;
  x04 = w & 0x000F000Fu;
  x15 = w & 0x00F000F0u;
  x26 = w8 & 0x000F000Fu;
  x37 = w8 & 0x00F000F0u;
  asm("fma.rn.f16x2 %0, %0, %4, %6;\n\tfma.rn.f16x2 %2, %2, %4, %6;\n\t"
      "fma.rn.f16x2 %1, %1, %5, %6;\n\tfma.rn.f16x2 %3, %3, %5, %6;\n"
      : "+r"(x04), "+r"(x15), "+r"(x26), "+r"(x37)
      : "r"(0x78007800u), "r"(0x68006800u), "r"(0xA400A400u));
}

__device__ __forceinline__ void fwht32(float* x) {
#pragma unroll
  for (int h = 1; h < 32; h <<= 1)
#pragma unroll
    for (int i = 0; i < 32; ++i)
      if ((i & h) == 0) {
        const float a = x[i], b = x[i + h];
        x[i] = a + b;
        x[i + h] = a - b;
      }
}

__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma16832(int* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_s8x4(int a, int b, int c, int d) {
  return (static_cast<uint32_t>(a) & 0xFFu) | ((static_cast<uint32_t>(b) & 0xFFu) << 8) |
         ((static_cast<uint32_t>(c) & 0xFFu) << 16) | (static_cast<uint32_t>(d) << 24);
}

__device__ __forceinline__ uint32_t pack_half2(float x, float y) {
  const __half2 h = __floats2half2_rn(x, y);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ float s2f(int x) {
#if KV8X_BIAS
  float y;
  asm("sub.rn.f32 %0, %1, 0f4B400000;" : "=f"(y) : "f"(__int_as_float(x)));
  return y;
#else
  return static_cast<float>(x);
#endif
}

__device__ __forceinline__ float ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}

template <int kW>
__device__ __forceinline__ int kappa_of(int rho) {
  static_assert(kW == 4, "the key placement is for 4 warps");
  const int w = rho >> 5, mt = (rho >> 4) & 1, h = (rho >> 3) & 1, g = rho & 7;
  return 32 * (g >> 1) + 8 * w + 4 * (g & 1) + 2 * mt + h;
}

__device__ __forceinline__ void empty_slots(const Params& p, int split, int ns, int tok0, int hk, int row) {
  if (split >= ns) return;
  for (int s = split + ns; s < p.smax; s += ns) {
    const long long stat = (static_cast<long long>(s) * p.batch * kQlen + tok0 + row / kGroup) * (kHeadsK * kGroup) + hk * kGroup + row % kGroup;
    p.m[stat] = -INFINITY;
    p.l[stat] = 0.f;
  }
}

// kEarly (r4kvp): the PDL wait sits below the prologue and the first pages' cp.async instead of first. Above it the
// kernel reads only data no kernel of this forward writes after the KV8 plan: the batch's lengths (forward metadata),
// the step's plan (SPT, prefix, coverage: the manager's plain launches, or its side stream joined before layer 5),
// the descriptor table and arena pages quantized at the end of earlier forwards; it writes only shared memory. q (the
// previous kernel's output) and o / m / l are touched only below the wait, and dependents are released after it.
template <int kW, int kMinCtas, int kStages, bool kWarpRing, bool kEarly = false>
__global__ void __launch_bounds__(32 * kW, kMinCtas) partials_kernel(const Params p) {
  constexpr int kT = 32 * kW, kKW = 128 / kW, kMT = 8 / kW, kCh = 512 / kT;
  if constexpr (!kEarly) {
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
  }
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* stages = smem;
  uint8_t* pt = smem + kStages * kStageBytes;
  float* red = reinterpret_cast<float*>(pt + 2 * kPtBytes);
  uint32_t* qsm = reinterpret_cast<uint32_t*>(red + kW * kRows);
  float* qsr = reinterpret_cast<float*>(qsm + 3 * 32 * 8);
  int* list = reinterpret_cast<int*>(reinterpret_cast<uint8_t*>(qsm) + kQfBytes);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
  const int hk = blockIdx.x % kHeadsK, cta = (blockIdx.x / kHeadsK) * p.s8 + blockIdx.y;
  int* const t8s = reinterpret_cast<int*>(pt);
  for (int i = tid; i < p.batch; i += kT)
    t8s[i] = min(min(max(p.seqlens[i] - kQlen - kExtent + 1, 0) / kPage, p.prefix[i] / kPage), p.cov[i]);
  __syncthreads();
  int total = 0;
  for (int i = 0; i < p.batch; ++i) total += t8s[i];
  const int spare = p.batch * (p.s8 - 1);
  int b = 0, cum = 0, start = 0, tiles = 0, blocks = 1;
  for (int i = 0; i < p.batch; ++i) {
    const int t = t8s[i];
    const int end = i + 1 + (total > 0 ? static_cast<int>(static_cast<int64_t>(cum + t) * spare / total) : (i + 1) * (p.s8 - 1));
    if (cta < end) {
      b = i, tiles = t, blocks = end - start;
      break;
    }
    start = end;
    cum += t;
  }
  __syncthreads();
  const int split = cta - start, ns = min(blocks, p.smax);
  const int per = (tiles + ns - 1) / ns;
  const int t_lo = split < ns ? split * per : tiles;
  const int t_hi = min(t_lo + per, tiles);
  const int8_t* k8 = p.k8;
  const int8_t* v8t = p.v8t;
  const float* ksp = p.ks;
  const float* vsp = p.vs;
  if (p.table != nullptr) {
    const long long* row = p.table + p.cache * 6;
    k8 = reinterpret_cast<const int8_t*>(row[2]);
    v8t = reinterpret_cast<const int8_t*>(row[3]);
    ksp = reinterpret_cast<const float*>(row[4]);
    vsp = reinterpret_cast<const float*>(row[5]);
  }
  const int* sptb = p.spt + b * p.spt_stride;
  const int n = max(t_hi - t_lo, 0);
  for (int i = tid; i < n; i += kT) {
    const int sp = __ldg(sptb + t_lo + i);
    if (sp < 0) __trap();
    list[i] = sp;
  }
  __syncthreads();
  const int tok0 = b * kQlen;
  auto no_pages = [&]() {
    if (tid < kRows) {
      const long long stat = (static_cast<long long>(split) * p.batch * kQlen + tok0 + tid / kGroup) *
                                 (kHeadsK * kGroup) + hk * kGroup + tid % kGroup;
      if (split < ns) {
        p.m[stat] = -INFINITY;
        p.l[stat] = 0.f;
      }
      empty_slots(p, split, ns, tok0, hk, tid);
    }
  };
  if (!kEarly && n == 0) {
    no_pages();
    return;
  }
  constexpr int kRowStep = kWarpRing ? 8 : 32, kKeyStep = kWarpRing ? 1 : 8;
  const int q0 = kWarpRing ? 4 * kKW * warp + lane : tid, r0c = q0 >> 2;
  const uint32_t soff0 = r0c * kRowB + ((q0 & 3) << 4);
  const int goffk0 = kappa_of<kW>(r0c) * (kHeadsK * kRowB) + (q0 & 3) * 16, goffv0 = q0 * 16;
  const uint32_t stage_u = smem_u32(stages);
  const int srow = kKW * warp + (lane & (kKW - 1));
  const int ktid = kappa_of<kW>(srow);
#if KV8X_KBITS == 8
  const int rq8 = lane >> 3, ch8 = lane & 7, rho8 = kKW * warp + rq8;
  const int goffk8 = kappa_of<kW>(rho8) * (kHeadsK * kD) + ch8 * 16;
  const uint32_t soffk8 = rho8 * kD + ((ch8 ^ (rq8 & 1)) << 4);
#endif
  auto issue = [&](int i) {
    const long long sp = list[i];
    const uint32_t sk = stage_u + (i % kStages) * kStageBytes, sv = sk + kTileBytesK, ss = sv + kTileBytes;
    const int8_t* gv = v8t + sp * (kHeadsK * kD * kRowB) + hk * (kD * kRowB) + goffv0;
#if KV8X_KBITS == 8
    const int8_t* gk = k8 + sp * (kPage * kHeadsK * kD) + hk * kD + goffk8;
#pragma unroll
    for (int j = 0; j < 8; ++j)
      cp_async16(sk + soffk8 + (4 * (j & 1) + 8 * (j >> 1)) * kD, gk + (64 * (j & 1) + (j >> 1)) * (kHeadsK * kD));
#pragma unroll
    for (int j = 0; j < kCh; ++j) cp_async16(sv + soff0 + j * kRowStep * kRowB, gv + j * kRowStep * 4 * 16);
#else
    const int8_t* gk = k8 + sp * (kPage * kHeadsK * kRowB) + hk * kRowB + goffk0;
#pragma unroll
    for (int j = 0; j < kCh; ++j) {
      cp_async16(sk + soff0 + j * kRowStep * kRowB, gk + j * kKeyStep * (kHeadsK * kRowB));
      cp_async16(sv + soff0 + j * kRowStep * kRowB, gv + j * kRowStep * 4 * 16);
    }
#endif
    if (lane < kKW) {
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(ss + srow * 4),
                   "l"(ksp + (sp * kHeadsK + hk) * kPage + ktid) : "memory");
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(ss + kScaleBytes + srow * 4),
                   "l"(vsp + (sp * kHeadsK + hk) * kPage + ktid) : "memory");
    }
  };
  const uint32_t loff0 = (kKW * warp + g) * kRowB + (c << 4), ptoff0 = (kKW * warp + g) * kPtRow + 4 * c;
  float nq[2 * kNT], l_part[2 * kNT], acc[kMT][kNT][4];
#pragma unroll
  for (int j = 0; j < 2 * kNT; ++j) {
    nq[j] = INFINITY;
    l_part[j] = 0.f;
  }
#pragma unroll
  for (int mt = 0; mt < kMT; ++mt)
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[mt][nt][e] = 0.f;
  const uint32_t pt_u = smem_u32(pt);
  const int lr = (lane & 7) + ((lane >> 3) & 1) * 8;
  const uint32_t ldm0 = lr * kPtRow + (lane >> 4) * 8 * 2, ldm1 = lr * kPtRow + 16 * 2;
#pragma unroll
  for (int j = 0; j < kStages - 1; ++j) {
    if (j < n) issue(j);
    cp_commit();
  }
  if constexpr (kEarly) {
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    if (n == 0) {
      no_pages();
      return;
    }
  }
  static_assert(kNT <= kW, "a warp an n8 tile");
  if (warp < kNT) {
    const int nt = warp, r = 8 * nt + g;
    const int token = b * kQlen + r / kGroup, qh = hk * kGroup + r % kGroup;
    const uint4* src = reinterpret_cast<const uint4*>(p.q + token * p.sq0 + qh * p.sq1 + 32 * c);
    float x[32];
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      const uint4 w = __ldg(src + v);
      const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const __nv_bfloat162 t = *reinterpret_cast<const __nv_bfloat162*>(&ww[e]);
        x[8 * v + 2 * e] = __low2float(t);
        x[8 * v + 2 * e + 1] = __high2float(t);
      }
    }
    fwht32(x);
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      float y = __shfl_xor_sync(0xffffffffu, x[i], 1);
      x[i] = (c & 1) ? y - x[i] : x[i] + y;
      y = __shfl_xor_sync(0xffffffffu, x[i], 2);
      x[i] = (c & 2) ? y - x[i] : x[i] + y;
    }
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(x[i]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const float inv127 = amax > 0.f ? 127.f / amax : 0.f;
    uint32_t wq[8];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      int v[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) v[e] = max(-127, min(127, __float2int_rn(x[8 * kk + e] * inv127)));
#if KV8X_KBITS == 8
      wq[2 * kk] = pack_s8x4(v[0], v[1], v[2], v[3]);
      wq[2 * kk + 1] = pack_s8x4(v[4], v[5], v[6], v[7]);
#else
      wq[2 * kk] = pack_s8x4(v[0], v[2], v[4], v[6]);
      wq[2 * kk + 1] = pack_s8x4(v[1], v[3], v[5], v[7]);
#endif
    }
    uint4* dq = reinterpret_cast<uint4*>(qsm + (nt * 32 + lane) * 8);
    dq[0] = make_uint4(wq[0], wq[1], wq[2], wq[3]);
    dq[1] = make_uint4(wq[4], wq[5], wq[6], wq[7]);
#if KV8X_KBITS == 8
    if (c == 0) qsr[r] = fmaxf(amax * kInvSqrtD * (1.f / 127.f) * p.scale * kLog2e, 1e-30f);
#else
    if (c == 0) qsr[r] = fmaxf(amax * kInvSqrtD * (1.f / 127.f) * p.scale * kLog2e * (1.f / 16.f), 1e-30f);
#endif
  }
  __syncthreads();
  uint32_t qb8[kNT][4][2];
  float qf2[2 * kNT];
#pragma unroll
  for (int nt = 0; nt < kNT; ++nt) {
    uint32_t wq[8];
    lds128(smem_u32(qsm + (nt * 32 + lane) * 8), wq);
    lds128(smem_u32(qsm + (nt * 32 + lane) * 8 + 4), wq + 4);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      qb8[nt][kk][0] = wq[2 * kk];
      qb8[nt][kk][1] = wq[2 * kk + 1];
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) qf2[2 * nt + e] = qsr[8 * nt + 2 * c + e];
  }
  for (int i = 0; i < n; ++i) {
    cp_wait<kStages - 2>();
    if (kWarpRing)
      __syncwarp();
    else
      __syncthreads();
    if (i + kStages - 1 < n) issue(i + kStages - 1);
    cp_commit();
    const int st = i % kStages;
    const uint32_t sk = stage_u + st * kStageBytes, sv = sk + kTileBytesK;
    const float* kscale = reinterpret_cast<const float*>(stages + st * kStageBytes + kTileBytesK + kTileBytes);
    const float* vscale = kscale + kPage;
    const uint32_t pti = pt_u + (i & 1) * kPtBytes;
    auto qk = [&](float (&t)[kMT][kNT][4]) {
      int si[kMT][kNT][4];
#pragma unroll
      for (int mt = 0; mt < kMT; ++mt)
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt)
#pragma unroll
          for (int e = 0; e < 4; ++e) si[mt][nt][e] = KV8X_BIAS ? 0x4B400000 : 0;
#if KV8X_KBITS == 8
      const uint32_t ka = sk + (kKW * warp + g) * kD + (((2 * c) ^ (g & 1)) << 4);
      const uint32_t kb = sk + (kKW * warp + g) * kD + (((2 * c + 1) ^ (g & 1)) << 4);
#pragma unroll
      for (int mt = 0; mt < kMT; ++mt) {
        uint32_t w0[8], w1[8];
        lds128(ka + mt * 16 * kD, w0);
        lds128(kb + mt * 16 * kD, w0 + 4);
        lds128(ka + mt * 16 * kD + 8 * kD, w1);
        lds128(kb + mt * 16 * kD + 8 * kD, w1 + 4);
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
#pragma unroll
          for (int nt = 0; nt < kNT; ++nt)
            mma16832(si[mt][nt], w0[2 * kk], w1[2 * kk], w0[2 * kk + 1], w1[2 * kk + 1], qb8[nt][kk][0], qb8[nt][kk][1]);
      }
#else
      uint32_t w[kMT][2][4];
#pragma unroll
      for (int mt = 0; mt < kMT; ++mt) {
        lds128(sk + loff0 + mt * 16 * kRowB, w[mt][0]);
        lds128(sk + loff0 + mt * 16 * kRowB + 8 * kRowB, w[mt][1]);
      }
#pragma unroll
      for (int kk = 0; kk < 4; ++kk)
#pragma unroll
        for (int mt = 0; mt < kMT; ++mt) {
          uint32_t l0, h0, l1, h1;
          unpack_k(w[mt][0][kk], p.kx, l0, h0);
          unpack_k(w[mt][1][kk], p.kx, l1, h1);
#pragma unroll
          for (int nt = 0; nt < kNT; ++nt) mma16832(si[mt][nt], l0, l1, h0, h1, qb8[nt][kk][0], qb8[nt][kk][1]);
        }
#endif
#pragma unroll
      for (int mt = 0; mt < kMT; ++mt) {
        const int r0 = kKW * warp + 16 * mt + g;
        const float k0 = kscale[r0], k1 = kscale[r0 + 8];
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
          t[mt][nt][0] = s2f(si[mt][nt][0]) * k0;
          t[mt][nt][1] = s2f(si[mt][nt][1]) * k0;
          t[mt][nt][2] = s2f(si[mt][nt][2]) * k1;
          t[mt][nt][3] = s2f(si[mt][nt][3]) * k1;
        }
      }
    };
    auto pstore = [&](int mt, const float (&t)[kNT][4], float (&lp)[2 * kNT]) {
      const int r0 = kKW * warp + 16 * mt + g;
      const float v0 = vscale[r0] * 512.f, v1 = vscale[r0 + 8] * 512.f;
#pragma unroll
      for (int nt = 0; nt < kNT; ++nt) {
        const float p0 = ex2(fmaf(t[nt][0], qf2[2 * nt], nq[2 * nt]));
        const float p1 = ex2(fmaf(t[nt][1], qf2[2 * nt + 1], nq[2 * nt + 1]));
        const float p2 = ex2(fmaf(t[nt][2], qf2[2 * nt], nq[2 * nt]));
        const float p3 = ex2(fmaf(t[nt][3], qf2[2 * nt + 1], nq[2 * nt + 1]));
        lp[2 * nt] = mt ? lp[2 * nt] + (p0 + p2) : p0 + p2;
        lp[2 * nt + 1] = mt ? lp[2 * nt + 1] + (p1 + p3) : p1 + p3;
        const uint32_t h0 = pack_half2(p0 * v0, p1 * v0), h1 = pack_half2(p2 * v1, p3 * v1);
        const uint32_t a0 = pti + ptoff0 + mt * 16 * kPtRow + 16 * nt;
        asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(a0), "r"(h0) : "memory");
        asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(a0 + 8 * kPtRow), "r"(h1) : "memory");
      }
    };
    float lp[2 * kNT];
    float t[kMT][kNT][4];
    qk(t);
    bool over = false;
    if (i > 0) {
#pragma unroll
      for (int mt = 0; mt < kMT; ++mt) pstore(mt, t[mt], lp);
#pragma unroll
      for (int j = 0; j < 2 * kNT; ++j) over |= !(lp[j] <= kPMax);
    }
    if (i == 0 || __syncthreads_or(over)) {
      float mx[2 * kNT];
#pragma unroll
      for (int j = 0; j < 2 * kNT; ++j) mx[j] = -INFINITY;
#pragma unroll
      for (int mt = 0; mt < kMT; ++mt)
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt)
#pragma unroll
          for (int e = 0; e < 2; ++e) mx[2 * nt + e] = fmaxf(mx[2 * nt + e], fmaxf(t[mt][nt][e], t[mt][nt][2 + e]));
#pragma unroll
      for (int sh = 4; sh < 32; sh <<= 1)
#pragma unroll
        for (int j = 0; j < 2 * kNT; ++j) mx[j] = fmaxf(mx[j], __shfl_xor_sync(0xffffffffu, mx[j], sh));
      if (g == 0) {
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
          red[warp * kRows + 8 * nt + 2 * c] = mx[2 * nt];
          red[warp * kRows + 8 * nt + 2 * c + 1] = mx[2 * nt + 1];
        }
      }
      __syncthreads();
      float alpha[2 * kNT];
#pragma unroll
      for (int nt = 0; nt < kNT; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int col = 8 * nt + 2 * c + e, j = 2 * nt + e;
          float mp = red[col];
#pragma unroll
          for (int w2 = 1; w2 < kW; ++w2) mp = fmaxf(mp, red[w2 * kRows + col]);
          const float m_new = fmaxf(-nq[j], qf2[j] * mp + kHead);
          alpha[j] = ex2(-nq[j] - m_new);
          nq[j] = -m_new;
        }
#pragma unroll
      for (int j = 0; j < 2 * kNT; ++j) l_part[j] *= alpha[j];
#pragma unroll
      for (int mt = 0; mt < kMT; ++mt)
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
          acc[mt][nt][0] *= alpha[2 * nt];
          acc[mt][nt][1] *= alpha[2 * nt + 1];
          acc[mt][nt][2] *= alpha[2 * nt];
          acc[mt][nt][3] *= alpha[2 * nt + 1];
        }
#pragma unroll
      for (int mt = 0; mt < kMT; ++mt) pstore(mt, t[mt], lp);
      __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 2 * kNT; ++j) l_part[j] += lp[j];
    {
      uint32_t w[kMT][2][4];
#pragma unroll
      for (int mt = 0; mt < kMT; ++mt) {
        lds128(sv + loff0 + mt * 16 * kRowB, w[mt][0]);
        lds128(sv + loff0 + mt * 16 * kRowB + 8 * kRowB, w[mt][1]);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t x[kMT][2][4];
#pragma unroll
        for (int mt = 0; mt < kMT; ++mt)
#pragma unroll
          for (int h = 0; h < 2; ++h) cvt_v4(w[mt][h][j], x[mt][h][0], x[mt][h][1], x[mt][h][2], x[mt][h][3]);
#pragma unroll
        for (int tt = 0; tt < 2; ++tt) {
          const int ks = 2 * j + tt;
          uint32_t b00, b01, b10, b11, b20, b21;
          ldsm_x4_t(pti + ldm0 + 16 * ks * kPtRow, b00, b01, b10, b11);
          ldsm_x2_t(pti + ldm1 + 16 * ks * kPtRow, b20, b21);
#pragma unroll
          for (int mt = 0; mt < kMT; ++mt) {
            const uint32_t x0 = x[mt][0][2 * tt], x1 = x[mt][1][2 * tt], x2 = x[mt][0][2 * tt + 1], x3 = x[mt][1][2 * tt + 1];
            mma16816(acc[mt][0], x0, x1, x2, x3, b00, b01);
            mma16816(acc[mt][1], x0, x1, x2, x3, b10, b11);
            mma16816(acc[mt][2], x0, x1, x2, x3, b20, b21);
          }
        }
      }
    }
  }
#pragma unroll
  for (int sh = 4; sh < 32; sh <<= 1)
#pragma unroll
    for (int j = 0; j < 2 * kNT; ++j) l_part[j] += __shfl_xor_sync(0xffffffffu, l_part[j], sh);
  if (g == 0) {
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
      red[warp * kRows + 8 * nt + 2 * c] = l_part[2 * nt];
      red[warp * kRows + 8 * nt + 2 * c + 1] = l_part[2 * nt + 1];
    }
  }
  __syncthreads();
  const long long stat_base = static_cast<long long>(split) * p.batch * kQlen + tok0;
  if (tid < kRows) empty_slots(p, split, ns, tok0, hk, tid);
  if (warp == 0 && g == 0) {
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int col = 8 * nt + 2 * c + e;
        const long long stat = (stat_base + col / kGroup) * (kHeadsK * kGroup) + hk * kGroup + col % kGroup;
        p.m[stat] = -nq[2 * nt + e] * (1.f / kLog2e);
        float lsum = 0.f;
#pragma unroll
        for (int w2 = 0; w2 < kW; w2 += 2) lsum += red[w2 * kRows + col] + red[(w2 + 1) * kRows + col];
        p.l[stat] = lsum;
      }
  }
#pragma unroll
  for (int mt = 0; mt < kMT; ++mt)
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const float a = acc[mt][nt][e], bb = acc[mt][nt][2 + e];
        acc[mt][nt][e] = a + bb;
        acc[mt][nt][2 + e] = a - bb;
      }
#pragma unroll
  for (int nt = 0; nt < kNT; ++nt)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float a = acc[0][nt][e], bb = acc[1][nt][e];
      acc[0][nt][e] = a + bb;
      acc[1][nt][e] = a - bb;
    }
#pragma unroll
  for (int sh = 4; sh < 32; sh <<= 1) {
    const float sgn = (lane & sh) ? -1.f : 1.f;
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt)
#pragma unroll
      for (int nt = 0; nt < kNT; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float y = __shfl_xor_sync(0xffffffffu, acc[mt][nt][e], sh);
          acc[mt][nt][e] = fmaf(acc[mt][nt][e], sgn, y);
        }
  }
  constexpr int kObRow = kD + 4;
  float* ob = reinterpret_cast<float*>(stages);
#pragma unroll
  for (int mt = 0; mt < kMT; ++mt)
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int col = 8 * nt + 2 * c + (e & 1), d = kKW * warp + 16 * mt + 8 * (e >> 1) + g;
        ob[col * kObRow + d] = acc[mt][nt][e];
      }
  __syncthreads();
  for (int it = tid; it < kRows * 8; it += kT) {
    const int col = it >> 3, dq = it & 7;
    const float4* srcv = reinterpret_cast<const float4*>(ob + col * kObRow) + dq;
    const float4 x0 = srcv[0], x1 = srcv[8], x2 = srcv[16], x3 = srcv[24];
    float4 y[4];
#define BV_H4(f)                                                                    \
  {                                                                                  \
    const float a01 = x0.f + x1.f, s01 = x0.f - x1.f, a23 = x2.f + x3.f, s23 = x2.f - x3.f; \
    y[0].f = (a01 + a23) * kInvSqrtD;                                                \
    y[1].f = (s01 + s23) * kInvSqrtD;                                                \
    y[2].f = (a01 - a23) * kInvSqrtD;                                                \
    y[3].f = (s01 - s23) * kInvSqrtD;                                                \
  }
    BV_H4(x) BV_H4(y) BV_H4(z) BV_H4(w)
#undef BV_H4
    const long long stat = (stat_base + col / kGroup) * (kHeadsK * kGroup) + hk * kGroup + col % kGroup;
    float4* dst = reinterpret_cast<float4*>(p.o + stat * kD) + dq;
#pragma unroll
    for (int k = 0; k < 4; ++k) dst[8 * k] = y[k];
  }
}

#ifndef KV4_CTAS
#define KV4_CTAS 3
#endif
#ifndef KV4_STAGES
#define KV4_STAGES 2
#endif

constexpr int kInstWarps = 4, kInstCtas = KV4_CTAS, kInstStages = KV4_STAGES;

inline size_t smem_total(int64_t list_cap) {
  return static_cast<size_t>(kInstStages) * kStageBytes + 2 * kPtBytes + kInstWarps * kRows * 4 + kQfBytes + ((static_cast<size_t>(list_cap) * 4 + 15) / 16) * 16;
}

template <bool kWarpRing, bool kEarly>
void prime_one(int64_t list_cap) {
  const cudaError_t err = cudaFuncSetAttribute(partials_kernel<kInstWarps, kInstCtas, kInstStages, kWarpRing, kEarly>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_total(list_cap)));
  if (err != cudaSuccess) throw std::runtime_error(std::string("bv_kv8x prime: ") + cudaGetErrorString(err));
}

void prime(int64_t list_cap) {
  prime_one<false, false>(list_cap);
  prime_one<true, false>(list_cap);
  prime_one<false, true>(list_cap);
  prime_one<true, true>(list_cap);
}

int64_t smem_bytes(int64_t list_cap) { return static_cast<int64_t>(smem_total(list_cap)); }
void run(tvm::ffi::TensorView seqlens, int64_t q, int64_t sq0, int64_t sq1, int64_t k8, int64_t v8t, int64_t ks, int64_t vs, int64_t table, int64_t cache, int64_t spt, int64_t spt_stride, int64_t prefix, int64_t cov, int64_t o, int64_t m, int64_t l, int64_t batch, int64_t s8, int64_t list_cap, double scale, int64_t pdl, int64_t warp_ring, int64_t smax) {
  if (batch > kPtBytes / 4 || smax < 1 || smax < s8 - 1) throw std::invalid_argument("bv_kv8 run: slots");
  if (batch <= 0 || s8 <= 0 || list_cap <= 0) throw std::invalid_argument("bv_kv8 run: batch / s8 / list_cap");
  if ((q & 15) || (sq0 % 8) || (sq1 % 8)) throw std::invalid_argument("bv_kv8 run: q rows must be 16-byte aligned");
  if (table == 0 && ((k8 | v8t | ks | vs) & 15)) throw std::invalid_argument("bv_kv8 run: arena not 16-byte aligned");
  Params p;
  p.q = reinterpret_cast<const __nv_bfloat16*>(q);
  p.sq0 = sq0;
  p.sq1 = sq1;
  p.k8 = reinterpret_cast<const int8_t*>(k8);
  p.v8t = reinterpret_cast<const int8_t*>(v8t);
  p.ks = reinterpret_cast<const float*>(ks);
  p.vs = reinterpret_cast<const float*>(vs);
  p.table = reinterpret_cast<const long long*>(table);
  p.cache = static_cast<int>(cache);
  p.spt = reinterpret_cast<const int*>(spt);
  p.spt_stride = spt_stride;
  p.prefix = reinterpret_cast<const int*>(prefix);
  p.seqlens = static_cast<const int*>(seqlens.data_ptr());
  p.cov = reinterpret_cast<const int*>(cov);
  p.o = reinterpret_cast<float*>(o);
  p.m = reinterpret_cast<float*>(m);
  p.l = reinterpret_cast<float*>(l);
  p.batch = static_cast<int>(batch);
  p.s8 = static_cast<int>(s8);
  p.smax = static_cast<int>(smax);
  p.list_cap = static_cast<int>(list_cap);
  p.scale = static_cast<float>(scale);
  p.kx = 0x88888888u;
  host::LaunchKernel launch(dim3(static_cast<uint32_t>(batch * kHeadsK), static_cast<uint32_t>(s8)), dim3(32 * kInstWarps), seqlens.device(), smem_total(list_cap));
  launch.enable_pdl(pdl != 0);
  // pdl 2 (r4kvp): the kEarly instance, its PDL wait below the prologue
  if (warp_ring && pdl == 2)
    launch(partials_kernel<kInstWarps, kInstCtas, kInstStages, true, true>, p);
  else if (warp_ring)
    launch(partials_kernel<kInstWarps, kInstCtas, kInstStages, true>, p);
  else if (pdl == 2)
    launch(partials_kernel<kInstWarps, kInstCtas, kInstStages, false, true>, p);
  else
    launch(partials_kernel<kInstWarps, kInstCtas, kInstStages, false>, p);
}
}
