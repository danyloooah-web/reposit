#pragma once
// r4dm_g13.cuh (r4dm, own work on the public record 4bc1c136): the record's decode w13 GEMV (bv_moe/mdg2x.cuh, VCUT's
// two-array form) copied verbatim - same fragments, same mma.sync chain, same warp split and partial sums, so the
// same bits - plus two L2 "riders" that only issue cp.async.bulk.prefetch.L2 (a hint: no result depends on it):
//   R1 (after the CTA's own work): the head cells of the w2 GEMV's warp slices over this CTA's columns. The w2 call
//      of the same visit has the same routing, ROWS and N, so its CTA i covers the same (block, tile) columns as this
//      CTA i; its warp v takes cells [v * cells / W2, (v + 1) * cells / W2) of each XB2-block pass. The rider fetches
//      the first frac64 / 64 of every such slice (words 512 B + scales 64 * sbytes B a cell) into L2 while the slower
//      CTAs of this launch, the SwiGLU launch and the two launch handoffs leave HBM idle.
//   R0 (before griddepcontrol.wait, routing-independent): rows kb = 0, mod, 2 mod, ... of this rank's core experts
//      (always served by this rank whatever VCUT's boundary) of this w13 array, by the first ctas CTAs (the ones the
//      router launch leaves room for), while the router (FRC) still runs and HBM is idle.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cstdint>
#include <cuda_bf16.h>
#include <type_traits>

namespace sglang::bv_r4dm {
struct Params {
  const uint32_t* x;
  const uint32_t* weight;
  const uint8_t* scales;
  const uint32_t* weight2;
  const uint8_t* scales2;
  int n0;
  const uint16_t* global_scale;
  uint16_t* out;
  const int32_t* sorted_ids;
  const int32_t* expert_ids;
  const int32_t* num_padded;
  int rows;
  int top_shift;
  uint32_t k16;
  int pdl;
  // R0: pre-wait rows of the own w13 array
  const uint8_t* r0_words;
  const uint8_t* r0_scales;
  int r0_e0, r0_e1, r0_mod, r0_ctas, r0_last;
  // R1: post-work heads of the w2 GEMV's warp slices
  const uint8_t* r1_w0;
  const uint8_t* r1_s0;
  const uint8_t* r1_w1;
  const uint8_t* r1_s1;
  int r1_n0, r1_kkb, r1_sbytes, r1_w, r1_xb, r1_frac64, r1_last;
};

__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                    uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t bf16x2_mul(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

__device__ __forceinline__ uint32_t bf16x2_mul_h0(uint32_t a, uint32_t s) {
  uint32_t r;
  asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {l, l}; mul.rn.bf16x2 %0, %1, t; }"
      : "=r"(r)
      : "r"(a), "r"(s));
  return r;
}

__device__ __forceinline__ uint32_t bf16x2_mul_h1(uint32_t a, uint32_t s) {
  uint32_t r;
  asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {h, h}; mul.rn.bf16x2 %0, %1, t; }"
      : "=r"(r)
      : "r"(a), "r"(s));
  return r;
}

__device__ __forceinline__ uint32_t bf16x2_round(float lo, float hi) {
  uint32_t r;
  asm("{ .reg .b16 l, h; cvt.rn.bf16.f32 l, %1; cvt.rn.bf16.f32 h, %2; mov.b32 %0, {l, h}; }"
      : "=r"(r)
      : "f"(lo), "f"(hi));
  return r;
}

__device__ __forceinline__ float fadd(float a, float b) {
  float r;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ uint32_t e2m1w(uint32_t a, uint32_t b, uint32_t k) {
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, %3, 0xE4;" : "=r"(r) : "r"(a), "r"(b), "r"(k));
  return r;
}

template <int S>
__device__ __forceinline__ uint32_t e2m1x2(uint32_t w) {
  return (w << S) & 0x81C081C0u;
}

template <int B0, int B1>
__device__ __forceinline__ uint32_t scales_x2(uint32_t s) {
  return (__byte_perm(s, 0, 0x4040 | (B1 << 8) | B0) * 16u + 0x38003800u) & 0x47F047F0u;
}

template <int B0, int B1>
__device__ __forceinline__ uint32_t scales_x2s(uint32_t s, uint32_t k16) {
  return __byte_perm(s, 0, 0x4040 | (B1 << 8) | B0) * k16 + 0x38003800u;
}

__device__ __forceinline__ uint64_t evict_first() {
  uint64_t r;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(r));
  return r;
}

__device__ __forceinline__ uint4 ld4_once(const uint4* at, uint64_t pol) {
  uint4 v;
  asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(at), "l"(pol));
  return v;
}

__device__ __forceinline__ uint2 ld2_once(const uint2* at, uint64_t pol) {
  uint2 v;
  asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;" : "=r"(v.x), "=r"(v.y) : "l"(at), "l"(pol));
  return v;
}

__device__ __forceinline__ void cp_async4(uint32_t* to, const uint32_t* from) {
  const uint32_t shared = static_cast<uint32_t>(__cvta_generic_to_shared(to));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" : : "r"(shared), "l"(from) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;" : : : "memory");
}

__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group 0;" : : : "memory");
}

template <int ROWS, int K, int XB>
__device__ __noinline__ void copy_rows(const uint32_t* x, const int32_t* sorted_ids, int rows, int top_shift,
                                       uint32_t* xs, int b, int q1, int tiles, int threads) {
  constexpr int kXw = ROWS / 4, kPairs = K / 2;
  constexpr int kRowUnits = K / 8, kBlockUnits = ROWS * kRowUnits;
  if constexpr (ROWS == 8) {
    constexpr int kQuarter = K / 64;
    constexpr int kSlots = XB * 2 * kQuarter;
    const int lane = threadIdx.x & 31, rot = lane >> 3, half = lane & 1;
    for (int v = threadIdx.x >> 5; v < kSlots; v += threads >> 5) {
      const int hi = v >> 1, xb = hi / kQuarter;
      if ((b + xb) * tiles >= q1) break;
      const int r = ((lane >> 1) & 3) | ((v & 1) << 2), kb = ((hi - xb * kQuarter) << 2) | rot;
      const int id = sorted_ids[(b + xb) * ROWS + r];
      const int token = static_cast<unsigned>(id) < static_cast<unsigned>(rows) ? id >> top_shift : 0;
      const uint32_t* from = x + static_cast<int64_t>(token) * kPairs + (2 * kb + half) * 4;
      uint32_t* to = xs + xb * (ROWS * kPairs) + (kb * 32 + r * 4) * kXw + half;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int i = (j + rot) & 3;
        cp_async4(to + i * kXw, from + i);
      }
    }
    cp_async_commit();
    return;
  }
  for (int u = threadIdx.x; u < XB * kBlockUnits; u += threads) {
    const int xb = u / kBlockUnits, in_block = u - xb * kBlockUnits;
    if ((b + xb) * tiles >= q1) break;
    const int r = in_block / kRowUnits, rem = in_block - r * kRowUnits;
    const int id = sorted_ids[(b + xb) * ROWS + r];
    const int token = static_cast<unsigned>(id) < static_cast<unsigned>(rows) ? id >> top_shift : 0;
    const uint32_t* from = x + static_cast<int64_t>(token) * kPairs + rem * 4;
    uint32_t* to = xs + xb * (ROWS * kPairs) + ((rem >> 1) * 32 + (r & 7) * 4) * kXw + (r >> 3) * 2 + (rem & 1);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      cp_async4(to + i * kXw, from + i);
  }
  cp_async_commit();
}

__device__ __forceinline__ uint64_t evict_last() {
  uint64_t r;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(r));
  return r;
}

__device__ __forceinline__ void l2_fetch(const void* at, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" : : "l"(at), "r"(bytes) : "memory");
}

__device__ __forceinline__ void l2_fetch_hint(const void* at, uint32_t bytes, uint64_t pol) {
  asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;" : : "l"(at), "r"(bytes), "l"(pol) : "memory");
}

// R0: units of N bytes; a row (expert e, kb) of the w13 array is 8 N bytes of words (2 N int32) + N bytes of FP8
// scales: 9 units. Unit u of row r goes to CTA (u mod ctas), so a CTA's share spreads over all rows.
template <int N, int K>
__device__ __noinline__ void rider0(const uint8_t* words, const uint8_t* scales, int e0, int e1, int mod, int ctas,
                                    int last) {
  constexpr int kKb = K / 16;
  const int per_e = (kKb + mod - 1) / mod;
  const int units = (e1 - e0) * per_e * 9;
  const uint64_t pol = last ? evict_last() : 0;
  for (int u = static_cast<int>(threadIdx.x) * ctas + static_cast<int>(blockIdx.x); u < units;
       u += static_cast<int>(blockDim.x) * ctas) {
    const int row = u / 9, piece = u - row * 9;
    const int e = e0 + row / per_e, kb = (row - (row / per_e) * per_e) * mod;
    const int64_t at = static_cast<int64_t>(e) * kKb + kb;
    const uint8_t* src = piece < 8 ? words + at * (8 * N) + static_cast<int64_t>(piece) * N : scales + at * N;
    if (last)
      l2_fetch_hint(src, N, pol);
    else
      l2_fetch(src, N);
  }
}

// R1: the w2 GEMV (same ROWS and N, K2 = 16 * r1_kkb, W2 warps, XB2 blocks a pass) reads, in its CTA blockIdx.x,
// the cells of columns [q0, q1); here the first r1_frac64 / 64 of each of its warps' slices are fetched.
template <int ROWS, int N>
__device__ __noinline__ void rider1(const int32_t* expert_ids, const int32_t* num_padded, const uint8_t* w0,
                                    const uint8_t* s0, const uint8_t* w1, const uint8_t* s1, int n0, int kkb, int sb,
                                    int w2, int xb, int frac64, int last) {
  constexpr int kTiles = N / 64;
  const int blocks = num_padded[0] / ROWS;
  const int64_t cols = static_cast<int64_t>(blocks) * kTiles;
  const int q0 = static_cast<int>(blockIdx.x * cols / gridDim.x);
  const int q1 = static_cast<int>((blockIdx.x + 1) * cols / gridDim.x);
  const uint32_t sbytes = static_cast<uint32_t>(64 * sb);
  const uint64_t pol = last ? evict_last() : 0;
  for (int b = q0 / kTiles; b * kTiles < q1; b += xb) {
    const int c_lo = q0 > b * kTiles ? q0 : b * kTiles;
    const int c_hi = q1 < (b + xb) * kTiles ? q1 : (b + xb) * kTiles;
    const int cells = (c_hi - c_lo) * kkb;
    for (int v = 0; v < w2; ++v) {
      const int lo = static_cast<int>(static_cast<int64_t>(v) * cells / w2);
      const int hi = static_cast<int>(static_cast<int64_t>(v + 1) * cells / w2);
      const int n = static_cast<int>(static_cast<int64_t>(hi - lo) * frac64 / 64);
      for (int j = static_cast<int>(threadIdx.x); j < n; j += static_cast<int>(blockDim.x)) {
        const int cell = lo + j, col = cell / kkb, ka = cell - col * kkb;
        const int block = (c_lo + col) / kTiles, tile = c_lo + col - block * kTiles;
        const int expert = expert_ids[block];
        if (expert < 0) continue;
        const bool second = expert >= n0;
        const int64_t at = static_cast<int64_t>(second ? expert - n0 : expert) * kkb + ka;
        const uint8_t* wsrc = (second ? w1 : w0) + (at * (N / 2) + tile * 32) * 16;
        const uint8_t* ssrc = (second ? s1 : s0) + (at * N + tile * 64) * sb;
        if (last) {
          l2_fetch_hint(wsrc, 512, pol);
          l2_fetch_hint(ssrc, sbytes, pol);
        } else {
          l2_fetch(wsrc, 512);
          l2_fetch(ssrc, sbytes);
        }
      }
    }
  }
}

template <int ROWS, int N, int K, int W, int PF, int XB, bool S3>
__global__ void __launch_bounds__(32 * W, 1) gemm(const Params p) {
  if constexpr (K == 2304) asm volatile("griddepcontrol.launch_dependents;");
  if (p.r0_mod > 0 && static_cast<int>(blockIdx.x) < p.r0_ctas)
    rider0<N, K>(p.r0_words, p.r0_scales, p.r0_e0, p.r0_e1, p.r0_mod, p.r0_ctas, p.r0_last);
  if (p.pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
  constexpr int kGroups = ROWS / 8;
  constexpr int kAcc = 16 * kGroups;
  constexpr int kKb = K / 16;
  constexpr int kTiles = N / 64;
  constexpr int kPairs = K / 2;
  constexpr int kXw = 2 * kGroups;
  static_assert(ROWS == 8 || ROWS == 16, "one or two B fragments");
  static_assert(N % 64 == 0 && K % 16 == 0 && PF >= 2 && PF <= 6 && kKb >= W && XB >= 1, "unsupported tile");
  using XV = std::conditional_t<kGroups == 1, uint2, uint4>;
  uint64_t pol = 0;
  if constexpr (S3) pol = evict_first();
  extern __shared__ __align__(16) uint32_t smem[];
  uint32_t* const xs = smem;
  float* const part = reinterpret_cast<float*>(smem + XB * ROWS * kPairs);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, t = lane & 3;
  const int blocks = p.num_padded[0] / ROWS;
  const int64_t cols = static_cast<int64_t>(blocks) * kTiles;
  const int q0 = static_cast<int>(blockIdx.x * cols / gridDim.x);
  const int q1 = static_cast<int>((blockIdx.x + 1) * cols / gridDim.x);
  for (int b = q0 / kTiles; b * kTiles < q1; b += XB) {
    copy_rows<ROWS, K, XB>(p.x, p.sorted_ids, p.rows, p.top_shift, xs, b, q1, kTiles, 32 * W);
    bool copied = false;
    const int c_lo = q0 > b * kTiles ? q0 : b * kTiles;
    const int c_hi = q1 < (b + XB) * kTiles ? q1 : (b + XB) * kTiles;
    const int cells = (c_hi - c_lo) * kKb;
    const int lo = static_cast<int>(static_cast<int64_t>(warp) * cells / W);
    const int hi = static_cast<int>(static_cast<int64_t>(warp + 1) * cells / W);
    float acc[kAcc];
    auto write = [&](int col) {
      const int block = (c_lo + col) / kTiles, tile = c_lo + col - block * kTiles;
      const int32_t* ids = p.sorted_ids + block * ROWS;
      const uint32_t gs = p.global_scale[p.expert_ids[block]] * 0x00010001u;
#pragma unroll
      for (int f = 0; f < kGroups; ++f) {
        const int row0 = ids[8 * f + 2 * t], row1 = ids[8 * f + 2 * t + 1];
        const bool ok0 = static_cast<unsigned>(row0) < static_cast<unsigned>(p.rows);
        const bool ok1 = static_cast<unsigned>(row1) < static_cast<unsigned>(p.rows);
        uint16_t* out0 = p.out + static_cast<int64_t>(ok0 ? row0 : 0) * N + tile * 64;
        uint16_t* out1 = p.out + static_cast<int64_t>(ok1 ? row1 : 0) * N + tile * 64;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          const float* a = &acc[16 * f + 4 * w];
          const uint32_t v_lo = bf16x2_mul(bf16x2_round(a[0], a[1]), gs);
          const uint32_t v_hi = bf16x2_mul(bf16x2_round(a[2], a[3]), gs);
          if (ok0) {
            out0[16 * w + g] = static_cast<uint16_t>(v_lo);
            out0[16 * w + g + 8] = static_cast<uint16_t>(v_hi);
          }
          if (ok1) {
            out1[16 * w + g] = static_cast<uint16_t>(v_lo >> 16);
            out1[16 * w + g + 8] = static_cast<uint16_t>(v_hi >> 16);
          }
        }
      }
    };
    bool head = false;
    int head_col = 0;
    for (int cell = lo; cell < hi;) {
      const int col = cell / kKb, ka = cell - col * kKb;
      const int n = kKb - ka < hi - cell ? kKb - ka : hi - cell;
      cell += n;
      const int block = (c_lo + col) / kTiles, tile = c_lo + col - block * kTiles;
      const int expert = p.expert_ids[block];
      const bool live = expert >= 0;
      const bool two = kGroups == 2 && static_cast<unsigned>(p.sorted_ids[block * ROWS + ROWS - 8]) <
                                           static_cast<unsigned>(p.rows);
      const bool second = expert >= p.n0;
      const int64_t own = live ? (second ? expert - p.n0 : expert) : 0;
      const uint4* wp = reinterpret_cast<const uint4*>(second ? p.weight2 : p.weight) +
                        (own * kKb + ka) * (N / 2) + tile * 32 + lane;
      const uint2* sp = reinterpret_cast<const uint2*>(second ? p.scales2 : p.scales) +
                        (own * kKb + ka) * (N / 8) + tile * 8 + g;
      const XV* xp = reinterpret_cast<const XV*>(xs) + (block - b) * (ROWS * kPairs / kXw) + ka * 32 + lane;
      uint32_t qb[PF][4], sb[PF][2];
      auto load = [&](int buf, int ahead) {
        uint4 wv;
        uint2 sv;
        if constexpr (S3) {
          wv = ld4_once(wp + ahead * (N / 2), pol);
          sv = ld2_once(sp + ahead * (N / 8), pol);
        } else {
          wv = wp[ahead * (N / 2)];
          sv = sp[ahead * (N / 8)];
        }
        qb[buf][0] = wv.x;
        qb[buf][1] = wv.y;
        qb[buf][2] = wv.z;
        qb[buf][3] = wv.w;
        sb[buf][0] = sv.x;
        sb[buf][1] = sv.y;
      };
      auto compute = [&](int buf, int at, auto both) {
        const XV xv = xp[at * 32];
        uint32_t sw[4];
        if constexpr (S3) {
          sw[0] = scales_x2s<0, 2>(sb[buf][0], p.k16), sw[1] = scales_x2s<1, 3>(sb[buf][0], p.k16);
          sw[2] = scales_x2s<0, 2>(sb[buf][1], p.k16), sw[3] = scales_x2s<1, 3>(sb[buf][1], p.k16);
        } else {
          sw[0] = scales_x2<0, 2>(sb[buf][0]), sw[1] = scales_x2<1, 3>(sb[buf][0]);
          sw[2] = scales_x2<0, 2>(sb[buf][1]), sw[3] = scales_x2<1, 3>(sb[buf][1]);
        }
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          const uint32_t q = qb[buf][w], lo = e2m1w(q << 6, q, 0x22002200u), hi = e2m1w(q, q >> 6, 0x88008800u);
          const uint32_t k0_lo = bf16x2_mul_h0(e2m1x2<0>(__funnelshift_l(lo, lo, 6)), sw[w]);
          const uint32_t k8_lo = bf16x2_mul_h0(e2m1x2<2>(lo), sw[w]);
          const uint32_t k0_hi = bf16x2_mul_h1(e2m1x2<4>(hi), sw[w]);
          const uint32_t k8_hi = bf16x2_mul_h1(e2m1x2<0>(hi), sw[w]);
          mma(&acc[4 * w], k0_lo, k0_hi, k8_lo, k8_hi, xv.x, xv.y);
          if constexpr (kGroups == 2) {
            if (decltype(both)::value) mma(&acc[16 + 4 * w], k0_lo, k0_hi, k8_lo, k8_hi, xv.z, xv.w);
          }
        }
      };
      auto run = [&](auto both) {
        int c = 0;
        for (; c + 2 * PF - 1 <= n; c += PF) {
#pragma unroll
          for (int u = 0; u < PF; ++u) {
            load((u + PF - 1) % PF, u + PF - 1);
            compute(u, u, both);
          }
          wp += PF * (N / 2);
          sp += PF * (N / 8);
          xp += PF * 32;
        }
        for (; c < n; c += PF) {
#pragma unroll
          for (int u = 0; u < PF; ++u) {
            if (c + u < n) {
              if (c + u + PF - 1 < n) load((u + PF - 1) % PF, u + PF - 1);
              compute(u, u, both);
            }
          }
          wp += PF * (N / 2);
          sp += PF * (N / 8);
          xp += PF * 32;
        }
      };
#pragma unroll
      for (int u = 0; u < PF - 1; ++u)
        if (live && u < n) load(u, u);
      if (!copied) {
        cp_async_wait();
        __syncthreads();
        copied = true;
      }
      if (!live) continue;
#pragma unroll
      for (int i = 0; i < kAcc; ++i)
        acc[i] = 0.0f;
      if (two) {
        run(std::true_type{});
      } else {
        run(std::false_type{});
      }
      if (ka > 0) {
        float* slot = part + ((warp - 1) * 32 + lane) * kAcc;
#pragma unroll
        for (int i = 0; i < kAcc; ++i)
          slot[i] = acc[i];
      } else if (n == kKb) {
        write(col);
      } else {
        head = true;
        head_col = col;
      }
    }
    if (!copied) {
      cp_async_wait();
      __syncthreads();
    }
    __syncthreads();
    if (head) {
      for (int v = warp + 1; v < W && static_cast<int>(static_cast<int64_t>(v) * cells / W) < (head_col + 1) * kKb;
           ++v) {
        const float* slot = part + ((v - 1) * 32 + lane) * kAcc;
#pragma unroll
        for (int i = 0; i < kAcc; ++i)
          acc[i] = fadd(acc[i], slot[i]);
      }
      write(head_col);
    }
    if ((b + XB) * kTiles < q1) __syncthreads();
  }
  if (p.r1_frac64 > 0)
    rider1<ROWS, N>(p.expert_ids, p.num_padded, p.r1_w0, p.r1_s0, p.r1_w1, p.r1_s1, p.r1_n0, p.r1_kkb, p.r1_sbytes,
                    p.r1_w, p.r1_xb, p.r1_frac64, p.r1_last);
}

template <int ROWS, int N, int K, int W, int PF, int XB, bool S3 = false>
void run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView scales,
    tvm::ffi::TensorView weight2,
    tvm::ffi::TensorView scales2,
    tvm::ffi::TensorView gscale,
    tvm::ffi::TensorView y,
    tvm::ffi::TensorView sorted_ids,
    tvm::ffi::TensorView expert_ids,
    tvm::ffi::TensorView num_padded,
    int64_t top_k,
    int64_t prepare_only,
    int64_t r0_words,
    int64_t r0_scales,
    int64_t r0_e0,
    int64_t r0_e1,
    int64_t r0_mod,
    int64_t r0_ctas,
    int64_t r0_last,
    int64_t r1_w0,
    int64_t r1_s0,
    int64_t r1_w1,
    int64_t r1_s1,
    int64_t r1_n0,
    int64_t r1_kkb,
    int64_t r1_sbytes,
    int64_t r1_w,
    int64_t r1_xb,
    int64_t r1_frac64,
    int64_t r1_last) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  auto M = SymbolicSize{"tokens"};
  auto R = SymbolicSize{"routed_rows"};
  TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device).verify(x);
  TensorMatcher({R, N}).with_dtype<bf16_t>().with_device(device).verify(y);
  TensorMatcher({-1, K / 16, 2 * N}).with_dtype<int32_t>().with_device(device).verify(weight);
  TensorMatcher({-1, K / 16, N}).with_dtype<fp8_e4m3_t>().with_device(device).verify(scales);
  TensorMatcher({-1, K / 16, 2 * N}).with_dtype<int32_t>().with_device(device).verify(weight2);
  TensorMatcher({-1, K / 16, N}).with_dtype<fp8_e4m3_t>().with_device(device).verify(scales2);
  TensorMatcher({-1}).with_dtype<bf16_t>().with_device(device).verify(gscale);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(sorted_ids);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(expert_ids);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(num_padded);
  RuntimeCheck(top_k >= 1 && (top_k & (top_k - 1)) == 0 && R.unwrap() == M.unwrap() * top_k, "y must have tokens * top_k rows, top_k a power of two");
  RuntimeCheck(scales.size(0) == weight.size(0) && scales2.size(0) == weight2.size(0) && gscale.size(0) == weight.size(0) + weight2.size(0), "scales / global scales do not match the weights");
  RuntimeCheck(sorted_ids.size(0) >= expert_ids.size(0) * ROWS && num_padded.size(0) >= 1, "routing is not of this block size");
  for (const void* p : {x.data_ptr(), weight.data_ptr(), scales.data_ptr(), weight2.data_ptr(), scales2.data_ptr(), y.data_ptr()})
    RuntimeCheck(reinterpret_cast<std::uintptr_t>(p) % 16 == 0, "operands must be 16-byte aligned");
  constexpr auto kernel = gemm<ROWS, N, K, W, PF, XB, S3>;
  constexpr int kBytes = XB * ROWS * K * 2 + (W - 1) * 32 * 2 * ROWS * 4;
  static const int grid = [] {
    host::RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kBytes));
    int dev = 0, sms = 0, per_sm = 0;
    host::RuntimeDeviceCheck(cudaGetDevice(&dev));
    host::RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    host::RuntimeDeviceCheck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, 32 * W, kBytes));
    host::RuntimeCheck(per_sm == 1, "bv_r4dm: one thread block must fit an SM");
    return sms;
  }();
  if (prepare_only == 1 || M.unwrap() == 0) return;
  Params p;
  p.pdl = prepare_only == 2;
  p.k16 = 16;
  p.x = reinterpret_cast<const uint32_t*>(x.data_ptr());
  p.weight = reinterpret_cast<const uint32_t*>(weight.data_ptr());
  p.scales = reinterpret_cast<const uint8_t*>(scales.data_ptr());
  p.weight2 = reinterpret_cast<const uint32_t*>(weight2.data_ptr());
  p.scales2 = reinterpret_cast<const uint8_t*>(scales2.data_ptr());
  p.n0 = static_cast<int>(weight.size(0));
  p.global_scale = reinterpret_cast<const uint16_t*>(gscale.data_ptr());
  p.out = reinterpret_cast<uint16_t*>(y.data_ptr());
  p.sorted_ids = reinterpret_cast<const int32_t*>(sorted_ids.data_ptr());
  p.expert_ids = reinterpret_cast<const int32_t*>(expert_ids.data_ptr());
  p.num_padded = reinterpret_cast<const int32_t*>(num_padded.data_ptr());
  p.rows = static_cast<int>(R.unwrap());
  p.top_shift = 0;
  while ((int64_t{1} << p.top_shift) < top_k) ++p.top_shift;
  RuntimeCheck(r0_mod >= 0 && (r0_mod == 0 || (r0_ctas >= 1 && r0_e0 >= 0 && r0_e0 <= r0_e1 && r0_words % 16 == 0 && r0_scales % 16 == 0 && r0_words != 0 && r0_scales != 0)), "bv_r4dm: rider 0 arguments");
  RuntimeCheck(r1_frac64 >= 0 && r1_frac64 <= 64 && (r1_frac64 == 0 || (r1_n0 >= 0 && r1_kkb >= 1 && (r1_sbytes == 1 || r1_sbytes == 2) && r1_w >= 1 && r1_xb >= 1 && r1_w0 % 16 == 0 && r1_s0 % 16 == 0 && r1_w1 % 16 == 0 && r1_s1 % 16 == 0 && r1_w0 != 0 && r1_s0 != 0)), "bv_r4dm: rider 1 arguments");
  p.r0_words = reinterpret_cast<const uint8_t*>(r0_words);
  p.r0_scales = reinterpret_cast<const uint8_t*>(r0_scales);
  p.r0_e0 = static_cast<int>(r0_e0);
  p.r0_e1 = static_cast<int>(r0_e1);
  p.r0_mod = static_cast<int>(r0_mod);
  p.r0_ctas = static_cast<int>(r0_ctas < 1 ? 1 : r0_ctas);
  p.r0_last = static_cast<int>(r0_last != 0);
  p.r1_w0 = reinterpret_cast<const uint8_t*>(r1_w0);
  p.r1_s0 = reinterpret_cast<const uint8_t*>(r1_s0);
  p.r1_w1 = reinterpret_cast<const uint8_t*>(r1_w1);
  p.r1_s1 = reinterpret_cast<const uint8_t*>(r1_s1);
  p.r1_n0 = static_cast<int>(r1_n0);
  p.r1_kkb = static_cast<int>(r1_kkb);
  p.r1_sbytes = static_cast<int>(r1_sbytes);
  p.r1_w = static_cast<int>(r1_w);
  p.r1_xb = static_cast<int>(r1_xb);
  p.r1_frac64 = static_cast<int>(r1_frac64);
  p.r1_last = static_cast<int>(r1_last != 0);
  host::LaunchKernel(dim3(static_cast<unsigned>(grid)), dim3(32 * W), x.device(), kBytes).enable_pdl(prepare_only == 2)(kernel, p);
}
}
