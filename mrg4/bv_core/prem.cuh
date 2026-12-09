#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cstdint>
#include <cuda_bf16.h>

namespace sglang::bv_prem {

using bf16 = __nv_bfloat16;
constexpr int kThreads = 128, kD = 128, kDRel = 16, W = 4;

__device__ __forceinline__ float bf(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
__device__ __forceinline__ float rsqrt_approx(float x) {
  float y;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float lane_sum8(float v) {
  v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFF, v, 4));
  v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFF, v, 2));
  return __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFF, v, 1));
}

__device__ __forceinline__ float clip_coeff(float total, float threshold, float eps) {
  float const norm = total > 0.0f ? __fmul_rn(total, rsqrt_approx(total)) : 0.0f;
  float const coeff = __fdiv_rn(threshold, __fadd_rn(eps, norm));
  return coeff >= 1.0f ? 1.0f : coeff;
}

struct Params {
  bf16 const *q, *k, *v, *r;
  int64_t sp;
  bf16 const *k_weight, *v_weight;
  int64_t sw0, sw1;
  bf16 const *k_cache, *v_cache;
  int64_t sc0, sc1;
  int64_t const* indices;
  bool const* mask;
  int64_t const* cu;
  int32_t const* seq;
  bf16 const *q_scale, *r_scale;
  bf16 *out_q, *out_k, *out_v, *out_r;
  int tokens;
  float qk_threshold, rel_threshold, clip_eps, norm_eps;
};

template <int GAP>
__device__ __forceinline__ uint4 get8(bf16 const* p) {
  if constexpr (GAP == 0) {
    return *reinterpret_cast<uint4 const*>(p);
  } else {
    uint2 const a = *reinterpret_cast<uint2 const*>(p), b = *reinterpret_cast<uint2 const*>(p + GAP);
    return make_uint4(a.x, a.y, b.x, b.y);
  }
}

template <int GAP>
__device__ __forceinline__ void put8(bf16* p, uint4 const& v) {
  if constexpr (GAP == 0) {
    *reinterpret_cast<uint4*>(p) = v;
  } else {
    *reinterpret_cast<uint2*>(p) = make_uint2(v.x, v.y);
    *reinterpret_cast<uint2*>(p + GAP) = make_uint2(v.z, v.w);
  }
}

__device__ __forceinline__ float at(uint4 const& v, int i) {
  uint32_t const w = i < 2 ? v.x : i < 4 ? v.y : i < 6 ? v.z : v.w;
  return __uint_as_float((i & 1) ? (w & 0xFFFF0000u) : (w << 16));
}

__device__ __forceinline__ uint4 pack8(float const (&v)[8]) {
  uint4 raw;
  bf16* h = reinterpret_cast<bf16*>(&raw);
#pragma unroll
  for (int i = 0; i < 8; ++i) h[i] = __float2bfloat16_rn(v[i]);
  return raw;
}

template <int ROWS, int UNROLL, bool V>
__device__ __forceinline__ void conv_lane(Params const& p, int row0, int col) {
  constexpr int GAP = V ? 64 : 0, KvWidth = 4 * kD;
  constexpr float kScale = 0.4472135901451111f;
  bf16 const* x = (V ? p.v : p.k) + col;
  bf16 const* cache = (V ? p.v_cache : p.k_cache) + col;
  bf16 const* w = V ? p.v_weight : p.k_weight;
  bf16* out = (V ? p.out_v : p.out_k) + col;
  float wt[W][8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    int const c = col + (i < 4 ? i : i + (GAP ? GAP - 4 : 0));
#pragma unroll
    for (int tap = 0; tap < W; ++tap) wt[tap][i] = __bfloat162float(w[c * p.sw0 + tap * p.sw1]);
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;");
  uint4 h[3];
#pragma unroll
  for (int i = 0; i < 3; ++i) h[i] = get8<GAP>(x + int64_t(max(row0 - 3 + i, 0)) * p.sp);
  for (int base = row0; base < row0 + ROWS; base += UNROLL) {
    uint4 cur[UNROLL];
#pragma unroll
    for (int u = 0; u < UNROLL; ++u) cur[u] = base + u < p.tokens ? get8<GAP>(x + int64_t(base + u) * p.sp) : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      int const row = base + u;
      if (row < p.tokens) {
        int const seq = p.seq[row];
        int const bos = int(p.cu[seq]);
        uint4 t[3] = {h[0], h[1], h[2]};
        if (row - bos < 3) {
          int64_t const slot = p.indices[seq];
          bool const has = p.mask[seq] && slot > 0;
#pragma unroll
          for (int i = 0; i < 3; ++i) {
            int const src = row - 3 + i;
            if (src < bos) t[i] = has ? get8<GAP>(cache + slot * p.sc0 + int64_t(src - bos + W - 1) * p.sc1) : make_uint4(0, 0, 0, 0);
          }
        }
        float c[8], acc = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float const x0 = at(cur[u], i);
          float a = __fmaf_rn(at(t[0], i), wt[0][i], 0.0f);
          a = __fmaf_rn(at(t[1], i), wt[1][i], a);
          a = __fmaf_rn(at(t[2], i), wt[2][i], a);
          a = __fmaf_rn(x0, wt[3][i], a);
          c[i] = bf(__fmul_rn(__fadd_rn(a, x0), kScale));
        }
        float coeff;
        if constexpr (V) {
#pragma unroll
          for (int i = 0; i < 8; ++i) acc = __fmaf_rn(c[i], c[i], acc);
          acc = __fadd_rn(acc, __shfl_xor_sync(0xFFFFFFFF, acc, 8));
          coeff = rsqrt_approx(__fmaf_rn(lane_sum8(acc), 0.0078125f, p.norm_eps));
        } else {
          int const half = (threadIdx.x >> 3) & 1;
          if (half == 0)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc = __fmaf_rn(c[i], c[i], acc);
          float const first = __shfl_xor_sync(0xFFFFFFFF, acc, 8);
          if (half == 1) {
            acc = first;
#pragma unroll
            for (int i = 0; i < 8; ++i) acc = __fmaf_rn(c[i], c[i], acc);
          }
          float const total = lane_sum8(acc);
          float const other = __shfl_xor_sync(0xFFFFFFFF, total, 8);
          coeff = clip_coeff(half ? total : other, p.qk_threshold, p.clip_eps);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) c[i] = __fmul_rn(c[i], coeff);
        put8<GAP>(out + int64_t(row) * KvWidth, pack8(c));
      }
      h[0] = h[1];
      h[1] = h[2];
      h[2] = cur[u];
    }
  }
}

template <int HEADS, int ROWS, int UNROLL>
__global__ void __launch_bounds__(kThreads) prem_kernel(Params p) {
  int const row0 = blockIdx.x * ROWS, t = threadIdx.x;
  if (blockIdx.y == 0) {
    if (t < 64) {
      conv_lane<ROWS, UNROLL, false>(p, row0, (t / 16) * kD + (t % 16) * 8);
    } else {
      conv_lane<ROWS, UNROLL, true>(p, row0, ((t - 64) / 16) * kD + (t % 16) * 4);
    }
    return;
  }
  int const head = t / 8, l = t % 8;
  bool const active = head < HEADS, rel = active && l < kDRel / 8;
  uint4 s0 = make_uint4(0, 0, 0, 0), s1 = s0, s2 = s0;
  if (active) {
    s0 = get8<0>(p.q_scale + head * kD + l * 8);
    s1 = get8<0>(p.q_scale + head * kD + 64 + l * 8);
  }
  if (rel) s2 = get8<0>(p.r_scale + head * kDRel + l * 8);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;");
  for (int base = row0; base < row0 + ROWS; base += UNROLL) {
    uint4 a[UNROLL], b[UNROLL], c[UNROLL];
#pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      a[u] = b[u] = c[u] = make_uint4(0, 0, 0, 0);
      if (base + u < p.tokens && active) {
        bf16 const* x = p.q + int64_t(base + u) * p.sp + head * kD + l * 8;
        a[u] = get8<0>(x);
        b[u] = get8<0>(x + 64);
        if (rel) c[u] = get8<0>(p.r + int64_t(base + u) * p.sp + head * kDRel + l * 8);
      }
    }
#pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      int const row = base + u;
      if (row >= p.tokens) break;
      float y0[8], y1[8], y2[8], acc = 0.0f, racc = 0.0f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        y0[j] = __fmul_rn(at(s0, j), at(a[u], j));
        acc = __fmaf_rn(y0[j], y0[j], acc);
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        y1[j] = __fmul_rn(at(s1, j), at(b[u], j));
        acc = __fmaf_rn(y1[j], y1[j], acc);
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        y2[j] = __fmul_rn(at(s2, j), at(c[u], j));
        racc = __fmaf_rn(y2[j], y2[j], racc);
      }
      float const qc = clip_coeff(lane_sum8(acc), p.qk_threshold, p.clip_eps);
      float const rc = clip_coeff(lane_sum8(racc), p.rel_threshold, p.clip_eps);
      if (active) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          y0[j] = __fmul_rn(y0[j], qc);
          y1[j] = __fmul_rn(y1[j], qc);
          y2[j] = __fmul_rn(y2[j], rc);
        }
        bf16* o = p.out_q + int64_t(row) * HEADS * kD + head * kD + l * 8;
        put8<0>(o, pack8(y0));
        put8<0>(o + 64, pack8(y1));
        if (rel) put8<0>(p.out_r + int64_t(row) * HEADS * kDRel + head * kDRel + l * 8, pack8(y2));
      }
    }
  }
}

template <int HEADS, int ROWS, int UNROLL>
void run(tvm::ffi::TensorView q, int64_t k, int64_t v, int64_t r, int64_t sp, int64_t k_weight, int64_t v_weight, int64_t sw0, int64_t sw1, int64_t k_cache, int64_t v_cache, int64_t sc0, int64_t sc1, int64_t indices, int64_t mask, int64_t cu,
         int64_t seq, int64_t q_scale, int64_t r_scale, int64_t out_q, int64_t out_k, int64_t out_v, int64_t out_r, int64_t tokens, double qk_threshold, double rel_threshold,
         double clip_eps, double norm_eps) {
  auto ptr = [](int64_t a) { return reinterpret_cast<void*>(a); };
  auto in = [&](int64_t a) { return static_cast<bf16 const*>(ptr(a)); };
  auto out = [&](int64_t a) { return static_cast<bf16*>(ptr(a)); };
  Params p{static_cast<bf16 const*>(q.data_ptr()), in(k), in(v), in(r), sp, in(k_weight), in(v_weight), sw0, sw1, in(k_cache), in(v_cache), sc0, sc1, static_cast<int64_t const*>(ptr(indices)), static_cast<bool const*>(ptr(mask)),
           static_cast<int64_t const*>(ptr(cu)), static_cast<int32_t const*>(ptr(seq)), in(q_scale), in(r_scale), out(out_q), out(out_k), out(out_v), out(out_r), int(tokens),
           float(qk_threshold), float(rel_threshold), float(clip_eps), float(norm_eps)};
  host::LaunchKernel(dim3(static_cast<uint32_t>((tokens + ROWS - 1) / ROWS), 2), kThreads, q.device()).enable_pdl(true)(prem_kernel<HEADS, ROWS, UNROLL>, p);
}
}
