#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cstdint>

namespace sglang::bv_swb {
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

__device__ __forceinline__ float div_wide(float a, float b) {
  float r;
  asm("{ .reg .f64 a, b, r0, r, e, q, d; .reg .b32 ua, ub; .reg .pred fa, fb;\n"
      "cvt.f64.f32 a, %1; cvt.f64.f32 b, %2; rcp.approx.ftz.f64 r0, b;\n"
      "neg.f64 d, b; fma.rn.f64 e, d, r0, 0d3FF0000000000000; fma.rn.f64 r, r0, e, r0;\n"
      "fma.rn.f64 e, d, r, 0d3FF0000000000000; fma.rn.f64 r, r, e, r;\n"
      "fma.rn.f64 e, d, r, 0d3FF0000000000000; fma.rn.f64 r, r, e, r;\n"
      "mul.rn.f64 q, a, r; fma.rn.f64 e, d, q, a; fma.rn.f64 q, e, r, q;\n"
      "and.b32 ua, %1, 0x7FFFFFFF; and.b32 ub, %2, 0x7FFFFFFF; sub.u32 ua, ua, 1; sub.u32 ub, ub, 1;\n"
      "setp.lt.u32 fa, ua, 0x7F7FFFFF; setp.lt.u32 fb, ub, 0x7F7FFFFF; and.pred fa, fa, fb;\n"
      "@!fa mul.rn.f64 q, a, r0;\n"
      "cvt.rn.f32.f64 %0, q; }"
      : "=f"(r)
      : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ float div_rn(float a, float b) {
  float r0, e, r1, q0, rem, q;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r0) : "f"(b));
  asm("{ .reg .f32 nb; neg.f32 nb, %2; fma.rn.f32 %0, %1, nb, 0f3F800000; }" : "=f"(e) : "f"(r0), "f"(b));
  asm("fma.rn.f32 %0, %1, %2, %1;" : "=f"(r1) : "f"(r0), "f"(e));
  asm("fma.rn.f32 %0, %1, %2, 0f00000000;" : "=f"(q0) : "f"(a), "f"(r1));
  asm("{ .reg .f32 nb; neg.f32 nb, %3; fma.rn.f32 %0, %1, nb, %2; }" : "=f"(rem) : "f"(q0), "f"(a), "f"(b));
  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(q) : "f"(r1), "f"(rem), "f"(q0));
  uint32_t fast;
  asm("{ .reg .pred p, s; .reg .f32 x, y;\n"
      "abs.f32 x, %1; abs.f32 y, %2;\n"
      "setp.ge.f32 p, x, 0f21800000; setp.lt.and.f32 p, x, 0f5E000000, p;\n"
      "setp.ge.and.f32 p, y, 0f21800000, p; setp.lt.and.f32 p, y, 0f5E000000, p;\n"
      "selp.u32 %0, 1, 0, p; }"
      : "=r"(fast)
      : "f"(a), "f"(b));
  if (!fast) q = div_wide(a, b);
  return q;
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

__device__ __forceinline__ float rcp_rn_ftz(float a) {
  float r0, t, e, r1;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r0) : "f"(a));
  asm("fma.rn.f32 %0, %1, %2, 0fBF800000;" : "=f"(t) : "f"(a), "f"(r0));
  asm("neg.f32 %0, %1;" : "=f"(e) : "f"(t));
  asm("fma.rn.f32 %0, %1, %2, %1;" : "=f"(r1) : "f"(r0), "f"(e));
  const uint32_t bits_a = __float_as_uint(a), field = (bits_a >> 23) & 0xFFu, sign = bits_a & 0x80000000u;
  const uint32_t tiny = field == 253u && (bits_a & 0x007FFFFFu) == 0u ? (sign | 0x00800000u) : sign;
  const float slow = field == 0u || field == 255u ? r0 : __uint_as_float(tiny);
  return field - 1u < 252u ? r1 : slow;
}

__device__ __forceinline__ float tanh_approx(float a) {
  float r;
  asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(a));
  return r;
}

__device__ __forceinline__ float sigmoid_(float a) {
  float r;
  asm("{ .reg .f32 t; mul.rn.f32 t, %1, 0fBFB8AA3B; ex2.approx.ftz.f32 t, t; add.rn.f32 t, t, 0f3F800000; "
      "rcp.approx.ftz.f32 %0, t; }"
      : "=f"(r)
      : "f"(a));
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
  __syncwarp();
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
  __syncwarp();
  const float e4 = add_rn(h4, __shfl_xor_sync(0xFFFFFFFFu, h4, 1));
  const float e6 = add_rn(h6, __shfl_xor_sync(0xFFFFFFFFu, h6, 1));
  const bool four = lt_f(e4, e6);
#pragma unroll
  for (int k = 0; k < 4; ++k)
    y[k] = to_bf16(four ? v4[2 * k] : v6[2 * k]) | (to_bf16(four ? v4[2 * k + 1] : v6[2 * k + 1]) << 16);
}

__device__ __forceinline__ float fma_rn3(float a, float b, float c) {
  float r;
  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
  return r;
}

__device__ __forceinline__ float div25(float x) {
  const float q0 = mul_rn(x, bits(0x3D23D70Au));
  const float q1 = fma_rn3(fma_rn3(neg_f(q0), 25.0f, x), bits(0x3D23D70Au), q0);
  return (q1 != q1 || x == 0.0f) ? q0 : q1;
}

template <bool kPow2>
__device__ __forceinline__ uint32_t swiglu(uint32_t gate_bf16, uint32_t up_bf16, float scale, float gamma,
                                           float gate_cap, float gate_inv, float up_cap) {
  const float g = from_bf16(to_bf16(mul_rn(scale, from_bf16(gate_bf16))));
  const float u = from_bf16(to_bf16(mul_rn(scale, from_bf16(up_bf16))));
  const float sig = sigmoid_(g);
  const float gq = kPow2 ? mul_rn(g, gate_inv) : div_rn(g, gate_cap);
  const float gc = mul_rn(tanh_approx(gq), gate_cap);
  const float uc = mul_rn(tanh_approx(up_cap == 25.0f ? div25(u) : div_rn(u, up_cap)), up_cap);
  return to_bf16(mul_rn(mul_rn(mul_rn(sig, gc), uc), gamma));
}

constexpr int kN = 1152;
constexpr int kLanesRow = kN / 8;
constexpr int kWarpsRow = (kLanesRow + 31) / 32;
constexpr int kGroups = 5;
constexpr int kThreads = 32 * kWarpsRow * kGroups;
constexpr int kWarps = kThreads / 32;
constexpr int kMaxRows = 2048;
constexpr int kChunks = (kMaxRows + kThreads - 1) / kThreads;
constexpr int kMaxList = 32;

struct Params {
  const uint4* x;
  const int32_t* ids;
  const float* gammas;
  const float* x_amax;
  const float* w_amax;
  const float* w_den;
  uint4* y;
  float* y_amax;
  int rows, start, num_local, top_shift;
  float gate_cap, gate_inv, up_cap;
  int pdl;
};

template <bool kPow2>
__global__ void __launch_bounds__(kThreads, 1) rows_kernel(const Params p) {
  asm volatile("griddepcontrol.launch_dependents;");
  __shared__ int count[kChunks][kWarps];
  __shared__ int base[kChunks][kWarps];
  __shared__ int list[kMaxList];
  __shared__ float scale_s[kMaxList], gamma_s[kMaxList];
  __shared__ float red[kGroups][kWarpsRow];
  __shared__ int local_s;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int grid = static_cast<int>(gridDim.x), b = static_cast<int>(blockIdx.x);
  const float den = rcp_rn_ftz(mul_rn(p.w_den[0], bits(0x44C00000u)));
  unsigned mask[kChunks];
  float row_scale_c[kChunks], gamma_c[kChunks];
#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
    const int r = c * kThreads + tid;
    const int e = r < p.rows ? p.ids[r] - p.start : -1;
    const bool mine = static_cast<unsigned>(e) < static_cast<unsigned>(p.num_local);
    row_scale_c[c] = mine ? mul_rn(mul_rn(p.x_amax[r >> p.top_shift], p.w_amax[e]), den) : 0.0f;
    gamma_c[c] = mine ? p.gammas[r] : 0.0f;
    mask[c] = __ballot_sync(0xFFFFFFFFu, mine);
    if (lane == 0) count[c][warp] = __popc(mask[c]);
  }
  __syncthreads();
  if (warp == 0) {
    int carry = 0;
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
      const int v = lane < kWarps ? count[c][lane] : 0;
      int s = v;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int t = __shfl_up_sync(0xFFFFFFFFu, s, o);
        if (lane >= o) s += t;
      }
      if (lane < kWarps) base[c][lane] = carry + s - v;
      carry += __shfl_sync(0xFFFFFFFFu, s, 31);
    }
    if (lane == 0) local_s = carry;
  }
  __syncthreads();
  const int local = local_s;
  const int nrows = local > b ? (local - 1 - b) / grid + 1 : 0;
#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
    if (mask[c] >> lane & 1u) {
      const int rank = base[c][warp] + __popc(mask[c] & ((1u << lane) - 1u));
      if (rank % grid == b) {
        list[rank / grid] = c * kThreads + tid;
        scale_s[rank / grid] = row_scale_c[c];
        gamma_s[rank / grid] = gamma_c[c];
      }
    }
  }
#ifndef SW_PDL_MUTANT
  if (p.pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  __syncthreads();
  const int group = warp / kWarpsRow, gw = warp - group * kWarpsRow, gl = gw * 32 + lane;
  const bool live_lane = gl < kLanesRow;
  for (int pass = 0; pass * kGroups < nrows; ++pass) {
    const int slot = pass * kGroups + group;
    const bool live = slot < nrows;
    float v[8];
    int row = 0;
    if (live) {
      row = list[slot];
      float m = bits(0x7FFFFFFFu);
      if (live_lane) {
        const float scale = scale_s[slot], gamma = gamma_s[slot];
        const uint4* src = p.x + static_cast<int64_t>(row) * (kN / 4) + 2 * gl;
        const uint4 a = src[0], c = src[1];
        const uint32_t w[8] = {a.x, a.y, a.z, a.w, c.x, c.y, c.z, c.w};
#pragma unroll
        for (int i = 0; i < 8; ++i)
          v[i] = from_bf16(swiglu<kPow2>(w[i] & 0xFFFFu, w[i] >> 16, scale, gamma, p.gate_cap, p.gate_inv, p.up_cap));
        m = abs_f(v[0]);
#pragma unroll
        for (int i = 1; i < 8; ++i) m = max_f(m, abs_f(v[i]));
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = 0.0f;
      }
      __syncwarp();
#pragma unroll
      for (int o = 16; o >= 1; o >>= 1) m = max_f(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
      if (lane == 0) red[group][gw] = m;
    }
    __syncthreads();
    if (live) {
      float amax = red[group][0];
#pragma unroll
      for (int k = 1; k < kWarpsRow; ++k) amax = max_f(amax, red[group][k]);
      if (gl == 0) p.y_amax[row] = amax;
      const NvRow s = nv_row(amax);
      uint32_t q[4];
      nvfp4_pair(v, s, q);
      if (live_lane) p.y[static_cast<int64_t>(row) * (kN / 8) + gl] = make_uint4(q[0], q[1], q[2], q[3]);
    }
    __syncthreads();
  }
}

template <bool kPow2>
void run(tvm::ffi::TensorView acc, int64_t ids, int64_t gammas, int64_t x_amax, int64_t w_amax, int64_t w_den, int64_t y, int64_t y_amax, int64_t rows, int64_t start, int64_t num_local, double gate_cap, double up_cap, int64_t grid, int64_t pdl) {
  auto ptr = [](int64_t a) { return reinterpret_cast<void*>(a); };
  Params p{static_cast<uint4 const*>(acc.data_ptr()), static_cast<int32_t const*>(ptr(ids)), static_cast<float const*>(ptr(gammas)), static_cast<float const*>(ptr(x_amax)), static_cast<float const*>(ptr(w_amax)), static_cast<float const*>(ptr(w_den)),
           static_cast<uint4*>(ptr(y)), static_cast<float*>(ptr(y_amax)), int(rows), int(start), int(num_local), 3, float(gate_cap), 1.0f / float(gate_cap), float(up_cap), int(pdl)};
  host::LaunchKernel(dim3(static_cast<uint32_t>(grid)), kThreads, acc.device()).enable_pdl(pdl != 0)(rows_kernel<kPow2>, p);
}
}
