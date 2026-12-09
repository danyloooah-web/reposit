#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cstdint>
#include <cuda_bf16.h>

namespace sglang::bv_arx {

constexpr int W = 2304, THREADS = 96, VEC = 8, NV = W / (THREADS * VEC), WARPS = THREADS / 32;
static_assert(NV * THREADS * VEC == W, "tiling");
struct Params {
  uint16_t const* x[5];
  uint16_t const* add;
  float const* q;
  uint16_t const* w[3];
  uint16_t* out;
  float* rstd;
  uint16_t* normed;
  int rows, rows_per_cta;
  float eps, neps;
};

__device__ __forceinline__ float rsqrt_approx(float a) {
  float r;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(a));
  return r;
}

__device__ __forceinline__ float ex2_approx(float a) {
  float r;
  asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(a));
  return r;
}

__device__ __forceinline__ unsigned pack_rn(float lo, float hi) {
  unsigned r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

__device__ __forceinline__ float lo_f(unsigned v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float hi_f(unsigned v) { return __uint_as_float(v & 0xffff0000u); }
__device__ __forceinline__ float half(unsigned const (&v)[4], int i) { return (i & 1) ? hi_f(v[i >> 1]) : lo_f(v[i >> 1]); }
__device__ __forceinline__ float half2(unsigned const (&v)[4], int i) { return __uint_as_float(__byte_perm(v[i >> 1], 0, (i & 1) ? 0x3244 : 0x1044)); }
__device__ __forceinline__ void ld(uint16_t const* p, unsigned (&v)[4]) {
  uint4 const u = __ldg(reinterpret_cast<uint4 const*>(p));
  v[0] = u.x, v[1] = u.y, v[2] = u.z, v[3] = u.w;
}

template <int K>
__device__ __forceinline__ void reduce(float (&v)[K], float (*smem)[WARPS]) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
#pragma unroll
    for (int k = 0; k < K; ++k) v[k] = __fadd_rn(v[k], __shfl_xor_sync(0xffffffffu, v[k], off));
  int const lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int k = 0; k < K; ++k)
    if ((k & 31) == lane) smem[k][warp] = v[k];
  __syncthreads();
#pragma unroll
  for (int k = 0; k < K; ++k) v[k] = __fadd_rn(__fadd_rn(smem[k][0], smem[k][1]), smem[k][2]);
  __syncthreads();
}

__host__ __device__ constexpr int gi(int n, int m) { return n * (n + 1) / 2 + m; }
template <int N, int NQ, bool ADD, int MODE, int U, int REP>
__global__ void __launch_bounds__(THREADS) kernel(Params const p) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;");
  constexpr int GN = N * (N + 1) / 2, K = GN + N * NQ;
  constexpr bool FP32 = MODE != 0;
  __shared__ float sums[U * K][WARPS];
  int const tid = threadIdx.x;
  int const lo = blockIdx.x * p.rows_per_cta, hi = min(lo + p.rows_per_cta, p.rows);
  for (int r0 = lo; r0 < hi; r0 += U) {
    unsigned x[U][N][NV][4], add[ADD ? U : 1][ADD ? NV : 1][4];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      int64_t const row = int64_t(min(r0 + u, hi - 1)) * W;
#pragma unroll
      for (int n = 0; n < N; ++n)
#pragma unroll
        for (int v = 0; v < NV; ++v) ld(p.x[n] + row + (v * THREADS + tid) * VEC, x[u][n][v]);
      if constexpr (ADD)
#pragma unroll
        for (int v = 0; v < NV; ++v) ld(p.add + row + (v * THREADS + tid) * VEC, add[u][v]);
    }
    auto val = [&](int u, int n, int v, int i) {
      float f = half(x[u][n][v], i);
      if constexpr (ADD)
        if (n == N - 1) f = __fadd_rn(f, half(add[u][v], i));
      return f;
    };
    auto val2 = [&](int u, int n, int v, int i) {
      float f = half2(x[u][n][v], i);
      if constexpr (ADD)
        if (n == N - 1) f = __fadd_rn(f, half2(add[u][v], i));
      return f;
    };
    float s[U * K];
#pragma unroll
    for (int k = 0; k < U * K; ++k) s[k] = 0.f;
#pragma unroll
    for (int v = 0; v < NV; ++v) {
      float qv[NQ][VEC];
#pragma unroll
      for (int j = 0; j < NQ; ++j) {
        float const* qp = p.q + j * W + (v * THREADS + tid) * VEC;
        float4 const a = __ldg(reinterpret_cast<float4 const*>(qp)), b = __ldg(reinterpret_cast<float4 const*>(qp + 4));
        qv[j][0] = a.x, qv[j][1] = a.y, qv[j][2] = a.z, qv[j][3] = a.w, qv[j][4] = b.x, qv[j][5] = b.y, qv[j][6] = b.z, qv[j][7] = b.w;
      }
#pragma unroll
      for (int i = 0; i < VEC; ++i)
#pragma unroll
        for (int u = 0; u < U; ++u) {
          float f[N];
#pragma unroll
          for (int n = 0; n < N; ++n) f[n] = val(u, n, v, i);
          float* t = s + u * K;
#pragma unroll
          for (int n = 0; n < N; ++n) {
#pragma unroll
            for (int m = 0; m <= n; ++m) t[gi(n, m)] = __fmaf_rn(f[n], f[m], t[gi(n, m)]);
#pragma unroll
            for (int j = 0; j < NQ; ++j) t[GN + n * NQ + j] = __fmaf_rn(qv[j][i], f[n], t[GN + n * NQ + j]);
          }
        }
    }
    reduce<U * K>(s, sums);
    float coef[U][NQ][N], rs[U][NQ];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      float const* t = s + u * K;
      float r[N];
#pragma unroll
      for (int n = 0; n < N; ++n) r[n] = rsqrt_approx(__fmaf_rn(t[gi(n, n)], 1.0f / W, p.eps));
#pragma unroll
      for (int j = 0; j < NQ; ++j) {
        float l[N], top = 0.f, total = 0.f;
#pragma unroll
        for (int n = 0; n < N; ++n) {
          l[n] = __fmul_rn(t[GN + n * NQ + j], r[n]);
          top = n ? fmaxf(top, l[n]) : l[n];
        }
#pragma unroll
        for (int n = 0; n < N; ++n) {
          float const e = ex2_approx(__fmul_rn(__fsub_rn(l[n], top), 1.4426950408889634f));
          total = n ? __fadd_rn(total, e) : e;
          coef[u][j][n] = __fmul_rn(e, r[n]);
        }
        float const inv = __fdiv_rn(1.0f, total);
        float yy = 0.f;
#pragma unroll
        for (int n = 0; n < N; ++n) {
          coef[u][j][n] = __fmul_rn(coef[u][j][n], inv);
          float cross = 0.f;
#pragma unroll
          for (int m = 0; m < n; ++m) cross = __fmaf_rn(__fmul_rn(2.0f, coef[u][j][m]), t[gi(n, m)], cross);
          yy = __fmaf_rn(coef[u][j][n], __fmaf_rn(coef[u][j][n], t[gi(n, n)], cross), yy);
        }
        rs[u][j] = rsqrt_approx(__fmaf_rn(fmaxf(yy, 0.f), 1.0f / W, p.neps));
        if constexpr (!FP32)
#pragma unroll
          for (int n = 0; n < N; ++n) coef[u][j][n] = __fmul_rn(coef[u][j][n], rs[u][j]);
      }
    }
#pragma unroll
    for (int v = 0; v < NV; ++v)
#pragma unroll
      for (int j = 0; j < NQ; ++j) {
        unsigned wv[4];
        if constexpr (!FP32) ld(p.w[j] + (v * THREADS + tid) * VEC, wv);
#pragma unroll
        for (int u = 0; u < U; ++u) {
          bool const live = r0 + u < hi;
          int64_t const at = (int64_t(j) * p.rows + r0 + u) * W + (v * THREADS + tid) * VEC;
          float y[VEC];
#pragma unroll
          for (int i = 0; i < VEC; ++i) {
            y[i] = __fmul_rn(coef[u][j][0], val2(u, 0, v, i));
#pragma unroll
            for (int n = 1; n < N; ++n) y[i] = __fmaf_rn(coef[u][j][n], val2(u, n, v, i), y[i]);
          }
          if (!live) continue;
          if constexpr (FP32) {
            float* o = reinterpret_cast<float*>(p.out) + at;
            *reinterpret_cast<float4*>(o) = make_float4(y[0], y[1], y[2], y[3]);
            *reinterpret_cast<float4*>(o + 4) = make_float4(y[4], y[5], y[6], y[7]);
            if constexpr (MODE == 1) {
              if (v == 0 && tid == 0) p.rstd[int64_t(j) * p.rows + r0 + u] = rs[u][j];
            } else {
              unsigned z[4];
#pragma unroll
              for (int i = 0; i < 4; ++i) z[i] = pack_rn(__fmul_rn(y[2 * i], rs[u][j]), __fmul_rn(y[2 * i + 1], rs[u][j]));
#pragma unroll
              for (int c = 0; c < REP; ++c)
                *reinterpret_cast<uint4*>(p.normed + (int64_t(j + c) * p.rows + r0 + u) * (2 * W) + (v * THREADS + tid) * VEC) = make_uint4(z[0], z[1], z[2], z[3]);
            }
          } else {
            unsigned o[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) o[i] = pack_rn(__fmul_rn(y[2 * i], lo_f(wv[i])), __fmul_rn(y[2 * i + 1], hi_f(wv[i])));
            *reinterpret_cast<uint4*>(p.out + at) = make_uint4(o[0], o[1], o[2], o[3]);
          }
        }
      }
  }
}

template <int N, int NQ, bool ADD, int MODE, int U, int REP>
void run(tvm::ffi::TensorView x0, int64_t x1, int64_t x2, int64_t x3, int64_t x4, int64_t add, int64_t q, int64_t w0, int64_t w1, int64_t w2, int64_t out, int64_t rstd, int64_t normed, int64_t rows, int64_t rows_per_cta,
         double eps, double neps) {
  auto in = [](int64_t a) { return reinterpret_cast<uint16_t const*>(a); };
  Params p{{static_cast<uint16_t const*>(x0.data_ptr()), in(x1), in(x2), in(x3), in(x4)}, in(add), reinterpret_cast<float const*>(q), {in(w0), in(w1), in(w2)}, reinterpret_cast<uint16_t*>(out), reinterpret_cast<float*>(rstd),
           reinterpret_cast<uint16_t*>(normed), int(rows), int(rows_per_cta), float(eps), float(neps)};
  host::LaunchKernel(dim3(static_cast<uint32_t>((rows + rows_per_cta - 1) / rows_per_cta)), THREADS, x0.device()).enable_pdl(true)(kernel<N, NQ, ADD, MODE, U, REP>, p);
}
}
