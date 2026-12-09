#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cstdint>
#include <cuda_bf16.h>

namespace sglang::bv_axc {

using bv_arx::ex2_approx;
using bv_arx::gi;
using bv_arx::half;
using bv_arx::half2;
using bv_arx::hi_f;
using bv_arx::ld;
using bv_arx::lo_f;
using bv_arx::pack_rn;
using bv_arx::rsqrt_approx;
constexpr int W = bv_arx::W, THREADS = bv_arx::THREADS, VEC = bv_arx::VEC, NV = bv_arx::NV, WARPS = bv_arx::WARPS, TAPS = 4;
constexpr int CONV = W / VEC;
constexpr int ALL = THREADS + CONV;
static_assert(CONV % 32 == 0 && THREADS % 32 == 0, "whole warps");
struct Params {
  uint16_t const* x[5];
  float const* q;
  uint16_t const* w[3];
  uint16_t* out;
  uint16_t* normed;
  int rows;
  float eps, neps;
  uint16_t const* cx;
  int64_t sx;
  uint16_t const* cw;
  uint16_t const* cache;
  int64_t sc0, sc1;
  uint16_t* window;
  int64_t swb, swt, sww;
  int64_t const* indices;
  bool const* mask;
  int64_t const* cu;
  int32_t const* seq;
  uint16_t const* attention;
  uint16_t const* partial;
  uint16_t* g;
  float scale;
};

__device__ __forceinline__ unsigned short rn(float v) {
  return __bfloat16_as_ushort(__float2bfloat16_rn(v));
}

__device__ __forceinline__ float round_bf16(float v) {
  return __bfloat162float(__float2bfloat16_rn(v));
}

__device__ __forceinline__ unsigned pair(float lo, float hi) {
  return unsigned(rn(lo)) | (unsigned(rn(hi)) << 16);
}

__device__ __forceinline__ void zero(unsigned (&v)[4]) {
  v[0] = v[1] = v[2] = v[3] = 0u;
}

__device__ __forceinline__ void ld_early(void const* p, unsigned (&v)[4]) {
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "l"(p));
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
  asm volatile("bar.sync 2, %0;" ::"n"(THREADS) : "memory");
#pragma unroll
  for (int k = 0; k < K; ++k) v[k] = __fadd_rn(__fadd_rn(smem[k][0], smem[k][1]), smem[k][2]);
  asm volatile("bar.sync 2, %0;" ::"n"(THREADS) : "memory");
}

template <int EPI>
__device__ __forceinline__ void conv(Params const& p, int row, int col, uint4* gs) {
  int const seq = p.seq[row];
  int const bos = int(p.cu[seq]);
  int64_t const slot = p.indices[seq];
  bool const in_pool = p.mask[seq];
  bool const has_cache = in_pool && slot > 0;
  unsigned wt[16];
#pragma unroll
  for (int k = 0; k < 4; ++k) ld_early(p.cw + int64_t(col) * TAPS + 8 * k, *reinterpret_cast<unsigned(*)[4]>(wt + 4 * k));
  unsigned st[TAPS - 1][4];
#pragma unroll
  for (int lag = 1; lag < TAPS; ++lag) {
    int const src = row - lag;
    if (src < bos && in_pool)
      ld_early(p.cache + slot * p.sc0 + int64_t(src - bos + TAPS - 1) * p.sc1 + col, st[lag - 1]);
    else
      zero(st[lag - 1]);
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;");
  int64_t const rw = int64_t(row) * W;
  unsigned xr[TAPS][4];
#pragma unroll
  for (int lag = 0; lag < TAPS; ++lag) ld(p.cx + int64_t(max(row - lag, 0)) * p.sx + col, xr[lag]);
  unsigned ra[4], rp[4];
  if constexpr (EPI != 0) ld(p.attention + rw + col, ra);
  if constexpr (EPI == 1) ld(p.partial + rw + col, rp);
  unsigned gq[4];
#pragma unroll
  for (int h = 0; h < 4; ++h) {
    float gv[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      int const i = 2 * h + e;
      float const current = half(xr[0], i);
      float acc = 0.0f;
#pragma unroll
      for (int tap = 0; tap < TAPS; ++tap) {
        int const lag = TAPS - 1 - tap;
        float value;
        if (lag == 0)
          value = current;
        else if (row - lag < bos)
          value = has_cache ? half(st[lag - 1], i) : 0.0f;
        else
          value = half(xr[lag], i);
        int const k = 4 * i + tap;
        float const wf = (k & 1) ? hi_f(wt[k >> 1]) : lo_f(wt[k >> 1]);
        acc = __fmaf_rn(value, wf, tap == 0 ? 0.0f : acc);
      }
      acc = __fadd_rn(acc, current);
      acc = __fmul_rn(acc, p.scale);
      if constexpr (EPI == 0)
        gv[e] = acc;
      else if constexpr (EPI == 1)
        gv[e] = __fadd_rn(__fadd_rn(__fadd_rn(0.0f, half(rp, i)), half(ra, i)), round_bf16(acc));
      else
        gv[e] = __fadd_rn(half(ra, i), round_bf16(acc));
    }
    gq[h] = pair(gv[0], gv[1]);
  }
  uint4 const g4 = make_uint4(gq[0], gq[1], gq[2], gq[3]);
  gs[col / VEC] = g4;
  asm volatile("bar.arrive 1, %0;" ::"n"(ALL) : "memory");
  *reinterpret_cast<uint4*>(p.g + rw + col) = g4;
  if (!in_pool) return;
#pragma unroll
  for (int lag = 0; lag < TAPS - 1; ++lag) {
    bool const from_x = row - lag >= bos;
    unsigned raw[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      if (lag > 0 && !from_x && !has_cache)
        raw[h] = st[lag > 0 ? lag - 1 : 0][h];
      else if (lag > 0 && !from_x)
        raw[h] = pair(half(st[lag > 0 ? lag - 1 : 0], 2 * h), half(st[lag > 0 ? lag - 1 : 0], 2 * h + 1));
      else
        raw[h] = pair(half(xr[lag], 2 * h), half(xr[lag], 2 * h + 1));
    }
    *reinterpret_cast<uint4*>(p.window + seq * p.swb + int64_t(row - bos) * p.swt + (TAPS - 2 - lag) * p.sww + col) = make_uint4(raw[0], raw[1], raw[2], raw[3]);
  }
}

template <int N, int NQ, bool ADD, int MODE, int REP, int EPI>
__global__ void __launch_bounds__(ALL, 1) kernel(Params const p) {
  constexpr int GN = N * (N + 1) / 2, K = GN + N * NQ;
  constexpr bool FP32 = MODE != 0;
  constexpr int LOADED = ADD ? N : N - 1;
  __shared__ float sums[K][WARPS];
  __shared__ uint4 gs[CONV];
  int const row = blockIdx.x;
  if (threadIdx.x >= THREADS) {
    conv<EPI>(p, row, (threadIdx.x - THREADS) * VEC, gs);
    return;
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;");
  int const tid = threadIdx.x;
  int64_t const rw = int64_t(row) * W;
  unsigned x[N][NV][4], add[ADD ? NV : 1][4];
#pragma unroll
  for (int n = 0; n < LOADED; ++n)
#pragma unroll
    for (int v = 0; v < NV; ++v) ld(p.x[n] + rw + (v * THREADS + tid) * VEC, x[n][v]);
  auto take_g = [&]() {
    asm volatile("bar.sync 1, %0;" ::"n"(ALL) : "memory");
#pragma unroll
    for (int v = 0; v < NV; ++v) {
      uint4 const g4 = gs[v * THREADS + tid];
      if constexpr (ADD)
        add[v][0] = g4.x, add[v][1] = g4.y, add[v][2] = g4.z, add[v][3] = g4.w;
      else
        x[N - 1][v][0] = g4.x, x[N - 1][v][1] = g4.y, x[N - 1][v][2] = g4.z, x[N - 1][v][3] = g4.w;
    }
  };
  auto val = [&](int n, int v, int i) {
    float f = half(x[n][v], i);
    if constexpr (ADD)
      if (n == N - 1) f = __fadd_rn(f, half(add[v], i));
    return f;
  };
  auto val2 = [&](int n, int v, int i) {
    float f = half2(x[n][v], i);
    if constexpr (ADD)
      if (n == N - 1) f = __fadd_rn(f, half2(add[v], i));
    return f;
  };
  float s[K];
#pragma unroll
  for (int k = 0; k < K; ++k) s[k] = 0.f;
  auto queries = [&](int v, float (&qv)[NQ][VEC]) {
#pragma unroll
    for (int j = 0; j < NQ; ++j) {
      float const* qp = p.q + j * W + (v * THREADS + tid) * VEC;
      float4 const a = __ldg(reinterpret_cast<float4 const*>(qp)), b = __ldg(reinterpret_cast<float4 const*>(qp + 4));
      qv[j][0] = a.x, qv[j][1] = a.y, qv[j][2] = a.z, qv[j][3] = a.w, qv[j][4] = b.x, qv[j][5] = b.y, qv[j][6] = b.z, qv[j][7] = b.w;
    }
  };
#pragma unroll
  for (int v = 0; v < NV; ++v) {
    float qv[NQ][VEC];
    queries(v, qv);
#pragma unroll
    for (int i = 0; i < VEC; ++i) {
      float f[N];
#pragma unroll
      for (int n = 0; n < N - 1; ++n) f[n] = val(n, v, i);
#pragma unroll
      for (int n = 0; n < N - 1; ++n) {
#pragma unroll
        for (int m = 0; m <= n; ++m) s[gi(n, m)] = __fmaf_rn(f[n], f[m], s[gi(n, m)]);
#pragma unroll
        for (int j = 0; j < NQ; ++j) s[GN + n * NQ + j] = __fmaf_rn(qv[j][i], f[n], s[GN + n * NQ + j]);
      }
    }
  }
  take_g();
#pragma unroll
  for (int v = 0; v < NV; ++v) {
    float qv[NQ][VEC];
    queries(v, qv);
#pragma unroll
    for (int i = 0; i < VEC; ++i) {
      float f[N];
#pragma unroll
      for (int n = 0; n < N; ++n) f[n] = val(n, v, i);
      constexpr int n = N - 1;
#pragma unroll
      for (int m = 0; m <= n; ++m) s[gi(n, m)] = __fmaf_rn(f[n], f[m], s[gi(n, m)]);
#pragma unroll
      for (int j = 0; j < NQ; ++j) s[GN + n * NQ + j] = __fmaf_rn(qv[j][i], f[n], s[GN + n * NQ + j]);
    }
  }
  reduce<K>(s, sums);
  float coef[NQ][N], rs[NQ];
  {
    float const* t = s;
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
        coef[j][n] = __fmul_rn(e, r[n]);
      }
      float const inv = __fdiv_rn(1.0f, total);
      float yy = 0.f;
#pragma unroll
      for (int n = 0; n < N; ++n) {
        coef[j][n] = __fmul_rn(coef[j][n], inv);
        float cross = 0.f;
#pragma unroll
        for (int m = 0; m < n; ++m) cross = __fmaf_rn(__fmul_rn(2.0f, coef[j][m]), t[gi(n, m)], cross);
        yy = __fmaf_rn(coef[j][n], __fmaf_rn(coef[j][n], t[gi(n, n)], cross), yy);
      }
      rs[j] = rsqrt_approx(__fmaf_rn(fmaxf(yy, 0.f), 1.0f / W, p.neps));
      if constexpr (!FP32)
#pragma unroll
        for (int n = 0; n < N; ++n) coef[j][n] = __fmul_rn(coef[j][n], rs[j]);
    }
  }
#pragma unroll
  for (int v = 0; v < NV; ++v)
#pragma unroll
    for (int j = 0; j < NQ; ++j) {
      unsigned wv[4];
      if constexpr (!FP32) ld(p.w[j] + (v * THREADS + tid) * VEC, wv);
      int64_t const at = (int64_t(j) * p.rows + row) * W + (v * THREADS + tid) * VEC;
      float y[VEC];
#pragma unroll
      for (int i = 0; i < VEC; ++i) {
        y[i] = __fmul_rn(coef[j][0], val2(0, v, i));
#pragma unroll
        for (int n = 1; n < N; ++n) y[i] = __fmaf_rn(coef[j][n], val2(n, v, i), y[i]);
      }
      if constexpr (FP32) {
        float* o = reinterpret_cast<float*>(p.out) + at;
        *reinterpret_cast<float4*>(o) = make_float4(y[0], y[1], y[2], y[3]);
        *reinterpret_cast<float4*>(o + 4) = make_float4(y[4], y[5], y[6], y[7]);
        unsigned z[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) z[i] = pack_rn(__fmul_rn(y[2 * i], rs[j]), __fmul_rn(y[2 * i + 1], rs[j]));
#pragma unroll
        for (int c = 0; c < REP; ++c)
          *reinterpret_cast<uint4*>(p.normed + (int64_t(j + c) * p.rows + row) * (2 * W) + (v * THREADS + tid) * VEC) = make_uint4(z[0], z[1], z[2], z[3]);
      } else {
        unsigned o[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) o[i] = pack_rn(__fmul_rn(y[2 * i], lo_f(wv[i])), __fmul_rn(y[2 * i + 1], hi_f(wv[i])));
        *reinterpret_cast<uint4*>(p.out + at) = make_uint4(o[0], o[1], o[2], o[3]);
      }
    }
}

template <int N, int NQ, bool ADD, int MODE, int REP, int EPI>
void run(tvm::ffi::TensorView cx, int64_t x0, int64_t x1, int64_t x2, int64_t x3, int64_t x4, int64_t q, int64_t w0, int64_t w1, int64_t w2, int64_t out, int64_t normed, int64_t rows, double eps, double neps,
         int64_t sx, int64_t cw, int64_t cache, int64_t sc0, int64_t sc1, int64_t window, int64_t swb, int64_t swt, int64_t sww, int64_t indices, int64_t mask, int64_t cu, int64_t seq, int64_t attention,
         int64_t partial, int64_t g, double scale) {
  static_assert(MODE == 0 || MODE == 2, "MODE 0 (normalized rows) or 2 (rows + their normalized BF16 halves)");
  auto in = [](int64_t a) { return reinterpret_cast<uint16_t const*>(a); };
  Params p{{in(x0), in(x1), in(x2), in(x3), in(x4)}, reinterpret_cast<float const*>(q), {in(w0), in(w1), in(w2)}, reinterpret_cast<uint16_t*>(out), reinterpret_cast<uint16_t*>(normed), int(rows), float(eps), float(neps),
           static_cast<uint16_t const*>(cx.data_ptr()), sx, in(cw), in(cache), sc0, sc1, reinterpret_cast<uint16_t*>(window), swb, swt, sww, reinterpret_cast<int64_t const*>(indices),
           reinterpret_cast<bool const*>(mask), reinterpret_cast<int64_t const*>(cu), reinterpret_cast<int32_t const*>(seq), in(attention), in(partial), reinterpret_cast<uint16_t*>(g), float(scale)};
  host::LaunchKernel(dim3(static_cast<uint32_t>(rows)), ALL, cx.device()).enable_pdl(true)(kernel<N, NQ, ADD, MODE, REP, EPI>, p);
}
}
