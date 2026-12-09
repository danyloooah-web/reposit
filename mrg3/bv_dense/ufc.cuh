// UFC (w11_b, 2026-12-08), own code. ARX's attention-side kernel (bv_core/arx.cuh, MODE 0, no addend: the stock
// attn_res mix of the residual blocks + the layer's RMSNorm, BF16 rows) with one more output: the E4M3 codes and the
// FP32 scales of every 128-column group of the BF16 rows it stores, as F8D's DeepGEMM call reads them
// (codes [rows_pad, 2304] a plane, scales column-major [18, rows_pad] a plane, the layout of
// sglang_per_token_group_quant_fp8(x, 128, column_major_scales=True, scale_tma_aligned=True)).
//
// The BF16 rows are ARX's: the arithmetic below is arx.cuh's MODE-0 path line for line (explicit-rounding intrinsics,
// rsqrt.approx / ex2.approx by asm, the same reduction order). The codes use the arithmetic of sglang's flat
// per-token-group quantizer (sglang_src kernels/jit/csrc/gemm/per_token_group_quant.cuh, QuantTrait::run_packed16,
// FP32-scale branch): amax over the group's 128 BF16 values (exact), floor 1e-10, scale = amax * (1 / 448),
// multiplier = 448 / amax, code = cvt.rn.satfinite.e4m3(bf16 * multiplier). This module is compiled with
// --use_fast_math like that quantizer (get_activation_cuda_cflags), and the division is written as it is written
// there, so the compiler emits the same instruction for it. The boot check (ufc.py) compares every code and scale
// with the quantizer's own output and every BF16 value with ARX's; any difference turns UFC off.
//
// One group = 16 threads x 8 columns: THREADS = 96 covers 768 columns a step (6 groups), the 16 lanes of a group are a
// half-warp, so the group amax is a 4-step xor-shuffle max inside the half-warp (max is exact in any order).
// PTX used: cvt.rn.bf16x2.f32, cvt.rn.satfinite.e4m3x2.f32 (through cuda_fp8.h's __nv_cvt_float2_to_fp8x2),
// rsqrt.approx.f32, ex2.approx.f32, griddepcontrol (PTX ISA 8.x, "Data Movement and Conversion Instructions: cvt",
// "griddepcontrol"); shuffles: CUDA C++ Programming Guide, "Warp Shuffle Functions".
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cstdint>
#include <stdexcept>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace sglang::bv_ufc {

constexpr int W = 2304, THREADS = 96, VEC = 8, NV = W / (THREADS * VEC), WARPS = THREADS / 32;
constexpr int GROUP = 128, GLANES = GROUP / VEC, GROUPS = W / GROUP;
static_assert(NV * THREADS * VEC == W, "tiling");
static_assert(THREADS % GLANES == 0 && 32 % GLANES == 0, "a group is a half-warp");

struct Params {
  uint16_t const* x[5];
  float const* q;
  uint16_t const* w[3];
  uint16_t* out;       // [NQ][rows][W] BF16 (ARX's output)
  uint8_t* codes;      // [NQ][rows_pad][W] E4M3
  float* scales;       // [NQ][GROUPS][rows_pad] FP32 (column-major per plane)
  int64_t cplane, splane;
  int rows, rows_pad, rows_per_cta;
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

// two E4M3 codes (lo in the low byte), the conversion sglang's fp8x2_e4m3_t{float2} makes
__device__ __forceinline__ unsigned e4m3x2(float lo, float hi) {
  return static_cast<unsigned>(__nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3));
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

template <int N, int NQ, int U>
__global__ void __launch_bounds__(THREADS) kernel(Params const p) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;");
  constexpr int GN = N * (N + 1) / 2, K = GN + N * NQ;
  constexpr float kMax = 448.0f;              // DTypeTrait<fp8_e4m3_t>::kFloatMax
  constexpr float kMaxInv = 1.f / kMax;
  __shared__ float sums[U * K][WARPS];
  int const tid = threadIdx.x;
  int const lo = blockIdx.x * p.rows_per_cta, hi = min(lo + p.rows_per_cta, p.rows);
  for (int r0 = lo; r0 < hi; r0 += U) {
    unsigned x[U][N][NV][4];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      int64_t const row = int64_t(min(r0 + u, hi - 1)) * W;
#pragma unroll
      for (int n = 0; n < N; ++n)
#pragma unroll
        for (int v = 0; v < NV; ++v) ld(p.x[n] + row + (v * THREADS + tid) * VEC, x[u][n][v]);
    }
    auto val = [&](int u, int n, int v, int i) { return half(x[u][n][v], i); };
    auto val2 = [&](int u, int n, int v, int i) { return half2(x[u][n][v], i); };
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
#pragma unroll
        for (int n = 0; n < N; ++n) coef[u][j][n] = __fmul_rn(coef[u][j][n], rs[u][j]);
      }
    }
#pragma unroll
    for (int v = 0; v < NV; ++v)
#pragma unroll
      for (int j = 0; j < NQ; ++j) {
        unsigned wv[4];
        ld(p.w[j] + (v * THREADS + tid) * VEC, wv);
#pragma unroll
        for (int u = 0; u < U; ++u) {
          bool const live = r0 + u < hi;   // the same for every thread of the block (shuffles below stay full-warp)
          int const col = (v * THREADS + tid) * VEC;
          int64_t const at = (int64_t(j) * p.rows + r0 + u) * W + col;
          float y[VEC];
#pragma unroll
          for (int i = 0; i < VEC; ++i) {
            y[i] = __fmul_rn(coef[u][j][0], val2(u, 0, v, i));
#pragma unroll
            for (int n = 1; n < N; ++n) y[i] = __fmaf_rn(coef[u][j][n], val2(u, n, v, i), y[i]);
          }
          if (!live) continue;
          unsigned o[4];
#pragma unroll
          for (int i = 0; i < 4; ++i) o[i] = pack_rn(__fmul_rn(y[2 * i], lo_f(wv[i])), __fmul_rn(y[2 * i + 1], hi_f(wv[i])));
          *reinterpret_cast<uint4*>(p.out + at) = make_uint4(o[0], o[1], o[2], o[3]);
          // UFC: the group's codes and scale, from the BF16 values just stored (the quantizer's arithmetic)
          float f[VEC];
#pragma unroll
          for (int i = 0; i < 4; ++i) f[2 * i] = lo_f(o[i]), f[2 * i + 1] = hi_f(o[i]);
          float m = fabsf(f[0]);
#pragma unroll
          for (int i = 1; i < VEC; ++i) m = fmaxf(m, fabsf(f[i]));
#pragma unroll
          for (int off = GLANES / 2; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
          float const amax = fmaxf(m, 1e-10f);
          float const raw_scale = amax * kMaxInv;     // the dequant scale the GEMM reads
          float const quant_scale = kMax / amax;      // written as the quantizer writes it (same flags, same instruction)
          unsigned const c0 = e4m3x2(f[0] * quant_scale, f[1] * quant_scale) | (e4m3x2(f[2] * quant_scale, f[3] * quant_scale) << 16);
          unsigned const c1 = e4m3x2(f[4] * quant_scale, f[5] * quant_scale) | (e4m3x2(f[6] * quant_scale, f[7] * quant_scale) << 16);
          *reinterpret_cast<uint2*>(p.codes + j * p.cplane + int64_t(r0 + u) * W + col) = make_uint2(c0, c1);
          if ((tid & (GLANES - 1)) == 0) p.scales[j * p.splane + int64_t(col / GROUP) * p.rows_pad + r0 + u] = raw_scale;
        }
      }
  }
}

template <int N, int NQ, int U>
void run(tvm::ffi::TensorView x0, int64_t x1, int64_t x2, int64_t x3, int64_t x4, int64_t q, int64_t w0, int64_t w1, int64_t w2, int64_t out,
         int64_t codes, int64_t scales, int64_t rows, int64_t rows_pad, int64_t rows_per_cta, double eps, double neps) {
  if (rows < 1 || rows > rows_pad || rows_pad > 65536 || rows_pad % 4 || rows_per_cta < 1 || !out || !codes || !scales || out % 16 || codes % 16 || scales % 16 || q % 16)
    throw std::runtime_error("bv_ufc: operands");
  auto in = [](int64_t a) { return reinterpret_cast<uint16_t const*>(a); };
  Params p{{static_cast<uint16_t const*>(x0.data_ptr()), in(x1), in(x2), in(x3), in(x4)}, reinterpret_cast<float const*>(q), {in(w0), in(w1), in(w2)},
           reinterpret_cast<uint16_t*>(out), reinterpret_cast<uint8_t*>(codes), reinterpret_cast<float*>(scales), int64_t(rows_pad) * W,
           int64_t(GROUPS) * rows_pad, int(rows), int(rows_pad), int(rows_per_cta), float(eps), float(neps)};
  host::LaunchKernel(dim3(static_cast<uint32_t>((rows + rows_per_cta - 1) / rows_per_cta)), THREADS, x0.device()).enable_pdl(true)(kernel<N, NQ, U>, p);
}
}  // namespace sglang::bv_ufc
