// MN (stack-k11 prefill agent, 2026-12-04): a later loop pass's message-controller mix (a6.py _a6_mix / _a6_mix3, the
// A6 path from 1,536 rows) and the RMS norm that reads it (stock's CuTe RMSNorm: attn_norm, the q / k / v norms or
// mlp_norm) in one launch. A CTA computes 16 rows of one controller over all 2,304 columns into shared memory and
// normalizes them there, so the FP32 mixed rows never reach memory and the norm launches go (our F7a design).
// Bits are the two kernels', operation for operation:
// - hidden = cvt.rn.bf16 of add.rn(add.rn(+0, P_dest[s]) chained over the splits, P_message): a6._hidden's order;
// - gain / forget = four chained mma.sync.m16n8k16.row.col.f32.bf16.bf16.f32 from C = +0, rank steps 0..3 ascending
//   (Triton's MMAv2 lowering of tl.dot(hidden, weights)); every output element is a function of its row's hidden, its
//   column's weights and the instruction, so this tiling changes no bit;
// - message = c0 x0 + c1 x1 contracted the way the king's compiled kernel contracts it, which is a compile artifact
//   that differs between registers of its fragment (local Triton 3.6: fma.rn(c1, x1, mul.rn(c0, x0)) at even columns,
//   fma.rn(c0, x0, mul.rn(c1, x1)) at odd ones): the host passes a table with one bit per element class (row & 31,
//   column & 63) and controller, calibrated at boot against the king's own kernel (bv_core/mn.py);
// - _blend as the king's PTX has it: rf = rsqrt.approx.ftz(add.rn(ex2.approx.ftz(mul.rn(forget, 2 / ln 2)), 1)), rg the
//   same from gain, t = fma.rn(dest, mul.rn(rf, rf), -mul.rn(message, mul.rn(rg, rg))), out = fma.rn(t, 2, message);
// - the norm (stock's CuTe RMSNorm on FP32 rows of 2,304, as F7a transcribed and checked it): lane L chains columns
//   128k + 4L + v (k, v ascending) by fma.rn from +0, butterfly add.rn 16..1, rstd = rsqrt.approx(add.rn(eps,
//   div.rn(sum, 2304))), y = cvt.rn.bf16(mul.rn(mul.rn(x, rstd), weight)).
// Every float operation is one inline PTX instruction, so no compiler flag flushes or contracts any of them.
// CHECK = true stores the FP32 mixed rows instead (boot calibration of the table and the bit checks).
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>

namespace sglang::bv_mn {

constexpr int W = 2304;            // hidden width
constexpr int R = 64;              // controller rank
constexpr int M = 16;              // rows a CTA: one m16 tile
constexpr int NT = 64;             // columns a pipeline stage; warp w takes columns 8w .. 8w + 7 of it
constexpr int TILES = W / NT;      // 36
constexpr int THREADS = 256;
constexpr int STAGES = 3;
constexpr int XS = W + 8;          // FP32 stride of a mixed row in smem
constexpr int TS = NT + 8;         // FP32 stride of a dest tile row
constexpr int BS = NT + 8;         // BF16 stride of a bank tile row
constexpr int CLASS_WORDS = 32 * 64 / 32;  // table words a controller: one bit per (row & 31, column & 63)
static_assert(W % NT == 0 && W % 128 == 0 && NT == 8 * (THREADS / 32) && M * (NT / 4) == THREADS, "tiling");

struct Params {
  const float* partials;     // (num, 2, splits, tokens, R) FP32: a6.buffers' P (dest half 0, message half 1)
  const uint16_t* gain;      // (num, W, R) BF16
  const uint16_t* forget;
  const float* dest;         // controller c's rows at dest + c * dest_stride (0: one destination for all)
  long long dest_stride;
  const uint16_t* bank0;     // the loop bank's two BF16 rows of W
  const uint16_t* bank1;
  const float* coef;         // (num, tokens, 2) FP32: a6.side's per-row coefficients
  const uint16_t* weight[3]; // controller c's norm weight (W) BF16
  const uint32_t* table;     // (num, CLASS_WORDS): bit 1 = fma.rn(c0, x0, mul.rn(c1, x1)), 0 = fma.rn(c1, x1, mul.rn(c0, x0))
  void* out;                 // BF16 rows out + c * out_stride (CHECK: FP32 rows)
  long long out_stride;
  int tokens, splits;
  float eps;
};

struct Stage {
  uint16_t g[NT * R];        // a tile's 64 gain rows (column n: R ranks), 16-byte chunks XOR-swizzled by n & 7
  uint16_t f[NT * R];
  float dest[M * TS];
  uint16_t bank[2 * M * BS]; // the two bank rows' tile
};

struct Smem {
  float x[M * XS];           // the CTA's 16 mixed FP32 rows
  uint16_t hid[M * R];       // hidden (BF16), swizzled like the weights
  uint32_t table[CLASS_WORDS];
  Stage stage[STAGES];
};
static_assert(sizeof(Smem) <= 232448, "one CTA an SM");

__device__ __forceinline__ float fma_rn(float a, float b, float c) {
  float r;
  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
  return r;
}
__device__ __forceinline__ float mul_rn(float a, float b) {
  float r;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float add_rn(float a, float b) {
  float r;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float neg(float a) {
  float r;
  asm("neg.f32 %0, %1;" : "=f"(r) : "f"(a));
  return r;
}
__device__ __forceinline__ float div_rn(float a, float b) {
  float r;
  asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float rsqrt_approx(float a) {
  float r;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(a));
  return r;
}
__device__ __forceinline__ float rsqrt_ftz(float a) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
  return r;
}
__device__ __forceinline__ float ex2_ftz(float a) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
  return r;
}
// a6._blend: message + 2 ((rf rf) dest - (rg rg) message), rf / rg = rsqrt(exp2(x 2 / ln 2) + 1)
__device__ __forceinline__ float blend(float d, float m, float f, float g) {
  const float rf = rsqrt_ftz(add_rn(ex2_ftz(mul_rn(f, __uint_as_float(0x4038AA3Bu))), 1.0f));
  const float rg = rsqrt_ftz(add_rn(ex2_ftz(mul_rn(g, __uint_as_float(0x4038AA3Bu))), 1.0f));
  const float t = fma_rn(d, mul_rn(rf, rf), neg(mul_rn(m, mul_rn(rg, rg))));
  return fma_rn(t, 2.0f, m);
}
__device__ __forceinline__ float message(float c0, float x0, float c1, float x1, bool form) {
  return form ? fma_rn(c0, x0, mul_rn(c1, x1)) : fma_rn(c1, x1, mul_rn(c0, x0));
}
__device__ __forceinline__ float bf(uint32_t bits16) { return __uint_as_float(bits16 << 16); }  // exact widening
__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = add_rn(v, __shfl_xor_sync(0xffffffffu, v, off));
  return v;
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, uint32_t bytes) {  // bytes 0: zero fill
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wait_groups() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
               "{%0, %1, %2, %3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// byte offset of 16-byte chunk j of row n in a 128-byte-row tile (8 chunks a row), swizzled for ldmatrix
__device__ __forceinline__ uint32_t swz(int n, int j) { return n * 128 + ((j ^ (n & 7)) << 4); }

__device__ __forceinline__ void load_tile(Smem& sm, const Params& p, const uint16_t* gain, const uint16_t* forget,
                                          const float* dest, int row0, int t, int s) {
  Stage& st = sm.stage[s];
  const int tid = threadIdx.x;
#pragma unroll
  for (int i = tid; i < NT * 8; i += THREADS) {  // 64 weight rows x 8 chunks, gain and forget
    const int n = i >> 3, j = i & 7;
    const long long src = static_cast<long long>(t * NT + n) * R + j * 8;
    cp16(smem_u32(st.g) + swz(n, j), gain + src, 16);
    cp16(smem_u32(st.f) + swz(n, j), forget + src, 16);
  }
  const int r = tid >> 4, j = tid & 15;  // 16 rows x 16 chunks of 4 FP32 dest; rows past T zero-filled (Triton's other)
  const bool live = row0 + r < p.tokens;
  cp16(smem_u32(st.dest) + (r * TS + j * 4) * 4, dest + static_cast<long long>(live ? r : 0) * W + t * NT + j * 4, live ? 16 : 0);
  const int b = tid >> 7, br = (tid & 127) >> 3, bj = tid & 7;  // bank row b: 16 rows x 8 chunks of 8 BF16
  const bool ok = row0 + br < p.tokens;
  const uint16_t* bank = (b ? p.bank1 : p.bank0) + static_cast<long long>(row0 + (ok ? br : 0)) * W + t * NT + bj * 8;
  cp16(smem_u32(st.bank) + ((b * M + br) * BS + bj * 8) * 2, bank, ok ? 16 : 0);
}

template <bool CHECK>
__global__ void __launch_bounds__(THREADS, 1) mn_kernel(const __grid_constant__ Params p) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;");
  extern __shared__ __align__(128) unsigned char smem_raw[];
  Smem& sm = *reinterpret_cast<Smem*>(smem_raw);
  const int c = blockIdx.x;  // the controller varies fastest: a row block's controllers read its dest / bank tiles from L2
  const int row0 = blockIdx.y * M;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const uint16_t* gain = p.gain + static_cast<long long>(c) * W * R;
  const uint16_t* forget = p.forget + static_cast<long long>(c) * W * R;
  const float* dest = p.dest + c * p.dest_stride + static_cast<long long>(row0) * W;

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    load_tile(sm, p, gain, forget, dest, row0, s, s);
    commit();
  }
  if (tid < CLASS_WORDS) sm.table[tid] = p.table[c * CLASS_WORDS + tid];
  float c0[2] = {0.0f, 0.0f}, c1[2] = {0.0f, 0.0f};  // rows g, g + 8; rows past T: Triton's masked load, other = 0
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int r = (lane >> 2) + 8 * h;
    if (row0 + r < p.tokens) {
      const float* cf = p.coef + (static_cast<long long>(c) * p.tokens + row0 + r) * 2;
      c0[h] = cf[0], c1[h] = cf[1];
    }
  }
  {  // hidden: thread (row r, ranks 4q .. 4q + 3) = bf16((+0 + P_dest[0] (+ P_dest[s] ...)) + P_message[0])
    const int r = tid >> 4, k = (tid & 15) * 4;
    float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f;
    if (row0 + r < p.tokens) {
      const long long T = p.tokens;
      for (int s = 0; s < p.splits; ++s) {
        const float4 v = *reinterpret_cast<const float4*>(p.partials + (((static_cast<long long>(c) * 2) * p.splits + s) * T + row0 + r) * R + k);
        h0 = add_rn(h0, v.x), h1 = add_rn(h1, v.y), h2 = add_rn(h2, v.z), h3 = add_rn(h3, v.w);
      }
      const float4 u = *reinterpret_cast<const float4*>(p.partials + (((static_cast<long long>(c) * 2 + 1) * p.splits) * T + row0 + r) * R + k);
      h0 = add_rn(h0, u.x), h1 = add_rn(h1, u.y), h2 = add_rn(h2, u.z), h3 = add_rn(h3, u.w);
    }
    const uint32_t addr = smem_u32(sm.hid) + swz(r, k >> 3) + (k & 7) * 2;
    asm volatile("st.shared.v2.b32 [%0], {%1, %2};" ::"r"(addr), "r"(pack2(h0, h1)), "r"(pack2(h2, h3)) : "memory");
  }
  __syncthreads();
  uint32_t a[4][4];  // hidden's A fragments of the four rank steps
#pragma unroll
  for (int s = 0; s < 4; ++s) ldsm_x4(a[s], smem_u32(sm.hid) + swz(lane & 15, 2 * s + (lane >> 4)));
  const int g = lane >> 2, q = lane & 3, col = 8 * warp + 2 * q;

#pragma unroll 1
  for (int t = 0; t < TILES; ++t) {
    wait_groups<STAGES - 2>();
    __syncthreads();  // tile t is visible to every thread; the stage tile t - 1 used is free
    if (t + STAGES - 1 < TILES) load_tile(sm, p, gain, forget, dest, row0, t + STAGES - 1, (t + STAGES - 1) % STAGES);
    commit();
    const Stage& st = sm.stage[t % STAGES];
    float gv[4] = {0.0f, 0.0f, 0.0f, 0.0f}, fv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int h = 0; h < 2; ++h) {  // rank steps 2h, 2h + 1: chunks 4h .. 4h + 3 of this warp's 8 weight rows
      const uint32_t off = swz(8 * warp + (lane & 7), 4 * h + (lane >> 3));
      uint32_t bg[4], bfr[4];
      ldsm_x4(bg, smem_u32(st.g) + off);
      ldsm_x4(bfr, smem_u32(st.f) + off);
      mma(gv, a[2 * h], bg[0], bg[1]);
      mma(gv, a[2 * h + 1], bg[2], bg[3]);
      mma(fv, a[2 * h], bfr[0], bfr[1]);
      mma(fv, a[2 * h + 1], bfr[2], bfr[3]);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {  // rows g, g + 8; columns col, col + 1 (column & 63 == col + j: NT is 64)
      const int r = g + 8 * h;
      const float2 d2 = *reinterpret_cast<const float2*>(st.dest + r * TS + col);
      const uint32_t w0 = *reinterpret_cast<const uint32_t*>(st.bank + r * BS + col);
      const uint32_t w1 = *reinterpret_cast<const uint32_t*>(st.bank + (M + r) * BS + col);
      const int cls = ((row0 + r) & 31) * 64 + col;
      const uint32_t bits = sm.table[cls >> 5] >> (cls & 31);  // col even: bits 0 / 1 are columns col / col + 1
      const float m0 = message(c0[h], bf(w0 & 0xffffu), c1[h], bf(w1 & 0xffffu), bits & 1u);
      const float m1 = message(c0[h], bf(w0 >> 16), c1[h], bf(w1 >> 16), (bits >> 1) & 1u);
      const float o0 = blend(d2.x, m0, fv[2 * h], gv[2 * h]);
      const float o1 = blend(d2.y, m1, fv[2 * h + 1], gv[2 * h + 1]);
      *reinterpret_cast<float2*>(sm.x + r * XS + t * NT + col) = make_float2(o0, o1);
    }
  }
  wait_groups<0>();
  __syncthreads();

#pragma unroll 1
  for (int i = 0; i < M / (THREADS / 32); ++i) {  // warp w: rows w and w + 8
    const int r = warp + 8 * i;
    if (row0 + r >= p.tokens) break;
    const float* xr = sm.x + r * XS;
    if constexpr (CHECK) {
      float* o = reinterpret_cast<float*>(p.out) + c * p.out_stride + static_cast<long long>(row0 + r) * W;
#pragma unroll 6
      for (int k = 0; k < W / 128; ++k) *reinterpret_cast<float4*>(o + k * 128 + 4 * lane) = *reinterpret_cast<const float4*>(xr + k * 128 + 4 * lane);
      continue;
    }
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < W / 128; ++k) {
      const float4 v = *reinterpret_cast<const float4*>(xr + k * 128 + 4 * lane);
      sum = fma_rn(v.x, v.x, sum);
      sum = fma_rn(v.y, v.y, sum);
      sum = fma_rn(v.z, v.z, sum);
      sum = fma_rn(v.w, v.w, sum);
    }
    sum = warp_sum(sum);
    const float rstd = rsqrt_approx(add_rn(p.eps, div_rn(sum, 2304.0f)));
    uint16_t* o = reinterpret_cast<uint16_t*>(p.out) + c * p.out_stride + static_cast<long long>(row0 + r) * W;
    const uint16_t* wt = p.weight[c];
#pragma unroll 6
    for (int k = 0; k < W / 128; ++k) {
      const int e = k * 128 + 4 * lane;
      const float4 v = *reinterpret_cast<const float4*>(xr + e);
      const uint2 wv = __ldg(reinterpret_cast<const uint2*>(wt + e));
      const uint32_t lo = pack2(mul_rn(mul_rn(v.x, rstd), bf(wv.x & 0xffffu)), mul_rn(mul_rn(v.y, rstd), bf(wv.x >> 16)));
      const uint32_t hi = pack2(mul_rn(mul_rn(v.z, rstd), bf(wv.y & 0xffffu)), mul_rn(mul_rn(v.w, rstd), bf(wv.y >> 16)));
      *reinterpret_cast<uint2*>(o + e) = make_uint2(lo, hi);
    }
  }
}

inline bool aligned(int64_t p, int64_t bytes) { return p != 0 && p % bytes == 0; }

// controller c's rows of the mix and its norm (CHECK: the FP32 mixed rows) at out + c * out_stride; strides in elements
template <bool CHECK>
void run(tvm::ffi::TensorView anchor, int64_t partials, int64_t splits, int64_t gain, int64_t forget, int64_t dest, int64_t dest_stride,
         int64_t bank0, int64_t bank1, int64_t coef, int64_t w0, int64_t w1, int64_t w2, int64_t table, int64_t out, int64_t out_stride,
         int64_t tokens, int64_t num, double eps, int64_t pdl) {
  if (tokens < 1 || tokens > (1 << 20) || (tokens + M - 1) / M > 65535 || num < 1 || num > 3 || splits < 1 || splits > 8)
    throw std::runtime_error("bv_mn: tokens / controllers / splits");
  if (!aligned(partials, 16) || !aligned(gain, 16) || !aligned(forget, 16) || !aligned(dest, 16) || !aligned(bank0, 16) || !aligned(bank1, 16) ||
      !aligned(coef, 8) || !aligned(w0, 8) || !aligned(w1, 8) || !aligned(w2, 8) || !aligned(table, 4) || !aligned(out, 16) ||
      dest_stride % 4 || dest_stride < 0 || out_stride % 4 || out_stride < (num > 1 ? tokens * W : 0))
    throw std::runtime_error("bv_mn: an operand or stride is not aligned");
  Params p{};
  p.partials = reinterpret_cast<const float*>(partials);
  p.gain = reinterpret_cast<const uint16_t*>(gain);
  p.forget = reinterpret_cast<const uint16_t*>(forget);
  p.dest = reinterpret_cast<const float*>(dest);
  p.dest_stride = dest_stride;
  p.bank0 = reinterpret_cast<const uint16_t*>(bank0);
  p.bank1 = reinterpret_cast<const uint16_t*>(bank1);
  p.coef = reinterpret_cast<const float*>(coef);
  p.weight[0] = reinterpret_cast<const uint16_t*>(w0);
  p.weight[1] = reinterpret_cast<const uint16_t*>(w1);
  p.weight[2] = reinterpret_cast<const uint16_t*>(w2);
  p.table = reinterpret_cast<const uint32_t*>(table);
  p.out = reinterpret_cast<void*>(out);
  p.out_stride = out_stride;
  p.tokens = static_cast<int>(tokens);
  p.splits = static_cast<int>(splits);
  p.eps = static_cast<float>(eps);
  static const bool set = (cudaFuncSetAttribute(mn_kernel<CHECK>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sizeof(Smem))), true);
  (void)set;
  host::LaunchKernel(dim3(static_cast<uint32_t>(num), static_cast<uint32_t>((tokens + M - 1) / M)), THREADS, anchor.device(), sizeof(Smem))
      .enable_pdl(pdl != 0)(mn_kernel<CHECK>, p);
}

}  // namespace sglang::bv_mn
