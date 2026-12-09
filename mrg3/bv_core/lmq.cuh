#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>

// LMQ (r4lmt): the decode LM head shard with INT8 weights (per vocab row scale), FP16 activations, fp32 logits.
// Weights: uint8 = round(W / s) + 128, s = max |W[v, :]| / 127, columns permuted inside every 64-column chunk so that one
// 16-byte load gives a thread its wgmma A fragments for the chunk's four k16 steps (position 16 t4 + 4 kk + j holds column
// 16 kk + {2 t4, 2 t4 + 1, 8 + 2 t4, 9 + 2 t4}[j]). Swap-AB: D (vocab x rows) = W (A, registers, uint8 -> f16 exactly by
// the 0x64xx magic) . h^T (B, smem, K-major f16); logits[r, v] = softcap(s_v x D[v, r]), vocab >= pad_start -> -inf,
// written to the local and the peer buffer (the record's LHP push contract).
namespace sglang::bv_lmq {
#define DEV static __device__ __forceinline__

#ifndef LMQ_MT
#define LMQ_MT 2
#endif
#ifndef LMQ_WS
#define LMQ_WS 3
#endif
#ifndef LMQ_HS
#define LMQ_HS 4
#endif
#ifndef FAST_CAP
#define FAST_CAP 1
#endif
constexpr int K = 2304, KCH = K / 64, MT = LMQ_MT, NV = 64 * MT;  // vocab rows a warpgroup tile (MT m64 tiles)
constexpr int W_BYTES = NV * 128, H_BYTES = 2 * 64 * 128, WS = LMQ_WS, HS = LMQ_HS, KC2 = K / 128;  // stages hold 128 K columns
constexpr int H_OFF = 2 * WS * W_BYTES, BAR_OFF = H_OFF + HS * H_BYTES;
constexpr int SROW = 20;  // per-warp staging row: 16 vocab + 4
constexpr uint64_t kTimeoutNs = 120ull * 1000 * 1000 * 1000;

DEV uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
DEV void mbar_init(uint64_t* b, uint32_t n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(b)), "r"(n) : "memory"); }
DEV void mbar_expect_tx(uint64_t* b, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(b)), "r"(bytes) : "memory"); }
DEV void mbar_arrive_if(uint64_t* b, bool pred) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %1, 0;\n@p mbarrier.arrive.shared::cta.b64 _, [%0];\n}" ::"r"(smem_u32(b)), "r"(static_cast<uint32_t>(pred)) : "memory");
}
DEV void mbar_wait(uint64_t* b, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}" ::"r"(smem_u32(b)), "r"(parity) : "memory");
}
DEV void tma_2d(void* dst, const CUtensorMap* map, int x, int y, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               ::"r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(x), "r"(y) : "memory");
}
DEV void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
template <int N> DEV void fence_acc(float (&d)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i])::"memory");
}
DEV uint64_t desc_of(const void* p) { return (static_cast<uint64_t>((smem_u32(p) & 0x3FFFF) >> 4)) | (1ull << 16) | (64ull << 32) | (1ull << 62); }
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
DEV uint32_t hsub2(uint32_t a, uint32_t b) { uint32_t d; asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
// bytes b0 b1 b2 b3 (each x + 128) -> f16x2 (x0, x1) and (x2, x3), exact
DEV void u8x4_to_f16(uint32_t w, uint32_t& lo, uint32_t& hi) {
  lo = hsub2(prmt(w, 0x64646464u, 0x5150u), 0x64806480u);
  hi = hsub2(prmt(w, 0x64646464u, 0x5352u), 0x64806480u);
}

#define LQ_ACC8(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3]), "+f"(d[i + 4]), "+f"(d[i + 5]), "+f"(d[i + 6]), "+f"(d[i + 7])
// d (64 vocab x 64 rows, fp32) += A (64 x 16 f16, registers) . B (64 rows x 16 f16, smem, K-major)
DEV void wgmma_rs(float (&d)[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t b, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
               "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
               : LQ_ACC8(0), LQ_ACC8(8), LQ_ACC8(16), LQ_ACC8(24) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b), "r"(scale_d));
}
#undef LQ_ACC8

DEV float softcap_fast(float x, float cap) { float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(__fdividef(x, cap))); return cap * t; }
DEV float softcap_exact(float x, float cap) {
  float out;
  asm("{\n"
      ".reg .f32 y, a, y2, q, tp, e, sm, r, u, tx, t;\n"
      ".reg .b32 sgn, ub;\n"
      ".reg .pred ps, pg;\n"
      "div.full.f32 y, %1, %2;\n"
      "abs.ftz.f32 a, y;\n"
      "setp.ltu.f32 ps, a, 0f3F19999A;\n"
      "mul.rn.f32 y2, y, y;\n"
      "fma.rn.ftz.f32 q, 0f3C80F082, y2, 0fBD563CAE;\n"
      "fma.rn.ftz.f32 q, q, y2, 0f3E085941;\n"
      "fma.rn.ftz.f32 q, q, y2, 0fBEAAA9ED;\n"
      "fma.rn.ftz.f32 q, q, y2, 0f00000000;\n"
      "fma.rn.ftz.f32 tp, q, y, y;\n"
      "mul.rn.f32 e, a, 0f4038AA3B;\n"
      "ex2.approx.ftz.f32 e, e;\n"
      "add.rn.f32 sm, e, 0f3F800000;\n"
      "rcp.approx.ftz.f32 r, sm;\n"
      "fma.rn.ftz.f32 u, r, 0fC0000000, 0f3F800000;\n"
      "setp.ge.f32 pg, a, 0f41102CB4;\n"
      "selp.f32 u, 0f3F800000, u, pg;\n"
      "mov.b32 ub, u;\n"
      "mov.b32 sgn, y;\n"
      "and.b32 sgn, sgn, -2147483648;\n"
      "or.b32 ub, ub, sgn;\n"
      "mov.b32 tx, ub;\n"
      "selp.f32 t, tp, tx, ps;\n"
      "mul.rn.f32 %0, %2, t;\n"
      "}\n"
      : "=f"(out) : "f"(x), "f"(cap));
  return out;
}

struct Params {
  const float* scale;
  float* out_local;
  float* out_peer;
  unsigned int* peer_counter;
  unsigned int* local_counter;
  unsigned int* epoch;
  float cap;
  int T, Vr, col0, ld, ntiles, pad_start, sync, bf16_out;
};

__global__ void __launch_bounds__(384, 1) lmq_kernel(const __grid_constant__ CUtensorMap map_w, const __grid_constant__ CUtensorMap map_h, const Params p) {
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* base = reinterpret_cast<unsigned char*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  uint64_t* wfull = reinterpret_cast<uint64_t*>(base + BAR_OFF);
  uint64_t* wempty = wfull + 2 * WS;
  uint64_t* hfull = wempty + 2 * WS;
  uint64_t* hempty = hfull + HS;
  float* stage_rows = reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(hempty + HS) + 15) & ~uintptr_t(15));  // 8 warps x [64 rows][SROW] fp32
  const int tid = threadIdx.x, wg = tid / 128, wtid = tid % 128;
  unsigned int epoch0 = 0;
  if (tid == 0) {
    if (p.sync) epoch0 = *reinterpret_cast<volatile unsigned int*>(p.epoch);
    for (int s = 0; s < 2 * WS; ++s) { mbar_init(&wfull[s], 1); mbar_init(&wempty[s], 4); }
    for (int s = 0; s < HS; ++s) { mbar_init(&hfull[s], 1); mbar_init(&hempty[s], 8); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (wg == 2) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
    if (wtid % 32 == 0 && wtid < 64) {  // warp 0 / 1: W ring of consumer warpgroup 0 / 1
      const int r = wtid / 32;
      uint32_t c = 0;
      for (int tile = blockIdx.x + r * gridDim.x; tile < p.ntiles; tile += 2 * gridDim.x) {
        for (int kc = 0; kc < KC2; ++kc, ++c) {
          const int s = r * WS + c % WS;
          mbar_wait(&wempty[s], ((c / WS) & 1) ^ 1);
          mbar_expect_tx(&wfull[s], W_BYTES);
          tma_2d(base + s * W_BYTES, &map_w, kc * 128, tile * NV, &wfull[s]);
        }
      }
    } else if (wtid == 64) {  // warp 2: the h ring both consumer warpgroups read (they walk K in lockstep)
      uint32_t c = 0;
      for (int pair = blockIdx.x; pair < p.ntiles; pair += 2 * gridDim.x) {
        for (int kc = 0; kc < KC2; ++kc, ++c) {
          const int s = c % HS;
          mbar_wait(&hempty[s], ((c / HS) & 1) ^ 1);
          mbar_expect_tx(&hfull[s], H_BYTES);
          tma_2d(base + H_OFF + s * H_BYTES, &map_h, kc * 128, 0, &hfull[s]);
          tma_2d(base + H_OFF + s * H_BYTES + H_BYTES / 2, &map_h, kc * 128 + 64, 0, &hfull[s]);
        }
      }
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
    const int warp = wtid / 32, l = wtid % 32, g = l / 4, t4 = l % 4;
    float* mine = stage_rows + (wg * 4 + warp) * 64 * SROW;
    uint32_t itc = 0, wtc = 0;  // h chunks (shared ring), this warpgroup's W chunks
    for (int pair = blockIdx.x; pair < p.ntiles; pair += 2 * gridDim.x) {
      const int tile = pair + wg * gridDim.x;
      if (tile >= p.ntiles) {  // no tile for this warpgroup in the last pair: still release the shared h stages
        for (int kc = 0; kc < KC2; ++kc, ++itc) {
          mbar_wait(&hfull[itc % HS], (itc / HS) & 1);
          mbar_arrive_if(&hempty[itc % HS], l == 0);
        }
        continue;
      }
      float d[MT][32];
      // A fragments of a chunk (MT m64 tiles x four k16 steps x 4 regs), double-buffered: chunk kc + 1 is converted while
      // chunk kc's wgmmas run; a buffer is rewritten only after wait_group<1> retired the chunk that read it
      uint32_t A0[16 * MT], A1[16 * MT];
      // W stage c (128 K columns of NV rows) and h stage c (two 64-column boxes) serve half-chunks 2c, 2c + 1
      auto load_convert = [&](uint32_t (&A)[16 * MT], uint32_t c, int half) {
        const int ws = wg * WS + c % WS;
        mbar_wait(&wfull[ws], (c / WS) & 1);
        const unsigned char* st = base + ws * W_BYTES + 64 * half;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const uint4 wa = *reinterpret_cast<const uint4*>(st + (64 * mt + 16 * warp + g) * 128 + 16 * t4);
          const uint4 wb = *reinterpret_cast<const uint4*>(st + (64 * mt + 16 * warp + g + 8) * 128 + 16 * t4);
          const uint32_t ra[4] = {wa.x, wa.y, wa.z, wa.w}, rb[4] = {wb.x, wb.y, wb.z, wb.w};
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            u8x4_to_f16(ra[kk], A[16 * mt + 4 * kk + 0], A[16 * mt + 4 * kk + 2]);
            u8x4_to_f16(rb[kk], A[16 * mt + 4 * kk + 1], A[16 * mt + 4 * kk + 3]);
          }
        }
        if (half) {  // both halves of the W slot are in registers: free it
          // w8_c: the slot was read with generic loads and the producer refills it with a TMA write (async proxy). A
          // generic-read -> async-write reuse needs a proxy fence before the release (PTX ISA, memory consistency model:
          // proxies); without it SYNCS.ARRIVE issues with the slot's LD.E.128 still in flight and, behind a slow store
          // queue (the peer push), the refill lands first: whole vocab rows wrong at the top of a 128-row tile.
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          __syncwarp();
          mbar_arrive_if(&wempty[ws], l == 0);
        }
      };
      auto keep = [&](uint32_t (&A)[16 * MT]) {
#pragma unroll
        for (int i = 0; i < 16 * MT; ++i) asm volatile("" : "+r"(A[i])::"memory");
      };
      auto issue = [&](uint32_t (&A)[16 * MT], uint32_t c, int half, int hc) {
        const int hs = c % HS;
        mbar_wait(&hfull[hs], (c / HS) & 1);
        const uint64_t db = desc_of(base + H_OFF + hs * H_BYTES + half * (H_BYTES / 2));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) fence_acc(d[mt]);
        keep(A);
        wgmma_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
#pragma unroll
          for (int mt = 0; mt < MT; ++mt)
            wgmma_rs(d[mt], A[16 * mt + 4 * kk + 0], A[16 * mt + 4 * kk + 1], A[16 * mt + 4 * kk + 2], A[16 * mt + 4 * kk + 3], db + 2 * kk, (hc | kk) != 0);
        wgmma_commit();
      };
      const uint32_t it0 = itc, w0 = wtc;
      auto release_h = [&](uint32_t c) { mbar_arrive_if(&hempty[c % HS], l == 0); };
      load_convert(A0, w0, 0);
      for (int hc = 0; hc < KCH; hc += 2) {
        const uint32_t c = hc / 2;
        issue(A0, it0 + c, 0, hc);
        if (hc > 0) {
          wgmma_wait<1>();
          keep(A1);
          release_h(it0 + c - 1);  // half-chunk hc - 1 (the second half of h stage c - 1) retired
        }
        load_convert(A1, w0 + c, 1);
        issue(A1, it0 + c, 1, hc + 1);
        wgmma_wait<1>();
        keep(A0);
        if (hc + 2 < KCH) load_convert(A0, w0 + c + 1, 0);
      }
      wgmma_wait<0>();
      keep(A1);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) fence_acc(d[mt]);
      release_h(it0 + KC2 - 1);
      itc = it0 + KC2;
      wtc = w0 + KC2;
      const int v_base = tile * NV;
      // scale, softcap, pad; per warp: its 16 vocab rows of each m64 tile staged as [row][16 vocab], written as float4 rows
#pragma unroll
      for (int half = 0; half < MT; ++half) {
        float* dd = d[half];
        const int vw = v_base + 64 * half + 16 * warp;  // this warp's first vocab row
#pragma unroll
        for (int hv = 0; hv < 2; ++hv) {
          const int vl = g + 8 * hv, v = vw + vl;
          const float sv = v < p.Vr ? __ldg(p.scale + v) : 0.0f;
          const bool dead = p.col0 + v >= p.pad_start;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int r = 8 * j + 2 * t4 + e;
              const float x = dd[4 * j + 2 * hv + e] * sv;
              const float y = dead ? __int_as_float(0xff800000) : (p.cap > 0.0f ? (FAST_CAP ? softcap_fast(x, p.cap) : softcap_exact(x, p.cap)) : x);
              mine[r * SROW + vl] = y;
            }
          }
        }
        __syncwarp();
        const int c4 = l % 4;
        if (vw + 4 * c4 < p.Vr) {
          for (int r = l / 4; r < p.T; r += 8) {
            const float4 val = *reinterpret_cast<const float4*>(mine + r * SROW + 4 * c4);
            const size_t o = static_cast<size_t>(r) * p.ld + p.col0 + vw + 4 * c4;
            if (p.bf16_out) {
              uint32_t lo, hi;
              asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(lo) : "f"(val.y), "f"(val.x));
              asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(hi) : "f"(val.w), "f"(val.z));
              *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(p.out_local) + o) = make_uint2(lo, hi);
            } else {
              *reinterpret_cast<float4*>(p.out_local + o) = val;
              if (p.out_peer != nullptr) *reinterpret_cast<float4*>(p.out_peer + o) = val;
            }
          }
        }
        __syncwarp();
      }
    }
  }
  if (!p.sync) return;
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    atomicAdd_system(p.peer_counter, 1u);
    const unsigned int target = (epoch0 + 1u) * gridDim.x;
    __threadfence();
    if (atomicAdd(p.epoch + 1, 1u) == gridDim.x - 1) {
      uint64_t t0, now;
      unsigned int seen;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
      for (;;) {
        asm volatile("ld.acquire.sys.global.b32 %0, [%1];" : "=r"(seen) : "l"(p.local_counter) : "memory");
        if (static_cast<int>(seen - target) >= 0) break;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        if (now - t0 > kTimeoutNs) asm volatile("trap;");
      }
      __threadfence();
      reinterpret_cast<volatile unsigned int*>(p.epoch)[1] = 0u;
      reinterpret_cast<volatile unsigned int*>(p.epoch)[0] = epoch0 + 1u;
    }
  }
}

// h (rows, 2304) bf16 -> f16 (exact for |x| in [2^-14, 65504])
__global__ void h16_kernel(const uint32_t* h, uint32_t* o, int n2) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n2) return;
  const uint32_t w = h[i];
  uint32_t r;
  asm("{\n.reg .f32 a, b;\nmov.b32 a, %1;\nmov.b32 b, %2;\ncvt.rn.f16x2.f32 %0, b, a;\n}" : "=r"(r) : "r"(w << 16), "r"(w & 0xFFFF0000u));
  o[i] = r;
}

static PFN_cuTensorMapEncodeTiled_v12000 encode_tiled() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = [] {
    void* ptr = nullptr;
    cudaDriverEntryPointQueryResult result;
    const auto err = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &result);
    if (err != cudaSuccess || result != cudaDriverEntryPointSuccess || ptr == nullptr) throw std::runtime_error("lmq: cuTensorMapEncodeTiled unavailable");
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
  }();
  return fn;
}
static CUtensorMap map2d(const void* ptr, CUtensorMapDataType dt, uint64_t cols, uint64_t rows, uint64_t pitch, uint32_t box_cols, uint32_t box_rows,
                         CUtensorMapSwizzle sw) {
  CUtensorMap map;
  const cuuint64_t dims[2] = {cols, rows};
  const cuuint64_t strides[1] = {pitch};
  const cuuint32_t box[2] = {box_cols, box_rows};
  const cuuint32_t elem[2] = {1, 1};
  const CUresult r = encode_tiled()(&map, dt, 2, const_cast<void*>(ptr), dims, strides, box, elem, CU_TENSOR_MAP_INTERLEAVE_NONE, sw,
                                    CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) throw std::runtime_error("lmq: cuTensorMapEncodeTiled failed " + std::to_string(r));
  return map;
}

static int smem_bytes() { return BAR_OFF + (4 * WS + 2 * HS + 2) * 8 + 16 + 8 * 64 * SROW * 4 + 1024; }

// Wq (Vr, 2304) uint8, scale (Vr) fp32, h16 (T <= 64, 2304) f16 contiguous; out (T, ld) fp32
void run(tvm::ffi::TensorView Wq, int64_t scale, int64_t h16, int64_t T, int64_t out, int64_t ld, int64_t out_peer, int64_t peer_counter, int64_t counter,
         int64_t epoch, int64_t col0, int64_t ctas, double cap, int64_t pad_start, int64_t bf16_out) {
  auto ptr = [](int64_t a) { return reinterpret_cast<void*>(a); };
  const int Vr = static_cast<int>(Wq.shape()[0]);
  if (Wq.shape()[1] != K || T < 1 || T > 64 || ld % 4 || col0 % 4 || Vr % 4) throw std::runtime_error("lmq: shape");
  const CUtensorMap mw = map2d(Wq.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, K, Vr, K, 128, NV, CU_TENSOR_MAP_SWIZZLE_NONE);
  const CUtensorMap mh = map2d(ptr(h16), CU_TENSOR_MAP_DATA_TYPE_FLOAT16, K, T, K * 2, 64, 64, CU_TENSOR_MAP_SWIZZLE_128B);
  Params p = {};
  p.scale = static_cast<const float*>(ptr(scale)); p.out_local = static_cast<float*>(ptr(out)); p.out_peer = static_cast<float*>(ptr(out_peer));
  p.peer_counter = static_cast<unsigned int*>(ptr(peer_counter)); p.local_counter = static_cast<unsigned int*>(ptr(counter));
  p.epoch = static_cast<unsigned int*>(ptr(epoch)); p.cap = float(cap); p.T = int(T); p.Vr = Vr; p.col0 = int(col0); p.ld = int(ld);
  p.ntiles = (Vr + NV - 1) / NV; p.pad_start = int(pad_start); p.sync = epoch != 0; p.bf16_out = int(bf16_out != 0);
  if (p.bf16_out && (p.sync || out_peer != 0)) throw std::runtime_error("lmq: bf16 output is local only");
  static const bool set = (cudaFuncSetAttribute(lmq_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes()), true); (void)set;
  host::LaunchKernel(dim3(static_cast<uint32_t>(ctas)), 384, Wq.device(), smem_bytes())(lmq_kernel, mw, mh, p);
}

void h16(tvm::ffi::TensorView h, int64_t o) {
  const int n2 = static_cast<int>(h.shape()[0] * h.shape()[1] / 2);
  host::LaunchKernel(dim3(static_cast<uint32_t>((n2 + 255) / 256)), 256, h.device(), 0)(h16_kernel, static_cast<const uint32_t*>(h.data_ptr()),
                                                                                       reinterpret_cast<uint32_t*>(o), n2);
}
}
