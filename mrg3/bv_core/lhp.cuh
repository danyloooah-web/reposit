#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace sglang::bv_lhp {
#define LMH_DEV static __device__ __forceinline__

constexpr int K = 2304, KCH = K / 64, NV = 128, SROW = NV + 4;

template <int NM> constexpr int kStages = NM == 1 ? 8 : 6;
constexpr int W_BYTES = NV * 128, H_BYTES = 64 * 128;
constexpr uint64_t kTimeoutNs = 120ull * 1000 * 1000 * 1000;
LMH_DEV uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
LMH_DEV void mbar_init(uint64_t* b, uint32_t n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(b)), "r"(n) : "memory");
}

LMH_DEV void mbar_expect_tx(uint64_t* b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(b)), "r"(bytes) : "memory");
}

LMH_DEV void mbar_arrive_if(uint64_t* b, bool pred) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %1, 0;\n@p mbarrier.arrive.shared::cta.b64 _, [%0];\n}"
               ::"r"(smem_u32(b)), "r"(static_cast<uint32_t>(pred)) : "memory");
}

LMH_DEV void mbar_wait(uint64_t* b, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}"
               ::"r"(smem_u32(b)), "r"(parity) : "memory");
}

LMH_DEV void tma_3d(void* dst, const CUtensorMap* map, int row, int chunk, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], "
               "[%2];" ::"r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(0), "r"(row), "r"(chunk) : "memory");
}

LMH_DEV void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
LMH_DEV void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
LMH_DEV void wgmma_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory"); }
template <int N> LMH_DEV void fence_acc(float (&d)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i])::"memory");
}

LMH_DEV uint64_t desc_of(const void* p) {
  return (static_cast<uint64_t>((smem_u32(p) & 0x3FFFF) >> 4)) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}

#define A4(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])

LMH_DEV void wgmma128(float (&d)[64], uint64_t a, uint64_t b, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, "
      "%23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, "
      "%45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, "
      "p, 1, 1, 0, 0;\n}\n"
      : A4(0), A4(4), A4(8), A4(12), A4(16), A4(20), A4(24), A4(28), A4(32), A4(36), A4(40), A4(44), A4(48), A4(52),
        A4(56), A4(60)
      : "l"(a), "l"(b), "r"(scale_d));
}

#undef A4

struct Params {
  CUtensorMap map_w;
  CUtensorMap map_h;
  float* out_local;
  float* out_peer;
  unsigned int* peer_counter;
  unsigned int* local_counter;
  unsigned int* epoch;
  float cap;
  int T, Vr, col0, ld, ntiles, pad_start;
};

LMH_DEV float softcap_exact(float x, float cap) {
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
      : "=f"(out)
      : "f"(x), "f"(cap));
  return out;
}

template <int NM>
__global__ void __launch_bounds__(384, 1) lmh_push(const __grid_constant__ Params p) {
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* base = reinterpret_cast<unsigned char*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~uintptr_t(1023));
  constexpr int STAGES = kStages<NM>, STAGE = W_BYTES + NM * H_BYTES, RING = STAGES / 2;
  uint64_t* full = reinterpret_cast<uint64_t*>(base + STAGES * STAGE);
  uint64_t* empty = full + STAGES;
  float* rows_smem = reinterpret_cast<float*>(empty + STAGES);
  const int tid = threadIdx.x, wg = tid / 128, wtid = tid % 128;
  unsigned int epoch0 = 0;
  if (tid == 0) {
    epoch0 = *reinterpret_cast<volatile unsigned int*>(p.epoch);
    for (int s = 0; s < STAGES; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], 4); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (wg == 2) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
    if (wtid == 0) {
      uint32_t it0 = 0, it1 = 0;
      int i = 0;
      for (int tile = blockIdx.x; tile < p.ntiles; tile += gridDim.x, ++i) {
        const int r = i & 1;
        for (int kc = 0; kc < KCH; ++kc) {
          const uint32_t c = r ? it1 : it0;
          if (r) ++it1; else ++it0;
          const int s = r * RING + c % RING;
          mbar_wait(&empty[s], ((c / RING) & 1) ^ 1);
          unsigned char* st = base + s * STAGE;
          mbar_expect_tx(&full[s], STAGE);
          tma_3d(st, &p.map_w, tile * NV, kc, &full[s]);
#pragma unroll
          for (int m = 0; m < NM; ++m) tma_3d(st + W_BYTES + m * H_BYTES, &p.map_h, m * 64, kc, &full[s]);
        }
      }
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
    const int q = wtid / 32, l = wtid % 32;
    const int c0 = 2 * (l % 4);
    uint32_t itc = 0;
    for (int tile = blockIdx.x + wg * gridDim.x; tile < p.ntiles; tile += 2 * gridDim.x) {
      float d[NM][64];
      for (int kc = 0; kc < KCH; ++kc, ++itc) {
        const int s = wg * RING + itc % RING;
        mbar_wait(&full[s], (itc / RING) & 1);
        unsigned char* st = base + s * STAGE;
        const uint64_t db = desc_of(st);
#pragma unroll
        for (int m = 0; m < NM; ++m) fence_acc(d[m]);
        wgmma_fence();
#pragma unroll
        for (int m = 0; m < NM; ++m) {
          const uint64_t da = desc_of(st + W_BYTES + m * H_BYTES);
#pragma unroll
          for (int k16 = 0; k16 < 4; ++k16) wgmma128(d[m], da + 2 * k16, db + 2 * k16, (kc | k16) != 0);
        }
        wgmma_commit();
        wgmma_wait0();
#pragma unroll
        for (int m = 0; m < NM; ++m) fence_acc(d[m]);
        mbar_arrive_if(&empty[s], l == 0);
      }
      const int v_base = tile * NV, nv = min(NV, p.Vr - v_base);
      float* mine = rows_smem + (wg * 4 + q) * 8 * SROW;
#pragma unroll
      for (int m = 0; m < NM; ++m) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int rb = m * 64 + 16 * q + 8 * h;
          if (rb >= p.T) continue;
#pragma unroll
          for (int j = 0; j < 16; ++j) {
            const int c = 8 * j + c0, g = p.col0 + v_base + c;
            float y0 = softcap_exact(d[m][4 * j + 2 * h], p.cap);
            float y1 = softcap_exact(d[m][4 * j + 2 * h + 1], p.cap);
            if (g >= p.pad_start) y0 = __int_as_float(0xff800000);
            if (g + 1 >= p.pad_start) y1 = __int_as_float(0xff800000);
            *reinterpret_cast<float2*>(mine + (l / 4) * SROW + c) = make_float2(y0, y1);
          }
          __syncwarp();
          const int rows = min(8, p.T - rb);
          for (int k = 0; k < rows; ++k) {
            if (4 * l < nv) {
              const float4 val = *reinterpret_cast<const float4*>(mine + k * SROW + 4 * l);
              const size_t o = static_cast<size_t>(rb + k) * p.ld + p.col0 + v_base + 4 * l;
              *reinterpret_cast<float4*>(p.out_local + o) = val;
              *reinterpret_cast<float4*>(p.out_peer + o) = val;
            }
          }
          __syncwarp();
        }
      }
    }
  }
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

static PFN_cuTensorMapEncodeTiled_v12000 encode_tiled() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = [] {
    void* ptr = nullptr;
    cudaDriverEntryPointQueryResult result;
    const auto err = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &result);
    if (err != cudaSuccess || result != cudaDriverEntryPointSuccess || ptr == nullptr)
      throw std::runtime_error("lmh: cuTensorMapEncodeTiled entry point unavailable");
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
  }();
  return fn;
}

static CUtensorMap bf16_map(const void* ptr, uint64_t rows, uint32_t box_rows) {
  CUtensorMap map;
  const cuuint64_t dims[3] = {64, rows, K / 64};
  const cuuint64_t strides[2] = {K * 2, 128};
  const cuuint32_t box[3] = {64, box_rows, 1};
  const cuuint32_t elem[3] = {1, 1, 1};
  const CUresult r = encode_tiled()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(ptr), dims, strides, box,
                                    elem, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                    CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) throw std::runtime_error("lmh: cuTensorMapEncodeTiled failed " + std::to_string(r));
  return map;
}

template <int NM> static int smem_bytes() { return kStages<NM> * (W_BYTES + NM * H_BYTES) + 2 * kStages<NM> * 8 + 8 * 8 * SROW * 4 + 1024; }
void run(tvm::ffi::TensorView W, tvm::ffi::TensorView h, tvm::ffi::TensorView out, int64_t out_peer, int64_t peer_counter, int64_t counter, int64_t epoch, int64_t col0, int64_t ctas, double cap, int64_t pad_start) {
  auto ptr = [](int64_t a) { return reinterpret_cast<void*>(a); };
  const int T = static_cast<int>(h.shape()[0]), Vr = static_cast<int>(W.shape()[0]);
  Params p;
  p.map_w = bf16_map(W.data_ptr(), Vr, NV);
  p.map_h = bf16_map(h.data_ptr(), T, 64);
  p.out_local = static_cast<float*>(out.data_ptr());
  p.out_peer = static_cast<float*>(ptr(out_peer));
  p.peer_counter = static_cast<unsigned int*>(ptr(peer_counter));
  p.local_counter = static_cast<unsigned int*>(ptr(counter));
  p.epoch = static_cast<unsigned int*>(ptr(epoch));
  p.cap = static_cast<float>(cap);
  p.pad_start = static_cast<int>(pad_start);
  p.T = T; p.Vr = Vr; p.col0 = static_cast<int>(col0);
  p.ld = static_cast<int>(out.shape()[1]); p.ntiles = (Vr + NV - 1) / NV;
  if (p.ld % 4 || p.col0 % 4 || Vr % 4 || reinterpret_cast<uintptr_t>(p.out_local) % 16 || reinterpret_cast<uintptr_t>(p.out_peer) % 16)
    throw std::runtime_error("lmh: ld " + std::to_string(p.ld) + ", col0 " + std::to_string(p.col0) + ", Vr " + std::to_string(Vr) + " not multiples of 4, or an output not 16-byte aligned");
  if (T <= 64) {
    static const bool set = (cudaFuncSetAttribute(lmh_push<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes<1>()), true); (void)set;
    host::LaunchKernel(dim3(static_cast<uint32_t>(ctas)), 384, h.device(), smem_bytes<1>())(lmh_push<1>, p);
  } else {
    static const bool set = (cudaFuncSetAttribute(lmh_push<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes<2>()), true); (void)set;
    host::LaunchKernel(dim3(static_cast<uint32_t>(ctas)), 384, h.device(), smem_bytes<2>())(lmh_push<2>, p);
  }
}
}
