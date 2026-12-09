#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace sglang::bv_pg {
#define WGT_DEV static __device__ __forceinline__
#define WGT_SPEC __device__ __forceinline__

WGT_DEV uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
WGT_DEV void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}

WGT_DEV void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}

WGT_DEV void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}

WGT_DEV void mbar_arrive_if(uint64_t* bar, bool pred) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %1, 0;\n@p mbarrier.arrive.shared::cta.b64 _, [%0];\n}"
               ::"r"(smem_u32(bar)), "r"(static_cast<uint32_t>(pred)) : "memory");
}

WGT_DEV void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}"
               ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}

WGT_DEV void tma_3d(void* dst, const CUtensorMap* map, int row, int chunk, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], "
               "[%2];" ::"r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(0), "r"(row), "r"(chunk) : "memory");
}

WGT_DEV void prefetch_box_l2(const CUtensorMap* map, int row, int chunk) {
  asm volatile("cp.async.bulk.prefetch.tensor.3d.L2.global.tile [%0, {%1, %2, %3}];"
               ::"l"(map), "r"(0), "r"(row), "r"(chunk) : "memory");
}

WGT_DEV void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
WGT_DEV void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> WGT_DEV void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
template <int N> WGT_DEV void fence_acc(float (&d)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i])::"memory");
}

WGT_DEV uint64_t desc_of(const void* p) {
  return (static_cast<uint64_t>((smem_u32(p) & 0x3FFFF) >> 4)) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}

#define WGT_ACC4(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3])

template <int N> WGT_DEV void wgmma(float (&d)[N / 2], uint64_t a, uint64_t b, int scale_d);
template <> WGT_SPEC void wgmma<24>(float (&d)[12], uint64_t a, uint64_t b, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %14, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
               "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, %12, %13, p, 1, 1, 0, 0;\n}\n"
               : WGT_ACC4(0), WGT_ACC4(4), WGT_ACC4(8)
               : "l"(a), "l"(b), "r"(scale_d));
}

template <> WGT_SPEC void wgmma<40>(float (&d)[20], uint64_t a, uint64_t b, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %22, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
               "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, %20, %21, "
               "p, 1, 1, 0, 0;\n}\n"
               : WGT_ACC4(0), WGT_ACC4(4), WGT_ACC4(8), WGT_ACC4(12), WGT_ACC4(16)
               : "l"(a), "l"(b), "r"(scale_d));
}

template <> WGT_SPEC void wgmma<72>(float (&d)[36], uint64_t a, uint64_t b, int scale_d) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %38, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 "
               "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, "
               "%22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, %36, %37, p, 1, 1, 0, 0;\n}\n"
               : WGT_ACC4(0), WGT_ACC4(4), WGT_ACC4(8), WGT_ACC4(12), WGT_ACC4(16), WGT_ACC4(20), WGT_ACC4(24),
                 WGT_ACC4(28), WGT_ACC4(32)
               : "l"(a), "l"(b), "r"(scale_d));
}

#undef WGT_ACC4
#undef WGT_DEV
#undef WGT_SPEC

static inline PFN_cuTensorMapEncodeTiled_v12000 encode_tiled() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = [] {
    void* ptr = nullptr;
    cudaDriverEntryPointQueryResult result;
    const auto err =
        cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &result);
    if (err != cudaSuccess || result != cudaDriverEntryPointSuccess || ptr == nullptr)
      throw std::runtime_error("wgt_helpers: cuTensorMapEncodeTiled entry point unavailable");
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
  }();
  return fn;
}

static inline CUtensorMap bf16_map(const void* base, uint64_t rows, uint64_t k, uint32_t box_rows,
                                   uint32_t box_chunks) {
  CUtensorMap map;
  const cuuint64_t dims[3] = {64, rows, k / 64};
  const cuuint64_t strides[2] = {k * 2, 128};
  const cuuint32_t box[3] = {64, box_rows, box_chunks};
  const cuuint32_t elem[3] = {1, 1, 1};
  const CUresult r = encode_tiled()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(base), dims, strides,
                                    box, elem, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                    CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) throw std::runtime_error("wgt_helpers: cuTensorMapEncodeTiled failed " + std::to_string(r));
  return map;
}

constexpr int THREADS = 192;
constexpr int MAX_CHUNKS = 64;
constexpr int DEPTH = 2;

struct Params {
  uint16_t* y;
  const int32_t* tiles;
  long long* stamps;
  int rows, ldy, kch;
  uint32_t* recv;
  uint32_t* peer_recv;
  int* seq;
  long long region;
  int site;
  int rank;
  unsigned long long timeout_ns;
};

#define DEV __device__ __forceinline__

DEV void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEV void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
DEV uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}

DEV void st_u32(uint16_t* p, uint32_t v) { asm volatile("st.global.b32 [%0], %1;" ::"l"(p), "r"(v) : "memory"); }
template <int BN> constexpr int FRAG = (BN / 4 + 1 + 3) / 4 * 4;
DEV void st_v4(uint32_t* p, const uint32_t* v) {
  asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3])
               : "memory");
}

DEV void st_relaxed_v4(uint32_t* p, const uint32_t* v) {
  asm volatile("st.relaxed.sys.global.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(v[0]), "r"(v[1]), "r"(v[2]),
               "r"(v[3]) : "memory");
}

DEV void ld_relaxed_v4(const uint32_t* p, uint32_t* v) {
  asm volatile("ld.relaxed.sys.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
               : "l"(p) : "memory");
}

DEV float add_rn(float a, float b) { float r; asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
DEV unsigned long long now_ns() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEV float lo_f(uint32_t w) { return __uint_as_float(w << 16); }
DEV float hi_f(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
DEV void warpgroup_sync() { asm volatile("bar.sync 1, 128;" ::: "memory"); }
DEV void stamp(const Params& p, int slot) {
  if (p.stamps != nullptr) {
    long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    p.stamps[blockIdx.x * 8 + slot] = t;
  }
}

template <int BN, int WC, int WSB, int XC, int XSB>
struct Cfg {
  static constexpr int W_CHUNK = BN * 128, X_CHUNK = 64 * 128;
  static constexpr int W_BOX = WC * W_CHUNK, X_BOX = XC * X_CHUNK;
  static constexpr int BAR_OFF = WSB * W_BOX + XSB * X_BOX;
  static constexpr int SMEM = BAR_OFF + (2 * WSB + 2 * XSB) * 8 + 1024;
  static_assert(W_CHUNK % 1024 == 0, "swizzle atoms need 1,024-byte aligned chunks");
  static_assert(2 * (WSB + XSB) <= THREADS, "one thread a barrier at init");
  static_assert(SMEM <= 227 * 1024, "shared memory");
  static_assert(WSB * WC > DEPTH && XSB * XC > DEPTH, "a ring must outlast the groups in flight");
};

template <int BN, int WC, int WSB, int XC, int XSB, int EX>
__global__ void __launch_bounds__(THREADS, 1)
gemm_kernel(const __grid_constant__ CUtensorMap wmap, const __grid_constant__ CUtensorMap x0,
            const __grid_constant__ CUtensorMap x1, const __grid_constant__ CUtensorMap x2,
            const __grid_constant__ CUtensorMap xp0, const __grid_constant__ CUtensorMap xp1,
            const __grid_constant__ CUtensorMap xp2, const Params p) {
  using C = Cfg<BN, WC, WSB, XC, XSB>;
  extern __shared__ uint8_t raw[];
  uint8_t* base = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(raw) + 1023) & ~static_cast<uintptr_t>(1023));
  uint8_t* wsm = base;
  uint8_t* xsm = base + WSB * C::W_BOX;
  uint64_t* full_w = reinterpret_cast<uint64_t*>(base + C::BAR_OFF);
  uint64_t* empty_w = full_w + WSB;
  uint64_t* full_x = empty_w + WSB;
  uint64_t* empty_x = full_x + XSB;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int tile = __ldg(p.tiles + blockIdx.x);
  const int col0 = tile & 0xFFFF, ncols = (tile >> 16) & 0xFF, src = (tile >> 24) & 0x3;
  const int row0 = 64 * ((tile >> 26) & 0x3);
  const int kch = p.kch, wboxes = kch / WC, xboxes = kch / XC;
  const int valid = p.rows - row0 < 64 ? p.rows - row0 : 64;
  if (valid <= 0) return;
  const bool part = valid < 64;
  if (threadIdx.x == 0) stamp(p, 0);
  if (threadIdx.x < 2 * (WSB + XSB)) mbar_init(full_w + threadIdx.x, 1);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  __syncthreads();
  if (warp == 5) {
    if (lane == 0) {
      const int staged = WSB < wboxes ? WSB : wboxes;
      for (int b = 0; b < wboxes; ++b) {
        const int s = b % WSB;
        if (b >= WSB) mbar_wait(&empty_w[s], ((b / WSB) - 1) & 1);
        mbar_expect_tx(&full_w[s], C::W_BOX);
        tma_3d(wsm + s * C::W_BOX, &wmap, col0, b * WC, &full_w[s]);
        if (b == staged - 1)
          for (int pb = staged; pb < wboxes; ++pb) prefetch_box_l2(&wmap, col0, pb * WC);
      }
    }
  } else if (warp == 4) {
    pdl_wait();
    if (lane == 0) {
      stamp(p, 6);
      const CUtensorMap* xm = part ? (src == 0 ? &xp0 : (src == 1 ? &xp1 : &xp2))
                                   : (src == 0 ? &x0 : (src == 1 ? &x1 : &x2));
      const uint32_t xbytes = static_cast<uint32_t>(XC * valid * 128);
      for (int b = 0; b < xboxes; ++b) {
        const int s = b % XSB;
        if (b >= XSB) mbar_wait(&empty_x[s], ((b / XSB) - 1) & 1);
        mbar_expect_tx(&full_x[s], xbytes);
        tma_3d(xsm + s * C::X_BOX, xm, row0, b * XC, &full_x[s]);
      }
      stamp(p, 7);
    }
  } else {
    pdl_wait();
    if (threadIdx.x == 0) stamp(p, 1);
    const uint32_t use = EX ? static_cast<uint32_t>(p.seq[blockIdx.x]) + 1u : 0u;
    float acc[BN / 2];
#pragma unroll
    for (int i = 0; i < BN / 2; ++i) acc[i] = 0.0f;
    long long clock0 = 0;
    const int xstride = valid * 128;
    for (int c = 0; c < kch; ++c) {
      const int wb = c / WC, xb = c / XC;
      if (c % WC == 0) mbar_wait(&full_w[wb % WSB], (wb / WSB) & 1);
      if (c % XC == 0) mbar_wait(&full_x[xb % XSB], (xb / XSB) & 1);
      if (c == 0) clock0 = clock64();
      fence_acc(acc);
      wgmma_fence();
      const uint64_t db = desc_of(wsm + (wb % WSB) * C::W_BOX + (c % WC) * C::W_CHUNK);
      const uint64_t da = desc_of(xsm + (xb % XSB) * C::X_BOX + (c % XC) * xstride);
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) wgmma<BN>(acc, da + 2 * kk, db + 2 * kk, (c | kk) != 0);
      wgmma_commit();
      fence_acc(acc);
      if (c >= DEPTH) {
        wgmma_wait<DEPTH>();
        fence_acc(acc);
        const int r = c - DEPTH;
        mbar_arrive_if(&empty_x[(r / XC) % XSB], threadIdx.x == 0 && r % XC == XC - 1);
        mbar_arrive_if(&empty_w[(r / WC) % WSB], threadIdx.x == 0 && WSB < wboxes && r % WC == WC - 1);
      }
    }
    wgmma_wait<0>();
    fence_acc(acc);
    if (threadIdx.x == 0 && p.stamps != nullptr) {
      p.stamps[blockIdx.x * 8 + 2] = clock0;
      p.stamps[blockIdx.x * 8 + 3] = clock64();
    }
    if (threadIdx.x == 0) stamp(p, 4);
    pdl_launch();
    const int q = threadIdx.x / 32, g = lane / 4, t4 = lane % 4;
    const int r0 = row0 + 16 * q + g, r1 = r0 + 8;
    if constexpr (EX == 0) {
#pragma unroll
      for (int j = 0; j < BN / 8; ++j) {
        const int col = 8 * j + 2 * t4;
        if (col < ncols) {
          if (r0 < p.rows)
            st_u32(p.y + static_cast<int64_t>(r0) * p.ldy + col0 + col, pack_bf16x2(acc[4 * j], acc[4 * j + 1]));
          if (r1 < p.rows)
            st_u32(p.y + static_cast<int64_t>(r1) * p.ldy + col0 + col, pack_bf16x2(acc[4 * j + 2], acc[4 * j + 3]));
        }
      }
    } else {
      constexpr int F = FRAG<BN>, D = BN / 4;
      const uint32_t parity = use & 1u, key = use << 8 | static_cast<uint32_t>(p.site);
      const int64_t frag = static_cast<int64_t>(parity) * p.region + static_cast<int64_t>(blockIdx.x) * 128 * F +
                           threadIdx.x * 4;
      uint32_t own[F];
#pragma unroll
      for (int j = 0; j < BN / 8; ++j)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const uint32_t w = pack_bf16x2(acc[4 * j + 2 * h], acc[4 * j + 2 * h + 1]);
          own[2 * j + h] = w == 0u ? 0x00008000u : w;
        }
#pragma unroll
      for (int i = D; i < F; ++i) own[i] = key;
#pragma unroll
      for (int i = 0; i < F; i += 4) st_relaxed_v4(p.peer_recv + frag + 128 * i, own + i);
      uint32_t peer[F];
      bool empty;
      const unsigned long long t0 = now_ns();
      do {
#pragma unroll
        for (int i = 0; i < F; i += 4) ld_relaxed_v4(p.recv + frag + 128 * i, peer + i);
        empty = false;
#pragma unroll
        for (int i = 0; i < D; ++i) empty |= peer[i] == 0u;
#pragma unroll
        for (int i = D; i < F; ++i) empty |= peer[i] != key;
        if (empty && now_ns() - t0 > p.timeout_ns) asm volatile("trap;");
      } while (empty);
      const uint32_t zero[4] = {0u, 0u, 0u, 0u};
#pragma unroll
      for (int i = 0; i < F; i += 4) st_v4(p.recv + frag + 128 * i, zero);
#pragma unroll
      for (int j = 0; j < BN / 8; ++j) {
        const int col = 8 * j + 2 * t4;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int row = h ? r1 : r0;
          if (col < ncols && row < p.rows) {
            const uint32_t mine = own[2 * j + h], theirs = peer[2 * j + h];
            const uint32_t a = p.rank == 0 ? mine : theirs, b = p.rank == 0 ? theirs : mine;
            st_u32(p.y + static_cast<int64_t>(row) * p.ldy + col0 + col,
                   pack_bf16x2(add_rn(lo_f(a), lo_f(b)), add_rn(hi_f(a), hi_f(b))));
          }
        }
      }
      warpgroup_sync();
      if (threadIdx.x == 0) p.seq[blockIdx.x] = static_cast<int>(use);
    }
    if (threadIdx.x == 0) stamp(p, 5);
  }
}

void check(cudaError_t err, const char* what) {
  if (err != cudaSuccess)
    throw std::runtime_error(std::string("pgemm_native: ") + what + ": " + cudaGetErrorString(err));
}

template <int BN, int WC, int EX>
void go(tvm::ffi::TensorView w, int64_t x0, int64_t x1, int64_t x2, int64_t y, int64_t tiles, int64_t ntiles, int64_t rows, int64_t ldy, int64_t pdl, Params p) {
  auto ptr = [](int64_t a) { return reinterpret_cast<void*>(a); };
  using C = Cfg<BN, WC, 4, 4, 4>;
  const int64_t n = w.shape()[0], k = w.shape()[1];
  if (k % 64 || k / 64 > MAX_CHUNKS || (k / 64) % WC || (k / 64) % 4 || rows < 8 || rows > 256 || rows % 8 || ldy % 2) throw std::runtime_error("bv_pg: shape");
  const CUtensorMap wmap = bf16_map(w.data_ptr(), n, k, BN, WC);
  const int64_t tail = rows % 64;
  const void* xs[3] = {ptr(x0), ptr(x1), ptr(x2)};
  CUtensorMap m[3], t[3];
  for (int s = 0; s < 3; ++s) { m[s] = bf16_map(xs[s], rows, k, 64, 4); t[s] = tail ? bf16_map(xs[s], rows, k, static_cast<uint32_t>(tail), 4) : m[s]; }
  p.y = static_cast<uint16_t*>(ptr(y)); p.tiles = static_cast<const int32_t*>(ptr(tiles)); p.rows = int(rows); p.ldy = int(ldy); p.kch = int(k / 64);
  auto* fn = gemm_kernel<BN, WC, 4, 4, 4, EX>;
  static const bool set = (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM), true); (void)set;
  host::LaunchKernel(dim3(static_cast<uint32_t>(ntiles)), THREADS, w.device(), C::SMEM).enable_pdl(pdl != 0)(fn, wmap, m[0], m[1], m[2], t[0], t[1], t[2], p);
}

template <int BN, int WC>
void run(tvm::ffi::TensorView w, int64_t x0, int64_t x1, int64_t x2, int64_t y, int64_t tiles, int64_t ntiles, int64_t rows, int64_t ldy, int64_t pdl) {
  go<BN, WC, 0>(w, x0, x1, x2, y, tiles, ntiles, rows, ldy, pdl, Params{});
}

template <int BN, int WC>
void run_ex(tvm::ffi::TensorView w, int64_t x, int64_t y, int64_t tiles, int64_t ntiles, int64_t rows, int64_t ldy, int64_t pdl,
            int64_t recv, int64_t peer, int64_t seq, int64_t region, int64_t site, int64_t rank, int64_t timeout_ms) {
  if (ldy != w.shape()[0] || region % 4 || region < ntiles * 128 * FRAG<BN> || site < 0 || site > 255 || (rank != 0 && rank != 1) || !recv || !peer || !seq || timeout_ms <= 0)
    throw std::runtime_error("bv_pg: exchange");
  Params p = {};
  p.recv = reinterpret_cast<uint32_t*>(recv); p.peer_recv = reinterpret_cast<uint32_t*>(peer); p.seq = reinterpret_cast<int*>(seq);
  p.region = region; p.site = int(site); p.rank = int(rank); p.timeout_ns = static_cast<unsigned long long>(timeout_ms) * 1000000ull;
  go<BN, WC, 1>(w, x, x, x, y, tiles, ntiles, rows, ldy, pdl, p);
}
}
