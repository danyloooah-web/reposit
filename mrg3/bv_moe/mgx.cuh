#pragma once
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace sglang::bv_mgx {

constexpr int BM = 128, BN = 256, BK = 64, STAGES = 3, THREADS = 384;
constexpr int A_BYTES = BM * BK * 2, B_BYTES = BN * BK * 2, B_HALF = B_BYTES / 2;
constexpr int MAX_EXPERTS = 96;
constexpr int STREAMERS = 3;
constexpr int ROW = 132;

struct alignas(1024) Smem {
  uint8_t a[STAGES][A_BYTES];
  uint8_t b[STAGES][B_BYTES];
  alignas(128) uint32_t stage[2][64 * ROW];
  uint64_t full[STAGES], empty[STAGES], sready, sfree;
  int cum[MAX_EXPERTS + 1];
  int off[MAX_EXPERTS + 1];
};

struct Params {
  uint16_t* out;
  uint16_t* y;
  uint32_t* amax;
  const int32_t* offsets;
  const int32_t* dst2src;
  const float* gammas;
  const float* x_amax;
  const float* w_amax;
  const float* w_den;
  int experts, n, k, top_k, swiglu;
};

#define DEV __device__ __forceinline__

DEV uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
DEV uint32_t cta_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
DEV void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}

DEV void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}

DEV void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}

DEV void mbar_arrive_cluster(uint64_t* bar, uint32_t rank) {
  asm volatile("{\n.reg .b32 r;\nmapa.shared::cluster.u32 r, %0, %1;\nmbarrier.arrive.shared::cluster.b64 _, [r];\n}"
               ::"r"(smem_u32(bar)), "r"(rank) : "memory");
}

DEV void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}"
               ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}

DEV void tma_a(void* dst, const CUtensorMap* map, int x, int y, uint64_t* bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
               ::"r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "r"(x), "r"(y) : "memory");
}

DEV void tma_b(void* dst, const CUtensorMap* map, int x, int y, uint64_t* bar, uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
               " [%0], [%1, {%4, %5}], [%2], %3;"
               ::"r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "h"(mask), "r"(x), "r"(y) : "memory");
}

DEV void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}

DEV void bar_sync(int id, int threads) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(threads) : "memory"); }
DEV void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
DEV void fence_acc(float (&d)[128]) {
#pragma unroll
  for (int i = 0; i < 128; ++i) asm volatile("" : "+f"(d[i])::"memory");
}

DEV uint64_t desc_of(const void* p) {
  return (static_cast<uint64_t>((smem_u32(p) & 0x3FFFF) >> 4)) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}

DEV float mul_rn(float a, float b) { float r; asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
DEV float fma_rn(float a, float b, float c) {
  float r; asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c)); return r;
}

DEV float neg(float a) { float r; asm("neg.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
DEV float tanh_approx(float x) { float r; asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
DEV float sigmoid(float x) {
  float r;
  asm("{\n.reg .f32 t;\nmul.rn.f32 t, %1, 0fBFB8AA3B;\nex2.approx.ftz.f32 t, t;\nadd.rn.f32 t, t, 0f3F800000;\n"
      "rcp.approx.ftz.f32 %0, t;\n}" : "=f"(r) : "f"(x));
  return r;
}

DEV uint32_t bf16_bits(float x) { uint16_t h; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x)); return h; }
DEV float bf16_round(float x) { return __uint_as_float(bf16_bits(x) << 16); }
DEV uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}

DEV uint32_t swiglu_pair(uint32_t pair, float scale, float gamma) {
  const float gate = bf16_round(mul_rn(__uint_as_float(pair << 16), scale));
  const float up = bf16_round(mul_rn(__uint_as_float(pair & 0xFFFF0000u), scale));
  const float sig = sigmoid(gate);
  const float g = mul_rn(4.0f, tanh_approx(mul_rn(gate, 0.25f)));
  const float q = mul_rn(up, 0.04f);
  const float u = mul_rn(25.0f, tanh_approx(fma_rn(neg(fma_rn(q, 25.0f, neg(up))), 0.04f, q)));
  return bf16_bits(mul_rn(mul_rn(mul_rn(g, sig), u), gamma));
}

template <class S>
DEV void prefix(S& s, const Params& p, int lane, int tiles_n) {
  constexpr int EPL = 3;
  static_assert(EPL * 32 >= MAX_EXPERTS, "a lane plans three experts");
  const int base = __ldg(p.offsets);
  int c[EPL];
#pragma unroll
  for (int j = 0; j < EPL; ++j) {
    const int e = EPL * lane + j;
    c[j] = e < p.experts ? (__ldg(p.offsets + e + 1) - __ldg(p.offsets + e) + 2 * BM - 1) / (2 * BM) * tiles_n : 0;
  }
  int run = c[0] + c[1] + c[2];
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int v = __shfl_up_sync(0xFFFFFFFFu, run, d);
    if (lane >= d) run += v;
  }
#pragma unroll
  for (int j = EPL - 1; j >= 0; --j) {
    const int e = EPL * lane + j;
    if (e < p.experts) { s.cum[e + 1] = run; s.off[e] = __ldg(p.offsets + e) - base; }
    run -= c[j];
  }
  if (lane == 0) { s.cum[0] = 0; s.off[p.experts] = __ldg(p.offsets + p.experts) - base; }
}

struct Tile { int e, row0, end, n0; };
DEV Tile decode(const Smem& s, int ct, int experts, int tiles_n, uint32_t rank) {
  int lo = 0, hi = experts;
  while (hi - lo > 1) {
    const int mid = (lo + hi) >> 1;
    if (s.cum[mid] <= ct) lo = mid; else hi = mid;
  }
  const int local = ct - s.cum[lo];
  Tile t;
  t.e = lo;
  t.row0 = s.off[lo] + (local / tiles_n) * (2 * BM) + static_cast<int>(rank) * BM;
  t.end = s.off[lo + 1];
  t.n0 = (local % tiles_n) * BN;
  return t;
}

DEV void wgmma_256(float (&d)[128], uint64_t desc_a, uint64_t desc_b, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, %128, %129, p, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]),
        "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]),
        "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]),
        "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]),
        "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]),
        "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]),
        "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]),
        "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]),
        "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
      : "l"(desc_a), "l"(desc_b), "r"(scale_d));
}

__global__ void __launch_bounds__(THREADS, 1)
gemm_kernel(const __grid_constant__ CUtensorMap map_a, const __grid_constant__ CUtensorMap map_b, const Params p) {
  extern __shared__ uint8_t raw[];
  Smem& s = *reinterpret_cast<Smem*>((reinterpret_cast<uintptr_t>(raw) + 1023) & ~static_cast<uintptr_t>(1023));
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, wg = threadIdx.x / 128;
  const uint32_t rank = cta_rank();
  const int cluster = blockIdx.x / 2, clusters = gridDim.x / 2;
  const int tiles_n = p.n / BN, kt_count = p.k / BK;
  if (warp == 0) prefix(s, p, lane, tiles_n);
  if (threadIdx.x == 0) {
    for (int i = 0; i < STAGES; ++i) { mbar_init(&s.full[i], 1); mbar_init(&s.empty[i], 4); }
    mbar_init(&s.sready, 2);
    mbar_init(&s.sfree, STREAMERS);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  cluster_sync();
  const int total = s.cum[p.experts];
  if (wg == 0) {
    if (warp == 0) {
      if (lane == 0) {
        int stage = 0;
        uint32_t phase = 0;
        for (int ct = cluster; ct < total; ct += clusters) {
          const Tile t = decode(s, ct, p.experts, tiles_n, rank);
          const int brow = t.e * p.n + t.n0 + static_cast<int>(rank) * (BN / 2);
          for (int kt = 0; kt < kt_count; ++kt) {
            mbar_wait(&s.empty[stage], phase ^ 1);
            mbar_expect_tx(&s.full[stage], A_BYTES + B_BYTES);
            tma_a(s.a[stage], &map_a, kt * BK, t.row0, &s.full[stage]);
            tma_b(s.b[stage] + rank * B_HALF, &map_b, kt * BK, brow, &s.full[stage], 0x3);
            if (++stage == STAGES) { stage = 0; phase ^= 1; }
          }
        }
      }
    } else if (p.swiglu) {
      const int sw = warp - 1;
      float rcp;
      asm("rcp.rn.f32 %0, %1;" : "=f"(rcp) : "f"(mul_rn(1536.0f, __ldg(p.w_den))));
      const int gbase = __ldg(p.offsets);
      const int half = p.n / 2;
      int tile_i = 0;
      for (int ct = cluster; ct < total; ct += clusters, ++tile_i) {
        const Tile t = decode(s, ct, p.experts, tiles_n, rank);
        const int rows = min(BM, t.end - t.row0);
        const float wa = __ldg(p.w_amax + t.e);
        float scale[2], gamma[2];
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int r = sw + STREAMERS * (32 * c + lane);
          scale[c] = 0.0f; gamma[c] = 0.0f;
          if (r < rows) {
            const int src = __ldg(p.dst2src + gbase + t.row0 + r);
            scale[c] = mul_rn(mul_rn(__ldg(p.x_amax + src / p.top_k), wa), rcp);
            gamma[c] = __ldg(p.gammas + src);
          }
        }
        mbar_wait(&s.sready, tile_i & 1);
        for (int idx = 0; sw + STREAMERS * idx < rows; ++idx) {
          const int r = sw + STREAMERS * idx;
          const float sc = __shfl_sync(0xFFFFFFFFu, idx < 32 ? scale[0] : scale[1], idx & 31);
          const float gm = __shfl_sync(0xFFFFFFFFu, idx < 32 ? gamma[0] : gamma[1], idx & 31);
          const uint4 v = *reinterpret_cast<const uint4*>(s.stage[r / 64] + (r % 64) * ROW + 4 * lane);
          const uint32_t y0 = swiglu_pair(v.x, sc, gm), y1 = swiglu_pair(v.y, sc, gm);
          const uint32_t y2 = swiglu_pair(v.z, sc, gm), y3 = swiglu_pair(v.w, sc, gm);
          uint16_t* dst = p.y + static_cast<int64_t>(t.row0 + r) * half + t.n0 / 2 + 4 * lane;
          asm volatile("st.global.v2.u32 [%0], {%1, %2};" ::"l"(dst), "r"(y0 | (y1 << 16)), "r"(y2 | (y3 << 16))
                       : "memory");
          uint32_t m = max(max(y0 & 0x7FFFu, y1 & 0x7FFFu), max(y2 & 0x7FFFu, y3 & 0x7FFFu));
          m = __reduce_max_sync(0xFFFFFFFFu, m);
          if (lane == 0) atomicMax(p.amax + t.row0 + r, m << 16);
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(&s.sfree);
      }
    }
  } else {
    const int cw = wg - 1, tid = threadIdx.x % 128;
    int stage = 0, tile_i = 0;
    uint32_t phase = 0;
    for (int ct = cluster; ct < total; ct += clusters, ++tile_i) {
      const Tile t = decode(s, ct, p.experts, tiles_n, rank);
      const int wrow0 = t.row0 + 64 * cw;
      float acc[128];
#pragma unroll
      for (int i = 0; i < 128; ++i) acc[i] = 0.0f;
      int prev = 0;
      for (int kt = 0; kt < kt_count; ++kt) {
        mbar_wait(&s.full[stage], phase);
        fence_acc(acc);
        wgmma_fence();
        const uint64_t da = desc_of(s.a[stage] + cw * (64 * BK * 2)), db = desc_of(s.b[stage]);
#pragma unroll
        for (int kk = 0; kk < BK / 16; ++kk) wgmma_256(acc, da + 2 * kk, db + 2 * kk, (kt | kk) != 0);
        wgmma_commit();
        fence_acc(acc);
        if (kt > 0) {
          wgmma_wait<1>();
          fence_acc(acc);
          if (tid == 0) { mbar_arrive_cluster(&s.empty[prev], 0); mbar_arrive_cluster(&s.empty[prev], 1); }
        }
        prev = stage;
        if (++stage == STAGES) { stage = 0; phase ^= 1; }
      }
      wgmma_wait<0>();
      fence_acc(acc);
      if (tid == 0) { mbar_arrive_cluster(&s.empty[prev], 0); mbar_arrive_cluster(&s.empty[prev], 1); }
      if (p.swiglu && tid == 0 && tile_i > 0) mbar_wait(&s.sfree, (tile_i - 1) & 1);
      bar_sync(1 + cw, 128);
      {
        const int q = tid / 32, l = tid % 32;
        uint32_t* st = s.stage[cw] + (16 * q + l / 4) * ROW + l % 4;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
          st[4 * j] = pack_bf16x2(acc[4 * j], acc[4 * j + 1]);
          st[8 * ROW + 4 * j] = pack_bf16x2(acc[4 * j + 2], acc[4 * j + 3]);
        }
      }
      bar_sync(1 + cw, 128);
      if (p.swiglu) {
        if (tid == 0) mbar_arrive(&s.sready);
      } else {
        const int q = tid / 32, l = tid % 32;
        for (int r = q; r < 64; r += 4) {
          if (wrow0 + r < t.end) {
            const uint4 v = *reinterpret_cast<const uint4*>(s.stage[cw] + r * ROW + 4 * l);
            *reinterpret_cast<uint4*>(p.out + static_cast<int64_t>(wrow0 + r) * p.n + t.n0 + 8 * l) = v;
          }
        }
        bar_sync(1 + cw, 128);
      }
    }
  }
  __syncwarp();
  cluster_sync();
}

constexpr int STAGES4 = 4;
constexpr int PITCH4 = 72;

struct alignas(1024) Smem4 {
  uint8_t a[STAGES4][A_BYTES];
  uint8_t b[STAGES4][B_BYTES];
  alignas(128) uint16_t st[8][16 * PITCH4];
  uint64_t full[STAGES4], empty[STAGES4];
  int cum[MAX_EXPERTS + 1];
  int off[MAX_EXPERTS + 1];
};

DEV Tile decode4(const Smem4& s, int ct, int experts, int tiles_n, uint32_t rank) {
  int lo = 0, hi = experts;
  while (hi - lo > 1) {
    const int mid = (lo + hi) >> 1;
    if (s.cum[mid] <= ct) lo = mid; else hi = mid;
  }
  const int local = ct - s.cum[lo];
  Tile t;
  t.e = lo;
  t.row0 = s.off[lo] + (local / tiles_n) * (2 * BM) + static_cast<int>(rank) * BM;
  t.end = s.off[lo + 1];
  t.n0 = (local % tiles_n) * BN;
  return t;
}

__global__ void __launch_bounds__(THREADS, 1)
plain4_kernel(const __grid_constant__ CUtensorMap map_a, const __grid_constant__ CUtensorMap map_b, const Params p) {
  extern __shared__ uint8_t raw[];
  Smem4& s = *reinterpret_cast<Smem4*>((reinterpret_cast<uintptr_t>(raw) + 1023) & ~static_cast<uintptr_t>(1023));
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, wg = threadIdx.x / 128;
  const uint32_t rank = cta_rank();
  const int cluster = blockIdx.x / 2, clusters = gridDim.x / 2;
  const int tiles_n = p.n / BN, kt_count = p.k / BK;
  if (warp == 0) prefix(s, p, lane, tiles_n);
  if (threadIdx.x == 0) {
    for (int i = 0; i < STAGES4; ++i) { mbar_init(&s.full[i], 1); mbar_init(&s.empty[i], 4); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  cluster_sync();
  const int total = s.cum[p.experts];
  if (wg == 0) {
    if (warp == 0 && lane == 0) {
      int stage = 0;
      uint32_t phase = 0;
      for (int ct = cluster; ct < total; ct += clusters) {
        const Tile t = decode4(s, ct, p.experts, tiles_n, rank);
        const int brow = t.e * p.n + t.n0 + static_cast<int>(rank) * (BN / 2);
        for (int kt = 0; kt < kt_count; ++kt) {
          mbar_wait(&s.empty[stage], phase ^ 1);
          mbar_expect_tx(&s.full[stage], A_BYTES + B_BYTES);
          tma_a(s.a[stage], &map_a, kt * BK, t.row0, &s.full[stage]);
          tma_b(s.b[stage] + rank * B_HALF, &map_b, kt * BK, brow, &s.full[stage], 0x3);
          if (++stage == STAGES4) { stage = 0; phase ^= 1; }
        }
      }
    }
  } else {
    const int cw = wg - 1, tid = threadIdx.x % 128, q = tid / 32;
    uint16_t* st = s.st[4 * cw + q];
    const int mrow = lane & 7, mi = lane >> 3;
    int stage = 0;
    uint32_t phase = 0;
    for (int ct = cluster; ct < total; ct += clusters) {
      const Tile t = decode4(s, ct, p.experts, tiles_n, rank);
      const int wrow0 = t.row0 + 64 * cw;
      float acc[128];
#pragma unroll
      for (int i = 0; i < 128; ++i) acc[i] = 0.0f;
      int prev = 0;
      for (int kt = 0; kt < kt_count; ++kt) {
        mbar_wait(&s.full[stage], phase);
        fence_acc(acc);
        wgmma_fence();
        const uint64_t da = desc_of(s.a[stage] + cw * (64 * BK * 2)), db = desc_of(s.b[stage]);
#pragma unroll
        for (int kk = 0; kk < BK / 16; ++kk) wgmma_256(acc, da + 2 * kk, db + 2 * kk, (kt | kk) != 0);
        wgmma_commit();
        fence_acc(acc);
        if (kt > 0) {
          wgmma_wait<1>();
          fence_acc(acc);
          if (tid == 0) { mbar_arrive_cluster(&s.empty[prev], 0); mbar_arrive_cluster(&s.empty[prev], 1); }
        }
        prev = stage;
        if (++stage == STAGES4) { stage = 0; phase ^= 1; }
      }
      wgmma_wait<0>();
      fence_acc(acc);
      if (tid == 0) { mbar_arrive_cluster(&s.empty[prev], 0); mbar_arrive_cluster(&s.empty[prev], 1); }
#pragma unroll
      for (int cb = 0; cb < 4; ++cb) {
#pragma unroll
        for (int m4 = 0; m4 < 4; ++m4) {
          const int j0 = 8 * cb + 2 * m4;
          const uint32_t r0 = pack_bf16x2(acc[4 * j0], acc[4 * j0 + 1]);
          const uint32_t r1 = pack_bf16x2(acc[4 * j0 + 2], acc[4 * j0 + 3]);
          const uint32_t r2 = pack_bf16x2(acc[4 * j0 + 4], acc[4 * j0 + 5]);
          const uint32_t r3 = pack_bf16x2(acc[4 * j0 + 6], acc[4 * j0 + 7]);
          const uint32_t addr = smem_u32(st + (8 * (mi & 1) + mrow) * PITCH4 + 8 * (2 * m4 + (mi >> 1)));
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
                       ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
        }
        __syncwarp();
#pragma unroll
        for (int it = 0; it < 4; ++it) {
          const int r = 4 * it + (lane >> 3), row = wrow0 + 16 * q + r;
          if (row < t.end) {
            const uint4 v = *reinterpret_cast<const uint4*>(st + r * PITCH4 + 8 * (lane & 7));
            *reinterpret_cast<uint4*>(p.out + static_cast<int64_t>(row) * p.n + t.n0 + 64 * cb + 8 * (lane & 7)) = v;
          }
        }
        __syncwarp();
      }
    }
  }
  __syncwarp();
  cluster_sync();
}

static_assert(sizeof(Smem) + 1024 <= 227 * 1024 && sizeof(Smem4) + 1024 <= 227 * 1024, "one thread block's shared memory");
static inline PFN_cuTensorMapEncodeTiled_v12000 encode_tiled() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = [] {
    void* ptr = nullptr;
    cudaDriverEntryPointQueryResult result;
    const auto err = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &result);
    if (err != cudaSuccess || result != cudaDriverEntryPointSuccess || ptr == nullptr)
      throw std::runtime_error("bv_mgx: cuTensorMapEncodeTiled entry point unavailable");
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
  }();
  return fn;
}

static inline CUtensorMap bf16_map(const void* base, uint64_t rows, uint64_t k, uint32_t box_rows) {
  CUtensorMap map;
  const cuuint64_t dims[2] = {k, rows};
  const cuuint64_t strides[1] = {k * 2};
  const cuuint32_t box[2] = {static_cast<cuuint32_t>(BK), box_rows};
  const cuuint32_t elem[2] = {1, 1};
  const CUresult r = encode_tiled()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base), dims, strides,
                                    box, elem, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                    CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) throw std::runtime_error("bv_mgx: cuTensorMapEncodeTiled failed " + std::to_string(r));
  return map;
}

#undef DEV

template <class KERNEL>
static inline int64_t grid_of(KERNEL kernel, size_t smem) {
  cudaLaunchConfig_t config = {};
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 2; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
  config.gridDim = dim3(2);
  config.blockDim = dim3(THREADS);
  config.dynamicSmemBytes = smem;
  config.attrs = attr;
  config.numAttrs = 1;
  int clusters = 0;
  if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)) != cudaSuccess) return -2;
  if (cudaOccupancyMaxActiveClusters(&clusters, kernel, &config) != cudaSuccess) return -2;
  return clusters < 1 ? -2 : 2 * clusters;
}

inline int64_t grid(int64_t swiglu) {
  return swiglu ? grid_of(gemm_kernel, sizeof(Smem) + 1024) : grid_of(plain4_kernel, sizeof(Smem4) + 1024);
}

inline void run(tvm::ffi::TensorView xs, tvm::ffi::TensorView w, int64_t out, int64_t y, int64_t amax, int64_t offsets, int64_t dst2src, int64_t gammas, int64_t x_amax, int64_t w_amax, int64_t w_den, int64_t top_k, int64_t swiglu, int64_t grid_) {
  const int64_t rows = xs.shape()[0], k = xs.shape()[1], experts = w.shape()[0], n = w.shape()[1];
  if (xs.ndim() != 2 || w.ndim() != 3 || w.shape()[2] != k || k % BK || n % BN || experts < 1 || experts > MAX_EXPERTS || experts * n >= (1ll << 31) || top_k < 1 || grid_ < 2 || grid_ % 2)
    throw std::runtime_error("bv_mgx: shape");
  if (!offsets || (swiglu ? !(y && amax && dst2src && gammas && x_amax && w_amax && w_den) : !out)) throw std::runtime_error("bv_mgx: operands");
  if (rows == 0) return;
  auto ptr = [](int64_t a) { return reinterpret_cast<void*>(a); };
  Params p = {};
  p.out = static_cast<uint16_t*>(ptr(out));
  p.y = static_cast<uint16_t*>(ptr(y));
  p.amax = static_cast<uint32_t*>(ptr(amax));
  p.offsets = static_cast<const int32_t*>(ptr(offsets));
  p.dst2src = static_cast<const int32_t*>(ptr(dst2src));
  p.gammas = static_cast<const float*>(ptr(gammas));
  p.x_amax = static_cast<const float*>(ptr(x_amax));
  p.w_amax = static_cast<const float*>(ptr(w_amax));
  p.w_den = static_cast<const float*>(ptr(w_den));
  p.experts = static_cast<int>(experts);
  p.n = static_cast<int>(n);
  p.k = static_cast<int>(k);
  p.top_k = static_cast<int>(top_k);
  p.swiglu = swiglu ? 1 : 0;
  const CUtensorMap map_a = bf16_map(xs.data_ptr(), static_cast<uint64_t>(rows), static_cast<uint64_t>(k), BM);
  const CUtensorMap map_b = bf16_map(w.data_ptr(), static_cast<uint64_t>(experts * n), static_cast<uint64_t>(k), BN / 2);
  const dim3 blocks(static_cast<uint32_t>(grid_));
  if (swiglu)
    host::LaunchKernel(blocks, THREADS, xs.device(), sizeof(Smem) + 1024).enable_cluster(dim3(2, 1, 1))(gemm_kernel, map_a, map_b, p);
  else
    host::LaunchKernel(blocks, THREADS, xs.device(), sizeof(Smem4) + 1024).enable_cluster(dim3(2, 1, 1))(plain4_kernel, map_a, map_b, p);
}
}
