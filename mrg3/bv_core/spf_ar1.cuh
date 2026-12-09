#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace sglang::bv_spf_ar1 {

constexpr int BM = 128, BN = 256, BK = 64, STAGES = 4, THREADS = 384;
constexpr int A_BYTES = BM * BK * 2, B_BYTES = BN * BK * 2, B_HALF = B_BYTES / 2;
constexpr int PITCH = 72;
constexpr int D = 2;
constexpr int S = 2 * D;
constexpr int RING = 4;
constexpr int PW = 1;
constexpr int SW = 3 - PW;
constexpr int VBP = 8;
constexpr int VB = 8;
constexpr int R2 = 8;
constexpr int TILE_WORDS = BM * BN / 2;
constexpr int SLOT_WORDS = TILE_WORDS + 32;
constexpr uint32_t EMPTY = 0xFFFFFFFFu;

struct alignas(1024) Smem {
  uint8_t a[STAGES][A_BYTES];
  uint8_t b[STAGES][B_BYTES];
  alignas(128) uint16_t st[8][16 * PITCH];
  uint64_t full[STAGES], empty[STAGES], tfull[RING], tempty[RING], pushed[R2], cdone[R2];
};

struct Params {
  uint16_t* y;
  uint32_t* recv;
  uint32_t* peer;
  int* seq;
  unsigned long long timeout_ns;
  int rows, n, k, rank, site;
  int edge;  // SPF: -1 = all-reduce (bv_ar1); else reduce-scatter: rank 0 sums rows [0, edge), rank 1 [edge, rows)
};

// SPF: the tile-local rows [*b, *e) of tile rows [row0, row0 + valid) that rank `who` sums (all of them when edge < 0)
// r4ar1a: the row pair tile index k works on, alternating the top and the bottom half (a bijection on [0, pairs)).
// A reduce-scatter then pushes about every other tile on each rank instead of all of one half back to back (pair d:
// 496 -> 379 us at 32768 x 1536); every tile is computed and summed as before, so the bits do not change.
__device__ __forceinline__ int pair_of(int k, int pairs) { return (k & 1) ? pairs - 1 - (k >> 1) : (k >> 1); }

__device__ __forceinline__ void owned(const Params& p, int who, int row0, int valid, int* b, int* e) {
  if (p.edge < 0) {
    *b = 0;
    *e = valid;
    return;
  }
  const int lo = who == 0 ? 0 : p.edge, hi = who == 0 ? p.edge : p.rows;
  *b = min(max(lo - row0, 0), valid);
  *e = max(min(hi - row0, valid), *b);
}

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

DEV uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}

DEV float add_rn(float a, float b) { float r; asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
DEV uint32_t sum2(uint32_t a, uint32_t b) {
  return pack_bf16x2(add_rn(__uint_as_float(a << 16), __uint_as_float(b << 16)),
                     add_rn(__uint_as_float(a & 0xFFFF0000u), __uint_as_float(b & 0xFFFF0000u)));
}

DEV uint4 ld_v4(const void* p) {
  uint4 v;
  asm volatile("ld.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)
               : "memory");
  return v;
}

DEV void st_v4(void* p, uint4 v) {
  asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

DEV uint4 ld_sys_v4(const void* p) {
  uint4 v;
  asm volatile("ld.relaxed.sys.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p) : "memory");
  return v;
}

DEV void st_sys_v4(void* p, uint4 v) {
  asm volatile("st.relaxed.sys.global.v4.b32 [%0], {%1, %2, %3, %4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

DEV uint4 ld_acquire_v4(const void* p) {
  uint4 v;
  asm volatile("ld.acquire.sys.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p) : "memory");
  return v;
}

DEV void fence_acq_rel_sys() { asm volatile("fence.acq_rel.sys;" ::: "memory"); }
DEV uint64_t now_ns() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEV void bound(uint64_t t0, unsigned long long timeout_ns) {
  if (now_ns() - t0 > timeout_ns) asm volatile("trap;");
}

DEV uint32_t sendable(uint32_t w) { return w == EMPTY ? 0x7FFF7FFFu : w; }
DEV bool same(uint4 a, uint4 b) { return (a.x == b.x) & (a.y == b.y) & (a.z == b.z) & (a.w == b.w); }
DEV bool unarrived(uint4 v) { return (v.x == EMPTY) | (v.y == EMPTY) | (v.z == EMPTY) | (v.w == EMPTY); }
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

DEV void push_rows(const Params& p, int row0, int n0, int begin, int valid, uint32_t* slot, int w, int lane) {
  for (int j0 = 0; begin + w + PW * j0 < valid; j0 += VBP) {
    uint4 v[VBP];
#pragma unroll
    for (int b = 0; b < VBP; ++b) {
      const int r = begin + w + PW * (j0 + b);
      if (r < valid) v[b] = ld_v4(p.y + static_cast<int64_t>(row0 + r) * p.n + n0 + 8 * lane);
    }
#pragma unroll
    for (int b = 0; b < VBP; ++b) {
      const int r = begin + w + PW * (j0 + b);
      if (r < valid)
        st_sys_v4(slot + (r * 32 + lane) * 4,
                  make_uint4(sendable(v[b].x), sendable(v[b].y), sendable(v[b].z), sendable(v[b].w)));
    }
  }
}

DEV void consume_tile(const Params& p, int row0, int n0, int begin, int valid, uint32_t* slot, uint4 key, int w, int lane) {
  uint4 seen = ld_acquire_v4(slot + TILE_WORDS);
  if (!same(seen, key)) {
    const uint64_t t0 = now_ns();
    do {
      bound(t0, p.timeout_ns);
      seen = ld_acquire_v4(slot + TILE_WORDS);
    } while (!same(seen, key));
  }
  for (int j0 = 0; begin + w + SW * j0 < valid; j0 += VB) {
    uint4 peer[VB], own[VB];
#pragma unroll
    for (int b = 0; b < VB; ++b) {
      const int r = begin + w + SW * (j0 + b);
      if (r < valid) {
        peer[b] = ld_sys_v4(slot + (r * 32 + lane) * 4);
        own[b] = ld_v4(p.y + static_cast<int64_t>(row0 + r) * p.n + n0 + 8 * lane);
      }
    }
#pragma unroll
    for (int b = 0; b < VB; ++b) {
      const int r = begin + w + SW * (j0 + b);
      if (r < valid) {
        if (unarrived(peer[b])) {
          const uint64_t t0 = now_ns();
          do {
            bound(t0, p.timeout_ns);
            peer[b] = ld_sys_v4(slot + (r * 32 + lane) * 4);
          } while (unarrived(peer[b]));
        }
        const uint4 a = p.rank == 0 ? own[b] : peer[b], c = p.rank == 0 ? peer[b] : own[b];
        st_v4(p.y + static_cast<int64_t>(row0 + r) * p.n + n0 + 8 * lane,
              make_uint4(sum2(a.x, c.x), sum2(a.y, c.y), sum2(a.z, c.z), sum2(a.w, c.w)));
        st_v4(slot + (r * 32 + lane) * 4, make_uint4(EMPTY, EMPTY, EMPTY, EMPTY));
      }
    }
  }
}

template <int EX>
__global__ void __launch_bounds__(THREADS, 1)
kernel(const __grid_constant__ CUtensorMap map_a, const __grid_constant__ CUtensorMap map_b, const Params p) {
  extern __shared__ uint8_t raw[];
  Smem& s = *reinterpret_cast<Smem*>((reinterpret_cast<uintptr_t>(raw) + 1023) & ~static_cast<uintptr_t>(1023));
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, wg = threadIdx.x / 128;
  const uint32_t rank = cta_rank();
  const int cluster = blockIdx.x / 2, clusters = gridDim.x / 2;
  const int tiles_n = p.n / BN, kt_count = p.k / BK;
  const int total = (p.rows + 2 * BM - 1) / (2 * BM) * tiles_n;
  if (threadIdx.x == 0) {
    for (int i = 0; i < STAGES; ++i) { mbar_init(&s.full[i], 1); mbar_init(&s.empty[i], 4); }
    for (int i = 0; i < RING; ++i) { mbar_init(&s.tfull[i], 256); mbar_init(&s.tempty[i], 32 * PW); }
    for (int i = 0; i < R2; ++i) { mbar_init(&s.pushed[i], 32 * PW); mbar_init(&s.cdone[i], 32 * SW); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  cluster_sync();
  if (wg == 0) {
    if (warp == 0) {
      if (lane == 0) {
        int stage = 0;
        uint32_t phase = 0;
        for (int ct = cluster; ct < total; ct += clusters) {
          const int row0 = pair_of(ct / tiles_n, (p.rows + 2 * BM - 1) / (2 * BM)) * (2 * BM) + static_cast<int>(rank) * BM, n0 = (ct % tiles_n) * BN;
          for (int kt = 0; kt < kt_count; ++kt) {
            mbar_wait(&s.empty[stage], phase ^ 1);
            mbar_expect_tx(&s.full[stage], A_BYTES + B_BYTES);
            tma_a(s.a[stage], &map_a, kt * BK, row0, &s.full[stage]);
            tma_b(s.b[stage] + rank * B_HALF, &map_b, kt * BK, n0 + static_cast<int>(rank) * (BN / 2), &s.full[stage],
                  0x3);
            if (++stage == STAGES) { stage = 0; phase ^= 1; }
          }
        }
      }
    } else if (EX) {
      const uint32_t u0 = static_cast<uint32_t>(p.seq[blockIdx.x]);
      const uint32_t k1 = static_cast<uint32_t>(p.rows) | static_cast<uint32_t>(p.edge + 1) << 16;
      const uint32_t k2 = static_cast<uint32_t>(p.n) | static_cast<uint32_t>(p.k) << 16;
      uint32_t* own = p.recv + static_cast<int64_t>(blockIdx.x) * S * SLOT_WORDS;
      uint32_t* peer = p.peer + static_cast<int64_t>(blockIdx.x) * S * SLOT_WORDS;
      if (warp <= PW) {
        const int w = warp - 1;
        int i = 0, j = 0;
        for (int ct = cluster; ct < total; ct += clusters, ++i) {
          const int row0 = pair_of(ct / tiles_n, (p.rows + 2 * BM - 1) / (2 * BM)) * (2 * BM) + static_cast<int>(rank) * BM, n0 = (ct % tiles_n) * BN;
          const int valid = min(BM, p.rows - row0);
          mbar_wait(&s.tfull[i % RING], (i / RING) & 1);
          mbar_arrive(&s.tempty[i % RING]);
          if (valid <= 0) continue;
          if (j >= D) mbar_wait(&s.cdone[(j - D) % R2], ((j - D) / R2) & 1);
          int pb, pe;
          owned(p, 1 - p.rank, row0, valid, &pb, &pe);
          push_rows(p, row0, n0, pb, pe, peer + ((u0 + static_cast<uint32_t>(j)) % S) * SLOT_WORDS, w, lane);
          mbar_arrive(&s.pushed[j % R2]);
          ++j;
        }
      } else {
        const int w = warp - 1 - PW;
        const bool kt = w == 0 && lane == 0;
        int uses = 0;
        for (int ct = cluster; ct < total; ct += clusters)
          if (p.rows - (pair_of(ct / tiles_n, (p.rows + 2 * BM - 1) / (2 * BM)) * (2 * BM) + static_cast<int>(rank) * BM) > 0) ++uses;
        if (kt) {
          fence_acq_rel_sys();
          for (int j = 0; j < D && j < uses; ++j) {
            const uint32_t u = u0 + static_cast<uint32_t>(j);
            st_sys_v4(peer + (u % S) * SLOT_WORDS + TILE_WORDS, make_uint4(u << 8 | p.site, k1, k2, gridDim.x));
          }
        }
        int j = 0;
        for (int ct = cluster; ct < total; ct += clusters) {
          const int row0 = pair_of(ct / tiles_n, (p.rows + 2 * BM - 1) / (2 * BM)) * (2 * BM) + static_cast<int>(rank) * BM, n0 = (ct % tiles_n) * BN;
          const int valid = min(BM, p.rows - row0);
          if (valid <= 0) continue;
          mbar_wait(&s.pushed[j % R2], (j / R2) & 1);
          const uint32_t u = u0 + static_cast<uint32_t>(j);
          uint32_t* slot = own + (u % S) * SLOT_WORDS;
          int cb, ce;
          owned(p, p.rank, row0, valid, &cb, &ce);
          consume_tile(p, row0, n0, cb, ce, slot, make_uint4(u << 8 | p.site, k1, k2, gridDim.x), w, lane);
          bar_sync(3, 32 * SW);
          if (kt) st_v4(slot + TILE_WORDS, make_uint4(EMPTY, EMPTY, EMPTY, EMPTY));
          mbar_arrive(&s.cdone[j % R2]);
          if (kt && j + D < uses) {
            fence_acq_rel_sys();
            const uint32_t un = u + static_cast<uint32_t>(D);
            st_sys_v4(peer + (un % S) * SLOT_WORDS + TILE_WORDS, make_uint4(un << 8 | p.site, k1, k2, gridDim.x));
          }
          ++j;
        }
        if (kt) p.seq[blockIdx.x] = static_cast<int>(u0 + static_cast<uint32_t>(uses));
      }
    }
  } else {
    const int cw = wg - 1, tid = threadIdx.x % 128, q = tid / 32;
    uint16_t* st = s.st[4 * cw + q];
    const int mrow = lane & 7, mi = lane >> 3;
    int stage = 0, i = 0;
    uint32_t phase = 0;
    for (int ct = cluster; ct < total; ct += clusters, ++i) {
      const int row0 = pair_of(ct / tiles_n, (p.rows + 2 * BM - 1) / (2 * BM)) * (2 * BM) + static_cast<int>(rank) * BM, n0 = (ct % tiles_n) * BN;
      const int wrow0 = row0 + 64 * cw;
      float acc[128];
#pragma unroll
      for (int j = 0; j < 128; ++j) acc[j] = 0.0f;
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
#pragma unroll
      for (int cb = 0; cb < 4; ++cb) {
#pragma unroll
        for (int m4 = 0; m4 < 4; ++m4) {
          const int j0 = 8 * cb + 2 * m4;
          const uint32_t r0 = pack_bf16x2(acc[4 * j0], acc[4 * j0 + 1]);
          const uint32_t r1 = pack_bf16x2(acc[4 * j0 + 2], acc[4 * j0 + 3]);
          const uint32_t r2 = pack_bf16x2(acc[4 * j0 + 4], acc[4 * j0 + 5]);
          const uint32_t r3 = pack_bf16x2(acc[4 * j0 + 6], acc[4 * j0 + 7]);
          const uint32_t addr = smem_u32(st + (8 * (mi & 1) + mrow) * PITCH + 8 * (2 * m4 + (mi >> 1)));
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
                       ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
        }
        __syncwarp();
#pragma unroll
        for (int it = 0; it < 4; ++it) {
          const int r = 4 * it + (lane >> 3), row = wrow0 + 16 * q + r;
          if (row < p.rows) {
            const uint4 v = *reinterpret_cast<const uint4*>(st + r * PITCH + 8 * (lane & 7));
            *reinterpret_cast<uint4*>(p.y + static_cast<int64_t>(row) * p.n + n0 + 64 * cb + 8 * (lane & 7)) = v;
          }
        }
        __syncwarp();
      }
      if (EX) {
        if (i >= RING) mbar_wait(&s.tempty[i % RING], ((i / RING) - 1) & 1);
        mbar_arrive(&s.tfull[i % RING]);
      }
    }
  }
  __syncwarp();
  cluster_sync();
}

static PFN_cuTensorMapEncodeTiled_v12000 encode_tiled() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = [] {
    void* ptr = nullptr;
    cudaDriverEntryPointQueryResult result;
    const auto err = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &result);
    if (err != cudaSuccess || result != cudaDriverEntryPointSuccess || ptr == nullptr)
      throw std::runtime_error("bv_spf_ar1: cuTensorMapEncodeTiled entry point unavailable");
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
  }();
  return fn;
}

static CUtensorMap bf16_map(const void* base, uint64_t rows, uint64_t k, uint64_t ld, uint32_t box_rows) {
  CUtensorMap map;
  const cuuint64_t dims[2] = {k, rows};
  const cuuint64_t strides[1] = {ld * 2};
  const cuuint32_t box[2] = {static_cast<cuuint32_t>(BK), box_rows};
  const cuuint32_t elem[2] = {1, 1};
  const CUresult r = encode_tiled()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base), dims, strides,
                                    box, elem, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                    CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) throw std::runtime_error("bv_spf_ar1: cuTensorMapEncodeTiled failed " + std::to_string(r));
  return map;
}

#undef DEV

int64_t grid() {
  constexpr size_t smem = sizeof(Smem) + 1024;
  if (cudaFuncSetAttribute(kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)) != cudaSuccess) return -1;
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
  if (cudaOccupancyMaxActiveClusters(&clusters, kernel<1>, &config) != cudaSuccess) return -2;
  return clusters < 1 ? -3 : 2 * clusters;
}

int64_t words() { return static_cast<int64_t>(S) * SLOT_WORDS; }
void run(tvm::ffi::TensorView a, tvm::ffi::TensorView w, int64_t lda, int64_t y, int64_t recv, int64_t peer, int64_t seq, int64_t rank, int64_t site, int64_t ctas, int64_t timeout_ms, int64_t edge) {
  const int64_t rows = a.shape()[0], k = a.shape()[1], n = w.shape()[0];
  if (edge < -1 || edge > rows || edge >= 32767) throw std::runtime_error("bv_spf_ar1: edge");
  auto at = [](const void* p) { return reinterpret_cast<uintptr_t>(p); };
  if (rows < 1 || rows > 32768 || k < BK || k % BK || k >= 32768 || n < BN || n % BN || n >= 65536 || w.shape()[1] != k || lda % 8 || lda < k || rows * n >= (1ll << 31) ||
      at(a.data_ptr()) % 16 || at(w.data_ptr()) % 16 || !y || y % 16)
    throw std::runtime_error("bv_spf_ar1: operands");
  if (!recv || recv % 128 || !peer || peer % 128 || !seq || (rank != 0 && rank != 1) || site < 0 || site >= 255 || ctas < 2 || ctas % 2 || timeout_ms < 1 || timeout_ms > 3600000) throw std::runtime_error("bv_spf_ar1: receive memory");
  auto ptr = [](int64_t p) { return reinterpret_cast<void*>(p); };
  Params p = {};
  p.y = static_cast<uint16_t*>(ptr(y));
  p.recv = static_cast<uint32_t*>(ptr(recv));
  p.peer = static_cast<uint32_t*>(ptr(peer));
  p.seq = static_cast<int*>(ptr(seq));
  p.timeout_ns = static_cast<unsigned long long>(timeout_ms) * 1000000ull;
  p.rows = static_cast<int>(rows);
  p.n = static_cast<int>(n);
  p.k = static_cast<int>(k);
  p.rank = static_cast<int>(rank);
  p.site = static_cast<int>(site);
  p.edge = static_cast<int>(edge);
  const CUtensorMap map_a = bf16_map(a.data_ptr(), static_cast<uint64_t>(rows), static_cast<uint64_t>(k), static_cast<uint64_t>(lda), BM);
  const CUtensorMap map_b = bf16_map(w.data_ptr(), static_cast<uint64_t>(n), static_cast<uint64_t>(k), static_cast<uint64_t>(k), BN / 2);
  host::LaunchKernel(dim3(static_cast<uint32_t>(ctas)), THREADS, a.device(), sizeof(Smem) + 1024).enable_cluster(dim3(2, 1, 1))(kernel<1>, map_a, map_b, p);
}
}
