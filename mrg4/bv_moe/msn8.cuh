#pragma once
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace sglang::bv_msn8 {

constexpr int BF = 128, BK = 64, THREADS = 384, NN = 2304, MAX_EXPERTS = 96, STREAMERS = 3;
constexpr int SUB = 64, CMAX = 3, CHUNK = SUB * CMAX;
constexpr int SLOTS = 16, SLOT_BYTES = SUB * BK * 2, SLOT_HALF = SLOT_BYTES / 2;
constexpr int PITCH = 72;
constexpr int R = 3, U = 6, PFD = 8;
constexpr int TILES_F = NN / (2 * BF);
constexpr int WROW = 4 * NN, SROW = NN / 2;
constexpr int WTILE = 256, STILE = 32;
constexpr float RAW = 1.0f / 448.0f;
constexpr int LAUNCH_REGS = 65536 / THREADS / 8 * 8;
constexpr int CREG = 216, PREG = (LAUNCH_REGS * THREADS - 2 * 128 * CREG) / 128 / 8 * 8;

struct alignas(1024) Smem {
  uint8_t x[SLOTS][SLOT_BYTES];
  alignas(128) uint16_t st[2][CHUNK * PITCH];
  float gm[CHUNK];
  uint64_t full[SLOTS], empty[SLOTS], sready, sfree;
  int off[MAX_EXPERTS + 1];
  int cum[CMAX][MAX_EXPERTS + 1];
  int base[CMAX + 1];
};

struct Params {
  const uint32_t* words;
  const uint32_t* scales;
  uint16_t* out;
  uint16_t* y;
  const int32_t* offsets;
  const int32_t* dst2src;
  const float* gammas;
  const uint32_t* words2;
  const uint32_t* scales2;
  int experts, k, n0;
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

DEV void tma_x(void* dst, const CUtensorMap* map, int x, int y, uint64_t* bar, uint16_t mask) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster"
               " [%0], [%1, {%4, %5}], [%2], %3;"
               ::"r"(smem_u32(dst)), "l"(map), "r"(smem_u32(bar)), "h"(mask), "r"(x), "r"(y) : "memory");
}

DEV void l2_prefetch(const void* p, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");
}

DEV void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}

DEV void bar_sync(int id, int threads) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(threads) : "memory"); }
DEV void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int W> DEV void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(W) : "memory"); }
DEV void fence_a(uint32_t (&a)[4]) {
  asm volatile("" : "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])::"memory");
}

DEV uint64_t desc_of(const void* p) {
  return (static_cast<uint64_t>((smem_u32(p) & 0x3FFFF) >> 4)) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}

DEV uint32_t ld_nc(const uint32_t* p) {
  uint32_t r;
  asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
}

DEV void ld_nc2(uint32_t (&w)[2], const uint32_t* p) {
  asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(w[0]), "=r"(w[1]) : "l"(p));
}

DEV void wgmma_rs(float (&d)[32], const uint32_t (&a)[4], uint64_t desc_b, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b), "r"(scale_d));
}

DEV void wgmma_rsn(float (&d)[32], const uint32_t (&a)[4], uint64_t desc_b, int scale_d) { wgmma_rs(d, a, desc_b, scale_d); }
DEV void wgmma_rsn(float (&d)[64], const uint32_t (&a)[4], uint64_t desc_b, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
        "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
        "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
        "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
        "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
        "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
        "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b), "r"(scale_d));
}

DEV void wgmma_rsn(float (&d)[96], const uint32_t (&a)[4], uint64_t desc_b, int scale_d) {
  asm volatile(
      "{\n.reg .pred p;\nsetp.ne.b32 p, %101, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, {%96, %97, %98, %99}, %100, p, 1, 1, 0;\n}\n"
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
        "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b), "r"(scale_d));
}

struct Slots { int pos; uint32_t phase; };
DEV int alloc_stage(Slots& q, int c) {
  if (q.pos + c > SLOTS) q.pos = 0;
  const int s0 = q.pos;
  q.pos += c;
  return s0;
}

template <int N> DEV void fence_accn(float (&d)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(d[i])::"memory");
}

DEV uint32_t prmt(uint32_t x, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(x), "r"(0u), "r"(sel));
  return r;
}

DEV uint32_t pair02(uint32_t w) { return ((w << 4) & 0x07F007F0u) | ((w << 8) & 0x80008000u); }
DEV uint32_t pair13(uint32_t w) { return ((w >> 4) & 0x07F007F0u) | (w & 0x80008000u); }
DEV uint32_t block_exponent(uint32_t raw) {
  if ((raw & 0x7FFFFFFFu) > 0x7F800000u) return 255u;
  if (raw <= 0x00400000u) return 0u;
  const uint32_t e = ((raw + 0x007FFFFFu) & 0x7F800000u) >> 23;
  return e < 254u ? e : 254u;
}

DEV uint32_t inverse_bits(uint32_t e) { return e == 255u ? 0u : (254u - e) << 23; }
DEV uint32_t scale_bits(uint32_t e) { return e == 0u ? 0x00400000u : e << 23; }
DEV uint32_t e4m3_bits(uint32_t b) { return ((b & 0x80u) << 24) | ((b & 0x7Fu) << 20); }
DEV float mul_rn(float a, float b) { float r; asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
DEV float fma_rn(float a, float b, float c) {
  float r; asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c)); return r;
}

DEV float neg(float a) { float r; asm("neg.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
DEV float abs_f(float a) { float r; asm("abs.f32 %0, %1;" : "=f"(r) : "f"(a)); return r; }
DEV float max_f(float a, float b) { float r; asm("max.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
DEV float min_f(float a, float b) { float r; asm("min.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
DEV float tanh_approx(float x) { float r; asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
DEV float sigmoid(float x) {
  float r;
  asm("{\n.reg .f32 t;\nmul.rn.f32 t, %1, 0fBFB8AA3B;\nex2.approx.ftz.f32 t, t;\nadd.rn.f32 t, t, 0f3F800000;\n"
      "rcp.approx.ftz.f32 %0, t;\n}" : "=f"(r) : "f"(x));
  return r;
}

DEV uint32_t bf16_bits(float x) { uint16_t h; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x)); return h; }
DEV uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r;
}

DEV uint32_t pack_e4m3x2(float lo, float hi) {
  uint16_t h; asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(h) : "f"(hi), "f"(lo)); return h;
}

DEV uint32_t mul_bf16x2(uint32_t a, uint32_t b) { uint32_t r; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r; }
DEV float over25(float up) {
  const float q = mul_rn(up, 0.04f);
  if ((__float_as_uint(up) & 0x7FFFFFFFu) == 0x7F800000u) return q;
  return fma_rn(neg(fma_rn(q, 25.0f, neg(up))), 0.04f, q);
}

DEV float swiglu_value(uint32_t pair, float gamma) {
  const float gate = __uint_as_float(pair << 16), up = __uint_as_float(pair & 0xFFFF0000u);
  const float sig = sigmoid(gate);
  const float g = mul_rn(4.0f, tanh_approx(mul_rn(gate, 0.25f)));
  const float u = mul_rn(25.0f, tanh_approx(over25(up)));
  return __uint_as_float(bf16_bits(mul_rn(mul_rn(mul_rn(g, sig), u), gamma)) << 16);
}

DEV uint32_t mxfp8_pair(float a, float b, float inv, float scale) {
  const uint32_t h = pack_e4m3x2(min_f(max_f(mul_rn(a, inv), -448.0f), 448.0f), min_f(max_f(mul_rn(b, inv), -448.0f), 448.0f));
  const float x = mul_rn(__uint_as_float(e4m3_bits(h & 0xFFu)), 0x1p120f), y = mul_rn(__uint_as_float(e4m3_bits(h >> 8)), 0x1p120f);
  return pack_bf16x2(mul_rn(x, scale), mul_rn(y, scale));
}

struct Item { int e, row0, end, c, f0; };
DEV int item_at(int n, int cluster, int clusters) { return n * clusters + ((n & 1) ? clusters - 1 - cluster : cluster); }
DEV Item decode_item(const Smem& s, int it, int experts, uint32_t rank) {
  int b = 0;
#pragma unroll
  for (int i = 1; i < CMAX; ++i) b += it >= s.base[i];
  const int local = it - s.base[b];
  const int ci = local / TILES_F, tile = local - ci * TILES_F;
  int lo = 0, hi = experts;
  while (hi - lo > 1) {
    const int mid = (lo + hi) >> 1;
    if (s.cum[b][mid] <= ci) lo = mid; else hi = mid;
  }
  Item t;
  t.e = lo;
  const int start = s.off[lo], stop = s.off[lo + 1];
  if (b == 0) {
    t.row0 = start + (ci - s.cum[0][lo]) * CHUNK;
    t.end = min(t.row0 + CHUNK, stop);
    t.c = CMAX;
  } else {
    t.row0 = start + (stop - start) / CHUNK * CHUNK;
    t.end = stop;
    t.c = CMAX - b;
  }
  t.f0 = tile * (2 * BF) + static_cast<int>(rank) * BF;
  return t;
}

DEV void plan(Smem& s, const Params& p, int warp, int lane) {
  if (warp == 0) {
    const int base = __ldg(p.offsets);
    constexpr int EPL = 3;
    static_assert(EPL * 32 >= MAX_EXPERTS, "a lane plans three experts");
    int c[EPL][CMAX];
#pragma unroll
    for (int j = 0; j < EPL; ++j) {
      const int e = EPL * lane + j;
      const int n = e < p.experts ? __ldg(p.offsets + e + 1) - __ldg(p.offsets + e) : 0;
      const int r = (n % CHUNK + SUB - 1) / SUB;
#pragma unroll
      for (int b = 0; b < CMAX; ++b) c[j][b] = b == 0 ? n / CHUNK + (r == CMAX ? 1 : 0) : (r == CMAX - b ? 1 : 0);
      if (e < p.experts) s.off[e] = __ldg(p.offsets + e) - base;
    }
    if (lane == 0) s.off[p.experts] = __ldg(p.offsets + p.experts) - base;
    int items = 0;
#pragma unroll
    for (int b = 0; b < CMAX; ++b) {
      int run = c[0][b] + c[1][b] + c[2][b];
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int v = __shfl_up_sync(0xFFFFFFFFu, run, d);
        if (lane >= d) run += v;
      }
      int at = run;
#pragma unroll
      for (int j = EPL - 1; j >= 0; --j) {
        if (EPL * lane + j < p.experts) s.cum[b][EPL * lane + j + 1] = at;
        at -= c[j][b];
      }
      if (lane == 0) { s.cum[b][0] = 0; s.base[b] = items; }
      items += TILES_F * __shfl_sync(0xFFFFFFFFu, run, 31);
    }
    if (lane == 0) s.base[CMAX] = items;
  }
  if (threadIdx.x == 0) {
    for (int i = 0; i < SLOTS; ++i) { mbar_init(&s.full[i], 1); mbar_init(&s.empty[i], 4); }
    mbar_init(&s.sready, 2);
    mbar_init(&s.sfree, STREAMERS);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  cluster_sync();
}

DEV void prefetch_stage(const Params& p, const Item& t, int kt, int kb_count) {
  const bool second = t.e >= p.n0;
  const size_t row = static_cast<size_t>(second ? t.e - p.n0 : t.e) * kb_count + 4 * kt;
  const uint32_t* w = (second ? p.words2 : p.words) + row * WROW + (t.f0 / 64) * WTILE;
  const uint32_t* sc = (second ? p.scales2 : p.scales) + (row / 2) * SROW + (t.f0 / 64) * STILE;
#pragma unroll
  for (int r = 0; r < 4; ++r) l2_prefetch(w + r * WROW, 2048);
#pragma unroll
  for (int r = 0; r < 2; ++r) l2_prefetch(sc + r * SROW, 256);
}

DEV void produce(Smem& s, const CUtensorMap* map, const Params& p, int total, uint32_t rank) {
  const int cluster = blockIdx.x / 2, clusters = gridDim.x / 2, kt_count = p.k / BK, kb_count = p.k / 16;
  int it = item_at(0, cluster, clusters);
  if (it >= total) return;
  Item t = decode_item(s, it, p.experts, rank);
  for (int kt = 0; kt < PFD && kt < kt_count; ++kt) prefetch_stage(p, t, kt, kb_count);
  Slots q = {0, 0u};
  for (int n = 1; it < total; ++n) {
    const int nit = item_at(n, cluster, clusters);
    const bool more = nit < total;
    const Item nt = more ? decode_item(s, nit, p.experts, rank) : t;
    for (int kt = 0; kt < kt_count; ++kt) {
      if (kt + PFD < kt_count) prefetch_stage(p, t, kt + PFD, kb_count);
      else if (more && kt + PFD - kt_count < kt_count) prefetch_stage(p, nt, kt + PFD - kt_count, kb_count);
      const int s0 = alloc_stage(q, t.c);
      for (int c = 0; c < t.c; ++c) {
        const int slot = s0 + c;
        mbar_wait(&s.empty[slot], ((q.phase >> slot) & 1) ^ 1);
        q.phase ^= 1u << slot;
        mbar_expect_tx(&s.full[slot], SLOT_BYTES);
        tma_x(s.x[slot] + rank * SLOT_HALF, map, kt * BK, t.row0 + c * SUB + static_cast<int>(rank) * (SUB / 2),
              &s.full[slot], 0x3);
      }
    }
    it = nit;
    t = nt;
  }
}

DEV void stream(Smem& s, const Params& p, int total, uint32_t rank, int sw, int lane) {
  const int cluster = blockIdx.x / 2, clusters = gridDim.x / 2, stid = 32 * sw + lane;
  const int gbase = __ldg(p.offsets);
  int tile_i = 0;
  for (int n = 0;; ++n, ++tile_i) {
    const int it = item_at(n, cluster, clusters);
    if (it >= total) break;
    const Item t = decode_item(s, it, p.experts, rank);
    const int toks = t.c * SUB;
    for (int tok = stid; tok < toks; tok += 32 * STREAMERS)
      s.gm[tok] = t.row0 + tok < t.end ? __ldg(p.gammas + __ldg(p.dst2src + gbase + t.row0 + tok)) : 0.0f;
    bar_sync(3, 32 * STREAMERS);
    mbar_wait(&s.sready, tile_i & 1);
    for (int b4 = 4 * sw; b4 < 2 * toks; b4 += 4 * STREAMERS) {
      const int seg = b4 + (lane >> 3), c = seg >= toks ? 1 : 0, tok = seg - c * toks, row = t.row0 + tok;
      const float gm = s.gm[tok];
      const uint4 v = *reinterpret_cast<const uint4*>(s.st[c] + tok * PITCH + 8 * (lane & 7));
      const float y0 = swiglu_value(v.x, gm), y1 = swiglu_value(v.y, gm), y2 = swiglu_value(v.z, gm), y3 = swiglu_value(v.w, gm);
      float m = max_f(max_f(abs_f(y0), abs_f(y1)), max_f(abs_f(y2), abs_f(y3)));
      m = max_f(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1));
      m = max_f(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2));
      m = max_f(m, __shfl_xor_sync(0xFFFFFFFFu, m, 4));
      const uint32_t e = block_exponent(__float_as_uint(mul_rn(m, RAW)));
      const float inv = __uint_as_float(inverse_bits(e)), scale = __uint_as_float(scale_bits(e));
      const uint32_t q01 = mxfp8_pair(y0, y1, inv, scale), q23 = mxfp8_pair(y2, y3, inv, scale);
      if (row < t.end) {
        uint16_t* dst = p.y + static_cast<int64_t>(row) * (NN / 2) + (t.f0 + 64 * c) / 2 + 4 * (lane & 7);
        asm volatile("st.global.v2.u32 [%0], {%1, %2};" ::"l"(dst), "r"(q01), "r"(q23) : "memory");
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(&s.sfree);
    bar_sync(3, 32 * STREAMERS);
  }
}

constexpr int NB = 2;

struct Ring {
  uint32_t rw[R][4][2], rs[R], a[NB][4][4];
  const uint32_t* lw;
  const uint32_t* ls;
};

DEV int c_wg() { return static_cast<int>(threadIdx.x >> 7) - 1; }
DEV int c_wq() { return static_cast<int>(threadIdx.x >> 5) & 3; }
DEV int c_tid() { return static_cast<int>(threadIdx.x) & 127; }
DEV int c_lane() { return static_cast<int>(threadIdx.x) & 31; }
DEV const uint32_t* item_words(const Params& p, const Item& t, int kb_count) {
  const bool second = t.e >= p.n0;
  return (second ? p.words2 : p.words) + static_cast<size_t>(second ? t.e - p.n0 : t.e) * kb_count * WROW + (t.f0 / 64 + c_wg()) * WTILE + 8 * c_lane() + 2 * c_wq();
}

DEV const uint32_t* item_scales(const Params& p, const Item& t, int kb_count) {
  const int lane = c_lane();
  const bool second = t.e >= p.n0;
  return (second ? p.scales2 : p.scales) + static_cast<size_t>(second ? t.e - p.n0 : t.e) * (kb_count / 2) * SROW + (t.f0 / 64 + c_wg()) * STILE + (lane & 1) * SROW + 4 * (lane >> 2) + c_wq();
}

DEV void decode_stage(const uint32_t (&w)[4][2], uint32_t sw, uint32_t (&a)[4][4]) {
  const int lane = c_lane();
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const uint32_t s = __shfl_sync(0xFFFFFFFFu, sw, (lane & ~1) | j), s_g = prmt(s, 0x1010u), s_g8 = prmt(s, 0x3232u);
#pragma unroll
    for (int kk = 2 * j; kk < 2 * j + 2; ++kk) {
      a[kk][0] = mul_bf16x2(pair02(w[kk][0]), s_g);
      a[kk][1] = mul_bf16x2(pair02(w[kk][1]), s_g8);
      a[kk][2] = mul_bf16x2(pair13(w[kk][0]), s_g);
      a[kk][3] = mul_bf16x2(pair13(w[kk][1]), s_g8);
    }
  }
}

template <int C> DEV void release_range(Smem& s, int s0) {
#pragma unroll
  for (int cc = 0; cc < C; ++cc) {
    mbar_arrive_cluster(&s.empty[s0 + cc], 0);
    mbar_arrive_cluster(&s.empty[s0 + cc], 1);
  }
}

template <int N> DEV void stage_tile_at(float (&acc)[N], int cc, uint16_t* stile, int wq, int lane) {
  const int mrow = lane & 7, mi = lane >> 3;
#pragma unroll
  for (int q = 0; q < SUB / 16; ++q) {
    const int j = 32 * cc / 4 + 2 * q;
    const uint32_t r0 = pack_bf16x2(acc[4 * j], acc[4 * j + 1]);
    const uint32_t r1 = pack_bf16x2(acc[4 * j + 2], acc[4 * j + 3]);
    const uint32_t r2 = pack_bf16x2(acc[4 * j + 4], acc[4 * j + 5]);
    const uint32_t r3 = pack_bf16x2(acc[4 * j + 6], acc[4 * j + 7]);
    const int tok = 8 * (2 * q + (mi >> 1)) + mrow;
    const uint32_t addr = smem_u32(stile + tok * PITCH + 16 * wq + 8 * (mi & 1));
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                 ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
  }
}

template <bool SWIGLU, int C>
DEV void run_item(Smem& s, const Params& p, const Item& t, int nit, int total, uint32_t rank, Ring& g, Slots& q, int tile_i) {
  const int kt_count = p.k / BK, kb_count = p.k / 16;
  const uint64_t d0 = desc_of(s.x[0]);
  float acc[32 * C];
#pragma unroll
  for (int i = 0; i < 32 * C; ++i) acc[i] = 0.0f;
  int prev = 0;
  for (int s0 = 0; s0 < kt_count; s0 += U) {
#pragma unroll
    for (int v = 0; v < U; ++v) {
      const int sg = s0 + v, cur = v & 1, nxt = cur ^ 1;
      if (sg == kt_count - R) {
        const Item nt = nit < total ? decode_item(s, nit, p.experts, rank) : t;
        g.lw = item_words(p, nt, kb_count);
        g.ls = item_scales(p, nt, kb_count);
      }
      const int sl = alloc_stage(q, C);
#pragma unroll
      for (int cc = 0; cc < C; ++cc) {
        mbar_wait(&s.full[sl + cc], (q.phase >> (sl + cc)) & 1);
        q.phase ^= 1u << (sl + cc);
      }
      fence_accn(acc);
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) fence_a(g.a[cur][kk]);
      wgmma_fence();
      const uint64_t db = d0 + static_cast<uint64_t>(sl * (SLOT_BYTES >> 4));
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) wgmma_rsn(acc, g.a[cur][kk], db + 2 * kk, (sg | kk) != 0);
      wgmma_commit();
      fence_accn(acc);
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) fence_a(g.a[cur][kk]);
      wgmma_wait<1>();
      fence_accn(acc);
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) fence_a(g.a[nxt][kk]);
      if (sg != 0 && c_tid() == 0) release_range<C>(s, prev);
      decode_stage(g.rw[(v + 1) % R], g.rs[(v + 1) % R], g.a[nxt]);
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) ld_nc2(g.rw[v % R][kk], g.lw + kk * WROW);
      g.rs[v % R] = ld_nc(g.ls);
      g.lw += 4 * WROW;
      g.ls += 2 * SROW;
      prev = sl;
    }
  }
  wgmma_wait<0>();
  fence_accn(acc);
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) { fence_a(g.a[0][kk]); fence_a(g.a[1][kk]); }
  const int wc = c_wg(), tid = c_tid(), wq = c_wq(), lane = c_lane();
  if (tid == 0) release_range<C>(s, prev);
  uint16_t* stile = s.st[wc];
  if constexpr (SWIGLU) {
    if (tid == 0 && tile_i > 0) mbar_wait(&s.sfree, (tile_i - 1) & 1);
    bar_sync(1 + wc, 128);
#pragma unroll
    for (int cc = 0; cc < C; ++cc) stage_tile_at(acc, cc, stile + cc * SUB * PITCH, wq, lane);
    bar_sync(1 + wc, 128);
    if (tid == 0) mbar_arrive(&s.sready);
  } else {
#pragma unroll
    for (int cc = 0; cc < C; ++cc) stage_tile_at(acc, cc, stile + cc * SUB * PITCH, wq, lane);
    bar_sync(1 + wc, 128);
#pragma unroll 4
    for (int i = 0; i < C * SUB / 16; ++i) {
      const int tok = 16 * i + 4 * wq + (lane >> 3);
      if (t.row0 + tok < t.end) {
        const uint4 v = *reinterpret_cast<const uint4*>(stile + tok * PITCH + 8 * (lane & 7));
        *reinterpret_cast<uint4*>(p.out + static_cast<int64_t>(t.row0 + tok) * NN + t.f0 + 64 * wc + 8 * (lane & 7)) = v;
      }
    }
    bar_sync(1 + wc, 128);
  }
}

template <bool SWIGLU>
__global__ void __launch_bounds__(THREADS, 1) gemm(const __grid_constant__ CUtensorMap map_x, const Params p) {
  static_assert(U % R == 0 && U % NB == 0, "static ring and A indices in an unrolled iteration");
  static_assert(2 * 128 * CREG + 128 * PREG <= LAUNCH_REGS * THREADS && PREG >= 24 && PREG % 8 == 0 &&
                PREG + 2 * CREG <= 512, "setmaxnreg split: the CTA's launch registers, 512 a lane a sub-partition");
  static_assert(CMAX >= 1 && CMAX <= 4, "one to four 64-token sub-chunks an item");
  extern __shared__ uint8_t raw[];
  Smem& s = *reinterpret_cast<Smem*>(raw + ((1024u - (smem_u32(raw) & 1023u)) & 1023u));
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, wg = threadIdx.x / 128;
  plan(s, p, warp, lane);
  if (wg == 0) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(PREG));
    if (warp == 0) {
      if (lane == 0) produce(s, &map_x, p, s.base[CMAX], cta_rank());
    } else if constexpr (SWIGLU) {
      stream(s, p, s.base[CMAX], cta_rank(), warp - 1, lane);
    }
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(CREG));
    const int total = s.base[CMAX], kb_count = p.k / 16;
    int it = item_at(0, blockIdx.x / 2, gridDim.x / 2);
    if (it < total) {
      Ring g;
      Item t = decode_item(s, it, p.experts, cta_rank());
      g.lw = item_words(p, t, kb_count);
      g.ls = item_scales(p, t, kb_count);
#pragma unroll
      for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) ld_nc2(g.rw[r][kk], g.lw + kk * WROW);
        g.rs[r] = ld_nc(g.ls);
        g.lw += 4 * WROW;
        g.ls += 2 * SROW;
      }
      decode_stage(g.rw[0], g.rs[0], g.a[0]);
      Slots count = {0, 0u};
      for (int n = 1, tile_i = 0; it < total; ++n, ++tile_i) {
        const int nit = item_at(n, blockIdx.x / 2, gridDim.x / 2);
        switch (t.c) {
          case 4: if constexpr (CMAX >= 4) run_item<SWIGLU, 4>(s, p, t, nit, total, cta_rank(), g, count, tile_i); break;
          case 3: if constexpr (CMAX >= 3) run_item<SWIGLU, 3>(s, p, t, nit, total, cta_rank(), g, count, tile_i); break;
          case 2: if constexpr (CMAX >= 2) run_item<SWIGLU, 2>(s, p, t, nit, total, cta_rank(), g, count, tile_i); break;
          default: run_item<SWIGLU, 1>(s, p, t, nit, total, cta_rank(), g, count, tile_i); break;
        }
        it = nit;
        if (it < total) t = decode_item(s, it, p.experts, cta_rank());
      }
    }
  }
  __syncwarp();
  cluster_sync();
}

static inline PFN_cuTensorMapEncodeTiled_v12000 encode_tiled() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = [] {
    void* ptr = nullptr;
    cudaDriverEntryPointQueryResult result;
    const auto err = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &result);
    if (err != cudaSuccess || result != cudaDriverEntryPointSuccess || ptr == nullptr)
      throw std::runtime_error("bv_msn8: cuTensorMapEncodeTiled entry point unavailable");
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
  }();
  return fn;
}

static inline CUtensorMap x_map(const void* base, uint64_t rows, uint64_t k) {
  CUtensorMap map;
  const cuuint64_t dims[2] = {k, rows};
  const cuuint64_t strides[1] = {k * 2};
  const cuuint32_t box[2] = {static_cast<cuuint32_t>(BK), static_cast<cuuint32_t>(SUB / 2)};
  const cuuint32_t elem[2] = {1, 1};
  const CUresult r = encode_tiled()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base), dims, strides,
                                    box, elem, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                    CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) throw std::runtime_error("bv_msn8: cuTensorMapEncodeTiled failed " + std::to_string(r));
  return map;
}

#undef DEV

template <bool SWIGLU>
int64_t grid() {
  constexpr size_t smem = sizeof(Smem) + 1024;
  cudaLaunchConfig_t config = {};
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 2; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
  config.gridDim = dim3(2);
  config.blockDim = dim3(THREADS);
  config.dynamicSmemBytes = smem;
  config.attrs = attr;
  config.numAttrs = 1;
  if (cudaFuncSetAttribute(gemm<SWIGLU>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)) != cudaSuccess) return -2;
  cudaFuncAttributes fa;
  if (cudaFuncGetAttributes(&fa, gemm<SWIGLU>) != cudaSuccess) return -2;
  if (fa.numRegs * THREADS < 2 * 128 * CREG + 128 * PREG) return -1;
  int clusters = 0;
  if (cudaOccupancyMaxActiveClusters(&clusters, gemm<SWIGLU>, &config) != cudaSuccess) return -2;
  return clusters < 1 ? -2 : 2 * clusters;
}

template <bool SWIGLU>
void run(tvm::ffi::TensorView xs, int64_t words, int64_t scales, int64_t words2, int64_t scales2, int64_t n0, int64_t experts, int64_t out, int64_t y, int64_t offsets, int64_t dst2src, int64_t gammas, int64_t grid_) {
  const int64_t rows = xs.shape()[0], k = xs.shape()[1];
  if (k % (U * BK) || k / BK < R || experts < 1 || experts > MAX_EXPERTS || n0 < 0 || n0 > experts || grid_ < 2) throw std::runtime_error("bv_msn8: shape");
  if (rows == 0) return;
  auto ptr = [](int64_t a) { return reinterpret_cast<void*>(a); };
  Params p = {};
  p.words = static_cast<const uint32_t*>(ptr(words));
  p.scales = static_cast<const uint32_t*>(ptr(scales));
  p.words2 = static_cast<const uint32_t*>(ptr(words2));
  p.scales2 = static_cast<const uint32_t*>(ptr(scales2));
  p.out = static_cast<uint16_t*>(ptr(out));
  p.y = static_cast<uint16_t*>(ptr(y));
  p.offsets = static_cast<const int32_t*>(ptr(offsets));
  p.dst2src = static_cast<const int32_t*>(ptr(dst2src));
  p.gammas = static_cast<const float*>(ptr(gammas));
  p.experts = static_cast<int>(experts);
  p.k = static_cast<int>(k);
  p.n0 = static_cast<int>(n0);
  const CUtensorMap map = x_map(xs.data_ptr(), static_cast<uint64_t>(rows), static_cast<uint64_t>(k));
  constexpr size_t smem = sizeof(Smem) + 1024;
  static const bool set = (cudaFuncSetAttribute(gemm<SWIGLU>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)), true);
  (void)set;
  host::LaunchKernel(dim3(static_cast<uint32_t>(grid_)), THREADS, xs.device(), smem).enable_cluster(dim3(2, 1, 1))(gemm<SWIGLU>, map, p);
}
}
