#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace sglang::bv_wvc {

constexpr int kD = 128;
constexpr int kQlen = 8;
constexpr int kGroup = 3;
constexpr int kRows = kQlen * kGroup;
constexpr int kBlockN = 32;
constexpr int kMaxSplits = 16;
constexpr int kTileBytes = kBlockN * kD * 2;
constexpr int kOStride = kD + 4;
constexpr int kWarps = 4;
constexpr int kConsumers = 3;
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kNegLog2e = -1.4426950408889634f;

struct Params {
  const uint16_t* q;
  const uint16_t* k;
  const uint16_t* v;
  const int32_t* page_table;
  const int32_t* seqlens;
  const uint16_t* bias;
  const uint16_t* gate;
  const uint16_t* sinks;
  uint16_t* out;
  float* dbg_o;
  float* dbg_m;
  float* dbg_l;
  long long sq0, sq1, sk0, sk1, sk2, sb0, sb1, sg, ss, sy;
  int sp, batch, splits, window, extent, page, heads_k, tokens;
  float scale;
};

__device__ __forceinline__ float ex2_ftz(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float ex2_full(float x) {
  float y;
  asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float rcp_ftz(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float rcp_full(float x) {
  float y;
  asm("rcp.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float fma_rn(float a, float b, float c) {
  float y;
  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(y) : "f"(a), "f"(b), "f"(c));
  return y;
}

__device__ __forceinline__ float mul_rn(float a, float b) {
  float y;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
  return y;
}

__device__ __forceinline__ float add_rn(float a, float b) {
  float y;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
  return y;
}

__device__ __forceinline__ float sub_rn(float a, float b) {
  float y;
  asm("sub.rn.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
  return y;
}

__device__ __forceinline__ float max_f32(float a, float b) {
  float y;
  asm("max.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
  return y;
}

__device__ __forceinline__ float neg_inf() { return __int_as_float(0xff800000); }
__device__ __forceinline__ bool eq_neg_inf(float x) {
  uint32_t r;
  asm("{\n\t.reg .pred p;\n\tsetp.eq.f32 p, %1, 0fFF800000;\n\tselp.u32 %0, 1, 0, p;\n\t}" : "=r"(r) : "f"(x));
  return r != 0u;
}

__device__ __forceinline__ bool ne_neg_inf(float x) {
  uint32_t r;
  asm("{\n\t.reg .pred p;\n\tsetp.ne.f32 p, %1, 0fFF800000;\n\tselp.u32 %0, 1, 0, p;\n\t}" : "=r"(r) : "f"(x));
  return r != 0u;
}

__device__ __forceinline__ float bf16_f32(uint16_t h) { return __uint_as_float(static_cast<uint32_t>(h) << 16); }
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo));
  return d;
}

__device__ __forceinline__ uint16_t to_bf16(float x) {
  uint16_t d;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(d) : "f"(x));
  return d;
}

__device__ __forceinline__ float sigmoid_stock(float x) {
  return rcp_full(add_rn(ex2_full(mul_rn(x, kNegLog2e)), 1.0f));
}

__device__ __forceinline__ float log_stock(float x) {
  uint32_t r;
  asm("{\n\t"
      ".reg .pred p18, p19, p21;\n\t"
      ".reg .b32 r5, r109, r110, r111, r112, r113, r114, r116, r117, r120, r122, r124, r126, r128, r130, r132, r134, "
      "r135, r136;\n\t"
      "setp.lt.f32 p18, %1, 0f00800000;\n\t"
      "mul.rn.f32 r109, %1, 0f4B000000;\n\t"
      "selp.f32 r5, r109, %1, p18;\n\t"
      "selp.f32 r110, 0fC1B80000, 0f00000000, p18;\n\t"
      "add.s32 r111, r5, -1059760811;\n\t"
      "and.b32 r112, r111, -8388608;\n\t"
      "sub.s32 r113, r5, r112;\n\t"
      "cvt.rn.f32.s32 r114, r112;\n\t"
      "fma.rn.ftz.f32 r116, r114, 0f34000000, r110;\n\t"
      "add.rn.f32 r117, r113, 0fBF800000;\n\t"
      "fma.rn.ftz.f32 r120, 0fBE055027, r117, 0f3E1039F6;\n\t"
      "fma.rn.ftz.f32 r122, r120, r117, 0fBDF8CDCC;\n\t"
      "fma.rn.ftz.f32 r124, r122, r117, 0f3E0F2955;\n\t"
      "fma.rn.ftz.f32 r126, r124, r117, 0fBE2AD8B9;\n\t"
      "fma.rn.ftz.f32 r128, r126, r117, 0f3E4CED0B;\n\t"
      "fma.rn.ftz.f32 r130, r128, r117, 0fBE7FFF22;\n\t"
      "fma.rn.ftz.f32 r132, r130, r117, 0f3EAAAA78;\n\t"
      "fma.rn.ftz.f32 r134, r132, r117, 0fBF000000;\n\t"
      "mul.rn.f32 r135, r117, r134;\n\t"
      "fma.rn.ftz.f32 r136, r135, r117, r117;\n\t"
      "fma.rn.ftz.f32 %0, r116, 0f3F317218, r136;\n\t"
      "setp.lt.u32 p19, r5, 2139095040;\n\t"
      "@!p19 fma.rn.ftz.f32 %0, r5, 0f7F800000, 0f7F800000;\n\t"
      "setp.eq.f32 p21, r5, 0f00000000;\n\t"
      "selp.f32 %0, 0fFF800000, %0, p21;\n\t"
      "}"
      : "=r"(r)
      : "r"(__float_as_uint(x)));
  return __uint_as_float(r);
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes) : "memory");
}

__device__ __forceinline__ uint32_t ld_cg_u32(const uint16_t* p) {
  uint32_t v;
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_wait0() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ int ld_cg_s32(const int32_t* p) {
  int v;
  asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ uint16_t ld_cg_u16(const uint16_t* p) {
  uint16_t v;
  asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

__device__ __forceinline__ uint32_t movt(uint32_t a) {
  uint32_t d;
  asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(d) : "r"(a));
  return d;
}

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t dsmem_addr(uint32_t local, int rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(local), "r"(rank));
  return r;
}

__device__ __forceinline__ void st_async_v4(uint32_t addr, float4 v, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(addr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
}

__device__ __forceinline__ void st_async_v2(uint32_t addr, float a, float b, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
               ::"r"(addr), "f"(a), "f"(b), "r"(bar) : "memory");
}

__device__ __forceinline__ void cluster_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void cluster_wait() {
  asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
}

__device__ __forceinline__ uint32_t swz(int row, int chunk) {
  return static_cast<uint32_t>(row * 256 + ((chunk ^ (row & 7)) << 4));
}

__device__ __forceinline__ void mbar_init(uint32_t addr, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(addr), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint32_t addr) {
  asm volatile("{\n\t.reg .b64 st;\n\tmbarrier.arrive.shared::cta.b64 st, [%0];\n\t}" ::"r"(addr) : "memory");
}

__device__ __forceinline__ void mbar_expect(uint32_t addr, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(addr), "r"(tx) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint32_t addr, uint32_t parity) {
  asm volatile(
      "{\n\t.reg .pred done;\n"
      "WF_WAIT_%=:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;\n\t"
      "@!done bra WF_WAIT_%=;\n\t}" ::"r"(addr),
      "r"(parity)
      : "memory");
}

__device__ __forceinline__ void mbar_wait_cluster(uint32_t addr, uint32_t parity) {
  asm volatile(
      "{\n\t.reg .pred done;\n"
      "WF_WAITC_%=:\n\t"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 done, [%0], %1;\n\t"
      "@!done bra WF_WAITC_%=;\n\t}" ::"r"(addr),
      "r"(parity)
      : "memory");
}

__device__ __forceinline__ void cp_arrive_noinc(uint32_t addr) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(addr) : "memory");
}

__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trig() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
struct Off {
  int bias, recv, ml, gate, sink, bars, bytes;
};

template <int R, int NB>
__host__ __device__ __forceinline__ Off offsets(int splits) {
  const int cnt = (kRows + splits - 1) / splits;
  Off o;
  o.bias = R * 2 * kTileBytes;
  o.recv = o.bias + kRows * (kBlockN * NB + 8) * 2;
  o.ml = o.recv + splits * cnt * kD * 4;
  o.gate = (o.ml + splits * cnt * 8 + 15) / 16 * 16;
  o.sink = o.gate + cnt * kD * 2;
  o.bars = (o.sink + cnt * 4 + 15) / 16 * 16;
  o.bytes = o.bars + (2 * R + 2) * 8;
  return o;
}

template <int R, int NB, int PRE>
__global__ void __launch_bounds__(32 * kWarps, 4) wvc_kernel(const __grid_constant__ Params p) {
  constexpr int BW = kBlockN * NB + 8;
  extern __shared__ __align__(128) uint8_t smem[];
  const Off o = offsets<R, NB>(p.splits);
  uint8_t* sRing = smem;
  uint16_t* sBias = reinterpret_cast<uint16_t*>(smem + o.bias);
  float* rO = reinterpret_cast<float*>(smem + o.recv);
  float* rML = reinterpret_cast<float*>(smem + o.ml);
  uint8_t* sG = smem + o.gate;
  float* sS = reinterpret_cast<float*>(smem + o.sink);
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + o.bars);
  float* sO = reinterpret_cast<float*>(sRing);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int split = blockIdx.x;
  const int b = blockIdx.y / p.heads_k;
  const int hk = blockIdx.y % p.heads_k;
  const int g = lane >> 2, t4 = lane & 3;
  const uint32_t full0 = smem_u32(bars), empty0 = full0 + 8 * R, gbar = full0 + 16 * R, rbar = gbar + 8;
  const int cntmax = (kRows + p.splits - 1) / p.splits;
  const int my_rows = (kRows - split + p.splits - 1) / p.splits;
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < R; ++s) {
      mbar_init(full0 + 8 * s, 32);
      mbar_init(empty0 + 8 * s, kConsumers);
    }
    mbar_init(gbar, 64);
    mbar_init(rbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect(rbar, static_cast<uint32_t>(p.splits * my_rows * (kD + 2) * 4));
  }
  __syncthreads();
  cluster_arrive_relaxed();
  cluster_wait();
  const int seqlen = ld_cg_s32(p.seqlens + b);
  int first = 0;
  if (p.window >= 0) first = max(seqlen - kQlen - p.window, 0);
  const int tile0 = first / kBlockN;
  const int tiles = (seqlen - tile0 * kBlockN + kBlockN - 1) / kBlockN;
  const int per_split = (tiles + p.splits - 1) / p.splits;
  const int tile_lo = tile0 + split * per_split;
  const int tile_hi = min(tile_lo + per_split, tile0 + tiles);
  const int n = max(tile_hi - tile_lo, 0);
  const int token0 = b * kQlen;
  if (warp == kConsumers) {
    const int pg_lo = n ? (tile_lo * kBlockN) / p.page : 0;
    const int pg_n = n ? ((tile_hi - 1) * kBlockN) / p.page - pg_lo + 1 : 0;
    int pg_mine = 0;
    if (lane < pg_n) pg_mine = ld_cg_s32(p.page_table + static_cast<long long>(b) * p.sp + pg_lo + lane);
    const int c = lane & 15, key_lane = lane >> 4;
    uint32_t soff[4];
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) soff[jj] = swz(key_lane + 2 * jj, c);
    const long long kv_step = 2 * p.sk1;
    int pidx = 0, slot0 = n ? (tile_lo * kBlockN) % p.page : 0;
    auto issue_kv = [&](int i) {
      const int kb = (tile_lo + i) * kBlockN;
      long long page;
      if (pidx < 32) {
        page = __shfl_sync(0xffffffffu, pg_mine, pidx);
      } else {
        page = ld_cg_s32(p.page_table + static_cast<long long>(b) * p.sp + pg_lo + pidx);
      }
      const long long base = page * p.sk0 + static_cast<long long>(slot0 + key_lane) * p.sk1 +
                             static_cast<long long>(hk) * p.sk2 + c * 8;
      slot0 += kBlockN;
      if (slot0 >= p.page) {
        slot0 -= p.page;
        ++pidx;
      }
      const uint16_t* kp = p.k + base;
      const uint16_t* vp = p.v + base;
      const uint32_t sK = smem_u32(sRing + (i % R) * 2 * kTileBytes), sV = sK + kTileBytes;
      if (kb >= first && kb + kBlockN <= seqlen) {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          const uint32_t so = soff[j & 3] + 2048 * (j >> 2);
          cp_async16(sK + so, kp, 16);
          cp_async16(sV + so, vp, 16);
          kp += kv_step;
          vp += kv_step;
        }
      } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          const int pos = kb + key_lane + 2 * j;
          const int bytes = (pos < seqlen && pos >= first) ? 16 : 0;
          const uint32_t so = soff[j & 3] + 2048 * (j >> 2);
          cp_async16(sK + so, kp, bytes);
          cp_async16(sV + so, vp, bytes);
          kp += kv_step;
          vp += kv_step;
        }
      }
      cp_arrive_noinc(full0 + 8 * (i % R));
    };
    int pre = 0;
    const int cap = min(n, PRE);
    while (pre < cap && (tile_lo + pre + 1) * kBlockN <= seqlen - kQlen) issue_kv(pre++);
    pdl_wait();
    for (int i = lane; i < my_rows * 16; i += 32) {
      const int k = i >> 4, cc = i & 15, r = split + k * p.splits;
      cp_async16(smem_u32(sG) + k * 256 + cc * 16,
                 p.gate + (token0 + r / kGroup) * p.sg + (hk * kGroup + r % kGroup) * kD + cc * 8, 16);
    }
    if (lane < my_rows) {
      const int r = split + lane * p.splits;
      sS[lane] = bf16_f32(ld_cg_u16(p.sinks + (token0 + r / kGroup) * p.ss + hk * kGroup + r % kGroup));
    }
    cp_arrive_noinc(gbar);
    mbar_arrive(gbar);
    for (int i = pre; i < n; ++i) {
      if (i >= R) mbar_wait(empty0 + 8 * (i % R), ((i / R) - 1) & 1);
      issue_kv(i);
    }
    pdl_trig();
  } else {
    pdl_wait();
    const int nt = warp;
    const int mi = lane >> 3, rr = lane & 7;
    uint32_t bq[8][2];
    {
      const int rq = 8 * nt + g;
      const uint16_t* qrow = p.q + (token0 + rq / kGroup) * p.sq0 + (hk * kGroup + rq % kGroup) * p.sq1 + 2 * t4;
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        bq[ks][0] = ld_cg_u32(qrow + 16 * ks);
        bq[ks][1] = ld_cg_u32(qrow + 16 * ks + 8);
      }
    }
    if (n > 0) {
      const int nch = 4 * n + 1;
      const int kbl = (tile_lo + n - 1) * kBlockN;
      for (int i = lane; i < 8 * nch; i += 32) {
        const int rl = i / nch, qq = i % nch;
        const int r = 8 * nt + rl;
        const int qp = seqlen - kQlen + r / kGroup;
        const int d0 = ((qp - (kBlockN - 1) - kbl) & ~7) + 8 * qq;
        int bytes = 0;
        if (d0 >= 0 && d0 < p.extent) bytes = min(16, 2 * (p.extent - d0));
        const uint16_t* brow = p.bias + (token0 + r / kGroup) * p.sb0 + (hk * kGroup + r % kGroup) * p.sb1;
        cp_async16(smem_u32(sBias + r * BW + 8 * qq), bytes ? brow + d0 : brow, bytes);
      }
    }
    cp_commit();
    cp_wait0();
    __syncwarp();
    int qpos[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) qpos[j] = seqlen - kQlen + (8 * nt + 2 * t4 + j) / kGroup;
    float m[2] = {neg_inf(), neg_inf()}, l[2] = {0.f, 0.f};
    float acc[8][4];
#pragma unroll
    for (int md = 0; md < 8; ++md)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[md][e] = 0.f;
    for (int i = 0; i < n; ++i) {
      const int slot = i % R;
      mbar_wait(full0 + 8 * slot, (i / R) & 1);
      const int kb = (tile_lo + i) * kBlockN;
      const uint32_t sK = smem_u32(sRing + slot * 2 * kTileBytes), sV = sK + kTileBytes;
      float s[2][4];
#pragma unroll
      for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int e = 0; e < 4; ++e) s[mt][e] = 0.f;
#pragma unroll
      for (int ks = 0; ks < 8; ++ks)
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          uint32_t a[4];
          ldsm_x4(a, sK + swz(16 * mt + (mi & 1) * 8 + rr, 2 * ks + (mi >> 1)));
          mma16816(s[mt], a, bq[ks][0], bq[ks][1]);
        }
      float alpha[2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int r = 8 * nt + 2 * t4 + j;
        const int qp = qpos[j];
        const int boff = ((qp - kb - (kBlockN - 1)) & 7) + (kBlockN - 1) + kBlockN * (n - 1 - i);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int cc = 16 * mt + 8 * h + g;
            const int pos = kb + cc;
            const int dist = qp - pos;
            const bool keep = pos < seqlen && pos >= first && dist >= 0 && dist <= p.window;
            const float bias = bf16_f32(sBias[r * BW + boff - cc]);
            const float v = fma_rn(p.scale, s[mt][2 * h + j], bias);
            s[mt][2 * h + j] = keep ? v : neg_inf();
          }
        float mx = max_f32(max_f32(s[0][j], s[0][2 + j]), max_f32(s[1][j], s[1][2 + j]));
        mx = max_f32(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
        mx = max_f32(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
        mx = max_f32(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
        const float m_new = max_f32(m[j], mx);
        const float m_ref = eq_neg_inf(m_new) ? 0.f : m_new;
        alpha[j] = ex2_ftz(mul_rn(sub_rn(m[j], m_ref), kLog2e));
        m[j] = m_new;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
          for (int h = 0; h < 2; ++h) s[mt][2 * h + j] = ex2_ftz(mul_rn(sub_rn(s[mt][2 * h + j], m_ref), kLog2e));
        float sum = add_rn(add_rn(s[0][j], s[1][j]), add_rn(s[0][2 + j], s[1][2 + j]));
        sum = add_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 16));
        sum = add_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 8));
        sum = add_rn(sum, __shfl_xor_sync(0xffffffffu, sum, 4));
        l[j] = fma_rn(l[j], alpha[j], sum);
      }
      uint32_t bp[2][2];
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        bp[ks][0] = movt(pack_bf16(s[ks][0], s[ks][1]));
        bp[ks][1] = movt(pack_bf16(s[ks][2], s[ks][3]));
      }
#pragma unroll
      for (int md = 0; md < 8; ++md) {
        acc[md][0] = mul_rn(acc[md][0], alpha[0]);
        acc[md][1] = mul_rn(acc[md][1], alpha[1]);
        acc[md][2] = mul_rn(acc[md][2], alpha[0]);
        acc[md][3] = mul_rn(acc[md][3], alpha[1]);
      }
#pragma unroll
      for (int md = 0; md < 8; ++md) {
        uint32_t a0[4], a1[4];
        ldsm_x4_t(a0, sV + swz((mi >> 1) * 8 + rr, 2 * md + (mi & 1)));
        ldsm_x4_t(a1, sV + swz(16 + (mi >> 1) * 8 + rr, 2 * md + (mi & 1)));
        mma16816(acc[md], a0, bp[0][0], bp[0][1]);
        mma16816(acc[md], a1, bp[1][0], bp[1][1]);
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(empty0 + 8 * slot);
    }
    asm volatile("bar.sync 1, 96;" ::: "memory");
#pragma unroll
    for (int md = 0; md < 8; ++md)
#pragma unroll
      for (int e = 0; e < 4; ++e) sO[(8 * nt + 2 * t4 + (e & 1)) * kOStride + 16 * md + g + 8 * (e >> 1)] = acc[md][e];
    if (p.dbg_o != nullptr && g == 0) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int r = 8 * nt + 2 * t4 + j;
        const long long stat = (static_cast<long long>(split) * p.tokens + token0 + r / kGroup) * (p.heads_k * kGroup) + hk * kGroup + r % kGroup;
        p.dbg_m[stat] = m[j];
        p.dbg_l[stat] = l[j];
      }
    }
    asm volatile("bar.sync 1, 96;" ::: "memory");
    if (p.dbg_o != nullptr) {
      for (int i = tid; i < kRows * kD; i += 32 * kConsumers) {
        const int r = i / kD, d = i % kD;
        const long long stat = (static_cast<long long>(split) * p.tokens + token0 + r / kGroup) * (p.heads_k * kGroup) + hk * kGroup + r % kGroup;
        p.dbg_o[stat * kD + d] = sO[r * kOStride + d];
      }
    }
    const uint32_t rOu = smem_u32(rO), rMLu = smem_u32(rML), rbu = rbar;
    {
      int r = nt, owner = nt % p.splits, k = nt / p.splits;
#pragma unroll
      for (int it = 0; it < kRows / kConsumers; ++it) {
        const float4 v = *reinterpret_cast<const float4*>(sO + r * kOStride + 4 * lane);
        st_async_v4(dsmem_addr(rOu + ((split * cntmax + k) * kD + 4 * lane) * 4, owner), v, dsmem_addr(rbu, owner));
        r += kConsumers;
        owner += kConsumers;
        if (owner >= p.splits) {
          owner -= p.splits;
          ++k;
        }
      }
    }
    if (g == 0) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int r = 8 * nt + 2 * t4 + j;
        const int owner = r % p.splits, k = r / p.splits;
        st_async_v2(dsmem_addr(rMLu + (split * cntmax + k) * 8, owner), m[j], l[j], dsmem_addr(rbu, owner));
      }
    }
  }
  for (int k = warp; k < my_rows; k += kWarps) {
    const int r = split + k * p.splits;
    mbar_wait(gbar, 0);
    const uint16_t* gr = reinterpret_cast<const uint16_t*>(sG + k * 256) + 4 * lane;
    const float sg0 = sigmoid_stock(bf16_f32(gr[0]));
    const float sg1 = sigmoid_stock(bf16_f32(gr[1]));
    const float sg2 = sigmoid_stock(bf16_f32(gr[2]));
    const float sg3 = sigmoid_stock(bf16_f32(gr[3]));
    mbar_wait_cluster(rbar, 0);
    float mmax = neg_inf(), total = 0.f, o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
    auto fold = [&](auto maxs) {
      constexpr int MS = decltype(maxs)::value;
#pragma unroll
      for (int s2 = 0; s2 < MS; ++s2) mmax = max_f32(mmax, rML[(min(s2, p.splits - 1) * cntmax + k) * 2]);
#pragma unroll
      for (int s2 = 0; s2 < MS; ++s2) {
        const int sc = min(s2, p.splits - 1);
        const float2 ml = *reinterpret_cast<const float2*>(rML + (sc * cntmax + k) * 2);
        const float4 os = *reinterpret_cast<const float4*>(rO + (sc * cntmax + k) * kD + 4 * lane);
        const bool live = s2 < p.splits && ne_neg_inf(ml.x);
        const float corr = ex2_ftz(mul_rn(sub_rn(ml.x, mmax), kLog2e));
        total = live ? fma_rn(corr, ml.y, total) : total;
        o0 = live ? fma_rn(corr, os.x, o0) : o0;
        o1 = live ? fma_rn(corr, os.y, o1) : o1;
        o2 = live ? fma_rn(corr, os.z, o2) : o2;
        o3 = live ? fma_rn(corr, os.w, o3) : o3;
      }
    };
    if (p.splits <= 8) {
      fold(std::integral_constant<int, 8>{});
    } else {
      fold(std::integral_constant<int, kMaxSplits>{});
    }
    if (ne_neg_inf(mmax)) {
      const float inv = rcp_ftz(total);
      o0 = mul_rn(inv, o0);
      o1 = mul_rn(inv, o1);
      o2 = mul_rn(inv, o2);
      o3 = mul_rn(inv, o3);
    }
    const float lse = add_rn(mmax, log_stock(total));
    const float sg_sink = sigmoid_stock(sub_rn(lse, sS[k]));
    const float y0 = mul_rn(mul_rn(o0, sg0), sg_sink);
    const float y1 = mul_rn(mul_rn(o1, sg1), sg_sink);
    const float y2 = mul_rn(mul_rn(o2, sg2), sg_sink);
    const float y3 = mul_rn(mul_rn(o3, sg3), sg_sink);
    const uint32_t w0 = static_cast<uint32_t>(to_bf16(y0)) | (static_cast<uint32_t>(to_bf16(y1)) << 16);
    const uint32_t w1 = static_cast<uint32_t>(to_bf16(y2)) | (static_cast<uint32_t>(to_bf16(y3)) << 16);
    uint16_t* dst = p.out + (token0 + r / kGroup) * p.sy + (hk * kGroup + r % kGroup) * kD + 4 * lane;
    asm volatile("st.global.v2.b32 [%0], {%1, %2};" ::"l"(dst), "r"(w0), "r"(w1) : "memory");
  }
}

template <int R, int NB, int PRE>
void run(tvm::ffi::TensorView q, int64_t k, int64_t v, int64_t page_table, int64_t seqlens, int64_t bias, int64_t gate, int64_t sinks, int64_t out, int64_t dbg_o, int64_t dbg_m, int64_t dbg_l, int64_t sq0, int64_t sq1, int64_t sk0, int64_t sk1, int64_t sk2, int64_t sb0,
         int64_t sb1, int64_t sg, int64_t ss, int64_t sy, int64_t sp, int64_t batch, int64_t splits, int64_t window, int64_t extent, int64_t page, int64_t heads_k, int64_t tokens, double scale, int64_t pdl) {
  const int64_t span_tiles = (window + kQlen + 2 * kBlockN - 2) / kBlockN;
  if (splits < 1 || splits > kMaxSplits || batch < 1 || tokens != batch * kQlen || window < 0 || page % kBlockN != 0 || page < 64 || (span_tiles + splits - 1) / splits > NB)
    throw std::runtime_error("bv_wvc: shape");
  auto ptr = [](int64_t a) { return reinterpret_cast<void*>(a); };
  Params p = {};
  p.q = static_cast<const uint16_t*>(q.data_ptr()); p.k = static_cast<const uint16_t*>(ptr(k)); p.v = static_cast<const uint16_t*>(ptr(v)); p.page_table = static_cast<const int32_t*>(ptr(page_table)); p.seqlens = static_cast<const int32_t*>(ptr(seqlens));
  p.bias = static_cast<const uint16_t*>(ptr(bias)); p.gate = static_cast<const uint16_t*>(ptr(gate)); p.sinks = static_cast<const uint16_t*>(ptr(sinks)); p.out = static_cast<uint16_t*>(ptr(out));
  p.dbg_o = static_cast<float*>(ptr(dbg_o)); p.dbg_m = static_cast<float*>(ptr(dbg_m)); p.dbg_l = static_cast<float*>(ptr(dbg_l));
  p.sq0 = sq0; p.sq1 = sq1; p.sk0 = sk0; p.sk1 = sk1; p.sk2 = sk2; p.sb0 = sb0; p.sb1 = sb1; p.sg = sg; p.ss = ss; p.sy = sy; p.sp = int(sp); p.batch = int(batch); p.splits = int(splits); p.window = int(window); p.extent = int(extent); p.page = int(page); p.heads_k = int(heads_k);
  p.tokens = int(tokens); p.scale = float(scale);
  auto kernel = wvc_kernel<R, NB, PRE>;
  static const bool set = (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, offsets<R, NB>(11).bytes), cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1), true); (void)set;
  const int bytes = offsets<R, NB>(int(splits)).bytes;
  host::LaunchKernel(dim3(uint32_t(splits), uint32_t(batch * heads_k), 1), 32 * kWarps, q.device(), bytes).enable_cluster(dim3(uint32_t(splits), 1, 1)).enable_pdl(pdl != 0)(kernel, p);
}

template <int R, int NB, int PRE>
int64_t clusters(int64_t splits) {
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(uint32_t(splits), 1024, 1); config.blockDim = dim3(32 * kWarps); config.dynamicSmemBytes = offsets<R, NB>(int(splits)).bytes;
  cudaLaunchAttribute attr; attr.id = cudaLaunchAttributeClusterDimension; attr.val.clusterDim.x = uint32_t(splits); attr.val.clusterDim.y = 1; attr.val.clusterDim.z = 1; config.attrs = &attr; config.numAttrs = 1;
  cudaFuncSetAttribute(wvc_kernel<R, NB, PRE>, cudaFuncAttributeMaxDynamicSharedMemorySize, offsets<R, NB>(11).bytes); cudaFuncSetAttribute(wvc_kernel<R, NB, PRE>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  int n = -1; const cudaError_t e = cudaOccupancyMaxActiveClusters(&n, wvc_kernel<R, NB, PRE>, &config); return e == cudaSuccess ? n : -int64_t(e);
}
}
