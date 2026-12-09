#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace sglang::bv_wve {

constexpr int kD = 128;
constexpr int kQlen = 8;
constexpr int kGroup = 3;
constexpr int kRows = kQlen * kGroup;
constexpr int kNT = kRows / 8;
constexpr int kBlockN = 32;
constexpr int kBiasW = 40;
constexpr int kMaxSplits = 16;
constexpr int kTileBytes = kBlockN * kD * 2;
constexpr int kBiasBytes = kRows * kBiasW * 2;
constexpr int kSlotBytes = 2 * kTileBytes + kBiasBytes;
constexpr int kQBytes = kRows * kD * 2;
constexpr int kGateBytes = kRows * kD * 2;
constexpr int kPair = 6;
constexpr int kOStride = kD + 4;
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

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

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

__device__ __forceinline__ float ld_dsmem_f32(uint32_t addr) {
  float v;
  asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(addr) : "memory");
  return v;
}

__device__ __forceinline__ float4 ld_dsmem_v4(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared::cluster.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "r"(addr)
               : "memory");
  return v;
}

__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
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

__device__ __forceinline__ void mbar_wait(uint32_t addr, uint32_t parity) {
  asm volatile(
      "{\n\t.reg .pred done;\n"
      "WV_WAIT_%=:\n\t"
      "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;\n\t"
      "@!done bra WV_WAIT_%=;\n\t}" ::"r"(addr),
      "r"(parity)
      : "memory");
}

__device__ __forceinline__ void cp_arrive_noinc(uint32_t addr) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(addr) : "memory");
}

__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }

constexpr int kWarps = 4;
constexpr int kConsumers = 3;

template <int S>
__device__ __forceinline__ void combine_row(const Params& p, const float* ms, const float* ls, const float4* os, int k,
                                            int r, int token0, int hk, int lane, const float* sS, const uint8_t* sG) {
  float mmax = neg_inf();
#pragma unroll
  for (int s2 = 0; s2 < S; ++s2)
    if (s2 < p.splits) mmax = max_f32(mmax, ms[s2]);
  float total = 0.f, o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
#pragma unroll
  for (int s2 = 0; s2 < S; ++s2) {
    if (s2 < p.splits && ne_neg_inf(ms[s2])) {
      const float corr = ex2_ftz(mul_rn(sub_rn(ms[s2], mmax), kLog2e));
      total = fma_rn(corr, ls[s2], total);
      o0 = fma_rn(corr, os[s2].x, o0);
      o1 = fma_rn(corr, os[s2].y, o1);
      o2 = fma_rn(corr, os[s2].z, o2);
      o3 = fma_rn(corr, os[s2].w, o3);
    }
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
  const uint16_t* gr = reinterpret_cast<const uint16_t*>(sG + k * 256) + 4 * lane;
  const float y0 = mul_rn(mul_rn(o0, sigmoid_stock(bf16_f32(gr[0]))), sg_sink);
  const float y1 = mul_rn(mul_rn(o1, sigmoid_stock(bf16_f32(gr[1]))), sg_sink);
  const float y2 = mul_rn(mul_rn(o2, sigmoid_stock(bf16_f32(gr[2]))), sg_sink);
  const float y3 = mul_rn(mul_rn(o3, sigmoid_stock(bf16_f32(gr[3]))), sg_sink);
  const uint32_t w0 = static_cast<uint32_t>(to_bf16(y0)) | (static_cast<uint32_t>(to_bf16(y1)) << 16);
  const uint32_t w1 = static_cast<uint32_t>(to_bf16(y2)) | (static_cast<uint32_t>(to_bf16(y3)) << 16);
  uint16_t* dst = p.out + (token0 + r / kGroup) * p.sy + (hk * kGroup + r % kGroup) * kD + 4 * lane;
  asm volatile("st.global.v2.b32 [%0], {%1, %2};" ::"l"(dst), "r"(w0), "r"(w1) : "memory");
}

template <int R, int PRE>
__global__ void __launch_bounds__(128, 3) wv_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* sQ = smem;
  uint8_t* sRing = smem + kQBytes;
  uint8_t* sG = sRing + R * kSlotBytes;
  float* sS = reinterpret_cast<float*>(sG + kGateBytes);
  uint64_t* bars = reinterpret_cast<uint64_t*>(sS + kRows);
  float* sO = reinterpret_cast<float*>(sRing);
  float* sM = sO + kRows * kOStride;
  float* sL = sM + kRows;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int split = blockIdx.x;
  const int b = blockIdx.y / p.heads_k;
  const int hk = blockIdx.y % p.heads_k;
  const int g = lane >> 2, t4 = lane & 3;
  const uint32_t full0 = smem_u32(bars), empty0 = smem_u32(bars + R);
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < R; ++s) {
      mbar_init(full0 + 8 * s, 32);
      mbar_init(empty0 + 8 * s, kConsumers);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if constexpr (PRE < 0) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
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
  const int my_rows = (kRows - split + p.splits - 1) / p.splits;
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
      const uint32_t sK = smem_u32(sRing + (i % R) * kSlotBytes), sV = sK + kTileBytes;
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
    };
    int pre = 0;
    if constexpr (PRE >= 0) {
      const int cap = min(min(n, R), PRE);
      while (pre < cap && (tile_lo + pre + 1) * kBlockN <= seqlen - kQlen) issue_kv(pre++);
      asm volatile("griddepcontrol.wait;" ::: "memory");
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
    for (int i = lane; i < kRows * 16; i += 32) {
      const int r = i >> 4, cc = i & 15;
      cp_async16(smem_u32(sQ) + swz(r, cc),
                 p.q + (token0 + r / kGroup) * p.sq0 + (hk * kGroup + r % kGroup) * p.sq1 + cc * 8, 16);
    }
    const uint16_t* brow[4];
    int be0[4], bdst[4], bc8[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int idx = min(lane + 32 * q, kRows * 5 - 1);
      const int r = idx / 5, cc = idx % 5;
      brow[q] = p.bias + (token0 + r / kGroup) * p.sb0 + (hk * kGroup + r % kGroup) * p.sb1;
      be0[q] = seqlen - kQlen + r / kGroup - (kBlockN - 1);
      bdst[q] = r * (kBiasW * 2) + cc * 16;
      bc8[q] = 8 * cc;
    }
    const int bias_q = lane + 96 < kRows * 5 ? 4 : 3;
    for (int i = 0; i < n; ++i) {
      const int slot = i % R;
      if (i >= R) mbar_wait(empty0 + 8 * slot, ((i / R) - 1) & 1);
      if (i >= pre) issue_kv(i);
      const int kb = (tile_lo + i) * kBlockN;
      const uint32_t sb = smem_u32(sRing + slot * kSlotBytes) + 2 * kTileBytes;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        if (q < bias_q) {
          const int d0 = ((be0[q] - kb) & ~7) + bc8[q];
          int bytes = 0;
          if (d0 >= 0 && d0 < p.extent) bytes = min(16, 2 * (p.extent - d0));
          cp_async16(sb + bdst[q], bytes ? brow[q] + d0 : brow[q], bytes);
        }
      }
      cp_arrive_noinc(full0 + 8 * slot);
    }
    for (int i = lane; i < my_rows * 16; i += 32) {
      const int k = i >> 4, cc = i & 15, r = split + k * p.splits;
      cp_async16(smem_u32(sG) + k * 256 + cc * 16,
                 p.gate + (token0 + r / kGroup) * p.sg + (hk * kGroup + r % kGroup) * kD + cc * 8, 16);
    }
    if (lane < my_rows) {
      const int r = split + lane * p.splits;
      sS[lane] = bf16_f32(ld_cg_u16(p.sinks + (token0 + r / kGroup) * p.ss + hk * kGroup + r % kGroup));
    }
    cp_wait_all();
  } else {
    if constexpr (PRE >= 0) {
      asm volatile("griddepcontrol.wait;" ::: "memory");
      asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
    const int nt = warp;
    const int mi = lane >> 3, rr = lane & 7;
    int qpos[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) qpos[j] = seqlen - kQlen + (8 * nt + 2 * t4 + j) / kGroup;
    float m[2] = {neg_inf(), neg_inf()}, l[2] = {0.f, 0.f};
    float acc[8][4];
#pragma unroll
    for (int md = 0; md < 8; ++md)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[md][e] = 0.f;
    uint32_t bq[8][2];
    for (int i = 0; i < n; ++i) {
      const int slot = i % R;
      mbar_wait(full0 + 8 * slot, (i / R) & 1);
      if (i == 0) {
#pragma unroll
        for (int ks = 0; ks < 8; ks += 2) {
          uint32_t r4[4];
          ldsm_x4(r4, smem_u32(sQ) + swz(8 * nt + rr, 2 * ks + mi));
          bq[ks][0] = r4[0];
          bq[ks][1] = r4[1];
          bq[ks + 1][0] = r4[2];
          bq[ks + 1][1] = r4[3];
        }
      }
      const int kb = (tile_lo + i) * kBlockN;
      const uint8_t* sl = sRing + slot * kSlotBytes;
      const uint32_t sK = smem_u32(sl), sV = smem_u32(sl + kTileBytes);
      const uint16_t* sB = reinterpret_cast<const uint16_t*>(sl + 2 * kTileBytes);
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
        const int boff = ((qp - kb - (kBlockN - 1)) & 7) + (kBlockN - 1);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int c = 16 * mt + 8 * h + g;
            const int pos = kb + c;
            const int dist = qp - pos;
            const bool keep = pos < seqlen && pos >= first && dist >= 0 && dist <= p.window;
            const float bias = bf16_f32(sB[r * kBiasW + boff - c]);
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
    __syncwarp();
    asm volatile("bar.sync 1, 96;" ::: "memory");
#pragma unroll
    for (int md = 0; md < 8; ++md)
#pragma unroll
      for (int e = 0; e < 4; ++e) sO[(8 * nt + 2 * t4 + (e & 1)) * kOStride + 16 * md + g + 8 * (e >> 1)] = acc[md][e];
    if (g == 0) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        sM[8 * nt + 2 * t4 + j] = m[j];
        sL[8 * nt + 2 * t4 + j] = l[j];
      }
    }
  }
  __syncthreads();
  if (p.dbg_o != nullptr) {
    for (int r = warp; r < kRows; r += kWarps) {
      const long long stat = (static_cast<long long>(split) * p.tokens + token0 + r / kGroup) * (p.heads_k * kGroup) +
                             hk * kGroup + r % kGroup;
      for (int d = lane; d < kD; d += 32) p.dbg_o[stat * kD + d] = sO[r * kOStride + d];
      if (lane == 0) {
        p.dbg_m[stat] = sM[r];
        p.dbg_l[stat] = sL[r];
      }
    }
  }
  cluster_sync();
  const uint32_t base = smem_u32(smem);
  const uint32_t oO = smem_u32(sO) - base, oM = smem_u32(sM) - base, oL = smem_u32(sL) - base;
  uint32_t peer[kMaxSplits];
#pragma unroll
  for (int s2 = 0; s2 < kMaxSplits; ++s2) peer[s2] = s2 < p.splits ? dsmem_addr(base, s2) : 0u;
  if (my_rows > kWarps && my_rows <= 2 * kWarps && p.splits <= kPair) {
    const int k0 = warp, k1 = warp + kWarps;
    const bool two = k1 < my_rows;
    float ms[2][kPair], ls[2][kPair];
    float4 os[2][kPair];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int r = split + (j ? k1 : k0) * p.splits;
#pragma unroll
      for (int s2 = 0; s2 < kPair; ++s2) {
        if (s2 < p.splits && (j == 0 || two)) {
          ms[j][s2] = ld_dsmem_f32(peer[s2] + oM + 4 * r);
          ls[j][s2] = ld_dsmem_f32(peer[s2] + oL + 4 * r);
          os[j][s2] = ld_dsmem_v4(peer[s2] + oO + 4 * (r * kOStride + 4 * lane));
        }
      }
    }
    combine_row<kPair>(p, ms[0], ls[0], os[0], k0, split + k0 * p.splits, token0, hk, lane, sS, sG);
    if (two) combine_row<kPair>(p, ms[1], ls[1], os[1], k1, split + k1 * p.splits, token0, hk, lane, sS, sG);
  } else {
    for (int k = warp; k < my_rows; k += kWarps) {
      const int r = split + k * p.splits;
      float ms[kMaxSplits], ls[kMaxSplits];
      float4 os[kMaxSplits];
#pragma unroll
      for (int s2 = 0; s2 < kMaxSplits; ++s2) {
        if (s2 < p.splits) {
          ms[s2] = ld_dsmem_f32(peer[s2] + oM + 4 * r);
          ls[s2] = ld_dsmem_f32(peer[s2] + oL + 4 * r);
          os[s2] = ld_dsmem_v4(peer[s2] + oO + 4 * (r * kOStride + 4 * lane));
        }
      }
      combine_row<kMaxSplits>(p, ms, ls, os, k, r, token0, hk, lane, sS, sG);
    }
  }
  cluster_sync();
}

template <int R>
int smem_bytes() {
  return kQBytes + R * kSlotBytes + kGateBytes + kRows * 4 + 2 * R * 8;
}

template <int R, int PRE>
void run(tvm::ffi::TensorView q, int64_t k, int64_t v, int64_t page_table, int64_t seqlens, int64_t bias, int64_t gate, int64_t sinks, int64_t out, int64_t dbg_o, int64_t dbg_m, int64_t dbg_l, int64_t sq0, int64_t sq1, int64_t sk0, int64_t sk1, int64_t sk2, int64_t sb0,
         int64_t sb1, int64_t sg, int64_t ss, int64_t sy, int64_t sp, int64_t batch, int64_t splits, int64_t window, int64_t extent, int64_t page, int64_t heads_k, int64_t tokens, double scale, int64_t pdl) {
  if (splits < 1 || splits > kMaxSplits || batch < 1 || tokens != batch * kQlen) throw std::runtime_error("bv_wv: shape");
  auto ptr = [](int64_t a) { return reinterpret_cast<void*>(a); };
  Params p = {};
  p.q = static_cast<const uint16_t*>(q.data_ptr()); p.k = static_cast<const uint16_t*>(ptr(k)); p.v = static_cast<const uint16_t*>(ptr(v)); p.page_table = static_cast<const int32_t*>(ptr(page_table)); p.seqlens = static_cast<const int32_t*>(ptr(seqlens));
  p.bias = static_cast<const uint16_t*>(ptr(bias)); p.gate = static_cast<const uint16_t*>(ptr(gate)); p.sinks = static_cast<const uint16_t*>(ptr(sinks)); p.out = static_cast<uint16_t*>(ptr(out));
  p.dbg_o = static_cast<float*>(ptr(dbg_o)); p.dbg_m = static_cast<float*>(ptr(dbg_m)); p.dbg_l = static_cast<float*>(ptr(dbg_l));
  p.sq0 = sq0; p.sq1 = sq1; p.sk0 = sk0; p.sk1 = sk1; p.sk2 = sk2; p.sb0 = sb0; p.sb1 = sb1; p.sg = sg; p.ss = ss; p.sy = sy; p.sp = int(sp); p.batch = int(batch); p.splits = int(splits); p.window = int(window); p.extent = int(extent); p.page = int(page); p.heads_k = int(heads_k);
  p.tokens = int(tokens); p.scale = float(scale);
  auto kernel = wv_kernel<R, PRE>;
  static const bool set = (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes<R>()), cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1), true); (void)set;
  host::LaunchKernel(dim3(uint32_t(splits), uint32_t(batch * heads_k), 1), 32 * kWarps, q.device(), smem_bytes<R>()).enable_cluster(dim3(uint32_t(splits), 1, 1)).enable_pdl(pdl != 0)(kernel, p);
}

template <int R, int PRE>
int64_t clusters(int64_t splits) {
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(uint32_t(splits), 1024, 1); config.blockDim = dim3(32 * kWarps); config.dynamicSmemBytes = smem_bytes<R>();
  cudaLaunchAttribute attr; attr.id = cudaLaunchAttributeClusterDimension; attr.val.clusterDim.x = uint32_t(splits); attr.val.clusterDim.y = 1; attr.val.clusterDim.z = 1; config.attrs = &attr; config.numAttrs = 1;
  cudaFuncSetAttribute(wv_kernel<R, PRE>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes<R>()); cudaFuncSetAttribute(wv_kernel<R, PRE>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  int n = -1; const cudaError_t e = cudaOccupancyMaxActiveClusters(&n, wv_kernel<R, PRE>, &config); return e == cudaSuccess ? n : -int64_t(e);
}
}
