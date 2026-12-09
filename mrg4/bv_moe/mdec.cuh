#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cstdint>
#include <cuda_bf16.h>
#include <type_traits>

namespace sglang::bv_mdec {

constexpr int kTileN = 64;
constexpr int kTileK = 16;
constexpr int kTileBytes = 512;
constexpr int kTileScaleBytes = 64;
constexpr int kMaxExperts = 128;
constexpr int kEpiRow = 72;
constexpr int kSplitFix = 25;

template <int kRows>
constexpr int smem_rows() {
  return kRows > 16 ? 32 : 16;
}

template <int kTN, int kKC, int kStages, int kRows>
struct Layout {
  static constexpr int kSmemRows = smem_rows<kRows>();
  static constexpr int kW = kKC * kTN * kTileBytes;
  static constexpr int kS = kKC * kTN * kTileScaleBytes;
  static constexpr int kA = kKC * kSmemRows * 32;
  static constexpr int kStage = kW + kS + kA;
  static constexpr int kTx = kW + kS;
  static constexpr int kEpi = 8 * kEpiRow * 2;
  static constexpr int kEpiOff = kStages * kStage;
  static constexpr int kBarOff = kEpiOff + kTN * kEpi;
  static constexpr int kHdrOff = kBarOff + 2 * kStages * 8;
  static constexpr int kTabOff = kHdrOff + kStages * 4;
  static constexpr int kBytes = kTabOff + (2 * kMaxExperts + 2) * 4 + 16;
  static constexpr int kPartial = kTN * kTileN * kRows;
  static constexpr int kMinBlocks = 2 * (kBytes + 1024) <= 228 * 1024 ? 2 : 1;
  static_assert(kStage % 128 == 0 && kEpi % 16 == 0, "stage / epilogue alignment");
  static_assert(kBytes <= 232448, "shared memory above the sm90 227 KB opt-in limit");
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void pdl_wait() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}

__device__ __forceinline__ void pdl_launch() {
  asm volatile("griddepcontrol.launch_dependents;");
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_fence_init() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}

__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void mbar_arrive_tx(uint64_t* bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "MDEC_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra MDEC_WAIT;\n"
      "}\n" ::"r"(smem_u32(bar)),
      "r"(parity)
      : "memory");
}

__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(smem_u32(dst)),
      "l"(src), "r"(bytes), "r"(smem_u32(bar))
      : "memory");
}

__device__ __forceinline__ void prefetch_l2(const void* src, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smem_u32(dst)), "l"(src), "r"(valid ? 16 : 0)
               : "memory");
}

__device__ __forceinline__ void cp_async_arrive_noinc(uint64_t* bar) {
  asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(p)));
}

__device__ __forceinline__ void ldsm_x2(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(smem_u32(p)));
}

__device__ __forceinline__ uint32_t bf16x2_mul(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}

__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <int kShift>
__device__ __forceinline__ uint32_t e2m1_pair(uint32_t q) {
  uint32_t sign = kShift ? (q << kShift) & 0x80008000u : q & 0x80008000u;
  uint32_t magnitude = (kShift <= 6 ? q >> (6 - kShift) : q << (kShift - 6)) & 0x01C001C0u;
  return sign | magnitude;
}

template <int kByte>
__device__ __forceinline__ uint32_t nvfp4_scale(uint32_t word) {
  return __byte_perm(word, 0, 0x4040 | (kByte << 8) | kByte) * 16u + 0x6F806F80u;
}

__device__ __forceinline__ void fragments(const uint32_t (&q)[4], const uint32_t (&s)[2], uint32_t (&a)[4][4]) {
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    uint32_t s_lo, s_hi;
    if (w & 1) {
      s_lo = nvfp4_scale<1>(s[w >> 1]);
      s_hi = nvfp4_scale<3>(s[w >> 1]);
    } else {
      s_lo = nvfp4_scale<0>(s[w >> 1]);
      s_hi = nvfp4_scale<2>(s[w >> 1]);
    }
    a[w][0] = bf16x2_mul(e2m1_pair<12>(q[w]), s_lo);
    a[w][1] = bf16x2_mul(e2m1_pair<4>(q[w]), s_hi);
    a[w][2] = bf16x2_mul(e2m1_pair<8>(q[w]), s_lo);
    a[w][3] = bf16x2_mul(e2m1_pair<0>(q[w]), s_hi);
  }
}

template <int W>
__device__ __forceinline__ void fragment(uint32_t q, const uint32_t (&s)[2], uint32_t (&a)[4]) {
  const uint32_t s_lo = nvfp4_scale<(W & 1)>(s[W >> 1]);
  const uint32_t s_hi = nvfp4_scale<(W & 1) + 2>(s[W >> 1]);
  a[0] = bf16x2_mul(e2m1_pair<12>(q), s_lo);
  a[1] = bf16x2_mul(e2m1_pair<4>(q), s_hi);
  a[2] = bf16x2_mul(e2m1_pair<8>(q), s_lo);
  a[3] = bf16x2_mul(e2m1_pair<0>(q), s_hi);
}

struct Plan {
  int whole, splits, total;
};

struct Item {
  int expert, slab, chunk, rows, tile, split, splits, q;
};

template <int kSlabs, int kRows>
__device__ __forceinline__ Item decode_item(int ticket, const Plan& plan, const int* start, const int* cnt, int num_experts) {
  Item it;
  if (ticket < plan.whole) {
    it.tile = ticket;
    it.split = 0;
    it.splits = 1;
    it.q = -1;
  } else {
    it.q = ticket - plan.whole;
    it.splits = plan.splits;
    it.tile = plan.whole + it.q / plan.splits;
    it.split = it.q - (it.tile - plan.whole) * plan.splits;
  }
  const int unit = it.tile / kSlabs;
  it.slab = it.tile - unit * kSlabs;
  int lo = 0, hi = num_experts - 1;
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (start[mid] <= unit)
      lo = mid;
    else
      hi = mid - 1;
  }
  it.expert = lo;
  it.chunk = unit - start[lo];
  it.rows = min(kRows, cnt[lo] - it.chunk * kRows);
  return it;
}

template <int kStagesPerTile, int kMaxSplit>
__device__ __forceinline__ Plan choose_plan(int tiles, int grid, int pmax) {
  Plan plan{tiles, 1, tiles};
  const int full = (tiles / grid) * grid, rem = tiles - full;
  if (kMaxSplit == 1 || rem == 0) return plan;
  long long best = static_cast<long long>((tiles + grid - 1) / grid) * (1000 + kSplitFix);
  const long long base = static_cast<long long>(tiles / grid) * (1000 + kSplitFix);
#pragma unroll
  for (int i = 0; i < 5; ++i) {
    const int sp = i == 0 ? 2 : (i == 1 ? 3 : (i == 2 ? 4 : (i == 3 ? 6 : 9)));
    if (sp > kMaxSplit || kStagesPerTile % sp != 0 || static_cast<long long>(rem) * sp > pmax) continue;
    const long long c = base + static_cast<long long>((rem * sp + grid - 1) / grid) * (1000 / sp + kSplitFix);
    if (c < best) {
      best = c;
      plan = Plan{full, sp, full + rem * sp};
    }
  }
  return plan;
}

template <int kN, int kK, int kTN, int kKC, int kStages, int kRows, int kMaxSplit, int kMode, int NB>
__device__ __forceinline__ void consume_item(
    uint8_t* smem,
    uint64_t* full,
    uint64_t* empty,
    uint32_t it0,
    int nst,
    int cw,
    int lane,
    int ticket,
    const int* start,
    const int* cnt,
    int num_experts,
    int pmax,
    const __nv_bfloat16* __restrict__ gscale,
    __nv_bfloat16* __restrict__ y,
    const int* __restrict__ offsets,
    const int* __restrict__ dst2src,
    int* __restrict__ cnt_ws,
    float* __restrict__ partial) {
  using L = Layout<kTN, kKC, kStages, kRows>;
  const int g = lane >> 2, t = lane & 3;
  float acc[NB][4][4];
#pragma unroll
  for (int b = 0; b < NB; ++b)
#pragma unroll
    for (int w = 0; w < 4; ++w)
#pragma unroll
      for (int i = 0; i < 4; ++i)
        acc[b][w][i] = 0.f;
  uint32_t junk = 0;
  uint32_t a_off[(NB + 1) / 2];
#pragma unroll
  for (int p = 0; p < (NB + 1) / 2; ++p) {
    const int row = (8 * (2 * p + (lane >> 4)) + (lane & 7)) & (L::kSmemRows - 1);
    const int chunk = (lane >> 3) & 1;
    a_off[p] = row * 32 + ((chunk ^ ((row >> 2) & 1)) * 16);
  }
#pragma unroll 1
  for (int st = 0; st < nst; ++st) {
    const uint32_t i2 = it0 + st;
    const int s = i2 % kStages;
    mbar_wait(&full[s], (i2 / kStages) & 1u);
    const uint8_t* stage = smem + s * L::kStage;
    auto tile = [&](int kk, const uint4& wvk, const uint2& svk) {
      if constexpr (kMode == 1) {
        junk ^= wvk.x ^ wvk.y ^ wvk.z ^ wvk.w ^ svk.x ^ svk.y;
        return;
      }
      const uint32_t sc[2] = {svk.x, svk.y};
      if constexpr (kMode == 2) {
        const uint32_t q[4] = {wvk.x, wvk.y, wvk.z, wvk.w};
        uint32_t a[4][4];
        fragments(q, sc, a);
#pragma unroll
        for (int w = 0; w < 4; ++w)
          junk ^= a[w][0] ^ a[w][1] ^ a[w][2] ^ a[w][3];
        return;
      }
      const uint8_t* act = stage + L::kW + L::kS + kk * L::kSmemRows * 32;
      uint32_t bf[(NB + 1) / 2][4];
#pragma unroll
      for (int p = 0; p < (NB + 1) / 2; ++p) {
        if (2 * p + 1 < NB) {
          ldsm_x4(bf[p], act + a_off[p]);
        } else {
          ldsm_x2(bf[p], act + a_off[p]);
        }
      }
      auto word = [&](auto wc, uint32_t q) {
        constexpr int w = decltype(wc)::value;
        uint32_t a[4];
        fragment<w>(q, sc, a);
#pragma unroll
        for (int b = 0; b < NB; ++b) mma(acc[b][w], a, bf[b >> 1][(b & 1) * 2], bf[b >> 1][(b & 1) * 2 + 1]);
      };
      word(std::integral_constant<int, 0>{}, wvk.x);
      word(std::integral_constant<int, 1>{}, wvk.y);
      word(std::integral_constant<int, 2>{}, wvk.z);
      word(std::integral_constant<int, 3>{}, wvk.w);
    };
    auto words = [&](int kk) {
      return *reinterpret_cast<const uint4*>(stage + kk * kTN * kTileBytes + cw * kTileBytes + lane * 16);
    };
    auto scales_of = [&](int kk) {
      return *reinterpret_cast<const uint2*>(stage + L::kW + kk * kTN * kTileScaleBytes + cw * kTileScaleBytes + g * 8);
    };
    if constexpr (NB <= 2) {
      uint4 wv[kKC];
      uint2 sv[kKC];
#pragma unroll
      for (int kk = 0; kk < kKC; ++kk) {
        wv[kk] = words(kk);
        sv[kk] = scales_of(kk);
      }
#pragma unroll
      for (int kk = 0; kk < kKC; ++kk) tile(kk, wv[kk], sv[kk]);
    } else {
#pragma unroll
      for (int kk = 0; kk < kKC; ++kk) tile(kk, words(kk), scales_of(kk));
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[s]);
  }
  if constexpr (kMode == 1 || kMode == 2) acc[0][0][0] = __uint_as_float(junk & 0x007FFFFFu);
  constexpr int kSlabs = kN / kTileN / kTN;
  const int* ps = cnt + kMaxExperts + 1;
  const Plan plan{ps[0], ps[1], ps[2]};
  const Item item = decode_item<kSlabs, kRows>(ticket, plan, start, cnt, num_experts);
  if constexpr (kMaxSplit > 1) if (item.splits > 1) {
    float* mine = partial + (static_cast<int64_t>(item.q) * kTN + cw) * (kTileN * kRows);
    const int slot0 = item.q - item.split;
    int* counter = cnt_ws + (item.q / item.splits) * kTN + cw;
#pragma unroll
    for (int b = 0; b < NB; ++b)
#pragma unroll
      for (int w = 0; w < 4; ++w)
#pragma unroll
        for (int h = 0; h < 2; ++h)
          *reinterpret_cast<float2*>(mine + (16 * w + g + 8 * h) * kRows + 8 * b + 2 * t) =
              make_float2(acc[b][w][2 * h], acc[b][w][2 * h + 1]);
    __threadfence();
    __syncwarp();
    int old = 0;
    if (lane == 0) old = atomicAdd(counter, 1);
    old = __shfl_sync(0xFFFFFFFFu, old, 0);
    if (old != item.splits - 1) return;
    __threadfence();
    if (lane == 0) atomicExch(counter, 0);
#pragma unroll
    for (int b = 0; b < NB; ++b)
#pragma unroll
      for (int w = 0; w < 4; ++w)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int off = (16 * w + g + 8 * h) * kRows + 8 * b + 2 * t;
          const float2 own = make_float2(acc[b][w][2 * h], acc[b][w][2 * h + 1]);
          float2 sum = make_float2(0.f, 0.f);
#pragma unroll 1
          for (int s2 = 0; s2 < item.splits; ++s2) {
            const float2 v = s2 == item.split
                                 ? own
                                 : __ldcg(reinterpret_cast<const float2*>(
                                       partial + (static_cast<int64_t>(slot0 + s2) * kTN + cw) * (kTileN * kRows) +
                                       off));
            sum.x += v.x;
            sum.y += v.y;
          }
          acc[b][w][2 * h] = sum.x;
          acc[b][w][2 * h + 1] = sum.y;
        }
  }
  const __nv_bfloat16 gs = gscale[item.expert];
  __nv_bfloat16* stg = reinterpret_cast<__nv_bfloat16*>(smem + L::kEpiOff + cw * L::kEpi);
  const int base = offsets[item.expert] + item.chunk * kRows;
  __nv_bfloat16* ycol = y + item.slab * kTN * kTileN + cw * kTileN;
#pragma unroll
  for (int b = 0; b < NB; ++b) {
#pragma unroll
    for (int w = 0; w < 4; ++w)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int n = 16 * w + g + (i >= 2 ? 8 : 0);
        const int r = 2 * t + (i & 1);
        __nv_bfloat16 o;
        if constexpr (kMode == 3) {
          o = __float2bfloat16_rn(acc[b][w][i] * 256.0f);
        } else {
          o = __hmul(__float2bfloat16_rn(acc[b][w][i] * 0x1p-111f), gs);
        }
        stg[r * kEpiRow + n] = o;
      }
    __syncwarp();
#pragma unroll
    for (int idx = lane; idx < 64; idx += 32) {
      const int r = idx >> 3, part = idx & 7;
      const int tk = 8 * b + r;
      if (tk < item.rows) {
        const int src = dst2src[base + tk];
        *reinterpret_cast<uint4*>(ycol + static_cast<int64_t>(src) * kN + part * 8) =
            *reinterpret_cast<const uint4*>(stg + r * kEpiRow + part * 8);
      }
    }
    __syncwarp();
  }
}

template <int kN, int kK, int kTN, int kKC, int kStages, int kRows, int kMaxSplit, int kMode>
__global__ void __launch_bounds__((kTN + 1) * 32, (Layout<kTN, kKC, kStages, kRows>::kMinBlocks)) mdec_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ weight,
    const uint8_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ gscale,
    __nv_bfloat16* __restrict__ y,
    const int* __restrict__ counts,
    const int* __restrict__ offsets,
    const int* __restrict__ dst2src,
    int* __restrict__ ws,
    float* __restrict__ partial,
    int pmax,
    int num_experts,
    int top_k) {
  using L = Layout<kTN, kKC, kStages, kRows>;
  constexpr int KT = kK / kTileK;
  constexpr int NT = kN / kTileN;
  constexpr int kSlabs = NT / kTN;
  constexpr int kStagesPerTile = KT / kKC;
  constexpr int kLanesPerRow = 32 / L::kSmemRows;
  constexpr int kChunks = kKC * 2;
  constexpr int64_t kExpertW = static_cast<int64_t>(KT) * NT * kTileBytes;
  constexpr int64_t kExpertS = static_cast<int64_t>(KT) * kN;
  static_assert(kN % (kTileN * kTN) == 0 && KT % kKC == 0, "the n-tiles must split into slabs, K into stages");
  static_assert(kTN >= 1 && kTN <= 31, "1..31 consumer warps");
  static_assert(kRows == 32 || kRows == 24 || kRows == 16, "16, 24 or 32 rows a work item");
  static_assert(kChunks % kLanesPerRow == 0, "a row's chunks must split over its lanes");
  static_assert(kMaxSplit >= 1 && kMaxSplit <= 9, "split cap 1..9");
  extern __shared__ __align__(128) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + L::kBarOff);
  uint64_t* empty = full + kStages;
  int* hdr = reinterpret_cast<int*>(smem + L::kHdrOff);
  int* start = reinterpret_cast<int*>(smem + L::kTabOff);
  int* cnt = start + kMaxExperts + 1;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x < kStages) {
    mbar_init(&full[threadIdx.x], 33);
    mbar_init(&empty[threadIdx.x], kTN);
    mbar_fence_init();
  }
  if (warp == kTN && lane < kKC) {
    const int e = blockIdx.x / kSlabs, slab = blockIdx.x % kSlabs;
    if (e < num_experts)
      prefetch_l2(weight + e * kExpertW + (static_cast<int64_t>(lane) * NT + slab * kTN) * kTileBytes,
                  kTN * kTileBytes);
  }
  pdl_wait();
  if (warp == 0) {
    int run = 0;
#pragma unroll 1
    for (int base = 0; base < num_experts; base += 32) {
      const int e = base + lane;
      const int c = e < num_experts ? max(counts[e], 0) : 0;
      const int ch = (c + kRows - 1) / kRows;
      int v = ch;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int u = __shfl_up_sync(0xFFFFFFFFu, v, d);
        if (lane >= d) v += u;
      }
      if (e < num_experts) {
        start[e] = run + v - ch;
        cnt[e] = c;
      }
      run += __shfl_sync(0xFFFFFFFFu, v, 31);
    }
    if (lane == 0) {
      start[num_experts] = run;
      const Plan p = choose_plan<kStagesPerTile, kMaxSplit>(run * kSlabs, static_cast<int>(gridDim.x), pmax);
      int* ps = cnt + kMaxExperts + 1;
      ps[0] = p.whole;
      ps[1] = p.splits;
      ps[2] = p.total;
    }
  }
  __syncthreads();
  const int* ps = cnt + kMaxExperts + 1;
  const Plan plan{ps[0], ps[1], ps[2]};
  const int total = plan.total;
  if (warp == kTN) {
    uint32_t it = 0;
#pragma unroll 1
    for (;;) {
      int ticket = 0;
      if (lane == 0) ticket = atomicAdd(ws, 1);
      ticket = __shfl_sync(0xFFFFFFFFu, ticket, 0);
      if (ticket >= total) {
        pdl_launch();
        const int s = it % kStages;
        mbar_wait(&empty[s], ((it / kStages) & 1u) ^ 1u);
        if (lane == 0) {
          hdr[s] = -1;
          mbar_arrive(&full[s]);
        }
        mbar_arrive(&full[s]);
        if (lane == 0) {
          __threadfence();
          if (atomicAdd(ws + 1, 1) == static_cast<int>(gridDim.x) - 1) {
            atomicExch(ws, 0);
            atomicExch(ws + 1, 0);
            __threadfence();
          }
        }
        break;
      }
      const Item item = decode_item<kSlabs, kRows>(ticket, plan, start, cnt, num_experts);
      const int nst = kStagesPerTile / item.splits;
      const int row = lane / kLanesPerRow, part = lane % kLanesPerRow;
      const bool valid = row < item.rows;
      const int src = valid ? dst2src[offsets[item.expert] + item.chunk * kRows + row] : 0;
      const __nv_bfloat16* xr = valid ? x + static_cast<int64_t>(src / top_k) * kK : x;
      const uint8_t* wb = weight + item.expert * kExpertW + item.slab * kTN * kTileBytes;
      const uint8_t* sb = scales + item.expert * kExpertS + item.slab * kTN * kTileScaleBytes;
      const int st0 = item.split * nst;
#pragma unroll 1
      for (int st = 0; st < nst; ++st, ++it) {
        const int s = it % kStages;
        mbar_wait(&empty[s], ((it / kStages) & 1u) ^ 1u);
        uint8_t* stage = smem + s * L::kStage;
        const int64_t kt0 = static_cast<int64_t>(st0 + st) * kKC;
        if (lane == 0) {
          hdr[s] = ticket;
          mbar_arrive_tx(&full[s], L::kTx);
#pragma unroll
          for (int kk = 0; kk < kKC; ++kk) {
            bulk_g2s(stage + kk * kTN * kTileBytes, wb + (kt0 + kk) * NT * kTileBytes, kTN * kTileBytes, &full[s]);
            bulk_g2s(stage + L::kW + kk * kTN * kTileScaleBytes, sb + (kt0 + kk) * kN, kTN * kTileScaleBytes,
                     &full[s]);
          }
        }
        uint8_t* act = stage + L::kW + L::kS + row * 32;
#pragma unroll
        for (int q = part; q < kChunks; q += kLanesPerRow) {
          const int kk = q >> 1, c = q & 1;
          cp_async16(act + kk * L::kSmemRows * 32 + ((c ^ ((row >> 2) & 1)) * 16), xr + (kt0 + kk) * kTileK + c * 8,
                     valid);
        }
        cp_async_arrive_noinc(&full[s]);
      }
    }
  } else {
    int* cnt_ws = ws + 2;
    uint32_t it = 0;
#pragma unroll 1
    for (;;) {
      const int s = it % kStages;
      mbar_wait(&full[s], (it / kStages) & 1u);
      const int ticket = *reinterpret_cast<volatile int*>(&hdr[s]);
      if (ticket < 0) break;
      const Item item = decode_item<kSlabs, kRows>(ticket, plan, start, cnt, num_experts);
      const int nst = kStagesPerTile / item.splits;
      switch ((item.rows + 7) >> 3) {
        case 1:
          consume_item<kN, kK, kTN, kKC, kStages, kRows, kMaxSplit, kMode, 1>(smem, full, empty, it, nst, warp, lane,
              ticket, start, cnt, num_experts, pmax, gscale, y, offsets, dst2src, cnt_ws, partial);
          break;
        case 2:
          consume_item<kN, kK, kTN, kKC, kStages, kRows, kMaxSplit, kMode, 2>(smem, full, empty, it, nst, warp, lane,
              ticket, start, cnt, num_experts, pmax, gscale, y, offsets, dst2src, cnt_ws, partial);
          break;
        case 3:
          if constexpr (kRows > 16)
            consume_item<kN, kK, kTN, kKC, kStages, kRows, kMaxSplit, kMode, (kRows > 16 ? 3 : 2)>(smem, full, empty,
                it, nst, warp, lane, ticket, start, cnt, num_experts, pmax, gscale, y, offsets, dst2src, cnt_ws,
                partial);
          break;
        default:
          if constexpr (kRows > 24)
            consume_item<kN, kK, kTN, kKC, kStages, kRows, kMaxSplit, kMode, (kRows > 24 ? 4 : 2)>(smem, full, empty,
                it, nst, warp, lane, ticket, start, cnt, num_experts, pmax, gscale, y, offsets, dst2src, cnt_ws,
                partial);
          break;
      }
      it += nst;
    }
  }
  pdl_launch();
}

template <int kN, int kK, int kTN, int kKC, int kStages, int kRows, int kMaxSplit, int kMode>
void run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView scales,
    tvm::ffi::TensorView gscale,
    tvm::ffi::TensorView y,
    tvm::ffi::TensorView counts,
    tvm::ffi::TensorView offsets,
    tvm::ffi::TensorView dst2src,
    tvm::ffi::TensorView ws,
    tvm::ffi::TensorView partial,
    int64_t pmax,
    int64_t top_k) {
  using namespace host;
  using L = Layout<kTN, kKC, kStages, kRows>;
  constexpr int64_t kExpertWords = static_cast<int64_t>(kK) * kN / 8;
  constexpr int64_t kExpertScales = static_cast<int64_t>(kK) / 16 * kN;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  auto M = SymbolicSize{"tokens"};
  auto R = SymbolicSize{"routed_rows"};
  auto E = SymbolicSize{"num_experts"};
  auto O = SymbolicSize{"num_offsets"};
  TensorMatcher({M, kK}).with_dtype<bf16_t>().with_device(device).verify(x);
  TensorMatcher({R, kN}).with_dtype<bf16_t>().with_device(device).verify(y);
  TensorMatcher({-1, -1, -1}).with_dtype<int32_t>().with_device(device).verify(weight);
  TensorMatcher({-1, -1, -1}).with_dtype<fp8_e4m3_t>().with_device(device).verify(scales);
  TensorMatcher({-1}).with_dtype<bf16_t>().with_device(device).verify(gscale);
  TensorMatcher({E}).with_dtype<int32_t>().with_device(device).verify(counts);
  TensorMatcher({O}).with_dtype<int32_t>().with_device(device).verify(offsets);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(dst2src);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(ws);
  TensorMatcher({-1}).with_dtype<float>().with_device(device).verify(partial);
  RuntimeCheck(top_k >= 1 && R.unwrap() == M.unwrap() * top_k, "y must have tokens * top_k rows");
  RuntimeCheck(E.unwrap() >= 1 && E.unwrap() <= kMaxExperts && O.unwrap() >= E.unwrap() + 1, "unsupported experts");
  RuntimeCheck(
      weight.size(0) >= E.unwrap() && weight.size(1) * weight.size(2) == kExpertWords,
      "weight is not Marlin-packed NVFP4 (K, N) experts");
  RuntimeCheck(
      scales.size(0) == weight.size(0) && scales.size(1) * scales.size(2) == kExpertScales,
      "scales do not match the Marlin weights");
  RuntimeCheck(gscale.size(0) >= E.unwrap(), "global scales too small");
  RuntimeCheck(pmax >= 0 && pmax <= (int64_t{1} << 24), "pmax out of range");
  RuntimeCheck(ws.size(0) >= 2 + pmax * kTN, "workspace too small for pmax split counters");
  RuntimeCheck(kMaxSplit == 1 || partial.size(0) >= pmax * L::kPartial, "partial workspace too small for pmax pairs");
  for (const void* p : {x.data_ptr(), weight.data_ptr(), scales.data_ptr(), y.data_ptr(), partial.data_ptr()})
    RuntimeCheck(reinterpret_cast<std::uintptr_t>(p) % 16 == 0, "operands must be 16-byte aligned");
  if (M.unwrap() == 0) return;
  constexpr auto kernel = mdec_kernel<kN, kK, kTN, kKC, kStages, kRows, kMaxSplit, kMode>;
  constexpr int kThreads = (kTN + 1) * 32;
  static const int grid = [] {
    host::RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, L::kBytes));
    int dev = 0, sms = 0, per_sm = 0;
    host::RuntimeDeviceCheck(cudaGetDevice(&dev));
    host::RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    host::RuntimeDeviceCheck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, kThreads, L::kBytes));
    host::RuntimeCheck(per_sm >= 1, "bv_mdec does not fit on an SM");
    return sms * per_sm;
  }();
  host::LaunchKernel(dim3(static_cast<unsigned>(grid)), dim3(kThreads), x.device(), L::kBytes)
      .config({.use_pdl = true})(
          kernel,
          static_cast<const __nv_bfloat16*>(x.data_ptr()),
          static_cast<const uint8_t*>(weight.data_ptr()),
          static_cast<const uint8_t*>(scales.data_ptr()),
          static_cast<const __nv_bfloat16*>(gscale.data_ptr()),
          static_cast<__nv_bfloat16*>(y.data_ptr()),
          static_cast<const int*>(counts.data_ptr()),
          static_cast<const int*>(offsets.data_ptr()),
          static_cast<const int*>(dst2src.data_ptr()),
          static_cast<int*>(ws.data_ptr()),
          static_cast<float*>(partial.data_ptr()),
          static_cast<int>(pmax),
          static_cast<int>(E.unwrap()),
          static_cast<int>(top_k));
}
}
