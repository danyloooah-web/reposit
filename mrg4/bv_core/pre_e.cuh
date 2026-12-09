#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cstdint>
#include <cuda_bf16.h>

namespace sglang::bv_pree {

using bf16 = __nv_bfloat16;
constexpr int kThreads = 128;
constexpr int kD = 128;

__device__ __forceinline__ float bf(float v) {
  return __bfloat162float(__float2bfloat16_rn(v));
}

__device__ __forceinline__ float rsqrt_approx(float x) {
  float y;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float lane_sum8(float v) {
  v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFF, v, 4));
  v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFF, v, 2));
  return __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFF, v, 1));
}

__device__ __forceinline__ float clip_coeff(float total, float threshold, float eps) {
  float const norm = total > 0.0f ? __fmul_rn(total, rsqrt_approx(total)) : 0.0f;
  float const coeff = __fdiv_rn(threshold, __fadd_rn(eps, norm));
  return coeff >= 1.0f ? 1.0f : coeff;
}

struct Params {
  bf16 const *q, *k, *v, *r;
  int64_t sp;
  void const *k_weight, *v_weight;
  int64_t sw0, sw1;
  void const *k_dynamic, *v_dynamic;
  int dyn_groups, dyn_rows;
  bf16 *k_cache, *v_cache;
  int64_t sc0, sc1;
  int64_t const* indices;
  bool const* mask;
  bool const* track_mask;
  int64_t const* track_indices;
  int64_t const* cu;
  int32_t const* seq;
  int64_t const* positions;
  void const *q_scale, *r_scale;
  bf16 const* rel_proj;
  bf16 *out_q, *out_k, *out_v, *out_rel;
  bf16 *k_window, *v_window;
  int64_t swb, swt, sww;
  float qk_threshold, rel_threshold, clip_eps, norm_eps;
  float tau_floor_rcp, tau_alpha;
  int32_t const* seqlens_k;
  int window_left;
  float left_pad;
  // r4s5 (extend): the k / v conv-cache update and mamba-track copies of a request, done by the last of its first rows
  int32_t const* ci;
  bool const* has;
  int32_t const* qsl;
  int64_t const* tidx;
  int64_t ts0, ts1;
  bool const* tmask;
  int64_t const* tdst;
  int64_t tds;
  int* counters;
  int ext_rows;
};

template <typename T>
__device__ __forceinline__ float to_f(T v) {
  if constexpr (sizeof(T) == 2)
    return __bfloat162float(v);
  else
    return v;
}

__device__ __forceinline__ float2 load2(bf16 const* p) {
  return __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(p));
}

__device__ __forceinline__ void store2(bf16* p, float a, float b) {
  *reinterpret_cast<__nv_bfloat162*>(p) = __floats2bfloat162_rn(a, b);
}

__device__ __forceinline__ void load8(bf16 const* p, float (&v)[8]) {
  uint4 const raw = *reinterpret_cast<uint4 const*>(p);
  bf16 const* h = reinterpret_cast<bf16 const*>(&raw);
#pragma unroll
  for (int i = 0; i < 8; ++i)
    v[i] = __bfloat162float(h[i]);
}

__device__ __forceinline__ void store8(bf16* p, float const (&v)[8]) {
  uint4 raw;
  bf16* h = reinterpret_cast<bf16*>(&raw);
#pragma unroll
  for (int i = 0; i < 8; ++i)
    h[i] = __float2bfloat16_rn(v[i]);
  *reinterpret_cast<uint4*>(p) = raw;
}

template <typename T>
__device__ __forceinline__ void load8_scale(void const* base, int offset, float (&v)[8]) {
  if constexpr (sizeof(T) == 2) {
    load8(static_cast<bf16 const*>(base) + offset, v);
  } else {
    float4 const* p4 = reinterpret_cast<float4 const*>(static_cast<float const*>(base) + offset);
    float4 const a = p4[0], b = p4[1];
    v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w;
    v[4] = b.x, v[5] = b.y, v[6] = b.z, v[7] = b.w;
  }
}

__device__ __forceinline__ void mma16816(float (&c)[4], uint32_t const (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
      : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(0.0f), "f"(0.0f), "f"(0.0f), "f"(0.0f));
}

__device__ __forceinline__ void cp_async8(void* smem, void const* gmem) {  // r4s5
  uint32_t const s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(s), "l"(gmem) : "memory");
}

__device__ __forceinline__ uint32_t pack(bf16 lo, bf16 hi) {
  return uint32_t(__bfloat16_as_ushort(lo)) | (uint32_t(__bfloat16_as_ushort(hi)) << 16);
}

template <
    int HEADS,
    int KV_HEADS,
    int W,
    typename TW,
    typename TS>
__global__ void __launch_bounds__(kThreads, 6) prologue_kernel(Params p) {  // r4s5: 6 blocks an SM, as the m1 kernel's 80 registers allow
  constexpr int PADDED_GROUP = HEADS / KV_HEADS;
  constexpr bool DYNAMIC = false, TAU = false, DECODE = false;
  constexpr int kGroup = HEADS / KV_HEADS;
  constexpr int kOutHeads = KV_HEADS * PADDED_GROUP;
  constexpr int kKvWidth = KV_HEADS * kD;
  constexpr int kDRel = 16;
  constexpr int kDyn = KV_HEADS * W;
  static_assert(kOutHeads <= 16 && (KV_HEADS == 1 || KV_HEADS == 2 || KV_HEADS == 4));
  constexpr int kPasses = (kKvWidth + 2 * kThreads - 1) / (2 * kThreads);
  static_assert(W == 4 && HEADS * 8 <= kThreads);
  constexpr float kScale = DYNAMIC ? 0.3333333432674408f : 0.4472135901451111f;
  __shared__ float conv[2][kKvWidth];
  __shared__ float coeff[2 * KV_HEADS];
  __shared__ float dyn[2][kDyn];
  int const row = blockIdx.x, part = blockIdx.y, t = threadIdx.x;
  constexpr int kVec = 4;  // r4s5: bf16 per thread of a 512-wide cache row
  static_assert(KV_HEADS * kD == kVec * kThreads);
  constexpr int kExtThread = kThreads - 32;  // r4s5: the counter's thread (its warp has no part in the reductions)
  static_assert(32 + 16 * KV_HEADS <= kExtThread);
  __shared__ int ext_last;
  __shared__ __align__(16) uint2 ext_rows[2][W - 1][kThreads];
  if (row >= p.ext_rows) {  // r4s5: a request's mamba-track copies (both caches), apart from the update's slot
    if (part != 0) return;
    int const b = row - p.ext_rows;
    if (p.tmask == nullptr || !p.tmask[b]) return;
    int64_t const dst = p.tdst[int64_t(b) * p.tds];
    int const bci = p.ci[b], bq = p.qsl[b + 1] - p.qsl[b];
    if (bci != -1 && bq > 0 && dst == int64_t(bci)) return;  // the track slot is the update's: its update block copies first
    asm volatile("griddepcontrol.wait;" ::: "memory");  // the rows copied are the previous launch's output
    bf16 const* xe[2] = {p.k, p.v};
    bf16* ce[2] = {p.k_cache, p.v_cache};
    int const col = kVec * t;
#pragma unroll
    for (int w = 0; w < W - 1; ++w) {
      int64_t const src = p.tidx[int64_t(b) * p.ts0 + w * p.ts1];
      if (src < 0) continue;  // r4w4h: a batch with no rows gives the engine's clamp -1; never read x[-1]
#pragma unroll
      for (int s = 0; s < 2; ++s)
        *reinterpret_cast<uint2*>(ce[s] + dst * p.sc0 + int64_t(w) * p.sc1 + col) = *reinterpret_cast<uint2 const*>(xe[s] + src * p.sp + col);
    }
    return;
  }
  int const lane = t % 32;
  int const seq = DECODE ? row : p.seq[row];
  int const bos = DECODE ? row : int(p.cu[seq]);
  int64_t const slot = p.indices[seq];
  bool const in_pool = p.mask[seq];
  bool const has_cache = in_pool && slot > 0;
  float tau = 1.0f;
  if constexpr (TAU) {
    float const ratio = fmaxf(__fmul_rn(float(p.positions[row] + 1), p.tau_floor_rcp), 1.0f);
    tau = __fadd_rn(1.0f, __fmul_rn(p.tau_alpha, logf(ratio)));
  }
  if (part == 0) {
    bf16 const* x[2] = {p.k, p.v};
    bf16* cache[2] = {p.k_cache, p.v_cache};
    TW const* w[2] = {static_cast<TW const*>(p.k_weight), static_cast<TW const*>(p.v_weight)};
    float weight[kPasses][2][W][2] = {};
    float2 prefix[kPasses][2][W] = {};
#pragma unroll
    for (int ps = 0; ps < kPasses; ++ps) {
      int const col = 2 * t + ps * 2 * kThreads;
      if (col < kKvWidth) {
#pragma unroll
        for (int s = 0; s < 2; ++s)
#pragma unroll
          for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int tap = 0; tap < W; ++tap) {
              int const lag = DYNAMIC ? tap : W - 1 - tap;
              weight[ps][s][tap][i] =
                  DYNAMIC ? to_f(w[s][lag * p.sw0 + (col + i) * p.sw1]) : bf(to_f(w[s][(col + i) * p.sw0 + tap * p.sw1]));
            }
#pragma unroll
        for (int s = 0; s < 2; ++s)
#pragma unroll
          for (int lag = 1; lag < W; ++lag) {
            int const src = row - lag;
            if constexpr (DECODE)
              prefix[ps][s][lag] = has_cache ? load2(cache[s] + slot * p.sc0 + int64_t(W - 1 - lag) * p.sc1 + col)
                                             : make_float2(0.0f, 0.0f);
            else
              prefix[ps][s][lag] = src < bos && in_pool
                                       ? load2(cache[s] + slot * p.sc0 + int64_t(src - bos + W - 1) * p.sc1 + col)
                                       : make_float2(0.0f, 0.0f);
          }
      }
    }
    // r4s5: the request's first rows (the only readers of its old cache rows) load the new cache rows (metadata and old
    // rows before the wait, like the prefix; its own rows after it); each counts itself once its reads are performed, and
    // the last one stores the new rows after its own outputs. Every old row read in this launch precedes every store.
    // The new rows go to shared memory by cp.async (no registers held across the conv); a thread copies and later
    // stores only its own 4 columns of each row.
    // r4w4h: a captured shape's padding rows map to the last request (the engine clamps si to B - 1); they are not
    // its readers (ext_readers counts real rows only), so they must not count, or the counter drifts across launches.
    bool const ext = row - bos < W - 1 && row < int(p.cu[seq + 1]);
    bool ext_alias = false;
    int ext_ci = -1, ext_readers = 0, ext_end = 0, ext_qlen = 0, ext_prev = 0;
    if (ext) {
      int const ci = p.ci[seq];
      ext_end = p.qsl[seq + 1];
      ext_qlen = ext_end - p.qsl[seq];
      ext_readers = min(W - 1, int(p.cu[seq + 1]) - bos);
      bool const valid = ci != -1 && ext_qlen > 0;
      ext_alias = valid && p.tmask != nullptr && p.tmask[seq] && p.tdst[int64_t(seq) * p.tds] == int64_t(ci);
      if (valid && !ext_alias) {
        ext_ci = ci;
        bool const hb = p.has[seq];
        int const col = kVec * t;
        bf16 const* ce[2] = {p.k_cache, p.v_cache};
#pragma unroll
        for (int s = 0; s < 2; ++s)
#pragma unroll
          for (int w = 0; w < W - 1; ++w)
            if (ext_qlen < W - 1 - w) {
              if (hb)
                cp_async8(&ext_rows[s][w][t], ce[s] + int64_t(ci) * p.sc0 + int64_t(w + ext_qlen) * p.sc1 + col);
              else
                ext_rows[s][w][t] = make_uint2(0u, 0u);
            }
        asm volatile("cp.async.commit_group;" ::: "memory");
      }
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;");
    if (ext) {
      if (ext_ci >= 0) {
        int const col = kVec * t;
        bf16 const* xe[2] = {p.k, p.v};
#pragma unroll
        for (int s = 0; s < 2; ++s)
#pragma unroll
          for (int w = 0; w < W - 1; ++w)
            if (ext_qlen >= W - 1 - w) cp_async8(&ext_rows[s][w][t], xe[s] + int64_t(ext_end - (W - 1) + w) * p.sp + col);
        asm volatile("cp.async.commit_group;" ::: "memory");
      }
    }
    if constexpr (DYNAMIC) {
      if (t < 2 * kDyn) {
        int const s = t / kDyn, n = t % kDyn;
        void const* d = s ? p.v_dynamic : p.k_dynamic;
        float value;
        if (p.dyn_groups) {
          float const* parts = static_cast<float const*>(d);
          float total = parts[int64_t(row) * kDyn + n];
          for (int g = 1; g < p.dyn_groups; ++g)
            total = __fadd_rn(total, parts[(int64_t(g) * p.dyn_rows + row) * kDyn + n]);
          value = bf(total);
        } else {
          value = __bfloat162float(static_cast<bf16 const*>(d)[int64_t(row) * kDyn + n]);
        }
        dyn[s][n] = value;
      }
    }
#pragma unroll
    for (int ps = 0; ps < kPasses; ++ps) {
      int const col = 2 * t + ps * 2 * kThreads;
      bool const active = col < kKvWidth;
      float2 xs[2][W] = {};
      if (active)
#pragma unroll
        for (int s = 0; s < 2; ++s)
#pragma unroll
          for (int lag = 0; lag < W; ++lag)
            xs[s][lag] = load2(x[s] + int64_t(DECODE ? row : max(row - lag, 0)) * p.sp + col);
      if constexpr (DYNAMIC) {
        if (ps == 0) __syncthreads();
      }
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        if (!active) break;
        float acc[2] = {0.0f, 0.0f};
#pragma unroll
        for (int tap = 0; tap < W; ++tap) {
          int const lag = DYNAMIC ? tap : W - 1 - tap;
          bool const from_x = row - lag >= bos;
          float2 const raw = from_x ? xs[s][lag] : prefix[ps][s][lag];
          float const value[2] = {from_x || has_cache ? raw.x : 0.0f, from_x || has_cache ? raw.y : 0.0f};
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            float wt = weight[ps][s][tap][i];
            if constexpr (DYNAMIC) wt = __fadd_rn(wt, dyn[s][(col / kD) * W + lag]);
            acc[i] = (DYNAMIC && tap == 0) ? __fmul_rn(value[i], wt) : __fmaf_rn(value[i], wt, acc[i]);
          }
        }
        if constexpr (DECODE) {
          if (has_cache) {
            bool const track = p.track_mask != nullptr && p.track_mask[row];
            int64_t const dest = track ? p.track_indices[row] : 0;
#pragma unroll
            for (int tap = 0; tap < W - 1; ++tap) {
              float2 const value = tap == W - 2 ? xs[s][0] : prefix[ps][s][W - 2 - tap];
              store2(cache[s] + slot * p.sc0 + int64_t(tap) * p.sc1 + col, value.x, value.y);
              if (track) store2(cache[s] + dest * p.sc0 + int64_t(tap) * p.sc1 + col, value.x, value.y);
            }
          }
        }
        conv[s][col] = bf(__fmul_rn(__fadd_rn(acc[0], xs[s][0].x), kScale));
        conv[s][col + 1] = bf(__fmul_rn(__fadd_rn(acc[1], xs[s][0].y), kScale));
      }
      if (ps == 0 && ext) {  // r4s5: count this row once its old-row reads are performed (after the first pass, so the
                             // wait for them overlaps the conv's own loads)
        asm volatile("cp.async.wait_all;" ::: "memory");  // this thread's old-row copies (short requests) are done
        __syncthreads();  // every thread's old-row reads are performed
        if (t == kExtThread) {
          // release: the block's old-row reads (performed, barrier above) are ordered before the count
          asm volatile("atom.add.release.gpu.s32 %0, [%1], 1;" : "=r"(ext_prev) : "l"(p.counters + seq) : "memory");
        }
      }
    }
    if (ext && t == kExtThread) {  // r4s5: the warp idle in the reductions below
      bool const last = ext_prev == ext_readers - 1;
      if (last) {
        p.counters[seq] = 0;
        asm volatile("fence.acq_rel.gpu;" ::: "memory");  // acquire: the other readers' counts (and reads) before the stores
      }
      ext_last = last;
    }
    __syncthreads();
    if (ext_ci >= 0) {  // r4s5: the last reader writes the request's new cache rows (every reader drains its copies)
      asm volatile("cp.async.wait_all;" ::: "memory");
      if (ext_last) {
        int const col = kVec * t;
        bf16* ce[2] = {p.k_cache, p.v_cache};
#pragma unroll
        for (int s = 0; s < 2; ++s)
#pragma unroll
          for (int w = 0; w < W - 1; ++w)
            *reinterpret_cast<uint2*>(ce[s] + int64_t(ext_ci) * p.sc0 + int64_t(w) * p.sc1 + col) = ext_rows[s][w][t];
      }
    }
    if (t < 32) {
      int const head = t / 8, l = t % 8;
      float acc = 0.0f;
      if (head < KV_HEADS) {
#pragma unroll
        for (int half = 0; half < 2; ++half)
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            float const v = conv[0][head * kD + half * 64 + l * 8 + j];
            acc = __fmaf_rn(v, v, acc);
          }
      }
      float const total = lane_sum8(acc);
      if (l == 0 && head < KV_HEADS) coeff[head] = clip_coeff(total, p.qk_threshold, p.clip_eps);
    } else if (t < 32 + 16 * KV_HEADS) {
      int const head = (t - 32) / 16, l = (t - 32) % 16;
      float acc = 0.0f;
      if (head < KV_HEADS) {
#pragma unroll
        for (int half = 0; half < 2; ++half)
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            float const v = conv[1][head * kD + half * 64 + l * 4 + j];
            acc = __fmaf_rn(v, v, acc);
          }
      }
      acc = __fadd_rn(acc, __shfl_xor_sync(0xFFFFFFFF, acc, 8));
      float const total = lane_sum8(acc);
      if (l == 0 && head < KV_HEADS) coeff[KV_HEADS + head] = rsqrt_approx(__fmaf_rn(total, 0.0078125f, p.norm_eps));
    }
    __syncthreads();
#pragma unroll
    for (int ps = 0; ps < kPasses; ++ps) {
      int const col = 2 * t + ps * 2 * kThreads;
      if (col >= kKvWidth) break;
      int const head = col / kD;
      store2(
          p.out_k + int64_t(row) * kKvWidth + col,
          __fmul_rn(conv[0][col], coeff[head]),
          __fmul_rn(conv[0][col + 1], coeff[head]));
      store2(
          p.out_v + int64_t(row) * kKvWidth + col,
          __fmul_rn(conv[1][col], coeff[KV_HEADS + head]),
          __fmul_rn(conv[1][col + 1], coeff[KV_HEADS + head]));
    }
    if (ext && ext_last && ext_alias) {  // r4s5: the track slot is the update's own: the track copy, then the update from it (SST's order)
      int const col = kVec * t;
      bf16* ce[2] = {p.k_cache, p.v_cache};
      {
        bf16 const* xe[2] = {p.k, p.v};
        int const ci = p.ci[seq], end = p.qsl[seq + 1], qlen = end - p.qsl[seq];
        bool const hb = p.has[seq];
        for (int s = 0; s < 2; ++s) {
          bf16* sl = ce[s] + int64_t(ci) * p.sc0 + col;
          for (int w = 0; w < W - 1; ++w)
            *reinterpret_cast<uint2*>(sl + int64_t(w) * p.sc1) = *reinterpret_cast<uint2 const*>(xe[s] + p.tidx[int64_t(seq) * p.ts0 + w * p.ts1] * p.sp + col);
          uint2 o[W - 1], nv[W - 1];
          for (int w = 0; w < W - 1; ++w) o[w] = *reinterpret_cast<uint2 const*>(sl + int64_t(w) * p.sc1);
          for (int w = 0; w < W - 1; ++w) {
            if (qlen >= W - 1 - w) {
              nv[w] = *reinterpret_cast<uint2 const*>(xe[s] + int64_t(end - (W - 1) + w) * p.sp + col);
            } else {
              int const src = w + qlen;
              nv[w] = hb ? (src == 1 ? o[1] : src == 2 ? o[2] : o[0]) : make_uint2(0u, 0u);
            }
          }
          for (int w = 0; w < W - 1; ++w) *reinterpret_cast<uint2*>(sl + int64_t(w) * p.sc1) = nv[w];
        }
      }
    }
  } else if (part == 1) {

    int const head = t / 8, l = t % 8;
    bf16* out = p.out_q + int64_t(row) * kOutHeads * kD;
    float scale[2][8];
    if (t < HEADS * 8) {
#pragma unroll
      for (int half = 0; half < 2; ++half)
        load8_scale<TS>(p.q_scale, head * kD + half * 64 + l * 8, scale[half]);
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;");
    if (t < HEADS * 8) {
      bf16 const* x = p.q + int64_t(row) * p.sp + head * kD;
      float v[2][8];
      float acc = 0.0f;
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        load8(x + half * 64 + l * 8, v[half]);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          v[half][j] = __fmul_rn(scale[half][j], v[half][j]);
          acc = __fmaf_rn(v[half][j], v[half][j], acc);
        }
      }
      float const c = clip_coeff(lane_sum8(acc), p.qk_threshold, p.clip_eps);
      int const out_head = (head / kGroup) * PADDED_GROUP + head % kGroup;
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        float y[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          y[j] = __fmul_rn(v[half][j], c);
          if constexpr (TAU) y[j] = __fmul_rn(bf(y[j]), tau);
        }
        store8(out + out_head * kD + half * 64 + l * 8, y);
      }
    } else {
      constexpr int kPad = PADDED_GROUP - kGroup;
      constexpr int kPadVecs = KV_HEADS * kPad * kD / 8;
      float const zero[8] = {};
      for (int i = t - HEADS * 8; i < kPadVecs; i += kThreads - HEADS * 8) {
        int const pad = i / (kD / 8), c = i % (kD / 8) * 8;
        int const out_head = (pad / kPad) * PADDED_GROUP + kGroup + pad % kPad;
        store8(out + out_head * kD + c, zero);
      }
    }
  } else {
    int const out_head = t / 8, l = t % 8;
    int const slot_in_group = out_head % PADDED_GROUP;
    bool const real = out_head < kOutHeads && slot_in_group < kGroup && l < 2;
    int const head = (out_head / PADDED_GROUP) * kGroup + slot_in_group;
    float scale[8] = {};
    if (real) load8_scale<TS>(p.r_scale, head * kDRel + l * 8, scale);
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;");
    float v[8] = {};
    if (real) {
      load8(p.r + int64_t(row) * p.sp + head * kDRel + l * 8, v);
#pragma unroll
      for (int j = 0; j < 8; ++j)
        v[j] = __fmul_rn(scale[j], v[j]);
    }
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j)
      acc = __fmaf_rn(v[j], v[j], acc);
    float const c = clip_coeff(lane_sum8(acc), p.rel_threshold, p.clip_eps);
    if (real) {
      float y[8];
#pragma unroll
      for (int j = 0; j < 8; ++j)
        y[j] = __fmul_rn(v[j], c);
      store8(p.out_rel + int64_t(row) * HEADS * kDRel + head * kDRel + l * 8, y);
    }
  }
}

template <
    int HEADS,
    int KV_HEADS,
    int W,
    typename TW,
    typename TS>
void run(
    tvm::ffi::TensorView q,
    int64_t k,
    int64_t v,
    int64_t r,
    int64_t sp,
    int64_t k_weight,
    int64_t v_weight,
    int64_t sw0,
    int64_t sw1,
    int64_t k_dynamic,
    int64_t v_dynamic,
    int64_t dyn_groups,
    int64_t k_cache,
    int64_t v_cache,
    int64_t sc0,
    int64_t sc1,
    int64_t indices,
    int64_t mask,
    int64_t track_mask,
    int64_t track_indices,
    int64_t cu,
    int64_t seq,
    int64_t positions,
    int64_t q_scale,
    int64_t r_scale,
    int64_t rel_proj,
    int64_t out_q,
    int64_t out_k,
    int64_t out_v,
    int64_t out_rel,
    int64_t k_window,
    int64_t v_window,
    int64_t swb,
    int64_t swt,
    int64_t sww,
    int64_t tokens,
    double qk_threshold,
    double rel_threshold,
    double clip_eps,
    double norm_eps,
    double tau_floor_rcp,
    double tau_alpha,
    int64_t seqlens_k,
    int64_t window_left,
    double left_pad,
    int64_t ci,
    int64_t has,
    int64_t qsl,
    int64_t nreq,
    int64_t tidx,
    int64_t ts0,
    int64_t ts1,
    int64_t tmask,
    int64_t tdst,
    int64_t tds,
    int64_t counters) {
  auto ptr = [](int64_t a) { return reinterpret_cast<void*>(a); };
  Params p{
      static_cast<bf16 const*>(q.data_ptr()),
      static_cast<bf16 const*>(ptr(k)),
      static_cast<bf16 const*>(ptr(v)),
      static_cast<bf16 const*>(ptr(r)),
      sp,
      ptr(k_weight),
      ptr(v_weight),
      sw0,
      sw1,
      ptr(k_dynamic),
      ptr(v_dynamic),
      int(dyn_groups),
      int(tokens),
      static_cast<bf16*>(ptr(k_cache)),
      static_cast<bf16*>(ptr(v_cache)),
      sc0,
      sc1,
      static_cast<int64_t const*>(ptr(indices)),
      static_cast<bool const*>(ptr(mask)),
      static_cast<bool const*>(ptr(track_mask)),
      static_cast<int64_t const*>(ptr(track_indices)),
      static_cast<int64_t const*>(ptr(cu)),
      static_cast<int32_t const*>(ptr(seq)),
      static_cast<int64_t const*>(ptr(positions)),
      ptr(q_scale),
      ptr(r_scale),
      static_cast<bf16 const*>(ptr(rel_proj)),
      static_cast<bf16*>(ptr(out_q)),
      static_cast<bf16*>(ptr(out_k)),
      static_cast<bf16*>(ptr(out_v)),
      static_cast<bf16*>(ptr(out_rel)),
      static_cast<bf16*>(ptr(k_window)),
      static_cast<bf16*>(ptr(v_window)),
      swb,
      swt,
      sww,
      float(qk_threshold),
      float(rel_threshold),
      float(clip_eps),
      float(norm_eps),
      float(tau_floor_rcp),
      float(tau_alpha),
      static_cast<int32_t const*>(ptr(seqlens_k)),
      int(window_left),
      float(left_pad)};
  p.ci = static_cast<int32_t const*>(ptr(ci));
  p.has = static_cast<bool const*>(ptr(has));
  p.qsl = static_cast<int32_t const*>(ptr(qsl));
  p.tidx = static_cast<int64_t const*>(ptr(tidx));
  p.ts0 = ts0;
  p.ts1 = ts1;
  p.tmask = static_cast<bool const*>(ptr(tmask));
  p.tdst = static_cast<int64_t const*>(ptr(tdst));
  p.tds = tds;
  p.counters = static_cast<int*>(ptr(counters));
  p.ext_rows = int(tokens);
  host::LaunchKernel(dim3(tokens + nreq, 3), kThreads, q.device()).enable_pdl(true)(prologue_kernel<HEADS, KV_HEADS, W, TW, TS>, p);
}
}
