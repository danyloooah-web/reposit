#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cstdint>
#include <stdexcept>
#include <cuda_bf16.h>

// PKV (r4x07): the attention prologue of a prefill visit as two row-local launches.
//   qr_kernel: q (scale, L2 clip[, tau]) and rel (scale, L2 clip[, tau]) - bv_prem's second half, optionally with the
//              global layers' log-scaling tau (stock QKL2ClipFwd's output_scale: bf16-round, then one multiply).
//   kv_kernel: the k / v short convolution (static taps as bv_prem, or the global layers' dynamic taps as stock's
//              _sconv_prefill_kernel), the k clip and the v RMS norm, written either to plain [tokens, 512] outputs or
//              straight into the KV pool rows (pool[loc[row]], loc 0 and locs outside (0, limit) skipped), which is
//              what stock's store_kvcache_kernel does with those outputs.
namespace sglang::bv_pkv {

using bf16 = __nv_bfloat16;
constexpr int kD = 128, kDRel = 16, W = 4, kKv = 4 * kD;

__device__ __forceinline__ float bf(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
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

template <int GAP>
__device__ __forceinline__ uint4 get8(bf16 const* p) {
  if constexpr (GAP == 0) {
    return *reinterpret_cast<uint4 const*>(p);
  } else {
    uint2 const a = *reinterpret_cast<uint2 const*>(p), b = *reinterpret_cast<uint2 const*>(p + GAP);
    return make_uint4(a.x, a.y, b.x, b.y);
  }
}

template <int GAP>
__device__ __forceinline__ void put8(bf16* p, uint4 const& v) {
  if constexpr (GAP == 0) {
    *reinterpret_cast<uint4*>(p) = v;
  } else {
    *reinterpret_cast<uint2*>(p) = make_uint2(v.x, v.y);
    *reinterpret_cast<uint2*>(p + GAP) = make_uint2(v.z, v.w);
  }
}

__device__ __forceinline__ float at(uint4 const& v, int i) {
  uint32_t const w = i < 2 ? v.x : i < 4 ? v.y : i < 6 ? v.z : v.w;
  return __uint_as_float((i & 1) ? (w & 0xFFFF0000u) : (w << 16));
}

__device__ __forceinline__ uint4 pack8(float const (&v)[8]) {
  uint4 raw;
  bf16* h = reinterpret_cast<bf16*>(&raw);
#pragma unroll
  for (int i = 0; i < 8; ++i) h[i] = __float2bfloat16_rn(v[i]);
  return raw;
}

// ------------------------------------------------------------------------------------------------ q / rel
struct QRParams {
  bf16 const *q, *r;
  int64_t sp;
  bf16 const *q_scale, *r_scale;
  float const* tau;
  bf16 *out_q, *out_r;
  int tokens;
  float qk_threshold, rel_threshold, clip_eps;
};

template <int HEADS, int ROWS, int UNROLL, bool TAU>
__global__ void __launch_bounds__(HEADS * 8) qr_kernel(QRParams p) {
  int const row0 = blockIdx.x * ROWS, t = threadIdx.x;
  int const head = t / 8, l = t % 8;
  bool const rel = l < kDRel / 8;
  uint4 const s0 = get8<0>(p.q_scale + head * kD + l * 8), s1 = get8<0>(p.q_scale + head * kD + 64 + l * 8);
  uint4 const s2 = rel ? get8<0>(p.r_scale + head * kDRel + l * 8) : make_uint4(0, 0, 0, 0);
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;");
  for (int base = row0; base < row0 + ROWS; base += UNROLL) {
    uint4 a[UNROLL], b[UNROLL], c[UNROLL];
    float tau[UNROLL];
#pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      a[u] = b[u] = c[u] = make_uint4(0, 0, 0, 0);
      tau[u] = 1.0f;
      if (base + u < p.tokens) {
        bf16 const* x = p.q + int64_t(base + u) * p.sp + head * kD + l * 8;
        a[u] = get8<0>(x);
        b[u] = get8<0>(x + 64);
        if (rel) c[u] = get8<0>(p.r + int64_t(base + u) * p.sp + head * kDRel + l * 8);
        if constexpr (TAU) tau[u] = p.tau[base + u];
      }
    }
#pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      int const row = base + u;
      if (row >= p.tokens) break;
      float y0[8], y1[8], y2[8], acc = 0.0f, racc = 0.0f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        y0[j] = __fmul_rn(at(s0, j), at(a[u], j));
        acc = __fmaf_rn(y0[j], y0[j], acc);
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        y1[j] = __fmul_rn(at(s1, j), at(b[u], j));
        acc = __fmaf_rn(y1[j], y1[j], acc);
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        y2[j] = __fmul_rn(at(s2, j), at(c[u], j));
        racc = __fmaf_rn(y2[j], y2[j], racc);
      }
      float const qc = clip_coeff(lane_sum8(acc), p.qk_threshold, p.clip_eps);
      float const rc = clip_coeff(lane_sum8(racc), p.rel_threshold, p.clip_eps);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        y0[j] = __fmul_rn(y0[j], qc);
        y1[j] = __fmul_rn(y1[j], qc);
        y2[j] = __fmul_rn(y2[j], rc);
        if constexpr (TAU) {
          y0[j] = __fmul_rn(bf(y0[j]), tau[u]);
          y1[j] = __fmul_rn(bf(y1[j]), tau[u]);
          y2[j] = __fmul_rn(bf(y2[j]), tau[u]);
        }
      }
      bf16* o = p.out_q + int64_t(row) * HEADS * kD + head * kD + l * 8;
      put8<0>(o, pack8(y0));
      put8<0>(o + 64, pack8(y1));
      if (rel) put8<0>(p.out_r + int64_t(row) * HEADS * kDRel + head * kDRel + l * 8, pack8(y2));
    }
  }
}

template <int HEADS, int ROWS, int UNROLL, bool TAU>
void run_qr(tvm::ffi::TensorView q, int64_t r, int64_t sp, int64_t q_scale, int64_t r_scale, int64_t tau, int64_t out_q, int64_t out_r, int64_t tokens, double qk_threshold, double rel_threshold, double clip_eps) {
  auto in = [](int64_t a) { return reinterpret_cast<bf16 const*>(a); };
  if (tokens <= 0) return;
  if (TAU && tau == 0) throw std::runtime_error("bv_pkv: tau");
  QRParams p{static_cast<bf16 const*>(q.data_ptr()), in(r), sp, in(q_scale), in(r_scale), reinterpret_cast<float const*>(tau), reinterpret_cast<bf16*>(out_q), reinterpret_cast<bf16*>(out_r), int(tokens),
             float(qk_threshold), float(rel_threshold), float(clip_eps)};
  host::LaunchKernel(dim3(static_cast<uint32_t>((tokens + ROWS - 1) / ROWS)), HEADS * 8, q.device()).enable_pdl(true)(qr_kernel<HEADS, ROWS, UNROLL, TAU>, p);
}

// ------------------------------------------------------------------------------------------------ k / v
struct KVParams {
  bf16 const *k, *v;
  int64_t sp;
  bf16 const *k_weight, *v_weight;
  int64_t sw0, sw1;
  bf16 const *k_dyn, *v_dyn;        // DYN: [tokens, 4 heads, W] bf16, contiguous
  bf16 const *k_cache, *v_cache;
  int64_t sc0, sc1;
  int64_t const* indices;
  bool const* mask;
  int64_t const* cu;
  int32_t const* seq;
  bf16 *out_k, *out_v;              // plain: [tokens, 512]; STORE: the pools [limit.., 512]
  void const* loc;                  // STORE: [tokens] int64 or int32
  int64_t limit;
  int tokens, loc64, n_seqs, n_slots;   // seq ids are clamped to [0, n_seqs), a cache slot outside (0, n_slots) reads zeros
  int per;                              // rows a block (a multiple of UNROLL)
  float qk_threshold, clip_eps, norm_eps;
};

template <int UNROLL, bool DYN, bool STORE, bool V>
__device__ __forceinline__ void conv_lane(KVParams const& p, int row0, int head, int col) {
  constexpr int GAP = V ? 64 : 0;
  constexpr float kScale = DYN ? 0.3333333432674408f : 0.4472135901451111f;
  bf16 const* x = (V ? p.v : p.k) + col;
  bf16 const* cache = (V ? p.v_cache : p.k_cache) + col;
  bf16 const* w = V ? p.v_weight : p.k_weight;
  bf16 const* dyn = (V ? p.v_dyn : p.k_dyn) + head * W;
  bf16* out = (V ? p.out_v : p.out_k) + col;
  float wt[W][8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    int const c = col + (i < 4 ? i : i + (GAP ? GAP - 4 : 0));
#pragma unroll
    for (int tap = 0; tap < W; ++tap) {
      // static: weight [512, W], tap = W - 1 - lag; dynamic: static_w [W, 512], indexed by lag
      if constexpr (DYN)
        wt[tap][i] = __bfloat162float(w[tap * p.sw0 + c * p.sw1]);
      else
        wt[tap][i] = __bfloat162float(w[c * p.sw0 + tap * p.sw1]);
    }
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;");
  uint4 h[3];
#pragma unroll
  for (int i = 0; i < 3; ++i) h[i] = get8<GAP>(x + int64_t(max(row0 - 3 + i, 0)) * p.sp);
  for (int base = row0; base < row0 + p.per; base += UNROLL) {
    uint4 cur[UNROLL];
    uint2 dw[UNROLL];
    int64_t dst[UNROLL];
#pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      bool const live = base + u < p.tokens;
      cur[u] = live ? get8<GAP>(x + int64_t(base + u) * p.sp) : make_uint4(0, 0, 0, 0);
      dw[u] = make_uint2(0, 0);
      if constexpr (DYN) {
        if (live) dw[u] = *reinterpret_cast<uint2 const*>(dyn + int64_t(base + u) * (4 * W));
      }
      dst[u] = base + u;
      if constexpr (STORE) {
        dst[u] = 0;
        if (live) dst[u] = p.loc64 ? static_cast<int64_t const*>(p.loc)[base + u] : int64_t(static_cast<int32_t const*>(p.loc)[base + u]);
      }
    }
#pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      int const row = base + u;
      if (row < p.tokens) {
        int const seq = min(max(p.seq[row], 0), p.n_seqs - 1);
        int const bos = int(p.cu[seq]);
        uint4 t[3] = {h[0], h[1], h[2]};
        if (row - bos < 3) {
          int64_t const slot = p.indices[seq];
          bool const has = p.mask[seq] && slot > 0 && slot < p.n_slots;
#pragma unroll
          for (int i = 0; i < 3; ++i) {
            int const src = row - 3 + i;
            int const off = src - bos + W - 1;      // 0 .. 2 for a row of its sequence; anything else reads zeros
            if (src < bos) t[i] = (has && off >= 0) ? get8<GAP>(cache + slot * p.sc0 + int64_t(off) * p.sc1) : make_uint4(0, 0, 0, 0);
          }
        }
        float c[8], acc = 0.0f;
        if constexpr (DYN) {
          float const d0 = __uint_as_float(dw[u].x << 16), d1 = __uint_as_float(dw[u].x & 0xFFFF0000u);
          float const d2 = __uint_as_float(dw[u].y << 16), d3 = __uint_as_float(dw[u].y & 0xFFFF0000u);
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            float const x0 = at(cur[u], i);
            float a = __fmul_rn(x0, __fadd_rn(wt[0][i], d0));
            a = __fmaf_rn(at(t[2], i), __fadd_rn(wt[1][i], d1), a);
            a = __fmaf_rn(at(t[1], i), __fadd_rn(wt[2][i], d2), a);
            a = __fmaf_rn(at(t[0], i), __fadd_rn(wt[3][i], d3), a);
            c[i] = bf(__fmul_rn(__fadd_rn(a, x0), kScale));
          }
        } else {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            float const x0 = at(cur[u], i);
            float a = __fmaf_rn(at(t[0], i), wt[0][i], 0.0f);
            a = __fmaf_rn(at(t[1], i), wt[1][i], a);
            a = __fmaf_rn(at(t[2], i), wt[2][i], a);
            a = __fmaf_rn(x0, wt[3][i], a);
            c[i] = bf(__fmul_rn(__fadd_rn(a, x0), kScale));
          }
        }
        float coeff;
        if constexpr (V) {
#pragma unroll
          for (int i = 0; i < 8; ++i) acc = __fmaf_rn(c[i], c[i], acc);
          acc = __fadd_rn(acc, __shfl_xor_sync(0xFFFFFFFF, acc, 8));
          coeff = rsqrt_approx(__fmaf_rn(lane_sum8(acc), 0.0078125f, p.norm_eps));
        } else {
          int const half = (threadIdx.x >> 3) & 1;
          if (half == 0)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc = __fmaf_rn(c[i], c[i], acc);
          float const first = __shfl_xor_sync(0xFFFFFFFF, acc, 8);
          if (half == 1) {
            acc = first;
#pragma unroll
            for (int i = 0; i < 8; ++i) acc = __fmaf_rn(c[i], c[i], acc);
          }
          float const total = lane_sum8(acc);
          float const other = __shfl_xor_sync(0xFFFFFFFF, total, 8);
          coeff = clip_coeff(half ? total : other, p.qk_threshold, p.clip_eps);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) c[i] = __fmul_rn(c[i], coeff);
        if constexpr (STORE) {
          if (dst[u] > 0 && dst[u] < p.limit) put8<GAP>(out + dst[u] * kKv, pack8(c));
        } else {
          put8<GAP>(out + int64_t(row) * kKv, pack8(c));
        }
      }
      h[0] = h[1];
      h[1] = h[2];
      h[2] = cur[u];
    }
  }
}

template <int UNROLL, bool DYN, bool STORE>
__global__ void __launch_bounds__(128) kv_kernel(KVParams p) {
  int const row0 = blockIdx.x * p.per, t = threadIdx.x;
  if (t < 64) {
    conv_lane<UNROLL, DYN, STORE, false>(p, row0, t / 16, (t / 16) * kD + (t % 16) * 8);
  } else {
    conv_lane<UNROLL, DYN, STORE, true>(p, row0, (t - 64) / 16, ((t - 64) / 16) * kD + (t % 16) * 4);
  }
}

template <int UNROLL, bool DYN, bool STORE>
void run_kv(tvm::ffi::TensorView k, int64_t v, int64_t sp, int64_t k_weight, int64_t v_weight, int64_t sw0, int64_t sw1, int64_t k_dyn, int64_t v_dyn, int64_t k_cache, int64_t v_cache, int64_t sc0, int64_t sc1,
            int64_t indices, int64_t mask, int64_t cu, int64_t seq, int64_t out_k, int64_t out_v, int64_t loc, int64_t loc64, int64_t limit, int64_t tokens, int64_t n_seqs, int64_t n_slots, int64_t per, double qk_threshold, double clip_eps, double norm_eps) {
  auto ptr = [](int64_t a) { return reinterpret_cast<void*>(a); };
  auto in = [&](int64_t a) { return static_cast<bf16 const*>(ptr(a)); };
  if (tokens <= 0) return;
  if (DYN && (k_dyn == 0 || v_dyn == 0)) throw std::runtime_error("bv_pkv: dynamic taps");
  if (STORE && (loc == 0 || limit <= 0)) throw std::runtime_error("bv_pkv: pool rows");
  if (n_seqs <= 0 || n_slots <= 0) throw std::runtime_error("bv_pkv: sequences");
  if (per <= 0 || per % UNROLL != 0 || per > 4096) throw std::runtime_error("bv_pkv: rows a block");
  KVParams p{static_cast<bf16 const*>(k.data_ptr()), in(v), sp, in(k_weight), in(v_weight), sw0, sw1, in(k_dyn), in(v_dyn), in(k_cache), in(v_cache), sc0, sc1, static_cast<int64_t const*>(ptr(indices)),
             static_cast<bool const*>(ptr(mask)), static_cast<int64_t const*>(ptr(cu)), static_cast<int32_t const*>(ptr(seq)), static_cast<bf16*>(ptr(out_k)), static_cast<bf16*>(ptr(out_v)), ptr(loc), limit,
             int(tokens), int(loc64), int(n_seqs), int(n_slots), int(per), float(qk_threshold), float(clip_eps), float(norm_eps)};
  host::LaunchKernel(dim3(static_cast<uint32_t>((tokens + per - 1) / per)), 128, k.device()).enable_pdl(true)(kv_kernel<UNROLL, DYN, STORE>, p);
}
}
