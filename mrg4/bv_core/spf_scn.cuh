#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cstdint>
#include <stdexcept>
#include <cuda_bf16.h>

namespace sglang::bv_spf_scn {

constexpr int W = 4, VEC = 8, THREADS = 96, COLS = THREADS * VEC;

struct Params {
  uint16_t const* x;
  int64_t sx;
  uint16_t const* w;
  int64_t sw0, sw1;
  uint16_t const* cache;
  int64_t sc0, sc1;
  int64_t const* idx;
  unsigned char const* mask;
  int64_t const* cu;
  uint16_t const* partial;
  uint16_t const* attention;
  uint16_t* out;
  int n_seqs, rows, d, rows_per_cta;
  int lo, hi;  // SPF: only rows [lo, hi) are computed (the conv of a row reads rows r - 3 .. r of x, or the cache, as before)
  float scale;
};

__device__ __forceinline__ float fma_rn(float a, float b, float c) {
  float r;
  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
  return r;
}

__device__ __forceinline__ float add_rn(float a, float b) {
  float r;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ float mul_rn(float a, float b) {
  float r;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ unsigned pack_rn(float lo, float hi) {
  unsigned r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

__device__ __forceinline__ float lo_f(unsigned v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float hi_f(unsigned v) { return __uint_as_float(v & 0xffff0000u); }
__device__ __forceinline__ uint4 ld16(uint16_t const* p) { return __ldg(reinterpret_cast<uint4 const*>(p)); }
__device__ __forceinline__ void widen(uint4 const& u, float (&v)[VEC]) {
  v[0] = lo_f(u.x), v[1] = hi_f(u.x), v[2] = lo_f(u.y), v[3] = hi_f(u.y);
  v[4] = lo_f(u.z), v[5] = hi_f(u.z), v[6] = lo_f(u.w), v[7] = hi_f(u.w);
}

__device__ __forceinline__ int seq_end(Params const& p, int s) {
  int const e = int(p.cu[s + 1]);
  return s == p.n_seqs - 1 ? max(e, p.rows) : min(e, p.rows);
}

__device__ __forceinline__ int programs(Params const& p, int s) {
  int const a = max(int(p.cu[s]), p.lo), e = min(seq_end(p, s), p.hi);
  return e > a ? (e - a + p.rows_per_cta - 1) / p.rows_per_cta : 0;
}

__device__ __forceinline__ bool find(Params const& p, int& seq, int& chunk) {
  int const bx = blockIdx.x;
  if (p.n_seqs == 1) {
    seq = 0;
    chunk = bx;
    return bx < programs(p, 0);
  }
  __shared__ int found[2];
  __shared__ int warp_sum[THREADS / 32];
  int const tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  if (tid == 0) {
    found[0] = -1;
    found[1] = 0;
  }
  __syncthreads();
  int base = 0;
  for (int s0 = 0; s0 < p.n_seqs; s0 += THREADS) {
    int const sq = s0 + tid;
    int const cnt = sq < p.n_seqs ? programs(p, sq) : 0;
    int inc = cnt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      int const v = __shfl_up_sync(0xffffffffu, inc, off);
      if (lane >= off) inc += v;
    }
    if (lane == 31) warp_sum[warp] = inc;
    __syncthreads();
    int before = base, total = base;
#pragma unroll
    for (int k = 0; k < THREADS / 32; ++k) {
      if (k < warp) before += warp_sum[k];
      total += warp_sum[k];
    }
    int const excl = before + inc - cnt;
    if (cnt > 0 && bx >= excl && bx < excl + cnt) {
      found[0] = sq;
      found[1] = bx - excl;
    }
    __syncthreads();
    base = total;
    if (bx < base) break;
  }
  seq = found[0];
  chunk = found[1];
  return seq >= 0;
}

__device__ __forceinline__ void tap(Params const& p, int r, int lag, int64_t bos, int64_t slot, bool cached, int col, float (&v)[VEC]) {
  int64_t const src = int64_t(r) - lag;
  if (src >= bos) {
    widen(ld16(p.x + src * p.sx + col), v);
  } else if (cached) {
    widen(ld16(p.cache + slot * p.sc0 + (src - bos + W - 1) * p.sc1 + col), v);
  } else {
#pragma unroll
    for (int i = 0; i < VEC; ++i) v[i] = 0.f;
  }
}

template <int EPI, int U>
__global__ void __launch_bounds__(THREADS) kernel(Params const p) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;");
  int seq, chunk;
  if (!find(p, seq, chunk)) return;
  int const col = blockIdx.y * COLS + threadIdx.x * VEC;
  if (col >= p.d) return;
  int const a = max(int(p.cu[seq]), p.lo), e = min(seq_end(p, seq), p.hi);
  int const r_begin = a + chunk * p.rows_per_cta, r_end = min(r_begin + p.rows_per_cta, e);
  if (r_end <= r_begin) return;
  int64_t const bos = p.cu[seq], slot = p.idx[seq];
  bool const cached = p.mask[seq] != 0 && slot > 0;
  unsigned wp[W][VEC / 2];
#pragma unroll
  for (int t = 0; t < W; ++t)
#pragma unroll
    for (int i = 0; i < VEC; i += 2)
      wp[t][i / 2] = unsigned(p.w[(col + i) * p.sw0 + t * p.sw1]) | (unsigned(p.w[(col + i + 1) * p.sw0 + t * p.sw1]) << 16);
#define BV_SCN_W(t, i) (((i) & 1) ? hi_f(wp[t][(i) / 2]) : lo_f(wp[t][(i) / 2]))
  float h1[VEC], h2[VEC], h3[VEC];
  tap(p, r_begin, 1, bos, slot, cached, col, h1);
  tap(p, r_begin, 2, bos, slot, cached, col, h2);
  tap(p, r_begin, 3, bos, slot, cached, col, h3);
  for (int r0 = r_begin; r0 < r_end; r0 += U) {
    uint4 xs[U], as[EPI ? U : 1], ps[EPI == 1 ? U : 1];
#pragma unroll
    for (int u = 0; u < U; ++u) {
      int const r = min(r0 + u, r_end - 1);
      int64_t const o = int64_t(r) * p.d + col;
      xs[u] = ld16(p.x + int64_t(r) * p.sx + col);
      if constexpr (EPI != 0) as[u] = ld16(p.attention + o);
      if constexpr (EPI == 1) ps[u] = ld16(p.partial + o);
    }
#pragma unroll
    for (int u = 0; u < U; ++u) {
      int const r = r0 + u;
      float cur[VEC], acc[VEC];
      widen(xs[u], cur);
#pragma unroll
      for (int i = 0; i < VEC; ++i) {
        float v = fma_rn(h3[i], BV_SCN_W(0, i), 0.f);
        v = fma_rn(h2[i], BV_SCN_W(1, i), v);
        v = fma_rn(h1[i], BV_SCN_W(2, i), v);
        v = fma_rn(cur[i], BV_SCN_W(3, i), v);
        acc[i] = mul_rn(add_rn(v, cur[i]), p.scale);
      }
      unsigned pk[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) pk[i] = pack_rn(acc[2 * i], acc[2 * i + 1]);
      if constexpr (EPI != 0) {
        uint4 const av = as[EPI ? u : 0];
        unsigned const aw[4] = {av.x, av.y, av.z, av.w};
        unsigned pw[4] = {0u, 0u, 0u, 0u};
        if constexpr (EPI == 1) {
          uint4 const pv = ps[EPI == 1 ? u : 0];
          pw[0] = pv.x, pw[1] = pv.y, pw[2] = pv.z, pw[3] = pv.w;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if constexpr (EPI == 1)
            pk[i] = pack_rn(add_rn(add_rn(add_rn(0.f, lo_f(pw[i])), lo_f(aw[i])), lo_f(pk[i])), add_rn(add_rn(add_rn(0.f, hi_f(pw[i])), hi_f(aw[i])), hi_f(pk[i])));
          else
            pk[i] = pack_rn(add_rn(lo_f(aw[i]), lo_f(pk[i])), add_rn(hi_f(aw[i]), hi_f(pk[i])));
        }
      }
      if (r < r_end) *reinterpret_cast<uint4*>(p.out + int64_t(r) * p.d + col) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
#pragma unroll
      for (int i = 0; i < VEC; ++i) h3[i] = h2[i], h2[i] = h1[i], h1[i] = cur[i];
    }
  }
}

#undef BV_SCN_W

template <int EPI, int U>
void run(tvm::ffi::TensorView x, int64_t sx, int64_t w, int64_t sw0, int64_t sw1, int64_t cache, int64_t sc0, int64_t sc1, int64_t idx, int64_t mask, int64_t cu, int64_t partial, int64_t attention, int64_t out,
         int64_t n_seqs, int64_t rows, int64_t d, int64_t rows_per_cta, double scale, int64_t lo, int64_t hi) {
  if (lo < 0 || hi > rows || hi <= lo) throw std::runtime_error("bv_spf_scn: window");
  auto in = [](int64_t a) { return reinterpret_cast<uint16_t const*>(a); };
  Params p{static_cast<uint16_t const*>(x.data_ptr()), sx, in(w), sw0, sw1, in(cache), sc0, sc1, reinterpret_cast<int64_t const*>(idx), reinterpret_cast<unsigned char const*>(mask),
           reinterpret_cast<int64_t const*>(cu), in(partial), in(attention), reinterpret_cast<uint16_t*>(out), int(n_seqs), int(rows), int(d), int(rows_per_cta), int(lo), int(hi), float(scale)};
  host::LaunchKernel(dim3(static_cast<uint32_t>((hi - lo + rows_per_cta - 1) / rows_per_cta + n_seqs), static_cast<uint32_t>((d + COLS - 1) / COLS)), THREADS, x.device()).enable_pdl(true)(kernel<EPI, U>, p);
}
}
