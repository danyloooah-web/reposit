#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cstdint>

namespace sglang::bv_rfx {

constexpr int kTopK = 8;
constexpr int kCols = 128;
constexpr int kMaxTokens = 512;
constexpr int kMaxIds = kMaxTokens * kTopK;
constexpr int kWords = kMaxTokens / 32;

struct Params {
  const float* partials;
  const float* bias;
  const float* global_scale;
  int32_t* ids;
  float* weights;
  int32_t* dst2src;
  int32_t* counts;
  int32_t* offsets;
  int32_t* sorted_ids;
  int32_t* expert_ids;
  int32_t* num_padded;
  uint32_t* ticket;
  int32_t* ids2;
  float route_scale;
  int m, n, block_n, groups, start, num_local, block_log2, max_blocks;
  int cut_rank, cut_lo, cut_hi, outside;
};

__device__ __forceinline__ float bits(uint32_t v) { return __uint_as_float(v); }
__device__ __forceinline__ float add_rn(float a, float b) {
  float r;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ float sub_rn(float a, float b) {
  float r;
  asm("sub.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ float mul_rn(float a, float b) {
  float r;
  asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ float div_rn(float a, float b) {
  float r;
  asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ float min_f(float a, float b) {
  float r;
  asm("min.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ float max_f(float a, float b) {
  float r;
  asm("max.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ float abs_f(float a) {
  float r;
  asm("abs.f32 %0, %1;" : "=f"(r) : "f"(a));
  return r;
}

__device__ __forceinline__ float neg_f(float a) {
  float r;
  asm("neg.f32 %0, %1;" : "=f"(r) : "f"(a));
  return r;
}

__device__ __forceinline__ float fma_rn_ftz(float a, float b, float c) {
  float r;
  asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
  return r;
}

__device__ __forceinline__ float fma_rm_ftz(float a, float b, float c) {
  float r;
  asm("fma.rm.ftz.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
  return r;
}

__device__ __forceinline__ float add_rz_ftz(float a, float b) {
  float r;
  asm("add.rz.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ float sat_ftz(float a) {
  float r;
  asm("cvt.ftz.sat.f32.f32 %0, %1;" : "=f"(r) : "f"(a));
  return r;
}

__device__ __forceinline__ float ex2_ftz(float a) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
  return r;
}

__device__ __forceinline__ float cvt_rn_s32(int32_t a) {
  float r;
  asm("cvt.rn.f32.s32 %0, %1;" : "=f"(r) : "r"(a));
  return r;
}

__device__ __forceinline__ uint32_t lt_f32(float a, float b) {
  uint32_t r;
  asm("{ .reg .pred p; setp.lt.f32 p, %1, %2; selp.u32 %0, 1, 0, p; }" : "=r"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ float exp_(float x) {
  const float t = sat_ftz(fma_rn_ftz(x, bits(0x3BBB989Du), bits(0x3F000000u)));
  const float j = fma_rm_ftz(t, bits(0x437C0000u), bits(0x4B400001u));
  float r = fma_rn_ftz(x, bits(0x3FB8AA3Bu), neg_f(add_rn(j, bits(0xCB40007Fu))));
  r = fma_rn_ftz(x, bits(0x32A57060u), r);
  return mul_rn(ex2_ftz(r), bits(__float_as_uint(j) << 23));
}

__device__ __forceinline__ float log1p_(float x) {
  const uint32_t xb = __float_as_uint(x);
  const uint32_t i = (__float_as_uint(add_rz_ftz(x, bits(0x3F800000u))) + 0xC0C00000u) & 0xFF800000u;
  const float f = add_rn(fma_rn_ftz(bits(0x3E800000u), bits(0x40800000u - i), bits(0xBF800000u)), bits(xb - i));
  const float k = mul_rn(cvt_rn_s32(static_cast<int32_t>(i)), bits(0x34000000u));
  float p = fma_rn_ftz(bits(0xBD39BF78u), f, bits(0x3DD80012u));
  p = fma_rn_ftz(p, f, bits(0xBE0778E0u));
  p = fma_rn_ftz(p, f, bits(0x3E146475u));
  p = fma_rn_ftz(p, f, bits(0xBE2A68DDu));
  p = fma_rn_ftz(p, f, bits(0x3E4CAF9Eu));
  p = fma_rn_ftz(p, f, bits(0xBE800042u));
  p = fma_rn_ftz(p, f, bits(0x3EAAAAE6u));
  p = fma_rn_ftz(p, f, bits(0xBF000000u));
  float res = fma_rn_ftz(k, bits(0x3F317218u), fma_rn_ftz(mul_rn(f, p), f, f));
  if (xb >= 0x7F800000u) {
    if (static_cast<int32_t>(xb) >= static_cast<int32_t>(0xBF800001u))
      res = fma_rn_ftz(x, bits(0x7F800000u), bits(0x7F800000u));
    if ((xb & 0x7FFFFFFFu) == 0u) res = bits(0x80000000u);
  }
  return res;
}

__device__ __forceinline__ float log_(float x) {
  const uint32_t small = lt_f32(x, bits(0x00800000u));
  const uint32_t b = small ? __float_as_uint(mul_rn(x, bits(0x4B000000u))) : __float_as_uint(x);
  const uint32_t i = (b + 0xC0D55555u) & 0xFF800000u;
  const float k = fma_rn_ftz(cvt_rn_s32(static_cast<int32_t>(i)), bits(0x34000000u), bits(small ? 0xC1B80000u : 0u));
  const float f = add_rn(bits(b - i), bits(0xBF800000u));
  float p = fma_rn_ftz(bits(0xBE055027u), f, bits(0x3E1039F6u));
  p = fma_rn_ftz(p, f, bits(0xBDF8CDCCu));
  p = fma_rn_ftz(p, f, bits(0x3E0F2955u));
  p = fma_rn_ftz(p, f, bits(0xBE2AD8B9u));
  p = fma_rn_ftz(p, f, bits(0x3E4CED0Bu));
  p = fma_rn_ftz(p, f, bits(0xBE7FFF22u));
  p = fma_rn_ftz(p, f, bits(0x3EAAAA78u));
  p = fma_rn_ftz(p, f, bits(0xBF000000u));
  float res = fma_rn_ftz(k, bits(0x3F317218u), fma_rn_ftz(mul_rn(f, p), f, f));
  if (b >= 0x7F800000u) res = fma_rn_ftz(bits(b), bits(0x7F800000u), bits(0x7F800000u));
  if ((b & 0x7FFFFFFFu) == 0u) res = bits(0xFF800000u);
  return res;
}

__device__ __forceinline__ float selection(float logit) {
  return div_rn(bits(0x3F800000u), add_rn(exp_(bits(__float_as_uint(logit) ^ 0x80000000u)), bits(0x3F800000u)));
}

__device__ __forceinline__ float log_prob(float logit) {
  return sub_rn(min_f(logit, bits(0u)), log1p_(exp_(neg_f(abs_f(logit)))));
}

constexpr int kMaxBlocks = kMaxIds / 8 + kCols;
constexpr int kFull = 6;

template <int kStop, int kThreads>
__global__ void __launch_bounds__(kThreads) route_fused_kernel(const Params p) {
  constexpr int kParts = kThreads / kCols;
  constexpr int kPer = kCols / kParts;
  constexpr int kRole = kThreads - kCols;
  __shared__ uint64_t s_key[kCols];
  __shared__ float s_lp[kCols];
  __shared__ uint8_t s_above[kParts * kCols];
  __shared__ int32_t s_top[kTopK];
  __shared__ uint32_t s_collect;
  __shared__ uint32_t s_mask[kWords * kCols];
  __shared__ uint32_t s_rows[kCols];
  __shared__ uint16_t s_pre[kWords * kCols];
  __shared__ uint8_t s_id[kMaxIds];
  __shared__ int32_t s_first_row[kCols];
  __shared__ int32_t s_first_block[kCols];
  __shared__ int32_t s_total;
  __shared__ int32_t s_cut;
  __shared__ uint16_t s_d2s[kMaxIds];
  __shared__ uint8_t s_bexp[kMaxBlocks];
#define RF_STOP(STAGE, VALUE)               \
  if (kStop == STAGE) {                     \
    if (tid == 0) *p.num_padded = (VALUE);  \
    return;                                 \
  }
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int ids = p.m * kTopK, words = (p.m + 31) >> 5, row = blockIdx.x;
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;");
  if (kStop == 0) return;
  if (tid < 2 * kCols) {
    const int col = tid & (kCols - 1);
    const float* base = p.partials + static_cast<size_t>(row) * p.n;
    const size_t stride = static_cast<size_t>(p.m) * p.n;
    const bool real = col < p.n;
    float logit = bits(0u);
    if (real) {
      logit = base[col];
      for (int g = 1; g < p.groups; ++g) logit = add_rn(logit, base[g * stride + col]);
    }
    if (tid < kCols) {
      float score = selection(logit);
      if (p.bias != nullptr) score = add_rn(score, real ? p.bias[col] : bits(0u));
      const uint32_t b = real ? __float_as_uint(score) : 0xFF800000u;
      const uint32_t ordered = b ^ (static_cast<int32_t>(b) > -1 ? 0x80000000u : 0xFFFFFFFFu);
      s_key[col] =
          col < p.block_n ? (static_cast<uint64_t>(ordered) << 16) | static_cast<uint32_t>(p.block_n - col) : 0ull;
    } else {
      s_lp[col] = log_prob(logit);
    }
  } else {
    for (int i = tid - 2 * kCols; i < kCols * words; i += kThreads - 2 * kCols) s_mask[i] = 0u;
    for (int i = tid - 2 * kCols; i < kCols; i += kThreads - 2 * kCols) s_rows[i] = 0u;
  }
  __syncthreads();
  {
    const int col = tid & (kCols - 1), part = tid / kCols;
    const uint64_t mine = s_key[col];
    int above = 0;
#pragma unroll
    for (int j = 0; j < kPer; ++j) above += s_key[part * kPer + j] > mine ? 1 : 0;
    s_above[part * kCols + col] = static_cast<uint8_t>(above);
  }
  __syncthreads();
  if (tid < kCols) {
    int place = 0;
#pragma unroll
    for (int c = 0; c < kParts; ++c) place += s_above[c * kCols + tid];
    if (place < kTopK) s_top[place] = tid;
  }
  __syncthreads();
  RF_STOP(1, s_top[p.m & 7] + static_cast<int>(__float_as_uint(s_lp[p.n & 127])))
  if (warp == 0) {
    if (lane < kTopK) p.ids[row * kTopK + lane] = s_top[lane];
    __threadfence();
    __syncwarp();
    if (lane == 0) s_collect = atomicAdd(p.ticket, 1u) == gridDim.x - 1;
  } else if (warp == 1) {
    const float global = *p.global_scale;
    const int id = lane < kTopK ? s_top[lane] : 0;
    const float lp = s_lp[id];
    float top = lp;
#pragma unroll
    for (int s = 4; s > 0; s >>= 1) top = max_f(top, __shfl_xor_sync(0xFFFFFFFFu, top, s));
    const float shifted = exp_(sub_rn(lp, top));
    float total = add_rn(shifted, __shfl_xor_sync(0xFFFFFFFFu, shifted, 2));
    total = add_rn(total, __shfl_xor_sync(0xFFFFFFFFu, total, 1));
    total = add_rn(total, __shfl_xor_sync(0xFFFFFFFFu, total, 4));
    float weight = exp_(sub_rn(lp, add_rn(top, log_(total))));
    weight = mul_rn(weight, p.route_scale);
    weight = mul_rn(weight, global);
    if (lane < kTopK) p.weights[row * kTopK + lane] = weight;
  }
  __syncthreads();
  if (kStop == 2 || !s_collect) return;
  if (tid == 0) *p.ticket = 0u;
  const volatile int32_t* written = p.ids;
  for (int i = tid; i < ids; i += kThreads) {
    const int e = written[i] & (kCols - 1), t = i >> 3;  // r4w4h: ids are 0..127; bound the shared index
    s_id[i] = static_cast<uint8_t>(e);
    atomicOr(&s_mask[(t >> 5) * kCols + e], 1u << (t & 31));
    atomicAdd(&s_rows[e], 1u);
  }
  __syncthreads();
  RF_STOP(3, static_cast<int>(s_mask[p.m & 63] + s_rows[p.n & 127] + s_id[p.m & 255]))
  const int log2 = p.block_log2, block = 1 << log2, e = tid - kRole;
  int first_block = 0, blocks = 0;
  if (tid == 0) s_cut = p.cut_lo;
  if (e >= 0) {
    const int rows = static_cast<int>(s_rows[e]);
    for (int w = 0, before = 0; w < words; ++w) {
      s_pre[w * kCols + e] = static_cast<uint16_t>(before);
      before += __popc(s_mask[w * kCols + e]);
    }
    blocks = (rows + block - 1) >> log2;
    int scan_rows = rows, scan_blocks = blocks, prior_rows = 0, prior_blocks = 0;
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
      const int below_rows = __shfl_up_sync(0xFFFFFFFFu, scan_rows, s);
      const int below_blocks = __shfl_up_sync(0xFFFFFFFFu, scan_blocks, s);
      if (lane >= s) {
        scan_rows += below_rows;
        scan_blocks += below_blocks;
      }
    }
    for (int other = lane; other < (e & ~31); other += 32) {
      const int theirs = static_cast<int>(s_rows[other]);
      prior_rows += theirs;
      prior_blocks += (theirs + block - 1) >> log2;
    }
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
      prior_rows += __shfl_xor_sync(0xFFFFFFFFu, prior_rows, s);
      prior_blocks += __shfl_xor_sync(0xFFFFFFFFu, prior_blocks, s);
    }
    first_block = prior_blocks + scan_blocks - blocks;
    s_first_row[e] = prior_rows + scan_rows - rows;
    s_first_block[e] = first_block;
    if (e == kCols - 1) s_total = first_block + blocks;
  }
  __syncthreads();
  if (e >= p.cut_lo && e < p.cut_hi && 2 * first_block + blocks <= s_total) atomicAdd(&s_cut, 1);
  __syncthreads();
  const int cut = s_cut, cut_block = s_first_block[cut];
  const int base = p.cut_rank ? cut_block : 0;
  const int total = p.cut_rank ? s_total - cut_block : cut_block;
  if (e >= 0) {
    if (p.cut_rank ? e < cut : e >= cut) blocks = 0;
    first_block -= base;
  }
  __syncthreads();
  for (int i = tid; i < ids; i += kThreads) {
    const int x = s_id[i], t = i >> 3, w = t >> 5;
    const int rank = s_pre[w * kCols + x] + __popc(s_mask[w * kCols + x] & ((1u << (t & 31)) - 1u));
    s_d2s[s_first_row[x] + rank] = static_cast<uint16_t>(i);
  }
  for (int b = first_block; b < first_block + blocks; ++b) s_bexp[b] = static_cast<uint8_t>(e);
  __syncthreads();
  RF_STOP(5, s_d2s[p.m & 255] + s_bexp[p.m & 63])
  for (int d = tid; d < ids; d += kThreads) {
    const int x = s_id[d];
    p.dst2src[d] = s_d2s[d];
    p.ids2[d] = (p.cut_rank ? x >= cut : x < cut) ? x : p.outside;
  }
  for (int j = tid; j < (p.max_blocks << log2); j += kThreads) {
    const int b = j >> log2;
    int source = ids;
    if (b < total) {
      const int x = s_bexp[b], within = ((b + base - s_first_block[x]) << log2) + (j & (block - 1));
      if (within < static_cast<int>(s_rows[x])) source = s_d2s[s_first_row[x] + within];
    }
    p.sorted_ids[j] = source;
  }
  for (int b = tid; b < p.max_blocks; b += kThreads)
    p.expert_ids[b] = b < total ? static_cast<int>(s_bexp[b]) - p.start : -1;
  if (tid <= p.num_local) {
    const int x = p.start + tid;
    p.offsets[tid] = x < kCols ? s_first_row[x] : ids;
    if (tid < p.num_local) p.counts[tid] = (p.cut_rank ? x >= cut : x < cut) ? static_cast<int>(s_rows[x]) : 0;
  }
  if (tid == 0) *p.num_padded = total << log2;
#undef RF_STOP
}

#ifdef RF_TEST

__global__ void unary_kernel(float* y, uint32_t first, uint32_t count, int op) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float x = bits(first + i);
  y[i] = op == 0 ? exp_(x) : op == 1 ? log1p_(x) : op == 2 ? log_(x) : op == 3 ? selection(x) : log_prob(x);
}
#endif

template <int THREADS>
void run(
    tvm::ffi::TensorView partials,
    tvm::ffi::TensorView bias,
    tvm::ffi::TensorView global_scale,
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView weights,
    tvm::ffi::TensorView dst2src,
    tvm::ffi::TensorView counts,
    tvm::ffi::TensorView offsets,
    tvm::ffi::TensorView sorted_ids,
    tvm::ffi::TensorView expert_ids,
    tvm::ffi::TensorView num_padded,
    tvm::ffi::TensorView ticket,
    tvm::ffi::TensorView ids2,
    double route_scale,
    int64_t bias_on,
    int64_t start,
    int64_t block_size,
    int64_t cut_rank,
    int64_t cut_lo,
    int64_t cut_hi,
    int64_t outside,
    int64_t pdl) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  auto G = SymbolicSize{"groups"};
  auto M = SymbolicSize{"tokens"};
  auto E = SymbolicSize{"experts"};
  TensorMatcher({G, M, E}).with_dtype<float>().with_device(device).verify(partials);
  const int64_t m = M.unwrap(), n = E.unwrap(), rows = m * kTopK, num_local = counts.size(0);
  RuntimeCheck(m >= 1 && m <= kMaxTokens && n >= kTopK && n <= kCols, "unsupported tokens / experts");
  if (bias_on) TensorMatcher({n}).with_dtype<float>().with_device(device).verify(bias);
  TensorMatcher({1}).with_dtype<float>().with_device(device).verify(global_scale);
  TensorMatcher({m, kTopK}).with_dtype<int32_t>().with_device(device).verify(ids);
  TensorMatcher({m, kTopK}).with_dtype<float>().with_device(device).verify(weights);
  TensorMatcher({rows}).with_dtype<int32_t>().with_device(device).verify(dst2src);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(counts);
  TensorMatcher({num_local + 1}).with_dtype<int32_t>().with_device(device).verify(offsets);
  RuntimeCheck(block_size == 8 || block_size == 16 || block_size == 32 || block_size == 64, "unsupported block size");
  RuntimeCheck(num_local >= 1 && num_local <= kCols && start >= 0 && start + num_local <= n, "local experts outside the router");
  const int64_t max_blocks = (rows + block_size - 1) / block_size + num_local;
  TensorMatcher({max_blocks * block_size}).with_dtype<int32_t>().with_device(device).verify(sorted_ids);
  TensorMatcher({max_blocks}).with_dtype<int32_t>().with_device(device).verify(expert_ids);
  TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(num_padded);
  TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(ticket);
  TensorMatcher({m, kTopK}).with_dtype<int32_t>().with_device(device).verify(ids2);
  RuntimeCheck((cut_rank == 0 || cut_rank == 1) && cut_lo >= 1 && cut_lo < cut_hi && cut_hi < kCols && cut_hi < n, "unsupported boundary");
  RuntimeCheck(cut_rank == 0 ? start == 0 && cut_hi <= start + num_local && outside >= start + num_local && outside < n : start <= cut_lo && start + num_local == n && outside >= 0 && outside < start, "the boundary is not inside this rank's experts");
  Params p;
  p.partials = reinterpret_cast<const float*>(partials.data_ptr());
  p.bias = bias_on ? reinterpret_cast<const float*>(bias.data_ptr()) : nullptr;
  p.global_scale = reinterpret_cast<const float*>(global_scale.data_ptr());
  p.ids = reinterpret_cast<int32_t*>(ids.data_ptr());
  p.weights = reinterpret_cast<float*>(weights.data_ptr());
  p.dst2src = reinterpret_cast<int32_t*>(dst2src.data_ptr());
  p.counts = reinterpret_cast<int32_t*>(counts.data_ptr());
  p.offsets = reinterpret_cast<int32_t*>(offsets.data_ptr());
  p.sorted_ids = reinterpret_cast<int32_t*>(sorted_ids.data_ptr());
  p.expert_ids = reinterpret_cast<int32_t*>(expert_ids.data_ptr());
  p.num_padded = reinterpret_cast<int32_t*>(num_padded.data_ptr());
  p.ticket = reinterpret_cast<uint32_t*>(ticket.data_ptr());
  p.ids2 = reinterpret_cast<int32_t*>(ids2.data_ptr());
  p.cut_rank = static_cast<int>(cut_rank);
  p.cut_lo = static_cast<int>(cut_lo);
  p.cut_hi = static_cast<int>(cut_hi);
  p.outside = static_cast<int>(outside);
  p.route_scale = static_cast<float>(route_scale);
  p.m = static_cast<int>(m);
  p.n = static_cast<int>(n);
  p.block_n = 8;
  while (p.block_n < n) p.block_n *= 2;
  p.groups = static_cast<int>(G.unwrap());
  p.start = static_cast<int>(start);
  p.num_local = static_cast<int>(num_local);
  p.block_log2 = block_size == 8 ? 3 : block_size == 16 ? 4 : block_size == 32 ? 5 : 6;
  p.max_blocks = static_cast<int>(max_blocks);
  constexpr auto kernel = route_fused_kernel<kFull, THREADS>;
  if (pdl)
    host::LaunchKernel(dim3(static_cast<unsigned>(m)), dim3(THREADS), partials.device(), 0).config({.use_pdl = true})(kernel, p);
  else
    host::LaunchKernel(dim3(static_cast<unsigned>(m)), dim3(THREADS), partials.device(), 0)(kernel, p);
}
}
