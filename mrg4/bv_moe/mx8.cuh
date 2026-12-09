#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace sglang::bv_mx8 {
struct Params {
  const uint32_t* x;
  const uint4* weight;
  const uint4* scales;
  uint16_t* out;
  const int32_t* sorted_ids;
  const int32_t* expert_ids;
  const int32_t* num_padded;
  float4* ws;
  int* counters;
  int rows, top_shift, stripes, pdl;
};

#define DEV __device__ __forceinline__

DEV void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

DEV uint32_t mul_h0(uint32_t a, uint32_t s) {
  uint32_t r;
  asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {l, l}; mul.rn.bf16x2 %0, %1, t; }" : "=r"(r) : "r"(a), "r"(s));
  return r;
}

DEV uint32_t mul_h1(uint32_t a, uint32_t s) {
  uint32_t r;
  asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {h, h}; mul.rn.bf16x2 %0, %1, t; }" : "=r"(r) : "r"(a), "r"(s));
  return r;
}

DEV uint32_t round2(float lo, float hi) {
  uint32_t r;
  asm("{ .reg .b16 l, h; cvt.rn.bf16.f32 l, %1; cvt.rn.bf16.f32 h, %2; mov.b32 %0, {l, h}; }" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}

DEV float fadd(float a, float b) { float r; asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
DEV float4 fadd4(float4 a, float4 b) { return make_float4(fadd(a.x, b.x), fadd(a.y, b.y), fadd(a.z, b.z), fadd(a.w, b.w)); }
DEV uint32_t fp8x2(uint32_t x) { return (x & 0x80008000u) | ((x & 0x7F007F00u) >> 4); }
template <int OFF>
DEV void ldg(uint4& v, const uint4* at, bool ok) {
  asm("{ .reg .pred p; setp.ne.b32 p, %5, 0; @p ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4+%6]; }" : "+r"(v.x), "+r"(v.y), "+r"(v.z), "+r"(v.w) : "l"(at), "r"(static_cast<int>(ok)), "n"(OFF));
}

DEV void cp16(uint32_t to, const uint32_t* from, bool ok) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, %2, 0; @p cp.async.ca.shared.global [%0], [%1], 16; }" : : "r"(to), "l"(from), "r"(static_cast<int>(ok)) : "memory");
}

DEV void cp_commit() { asm volatile("cp.async.commit_group;" : : : "memory"); }
DEV void cp_wait() { asm volatile("cp.async.wait_group 0;" : : : "memory"); }
DEV void ldsm2(uint32_t* d, uint32_t at) { asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(d[0]), "=r"(d[1]) : "r"(at)); }
DEV void ldsm4(uint32_t* d, uint32_t at) { asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(at)); }
DEV void barrier(int id, int threads) { asm volatile("bar.sync %0, %1;" : : "r"(id), "r"(threads) : "memory"); }
template <int N, int K, int U, int ROWS, int GRPS>
__global__ void __launch_bounds__(128 * GRPS, 1) gemm(const Params p) {
  if (!p.pdl) asm volatile("griddepcontrol.launch_dependents;");
  auto pdl_wait = [&]() {
    if (p.pdl) {
      asm volatile("griddepcontrol.wait;" ::: "memory");
      asm volatile("griddepcontrol.launch_dependents;");
    }
  };
  constexpr int F = ROWS / 8, A = 16 * F;
  constexpr int kTile = ROWS * 128, kHalf = U * kTile, kAct = GRPS * 2 * kHalf;
  constexpr int kKt = K / 64, kNt = N / 128, kKb = K / 16, kRing = 2 * U, TS = 16 / ROWS;
  static_assert((ROWS == 8 || ROWS == 16) && N % 128 == 0 && K % 64 == 0 && U >= 2 && U % 2 == 0);
  extern __shared__ __align__(128) uint8_t smem[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, grp = warp >> 2, h = warp & 1, r = (warp >> 1) & 1, g = lane >> 2, t = lane & 3;
  const uint32_t act = static_cast<uint32_t>(__cvta_generic_to_shared(smem)) + grp * 2 * kHalf;
  float4* const red = reinterpret_cast<float4*>(smem + kAct) + (grp * 2 + h) * 256 * F;
  const int par = p.num_padded[0] / ROWS, total = kKt * kNt * par, iters = (total + p.stripes - 1) / p.stripes, j = blockIdx.x * GRPS + grp, L0 = j * iters;
  if (par <= 0 || L0 >= total) {
    pdl_wait();
    return;
  }
  const int L1 = L0 + iters < total ? L0 + iters : total, C0 = L0 / kKt, C1 = (L1 - 1) / kKt, nseg = C1 - C0 + 1, pA = C0 / kNt, pB = C1 / kNt;
  const int tid = (warp & 3) * 32 + lane, ckt = tid / (ROWS * 8), crow = (tid % (ROWS * 8)) >> 3, cch = tid & 7;
  const uint32_t cp_base = act + ckt * kTile + crow * 128 + ((cch ^ (crow & 7)) << 4);
  const int cidA = p.sorted_ids[pA * ROWS + crow], cidB = p.sorted_ids[pB * ROWS + crow];
  const bool cokA = static_cast<unsigned>(cidA) < static_cast<unsigned>(p.rows), cokB = static_cast<unsigned>(cidB) < static_cast<unsigned>(p.rows);
  const uint32_t* const xcA = p.x + static_cast<int64_t>(cokA ? cidA >> p.top_shift : 0) * (K / 2) + cch * 4 + ckt * 32;
  const uint32_t* const xcB = p.x + static_cast<int64_t>(cokB ? cidB >> p.top_shift : 0) * (K / 2) + cch * 4 + ckt * 32;
  const int idA = p.sorted_ids[pA * ROWS + (lane & (ROWS - 1))], idB = p.sorted_ids[pB * ROWS + (lane & (ROWS - 1))], eA = p.expert_ids[pA], eB = p.expert_ids[pB];
  uint32_t rd_base[2];
#pragma unroll
  for (int s = 0; s < 2; ++s) rd_base[s] = act + (8 * (F == 2 ? lane >> 4 : 0) + (lane & 7)) * 128 + (((2 * (2 * s + r) + ((lane >> 3) & 1)) ^ (lane & 7)) << 4);
  uint4 qa[kRing], qb[kRing], sc[kRing];
#pragma unroll
  for (int u = 0; u < kRing; ++u) qa[u] = qb[u] = sc[u] = make_uint4(0, 0, 0, 0);
  const bool rot = nseg >= 2 && L1 - C1 * kKt < kKt;
  auto segof = [&](int i) { return rot ? (i == 0 ? nseg - 1 : i - 1) : i; };
  int ls = 0, lgroups = 0, lreal = 0;
  bool lrow = false;
  const uint4 *wp = p.weight, *sp = p.scales;
  const uint32_t* xc = p.x;
  auto lseg = [&](int s) {
    const int C = C0 + s, lo = L0 - C * kKt > 0 ? L0 - C * kKt : 0, hi = L1 - C * kKt < kKt ? L1 - C * kKt : kKt, pb = C / kNt, c = C - pb * kNt;
    const bool a = pb == pA;
    const int64_t e = a ? eA : eB;
    lgroups = (hi - lo + U - 1) / U;
    lreal = 2 * (hi - lo);
    lrow = a ? cokA : cokB;
    wp = p.weight + (e * kKb + 4 * lo + r) * N + (2 * c + h) * 64 + 2 * (lane & 15) + (lane >> 4);
    sp = p.scales + (e * (K / 32) + 2 * lo) * (N / 8) + (2 * c + h) * 8 + g;
    xc = (a ? xcA : xcB) + lo * 32;
  };
  auto lcount = [&]() { return ls < nseg ? (lreal < kRing ? lreal : kRing) : 0; };
  auto ladvance = [&]() {
    if (ls < nseg) {
      lreal -= kRing;
      wp += kRing * 2 * N;
      sp += kRing * (N / 8);
      xc += U * 32;
      if (--lgroups == 0 && ++ls < nseg) lseg(segof(ls));
    }
  };
  float acc[A];
  uint32_t hb = 0;
  auto compute = [&](auto u, uint32_t rd0, uint32_t rd1) {
    constexpr int kU = decltype(u)::value;
    uint32_t b[4];
    if constexpr (F == 1) ldsm2(b, ((kU & 1) ? rd1 : rd0) + (kU >> 1) * kTile);
    else ldsm4(b, ((kU & 1) ? rd1 : rd0) + (kU >> 1) * kTile);
    const bool lo16 = lane < 16;
    const uint4 give = lo16 ? qb[kU] : qa[kU];
    uint4 got;
    got.x = __shfl_xor_sync(0xFFFFFFFFu, give.x, 16);
    got.y = __shfl_xor_sync(0xFFFFFFFFu, give.y, 16);
    got.z = __shfl_xor_sync(0xFFFFFFFFu, give.z, 16);
    got.w = __shfl_xor_sync(0xFFFFFFFFu, give.w, 16);
    const uint4 wa = lo16 ? qa[kU] : got, wb = lo16 ? got : qb[kU];
    const uint32_t qw[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w}, sw[4] = {sc[kU].x, sc[kU].y, sc[kU].z, sc[kU].w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const uint32_t q0 = qw[2 * w], q1 = qw[2 * w + 1];
      const uint32_t b00 = mul_h0(fp8x2(q0 << 8), sw[w]), b01 = mul_h0(fp8x2(q0), sw[w]), b10 = mul_h1(fp8x2(q1 << 8), sw[w]), b11 = mul_h1(fp8x2(q1), sw[w]);
      mma(&acc[4 * w], b00, b10, b01, b11, b[0], b[1]);
      if constexpr (F == 2) mma(&acc[16 + 4 * w], b00, b10, b01, b11, b[2], b[3]);
    }
  };
  auto load = [&](auto u, int count) {
    constexpr int kU = decltype(u)::value;
    const bool ok = kU < count;
    ldg<kU * 2 * N * 16>(qa[kU], wp, ok);
    ldg<kU * 2 * N * 16 + 512>(qb[kU], wp, ok);
    ldg<kU * (N / 8) * 16>(sc[kU], sp, ok);
  };
  auto copy = [&](int count, uint32_t to) {
#pragma unroll
    for (int i = 0; i < U / TS; ++i) cp16(to + TS * i * kTile, xc + TS * i * 32, 2 * (TS * i + ckt) < count && lrow);
    cp_commit();
  };
  auto group = [&](auto full, int n) {
    cp_wait();
    barrier(1 + grp, 128);
    const int count = lcount();
    const uint32_t rd0 = rd_base[0] + hb, rd1 = rd_base[1] + hb;
    copy(count, cp_base + (hb ^ kHalf));
    [&]<int... kU>(std::integer_sequence<int, kU...>) {
      (([&] {
         if (decltype(full)::value || kU < n) compute(std::integral_constant<int, kU>{}, rd0, rd1);
         load(std::integral_constant<int, kU>{}, count);
       }()),
       ...);
    }(std::make_integer_sequence<int, kRing>{});
    ladvance();
    hb ^= kHalf;
  };
  auto write = [&](const float* v, bool a, int c) {
    const int ids = a ? idA : idB;
    uint16_t* const out = p.out + 128 * c + 64 * h;
#pragma unroll
    for (int f = 0; f < F; ++f) {
      const int row0 = __shfl_sync(0xFFFFFFFFu, ids, 8 * f + 2 * t), row1 = __shfl_sync(0xFFFFFFFFu, ids, 8 * f + 2 * t + 1);
      const bool ok0 = static_cast<unsigned>(row0) < static_cast<unsigned>(p.rows), ok1 = static_cast<unsigned>(row1) < static_cast<unsigned>(p.rows);
      uint16_t* const out0 = out + static_cast<int64_t>(ok0 ? row0 : 0) * N;
      uint16_t* const out1 = out + static_cast<int64_t>(ok1 ? row1 : 0) * N;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const float* e = &v[16 * f + 4 * w];
        const uint32_t lo = round2(e[0], e[1]), hi = round2(e[2], e[3]);
        if (ok0) {
          out0[16 * w + g] = static_cast<uint16_t>(lo);
          out0[16 * w + g + 8] = static_cast<uint16_t>(hi);
        }
        if (ok1) {
          out1[16 * w + g] = static_cast<uint16_t>(lo >> 16);
          out1[16 * w + g + 8] = static_cast<uint16_t>(hi >> 16);
        }
      }
    }
  };
  lseg(segof(0));
  {
    const int count = lcount();
    [&]<int... kU>(std::integer_sequence<int, kU...>) { (load(std::integral_constant<int, kU>{}, count), ...); }(std::make_integer_sequence<int, kRing>{});
    pdl_wait();
    copy(count, cp_base);
    ladvance();
  }
  auto column = [&](int s, int& c, bool& a, int& j0, int& j1) {
    const int C = C0 + s, pb = C / kNt;
    c = C - pb * kNt;
    a = pb == pA;
    j0 = C * kKt / iters;
    j1 = ((C + 1) * kKt - 1) / iters;
  };
  auto gather = [&](int s, int j0, int j1, float* v) {
    const int C = C0 + s;
#pragma unroll
    for (int i = 0; i < 4 * F; ++i) {
      float4 f = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int jj = j1; jj >= j0; --jj) {
        const int end = jj * iters / kKt == C ? 0 : 1;
        const float4 x = __ldcg(p.ws + ((static_cast<int64_t>(jj) * 2 + end) * 2 + h) * 128 * F + i * 32 + lane);
        f = jj == j1 ? x : fadd4(x, f);
      }
      v[4 * i] = f.x;
      v[4 * i + 1] = f.y;
      v[4 * i + 2] = f.z;
      v[4 * i + 3] = f.w;
    }
  };
  int s0 = -1, s1 = -1;
  for (int it = 0; it < nseg; ++it) {
    const int s = segof(it), C = C0 + s, lo = L0 - C * kKt > 0 ? L0 - C * kKt : 0, hi = L1 - C * kKt < kKt ? L1 - C * kKt : kKt, pb = C / kNt, c = C - pb * kNt;
    const bool a = pb == pA;
#pragma unroll
    for (int i = 0; i < A; ++i) acc[i] = 0.0f;
    int left = 2 * (hi - lo);
    for (; left >= kRing; left -= kRing) group(std::true_type{}, kRing);
    if (left > 0) group(std::false_type{}, left);
    float4* const slot = red + (it & 1) * 128 * F;
    const int writer = it & 1;
    if (r != writer) {
#pragma unroll
      for (int i = 0; i < 4 * F; ++i) slot[i * 32 + lane] = make_float4(acc[4 * i], acc[4 * i + 1], acc[4 * i + 2], acc[4 * i + 3]);
    }
    barrier(1 + GRPS + grp * 2 + h, 64);
    if (r != writer) continue;
#pragma unroll
    for (int i = 0; i < 4 * F; ++i) {
      const float4 o = slot[i * 32 + lane];
      acc[4 * i] = fadd(acc[4 * i], o.x);
      acc[4 * i + 1] = fadd(acc[4 * i + 1], o.y);
      acc[4 * i + 2] = fadd(acc[4 * i + 2], o.z);
      acc[4 * i + 3] = fadd(acc[4 * i + 3], o.w);
    }
    if (lo == 0 && hi == kKt) {
      write(acc, a, c);
      continue;
    }
    float4* const mine = p.ws + ((static_cast<int64_t>(j) * 2 + (s == 0 ? 0 : 1)) * 2 + h) * 128 * F + lane;
#pragma unroll
    for (int i = 0; i < 4 * F; ++i) mine[i * 32] = make_float4(acc[4 * i], acc[4 * i + 1], acc[4 * i + 2], acc[4 * i + 3]);
    if (s0 < 0) s0 = s;
    else s1 = s;
  }
  cp_wait();
  if (s0 < 0) return;
  int c0, c1 = 0, j00, j10, j01 = 0, j11 = 0;
  bool a0, a1 = false;
  column(s0, c0, a0, j00, j10);
  if (s1 >= 0) column(s1, c1, a1, j01, j11);
  int* const counter0 = p.counters + j10 * 2 + h;
  int* const counter1 = p.counters + j11 * 2 + h;
  __threadfence();
  __syncwarp();
  int r0 = 0, r1 = 0;
  if (lane == 0) {
    r0 = atomicAdd(counter0, 1);
    if (s1 >= 0) r1 = atomicAdd(counter1, 1);
  }
  r0 = __shfl_sync(0xFFFFFFFFu, r0, 0);
  r1 = __shfl_sync(0xFFFFFFFFu, r1, 0);
  const bool last0 = r0 == j10 - j00, last1 = s1 >= 0 && r1 == j11 - j01;
  if (!last0 && !last1) return;
  __threadfence();
  float v1[A];
  if (last0) gather(s0, j00, j10, acc);
  if (last1) gather(s1, j01, j11, v1);
  if (lane == 0) {
    if (last0) *counter0 = 0;
    if (last1) *counter1 = 0;
  }
  if (last0) write(acc, a0, c0);
  if (last1) write(v1, a1, c1);
}

#undef DEV

template <int U, int ROWS, int GRPS>
constexpr int smem_bytes() { return GRPS * 2 * U * ROWS * 128 + GRPS * 2 * 2 * 32 * 64 * (ROWS / 8); }

template <int N, int K, int U, int ROWS, int GRPS>
int64_t prepare() {
  constexpr auto k = gemm<N, K, U, ROWS, GRPS>;
  int dev = 0, sms = 0, fit = 0;
  if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes<U, ROWS, GRPS>()) != cudaSuccess) return 0;
  if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&fit, k, 128 * GRPS, smem_bytes<U, ROWS, GRPS>()) != cudaSuccess || fit < 1) return 0;
  return static_cast<int64_t>(sms) * GRPS;
}

template <int N, int K, int U, int ROWS, int GRPS>
void run(tvm::ffi::TensorView x, tvm::ffi::TensorView weight, tvm::ffi::TensorView scales, tvm::ffi::TensorView y, tvm::ffi::TensorView sorted_ids, tvm::ffi::TensorView expert_ids, tvm::ffi::TensorView num_padded, int64_t top_k, int64_t ws, int64_t counters, int64_t stripes, int64_t pdl) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  auto M = SymbolicSize{"tokens"};
  auto R = SymbolicSize{"routed_rows"};
  TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device).verify(x);
  TensorMatcher({R, N}).with_dtype<bf16_t>().with_device(device).verify(y);
  TensorMatcher({-1, K / 16, 4 * N}).with_dtype<int32_t>().with_device(device).verify(weight);
  TensorMatcher({-1, K / 32, N}).with_dtype<bf16_t>().with_device(device).verify(scales);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(sorted_ids);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(expert_ids);
  TensorMatcher({-1}).with_dtype<int32_t>().with_device(device).verify(num_padded);
  RuntimeCheck(top_k >= 1 && (top_k & (top_k - 1)) == 0 && R.unwrap() == M.unwrap() * top_k, "y must have tokens * top_k rows, top_k a power of two");
  RuntimeCheck(scales.size(0) == weight.size(0) && sorted_ids.size(0) >= expert_ids.size(0) * ROWS && num_padded.size(0) >= 1, "scales / routing");
  RuntimeCheck(expert_ids.size(0) <= stripes && ws != 0 && ws % 16 == 0 && counters != 0, "more routed blocks than stripes (a stripe would span three), or no workspace");
  for (const void* q : {x.data_ptr(), weight.data_ptr(), scales.data_ptr(), y.data_ptr()}) RuntimeCheck(reinterpret_cast<std::uintptr_t>(q) % 16 == 0, "operands must be 16-byte aligned");
  if (M.unwrap() == 0) return;
  Params p;
  p.x = reinterpret_cast<const uint32_t*>(x.data_ptr());
  p.weight = reinterpret_cast<const uint4*>(weight.data_ptr());
  p.scales = reinterpret_cast<const uint4*>(scales.data_ptr());
  p.out = reinterpret_cast<uint16_t*>(y.data_ptr());
  p.sorted_ids = reinterpret_cast<const int32_t*>(sorted_ids.data_ptr());
  p.expert_ids = reinterpret_cast<const int32_t*>(expert_ids.data_ptr());
  p.num_padded = reinterpret_cast<const int32_t*>(num_padded.data_ptr());
  p.ws = reinterpret_cast<float4*>(ws);
  p.counters = reinterpret_cast<int*>(counters);
  p.rows = static_cast<int>(R.unwrap());
  p.top_shift = 0;
  while ((int64_t{1} << p.top_shift) < top_k) ++p.top_shift;
  p.stripes = static_cast<int>(stripes);
  p.pdl = pdl != 0;
  LaunchKernel(dim3(static_cast<unsigned>(stripes / GRPS)), dim3(128 * GRPS), x.device(), smem_bytes<U, ROWS, GRPS>()).enable_pdl(pdl != 0)(gemm<N, K, U, ROWS, GRPS>, p);
}
}
