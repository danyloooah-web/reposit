#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace sglang::bv_dd {
__global__ void __launch_bounds__(128) prefetch_kernel(const char* base, long long bytes, int piece) {
  const long long nthreads = static_cast<long long>(gridDim.x) * blockDim.x;
  for (long long off = (static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x) * piece; off < bytes; off += nthreads * piece) {
    const long long left = bytes - off;
    const uint32_t size = static_cast<uint32_t>(left < piece ? left : piece);
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(base + off), "r"(size) : "memory");
  }
}

void run(tvm::ffi::TensorView w, int64_t bytes, int64_t ctas, int64_t piece) {
  host::LaunchKernel(dim3(static_cast<unsigned>(ctas)), 128, w.device(), 0)(prefetch_kernel, reinterpret_cast<const char*>(w.data_ptr()), static_cast<long long>(bytes), static_cast<int>(piece));
}
}
