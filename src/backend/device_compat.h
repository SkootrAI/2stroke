// Portable device-code layer. Kernel sources (src/kernels/*.hip) include only this header, never
// hip_runtime.h or cuda_runtime.h directly, so the same kernel source can later be compiled by
// nvcc for a CUDA backend.
//
// Rules for kernel code:
//  - No device printf / assert / malloc. They use "hostcall", which needs PCIe atomics; the R9700
//    on USB4 has none, and a kernel that uses hostcall fails to launch there. For the same reason
//    device code is never built at -O0 (unoptimized code keeps the hostcall argument).
//  - Assume wave32 (TS_WARP_SIZE == 32) on our AMD targets and on NVIDIA.
//  - Launch kernels only with TS_LAUNCH from a host launcher that takes a ts::backend::Stream&.
#pragma once

#if defined(__HIP__) || defined(__HIPCC__)
#define TS_DEVICE_HIP 1
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#elif defined(__CUDACC__)
#define TS_DEVICE_CUDA 1
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#else
#error "device_compat.h is for device code: compile this file as HIP (or CUDA)"
#endif

#include <cstdint>

#include "backend/backend.h"
#include "core/status.h"

// ---- qualifiers ---------------------------------------------------------------------------------
#define TS_GLOBAL __global__
#define TS_DEVICE __device__ __forceinline__
#define TS_HOST_DEVICE __host__ __device__ __forceinline__
#define TS_SHARED __shared__
#define TS_RESTRICT __restrict__
// Kernel attribute: the kernel is never launched with more than N threads per block.
#define TS_LAUNCH_BOUNDS(n) __launch_bounds__(n)

// ---- warp size ----------------------------------------------------------------------------------
// HIP's warpSize is not a compile-time constant; our targets (gfx11/gfx12, NVIDIA) are all 32.
#define TS_WARP_SIZE 32

// ---- thread indexing ----------------------------------------------------------------------------
TS_DEVICE uint32_t ts_thread_x() { return threadIdx.x; }
TS_DEVICE uint32_t ts_thread_y() { return threadIdx.y; }
TS_DEVICE uint32_t ts_thread_z() { return threadIdx.z; }
TS_DEVICE uint32_t ts_block_x() { return blockIdx.x; }
TS_DEVICE uint32_t ts_block_y() { return blockIdx.y; }
TS_DEVICE uint32_t ts_block_z() { return blockIdx.z; }
TS_DEVICE uint32_t ts_block_dim_x() { return blockDim.x; }
TS_DEVICE uint32_t ts_block_dim_y() { return blockDim.y; }
TS_DEVICE uint32_t ts_grid_dim_x() { return gridDim.x; }
TS_DEVICE uint32_t ts_grid_dim_y() { return gridDim.y; }
// Flat global thread index along x, and the grid-stride step for grid-stride loops.
TS_DEVICE uint64_t ts_global_x() { return static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; }
TS_DEVICE uint64_t ts_grid_stride_x() { return static_cast<uint64_t>(gridDim.x) * blockDim.x; }
TS_DEVICE uint32_t ts_lane() { return threadIdx.x % TS_WARP_SIZE; }
TS_DEVICE uint32_t ts_warp() { return threadIdx.x / TS_WARP_SIZE; }

// ---- barriers and fences ------------------------------------------------------------------------
TS_DEVICE void ts_barrier() { __syncthreads(); }
TS_DEVICE void ts_fence_block() { __threadfence_block(); }
TS_DEVICE void ts_fence_device() { __threadfence(); }

// ---- warp shuffles (full 32-lane warp) ----------------------------------------------------------
#if defined(TS_DEVICE_HIP)
template <typename T>
TS_DEVICE T ts_shfl(T v, int src_lane) { return __shfl(v, src_lane, TS_WARP_SIZE); }
template <typename T>
TS_DEVICE T ts_shfl_xor(T v, int lane_mask) { return __shfl_xor(v, lane_mask, TS_WARP_SIZE); }
template <typename T>
TS_DEVICE T ts_shfl_down(T v, unsigned delta) { return __shfl_down(v, delta, TS_WARP_SIZE); }
template <typename T>
TS_DEVICE T ts_shfl_up(T v, unsigned delta) { return __shfl_up(v, delta, TS_WARP_SIZE); }
#else
template <typename T>
TS_DEVICE T ts_shfl(T v, int src_lane) { return __shfl_sync(0xffffffffu, v, src_lane, TS_WARP_SIZE); }
template <typename T>
TS_DEVICE T ts_shfl_xor(T v, int lane_mask) { return __shfl_xor_sync(0xffffffffu, v, lane_mask, TS_WARP_SIZE); }
template <typename T>
TS_DEVICE T ts_shfl_down(T v, unsigned delta) { return __shfl_down_sync(0xffffffffu, v, delta, TS_WARP_SIZE); }
template <typename T>
TS_DEVICE T ts_shfl_up(T v, unsigned delta) { return __shfl_up_sync(0xffffffffu, v, delta, TS_WARP_SIZE); }
#endif

// Butterfly reductions: every lane gets the result.
TS_DEVICE float ts_warp_sum(float v) {
#pragma unroll
  for (int m = TS_WARP_SIZE / 2; m > 0; m >>= 1) v += ts_shfl_xor(v, m);
  return v;
}
TS_DEVICE float ts_warp_max(float v) {
#pragma unroll
  for (int m = TS_WARP_SIZE / 2; m > 0; m >>= 1) v = fmaxf(v, ts_shfl_xor(v, m));
  return v;
}

// ---- half / bfloat16 ----------------------------------------------------------------------------
#if defined(TS_DEVICE_HIP)
using ts_half = __half;
using ts_half2 = __half2;
using ts_bf16 = __hip_bfloat16;
using ts_stream_t = hipStream_t;
using ts_error_t = hipError_t;
#else
using ts_half = __half;
using ts_half2 = __half2;
using ts_bf16 = __nv_bfloat16;
using ts_stream_t = cudaStream_t;
using ts_error_t = cudaError_t;
#endif

TS_HOST_DEVICE float ts_half_to_float(ts_half h) { return __half2float(h); }
TS_HOST_DEVICE ts_half ts_float_to_half(float f) { return __float2half(f); }
TS_HOST_DEVICE float ts_bf16_to_float(ts_bf16 b) { return __bfloat162float(b); }
TS_HOST_DEVICE ts_bf16 ts_float_to_bf16(float f) { return __float2bfloat16(f); }

// ---- launching ----------------------------------------------------------------------------------
namespace ts {
namespace backend {

inline ts_stream_t native_stream(Stream& s) { return static_cast<ts_stream_t>(s.native_handle()); }

// Clears the runtime's per-thread "last error", so a launch is not blamed for an earlier failed
// API call (the runtime records errors of every call there, not only of launches).
inline void clear_last_error() {
#if defined(TS_DEVICE_HIP)
  (void)hipGetLastError();
#else
  (void)cudaGetLastError();
#endif
}

// Status for the most recent launch on this thread (also clears the last error).
inline Status last_launch_status(const char* kernel_name) {
#if defined(TS_DEVICE_HIP)
  const hipError_t err = hipGetLastError();
  if (err == hipSuccess) return Status::ok();
  return device_error("launch of %s failed: %s", kernel_name, hipGetErrorString(err));
#else
  const cudaError_t err = cudaGetLastError();
  if (err == cudaSuccess) return Status::ok();
  return device_error("launch of %s failed: %s", kernel_name, cudaGetErrorString(err));
#endif
}

}  // namespace backend
}  // namespace ts

// Launch `kernel` on a ts::backend::Stream and evaluate to a ts::Status:
//   return TS_LAUNCH(vector_add_kernel, dim3(blocks), dim3(256), 0, stream, a, b, c, n);
#define TS_LAUNCH(kernel, grid, block, shared_bytes, stream, ...)                                  \
  ([&]() -> ::ts::Status {                                                                        \
    ::ts::Status ts_dev_status_ = (stream).begin_launch(#kernel);                                 \
    if (!ts_dev_status_.is_ok()) return ts_dev_status_;                                           \
    ::ts::backend::clear_last_error();                                                            \
    kernel<<<(grid), (block), (shared_bytes), ::ts::backend::native_stream(stream)>>>(__VA_ARGS__); \
    return ::ts::backend::last_launch_status(#kernel);                                            \
  }())
