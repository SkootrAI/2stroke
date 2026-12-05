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
TS_DEVICE void ts_wave_barrier() {
#if defined(TS_DEVICE_HIP)
  __builtin_amdgcn_wave_barrier();
#else
  __syncwarp(0xffffffffu);
#endif
}
TS_DEVICE void ts_sleep_short() {
#if defined(TS_DEVICE_HIP)
  __builtin_amdgcn_s_sleep(1);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  __nanosleep(32);
#endif
}
TS_DEVICE uint32_t ts_perm_u32(uint32_t hi, uint32_t lo, uint32_t sel) {
#if defined(TS_DEVICE_HIP)
  return __builtin_amdgcn_perm(hi, lo, sel);
#else
  return __byte_perm(lo, hi, sel);
#endif
}
TS_DEVICE uint32_t ts_ballot(int pred) {
#if defined(TS_DEVICE_HIP)
  return static_cast<uint32_t>(__ballot(pred));
#else
  return __ballot_sync(0xffffffffu, pred);
#endif
}
TS_DEVICE void ts_fence_wave_release() {
#if defined(TS_DEVICE_HIP)
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
#else
  __syncwarp(0xffffffffu);
#endif
}
TS_DEVICE void ts_fence_wave_acquire() {
#if defined(TS_DEVICE_HIP)
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
#else
  __syncwarp(0xffffffffu);
#endif
}
TS_DEVICE void ts_fence_agent_acquire() {
#if defined(TS_DEVICE_HIP)
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#else
  __threadfence();
#endif
}
TS_DEVICE uint32_t ts_atomic_load_relaxed(const uint32_t* p) {
#if defined(TS_DEVICE_HIP)
  return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#elif defined(__CUDA_ARCH__)
  uint32_t v;
  asm volatile("ld.relaxed.gpu.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
#else
  return *p;
#endif
}
TS_DEVICE uint32_t ts_atomic_load_acquire(const uint32_t* p) {
#if defined(TS_DEVICE_HIP)
  return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
#elif defined(__CUDA_ARCH__)
  uint32_t v;
  asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
#else
  return *p;
#endif
}
TS_DEVICE void ts_atomic_store_release(uint32_t* p, uint32_t v) {
#if defined(TS_DEVICE_HIP)
  __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#elif defined(__CUDA_ARCH__)
  asm volatile("st.release.gpu.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
  *p = v;
#endif
}
TS_DEVICE uint32_t ts_atomic_fetch_add_acq_rel(uint32_t* p, uint32_t v) {
#if defined(TS_DEVICE_HIP)
  return __hip_atomic_fetch_add(p, v, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
#else
  __threadfence();
  const uint32_t old = atomicAdd(p, v);
  __threadfence();
  return old;
#endif
}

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
using ts_f16 = _Float16;
using ts_bf16 = __hip_bfloat16;
using ts_stream_t = hipStream_t;
using ts_error_t = hipError_t;
#else
using ts_half = __half;
using ts_half2 = __half2;
using ts_f16 = __half;
using ts_bf16 = __nv_bfloat16;
using ts_stream_t = cudaStream_t;
using ts_error_t = cudaError_t;
#endif

// Portable aligned vector types for CUDA (HIP keeps Clang ext_vector_type for unchanged codegen).
#if defined(TS_DEVICE_CUDA)
template <typename T, int N>
struct alignas(sizeof(T) * N > 16 ? 16 : sizeof(T) * N) TsVec {
  T v[N];
  TS_HOST_DEVICE T& operator[](int i) { return v[i]; }
  TS_HOST_DEVICE const T& operator[](int i) const { return v[i]; }
  TS_HOST_DEVICE TsVec& operator+=(const TsVec& o) {
#pragma unroll
    for (int i = 0; i < N; ++i) v[i] += o.v[i];
    return *this;
  }
  TS_HOST_DEVICE TsVec& operator*=(T s) {
#pragma unroll
    for (int i = 0; i < N; ++i) v[i] *= s;
    return *this;
  }
};
struct alignas(8) TsU32x2 {
  uint32_t x, y;
  TS_HOST_DEVICE uint32_t& operator[](int i) { return (&x)[i]; }
  TS_HOST_DEVICE const uint32_t& operator[](int i) const { return (&x)[i]; }
};
struct alignas(16) TsU32x4 {
  uint32_t x, y, z, w;
  TS_HOST_DEVICE uint32_t& operator[](int i) { return (&x)[i]; }
  TS_HOST_DEVICE const uint32_t& operator[](int i) const { return (&x)[i]; }
};
struct alignas(4) TsHalf2 {
  __half x;
  __half y;
  TS_HOST_DEVICE __half& operator[](int i) { return i == 0 ? x : y; }
  TS_HOST_DEVICE const __half& operator[](int i) const { return i == 0 ? x : y; }
};
#if defined(__CUDA_ARCH__)
TS_DEVICE TsHalf2 operator*(TsHalf2 a, TsHalf2 b) {
  const __half2 r = __hmul2(__halves2half2(a.x, a.y), __halves2half2(b.x, b.y));
  return TsHalf2{__low2half(r), __high2half(r)};
}
#else
TS_HOST_DEVICE TsHalf2 operator*(TsHalf2 a, TsHalf2 b) {
  return TsHalf2{__float2half(__half2float(a.x) * __half2float(b.x)),
                 __float2half(__half2float(a.y) * __half2float(b.y))};
}
#endif
template <typename T>
TS_DEVICE T ts_nt_load(const T* p) {
#if defined(__CUDA_ARCH__)
  if constexpr (sizeof(T) == 16 && alignof(T) >= 16) {
    const uint4 v = __ldcs(reinterpret_cast<const uint4*>(p));
    T out;
    __builtin_memcpy(&out, &v, 16);
    return out;
  }
#endif
  return *p;
}
TS_DEVICE uint64_t ts_wall_clock64() {
#if defined(__CUDA_ARCH__)
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
#else
  return 0;
#endif
}
using ts_u32x2 = TsU32x2;
using ts_u32x4 = TsU32x4;
using ts_u32x8 = TsVec<uint32_t, 8>;
using ts_float8 = TsVec<float, 8>;
using ts_short8 = TsVec<short, 8>;
using ts_short16 = TsVec<short, 16>;
using ts_half2_v = TsHalf2;
using ts_half8 = TsVec<__half, 8>;
using ts_half16 = TsVec<__half, 16>;
#else
typedef uint32_t ts_u32x2 __attribute__((ext_vector_type(2)));
typedef uint32_t ts_u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t ts_u32x8 __attribute__((ext_vector_type(8)));
typedef float ts_float8 __attribute__((ext_vector_type(8)));
typedef short ts_short8 __attribute__((ext_vector_type(8)));
typedef short ts_short16 __attribute__((ext_vector_type(16)));
typedef _Float16 ts_half2_v __attribute__((ext_vector_type(2)));
typedef _Float16 ts_half8 __attribute__((ext_vector_type(8)));
typedef _Float16 ts_half16 __attribute__((ext_vector_type(16)));
template <typename T>
TS_DEVICE T ts_nt_load(const T* p) {
  return __builtin_nontemporal_load(p);
}
TS_DEVICE uint64_t ts_wall_clock64() { return wall_clock64(); }
#endif

template <typename To, typename From>
TS_HOST_DEVICE To ts_bit_cast(const From& src) {
  static_assert(sizeof(To) == sizeof(From), "ts_bit_cast size mismatch");
#if defined(TS_DEVICE_HIP)
  return __builtin_bit_cast(To, src);
#else
  To dst;
  __builtin_memcpy(&dst, &src, sizeof(To));
  return dst;
#endif
}

TS_HOST_DEVICE float ts_half_to_float(ts_half h) { return __half2float(h); }
TS_HOST_DEVICE ts_half ts_float_to_half(float f) { return __float2half(f); }
TS_HOST_DEVICE float ts_bf16_to_float(ts_bf16 b) { return __bfloat162float(b); }
TS_HOST_DEVICE ts_bf16 ts_float_to_bf16(float f) { return __float2bfloat16(f); }

TS_DEVICE float ts_fdot2(ts_half2_v a, ts_half2_v b, float acc) {
#if defined(__HIP_DEVICE_COMPILE__)
  return __builtin_amdgcn_fdot2(a, b, acc, false);
#elif defined(TS_DEVICE_CUDA)
  return fmaf(__half2float(a.x), __half2float(b.x), fmaf(__half2float(a.y), __half2float(b.y), acc));
#else
  return acc + static_cast<float>(a.x) * static_cast<float>(b.x) + static_cast<float>(a.y) * static_cast<float>(b.y);
#endif
}

#if defined(TS_DEVICE_CUDA)
// Portable warp-level 16x16x16 FP16/BF16->FP32 matrix multiply matching gfx12 WMMA lane layout:
// lane l holds row/col (l & 15), inner k = 8*(l>>4)..+7, and accumulates D[8*(l>>4)+e][l & 15].
TS_DEVICE ts_float8 ts_wmma_f16_16x16x16(ts_half8 a, ts_half8 b, ts_float8 c) {
  const int lane = static_cast<int>(ts_lane());
  const int col = lane & 15;
  const int rbase = (lane >> 4) * 8;
  float bv[16];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint16_t b_lo = ts_shfl(ts_bit_cast<uint16_t>(b[k]), col);
    const uint16_t b_hi = ts_shfl(ts_bit_cast<uint16_t>(b[k]), col + 16);
    bv[k] = ts_half_to_float(ts_bit_cast<ts_half>(b_lo));
    bv[k + 8] = ts_half_to_float(ts_bit_cast<ts_half>(b_hi));
  }
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int r = rbase + e;
    float acc = c[e];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint16_t a_lo = ts_shfl(ts_bit_cast<uint16_t>(a[k]), r);
      const uint16_t a_hi = ts_shfl(ts_bit_cast<uint16_t>(a[k]), r + 16);
      acc = fmaf(ts_half_to_float(ts_bit_cast<ts_half>(a_lo)), bv[k], acc);
      acc = fmaf(ts_half_to_float(ts_bit_cast<ts_half>(a_hi)), bv[k + 8], acc);
    }
    c[e] = acc;
  }
  return c;
}

TS_DEVICE ts_float8 ts_wmma_bf16_16x16x16(ts_short8 a, ts_short8 b, ts_float8 c) {
  const int lane = static_cast<int>(ts_lane());
  const int col = lane & 15;
  const int rbase = (lane >> 4) * 8;
  float bv[16];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const uint16_t b_lo = ts_shfl(static_cast<uint16_t>(b[k]), col);
    const uint16_t b_hi = ts_shfl(static_cast<uint16_t>(b[k]), col + 16);
    bv[k] = __uint_as_float(static_cast<uint32_t>(b_lo) << 16);
    bv[k + 8] = __uint_as_float(static_cast<uint32_t>(b_hi) << 16);
  }
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int r = rbase + e;
    float acc = c[e];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint16_t a_lo = ts_shfl(static_cast<uint16_t>(a[k]), r);
      const uint16_t a_hi = ts_shfl(static_cast<uint16_t>(a[k]), r + 16);
      acc = fmaf(__uint_as_float(static_cast<uint32_t>(a_lo) << 16), bv[k], acc);
      acc = fmaf(__uint_as_float(static_cast<uint32_t>(a_hi) << 16), bv[k + 8], acc);
    }
    c[e] = acc;
  }
  return c;
}
#endif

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
