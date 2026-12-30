// Portable sense-reversing device-side grid barrier and cooperative launch occupancy helper.
// Supports both HIP (TS_DEVICE_HIP) and CUDA (TS_DEVICE_CUDA) and is 100% graph-capture safe
// (zero host resets required between launches).
#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_map>

#include "backend/device_compat.h"

namespace ts {
namespace blocks {

struct GridSync {
  uint32_t count;
  uint32_t sense;
  uint32_t pad[2];
};

// Allocate and zero-initialize one persistent per-device GridSync state.
// Safe to call during HIP/CUDA stream graph capture by temporarily relaxing capture mode.
inline GridSync* ensure_grid_sync(backend::Stream& s) {
  (void)s;
#if defined(TS_DEVICE_HIP)
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess || dev < 0) return nullptr;
  static std::mutex mu;
  static std::unordered_map<int, GridSync*> per_dev;
  std::lock_guard<std::mutex> lk(mu);
  auto it = per_dev.find(dev);
  if (it != per_dev.end()) return it->second;
  hipStreamCaptureMode prev_mode = hipStreamCaptureModeRelaxed;
  (void)hipThreadExchangeStreamCaptureMode(&prev_mode);
  GridSync* ptr = nullptr;
  const hipError_t e1 = hipMalloc(reinterpret_cast<void**>(&ptr), sizeof(GridSync));
  if (e1 == hipSuccess && ptr) {
    const GridSync zero{0u, 0u, {0u, 0u}};
    hipStream_t tmp = nullptr;
    hipError_t e2 = hipStreamCreateWithFlags(&tmp, hipStreamNonBlocking);
    if (e2 == hipSuccess) {
      e2 = hipMemcpyAsync(ptr, &zero, sizeof(GridSync), hipMemcpyHostToDevice, tmp);
      if (e2 == hipSuccess) e2 = hipStreamSynchronize(tmp);
      (void)hipStreamDestroy(tmp);
    }
    if (e2 != hipSuccess) {
      (void)hipFree(ptr);
      ptr = nullptr;
    }
  } else {
    ptr = nullptr;
  }
  (void)hipThreadExchangeStreamCaptureMode(&prev_mode);
  if (!ptr) return nullptr;
  per_dev[dev] = ptr;
  return ptr;
#elif defined(TS_DEVICE_CUDA)
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return nullptr;
  static std::mutex mu;
  static std::unordered_map<int, GridSync*> per_dev;
  std::lock_guard<std::mutex> lk(mu);
  auto it = per_dev.find(dev);
  if (it != per_dev.end()) return it->second;
  cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
  (void)cudaThreadExchangeStreamCaptureMode(&prev_mode);
  GridSync* ptr = nullptr;
  const cudaError_t e1 = cudaMalloc(reinterpret_cast<void**>(&ptr), sizeof(GridSync));
  if (e1 == cudaSuccess && ptr) {
    const GridSync zero{0u, 0u, {0u, 0u}};
    cudaStream_t tmp = nullptr;
    cudaError_t e2 = cudaStreamCreateWithFlags(&tmp, cudaStreamNonBlocking);
    if (e2 == cudaSuccess) {
      e2 = cudaMemcpyAsync(ptr, &zero, sizeof(GridSync), cudaMemcpyHostToDevice, tmp);
      if (e2 == cudaSuccess) e2 = cudaStreamSynchronize(tmp);
      (void)cudaStreamDestroy(tmp);
    }
    if (e2 != cudaSuccess) {
      (void)cudaFree(ptr);
      ptr = nullptr;
    }
  } else {
    ptr = nullptr;
  }
  (void)cudaThreadExchangeStreamCaptureMode(&prev_mode);
  if (!ptr) return nullptr;
  per_dev[dev] = ptr;
  return ptr;
#else
  return nullptr;
#endif
}

// Race-free sense-reversing grid barrier:
// Thread 0 reads cur = s->sense BEFORE incrementing s->count.
// Because s->sense can only be flipped by the last block (old == nb - 1), every block is guaranteed
// to observe the same cur and compute the same target = cur ^ 1.
TS_DEVICE void grid_sync_barrier(GridSync* s, uint32_t nb) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
#if defined(TS_DEVICE_HIP)
    const uint32_t cur = __hip_atomic_load(&s->sense, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    const uint32_t target = cur ^ 1u;
    const uint32_t old = __hip_atomic_fetch_add(&s->count, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    if (old == nb - 1u) {
      __hip_atomic_store(&s->count, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      __threadfence();
      __hip_atomic_store(&s->sense, target, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    } else {
      while (__hip_atomic_load(&s->sense, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != target) {
        __builtin_amdgcn_s_sleep(4);
      }
    }
#elif defined(TS_DEVICE_CUDA)
    const uint32_t cur = ts_atomic_load_acquire(&s->sense);
    const uint32_t target = cur ^ 1u;
    const uint32_t old = atomicAdd(&s->count, 1u);
    if (old == nb - 1u) {
      atomicExch(&s->count, 0u);
      __threadfence();
      ts_atomic_store_release(&s->sense, target);
    } else {
      while (ts_atomic_load_acquire(&s->sense) != target) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        __nanosleep(64);
#endif
      }
    }
#else
    (void)s;
    (void)nb;
#endif
  }
  __syncthreads();
}

// Compute the maximum number of simultaneously resident cooperative blocks for kernel Fn,
// capped at `cap` (if cap > 0), so a grid_sync_barrier launch can never deadlock.
template <auto Fn>
inline int cooperative_max_blocks(int threads, int cap = 128, size_t smem = 0) {
  if (threads <= 0) return 0;
#if defined(TS_DEVICE_HIP) || defined(TS_DEVICE_CUDA)
  int dev = 0;
#if defined(TS_DEVICE_HIP)
  if (hipGetDevice(&dev) != hipSuccess || dev < 0) return 0;
#else
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return 0;
#endif
  struct CacheKey {
    int dev;
    int threads;
    size_t smem;
    bool operator==(const CacheKey& o) const {
      return dev == o.dev && threads == o.threads && smem == o.smem;
    }
  };
  struct CacheKeyHash {
    size_t operator()(const CacheKey& k) const {
      size_t h = static_cast<size_t>(k.dev) * 2654435761u;
      h ^= static_cast<size_t>(k.threads) + 0x9e3779b9u + (h << 6) + (h >> 2);
      h ^= k.smem + 0x9e3779b9u + (h << 6) + (h >> 2);
      return h;
    }
  };
  static std::mutex mu;
  static std::unordered_map<CacheKey, int, CacheKeyHash> max_cache;
  const CacheKey key{dev, threads, smem};
  int hw_max = 0;
  {
    std::lock_guard<std::mutex> lk(mu);
    auto it = max_cache.find(key);
    if (it != max_cache.end()) {
      hw_max = it->second;
    } else {
      int num_mps = 0;
      int max_blk = 0;
#if defined(TS_DEVICE_HIP)
      hipFuncAttributes attr{};
      if (hipDeviceGetAttribute(&num_mps, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess &&
          hipOccupancyMaxActiveBlocksPerMultiprocessor(&max_blk, Fn, threads, smem) == hipSuccess &&
          num_mps > 0 && max_blk > 0) {
        int res = max_blk * num_mps;
        // On RDNA4 (WGP mode, 2 CUs/WGP, 512 VGPRs/SIMD32), a 256-thread (8-wave) block using
        // >128 VGPRs spans a full WGP (2 CUs), capping simultaneous residency at num_mps / 2.
        if (threads >= 256 && hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(Fn)) == hipSuccess &&
            attr.numRegs > 128) {
          const int wgp_cap = num_mps / 2;
          if (res > wgp_cap) res = wgp_cap;
        }
        hw_max = res;
        max_cache[key] = hw_max;
      }
#else
      if (cudaDeviceGetAttribute(&num_mps, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
          cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blk, Fn, threads, smem) == cudaSuccess &&
          num_mps > 0 && max_blk > 0) {
        hw_max = max_blk * num_mps;
        max_cache[key] = hw_max;
      }
#endif
    }
  }
  if (hw_max <= 0) return 0;
  return (cap > 0 && cap < hw_max) ? cap : hw_max;
#else
  (void)cap;
  (void)smem;
  return 0;
#endif
}

}  // namespace blocks
}  // namespace ts
