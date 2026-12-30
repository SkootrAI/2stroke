// Clean-room CUDA/ROCm runtime decode, 2D-WHT, GEMV, grouped prefill GEMM, and MoE kernels for Octane (kOctane).
#include "blocks/octane_ops.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "blocks/block_device.h"
#include "blocks/gemm_bf16.h"
#include "blocks/wmma_tile.h"

namespace ts {
namespace blocks {
namespace octane_detail {

using dev::DType;

// Standard normal inverse CDF (Acklam's approximation, < 1e-9 accuracy) for the 1024-entry Gaussian LUT.
inline double normal_ppf(double p) {
  static constexpr double a[6] = {
      -3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
      1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00};
  static constexpr double b[5] = {
      -5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
      6.680131188771972e+01, -1.328068155288572e+01};
  static constexpr double c[6] = {
      -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
      -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00};
  static constexpr double d[4] = {
      7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
      3.754408661907416e+00};
  constexpr double plow = 0.02425;
  constexpr double phigh = 1.0 - plow;
  if (p < plow) {
    const double q = std::sqrt(-2.0 * std::log(p));
    return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
           ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
  }
  if (p <= phigh) {
    const double q = p - 0.5;
    const double r = q * q;
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
  }
  const double q = std::sqrt(-2.0 * std::log(1.0 - p));
  return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
         ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
}

struct OctaneGridSync {
  uint32_t arrive;
  uint32_t sense;
  uint32_t q_gu;
  uint32_t q_dn;
};

struct OctaneSignCacheEntry {
  uint32_t* d_neg_in = nullptr;   // [E, K / 32]: bit=1 means sign=-1
  uint32_t* d_neg_out = nullptr;  // [E, M / 32]: bit=1 means sign=-1
};

// Per-process cached LUTs (4 KB F32 + 8 KB BF16/FP16 + 4 KB FP8 E4M3FN) + sign masks + decode/prefill scratch.
struct OctaneWorkspace {
  float* d_lut1024 = nullptr;
  uint16_t* d_lut4096_bf16 = nullptr;
  uint16_t* d_lut4096_f16 = nullptr;
  uint8_t* d_lut4096_fp8 = nullptr;
  OctaneGridSync* d_grid_sync = nullptr;
  std::unordered_map<const void*, OctaneSignCacheEntry> sign_cache;
  void* d_decode_scratch = nullptr;
  size_t decode_scratch_bytes = 0;
  void* d_decode_swiglu = nullptr;
  size_t decode_swiglu_bytes = 0;
  void* d_prefill_scratch = nullptr;
  size_t prefill_scratch_bytes = 0;
  void* d_prefill_swiglu = nullptr;
  size_t prefill_swiglu_bytes = 0;
  int32_t* h_expert_offsets = nullptr;
  std::mutex mu;
};

OctaneWorkspace& workspace() {
  static OctaneWorkspace ws;
  return ws;
}

// Temporarily relax stream capture mode for one-time lazy allocation of immutable LUT / persistent scratch.
struct ScopedRelaxCapture {
#if defined(TS_DEVICE_HIP)
  hipStreamCaptureMode prev = hipStreamCaptureModeGlobal;
  ScopedRelaxCapture() {
    hipStreamCaptureMode mode = hipStreamCaptureModeRelaxed;
    (void)hipThreadExchangeStreamCaptureMode(&mode);
    prev = mode;
  }
  ~ScopedRelaxCapture() {
    hipStreamCaptureMode mode = prev;
    (void)hipThreadExchangeStreamCaptureMode(&mode);
  }
#else
  cudaStreamCaptureMode prev = cudaStreamCaptureModeGlobal;
  ScopedRelaxCapture() {
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    (void)cudaThreadExchangeStreamCaptureMode(&mode);
    prev = mode;
  }
  ~ScopedRelaxCapture() {
    cudaStreamCaptureMode mode = prev;
    (void)cudaThreadExchangeStreamCaptureMode(&mode);
  }
#endif
};

inline Status octane_dev_malloc(void** ptr, size_t n) {
  ScopedRelaxCapture relax;
#if defined(TS_DEVICE_HIP)
  const hipError_t e = hipMalloc(ptr, n);
  return (e == hipSuccess) ? Status::ok() : device_error("octane hipMalloc(%zu) failed: %s", n, hipGetErrorString(e));
#else
  const cudaError_t e = cudaMalloc(ptr, n);
  return (e == cudaSuccess) ? Status::ok() : device_error("octane cudaMalloc(%zu) failed: %s", n, cudaGetErrorString(e));
#endif
}

inline void octane_dev_free(void* ptr) {
  if (!ptr) return;
  ScopedRelaxCapture relax;
#if defined(TS_DEVICE_HIP)
  (void)hipFree(ptr);
#else
  (void)cudaFree(ptr);
#endif
}

inline Status octane_dev_memcpy_h2d_locked(OctaneWorkspace&, void* dst, const void* src, size_t n) {
  ScopedRelaxCapture relax;
#if defined(TS_DEVICE_HIP)
  hipStream_t tmp = nullptr;
  hipError_t e = hipStreamCreateWithFlags(&tmp, hipStreamNonBlocking);
  if (e != hipSuccess) return device_error("octane hipStreamCreate failed: %s", hipGetErrorString(e));
  e = hipMemcpyAsync(dst, src, n, hipMemcpyHostToDevice, tmp);
  if (e == hipSuccess) e = hipStreamSynchronize(tmp);
  (void)hipStreamDestroy(tmp);
  return (e == hipSuccess) ? Status::ok() : device_error("octane hipMemcpyAsync H2D failed: %s", hipGetErrorString(e));
#else
  cudaStream_t tmp = nullptr;
  cudaError_t e = cudaStreamCreateWithFlags(&tmp, cudaStreamNonBlocking);
  if (e != cudaSuccess) return device_error("octane cudaStreamCreate failed: %s", cudaGetErrorString(e));
  e = cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, tmp);
  if (e == cudaSuccess) e = cudaStreamSynchronize(tmp);
  (void)cudaStreamDestroy(tmp);
  return (e == cudaSuccess) ? Status::ok() : device_error("octane cudaMemcpyAsync H2D failed: %s", cudaGetErrorString(e));
#endif
}

inline Status octane_dev_memcpy_d2h_sync(void* dst, const void* src, size_t n, backend::Stream& s) {
  ts_stream_t st = backend::native_stream(s);
#if defined(TS_DEVICE_HIP)
  hipError_t e = hipMemcpyAsync(dst, src, n, hipMemcpyDeviceToHost, st);
  if (e == hipSuccess) e = hipStreamSynchronize(st);
  return (e == hipSuccess) ? Status::ok() : device_error("octane hipMemcpyAsync D2H failed: %s", hipGetErrorString(e));
#else
  cudaError_t e = cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToHost, st);
  if (e == cudaSuccess) e = cudaStreamSynchronize(st);
  return (e == cudaSuccess) ? Status::ok() : device_error("octane cudaMemcpyAsync D2H failed: %s", cudaGetErrorString(e));
#endif
}

inline uint16_t host_f32_to_bf16(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  if ((x & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((x >> 16) | 0x40u);
  x += 0x7fffu + ((x >> 16) & 1u);
  return static_cast<uint16_t>(x >> 16);
}

inline uint16_t host_f32_to_f16(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000u;
  int exp = static_cast<int>((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x7FFFFFu;
  if (exp <= 0) return static_cast<uint16_t>(sign);
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
}

inline uint8_t host_f32_to_fp8_e4m3fn(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  const uint8_t sign = static_cast<uint8_t>((x >> 24) & 0x80u);
  const float af = std::fabs(f);
  if (af >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
  if (af < 0.0009765625f) return sign;  // < 2^-10
  if (af < 0.015625f) {  // subnormal: < 2^-6
    int m = static_cast<int>(std::lrintf(af * 512.0f));
    if (m >= 8) return static_cast<uint8_t>(sign | 0x08u);
    return static_cast<uint8_t>(sign | (m & 7));
  }
  int e = static_cast<int>((x >> 23) & 0xFFu) - 127 + 7;
  uint32_t mant = x & 0x7FFFFFu;
  int m = static_cast<int>((mant + 0x080000u) >> 20);
  if (m >= 8) { m = 0; ++e; }
  if (e >= 15 && m >= 7) return static_cast<uint8_t>(sign | 0x7Eu);
  return static_cast<uint8_t>(sign | ((e & 0xF) << 3) | (m & 7));
}

inline bool octane_is_gfx12() {
  static int cached = -1;
  if (cached < 0) {
#if defined(TS_DEVICE_HIP)
    int dev = 0;
    hipDeviceProp_t prop{};
    if (hipGetDevice(&dev) == hipSuccess && hipGetDeviceProperties(&prop, dev) == hipSuccess &&
        std::strncmp(prop.gcnArchName, "gfx12", 5) == 0) {
      cached = 1;
    } else {
      cached = 0;
    }
#elif defined(TS_DEVICE_CUDA)
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
        (prop.major > 8 || (prop.major == 8 && prop.minor >= 9))) {
      cached = 1;
    } else {
      cached = 0;
    }
#else
    cached = 0;
#endif
  }
  return cached == 1;
}

inline bool octane_is_gfx1151() {
  static int cached = -1;
  if (cached < 0) {
#if defined(TS_DEVICE_HIP)
    int dev = 0;
    hipDeviceProp_t prop{};
    if (hipGetDevice(&dev) == hipSuccess && hipGetDeviceProperties(&prop, dev) == hipSuccess &&
        std::strncmp(prop.gcnArchName, "gfx1151", 7) == 0) {
      cached = 1;
    } else {
      cached = 0;
    }
#else
    cached = 0;
#endif
  }
  return cached == 1;
}

inline bool octane_gfx11_use_bm64(int tokens = 0) {
  static int cached = -2;
  if (cached == -2) {
    const char* env = std::getenv("TS_OCTANE_GFX11_BM64");
    if (env != nullptr && env[0] == '0' && env[1] == '\0') {
      cached = 0;
    } else if (env != nullptr && env[0] == '1' && env[1] == '\0') {
      cached = 1;
    } else {
      cached = -1;  // auto: kBM=64 for tokens <= 1024, kBM=128 for tokens > 1024
    }
  }
  if (cached >= 0) return cached == 1;
  return tokens <= 1024;
}

inline bool octane_gfx11_mall_dequant() {
  static int cached = -1;
  if (cached < 0) {
    const char* env = std::getenv("TS_OCTANE_GFX11_MALL_DEQUANT");
    cached = (env != nullptr && env[0] == '1' && env[1] == '\0') ? 1 : 0;
  }
  return cached == 1;
}

inline int octane_gfx11_tile_toks_override() {
  static int cached = -1;
  if (cached < 0) {
    const char* env = std::getenv("TS_OCTANE_GFX11_TILE_TOKS");
    cached = (env != nullptr && env[0] != '\0') ? std::atoi(env) : 0;
  }
  return cached;
}

inline int octane_gfx11_gemv_b1_mode() {
  static int cached = -1;
  if (cached < 0) {
    const char* env = std::getenv("TS_OCTANE_GFX11_GEMV_B1");
    cached = (env != nullptr && env[0] != '\0') ? std::atoi(env) : 0;
  }
  return cached;
}

inline int octane_gfx11_gemv_spec_mode() {
  static int cached = -1;
  if (cached < 0) {
    const char* env = std::getenv("TS_OCTANE_GFX11_GEMV_SPEC");
    cached = (env != nullptr && env[0] != '\0') ? std::atoi(env) : 0;
  }
  return cached;
}

inline int octane_num_cus() {
  static int cached = -1;
  if (cached < 0) {
#if defined(TS_DEVICE_HIP)
    int dev = 0;
    hipDeviceProp_t prop{};
    if (hipGetDevice(&dev) == hipSuccess && hipGetDeviceProperties(&prop, dev) == hipSuccess) {
      cached = prop.multiProcessorCount;
    } else {
      cached = 0;
    }
#else
    cached = 0;
#endif
  }
  return cached;
}

Status ensure_grid_sync(OctaneGridSync** out_sync) {
  OctaneWorkspace& ws = workspace();
  std::lock_guard<std::mutex> lock(ws.mu);
  if (!ws.d_grid_sync) {
    TS_RETURN_IF_ERROR(octane_dev_malloc(reinterpret_cast<void**>(&ws.d_grid_sync), sizeof(OctaneGridSync)));
    OctaneGridSync zero{0u, 0u, 0u, 0u};
    TS_RETURN_IF_ERROR(octane_dev_memcpy_h2d_locked(ws, ws.d_grid_sync, &zero, sizeof(OctaneGridSync)));
  }
  *out_sync = ws.d_grid_sync;
  return Status::ok();
}

Status ensure_luts(const float** out_lut1024, const uint16_t** out_lut4096_bf16 = nullptr,
                   const uint16_t** out_lut4096_f16 = nullptr, const uint8_t** out_lut4096_fp8 = nullptr) {
  OctaneWorkspace& ws = workspace();
  std::lock_guard<std::mutex> lock(ws.mu);
  if (!ws.d_lut1024) {
    float host_lut[1024];
    double var = 0.0;
    double tmp[1024];
    for (int i = 0; i < 1024; ++i) {
      tmp[i] = normal_ppf((static_cast<double>(i) + 0.5) / 1024.0);
      var += tmp[i] * tmp[i];
    }
    const double inv_std = 1.0 / std::sqrt(var / 1024.0);
    for (int i = 0; i < 1024; ++i) host_lut[i] = static_cast<float>(tmp[i] * inv_std);

    uint16_t host_bf16[4096];
    uint16_t host_f16[4096];
    uint8_t host_fp8[4096];
    for (uint32_t st = 0; st < 4096u; ++st) {
      const uint32_t idx = (((st * 0x9E3779B1u) ^ (st >> 5)) >> 22) & 1023u;
      host_bf16[st] = host_f32_to_bf16(host_lut[idx]);
      host_f16[st] = host_f32_to_f16(host_lut[idx]);
      host_fp8[st] = host_f32_to_fp8_e4m3fn(host_lut[idx]);
    }
    TS_RETURN_IF_ERROR(octane_dev_malloc(reinterpret_cast<void**>(&ws.d_lut1024), sizeof(host_lut)));
    TS_RETURN_IF_ERROR(octane_dev_memcpy_h2d_locked(ws, ws.d_lut1024, host_lut, sizeof(host_lut)));
    TS_RETURN_IF_ERROR(octane_dev_malloc(reinterpret_cast<void**>(&ws.d_lut4096_bf16), sizeof(host_bf16)));
    TS_RETURN_IF_ERROR(octane_dev_memcpy_h2d_locked(ws, ws.d_lut4096_bf16, host_bf16, sizeof(host_bf16)));
    TS_RETURN_IF_ERROR(octane_dev_malloc(reinterpret_cast<void**>(&ws.d_lut4096_f16), sizeof(host_f16)));
    TS_RETURN_IF_ERROR(octane_dev_memcpy_h2d_locked(ws, ws.d_lut4096_f16, host_f16, sizeof(host_f16)));
    TS_RETURN_IF_ERROR(octane_dev_malloc(reinterpret_cast<void**>(&ws.d_lut4096_fp8), sizeof(host_fp8)));
    TS_RETURN_IF_ERROR(octane_dev_memcpy_h2d_locked(ws, ws.d_lut4096_fp8, host_fp8, sizeof(host_fp8)));
  }
  if (out_lut1024) *out_lut1024 = ws.d_lut1024;
  if (out_lut4096_bf16) *out_lut4096_bf16 = ws.d_lut4096_bf16;
  if (out_lut4096_f16) *out_lut4096_f16 = ws.d_lut4096_f16;
  if (out_lut4096_fp8) *out_lut4096_fp8 = ws.d_lut4096_fp8;
  return Status::ok();
}

Status ensure_lut(const float** out_lut) { return ensure_luts(out_lut, nullptr, nullptr); }

Status ensure_host_offsets(int32_t** out_ptr) {
  OctaneWorkspace& ws = workspace();
  std::lock_guard<std::mutex> lock(ws.mu);
  if (!ws.h_expert_offsets) {
    ScopedRelaxCapture relax;
#if defined(TS_DEVICE_HIP)
    const hipError_t e = hipHostMalloc(reinterpret_cast<void**>(&ws.h_expert_offsets), 1024 * sizeof(int32_t));
    if (e != hipSuccess) return device_error("octane hipHostMalloc failed: %s", hipGetErrorString(e));
#else
    const cudaError_t e = cudaMallocHost(reinterpret_cast<void**>(&ws.h_expert_offsets), 1024 * sizeof(int32_t));
    if (e != cudaSuccess) return device_error("octane cudaMallocHost failed: %s", cudaGetErrorString(e));
#endif
  }
  *out_ptr = ws.h_expert_offsets;
  return Status::ok();
}

Status ensure_decode_scratch(size_t need_bytes, void** out_ptr) {
  OctaneWorkspace& ws = workspace();
  std::lock_guard<std::mutex> lock(ws.mu);
  if (!ws.d_decode_scratch) {
    const size_t alloc = std::max(size_t{32} << 20, (need_bytes + 4095u) & ~size_t(4095u));
    TS_RETURN_IF_ERROR(octane_dev_malloc(&ws.d_decode_scratch, alloc));
    ws.decode_scratch_bytes = alloc;
  }
  if (need_bytes > ws.decode_scratch_bytes) {
    return resource_exhausted("octane decode scratch overflow (%zu > %zu)", need_bytes, ws.decode_scratch_bytes);
  }
  *out_ptr = ws.d_decode_scratch;
  return Status::ok();
}

Status ensure_decode_swiglu(size_t need_bytes, void** out_ptr) {
  OctaneWorkspace& ws = workspace();
  std::lock_guard<std::mutex> lock(ws.mu);
  if (!ws.d_decode_swiglu) {
    const size_t alloc = std::max(size_t{16} << 20, (need_bytes + 4095u) & ~size_t(4095u));
    TS_RETURN_IF_ERROR(octane_dev_malloc(&ws.d_decode_swiglu, alloc));
    ws.decode_swiglu_bytes = alloc;
  }
  if (need_bytes > ws.decode_swiglu_bytes) {
    return resource_exhausted("octane decode swiglu overflow (%zu > %zu)", need_bytes, ws.decode_swiglu_bytes);
  }
  *out_ptr = ws.d_decode_swiglu;
  return Status::ok();
}

Status ensure_prefill_scratch(size_t need_bytes, void** out_ptr) {
  OctaneWorkspace& ws = workspace();
  std::lock_guard<std::mutex> lock(ws.mu);
  if (need_bytes > ws.prefill_scratch_bytes) {
    if (ws.d_prefill_scratch) {
      octane_dev_free(ws.d_prefill_scratch);
      ws.d_prefill_scratch = nullptr;
      ws.prefill_scratch_bytes = 0;
    }
    const size_t alloc = std::max(size_t{96} << 20, (need_bytes + 4095u) & ~size_t(4095u));
    TS_RETURN_IF_ERROR(octane_dev_malloc(&ws.d_prefill_scratch, alloc));
    ws.prefill_scratch_bytes = alloc;
  }
  *out_ptr = ws.d_prefill_scratch;
  return Status::ok();
}

Status ensure_prefill_swiglu(size_t need_bytes, void** out_ptr) {
  OctaneWorkspace& ws = workspace();
  std::lock_guard<std::mutex> lock(ws.mu);
  if (need_bytes > ws.prefill_swiglu_bytes) {
    if (ws.d_prefill_swiglu) {
      octane_dev_free(ws.d_prefill_swiglu);
      ws.d_prefill_swiglu = nullptr;
      ws.prefill_swiglu_bytes = 0;
    }
    const size_t alloc = std::max(size_t{32} << 20, (need_bytes + 4095u) & ~size_t(4095u));
    TS_RETURN_IF_ERROR(octane_dev_malloc(&ws.d_prefill_swiglu, alloc));
    ws.prefill_swiglu_bytes = alloc;
  }
  *out_ptr = ws.d_prefill_swiglu;
  return Status::ok();
}

TS_DEVICE uint32_t pow2_div(uint32_t n) {
  return (n == 0u) ? 1u : (n & (~n + 1u));
}

TS_DEVICE float rademacher_sign(uint64_t seed, uint32_t idx) {
  uint64_t z = seed + static_cast<uint64_t>(idx + 1u) * 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  z = z ^ (z >> 31);
  return (z & 1ULL) ? 1.0f : -1.0f;
}

TS_DEVICE float apply_neg_bit(float v, uint32_t neg_mask, int bit) {
  return __uint_as_float(__float_as_uint(v) ^ (((neg_mask >> bit) & 1u) << 31));
}

// One-time GPU precomputation of 1-bit Rademacher sign masks per expert (bit=1 -> sign=-1).
// Eliminates 92M 64-bit SplitMix64 calls per layer!
__global__ void TS_LAUNCH_BOUNDS(256) octane_build_sign_masks_kernel(
    const OctaneExpertMeta* __restrict__ metas, int E, int K, int M,
    uint32_t* __restrict__ neg_in, uint32_t* __restrict__ neg_out) {
  const int e = static_cast<int>(blockIdx.x);
  if (e >= E) return;
  const int tid = static_cast<int>(threadIdx.x);
  const uint64_t s_in = metas[e].seed_in;
  const uint64_t s_out = metas[e].seed_out;
  const int kw = K >> 5;
  const int mw = M >> 5;
  for (int w = tid; w < kw; w += 256) {
    uint32_t mask = 0u;
    if (s_in != 0ULL) {
      const uint32_t base = static_cast<uint32_t>(w << 5);
#pragma unroll
      for (int b = 0; b < 32; ++b) {
        if (rademacher_sign(s_in, base + static_cast<uint32_t>(b)) < 0.0f) mask |= (1u << b);
      }
    }
    neg_in[static_cast<size_t>(e) * kw + w] = mask;
  }
  for (int w = tid; w < mw; w += 256) {
    uint32_t mask = 0u;
    if (s_out != 0ULL) {
      const uint32_t base = static_cast<uint32_t>(w << 5);
#pragma unroll
      for (int b = 0; b < 32; ++b) {
        if (rademacher_sign(s_out, base + static_cast<uint32_t>(b)) < 0.0f) mask |= (1u << b);
      }
    }
    neg_out[static_cast<size_t>(e) * mw + w] = mask;
  }
}

Status ensure_sign_masks(const OctaneExpertMeta* metas, int E, int K, int M,
                         const uint32_t** out_neg_in, const uint32_t** out_neg_out) {
  OctaneWorkspace& ws = workspace();
  std::lock_guard<std::mutex> lock(ws.mu);
  auto it = ws.sign_cache.find(metas);
  if (it == ws.sign_cache.end()) {
    OctaneSignCacheEntry entry{};
    const size_t in_bytes = static_cast<size_t>(E) * static_cast<size_t>(K >> 5) * sizeof(uint32_t);
    const size_t out_bytes = static_cast<size_t>(E) * static_cast<size_t>(M >> 5) * sizeof(uint32_t);
    TS_RETURN_IF_ERROR(octane_dev_malloc(reinterpret_cast<void**>(&entry.d_neg_in), std::max<size_t>(4, in_bytes)));
    TS_RETURN_IF_ERROR(octane_dev_malloc(reinterpret_cast<void**>(&entry.d_neg_out), std::max<size_t>(4, out_bytes)));
    ScopedRelaxCapture relax;
#if defined(TS_DEVICE_HIP)
    hipStream_t tmp = nullptr;
    hipError_t e = hipStreamCreateWithFlags(&tmp, hipStreamNonBlocking);
    if (e != hipSuccess) return device_error("octane sign mask stream failed: %s", hipGetErrorString(e));
    octane_build_sign_masks_kernel<<<dim3(static_cast<unsigned>(E)), dim3(256), 0, tmp>>>(
        metas, E, K, M, entry.d_neg_in, entry.d_neg_out);
    e = hipStreamSynchronize(tmp);
    (void)hipStreamDestroy(tmp);
    if (e != hipSuccess) return device_error("octane sign mask build failed: %s", hipGetErrorString(e));
#else
    cudaStream_t tmp = nullptr;
    cudaError_t e = cudaStreamCreateWithFlags(&tmp, cudaStreamNonBlocking);
    if (e != cudaSuccess) return device_error("octane sign mask stream failed: %s", cudaGetErrorString(e));
    octane_build_sign_masks_kernel<<<dim3(static_cast<unsigned>(E)), dim3(256), 0, tmp>>>(
        metas, E, K, M, entry.d_neg_in, entry.d_neg_out);
    e = cudaStreamSynchronize(tmp);
    (void)cudaStreamDestroy(tmp);
    if (e != cudaSuccess) return device_error("octane sign mask build failed: %s", cudaGetErrorString(e));
#endif
    it = ws.sign_cache.emplace(metas, entry).first;
  }
  if (out_neg_in) *out_neg_in = it->second.d_neg_in;
  if (out_neg_out) *out_neg_out = it->second.d_neg_out;
  return Status::ok();
}

TS_DEVICE float f16_bits_to_f32(uint16_t h) {
  return ts_half_to_float(ts_bit_cast<ts_half>(h));
}

TS_DEVICE uint32_t hash_state_1024(uint32_t st) {
  return (((st * 0x9E3779B1u) ^ (st >> 5)) >> 22) & 1023u;
}

// Exact O(1) bit-end position for weight t in [0..255] inside tile tk of a tile-row stream.
TS_DEVICE int octane_bit_end(int tk, int t, int bq) {
  const int base = bq >> 2;
  const int rem = bq & 3;
  const int r = t & 3;
  int extra = 0;
  if (rem == 1) extra = 1;
  else if (rem == 2) extra = (r < 2) ? 1 : 2;
  else if (rem == 3) extra = (r < 3) ? (r + 1) : 3;
  return tk * (64 * bq) + (t >> 2) * bq + (r + 1) * base + extra;
}

// Fast O(1) sliding-window L-bit state extraction directly from L1/L2-cached bitstream (zero LDS, zero barriers).
TS_DEVICE uint32_t octane_read_state(const uint8_t* stream, int bit_end, int L, uint32_t state_mask) {
  const int b0 = bit_end - L;
  if (b0 >= 0) {
    const int byte_idx = b0 >> 3;
    const int bit_off = b0 & 7;
    uint32_t w = (static_cast<uint32_t>(stream[byte_idx]) << 16) |
                 (static_cast<uint32_t>(stream[byte_idx + 1]) << 8);
    if (bit_off + L > 16) w |= static_cast<uint32_t>(stream[byte_idx + 2]);
    return (w >> (24 - bit_off - L)) & state_mask;
  }
  uint32_t st = 0u;
  for (int bp = 0; bp < bit_end; ++bp) {
    const uint32_t bit = (stream[bp >> 3] >> (7 - (bp & 7))) & 1u;
    st = (st << 1) | bit;
  }
  return st & state_mask;
}

TS_DEVICE uint32_t octane_bswap32(uint32_t x) {
#if defined(__HIP_DEVICE_COMPILE__)
  return __builtin_bswap32(x);
#else
  return __byte_perm(x, 0u, 0x0123u);
#endif
}

// Vectorized 4-weight register bitstream decoder using 2x 4-byte-aligned uint32_t loads + bswap32!
// Extracts 4 consecutive weights (t = 4*g + 0..3) from a single 64-bit register window.
TS_DEVICE void octane_decode4(const uint8_t* stream, int row_stream_bytes, int bit_start, int bq, int L,
                              uint32_t state_mask, const float* __restrict__ lut1024, float out_w[4]) {
  const int base = bq >> 2;
  const int rem = bq & 3;
  const int e0 = base + (rem >= 1 ? 1 : 0);
  const int e1 = 2 * base + (rem == 0 ? 0 : (rem <= 2 ? 1 : 2));
  const int e2 = 3 * base + (rem == 0 ? 0 : (rem == 1 ? 1 : (rem == 2 ? 2 : 3)));
  const int e3 = bq;
  const int b_first = bit_start + e0 - L;
  const int word_idx = b_first >> 5;
  if (b_first >= 0 && ((word_idx + 2) << 2) <= row_stream_bytes) {
    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(stream);
    const uint64_t hi = static_cast<uint64_t>(octane_bswap32(s32[word_idx]));
    const uint64_t lo = static_cast<uint64_t>(octane_bswap32(s32[word_idx + 1]));
    const uint64_t win = (hi << 32) | lo;
    const int sh0 = 64 - (b_first & 31) - L;
    const uint32_t s0 = static_cast<uint32_t>(win >> sh0) & state_mask;
    const uint32_t s1 = static_cast<uint32_t>(win >> (sh0 - (e1 - e0))) & state_mask;
    const uint32_t s2 = static_cast<uint32_t>(win >> (sh0 - (e2 - e0))) & state_mask;
    const uint32_t s3 = static_cast<uint32_t>(win >> (sh0 - (e3 - e0))) & state_mask;
    out_w[0] = lut1024[hash_state_1024(s0)];
    out_w[1] = lut1024[hash_state_1024(s1)];
    out_w[2] = lut1024[hash_state_1024(s2)];
    out_w[3] = lut1024[hash_state_1024(s3)];
  } else {
    out_w[0] = lut1024[hash_state_1024(octane_read_state(stream, bit_start + e0, L, state_mask))];
    out_w[1] = lut1024[hash_state_1024(octane_read_state(stream, bit_start + e1, L, state_mask))];
    out_w[2] = lut1024[hash_state_1024(octane_read_state(stream, bit_start + e2, L, state_mask))];
    out_w[3] = lut1024[hash_state_1024(octane_read_state(stream, bit_start + e3, L, state_mask))];
  }
}

struct OctaneBqParams {
  int e0, e1, e2, e3;
  int e0_m12, d1, d2, d3;
};

TS_DEVICE OctaneBqParams make_bq_params(int bq) {
  const int base = bq >> 2;
  const int rem = bq & 3;
  OctaneBqParams p;
  p.e0 = base + (rem >= 1 ? 1 : 0);
  p.e1 = 2 * base + (rem == 0 ? 0 : (rem <= 2 ? 1 : 2));
  p.e2 = 3 * base + (rem == 0 ? 0 : (rem == 1 ? 1 : (rem == 2 ? 2 : 3)));
  p.e3 = bq;
  p.e0_m12 = p.e0 - 12;
  p.d1 = p.e1 - p.e0;
  p.d2 = p.e2 - p.e0;
  p.d3 = p.e3 - p.e0;
  return p;
}

TS_DEVICE uint32_t octane_nt_u32(const uint32_t* p) {
#if defined(__HIP_DEVICE_COMPILE__)
  return __builtin_nontemporal_load(p);
#elif defined(__CUDA_ARCH__)
#if __CUDA_ARCH__ >= 1000
  uint32_t v;
  asm("ld.global.nc.L1::evict_first.L2::256B.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
#else
  return __ldcs(p);
#endif
#else
  return *p;
#endif
}

TS_DEVICE uint8_t octane_nt_u8(const uint8_t* p) {
#if defined(__HIP_DEVICE_COMPILE__)
  return __builtin_nontemporal_load(p);
#elif defined(__CUDA_ARCH__)
  return __ldcs(p);
#else
  return *p;
#endif
}

TS_DEVICE uint2 octane_nt_u32x2(const void* p) {
#if defined(__HIP_DEVICE_COMPILE__)
  using u32x2_v = uint32_t __attribute__((ext_vector_type(2)));
  const u32x2_v v = __builtin_nontemporal_load(reinterpret_cast<const u32x2_v*>(p));
  return make_uint2(v[0], v[1]);
#elif defined(__CUDA_ARCH__)
  return __ldcs(reinterpret_cast<const uint2*>(p));
#else
  return *reinterpret_cast<const uint2*>(p);
#endif
}

TS_DEVICE uint4 octane_nt_u32x4(const void* p) {
#if defined(__HIP_DEVICE_COMPILE__)
  using u32x4_v = uint32_t __attribute__((ext_vector_type(4)));
  const u32x4_v v = __builtin_nontemporal_load(reinterpret_cast<const u32x4_v*>(p));
  return make_uint4(v[0], v[1], v[2], v[3]);
#elif defined(__CUDA_ARCH__)
  return __ldcs(reinterpret_cast<const uint4*>(p));
#else
  return *reinterpret_cast<const uint4*>(p);
#endif
}

TS_DEVICE uint32_t octane_funnelshift_l(uint32_t hi, uint32_t lo, int shift) {
#if defined(__HIP_DEVICE_COMPILE__)
  return (shift == 0) ? hi : __builtin_amdgcn_alignbit(hi, lo, 32 - shift);
#else
  return __funnelshift_l(lo, hi, static_cast<unsigned>(shift));
#endif
}

// Branch-free 32-bit tile loader into per-warp LDS (max 42 uint32 words for bq <= 20, 1.3 KB/block for 8 warps!).
// Uses non-temporal loads to avoid evicting Infinity Cache (KV/dense weights/x_rot) on RDNA4.
TS_DEVICE void octane_load_tile_warp(const uint8_t* row_stream, int tk, int tile_words, int lane,
                                     uint32_t* s_tile) {
  const uint32_t* tile32 = reinterpret_cast<const uint32_t*>(row_stream + static_cast<size_t>(tk) * tile_words * 4u);
  if (lane == 0) {
    s_tile[0] = (tk > 0) ? octane_bswap32(octane_nt_u32(&tile32[-1])) : 0u;
  }
  if (lane < tile_words) {
    s_tile[lane + 1] = octane_bswap32(octane_nt_u32(&tile32[lane]));
  }
  if (lane + 32 < tile_words) {
    s_tile[lane + 33] = octane_bswap32(octane_nt_u32(&tile32[lane + 32]));
  }
  ts_wave_barrier();
}

// Zero-branch, zero-64-bit-shift 4-weight decoder from pre-swapped per-warp s_tile + LDS s_sval[4096]!
// All 4 weights (bq in 14..20 -> 12 + d3 <= 27 <= 32 bits) extract from a SINGLE 32-bit register `top32`!
TS_DEVICE void octane_decode4_from_stile(const uint32_t* s_tile, int bit_in_tile,
                                         const OctaneBqParams& p, const uint16_t* __restrict__ s_sval,
                                         uint16_t out_w[4]) {
  const int b_first = bit_in_tile + p.e0_m12 + 32;  // +32 skips s_tile[0] carry word -> always >= 20!
  const int wi = b_first >> 5;
  const int bo = b_first & 31;
  const uint32_t top32 = octane_funnelshift_l(s_tile[wi], s_tile[wi + 1], bo);
  out_w[0] = s_sval[(top32 >> 20) & 4095u];
  out_w[1] = s_sval[(top32 >> (20 - p.d1)) & 4095u];
  out_w[2] = s_sval[(top32 >> (20 - p.d2)) & 4095u];
  out_w[3] = s_sval[(top32 >> (20 - p.d3)) & 4095u];
}

// Fast 4-weight decoder reading from LDS-resident 8 KB state_val[4096] with precomputed SGPR offsets.
TS_DEVICE void octane_decode4_u16_fast(const uint8_t* stream, int row_stream_bytes, int bit_start,
                                       const OctaneBqParams& p, const uint16_t* __restrict__ s_sval,
                                       uint16_t out_w[4]) {
  const int b_first = bit_start + p.e0_m12;
  const int word_idx = b_first >> 5;
  if (b_first >= 0 && ((word_idx + 2) << 2) <= row_stream_bytes) {
    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(stream);
    const uint64_t hi = static_cast<uint64_t>(octane_bswap32(s32[word_idx]));
    const uint64_t lo = static_cast<uint64_t>(octane_bswap32(s32[word_idx + 1]));
    const uint64_t win = (hi << 32) | lo;
    const int sh0 = 52 - (b_first & 31);
    out_w[0] = s_sval[static_cast<uint32_t>(win >> sh0) & 4095u];
    out_w[1] = s_sval[static_cast<uint32_t>(win >> (sh0 - p.d1)) & 4095u];
    out_w[2] = s_sval[static_cast<uint32_t>(win >> (sh0 - p.d2)) & 4095u];
    out_w[3] = s_sval[static_cast<uint32_t>(win >> (sh0 - p.d3)) & 4095u];
  } else {
    out_w[0] = s_sval[octane_read_state(stream, bit_start + p.e0, 12, 4095u)];
    out_w[1] = s_sval[octane_read_state(stream, bit_start + p.e1, 12, 4095u)];
    out_w[2] = s_sval[octane_read_state(stream, bit_start + p.e2, 12, 4095u)];
    out_w[3] = s_sval[octane_read_state(stream, bit_start + p.e3, 12, 4095u)];
  }
}

// Sequential 32-bit nibble decoder for bq==16 (1 coalesced 128 B load/warp, 1 shfl, ZERO 64-bit shifts, ZERO hash!).
// Lane l owns row = l >> 1, cols = (l & 1) * 8 .. +7.
TS_DEVICE void octane_decode16_row_u16(const uint8_t* row_stream, int tk, int lane,
                                       const uint16_t* __restrict__ s_sval, uint16_t out_w[8]) {
  const uint32_t* tile32 = reinterpret_cast<const uint32_t*>(row_stream + (static_cast<size_t>(tk) << 7));
  const uint32_t w = octane_bswap32(octane_nt_u32(&tile32[lane]));
  const uint32_t wp = ts_shfl_up(w, 1u);
  const uint32_t carry = (lane == 0)
      ? ((tk > 0) ? static_cast<uint32_t>(octane_nt_u8(&row_stream[(tk << 7) - 1])) : 0u)
      : (wp & 0xFFu);
  out_w[2] = s_sval[w >> 20];
  out_w[3] = s_sval[(w >> 16) & 0xFFFu];
  out_w[4] = s_sval[(w >> 12) & 0xFFFu];
  out_w[5] = s_sval[(w >>  8) & 0xFFFu];
  out_w[6] = s_sval[(w >>  4) & 0xFFFu];
  out_w[7] = s_sval[ w        & 0xFFFu];
  out_w[0] = s_sval[((carry << 4) | (w >> 28)) & 0xFFFu];
  out_w[1] = s_sval[((carry & 0xFu) << 8) | (w >> 24)];
}

#if defined(TS_TILE_GFX12)
// Direct-to-WMMA-Operand decoder on gfx12 (ZERO s_w LDS, ZERO load_b, ZERO bank conflicts, ZERO 64-bit shifts!).
// On gfx12, lane l holds row r = l & 15, cols (l >> 4) * 8 .. +7.
TS_DEVICE tile::Operand octane_decode_tile_to_bfrag_gfx12(
    const uint8_t* row_stream, int row_stream_bytes, int tk, int bq, int step_bits,
    const OctaneBqParams& bp, int lane, const uint16_t* __restrict__ s_sval, uint32_t* s_tile) {
  tile::Operand b;
  if (bq == 16) {
    const uint32_t* tile32 = reinterpret_cast<const uint32_t*>(row_stream + (static_cast<size_t>(tk) << 7));
    const int word_idx = ((lane & 15) << 1) | (lane >> 4);
    const uint32_t w = octane_bswap32(octane_nt_u32(&tile32[word_idx]));
    const int src_lane = (lane >= 16) ? (lane - 16) : ((lane == 0) ? 0 : (lane + 15));
    const uint32_t wp = ts_shfl(w, src_lane);
    const uint32_t carry = (lane == 0)
        ? ((tk > 0) ? static_cast<uint32_t>(octane_nt_u8(&row_stream[(tk << 7) - 1])) : 0u)
        : (wp & 0xFFu);
    b[2] = static_cast<int16_t>(s_sval[w >> 20]);
    b[3] = static_cast<int16_t>(s_sval[(w >> 16) & 0xFFFu]);
    b[4] = static_cast<int16_t>(s_sval[(w >> 12) & 0xFFFu]);
    b[5] = static_cast<int16_t>(s_sval[(w >>  8) & 0xFFFu]);
    b[6] = static_cast<int16_t>(s_sval[(w >>  4) & 0xFFFu]);
    b[7] = static_cast<int16_t>(s_sval[ w        & 0xFFFu]);
    b[0] = static_cast<int16_t>(s_sval[((carry << 4) | (w >> 28)) & 0xFFFu]);
    b[1] = static_cast<int16_t>(s_sval[((carry & 0xFu) << 8) | (w >> 24)]);
  } else if (bq <= 20) {
    // 32-bit branch-free path via per-warp s_tile (1.15 global loads/lane, ZERO 64-bit shifts, ZERO branches!).
    octane_load_tile_warp(row_stream, tk, bq * 2, lane, s_tile);
    const int r = lane & 15;
    const int half = lane >> 4;
    const int g0 = (r << 2) | (half << 1);
    const int bit0 = g0 * bq;
    uint16_t w0[4], w1[4];
    octane_decode4_from_stile(s_tile, bit0, bp, s_sval, w0);
    octane_decode4_from_stile(s_tile, bit0 + bq, bp, s_sval, w1);
    b[0] = static_cast<int16_t>(w0[0]);
    b[1] = static_cast<int16_t>(w0[1]);
    b[2] = static_cast<int16_t>(w0[2]);
    b[3] = static_cast<int16_t>(w0[3]);
    b[4] = static_cast<int16_t>(w1[0]);
    b[5] = static_cast<int16_t>(w1[1]);
    b[6] = static_cast<int16_t>(w1[2]);
    b[7] = static_cast<int16_t>(w1[3]);
  } else {
    const int r = lane & 15;
    const int half = lane >> 4;
    const int g0 = (r << 2) | (half << 1);
    const int bs0 = tk * step_bits + g0 * bq;
    uint16_t w0[4], w1[4];
    octane_decode4_u16_fast(row_stream, row_stream_bytes, bs0, bp, s_sval, w0);
    octane_decode4_u16_fast(row_stream, row_stream_bytes, bs0 + bq, bp, s_sval, w1);
    b[0] = static_cast<int16_t>(w0[0]);
    b[1] = static_cast<int16_t>(w0[1]);
    b[2] = static_cast<int16_t>(w0[2]);
    b[3] = static_cast<int16_t>(w0[3]);
    b[4] = static_cast<int16_t>(w1[0]);
    b[5] = static_cast<int16_t>(w1[1]);
    b[6] = static_cast<int16_t>(w1[2]);
    b[7] = static_cast<int16_t>(w1[3]);
  }
  return b;
}
#endif

#if defined(TS_TILE_GFX11)
// Direct-to-WMMA-Operand decoder on gfx11 (ZERO s_w LDS, ZERO load_b, ZERO __syncthreads()!).
// Each lane l decodes 8 BF16 weights for row = l & 15, cols = (l >> 4) * 8 .. +7,
// packs them into 4 uint32_t registers, and uses only 4 ts_shfl_xor(..., 16) ops (half the
// ds_bpermute_b32 traffic vs 8 ts_shfl) to assemble tile::Operand (short16): lane l receives
// all 16 K elements (0..15) of row (l & 15).
TS_DEVICE tile::Operand octane_decode_tile_to_bfrag_gfx11(
    const uint8_t* row_stream, int row_stream_bytes, int tk, int bq, int step_bits,
    const OctaneBqParams& bp, int lane, const uint16_t* __restrict__ s_sval, uint32_t* s_tile) {
  uint16_t w[8];
  if (bq == 16) {
    const uint32_t* tile32 = reinterpret_cast<const uint32_t*>(row_stream + (static_cast<size_t>(tk) << 7));
    const int word_idx = ((lane & 15) << 1) | (lane >> 4);
    const uint32_t word = octane_bswap32(octane_nt_u32(&tile32[word_idx]));
    const int src_lane = (lane >= 16) ? (lane - 16) : ((lane == 0) ? 0 : (lane + 15));
    const uint32_t wp = ts_shfl(word, src_lane);
    const uint32_t carry = (lane == 0)
        ? ((tk > 0) ? static_cast<uint32_t>(octane_nt_u8(&row_stream[(tk << 7) - 1])) : 0u)
        : (wp & 0xFFu);
    w[2] = s_sval[word >> 20];
    w[3] = s_sval[(word >> 16) & 0xFFFu];
    w[4] = s_sval[(word >> 12) & 0xFFFu];
    w[5] = s_sval[(word >>  8) & 0xFFFu];
    w[6] = s_sval[(word >>  4) & 0xFFFu];
    w[7] = s_sval[ word        & 0xFFFu];
    w[0] = s_sval[((carry << 4) | (word >> 28)) & 0xFFFu];
    w[1] = s_sval[((carry & 0xFu) << 8) | (word >> 24)];
  } else if (bq <= 20) {
    octane_load_tile_warp(row_stream, tk, bq * 2, lane, s_tile);
    const int g0 = ((lane & 15) << 2) | ((lane >> 4) << 1);
    const int bit0 = g0 * bq;
    octane_decode4_from_stile(s_tile, bit0, bp, s_sval, w);
    octane_decode4_from_stile(s_tile, bit0 + bq, bp, s_sval, w + 4);
  } else {
    const int g0 = ((lane & 15) << 2) | ((lane >> 4) << 1);
    const int bs0 = tk * step_bits + g0 * bq;
    octane_decode4_u16_fast(row_stream, row_stream_bytes, bs0, bp, s_sval, w);
    octane_decode4_u16_fast(row_stream, row_stream_bytes, bs0 + bq, bp, s_sval, w + 4);
  }
  const uint32_t p0 = static_cast<uint32_t>(w[0]) | (static_cast<uint32_t>(w[1]) << 16);
  const uint32_t p1 = static_cast<uint32_t>(w[2]) | (static_cast<uint32_t>(w[3]) << 16);
  const uint32_t p2 = static_cast<uint32_t>(w[4]) | (static_cast<uint32_t>(w[5]) << 16);
  const uint32_t p3 = static_cast<uint32_t>(w[6]) | (static_cast<uint32_t>(w[7]) << 16);
  const uint32_t q0 = ts_shfl_xor(p0, 16);
  const uint32_t q1 = ts_shfl_xor(p1, 16);
  const uint32_t q2 = ts_shfl_xor(p2, 16);
  const uint32_t q3 = ts_shfl_xor(p3, 16);
  const bool hi_half = (lane >= 16);
  union {
    uint32_t u[8];
    tile::Operand op;
  } out;
  out.u[0] = hi_half ? q0 : p0;
  out.u[1] = hi_half ? q1 : p1;
  out.u[2] = hi_half ? q2 : p2;
  out.u[3] = hi_half ? q3 : p3;
  out.u[4] = hi_half ? p0 : q0;
  out.u[5] = hi_half ? p1 : q1;
  out.u[6] = hi_half ? p2 : q2;
  out.u[7] = hi_half ? p3 : q3;
  return out.op;
}
#endif

// Ultra-fast direct 12-bit state LUT4096 decoder (fallback for generic paths).
TS_DEVICE void octane_decode4_u16(const uint8_t* stream, int row_stream_bytes, int bit_start, int bq,
                                  const uint16_t* __restrict__ lut4096, uint16_t out_w[4]) {
  const OctaneBqParams p = make_bq_params(bq);
  octane_decode4_u16_fast(stream, row_stream_bytes, bit_start, p, lut4096, out_w);
}

// Ultra-fast hybrid warp-shuffle + in-register radix-8 WHT!
// Wave 19b: For n_blk in {512, 1024, 2048} with bdim == 256, executes ALL 9..11 stages in registers
// with only TWO __syncthreads() barriers (down from 7) and 2 LDS passes (down from 13)!
TS_DEVICE void wht_radix8_inplace(float v[8]) {
  // Stage 0 (stride 1): (0,1), (2,3), (4,5), (6,7)
  float a0 = v[0] + v[1], a1 = v[0] - v[1];
  float a2 = v[2] + v[3], a3 = v[2] - v[3];
  float a4 = v[4] + v[5], a5 = v[4] - v[5];
  float a6 = v[6] + v[7], a7 = v[6] - v[7];
  // Stage 1 (stride 2): (0,2), (1,3), (4,6), (5,7)
  float b0 = a0 + a2, b2 = a0 - a2;
  float b1 = a1 + a3, b3 = a1 - a3;
  float b4 = a4 + a6, b6 = a4 - a6;
  float b5 = a5 + a7, b7 = a5 - a7;
  // Stage 2 (stride 4): (0,4), (1,5), (2,6), (3,7)
  v[0] = b0 + b4; v[4] = b0 - b4;
  v[1] = b1 + b5; v[5] = b1 - b5;
  v[2] = b2 + b6; v[6] = b2 - b6;
  v[3] = b3 + b7; v[7] = b3 - b7;
}

TS_DEVICE void wht_shared_inplace(float* s_buf, int n_blk, int tid, int bdim) {
  const int lane = tid & 31;
#if TS_WARP_SIZE == 32
  if (bdim == 256 && n_blk == 2048) {
    float v[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float x = s_buf[(k << 8) + tid];
#pragma unroll
      for (int h = 1; h < 32; h <<= 1) {
        const float p = ts_shfl_xor(x, h);
        x = (lane & h) ? (p - x) : (x + p);
      }
      v[k] = x;
    }
    wht_radix8_inplace(v);  // Stages 8, 9, 10 in registers!
#pragma unroll
    for (int k = 0; k < 8; ++k) s_buf[(k << 8) + tid] = v[k];
    __syncthreads();
    const int base = ((tid >> 5) << 8) + lane;
#pragma unroll
    for (int w = 0; w < 8; ++w) v[w] = s_buf[base + (w << 5)];
    wht_radix8_inplace(v);  // Stages 5, 6, 7 in registers!
#pragma unroll
    for (int w = 0; w < 8; ++w) s_buf[base + (w << 5)] = v[w];
    __syncthreads();
    return;
  }
  if (bdim == 256 && n_blk == 1024) {
    float v[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float x = s_buf[(k << 8) + tid];
#pragma unroll
      for (int h = 1; h < 32; h <<= 1) {
        const float p = ts_shfl_xor(x, h);
        x = (lane & h) ? (p - x) : (x + p);
      }
      v[k] = x;
    }
    // Stages 8, 9 (radix-4) in registers!
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    s_buf[(0 << 8) + tid] = a0 + a2;
    s_buf[(1 << 8) + tid] = a1 + a3;
    s_buf[(2 << 8) + tid] = a0 - a2;
    s_buf[(3 << 8) + tid] = a1 - a3;
    __syncthreads();
    if (tid < 128) {
      const int base = ((tid >> 5) << 8) + lane;
      float u[8];
#pragma unroll
      for (int w = 0; w < 8; ++w) u[w] = s_buf[base + (w << 5)];
      wht_radix8_inplace(u);  // Stages 5, 6, 7 in registers!
#pragma unroll
      for (int w = 0; w < 8; ++w) s_buf[base + (w << 5)] = u[w];
    }
    __syncthreads();
    return;
  }
  if (bdim == 256 && n_blk == 512) {
    float v0 = s_buf[tid];
    float v1 = s_buf[256 + tid];
#pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
      const float p0 = ts_shfl_xor(v0, h);
      v0 = (lane & h) ? (p0 - v0) : (v0 + p0);
      const float p1 = ts_shfl_xor(v1, h);
      v1 = (lane & h) ? (p1 - v1) : (v1 + p1);
    }
    // Stage 8 (radix-2) in registers!
    s_buf[tid] = v0 + v1;
    s_buf[256 + tid] = v0 - v1;
    __syncthreads();
    if (tid < 64) {
      const int base = ((tid >> 5) << 8) + lane;
      float u[8];
#pragma unroll
      for (int w = 0; w < 8; ++w) u[w] = s_buf[base + (w << 5)];
      wht_radix8_inplace(u);  // Stages 5, 6, 7 in registers!
#pragma unroll
      for (int w = 0; w < 8; ++w) s_buf[base + (w << 5)] = u[w];
    }
    __syncthreads();
    return;
  }
#endif
  // Stages 0..4 (32-element sub-WHTs) in registers!
  for (int base = tid; base < n_blk; base += bdim) {
    float v = s_buf[base];
#pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
      if (h < n_blk) {
        const float partner = ts_shfl_xor(v, h);
        v = (lane & h) ? (partner - v) : (v + partner);
      }
    }
    s_buf[base] = v;
  }
  __syncthreads();

  // Remaining stages s >= 5 (h = 32, 64, ..., n_blk/2) in shared memory.
  const int half_n = n_blk >> 1;
  for (int s = 5; (1 << s) < n_blk; ++s) {
    const int h = 1 << s;
    const int mask = h - 1;
    for (int idx = tid; idx < half_n; idx += bdim) {
      const int g = idx >> s;
      const int j = idx & mask;
      const int p = (g << (s + 1)) | j;
      const float u = s_buf[p];
      const float v = s_buf[p + h];
      s_buf[p] = u + v;
      s_buf[p + h] = u - v;
    }
    __syncthreads();
  }
}

// Fast 16-lane wave32 butterfly reduction (ZERO shared memory, ZERO __syncthreads()!).
TS_DEVICE float reduce_16_lanes(float v) {
  v += ts_shfl_xor(v, 8);
  v += ts_shfl_xor(v, 4);
  v += ts_shfl_xor(v, 2);
  v += ts_shfl_xor(v, 1);
  return v;
}

// ---- Dense E = 1 kernels ----

__global__ void octane_wht_in_bf16_to_f32_kernel(
    const uint16_t* __restrict__ x, int ldx,
    float* __restrict__ out, int ld_out,
    int tokens, int N, const OctaneExpertMeta* __restrict__ meta) {
  const int tok = static_cast<int>(blockIdx.y);
  if (tok >= tokens) return;
  const uint64_t seed = meta->seed_in;
  const int n_blk = static_cast<int>(pow2_div(static_cast<uint32_t>(N)));
  const int base = static_cast<int>(blockIdx.x) * n_blk;
  if (base >= N) return;

  extern __shared__ float s_buf[];
  const int tid = static_cast<int>(threadIdx.x);
  const int bdim = static_cast<int>(blockDim.x);

  const uint16_t* x_row = x + static_cast<size_t>(tok) * ldx + base;
  float* o_row = out + static_cast<size_t>(tok) * ld_out + base;

  if (seed == 0ULL || n_blk < 16) {
    for (int i = tid; i < n_blk; i += bdim) o_row[i] = dev::from_bf16(x_row[i]);
    return;
  }
  for (int i = tid; i < n_blk; i += bdim) {
    s_buf[i] = dev::from_bf16(x_row[i]) * rademacher_sign(seed, static_cast<uint32_t>(base + i));
  }
  __syncthreads();
  wht_shared_inplace(s_buf, n_blk, tid, bdim);
  const float inv_sqrt = rsqrtf(static_cast<float>(n_blk));
  for (int i = tid; i < n_blk; i += bdim) o_row[i] = s_buf[i] * inv_sqrt;
}

__global__ void octane_wht_in_bf16_to_bf16_kernel(
    const uint16_t* __restrict__ x, int ldx,
    uint16_t* __restrict__ out, int ld_out,
    int tokens, int N, const OctaneExpertMeta* __restrict__ meta) {
  const int tok = static_cast<int>(blockIdx.y);
  if (tok >= tokens) return;
  const uint64_t seed = meta->seed_in;
  const int n_blk = static_cast<int>(pow2_div(static_cast<uint32_t>(N)));
  const int base = static_cast<int>(blockIdx.x) * n_blk;
  if (base >= N) return;

  extern __shared__ float s_buf[];
  const int tid = static_cast<int>(threadIdx.x);
  const int bdim = static_cast<int>(blockDim.x);

  const uint16_t* x_row = x + static_cast<size_t>(tok) * ldx + base;
  uint16_t* o_row = out + static_cast<size_t>(tok) * ld_out + base;

  if (seed == 0ULL || n_blk < 16) {
    for (int i = tid; i < n_blk; i += bdim) o_row[i] = x_row[i];
    return;
  }
  for (int i = tid; i < n_blk; i += bdim) {
    s_buf[i] = dev::from_bf16(x_row[i]) * rademacher_sign(seed, static_cast<uint32_t>(base + i));
  }
  __syncthreads();
  wht_shared_inplace(s_buf, n_blk, tid, bdim);
  const float inv_sqrt = rsqrtf(static_cast<float>(n_blk));
  for (int i = tid; i < n_blk; i += bdim) {
    o_row[i] = static_cast<uint16_t>(dev::to_bf16(s_buf[i] * inv_sqrt));
  }
}

__global__ void octane_wht_out_f32_kernel(
    const float* __restrict__ y_rot, int ld_in,
    void* __restrict__ y, DType y_type, int ldy,
    const void* __restrict__ residual, int ld_res,
    int tokens, int M, const OctaneExpertMeta* __restrict__ meta) {
  const int tok = static_cast<int>(blockIdx.y);
  if (tok >= tokens) return;
  const uint64_t seed = meta->seed_out;
  const int n_blk = static_cast<int>(pow2_div(static_cast<uint32_t>(M)));
  const int base = static_cast<int>(blockIdx.x) * n_blk;
  if (base >= M) return;

  extern __shared__ float s_buf[];
  const int tid = static_cast<int>(threadIdx.x);
  const int bdim = static_cast<int>(blockDim.x);

  const float* in_row = y_rot + static_cast<size_t>(tok) * ld_in + base;
  const size_t out_off = static_cast<size_t>(tok) * ldy + base;
  const size_t res_off = residual ? (static_cast<size_t>(tok) * ld_res + base) : 0u;

  if (seed == 0ULL || n_blk < 16) {
    for (int i = tid; i < n_blk; i += bdim) {
      float v = in_row[i];
      if (residual) v += dev::load_elem(y_type, residual, res_off + i);
      dev::store_elem(y_type, y, out_off + i, v);
    }
    return;
  }
  for (int i = tid; i < n_blk; i += bdim) s_buf[i] = in_row[i];
  __syncthreads();
  wht_shared_inplace(s_buf, n_blk, tid, bdim);
  const float inv_sqrt = rsqrtf(static_cast<float>(n_blk));
  for (int i = tid; i < n_blk; i += bdim) {
    float v = s_buf[i] * inv_sqrt * rademacher_sign(seed, static_cast<uint32_t>(base + i));
    if (residual) v += dev::load_elem(y_type, residual, res_off + i);
    dev::store_elem(y_type, y, out_off + i, v);
  }
}

template <int kMaxB>
__global__ void TS_LAUNCH_BOUNDS(256) octane_gemv_rot_kernel(
    const uint8_t* __restrict__ w_bits,
    const OctaneExpertMeta* __restrict__ meta,
    const float* __restrict__ lut1024,
    const float* __restrict__ x_rot, int ld_x,
    float* __restrict__ y_rot, int ld_y,
    int M, int K, int tokens) {
  const int tid = static_cast<int>(threadIdx.x);
  const int tm = static_cast<int>(blockIdx.x);
  const int dr = tid >> 4;
  const int dc = tid & 15;
  const int row = tm * 16 + dr;
  if (row >= M) return;

  const OctaneExpertMeta m = *meta;
  const float scale = f16_bits_to_f32(m.scale_f16);
  const int bq = static_cast<int>(m.bpw_quarters);
  const int L = static_cast<int>(m.state_bits);
  const uint32_t state_mask = (1u << L) - 1u;
  const int n_tiles_k = K >> 4;
  const int step_bits = 64 * bq;
  const size_t tile_bytes = static_cast<size_t>(bq) * 8u;
  const uint8_t* row_stream = w_bits + m.bit_offset_bytes + static_cast<size_t>(tm) * n_tiles_k * tile_bytes;

  float acc[kMaxB];
  for (int b = 0; b < kMaxB; ++b) acc[b] = 0.0f;

  if (scale != 0.0f) {
    int bit_end = octane_bit_end(0, (dr << 4) | dc, bq);
    for (int tk = 0; tk < n_tiles_k; ++tk) {
      const uint32_t st = octane_read_state(row_stream, bit_end, L, state_mask);
      const float wv = lut1024[hash_state_1024(st)];
      const int col = (tk << 4) | dc;
      for (int b = 0; b < tokens; ++b) {
        acc[b] = fmaf(wv, x_rot[static_cast<size_t>(b) * ld_x + col], acc[b]);
      }
      bit_end += step_bits;
    }
  }

  for (int b = 0; b < tokens; ++b) {
    const float sum = reduce_16_lanes(acc[b]);
    if (dc == 0) y_rot[static_cast<size_t>(b) * ld_y + row] = sum * scale;
  }
}

__global__ void TS_LAUNCH_BOUNDS(256) octane_dequant_rot_bf16_kernel(
    const uint8_t* __restrict__ w_bits,
    const OctaneExpertMeta* __restrict__ meta,
    const float* __restrict__ lut1024,
    uint16_t* __restrict__ w_bf16,
    int M, int K) {
  const int tid = static_cast<int>(threadIdx.x);
  const int tm = static_cast<int>(blockIdx.x);
  const int tk = static_cast<int>(blockIdx.y);
  const int dr = tid >> 4;
  const int dc = tid & 15;
  const int row = tm * 16 + dr;
  const int col = tk * 16 + dc;
  if (row >= M || col >= K) return;

  const OctaneExpertMeta m = *meta;
  const float scale = f16_bits_to_f32(m.scale_f16);
  if (scale == 0.0f) {
    w_bf16[static_cast<size_t>(row) * K + col] = 0u;
    return;
  }
  const int bq = static_cast<int>(m.bpw_quarters);
  const int L = static_cast<int>(m.state_bits);
  const uint32_t state_mask = (1u << L) - 1u;
  const int n_tiles_k = K >> 4;
  const size_t tile_bytes = static_cast<size_t>(bq) * 8u;
  const uint8_t* row_stream = w_bits + m.bit_offset_bytes + static_cast<size_t>(tm) * n_tiles_k * tile_bytes;

  const int bit_end = octane_bit_end(tk, tid, bq);
  const uint32_t st = octane_read_state(row_stream, bit_end, L, state_mask);
  const float wv = scale * lut1024[hash_state_1024(st)];
  w_bf16[static_cast<size_t>(row) * K + col] = static_cast<uint16_t>(dev::to_bf16(wv));
}

__global__ void octane_swiglu_fuse_kernel(
    const float* __restrict__ gate, const float* __restrict__ up,
    uint16_t* __restrict__ out, int ldy, int tokens, int N) {
  const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  const int total = tokens * N;
  if (idx >= total) return;
  const int tok = idx / N;
  const int col = idx % N;
  const float v = dev::silu(gate[idx]) * up[idx];
  out[static_cast<size_t>(tok) * ldy + col] = static_cast<uint16_t>(dev::to_bf16(v));
}

// ---- MoE E >= 1 Decode Kernels (tokens <= 8, graph-captured, zero-sync, shuffle-reduced) ----

// WHT_in for MoE decode: writes FP16 (half) x_rot so decode GEMV uses 2x-throughput v_dot2_f32_f16!
// Wave 18: supports precomputed 1-bit neg_in sign masks AND optional fused 32-lane ballot dedup (kills 1 launch/layer!).
__global__ void octane_moe_wht_in_slot_f16_kernel(
    const uint16_t* __restrict__ x, int ldx,
    const int32_t* __restrict__ topk_ids,
    const OctaneExpertMeta* __restrict__ metas,
    uint16_t* __restrict__ x_rot_f16,
    int tokens, int top_k, int K, int is_down,
    const uint32_t* __restrict__ neg_in = nullptr,
    int32_t* __restrict__ u_expert = nullptr,
    uint64_t* __restrict__ u_mask = nullptr,
    int32_t* __restrict__ u_num = nullptr) {
  const int slot = static_cast<int>(blockIdx.y);
  const int total_slots = tokens * top_k;
  if (slot >= total_slots) return;
  const int tid = static_cast<int>(threadIdx.x);
  if (u_expert != nullptr && blockIdx.x == 0 && slot == 0 && tid < 32) {
    if (total_slots <= 32) {
      const int my_e = (tid < total_slots) ? topk_ids[tid] : -1;
      int n = 0;
      for (int s = 0; s < total_slots; ++s) {
        const int ed = ts_shfl(my_e, s);
        const uint32_t mask = ts_ballot(my_e == ed);
        if (ed >= 0 && ((mask & ((1u << s) - 1u)) == 0u)) {
          if (tid == 0) {
            u_expert[n] = ed;
            u_mask[n] = static_cast<uint64_t>(mask);
          }
          ++n;
        }
      }
      if (tid == 0) u_num[0] = n;
    } else {
      const int e_lo = topk_ids[tid];
      const int e_hi = (tid + 32 < total_slots) ? topk_ids[tid + 32] : -1;
      int n = 0;
      for (int s = 0; s < total_slots; ++s) {
        const int ed = (s < 32) ? ts_shfl(e_lo, s) : ts_shfl(e_hi, s - 32);
        const uint32_t m_lo = ts_ballot(e_lo == ed);
        const uint32_t m_hi = ts_ballot(e_hi == ed);
        const uint64_t mask = static_cast<uint64_t>(m_lo) | (static_cast<uint64_t>(m_hi) << 32);
        if (ed >= 0 && ((mask & ((1ULL << s) - 1ULL)) == 0ULL)) {
          if (tid == 0) {
            u_expert[n] = ed;
            u_mask[n] = mask;
          }
          ++n;
        }
      }
      if (tid == 0) u_num[0] = n;
    }
  }
  const int e = topk_ids[slot];
  const uint64_t seed = metas[e].seed_in;
  const int n_blk = static_cast<int>(pow2_div(static_cast<uint32_t>(K)));
  const int base = static_cast<int>(blockIdx.x) * n_blk;
  if (base >= K) return;

  extern __shared__ float s_buf[];
  const int bdim = static_cast<int>(blockDim.x);
  const uint16_t* x_row = is_down
      ? (x + static_cast<size_t>(slot) * K + base)
      : (x + static_cast<size_t>(slot / top_k) * ldx + base);
  uint16_t* o_row = x_rot_f16 + static_cast<size_t>(slot) * K + base;

  if (seed == 0ULL || n_blk < 16) {
    for (int i = tid; i < n_blk; i += bdim) {
      o_row[i] = ts_bit_cast<uint16_t>(ts_float_to_half(dev::from_bf16(x_row[i])));
    }
    return;
  }
  if (neg_in != nullptr) {
    const uint32_t* nm = neg_in + static_cast<size_t>(e) * (K >> 5);
#if TS_WARP_SIZE == 32
    if (bdim == 256 && n_blk == 2048) {
      // 1-barrier fused BF16 load + neg_in + WHT-2048 + FP16 store (eliminates 2 barriers + 3 LDS passes).
      const int lane = tid & 31;
      const int warp = tid >> 5;
      const int nm_base = base >> 5;
      float v[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        v[k] = apply_neg_bit(dev::from_bf16(x_row[(k << 8) + tid]), nm[nm_base + (k << 3) + warp], lane);
      }
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        float val = v[k];
#pragma unroll
        for (int h = 1; h < 32; h <<= 1) {
          const float p = ts_shfl_xor(val, h);
          val = (lane & h) ? (p - val) : (val + p);
        }
        v[k] = val;
      }
      wht_radix8_inplace(v);
#pragma unroll
      for (int k = 0; k < 8; ++k) s_buf[(k << 8) + tid] = v[k];
      __syncthreads();
      const int wbase = (warp << 8) + lane;
#pragma unroll
      for (int w = 0; w < 8; ++w) v[w] = s_buf[wbase + (w << 5)];
      wht_radix8_inplace(v);
      constexpr float inv_sqrt_2048 = 0.02209708691207961f;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        o_row[wbase + (w << 5)] = ts_bit_cast<uint16_t>(ts_float_to_half(v[w] * inv_sqrt_2048));
      }
      return;
    }
#endif
    for (int i = tid; i < n_blk; i += bdim) {
      const int idx = base + i;
      s_buf[i] = apply_neg_bit(dev::from_bf16(x_row[i]), nm[idx >> 5], idx & 31);
    }
  } else {
    for (int i = tid; i < n_blk; i += bdim) {
      s_buf[i] = dev::from_bf16(x_row[i]) * rademacher_sign(seed, static_cast<uint32_t>(base + i));
    }
  }
  __syncthreads();
  wht_shared_inplace(s_buf, n_blk, tid, bdim);
  const float inv_sqrt = rsqrtf(static_cast<float>(n_blk));
  for (int i = tid; i < n_blk; i += bdim) {
    o_row[i] = ts_bit_cast<uint16_t>(ts_float_to_half(s_buf[i] * inv_sqrt));
  }
}

// Wave 10/36/37 RDNA4 Decode GEMV: LDS state_val[4096] + LDS x_rot staging + bq==16 register-shuffle carry
// + bq<16 register-shuffle + software-pipelined global loads + templated K-split (kRowsPerBlock x kKWarps = 8 warps)
// + v_dot2_f32_f16!
template <int kRowsPerBlock, int kKWarps, int kXVec4Cap = 256>
__global__ void TS_LAUNCH_BOUNDS(256) octane_moe_gemv_lds_kernel(
    const uint8_t* __restrict__ w_bits,
    const OctaneExpertMeta* __restrict__ metas,
    const uint16_t* __restrict__ lut4096_f16,
    const int32_t* __restrict__ topk_ids,
    const uint16_t* __restrict__ x_rot_f16,
    float* __restrict__ y_rot,
    int total_slots, int M, int K) {
  static_assert(kRowsPerBlock * kKWarps == 8, "kRowsPerBlock * kKWarps must equal 8 warps");
  static_assert(kXVec4Cap >= 0 && kXVec4Cap <= 256, "kXVec4Cap must be in [0, 256]");
  const int slot = static_cast<int>(blockIdx.y);
  if (slot >= total_slots) return;
  const int tm_base = static_cast<int>(blockIdx.x) * kRowsPerBlock;
  if (tm_base * 16 >= M) return;

  __shared__ uint16_t s_sval[4096];                     // 8 KB: LDS state_val table
  __shared__ uint4 s_x[kXVec4Cap > 0 ? kXVec4Cap : 1];  // up to 4 KB: staged x_rot_f16[slot, 0..K-1]
  __shared__ uint32_t s_tile[8][42];                    // 1.3 KB: per-warp pre-swapped tile words
  __shared__ float s_red[kKWarps > 1 ? kRowsPerBlock : 1][kKWarps > 1 ? kKWarps : 1][kKWarps > 1 ? 16 : 1];

  const int tid = static_cast<int>(threadIdx.x);
  const int e = topk_ids[slot];
  const OctaneExpertMeta m = metas[e];
  const float scale = f16_bits_to_f32(m.scale_f16);

  if (scale == 0.0f) {
    if (tid < kRowsPerBlock * 16) {
      const int row = tm_base * 16 + tid;
      if (row < M) y_rot[static_cast<size_t>(slot) * M + row] = 0.0f;
    }
    return;
  }

  const uint4* lut_v4 = reinterpret_cast<const uint4*>(lut4096_f16);
  uint4* sval_v4 = reinterpret_cast<uint4*>(s_sval);
  sval_v4[tid] = lut_v4[tid];
  sval_v4[tid + 256] = lut_v4[tid + 256];
  const uint4* xr_v4 = reinterpret_cast<const uint4*>(x_rot_f16 + static_cast<size_t>(slot) * K);
  const int n_xvec4 = K >> 3;
  const bool stage_x = (kXVec4Cap > 0) && (n_xvec4 <= kXVec4Cap) && ((K & 7) == 0);
  if (stage_x && tid < n_xvec4) {
    s_x[tid] = xr_v4[tid];
  }
  __syncthreads();

  auto read_lut = [&](uint32_t idx) -> uint32_t {
    return static_cast<uint32_t>(s_sval[idx]);
  };
  const uint16_t* lut_tbl = s_sval;

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tr_local = warp / kKWarps;
  const int kw = warp % kKWarps;
  const int tm = tm_base + tr_local;

  float acc = 0.0f;
  if (tm * 16 < M) {
    const int bq = static_cast<int>(m.bpw_quarters);
    const int n_tiles_k = K >> 4;
    const int kt_per_warp = (n_tiles_k + kKWarps - 1) / kKWarps;
    const int kt0 = kw * kt_per_warp;
    const int kt1 = (kt0 + kt_per_warp < n_tiles_k) ? (kt0 + kt_per_warp) : n_tiles_k;
    const size_t tile_bytes = static_cast<size_t>(bq) * 8u;
    const int row_stream_bytes = static_cast<int>(static_cast<size_t>(n_tiles_k) * tile_bytes);
    const uint8_t* row_stream = w_bits + m.bit_offset_bytes + static_cast<size_t>(tm) * row_stream_bytes;
    const int row = lane >> 1;
    const int half = lane & 1;

    if (kt0 < kt1) {
      if (bq == 16) {
        const size_t off0 = static_cast<size_t>(kt0) << 7;
        uint32_t w_cur = octane_nt_u32(&reinterpret_cast<const uint32_t*>(row_stream + off0)[lane]);
        uint32_t c_cur = (lane == 0 && kt0 > 0) ? static_cast<uint32_t>(octane_nt_u8(&row_stream[off0 - 1])) : 0u;
        const int src_lane = (lane + 31) & 31;
        for (int tk = kt0; tk < kt1; ++tk) {
          uint32_t w_nxt = 0u;
          if (tk + 1 < kt1) {
            const size_t nxt_off = static_cast<size_t>(tk + 1) << 7;
            w_nxt = octane_nt_u32(&reinterpret_cast<const uint32_t*>(row_stream + nxt_off)[lane]);
          }
          const uint32_t w = octane_bswap32(w_cur);
          const uint32_t wp = ts_shfl(w, src_lane);
          const uint32_t carry = (lane == 0) ? c_cur : (wp & 0xFFu);
          c_cur = wp & 0xFFu;
          const uint32_t w2 = read_lut(w >> 20);
          const uint32_t w3 = read_lut((w >> 16) & 0xFFFu);
          const uint32_t w4 = read_lut((w >> 12) & 0xFFFu);
          const uint32_t w5 = read_lut((w >>  8) & 0xFFFu);
          const uint32_t w6 = read_lut((w >>  4) & 0xFFFu);
          const uint32_t w7 = read_lut( w        & 0xFFFu);
          const uint32_t w0 = read_lut(((carry << 4) | (w >> 28)) & 0xFFFu);
          const uint32_t w1 = read_lut(((carry & 0xFu) << 8) | (w >> 24));
          const int xoff = (tk << 1) | half;
          const uint4 xv = stage_x ? s_x[xoff] : xr_v4[xoff];
          acc = ts_fdot2(ts_bit_cast<ts_half2_v>(w0 | (w1 << 16)), ts_bit_cast<ts_half2_v>(xv.x), acc);
          acc = ts_fdot2(ts_bit_cast<ts_half2_v>(w2 | (w3 << 16)), ts_bit_cast<ts_half2_v>(xv.y), acc);
          acc = ts_fdot2(ts_bit_cast<ts_half2_v>(w4 | (w5 << 16)), ts_bit_cast<ts_half2_v>(xv.z), acc);
          acc = ts_fdot2(ts_bit_cast<ts_half2_v>(w6 | (w7 << 16)), ts_bit_cast<ts_half2_v>(xv.w), acc);
          w_cur = w_nxt;
        }
      } else if (bq < 16) {
        const OctaneBqParams bp = make_bq_params(bq);
        const int g0 = (row << 2) | (half << 1);
        const int bf0 = g0 * bq + bp.e0_m12 + 32;
        const int bf1 = bf0 + bq;
        const int wi0 = bf0 >> 5, bo0 = bf0 & 31;
        const int wi1 = bf1 >> 5, bo1 = bf1 & 31;
        const int sh1 = 20 - bp.d1, sh2 = 20 - bp.d2, sh3 = 20 - bp.d3;
        const int tile_words = bq * 2;
        auto load_shfl_raw = [&](int tk) -> uint32_t {
          const uint32_t* tile32 = reinterpret_cast<const uint32_t*>(
              row_stream + static_cast<size_t>(tk) * static_cast<size_t>(tile_words) * 4u);
          if (lane == 0) {
            return (tk > 0) ? octane_nt_u32(&tile32[-1]) : 0u;
          }
          return (lane <= tile_words) ? octane_nt_u32(&tile32[lane - 1]) : 0u;
        };
        uint32_t w_cur = load_shfl_raw(kt0);
        for (int tk = kt0; tk < kt1; ++tk) {
          const uint32_t w_nxt = (tk + 1 < kt1) ? load_shfl_raw(tk + 1) : 0u;
          const uint32_t w_shfl = octane_bswap32(w_cur);
          const uint32_t top0 = octane_funnelshift_l(ts_shfl(w_shfl, wi0), ts_shfl(w_shfl, wi0 + 1), bo0);
          const uint32_t top1 = octane_funnelshift_l(ts_shfl(w_shfl, wi1), ts_shfl(w_shfl, wi1 + 1), bo1);
          const uint32_t w0 = read_lut((top0 >> 20) & 4095u);
          const uint32_t w1 = read_lut((top0 >> sh1) & 4095u);
          const uint32_t w2 = read_lut((top0 >> sh2) & 4095u);
          const uint32_t w3 = read_lut((top0 >> sh3) & 4095u);
          const uint32_t w4 = read_lut((top1 >> 20) & 4095u);
          const uint32_t w5 = read_lut((top1 >> sh1) & 4095u);
          const uint32_t w6 = read_lut((top1 >> sh2) & 4095u);
          const uint32_t w7 = read_lut((top1 >> sh3) & 4095u);
          const int xoff = (tk << 1) | half;
          const uint4 xv = stage_x ? s_x[xoff] : xr_v4[xoff];
          acc = ts_fdot2(ts_bit_cast<ts_half2_v>(w0 | (w1 << 16)), ts_bit_cast<ts_half2_v>(xv.x), acc);
          acc = ts_fdot2(ts_bit_cast<ts_half2_v>(w2 | (w3 << 16)), ts_bit_cast<ts_half2_v>(xv.y), acc);
          acc = ts_fdot2(ts_bit_cast<ts_half2_v>(w4 | (w5 << 16)), ts_bit_cast<ts_half2_v>(xv.z), acc);
          acc = ts_fdot2(ts_bit_cast<ts_half2_v>(w6 | (w7 << 16)), ts_bit_cast<ts_half2_v>(xv.w), acc);
          w_cur = w_nxt;
        }
      } else if (bq <= 20) {
        const OctaneBqParams bp = make_bq_params(bq);
        const int g0 = (row << 2) | (half << 1);
        const int bit0 = g0 * bq;
        const int tile_words = bq * 2;
        uint32_t* wt = s_tile[warp];
        auto load_stile_raw = [&](int tk, uint32_t& tw_c, uint32_t& tw0, uint32_t& tw1) {
          const uint32_t* tile32 = reinterpret_cast<const uint32_t*>(
              row_stream + static_cast<size_t>(tk) * static_cast<size_t>(tile_words) * 4u);
          tw_c = (lane == 0 && tk > 0) ? octane_nt_u32(&tile32[-1]) : 0u;
          tw0 = (lane < tile_words) ? octane_nt_u32(&tile32[lane]) : 0u;
          tw1 = (lane + 32 < tile_words) ? octane_nt_u32(&tile32[lane + 32]) : 0u;
        };
        uint32_t tw_c = 0u, tw0 = 0u, tw1 = 0u;
        load_stile_raw(kt0, tw_c, tw0, tw1);
        for (int tk = kt0; tk < kt1; ++tk) {
          uint32_t n_c = 0u, n_0 = 0u, n_1 = 0u;
          if (tk + 1 < kt1) load_stile_raw(tk + 1, n_c, n_0, n_1);
          if (lane == 0) wt[0] = octane_bswap32(tw_c);
          if (lane < tile_words) wt[lane + 1] = octane_bswap32(tw0);
          if (lane + 32 < tile_words) wt[lane + 33] = octane_bswap32(tw1);
          ts_wave_barrier();
          uint16_t w0[4], w1[4];
          octane_decode4_from_stile(wt, bit0, bp, lut_tbl, w0);
          octane_decode4_from_stile(wt, bit0 + bq, bp, lut_tbl, w1);
          const int xoff = (tk << 1) | half;
          const uint4 xv = stage_x ? s_x[xoff] : xr_v4[xoff];
          acc = ts_fdot2(ts_bit_cast<ts_half2_v>(static_cast<uint32_t>(w0[0]) | (static_cast<uint32_t>(w0[1]) << 16)),
                         ts_bit_cast<ts_half2_v>(xv.x), acc);
          acc = ts_fdot2(ts_bit_cast<ts_half2_v>(static_cast<uint32_t>(w0[2]) | (static_cast<uint32_t>(w0[3]) << 16)),
                         ts_bit_cast<ts_half2_v>(xv.y), acc);
          acc = ts_fdot2(ts_bit_cast<ts_half2_v>(static_cast<uint32_t>(w1[0]) | (static_cast<uint32_t>(w1[1]) << 16)),
                         ts_bit_cast<ts_half2_v>(xv.z), acc);
          acc = ts_fdot2(ts_bit_cast<ts_half2_v>(static_cast<uint32_t>(w1[2]) | (static_cast<uint32_t>(w1[3]) << 16)),
                         ts_bit_cast<ts_half2_v>(xv.w), acc);
          tw_c = n_c;
          tw0 = n_0;
          tw1 = n_1;
        }
      } else {
        const OctaneBqParams bp = make_bq_params(bq);
        const int step_bits = 64 * bq;
        const int g0 = (row << 2) | (half << 1);
        int bs0 = kt0 * step_bits + g0 * bq;
        for (int tk = kt0; tk < kt1; ++tk) {
          uint16_t w0[4], w1[4];
          octane_decode4_u16_fast(row_stream, row_stream_bytes, bs0, bp, lut_tbl, w0);
          octane_decode4_u16_fast(row_stream, row_stream_bytes, bs0 + bq, bp, lut_tbl, w1);
          const int xoff = (tk << 1) | half;
          const uint4 xv = stage_x ? s_x[xoff] : xr_v4[xoff];
          acc = ts_fdot2(ts_bit_cast<ts_half2_v>(static_cast<uint32_t>(w0[0]) | (static_cast<uint32_t>(w0[1]) << 16)),
                         ts_bit_cast<ts_half2_v>(xv.x), acc);
          acc = ts_fdot2(ts_bit_cast<ts_half2_v>(static_cast<uint32_t>(w0[2]) | (static_cast<uint32_t>(w0[3]) << 16)),
                         ts_bit_cast<ts_half2_v>(xv.y), acc);
          acc = ts_fdot2(ts_bit_cast<ts_half2_v>(static_cast<uint32_t>(w1[0]) | (static_cast<uint32_t>(w1[1]) << 16)),
                         ts_bit_cast<ts_half2_v>(xv.z), acc);
          acc = ts_fdot2(ts_bit_cast<ts_half2_v>(static_cast<uint32_t>(w1[2]) | (static_cast<uint32_t>(w1[3]) << 16)),
                         ts_bit_cast<ts_half2_v>(xv.w), acc);
          bs0 += step_bits;
        }
      }
    }
    acc += ts_shfl_xor(acc, 1);
    if constexpr (kKWarps == 1) {
      if (half == 0) {
        const int out_row = tm * 16 + row;
        if (out_row < M) y_rot[static_cast<size_t>(slot) * M + out_row] = acc * scale;
      }
    } else {
      if (half == 0) s_red[tr_local][kw][row] = acc;
    }
  }
  if constexpr (kKWarps > 1) {
    __syncthreads();
    if (tid < kRowsPerBlock * 16) {
      const int tr = tid >> 4;
      const int r = tid & 15;
      const int out_row = (tm_base + tr) * 16 + r;
      if (out_row < M) {
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < kKWarps; ++k) sum += s_red[tr][k][r];
        y_rot[static_cast<size_t>(slot) * M + out_row] = sum * scale;
      }
    }
  }
}

template <int kVal>
struct OctaneIntTag {
  static constexpr int value = kVal;
};

TS_DEVICE uint32_t octane_pack_bf16x2(float a, float b) {
  return static_cast<uint32_t>(static_cast<uint16_t>(dev::to_bf16(a))) |
         (static_cast<uint32_t>(static_cast<uint16_t>(dev::to_bf16(b))) << 16);
}

#if defined(TS_DEVICE_HIP)
// Sense-reversing device-side grid barrier (100% HIP-graph capturable, ~1-2 us/barrier, requires grid <= max_blk * num_cus).
TS_DEVICE void octane_grid_sync(OctaneGridSync* s, uint32_t nb, uint32_t& sense) {
  __syncthreads();
  sense ^= 1u;
  if (threadIdx.x == 0) {
    __threadfence();
    const uint32_t old = __hip_atomic_fetch_add(&s->arrive, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    if (old == nb - 1u) {
      __hip_atomic_store(&s->arrive, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      __hip_atomic_store(&s->sense, sense, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    } else {
      while (__hip_atomic_load(&s->sense, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != sense) {
        __builtin_amdgcn_s_sleep(4);
      }
    }
  }
  __syncthreads();
}

// Wave 14b/38/41: Single-launch Persistent Decode Kernel for octane_moe_ffn (T=1..4, cur_slots <= 32, K_gu/M_dn <= 2048)!
// Collapses all decode launches (dedup + wht_in + gemv_gu + wht_silu_wht_in + gemv_dn + wht_out + combine/hc_inject_rmsnorm) into ONE!
// - Upgrade A: Optional fused 4-stream HC inject + RMSNorm in Phase 4b (tokens * 4 blocks in parallel, 1 block per (tok, stream)).
// - Upgrade B: Zero-global-load lane-0 register carry in bq==16 (ts_shfl(w, (lane + 31) & 31)) for both Phase 1 & Phase 3.
// - Upgrade C: Blocks >= cur_slots load s_sval ONCE and skip redundant reload before Phase 3; nb up to 192 (3 CTAs/CU on gfx1201)
//   with T==1 && nb>128 retiling (kKW=4 on gu, kKW=2 on dn) so all 192 CTAs stay busy.
__global__ void TS_LAUNCH_BOUNDS(256) octane_moe_ffn_persistent_hip_kernel(
    const uint16_t* __restrict__ x, int ldx,
    const uint8_t* __restrict__ w_gu_bits, const OctaneExpertMeta* __restrict__ metas_gu,
    const uint8_t* __restrict__ w_dn_bits, const OctaneExpertMeta* __restrict__ metas_dn,
    const uint16_t* __restrict__ lut4096_f16,
    const int32_t* __restrict__ topk_ids, const float* __restrict__ topk_weights,
    const uint16_t* __restrict__ shared_out, int ld_shared,
    const uint16_t* __restrict__ shared_gate_logit, int ld_sgate,
    uint16_t* __restrict__ out, int ld_out,
    uint16_t* __restrict__ x_rot_gu, float* __restrict__ y_rot_gu,
    uint16_t* __restrict__ x_rot_dn, float* __restrict__ y_rot_dn, float* __restrict__ y_out_dn,
    int32_t* __restrict__ u_expert, uint32_t* __restrict__ u_mask, int32_t* __restrict__ u_num,
    OctaneGridSync* __restrict__ sync,
    const uint32_t* __restrict__ neg_in_gu, const uint32_t* __restrict__ neg_out_gu,
    const uint32_t* __restrict__ neg_in_dn, const uint32_t* __restrict__ neg_out_dn,
    uint16_t* __restrict__ hc_hyper, const uint16_t* __restrict__ hc_inject_logits, int hc_ld_inj,
    const uint16_t* __restrict__ hc_next_gain, uint16_t* __restrict__ hc_norm_out,
    float hc_eps, float hc_gain_bias,
    int tokens, int top_k, int M_gu, int K_gu, int M_dn, int K_dn) {
  __shared__ union {
    float wht[2048];                   // 8192 B: used during WHT phases and Phase 4b HC RMSNorm reduction
    struct {
      uint16_t sval[4096];             // 8192 B: loaded from L2 once on blocks >= cur_slots; reloaded on blocks < cur_slots
      union {
        uint32_t tile[8][42];          // 1344 B (only used inside tk loop when 16 < bq <= 20)
        float red[128];                // 512 B: flat [kTR][kKW][16] indexed as (tr * kKW + kw) * 16 + row (kTR * kKW == 8)
      } aux;                           // total 9536 B (6 CTAs/WGP = 3 CTAs/CU on RDNA4 64 KB LDS/WGP)
    } g;
  } s_u;
  uint16_t* s_sval = s_u.g.sval;

  const int tid = static_cast<int>(threadIdx.x);
  const int bid = static_cast<int>(blockIdx.x);
  const uint32_t nb = static_cast<uint32_t>(gridDim.x);
  const int cur_slots = tokens * top_k;

  // Read live barrier sense at entry (never baked into kernel args -> safe across HIP graph replays!).
  uint32_t sense = __hip_atomic_load(&sync->sense, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);

  auto load_sval = [&]() {
    const uint4* lut_v4 = reinterpret_cast<const uint4*>(lut4096_f16);
    uint4* sval_v4 = reinterpret_cast<uint4*>(s_sval);
    sval_v4[tid] = lut_v4[tid];
    sval_v4[tid + 256] = lut_v4[tid + 256];
    __syncthreads();
  };

  // Phase 0a: CTA 0 warp 0 runs 32-lane ballot dedup + resets dynamic work queues.
  if (bid == 0 && tid < 32) {
    const int my_e = (tid < cur_slots) ? topk_ids[tid] : -1;
    int n = 0;
    for (int s = 0; s < cur_slots; ++s) {
      const int e = ts_shfl(my_e, s);
      const uint32_t mask = ts_ballot(my_e == e);
      if (e >= 0 && ((mask & ((1u << s) - 1u)) == 0u)) {
        if (tid == 0) {
          u_expert[n] = e;
          u_mask[n] = mask;
        }
        ++n;
      }
    }
    if (tid == 0) {
      u_num[0] = n;
      sync->q_gu = 0u;
      sync->q_dn = 0u;
    }
  }

  // Phase 0b: CTAs 0..cur_slots-1 run WHT_in(gate_up) in parallel; idle CTAs preload s_sval ONCE for both GEMVs!
  if (bid < cur_slots) {
    const int slot = bid;
    const int e = topk_ids[slot];
    const uint64_t seed = metas_gu[e].seed_in;
    const uint16_t* x_row = x + static_cast<size_t>(slot / top_k) * ldx;
    uint16_t* o_row = x_rot_gu + static_cast<size_t>(slot) * K_gu;
    if (seed == 0ULL || K_gu < 16) {
      for (int i = tid; i < K_gu; i += 256) o_row[i] = ts_bit_cast<uint16_t>(ts_float_to_half(dev::from_bf16(x_row[i])));
    } else if (K_gu == 2048) {
      const uint32_t* nm = neg_in_gu + static_cast<size_t>(e) * (2048u >> 5);
      const int lane_0 = tid & 31;
      const int warp_0 = tid >> 5;
      float v[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        v[k] = apply_neg_bit(dev::from_bf16(x_row[(k << 8) + tid]), nm[(k << 3) + warp_0], lane_0);
      }
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        float val = v[k];
#pragma unroll
        for (int h = 1; h < 32; h <<= 1) {
          const float p = ts_shfl_xor(val, h);
          val = (lane_0 & h) ? (p - val) : (val + p);
        }
        v[k] = val;
      }
      wht_radix8_inplace(v);
#pragma unroll
      for (int k = 0; k < 8; ++k) s_u.wht[(k << 8) + tid] = v[k];
      __syncthreads();
      const int wbase = (warp_0 << 8) + lane_0;
#pragma unroll
      for (int w = 0; w < 8; ++w) v[w] = s_u.wht[wbase + (w << 5)];
      wht_radix8_inplace(v);
      constexpr float inv_sqrt_2048 = 0.02209708691207961f;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        o_row[wbase + (w << 5)] = ts_bit_cast<uint16_t>(ts_float_to_half(v[w] * inv_sqrt_2048));
      }
    } else {
      const uint32_t* nm = neg_in_gu + static_cast<size_t>(e) * (K_gu >> 5);
      for (int i = tid; i < K_gu; i += 256) {
        s_u.wht[i] = apply_neg_bit(dev::from_bf16(x_row[i]), nm[i >> 5], i & 31);
      }
      __syncthreads();
      wht_shared_inplace(s_u.wht, K_gu, tid, 256);
      const float inv_sqrt = rsqrtf(static_cast<float>(K_gu));
      for (int i = tid; i < K_gu; i += 256) {
        o_row[i] = ts_bit_cast<uint16_t>(ts_float_to_half(s_u.wht[i] * inv_sqrt));
      }
    }
  } else {
    load_sval();
  }

  octane_grid_sync(sync, nb, sense);

  const int n_unique = u_num[0];
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = lane >> 1;
  const int half = lane & 1;

  auto run_gemv_queue = [&](auto kwarps_tag, const uint8_t* w_bits, const OctaneExpertMeta* metas,
                            const uint16_t* x_rot, float* y_rot, int M, int K) {
    constexpr int kKW = decltype(kwarps_tag)::value;
    constexpr int kTR = 8 / kKW;
    // Upgrade C: Only blocks < cur_slots clobbered s_u.wht during WHT phases; blocks >= cur_slots keep s_sval resident!
    if (bid < cur_slots) load_sval();
    const int tr_local = warp / kKW;
    const int kw = warp & (kKW - 1);
    const int gx = (M + (kTR * 16 - 1)) / (kTR * 16);
    const int total_items = n_unique * gx;
    const int n_tiles_k = K >> 4;
    const int kt_per_warp = (n_tiles_k + kKW - 1) / kKW;
    const int kt0 = kw * kt_per_warp;
    const int kt1 = (kt0 + kt_per_warp < n_tiles_k) ? (kt0 + kt_per_warp) : n_tiles_k;

    for (int item = bid; item < total_items; item += static_cast<int>(nb)) {
      const int u = item / gx;
      const int bx = item - u * gx;
      const int e = u_expert[u];
      uint32_t mask = u_mask[u];
      int slots[4] = {0, 0, 0, 0};
      int cnt = 0;
      while (mask && cnt < 4) {
        const int s = __ffs(static_cast<int>(mask)) - 1;
        slots[cnt++] = s;
        mask &= (mask - 1u);
      }

      const OctaneExpertMeta m = metas[e];
      const float scale = f16_bits_to_f32(m.scale_f16);
      const int tm_base = bx * kTR;
      const int tm = tm_base + tr_local;

      if (scale == 0.0f) {
        if (tid < kTR * 16) {
          const int r = tm_base * 16 + tid;
          if (r < M) {
            for (int c = 0; c < cnt; ++c) y_rot[static_cast<size_t>(slots[c]) * M + r] = 0.0f;
          }
        }
        if constexpr (kKW > 1) {
          if (item + static_cast<int>(nb) < total_items) __syncthreads();
        }
        continue;
      }

      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      const int bq = static_cast<int>(m.bpw_quarters);
      if (tm * 16 < M && cnt > 0 && kt0 < kt1) {
        const size_t tile_bytes = static_cast<size_t>(bq) * 8u;
        const int row_stream_bytes = static_cast<int>(static_cast<size_t>(n_tiles_k) * tile_bytes);
        const uint8_t* row_stream = w_bits + m.bit_offset_bytes + static_cast<size_t>(tm) * row_stream_bytes;
        const uint4* xr0 = reinterpret_cast<const uint4*>(x_rot + static_cast<size_t>(slots[0]) * K);
        const uint4* xr1 = (cnt > 1) ? reinterpret_cast<const uint4*>(x_rot + static_cast<size_t>(slots[1]) * K) : xr0;
        const uint4* xr2 = (cnt > 2) ? reinterpret_cast<const uint4*>(x_rot + static_cast<size_t>(slots[2]) * K) : xr0;
        const uint4* xr3 = (cnt > 3) ? reinterpret_cast<const uint4*>(x_rot + static_cast<size_t>(slots[3]) * K) : xr0;

        auto run_inner = [&](auto single_tag) {
          constexpr bool kSingle = (decltype(single_tag)::value == 1);
          auto dot_all = [&](ts_half2_v w01, ts_half2_v w23, ts_half2_v w45, ts_half2_v w67, int xoff) {
            {
              const uint4 xv = xr0[xoff];
              acc[0] = ts_fdot2(w01, ts_bit_cast<ts_half2_v>(xv.x), acc[0]);
              acc[0] = ts_fdot2(w23, ts_bit_cast<ts_half2_v>(xv.y), acc[0]);
              acc[0] = ts_fdot2(w45, ts_bit_cast<ts_half2_v>(xv.z), acc[0]);
              acc[0] = ts_fdot2(w67, ts_bit_cast<ts_half2_v>(xv.w), acc[0]);
            }
            if constexpr (!kSingle) {
              if (cnt > 1) {
                const uint4 xv = xr1[xoff];
                acc[1] = ts_fdot2(w01, ts_bit_cast<ts_half2_v>(xv.x), acc[1]);
                acc[1] = ts_fdot2(w23, ts_bit_cast<ts_half2_v>(xv.y), acc[1]);
                acc[1] = ts_fdot2(w45, ts_bit_cast<ts_half2_v>(xv.z), acc[1]);
                acc[1] = ts_fdot2(w67, ts_bit_cast<ts_half2_v>(xv.w), acc[1]);
              }
              if (cnt > 2) {
                const uint4 xv = xr2[xoff];
                acc[2] = ts_fdot2(w01, ts_bit_cast<ts_half2_v>(xv.x), acc[2]);
                acc[2] = ts_fdot2(w23, ts_bit_cast<ts_half2_v>(xv.y), acc[2]);
                acc[2] = ts_fdot2(w45, ts_bit_cast<ts_half2_v>(xv.z), acc[2]);
                acc[2] = ts_fdot2(w67, ts_bit_cast<ts_half2_v>(xv.w), acc[2]);
              }
              if (cnt > 3) {
                const uint4 xv = xr3[xoff];
                acc[3] = ts_fdot2(w01, ts_bit_cast<ts_half2_v>(xv.x), acc[3]);
                acc[3] = ts_fdot2(w23, ts_bit_cast<ts_half2_v>(xv.y), acc[3]);
                acc[3] = ts_fdot2(w45, ts_bit_cast<ts_half2_v>(xv.z), acc[3]);
                acc[3] = ts_fdot2(w67, ts_bit_cast<ts_half2_v>(xv.w), acc[3]);
              }
            }
          };

          if (bq == 16) {
            // Wave 44 (revert to Wave 42 67-VGPR loop): 3-stage rolling prefetch (p0, p1, p2)
            // + register-shuffle carry + hoisted xv0 load before 8 s_sval gathers.
            auto load_bq16 = [&](int tk) -> uint32_t {
              const size_t off = static_cast<size_t>(tk) << 7;
              return octane_nt_u32(&reinterpret_cast<const uint32_t*>(row_stream + off)[lane]);
            };
            const size_t off0 = static_cast<size_t>(kt0) << 7;
            uint32_t p0 = load_bq16(kt0);
            uint32_t p1 = (kt0 + 1 < kt1) ? load_bq16(kt0 + 1) : 0u;
            uint32_t c_cur = (lane == 0 && kt0 > 0) ? static_cast<uint32_t>(octane_nt_u8(&row_stream[off0 - 1])) : 0u;
            const int src_lane = (lane + 31) & 31;
            for (int tk = kt0; tk < kt1; ++tk) {
              const uint32_t p2 = (tk + 2 < kt1) ? load_bq16(tk + 2) : 0u;
              const uint32_t w = octane_bswap32(p0);
              const uint32_t wp = ts_shfl(w, src_lane);
              const uint32_t carry = (lane == 0) ? c_cur : (wp & 0xFFu);
              c_cur = wp & 0xFFu;
              uint4 xv0{};
              if constexpr (kSingle) {
                xv0 = xr0[(tk << 1) | half];
              }
              const uint32_t w2 = static_cast<uint32_t>(s_sval[w >> 20]);
              const uint32_t w3 = static_cast<uint32_t>(s_sval[(w >> 16) & 0xFFFu]);
              const uint32_t w4 = static_cast<uint32_t>(s_sval[(w >> 12) & 0xFFFu]);
              const uint32_t w5 = static_cast<uint32_t>(s_sval[(w >>  8) & 0xFFFu]);
              const uint32_t w6 = static_cast<uint32_t>(s_sval[(w >>  4) & 0xFFFu]);
              const uint32_t w7 = static_cast<uint32_t>(s_sval[ w        & 0xFFFu]);
              const uint32_t w0 = static_cast<uint32_t>(s_sval[((carry << 4) | (w >> 28)) & 0xFFFu]);
              const uint32_t w1 = static_cast<uint32_t>(s_sval[((carry & 0xFu) << 8) | (w >> 24)]);
              const ts_half2_v h01 = ts_bit_cast<ts_half2_v>(w0 | (w1 << 16));
              const ts_half2_v h23 = ts_bit_cast<ts_half2_v>(w2 | (w3 << 16));
              const ts_half2_v h45 = ts_bit_cast<ts_half2_v>(w4 | (w5 << 16));
              const ts_half2_v h67 = ts_bit_cast<ts_half2_v>(w6 | (w7 << 16));
              if constexpr (kSingle) {
                acc[0] = ts_fdot2(h01, ts_bit_cast<ts_half2_v>(xv0.x), acc[0]);
                acc[0] = ts_fdot2(h23, ts_bit_cast<ts_half2_v>(xv0.y), acc[0]);
                acc[0] = ts_fdot2(h45, ts_bit_cast<ts_half2_v>(xv0.z), acc[0]);
                acc[0] = ts_fdot2(h67, ts_bit_cast<ts_half2_v>(xv0.w), acc[0]);
              } else {
                dot_all(h01, h23, h45, h67, (tk << 1) | half);
              }
              p0 = p1;
              p1 = p2;
            }
          } else if (bq < 16) {
            const OctaneBqParams bp = make_bq_params(bq);
            const int g0 = (row << 2) | (half << 1);
            const int bf0 = g0 * bq + bp.e0_m12 + 32;
            const int bf1 = bf0 + bq;
            const int wi0 = bf0 >> 5, bo0 = bf0 & 31;
            const int wi1 = bf1 >> 5, bo1 = bf1 & 31;
            const int sh1 = 20 - bp.d1, sh2 = 20 - bp.d2, sh3 = 20 - bp.d3;
            const int tile_words = bq * 2;
            auto load_shfl_raw = [&](int tk) -> uint32_t {
              const uint32_t* tile32 = reinterpret_cast<const uint32_t*>(
                  row_stream + static_cast<size_t>(tk) * static_cast<size_t>(tile_words) * 4u);
              if (lane == 0) {
                return (tk > 0) ? octane_nt_u32(&tile32[-1]) : 0u;
              }
              return (lane <= tile_words) ? octane_nt_u32(&tile32[lane - 1]) : 0u;
            };
            uint32_t p0 = load_shfl_raw(kt0);
            uint32_t p1 = (kt0 + 1 < kt1) ? load_shfl_raw(kt0 + 1) : 0u;
            for (int tk = kt0; tk < kt1; ++tk) {
              const uint32_t p2 = (tk + 2 < kt1) ? load_shfl_raw(tk + 2) : 0u;
              const uint32_t w_shfl = octane_bswap32(p0);
              const uint32_t top0 = octane_funnelshift_l(ts_shfl(w_shfl, wi0), ts_shfl(w_shfl, wi0 + 1), bo0);
              const uint32_t top1 = octane_funnelshift_l(ts_shfl(w_shfl, wi1), ts_shfl(w_shfl, wi1 + 1), bo1);
              uint4 xv0{};
              if constexpr (kSingle) {
                xv0 = xr0[(tk << 1) | half];
              }
              const uint32_t w0 = static_cast<uint32_t>(s_sval[(top0 >> 20) & 4095u]);
              const uint32_t w1 = static_cast<uint32_t>(s_sval[(top0 >> sh1) & 4095u]);
              const uint32_t w2 = static_cast<uint32_t>(s_sval[(top0 >> sh2) & 4095u]);
              const uint32_t w3 = static_cast<uint32_t>(s_sval[(top0 >> sh3) & 4095u]);
              const uint32_t w4 = static_cast<uint32_t>(s_sval[(top1 >> 20) & 4095u]);
              const uint32_t w5 = static_cast<uint32_t>(s_sval[(top1 >> sh1) & 4095u]);
              const uint32_t w6 = static_cast<uint32_t>(s_sval[(top1 >> sh2) & 4095u]);
              const uint32_t w7 = static_cast<uint32_t>(s_sval[(top1 >> sh3) & 4095u]);
              const ts_half2_v h01 = ts_bit_cast<ts_half2_v>(w0 | (w1 << 16));
              const ts_half2_v h23 = ts_bit_cast<ts_half2_v>(w2 | (w3 << 16));
              const ts_half2_v h45 = ts_bit_cast<ts_half2_v>(w4 | (w5 << 16));
              const ts_half2_v h67 = ts_bit_cast<ts_half2_v>(w6 | (w7 << 16));
              if constexpr (kSingle) {
                acc[0] = ts_fdot2(h01, ts_bit_cast<ts_half2_v>(xv0.x), acc[0]);
                acc[0] = ts_fdot2(h23, ts_bit_cast<ts_half2_v>(xv0.y), acc[0]);
                acc[0] = ts_fdot2(h45, ts_bit_cast<ts_half2_v>(xv0.z), acc[0]);
                acc[0] = ts_fdot2(h67, ts_bit_cast<ts_half2_v>(xv0.w), acc[0]);
              } else {
                dot_all(h01, h23, h45, h67, (tk << 1) | half);
              }
              p0 = p1;
              p1 = p2;
            }
          } else if (bq <= 20) {
            const OctaneBqParams bp = make_bq_params(bq);
            const int g0 = (row << 2) | (half << 1);
            const int bit0 = g0 * bq;
            const int tile_words = bq * 2;
            uint32_t* wt = s_u.g.aux.tile[warp];
            auto load_stile_raw = [&](int tk, uint32_t& tw_c, uint32_t& tw0, uint32_t& tw1) {
              const uint32_t* tile32 = reinterpret_cast<const uint32_t*>(
                  row_stream + static_cast<size_t>(tk) * static_cast<size_t>(tile_words) * 4u);
              tw_c = (lane == 0 && tk > 0) ? octane_nt_u32(&tile32[-1]) : 0u;
              tw0 = (lane < tile_words) ? octane_nt_u32(&tile32[lane]) : 0u;
              tw1 = (lane + 32 < tile_words) ? octane_nt_u32(&tile32[lane + 32]) : 0u;
            };
            uint32_t tw_c = 0u, tw0 = 0u, tw1 = 0u;
            load_stile_raw(kt0, tw_c, tw0, tw1);
            for (int tk = kt0; tk < kt1; ++tk) {
              uint32_t n_c = 0u, n_0 = 0u, n_1 = 0u;
              if (tk + 1 < kt1) load_stile_raw(tk + 1, n_c, n_0, n_1);
              if (lane == 0) wt[0] = octane_bswap32(tw_c);
              if (lane < tile_words) wt[lane + 1] = octane_bswap32(tw0);
              if (lane + 32 < tile_words) wt[lane + 33] = octane_bswap32(tw1);
              ts_wave_barrier();
              uint16_t w0[4], w1[4];
              octane_decode4_from_stile(wt, bit0, bp, s_sval, w0);
              octane_decode4_from_stile(wt, bit0 + bq, bp, s_sval, w1);
              dot_all(ts_bit_cast<ts_half2_v>(static_cast<uint32_t>(w0[0]) | (static_cast<uint32_t>(w0[1]) << 16)),
                      ts_bit_cast<ts_half2_v>(static_cast<uint32_t>(w0[2]) | (static_cast<uint32_t>(w0[3]) << 16)),
                      ts_bit_cast<ts_half2_v>(static_cast<uint32_t>(w1[0]) | (static_cast<uint32_t>(w1[1]) << 16)),
                      ts_bit_cast<ts_half2_v>(static_cast<uint32_t>(w1[2]) | (static_cast<uint32_t>(w1[3]) << 16)),
                      (tk << 1) | half);
              tw_c = n_c;
              tw0 = n_0;
              tw1 = n_1;
            }
          } else {
            const OctaneBqParams bp = make_bq_params(bq);
            const int step_bits = 64 * bq;
            const int g0 = (row << 2) | (half << 1);
            int bs0 = kt0 * step_bits + g0 * bq;
            for (int tk = kt0; tk < kt1; ++tk) {
              uint16_t w0[4], w1[4];
              octane_decode4_u16_fast(row_stream, row_stream_bytes, bs0, bp, s_sval, w0);
              octane_decode4_u16_fast(row_stream, row_stream_bytes, bs0 + bq, bp, s_sval, w1);
              dot_all(ts_bit_cast<ts_half2_v>(static_cast<uint32_t>(w0[0]) | (static_cast<uint32_t>(w0[1]) << 16)),
                      ts_bit_cast<ts_half2_v>(static_cast<uint32_t>(w0[2]) | (static_cast<uint32_t>(w0[3]) << 16)),
                      ts_bit_cast<ts_half2_v>(static_cast<uint32_t>(w1[0]) | (static_cast<uint32_t>(w1[1]) << 16)),
                      ts_bit_cast<ts_half2_v>(static_cast<uint32_t>(w1[2]) | (static_cast<uint32_t>(w1[3]) << 16)),
                      (tk << 1) | half);
              bs0 += step_bits;
            }
          }
        };

        if (cnt == 1) {
          run_inner(OctaneIntTag<1>{});
        } else {
          run_inner(OctaneIntTag<4>{});
        }

        if constexpr (kKW == 1) {
          const int out_row = tm * 16 + row;
          for (int c = 0; c < cnt; ++c) {
            const float sum = acc[c] + ts_shfl_xor(acc[c], 1);
            if (half == 0 && out_row < M) {
              y_rot[static_cast<size_t>(slots[c]) * M + out_row] = sum * scale;
            }
          }
        }
      }
      if constexpr (kKW > 1) {
        // Ensure all warps finish reading aux.tile before any warp writes aux.red (zero cost when bq <= 16).
        if (bq > 16 && bq <= 20) __syncthreads();
        for (int c = 0; c < cnt; ++c) {
          const float sum = acc[c] + ts_shfl_xor(acc[c], 1);
          if (half == 0) s_u.g.aux.red[(tr_local * kKW + kw) * 16 + row] = sum;
          __syncthreads();
          if (tid < kTR * 16) {
            const int tr = tid >> 4;
            const int r = tid & 15;
            const int out_row = (tm_base + tr) * 16 + r;
            if (out_row < M) {
              float total = 0.0f;
#pragma unroll
              for (int k = 0; k < kKW; ++k) {
                total += s_u.g.aux.red[(tr * kKW + k) * 16 + r];
              }
              y_rot[static_cast<size_t>(slots[c]) * M + out_row] = total * scale;
            }
          }
          if (c + 1 < cnt || item + static_cast<int>(nb) < total_items) __syncthreads();
        }
      }
    }
  };

  // Phase 1: gate_up GEMV (kKW=4, kTR=2 -> 256 items at T=1 && nb>128; kKW=2, kTR=4 otherwise)
  if (tokens == 1 && nb > 128u) {
    run_gemv_queue(OctaneIntTag<4>{}, w_gu_bits, metas_gu, x_rot_gu, y_rot_gu, M_gu, K_gu);
  } else {
    run_gemv_queue(OctaneIntTag<2>{}, w_gu_bits, metas_gu, x_rot_gu, y_rot_gu, M_gu, K_gu);
  }
  octane_grid_sync(sync, nb, sense);

  // Phase 2: Fused WHT_out(gu) + SiLU + WHT_in(dn)
  if (bid < cur_slots) {
    const int slot = bid;
    const int e = topk_ids[slot];
    const uint64_t seed_out_gu = metas_gu[e].seed_out;
    const uint64_t seed_in_dn = metas_dn[e].seed_in;
    const float* in_row = y_rot_gu + static_cast<size_t>(slot) * M_gu;
    uint16_t* out_row = x_rot_dn + static_cast<size_t>(slot) * K_dn;
    const bool do_gu = (seed_out_gu != 0ULL && M_gu >= 16);
    const bool do_dn = (seed_in_dn != 0ULL && K_dn >= 16);
    const uint32_t* nm_gu = neg_out_gu + static_cast<size_t>(e) * (M_gu >> 5);
    const uint32_t* nm_dn = neg_in_dn + static_cast<size_t>(e) * (K_dn >> 5);
    if (M_gu == 1024 && K_dn == 512 && do_gu && do_dn) {
      // 3-barrier fused fast path for M_gu=1024, K_dn=512 (down from 7 barriers!).
      float v[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) v[k] = in_row[(k << 8) + tid];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float xval = v[k];
#pragma unroll
        for (int h = 1; h < 32; h <<= 1) {
          const float p = ts_shfl_xor(xval, h);
          xval = (lane & h) ? (p - xval) : (xval + p);
        }
        v[k] = xval;
      }
      const float a0 = v[0] + v[1], a1 = v[0] - v[1];
      const float a2 = v[2] + v[3], a3 = v[2] - v[3];
      s_u.wht[(0 << 8) + tid] = a0 + a2;
      s_u.wht[(1 << 8) + tid] = a1 + a3;
      s_u.wht[(2 << 8) + tid] = a0 - a2;
      s_u.wht[(3 << 8) + tid] = a1 - a3;
      __syncthreads();
      if (tid < 128) {
        const int base = (warp << 8) + lane;
        float u[8];
#pragma unroll
        for (int w = 0; w < 8; ++w) u[w] = s_u.wht[base + (w << 5)];
        wht_radix8_inplace(u);
#pragma unroll
        for (int w = 0; w < 8; ++w) s_u.wht[base + (w << 5)] = u[w];
      }
      __syncthreads();
      constexpr float inv_gu_1024 = 0.03125f;
      float g0 = apply_neg_bit(s_u.wht[tid] * inv_gu_1024, nm_gu[warp], lane);
      float u0 = apply_neg_bit(s_u.wht[512 + tid] * inv_gu_1024, nm_gu[16 + warp], lane);
      float g1 = apply_neg_bit(s_u.wht[256 + tid] * inv_gu_1024, nm_gu[8 + warp], lane);
      float u1 = apply_neg_bit(s_u.wht[768 + tid] * inv_gu_1024, nm_gu[24 + warp], lane);
      float v0 = apply_neg_bit(dev::silu(g0) * u0, nm_dn[warp], lane);
      float v1 = apply_neg_bit(dev::silu(g1) * u1, nm_dn[8 + warp], lane);
#pragma unroll
      for (int h = 1; h < 32; h <<= 1) {
        const float p0 = ts_shfl_xor(v0, h);
        v0 = (lane & h) ? (p0 - v0) : (v0 + p0);
        const float p1 = ts_shfl_xor(v1, h);
        v1 = (lane & h) ? (p1 - v1) : (v1 + p1);
      }
      s_u.wht[tid] = v0 + v1;
      s_u.wht[256 + tid] = v0 - v1;
      __syncthreads();
      if (tid < 64) {
        const int base = (warp << 8) + lane;
        float u[8];
#pragma unroll
        for (int w = 0; w < 8; ++w) u[w] = s_u.wht[base + (w << 5)];
        wht_radix8_inplace(u);
        constexpr float inv_dn_512 = 0.044194173824159216f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
          out_row[base + (w << 5)] = ts_bit_cast<uint16_t>(ts_float_to_half(u[w] * inv_dn_512));
        }
      }
    } else {
      for (int i = tid; i < M_gu; i += 256) s_u.wht[i] = in_row[i];
      __syncthreads();
      if (do_gu) wht_shared_inplace(s_u.wht, M_gu, tid, 256);
      const float inv_gu = do_gu ? rsqrtf(static_cast<float>(M_gu)) : 1.0f;
      float act_v[8];
      const int n_iter = (K_dn + 255) >> 8;
      for (int k = 0; k < n_iter; ++k) {
        const int d = tid + (k << 8);
        if (d < K_dn) {
          float g = s_u.wht[d] * inv_gu;
          float u = s_u.wht[K_dn + d] * inv_gu;
          if (do_gu) {
            g = apply_neg_bit(g, nm_gu[d >> 5], d & 31);
            const int du = K_dn + d;
            u = apply_neg_bit(u, nm_gu[du >> 5], du & 31);
          }
          float v = dev::silu(g) * u;
          if (do_dn) v = apply_neg_bit(v, nm_dn[d >> 5], d & 31);
          act_v[k] = v;
        }
      }
      __syncthreads();
      for (int k = 0; k < n_iter; ++k) {
        const int d = tid + (k << 8);
        if (d < K_dn) s_u.wht[d] = act_v[k];
      }
      __syncthreads();
      if (do_dn) wht_shared_inplace(s_u.wht, K_dn, tid, 256);
      const float inv_dn = do_dn ? rsqrtf(static_cast<float>(K_dn)) : 1.0f;
      for (int d = tid; d < K_dn; d += 256) {
        out_row[d] = ts_bit_cast<uint16_t>(ts_float_to_half(s_u.wht[d] * inv_dn));
      }
    }
  }
  octane_grid_sync(sync, nb, sense);

  // Phase 3: down GEMV (kKW=2, kTR=4 -> 256 items at T=1 && nb>128; kKW=1 zero-K-split for T>1 or nb<=128 when K<=512, M>=1024)
  if (tokens == 1 && nb > 128u) {
    run_gemv_queue(OctaneIntTag<2>{}, w_dn_bits, metas_dn, x_rot_dn, y_rot_dn, M_dn, K_dn);
  } else if (K_dn <= 512 && M_dn >= 1024) {
    run_gemv_queue(OctaneIntTag<1>{}, w_dn_bits, metas_dn, x_rot_dn, y_rot_dn, M_dn, K_dn);
  } else {
    run_gemv_queue(OctaneIntTag<2>{}, w_dn_bits, metas_dn, x_rot_dn, y_rot_dn, M_dn, K_dn);
  }
  octane_grid_sync(sync, nb, sense);

  // Phase 4a: WHT_out(dn)
  if (bid < cur_slots) {
    const int slot = bid;
    const int e = topk_ids[slot];
    const uint64_t seed = metas_dn[e].seed_out;
    const float* in_row = y_rot_dn + static_cast<size_t>(slot) * M_dn;
    float* out_row = y_out_dn + static_cast<size_t>(slot) * M_dn;
    if (seed == 0ULL || M_dn < 16) {
      for (int i = tid; i < M_dn; i += 256) out_row[i] = in_row[i];
    } else if (M_dn == 2048) {
      float v[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        float xval = in_row[(k << 8) + tid];
#pragma unroll
        for (int h = 1; h < 32; h <<= 1) {
          const float p = ts_shfl_xor(xval, h);
          xval = (lane & h) ? (p - xval) : (xval + p);
        }
        v[k] = xval;
      }
      wht_radix8_inplace(v);
#pragma unroll
      for (int k = 0; k < 8; ++k) s_u.wht[(k << 8) + tid] = v[k];
      __syncthreads();
      const int wbase = (warp << 8) + lane;
#pragma unroll
      for (int w = 0; w < 8; ++w) v[w] = s_u.wht[wbase + (w << 5)];
      wht_radix8_inplace(v);
      constexpr float inv_sqrt_2048 = 0.02209708691207961f;
      const uint32_t* nm = neg_out_dn + static_cast<size_t>(e) * (2048u >> 5);
      const int nm_base = warp << 3;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        out_row[wbase + (w << 5)] = apply_neg_bit(v[w] * inv_sqrt_2048, nm[nm_base + w], lane);
      }
    } else {
      for (int i = tid; i < M_dn; i += 256) s_u.wht[i] = in_row[i];
      __syncthreads();
      wht_shared_inplace(s_u.wht, M_dn, tid, 256);
      const float inv_sqrt = rsqrtf(static_cast<float>(M_dn));
      const uint32_t* nm = neg_out_dn + static_cast<size_t>(e) * (M_dn >> 5);
      for (int i = tid; i < M_dn; i += 256) {
        out_row[i] = apply_neg_bit(s_u.wht[i] * inv_sqrt, nm[i >> 5], i & 31);
      }
    }
  }
  octane_grid_sync(sync, nb, sense);

  // Phase 4b: Fused 4-stream HC inject + RMSNorm (Upgrade A, tokens * 4 blocks in parallel) OR weighted combine -> BF16 out!
  if (hc_norm_out != nullptr) {
    if (bid < tokens * 4) {
      const int tok = bid >> 2;
      const int c = bid & 3;
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
      float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
      for (int s = 0; s < top_k; ++s) {
        const int slot = tok * top_k + s;
        const float wt = topk_weights[slot];
        const float4* dp = reinterpret_cast<const float4*>(y_out_dn + static_cast<size_t>(slot) * 2048u);
        const float4 v0 = dp[tid * 2];
        const float4 v1 = dp[tid * 2 + 1];
        s0 = fmaf(wt, v0.x, s0);
        s1 = fmaf(wt, v0.y, s1);
        s2 = fmaf(wt, v0.z, s2);
        s3 = fmaf(wt, v0.w, s3);
        s4 = fmaf(wt, v1.x, s4);
        s5 = fmaf(wt, v1.y, s5);
        s6 = fmaf(wt, v1.z, s6);
        s7 = fmaf(wt, v1.w, s7);
      }
      if (shared_out) {
        float sg = 1.0f;
        if (shared_gate_logit) {
          const float logit = dev::from_bf16(shared_gate_logit[static_cast<size_t>(tok) * ld_sgate]);
          sg = 1.0f / (1.0f + __expf(-logit));
        }
        const uint4 sv = reinterpret_cast<const uint4*>(shared_out + static_cast<size_t>(tok) * ld_shared)[tid];
        s0 = fmaf(sg, __uint_as_float(sv.x << 16), s0);
        s1 = fmaf(sg, __uint_as_float(sv.x & 0xffff0000u), s1);
        s2 = fmaf(sg, __uint_as_float(sv.y << 16), s2);
        s3 = fmaf(sg, __uint_as_float(sv.y & 0xffff0000u), s3);
        s4 = fmaf(sg, __uint_as_float(sv.z << 16), s4);
        s5 = fmaf(sg, __uint_as_float(sv.z & 0xffff0000u), s5);
        s6 = fmaf(sg, __uint_as_float(sv.w << 16), s6);
        s7 = fmaf(sg, __uint_as_float(sv.w & 0xffff0000u), s7);
      }

      // Round combined sub_out to BF16 to match unfused combine + hc_inject_rmsnorm bit-for-bit.
      const uint32_t sb0 = octane_pack_bf16x2(s0, s1);
      const uint32_t sb1 = octane_pack_bf16x2(s2, s3);
      const uint32_t sb2 = octane_pack_bf16x2(s4, s5);
      const uint32_t sb3 = octane_pack_bf16x2(s6, s7);
      const float f0 = __uint_as_float(sb0 << 16), f1 = __uint_as_float(sb0 & 0xffff0000u);
      const float f2 = __uint_as_float(sb1 << 16), f3 = __uint_as_float(sb1 & 0xffff0000u);
      const float f4 = __uint_as_float(sb2 << 16), f5 = __uint_as_float(sb2 & 0xffff0000u);
      const float f6 = __uint_as_float(sb3 << 16), f7 = __uint_as_float(sb3 & 0xffff0000u);

      const float logit = dev::from_bf16(hc_inject_logits[static_cast<size_t>(tok) * hc_ld_inj + c]);
      const float w = 2.0f * (1.0f / (1.0f + __expf(-logit * 0.25f)));
      const size_t base = (static_cast<size_t>(tok) * 4u + static_cast<size_t>(c)) * 2048u;
      uint4* hp4 = reinterpret_cast<uint4*>(hc_hyper + base);
      const uint4* gp4 = reinterpret_cast<const uint4*>(hc_next_gain + static_cast<size_t>(c) * 2048u);
      uint4* op4 = reinterpret_cast<uint4*>(hc_norm_out + base);

      const uint4 hv = hp4[tid];
      uint4 r;
      r.x = octane_pack_bf16x2(fmaf(w, f0, __uint_as_float(hv.x << 16)),
                               fmaf(w, f1, __uint_as_float(hv.x & 0xffff0000u)));
      r.y = octane_pack_bf16x2(fmaf(w, f2, __uint_as_float(hv.y << 16)),
                               fmaf(w, f3, __uint_as_float(hv.y & 0xffff0000u)));
      r.z = octane_pack_bf16x2(fmaf(w, f4, __uint_as_float(hv.z << 16)),
                               fmaf(w, f5, __uint_as_float(hv.z & 0xffff0000u)));
      r.w = octane_pack_bf16x2(fmaf(w, f6, __uint_as_float(hv.w << 16)),
                               fmaf(w, f7, __uint_as_float(hv.w & 0xffff0000u)));
      hp4[tid] = r;

      const float v0 = __uint_as_float(r.x << 16), v1 = __uint_as_float(r.x & 0xffff0000u);
      const float v2 = __uint_as_float(r.y << 16), v3 = __uint_as_float(r.y & 0xffff0000u);
      const float v4 = __uint_as_float(r.z << 16), v5 = __uint_as_float(r.z & 0xffff0000u);
      const float v6 = __uint_as_float(r.w << 16), v7 = __uint_as_float(r.w & 0xffff0000u);
      const float ss = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3,
                       fmaf(v4, v4, fmaf(v5, v5, fmaf(v6, v6, v7 * v7)))))));
      const float wsum = ts_warp_sum(ss);
      if (lane == 0) s_u.wht[warp] = wsum;
      __syncthreads();
      const float total = s_u.wht[0] + s_u.wht[1] + s_u.wht[2] + s_u.wht[3] +
                          s_u.wht[4] + s_u.wht[5] + s_u.wht[6] + s_u.wht[7];
      const float inv = rsqrtf(total * (1.0f / 2048.0f) + hc_eps);

      const uint4 gv = gp4[tid];
      uint4 ov;
      ov.x = octane_pack_bf16x2(v0 * inv * (hc_gain_bias + __uint_as_float(gv.x << 16)),
                                v1 * inv * (hc_gain_bias + __uint_as_float(gv.x & 0xffff0000u)));
      ov.y = octane_pack_bf16x2(v2 * inv * (hc_gain_bias + __uint_as_float(gv.y << 16)),
                                v3 * inv * (hc_gain_bias + __uint_as_float(gv.y & 0xffff0000u)));
      ov.z = octane_pack_bf16x2(v4 * inv * (hc_gain_bias + __uint_as_float(gv.z << 16)),
                                v5 * inv * (hc_gain_bias + __uint_as_float(gv.z & 0xffff0000u)));
      ov.w = octane_pack_bf16x2(v6 * inv * (hc_gain_bias + __uint_as_float(gv.w << 16)),
                                v7 * inv * (hc_gain_bias + __uint_as_float(gv.w & 0xffff0000u)));
      op4[tid] = ov;
    }
    return;
  }

  const int total_out = tokens * M_dn;
  for (int idx = bid * 256 + tid; idx < total_out; idx += static_cast<int>(nb) * 256) {
    const int tok = idx / M_dn;
    const int d = idx - tok * M_dn;
    float sum = 0.0f;
    for (int s = 0; s < top_k; ++s) {
      const int slot = tok * top_k + s;
      sum = fmaf(topk_weights[slot], y_out_dn[static_cast<size_t>(slot) * M_dn + d], sum);
    }
    if (shared_out) {
      float sg = 1.0f;
      if (shared_gate_logit) {
        const float logit = dev::from_bf16(shared_gate_logit[static_cast<size_t>(tok) * ld_sgate]);
        sg = 1.0f / (1.0f + expf(-logit));
      }
      sum = fmaf(sg, dev::from_bf16(shared_out[static_cast<size_t>(tok) * ld_shared + d]), sum);
    }
    out[static_cast<size_t>(tok) * ld_out + d] = static_cast<uint16_t>(dev::to_bf16(sum));
  }
}
#endif

// Wave 12 ultra-fast 32-lane warp-ballot deduplicator for B=2..4 spec verify (total_slots <= 32).
// Outputs unique experts u_expert[u] and 32-bit slot bitmask u_mask[u] (at most 4 bits set since top_k experts per token are distinct!).
__global__ void TS_LAUNCH_BOUNDS(32) octane_moe_dedup_mask32_kernel(
    const int32_t* __restrict__ topk_ids, int total_slots,
    int32_t* __restrict__ u_expert,
    uint32_t* __restrict__ u_mask,
    int32_t* __restrict__ u_num) {
  const int lane = static_cast<int>(threadIdx.x);
  const int my_e = (lane < total_slots) ? topk_ids[lane] : -1;
  int n = 0;
  for (int s = 0; s < total_slots; ++s) {
    const int e = ts_shfl(my_e, s);
    const uint32_t mask = ts_ballot(my_e == e);
    if (e >= 0 && ((mask & ((1u << s) - 1u)) == 0u)) {
      if (lane == 0) {
        u_expert[n] = e;
        u_mask[n] = mask;
      }
      ++n;
    }
  }
  if (lane == 0) u_num[0] = n;
}

// Wave 12/20/21/36 Grouped Spec-Verify (B=2..8, total_slots <= 64) GEMV:
// Templated kTileRows x kKWarps = 8 warps (2x4=32 rows, 4x2=64 rows, 8x1=128 rows zero-K-split!)
// + LDS s_sval[4096] + software-pipelined global weight loads + compile-time cnt specialization + v_dot2_f32_f16!
// Processes u_mask in kMaxSlots-wide chunks so kMaxSlots=4 handles >4 duplicate slots with identical VGPR/LDS footprint.
template <int kMaxSlots, int kTileRows = 2, int kKWarps = 4>
__global__ void TS_LAUNCH_BOUNDS(256) octane_moe_gemv_lds_grouped_v2_kernel(
    const uint8_t* __restrict__ w_bits,
    const OctaneExpertMeta* __restrict__ metas,
    const uint16_t* __restrict__ lut4096_f16,
    const int32_t* __restrict__ u_expert,
    const uint64_t* __restrict__ u_mask,
    const int32_t* __restrict__ u_num,
    const uint16_t* __restrict__ x_rot_f16,
    float* __restrict__ y_rot,
    int M, int K) {
  static_assert(kTileRows * kKWarps == 8, "kTileRows * kKWarps must equal 8 warps");
  const int u = static_cast<int>(blockIdx.y);
  if (u >= u_num[0]) return;
  const int tm_base = static_cast<int>(blockIdx.x) * kTileRows;
  if (tm_base * 16 >= M) return;

  __shared__ uint16_t s_sval[4096];             // 8 KB
  __shared__ uint32_t s_tile[8][42];            // 1.3 KB
  __shared__ float s_red[kKWarps > 1 ? kMaxSlots : 1][kKWarps > 1 ? kTileRows : 1][kKWarps > 1 ? kKWarps : 1][kKWarps > 1 ? 16 : 1];

  const int tid = static_cast<int>(threadIdx.x);
  const int e = u_expert[u];
  uint64_t rem = u_mask[u];

  const OctaneExpertMeta m = metas[e];
  const float scale = f16_bits_to_f32(m.scale_f16);

  if (scale == 0.0f) {
    if (tid < kTileRows * 16) {
      const int row = tm_base * 16 + tid;
      if (row < M) {
        while (rem) {
          const int s = __ffsll(static_cast<long long>(rem)) - 1;
          y_rot[static_cast<size_t>(s) * M + row] = 0.0f;
          rem &= (rem - 1ULL);
        }
      }
    }
    return;
  }

  const uint4* lut_v4 = reinterpret_cast<const uint4*>(lut4096_f16);
  uint4* sval_v4 = reinterpret_cast<uint4*>(s_sval);
  sval_v4[tid] = lut_v4[tid];
  sval_v4[tid + 256] = lut_v4[tid + 256];
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tr_local = warp / kKWarps;
  const int kw = warp % kKWarps;
  const int tm = tm_base + tr_local;

  while (rem) {
    int slots[kMaxSlots];
#pragma unroll
    for (int c = 0; c < kMaxSlots; ++c) slots[c] = 0;
    int cnt = 0;
    while (rem && cnt < kMaxSlots) {
      const int s = __ffsll(static_cast<long long>(rem)) - 1;
      slots[cnt++] = s;
      rem &= (rem - 1ULL);
    }

    float acc[kMaxSlots];
#pragma unroll
    for (int c = 0; c < kMaxSlots; ++c) acc[c] = 0.0f;
    if (tm * 16 < M) {
    const int bq = static_cast<int>(m.bpw_quarters);
    const int n_tiles_k = K >> 4;
    const int kt_per_warp = (n_tiles_k + kKWarps - 1) / kKWarps;
    const int kt0 = kw * kt_per_warp;
    const int kt1 = (kt0 + kt_per_warp < n_tiles_k) ? (kt0 + kt_per_warp) : n_tiles_k;
    const size_t tile_bytes = static_cast<size_t>(bq) * 8u;
    const int row_stream_bytes = static_cast<int>(static_cast<size_t>(n_tiles_k) * tile_bytes);
    const uint8_t* row_stream = w_bits + m.bit_offset_bytes + static_cast<size_t>(tm) * row_stream_bytes;
    const int row = lane >> 1;
    const int half = lane & 1;

    const uint4* xr0 = reinterpret_cast<const uint4*>(x_rot_f16 + static_cast<size_t>(slots[0]) * K);
    const uint4* xr1 = (cnt > 1) ? reinterpret_cast<const uint4*>(x_rot_f16 + static_cast<size_t>(slots[1]) * K) : xr0;
    const uint4* xr2 = (cnt > 2) ? reinterpret_cast<const uint4*>(x_rot_f16 + static_cast<size_t>(slots[2]) * K) : xr0;
    const uint4* xr3 = (cnt > 3) ? reinterpret_cast<const uint4*>(x_rot_f16 + static_cast<size_t>(slots[3]) * K) : xr0;
    const uint4* xr4 = (kMaxSlots > 4 && cnt > 4) ? reinterpret_cast<const uint4*>(x_rot_f16 + static_cast<size_t>(slots[kMaxSlots > 4 ? 4 : 0]) * K) : xr0;
    const uint4* xr5 = (kMaxSlots > 5 && cnt > 5) ? reinterpret_cast<const uint4*>(x_rot_f16 + static_cast<size_t>(slots[kMaxSlots > 5 ? 5 : 0]) * K) : xr0;

    auto run_k_loop = [&](auto c_tag) {
      constexpr int C = decltype(c_tag)::value;
      auto dot_all = [&](ts_half2_v w01, ts_half2_v w23, ts_half2_v w45, ts_half2_v w67, int xoff) {
        {
          const uint4 xv = xr0[xoff];
          acc[0] = ts_fdot2(w01, ts_bit_cast<ts_half2_v>(xv.x), acc[0]);
          acc[0] = ts_fdot2(w23, ts_bit_cast<ts_half2_v>(xv.y), acc[0]);
          acc[0] = ts_fdot2(w45, ts_bit_cast<ts_half2_v>(xv.z), acc[0]);
          acc[0] = ts_fdot2(w67, ts_bit_cast<ts_half2_v>(xv.w), acc[0]);
        }
        if constexpr (C > 1) {
          const uint4 xv = xr1[xoff];
          acc[1] = ts_fdot2(w01, ts_bit_cast<ts_half2_v>(xv.x), acc[1]);
          acc[1] = ts_fdot2(w23, ts_bit_cast<ts_half2_v>(xv.y), acc[1]);
          acc[1] = ts_fdot2(w45, ts_bit_cast<ts_half2_v>(xv.z), acc[1]);
          acc[1] = ts_fdot2(w67, ts_bit_cast<ts_half2_v>(xv.w), acc[1]);
        }
        if constexpr (C > 2) {
          const uint4 xv = xr2[xoff];
          acc[2] = ts_fdot2(w01, ts_bit_cast<ts_half2_v>(xv.x), acc[2]);
          acc[2] = ts_fdot2(w23, ts_bit_cast<ts_half2_v>(xv.y), acc[2]);
          acc[2] = ts_fdot2(w45, ts_bit_cast<ts_half2_v>(xv.z), acc[2]);
          acc[2] = ts_fdot2(w67, ts_bit_cast<ts_half2_v>(xv.w), acc[2]);
        }
        if constexpr (C > 3) {
          const uint4 xv = xr3[xoff];
          acc[3] = ts_fdot2(w01, ts_bit_cast<ts_half2_v>(xv.x), acc[3]);
          acc[3] = ts_fdot2(w23, ts_bit_cast<ts_half2_v>(xv.y), acc[3]);
          acc[3] = ts_fdot2(w45, ts_bit_cast<ts_half2_v>(xv.z), acc[3]);
          acc[3] = ts_fdot2(w67, ts_bit_cast<ts_half2_v>(xv.w), acc[3]);
        }
        if constexpr (kMaxSlots > 4 && C > 4) {
          const uint4 xv = xr4[xoff];
          constexpr int k4 = (kMaxSlots > 4) ? 4 : 0;
          acc[k4] = ts_fdot2(w01, ts_bit_cast<ts_half2_v>(xv.x), acc[k4]);
          acc[k4] = ts_fdot2(w23, ts_bit_cast<ts_half2_v>(xv.y), acc[k4]);
          acc[k4] = ts_fdot2(w45, ts_bit_cast<ts_half2_v>(xv.z), acc[k4]);
          acc[k4] = ts_fdot2(w67, ts_bit_cast<ts_half2_v>(xv.w), acc[k4]);
        }
        if constexpr (kMaxSlots > 5 && C > 5) {
          const uint4 xv = xr5[xoff];
          constexpr int k5 = (kMaxSlots > 5) ? 5 : 0;
          acc[k5] = ts_fdot2(w01, ts_bit_cast<ts_half2_v>(xv.x), acc[k5]);
          acc[k5] = ts_fdot2(w23, ts_bit_cast<ts_half2_v>(xv.y), acc[k5]);
          acc[k5] = ts_fdot2(w45, ts_bit_cast<ts_half2_v>(xv.z), acc[k5]);
          acc[k5] = ts_fdot2(w67, ts_bit_cast<ts_half2_v>(xv.w), acc[k5]);
        }
      };

      if (bq == 16) {
        // Wave 43: 3-stage global prefetch (p1, p2) + packed-current (c01..c67) /
        // unpacked-next (nw0..nw7) pipelined s_sval gathers.
        auto load_bq16 = [&](int tk) -> uint32_t {
          const size_t off = static_cast<size_t>(tk) << 7;
          return octane_nt_u32(&reinterpret_cast<const uint32_t*>(row_stream + off)[lane]);
        };
        const size_t off0 = static_cast<size_t>(kt0) << 7;
        const uint32_t p0 = load_bq16(kt0);
        uint32_t p1 = (kt0 + 1 < kt1) ? load_bq16(kt0 + 1) : 0u;
        uint32_t c_cur = (lane == 0 && kt0 > 0) ? static_cast<uint32_t>(octane_nt_u8(&row_stream[off0 - 1])) : 0u;
        const int src_lane = (lane + 31) & 31;
        uint32_t c01, c23, c45, c67;
        {
          const uint32_t w = octane_bswap32(p0);
          const uint32_t wp = ts_shfl(w, src_lane);
          const uint32_t carry = (lane == 0) ? c_cur : (wp & 0xFFu);
          c_cur = wp & 0xFFu;
          const uint32_t w2 = static_cast<uint32_t>(s_sval[w >> 20]);
          const uint32_t w3 = static_cast<uint32_t>(s_sval[(w >> 16) & 0xFFFu]);
          const uint32_t w4 = static_cast<uint32_t>(s_sval[(w >> 12) & 0xFFFu]);
          const uint32_t w5 = static_cast<uint32_t>(s_sval[(w >>  8) & 0xFFFu]);
          const uint32_t w6 = static_cast<uint32_t>(s_sval[(w >>  4) & 0xFFFu]);
          const uint32_t w7 = static_cast<uint32_t>(s_sval[ w        & 0xFFFu]);
          const uint32_t w0 = static_cast<uint32_t>(s_sval[((carry << 4) | (w >> 28)) & 0xFFFu]);
          const uint32_t w1 = static_cast<uint32_t>(s_sval[((carry & 0xFu) << 8) | (w >> 24)]);
          c01 = w0 | (w1 << 16);
          c23 = w2 | (w3 << 16);
          c45 = w4 | (w5 << 16);
          c67 = w6 | (w7 << 16);
        }
        for (int tk = kt0; tk < kt1; ++tk) {
          const uint32_t p2 = (tk + 2 < kt1) ? load_bq16(tk + 2) : 0u;
          uint32_t nw0 = 0u, nw1 = 0u, nw2 = 0u, nw3 = 0u, nw4 = 0u, nw5 = 0u, nw6 = 0u, nw7 = 0u;
          if (tk + 1 < kt1) {
            const uint32_t w = octane_bswap32(p1);
            const uint32_t wp = ts_shfl(w, src_lane);
            const uint32_t carry = (lane == 0) ? c_cur : (wp & 0xFFu);
            c_cur = wp & 0xFFu;
            nw2 = static_cast<uint32_t>(s_sval[w >> 20]);
            nw3 = static_cast<uint32_t>(s_sval[(w >> 16) & 0xFFFu]);
            nw4 = static_cast<uint32_t>(s_sval[(w >> 12) & 0xFFFu]);
            nw5 = static_cast<uint32_t>(s_sval[(w >>  8) & 0xFFFu]);
            nw6 = static_cast<uint32_t>(s_sval[(w >>  4) & 0xFFFu]);
            nw7 = static_cast<uint32_t>(s_sval[ w        & 0xFFFu]);
            nw0 = static_cast<uint32_t>(s_sval[((carry << 4) | (w >> 28)) & 0xFFFu]);
            nw1 = static_cast<uint32_t>(s_sval[((carry & 0xFu) << 8) | (w >> 24)]);
          }
          __asm__ volatile("" ::: "memory");
          dot_all(ts_bit_cast<ts_half2_v>(c01),
                  ts_bit_cast<ts_half2_v>(c23),
                  ts_bit_cast<ts_half2_v>(c45),
                  ts_bit_cast<ts_half2_v>(c67),
                  (tk << 1) | half);
          c01 = nw0 | (nw1 << 16);
          c23 = nw2 | (nw3 << 16);
          c45 = nw4 | (nw5 << 16);
          c67 = nw6 | (nw7 << 16);
          p1 = p2;
        }
      } else if (bq < 16) {
        // Zero-s_tile register-shuffle fast path: tile_words = bq*2 <= 30, so carry (lane 0) + all tile words
        // (lanes 1..tile_words) fit in 1 VGPR per lane with max(wi1 + 1) <= 31 (zero s_tile LDS, zero wave barrier!).
        const OctaneBqParams bp = make_bq_params(bq);
        const int g0 = (row << 2) | (half << 1);
        const int bf0 = g0 * bq + bp.e0_m12 + 32;
        const int bf1 = bf0 + bq;
        const int wi0 = bf0 >> 5, bo0 = bf0 & 31;
        const int wi1 = bf1 >> 5, bo1 = bf1 & 31;
        const int sh1 = 20 - bp.d1, sh2 = 20 - bp.d2, sh3 = 20 - bp.d3;
        const int tile_words = bq * 2;
        auto load_shfl_raw = [&](int tk) -> uint32_t {
          const uint32_t* tile32 = reinterpret_cast<const uint32_t*>(
              row_stream + static_cast<size_t>(tk) * static_cast<size_t>(tile_words) * 4u);
          if (lane == 0) {
            return (tk > 0) ? octane_nt_u32(&tile32[-1]) : 0u;
          }
          return (lane <= tile_words) ? octane_nt_u32(&tile32[lane - 1]) : 0u;
        };
        const uint32_t p0 = load_shfl_raw(kt0);
        uint32_t p1 = (kt0 + 1 < kt1) ? load_shfl_raw(kt0 + 1) : 0u;
        uint32_t c01, c23, c45, c67;
        {
          const uint32_t w_shfl = octane_bswap32(p0);
          const uint32_t top0 = octane_funnelshift_l(ts_shfl(w_shfl, wi0), ts_shfl(w_shfl, wi0 + 1), bo0);
          const uint32_t top1 = octane_funnelshift_l(ts_shfl(w_shfl, wi1), ts_shfl(w_shfl, wi1 + 1), bo1);
          const uint32_t w0 = static_cast<uint32_t>(s_sval[(top0 >> 20) & 4095u]);
          const uint32_t w1 = static_cast<uint32_t>(s_sval[(top0 >> sh1) & 4095u]);
          const uint32_t w2 = static_cast<uint32_t>(s_sval[(top0 >> sh2) & 4095u]);
          const uint32_t w3 = static_cast<uint32_t>(s_sval[(top0 >> sh3) & 4095u]);
          const uint32_t w4 = static_cast<uint32_t>(s_sval[(top1 >> 20) & 4095u]);
          const uint32_t w5 = static_cast<uint32_t>(s_sval[(top1 >> sh1) & 4095u]);
          const uint32_t w6 = static_cast<uint32_t>(s_sval[(top1 >> sh2) & 4095u]);
          const uint32_t w7 = static_cast<uint32_t>(s_sval[(top1 >> sh3) & 4095u]);
          c01 = w0 | (w1 << 16);
          c23 = w2 | (w3 << 16);
          c45 = w4 | (w5 << 16);
          c67 = w6 | (w7 << 16);
        }
        for (int tk = kt0; tk < kt1; ++tk) {
          const uint32_t p2 = (tk + 2 < kt1) ? load_shfl_raw(tk + 2) : 0u;
          uint32_t nw0 = 0u, nw1 = 0u, nw2 = 0u, nw3 = 0u, nw4 = 0u, nw5 = 0u, nw6 = 0u, nw7 = 0u;
          if (tk + 1 < kt1) {
            const uint32_t w_shfl = octane_bswap32(p1);
            const uint32_t top0 = octane_funnelshift_l(ts_shfl(w_shfl, wi0), ts_shfl(w_shfl, wi0 + 1), bo0);
            const uint32_t top1 = octane_funnelshift_l(ts_shfl(w_shfl, wi1), ts_shfl(w_shfl, wi1 + 1), bo1);
            nw0 = static_cast<uint32_t>(s_sval[(top0 >> 20) & 4095u]);
            nw1 = static_cast<uint32_t>(s_sval[(top0 >> sh1) & 4095u]);
            nw2 = static_cast<uint32_t>(s_sval[(top0 >> sh2) & 4095u]);
            nw3 = static_cast<uint32_t>(s_sval[(top0 >> sh3) & 4095u]);
            nw4 = static_cast<uint32_t>(s_sval[(top1 >> 20) & 4095u]);
            nw5 = static_cast<uint32_t>(s_sval[(top1 >> sh1) & 4095u]);
            nw6 = static_cast<uint32_t>(s_sval[(top1 >> sh2) & 4095u]);
            nw7 = static_cast<uint32_t>(s_sval[(top1 >> sh3) & 4095u]);
          }
          __asm__ volatile("" ::: "memory");
          dot_all(ts_bit_cast<ts_half2_v>(c01),
                  ts_bit_cast<ts_half2_v>(c23),
                  ts_bit_cast<ts_half2_v>(c45),
                  ts_bit_cast<ts_half2_v>(c67),
                  (tk << 1) | half);
          c01 = nw0 | (nw1 << 16);
          c23 = nw2 | (nw3 << 16);
          c45 = nw4 | (nw5 << 16);
          c67 = nw6 | (nw7 << 16);
          p1 = p2;
        }
      } else if (bq <= 20) {
        const OctaneBqParams bp = make_bq_params(bq);
        const int g0 = (row << 2) | (half << 1);
        const int bit0 = g0 * bq;
        const int tile_words = bq * 2;
        uint32_t* wt = s_tile[warp];
        auto load_stile_raw = [&](int tk, uint32_t& tw_c, uint32_t& tw0, uint32_t& tw1) {
          const uint32_t* tile32 = reinterpret_cast<const uint32_t*>(
              row_stream + static_cast<size_t>(tk) * static_cast<size_t>(tile_words) * 4u);
          tw_c = (lane == 0 && tk > 0) ? octane_nt_u32(&tile32[-1]) : 0u;
          tw0 = (lane < tile_words) ? octane_nt_u32(&tile32[lane]) : 0u;
          tw1 = (lane + 32 < tile_words) ? octane_nt_u32(&tile32[lane + 32]) : 0u;
        };
        uint32_t tw_c = 0u, tw0 = 0u, tw1 = 0u;
        load_stile_raw(kt0, tw_c, tw0, tw1);
        for (int tk = kt0; tk < kt1; ++tk) {
          uint32_t n_c = 0u, n_0 = 0u, n_1 = 0u;
          if (tk + 1 < kt1) load_stile_raw(tk + 1, n_c, n_0, n_1);
          if (lane == 0) wt[0] = octane_bswap32(tw_c);
          if (lane < tile_words) wt[lane + 1] = octane_bswap32(tw0);
          if (lane + 32 < tile_words) wt[lane + 33] = octane_bswap32(tw1);
          ts_wave_barrier();
          uint16_t w0[4], w1[4];
          octane_decode4_from_stile(wt, bit0, bp, s_sval, w0);
          octane_decode4_from_stile(wt, bit0 + bq, bp, s_sval, w1);
          dot_all(ts_bit_cast<ts_half2_v>(static_cast<uint32_t>(w0[0]) | (static_cast<uint32_t>(w0[1]) << 16)),
                  ts_bit_cast<ts_half2_v>(static_cast<uint32_t>(w0[2]) | (static_cast<uint32_t>(w0[3]) << 16)),
                  ts_bit_cast<ts_half2_v>(static_cast<uint32_t>(w1[0]) | (static_cast<uint32_t>(w1[1]) << 16)),
                  ts_bit_cast<ts_half2_v>(static_cast<uint32_t>(w1[2]) | (static_cast<uint32_t>(w1[3]) << 16)),
                  (tk << 1) | half);
          tw_c = n_c;
          tw0 = n_0;
          tw1 = n_1;
        }
      } else {
        const OctaneBqParams bp = make_bq_params(bq);
        const int step_bits = 64 * bq;
        const int g0 = (row << 2) | (half << 1);
        int bs0 = kt0 * step_bits + g0 * bq;
        for (int tk = kt0; tk < kt1; ++tk) {
          uint16_t w0[4], w1[4];
          octane_decode4_u16_fast(row_stream, row_stream_bytes, bs0, bp, s_sval, w0);
          octane_decode4_u16_fast(row_stream, row_stream_bytes, bs0 + bq, bp, s_sval, w1);
          dot_all(ts_bit_cast<ts_half2_v>(static_cast<uint32_t>(w0[0]) | (static_cast<uint32_t>(w0[1]) << 16)),
                  ts_bit_cast<ts_half2_v>(static_cast<uint32_t>(w0[2]) | (static_cast<uint32_t>(w0[3]) << 16)),
                  ts_bit_cast<ts_half2_v>(static_cast<uint32_t>(w1[0]) | (static_cast<uint32_t>(w1[1]) << 16)),
                  ts_bit_cast<ts_half2_v>(static_cast<uint32_t>(w1[2]) | (static_cast<uint32_t>(w1[3]) << 16)),
                  (tk << 1) | half);
          bs0 += step_bits;
        }
      }
    };

    if (cnt > 0 && kt0 < kt1) {
      switch (cnt) {
        case 1: run_k_loop(OctaneIntTag<1>{}); break;
        case 2: run_k_loop(OctaneIntTag<2>{}); break;
        case 3: run_k_loop(OctaneIntTag<3>{}); break;
        case 4: run_k_loop(OctaneIntTag<4>{}); break;
        default:
          if constexpr (kMaxSlots > 4) {
            if (cnt == 5) {
              run_k_loop(OctaneIntTag<5>{});
            } else {
              run_k_loop(OctaneIntTag<kMaxSlots>{});
            }
          } else {
            run_k_loop(OctaneIntTag<4>{});
          }
          break;
      }
    }

    if constexpr (kKWarps == 1) {
      const int out_row = tm * 16 + row;
      for (int c = 0; c < cnt; ++c) {
        const float sum = acc[c] + ts_shfl_xor(acc[c], 1);
        if (half == 0 && out_row < M) {
          y_rot[static_cast<size_t>(slots[c]) * M + out_row] = sum * scale;
        }
      }
    } else {
      for (int c = 0; c < cnt; ++c) {
        acc[c] += ts_shfl_xor(acc[c], 1);
        if (half == 0) s_red[c][tr_local][kw][row] = acc[c];
      }
    }
    }
    if constexpr (kKWarps > 1) {
      __syncthreads();
      if (tid < kTileRows * 16) {
        const int tr = tid >> 4;
        const int r = tid & 15;
        const int out_row = (tm_base + tr) * 16 + r;
        if (out_row < M) {
          for (int c = 0; c < cnt; ++c) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < kKWarps; ++k) sum += s_red[c][tr][k][r];
            y_rot[static_cast<size_t>(slots[c]) * M + out_row] = sum * scale;
          }
        }
      }
      if (rem) __syncthreads();
    }
  }
}

// Graph-capturable small-batch (tokens 2..8, total_slots <= 64) unique-expert deduplicator!
// Groups slots that share the same expert so each active expert's weights are decoded ONCE and dotted against all its tokens.
__global__ void TS_LAUNCH_BOUNDS(32) octane_moe_dedup_smallb_kernel(
    const int32_t* __restrict__ topk_ids, int total_slots,
    int32_t* __restrict__ u_expert,
    int32_t* __restrict__ u_cnt,
    int32_t* __restrict__ u_slots,  // [total_slots][8]
    int32_t* __restrict__ u_num) {
  if (threadIdx.x != 0) return;
  int n = 0;
  for (int s = 0; s < total_slots; ++s) {
    const int e = topk_ids[s];
    int found = -1;
    for (int u = 0; u < n; ++u) {
      if (u_expert[u] == e && u_cnt[u] < 8) {
        found = u;
        break;
      }
    }
    if (found >= 0) {
      const int c = u_cnt[found];
      u_slots[found * 8 + c] = s;
      u_cnt[found] = c + 1;
    } else {
      u_expert[n] = e;
      u_cnt[n] = 1;
      u_slots[n * 8] = s;
      ++n;
    }
  }
  u_num[0] = n;
}

// Wave 9 Grouped Small-Batch (B=2..8, spec verify!) GEMV: decodes each unique expert ONCE, dots against all 1..8 slots!
// Grid: dim3((M + 127) / 128, total_slots), Block: dim3(256) (8 tile-rows x 1 warp/tile-row, ZERO K-split barrier!).
__global__ void TS_LAUNCH_BOUNDS(256) octane_moe_gemv_lds_grouped_kernel(
    const uint8_t* __restrict__ w_bits,
    const OctaneExpertMeta* __restrict__ metas,
    const uint16_t* __restrict__ lut4096_f16,
    const int32_t* __restrict__ u_expert,
    const int32_t* __restrict__ u_cnt,
    const int32_t* __restrict__ u_slots,
    const int32_t* __restrict__ u_num,
    const uint16_t* __restrict__ x_rot_f16,
    float* __restrict__ y_rot,
    int M, int K) {
  const int u = static_cast<int>(blockIdx.y);
  if (u >= u_num[0]) return;

  __shared__ uint16_t s_sval[4096];  // 8 KB in LDS -> 8 blocks/CU!
  const int tid = static_cast<int>(threadIdx.x);
  const int e = u_expert[u];
  const int cnt = u_cnt[u];
  const OctaneExpertMeta m = metas[e];
  const float scale = f16_bits_to_f32(m.scale_f16);
  const int warp = tid >> 5;  // 0..7 -> 8 tile-rows per block!
  const int lane = tid & 31;
  const int tm = static_cast<int>(blockIdx.x) * 8 + warp;
  const int row = lane >> 1;
  const int half = lane & 1;
  const int out_row = tm * 16 + row;

  int slots[8];
#pragma unroll
  for (int c = 0; c < 8; ++c) slots[c] = (c < cnt) ? u_slots[u * 8 + c] : 0;

  if (scale == 0.0f) {
    if (out_row < M && half == 0) {
      for (int c = 0; c < cnt; ++c) y_rot[static_cast<size_t>(slots[c]) * M + out_row] = 0.0f;
    }
    return;
  }

  const uint4* lut_v4 = reinterpret_cast<const uint4*>(lut4096_f16);
  uint4* sval_v4 = reinterpret_cast<uint4*>(s_sval);
  sval_v4[tid] = lut_v4[tid];
  sval_v4[tid + 256] = lut_v4[tid + 256];
  __syncthreads();

  if (out_row >= M) return;

  const int bq = static_cast<int>(m.bpw_quarters);
  const int n_tiles_k = K >> 4;
  const size_t tile_bytes = static_cast<size_t>(bq) * 8u;
  const int row_stream_bytes = static_cast<int>(static_cast<size_t>(n_tiles_k) * tile_bytes);
  const uint8_t* row_stream = w_bits + m.bit_offset_bytes + static_cast<size_t>(tm) * row_stream_bytes;

  float acc[8];
#pragma unroll
  for (int c = 0; c < 8; ++c) acc[c] = 0.0f;

  if (bq == 16) {
    for (int tk = 0; tk < n_tiles_k; ++tk) {
      uint16_t wh[8];
      octane_decode16_row_u16(row_stream, tk, lane, s_sval, wh);
      const ts_half2_v w01 = ts_bit_cast<ts_half2_v>(static_cast<uint32_t>(wh[0]) | (static_cast<uint32_t>(wh[1]) << 16));
      const ts_half2_v w23 = ts_bit_cast<ts_half2_v>(static_cast<uint32_t>(wh[2]) | (static_cast<uint32_t>(wh[3]) << 16));
      const ts_half2_v w45 = ts_bit_cast<ts_half2_v>(static_cast<uint32_t>(wh[4]) | (static_cast<uint32_t>(wh[5]) << 16));
      const ts_half2_v w67 = ts_bit_cast<ts_half2_v>(static_cast<uint32_t>(wh[6]) | (static_cast<uint32_t>(wh[7]) << 16));
      const int xoff = (tk << 1) | half;
      for (int c = 0; c < cnt; ++c) {
        const uint4 xv = reinterpret_cast<const uint4*>(x_rot_f16 + static_cast<size_t>(slots[c]) * K)[xoff];
        float a = acc[c];
        a = ts_fdot2(w01, ts_bit_cast<ts_half2_v>(xv.x), a);
        a = ts_fdot2(w23, ts_bit_cast<ts_half2_v>(xv.y), a);
        a = ts_fdot2(w45, ts_bit_cast<ts_half2_v>(xv.z), a);
        a = ts_fdot2(w67, ts_bit_cast<ts_half2_v>(xv.w), a);
        acc[c] = a;
      }
    }
  } else {
    const OctaneBqParams bp = make_bq_params(bq);
    const int step_bits = 64 * bq;
    const int g0 = (row << 2) | (half << 1);
    int bs0 = g0 * bq;
    for (int tk = 0; tk < n_tiles_k; ++tk) {
      uint16_t w0[4], w1[4];
      octane_decode4_u16_fast(row_stream, row_stream_bytes, bs0, bp, s_sval, w0);
      octane_decode4_u16_fast(row_stream, row_stream_bytes, bs0 + bq, bp, s_sval, w1);
      const ts_half2_v w01 = ts_bit_cast<ts_half2_v>(static_cast<uint32_t>(w0[0]) | (static_cast<uint32_t>(w0[1]) << 16));
      const ts_half2_v w23 = ts_bit_cast<ts_half2_v>(static_cast<uint32_t>(w0[2]) | (static_cast<uint32_t>(w0[3]) << 16));
      const ts_half2_v w45 = ts_bit_cast<ts_half2_v>(static_cast<uint32_t>(w1[0]) | (static_cast<uint32_t>(w1[1]) << 16));
      const ts_half2_v w67 = ts_bit_cast<ts_half2_v>(static_cast<uint32_t>(w1[2]) | (static_cast<uint32_t>(w1[3]) << 16));
      const int xoff = (tk << 1) | half;
      for (int c = 0; c < cnt; ++c) {
        const uint4 xv = reinterpret_cast<const uint4*>(x_rot_f16 + static_cast<size_t>(slots[c]) * K)[xoff];
        float a = acc[c];
        a = ts_fdot2(w01, ts_bit_cast<ts_half2_v>(xv.x), a);
        a = ts_fdot2(w23, ts_bit_cast<ts_half2_v>(xv.y), a);
        a = ts_fdot2(w45, ts_bit_cast<ts_half2_v>(xv.z), a);
        a = ts_fdot2(w67, ts_bit_cast<ts_half2_v>(xv.w), a);
        acc[c] = a;
      }
      bs0 += step_bits;
    }
  }

  for (int c = 0; c < cnt; ++c) {
    const float sum = acc[c] + ts_shfl_xor(acc[c], 1);
    if (half == 0) y_rot[static_cast<size_t>(slots[c]) * M + out_row] = sum * scale;
  }
}

// Fallback MoE decode GEMV (for K > 2048 or non-power-of-2 K).
// Grid: dim3(M / 16, total_slots), Block: dim3(128)
__global__ void TS_LAUNCH_BOUNDS(128) octane_moe_gemv_slot_kernel(
    const uint8_t* __restrict__ w_bits,
    const OctaneExpertMeta* __restrict__ metas,
    const uint16_t* __restrict__ lut4096_f16,
    const int32_t* __restrict__ topk_ids,
    const uint16_t* __restrict__ x_rot_f16,
    float* __restrict__ y_rot,
    int total_slots, int M, int K) {
  const int tid = static_cast<int>(threadIdx.x);
  const int slot = static_cast<int>(blockIdx.y);
  if (slot >= total_slots) return;
  const int tm = static_cast<int>(blockIdx.x);
  const int dr = tid >> 3;        // 0..15 (16 rows per block)
  const int lane8 = tid & 7;      // 0..7  (8 threads per row)
  const int k_par = lane8 >> 2;   // 0..1  (even/odd tile tk)
  const int g4 = lane8 & 3;       // 0..3  (4 groups of 4 weights per tile)
  const int row = tm * 16 + dr;
  if (row >= M) return;

  const int e = topk_ids[slot];
  const OctaneExpertMeta m = metas[e];
  const float scale = f16_bits_to_f32(m.scale_f16);
  const int bq = static_cast<int>(m.bpw_quarters);
  const int n_tiles_k = K >> 4;
  const int step_bits = 64 * bq;
  const size_t tile_bytes = static_cast<size_t>(bq) * 8u;
  const int row_stream_bytes = static_cast<int>(static_cast<size_t>(n_tiles_k) * tile_bytes);
  const uint8_t* row_stream = w_bits + m.bit_offset_bytes + static_cast<size_t>(tm) * row_stream_bytes;
  const uint2* xr_h4 = reinterpret_cast<const uint2*>(x_rot_f16 + static_cast<size_t>(slot) * K);

  float acc = 0.0f;
  if (scale != 0.0f) {
    int bit_start = k_par * step_bits + (dr * 4 + g4) * bq;
    const int step2 = step_bits << 1;
    for (int tk = k_par; tk < n_tiles_k; tk += 2) {
      uint16_t wh[4];
      octane_decode4_u16(row_stream, row_stream_bytes, bit_start, bq, lut4096_f16, wh);
      const uint2 xv = xr_h4[(tk << 2) | g4];
      const ts_half2_v w01 = ts_bit_cast<ts_half2_v>(static_cast<uint32_t>(wh[0]) | (static_cast<uint32_t>(wh[1]) << 16));
      const ts_half2_v w23 = ts_bit_cast<ts_half2_v>(static_cast<uint32_t>(wh[2]) | (static_cast<uint32_t>(wh[3]) << 16));
      const ts_half2_v x01 = ts_bit_cast<ts_half2_v>(xv.x);
      const ts_half2_v x23 = ts_bit_cast<ts_half2_v>(xv.y);
      acc = ts_fdot2(w01, x01, acc);
      acc = ts_fdot2(w23, x23, acc);
      bit_start += step2;
    }
  }

  acc += ts_shfl_xor(acc, 4);
  acc += ts_shfl_xor(acc, 2);
  acc += ts_shfl_xor(acc, 1);
  if (lane8 == 0) y_rot[static_cast<size_t>(slot) * M + row] = acc * scale;
}

// Fused WHT_out + SiLU pack for gate_up (M = 2*half_m is a power of 2, e.g. 1024 -> 1 block per slot!).
__global__ void octane_moe_wht_out_silu_kernel(
    const float* __restrict__ y_rot,
    const int32_t* __restrict__ topk_ids,
    const OctaneExpertMeta* __restrict__ metas,
    uint16_t* __restrict__ act,
    int total_slots, int M) {
  const int slot = static_cast<int>(blockIdx.x);
  if (slot >= total_slots) return;
  const int e = topk_ids[slot];
  const uint64_t seed = metas[e].seed_out;
  const int half_m = M >> 1;

  extern __shared__ float s_buf[];
  const int tid = static_cast<int>(threadIdx.x);
  const int bdim = static_cast<int>(blockDim.x);
  const float* in_row = y_rot + static_cast<size_t>(slot) * M;
  uint16_t* out_row = act + static_cast<size_t>(slot) * half_m;

  if (seed != 0ULL && (M & (M - 1)) == 0 && M >= 16) {
    for (int i = tid; i < M; i += bdim) s_buf[i] = in_row[i];
    __syncthreads();
    wht_shared_inplace(s_buf, M, tid, bdim);
    const float inv_sqrt = rsqrtf(static_cast<float>(M));
    for (int d = tid; d < half_m; d += bdim) {
      const float g = s_buf[d] * inv_sqrt * rademacher_sign(seed, static_cast<uint32_t>(d));
      const float u = s_buf[half_m + d] * inv_sqrt * rademacher_sign(seed, static_cast<uint32_t>(half_m + d));
      out_row[d] = static_cast<uint16_t>(dev::to_bf16(dev::silu(g) * u));
    }
  } else {
    for (int d = tid; d < half_m; d += bdim) {
      out_row[d] = static_cast<uint16_t>(dev::to_bf16(dev::silu(in_row[d]) * in_row[half_m + d]));
    }
  }
}

__global__ void octane_moe_wht_out_slot_kernel(
    const float* __restrict__ y_rot,
    const int32_t* __restrict__ topk_ids,
    const OctaneExpertMeta* __restrict__ metas,
    float* __restrict__ y_out,
    int total_slots, int M,
    const uint32_t* __restrict__ neg_out = nullptr) {
  const int slot = static_cast<int>(blockIdx.y);
  if (slot >= total_slots) return;
  const int e = topk_ids[slot];
  const uint64_t seed = metas[e].seed_out;
  const int n_blk = static_cast<int>(pow2_div(static_cast<uint32_t>(M)));
  const int base = static_cast<int>(blockIdx.x) * n_blk;
  if (base >= M) return;

  extern __shared__ float s_buf[];
  const int tid = static_cast<int>(threadIdx.x);
  const int bdim = static_cast<int>(blockDim.x);
  const float* in_row = y_rot + static_cast<size_t>(slot) * M + base;
  float* out_row = y_out + static_cast<size_t>(slot) * M + base;

  if (seed == 0ULL || n_blk < 16) {
    for (int i = tid; i < n_blk; i += bdim) out_row[i] = in_row[i];
    return;
  }
  const float inv_sqrt = rsqrtf(static_cast<float>(n_blk));
#if TS_WARP_SIZE == 32
  if (bdim == 256 && n_blk == 2048 && neg_out != nullptr) {
    // 1-barrier register-shuffle WHT-2048 + sign_out for B=2..8 spec decode/verify.
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float v[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float x = in_row[(k << 8) + tid];
#pragma unroll
      for (int h = 1; h < 32; h <<= 1) {
        const float p = ts_shfl_xor(x, h);
        x = (lane & h) ? (p - x) : (x + p);
      }
      v[k] = x;
    }
    wht_radix8_inplace(v);
#pragma unroll
    for (int k = 0; k < 8; ++k) s_buf[(k << 8) + tid] = v[k];
    __syncthreads();
    const int wbase = (warp << 8) + lane;
#pragma unroll
    for (int w = 0; w < 8; ++w) v[w] = s_buf[wbase + (w << 5)];
    wht_radix8_inplace(v);
    const uint32_t* nm = neg_out + static_cast<size_t>(e) * (M >> 5);
    const int nm_base = (base >> 5) + (warp << 3);
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      out_row[wbase + (w << 5)] = apply_neg_bit(v[w] * inv_sqrt, nm[nm_base + w], lane);
    }
    return;
  }
#endif
  for (int i = tid; i < n_blk; i += bdim) s_buf[i] = in_row[i];
  __syncthreads();
  wht_shared_inplace(s_buf, n_blk, tid, bdim);
  if (neg_out != nullptr) {
    const uint32_t* nm = neg_out + static_cast<size_t>(e) * (M >> 5);
    for (int i = tid; i < n_blk; i += bdim) {
      const int idx = base + i;
      out_row[i] = apply_neg_bit(s_buf[i] * inv_sqrt, nm[idx >> 5], idx & 31);
    }
  } else {
    for (int i = tid; i < n_blk; i += bdim) {
      out_row[i] = s_buf[i] * inv_sqrt * rademacher_sign(seed, static_cast<uint32_t>(base + i));
    }
  }
}

__global__ void octane_moe_combine_kernel(
    const float* __restrict__ dn_slots,
    const float* __restrict__ topk_weights,
    const uint16_t* __restrict__ shared_out, int ld_shared,
    const uint16_t* __restrict__ shared_gate_logit, int ld_sgate,
    uint16_t* __restrict__ out, int ld_out,
    int tokens, int top_k, int D) {
  const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  const int total = tokens * D;
  if (idx >= total) return;
  const int tok = idx / D;
  const int d = idx % D;
  float sum = 0.0f;
  for (int s = 0; s < top_k; ++s) {
    const int slot = tok * top_k + s;
    sum = fmaf(topk_weights[slot], dn_slots[static_cast<size_t>(slot) * D + d], sum);
  }
  if (shared_out) {
    float sg = 1.0f;
    if (shared_gate_logit) {
      const float logit = dev::from_bf16(shared_gate_logit[static_cast<size_t>(tok) * ld_sgate]);
      sg = 1.0f / (1.0f + expf(-logit));
    }
    sum = fmaf(sg, dev::from_bf16(shared_out[static_cast<size_t>(tok) * ld_shared + d]), sum);
  }
  out[static_cast<size_t>(tok) * ld_out + d] = static_cast<uint16_t>(dev::to_bf16(sum));
}

// Vectorized 4-float/thread combine for F32 dn_slots -> BF16 out (B=2..8 spec decode).
// Block=64 -> 8 blocks/token at D=2048 (32 blocks = all 64 CUs active at B=4, 128-bit float4 loads!).
__global__ void TS_LAUNCH_BOUNDS(64) octane_moe_combine_vec4_kernel(
    const float* __restrict__ dn_slots,
    const float* __restrict__ topk_weights,
    const uint16_t* __restrict__ shared_out, int ld_shared,
    const uint16_t* __restrict__ shared_gate_logit, int ld_sgate,
    uint16_t* __restrict__ out, int ld_out,
    int tokens, int top_k, int D) {
  const int d4 = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
  const int tok = static_cast<int>(blockIdx.y);
  const int D4 = D >> 2;
  if (d4 >= D4 || tok >= tokens) return;

  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  for (int s = 0; s < top_k; ++s) {
    const int slot = tok * top_k + s;
    const float w = topk_weights[slot];
    const float4 v = reinterpret_cast<const float4*>(dn_slots + static_cast<size_t>(slot) * D)[d4];
    s0 = fmaf(w, v.x, s0);
    s1 = fmaf(w, v.y, s1);
    s2 = fmaf(w, v.z, s2);
    s3 = fmaf(w, v.w, s3);
  }
  if (shared_out) {
    float sg = 1.0f;
    if (shared_gate_logit) {
      const float logit = dev::from_bf16(shared_gate_logit[static_cast<size_t>(tok) * ld_sgate]);
      sg = 1.0f / (1.0f + __expf(-logit));
    }
    const uint2 sv = reinterpret_cast<const uint2*>(shared_out + static_cast<size_t>(tok) * ld_shared)[d4];
    s0 = fmaf(sg, __uint_as_float(sv.x << 16), s0);
    s1 = fmaf(sg, __uint_as_float(sv.x & 0xffff0000u), s1);
    s2 = fmaf(sg, __uint_as_float(sv.y << 16), s2);
    s3 = fmaf(sg, __uint_as_float(sv.y & 0xffff0000u), s3);
  }
  const uint32_t p0 = static_cast<uint32_t>(static_cast<uint16_t>(dev::to_bf16(s0))) |
                      (static_cast<uint32_t>(static_cast<uint16_t>(dev::to_bf16(s1))) << 16);
  const uint32_t p1 = static_cast<uint32_t>(static_cast<uint16_t>(dev::to_bf16(s2))) |
                      (static_cast<uint32_t>(static_cast<uint16_t>(dev::to_bf16(s3))) << 16);
  reinterpret_cast<uint2*>(out + static_cast<size_t>(tok) * ld_out)[d4] = make_uint2(p0, p1);
}

// Fused MoE combine + 4-stream hyper-connection inject + RMSNorm for M=2048, hc_count=4, T=1..8.
// Grid: (tokens), Block: 256 (8 warps, 8 BF16 elems/thread = 1 uint4), zero sub_out HBM roundtrip.
__global__ void TS_LAUNCH_BOUNDS(256) octane_moe_combine_hc_inject_rmsnorm_kernel(
    const float* __restrict__ dn_slots,
    const float* __restrict__ topk_weights,
    const uint16_t* __restrict__ shared_out, int ld_shared,
    const uint16_t* __restrict__ shared_gate_logit, int ld_sgate,
    uint16_t* __restrict__ hyper,
    const uint16_t* __restrict__ inject_logits, int ld_inj,
    const uint16_t* __restrict__ next_gain,
    uint16_t* __restrict__ hc_norm_out,
    int tokens, int top_k, float eps, float gain_bias) {
  const int tok = static_cast<int>(blockIdx.x);
  if (tok >= tokens) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
  for (int s = 0; s < top_k; ++s) {
    const int slot = tok * top_k + s;
    const float w = topk_weights[slot];
    const float4* dp = reinterpret_cast<const float4*>(dn_slots + static_cast<size_t>(slot) * 2048u);
    const float4 v0 = dp[tid * 2];
    const float4 v1 = dp[tid * 2 + 1];
    s0 = fmaf(w, v0.x, s0);
    s1 = fmaf(w, v0.y, s1);
    s2 = fmaf(w, v0.z, s2);
    s3 = fmaf(w, v0.w, s3);
    s4 = fmaf(w, v1.x, s4);
    s5 = fmaf(w, v1.y, s5);
    s6 = fmaf(w, v1.z, s6);
    s7 = fmaf(w, v1.w, s7);
  }
  if (shared_out) {
    float sg = 1.0f;
    if (shared_gate_logit) {
      const float logit = dev::from_bf16(shared_gate_logit[static_cast<size_t>(tok) * ld_sgate]);
      sg = 1.0f / (1.0f + __expf(-logit));
    }
    const uint4 sv = reinterpret_cast<const uint4*>(shared_out + static_cast<size_t>(tok) * ld_shared)[tid];
    s0 = fmaf(sg, __uint_as_float(sv.x << 16), s0);
    s1 = fmaf(sg, __uint_as_float(sv.x & 0xffff0000u), s1);
    s2 = fmaf(sg, __uint_as_float(sv.y << 16), s2);
    s3 = fmaf(sg, __uint_as_float(sv.y & 0xffff0000u), s3);
    s4 = fmaf(sg, __uint_as_float(sv.z << 16), s4);
    s5 = fmaf(sg, __uint_as_float(sv.z & 0xffff0000u), s5);
    s6 = fmaf(sg, __uint_as_float(sv.w << 16), s6);
    s7 = fmaf(sg, __uint_as_float(sv.w & 0xffff0000u), s7);
  }

  // Round combined sub_out to BF16 to match unfused combine + hc_inject_rmsnorm bit-for-bit.
  const uint32_t sb0 = octane_pack_bf16x2(s0, s1);
  const uint32_t sb1 = octane_pack_bf16x2(s2, s3);
  const uint32_t sb2 = octane_pack_bf16x2(s4, s5);
  const uint32_t sb3 = octane_pack_bf16x2(s6, s7);
  const float f0 = __uint_as_float(sb0 << 16), f1 = __uint_as_float(sb0 & 0xffff0000u);
  const float f2 = __uint_as_float(sb1 << 16), f3 = __uint_as_float(sb1 & 0xffff0000u);
  const float f4 = __uint_as_float(sb2 << 16), f5 = __uint_as_float(sb2 & 0xffff0000u);
  const float f6 = __uint_as_float(sb3 << 16), f7 = __uint_as_float(sb3 & 0xffff0000u);

  __shared__ float s_red[4][8];
#if defined(TS_DEVICE_CUDA)
  // Single-barrier 4-stream HC inject + RMSNorm (saves 3 __syncthreads() per layer).
  uint4 r_all[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const float logit = dev::from_bf16(inject_logits[static_cast<size_t>(tok) * ld_inj + c]);
    const float w = 2.0f * (1.0f / (1.0f + __expf(-logit * 0.25f)));
    const size_t base = (static_cast<size_t>(tok) * 4u + static_cast<size_t>(c)) * 2048u;
    uint4* hp4 = reinterpret_cast<uint4*>(hyper + base);

    const uint4 hv = hp4[tid];
    uint4 r;
    r.x = octane_pack_bf16x2(fmaf(w, f0, __uint_as_float(hv.x << 16)),
                             fmaf(w, f1, __uint_as_float(hv.x & 0xffff0000u)));
    r.y = octane_pack_bf16x2(fmaf(w, f2, __uint_as_float(hv.y << 16)),
                             fmaf(w, f3, __uint_as_float(hv.y & 0xffff0000u)));
    r.z = octane_pack_bf16x2(fmaf(w, f4, __uint_as_float(hv.z << 16)),
                             fmaf(w, f5, __uint_as_float(hv.z & 0xffff0000u)));
    r.w = octane_pack_bf16x2(fmaf(w, f6, __uint_as_float(hv.w << 16)),
                             fmaf(w, f7, __uint_as_float(hv.w & 0xffff0000u)));
    hp4[tid] = r;
    r_all[c] = r;

    const float v0 = __uint_as_float(r.x << 16), v1 = __uint_as_float(r.x & 0xffff0000u);
    const float v2 = __uint_as_float(r.y << 16), v3 = __uint_as_float(r.y & 0xffff0000u);
    const float v4 = __uint_as_float(r.z << 16), v5 = __uint_as_float(r.z & 0xffff0000u);
    const float v6 = __uint_as_float(r.w << 16), v7 = __uint_as_float(r.w & 0xffff0000u);
    const float ss = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3,
                     fmaf(v4, v4, fmaf(v5, v5, fmaf(v6, v6, v7 * v7)))))));
    const float wsum = ts_warp_sum(ss);
    if (lane == 0) s_red[c][warp] = wsum;
  }
  __syncthreads();

#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const float total = s_red[c][0] + s_red[c][1] + s_red[c][2] + s_red[c][3] +
                        s_red[c][4] + s_red[c][5] + s_red[c][6] + s_red[c][7];
    const float inv = rsqrtf(total * (1.0f / 2048.0f) + eps);
    const uint4 r = r_all[c];
    const float v0 = __uint_as_float(r.x << 16), v1 = __uint_as_float(r.x & 0xffff0000u);
    const float v2 = __uint_as_float(r.y << 16), v3 = __uint_as_float(r.y & 0xffff0000u);
    const float v4 = __uint_as_float(r.z << 16), v5 = __uint_as_float(r.z & 0xffff0000u);
    const float v6 = __uint_as_float(r.w << 16), v7 = __uint_as_float(r.w & 0xffff0000u);

    const size_t base = (static_cast<size_t>(tok) * 4u + static_cast<size_t>(c)) * 2048u;
    const uint4* gp4 = reinterpret_cast<const uint4*>(next_gain + static_cast<size_t>(c) * 2048u);
    uint4* op4 = reinterpret_cast<uint4*>(hc_norm_out + base);
    const uint4 gv = gp4[tid];
    uint4 ov;
    ov.x = octane_pack_bf16x2(v0 * inv * (gain_bias + __uint_as_float(gv.x << 16)),
                              v1 * inv * (gain_bias + __uint_as_float(gv.x & 0xffff0000u)));
    ov.y = octane_pack_bf16x2(v2 * inv * (gain_bias + __uint_as_float(gv.y << 16)),
                              v3 * inv * (gain_bias + __uint_as_float(gv.y & 0xffff0000u)));
    ov.z = octane_pack_bf16x2(v4 * inv * (gain_bias + __uint_as_float(gv.z << 16)),
                              v5 * inv * (gain_bias + __uint_as_float(gv.z & 0xffff0000u)));
    ov.w = octane_pack_bf16x2(v6 * inv * (gain_bias + __uint_as_float(gv.w << 16)),
                              v7 * inv * (gain_bias + __uint_as_float(gv.w & 0xffff0000u)));
    op4[tid] = ov;
  }
#else
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const float logit = dev::from_bf16(inject_logits[static_cast<size_t>(tok) * ld_inj + c]);
    const float w = 2.0f * (1.0f / (1.0f + __expf(-logit * 0.25f)));
    const size_t base = (static_cast<size_t>(tok) * 4u + static_cast<size_t>(c)) * 2048u;
    uint4* hp4 = reinterpret_cast<uint4*>(hyper + base);
    const uint4* gp4 = reinterpret_cast<const uint4*>(next_gain + static_cast<size_t>(c) * 2048u);
    uint4* op4 = reinterpret_cast<uint4*>(hc_norm_out + base);

    const uint4 hv = hp4[tid];
    uint4 r;
    r.x = octane_pack_bf16x2(fmaf(w, f0, __uint_as_float(hv.x << 16)),
                             fmaf(w, f1, __uint_as_float(hv.x & 0xffff0000u)));
    r.y = octane_pack_bf16x2(fmaf(w, f2, __uint_as_float(hv.y << 16)),
                             fmaf(w, f3, __uint_as_float(hv.y & 0xffff0000u)));
    r.z = octane_pack_bf16x2(fmaf(w, f4, __uint_as_float(hv.z << 16)),
                             fmaf(w, f5, __uint_as_float(hv.z & 0xffff0000u)));
    r.w = octane_pack_bf16x2(fmaf(w, f6, __uint_as_float(hv.w << 16)),
                             fmaf(w, f7, __uint_as_float(hv.w & 0xffff0000u)));
    hp4[tid] = r;

    const float v0 = __uint_as_float(r.x << 16), v1 = __uint_as_float(r.x & 0xffff0000u);
    const float v2 = __uint_as_float(r.y << 16), v3 = __uint_as_float(r.y & 0xffff0000u);
    const float v4 = __uint_as_float(r.z << 16), v5 = __uint_as_float(r.z & 0xffff0000u);
    const float v6 = __uint_as_float(r.w << 16), v7 = __uint_as_float(r.w & 0xffff0000u);
    const float ss = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3,
                     fmaf(v4, v4, fmaf(v5, v5, fmaf(v6, v6, v7 * v7)))))));
    const float wsum = ts_warp_sum(ss);
    if (lane == 0) s_red[c][warp] = wsum;
    __syncthreads();
    const float total = s_red[c][0] + s_red[c][1] + s_red[c][2] + s_red[c][3] +
                        s_red[c][4] + s_red[c][5] + s_red[c][6] + s_red[c][7];
    const float inv = rsqrtf(total * (1.0f / 2048.0f) + eps);

    const uint4 gv = gp4[tid];
    uint4 ov;
    ov.x = octane_pack_bf16x2(v0 * inv * (gain_bias + __uint_as_float(gv.x << 16)),
                              v1 * inv * (gain_bias + __uint_as_float(gv.x & 0xffff0000u)));
    ov.y = octane_pack_bf16x2(v2 * inv * (gain_bias + __uint_as_float(gv.y << 16)),
                              v3 * inv * (gain_bias + __uint_as_float(gv.y & 0xffff0000u)));
    ov.z = octane_pack_bf16x2(v4 * inv * (gain_bias + __uint_as_float(gv.z << 16)),
                              v5 * inv * (gain_bias + __uint_as_float(gv.z & 0xffff0000u)));
    ov.w = octane_pack_bf16x2(v6 * inv * (gain_bias + __uint_as_float(gv.w << 16)),
                              v7 * inv * (gain_bias + __uint_as_float(gv.w & 0xffff0000u)));
    op4[tid] = ov;
  }
#endif
}

#if TS_WARP_SIZE == 32
// Fused WHT_out(M=2048) + sign_out + MoE combine + 4-stream hyper-connection inject + RMSNorm for T=1..8.
// Eliminates octane_moe_wht_out_slot_kernel launch (40 launches/step) AND the entire y_out_dn HBM roundtrip!
// Also batches all 4 HC stream RMSNorm reductions into a single __syncthreads() (saves 3 barriers/layer).
__global__ void TS_LAUNCH_BOUNDS(256) octane_moe_wht_out_combine_hc_inject_rmsnorm_kernel(
    const float* __restrict__ y_rot_dn,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const OctaneExpertMeta* __restrict__ metas,
    const uint32_t* __restrict__ neg_out,
    const uint16_t* __restrict__ shared_out, int ld_shared,
    const uint16_t* __restrict__ shared_gate_logit, int ld_sgate,
    uint16_t* __restrict__ hyper,
    const uint16_t* __restrict__ inject_logits, int ld_inj,
    const uint16_t* __restrict__ next_gain,
    uint16_t* __restrict__ hc_norm_out,
    int tokens, int top_k, float eps, float gain_bias) {
  const int tok = static_cast<int>(blockIdx.x);
  if (tok >= tokens) return;

  __shared__ float s_buf[2][2048];
  __shared__ float s_red[4][8];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wbase = (warp << 8) + lane;
  const int nm_base = warp << 3;
  constexpr float inv_sqrt = 0.02209708691207961f;  // 1.0f / sqrtf(2048.0f)

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  int buf_idx = 0;

  for (int s = 0; s < top_k; ++s) {
    const int slot = tok * top_k + s;
    const int e = topk_ids[slot];
    const float wt = topk_weights[slot];
    const uint64_t seed = metas[e].seed_out;
    const float* in_row = y_rot_dn + static_cast<size_t>(slot) * 2048u;

    if (seed == 0ULL) {
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        acc[w] = fmaf(wt, in_row[wbase + (w << 5)], acc[w]);
      }
      continue;
    }

    float v[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = in_row[(k << 8) + tid];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float x = v[k];
#pragma unroll
      for (int h = 1; h < 32; h <<= 1) {
        const float p = ts_shfl_xor(x, h);
        x = (lane & h) ? (p - x) : (x + p);
      }
      v[k] = x;
    }
    wht_radix8_inplace(v);
    float* sb = s_buf[buf_idx];
#pragma unroll
    for (int k = 0; k < 8; ++k) sb[(k << 8) + tid] = v[k];
    __syncthreads();

#pragma unroll
    for (int w = 0; w < 8; ++w) v[w] = sb[wbase + (w << 5)];
    wht_radix8_inplace(v);
    const uint32_t* nm = neg_out + static_cast<size_t>(e) * (2048u >> 5);
    const float wt_scale = wt * inv_sqrt;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      acc[w] = fmaf(wt_scale, apply_neg_bit(v[w], nm[nm_base + w], lane), acc[w]);
    }
    buf_idx ^= 1;
  }

  // Transpose strided acc[0..7] -> contiguous [tid*8 .. tid*8+7] via s_buf[buf_idx] for 128-bit uint4 HC I/O.
  float* s_tr = s_buf[buf_idx];
#pragma unroll
  for (int w = 0; w < 8; ++w) s_tr[wbase + (w << 5)] = acc[w];
  __syncthreads();

  const float4 a0 = *reinterpret_cast<const float4*>(&s_tr[tid * 8]);
  const float4 a1 = *reinterpret_cast<const float4*>(&s_tr[tid * 8 + 4]);
  float s0 = a0.x, s1 = a0.y, s2 = a0.z, s3 = a0.w;
  float s4 = a1.x, s5 = a1.y, s6 = a1.z, s7 = a1.w;

  if (shared_out) {
    float sg = 1.0f;
    if (shared_gate_logit) {
      const float logit = dev::from_bf16(shared_gate_logit[static_cast<size_t>(tok) * ld_sgate]);
      sg = 1.0f / (1.0f + __expf(-logit));
    }
    const uint4 sv = reinterpret_cast<const uint4*>(shared_out + static_cast<size_t>(tok) * ld_shared)[tid];
    s0 = fmaf(sg, __uint_as_float(sv.x << 16), s0);
    s1 = fmaf(sg, __uint_as_float(sv.x & 0xffff0000u), s1);
    s2 = fmaf(sg, __uint_as_float(sv.y << 16), s2);
    s3 = fmaf(sg, __uint_as_float(sv.y & 0xffff0000u), s3);
    s4 = fmaf(sg, __uint_as_float(sv.z << 16), s4);
    s5 = fmaf(sg, __uint_as_float(sv.z & 0xffff0000u), s5);
    s6 = fmaf(sg, __uint_as_float(sv.w << 16), s6);
    s7 = fmaf(sg, __uint_as_float(sv.w & 0xffff0000u), s7);
  }

  // Round combined sub_out to BF16 to match unfused combine + hc_inject_rmsnorm bit-for-bit.
  const uint32_t sb0 = octane_pack_bf16x2(s0, s1);
  const uint32_t sb1 = octane_pack_bf16x2(s2, s3);
  const uint32_t sb2 = octane_pack_bf16x2(s4, s5);
  const uint32_t sb3 = octane_pack_bf16x2(s6, s7);
  const float f0 = __uint_as_float(sb0 << 16), f1 = __uint_as_float(sb0 & 0xffff0000u);
  const float f2 = __uint_as_float(sb1 << 16), f3 = __uint_as_float(sb1 & 0xffff0000u);
  const float f4 = __uint_as_float(sb2 << 16), f5 = __uint_as_float(sb2 & 0xffff0000u);
  const float f6 = __uint_as_float(sb3 << 16), f7 = __uint_as_float(sb3 & 0xffff0000u);

  uint4 r_all[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const float logit = dev::from_bf16(inject_logits[static_cast<size_t>(tok) * ld_inj + c]);
    const float w = 2.0f * (1.0f / (1.0f + __expf(-logit * 0.25f)));
    const size_t base = (static_cast<size_t>(tok) * 4u + static_cast<size_t>(c)) * 2048u;
    uint4* hp4 = reinterpret_cast<uint4*>(hyper + base);

    const uint4 hv = hp4[tid];
    uint4 r;
    r.x = octane_pack_bf16x2(fmaf(w, f0, __uint_as_float(hv.x << 16)),
                             fmaf(w, f1, __uint_as_float(hv.x & 0xffff0000u)));
    r.y = octane_pack_bf16x2(fmaf(w, f2, __uint_as_float(hv.y << 16)),
                             fmaf(w, f3, __uint_as_float(hv.y & 0xffff0000u)));
    r.z = octane_pack_bf16x2(fmaf(w, f4, __uint_as_float(hv.z << 16)),
                             fmaf(w, f5, __uint_as_float(hv.z & 0xffff0000u)));
    r.w = octane_pack_bf16x2(fmaf(w, f6, __uint_as_float(hv.w << 16)),
                             fmaf(w, f7, __uint_as_float(hv.w & 0xffff0000u)));
    hp4[tid] = r;
    r_all[c] = r;

    const float v0 = __uint_as_float(r.x << 16), v1 = __uint_as_float(r.x & 0xffff0000u);
    const float v2 = __uint_as_float(r.y << 16), v3 = __uint_as_float(r.y & 0xffff0000u);
    const float v4 = __uint_as_float(r.z << 16), v5 = __uint_as_float(r.z & 0xffff0000u);
    const float v6 = __uint_as_float(r.w << 16), v7 = __uint_as_float(r.w & 0xffff0000u);
    const float ss = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3,
                     fmaf(v4, v4, fmaf(v5, v5, fmaf(v6, v6, v7 * v7)))))));
    const float wsum = ts_warp_sum(ss);
    if (lane == 0) s_red[c][warp] = wsum;
  }
  __syncthreads();

#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const float total = s_red[c][0] + s_red[c][1] + s_red[c][2] + s_red[c][3] +
                        s_red[c][4] + s_red[c][5] + s_red[c][6] + s_red[c][7];
    const float inv = rsqrtf(total * (1.0f / 2048.0f) + eps);
    const uint4 r = r_all[c];
    const float v0 = __uint_as_float(r.x << 16), v1 = __uint_as_float(r.x & 0xffff0000u);
    const float v2 = __uint_as_float(r.y << 16), v3 = __uint_as_float(r.y & 0xffff0000u);
    const float v4 = __uint_as_float(r.z << 16), v5 = __uint_as_float(r.z & 0xffff0000u);
    const float v6 = __uint_as_float(r.w << 16), v7 = __uint_as_float(r.w & 0xffff0000u);

    const size_t base = (static_cast<size_t>(tok) * 4u + static_cast<size_t>(c)) * 2048u;
    const uint4* gp4 = reinterpret_cast<const uint4*>(next_gain + static_cast<size_t>(c) * 2048u);
    uint4* op4 = reinterpret_cast<uint4*>(hc_norm_out + base);
    const uint4 gv = gp4[tid];
    uint4 ov;
    ov.x = octane_pack_bf16x2(v0 * inv * (gain_bias + __uint_as_float(gv.x << 16)),
                              v1 * inv * (gain_bias + __uint_as_float(gv.x & 0xffff0000u)));
    ov.y = octane_pack_bf16x2(v2 * inv * (gain_bias + __uint_as_float(gv.y << 16)),
                              v3 * inv * (gain_bias + __uint_as_float(gv.y & 0xffff0000u)));
    ov.z = octane_pack_bf16x2(v4 * inv * (gain_bias + __uint_as_float(gv.z << 16)),
                              v5 * inv * (gain_bias + __uint_as_float(gv.z & 0xffff0000u)));
    ov.w = octane_pack_bf16x2(v6 * inv * (gain_bias + __uint_as_float(gv.w << 16)),
                              v7 * inv * (gain_bias + __uint_as_float(gv.w & 0xffff0000u)));
    op4[tid] = ov;
  }
}
#endif

// ---- MoE E >= 1 Grouped Prefill Kernels (tokens > 8 -> dequant each active expert ONCE + WMMA gemm_bf16!) ----

__global__ void octane_moe_group_tokens_kernel(
    const int32_t* __restrict__ topk_ids, int total_slots, int num_experts,
    int32_t* __restrict__ expert_offsets, int32_t* __restrict__ expert_tks,
    int32_t* __restrict__ tile_pack = nullptr, int32_t* __restrict__ num_tiles_out = nullptr,
    int32_t* __restrict__ orig_to_grp = nullptr, int tile_toks = 128) {
  __shared__ int32_t s_cnt[512];
  __shared__ int32_t s_cur[512];
  const int tid = static_cast<int>(threadIdx.x);
  for (int e = tid; e < num_experts; e += 256) s_cnt[e] = 0;
  __syncthreads();

  for (int i = tid; i < total_slots; i += 256) {
    const int e = topk_ids[i];
    if (e >= 0 && e < num_experts) atomicAdd(&s_cnt[e], 1);
  }
  __syncthreads();

  if (tid == 0) {
    int sum = 0;
    int nt = 0;
    for (int e = 0; e < num_experts; ++e) {
      expert_offsets[e] = sum;
      s_cur[e] = sum;
      const int c = s_cnt[e];
      if (tile_pack && c > 0) {
        for (int m0 = 0; m0 < c; m0 += tile_toks) {
          tile_pack[nt++] = (m0 << 12) | e;
        }
      }
      sum += c;
    }
    expert_offsets[num_experts] = sum;
    if (num_tiles_out) num_tiles_out[0] = nt;
  }
  __syncthreads();

  for (int i = tid; i < total_slots; i += 256) {
    const int e = topk_ids[i];
    if (e >= 0 && e < num_experts) {
      const int pos = atomicAdd(&s_cur[e], 1);
      expert_tks[pos] = i;
      if (orig_to_grp) orig_to_grp[i] = pos;
    } else if (orig_to_grp) {
      orig_to_grp[i] = -1;
    }
  }
}

// Gather + WHT_in -> BF16 in expert-grouped order (so each active expert's rows are contiguous for gemm_bf16!).
__global__ void octane_moe_wht_in_grouped_bf16_kernel(
    const uint16_t* __restrict__ x, int ldx,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_tks,
    const OctaneExpertMeta* __restrict__ metas,
    uint16_t* __restrict__ x_rot_bf16,
    int total_slots, int top_k, int K, int is_down,
    const uint32_t* __restrict__ neg_in = nullptr) {
  const int gpos = static_cast<int>(blockIdx.y);
  if (gpos >= total_slots) return;
  const int slot = expert_tks[gpos];
  const int e = topk_ids[slot];
  const uint64_t seed = metas[e].seed_in;
  const int n_blk = static_cast<int>(pow2_div(static_cast<uint32_t>(K)));
  const int base = static_cast<int>(blockIdx.x) * n_blk;
  if (base >= K) return;

  extern __shared__ float s_buf[];
  const int tid = static_cast<int>(threadIdx.x);
  const int bdim = static_cast<int>(blockDim.x);
  const uint16_t* x_row = is_down
      ? (x + static_cast<size_t>(slot) * K + base)
      : (x + static_cast<size_t>(slot / top_k) * ldx + base);
  uint16_t* o_row = x_rot_bf16 + static_cast<size_t>(gpos) * K + base;

  if (seed == 0ULL || n_blk < 16) {
    for (int i = tid; i < n_blk; i += bdim) o_row[i] = x_row[i];
    return;
  }
#if TS_WARP_SIZE == 32
  if (neg_in != nullptr && n_blk == 2048 && bdim == 256) {
    // 1-barrier fused BF16 load + precomputed neg_in + WHT-2048 + BF16 store in registers!
    const uint32_t* nm = neg_in + static_cast<size_t>(e) * (K >> 5) + (base >> 5);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float v[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float val = apply_neg_bit(dev::from_bf16(x_row[(k << 8) + tid]), nm[(k << 3) + warp], lane);
#pragma unroll
      for (int h = 1; h < 32; h <<= 1) {
        const float p = ts_shfl_xor(val, h);
        val = (lane & h) ? (p - val) : (val + p);
      }
      v[k] = val;
    }
    wht_radix8_inplace(v);  // Stages 8, 9, 10 in registers!
#pragma unroll
    for (int k = 0; k < 8; ++k) s_buf[(k << 8) + tid] = v[k];
    __syncthreads();
    const int out_base = (warp << 8) + lane;
#pragma unroll
    for (int w = 0; w < 8; ++w) v[w] = s_buf[out_base + (w << 5)];
    wht_radix8_inplace(v);  // Stages 5, 6, 7 in registers!
    constexpr float inv_sqrt_2048 = 0.02209708691207961f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      o_row[out_base + (w << 5)] = static_cast<uint16_t>(dev::to_bf16(v[w] * inv_sqrt_2048));
    }
    return;
  }
#endif
  if (neg_in != nullptr && (K & 31) == 0) {
    const uint32_t* nm = neg_in + static_cast<size_t>(e) * (K >> 5);
    for (int i = tid; i < n_blk; i += bdim) {
      const int idx = base + i;
      s_buf[i] = apply_neg_bit(dev::from_bf16(x_row[i]), nm[idx >> 5], idx & 31);
    }
  } else {
    for (int i = tid; i < n_blk; i += bdim) {
      s_buf[i] = dev::from_bf16(x_row[i]) * rademacher_sign(seed, static_cast<uint32_t>(base + i));
    }
  }
  __syncthreads();
  wht_shared_inplace(s_buf, n_blk, tid, bdim);
  const float inv_sqrt = rsqrtf(static_cast<float>(n_blk));
  for (int i = tid; i < n_blk; i += bdim) {
    o_row[i] = static_cast<uint16_t>(dev::to_bf16(s_buf[i] * inv_sqrt));
  }
}

// Strix Halo (gfx1151) MALL-resident per-expert pre-dequant to BF16 [M, K] (row-major).
// - Pre-scales LDS s_sval[4096] ONCE per CTA: dev::to_bf16(dev::from_bf16(lut4096_bf16[i]) * scale),
//   matching the exact BF16 operand octane_decode_tile_to_bfrag_gfx11 feeds to WMMA (zero KL drift).
// - Reads 4-bit trellis source words via non-temporal loads (octane_nt_u32 / octane_nt_u8) so they
//   never evict the 2-4 MB BF16 output buffer from the 32 MB MALL cache.
// - Writes coalesced 16-byte uint4 stores so gemm_bf16 hits 100% in MALL immediately after.
// Grid: dim3((M + 15) / 16, k_splits), Block: dim3(256) (8 warps).
__global__ void TS_LAUNCH_BOUNDS(256) octane_dequant_expert_bf16_kernel(
    const uint8_t* __restrict__ w_bits,
    const OctaneExpertMeta* __restrict__ metas,
    const uint16_t* __restrict__ lut4096_bf16,
    uint16_t* __restrict__ w_bf16,
    int expert_id, int M, int K) {
  const int tm = static_cast<int>(blockIdx.x);
  if (tm * 16 >= M) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = lane >> 1;
  const int half = lane & 1;
  const int out_row = tm * 16 + row;

  const int n_tiles_k = K >> 4;
  const int total_warps_k = static_cast<int>(gridDim.y) * 8;
  const int kw_global = static_cast<int>(blockIdx.y) * 8 + warp;
  const int kt_per_warp = (n_tiles_k + total_warps_k - 1) / total_warps_k;
  const int kt0 = kw_global * kt_per_warp;
  const int kt1 = (kt0 + kt_per_warp < n_tiles_k) ? (kt0 + kt_per_warp) : n_tiles_k;

  const OctaneExpertMeta m = metas[expert_id];
  const float scale = f16_bits_to_f32(m.scale_f16);
  if (scale == 0.0f) {
    if (out_row < M) {
      for (int tk = kt0; tk < kt1; ++tk) {
        *reinterpret_cast<uint4*>(w_bf16 + static_cast<size_t>(out_row) * K + (tk << 4) + (half << 3)) =
            make_uint4(0u, 0u, 0u, 0u);
      }
    }
    return;
  }

  alignas(16) __shared__ uint16_t s_sval[4096];  // 8 KB: pre-scaled BF16 state table in LDS
  __shared__ uint32_t s_tile[8][42];             // 1.3 KB: per-warp pre-swapped tile words for 17 <= bq <= 20

  const uint4* lut_v4 = reinterpret_cast<const uint4*>(lut4096_bf16);
  uint4* sval_v4 = reinterpret_cast<uint4*>(s_sval);
  auto scale_pack2 = [scale](uint32_t pair) -> uint32_t {
    const uint32_t lo = dev::to_bf16(dev::from_bf16(pair & 0xFFFFu) * scale);
    const uint32_t hi = dev::to_bf16(dev::from_bf16(pair >> 16) * scale);
    return lo | (hi << 16);
  };
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const uint4 v = lut_v4[tid + p * 256];
    sval_v4[tid + p * 256] = make_uint4(
        scale_pack2(v.x), scale_pack2(v.y), scale_pack2(v.z), scale_pack2(v.w));
  }
  __syncthreads();

  if (kt0 >= kt1) return;

  const int bq = static_cast<int>(m.bpw_quarters);
  const size_t tile_bytes = static_cast<size_t>(bq) * 8u;
  const int row_stream_bytes = static_cast<int>(static_cast<size_t>(n_tiles_k) * tile_bytes);
  const uint8_t* row_stream = w_bits + m.bit_offset_bytes + static_cast<size_t>(tm) * row_stream_bytes;
  uint16_t* dst_row = w_bf16 + static_cast<size_t>(out_row) * K + (half << 3);

  if (bq == 16) {
    const size_t off0 = static_cast<size_t>(kt0) << 7;
    uint32_t w_cur = octane_nt_u32(&reinterpret_cast<const uint32_t*>(row_stream + off0)[lane]);
    uint32_t c_cur = (lane == 0 && kt0 > 0) ? static_cast<uint32_t>(octane_nt_u8(&row_stream[off0 - 1])) : 0u;
    const int src_lane = (lane + 31) & 31;
    for (int tk = kt0; tk < kt1; ++tk) {
      uint32_t w_nxt = 0u;
      if (tk + 1 < kt1) {
        const size_t nxt_off = static_cast<size_t>(tk + 1) << 7;
        w_nxt = octane_nt_u32(&reinterpret_cast<const uint32_t*>(row_stream + nxt_off)[lane]);
      }
      const uint32_t w = octane_bswap32(w_cur);
      const uint32_t wp = ts_shfl(w, src_lane);
      const uint32_t carry = (lane == 0) ? c_cur : (wp & 0xFFu);
      c_cur = wp & 0xFFu;
      const uint32_t w2 = s_sval[w >> 20];
      const uint32_t w3 = s_sval[(w >> 16) & 0xFFFu];
      const uint32_t w4 = s_sval[(w >> 12) & 0xFFFu];
      const uint32_t w5 = s_sval[(w >>  8) & 0xFFFu];
      const uint32_t w6 = s_sval[(w >>  4) & 0xFFFu];
      const uint32_t w7 = s_sval[ w        & 0xFFFu];
      const uint32_t w0 = s_sval[((carry << 4) | (w >> 28)) & 0xFFFu];
      const uint32_t w1 = s_sval[((carry & 0xFu) << 8) | (w >> 24)];
      if (out_row < M) {
        *reinterpret_cast<uint4*>(dst_row + (tk << 4)) =
            make_uint4(w0 | (w1 << 16), w2 | (w3 << 16), w4 | (w5 << 16), w6 | (w7 << 16));
      }
      w_cur = w_nxt;
    }
  } else if (bq < 16) {
    const OctaneBqParams bp = make_bq_params(bq);
    const int g0 = (row << 2) | (half << 1);
    const int bf0 = g0 * bq + bp.e0_m12 + 32;
    const int bf1 = bf0 + bq;
    const int wi0 = bf0 >> 5, bo0 = bf0 & 31;
    const int wi1 = bf1 >> 5, bo1 = bf1 & 31;
    const int sh1 = 20 - bp.d1, sh2 = 20 - bp.d2, sh3 = 20 - bp.d3;
    const int tile_words = bq * 2;
    auto load_shfl_raw = [&](int tk) -> uint32_t {
      const uint32_t* tile32 = reinterpret_cast<const uint32_t*>(
          row_stream + static_cast<size_t>(tk) * static_cast<size_t>(tile_words) * 4u);
      if (lane == 0) {
        return (tk > 0) ? octane_nt_u32(&tile32[-1]) : 0u;
      }
      return (lane <= tile_words) ? octane_nt_u32(&tile32[lane - 1]) : 0u;
    };
    uint32_t w_cur = load_shfl_raw(kt0);
    for (int tk = kt0; tk < kt1; ++tk) {
      const uint32_t w_nxt = (tk + 1 < kt1) ? load_shfl_raw(tk + 1) : 0u;
      const uint32_t w_shfl = octane_bswap32(w_cur);
      const uint32_t top0 = octane_funnelshift_l(ts_shfl(w_shfl, wi0), ts_shfl(w_shfl, wi0 + 1), bo0);
      const uint32_t top1 = octane_funnelshift_l(ts_shfl(w_shfl, wi1), ts_shfl(w_shfl, wi1 + 1), bo1);
      const uint32_t w0 = s_sval[(top0 >> 20) & 4095u];
      const uint32_t w1 = s_sval[(top0 >> sh1) & 4095u];
      const uint32_t w2 = s_sval[(top0 >> sh2) & 4095u];
      const uint32_t w3 = s_sval[(top0 >> sh3) & 4095u];
      const uint32_t w4 = s_sval[(top1 >> 20) & 4095u];
      const uint32_t w5 = s_sval[(top1 >> sh1) & 4095u];
      const uint32_t w6 = s_sval[(top1 >> sh2) & 4095u];
      const uint32_t w7 = s_sval[(top1 >> sh3) & 4095u];
      if (out_row < M) {
        *reinterpret_cast<uint4*>(dst_row + (tk << 4)) =
            make_uint4(w0 | (w1 << 16), w2 | (w3 << 16), w4 | (w5 << 16), w6 | (w7 << 16));
      }
      w_cur = w_nxt;
    }
  } else if (bq <= 20) {
    const OctaneBqParams bp = make_bq_params(bq);
    const int g0 = (row << 2) | (half << 1);
    const int bit0 = g0 * bq;
    const int tile_words = bq * 2;
    uint32_t* wt = s_tile[warp];
    auto load_stile_raw = [&](int tk, uint32_t& tw_c, uint32_t& tw0, uint32_t& tw1) {
      const uint32_t* tile32 = reinterpret_cast<const uint32_t*>(
          row_stream + static_cast<size_t>(tk) * static_cast<size_t>(tile_words) * 4u);
      tw_c = (lane == 0 && tk > 0) ? octane_nt_u32(&tile32[-1]) : 0u;
      tw0 = (lane < tile_words) ? octane_nt_u32(&tile32[lane]) : 0u;
      tw1 = (lane + 32 < tile_words) ? octane_nt_u32(&tile32[lane + 32]) : 0u;
    };
    uint32_t tw_c = 0u, tw0 = 0u, tw1 = 0u;
    load_stile_raw(kt0, tw_c, tw0, tw1);
    for (int tk = kt0; tk < kt1; ++tk) {
      uint32_t n_c = 0u, n_0 = 0u, n_1 = 0u;
      if (tk + 1 < kt1) load_stile_raw(tk + 1, n_c, n_0, n_1);
      if (lane == 0) wt[0] = octane_bswap32(tw_c);
      if (lane < tile_words) wt[lane + 1] = octane_bswap32(tw0);
      if (lane + 32 < tile_words) wt[lane + 33] = octane_bswap32(tw1);
      ts_wave_barrier();
      uint16_t w0[4], w1[4];
      octane_decode4_from_stile(wt, bit0, bp, s_sval, w0);
      octane_decode4_from_stile(wt, bit0 + bq, bp, s_sval, w1);
      if (out_row < M) {
        *reinterpret_cast<uint4*>(dst_row + (tk << 4)) = make_uint4(
            static_cast<uint32_t>(w0[0]) | (static_cast<uint32_t>(w0[1]) << 16),
            static_cast<uint32_t>(w0[2]) | (static_cast<uint32_t>(w0[3]) << 16),
            static_cast<uint32_t>(w1[0]) | (static_cast<uint32_t>(w1[1]) << 16),
            static_cast<uint32_t>(w1[2]) | (static_cast<uint32_t>(w1[3]) << 16));
      }
      tw_c = n_c;
      tw0 = n_0;
      tw1 = n_1;
    }
  } else {
    const OctaneBqParams bp = make_bq_params(bq);
    const int step_bits = 64 * bq;
    const int g0 = (row << 2) | (half << 1);
    int bs0 = kt0 * step_bits + g0 * bq;
    for (int tk = kt0; tk < kt1; ++tk) {
      uint16_t w0[4], w1[4];
      octane_decode4_u16_fast(row_stream, row_stream_bytes, bs0, bp, s_sval, w0);
      octane_decode4_u16_fast(row_stream, row_stream_bytes, bs0 + bq, bp, s_sval, w1);
      if (out_row < M) {
        *reinterpret_cast<uint4*>(dst_row + (tk << 4)) = make_uint4(
            static_cast<uint32_t>(w0[0]) | (static_cast<uint32_t>(w0[1]) << 16),
            static_cast<uint32_t>(w0[2]) | (static_cast<uint32_t>(w0[3]) << 16),
            static_cast<uint32_t>(w1[0]) | (static_cast<uint32_t>(w1[1]) << 16),
            static_cast<uint32_t>(w1[2]) | (static_cast<uint32_t>(w1[3]) << 16));
      }
      bs0 += step_bits;
    }
  }
}

// Wave 8/42 RDNA3.5/RDNA4 Single-launch Fused Grouped Expert Octane Decode + BF16 WMMA Tensor Core GEMM!
// - 8 KB BF16 state_val[4096] in LDS (ZERO L1D thrashing, ZERO hash, ZERO to_bf16!)
// - Direct-to-Operand decode on gfx11 & gfx12 (ZERO s_w LDS roundtrip, ZERO bank conflicts, bq==16 sequential decode!)
// - Double-buffered padded s_x: templated kMaxMTiles=4 (BM=64, c[4]=32 VGPRs, 15,008 B LDS -> 4 CTAs/WGP)
//   or kMaxMTiles=8 (BM=128, c[8]=64 VGPRs, 21,152 B LDS).
// - Optional tile-split worklist (tile_pack / num_tiles_ptr) so hot experts parallelize across all CUs!
// Grid: dim3(M / 64, tile_pack ? cur_max_tiles : E), Block: dim3(128) (4 warps; tm = bm*4 + warp).
template <int kMaxMTiles = 4>
__global__ void TS_LAUNCH_BOUNDS(128) octane_moe_grouped_wmma_kernel(
    const uint8_t* __restrict__ w_bits,
    const OctaneExpertMeta* __restrict__ metas,
    const uint16_t* __restrict__ lut4096_bf16,
    const int32_t* __restrict__ expert_offsets,
    const uint16_t* __restrict__ x_bf16,
    float* __restrict__ y_rot,
    int M, int K,
    const int32_t* __restrict__ tile_pack = nullptr,
    const int32_t* __restrict__ num_tiles_ptr = nullptr,
    int tile_toks = 64) {
  static_assert(kMaxMTiles == 4 || kMaxMTiles == 8, "kMaxMTiles must be 4 (BM=64) or 8 (BM=128)");
  constexpr int kBM = kMaxMTiles * 16;

  int e = 0;
  int m0_start = 0;
  int m0_end = 0;
  int s0 = 0;
  if (tile_pack != nullptr) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_tiles_ptr[0]) return;
    const int tp = tile_pack[tile_idx];
    e = tp & 0xFFFu;
    m0_start = tp >> 12;
    s0 = expert_offsets[e];
    const int cnt = expert_offsets[e + 1] - s0;
    if (m0_start >= cnt) return;
    m0_end = (m0_start + tile_toks < cnt) ? (m0_start + tile_toks) : cnt;
  } else {
    e = static_cast<int>(blockIdx.y);
    s0 = expert_offsets[e];
    const int cnt = expert_offsets[e + 1] - s0;
    if (cnt <= 0) return;
    m0_start = 0;
    m0_end = cnt;
  }

  alignas(16) __shared__ uint16_t s_sval[4096];               // 8,192 B: BF16 direct state table in LDS!
  alignas(16) __shared__ uint16_t s_x[2][kMaxMTiles][16][24]; // 6,144 B (BM=64) or 12,288 B (BM=128)
#if defined(TS_TILE_GFX12) || defined(TS_TILE_GFX11)
  __shared__ uint32_t s_tile[4][42];                          // 672 B: per-warp pre-swapped tile words for bq != 16!
#else
  __shared__ uint16_t s_w[4][16][24];                         // fallback staging for CUDA
#endif

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;   // 0..3
  const int lane = tid & 31;   // 0..31

  // Load 8 KB s_sval into LDS once per block (4 uint4 loads per thread).
  const uint4* lut_v4 = reinterpret_cast<const uint4*>(lut4096_bf16);
  uint4* sval_v4 = reinterpret_cast<uint4*>(s_sval);
#pragma unroll
  for (int p = 0; p < 4; ++p) sval_v4[tid + p * 128] = lut_v4[tid + p * 128];

  const int tm = static_cast<int>(blockIdx.x) * 4 + warp;
  const int row_base = tm * 16;
  const OctaneExpertMeta m = metas[e];
  const float scale = f16_bits_to_f32(m.scale_f16);
  const int bq = static_cast<int>(m.bpw_quarters);
  const OctaneBqParams bp = make_bq_params(bq);
  const int n_tiles_k = K >> 4;
  const int step_bits = 64 * bq;
  const size_t tile_bytes = static_cast<size_t>(bq) * 8u;
  const int row_stream_bytes = static_cast<int>(static_cast<size_t>(n_tiles_k) * tile_bytes);
  const uint8_t* row_stream = w_bits + m.bit_offset_bytes + static_cast<size_t>(tm) * row_stream_bytes;

  // Each thread loads 1 uint4 (BM=64) or 2 uint4 (BM=128) per K-tile into s_x[buf]:
  // 128 threads * 8 = 64 tokens * 16 K (or 128 threads * 16 = 128 tokens * 16 K).
  const int xr = tid >> 1;          // 0..63
  const int xh = (tid & 1) << 3;    // 0 or 8
  const int x_mt = xr >> 4;         // 0..3
  const int x_r = xr & 15;          // 0..15

  __syncthreads();  // s_sval ready

  for (int m0 = m0_start; m0 < m0_end; m0 += kBM) {
    tile::float8 c[kMaxMTiles]{};
    const int rem_toks = m0_end - m0;
    const int n_mtiles = (rem_toks >= kBM) ? kMaxMTiles : ((rem_toks + 15) >> 4);
    const uint16_t* x_tok_ptr = (xr < rem_toks) ? (x_bf16 + static_cast<size_t>(s0 + m0 + xr) * K + xh) : nullptr;
    const uint16_t* x_tok_ptr1 = nullptr;
    if constexpr (kMaxMTiles == 8) {
      x_tok_ptr1 = (xr + 64 < rem_toks) ? (x_bf16 + static_cast<size_t>(s0 + m0 + xr + 64) * K + xh) : nullptr;
    }

    if (scale != 0.0f && n_tiles_k > 0) {
      // Prologue: load s_x[0] for tk = 0
      *reinterpret_cast<uint4*>(&s_x[0][x_mt][x_r][xh]) =
          x_tok_ptr ? *reinterpret_cast<const uint4*>(x_tok_ptr) : make_uint4(0u, 0u, 0u, 0u);
      if constexpr (kMaxMTiles == 8) {
        if (rem_toks > 64) {
          *reinterpret_cast<uint4*>(&s_x[0][x_mt + 4][x_r][xh]) =
              x_tok_ptr1 ? *reinterpret_cast<const uint4*>(x_tok_ptr1) : make_uint4(0u, 0u, 0u, 0u);
        }
      }
      __syncthreads();

#if defined(TS_TILE_GFX12) || defined(TS_TILE_GFX11)
      tile::Operand b_cur{};
      if (row_base < M) {
#if defined(TS_TILE_GFX12)
        b_cur = octane_decode_tile_to_bfrag_gfx12(row_stream, row_stream_bytes, 0, bq, step_bits, bp, lane, s_sval, s_tile[warp]);
#else
        b_cur = octane_decode_tile_to_bfrag_gfx11(row_stream, row_stream_bytes, 0, bq, step_bits, bp, lane, s_sval, s_tile[warp]);
#endif
      }

      for (int tk = 0; tk < n_tiles_k; ++tk) {
        const int cur = tk & 1;
        const int nxt = cur ^ 1;
        // 1. Start global->LDS fetch of next X tile (overlaps with WMMA + next W decode!)
        if (tk + 1 < n_tiles_k) {
          *reinterpret_cast<uint4*>(&s_x[nxt][x_mt][x_r][xh]) =
              x_tok_ptr ? *reinterpret_cast<const uint4*>(x_tok_ptr + ((tk + 1) << 4)) : make_uint4(0u, 0u, 0u, 0u);
          if constexpr (kMaxMTiles == 8) {
            if (rem_toks > 64) {
              *reinterpret_cast<uint4*>(&s_x[nxt][x_mt + 4][x_r][xh]) =
                  x_tok_ptr1 ? *reinterpret_cast<const uint4*>(x_tok_ptr1 + ((tk + 1) << 4)) : make_uint4(0u, 0u, 0u, 0u);
            }
          }
        }
        // 2. Issue up to kMaxMTiles WMMA Tensor Core instructions on matrix pipe!
        if (row_base < M) {
#pragma unroll
          for (int mt = 0; mt < kMaxMTiles; ++mt) {
            if (mt < n_mtiles) {
              const tile::Operand a = tile::load_a(&s_x[cur][mt][0][0], 24, lane);
              c[mt] = tile::mul_add(a, b_cur, c[mt]);
            }
          }
        }
        // 3. Decode next W tile directly into b_cur (dead after WMMA) while matrix pipe drains & s_x[nxt] arrives!
        if (tk + 1 < n_tiles_k && row_base < M) {
#if defined(TS_TILE_GFX12)
          b_cur = octane_decode_tile_to_bfrag_gfx12(row_stream, row_stream_bytes, tk + 1, bq, step_bits, bp, lane, s_sval, s_tile[warp]);
#else
          b_cur = octane_decode_tile_to_bfrag_gfx11(row_stream, row_stream_bytes, tk + 1, bq, step_bits, bp, lane, s_sval, s_tile[warp]);
#endif
        }
        if (tk + 1 < n_tiles_k || m0 + kBM < m0_end) {
          __syncthreads();
        }
      }
#else
      const int g0 = lane * 2;
      const int g1 = lane * 2 + 1;
      int bs0 = g0 * bq;
      int bs1 = g1 * bq;
      for (int tk = 0; tk < n_tiles_k; ++tk) {
        const int cur = tk & 1;
        const int nxt = cur ^ 1;
        if (tk + 1 < n_tiles_k) {
          *reinterpret_cast<uint4*>(&s_x[nxt][x_mt][x_r][xh]) =
              x_tok_ptr ? *reinterpret_cast<const uint4*>(x_tok_ptr + ((tk + 1) << 4)) : make_uint4(0u, 0u, 0u, 0u);
        }
        if (row_base < M) {
          uint16_t w0[4], w1[4];
          octane_decode4_u16_fast(row_stream, row_stream_bytes, bs0, bp, s_sval, w0);
          octane_decode4_u16_fast(row_stream, row_stream_bytes, bs1, bp, s_sval, w1);
          bs0 += step_bits;
          bs1 += step_bits;
          const int r0 = g0 >> 2, c0 = (g0 & 3) << 2;
          const int r1 = g1 >> 2, c1 = (g1 & 3) << 2;
#pragma unroll
          for (int i = 0; i < 4; ++i) s_w[warp][r0][c0 + i] = w0[i];
#pragma unroll
          for (int i = 0; i < 4; ++i) s_w[warp][r1][c1 + i] = w1[i];
        }
        __syncthreads();
        if (row_base < M) {
          const tile::Operand b = tile::load_b(&s_w[warp][0][0], 24, lane);
#pragma unroll
          for (int mt = 0; mt < kMaxMTiles; ++mt) {
            if (mt < n_mtiles) {
              const tile::Operand a = tile::load_a(&s_x[cur][mt][0][0], 24, lane);
              c[mt] = tile::mul_add(a, b, c[mt]);
            }
          }
        }
        __syncthreads();
      }
#endif
    }

    if (row_base < M) {
#pragma unroll
      for (int mt = 0; mt < kMaxMTiles; ++mt) {
        if (mt >= n_mtiles) break;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int r = tile::result_row(lane, u);
          const int col = tile::result_col(lane, u);
          if (m0 + mt * 16 + r < m0_end) {
            y_rot[static_cast<size_t>(s0 + m0 + mt * 16 + r) * M + (row_base + col)] = c[mt][u] * scale;
          }
        }
      }
    }
  }
}

// Grouped WHT_out + SiLU scatter back to original `slot` order for gate_up!
__global__ void octane_moe_wht_out_silu_scatter_kernel(
    const float* __restrict__ y_rot_grouped,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_tks,
    const OctaneExpertMeta* __restrict__ metas,
    uint16_t* __restrict__ act,
    int total_slots, int M) {
  const int gpos = static_cast<int>(blockIdx.x);
  if (gpos >= total_slots) return;
  const int slot = expert_tks[gpos];
  const int e = topk_ids[slot];
  const uint64_t seed = metas[e].seed_out;
  const int half_m = M >> 1;

  extern __shared__ float s_buf[];
  const int tid = static_cast<int>(threadIdx.x);
  const int bdim = static_cast<int>(blockDim.x);
  const float* in_row = y_rot_grouped + static_cast<size_t>(gpos) * M;
  uint16_t* out_row = act + static_cast<size_t>(slot) * half_m;

  if (seed != 0ULL && (M & (M - 1)) == 0 && M >= 16) {
    for (int i = tid; i < M; i += bdim) s_buf[i] = in_row[i];
    __syncthreads();
    wht_shared_inplace(s_buf, M, tid, bdim);
    const float inv_sqrt = rsqrtf(static_cast<float>(M));
    for (int d = tid; d < half_m; d += bdim) {
      const float g = s_buf[d] * inv_sqrt * rademacher_sign(seed, static_cast<uint32_t>(d));
      const float u = s_buf[half_m + d] * inv_sqrt * rademacher_sign(seed, static_cast<uint32_t>(half_m + d));
      out_row[d] = static_cast<uint16_t>(dev::to_bf16(dev::silu(g) * u));
    }
  } else {
    for (int d = tid; d < half_m; d += bdim) {
      out_row[d] = static_cast<uint16_t>(dev::to_bf16(dev::silu(in_row[d]) * in_row[half_m + d]));
    }
  }
}

// Wave 11 Fused WHT_out(gate_up) + SiLU + WHT_in(down) in ONE kernel!
// Eliminates `act` HBM roundtrip, `wht_in(down)` launch, and (in prefill) duplicate `group_tokens` + scatter/gather!
// Supports both decode (expert_tks == nullptr, kOutF16 == true) and grouped prefill (expert_tks != nullptr, kOutF16 == false).
template <bool kOutF16>
__global__ void TS_LAUNCH_BOUNDS(256) octane_moe_wht_silu_wht_in_kernel(
    const float* __restrict__ y_rot_gu,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_tks,  // nullptr in decode (slot = idx), non-null in prefill (slot = expert_tks[idx])
    const OctaneExpertMeta* __restrict__ metas_gu,
    const OctaneExpertMeta* __restrict__ metas_dn,
    uint16_t* __restrict__ x_rot_dn,
    int total_slots, int M_gu,
    const uint32_t* __restrict__ neg_out_gu = nullptr,
    const uint32_t* __restrict__ neg_in_dn = nullptr) {
  const int idx = static_cast<int>(blockIdx.x);
  if (idx >= total_slots) return;
  const int slot = expert_tks ? expert_tks[idx] : idx;
  const int e = topk_ids[slot];
  const uint64_t seed_out_gu = metas_gu[e].seed_out;
  const uint64_t seed_in_dn = metas_dn[e].seed_in;
  const int half_m = M_gu >> 1;  // K_dn (e.g. 512)

  extern __shared__ float s_buf[];  // M_gu floats (4 KB for M_gu=1024)
  const int tid = static_cast<int>(threadIdx.x);
  const float* in_row = y_rot_gu + static_cast<size_t>(idx) * M_gu;
  uint16_t* out_row = x_rot_dn + static_cast<size_t>(idx) * half_m;

  const bool do_gu = (seed_out_gu != 0ULL && (M_gu & (M_gu - 1)) == 0 && M_gu >= 16);
  const bool do_dn_wht = (seed_in_dn != 0ULL && (half_m & (half_m - 1)) == 0 && half_m >= 16);
  const uint32_t* nm_gu = (neg_out_gu != nullptr) ? (neg_out_gu + static_cast<size_t>(e) * (M_gu >> 5)) : nullptr;
  const uint32_t* nm_dn = (neg_in_dn != nullptr) ? (neg_in_dn + static_cast<size_t>(e) * (half_m >> 5)) : nullptr;

#if TS_WARP_SIZE == 32
  if (M_gu == 1024 && do_gu && do_dn_wht && nm_gu != nullptr && nm_dn != nullptr) {
    // 3-barrier fused fast path for M_gu=1024, K_dn=512 (down from 7 barriers + 50% less LDS traffic).
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float v[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) v[k] = in_row[(k << 8) + tid];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float x = v[k];
#pragma unroll
      for (int h = 1; h < 32; h <<= 1) {
        const float p = ts_shfl_xor(x, h);
        x = (lane & h) ? (p - x) : (x + p);
      }
      v[k] = x;
    }
    const float a0 = v[0] + v[1], a1 = v[0] - v[1];
    const float a2 = v[2] + v[3], a3 = v[2] - v[3];
    s_buf[(0 << 8) + tid] = a0 + a2;
    s_buf[(1 << 8) + tid] = a1 + a3;
    s_buf[(2 << 8) + tid] = a0 - a2;
    s_buf[(3 << 8) + tid] = a1 - a3;
    __syncthreads();
    if (tid < 128) {
      const int base = (warp << 8) + lane;
      float u[8];
#pragma unroll
      for (int w = 0; w < 8; ++w) u[w] = s_buf[base + (w << 5)];
      wht_radix8_inplace(u);
#pragma unroll
      for (int w = 0; w < 8; ++w) s_buf[base + (w << 5)] = u[w];
    }
    __syncthreads();
    constexpr float inv_gu_1024 = 0.03125f;
    float g0 = apply_neg_bit(s_buf[tid] * inv_gu_1024, nm_gu[warp], lane);
    float u0 = apply_neg_bit(s_buf[512 + tid] * inv_gu_1024, nm_gu[16 + warp], lane);
    float g1 = apply_neg_bit(s_buf[256 + tid] * inv_gu_1024, nm_gu[8 + warp], lane);
    float u1 = apply_neg_bit(s_buf[768 + tid] * inv_gu_1024, nm_gu[24 + warp], lane);
    float v0 = apply_neg_bit(dev::silu(g0) * u0, nm_dn[warp], lane);
    float v1 = apply_neg_bit(dev::silu(g1) * u1, nm_dn[8 + warp], lane);
#pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
      const float p0 = ts_shfl_xor(v0, h);
      v0 = (lane & h) ? (p0 - v0) : (v0 + p0);
      const float p1 = ts_shfl_xor(v1, h);
      v1 = (lane & h) ? (p1 - v1) : (v1 + p1);
    }
    s_buf[tid] = v0 + v1;
    s_buf[256 + tid] = v0 - v1;
    __syncthreads();
    if (tid < 64) {
      const int base = (warp << 8) + lane;
      float u[8];
#pragma unroll
      for (int w = 0; w < 8; ++w) u[w] = s_buf[base + (w << 5)];
      wht_radix8_inplace(u);
      constexpr float inv_dn_512 = 0.044194173824159216f;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        const float val = u[w] * inv_dn_512;
        if constexpr (kOutF16) {
          out_row[base + (w << 5)] = ts_bit_cast<uint16_t>(ts_float_to_half(val));
        } else {
          out_row[base + (w << 5)] = static_cast<uint16_t>(dev::to_bf16(val));
        }
      }
    }
    return;
  }
#endif

  for (int i = tid; i < M_gu; i += 256) s_buf[i] = in_row[i];
  __syncthreads();

  if (do_gu) {
    wht_shared_inplace(s_buf, M_gu, tid, 256);
  }
  const float inv_gu = do_gu ? rsqrtf(static_cast<float>(M_gu)) : 1.0f;

  // Compute silu(g)*u * sign_in(dn) into registers before overwriting s_buf[0..half_m-1].
  float act_v[8];
  const int n_iter = (half_m + 255) >> 8;
  for (int k = 0; k < n_iter; ++k) {
    const int d = tid + (k << 8);
    if (d < half_m) {
      float g = s_buf[d] * inv_gu;
      float u = s_buf[half_m + d] * inv_gu;
      if (do_gu) {
        if (nm_gu != nullptr) {
          g = apply_neg_bit(g, nm_gu[d >> 5], d & 31);
          const int du = half_m + d;
          u = apply_neg_bit(u, nm_gu[du >> 5], du & 31);
        } else {
          g *= rademacher_sign(seed_out_gu, static_cast<uint32_t>(d));
          u *= rademacher_sign(seed_out_gu, static_cast<uint32_t>(half_m + d));
        }
      }
      float v = dev::silu(g) * u;
      if (do_dn_wht) {
        if (nm_dn != nullptr) {
          v = apply_neg_bit(v, nm_dn[d >> 5], d & 31);
        } else {
          v *= rademacher_sign(seed_in_dn, static_cast<uint32_t>(d));
        }
      }
      act_v[k] = v;
    }
  }
  __syncthreads();

  for (int k = 0; k < n_iter; ++k) {
    const int d = tid + (k << 8);
    if (d < half_m) s_buf[d] = act_v[k];
  }
  __syncthreads();

  if (do_dn_wht) {
    wht_shared_inplace(s_buf, half_m, tid, 256);
  }
  const float inv_dn = do_dn_wht ? rsqrtf(static_cast<float>(half_m)) : 1.0f;
  for (int d = tid; d < half_m; d += 256) {
    const float v = s_buf[d] * inv_dn;
    if constexpr (kOutF16) {
      out_row[d] = ts_bit_cast<uint16_t>(ts_float_to_half(v));
    } else {
      out_row[d] = static_cast<uint16_t>(dev::to_bf16(v));
    }
  }
}

// Wave 17: Native gfx12 FP8 (E4M3FN) WHT_in + dynamic per-row FP8 quant using precomputed 1-bit sign masks (ZERO SplitMix64!).
TS_DEVICE uint32_t octane_cvt_2xf32_to_e4m3x2(float f0, float f1) {
#if defined(__gfx1201__) || defined(__gfx1200__)
  return __builtin_amdgcn_cvt_pk_fp8_f32(f0, f1, 0u, false) & 0xFFFFu;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint16_t lo;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(lo) : "f"(f0), "f"(f1));
  return static_cast<uint32_t>(lo);
#else
  (void)f0; (void)f1;
  return 0u;
#endif
}

TS_DEVICE uint32_t octane_cvt_4xf32_to_e4m3x4(float f0, float f1, float f2, float f3) {
#if defined(__gfx1201__) || defined(__gfx1200__)
  const uint32_t u = __builtin_amdgcn_cvt_pk_fp8_f32(f0, f1, 0u, false);
  return __builtin_amdgcn_cvt_pk_fp8_f32(f2, f3, u, true);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(lo) : "f"(f0), "f"(f1));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(hi) : "f"(f2), "f"(f3));
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
#else
  (void)f0; (void)f1; (void)f2; (void)f3;
  return 0u;
#endif
}

__global__ void TS_LAUNCH_BOUNDS(256) octane_moe_wht_in_grouped_fp8_gfx12_kernel(
    const uint16_t* __restrict__ x, int ldx,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_tks,
    const OctaneExpertMeta* __restrict__ metas,
    const uint32_t* __restrict__ neg_in,
    uint8_t* __restrict__ x_rot_fp8,
    float* __restrict__ x_sc,
    int total_slots, int top_k, int K) {
#if defined(__gfx1201__) || defined(__gfx1200__) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890)
  const int gpos = static_cast<int>(blockIdx.x);
  if (gpos >= total_slots) return;
  const int slot = expert_tks[gpos];
  const int e = topk_ids[slot];
  const uint64_t seed = metas[e].seed_in;

  extern __shared__ float s_buf[];  // K floats
  __shared__ float s_max[8];
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const uint16_t* x_row = x + static_cast<size_t>(slot / top_k) * ldx;

  if (seed != 0ULL && (K & (K - 1)) == 0 && K >= 16) {
    const uint32_t* nm = neg_in + static_cast<size_t>(e) * (K >> 5);
#if TS_WARP_SIZE == 32
    if (K == 2048) {
      // Fuse coalesced BF16 load + neg_in + WHT-2048 + in-register FP8 pack (zero post-WHT LDS roundtrip!).
      float v[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        v[k] = apply_neg_bit(dev::from_bf16(x_row[(k << 8) + tid]), nm[(k << 3) + warp], lane);
      }
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        float val = v[k];
#pragma unroll
        for (int h = 1; h < 32; h <<= 1) {
          const float p = ts_shfl_xor(val, h);
          val = (lane & h) ? (p - val) : (val + p);
        }
        v[k] = val;
      }
      wht_radix8_inplace(v);
#pragma unroll
      for (int k = 0; k < 8; ++k) s_buf[(k << 8) + tid] = v[k];
      __syncthreads();
      const int base = (warp << 8) + lane;
#pragma unroll
      for (int w = 0; w < 8; ++w) v[w] = s_buf[base + (w << 5)];
      wht_radix8_inplace(v);
      float amax = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) amax = fmaxf(amax, fabsf(v[w]));
      amax = ts_warp_max(amax);
      if (lane == 0) s_max[warp] = amax;
      __syncthreads();
      float rmax = s_max[0];
#pragma unroll
      for (int w = 1; w < 8; ++w) rmax = fmaxf(rmax, s_max[w]);
      constexpr float inv_sqrt_2048 = 0.02209708691207961f;
      const float sc = (rmax > 0.0f) ? (rmax * inv_sqrt_2048 * (1.0f / 440.0f)) : 0.0f;
      const float inv_sc = (rmax > 0.0f) ? (440.0f / rmax) : 0.0f;
      if (tid == 0) x_sc[gpos] = sc;
      uint32_t* dst32 = reinterpret_cast<uint32_t*>(x_rot_fp8 + static_cast<size_t>(gpos) * 2048u);
      const int dst_base = (warp << 6) + (lane >> 2);
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        const float x0 = v[w] * inv_sc;
        const float x1 = ts_shfl_xor(x0, 1);
        const uint32_t pk2 = octane_cvt_2xf32_to_e4m3x2(x0, x1);
        const uint32_t pk2_hi = ts_shfl_xor(pk2, 2);
        if ((lane & 3) == 0) {
          dst32[dst_base + (w << 3)] = pk2 | (pk2_hi << 16);
        }
      }
      return;
    }
#endif
    {
      if ((K & 7) == 0 && (reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u) {
        const uint4* xv4 = reinterpret_cast<const uint4*>(x_row);
        const int k8 = K >> 3;
        for (int i = tid; i < k8; i += 256) {
          const uint4 v = xv4[i];
          const int base = i << 3;
          const uint32_t m = nm[base >> 5];
          const int bo = base & 31;
          s_buf[base + 0] = apply_neg_bit(__uint_as_float(v.x << 16), m, bo + 0);
          s_buf[base + 1] = apply_neg_bit(__uint_as_float(v.x & 0xffff0000u), m, bo + 1);
          s_buf[base + 2] = apply_neg_bit(__uint_as_float(v.y << 16), m, bo + 2);
          s_buf[base + 3] = apply_neg_bit(__uint_as_float(v.y & 0xffff0000u), m, bo + 3);
          s_buf[base + 4] = apply_neg_bit(__uint_as_float(v.z << 16), m, bo + 4);
          s_buf[base + 5] = apply_neg_bit(__uint_as_float(v.z & 0xffff0000u), m, bo + 5);
          s_buf[base + 6] = apply_neg_bit(__uint_as_float(v.w << 16), m, bo + 6);
          s_buf[base + 7] = apply_neg_bit(__uint_as_float(v.w & 0xffff0000u), m, bo + 7);
        }
      } else {
        for (int i = tid; i < K; i += 256) {
          s_buf[i] = apply_neg_bit(dev::from_bf16(x_row[i]), nm[i >> 5], i & 31);
        }
      }
      __syncthreads();
      wht_shared_inplace(s_buf, K, tid, 256);
      float amax = 0.0f;
      for (int i = tid; i < K; i += 256) amax = fmaxf(amax, fabsf(s_buf[i]));
      amax = ts_warp_max(amax);
      if (lane == 0) s_max[warp] = amax;
      __syncthreads();
    }
  } else {
    float amax = 0.0f;
    for (int i = tid; i < K; i += 256) {
      const float v = dev::from_bf16(x_row[i]);
      s_buf[i] = v;
      amax = fmaxf(amax, fabsf(v));
    }
    amax = ts_warp_max(amax);
    if (lane == 0) s_max[warp] = amax;
    __syncthreads();
  }

  float rmax = s_max[0];
#pragma unroll
  for (int w = 1; w < 8; ++w) rmax = fmaxf(rmax, s_max[w]);
  const float inv_sqrt = (seed != 0ULL && (K & (K - 1)) == 0 && K >= 16) ? rsqrtf(static_cast<float>(K)) : 1.0f;
  const float sc = (rmax > 0.0f) ? (rmax * inv_sqrt * (1.0f / 440.0f)) : 0.0f;
  const float inv_sc = (rmax > 0.0f) ? (440.0f / rmax) : 0.0f;
  if (tid == 0) x_sc[gpos] = sc;

  if ((K & 7) == 0 && (reinterpret_cast<uintptr_t>(x_rot_fp8 + static_cast<size_t>(gpos) * K) & 7u) == 0u) {
    uint2* dst2 = reinterpret_cast<uint2*>(x_rot_fp8 + static_cast<size_t>(gpos) * K);
    const int k8 = K >> 3;
    for (int i = tid; i < k8; i += 256) {
      const int b = i << 3;
      const float4 f0 = *reinterpret_cast<const float4*>(&s_buf[b]);
      const float4 f1 = *reinterpret_cast<const float4*>(&s_buf[b + 4]);
      const uint32_t ox = octane_cvt_4xf32_to_e4m3x4(f0.x * inv_sc, f0.y * inv_sc, f0.z * inv_sc, f0.w * inv_sc);
      const uint32_t oy = octane_cvt_4xf32_to_e4m3x4(f1.x * inv_sc, f1.y * inv_sc, f1.z * inv_sc, f1.w * inv_sc);
      dst2[i] = make_uint2(ox, oy);
    }
  } else {
    uint32_t* dst32 = reinterpret_cast<uint32_t*>(x_rot_fp8 + static_cast<size_t>(gpos) * K);
    const int k4 = K >> 2;
    for (int i = tid; i < k4; i += 256) {
      const int base = i << 2;
      dst32[i] = octane_cvt_4xf32_to_e4m3x4(s_buf[base] * inv_sc, s_buf[base + 1] * inv_sc,
                                           s_buf[base + 2] * inv_sc, s_buf[base + 3] * inv_sc);
    }
  }
#else
  (void)x; (void)ldx; (void)topk_ids; (void)expert_tks; (void)metas; (void)neg_in; (void)x_rot_fp8; (void)x_sc;
  (void)total_slots; (void)top_k; (void)K;
#endif
}

// Wave 18: Native gfx12 Fused WHT_out(gu) + SiLU + WHT_in(dn) -> FP8 E4M3FN reading FP16 y_rot_gu (2x less HBM!).
__global__ void TS_LAUNCH_BOUNDS(256) octane_moe_wht_silu_wht_in_fp8_gfx12_kernel(
    const uint16_t* __restrict__ y_rot_gu_f16,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_tks,
    const OctaneExpertMeta* __restrict__ metas_gu,
    const OctaneExpertMeta* __restrict__ metas_dn,
    const uint32_t* __restrict__ neg_out_gu,
    const uint32_t* __restrict__ neg_in_dn,
    uint8_t* __restrict__ x_rot_dn_fp8,
    float* __restrict__ x_sc_dn,
    int total_slots, int M_gu) {
#if defined(__gfx1201__) || defined(__gfx1200__) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890)
  const int idx = static_cast<int>(blockIdx.x);
  if (idx >= total_slots) return;
  const int slot = expert_tks[idx];
  const int e = topk_ids[slot];
  const uint64_t seed_out_gu = metas_gu[e].seed_out;
  const uint64_t seed_in_dn = metas_dn[e].seed_in;
  const int half_m = M_gu >> 1;

  extern __shared__ float s_buf[];
  __shared__ float s_max[8];
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const uint16_t* in_row = y_rot_gu_f16 + static_cast<size_t>(idx) * M_gu;

  const bool do_gu = (seed_out_gu != 0ULL && (M_gu & (M_gu - 1)) == 0 && M_gu >= 16);
#if TS_WARP_SIZE == 32
  if (M_gu == 1024 && do_gu) {
    // Fuse FP16 load + WHT-1024 Pass 1 in registers (eliminates initial s_buf write + 1 __syncthreads()!).
    float v[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) v[k] = f16_bits_to_f32(in_row[(k << 8) + tid]);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float x = v[k];
#pragma unroll
      for (int h = 1; h < 32; h <<= 1) {
        const float p = ts_shfl_xor(x, h);
        x = (lane & h) ? (p - x) : (x + p);
      }
      v[k] = x;
    }
    const float a0 = v[0] + v[1], a1 = v[0] - v[1];
    const float a2 = v[2] + v[3], a3 = v[2] - v[3];
    s_buf[(0 << 8) + tid] = a0 + a2;
    s_buf[(1 << 8) + tid] = a1 + a3;
    s_buf[(2 << 8) + tid] = a0 - a2;
    s_buf[(3 << 8) + tid] = a1 - a3;
    __syncthreads();
    if (tid < 128) {
      const int base = (warp << 8) + lane;
      float u[8];
#pragma unroll
      for (int w = 0; w < 8; ++w) u[w] = s_buf[base + (w << 5)];
      wht_radix8_inplace(u);
#pragma unroll
      for (int w = 0; w < 8; ++w) s_buf[base + (w << 5)] = u[w];
    }
    __syncthreads();
  } else
#endif
  {
    if ((M_gu & 7) == 0 && (reinterpret_cast<uintptr_t>(in_row) & 15u) == 0u) {
      const uint4* iv4 = reinterpret_cast<const uint4*>(in_row);
      const int m8 = M_gu >> 3;
      for (int i = tid; i < m8; i += 256) {
        const uint4 v = iv4[i];
        const int k = i << 3;
        s_buf[k + 0] = f16_bits_to_f32(static_cast<uint16_t>(v.x & 0xFFFFu));
        s_buf[k + 1] = f16_bits_to_f32(static_cast<uint16_t>(v.x >> 16));
        s_buf[k + 2] = f16_bits_to_f32(static_cast<uint16_t>(v.y & 0xFFFFu));
        s_buf[k + 3] = f16_bits_to_f32(static_cast<uint16_t>(v.y >> 16));
        s_buf[k + 4] = f16_bits_to_f32(static_cast<uint16_t>(v.z & 0xFFFFu));
        s_buf[k + 5] = f16_bits_to_f32(static_cast<uint16_t>(v.z >> 16));
        s_buf[k + 6] = f16_bits_to_f32(static_cast<uint16_t>(v.w & 0xFFFFu));
        s_buf[k + 7] = f16_bits_to_f32(static_cast<uint16_t>(v.w >> 16));
      }
    } else {
      for (int i = tid; i < M_gu; i += 256) s_buf[i] = f16_bits_to_f32(in_row[i]);
    }
    __syncthreads();
    if (do_gu) wht_shared_inplace(s_buf, M_gu, tid, 256);
  }
  const float inv_gu = do_gu ? rsqrtf(static_cast<float>(M_gu)) : 1.0f;

  const uint32_t* nm_gu = neg_out_gu + static_cast<size_t>(e) * (M_gu >> 5);
  const uint32_t* nm_dn = neg_in_dn + static_cast<size_t>(e) * (half_m >> 5);
  const bool do_dn = (seed_in_dn != 0ULL && (half_m & (half_m - 1)) == 0 && half_m >= 16);
  float rmax = 0.0f;
#if TS_WARP_SIZE == 32
  if (half_m == 512 && do_dn) {
    // Fast path for M_gu=1024, K_dn=512: keep act_v[0..1] in registers straight into WHT-512 Pass 1
    // and fuse amax into WHT-512 Pass 2 (saves 3 __syncthreads() + 2 LDS round-trips!).
    float v0, v1;
    {
      float g0 = s_buf[tid] * inv_gu;
      float u0 = s_buf[512 + tid] * inv_gu;
      float g1 = s_buf[256 + tid] * inv_gu;
      float u1 = s_buf[768 + tid] * inv_gu;
      if (do_gu) {
        const uint32_t m0 = nm_gu[tid >> 5];
        const uint32_t m1 = nm_gu[(256 + tid) >> 5];
        const uint32_t m2 = nm_gu[(512 + tid) >> 5];
        const uint32_t m3 = nm_gu[(768 + tid) >> 5];
        const int b = tid & 31;
        g0 = apply_neg_bit(g0, m0, b);
        u0 = apply_neg_bit(u0, m2, b);
        g1 = apply_neg_bit(g1, m1, b);
        u1 = apply_neg_bit(u1, m3, b);
      }
      v0 = apply_neg_bit(dev::silu(g0) * u0, nm_dn[tid >> 5], tid & 31);
      v1 = apply_neg_bit(dev::silu(g1) * u1, nm_dn[(256 + tid) >> 5], tid & 31);
    }
#pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
      const float p0 = ts_shfl_xor(v0, h);
      v0 = (lane & h) ? (p0 - v0) : (v0 + p0);
      const float p1 = ts_shfl_xor(v1, h);
      v1 = (lane & h) ? (p1 - v1) : (v1 + p1);
    }
    s_buf[tid] = v0 + v1;
    s_buf[256 + tid] = v0 - v1;
    __syncthreads();
    if (tid < 64) {
      const int base = (warp << 8) + lane;
      float u[8];
#pragma unroll
      for (int w = 0; w < 8; ++w) u[w] = s_buf[base + (w << 5)];
      wht_radix8_inplace(u);
      float amax = 0.0f;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        s_buf[base + (w << 5)] = u[w];
        amax = fmaxf(amax, fabsf(u[w]));
      }
      amax = ts_warp_max(amax);
      if (lane == 0) s_max[warp] = amax;
    }
    __syncthreads();
    rmax = fmaxf(s_max[0], s_max[1]);
  } else
#endif
  {
    float act_v[8];
    const int n_iter = (half_m + 255) >> 8;
    for (int k = 0; k < n_iter; ++k) {
      const int d = tid + (k << 8);
      if (d < half_m) {
        float g = s_buf[d] * inv_gu;
        float u = s_buf[half_m + d] * inv_gu;
        if (do_gu) {
          g = apply_neg_bit(g, nm_gu[d >> 5], d & 31);
          const int du = half_m + d;
          u = apply_neg_bit(u, nm_gu[du >> 5], du & 31);
        }
        float v = dev::silu(g) * u;
        if (do_dn) v = apply_neg_bit(v, nm_dn[d >> 5], d & 31);
        act_v[k] = v;
      }
    }
    __syncthreads();
    for (int k = 0; k < n_iter; ++k) {
      const int d = tid + (k << 8);
      if (d < half_m) s_buf[d] = act_v[k];
    }
    __syncthreads();
    if (do_dn) wht_shared_inplace(s_buf, half_m, tid, 256);

    float amax = 0.0f;
    for (int d = tid; d < half_m; d += 256) amax = fmaxf(amax, fabsf(s_buf[d]));
    amax = ts_warp_max(amax);
    if (lane == 0) s_max[warp] = amax;
    __syncthreads();
    rmax = s_max[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) rmax = fmaxf(rmax, s_max[w]);
  }
  const float inv_dn = do_dn ? rsqrtf(static_cast<float>(half_m)) : 1.0f;
  const float sc = (rmax > 0.0f) ? (rmax * inv_dn * (1.0f / 440.0f)) : 0.0f;
  const float inv_sc = (rmax > 0.0f) ? (440.0f / rmax) : 0.0f;
  if (tid == 0) x_sc_dn[idx] = sc;

  uint32_t* dst32 = reinterpret_cast<uint32_t*>(x_rot_dn_fp8 + static_cast<size_t>(idx) * half_m);
  const int k4 = half_m >> 2;
  for (int i = tid; i < k4; i += 256) {
    const float4 f = *reinterpret_cast<const float4*>(&s_buf[i << 2]);
    dst32[i] = octane_cvt_4xf32_to_e4m3x4(f.x * inv_sc, f.y * inv_sc, f.z * inv_sc, f.w * inv_sc);
  }
#else
  (void)y_rot_gu_f16; (void)topk_ids; (void)expert_tks; (void)metas_gu; (void)metas_dn; (void)neg_out_gu; (void)neg_in_dn;
  (void)x_rot_dn_fp8; (void)x_sc_dn; (void)total_slots; (void)M_gu;
#endif
}

// Wave 25/34: Native gfx12 FP8 WMMA Grouped Expert Prefill GEMM with 128/192-token Decode-Once Tile Worklist
// (K=16 6 KB s_x -> 10.67 KB LDS -> 6 blk/WGP; 2-stage double-buffer for <=64, 128, and 192-tok decode-once modes;
// zero-s_tile register-shuffle fast path for bq <= 15; FP16 y_rot output; <=128 VGPRs with zero spills).
#if defined(TS_DEVICE_HIP)
__global__ void __launch_bounds__(128, 2) octane_moe_grouped_wmma_fp8_gfx12_kernel(
#else
__global__ void __launch_bounds__(128, 4) octane_moe_grouped_wmma_fp8_gfx12_kernel(
#endif
    const uint8_t* __restrict__ w_bits,
    const OctaneExpertMeta* __restrict__ metas,
    const uint8_t* __restrict__ lut4096_fp8,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ tile_pack,
    const int32_t* __restrict__ num_tiles_ptr,
    const uint8_t* __restrict__ x_fp8,
    const float* __restrict__ x_sc,
    uint16_t* __restrict__ y_rot_f16,
    int M, int K, int tile_toks = 128) {
#if defined(__gfx1201__) || defined(__gfx1200__)
  using int2_v = int __attribute__((ext_vector_type(2)));
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= num_tiles_ptr[0]) return;
  const int tp = tile_pack[tile_idx];
  const int e = tp & 0xFFFu;
  const int m0 = tp >> 12;
  const int s0 = expert_offsets[e];
  const int s1 = expert_offsets[e + 1];
  const int cnt = s1 - s0;
  if (m0 >= cnt) return;

  __shared__ uint8_t s_sval[4096];        // 4 KB: FP8 E4M3FN state table!
  __shared__ uint8_t s_x[6][4][16][16];   // 6 KB: XOR-swizzled 0-bank-conflict K=16 FP8 X (double-buffered up to 192-tok!)
  __shared__ uint32_t s_tile[4][42];      // 672 B: per-warp pre-swapped tile words for bq in 17..20!

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // Load 4 KB s_sval into LDS (2 uint4 loads/thread).
  const uint4* lut_v4 = reinterpret_cast<const uint4*>(lut4096_fp8);
  uint4* sval_v4 = reinterpret_cast<uint4*>(s_sval);
  sval_v4[tid] = lut_v4[tid];
  sval_v4[tid + 128] = lut_v4[tid + 128];

  const int tm = static_cast<int>(blockIdx.x) * 4 + warp;
  const int row_base = tm * 16;
  const OctaneExpertMeta m = metas[e];
  const float scale = f16_bits_to_f32(m.scale_f16);
  const int bq = static_cast<int>(m.bpw_quarters);
  const int n_tiles_k = K >> 4;
  const size_t tile_bytes = static_cast<size_t>(bq) * 8u;
  const int row_stream_bytes = static_cast<int>(static_cast<size_t>(n_tiles_k) * tile_bytes);
  const uint8_t* row_stream = w_bits + m.bit_offset_bytes + static_cast<size_t>(tm) * row_stream_bytes;

  const int xr = tid >> 1;        // 0..63
  const int xh = (tid & 1) << 3;  // 0 or 8 (bytes)
  const int lrow = lane & 15;
  // XOR bit 3 of row into half-select: 0 bank conflicts on both ds_write_b64 and ds_read_b64 with 16 B stride!
  const int sx_store_off = (xr << 4) | (((tid & 1) ^ ((xr >> 3) & 1)) << 3);
  const int sx_load_off = (lrow << 4) | (((lane >> 4) ^ ((lrow >> 3) & 1)) << 3);

  __syncthreads();

  {
    tile::float8 c0[4]{};
    tile::float8 c1[4]{};
    tile::float8 c2[4]{};
    const int tile_end = (m0 + tile_toks < cnt) ? (m0 + tile_toks) : cnt;
    const int rem_toks = tile_end - m0;
    const bool has_hi = (rem_toks > 64);
    const bool has_hi2 = (rem_toks > 128);
    const uint8_t* x_base = x_fp8 + static_cast<size_t>(s0 + m0) * K;
    const int x_row_off = xr * K + xh;
    const size_t hi_stride = static_cast<size_t>(64) * K;
    const size_t hi2_stride = static_cast<size_t>(128) * K;
    const bool lo_ok = (xr < rem_toks);
    const bool hi_ok = (has_hi && (xr + 64 < rem_toks));
    const bool hi2_ok = (has_hi2 && (xr + 128 < rem_toks));
    auto load_sx_lo = [&](int buf, int tk) {
      *reinterpret_cast<uint2*>(&s_x[buf][0][0][0] + sx_store_off) =
          lo_ok ? *reinterpret_cast<const uint2*>(x_base + x_row_off + (static_cast<size_t>(tk) << 4))
                : make_uint2(0u, 0u);
    };
    auto load_sx_hi = [&](int buf, int tk) {
      *reinterpret_cast<uint2*>(&s_x[buf][0][0][0] + sx_store_off) =
          hi_ok ? *reinterpret_cast<const uint2*>(x_base + hi_stride + x_row_off + (static_cast<size_t>(tk) << 4))
                : make_uint2(0u, 0u);
    };
    auto load_sx_hi2 = [&](int buf, int tk) {
      *reinterpret_cast<uint2*>(&s_x[buf][0][0][0] + sx_store_off) =
          hi2_ok ? *reinterpret_cast<const uint2*>(x_base + hi2_stride + x_row_off + (static_cast<size_t>(tk) << 4))
                 : make_uint2(0u, 0u);
    };

    auto run_wmma_loop = [&](auto prefetch_fn, auto decode_fn) {
      using RawT = decltype(prefetch_fn(0));
      if (!has_hi) {
        load_sx_lo(0, 0);
        RawT r_cur = (row_base < M) ? prefetch_fn(0) : RawT{};
        __syncthreads();
        int2_v b_cur = (row_base < M) ? decode_fn(r_cur) : int2_v{0, 0};
        for (int tk = 0; tk < n_tiles_k; ++tk) {
          const int cur = tk & 1;
          const int nxt = cur ^ 1;
          RawT r_nxt{};
          if (tk + 1 < n_tiles_k) {
            load_sx_lo(nxt, tk + 1);
            if (row_base < M) r_nxt = prefetch_fn(tk + 1);
          }
          if (row_base < M) {
            const uint8_t* sx_cur = &s_x[cur][0][0][0] + sx_load_off;
            const int2_v a0 = *reinterpret_cast<const int2_v*>(sx_cur + 0 * 256);
            const int2_v a1 = *reinterpret_cast<const int2_v*>(sx_cur + 1 * 256);
            c0[0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b_cur, c0[0]);
            c0[1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b_cur, c0[1]);
            const int2_v a2 = *reinterpret_cast<const int2_v*>(sx_cur + 2 * 256);
            const int2_v a3 = *reinterpret_cast<const int2_v*>(sx_cur + 3 * 256);
            c0[2] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a2, b_cur, c0[2]);
            c0[3] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a3, b_cur, c0[3]);
          }
          if (tk + 1 < n_tiles_k) {
            int2_v b_nxt = (row_base < M) ? decode_fn(r_nxt) : int2_v{0, 0};
            __syncthreads();
            b_cur = b_nxt;
          }
        }
      } else if (!has_hi2) {
        // Double-buffered 128-token loop: 1 __syncthreads()/K-tile (down from 2), overlapping
        // load_sx_lo + load_sx_hi + prefetch_fn + decode_fn with all 8 FP8 WMMAs!
        load_sx_lo(0, 0);
        load_sx_hi(1, 0);
        RawT r_cur = (row_base < M) ? prefetch_fn(0) : RawT{};
        __syncthreads();
        int2_v b_cur = (row_base < M) ? decode_fn(r_cur) : int2_v{0, 0};
        for (int tk = 0; tk < n_tiles_k; ++tk) {
          const int cur_lo = (tk & 1) << 1;
          const int nxt_lo = cur_lo ^ 2;
          RawT r_nxt{};
          if (tk + 1 < n_tiles_k) {
            load_sx_lo(nxt_lo, tk + 1);
            load_sx_hi(nxt_lo + 1, tk + 1);
            if (row_base < M) r_nxt = prefetch_fn(tk + 1);
          }
          if (row_base < M) {
            const uint8_t* sx_lo = &s_x[cur_lo][0][0][0] + sx_load_off;
            const int2_v a0 = *reinterpret_cast<const int2_v*>(sx_lo + 0 * 256);
            const int2_v a1 = *reinterpret_cast<const int2_v*>(sx_lo + 1 * 256);
            c0[0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b_cur, c0[0]);
            c0[1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b_cur, c0[1]);
            const int2_v a2 = *reinterpret_cast<const int2_v*>(sx_lo + 2 * 256);
            const int2_v a3 = *reinterpret_cast<const int2_v*>(sx_lo + 3 * 256);
            c0[2] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a2, b_cur, c0[2]);
            c0[3] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a3, b_cur, c0[3]);
            const uint8_t* sx_hi = &s_x[cur_lo + 1][0][0][0] + sx_load_off;
            const int2_v d0 = *reinterpret_cast<const int2_v*>(sx_hi + 0 * 256);
            const int2_v d1 = *reinterpret_cast<const int2_v*>(sx_hi + 1 * 256);
            c1[0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(d0, b_cur, c1[0]);
            c1[1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(d1, b_cur, c1[1]);
            const int2_v d2 = *reinterpret_cast<const int2_v*>(sx_hi + 2 * 256);
            const int2_v d3 = *reinterpret_cast<const int2_v*>(sx_hi + 3 * 256);
            c1[2] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(d2, b_cur, c1[2]);
            c1[3] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(d3, b_cur, c1[3]);
          }
          if (tk + 1 < n_tiles_k) {
            int2_v b_nxt = (row_base < M) ? decode_fn(r_nxt) : int2_v{0, 0};
            __syncthreads();
            b_cur = b_nxt;
          }
        }
      } else {
        // Double-buffered 192-token loop: 1 __syncthreads()/K-tile, decoding b_cur ONCE for all 12 FP8 WMMAs
        // while overlapping load_sx_lo + load_sx_hi + load_sx_hi2 + prefetch_fn + decode_fn!
        load_sx_lo(0, 0);
        load_sx_hi(1, 0);
        load_sx_hi2(2, 0);
        RawT r_cur = (row_base < M) ? prefetch_fn(0) : RawT{};
        __syncthreads();
        int2_v b_cur = (row_base < M) ? decode_fn(r_cur) : int2_v{0, 0};
        for (int tk = 0; tk < n_tiles_k; ++tk) {
          const int cur_lo = (tk & 1) ? 3 : 0;
          const int nxt_lo = (tk & 1) ? 0 : 3;
          RawT r_nxt{};
          if (tk + 1 < n_tiles_k) {
            load_sx_lo(nxt_lo, tk + 1);
            load_sx_hi(nxt_lo + 1, tk + 1);
            load_sx_hi2(nxt_lo + 2, tk + 1);
            if (row_base < M) r_nxt = prefetch_fn(tk + 1);
          }
          if (row_base < M) {
            const uint8_t* sx_lo = &s_x[cur_lo][0][0][0] + sx_load_off;
            const int2_v a0 = *reinterpret_cast<const int2_v*>(sx_lo + 0 * 256);
            const int2_v a1 = *reinterpret_cast<const int2_v*>(sx_lo + 1 * 256);
            c0[0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b_cur, c0[0]);
            c0[1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b_cur, c0[1]);
            const int2_v a2 = *reinterpret_cast<const int2_v*>(sx_lo + 2 * 256);
            const int2_v a3 = *reinterpret_cast<const int2_v*>(sx_lo + 3 * 256);
            c0[2] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a2, b_cur, c0[2]);
            c0[3] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a3, b_cur, c0[3]);
            const uint8_t* sx_hi = &s_x[cur_lo + 1][0][0][0] + sx_load_off;
            const int2_v d0 = *reinterpret_cast<const int2_v*>(sx_hi + 0 * 256);
            const int2_v d1 = *reinterpret_cast<const int2_v*>(sx_hi + 1 * 256);
            c1[0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(d0, b_cur, c1[0]);
            c1[1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(d1, b_cur, c1[1]);
            const int2_v d2 = *reinterpret_cast<const int2_v*>(sx_hi + 2 * 256);
            const int2_v d3 = *reinterpret_cast<const int2_v*>(sx_hi + 3 * 256);
            c1[2] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(d2, b_cur, c1[2]);
            c1[3] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(d3, b_cur, c1[3]);
            const uint8_t* sx_hi2 = &s_x[cur_lo + 2][0][0][0] + sx_load_off;
            const int2_v e0 = *reinterpret_cast<const int2_v*>(sx_hi2 + 0 * 256);
            const int2_v e1 = *reinterpret_cast<const int2_v*>(sx_hi2 + 1 * 256);
            c2[0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(e0, b_cur, c2[0]);
            c2[1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(e1, b_cur, c2[1]);
            const int2_v e2 = *reinterpret_cast<const int2_v*>(sx_hi2 + 2 * 256);
            const int2_v e3 = *reinterpret_cast<const int2_v*>(sx_hi2 + 3 * 256);
            c2[2] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(e2, b_cur, c2[2]);
            c2[3] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(e3, b_cur, c2[3]);
          }
          if (tk + 1 < n_tiles_k) {
            int2_v b_nxt = (row_base < M) ? decode_fn(r_nxt) : int2_v{0, 0};
            __syncthreads();
            b_cur = b_nxt;
          }
        }
      }
    };

    if (scale != 0.0f && n_tiles_k > 0) {
      if (bq == 16) {
        const int word_idx = (lrow << 1) | (lane >> 4);
        const int src_lane = (lane >= 16) ? (lane - 16) : ((lane == 0) ? 0 : (lane + 15));
        auto prefetch16 = [&](int tk) -> uint2 {
          const size_t off = static_cast<size_t>(tk) << 7;
          const uint32_t w = octane_nt_u32(&reinterpret_cast<const uint32_t*>(row_stream + off)[word_idx]);
          const uint32_t c = (lane == 0 && tk > 0) ? static_cast<uint32_t>(octane_nt_u8(&row_stream[off - 1])) : 0u;
          return make_uint2(w, c);
        };
        auto decode16 = [&](uint2 r) -> int2_v {
          const uint32_t w = octane_bswap32(r.x);
          const uint32_t wp = ts_shfl(w, src_lane);
          // Bit-parallel st2..st7 depend only on w, issuing 6 LDS loads in parallel with carry!
          const uint32_t b2 = static_cast<uint32_t>(s_sval[w >> 20]);
          const uint32_t b3 = static_cast<uint32_t>(s_sval[(w >> 16) & 0xFFFu]);
          const uint32_t b4 = static_cast<uint32_t>(s_sval[(w >> 12) & 0xFFFu]);
          const uint32_t b5 = static_cast<uint32_t>(s_sval[(w >>  8) & 0xFFFu]);
          const uint32_t b6 = static_cast<uint32_t>(s_sval[(w >>  4) & 0xFFFu]);
          const uint32_t b7 = static_cast<uint32_t>(s_sval[ w        & 0xFFFu]);
          const uint32_t carry = (lane == 0) ? r.y : (wp & 0xFFu);
          const uint32_t b0 = static_cast<uint32_t>(s_sval[((carry << 4) | (w >> 28)) & 0xFFFu]);
          const uint32_t b1 = static_cast<uint32_t>(s_sval[((carry & 0xFu) << 8) | (w >> 24)]);
          const uint32_t lo32 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
          const uint32_t hi32 = b4 | (b5 << 8) | (b6 << 16) | (b7 << 24);
          return int2_v{static_cast<int>(lo32), static_cast<int>(hi32)};
        };
        run_wmma_loop(prefetch16, decode16);
      } else if (bq < 16) {
        // Zero-s_tile register-shuffle fast path: tile_words = bq*2 <= 30, carry (lane 0) + words 1..tile_words
        // fit in 1 VGPR/lane with max(wi1 + 1) <= 31 (zero s_tile LDS writes/reads, zero wave barrier!).
        const OctaneBqParams bp = make_bq_params(bq);
        const int tile_words = bq * 2;
        const int g0 = (lrow << 2) | ((lane >> 4) << 1);
        const int bf0 = g0 * bq + bp.e0_m12 + 32;
        const int sh1 = 20 - bp.d1, sh2 = 20 - bp.d2, sh3 = 20 - bp.d3;
        auto prefetch_shfl = [&](int tk) -> uint32_t {
          const uint8_t* tp = row_stream + static_cast<size_t>(tk) * tile_bytes;
          const uint32_t* t32 = reinterpret_cast<const uint32_t*>(tp);
          if (lane == 0) {
            return (tk > 0) ? octane_nt_u32(reinterpret_cast<const uint32_t*>(tp - 4)) : 0u;
          }
          return (lane <= tile_words) ? octane_nt_u32(&t32[lane - 1]) : 0u;
        };
        auto decode_shfl = [&](uint32_t w_raw) -> int2_v {
          const uint32_t w_shfl = octane_bswap32(w_raw);
          const int bf1 = bf0 + bq;
          const uint32_t top0 = octane_funnelshift_l(ts_shfl(w_shfl, bf0 >> 5), ts_shfl(w_shfl, (bf0 >> 5) + 1), bf0 & 31);
          const uint32_t top1 = octane_funnelshift_l(ts_shfl(w_shfl, bf1 >> 5), ts_shfl(w_shfl, (bf1 >> 5) + 1), bf1 & 31);
          const uint32_t lo32 = static_cast<uint32_t>(s_sval[(top0 >> 20) & 4095u]) |
                                (static_cast<uint32_t>(s_sval[(top0 >> sh1) & 4095u]) << 8) |
                                (static_cast<uint32_t>(s_sval[(top0 >> sh2) & 4095u]) << 16) |
                                (static_cast<uint32_t>(s_sval[(top0 >> sh3) & 4095u]) << 24);
          const uint32_t hi32 = static_cast<uint32_t>(s_sval[(top1 >> 20) & 4095u]) |
                                (static_cast<uint32_t>(s_sval[(top1 >> sh1) & 4095u]) << 8) |
                                (static_cast<uint32_t>(s_sval[(top1 >> sh2) & 4095u]) << 16) |
                                (static_cast<uint32_t>(s_sval[(top1 >> sh3) & 4095u]) << 24);
          return int2_v{static_cast<int>(lo32), static_cast<int>(hi32)};
        };
        run_wmma_loop(prefetch_shfl, decode_shfl);
      } else if (bq <= 20) {
        const OctaneBqParams bp = make_bq_params(bq);
        const int tile_words = bq * 2;
        const int g0 = (lrow << 2) | ((lane >> 4) << 1);
        const int bf0 = g0 * bq + bp.e0_m12 + 32;
        const int sh1 = 20 - bp.d1, sh2 = 20 - bp.d2, sh3 = 20 - bp.d3;
        uint32_t* wt = s_tile[warp];
        auto prefetch_stile = [&](int tk) -> uint3 {
          const uint8_t* tp = row_stream + static_cast<size_t>(tk) * tile_bytes;
          const uint32_t* t32 = reinterpret_cast<const uint32_t*>(tp);
          const uint32_t tw_c = (lane == 0 && tk > 0) ? octane_nt_u32(reinterpret_cast<const uint32_t*>(tp - 4)) : 0u;
          const uint32_t tw0 = (lane < tile_words) ? octane_nt_u32(&t32[lane]) : 0u;
          const uint32_t tw1 = (lane + 32 < tile_words) ? octane_nt_u32(&t32[lane + 32]) : 0u;
          return make_uint3(tw_c, tw0, tw1);
        };
        auto decode_stile = [&](uint3 r) -> int2_v {
          if (lane == 0) wt[0] = octane_bswap32(r.x);
          if (lane < tile_words) wt[lane + 1] = octane_bswap32(r.y);
          if (lane + 32 < tile_words) wt[lane + 33] = octane_bswap32(r.z);
          ts_wave_barrier();
          const int bf1 = bf0 + bq;
          const int wi0 = bf0 >> 5;
          const int wi1 = bf1 >> 5;
          const uint32_t top0 = octane_funnelshift_l(wt[wi0], wt[wi0 + 1], bf0 & 31);
          const uint32_t top1 = octane_funnelshift_l(wt[wi1], wt[wi1 + 1], bf1 & 31);
          const uint32_t lo32 = static_cast<uint32_t>(s_sval[(top0 >> 20) & 4095u]) |
                                (static_cast<uint32_t>(s_sval[(top0 >> sh1) & 4095u]) << 8) |
                                (static_cast<uint32_t>(s_sval[(top0 >> sh2) & 4095u]) << 16) |
                                (static_cast<uint32_t>(s_sval[(top0 >> sh3) & 4095u]) << 24);
          const uint32_t hi32 = static_cast<uint32_t>(s_sval[(top1 >> 20) & 4095u]) |
                                (static_cast<uint32_t>(s_sval[(top1 >> sh1) & 4095u]) << 8) |
                                (static_cast<uint32_t>(s_sval[(top1 >> sh2) & 4095u]) << 16) |
                                (static_cast<uint32_t>(s_sval[(top1 >> sh3) & 4095u]) << 24);
          return int2_v{static_cast<int>(lo32), static_cast<int>(hi32)};
        };
        run_wmma_loop(prefetch_stile, decode_stile);
      } else {
        const OctaneBqParams bp = make_bq_params(bq);
        const int step_bits = 64 * bq;
        const int g0 = (lrow << 2) | ((lane >> 4) << 1);
        auto prefetch_gen = [&](int tk) -> int { return tk; };
        auto decode_gen = [&](int tk) -> int2_v {
          const int bs0 = tk * step_bits + g0 * bq;
          const uint32_t lo32 = static_cast<uint32_t>(s_sval[octane_read_state(row_stream, bs0 + bp.e0, 12, 4095u)]) |
                                (static_cast<uint32_t>(s_sval[octane_read_state(row_stream, bs0 + bp.e1, 12, 4095u)]) << 8) |
                                (static_cast<uint32_t>(s_sval[octane_read_state(row_stream, bs0 + bp.e2, 12, 4095u)]) << 16) |
                                (static_cast<uint32_t>(s_sval[octane_read_state(row_stream, bs0 + bp.e3, 12, 4095u)]) << 24);
          const int bs1 = bs0 + bq;
          const uint32_t hi32 = static_cast<uint32_t>(s_sval[octane_read_state(row_stream, bs1 + bp.e0, 12, 4095u)]) |
                                (static_cast<uint32_t>(s_sval[octane_read_state(row_stream, bs1 + bp.e1, 12, 4095u)]) << 8) |
                                (static_cast<uint32_t>(s_sval[octane_read_state(row_stream, bs1 + bp.e2, 12, 4095u)]) << 16) |
                                (static_cast<uint32_t>(s_sval[octane_read_state(row_stream, bs1 + bp.e3, 12, 4095u)]) << 24);
          return int2_v{static_cast<int>(lo32), static_cast<int>(hi32)};
        };
        run_wmma_loop(prefetch_gen, decode_gen);
      }
    }

    if (row_base < M) {
      const int n_mtiles0 = (rem_toks >= 64) ? 4 : ((rem_toks + 15) >> 4);
#pragma nounroll
      for (int mt = 0; mt < n_mtiles0; ++mt) {
        tile::float8 cv;
        switch (mt) {
          case 0: cv = c0[0]; break;
          case 1: cv = c0[1]; break;
          case 2: cv = c0[2]; break;
          default: cv = c0[3]; break;
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int r = tile::result_row(lane, u);
          const int col = tile::result_col(lane, u);
          if (m0 + mt * 16 + r < tile_end) {
            const int gpos = s0 + m0 + mt * 16 + r;
            const float val = fminf(fmaxf(cv[u] * (scale * x_sc[gpos]), -65504.0f), 65504.0f);
            y_rot_f16[static_cast<size_t>(gpos) * M + (row_base + col)] = ts_bit_cast<uint16_t>(ts_float_to_half(val));
          }
        }
      }
      if (has_hi) {
        const int rem_hi = rem_toks - 64;
        const int n_mtiles1 = (rem_hi >= 64) ? 4 : ((rem_hi + 15) >> 4);
#pragma nounroll
        for (int mt = 0; mt < n_mtiles1; ++mt) {
          tile::float8 cv;
          switch (mt) {
            case 0: cv = c1[0]; break;
            case 1: cv = c1[1]; break;
            case 2: cv = c1[2]; break;
            default: cv = c1[3]; break;
          }
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            const int r = tile::result_row(lane, u);
            const int col = tile::result_col(lane, u);
            if (m0 + 64 + mt * 16 + r < tile_end) {
              const int gpos = s0 + m0 + 64 + mt * 16 + r;
              const float val = fminf(fmaxf(cv[u] * (scale * x_sc[gpos]), -65504.0f), 65504.0f);
              y_rot_f16[static_cast<size_t>(gpos) * M + (row_base + col)] = ts_bit_cast<uint16_t>(ts_float_to_half(val));
            }
          }
        }
      }
      if (has_hi2) {
        const int rem_hi2 = rem_toks - 128;
        const int n_mtiles2 = (rem_hi2 >= 64) ? 4 : ((rem_hi2 + 15) >> 4);
#pragma nounroll
        for (int mt = 0; mt < n_mtiles2; ++mt) {
          tile::float8 cv;
          switch (mt) {
            case 0: cv = c2[0]; break;
            case 1: cv = c2[1]; break;
            case 2: cv = c2[2]; break;
            default: cv = c2[3]; break;
          }
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            const int r = tile::result_row(lane, u);
            const int col = tile::result_col(lane, u);
            if (m0 + 128 + mt * 16 + r < tile_end) {
              const int gpos = s0 + m0 + 128 + mt * 16 + r;
              const float val = fminf(fmaxf(cv[u] * (scale * x_sc[gpos]), -65504.0f), 65504.0f);
              y_rot_f16[static_cast<size_t>(gpos) * M + (row_base + col)] = ts_bit_cast<uint16_t>(ts_float_to_half(val));
            }
          }
        }
      }
    }
  }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  (void)tile_toks;
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= num_tiles_ptr[0]) return;
  const int tp = tile_pack[tile_idx];
  const int e = tp & 0xFFFu;
  const int m0 = tp >> 12;
  const int s0 = expert_offsets[e];
  const int s1 = expert_offsets[e + 1];
  const int cnt = s1 - s0;
  if (m0 >= cnt) return;

  __shared__ uint8_t s_sval[4096];       // 4 KB: FP8 E4M3FN state table
  __shared__ uint8_t s_x[2][64][48];     // 6 KB: 16-byte aligned K=32 FP8 X (0 bank conflicts!)
  __shared__ uint32_t s_tile[4][42];     // 672 B: per-warp pre-swapped tile words for bq in 17..20

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int lrow = lane & 15;
  const int g = lane >> 2;               // 0..7
  const int t = lane & 3;                // 0..3
  const int src_lo = g + ((t & 2) ? 16 : 0);
  const int src_hi = (g + 8) + ((t & 2) ? 16 : 0);

  const uint4* lut_v4 = reinterpret_cast<const uint4*>(lut4096_fp8);
  uint4* sval_v4 = reinterpret_cast<uint4*>(s_sval);
  sval_v4[tid] = lut_v4[tid];
  sval_v4[tid + 128] = lut_v4[tid + 128];

  const int tm = static_cast<int>(blockIdx.x) * 4 + warp;
  const int row_base = tm * 16;
  const OctaneExpertMeta m = metas[e];
  const float scale = f16_bits_to_f32(m.scale_f16);
  const int bq = static_cast<int>(m.bpw_quarters);
  const int n_tiles_k = K >> 4;
  const int n_k32 = K >> 5;
  const size_t tile_bytes = static_cast<size_t>(bq) * 8u;
  const int row_stream_bytes = static_cast<int>(static_cast<size_t>(n_tiles_k) * tile_bytes);
  const uint8_t* row_stream = w_bits + m.bit_offset_bytes + static_cast<size_t>(tm) * row_stream_bytes;

  const int xr = tid >> 1;               // 0..63
  const int xh = (tid & 1) << 4;         // 0 or 16 bytes
  __syncthreads();

  {
    tile::float8 c0[4]{};
    tile::float8 c1[4]{};
    const int rem_toks = cnt - m0;
    const bool has_hi = (rem_toks > 64);
    const uint8_t* x_base = x_fp8 + static_cast<size_t>(s0 + m0) * K;
    const int x_row_off = xr * K + xh;
    const size_t hi_stride = static_cast<size_t>(64) * K;
    const bool lo_ok = (xr < rem_toks);
    const bool hi_ok = (has_hi && (xr + 64 < rem_toks));

    auto load_sx_lo = [&](int buf, int k32) {
      *reinterpret_cast<uint4*>(&s_x[buf][xr][xh]) =
          lo_ok ? *reinterpret_cast<const uint4*>(x_base + x_row_off + (static_cast<size_t>(k32) << 5))
                : make_uint4(0u, 0u, 0u, 0u);
    };
    auto load_sx_hi = [&](int buf, int k32) {
      *reinterpret_cast<uint4*>(&s_x[buf][xr][xh]) =
          hi_ok ? *reinterpret_cast<const uint4*>(x_base + hi_stride + x_row_off + (static_cast<size_t>(k32) << 5))
                : make_uint4(0u, 0u, 0u, 0u);
    };
    auto mma_fp8_16x16x32 = [&](const uint8_t (*sx)[48], int mt, uint4 b, tile::float8& c) {
      const int r0 = mt * 16 + g;
      const int r1 = r0 + 8;
      const int c0_off = t << 2;
      const int c1_off = 16 + (t << 2);
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sx[r0][c0_off]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sx[r1][c0_off]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sx[r0][c1_off]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sx[r1][c1_off]);
      asm volatile(
          "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
          "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
          : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b.x), "r"(b.y));
      asm volatile(
          "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
          "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
          : "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
          : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b.z), "r"(b.w));
    };
    auto pack_b32 = [&](uint2 u0, uint2 u1) -> uint4 {
      const uint32_t l0a = ts_shfl(u0.x, src_lo), l0b = ts_shfl(u0.y, src_lo);
      const uint32_t h0a = ts_shfl(u0.x, src_hi), h0b = ts_shfl(u0.y, src_hi);
      const uint32_t l1a = ts_shfl(u1.x, src_lo), l1b = ts_shfl(u1.y, src_lo);
      const uint32_t h1a = ts_shfl(u1.x, src_hi), h1b = ts_shfl(u1.y, src_hi);
      return make_uint4((t & 1) ? l0b : l0a, (t & 1) ? l1b : l1a,
                        (t & 1) ? h0b : h0a, (t & 1) ? h1b : h1a);
    };

    auto run_mma_loop = [&](auto prefetch_fn, auto decode_fn) {
      using RawT = decltype(prefetch_fn(0));
      if (!has_hi) {
        load_sx_lo(0, 0);
        RawT r0 = (row_base < M) ? prefetch_fn(0) : RawT{};
        RawT r1 = (row_base < M) ? prefetch_fn(1) : RawT{};
        __syncthreads();
        uint4 b_cur = (row_base < M) ? pack_b32(decode_fn(r0), decode_fn(r1)) : make_uint4(0u, 0u, 0u, 0u);
        for (int k32 = 0; k32 < n_k32; ++k32) {
          const int cur = k32 & 1;
          const int nxt = cur ^ 1;
          RawT nr0{}, nr1{};
          if (k32 + 1 < n_k32) {
            load_sx_lo(nxt, k32 + 1);
            if (row_base < M) {
              nr0 = prefetch_fn((k32 + 1) * 2);
              nr1 = prefetch_fn((k32 + 1) * 2 + 1);
            }
          }
          if (row_base < M) {
            mma_fp8_16x16x32(s_x[cur], 0, b_cur, c0[0]);
            mma_fp8_16x16x32(s_x[cur], 1, b_cur, c0[1]);
            mma_fp8_16x16x32(s_x[cur], 2, b_cur, c0[2]);
            mma_fp8_16x16x32(s_x[cur], 3, b_cur, c0[3]);
          }
          uint4 b_nxt = (k32 + 1 < n_k32 && row_base < M) ? pack_b32(decode_fn(nr0), decode_fn(nr1))
                                                          : make_uint4(0u, 0u, 0u, 0u);
          __syncthreads();
          b_cur = b_nxt;
        }
      } else {
        RawT r0 = (row_base < M) ? prefetch_fn(0) : RawT{};
        RawT r1 = (row_base < M) ? prefetch_fn(1) : RawT{};
        load_sx_lo(0, 0);
        load_sx_hi(1, 0);
        uint4 b_cur = (row_base < M) ? pack_b32(decode_fn(r0), decode_fn(r1)) : make_uint4(0u, 0u, 0u, 0u);
        __syncthreads();
        for (int k32 = 0; k32 < n_k32; ++k32) {
          RawT nr0{}, nr1{};
          if (k32 + 1 < n_k32 && row_base < M) {
            nr0 = prefetch_fn((k32 + 1) * 2);
            nr1 = prefetch_fn((k32 + 1) * 2 + 1);
          }
          if (row_base < M) {
            mma_fp8_16x16x32(s_x[0], 0, b_cur, c0[0]);
            mma_fp8_16x16x32(s_x[0], 1, b_cur, c0[1]);
            mma_fp8_16x16x32(s_x[0], 2, b_cur, c0[2]);
            mma_fp8_16x16x32(s_x[0], 3, b_cur, c0[3]);
            mma_fp8_16x16x32(s_x[1], 0, b_cur, c1[0]);
            mma_fp8_16x16x32(s_x[1], 1, b_cur, c1[1]);
            mma_fp8_16x16x32(s_x[1], 2, b_cur, c1[2]);
            mma_fp8_16x16x32(s_x[1], 3, b_cur, c1[3]);
          }
          if (k32 + 1 < n_k32) {
            __syncthreads();
            load_sx_lo(0, k32 + 1);
            load_sx_hi(1, k32 + 1);
            b_cur = (row_base < M) ? pack_b32(decode_fn(nr0), decode_fn(nr1)) : make_uint4(0u, 0u, 0u, 0u);
            __syncthreads();
          }
        }
      }
    };

    if (scale != 0.0f && n_k32 > 0) {
      if (bq == 16) {
        const int word_idx = (lrow << 1) | (lane >> 4);
        const int src_lane = (lane >= 16) ? (lane - 16) : ((lane == 0) ? 0 : (lane + 15));
        auto prefetch16 = [&](int tk) -> uint2 {
          const size_t off = static_cast<size_t>(tk) << 7;
          const uint32_t w = octane_nt_u32(&reinterpret_cast<const uint32_t*>(row_stream + off)[word_idx]);
          const uint32_t c = (lane == 0 && tk > 0) ? static_cast<uint32_t>(octane_nt_u8(&row_stream[off - 1])) : 0u;
          return make_uint2(w, c);
        };
        auto decode16 = [&](uint2 r) -> uint2 {
          const uint32_t w = octane_bswap32(r.x);
          const uint32_t wp = ts_shfl(w, src_lane);
          const uint32_t b2 = static_cast<uint32_t>(s_sval[w >> 20]);
          const uint32_t b3 = static_cast<uint32_t>(s_sval[(w >> 16) & 0xFFFu]);
          const uint32_t b4 = static_cast<uint32_t>(s_sval[(w >> 12) & 0xFFFu]);
          const uint32_t b5 = static_cast<uint32_t>(s_sval[(w >>  8) & 0xFFFu]);
          const uint32_t b6 = static_cast<uint32_t>(s_sval[(w >>  4) & 0xFFFu]);
          const uint32_t b7 = static_cast<uint32_t>(s_sval[ w        & 0xFFFu]);
          const uint32_t carry = (lane == 0) ? r.y : (wp & 0xFFu);
          const uint32_t b0 = static_cast<uint32_t>(s_sval[((carry << 4) | (w >> 28)) & 0xFFFu]);
          const uint32_t b1 = static_cast<uint32_t>(s_sval[((carry & 0xFu) << 8) | (w >> 24)]);
          return make_uint2(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24),
                            b4 | (b5 << 8) | (b6 << 16) | (b7 << 24));
        };
        run_mma_loop(prefetch16, decode16);
      } else if (bq < 16) {
        const OctaneBqParams bp = make_bq_params(bq);
        const int tile_words = bq * 2;
        const int g0 = (lrow << 2) | ((lane >> 4) << 1);
        const int bf0 = g0 * bq + bp.e0_m12 + 32;
        const int sh1 = 20 - bp.d1, sh2 = 20 - bp.d2, sh3 = 20 - bp.d3;
        auto prefetch_shfl = [&](int tk) -> uint32_t {
          const uint8_t* tp = row_stream + static_cast<size_t>(tk) * tile_bytes;
          const uint32_t* t32 = reinterpret_cast<const uint32_t*>(tp);
          if (lane == 0) return (tk > 0) ? octane_nt_u32(reinterpret_cast<const uint32_t*>(tp - 4)) : 0u;
          return (lane <= tile_words) ? octane_nt_u32(&t32[lane - 1]) : 0u;
        };
        auto decode_shfl = [&](uint32_t w_raw) -> uint2 {
          const uint32_t w_shfl = octane_bswap32(w_raw);
          const int bf1 = bf0 + bq;
          const uint32_t top0 = octane_funnelshift_l(ts_shfl(w_shfl, bf0 >> 5), ts_shfl(w_shfl, (bf0 >> 5) + 1), bf0 & 31);
          const uint32_t top1 = octane_funnelshift_l(ts_shfl(w_shfl, bf1 >> 5), ts_shfl(w_shfl, (bf1 >> 5) + 1), bf1 & 31);
          const uint32_t lo32 = static_cast<uint32_t>(s_sval[(top0 >> 20) & 4095u]) |
                                (static_cast<uint32_t>(s_sval[(top0 >> sh1) & 4095u]) << 8) |
                                (static_cast<uint32_t>(s_sval[(top0 >> sh2) & 4095u]) << 16) |
                                (static_cast<uint32_t>(s_sval[(top0 >> sh3) & 4095u]) << 24);
          const uint32_t hi32 = static_cast<uint32_t>(s_sval[(top1 >> 20) & 4095u]) |
                                (static_cast<uint32_t>(s_sval[(top1 >> sh1) & 4095u]) << 8) |
                                (static_cast<uint32_t>(s_sval[(top1 >> sh2) & 4095u]) << 16) |
                                (static_cast<uint32_t>(s_sval[(top1 >> sh3) & 4095u]) << 24);
          return make_uint2(lo32, hi32);
        };
        run_mma_loop(prefetch_shfl, decode_shfl);
      } else if (bq <= 20) {
        const OctaneBqParams bp = make_bq_params(bq);
        const int tile_words = bq * 2;
        const int g0 = (lrow << 2) | ((lane >> 4) << 1);
        const int bf0 = g0 * bq + bp.e0_m12 + 32;
        const int sh1 = 20 - bp.d1, sh2 = 20 - bp.d2, sh3 = 20 - bp.d3;
        uint32_t* wt = s_tile[warp];
        auto prefetch_stile = [&](int tk) -> uint3 {
          const uint8_t* tp = row_stream + static_cast<size_t>(tk) * tile_bytes;
          const uint32_t* t32 = reinterpret_cast<const uint32_t*>(tp);
          const uint32_t tw_c = (lane == 0 && tk > 0) ? octane_nt_u32(reinterpret_cast<const uint32_t*>(tp - 4)) : 0u;
          const uint32_t tw0 = (lane < tile_words) ? octane_nt_u32(&t32[lane]) : 0u;
          const uint32_t tw1 = (lane + 32 < tile_words) ? octane_nt_u32(&t32[lane + 32]) : 0u;
          return make_uint3(tw_c, tw0, tw1);
        };
        auto decode_stile = [&](uint3 r) -> uint2 {
          if (lane == 0) wt[0] = octane_bswap32(r.x);
          if (lane < tile_words) wt[lane + 1] = octane_bswap32(r.y);
          if (lane + 32 < tile_words) wt[lane + 33] = octane_bswap32(r.z);
          ts_wave_barrier();
          const int bf1 = bf0 + bq;
          const int wi0 = bf0 >> 5;
          const int wi1 = bf1 >> 5;
          const uint32_t top0 = octane_funnelshift_l(wt[wi0], wt[wi0 + 1], bf0 & 31);
          const uint32_t top1 = octane_funnelshift_l(wt[wi1], wt[wi1 + 1], bf1 & 31);
          const uint32_t lo32 = static_cast<uint32_t>(s_sval[(top0 >> 20) & 4095u]) |
                                (static_cast<uint32_t>(s_sval[(top0 >> sh1) & 4095u]) << 8) |
                                (static_cast<uint32_t>(s_sval[(top0 >> sh2) & 4095u]) << 16) |
                                (static_cast<uint32_t>(s_sval[(top0 >> sh3) & 4095u]) << 24);
          const uint32_t hi32 = static_cast<uint32_t>(s_sval[(top1 >> 20) & 4095u]) |
                                (static_cast<uint32_t>(s_sval[(top1 >> sh1) & 4095u]) << 8) |
                                (static_cast<uint32_t>(s_sval[(top1 >> sh2) & 4095u]) << 16) |
                                (static_cast<uint32_t>(s_sval[(top1 >> sh3) & 4095u]) << 24);
          return make_uint2(lo32, hi32);
        };
        run_mma_loop(prefetch_stile, decode_stile);
      } else {
        const OctaneBqParams bp = make_bq_params(bq);
        const int step_bits = 64 * bq;
        const int g0 = (lrow << 2) | ((lane >> 4) << 1);
        auto prefetch_gen = [&](int tk) -> int { return tk; };
        auto decode_gen = [&](int tk) -> uint2 {
          const int bs0 = tk * step_bits + g0 * bq;
          const uint32_t lo32 = static_cast<uint32_t>(s_sval[octane_read_state(row_stream, bs0 + bp.e0, 12, 4095u)]) |
                                (static_cast<uint32_t>(s_sval[octane_read_state(row_stream, bs0 + bp.e1, 12, 4095u)]) << 8) |
                                (static_cast<uint32_t>(s_sval[octane_read_state(row_stream, bs0 + bp.e2, 12, 4095u)]) << 16) |
                                (static_cast<uint32_t>(s_sval[octane_read_state(row_stream, bs0 + bp.e3, 12, 4095u)]) << 24);
          const int bs1 = bs0 + bq;
          const uint32_t hi32 = static_cast<uint32_t>(s_sval[octane_read_state(row_stream, bs1 + bp.e0, 12, 4095u)]) |
                                (static_cast<uint32_t>(s_sval[octane_read_state(row_stream, bs1 + bp.e1, 12, 4095u)]) << 8) |
                                (static_cast<uint32_t>(s_sval[octane_read_state(row_stream, bs1 + bp.e2, 12, 4095u)]) << 16) |
                                (static_cast<uint32_t>(s_sval[octane_read_state(row_stream, bs1 + bp.e3, 12, 4095u)]) << 24);
          return make_uint2(lo32, hi32);
        };
        run_mma_loop(prefetch_gen, decode_gen);
      }
    }

    if (row_base < M) {
      const int n_mtiles0 = (rem_toks >= 64) ? 4 : ((rem_toks + 15) >> 4);
#pragma nounroll
      for (int mt = 0; mt < n_mtiles0; ++mt) {
        tile::float8 cv;
        switch (mt) {
          case 0: cv = c0[0]; break;
          case 1: cv = c0[1]; break;
          case 2: cv = c0[2]; break;
          default: cv = c0[3]; break;
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
          const int r = tile::result_row(lane, u);
          const int col = tile::result_col(lane, u);
          if (m0 + mt * 16 + r < cnt) {
            const int gpos = s0 + m0 + mt * 16 + r;
            const float val = fminf(fmaxf(cv[u] * (scale * x_sc[gpos]), -65504.0f), 65504.0f);
            y_rot_f16[static_cast<size_t>(gpos) * M + (row_base + col)] = ts_bit_cast<uint16_t>(ts_float_to_half(val));
          }
        }
      }
      if (has_hi) {
        const int rem_hi = rem_toks - 64;
        const int n_mtiles1 = (rem_hi >= 64) ? 4 : ((rem_hi + 15) >> 4);
#pragma nounroll
        for (int mt = 0; mt < n_mtiles1; ++mt) {
          tile::float8 cv;
          switch (mt) {
            case 0: cv = c1[0]; break;
            case 1: cv = c1[1]; break;
            case 2: cv = c1[2]; break;
            default: cv = c1[3]; break;
          }
#pragma unroll
          for (int u = 0; u < 8; ++u) {
            const int r = tile::result_row(lane, u);
            const int col = tile::result_col(lane, u);
            if (m0 + 64 + mt * 16 + r < cnt) {
              const int gpos = s0 + m0 + 64 + mt * 16 + r;
              const float val = fminf(fmaxf(cv[u] * (scale * x_sc[gpos]), -65504.0f), 65504.0f);
              y_rot_f16[static_cast<size_t>(gpos) * M + (row_base + col)] = ts_bit_cast<uint16_t>(ts_float_to_half(val));
            }
          }
        }
      }
    }
  }
#else
  (void)w_bits; (void)metas; (void)lut4096_fp8; (void)expert_offsets; (void)tile_pack; (void)num_tiles_ptr;
  (void)x_fp8; (void)x_sc; (void)y_rot_f16; (void)M; (void)K; (void)tile_toks;
#endif
}

// Grouped WHT_out + BF16 scatter back to original `slot` order using precomputed 1-bit sign masks (ZERO SplitMix64!).
// Templated on kInF16 so gfx12 FP8 WMMA path reads FP16 y_rot (2x less HBM!).
template <bool kInF16>
__global__ void octane_moe_wht_out_scatter_bf16_kernel(
    const void* __restrict__ y_rot_grouped_v,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_tks,
    const OctaneExpertMeta* __restrict__ metas,
    const uint32_t* __restrict__ neg_out,
    uint16_t* __restrict__ y_out_bf16_slots,
    int total_slots, int M) {
  const int gpos = static_cast<int>(blockIdx.y);
  if (gpos >= total_slots) return;
  const int slot = expert_tks[gpos];
  const int e = topk_ids[slot];
  const uint64_t seed = metas[e].seed_out;
  const int n_blk = static_cast<int>(pow2_div(static_cast<uint32_t>(M)));
  const int base = static_cast<int>(blockIdx.x) * n_blk;
  if (base >= M) return;

  extern __shared__ float s_buf[];
  const int tid = static_cast<int>(threadIdx.x);
  const int bdim = static_cast<int>(blockDim.x);
  uint16_t* out_row = y_out_bf16_slots + static_cast<size_t>(slot) * M + base;

  if (seed == 0ULL || n_blk < 16) {
    if constexpr (kInF16) {
      const uint16_t* in_row = static_cast<const uint16_t*>(y_rot_grouped_v) + static_cast<size_t>(gpos) * M + base;
      for (int i = tid; i < n_blk; i += bdim) out_row[i] = static_cast<uint16_t>(dev::to_bf16(f16_bits_to_f32(in_row[i])));
    } else {
      const float* in_row = static_cast<const float*>(y_rot_grouped_v) + static_cast<size_t>(gpos) * M + base;
      for (int i = tid; i < n_blk; i += bdim) out_row[i] = static_cast<uint16_t>(dev::to_bf16(in_row[i]));
    }
    return;
  }

  const float inv_sqrt = rsqrtf(static_cast<float>(n_blk));
  const uint32_t* nm = neg_out + static_cast<size_t>(e) * (M >> 5);
#if TS_WARP_SIZE == 32
  if (bdim == 256 && n_blk == 2048) {
    // Fuse coalesced global load + WHT-2048 Pass 1 + Pass 2 + BF16 scatter (1 SINGLE __syncthreads() total!).
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float v[8];
    if constexpr (kInF16) {
      const uint16_t* in_row = static_cast<const uint16_t*>(y_rot_grouped_v) + static_cast<size_t>(gpos) * M + base;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        float x = f16_bits_to_f32(in_row[(k << 8) + tid]);
#pragma unroll
        for (int h = 1; h < 32; h <<= 1) {
          const float p = ts_shfl_xor(x, h);
          x = (lane & h) ? (p - x) : (x + p);
        }
        v[k] = x;
      }
    } else {
      const float* in_row = static_cast<const float*>(y_rot_grouped_v) + static_cast<size_t>(gpos) * M + base;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        float x = in_row[(k << 8) + tid];
#pragma unroll
        for (int h = 1; h < 32; h <<= 1) {
          const float p = ts_shfl_xor(x, h);
          x = (lane & h) ? (p - x) : (x + p);
        }
        v[k] = x;
      }
    }
    wht_radix8_inplace(v);
#pragma unroll
    for (int k = 0; k < 8; ++k) s_buf[(k << 8) + tid] = v[k];
    __syncthreads();
    const int wbase = (warp << 8) + lane;
#pragma unroll
    for (int w = 0; w < 8; ++w) v[w] = s_buf[wbase + (w << 5)];
    wht_radix8_inplace(v);
    const int nm_base = (base >> 5) + (warp << 3);
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      out_row[wbase + (w << 5)] =
          static_cast<uint16_t>(dev::to_bf16(apply_neg_bit(v[w] * inv_sqrt, nm[nm_base + w], lane)));
    }
    return;
  }
#endif

  if constexpr (kInF16) {
    const uint16_t* in_row = static_cast<const uint16_t*>(y_rot_grouped_v) + static_cast<size_t>(gpos) * M + base;
    if ((n_blk & 7) == 0 && (reinterpret_cast<uintptr_t>(in_row) & 15u) == 0u) {
      const uint4* iv4 = reinterpret_cast<const uint4*>(in_row);
      const int n8 = n_blk >> 3;
      for (int i = tid; i < n8; i += bdim) {
        const uint4 v = iv4[i];
        const int k = i << 3;
        s_buf[k + 0] = f16_bits_to_f32(static_cast<uint16_t>(v.x & 0xFFFFu));
        s_buf[k + 1] = f16_bits_to_f32(static_cast<uint16_t>(v.x >> 16));
        s_buf[k + 2] = f16_bits_to_f32(static_cast<uint16_t>(v.y & 0xFFFFu));
        s_buf[k + 3] = f16_bits_to_f32(static_cast<uint16_t>(v.y >> 16));
        s_buf[k + 4] = f16_bits_to_f32(static_cast<uint16_t>(v.z & 0xFFFFu));
        s_buf[k + 5] = f16_bits_to_f32(static_cast<uint16_t>(v.z >> 16));
        s_buf[k + 6] = f16_bits_to_f32(static_cast<uint16_t>(v.w & 0xFFFFu));
        s_buf[k + 7] = f16_bits_to_f32(static_cast<uint16_t>(v.w >> 16));
      }
    } else {
      for (int i = tid; i < n_blk; i += bdim) s_buf[i] = f16_bits_to_f32(in_row[i]);
    }
  } else {
    const float* in_row = static_cast<const float*>(y_rot_grouped_v) + static_cast<size_t>(gpos) * M + base;
    if ((n_blk & 3) == 0 && (reinterpret_cast<uintptr_t>(in_row) & 15u) == 0u) {
      const float4* iv4 = reinterpret_cast<const float4*>(in_row);
      float4* sv4 = reinterpret_cast<float4*>(s_buf);
      const int n4 = n_blk >> 2;
      for (int i = tid; i < n4; i += bdim) sv4[i] = iv4[i];
    } else {
      for (int i = tid; i < n_blk; i += bdim) s_buf[i] = in_row[i];
    }
  }
  __syncthreads();
  wht_shared_inplace(s_buf, n_blk, tid, bdim);
  if ((n_blk & 7) == 0 && (reinterpret_cast<uintptr_t>(out_row) & 15u) == 0u) {
    uint4* ov4 = reinterpret_cast<uint4*>(out_row);
    const int n8 = n_blk >> 3;
    for (int i = tid; i < n8; i += bdim) {
      const int k = i << 3;
      const uint32_t m = nm[(base + k) >> 5];
      const int bo = (base + k) & 31;
      auto pk = [&](int o) -> uint32_t {
        const uint16_t a = static_cast<uint16_t>(dev::to_bf16(apply_neg_bit(s_buf[k + o] * inv_sqrt, m, bo + o)));
        const uint16_t b = static_cast<uint16_t>(dev::to_bf16(apply_neg_bit(s_buf[k + o + 1] * inv_sqrt, m, bo + o + 1)));
        return static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 16);
      };
      ov4[i] = make_uint4(pk(0), pk(2), pk(4), pk(6));
    }
  } else {
    for (int i = tid; i < n_blk; i += bdim) {
      const int idx = base + i;
      out_row[i] = static_cast<uint16_t>(dev::to_bf16(apply_neg_bit(s_buf[i] * inv_sqrt, nm[idx >> 5], idx & 31)));
    }
  }
}

#if TS_WARP_SIZE == 32
// Fused WHT_out (M=2048) + sign_out + weighted top_k combine + shared_out + BF16 store.
// Eliminates intermediate y_out_bf16[slots, 2048] HBM write+read (134 MB/layer at B=2048)
// and 40 combine launches/chunk with ZERO atomics (1 block per token, 256 threads = 8 cols/thread).
// Double-buffered 16 KB LDS requires only 1 barrier per slot and overlaps next-slot HBM loads.
template <bool kInF16>
__global__ void TS_LAUNCH_BOUNDS(256) octane_moe_wht_out_combine_kernel(
    const void* __restrict__ y_rot_grouped_v,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ orig_to_grp,
    const OctaneExpertMeta* __restrict__ metas,
    const uint32_t* __restrict__ neg_out,
    const uint16_t* __restrict__ shared_out, int ld_shared,
    const uint16_t* __restrict__ shared_gate_logit, int ld_sgate,
    uint16_t* __restrict__ out, int ld_out,
    int tokens, int top_k) {
  const int tok = static_cast<int>(blockIdx.x);
  if (tok >= tokens) return;

  __shared__ float s_buf[2][2048];
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wbase = (warp << 8) + lane;
  const int nm_base = warp << 3;
  constexpr float inv_sqrt = 0.02209708691207961f;  // 1.0f / sqrtf(2048.0f)

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  int buf_idx = 0;

  for (int s = 0; s < top_k; ++s) {
    const int slot = tok * top_k + s;
    const int gpos = orig_to_grp ? orig_to_grp[slot] : slot;
    if (gpos < 0) continue;
    const int e = topk_ids[slot];
    const float wt = topk_weights[slot];
    const uint64_t seed = metas[e].seed_out;

    if (seed == 0ULL) {
      if constexpr (kInF16) {
        const uint16_t* in_row = static_cast<const uint16_t*>(y_rot_grouped_v) + static_cast<size_t>(gpos) * 2048;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
          acc[w] = fmaf(wt, f16_bits_to_f32(in_row[wbase + (w << 5)]), acc[w]);
        }
      } else {
        const float* in_row = static_cast<const float*>(y_rot_grouped_v) + static_cast<size_t>(gpos) * 2048;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
          acc[w] = fmaf(wt, in_row[wbase + (w << 5)], acc[w]);
        }
      }
      continue;
    }

    float v[8];
    if constexpr (kInF16) {
      const uint16_t* in_row = static_cast<const uint16_t*>(y_rot_grouped_v) + static_cast<size_t>(gpos) * 2048;
#pragma unroll
      for (int k = 0; k < 8; ++k) v[k] = f16_bits_to_f32(in_row[(k << 8) + tid]);
    } else {
      const float* in_row = static_cast<const float*>(y_rot_grouped_v) + static_cast<size_t>(gpos) * 2048;
#pragma unroll
      for (int k = 0; k < 8; ++k) v[k] = in_row[(k << 8) + tid];
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float x = v[k];
#pragma unroll
      for (int h = 1; h < 32; h <<= 1) {
        const float p = ts_shfl_xor(x, h);
        x = (lane & h) ? (p - x) : (x + p);
      }
      v[k] = x;
    }
    wht_radix8_inplace(v);
    float* sb = s_buf[buf_idx];
#pragma unroll
    for (int k = 0; k < 8; ++k) sb[(k << 8) + tid] = v[k];
    __syncthreads();

#pragma unroll
    for (int w = 0; w < 8; ++w) v[w] = sb[wbase + (w << 5)];
    wht_radix8_inplace(v);
    const uint32_t* nm = neg_out + static_cast<size_t>(e) * (2048 >> 5);
    const float wt_scale = wt * inv_sqrt;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      acc[w] = fmaf(wt_scale, apply_neg_bit(v[w], nm[nm_base + w], lane), acc[w]);
    }
    buf_idx ^= 1;
  }

  if (shared_out) {
    float sg = 1.0f;
    if (shared_gate_logit) {
      const float logit = dev::from_bf16(shared_gate_logit[static_cast<size_t>(tok) * ld_sgate]);
      sg = 1.0f / (1.0f + __expf(-logit));
    }
    const uint16_t* sh_row = shared_out + static_cast<size_t>(tok) * ld_shared;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      acc[w] = fmaf(sg, dev::from_bf16(sh_row[wbase + (w << 5)]), acc[w]);
    }
  }

  uint16_t* out_row = out + static_cast<size_t>(tok) * ld_out;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    out_row[wbase + (w << 5)] = static_cast<uint16_t>(dev::to_bf16(acc[w]));
  }
}
#endif

// Vectorized 8-BF16/thread combine for down_proj prefill (8x fewer global memory transactions!).
__global__ void TS_LAUNCH_BOUNDS(256) octane_moe_combine_bf16_vec8_kernel(
    const uint16_t* __restrict__ dn_slots_bf16,
    const float* __restrict__ topk_weights,
    const uint16_t* __restrict__ shared_out, int ld_shared,
    const uint16_t* __restrict__ shared_gate_logit, int ld_sgate,
    uint16_t* __restrict__ out, int ld_out,
    int tokens, int top_k, int D) {
  const int d8 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int tok = static_cast<int>(blockIdx.y);
  const int D8 = D >> 3;
  if (d8 >= D8 || tok >= tokens) return;

  float sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int s = 0; s < top_k; ++s) {
    const int slot = tok * top_k + s;
    const float w = topk_weights[slot];
    const uint4 v = reinterpret_cast<const uint4*>(dn_slots_bf16 + static_cast<size_t>(slot) * D)[d8];
    sum[0] = fmaf(w, __uint_as_float(v.x << 16), sum[0]);
    sum[1] = fmaf(w, __uint_as_float(v.x & 0xffff0000u), sum[1]);
    sum[2] = fmaf(w, __uint_as_float(v.y << 16), sum[2]);
    sum[3] = fmaf(w, __uint_as_float(v.y & 0xffff0000u), sum[3]);
    sum[4] = fmaf(w, __uint_as_float(v.z << 16), sum[4]);
    sum[5] = fmaf(w, __uint_as_float(v.z & 0xffff0000u), sum[5]);
    sum[6] = fmaf(w, __uint_as_float(v.w << 16), sum[6]);
    sum[7] = fmaf(w, __uint_as_float(v.w & 0xffff0000u), sum[7]);
  }
  if (shared_out) {
    float sg = 1.0f;
    if (shared_gate_logit) {
      const float logit = dev::from_bf16(shared_gate_logit[static_cast<size_t>(tok) * ld_sgate]);
      sg = 1.0f / (1.0f + __expf(-logit));
    }
    const uint4 sv = reinterpret_cast<const uint4*>(shared_out + static_cast<size_t>(tok) * ld_shared)[d8];
    sum[0] = fmaf(sg, __uint_as_float(sv.x << 16), sum[0]);
    sum[1] = fmaf(sg, __uint_as_float(sv.x & 0xffff0000u), sum[1]);
    sum[2] = fmaf(sg, __uint_as_float(sv.y << 16), sum[2]);
    sum[3] = fmaf(sg, __uint_as_float(sv.y & 0xffff0000u), sum[3]);
    sum[4] = fmaf(sg, __uint_as_float(sv.z << 16), sum[4]);
    sum[5] = fmaf(sg, __uint_as_float(sv.z & 0xffff0000u), sum[5]);
    sum[6] = fmaf(sg, __uint_as_float(sv.w << 16), sum[6]);
    sum[7] = fmaf(sg, __uint_as_float(sv.w & 0xffff0000u), sum[7]);
  }
  auto pk2 = [](float a, float b) -> uint32_t {
    return static_cast<uint32_t>(static_cast<uint16_t>(dev::to_bf16(a))) |
           (static_cast<uint32_t>(static_cast<uint16_t>(dev::to_bf16(b))) << 16);
  };
  reinterpret_cast<uint4*>(out + static_cast<size_t>(tok) * ld_out)[d8] =
      make_uint4(pk2(sum[0], sum[1]), pk2(sum[2], sum[3]), pk2(sum[4], sum[5]), pk2(sum[6], sum[7]));
}

__global__ void octane_moe_combine_bf16_kernel(
    const uint16_t* __restrict__ dn_slots_bf16,
    const float* __restrict__ topk_weights,
    const uint16_t* __restrict__ shared_out, int ld_shared,
    const uint16_t* __restrict__ shared_gate_logit, int ld_sgate,
    uint16_t* __restrict__ out, int ld_out,
    int tokens, int top_k, int D) {
  const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  const int total = tokens * D;
  if (idx >= total) return;
  const int tok = idx / D;
  const int d = idx % D;
  float sum = 0.0f;
  for (int s = 0; s < top_k; ++s) {
    const int slot = tok * top_k + s;
    sum = fmaf(topk_weights[slot], dev::from_bf16(dn_slots_bf16[static_cast<size_t>(slot) * D + d]), sum);
  }
  if (shared_out) {
    float sg = 1.0f;
    if (shared_gate_logit) {
      const float logit = dev::from_bf16(shared_gate_logit[static_cast<size_t>(tok) * ld_sgate]);
      sg = 1.0f / (1.0f + expf(-logit));
    }
    sum = fmaf(sg, dev::from_bf16(shared_out[static_cast<size_t>(tok) * ld_shared + d]), sum);
  }
  out[static_cast<size_t>(tok) * ld_out + d] = static_cast<uint16_t>(dev::to_bf16(sum));
}

// Grouped WHT_out + scatter back to original `slot` order for down_proj!
__global__ void octane_moe_wht_out_scatter_kernel(
    const float* __restrict__ y_rot_grouped,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_tks,
    const OctaneExpertMeta* __restrict__ metas,
    float* __restrict__ y_out_slots,
    int total_slots, int M) {
  const int gpos = static_cast<int>(blockIdx.y);
  if (gpos >= total_slots) return;
  const int slot = expert_tks[gpos];
  const int e = topk_ids[slot];
  const uint64_t seed = metas[e].seed_out;
  const int n_blk = static_cast<int>(pow2_div(static_cast<uint32_t>(M)));
  const int base = static_cast<int>(blockIdx.x) * n_blk;
  if (base >= M) return;

  extern __shared__ float s_buf[];
  const int tid = static_cast<int>(threadIdx.x);
  const int bdim = static_cast<int>(blockDim.x);
  const float* in_row = y_rot_grouped + static_cast<size_t>(gpos) * M + base;
  float* out_row = y_out_slots + static_cast<size_t>(slot) * M + base;

  if (seed == 0ULL || n_blk < 16) {
    for (int i = tid; i < n_blk; i += bdim) out_row[i] = in_row[i];
    return;
  }
  for (int i = tid; i < n_blk; i += bdim) s_buf[i] = in_row[i];
  __syncthreads();
  wht_shared_inplace(s_buf, n_blk, tid, bdim);
  const float inv_sqrt = rsqrtf(static_cast<float>(n_blk));
  for (int i = tid; i < n_blk; i += bdim) {
    out_row[i] = s_buf[i] * inv_sqrt * rademacher_sign(seed, static_cast<uint32_t>(base + i));
  }
}

int host_pow2_div(int n) { return (n <= 0) ? 1 : (n & -n); }

Status run_octane_linear_f32_or_out(
    backend::Stream& s, const MatrixDesc& w,
    const uint16_t* x, int ldx, int tokens,
    void* y, DType y_type, int ldy,
    const void* residual, int ld_residual) {
  const float* d_lut = nullptr;
  TS_RETURN_IF_ERROR(ensure_lut(&d_lut));

  const int M = w.n;
  const int K = w.k;
  const auto* meta = static_cast<const OctaneExpertMeta*>(w.scales);
  const auto* w_bits = static_cast<const uint8_t*>(w.data);

  const int n_blk_k = host_pow2_div(K);
  const int n_blk_m = host_pow2_div(M);
  const int g_k = K / n_blk_k;
  const int g_m = M / n_blk_m;
  const int th_k = std::min(256, std::max(32, n_blk_k / 2));
  const int th_m = std::min(256, std::max(32, n_blk_m / 2));

  constexpr int kGemvMax = 8;
  if (tokens <= kGemvMax) {
    const size_t x_bytes = static_cast<size_t>(tokens) * K * sizeof(float);
    const size_t y_bytes = static_cast<size_t>(tokens) * M * sizeof(float);
    const size_t x_off = 0;
    const size_t y_off = (x_bytes + 255u) & ~size_t(255u);
    void* scratch = nullptr;
    TS_RETURN_IF_ERROR(ensure_decode_scratch(y_off + y_bytes, &scratch));
    float* x_rot = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + x_off);
    float* y_rot = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + y_off);

    TS_RETURN_IF_ERROR(TS_LAUNCH(octane_wht_in_bf16_to_f32_kernel, dim3(g_k, tokens), dim3(th_k),
                                 static_cast<size_t>(n_blk_k) * sizeof(float), s,
                                 x, ldx, x_rot, K, tokens, K, meta));
    TS_RETURN_IF_ERROR(TS_LAUNCH((octane_gemv_rot_kernel<kGemvMax>), dim3(M / 16, 1), dim3(256), 0, s,
                                 w_bits, meta, d_lut, x_rot, K, y_rot, M, M, K, tokens));
    TS_RETURN_IF_ERROR(TS_LAUNCH(octane_wht_out_f32_kernel, dim3(g_m, tokens), dim3(th_m),
                                 static_cast<size_t>(n_blk_m) * sizeof(float), s,
                                 y_rot, M, y, y_type, ldy, residual, ld_residual, tokens, M, meta));
    return Status::ok();
  }

  constexpr int kPrefillChunk = 512;
  const int chunk_max = std::min(tokens, kPrefillChunk);
  const size_t w_bytes = static_cast<size_t>(M) * K * sizeof(uint16_t);
  const size_t x_bytes = static_cast<size_t>(chunk_max) * K * sizeof(uint16_t);
  const size_t y_bytes = static_cast<size_t>(chunk_max) * M * sizeof(float);
  const size_t off_w = 0;
  const size_t off_x = (w_bytes + 255u) & ~size_t(255u);
  const size_t off_y = (off_x + x_bytes + 255u) & ~size_t(255u);
  void* scratch = nullptr;
  TS_RETURN_IF_ERROR(ensure_prefill_scratch(off_y + y_bytes, &scratch));
  auto* w_bf16 = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(scratch) + off_w);
  auto* x_bf16 = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(scratch) + off_x);
  auto* y_rot = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + off_y);

  TS_RETURN_IF_ERROR(TS_LAUNCH(octane_dequant_rot_bf16_kernel, dim3(M / 16, K / 16), dim3(256), 0, s,
                               w_bits, meta, d_lut, w_bf16, M, K));

  const size_t y_elem = (y_type == DType::kF32) ? 4u : 2u;
  for (int t0 = 0; t0 < tokens; t0 += kPrefillChunk) {
    const int cur = std::min(kPrefillChunk, tokens - t0);
    const uint16_t* x_cur = x + static_cast<size_t>(t0) * ldx;
    void* y_cur = static_cast<uint8_t*>(y) + static_cast<size_t>(t0) * ldy * y_elem;
    const void* res_cur = residual ? (static_cast<const uint8_t*>(residual) + static_cast<size_t>(t0) * ld_residual * y_elem)
                                   : nullptr;

    TS_RETURN_IF_ERROR(TS_LAUNCH(octane_wht_in_bf16_to_bf16_kernel, dim3(g_k, cur), dim3(th_k),
                                 static_cast<size_t>(n_blk_k) * sizeof(float), s,
                                 x_cur, ldx, x_bf16, K, cur, K, meta));
    GemmBf16Args g;
    g.w = w_bf16;
    g.n = M;
    g.k = K;
    g.x = x_bf16;
    g.ldx = K;
    g.m = cur;
    g.y = y_rot;
    g.y_type = DType::kF32;
    g.ldy = M;
    TS_RETURN_IF_ERROR(gemm_bf16(s, g));
    TS_RETURN_IF_ERROR(TS_LAUNCH(octane_wht_out_f32_kernel, dim3(g_m, cur), dim3(th_m),
                                 static_cast<size_t>(n_blk_m) * sizeof(float), s,
                                 y_rot, M, y_cur, y_type, ldy, res_cur, ld_residual, cur, M, meta));
  }
  return Status::ok();
}

}  // namespace octane_detail

Status octane_linear(backend::Stream& stream, const LinearArgs& a) {
  return octane_detail::run_octane_linear_f32_or_out(
      stream, a.w, a.x, a.ldx, a.tokens, a.y, a.y_type, a.ldy, a.residual, a.ld_residual);
}

Status octane_swiglu(backend::Stream& stream, const SwigluArgs& a) {
  const int N = a.gate.n;
  const int tokens = a.tokens;
  constexpr int kSwigluChunk = 512;
  const int chunk_max = (tokens <= 8) ? tokens : std::min(tokens, kSwigluChunk);
  const size_t gate_bytes = (static_cast<size_t>(chunk_max) * N * sizeof(float) + 255u) & ~size_t(255u);
  void* sw_buf = nullptr;
  if (tokens <= 8) {
    TS_RETURN_IF_ERROR(octane_detail::ensure_decode_swiglu(gate_bytes * 2u, &sw_buf));
  } else {
    TS_RETURN_IF_ERROR(octane_detail::ensure_prefill_swiglu(gate_bytes * 2u, &sw_buf));
  }
  float* g_f32 = static_cast<float*>(sw_buf);
  float* u_f32 = reinterpret_cast<float*>(static_cast<uint8_t*>(sw_buf) + gate_bytes);

  for (int t0 = 0; t0 < tokens; t0 += chunk_max) {
    const int cur = std::min(chunk_max, tokens - t0);
    const uint16_t* h_cur = a.h + static_cast<size_t>(t0) * a.ldh;
    uint16_t* y_cur = a.y + static_cast<size_t>(t0) * a.ldy;
    TS_RETURN_IF_ERROR(octane_detail::run_octane_linear_f32_or_out(
        stream, a.gate, h_cur, a.ldh, cur, g_f32, kernels::dense::DType::kF32, N, nullptr, 0));
    TS_RETURN_IF_ERROR(octane_detail::run_octane_linear_f32_or_out(
        stream, a.up, h_cur, a.ldh, cur, u_f32, kernels::dense::DType::kF32, N, nullptr, 0));
    const int total = cur * N;
    TS_RETURN_IF_ERROR(TS_LAUNCH(octane_detail::octane_swiglu_fuse_kernel, dim3((total + 255) / 256), dim3(256), 0, stream,
                                 g_f32, u_f32, y_cur, a.ldy, cur, N));
  }
  return Status::ok();
}

Status octane_moe_gate_up_silu(backend::Stream& stream, const uint16_t* x, int ldx,
                               const MoeExpertsDesc& w_gate_up, const int32_t* topk_ids,
                               uint16_t* act, int tokens, int top_k) {
  const uint16_t* d_lut_bf16 = nullptr;
  const uint16_t* d_lut_f16 = nullptr;
  const uint8_t* d_lut_fp8 = nullptr;
  TS_RETURN_IF_ERROR(octane_detail::ensure_luts(nullptr, &d_lut_bf16, &d_lut_f16, &d_lut_fp8));

  const int M = w_gate_up.n;      // 2 * moe_ffn (e.g. 1024)
  const int K = w_gate_up.k;      // hidden (e.g. 2048)
  const int E = w_gate_up.num_experts;
  const int half_m = M / 2;
  const auto* w_bits = static_cast<const uint8_t*>(w_gate_up.data);
  const auto* metas = static_cast<const OctaneExpertMeta*>(w_gate_up.scales);

  const int n_blk_k = octane_detail::host_pow2_div(K);
  const int th_k = std::min(256, std::max(32, n_blk_k / 2));

// Decode path (tokens <= 8): graph-capturable, zero host sync!
  // B=1: WHT_in (8 blocks) + LDS 4x2 GEMV + WHT_out_silu.
  // B=2..8 (spec verify): WHT_in + unique-expert dedup + grouped LDS GEMV (decodes each expert ONCE!) + WHT_out_silu.
  if (tokens <= 8 || E > 512) {
    const int cur_slots = tokens * top_k;
    const size_t x_bytes = static_cast<size_t>(cur_slots) * K * sizeof(uint16_t);
    const size_t y_bytes = static_cast<size_t>(cur_slots) * M * sizeof(float);
    const size_t off_yrot = (x_bytes + 255u) & ~size_t(255u);
    const size_t off_meta = (off_yrot + y_bytes + 255u) & ~size_t(255u);
    const size_t dedup_bytes = (cur_slots * 10 + 16) * sizeof(int32_t);
    void* scratch = nullptr;
    TS_RETURN_IF_ERROR(octane_detail::ensure_decode_scratch(off_meta + dedup_bytes, &scratch));
    auto* x_rot_f16 = static_cast<uint16_t*>(scratch);
    auto* y_rot = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + off_yrot);

    TS_RETURN_IF_ERROR(TS_LAUNCH(octane_detail::octane_moe_wht_in_slot_f16_kernel,
                                 dim3(K / n_blk_k, cur_slots), dim3(th_k),
                                 static_cast<size_t>(n_blk_k) * sizeof(float), stream,
                                 x, ldx, topk_ids, metas, x_rot_f16, tokens, top_k, K, 0));
    if (tokens == 1 && K >= 1024) {
      TS_RETURN_IF_ERROR(TS_LAUNCH((octane_detail::octane_moe_gemv_lds_kernel<2, 4>),
                                   dim3((M + 31) / 32, cur_slots), dim3(256), 0, stream,
                                   w_bits, metas, d_lut_f16, topk_ids, x_rot_f16, y_rot, cur_slots, M, K));
    } else {
      TS_RETURN_IF_ERROR(TS_LAUNCH((octane_detail::octane_moe_gemv_lds_kernel<4, 2>),
                                   dim3((M + 63) / 64, cur_slots), dim3(256), 0, stream,
                                   w_bits, metas, d_lut_f16, topk_ids, x_rot_f16, y_rot, cur_slots, M, K));
    }
    const int th_m = std::min(256, std::max(32, M / 2));
    return TS_LAUNCH(octane_detail::octane_moe_wht_out_silu_kernel,
                     dim3(cur_slots), dim3(th_m), static_cast<size_t>(M) * sizeof(float), stream,
                     y_rot, topk_ids, metas, act, cur_slots, M);
  }

  // Single-launch Fused Grouped WMMA Prefill path (tokens > 8): ZERO w_bf16 HBM traffic, ZERO D2H host sync!
  const int kPrefillTokChunk = octane_detail::octane_is_gfx1151() ? 4608 : 2048;
  const int chunk_max = std::min(tokens, kPrefillTokChunk);
  const int max_slots = chunk_max * top_k;
  const size_t x_bytes = static_cast<size_t>(max_slots) * K * sizeof(uint16_t);
  const size_t y_bytes = static_cast<size_t>(max_slots) * M * sizeof(float);
  const size_t off_bytes = static_cast<size_t>(E + 1) * sizeof(int32_t);
  const size_t tks_bytes = static_cast<size_t>(max_slots) * sizeof(int32_t);
  const size_t o_x = 0;
  const size_t o_y = (x_bytes + 255u) & ~size_t(255u);
  const size_t o_off = (o_y + y_bytes + 255u) & ~size_t(255u);
  const size_t o_tks = (o_off + off_bytes + 255u) & ~size_t(255u);
  void* scratch = nullptr;
  TS_RETURN_IF_ERROR(octane_detail::ensure_prefill_scratch(o_tks + tks_bytes, &scratch));
  auto* x_bf16 = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(scratch) + o_x);
  auto* y_rot = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + o_y);
  auto* d_offs = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(scratch) + o_off);
  auto* d_tks = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(scratch) + o_tks);

  for (int t0 = 0; t0 < tokens; t0 += kPrefillTokChunk) {
    const int cur = std::min(kPrefillTokChunk, tokens - t0);
    const int cur_slots = cur * top_k;
    const uint16_t* x_cur = x + static_cast<size_t>(t0) * ldx;
    const int32_t* ids_cur = topk_ids + static_cast<size_t>(t0) * top_k;
    uint16_t* act_cur = act + static_cast<size_t>(t0) * top_k * half_m;

    TS_RETURN_IF_ERROR(TS_LAUNCH(octane_detail::octane_moe_group_tokens_kernel, dim3(1), dim3(256), 0, stream,
                                 ids_cur, cur_slots, E, d_offs, d_tks));
    TS_RETURN_IF_ERROR(TS_LAUNCH(octane_detail::octane_moe_wht_in_grouped_bf16_kernel,
                                 dim3(K / n_blk_k, cur_slots), dim3(th_k),
                                 static_cast<size_t>(n_blk_k) * sizeof(float), stream,
                                 x_cur, ldx, ids_cur, d_tks, metas, x_bf16, cur_slots, top_k, K, 0));
    if (octane_detail::octane_is_gfx1151() && !octane_detail::octane_gfx11_use_bm64(cur)) {
      TS_RETURN_IF_ERROR(TS_LAUNCH((octane_detail::octane_moe_grouped_wmma_kernel<8>),
                                   dim3((M + 63) / 64, E), dim3(128), 0, stream,
                                   w_bits, metas, d_lut_bf16, d_offs, x_bf16, y_rot, M, K));
    } else {
      TS_RETURN_IF_ERROR(TS_LAUNCH((octane_detail::octane_moe_grouped_wmma_kernel<4>),
                                   dim3((M + 63) / 64, E), dim3(128), 0, stream,
                                   w_bits, metas, d_lut_bf16, d_offs, x_bf16, y_rot, M, K));
    }
    const int th_m = std::min(256, std::max(32, M / 2));
    TS_RETURN_IF_ERROR(TS_LAUNCH(octane_detail::octane_moe_wht_out_silu_scatter_kernel,
                                 dim3(cur_slots), dim3(th_m), static_cast<size_t>(M) * sizeof(float), stream,
                                 y_rot, ids_cur, d_tks, metas, act_cur, cur_slots, M));
  }
  return Status::ok();
}

Status octane_moe_down_combine(backend::Stream& stream, const uint16_t* act,
                               const MoeExpertsDesc& w_down, const int32_t* topk_ids,
                               const float* topk_weights, const uint16_t* shared_out, int ld_shared,
                               const uint16_t* shared_gate_logit, int ld_sgate, uint16_t* out,
                               int ld_out, int tokens, int top_k) {
  const uint16_t* d_lut_bf16 = nullptr;
  const uint16_t* d_lut_f16 = nullptr;
  const uint8_t* d_lut_fp8 = nullptr;
  TS_RETURN_IF_ERROR(octane_detail::ensure_luts(nullptr, &d_lut_bf16, &d_lut_f16, &d_lut_fp8));

  const int M = w_down.n;  // hidden D (e.g. 2048)
  const int K = w_down.k;  // moe_ffn (e.g. 512)
  const int E = w_down.num_experts;
  const auto* w_bits = static_cast<const uint8_t*>(w_down.data);
  const auto* metas = static_cast<const OctaneExpertMeta*>(w_down.scales);

  const int n_blk_k = octane_detail::host_pow2_div(K);
  const int n_blk_m = octane_detail::host_pow2_div(M);
  const int th_k = std::min(256, std::max(32, n_blk_k / 2));
  const int th_m = std::min(256, std::max(32, n_blk_m / 2));

  // Decode path (tokens <= 8): graph-capturable, zero host sync!
  if (tokens <= 8 || E > 512) {
    const int cur_slots = tokens * top_k;
    const size_t x_bytes = static_cast<size_t>(cur_slots) * K * sizeof(uint16_t);
    const size_t y_bytes = static_cast<size_t>(cur_slots) * M * sizeof(float);
    const size_t off_yrot = (x_bytes + 255u) & ~size_t(255u);
    const size_t off_yout = (off_yrot + y_bytes + 255u) & ~size_t(255u);
    const size_t off_meta = (off_yout + y_bytes + 255u) & ~size_t(255u);
    const size_t dedup_bytes = (cur_slots * 10 + 16) * sizeof(int32_t);
    void* scratch = nullptr;
    TS_RETURN_IF_ERROR(octane_detail::ensure_decode_scratch(off_meta + dedup_bytes, &scratch));
    auto* x_rot_f16 = static_cast<uint16_t*>(scratch);
    auto* y_rot = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + off_yrot);
    auto* y_out = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + off_yout);

    TS_RETURN_IF_ERROR(TS_LAUNCH(octane_detail::octane_moe_wht_in_slot_f16_kernel,
                                 dim3(K / n_blk_k, cur_slots), dim3(th_k),
                                 static_cast<size_t>(n_blk_k) * sizeof(float), stream,
                                 act, K, topk_ids, metas, x_rot_f16, tokens, top_k, K, 1));
    TS_RETURN_IF_ERROR(TS_LAUNCH((octane_detail::octane_moe_gemv_lds_kernel<4, 2>),
                                 dim3((M + 63) / 64, cur_slots), dim3(256), 0, stream,
                                 w_bits, metas, d_lut_f16, topk_ids, x_rot_f16, y_rot, cur_slots, M, K));
    TS_RETURN_IF_ERROR(TS_LAUNCH(octane_detail::octane_moe_wht_out_slot_kernel,
                                 dim3(M / n_blk_m, cur_slots), dim3(th_m),
                                 static_cast<size_t>(n_blk_m) * sizeof(float), stream,
                                 y_rot, topk_ids, metas, y_out, cur_slots, M));
    const int total_out = tokens * M;
    return TS_LAUNCH(octane_detail::octane_moe_combine_kernel, dim3((total_out + 255) / 256), dim3(256), 0, stream,
                     y_out, topk_weights, shared_out, ld_shared, shared_gate_logit, ld_sgate,
                     out, ld_out, tokens, top_k, M);
  }

  // Single-launch Fused Grouped WMMA Prefill path (tokens > 8): ZERO w_bf16 HBM traffic, ZERO D2H host sync!
  const int kPrefillTokChunk = octane_detail::octane_is_gfx1151() ? 4608 : 1024;
  const int chunk_max = std::min(tokens, kPrefillTokChunk);
  const int max_slots = chunk_max * top_k;
  const size_t x_bytes = static_cast<size_t>(max_slots) * K * sizeof(uint16_t);
  const size_t y_bytes = static_cast<size_t>(max_slots) * M * sizeof(float);
  const size_t off_bytes = static_cast<size_t>(E + 1) * sizeof(int32_t);
  const size_t tks_bytes = static_cast<size_t>(max_slots) * sizeof(int32_t);
  const size_t o_x = 0;
  const size_t o_yrot = (x_bytes + 255u) & ~size_t(255u);
  const size_t o_yout = (o_yrot + y_bytes + 255u) & ~size_t(255u);
  const size_t o_off = (o_yout + y_bytes + 255u) & ~size_t(255u);
  const size_t o_tks = (o_off + off_bytes + 255u) & ~size_t(255u);
  void* scratch = nullptr;
  TS_RETURN_IF_ERROR(octane_detail::ensure_prefill_scratch(o_tks + tks_bytes, &scratch));
  auto* x_bf16 = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(scratch) + o_x);
  auto* y_rot = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + o_yrot);
  auto* y_out = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + o_yout);
  auto* d_offs = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(scratch) + o_off);
  auto* d_tks = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(scratch) + o_tks);

  for (int t0 = 0; t0 < tokens; t0 += kPrefillTokChunk) {
    const int cur = std::min(kPrefillTokChunk, tokens - t0);
    const int cur_slots = cur * top_k;
    const uint16_t* act_cur = act + static_cast<size_t>(t0) * top_k * K;
    const int32_t* ids_cur = topk_ids + static_cast<size_t>(t0) * top_k;
    const float* wts_cur = topk_weights + static_cast<size_t>(t0) * top_k;
    const uint16_t* sh_cur = shared_out ? (shared_out + static_cast<size_t>(t0) * ld_shared) : nullptr;
    const uint16_t* sg_cur = shared_gate_logit ? (shared_gate_logit + static_cast<size_t>(t0) * ld_sgate) : nullptr;
    uint16_t* out_cur = out + static_cast<size_t>(t0) * ld_out;

    TS_RETURN_IF_ERROR(TS_LAUNCH(octane_detail::octane_moe_group_tokens_kernel, dim3(1), dim3(256), 0, stream,
                                 ids_cur, cur_slots, E, d_offs, d_tks));
    TS_RETURN_IF_ERROR(TS_LAUNCH(octane_detail::octane_moe_wht_in_grouped_bf16_kernel,
                                 dim3(K / n_blk_k, cur_slots), dim3(th_k),
                                 static_cast<size_t>(n_blk_k) * sizeof(float), stream,
                                 act_cur, K, ids_cur, d_tks, metas, x_bf16, cur_slots, top_k, K, 1));
    if (octane_detail::octane_is_gfx1151() && !octane_detail::octane_gfx11_use_bm64(cur)) {
      TS_RETURN_IF_ERROR(TS_LAUNCH((octane_detail::octane_moe_grouped_wmma_kernel<8>),
                                   dim3((M + 63) / 64, E), dim3(128), 0, stream,
                                   w_bits, metas, d_lut_bf16, d_offs, x_bf16, y_rot, M, K));
    } else {
      TS_RETURN_IF_ERROR(TS_LAUNCH((octane_detail::octane_moe_grouped_wmma_kernel<4>),
                                   dim3((M + 63) / 64, E), dim3(128), 0, stream,
                                   w_bits, metas, d_lut_bf16, d_offs, x_bf16, y_rot, M, K));
    }
    TS_RETURN_IF_ERROR(TS_LAUNCH(octane_detail::octane_moe_wht_out_scatter_kernel,
                                 dim3(M / n_blk_m, cur_slots), dim3(th_m),
                                 static_cast<size_t>(n_blk_m) * sizeof(float), stream,
                                 y_rot, ids_cur, d_tks, metas, y_out, cur_slots, M));
    const int total_out = cur * M;
    TS_RETURN_IF_ERROR(TS_LAUNCH(octane_detail::octane_moe_combine_kernel, dim3((total_out + 255) / 256), dim3(256), 0, stream,
                                 y_out, wts_cur, sh_cur, ld_shared, sg_cur, ld_sgate,
                                 out_cur, ld_out, cur, top_k, M));
  }
  return Status::ok();
}

Status octane_moe_ffn(backend::Stream& stream, const uint16_t* x, int ldx,
                      const MoeExpertsDesc& w_gate_up, const MoeExpertsDesc& w_down,
                      const int32_t* topk_ids, const float* topk_weights,
                      const uint16_t* shared_out, int ld_shared,
                      const uint16_t* shared_gate_logit, int ld_sgate,
                      uint16_t* out, int ld_out, int tokens, int top_k,
                      const OctaneHcInjectArgs* hc_inj) {
  const uint16_t* d_lut_bf16 = nullptr;
  const uint16_t* d_lut_f16 = nullptr;
  const uint8_t* d_lut_fp8 = nullptr;
  TS_RETURN_IF_ERROR(octane_detail::ensure_luts(nullptr, &d_lut_bf16, &d_lut_f16, &d_lut_fp8));

  const int M_gu = w_gate_up.n;  // 2 * moe_ffn (e.g. 1024)
  const int K_gu = w_gate_up.k;  // hidden D (e.g. 2048)
  const int M_dn = w_down.n;     // hidden D (e.g. 2048)
  const int K_dn = w_down.k;     // moe_ffn (e.g. 512)
  const int E = w_gate_up.num_experts;
  const auto* w_gu_bits = static_cast<const uint8_t*>(w_gate_up.data);
  const auto* metas_gu = static_cast<const OctaneExpertMeta*>(w_gate_up.scales);
  const auto* w_dn_bits = static_cast<const uint8_t*>(w_down.data);
  const auto* metas_dn = static_cast<const OctaneExpertMeta*>(w_down.scales);

  const int n_blk_kgu = octane_detail::host_pow2_div(K_gu);
  const int n_blk_mdn = octane_detail::host_pow2_div(M_dn);
  const int th_kgu = std::min(256, std::max(32, n_blk_kgu / 2));
  const int th_mdn = std::min(256, std::max(32, n_blk_mdn / 2));

  // Decode path (tokens <= 8): 6 launches instead of 7, ZERO `act` HBM roundtrip!
  if (tokens <= 8 || E > 512 || K_dn > 2048) {
    const int cur_slots = tokens * top_k;
    const size_t xgu_bytes = static_cast<size_t>(cur_slots) * K_gu * sizeof(uint16_t);
    const size_t ygu_bytes = static_cast<size_t>(cur_slots) * M_gu * sizeof(float);
    const size_t xdn_bytes = static_cast<size_t>(cur_slots) * K_dn * sizeof(uint16_t);
    const size_t ydn_bytes = static_cast<size_t>(cur_slots) * M_dn * sizeof(float);
    const size_t o_xgu = 0;
    const size_t o_ygu = (o_xgu + xgu_bytes + 255u) & ~size_t(255u);
    const size_t o_xdn = (o_ygu + ygu_bytes + 255u) & ~size_t(255u);
    const size_t o_ydn_rot = (o_xdn + xdn_bytes + 255u) & ~size_t(255u);
    const size_t o_ydn_out = (o_ydn_rot + ydn_bytes + 255u) & ~size_t(255u);
    const size_t o_dedup = (o_ydn_out + ydn_bytes + 255u) & ~size_t(255u);
    const size_t dedup_bytes = 256u * sizeof(int32_t);
    void* scratch = nullptr;
    TS_RETURN_IF_ERROR(octane_detail::ensure_decode_scratch(o_dedup + dedup_bytes, &scratch));
    auto* x_rot_gu = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(scratch) + o_xgu);
    auto* y_rot_gu = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + o_ygu);
    auto* x_rot_dn = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(scratch) + o_xdn);
    auto* y_rot_dn = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + o_ydn_rot);
    auto* y_out_dn = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + o_ydn_out);
    auto* d_uexp = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(scratch) + o_dedup);
    auto* d_umask = reinterpret_cast<uint64_t*>(d_uexp + 64);
    auto* d_unum = reinterpret_cast<int32_t*>(d_umask + 64);

    const uint32_t* d_neg_in_gu = nullptr;
    const uint32_t* d_neg_out_gu = nullptr;
    const uint32_t* d_neg_in_dn = nullptr;
    const uint32_t* d_neg_out_dn = nullptr;
    TS_RETURN_IF_ERROR(octane_detail::ensure_sign_masks(metas_gu, E, K_gu, M_gu, &d_neg_in_gu, &d_neg_out_gu));
    TS_RETURN_IF_ERROR(octane_detail::ensure_sign_masks(metas_dn, E, K_dn, M_dn, &d_neg_in_dn, &d_neg_out_dn));

#if defined(TS_DEVICE_HIP)
    // Wave 14b/20/38/41: Single-launch up-to-192-CTA persistent kernel for T=1..4 (cur_slots <= 32) on gfx12
    // (or gfx1151 when TS_OCTANE_GFX11_GEMV_B1=2) with precomputed 1-bit sign masks and optional fused 4-stream HC inject + RMSNorm!
    const bool use_persistent_b1 =
        octane_detail::octane_is_gfx12() ||
        (octane_detail::octane_is_gfx1151() && octane_detail::octane_gfx11_gemv_b1_mode() == 2);
    if (use_persistent_b1 && tokens == 1 && cur_slots <= 32 &&
        K_gu <= 2048 && (K_gu & (K_gu - 1)) == 0 && M_gu <= 2048 && (M_gu & (M_gu - 1)) == 0 &&
        K_dn <= 2048 && (K_dn & (K_dn - 1)) == 0 && M_dn <= 2048 && (M_dn & (M_dn - 1)) == 0 &&
        octane_detail::octane_num_cus() >= 32) {
      const bool do_hc_inject =
          (hc_inj != nullptr && hc_inj->hyper != nullptr && hc_inj->inject_logits != nullptr &&
           hc_inj->next_gain != nullptr && hc_inj->hc_norm_out != nullptr && M_dn == 2048);
      octane_detail::OctaneGridSync* d_sync = nullptr;
      TS_RETURN_IF_ERROR(octane_detail::ensure_grid_sync(&d_sync));
      static int cached_nb = 0;
      if (cached_nb <= 0) {
        int max_blk = 1;
        (void)hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_blk, octane_detail::octane_moe_ffn_persistent_hip_kernel, 256, 0);
        cached_nb = std::max(32, std::min(128, max_blk * octane_detail::octane_num_cus()));
      }
      const unsigned nb = static_cast<unsigned>(cached_nb);
      return TS_LAUNCH(octane_detail::octane_moe_ffn_persistent_hip_kernel, dim3(nb), dim3(256), 0, stream,
                       x, ldx, w_gu_bits, metas_gu, w_dn_bits, metas_dn, d_lut_f16,
                       topk_ids, topk_weights, shared_out, ld_shared, shared_gate_logit, ld_sgate,
                       out, ld_out, x_rot_gu, y_rot_gu, x_rot_dn, y_rot_dn, y_out_dn,
                       d_uexp, reinterpret_cast<uint32_t*>(d_umask), d_unum, d_sync,
                       d_neg_in_gu, d_neg_out_gu, d_neg_in_dn, d_neg_out_dn,
                       do_hc_inject ? hc_inj->hyper : nullptr,
                       do_hc_inject ? hc_inj->inject_logits : nullptr,
                       do_hc_inject ? hc_inj->ld_inj : 4,
                       do_hc_inject ? hc_inj->next_gain : nullptr,
                       do_hc_inject ? hc_inj->hc_norm_out : nullptr,
                       do_hc_inject ? hc_inj->eps : 1e-6f,
                       do_hc_inject ? hc_inj->gain_bias : 1.0f,
                       tokens, top_k, M_gu, K_gu, M_dn, K_dn);
    }
#endif

    const bool use_grouped_spec = (tokens >= 2 && tokens <= 8 && cur_slots <= 64);
    const bool is_gfx12 = octane_detail::octane_is_gfx12();

    auto avoid_gfx12_cliff = [is_gfx12](int gx, int gy) -> unsigned {
#if defined(TS_DEVICE_HIP)
      if (is_gfx12) {
        const int tot = gx * gy;
        if ((tot >= 250 && tot <= 256) || (tot >= 508 && tot <= 512)) return static_cast<unsigned>(gx + 1);
      }
#else
      (void)is_gfx12;
      (void)gy;
#endif
      return static_cast<unsigned>(gx);
    };

    TS_RETURN_IF_ERROR(TS_LAUNCH(octane_detail::octane_moe_wht_in_slot_f16_kernel,
                                 dim3(K_gu / n_blk_kgu, cur_slots), dim3(th_kgu),
                                 static_cast<size_t>(n_blk_kgu) * sizeof(float), stream,
                                 x, ldx, topk_ids, metas_gu, x_rot_gu, tokens, top_k, K_gu, 0,
                                 d_neg_in_gu,
                                 use_grouped_spec ? d_uexp : nullptr,
                                 use_grouped_spec ? d_umask : nullptr,
                                 use_grouped_spec ? d_unum : nullptr));
    auto launch_grouped_gemv = [&](auto max_slots_tag, const uint8_t* w_bits, const OctaneExpertMeta* metas,
                                   const uint16_t* x_rot, float* y_rot, int M, int K) -> Status {
      constexpr int kMaxS = decltype(max_slots_tag)::value;
      const bool gfx11_spec_8x1 =
          octane_detail::octane_is_gfx1151() && octane_detail::octane_gfx11_gemv_spec_mode() == 1;
      if ((K <= 512 && M >= 1024) || (gfx11_spec_8x1 && M >= 1024)) {
        const int gx = (M + 127) / 128;
        return TS_LAUNCH((octane_detail::octane_moe_gemv_lds_grouped_v2_kernel<kMaxS, 8, 1>),
                         dim3(avoid_gfx12_cliff(gx, cur_slots), cur_slots), dim3(256), 0, stream,
                         w_bits, metas, d_lut_f16, d_uexp, d_umask, d_unum, x_rot, y_rot, M, K);
      }
      if (M >= 512) {
        const int gx = (M + 63) / 64;
        return TS_LAUNCH((octane_detail::octane_moe_gemv_lds_grouped_v2_kernel<kMaxS, 4, 2>),
                         dim3(avoid_gfx12_cliff(gx, cur_slots), cur_slots), dim3(256), 0, stream,
                         w_bits, metas, d_lut_f16, d_uexp, d_umask, d_unum, x_rot, y_rot, M, K);
      }
      const int gx = (M + 31) / 32;
      return TS_LAUNCH((octane_detail::octane_moe_gemv_lds_grouped_v2_kernel<kMaxS, 2, 4>),
                       dim3(avoid_gfx12_cliff(gx, cur_slots), cur_slots), dim3(256), 0, stream,
                       w_bits, metas, d_lut_f16, d_uexp, d_umask, d_unum, x_rot, y_rot, M, K);
    };

    if (use_grouped_spec) {
      TS_RETURN_IF_ERROR(launch_grouped_gemv(octane_detail::OctaneIntTag<4>{},
                                             w_gu_bits, metas_gu, x_rot_gu, y_rot_gu, M_gu, K_gu));
    } else {
#if defined(TS_DEVICE_HIP)
      // Wave 37/42: Non-persistent graphed B=1 on gfx1201 (64 CUs) and gfx1151 (40 CUs, 256 GB/s LPDDR5X):
      // M_gu=1024, K_gu=2048, top_k=8 -> <4, 2, 256> launches 128 CTAs (default) or <8, 1, 256> (64 CTAs, zero K-split)
      // via TS_OCTANE_GFX11_GEMV_B1=1 on gfx1151.
      if (K_gu <= 512 && M_gu >= 1024) {
        const int gx = (M_gu + 127) / 128;
        TS_RETURN_IF_ERROR(TS_LAUNCH((octane_detail::octane_moe_gemv_lds_kernel<8, 1, 64>),
                                     dim3(avoid_gfx12_cliff(gx, cur_slots), cur_slots), dim3(256), 0, stream,
                                     w_gu_bits, metas_gu, d_lut_f16, topk_ids, x_rot_gu, y_rot_gu, cur_slots, M_gu, K_gu));
      } else if (octane_detail::octane_is_gfx1151() && octane_detail::octane_gfx11_gemv_b1_mode() == 1 && M_gu >= 1024) {
        const int gx = (M_gu + 127) / 128;
        TS_RETURN_IF_ERROR(TS_LAUNCH((octane_detail::octane_moe_gemv_lds_kernel<8, 1, 256>),
                                     dim3(avoid_gfx12_cliff(gx, cur_slots), cur_slots), dim3(256), 0, stream,
                                     w_gu_bits, metas_gu, d_lut_f16, topk_ids, x_rot_gu, y_rot_gu, cur_slots, M_gu, K_gu));
      } else if (M_gu >= 1024) {
        const int gx = (M_gu + 63) / 64;
        TS_RETURN_IF_ERROR(TS_LAUNCH((octane_detail::octane_moe_gemv_lds_kernel<4, 2, 256>),
                                     dim3(avoid_gfx12_cliff(gx, cur_slots), cur_slots), dim3(256), 0, stream,
                                     w_gu_bits, metas_gu, d_lut_f16, topk_ids, x_rot_gu, y_rot_gu, cur_slots, M_gu, K_gu));
      } else {
        const int gx = (M_gu + 31) / 32;
        TS_RETURN_IF_ERROR(TS_LAUNCH((octane_detail::octane_moe_gemv_lds_kernel<2, 4, 256>),
                                     dim3(avoid_gfx12_cliff(gx, cur_slots), cur_slots), dim3(256), 0, stream,
                                     w_gu_bits, metas_gu, d_lut_f16, topk_ids, x_rot_gu, y_rot_gu, cur_slots, M_gu, K_gu));
      }
#else
      if (tokens == 1 && K_gu >= 1024) {
        const int gx = (M_gu + 31) / 32;
        TS_RETURN_IF_ERROR(TS_LAUNCH((octane_detail::octane_moe_gemv_lds_kernel<2, 4, 256>),
                                     dim3(avoid_gfx12_cliff(gx, cur_slots), cur_slots), dim3(256), 0, stream,
                                     w_gu_bits, metas_gu, d_lut_f16, topk_ids, x_rot_gu, y_rot_gu, cur_slots, M_gu, K_gu));
      } else {
        const int gx = (M_gu + 63) / 64;
        TS_RETURN_IF_ERROR(TS_LAUNCH((octane_detail::octane_moe_gemv_lds_kernel<4, 2, 256>),
                                     dim3(avoid_gfx12_cliff(gx, cur_slots), cur_slots), dim3(256), 0, stream,
                                     w_gu_bits, metas_gu, d_lut_f16, topk_ids, x_rot_gu, y_rot_gu, cur_slots, M_gu, K_gu));
      }
#endif
    }
    TS_RETURN_IF_ERROR(TS_LAUNCH((octane_detail::octane_moe_wht_silu_wht_in_kernel<true>),
                                 dim3(cur_slots), dim3(256), static_cast<size_t>(M_gu) * sizeof(float), stream,
                                 y_rot_gu, topk_ids, nullptr, metas_gu, metas_dn, x_rot_dn, cur_slots, M_gu,
                                 d_neg_out_gu, d_neg_in_dn));
    if (use_grouped_spec) {
      TS_RETURN_IF_ERROR(launch_grouped_gemv(octane_detail::OctaneIntTag<4>{},
                                             w_dn_bits, metas_dn, x_rot_dn, y_rot_dn, M_dn, K_dn));
    } else {
#if defined(TS_DEVICE_HIP)
      // Wave 37: M_dn=2048, K_dn=512, top_k=8 -> <8, 1, 64> launches 128 CTAs (2x64 exact CU wave, zero K-split barrier,
      // 1 KB LDS inter staging with 8x reuse + 8x s_sval amortization).
      if (K_dn <= 512 && M_dn >= 1024) {
        const int gx = (M_dn + 127) / 128;
        TS_RETURN_IF_ERROR(TS_LAUNCH((octane_detail::octane_moe_gemv_lds_kernel<8, 1, 64>),
                                     dim3(avoid_gfx12_cliff(gx, cur_slots), cur_slots), dim3(256), 0, stream,
                                     w_dn_bits, metas_dn, d_lut_f16, topk_ids, x_rot_dn, y_rot_dn, cur_slots, M_dn, K_dn));
      } else {
        const int gx = (M_dn + 63) / 64;
        TS_RETURN_IF_ERROR(TS_LAUNCH((octane_detail::octane_moe_gemv_lds_kernel<4, 2, 256>),
                                     dim3(avoid_gfx12_cliff(gx, cur_slots), cur_slots), dim3(256), 0, stream,
                                     w_dn_bits, metas_dn, d_lut_f16, topk_ids, x_rot_dn, y_rot_dn, cur_slots, M_dn, K_dn));
      }
#else
      const int gx = (M_dn + 63) / 64;
      TS_RETURN_IF_ERROR(TS_LAUNCH((octane_detail::octane_moe_gemv_lds_kernel<4, 2, 256>),
                                   dim3(avoid_gfx12_cliff(gx, cur_slots), cur_slots), dim3(256), 0, stream,
                                   w_dn_bits, metas_dn, d_lut_f16, topk_ids, x_rot_dn, y_rot_dn, cur_slots, M_dn, K_dn));
#endif
    }
    Status st_c = Status::ok();
#if TS_WARP_SIZE == 32 && !defined(TS_DEVICE_CUDA)
    if (hc_inj != nullptr && hc_inj->hyper != nullptr && hc_inj->inject_logits != nullptr &&
        hc_inj->next_gain != nullptr && hc_inj->hc_norm_out != nullptr &&
        M_dn == 2048 && tokens >= 1 && tokens <= 8 && d_neg_out_dn != nullptr) {
      return TS_LAUNCH(octane_detail::octane_moe_wht_out_combine_hc_inject_rmsnorm_kernel,
                       dim3(static_cast<unsigned>(tokens)), dim3(256), 0, stream,
                       y_rot_dn, topk_ids, topk_weights, metas_dn, d_neg_out_dn,
                       shared_out, ld_shared, shared_gate_logit, ld_sgate,
                       hc_inj->hyper, hc_inj->inject_logits, hc_inj->ld_inj, hc_inj->next_gain,
                       hc_inj->hc_norm_out, tokens, top_k, hc_inj->eps, hc_inj->gain_bias);
    }
    if (hc_inj == nullptr && M_dn == 2048 && tokens >= 1 && tokens <= 8 && d_neg_out_dn != nullptr) {
      return TS_LAUNCH((octane_detail::octane_moe_wht_out_combine_kernel<false>),
                       dim3(static_cast<unsigned>(tokens)), dim3(256), 0, stream,
                       static_cast<const void*>(y_rot_dn), topk_ids, topk_weights, nullptr,
                       metas_dn, d_neg_out_dn, shared_out, ld_shared, shared_gate_logit, ld_sgate,
                       out, ld_out, tokens, top_k);
    }
#endif
    TS_RETURN_IF_ERROR(TS_LAUNCH(octane_detail::octane_moe_wht_out_slot_kernel,
                                 dim3(M_dn / n_blk_mdn, cur_slots), dim3(th_mdn),
                                 static_cast<size_t>(n_blk_mdn) * sizeof(float), stream,
                                 y_rot_dn, topk_ids, metas_dn, y_out_dn, cur_slots, M_dn, d_neg_out_dn));
    if (hc_inj != nullptr && hc_inj->hyper != nullptr && hc_inj->inject_logits != nullptr &&
        hc_inj->next_gain != nullptr && hc_inj->hc_norm_out != nullptr &&
        M_dn == 2048 && tokens >= 1 && tokens <= 8) {
      st_c = TS_LAUNCH(octane_detail::octane_moe_combine_hc_inject_rmsnorm_kernel,
                       dim3(static_cast<unsigned>(tokens)), dim3(256), 0, stream,
                       y_out_dn, topk_weights, shared_out, ld_shared, shared_gate_logit, ld_sgate,
                       hc_inj->hyper, hc_inj->inject_logits, hc_inj->ld_inj, hc_inj->next_gain,
                       hc_inj->hc_norm_out, tokens, top_k, hc_inj->eps, hc_inj->gain_bias);
    } else if ((M_dn & 7) == 0 && (ld_out & 7) == 0 && (!shared_out || (ld_shared & 7) == 0) &&
        (reinterpret_cast<uintptr_t>(out) & 7u) == 0u &&
        (!shared_out || (reinterpret_cast<uintptr_t>(shared_out) & 7u) == 0u)) {
      const unsigned bx = static_cast<unsigned>(((M_dn >> 2) + 63) / 64);
      st_c = TS_LAUNCH(octane_detail::octane_moe_combine_vec4_kernel,
                       dim3(bx, static_cast<unsigned>(tokens)), dim3(64), 0, stream,
                       y_out_dn, topk_weights, shared_out, ld_shared, shared_gate_logit, ld_sgate,
                       out, ld_out, tokens, top_k, M_dn);
    } else {
      const int total_out = tokens * M_dn;
      st_c = TS_LAUNCH(octane_detail::octane_moe_combine_kernel, dim3((total_out + 255) / 256), dim3(256), 0, stream,
                       y_out_dn, topk_weights, shared_out, ld_shared, shared_gate_logit, ld_sgate,
                       out, ld_out, tokens, top_k, M_dn);
    }
    return st_c;
  }

  // Fused Prefill path (tokens > 8): 8192-token chunks on gfx12 FP8 WMMA, 4608 on gfx1151 (single chunk for pp4096),
  // 2048 elsewhere so 32 GB R9700 VRAM footprint stays unchanged.
  const bool use_fp8_gfx12 =
      octane_detail::octane_is_gfx12() &&
      ((K_gu & (K_gu - 1)) == 0) && K_gu <= 4096 && ((K_dn & (K_dn - 1)) == 0) && K_dn <= 2048;
  const int kPrefillTokChunk =
      use_fp8_gfx12 ? 8192 : (octane_detail::octane_is_gfx1151() ? 4608 : 2048);
  const int chunk_max = std::min(tokens, kPrefillTokChunk);
  const int max_slots = chunk_max * top_k;
  const size_t xgu_bytes = static_cast<size_t>(max_slots) * K_gu * (use_fp8_gfx12 ? sizeof(uint8_t) : sizeof(uint16_t));
  const size_t ygu_bytes = static_cast<size_t>(max_slots) * M_gu * (use_fp8_gfx12 ? sizeof(uint16_t) : sizeof(float));
  const size_t xdn_bytes = static_cast<size_t>(max_slots) * K_dn * (use_fp8_gfx12 ? sizeof(uint8_t) : sizeof(uint16_t));
  const size_t ydn_rot_bytes = static_cast<size_t>(max_slots) * M_dn * (use_fp8_gfx12 ? sizeof(uint16_t) : sizeof(float));
  const size_t ydn_out_bytes = static_cast<size_t>(max_slots) * M_dn * sizeof(uint16_t);
  const size_t sc_bytes = static_cast<size_t>(max_slots) * sizeof(float);
  const size_t off_bytes = static_cast<size_t>(E + 1) * sizeof(int32_t);
  const size_t tks_bytes = static_cast<size_t>(max_slots) * sizeof(int32_t);

  const int min_tile_toks = use_fp8_gfx12 ? 128 : 64;
  const int max_tiles = (max_slots + min_tile_toks - 1) / min_tile_toks + E;
  const size_t tpack_bytes = static_cast<size_t>(max_tiles + 1) * sizeof(int32_t);
  const bool use_mall_dequant_eligible =
      !use_fp8_gfx12 &&
      octane_detail::octane_is_gfx1151() &&
      octane_detail::octane_gfx11_mall_dequant() &&
      tokens >= 1024 &&
      E <= 1023 &&
      (M_gu & 15) == 0 && (K_gu % kGemmInputStep) == 0 &&
      (M_dn & 15) == 0 && (K_dn % kGemmInputStep) == 0;
  const size_t w_bf16_bytes = use_mall_dequant_eligible
      ? (std::max(static_cast<size_t>(M_gu) * K_gu, static_cast<size_t>(M_dn) * K_dn) * sizeof(uint16_t))
      : 0u;
  const size_t o_xgu = 0;
  const size_t o_yrot = (o_xgu + std::max(xgu_bytes, ydn_out_bytes) + 255u) & ~size_t(255u);
  const size_t o_xdn = (o_yrot + std::max(ygu_bytes, ydn_rot_bytes) + 255u) & ~size_t(255u);
  const size_t o_sc = (o_xdn + xdn_bytes + 255u) & ~size_t(255u);
  const size_t o_off = (o_sc + sc_bytes + 255u) & ~size_t(255u);
  const size_t o_tks = (o_off + off_bytes + 255u) & ~size_t(255u);
  const size_t o_inv_tks = (o_tks + tks_bytes + 255u) & ~size_t(255u);
  const size_t o_tpack = (o_inv_tks + tks_bytes + 255u) & ~size_t(255u);
  const size_t o_wbf16 = (o_tpack + tpack_bytes + 255u) & ~size_t(255u);
  void* scratch = nullptr;
  TS_RETURN_IF_ERROR(octane_detail::ensure_prefill_scratch(o_wbf16 + w_bf16_bytes, &scratch));
  auto* x_bf16_gu = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(scratch) + o_xgu);
  auto* x_fp8_gu = reinterpret_cast<uint8_t*>(x_bf16_gu);
  auto* y_out_bf16 = x_bf16_gu;  // safe reuse after gate_up finishes
  auto* y_rot = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + o_yrot);
  auto* y_rot_f16 = reinterpret_cast<uint16_t*>(y_rot);
  auto* x_bf16_dn = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(scratch) + o_xdn);
  auto* x_fp8_dn = reinterpret_cast<uint8_t*>(x_bf16_dn);
  auto* x_sc = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + o_sc);
  auto* d_offs = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(scratch) + o_off);
  auto* d_tks = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(scratch) + o_tks);
  auto* d_inv_tks = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(scratch) + o_inv_tks);
  auto* d_tpack = reinterpret_cast<int32_t*>(static_cast<uint8_t*>(scratch) + o_tpack);
  auto* d_ntiles = d_tpack + max_tiles;
  auto* d_w_bf16 = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(scratch) + o_wbf16);
  int32_t* h_offs = nullptr;
  if (use_mall_dequant_eligible) {
    TS_RETURN_IF_ERROR(octane_detail::ensure_host_offsets(&h_offs));
  }

  const uint32_t* d_neg_in_gu = nullptr;
  const uint32_t* d_neg_out_gu = nullptr;
  const uint32_t* d_neg_in_dn = nullptr;
  const uint32_t* d_neg_out_dn = nullptr;
  TS_RETURN_IF_ERROR(octane_detail::ensure_sign_masks(metas_gu, E, K_gu, M_gu, &d_neg_in_gu, &d_neg_out_gu));
  TS_RETURN_IF_ERROR(octane_detail::ensure_sign_masks(metas_dn, E, K_dn, M_dn, &d_neg_in_dn, &d_neg_out_dn));

  for (int t0 = 0; t0 < tokens; t0 += kPrefillTokChunk) {
    const int cur = std::min(kPrefillTokChunk, tokens - t0);
    const int cur_slots = cur * top_k;
    const uint16_t* x_cur = x + static_cast<size_t>(t0) * ldx;
    const int32_t* ids_cur = topk_ids + static_cast<size_t>(t0) * top_k;
    const float* wts_cur = topk_weights + static_cast<size_t>(t0) * top_k;
    const uint16_t* sh_cur = shared_out ? (shared_out + static_cast<size_t>(t0) * ld_shared) : nullptr;
    const uint16_t* sg_cur = shared_gate_logit ? (shared_gate_logit + static_cast<size_t>(t0) * ld_sgate) : nullptr;
    uint16_t* out_cur = out + static_cast<size_t>(t0) * ld_out;

#if defined(TS_DEVICE_HIP)
    const bool gfx11_bm64 = octane_detail::octane_is_gfx1151() && octane_detail::octane_gfx11_use_bm64(cur);
    const bool gfx11_bm128 = octane_detail::octane_is_gfx1151() && !octane_detail::octane_gfx11_use_bm64(cur);
    int tile_toks = 128;
    if (use_fp8_gfx12) {
      tile_toks = (cur_slots >= 16384) ? 192 : 128;
    } else if (octane_detail::octane_is_gfx1151()) {
      const int ov = octane_detail::octane_gfx11_tile_toks_override();
      if (ov > 0) {
        tile_toks = std::max(min_tile_toks, ov);
      } else if (gfx11_bm64) {
        tile_toks = (cur_slots >= 16384) ? 128 : 64;
      } else {
        tile_toks = (cur_slots >= 16384) ? 256 : 128;
      }
    } else {
      tile_toks = (cur_slots >= 16384) ? 256 : 128;
    }
#else
    const bool gfx11_bm128 = false;
    const int tile_toks = use_fp8_gfx12 ? 128 : 64;
#endif
    const bool chunk_mall_dequant = use_mall_dequant_eligible && cur >= 1024;
    const int cur_max_tiles = (cur_slots + tile_toks - 1) / tile_toks + E;
#if TS_WARP_SIZE == 32
    const bool use_fused_wht_combine = (M_dn == 2048 && cur >= 16);
#else
    const bool use_fused_wht_combine = false;
#endif
    TS_RETURN_IF_ERROR(TS_LAUNCH(octane_detail::octane_moe_group_tokens_kernel, dim3(1), dim3(256), 0, stream,
                                 ids_cur, cur_slots, E, d_offs, d_tks,
                                 chunk_mall_dequant ? nullptr : d_tpack,
                                 chunk_mall_dequant ? nullptr : d_ntiles,
                                 use_fused_wht_combine ? d_inv_tks : nullptr,
                                 tile_toks));
    if (use_fp8_gfx12) {
      TS_RETURN_IF_ERROR(TS_LAUNCH(octane_detail::octane_moe_wht_in_grouped_fp8_gfx12_kernel,
                                   dim3(cur_slots), dim3(256), static_cast<size_t>(K_gu) * sizeof(float), stream,
                                   x_cur, ldx, ids_cur, d_tks, metas_gu, d_neg_in_gu, x_fp8_gu, x_sc, cur_slots, top_k, K_gu));
      TS_RETURN_IF_ERROR(TS_LAUNCH(octane_detail::octane_moe_grouped_wmma_fp8_gfx12_kernel,
                                   dim3((M_gu + 63) / 64, cur_max_tiles), dim3(128), 0, stream,
                                   w_gu_bits, metas_gu, d_lut_fp8, d_offs, d_tpack, d_ntiles, x_fp8_gu, x_sc, y_rot_f16, M_gu, K_gu, tile_toks));
      TS_RETURN_IF_ERROR(TS_LAUNCH(octane_detail::octane_moe_wht_silu_wht_in_fp8_gfx12_kernel,
                                   dim3(cur_slots), dim3(256), static_cast<size_t>(M_gu) * sizeof(float), stream,
                                   y_rot_f16, ids_cur, d_tks, metas_gu, metas_dn, d_neg_out_gu, d_neg_in_dn, x_fp8_dn, x_sc, cur_slots, M_gu));
      TS_RETURN_IF_ERROR(TS_LAUNCH(octane_detail::octane_moe_grouped_wmma_fp8_gfx12_kernel,
                                   dim3((M_dn + 63) / 64, cur_max_tiles), dim3(128), 0, stream,
                                   w_dn_bits, metas_dn, d_lut_fp8, d_offs, d_tpack, d_ntiles, x_fp8_dn, x_sc, y_rot_f16, M_dn, K_dn, tile_toks));
#if TS_WARP_SIZE == 32
      if (use_fused_wht_combine) {
        TS_RETURN_IF_ERROR(TS_LAUNCH((octane_detail::octane_moe_wht_out_combine_kernel<true>),
                                     dim3(static_cast<unsigned>(cur)), dim3(256), 0, stream,
                                     static_cast<const void*>(y_rot_f16), ids_cur, wts_cur, d_inv_tks,
                                     metas_dn, d_neg_out_dn, sh_cur, ld_shared, sg_cur, ld_sgate,
                                     out_cur, ld_out, cur, top_k));
      } else
#endif
      {
        TS_RETURN_IF_ERROR(TS_LAUNCH((octane_detail::octane_moe_wht_out_scatter_bf16_kernel<true>),
                                     dim3(M_dn / n_blk_mdn, cur_slots), dim3(th_mdn),
                                     static_cast<size_t>(n_blk_mdn) * sizeof(float), stream,
                                     static_cast<const void*>(y_rot_f16), ids_cur, d_tks, metas_dn, d_neg_out_dn, y_out_bf16, cur_slots, M_dn));
      }
    } else {
      if (chunk_mall_dequant) {
        // Sync 1 KB expert offsets right after group_tokens so CPU enqueues WHT_in + all expert dequant/GEMM
        // launches asynchronously while GPU runs WHT_in (zero GPU bubbles, 100% 32 MB MALL residency per expert).
        TS_RETURN_IF_ERROR(octane_detail::octane_dev_memcpy_d2h_sync(
            h_offs, d_offs, static_cast<size_t>(E + 1) * sizeof(int32_t), stream));
      }
      TS_RETURN_IF_ERROR(TS_LAUNCH(octane_detail::octane_moe_wht_in_grouped_bf16_kernel,
                                   dim3(K_gu / n_blk_kgu, cur_slots), dim3(th_kgu),
                                   static_cast<size_t>(n_blk_kgu) * sizeof(float), stream,
                                   x_cur, ldx, ids_cur, d_tks, metas_gu, x_bf16_gu, cur_slots, top_k, K_gu, 0,
                                   d_neg_in_gu));
      auto run_mall_dequant_gemm = [&](const uint8_t* w_bits, const OctaneExpertMeta* metas,
                                       const uint16_t* x_bf16, float* y_out_f32,
                                       int M, int K) -> Status {
        const int n_tm = M >> 4;
        const int n_tk = K >> 4;
        const int k_splits = (n_tm <= 64 && n_tk >= 64) ? 2 : 1;
        for (int e = 0; e < E; ++e) {
          const int s0 = h_offs[e];
          const int cnt = h_offs[e + 1] - s0;
          if (cnt <= 0) continue;
          TS_RETURN_IF_ERROR(TS_LAUNCH(
              octane_detail::octane_dequant_expert_bf16_kernel,
              dim3(static_cast<unsigned>(n_tm), static_cast<unsigned>(k_splits)), dim3(256), 0, stream,
              w_bits, metas, d_lut_bf16, d_w_bf16, e, M, K));
          GemmBf16Args g;
          g.w = d_w_bf16;
          g.n = M;
          g.k = K;
          g.x = x_bf16 + static_cast<size_t>(s0) * K;
          g.ldx = K;
          g.m = cnt;
          g.y = y_out_f32 + static_cast<size_t>(s0) * M;
          g.y_type = kernels::dense::DType::kF32;
          g.ldy = M;
          TS_RETURN_IF_ERROR(gemm_bf16(stream, g));
        }
        return Status::ok();
      };
      if (chunk_mall_dequant) {
        TS_RETURN_IF_ERROR(run_mall_dequant_gemm(w_gu_bits, metas_gu, x_bf16_gu, y_rot, M_gu, K_gu));
      } else if (gfx11_bm128) {
        TS_RETURN_IF_ERROR(TS_LAUNCH((octane_detail::octane_moe_grouped_wmma_kernel<8>),
                                     dim3((M_gu + 63) / 64, cur_max_tiles), dim3(128), 0, stream,
                                     w_gu_bits, metas_gu, d_lut_bf16, d_offs, x_bf16_gu, y_rot, M_gu, K_gu,
                                     d_tpack, d_ntiles, tile_toks));
      } else {
        TS_RETURN_IF_ERROR(TS_LAUNCH((octane_detail::octane_moe_grouped_wmma_kernel<4>),
                                     dim3((M_gu + 63) / 64, cur_max_tiles), dim3(128), 0, stream,
                                     w_gu_bits, metas_gu, d_lut_bf16, d_offs, x_bf16_gu, y_rot, M_gu, K_gu,
                                     d_tpack, d_ntiles, tile_toks));
      }
      TS_RETURN_IF_ERROR(TS_LAUNCH((octane_detail::octane_moe_wht_silu_wht_in_kernel<false>),
                                   dim3(cur_slots), dim3(256), static_cast<size_t>(M_gu) * sizeof(float), stream,
                                   y_rot, ids_cur, d_tks, metas_gu, metas_dn, x_bf16_dn, cur_slots, M_gu,
                                   d_neg_out_gu, d_neg_in_dn));
      if (chunk_mall_dequant) {
        TS_RETURN_IF_ERROR(run_mall_dequant_gemm(w_dn_bits, metas_dn, x_bf16_dn, y_rot, M_dn, K_dn));
      } else if (gfx11_bm128) {
        TS_RETURN_IF_ERROR(TS_LAUNCH((octane_detail::octane_moe_grouped_wmma_kernel<8>),
                                     dim3((M_dn + 63) / 64, cur_max_tiles), dim3(128), 0, stream,
                                     w_dn_bits, metas_dn, d_lut_bf16, d_offs, x_bf16_dn, y_rot, M_dn, K_dn,
                                     d_tpack, d_ntiles, tile_toks));
      } else {
        TS_RETURN_IF_ERROR(TS_LAUNCH((octane_detail::octane_moe_grouped_wmma_kernel<4>),
                                     dim3((M_dn + 63) / 64, cur_max_tiles), dim3(128), 0, stream,
                                     w_dn_bits, metas_dn, d_lut_bf16, d_offs, x_bf16_dn, y_rot, M_dn, K_dn,
                                     d_tpack, d_ntiles, tile_toks));
      }
#if TS_WARP_SIZE == 32
      if (use_fused_wht_combine) {
        TS_RETURN_IF_ERROR(TS_LAUNCH((octane_detail::octane_moe_wht_out_combine_kernel<false>),
                                     dim3(static_cast<unsigned>(cur)), dim3(256), 0, stream,
                                     static_cast<const void*>(y_rot), ids_cur, wts_cur, d_inv_tks,
                                     metas_dn, d_neg_out_dn, sh_cur, ld_shared, sg_cur, ld_sgate,
                                     out_cur, ld_out, cur, top_k));
      } else
#endif
      {
        TS_RETURN_IF_ERROR(TS_LAUNCH((octane_detail::octane_moe_wht_out_scatter_bf16_kernel<false>),
                                     dim3(M_dn / n_blk_mdn, cur_slots), dim3(th_mdn),
                                     static_cast<size_t>(n_blk_mdn) * sizeof(float), stream,
                                     static_cast<const void*>(y_rot), ids_cur, d_tks, metas_dn, d_neg_out_dn, y_out_bf16, cur_slots, M_dn));
      }
    }
    if (!use_fused_wht_combine) {
      if ((M_dn & 7) == 0 && (ld_out & 7) == 0 && (!sh_cur || (ld_shared & 7) == 0)) {
        const unsigned bx = static_cast<unsigned>(((M_dn >> 3) + 255) / 256);
        TS_RETURN_IF_ERROR(TS_LAUNCH(octane_detail::octane_moe_combine_bf16_vec8_kernel,
                                     dim3(bx, static_cast<unsigned>(cur)), dim3(256), 0, stream,
                                     y_out_bf16, wts_cur, sh_cur, ld_shared, sg_cur, ld_sgate,
                                     out_cur, ld_out, cur, top_k, M_dn));
      } else {
        const int total_out = cur * M_dn;
        TS_RETURN_IF_ERROR(TS_LAUNCH(octane_detail::octane_moe_combine_bf16_kernel, dim3((total_out + 255) / 256), dim3(256), 0, stream,
                                     y_out_bf16, wts_cur, sh_cur, ld_shared, sg_cur, ld_sgate,
                                     out_cur, ld_out, cur, top_k, M_dn));
      }
    }
  }
  return Status::ok();
}

}  // namespace blocks
}  // namespace ts
