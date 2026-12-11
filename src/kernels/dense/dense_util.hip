// Device-side helpers for the dense kernels: random fills for tests and benchmarks (so large
// weights never cross the host link) and Q8G -> FP16 dequantization.
#include "backend/device_compat.h"
#include "kernels/dense/dense.h"
#include "kernels/dense/dense_device.h"

namespace ts {
namespace kernels {
namespace dense {
namespace {

constexpr uint32_t kBlock = 256;

uint32_t grid_for(size_t n) {
  const size_t blocks = backend::div_up<size_t>(n, kBlock);
  return static_cast<uint32_t>(blocks == 0 ? 1 : (blocks > 65535 ? 65535 : blocks));
}

TS_DEVICE uint64_t mix64(uint64_t z) {
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

TS_DEVICE uint64_t hash_index(uint64_t seed, uint64_t i) { return mix64(seed * 0x9e3779b97f4a7c15ull + i + 1); }

TS_GLOBAL void TS_LAUNCH_BOUNDS(kBlock) fill_bytes_kernel(uint8_t* dst, uint64_t bytes, uint64_t seed) {
  const uint64_t words = bytes / 8;
  for (uint64_t i = ts_global_x(); i < words; i += ts_grid_stride_x())
    reinterpret_cast<uint64_t*>(dst)[i] = hash_index(seed, i);
  if (ts_global_x() == 0)
    for (uint64_t i = words * 8; i < bytes; ++i) dst[i] = static_cast<uint8_t>(hash_index(seed, i));
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(kBlock)
    fill_values_kernel(void* dst, DType t, uint64_t count, uint64_t seed, float lo, float hi) {
  for (uint64_t i = ts_global_x(); i < count; i += ts_grid_stride_x()) {
    const float u = static_cast<float>(hash_index(seed, i) >> 40) * (1.0f / 16777216.0f);
    dev::store_elem(t, dst, i, lo + (hi - lo) * u);
  }
}

// q bytes uniform in [-127, 127].
TS_GLOBAL void TS_LAUNCH_BOUNDS(kBlock) fill_q8_kernel(int8_t* dst, uint64_t count, uint64_t seed) {
  for (uint64_t i = ts_global_x(); i < count; i += ts_grid_stride_x())
    dst[i] = static_cast<int8_t>(static_cast<int>(hash_index(seed, i) % 255u) - 127);
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(kBlock) dequant_f16_kernel(const int8_t* q, const float* scales, int k, int ngroups,
                                                           int gshift, uint64_t count, uint16_t* dst) {
  for (uint64_t i = ts_global_x(); i < count; i += ts_grid_stride_x()) {
    const uint64_t row = i / k;
    const int col = static_cast<int>(i - row * k);
    const float s = scales[row * ngroups + (col >> gshift)];
    float w = static_cast<float>(q[i]) * s;
    // Keep the float rounding: otherwise the compiler may fuse the multiply and the conversion
    // into one mixed-precision instruction that rounds the exact product to half once.
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(w));
#elif defined(__CUDA_ARCH__)
    asm volatile("" : "+f"(w));
#endif
    dst[i] = static_cast<uint16_t>(dev::float_to_half(w));
  }
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(kBlock) dequant_q6_f16_kernel(const uint8_t* q, const float* scales, int k, int ngroups,
                                                              uint64_t count, uint16_t* dst) {
  for (uint64_t i = ts_global_x(); i < count; i += ts_grid_stride_x()) {
    const uint64_t row = i / k;
    const int col = static_cast<int>(i - row * k);
    const int g = col / kQ6Group;
    const int idx = col - g * kQ6Group;
    const uint8_t* grp = q + (row * ngroups + g) * kQ6BytesPerGroup;
    const uint8_t lo = (idx & 1) ? ((grp[idx >> 1] >> 4) & 0xFu) : (grp[idx >> 1] & 0xFu);
    const uint8_t hi = (grp[64 + (idx >> 2)] >> ((idx & 3) * 2)) & 0x3u;
    const int val = static_cast<int>(lo | (hi << 4)) - 32;
    float w = static_cast<float>(val) * scales[row * ngroups + g];
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(w));
#elif defined(__CUDA_ARCH__)
    asm volatile("" : "+f"(w));
#endif
    dst[i] = static_cast<uint16_t>(dev::float_to_half(w));
  }
}

int log2i(int v) {
  int s = 0;
  while ((1 << s) < v) ++s;
  return s;
}

}  // namespace

Status fill_random_bytes(backend::Stream& stream, void* dst, size_t bytes, uint64_t seed) {
  if (!dst || reinterpret_cast<uintptr_t>(dst) % 8 != 0) return invalid_argument("fill_random_bytes: dst must be 8-byte aligned");
  return TS_LAUNCH(fill_bytes_kernel, dim3(grid_for(bytes / 8)), dim3(kBlock), 0, stream, static_cast<uint8_t*>(dst),
                   static_cast<uint64_t>(bytes), seed);
}

Status fill_random(backend::Stream& stream, void* dst, DType t, size_t count, uint64_t seed, float lo, float hi) {
  if (!dst) return invalid_argument("fill_random: dst is null");
  return TS_LAUNCH(fill_values_kernel, dim3(grid_for(count)), dim3(kBlock), 0, stream, dst, t,
                   static_cast<uint64_t>(count), seed, lo, hi);
}

Status fill_random_q8(backend::Stream& stream, const DenseWeights& w, uint64_t seed, float scale_lo, float scale_hi) {
  if (w.type != WeightType::kQ8 || !w.data || !w.scales) return invalid_argument("fill_random_q8: needs a q8 weight");
  TS_RETURN_IF_ERROR(check_q8_shape(w.n, w.k, w.group));
  const size_t count = static_cast<size_t>(w.n) * w.k;
  TS_RETURN_IF_ERROR(TS_LAUNCH(fill_q8_kernel, dim3(grid_for(count)), dim3(kBlock), 0, stream,
                               static_cast<int8_t*>(const_cast<void*>(w.data)), static_cast<uint64_t>(count), seed));
  return fill_random(stream, const_cast<float*>(w.scales), DType::kF32,
                     static_cast<size_t>(w.n) * groups_per_row(w.k, w.group), seed ^ 0x5ca1e5ull, scale_lo, scale_hi);
}

Status dequantize_to_f16(backend::Stream& stream, const DenseWeights& w, void* dst) {
  if (!w.data || !w.scales || !dst)
    return invalid_argument("dequantize_to_f16: needs weight data, scales and a destination");
  const size_t count = static_cast<size_t>(w.n) * w.k;
  if (w.type == WeightType::kQ8) {
    TS_RETURN_IF_ERROR(check_q8_shape(w.n, w.k, w.group));
    const int gshift = w.group == 0 ? 30 : log2i(w.group);
    return TS_LAUNCH(dequant_f16_kernel, dim3(grid_for(count)), dim3(kBlock), 0, stream,
                     static_cast<const int8_t*>(w.data), w.scales, w.k, groups_per_row(w.k, w.group), gshift,
                     static_cast<uint64_t>(count), static_cast<uint16_t*>(dst));
  }
  if (w.type == WeightType::kQ6) {
    TS_RETURN_IF_ERROR(check_q6_shape(w.n, w.k, w.group));
    return TS_LAUNCH(dequant_q6_f16_kernel, dim3(grid_for(count)), dim3(kBlock), 0, stream,
                     static_cast<const uint8_t*>(w.data), w.scales, w.k, w.k / kQ6Group,
                     static_cast<uint64_t>(count), static_cast<uint16_t*>(dst));
  }
  return invalid_argument("dequantize_to_f16: needs a q8 or q6 weight");
}

}  // namespace dense
}  // namespace kernels
}  // namespace ts
