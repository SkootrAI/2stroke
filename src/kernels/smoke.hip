#include "kernels/smoke.h"

#include "backend/device_compat.h"

namespace ts {
namespace kernels {
namespace {

constexpr uint32_t kBlock = 256;

uint32_t grid_for(size_t n, uint32_t per_thread = 1) {
  const size_t blocks = backend::div_up<size_t>(n, static_cast<size_t>(kBlock) * per_thread);
  // Grid-stride loops cover the rest; 65535 * 256 threads is plenty.
  return static_cast<uint32_t>(blocks == 0 ? 1 : (blocks > 65535 ? 65535 : blocks));
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(kBlock)
    vector_add_kernel(const float* TS_RESTRICT a, const float* TS_RESTRICT b, float* TS_RESTRICT c, uint64_t n) {
  for (uint64_t i = ts_global_x(); i < n; i += ts_grid_stride_x()) c[i] = a[i] + b[i];
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(kBlock) fill_ramp_kernel(float* TS_RESTRICT dst, uint64_t n, float value, float step) {
  for (uint64_t i = ts_global_x(); i < n; i += ts_grid_stride_x()) dst[i] = value + static_cast<float>(i) * step;
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(kBlock)
    read_sum_kernel(const float4* TS_RESTRICT src, uint64_t n4, float* TS_RESTRICT partials) {
  float acc = 0.0f;
  // Unroll by 4 so each thread keeps several 16-byte loads in flight.
  const uint64_t stride = ts_grid_stride_x();
  uint64_t i = ts_global_x();
  for (; i + 3 * stride < n4; i += 4 * stride) {
    const float4 v0 = src[i];
    const float4 v1 = src[i + stride];
    const float4 v2 = src[i + 2 * stride];
    const float4 v3 = src[i + 3 * stride];
    acc += (v0.x + v0.y + v0.z + v0.w) + (v1.x + v1.y + v1.z + v1.w) + (v2.x + v2.y + v2.z + v2.w) +
           (v3.x + v3.y + v3.z + v3.w);
  }
  for (; i < n4; i += stride) {
    const float4 v = src[i];
    acc += v.x + v.y + v.z + v.w;
  }
  acc = ts_warp_sum(acc);
  TS_SHARED float warp_sums[kBlock / TS_WARP_SIZE];
  if (ts_lane() == 0) warp_sums[ts_warp()] = acc;
  ts_barrier();
  if (ts_thread_x() == 0) {
    float s = 0.0f;
    for (uint32_t w = 0; w < kBlock / TS_WARP_SIZE; ++w) s += warp_sums[w];
    partials[ts_block_x()] = s;
  }
}

TS_GLOBAL void empty_kernel_impl() {}

TS_GLOBAL void TS_LAUNCH_BOUNDS(kBlock) scale_bias_kernel(float* TS_RESTRICT x, uint64_t n, float scale, float bias) {
  for (uint64_t i = ts_global_x(); i < n; i += ts_grid_stride_x()) x[i] = x[i] * scale + bias;
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(kBlock)
    roundtrip_kernel(const float* TS_RESTRICT in, float* TS_RESTRICT oh, float* TS_RESTRICT ob, uint64_t n) {
  for (uint64_t i = ts_global_x(); i < n; i += ts_grid_stride_x()) {
    const ts_half h = ts_float_to_half(in[i]);
    const ts_bf16 b = ts_float_to_bf16(in[i]);
    oh[i] = ts_half_to_float(h);
    ob[i] = ts_bf16_to_float(b);
  }
}

}  // namespace

Status half_bf16_roundtrip(backend::Stream& stream, const float* in, float* out_half, float* out_bf16, size_t n) {
  return TS_LAUNCH(roundtrip_kernel, dim3(grid_for(n)), dim3(kBlock), 0, stream, in, out_half, out_bf16,
                   static_cast<uint64_t>(n));
}

Status vector_add(backend::Stream& stream, const float* a, const float* b, float* c, size_t n) {
  return TS_LAUNCH(vector_add_kernel, dim3(grid_for(n)), dim3(kBlock), 0, stream, a, b, c, static_cast<uint64_t>(n));
}

Status fill_ramp(backend::Stream& stream, float* dst, size_t n, float value, float step) {
  return TS_LAUNCH(fill_ramp_kernel, dim3(grid_for(n)), dim3(kBlock), 0, stream, dst, static_cast<uint64_t>(n),
                   value, step);
}

uint32_t read_bandwidth_blocks(const backend::DeviceInfo& info) {
  // Enough resident blocks to saturate memory: 32 per CU.
  const int cus = info.compute_units > 0 ? info.compute_units : 16;
  return static_cast<uint32_t>(cus) * 32u;
}

Status read_sum(backend::Stream& stream, const float* src, size_t n, float* partials, uint32_t blocks) {
  if (n % 4 != 0) return invalid_argument("read_sum: n=%zu is not a multiple of 4", n);
  if (blocks == 0) return invalid_argument("read_sum: zero blocks");
  return TS_LAUNCH(read_sum_kernel, dim3(blocks), dim3(kBlock), 0, stream, reinterpret_cast<const float4*>(src),
                   static_cast<uint64_t>(n / 4), partials);
}

Status empty_kernel(backend::Stream& stream) {
  return TS_LAUNCH(empty_kernel_impl, dim3(1), dim3(32), 0, stream);
}

Status scale_bias(backend::Stream& stream, float* x, size_t n, float scale, float bias) {
  return TS_LAUNCH(scale_bias_kernel, dim3(grid_for(n)), dim3(kBlock), 0, stream, x, static_cast<uint64_t>(n), scale,
                   bias);
}

}  // namespace kernels
}  // namespace ts
