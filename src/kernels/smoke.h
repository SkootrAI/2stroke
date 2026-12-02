// Small kernels used to check that a device works and to measure it: vector add, fill, a
// streaming read for bandwidth, and an empty kernel for launch overhead. Launchers are callable
// from plain C++; they queue work on `stream` and return the launch status.
#pragma once

#include <cstddef>
#include <cstdint>

#include "backend/backend.h"

namespace ts {
namespace kernels {

// c[i] = a[i] + b[i] for i < n. Device pointers.
Status vector_add(backend::Stream& stream, const float* a, const float* b, float* c, size_t n);

// dst[i] = value + i * step (as float), i < n. Used to fill buffers on the device without host traffic.
Status fill_ramp(backend::Stream& stream, float* dst, size_t n, float value, float step);

// Reads n floats with 16-byte loads and writes one partial sum per block into partials
// (which must hold read_bandwidth_blocks() floats). n must be a multiple of 4.
uint32_t read_bandwidth_blocks(const backend::DeviceInfo& info);
Status read_sum(backend::Stream& stream, const float* src, size_t n, float* partials, uint32_t blocks);

// An empty kernel with one block of 32 threads.
Status empty_kernel(backend::Stream& stream);

// x[i] = x[i] * scale + bias for i < n (used to test graph replay with several nodes).
Status scale_bias(backend::Stream& stream, float* x, size_t n, float scale, float bias);

// out_half[i] = float(half(in[i])), out_bf16[i] = float(bf16(in[i])): checks the portable
// half/bfloat16 types and conversions of device_compat.h on each device.
Status half_bf16_roundtrip(backend::Stream& stream, const float* in, float* out_half, float* out_bf16, size_t n);

}  // namespace kernels
}  // namespace ts
