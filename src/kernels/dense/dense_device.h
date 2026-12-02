// Device helpers shared by the dense kernels: element loads/stores by dtype and the epilogue.
// Include only from .hip files in this directory.
#pragma once

#include <cstdint>

#include "backend/device_compat.h"
#include "kernels/dense/dense_format.h"

namespace ts {
namespace kernels {
namespace dense {
namespace dev {

TS_DEVICE float bits_to_float(uint32_t b) { return __uint_as_float(b); }
TS_DEVICE float bf16_to_float(uint32_t b16) { return __uint_as_float(b16 << 16); }
TS_DEVICE float half_to_float(uint32_t h16) { return __half2float(__ushort_as_half(static_cast<unsigned short>(h16))); }

// Round to nearest even, same bit procedure as the host float_to_bf16_bits().
TS_DEVICE uint32_t float_to_bf16(float f) {
  uint32_t x = __float_as_uint(f);
  if ((x & 0x7fffffffu) > 0x7f800000u) return (x >> 16) | 0x40u;
  x += 0x7fffu + ((x >> 16) & 1u);
  return x >> 16;
}
TS_DEVICE uint32_t float_to_half(float f) { return __half_as_ushort(__float2half(f)); }

// Four consecutive elements starting at p (aligned to 4 elements) as floats.
template <DType T>
TS_DEVICE void load4(const void* p, float out[4]);
template <>
TS_DEVICE void load4<DType::kF32>(const void* p, float out[4]) {
  const float4 v = *static_cast<const float4*>(p);
  out[0] = v.x;
  out[1] = v.y;
  out[2] = v.z;
  out[3] = v.w;
}
template <>
TS_DEVICE void load4<DType::kF16>(const void* p, float out[4]) {
  const uint2 v = *static_cast<const uint2*>(p);
  out[0] = half_to_float(v.x & 0xffffu);
  out[1] = half_to_float(v.x >> 16);
  out[2] = half_to_float(v.y & 0xffffu);
  out[3] = half_to_float(v.y >> 16);
}
template <>
TS_DEVICE void load4<DType::kBF16>(const void* p, float out[4]) {
  const uint2 v = *static_cast<const uint2*>(p);
  out[0] = bits_to_float(v.x << 16);
  out[1] = bits_to_float(v.x & 0xffff0000u);
  out[2] = bits_to_float(v.y << 16);
  out[3] = bits_to_float(v.y & 0xffff0000u);
}

TS_DEVICE float load_elem(DType t, const void* base, size_t i) {
  switch (t) {
    case DType::kF32: return static_cast<const float*>(base)[i];
    case DType::kF16: return half_to_float(static_cast<const uint16_t*>(base)[i]);
    case DType::kBF16: return bf16_to_float(static_cast<const uint16_t*>(base)[i]);
  }
  return 0.0f;
}

TS_DEVICE void store_elem(DType t, void* base, size_t i, float v) {
  switch (t) {
    case DType::kF32: static_cast<float*>(base)[i] = v; break;
    case DType::kF16: static_cast<uint16_t*>(base)[i] = static_cast<uint16_t>(float_to_half(v)); break;
    case DType::kBF16: static_cast<uint16_t*>(base)[i] = static_cast<uint16_t>(float_to_bf16(v)); break;
  }
}

TS_DEVICE float sigmoidf(float v) { return 1.0f / (1.0f + expf(-v)); }
TS_DEVICE float softcapf(float v, float c) { return c * tanhf(v / c); }

// Epilogue steps 1-5 (dense_format.h); `aux` is the element index b * ld_aux + n.
TS_DEVICE float epilogue(const Epilogue& ep, DType y_type, float acc, float acc_up, size_t aux) {
  float y;
  if (ep.glu != GluKind::kNone) {
    const float g = ep.alpha * acc;
    const float u = ep.alpha * acc_up;
    if (ep.glu == GluKind::kSilu)
      y = g * sigmoidf(g) * u;
    else
      y = softcapf(g, ep.gate_cap) * sigmoidf(g) * softcapf(u, ep.up_cap);
  } else {
    y = ep.alpha * acc;
    if (ep.softcap > 0.0f) y = softcapf(y, ep.softcap);
    if (ep.act == Activation::kSigmoid) y = sigmoidf(y);
    if (ep.act == Activation::kSilu) y = y * sigmoidf(y);
  }
  if (ep.mul) y *= load_elem(y_type, ep.mul, aux);
  if (ep.residual) y += load_elem(y_type, ep.residual, aux);
  return y;
}

}  // namespace dev
}  // namespace dense
}  // namespace kernels
}  // namespace ts
