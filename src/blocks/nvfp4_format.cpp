#include "blocks/nvfp4_format.h"

#include <cmath>
#include <cstring>
#include <limits>

namespace ts {
namespace blocks {
namespace nvfp4 {

float e2m1(uint32_t code) {
  static const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const float m = mag[code & 7u];
  return (code & 8u) ? -m : m;
}

float e4m3(uint32_t byte) {
  const uint32_t e = (byte >> 3) & 15u, m = byte & 7u;
  if (e == 15 && m == 7) return std::numeric_limits<float>::quiet_NaN();
  const float v = e == 0 ? std::ldexp(static_cast<float>(m), -9) : std::ldexp(1.0f + static_cast<float>(m) / 8.0f, static_cast<int>(e) - 7);
  return (byte & 0x80u) ? -v : v;
}

Status check_shape(int n, int k, const char* what) {
  if (n <= 0 || k <= 0 || n % 16 != 0 || k % 64 != 0)
    return invalid_argument("%s: an nvfp4 matrix needs outputs in multiples of 16 and inputs in multiples of 64 (found %d x %d)", what, n, k);
  return Status::ok();
}

Status check_s(float s, const char* what) {
  if (!(s > 0.0f) || !std::isfinite(s)) return invalid_argument("%s: weight_scale_2 %g is not a positive finite number", what, static_cast<double>(s));
  return Status::ok();
}

Status check_scales(const uint8_t* scales, size_t count, const char* what) {
  for (size_t i = 0; i < count; ++i) {
    if ((scales[i] & 0x7fu) == 0x7fu) return invalid_argument("%s: block scale %zu is the NaN code 0x%02x", what, i, scales[i]);
    if (scales[i] & 0x80u) return invalid_argument("%s: block scale %zu is negative (0x%02x)", what, i, scales[i]);
  }
  return Status::ok();
}

namespace {
// A row-major plane of `row` bytes a row, and tiles of 16 rows x `unit` bytes.
void pack(const uint8_t* src, size_t row, size_t unit, int row0, int rows, uint8_t* dst) {
  for (int r = 0; r < rows; ++r) {
    uint8_t* band = dst + static_cast<size_t>((row0 + r) / 16) * 16 * row + static_cast<size_t>((row0 + r) % 16) * unit;
    for (size_t c = 0; c < row / unit; ++c) std::memcpy(band + c * 16 * unit, src + static_cast<size_t>(r) * row + c * unit, unit);
  }
}
void unpack(const uint8_t* src, size_t row, size_t unit, int row0, int rows, uint8_t* dst) {
  for (int r = 0; r < rows; ++r) {
    const uint8_t* band = src + static_cast<size_t>((row0 + r) / 16) * 16 * row + static_cast<size_t>((row0 + r) % 16) * unit;
    for (size_t c = 0; c < row / unit; ++c) std::memcpy(dst + static_cast<size_t>(r) * row + c * unit, band + c * 16 * unit, unit);
  }
}
}  // namespace

void pack_codes(const uint8_t* src, int k, int row0, int rows, uint8_t* dst) { pack(src, static_cast<size_t>(k) / 2, 16, row0, rows, dst); }
void pack_scales(const uint8_t* src, int k, int row0, int rows, uint8_t* dst) { pack(src, static_cast<size_t>(k) / 16, 4, row0, rows, dst); }
void unpack_codes(const uint8_t* t16, int k, int row0, int rows, uint8_t* dst) { unpack(t16, static_cast<size_t>(k) / 2, 16, row0, rows, dst); }
void unpack_scales(const uint8_t* t16, int k, int row0, int rows, uint8_t* dst) { unpack(t16, static_cast<size_t>(k) / 16, 4, row0, rows, dst); }

void decode_row(const uint8_t* codes, const uint8_t* scales, int k, float s, float* out) {
  for (int i = 0; i < k; ++i) out[i] = (e2m1(code_at(codes, static_cast<size_t>(i))) * e4m3(scales[i / 16])) * s;
}

}  // namespace nvfp4
}  // namespace blocks
}  // namespace ts
