// Device helpers of the linear blocks: BF16 and FP32 elements, the per-row error word, constant shapes.
// Include from .hip files only, after backend/device_compat.h.
#pragma once

#include <cstdint>

#include "backend/device_compat.h"
#include "blocks/rows.h"
#include "kernels/dense/dense.h"
#include "core/device_error.h"

namespace ts {
namespace blocks {
namespace dev {

// Clang vector types: arrays of them stay in registers (the runtime's uint4 is a struct with unions).
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

using DType = kernels::dense::DType;

TS_DEVICE float from_bf16(uint32_t bits16) { return __uint_as_float(bits16 << 16); }

// Round to nearest even; NaN stays NaN.
TS_DEVICE uint32_t to_bf16(float f) {
  uint32_t x = __float_as_uint(f);
  if ((x & 0x7fffffffu) > 0x7f800000u) return (x >> 16) | 0x40u;
  x += 0x7fffu + ((x >> 16) & 1u);
  return x >> 16;
}

TS_DEVICE float load_elem(DType t, const void* base, size_t i) {
  return t == DType::kF32 ? static_cast<const float*>(base)[i] : from_bf16(static_cast<const uint16_t*>(base)[i]);
}

TS_DEVICE void store_elem(DType t, void* base, size_t i, float v) {
  if (t == DType::kF32)
    static_cast<float*>(base)[i] = v;
  else
    static_cast<uint16_t*>(base)[i] = static_cast<uint16_t>(to_bf16(v));
}

// x[i] * sigmoid(x[i]), with the same float steps as the decode kernel of kernels/dense.
TS_DEVICE float silu(float v) { return v * (1.0f / (1.0f + expf(-v))); }

// The slot of token row t, or -1 when the row is not live. Without row arrays every row is live and has no slot (-2).
TS_DEVICE int live_seq(const RowErrors& r, int t) {
  if (!r.tok_row) return -2;
  const int b = r.tok_row[t];
  if (b < 0) return -1;
  const int s = r.row_seq[b];
  return s >= 0 && s < r.max_seqs ? s : -1;
}

TS_DEVICE void set_error(const RowErrors& r, int seq, uint32_t bits) {
  if (seq >= 0 && r.error) atomicOr(r.error + seq, bits);
}

// Shapes as run-time values. A compiled shape class has an apply() that overwrites the size members of the parameters
// with constants (the 2 % gate compares the two builds of the same source).
struct RuntimeShape {
  template <class P>
  static TS_DEVICE void apply(P&) {}
};

}  // namespace dev
}  // namespace blocks
}  // namespace ts
