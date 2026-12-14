// Qwen4 MoE hybrid family recipe (GDN + Full Attention + 4-stream Gated Residual + PLE N-gram + Sparse MoE).
#pragma once

#include <cstring>

#include "family/family.h"
#include "family/qwen3_blocks.h"

namespace ts {
namespace family {

// FP8 linears use FP32 row scales on device, including when the source stores BF16.
enum class Qwen4Fp8Scale { kInvalid, kScalar, kRow, kBlock128 };

inline Qwen4Fp8Scale qwen4_fp8_scale(const weights::StTensor& s, int n, int k) {
  using weights::StDType;
  if (!s.data || n <= 0 || k <= 0 || (s.dtype != StDType::kF32 && s.dtype != StDType::kBF16))
    return Qwen4Fp8Scale::kInvalid;
  if (s.shape.size() == 2 && (s.shape[1] > 1 || (s.shape[0] > 1 && s.shape[0] != n))) {
    const int64_t rows = (n - 1) / 128 + 1, cols = (k - 1) / 128 + 1;
    if (s.dtype != StDType::kF32 || s.shape[0] != rows || s.shape[1] != cols ||
        s.nbytes != static_cast<uint64_t>(rows * cols) * sizeof(float))
      return Qwen4Fp8Scale::kInvalid;
    return Qwen4Fp8Scale::kBlock128;
  }
  // Accept [n], [n, 1] and equivalent singleton tails, or one scalar per matrix.
  const bool row = !s.shape.empty() && s.shape[0] == n;
  for (size_t i = row ? 1 : 0; i < s.shape.size(); ++i)
    if (s.shape[i] != 1) return Qwen4Fp8Scale::kInvalid;
  const size_t elem = s.dtype == StDType::kF32 ? sizeof(float) : sizeof(uint16_t);
  if (s.nbytes != (row ? n : 1) * elem) return Qwen4Fp8Scale::kInvalid;
  return row ? Qwen4Fp8Scale::kRow : Qwen4Fp8Scale::kScalar;
}

inline void qwen4_expand_bf16_scales(const uint8_t* src, uint8_t* dst, size_t rows) {
  for (size_t i = 0; i < rows; ++i) {
    uint16_t b;
    std::memcpy(&b, src + 2 * i, sizeof(b));
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    std::memcpy(dst + 4 * i, &bits, sizeof(bits));
  }
}

Family qwen4_moe_family(Qwen3BlockOptions options);

}  // namespace family
}  // namespace ts
