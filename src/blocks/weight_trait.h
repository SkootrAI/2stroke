// Compile-time WeightTrait<MatrixFormat, StorageLayout> and FusionOp capability layer.
// Allows model families to declare desired fusions without hardcoding format guards,
// and lets shared GEMV / megakernel templates specialize on precision with zero runtime overhead.
#pragma once

#include <cstdint>

#include "blocks/matrix.h"
#if defined(TS_DEVICE_HIP) || defined(TS_DEVICE_CUDA)
#include "blocks/weight_unpack.h"
#endif

namespace ts {
namespace blocks {

enum class StorageLayout : int {
  kRowMajor = 0,
  kSplitQ8 = 1,
  kT16 = 2,
  kTrellis = 3,
};

enum class FusionOp : uint32_t {
  kNone = 0u,
  kGemv = 1u << 0,
  kSwiglu = 1u << 1,
  kHcPackedMix = 1u << 2,
  kOutHcInjectRmsnorm = 1u << 3,
  kOutHcInjectMix = 1u << 4,
  kSharedGateRouterDown = 1u << 5,
  kSharedGateRouter = 1u << 6,
  kRouterDown = 1u << 7,
  kGdnProj = 1u << 8,
  kBf16PairedGemv = 1u << 9,
  kHcSiluUpMix = 1u << 10,
  kHcUpMixPrefill = 1u << 11,
  kB4CooperativeVerify = 1u << 12,
  kRmsnormLinear = 1u << 13,
};

constexpr uint32_t operator|(FusionOp a, FusionOp b) {
  return static_cast<uint32_t>(a) | static_cast<uint32_t>(b);
}
constexpr uint32_t operator|(uint32_t a, FusionOp b) { return a | static_cast<uint32_t>(b); }
constexpr bool has_fusion(uint32_t mask, FusionOp op) { return (mask & static_cast<uint32_t>(op)) != 0u; }

template <MatrixFormat F, StorageLayout L = StorageLayout::kRowMajor>
struct WeightTrait {
  static constexpr MatrixFormat kFormat = F;
  static constexpr StorageLayout kLayout = L;
  static constexpr int kBlockK = 1;
  static constexpr bool kHasPerBlockScale = false;
  static constexpr float kFinalScaleFactor = 1.0f;
  static constexpr uint32_t kSupportsMask = 0u;

  static constexpr bool supports(FusionOp op) { return has_fusion(kSupportsMask, op); }
};

template <>
struct WeightTrait<MatrixFormat::kBF16, StorageLayout::kRowMajor> {
  static constexpr MatrixFormat kFormat = MatrixFormat::kBF16;
  static constexpr StorageLayout kLayout = StorageLayout::kRowMajor;
  static constexpr int kBlockK = 1;
  static constexpr bool kHasPerBlockScale = false;
  static constexpr float kFinalScaleFactor = 1.0f;
  static constexpr uint32_t kSupportsMask =
      FusionOp::kGemv | FusionOp::kSwiglu | FusionOp::kHcSiluUpMix | FusionOp::kRmsnormLinear;

  static constexpr bool supports(FusionOp op) { return has_fusion(kSupportsMask, op); }
};

template <>
struct WeightTrait<MatrixFormat::kFP8, StorageLayout::kRowMajor> {
  static constexpr MatrixFormat kFormat = MatrixFormat::kFP8;
  static constexpr StorageLayout kLayout = StorageLayout::kRowMajor;
  static constexpr int kBlockK = 0;  // per-row or per-segment FP32 scale
  static constexpr bool kHasPerBlockScale = false;
  static constexpr float kFinalScaleFactor = 256.0f;
  static constexpr uint32_t kSupportsMask =
      FusionOp::kGemv | FusionOp::kSwiglu | FusionOp::kHcPackedMix | FusionOp::kOutHcInjectRmsnorm |
      FusionOp::kOutHcInjectMix | FusionOp::kSharedGateRouterDown | FusionOp::kSharedGateRouter |
      FusionOp::kRouterDown | FusionOp::kGdnProj | FusionOp::kBf16PairedGemv | FusionOp::kHcSiluUpMix |
      FusionOp::kHcUpMixPrefill | FusionOp::kB4CooperativeVerify | FusionOp::kRmsnormLinear;

  static constexpr bool supports(FusionOp op) { return has_fusion(kSupportsMask, op); }

#if defined(TS_DEVICE_HIP) || defined(TS_DEVICE_CUDA)
  TS_DEVICE static void unpack4(uint32_t w4, unpack::half2_t* h0, unpack::half2_t* h1) {
    unpack::e4m3x4_to_h2(w4, h0, h1);
  }
  TS_DEVICE static float block_scale(const uint16_t*, int) { return 1.0f; }
#endif
};

template <>
struct WeightTrait<MatrixFormat::kQ8_0, StorageLayout::kSplitQ8> {
  static constexpr MatrixFormat kFormat = MatrixFormat::kQ8_0;
  static constexpr StorageLayout kLayout = StorageLayout::kSplitQ8;
  static constexpr int kBlockK = 32;
  static constexpr bool kHasPerBlockScale = true;
  static constexpr float kFinalScaleFactor = 1.0f;
  static constexpr uint32_t kSupportsMask =
      FusionOp::kGemv | FusionOp::kSwiglu | FusionOp::kHcPackedMix | FusionOp::kOutHcInjectRmsnorm |
      FusionOp::kOutHcInjectMix | FusionOp::kSharedGateRouterDown | FusionOp::kSharedGateRouter |
      FusionOp::kRouterDown | FusionOp::kGdnProj | FusionOp::kBf16PairedGemv | FusionOp::kHcSiluUpMix |
      FusionOp::kHcUpMixPrefill | FusionOp::kB4CooperativeVerify | FusionOp::kRmsnormLinear;

  static constexpr bool supports(FusionOp op) { return has_fusion(kSupportsMask, op); }

#if defined(TS_DEVICE_HIP) || defined(TS_DEVICE_CUDA)
  TS_DEVICE static void unpack4(uint32_t w4, unpack::half2_t* h0, unpack::half2_t* h1) {
    unpack::i8x4_to_h2(w4, h0, h1);
  }
  TS_DEVICE static float block_scale(const uint16_t* sc_row, int vec16_idx) {
    return unpack::q8_scale_f32(sc_row, vec16_idx);
  }
#endif
};

template <>
struct WeightTrait<MatrixFormat::kNVFP4, StorageLayout::kT16> {
  static constexpr MatrixFormat kFormat = MatrixFormat::kNVFP4;
  static constexpr StorageLayout kLayout = StorageLayout::kT16;
  static constexpr int kBlockK = 16;
  static constexpr bool kHasPerBlockScale = true;
  static constexpr float kFinalScaleFactor = 1.0f;
  static constexpr uint32_t kSupportsMask = FusionOp::kGemv | FusionOp::kSwiglu;

  static constexpr bool supports(FusionOp op) { return has_fusion(kSupportsMask, op); }
};

template <>
struct WeightTrait<MatrixFormat::kOctane, StorageLayout::kTrellis> {
  static constexpr MatrixFormat kFormat = MatrixFormat::kOctane;
  static constexpr StorageLayout kLayout = StorageLayout::kTrellis;
  static constexpr int kBlockK = 16;
  static constexpr bool kHasPerBlockScale = true;
  static constexpr float kFinalScaleFactor = 1.0f;
  static constexpr uint32_t kSupportsMask = FusionOp::kGemv | FusionOp::kSwiglu;

  static constexpr bool supports(FusionOp op) { return has_fusion(kSupportsMask, op); }
};

// Runtime capability query for host-side dispatchers (maps MatrixDesc -> WeightTrait mask).
inline bool matrix_supports_fusion(const MatrixDesc& m, FusionOp op) {
  switch (m.format) {
    case MatrixFormat::kBF16:
      return WeightTrait<MatrixFormat::kBF16, StorageLayout::kRowMajor>::supports(op);
    case MatrixFormat::kFP8:
      return WeightTrait<MatrixFormat::kFP8, StorageLayout::kRowMajor>::supports(op);
    case MatrixFormat::kQ8_0:
      if (m.scales != nullptr) {
        return WeightTrait<MatrixFormat::kQ8_0, StorageLayout::kSplitQ8>::supports(op);
      }
      return op == FusionOp::kGemv || op == FusionOp::kSwiglu;
    case MatrixFormat::kNVFP4:
      return WeightTrait<MatrixFormat::kNVFP4, StorageLayout::kT16>::supports(op);
    case MatrixFormat::kOctane:
      return WeightTrait<MatrixFormat::kOctane, StorageLayout::kTrellis>::supports(op);
  }
  return false;
}

}  // namespace blocks
}  // namespace ts
