// Clean-room Gemma 4 Vision Transformer encoder (27-layer bidirectional ViT + 2D RoPE + 3x3 pooler + projector).
#pragma once

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "backend/backend.h"
#include "core/status.h"
#include "vision/image.h"
#include "weights/hf_folder.h"

namespace ts {
namespace blocks {

// Aspect-preserving grid for Gemma 4 ViT (patch_size=16, pooling_kernel_size=3 -> factor=48).
// Returns (grid_h, grid_w) in 16x16 patches (both multiples of 3); output soft token count is (grid_h/3)*(grid_w/3).
inline std::pair<int, int> gemma4_vision_grid(uint32_t width, uint32_t height, int max_soft_tokens = 280) {
  constexpr int kFactor = 48;  // 16 * 3
  const double max_px = static_cast<double>(std::max(1, max_soft_tokens)) * kFactor * kFactor;
  double w = std::max(1.0, static_cast<double>(width));
  double h = std::max(1.0, static_cast<double>(height));
  int h_bar = std::max(kFactor, static_cast<int>(std::llround(h / kFactor)) * kFactor);
  int w_bar = std::max(kFactor, static_cast<int>(std::llround(w / kFactor)) * kFactor);
  if (static_cast<double>(h_bar) * w_bar > max_px) {
    const double beta = std::sqrt((h * w) / max_px);
    h_bar = std::max(kFactor, static_cast<int>(std::floor(h / beta / kFactor)) * kFactor);
    w_bar = std::max(kFactor, static_cast<int>(std::floor(w / beta / kFactor)) * kFactor);
  }
  while ((h_bar / kFactor) * (w_bar / kFactor) > max_soft_tokens) {
    if (h_bar >= w_bar && h_bar > kFactor) h_bar -= kFactor;
    else if (w_bar > kFactor) w_bar -= kFactor;
    else break;
  }
  return {h_bar / 16, w_bar / 16};
}

inline int gemma4_vision_token_count(uint32_t width, uint32_t height, int max_soft_tokens = 280) {
  const auto g = gemma4_vision_grid(width, height, max_soft_tokens);
  return (g.first / 3) * (g.second / 3);
}

class Gemma4VisionEncoder {
 public:
  ~Gemma4VisionEncoder();
  Gemma4VisionEncoder(const Gemma4VisionEncoder&) = delete;
  Gemma4VisionEncoder& operator=(const Gemma4VisionEncoder&) = delete;

  static Result<std::unique_ptr<Gemma4VisionEncoder>> create(backend::Device& device,
                                                             const weights::TensorList& tensors,
                                                             int max_soft_tokens = 280);

  int out_dim() const;
  int max_soft_tokens() const;

  // Encodes one RGB image into [M][out_dim] BF16 rows (appended to *rows) and outputs (grid_h/3, grid_w/3).
  Status encode(const vision::Image& image, std::vector<uint16_t>* rows, int* merged_h, int* merged_w);

 private:
  struct Impl;
  explicit Gemma4VisionEncoder(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace blocks
}  // namespace ts
