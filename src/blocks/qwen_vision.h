// Clean-room Qwen3.5 / Qwen3.8 Vision Transformer encoder (BF16 ViT + 2D RoPE + 2x2 spatial merger).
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

// Smart-resize grid for Qwen3.5/3.8 ViT (patch_size=16, spatial_merge_size=2 -> factor=32).
// Returns (grid_h, grid_w) in 16x16 patches (both even); merged LM token count is (grid_h/2)*(grid_w/2).
std::pair<int, int> qwen_vision_grid(uint32_t width, uint32_t height, int max_image_tokens = 1024);

inline int qwen_vision_token_count(uint32_t width, uint32_t height, int max_image_tokens = 1024) {
  const auto g = qwen_vision_grid(width, height, max_image_tokens);
  return (g.first / 2) * (g.second / 2);
}

class QwenVisionEncoder {
 public:
  ~QwenVisionEncoder();
  QwenVisionEncoder(const QwenVisionEncoder&) = delete;
  QwenVisionEncoder& operator=(const QwenVisionEncoder&) = delete;

  static Result<std::unique_ptr<QwenVisionEncoder>> create(backend::Device& device, const weights::TensorList& tensors,
                                                           int max_image_tokens = 1024);

  int out_dim() const;
  int max_image_tokens() const;

  // Encodes one RGB image into [N_lm][out_dim] BF16 rows (appended to *rows),
  // and outputs the merged grid dimensions (grid_h/2, grid_w/2) for 3-axis M-RoPE.
  Status encode(const vision::Image& image, std::vector<uint16_t>* rows, int* merged_h, int* merged_w);

 private:
  struct Impl;
  explicit QwenVisionEncoder(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace blocks
}  // namespace ts
