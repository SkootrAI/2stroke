// Clean-room Pixtral-style Vision Transformer encoder (30-layer bidirectional ViT + 2D RoPE + 2x2 merger + adapter).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "backend/backend.h"
#include "core/status.h"
#include "vision/image.h"
#include "weights/hf_folder.h"

namespace ts {
namespace blocks {

struct PixtralVisionConfig {
  int hidden_size = 2048;
  int intermediate_size = 6144;
  int num_layers = 30;
  int num_heads = 16;
  int patch_size = 14;
  int max_image_size = 1540;
  int spatial_merge_size = 2;
  float rope_theta = 10000.0f;
  float norm_eps = 1e-5f;
  int out_dim = 3072;  // overwritten dynamically from vision_language_adapter.w_out.weight shape [out_dim, out_dim]
};

struct PixtralVisionGrid {
  int h_tok = 0;
  int w_tok = 0;
  int h_patches = 0;
  int w_patches = 0;
  int new_h = 0;
  int new_w = 0;

  int num_tokens() const { return h_tok * w_tok; }
};

// Computes the resized image dimensions, patch grid, and merged token grid for Pixtral-style ViT.
// Inline so host code, Metal, HIP, and CUDA targets share the exact same grid computation.
inline PixtralVisionGrid pixtral_vision_grid(int width, int height, int patch_size = 14, int max_image_size = 1540,
                                             int spatial_merge_size = 2) {
  const int w = std::max(1, width);
  const int h = std::max(1, height);
  const int ps = std::max(1, patch_size);
  const int max_sz = std::max(1, max_image_size);
  const int merge = std::max(1, spatial_merge_size);

  const double r = std::max(static_cast<double>(w) / static_cast<double>(max_sz),
                            static_cast<double>(h) / static_cast<double>(max_sz));
  int w_prime = w;
  int h_prime = h;
  if (r > 1.0) {
    w_prime = std::max(static_cast<int>(std::llround(static_cast<double>(w) / r)), 1);
    h_prime = std::max(static_cast<int>(std::llround(static_cast<double>(h) / r)), 1);
  }

  const int p_eff = ps * merge;
  const int w_tok = (w_prime - 1) / p_eff + 1;
  const int h_tok = (h_prime - 1) / p_eff + 1;
  const int new_w = w_tok * p_eff;
  const int new_h = h_tok * p_eff;
  const int w_patches = w_tok * merge;
  const int h_patches = h_tok * merge;
  return PixtralVisionGrid{h_tok, w_tok, h_patches, w_patches, new_h, new_w};
}

class PixtralVisionEncoder {
 public:
  ~PixtralVisionEncoder();
  PixtralVisionEncoder(const PixtralVisionEncoder&) = delete;
  PixtralVisionEncoder& operator=(const PixtralVisionEncoder&) = delete;

  static Result<std::unique_ptr<PixtralVisionEncoder>> create(backend::Device& device, backend::Stream& stream,
                                                              const weights::TensorList& tensors,
                                                              const PixtralVisionConfig& cfg = {});

  const PixtralVisionConfig& config() const;
  int out_dim() const;

  // Encodes one row-major RGB8 image (width * height * 3 bytes) into [h_tok * w_tok, out_dim] BF16 values
  // written to *out_bf16, and outputs (h_tok, w_tok) via out_h_tok / out_w_tok if non-null.
  Status encode(backend::Stream& stream, const uint8_t* rgb, int width, int height, std::vector<uint16_t>* out_bf16,
                int* out_h_tok, int* out_w_tok);

  // Convenience overload accepting vision::Image.
  Status encode(backend::Stream& stream, const vision::Image& image, std::vector<uint16_t>* out_bf16, int* out_h_tok,
                int* out_w_tok) {
    if (!image.valid()) return invalid_argument("pixtral_vision: empty or invalid image");
    return encode(stream, image.rgb.data(), static_cast<int>(image.width), static_cast<int>(image.height), out_bf16,
                  out_h_tok, out_w_tok);
  }

 private:
  struct Impl;
  explicit PixtralVisionEncoder(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace blocks
}  // namespace ts
