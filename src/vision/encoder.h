// The vision encoder on one device: decoded RGB images -> the LM image rows (bf16 [R*C][2304]) that
// model::Model::prefill takes as PrefillOptions::image_features.
//
//   auto enc = vision::Encoder::create(device, weight_file, {});     // before model::Model::create (VRAM)
//   std::vector<uint16_t> rows;
//   TS_RETURN_IF_ERROR(vision::image_features_for_prompt(**enc, request.prompt, request.images, &rows));
//   prefill_options.image_features = std::move(rows);
//
// Each image is encoded on its own (attention never crosses images). All device memory
// (the 637 MB of vision weights, about 18 KB of activations per vision token for the largest allowed
// image, two pinned staging buffers) is allocated by create(); encode() allocates nothing on the device.
// Model::create sizes its KV pool from the free memory by default, so create the encoder first.
//
// Thread safety: one Encoder serves one caller at a time (it owns one stream and one set of buffers).
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "backend/backend.h"
#include "core/status.h"
#include "vision/image.h"
#include "vision/preprocess.h"
#include "weights/file.h"

namespace ts {
namespace vision {

struct EncoderOptions {
  // Largest image accepted, in LM tokens (R * C = ceil(H/40) * ceil(W/40)). Sizes the activation buffers
  // (vision sequence 1 + 4 * tokens). 4096 tokens is e.g. 2560 x 1600 px; an image above it is rejected
  // with kResourceExhausted (the reference has no cap).
  int max_image_tokens = 4096;
  // Upload piece size for the weights (two pinned staging buffers of this size, freed after create()).
  size_t upload_piece_bytes = 32u << 20;
};

struct EncodeTiming {
  double upload_ms = 0;     // host copy into the pinned buffer + transfer
  double tower_ms = 0;      // patches, embeddings, 23 encoder layers (device time)
  double projector_ms = 0;  // merge + proj_in + GELU + proj_out (device time)
  double download_ms = 0;   // rows back to the host
  double total_ms = 0;      // wall time of encode()
};

class Encoder {
 public:
  ~Encoder();
  Encoder(const Encoder&) = delete;
  Encoder& operator=(const Encoder&) = delete;

  // Binds the 422 vision tensors of `file` (fails if the file was converted with --no-vision) and uploads
  // them to `device`.
  static Result<std::unique_ptr<Encoder>> create(backend::Device& device, const weights::WeightFile& file,
                                                 const EncoderOptions& options = EncoderOptions());

  const EncoderOptions& options() const { return opt_; }
  // LM placeholder tokens of an image (R * C); the same count as text::image_token_count.
  static int image_tokens(const Image& image) { return image_grid(image.width, image.height).tokens(); }
  // kInvalidArgument for an empty / inconsistent image, kResourceExhausted above max_image_tokens.
  Status check(const Image& image) const;

  // One image -> rows [R*C][2304] bf16 bits, in placeholder order (appended to *rows).
  Status encode(const Image& image, std::vector<uint16_t>* rows, EncodeTiming* timing = nullptr);

  // For tests and parity work: the encoder output after `layers` layers (0..23), [1 + 4RC][1024] bf16,
  // and optionally the projector rows of the full tower.
  Status encode_debug(const Image& image, int layers, std::vector<uint16_t>* vision_out,
                      std::vector<uint16_t>* rows = nullptr);

  // Device bytes held (weights + activations).
  size_t device_bytes() const;

 private:
  struct Impl;
  explicit Encoder(std::unique_ptr<Impl> impl, const EncoderOptions& options);
  Status run(const Image& image, int layers, bool project, EncodeTiming* timing);

  std::unique_ptr<Impl> impl_;
  EncoderOptions opt_;
};

// The image rows of one request: checks that the placeholder runs (id 200054) of `prompt` match `images`
// (the k-th run has image_tokens(images[k]) ids; the run count equals the image count, or, if runs touch,
// the total placeholder count equals the total token count), then encodes every image in order and returns
// the rows concatenated (Σ tokens x 2304 bf16), ready for PrefillOptions::image_features.
// Errors: kInvalidArgument on a mismatch, or the encoder's error.
Status image_features_for_prompt(Encoder& encoder, const std::vector<int32_t>& prompt, const std::vector<Image>& images,
                                 std::vector<uint16_t>* rows, std::vector<EncodeTiming>* timings = nullptr);

// The placeholder-run check alone (host only).
Status check_placeholder_runs(const std::vector<int32_t>& prompt, const std::vector<int>& image_tokens);

}  // namespace vision
}  // namespace ts
