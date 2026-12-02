// CPU reference of the vision tower and projector, with the model description's rounding points:
// every tensor the reference holds in bf16 is rounded to bf16 here at the same place. Matmuls
// accumulate in fp32 (src/ref/gemm.h). Attention: fp32 scores, fp32 softmax and fp32 P·V, output
// rounded to bf16 (the golden run used a fused attention backend whose internal rounding is not
// specified). For tests and parity work, not for serving.
#pragma once

#include <cstdint>
#include <vector>

#include "vision/preprocess.h"
#include "weights/file.h"
#include "weights/vision_weights.h"

namespace ts {
namespace vision {

struct RefTowerOptions {
  int layers = kVisLayers;  // run only the first `layers` encoder layers (tests)
  // Parity experiments (defaults = the reference / our GPU path):
  bool rope_height_first = false;  // reference: width frequencies first
  bool round_scores_bf16 = false;  // eager-path rounding: q k^T and the 0.125 scale in bf16
  bool round_probs_bf16 = false;   // softmax output rounded to bf16 before P V
};

// pixel_values: float32 [R*C][40][40][3] (preprocess.h). Returns the encoder output, [1 + 4RC][1024]
// as floats holding bf16 values (row 0 = CLS), like image.vision_out.npy.
std::vector<float> ref_vision_tower(const weights::WeightFile& file, const weights::VisionTensors& v,
                                    const std::vector<float>& pixel_values, const Grid& grid,
                                    const RefTowerOptions& options = RefTowerOptions());

// vision_out [1 + 4RC][1024] -> projector rows [RC][2304] (bf16 values as floats).
std::vector<float> ref_projector(const weights::WeightFile& file, const weights::VisionTensors& v,
                                 const std::vector<float>& vision_out, const Grid& grid);

}  // namespace vision
}  // namespace ts
