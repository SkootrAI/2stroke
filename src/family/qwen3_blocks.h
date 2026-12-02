// Device code of the plain Qwen3 family from the shared blocks: uploads the weights and makes the model from the recipe.
#pragma once

#include "family/qwen3_dense.h"
#include "lm/attention.h"
#include "lm/dense_forward.h"
#include "lm/upload.h"

namespace ts {
namespace family {

struct Qwen3BlockOptions {
  lm::MakeAttention attention;  // null: refused before anything is loaded
  lm::UploadOptions upload;
  bool stack_qkv = true;        // q, k and v as one launch where they follow each other in the image
  bool all_logits = false;      // logits for every embedding row, not only for ids that can be sampled (comparisons)
};

// What goes to the device. A BF16 model's plan is as it was. With NVFP4: its matrices' codes and block scales, where q, k and v follow
// each other (one launch), and the BF16 tensors; the F32 scales stay on the host, where the launches take them, and the scales that a
// weights-only model does not use (activations, KV) are left out.
Result<weights::TensorPlan> qwen3_device_plan(const Qwen3Dense& recipe, const weights::TensorPlan& plan);
// The kernels' layout of NVFP4 codes and scales (blocks/nvfp4_format.h), for the upload.
lm::LayoutFn qwen3_layout(const Qwen3Dense& recipe);

// The recipe as the walker's values over an image of qwen3_device_plan() at `base` (a device address; nullptr in tests of the values alone).
Result<lm::DenseModel> qwen3_model(const Qwen3Dense& recipe, const weights::TensorPlan& plan, const uint8_t* base,
                                   const Qwen3BlockOptions& options);

MakeBlocks qwen3_blocks(Qwen3BlockOptions options);

}  // namespace family
}  // namespace ts
