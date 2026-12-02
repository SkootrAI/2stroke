// Family "qwen3": the plain Qwen3 text models. 8B and 0.6B are the same code with other numbers.
#pragma once

#include <functional>

#include "family/family.h"
#include "family/recipe.h"

namespace ts {
namespace family {

struct Qwen3Dense {
  ModelSpec spec;
  ServeSpec serve;
  DenseManifest manifest;
};

// Reads the detected model: config values, formats, shapes. No weight data, no device.
Result<Qwen3Dense> qwen3_dense(const weights::HfModel& model, const CreateOptions& options);

// The device code: uploads the manifest's tensors and makes the blocks. It sets forward, sampler and ops;
// the family checks their shape and state against the recipe and fills the rest of the LmModel.
using MakeBlocks = std::function<Result<lm::LmModel>(backend::Device& device, const OpenModel& model, const Qwen3Dense& recipe)>;
Family qwen3_dense_family(MakeBlocks make_blocks);

}  // namespace family
}  // namespace ts
