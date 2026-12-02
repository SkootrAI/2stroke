// The families of this program with their device code.
#pragma once

#include <vector>

#include "family/qwen3_blocks.h"

namespace ts {
namespace family {

// The attention of the shared blocks.
lm::MakeAttention builtin_attention();

std::vector<Family> builtin_families(bool all_logits = false);

}  // namespace family
}  // namespace ts
