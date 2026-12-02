// Gemma 4 family recipe (heterogeneous sliding/global attention, 4-norm GeGLU, BF16 / NVFP4).
#pragma once

#include "family/family.h"
#include "family/qwen3_blocks.h"

namespace ts {
namespace family {

Family gemma4_family(Qwen3BlockOptions options);

}  // namespace family
}  // namespace ts
