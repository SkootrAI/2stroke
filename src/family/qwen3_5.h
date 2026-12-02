// Qwen3.5 / Qwen3.8 hybrid family recipe (GDN + Full Attention, mixed NVFP4 + FP8 + BF16).
#pragma once

#include "family/family.h"
#include "family/qwen3_blocks.h"

namespace ts {
namespace family {

Family qwen3_5_hybrid_family(Qwen3BlockOptions options);

}  // namespace family
}  // namespace ts
