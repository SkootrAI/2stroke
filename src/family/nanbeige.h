// Nanbeige4.3-3B looped-Transformer family recipe (22 physical layers x 2 loops = 44 effective layers + optional DFlash2 drafter).
#pragma once

#include "family/family.h"
#include "family/qwen3_blocks.h"

namespace ts {
namespace family {

Family nanbeige_family(Qwen3BlockOptions options);

}  // namespace family
}  // namespace ts
