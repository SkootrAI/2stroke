// SenseNova-Loop family recipe (looped GDN + Full Attention with 2-stream mHC, vision, and MTP).
#pragma once

#include "family/family.h"
#include "family/qwen3_blocks.h"

namespace ts {
namespace family {

Family sensenova_loop_family(Qwen3BlockOptions options);

}  // namespace family
}  // namespace ts
