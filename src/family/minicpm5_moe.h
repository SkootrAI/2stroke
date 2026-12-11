// MiniCPM5 MoE family recipe (GQA with gated attention + L0 dense MLP + L1..27 sparse MoE + optional DSpark drafter).
#pragma once

#include "family/family.h"
#include "family/qwen3_blocks.h"

namespace ts {
namespace family {

Family minicpm5_moe_family(Qwen3BlockOptions options);

}  // namespace family
}  // namespace ts
