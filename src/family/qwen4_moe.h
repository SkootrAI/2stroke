// Qwen4 MoE hybrid family recipe (GDN + Full Attention + 4-stream Gated Residual + PLE N-gram + Sparse MoE).
#pragma once

#include "family/family.h"
#include "family/qwen3_blocks.h"

namespace ts {
namespace family {

Family qwen4_moe_family(Qwen3BlockOptions options);

}  // namespace family
}  // namespace ts
