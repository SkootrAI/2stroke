// NemoChonk MoE hybrid family recipe (Wide Residual + GDP + NoPE MQA + Shortcut Latent MXFP4 MoE + MTP + Pixtral Vision).
#pragma once

#include "family/family.h"
#include "family/qwen3_blocks.h"

namespace ts {
namespace family {

Family nemochonk_moe_family(Qwen3BlockOptions options);

}  // namespace family
}  // namespace ts
