#include "family/builtin.h"

#include "family/gemma4.h"
#include "family/inkling2.h"
#include "family/minicpm5_moe.h"
#include "family/nanbeige.h"
#include "family/nemochonk_moe.h"
#include "family/qwen3_5.h"
#include "family/qwen4_moe.h"
#include "family/sensenova_loop.h"
#include "lm/block_attention.h"

namespace ts {
namespace family {

lm::MakeAttention builtin_attention() {
  return []() -> Result<std::unique_ptr<lm::Attention>> { return std::unique_ptr<lm::Attention>(new lm::BlockAttention()); };
}

std::vector<Family> builtin_families(bool all_logits) {
  Qwen3BlockOptions o;
  o.attention = builtin_attention();
  o.all_logits = all_logits;
  return {qwen3_dense_family(qwen3_blocks(o)), qwen3_5_hybrid_family(o), qwen4_moe_family(o), minicpm5_moe_family(o),
          nemochonk_moe_family(o), nanbeige_family(o), gemma4_family(o), sensenova_loop_family(o), inkling2_family(o)};
}

}  // namespace family
}  // namespace ts
