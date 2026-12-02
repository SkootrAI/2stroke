// lm::CoreOps over the block kernels (blocks/step_end.h).
#pragma once

#include "lm/step_blocks.h"

namespace ts {
namespace lm {

class BlockOps final : public CoreOps {
 public:
  Status gather_inputs(backend::Stream& stream, int rows, const int32_t* row_seq, const int32_t* last_tok,
                       int32_t* input_ids) override;
  Status step_end(backend::Stream& stream, int rows, const int32_t* row_seq, const int32_t* out_token, int32_t* last_tok,
                  int32_t* row_npast, int32_t* tok_pos, int32_t* next_ids) override;
};

}  // namespace lm
}  // namespace ts
