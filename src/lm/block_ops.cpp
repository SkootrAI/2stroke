#include "lm/block_ops.h"

#include "blocks/step_end.h"

namespace ts {
namespace lm {

Status BlockOps::gather_inputs(backend::Stream& s, int rows, const int32_t* row_seq, const int32_t* last_tok, int32_t* input_ids) {
  return blocks::gather_inputs(s, rows, row_seq, last_tok, input_ids);
}

Status BlockOps::step_end(backend::Stream& s, int rows, const int32_t* row_seq, const int32_t* out_token, int32_t* last_tok,
                          int32_t* row_npast, int32_t* tok_pos, int32_t* next_ids) {
  return blocks::step_end(s, rows, row_seq, out_token, last_tok, row_npast, tok_pos, next_ids);
}

}  // namespace lm
}  // namespace ts
