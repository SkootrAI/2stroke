// The two kernels of the step core that know no model size. Their parameters are those of lm::CoreOps.
#pragma once

#include <cstdint>

#include "backend/backend.h"
#include "core/status.h"

namespace ts {
namespace blocks {

// input_ids[b] = last_tok[row_seq[b]], 0 for inactive rows (row_seq < 0).
Status gather_inputs(backend::Stream& stream, int rows, const int32_t* row_seq, const int32_t* last_tok, int32_t* input_ids);

// For every row with row_seq[b] >= 0: last_tok[row_seq[b]] = out_token[b]; with next_ids also row_npast[b] += 1,
// tok_pos[b] += 1 and next_ids[b] = out_token[b]. Other rows are not touched. row_npast, tok_pos and next_ids are all set
// (decode) or all null (prefill).
Status step_end(backend::Stream& stream, int rows, const int32_t* row_seq, const int32_t* out_token, int32_t* last_tok,
                int32_t* row_npast, int32_t* tok_pos, int32_t* next_ids);

}  // namespace blocks
}  // namespace ts
