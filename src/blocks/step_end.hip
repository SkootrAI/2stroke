#include "blocks/step_end.h"

#include "backend/device_compat.h"

namespace ts {
namespace blocks {
namespace {

constexpr int kThreads = 64;

TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads)
    gather_inputs_kernel(int rows, const int32_t* row_seq, const int32_t* last_tok, int32_t* input_ids) {
  const int b = static_cast<int>(ts_global_x());
  if (b >= rows) return;
  const int s = row_seq[b];
  input_ids[b] = s >= 0 ? last_tok[s] : 0;
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads)
    step_end_kernel(int rows, const int32_t* row_seq, const int32_t* out_token, int32_t* last_tok, int32_t* row_npast,
                    int32_t* tok_pos, int32_t* next_ids) {
  const int b = static_cast<int>(ts_global_x());
  if (b >= rows) return;
  const int s = row_seq[b];
  if (s < 0) return;
  const int tok = out_token[b];
  last_tok[s] = tok;
  if (next_ids) {
    row_npast[b] += 1;
    tok_pos[b] += 1;
    next_ids[b] = tok;
  }
}

dim3 grid_of(int rows) { return dim3(static_cast<unsigned>(backend::div_up(rows, kThreads))); }

}  // namespace

Status gather_inputs(backend::Stream& s, int rows, const int32_t* row_seq, const int32_t* last_tok, int32_t* input_ids) {
  if (rows <= 0 || !row_seq || !last_tok || !input_ids) return invalid_argument("gather_inputs: bad arguments");
  return TS_LAUNCH(gather_inputs_kernel, grid_of(rows), dim3(kThreads), 0, s, rows, row_seq, last_tok, input_ids);
}

Status step_end(backend::Stream& s, int rows, const int32_t* row_seq, const int32_t* out_token, int32_t* last_tok,
                int32_t* row_npast, int32_t* tok_pos, int32_t* next_ids) {
  if (rows <= 0 || !row_seq || !out_token || !last_tok) return invalid_argument("step_end: bad arguments");
  if ((row_npast != nullptr) != (next_ids != nullptr) || (tok_pos != nullptr) != (next_ids != nullptr))
    return invalid_argument("step_end: row_npast, tok_pos and next_ids go together");
  return TS_LAUNCH(step_end_kernel, grid_of(rows), dim3(kThreads), 0, s, rows, row_seq, out_token, last_tok, row_npast,
                   tok_pos, next_ids);
}

}  // namespace blocks
}  // namespace ts
