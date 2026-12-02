// What every block launcher reads about one step. Host header: device
// pointers and host values only; no sizes of any model.
//
// A launcher only queues work: it never synchronizes, allocates or copies, so a step can be captured. Everything that
// changes between two replays of a captured step (positions, ids, sequence slots, parameters) is read from device
// memory; the host values below are the same for every replay of one graph.
#pragma once

#include <cstdint>

namespace ts {
namespace blocks {

struct StepView {
  // Host values.
  int rows = 0;       // B: batch rows (a bucket; some may be inactive)
  int tokens = 0;     // T: token rows (decode: == rows)
  bool decode = true; // every live row has exactly one new token
  int kv_len = 0;     // an upper bound of npast + ntok over the rows, for grid sizes
  // Device arrays.
  const int32_t* row_seq = nullptr;    // [B] sequence slot, -1 = inactive row: no state of any slot may change
  const int32_t* row_npast = nullptr;  // [B] tokens of the sequence processed before this step
  const int32_t* row_ntok = nullptr;   // [B] new tokens (0 for inactive rows)
  const int32_t* row_tok0 = nullptr;   // [B + 1] first token row of each batch row; [B] = live token rows
  const int32_t* row_logit = nullptr;  // [B] token row whose logits are wanted, -1 = none
  const int32_t* tok_row = nullptr;    // [T] batch row of each token row, -1 = unused
  const int32_t* tok_pos = nullptr;    // [T] absolute position
  const int32_t* input_ids = nullptr;  // [T]
  const int32_t* embed_row = nullptr;  // [T] row of an embedding table given by the host, else -1; null = text only
  const int32_t* pos3 = nullptr;       // [T][3] three-axis positions; null = plain positions
};

// Per sequence slot. error: the sticky word of model/device_error.h; kernels OR bits into it atomically.
struct SeqView {
  const int32_t* cap = nullptr;  // [S] positions the slot reserved
  uint32_t* error = nullptr;     // [S]
  int max_seqs = 0;              // S
};

}  // namespace blocks
}  // namespace ts
