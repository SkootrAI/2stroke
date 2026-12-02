// Device helpers of the speculative-decoding verify step and of the drafter captures (src/model/verify.cpp).
// Launchers only enqueue work (graph-capturable); everything that changes per step is device data.
#pragma once

#include <cstddef>
#include <cstdint>

#include "backend/backend.h"
#include "core/status.h"
#include "blocks/inkling2/layout.h"

namespace ts {
namespace model {
namespace vkern {

// dst[r][0..2304) = src[r][0..2304) (bf16 rows, ld 2304) for r < rows. 1 kernel.
Status copy_rows(backend::Stream& s, const uint16_t* src, uint16_t* dst, int rows);

// Verify inputs, token row b * T + i of batch row b: i = 0 -> last_tok[row_seq[b]] (the anchor), else
// drafts[b * drafts_ld + i - 1]. Inactive rows (row_seq < 0) get 0. 1 kernel.
Status verify_inputs(backend::Stream& s, int rows, int T, const int32_t* row_seq, const int32_t* last_tok,
                     const int32_t* drafts, int drafts_ld, int32_t* input_ids);

// Local-ring rollback support. A verify chunk of T tokens at positions n..n+T-1 overwrites, in each of the 40
// local slots, the ring rows of positions n+i-1024 (i < T). save copies those rows (K and V of all 8 heads) to
// `save` before the step; restore copies back the rows of the rejected positions i > accepted[b] after it, so
// the ring again holds exactly positions max(0, n'-1024) .. n'-1 with n' = n + accepted[b] + 1.
// save: [rows][40][T][2][8][128] elements of the cache dtype. 1 kernel each.
struct RingArgs {
  KvCacheView kv;
  int rows = 0;
  int T = 0;
  const int32_t* row_seq = nullptr;    // [rows]
  const int32_t* row_npast = nullptr;  // [rows] n
  const int32_t* accepted = nullptr;   // [rows] restore only
  void* save = nullptr;
};
size_t ring_save_bytes(KvDType dtype, int rows, int T);
Status ring_save(backend::Stream& s, const RingArgs& a);
Status ring_restore(backend::Stream& s, const RingArgs& a);

// Accept step after the sampler drew y = out_token[b] from the target distribution of verify position i, for
// each batch row b with live_seq[b] >= 0 (one-hot draft distribution; at temperature 0 the sample is the argmax):
//   commit y: last_tok[seq] = y, tok_log[seq][count++] = y, committed[b * T + i] = y;
//   if i < k, y == drafts[b * drafts_ld + i] and y is not a stop id: the draft is accepted, the row stays live;
//   else: accepted[b] = i and live_seq[b] = -1 (the row is finished for this round). A stop id therefore always
//   ends the round as its last committed token (nothing after it is fed or committed).
// 1 kernel (one thread per row).
constexpr int kMaxStopIds = 8;
struct AcceptArgs {
  int rows = 0;
  int T = 0;  // k + 1
  int i = 0;  // verify position 0..k
  int32_t* live_seq = nullptr;          // [rows] in/out
  const int32_t* out_token = nullptr;   // [rows]
  const int32_t* drafts = nullptr;
  int drafts_ld = 0;
  int32_t* accepted = nullptr;          // [rows]
  int32_t* committed = nullptr;         // [rows][T]
  int32_t* last_tok = nullptr;          // [max_seqs]
  int32_t* tok_log = nullptr;           // [max_seqs][log_cap]
  int32_t* tok_count = nullptr;         // [max_seqs]
  int log_cap = 0;
  int n_stop = 0;                       // stop ids (EOS and configured stop tokens)
  int32_t stop[kMaxStopIds] = {};
};
Status accept(backend::Stream& s, const AcceptArgs& a);

}  // namespace vkern
}  // namespace model
}  // namespace ts
