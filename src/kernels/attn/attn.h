// Attention kernels of Inkling 2 Mini, for local (window 1024, ring KV) and global (full KV)
// layer visits. The launcher contract is in model/layout.h (namespace ts::kernels::attn):
//   Status attention(backend::Stream&, const model::VisitCtx&);
//   size_t attention_workspace_bytes(int rows, int tokens, int max_kv_len);
// This header adds the tuning override used by tools/bench_attn and the test-data helpers.
//
// What attention() reads and writes (VisitCtx):
//   reads  buf->proj (layout.h 3.1 offsets), layer->attn {q_clip_scale, rel_clip_scale, rel_table,
//          k_taps, v_taps}, batch (row_seq, row_npast, row_ntok, row_tok0, tok_row, tok_pos), kv, conv,
//          seqs.cap;
//   writes buf->attn_out, the visit's KV slot, the k / v conv frames of the slot, seqs.error bits;
//          prefill mode also buf->kv_new and the q / relative-state parts of buf->proj (clipped in place,
//          so a prefill attention call must not be repeated on the same proj contents);
//   decode with more than one key split: buf->ws (attention_workspace_bytes()).
// Kernels: decode 1 (+1 combine when a row has more than 1024 visible keys in the bucket's
// max_kv_len); prefill 3 (post, attend, commit).
#pragma once

#include <cstddef>
#include <cstdint>

#include "backend/backend.h"
#include "core/status.h"
#include "blocks/inkling2/layout.h"

namespace ts {
namespace kernels {
namespace attn {

struct AttnConfig {
  int decode_chunk = 0;  // keys per decode split (multiple of 16, 64..1024); 0 = default policy
};

Status attention_with_config(backend::Stream& stream, const model::VisitCtx& ctx, const AttnConfig& config);
size_t attention_workspace_bytes_with_config(int rows, int max_kv_len, const AttnConfig& config);

// ---- device-side test data (tests and benchmarks; no host traffic) ---------------------------------
// proj[t][c] = proj_test_value(seed + row_seq[tok_row[t]], tok_pos[t], c) for every live token row
// (attn_common.h), so the host can recompute any row. Columns >= 8672 are zero.
Status fill_proj_test(backend::Stream& stream, const model::StepBatch& batch, uint16_t* proj, uint64_t seed);
// Random cache blocks: FP16 values uniform in about [-1, 1], or FP8 codes of the same range.
Status fill_kv_random(backend::Stream& stream, void* pool, model::KvDType dtype, size_t blocks, uint64_t seed);

}  // namespace attn
}  // namespace kernels
}  // namespace ts
