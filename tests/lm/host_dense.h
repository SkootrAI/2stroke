// The dense block launchers (embed, norm, linear, SwiGLU, score) and the decode attention's on the host backend: the launchers' argument rules, the work
// queued as one "kernel" of plain loops. And an attention on the same terms: decode and prefill over the paged KV. For
// tests of what is assembled from the blocks; the real kernels have their own tests.
#pragma once

#include <atomic>
#include <functional>
#include <memory>
#include <string>

#include "blocks/score.h"
#include "lm/attention.h"

namespace ts {
namespace test_lm {

struct HostDenseLog {
  std::atomic<int> launches{0};       // launcher calls, the attention's included
  std::atomic<int> attention_calls{0};
  std::atomic<int> prefill_calls{0};
  std::atomic<int> exact_copies{0};   // of which a compiled copy of the exact shape would take
  // Launches of a compressed KV format (API thread), and the last one.
  int kv_calls = 0, kv_codec = -1, kv_layer = -1;
  const float* kv_pairs = nullptr;
  std::string kv_copy;                // the exact copy the engine would take
  std::atomic<int> refuse_pos{-1};    // a value of this position is an infinity (compressed formats)
  std::string fail;                   // the launcher of this name fails (API thread)
};
HostDenseLog& host_dense_log();

struct HostAttentionOptions {
  bool refuse = false;      // allocate() fails
  bool fail_run = false;
};
lm::MakeAttention host_attention(HostAttentionOptions options = HostAttentionOptions());

// The comparison of blocks/score.h, written a second time.
Status host_score(backend::Stream& stream, const blocks::ScoreArgs& args);
Status host_score_diff(backend::Stream& stream, const blocks::ScoreArgs& args, blocks::DiffRow* out);

}  // namespace test_lm
}  // namespace ts
