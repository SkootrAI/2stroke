#include "lm/host_blocks.h"

#include <cmath>
#include <cstring>
#include <vector>

#include "backend/host/host_backend.h"
#include "blocks/philox.h"
#include "blocks/sampler_ref.h"
#include "blocks/step_end.h"
#include "core/device_error.h"

namespace ts {
namespace test_lm {
HostBlocksLog& host_blocks_log() {
  static HostBlocksLog log;
  return log;
}
}  // namespace test_lm

namespace blocks {

Status gather_inputs(backend::Stream& s, int rows, const int32_t* row_seq, const int32_t* last_tok, int32_t* input_ids) {
  if (rows <= 0 || !row_seq || !last_tok || !input_ids) return invalid_argument("gather_inputs: bad arguments");
  return backend::host::enqueue(s, "gather", [=] {
    for (int b = 0; b < rows; ++b) input_ids[b] = row_seq[b] >= 0 ? last_tok[row_seq[b]] : 0;
  });
}

Status step_end(backend::Stream& s, int rows, const int32_t* row_seq, const int32_t* out_token, int32_t* last_tok,
                int32_t* row_npast, int32_t* tok_pos, int32_t* next_ids) {
  if (rows <= 0 || !row_seq || !out_token || !last_tok) return invalid_argument("step_end: bad arguments");
  if ((row_npast != nullptr) != (next_ids != nullptr) || (tok_pos != nullptr) != (next_ids != nullptr))
    return invalid_argument("step_end: row_npast, tok_pos and next_ids go together");
  return backend::host::enqueue(s, "step end", [=] {
    for (int b = 0; b < rows; ++b) {
      if (row_seq[b] < 0) continue;
      last_tok[row_seq[b]] = out_token[b];
      if (!next_ids) continue;
      row_npast[b] += 1;
      tok_pos[b] += 1;
      next_ids[b] = out_token[b];
    }
  });
}

namespace sampler {

namespace {
void run(const SamplerArgs& a) {
  for (int b = 0; b < a.rows; ++b) {
    const int s = a.row_seq[b];
    if (s < 0 || s >= a.max_seqs || a.row_logit[b] < 0) continue;
    const size_t w = static_cast<size_t>(mask_words(a.vocab));
    sampler_ref::RowInput in;
    in.vocab = a.vocab;
    for (int32_t id : a.ban_ids)
      if (id >= 0) in.ban_ids.push_back(id);
    in.logits = a.logits + static_cast<size_t>(b) * a.logits_ld;
    in.P = a.params[b];
    uint16_t* counts = a.counts + static_cast<size_t>(s) * counts_ld(a.vocab);
    uint32_t* seen = a.seen + static_cast<size_t>(s) * w;
    in.counts = counts;
    in.seen = seen;
    in.bias_ids = a.bias_ids + static_cast<size_t>(b) * kMaxLogitBias;
    in.bias_values = a.bias_values + static_cast<size_t>(b) * kMaxLogitBias;
    in.allow_mask = a.allow_mask ? a.allow_mask + static_cast<size_t>(b) * w : nullptr;
    in.rng_step = a.rng_step[s];
    const sampler_ref::RowResult r = sampler_ref::sample_row(in);
    if (r.nonfinite) a.error[s] |= model::kErrNonFinite;
    a.out_token[b] = r.token;
    if (a.next_ids) a.next_ids[b] = r.token;
    if (a.params[b].flags & kSampleLogprobs) {
      if (a.out_logprob) a.out_logprob[b] = r.logprob;
      for (int i = 0; a.top_ids && i < a.params[b].top_logprobs; ++i) {
        const bool have = i < static_cast<int>(r.top_ids.size());
        a.top_ids[b * kMaxTopLogprobs + i] = have ? r.top_ids[static_cast<size_t>(i)] : -1;
        a.top_logprobs[b * kMaxTopLogprobs + i] = have ? r.top_logprobs[static_cast<size_t>(i)] : -INFINITY;
      }
    }
    if (counts[r.token] != 0xffff) ++counts[r.token];
    seen[r.token >> 5] |= 1u << (r.token & 31);
    a.rng_step[s] += 1;
  }
}
}  // namespace

size_t workspace_bytes(int vocab, int rows) {
  return vocab < 1 || vocab > kMaxVocab || rows <= 0 ? 0 : static_cast<size_t>(rows) * vocab * 4;
}

Status sample(backend::Stream& s, const SamplerArgs& a) {
  if (a.vocab < 1 || a.vocab > kMaxVocab || a.logits_ld < a.vocab || a.rows <= 0) return invalid_argument("sampler: bad sizes");
  if (!a.logits || !a.row_seq || !a.row_logit || !a.params || !a.counts || !a.seen || !a.rng_step || !a.out_token)
    return invalid_argument("sampler: logits, row arrays, params, history, rng_step and out_token must be set");
  if (!a.bias_ids || !a.bias_values) return invalid_argument("sampler: bias arrays must be set");
  if (!a.error || a.max_seqs <= 0) return invalid_argument("sampler: error words and max_seqs must be set");
  if (!a.top_ids != !a.top_logprobs) return invalid_argument("sampler: top_ids and top_logprobs go together");
  if (!a.ws || a.ws_bytes < workspace_bytes(a.vocab, a.rows) || reinterpret_cast<uintptr_t>(a.ws) % 256 != 0)
    return invalid_argument("sampler: workspace");
  auto& log = test_lm::host_blocks_log();
  ++log.samples;
  log.last = a;
  return backend::host::enqueue(s, "sample", [a] { run(a); });
}

Build select(int, int) { return Build{"host reference", &sample}; }

Status mark_seen(backend::Stream& s, int vocab, const int32_t* ids, int n, int seq, uint32_t* seen) {
  if (vocab < 1 || vocab > kMaxVocab || !seen || seq < 0 || n < 0 || (n > 0 && !ids)) return invalid_argument("mark_seen: bad arguments");
  ++test_lm::host_blocks_log().marks;
  if (n == 0) return Status::ok();
  uint32_t* w = seen + static_cast<size_t>(seq) * mask_words(vocab);
  return backend::host::enqueue(s, "mark", [=] {
    for (int i = 0; i < n; ++i)
      if (ids[i] >= 0 && ids[i] < vocab) w[ids[i] >> 5] |= 1u << (ids[i] & 31);
  });
}

Status seed_history(backend::Stream& s, int vocab, const int32_t* prompt_ids, int n, int seq, uint16_t* counts,
                    uint32_t* seen, uint64_t* rng_step) {
  if (vocab < 1 || vocab > kMaxVocab || !counts || !seen || seq < 0 || n < 0 || (n > 0 && !prompt_ids))
    return invalid_argument("seed_history: bad arguments");
  ++test_lm::host_blocks_log().resets;
  TS_RETURN_IF_ERROR(backend::host::enqueue(s, "clear", [=] {
    std::memset(counts + static_cast<size_t>(seq) * counts_ld(vocab), 0, static_cast<size_t>(counts_ld(vocab)) * 2);
    std::memset(seen + static_cast<size_t>(seq) * mask_words(vocab), 0, static_cast<size_t>(mask_words(vocab)) * 4);
    if (rng_step) rng_step[seq] = 0;
  }));
  if (n == 0) return Status::ok();
  return mark_seen(s, vocab, prompt_ids, n, seq, seen);
}

Status philox_fill(backend::Stream& s, uint64_t seed, uint64_t step, int n, uint32_t* out) {
  if (!out || n < 0) return invalid_argument("philox_fill: bad arguments");
  return backend::host::enqueue(s, "philox", [=] {
    for (int i = 0; i < n; ++i) out[i] = noise_bits(seed, step, static_cast<uint32_t>(i));
  });
}

}  // namespace sampler
}  // namespace blocks
}  // namespace ts
