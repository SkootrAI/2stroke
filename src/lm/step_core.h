// The step core of the block-built models: sequence slots, prefill chunks, the decode batch with its captured graphs,
// and the read of each step's tokens. It knows sizes, not model names, and no KV format.
//
// Rules it keeps (each has a test in tests/lm):
//  - One pinned copy per step brings the sampled ids and the device error words.
//  - The stream is replaced every stream_recycle token reads; graphs survive it.
//  - Decode graphs are keyed by (rows bucket, KV bucket). Buckets are powers of two; the last KV bucket is the context
//    limit, whatever that is. Nothing is allocated after create().
//  - add_sequence() gives a clean slot: error word, sampler history and fixed state cleared, or it gives nothing back
//    half done. Fixed state is allocated before the KV pool.
//  - A step that fails leaves its sequences unusable (the host and the device may disagree about positions): every call
//    but remove_sequence() refuses them. A caller's mistake (a bad cap, row or id count) changes nothing.
//  - A failed synchronize means that the device is lost: the core refuses all further work with that error, and only
//    remove_sequence() still works, so nothing is handed out that queued work could still write to.
//  - Device data errors are not failures of a call: they come back per sequence, with the tokens.
//
// One thread drives it. The device must outlive it.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <tuple>
#include <utility>
#include <vector>

#include "backend/backend.h"
#include "core/status.h"
#include "lm/kv_pool.h"
#include "lm/step_blocks.h"

namespace ts {
namespace lm {

struct CoreOptions {
  int max_seqs = 16;
  int max_batch = 16;        // 1..16
  int max_context = 0;       // 0: the model's own maximum; above it is refused
  int prefill_chunk = 0;     // 0: the model's default
  double kv_gb = 0;          // > 0: the KV pool in 10^9 bytes; 0: what is left, minus kv_margin, at most the model's limit
  size_t kv_margin = size_t{2} << 30;
  bool graphs = true;        // capture decode steps
  int64_t stream_recycle = -1;  // token reads between stream replacements; 0 = never; < 0: TWOSTROKE_STREAM_RECYCLE (32768)
  bool spec_prompt_lookup = false;  // multi-window prompt-lookup drafter in single-seq speculate (--spec-tokens=auto)
};

struct RowLogprobs {
  bool set = false;
  float logprob = 0.0f;                           // of the sampled id
  std::vector<std::pair<int32_t, float>> top;     // best first
};

// What one sampling step gave, per requested sequence.
struct StepTokens {
  std::vector<int32_t> ids;
  std::vector<uint32_t> errors;             // device error words (sticky until add_sequence)
  std::vector<std::vector<float>> logits;   // sample_rows values where they were asked for, else empty
  std::vector<RowLogprobs> logprobs;        // set for sequences whose parameters ask (device log-probabilities)
};

class StepCore {
 public:
  static Result<std::unique_ptr<StepCore>> create(backend::Device& device, LmModel model, const CoreOptions& options);
  ~StepCore();
  StepCore(const StepCore&) = delete;
  StepCore& operator=(const StepCore&) = delete;

  const CoreOptions& options() const { return opt_; }  // resolved
  const LmModel& model() const { return model_; }
  const ModelShape& shape() const { return shape_; }
  backend::Device& device() { return dev_; }
  const backend::Buffer& logits_buffer() const { return logits_; }
  const KvPool& kv() const { return kv_; }
  // A pure KV model can drop the end of a sequence; fixed state cannot go back (used by the prefix cache).
  bool can_truncate() const { return state_.can_truncate(); }

  // kResourceExhausted: no free slot, or not enough KV blocks.
  Result<int> add_sequence(int cap);
  // Always frees the slot. The error, if any, is the device's.
  Status remove_sequence(int seq);
  // The sequence's device error word now (a read). For comparisons; serving gets it with the tokens.
  Result<uint32_t> device_error(int seq);
  int npast(int seq) const { return seqs_[static_cast<size_t>(seq)].npast; }
  bool in_use(int seq) const { return seq >= 0 && seq < opt_.max_seqs && seqs_[static_cast<size_t>(seq)].used; }

  bool device_logprobs() const { return model_.sampler->device_logprobs(); }

  // A new request on the sequence (fresh or continued from the prefix cache), before its first prefill. What the request
  // samples depends on its own prompt and parameters only: the generated counts and the random position start again, and
  // with a repetition penalty every id the sequence already holds counts as prompt, as it would in a cold run.
  Status start_request(int seq, const SampleParams& params);
  // Keeps the first n ids (1 <= n <= npast) of a pure KV sequence: no device work, what follows is written over. The
  // sequence must be fed again before it samples. Fixed state cannot go back: refused.
  Status truncate(int seq, int n);
  // From the sequence's next sample on. params.logprobs needs device_logprobs().
  Status set_params(int seq, const SampleParams& params);
  // Masks of the next sample: masks[b] for batch row b (row 0 for a prefill's sample); null rows stay as they are.
  // Read only by rows whose parameters have use_mask.
  Status set_masks(const std::vector<const uint32_t*>& masks);

  // Appends n ids in chunks. With `out`, samples the id after them.
  Status prefill(int seq, const int32_t* ids, int n, bool want_logits, StepTokens* out);
  // One decode step: every sequence feeds its last sampled id and samples the next one. want_logits is empty or has one
  // entry per row.
  Status decode(const std::vector<int>& seqs, const std::vector<bool>& want_logits, StepTokens* out);

  // Native MTP / block-draft speculative decoding.
  static constexpr int kMaxMtpDraft = 8;
  int max_draft() const { return model_.forward ? std::min(model_.forward->max_draft(), kMaxMtpDraft) : 0; }
  Status speculate(int seq, int k, const std::vector<int32_t>& stop_ids, std::vector<int32_t>* out_ids, uint32_t* out_err);
  Status speculate_batch(const std::vector<int>& seqs, int k, const std::vector<int32_t>& stop_ids,
                         std::vector<std::vector<int32_t>>* out_ids, std::vector<uint32_t>* out_errs);
  int spec_max_batch() const { return spec_max_batch_; }
  uint64_t graph_captures() const { return graph_captures_; }

  // Multimodal vision: encodes images for a sequence's prompt before its first prefill.
  Status set_images(int seq, const std::vector<int32_t>& prompt, const std::vector<vision::Image>& images);

  // For comparisons of logits. Called after the work that writes them is queued, before it has run: queues work that reads
  // them (rows first_row.. of the batch), and may not keep the pointer. positions[r] is row r's position in the sequence.
  using LogitsFn = std::function<Status(backend::Stream& stream, const float* logits, int ld, const std::vector<int>& positions)>;
  // Feeds n ids as prefill() does, without sampling, and gives the logits of these positions (ascending, among the new ids).
  Status score_prompt(int seq, const int32_t* ids, int n, const std::vector<int>& positions, const LogitsFn& fn);
  // One decode step that feeds these ids instead of the sampled ones, and gives every row's logits.
  Status score_decode(const std::vector<int>& seqs, const std::vector<int32_t>& ids, const LogitsFn& fn);

  // Captures every decode graph for lengths up to max_len.
  Status warm_graphs(int max_len);

  // The KV bucket of a step whose longest row has `len` positions.
  static int kv_bucket(int len, int max_context);
  // The row bucket of n live rows.
  static int row_bucket(int n, int max_batch);

  // Where a LogitsFn's rows are: row b at b * logits_ld * 4 bytes.
  const backend::Buffer& logits() const { return logits_; }

  // For tests and reports.
  size_t graphs() const { return graphs_.size(); }
  uint64_t token_reads() const { return token_reads_; }
  uint64_t metadata_bytes() const { return metadata_bytes_; }
  uint64_t recycles() const { return recycles_; }
  Result<size_t> decode_graph_nodes(int rows, int kv_len);
  backend::Stream& stream() { return *stream_; }
  // Tests: may damage the host's row arrays (row_seq, row_tok0, row_ntok) after they are built; the check must refuse them.
  void set_rows_hook(std::function<void(int32_t*, int32_t*, int32_t*)> hook) { rows_hook_ = std::move(hook); }
  // The core's buffer that holds p, and p's offset in it (null: none). Device tests without kernels copy with it.
  backend::Buffer* find_buffer(const void* p, size_t* offset);

 private:
  struct Seq {
    bool used = false;
    bool broken = false;   // a step of it failed
    bool sampled = false;  // its last call sampled: last_tok is this sequence's
    int cap = 0;
    int npast = 0;
    int32_t last_id = -1;          // the last sampled id; the next decode feeds it
    std::vector<int32_t> fed;      // the ids at positions [0, npast)
    SampleParams params;
    backend::Buffer img_embeds;
    int img_rows = 0;
    std::vector<int32_t> prompt_embed_row;
    std::vector<int32_t> prompt_pos3;
    int rope_delta = 0;
    uint64_t lookup_hits = 0;
    uint64_t lookup_drafted = 0;
    uint64_t lookup_accepted = 0;
    uint64_t spec_rounds = 0;
    uint64_t spec_committed = 0;
    int lookup_w3_cooldown = 0;
  };
  struct Batch {
    backend::Buffer dev, host;
    blocks::StepView view;
    int rows_cap = 0, tokens_cap = 0;
    int32_t *d_npast = nullptr, *d_pos = nullptr, *d_ids = nullptr;
    int32_t *h_seq = nullptr, *h_npast = nullptr, *h_ntok = nullptr, *h_tok0 = nullptr, *h_logit = nullptr;
    int32_t *h_row = nullptr, *h_pos = nullptr, *h_ids = nullptr;
  };

  StepCore(backend::Device& device, LmModel model, const CoreOptions& options);
  Status init();
  Status alloc(backend::Buffer* out, size_t bytes);  // zeroed
  static void bind_batch(Batch* a, size_t rows, size_t tokens);
  Status upload_metadata(Batch& a, const int32_t* end);
  Status init_batch(Batch* b, int rows, int tokens);
  Status sync();
  bool ensure_commit_stream();
  Status finish_async_commit();
  Status wait_pending_commit();
  Status check(int seq) const;
  Status admit(int seq, int cap);
  Status restart_history(int seq, bool mark);
  // after_chunk(first position, tokens): queued after each chunk's forward.
  using AfterChunk = std::function<Status(int first, int tokens)>;
  Status run_prefill(int seq, const int32_t* ids, int n, bool want_logits, StepTokens* out, const AfterChunk& after_chunk = nullptr);
  Status set_batch(const std::vector<int>& seqs);
  Status run_decode(const std::vector<int>& seqs, const std::vector<bool>& want_logits, StepTokens* out);
  Status enqueue_decode(int rows, int kv_len);
  Result<backend::Graph*> graph(int rows, int kv_len);
  Status run_speculate(int seq, int k, const std::vector<int32_t>& stop_ids, std::vector<int32_t>* out_ids,
                       uint32_t* out_err);
  Status run_speculate_batch(const std::vector<int>& seqs, int k, const std::vector<int32_t>& stop_ids,
                             std::vector<std::vector<int32_t>>* out_ids, std::vector<uint32_t>* out_errs);
  Status enqueue_speculate(int k, int kv_len, bool greedy);
  Result<backend::Graph*> spec_graph(int k, int kv_len, bool greedy);
  Result<backend::Graph*> mtp_sync_graph(int mt, int kv_len);
  Status enqueue_spec_draft(int k, int kv_len, bool greedy);
  Status enqueue_spec_verify(int k, int kv_len, bool greedy);
  Result<backend::Graph*> spec_draft_graph(int k, int kv_len, bool greedy);
  Result<backend::Graph*> spec_verify_graph(int k, int kv_len, bool greedy);
  Status enqueue_verify_batch(int B, int k, int kv_len, bool all_greedy);
  Result<backend::Graph*> verify_graph(int B, int k, int kv_len, bool all_greedy);
  Status enqueue_batch_draft(int B, int k, int kv_len, bool all_greedy);
  Status enqueue_batch_verify(int B, int k, int kv_len, bool all_greedy);
  Result<backend::Graph*> batch_draft_graph(int B, int k, int kv_len, bool all_greedy);
  Result<backend::Graph*> batch_verify_graph(int B, int k, int kv_len, bool all_greedy);
  Status read_step(const std::vector<int>& seqs, const std::vector<bool>& want_logits, StepTokens* out);
  void maybe_recycle_stream();
  size_t lp_off(int part) const;  // of lp_: 0 logprob, 1 ids, 2 values, 3 the size
  SampleArgs sample_args(const ForwardArgs& a, const void* params) const;
  ForwardArgs forward_args(const Batch& b, int rows, int tokens, bool decode, int kv_len, bool head);

  std::function<void(int32_t*, int32_t*, int32_t*)> rows_hook_;
  backend::Device& dev_;
  LmModel model_;
  CoreOptions opt_;
  ModelShape shape_;
  blocks::StateLayout state_;
  Limits limits_;
  Status lost_;  // not OK: a synchronize failed

  KvPool kv_;
  backend::Buffer fixed_;
  blocks::FixedView fixed_view_;
  backend::Buffer caps_;        // [S] int32
  backend::Buffer last_err_;    // [S] last sampled ids, then [S] error words: one copy reads both
  backend::Buffer logits_;      // [B][logits_ld] f32
  backend::Buffer out_token_;   // [B] int32
  backend::Buffer params_dec_, params_pf_, masks_;
  backend::Buffer lp_;          // out_logprob [B], top ids [B][20], top log-probabilities [B][20], at lp_off()
  backend::Buffer h_params_, h_masks_, h_last_, h_lp_;  // pinned
  blocks::SeqView seq_view_;
  Batch pf_, dec_, head_, mtp_sync_;
  Batch mtp_[kMaxMtpDraft];
  int spec_max_batch_ = 1;
  bool prompt_lookup_ = false;
  backend::Buffer spec_fixed_, spec_ids_;
  backend::Buffer h_spec_ids_, h_spec_rng_;  // pinned host staging for speculative D2H reads
  backend::Buffer pf_embed_row_, pf_pos3_;
  std::vector<Seq> seqs_;
  std::vector<int> dec_seqs_;  // the decode batch on the device; empty: must be set
  int dec_rows_ = 0;
  int64_t recycle_every_ = 0;
  uint64_t token_reads_ = 0, metadata_bytes_ = 0, recycles_ = 0, graph_captures_ = 0;
  // Destroyed before the buffers above: the stream's work and the graphs use them.
  std::unique_ptr<backend::Stream> stream_;
  std::unique_ptr<backend::Stream> commit_stream_;
  std::unique_ptr<backend::Event> ev_commit_done_;
  bool commit_pending_ = false;
  bool commit_async_disabled_ = false;
  std::map<std::pair<int, int>, std::unique_ptr<backend::Graph>> graphs_;
  std::map<std::tuple<int, int, int>, std::unique_ptr<backend::Graph>> spec_graphs_;
  std::map<std::pair<int, int>, std::unique_ptr<backend::Graph>> mtp_sync_graphs_;
  std::map<std::tuple<int, int, int, int>, std::unique_ptr<backend::Graph>> verify_graphs_;
  std::map<std::tuple<int, int, int>, std::unique_ptr<backend::Graph>> spec_draft_graphs_;
  std::map<std::tuple<int, int, int>, std::unique_ptr<backend::Graph>> spec_verify_graphs_;
  std::map<std::tuple<int, int, int, int>, std::unique_ptr<backend::Graph>> batch_draft_graphs_;
  std::map<std::tuple<int, int, int, int>, std::unique_ptr<backend::Graph>> batch_verify_graphs_;
};

}  // namespace lm
}  // namespace ts
