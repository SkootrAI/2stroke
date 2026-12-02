// The Inkling 2 Mini forward pass on one device: weights resident in device memory, per-sequence state
// slots (paged KV cache, conv histories, sampler history), chunked prefill of one sequence, batched
// decode steps for up to `max_batch` sequences, and device sampling. It drives the kernel families only
// through their launchers (model/layout.h, kernels/*/...h); attn::project and attn::out_proj are
// implemented here (model/proj.cpp) on top of the dense launchers.
//
// The host never sits in the token loop:
//  - a decode step is one hipGraph replay per (batch bucket, KV-length bucket); everything that changes
//    per step (ids, positions, routing, tokens) is device data, and the step's last kernel advances the
//    positions and appends the sampled ids to a device token log;
//  - the sampler writes the next step's input ids directly;
//  - every KV block a sequence can need (its cap) is allocated at admission, so block tables never
//    change while it decodes.
//
// Visit order inside a step : embed; for each of the 48 visits attn_input, project, attention,
// out_proj, the MLP-side read (misc::mlp_read for plain visits, misc::mlp_input for gated ones), route,
// gate_up, down, combine (decode: down_combine, combine is a no-op); then final_output, lm_head, sample.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "backend/backend.h"
#include "core/status.h"
#include "kernels/sampling/sampling.h"
#include "blocks/inkling2/layout.h"
#include "weights/file.h"
#include "weights/loader.h"

namespace ts {
namespace model {

using kernels::sampling::SampleParams;

// Decode fusions (ModelOptions::decode_fusion bits). Each falls back to the unfused launchers
// where it does not apply (prefill, batches it does not cover, missing packed matrices).
enum DecodeFusion : unsigned {
  kFuseQkv = 1u << 0,      // global / gated visits: one segmented GEMV over the packed q/k/v matrix
  kFuseOutConv = 1u << 1,  // wo GEMV with attn_sconv + residual in its epilogue (one launch)
  kFuseMlpRead = 1u << 2,  // with kFuseOutConv, plain visits: misc::mlp_read in the wo GEMV's last block (exact)
  kFuseRouteGateUp = 1u << 3,  // one token row: moe::route_x + moe::gate_up as one launch (exact)
  kFuseAllDecode = 0xffffu,
  // the fusions that keep every rounding point and summation order (bit-identical logits)
  kFuseExactDecode = kFuseOutConv | kFuseMlpRead | kFuseRouteGateUp,
};

struct Inkling2MiniOptions {
  int max_seqs = 16;          // sequence slots
  int max_batch = 16;         // decode batch rows (buckets 1, 2, 4, 8, 16)
  int max_context = 32768;    // largest per-sequence cap (sizes the global block tables)
  int prefill_chunk = 2048;   // default prefill chunk (also the token capacity of the step buffers)
  KvDType kv_dtype = KvDType::kF16;
  double kv_gb = 0.0;         // KV pool size in GB; 0 = auto (most of the free memory, minus a margin)
  bool graphs = true;         // replay decode steps as graphs (false: enqueue every launcher each step)
  bool gemm_prefill = true;   // Q8 dense projections of chunks > 16 tokens on the WMMA GEMM (else GEMV)
  bool fused_mlp_read = false;  // non-gated MLP-side read inside moe::route (else misc::mlp_read + route_x)
  bool packed_qkv = true;     // one packed q/k/v projection launch on plain local visits (proj.h)
  unsigned decode_fusion = kFuseAllDecode;  // DecodeFusion bits for decode steps
};

// Called after each visit in eager (non-graph) steps, with the step's buffers: the visit's output
// stream is buf.role[visit_info(visit).x_out] for the first `tokens` token rows.
using VisitHook = std::function<Status(int visit, const StepBuffers& buf, int tokens)>;

struct PrefillOptions {
  std::vector<int> chunks;        // chunk sizes; empty = ModelOptions::prefill_chunk throughout
  std::vector<int> logit_positions;  // absolute positions whose logits are returned (any order, any chunk)
  bool sample = true;             // sample the token after the last prompt token (into the sequence's log)
  VisitHook hook;                 // optional per-visit hook (eager)
  // Image rows: bf16 [n][2304] projector outputs; the i-th placeholder id (kImageTokenId)
  // of this prefill takes row i as is. Empty = text only.
  std::vector<uint16_t> image_features;
};

struct PrefillResult {
  std::vector<float> logits;      // [logit_positions.size()][kVocab], in the order requested
  double seconds = 0.0;           // wall time of the whole prefill (synchronized)
};

struct DecodeStepOptions {
  const int32_t* forced_ids = nullptr;  // host [rows]: feed these ids instead of the sampled ones
  std::vector<float>* logits = nullptr; // if set: [rows][kVocab] softcapped logits of this step
  bool sync = false;                    // wait for the step to finish
};

// ---- speculative decoding support (src/model/verify.cpp) -----------------------
// Most tokens one verify step takes per row (anchor + drafts): the conv frames hold the last
// kConvFrames positions, and rolling back needs the 3 before the kept prefix (layout.h).
constexpr int kMaxVerifyTokens = kConvFrames - 3;  // 13

// The target hidden states a drafter consumes, for every token row of one step. Valid only
// during the CaptureFn call, on the model stream (enqueue work that reads them; do not synchronize on them).
struct CaptureView {
  const uint16_t* h[3] = {};        // bf16 [tokens][2304], token-row order: raw outputs of visits 4, 22, 40
                                    // (hidden-states tuple entries 5, 23, 41)
  const uint16_t* final_y = nullptr;  // bf16 [tokens][2304]: final depth read + final norm (tuple entry 48),
                                      // row final_row(b, i)
  int rows = 0;                     // batch rows
  int tokens = 0;                   // token rows (sum of ntok)
  bool final_pos_major = false;     // final_y row of chunk index i of batch row b: i * rows + b, else tok0[b] + i
  bool verify = false;              // a verify step (else a prefill chunk)
  std::vector<int> seq, npast, ntok, tok0;  // host copies of the batch rows
  const int32_t* d_row_seq = nullptr;       // device copies [rows]
  const int32_t* d_row_npast = nullptr;
  const int32_t* d_tok_pos = nullptr;       // [tokens]
  int final_row(int b, int i) const { return final_pos_major ? i * rows + b : tok0[b] + i; }
};
using CaptureFn = std::function<Status(const CaptureView&)>;

struct VerifyOptions {
  std::vector<int> seqs;          // rows: distinct, prefilled sequences (their last sampled token is the anchor)
  int k = 7;                      // drafts per row, 1..kMaxVerifyTokens-1; the step runs k + 1 tokens per row
  const int32_t* drafts = nullptr;  // device [rows][drafts_ld]: d_1..d_k of each row
  int drafts_ld = 0;
  // A committed stop id ends the row's round (it is the last committed token; nothing after it is fed). At most 8.
  std::vector<int32_t> stop_ids = {200006};  // eos_token_id
  std::vector<float>* logits = nullptr;  // debug: [rows][k + 1][kVocab] target logits (host copy, slow)
  struct DecodeTrace* trace = nullptr;   // profiling: per-launcher device time of this step (stamp kernels)
};

struct VerifyResult {
  std::vector<int> accepted;                  // [rows] a: drafts d_1..d_a accepted
  std::vector<std::vector<int32_t>> tokens;   // [rows] the a + 1 committed tokens d_1..d_a, y
  std::vector<uint32_t> errors;               // [rows] device error words (non-zero: the row's tokens are not to be used)
};

// One-time per-component decode timing (Model::profile_decode).
struct DecodeProfile {
  struct Part {
    std::string name;
    double us = 0.0;   // per token (one replay of a graph holding only this part's launches)
    int launches = 0;  // graph nodes in that graph
  };
  std::vector<Part> parts;
  double step_us = 0.0;        // the whole decode step graph
  int step_launches = 0;
  double empty_node_us = 0.0;  // per node, a graph of empty kernels with step_launches nodes
};

// In-situ cost of every launcher of one decode step (Model::trace_decode): the step graph is captured
// with a time-stamp kernel after every launcher; an entry is the stamp-to-stamp time minus the cost of
// a stamp alone, i.e. that launcher's kernels plus their graph-node cost, as placed in the real step.
struct DecodeTrace {
  struct Entry {
    std::string name;
    int visit = -1;   // -1: outside the visits (embed, head, sampler)
    double us = 0.0;  // median over the replays
  };
  std::vector<Entry> entries;  // in step order
  double stamp_us = 0.0;       // one stamp node alone (subtracted)
  double total_us = 0.0;       // sum of the entries
};

class Inkling2MiniModel {
 public:
  ~Inkling2MiniModel();
  Inkling2MiniModel(const Inkling2MiniModel&) = delete;
  Inkling2MiniModel& operator=(const Inkling2MiniModel&) = delete;

  // Uploads the text weights of `file` to `device` and allocates all state.
  static Result<std::unique_ptr<Inkling2MiniModel>> create(backend::Device& device, const weights::WeightFile& file,
                                                           const Inkling2MiniOptions& options);
  static Result<std::unique_ptr<Inkling2MiniModel>> create(backend::Device& device, weights::DeviceModel&& dm,
                                                           const Inkling2MiniOptions& options);

  const Inkling2MiniOptions& options() const { return opt_; }
  // Switches decode steps between graph replay and plain launches (for tests).
  void set_graphs(bool on) { opt_.graphs = on; }
  // Changes ModelOptions::decode_fusion (drops the captured decode graphs; for A/B tests).
  Status set_decode_fusion(unsigned bits);
  const ModelWeights& weights() const { return dm_.weights; }
  const weights::UploadStats& upload_stats() const { return dm_.stats; }
  backend::Stream& stream() { return *stream_; }
  backend::Device& device() { return dev_; }
  size_t kv_blocks() const { return static_cast<size_t>(num_blocks_); }
  size_t kv_blocks_free() const { return free_blocks_.size(); }

  // Copies `bytes` from a device pointer inside one of the model's allocations (step buffers, state) to
  // host memory (synchronizes). For tests and debugging hooks.
  Status read_device(const void* src, void* dst, size_t bytes);

  // ---- sequences --------------------------------------------------------------------------------
  // Takes a free slot, zeroes its conv state, error word and sampler history, and allocates every KV
  // block positions [0, cap) can need. Fails if no slot or not enough blocks are free.
  Result<int> add_sequence(int cap);
  Status remove_sequence(int seq);
  Status set_sample_params(int seq, const SampleParams& params);
  // Constrained sampling: the allow masks of the next sample, one per row (sampling::kMaskWords words in
  // the sampler's layout; nullptr leaves that row as it is). Row b is decode row b of the next
  // decode_step, and row 0 is the sample at the end of the next prefill. Only rows whose SampleParams
  // have kSampleUseMask read their mask. The copy goes through one long-lived pinned buffer on the
  // model stream (synchronizes first); call it before the step it is for.
  Status set_allow_masks(const std::vector<const uint32_t*>& masks);
  int npast(int seq) const { return seqs_[seq].npast; }
  // Device error word of a sequence (synchronizes). Serving reads the words with the tokens (last_tokens, verify).
  Result<uint32_t> error_bits(int seq);
  // The ids the sequence has sampled so far (prefill's last sample and every decode step), from the
  // device token log (synchronizes).
  Result<std::vector<int32_t>> generated(int seq);
  // The last sampled id of each sequence (synchronizes). One pinned copy on the model stream for all of them: a
  // synchronous hipMemcpy per row costs about 60 us and leaves command records behind in the runtime.
  // `errors` (optional) gets the device error word of each sequence, from the same copy: the bits are sticky, so it
  // covers every step the sequence has run since add_sequence.
  Result<std::vector<int32_t>> last_tokens(const std::vector<int>& seqs, std::vector<uint32_t>* errors = nullptr);

  // ---- prefill: append `n` tokens to a sequence, in chunks -------------------------------------
  Status prefill(int seq, const int32_t* ids, int n, const PrefillOptions& options, PrefillResult* result);

  // ---- decode --------------------------------------------------------------------------------------
  // Sets the decode batch: row b = seqs[b] (distinct, admitted, prefilled). The rows' first input ids
  // are the sequences' last sampled tokens (device to device).
  Status decode_set_batch(const std::vector<int>& seqs);
  // One decode step of the batch set above: one graph replay (ModelOptions::graphs) or the launchers.
  Status decode_step(const DecodeStepOptions& options = DecodeStepOptions());
  // Graph nodes of the decode step graph for the current batch (captures it if needed).
  Result<size_t> decode_graph_nodes();
  // Captures the decode graphs of the current batch for every KV-length bucket up to `max_len`
  // positions, so no capture happens inside a timed loop.
  Status warm_decode_graphs(int max_len);
  // Per-component timing of one decode token at the current batch and positions. Destroys the
  // sequences' state (replays steps without advancing): use it on throwaway sequences.
  Status profile_decode(int reps, DecodeProfile* out);
  // Per-launcher timing of one decode step in place (DecodeTrace). Same caveat as profile_decode.
  Status trace_decode(int reps, DecodeTrace* out);

  // ---- speculative decoding (src/model/verify.cpp) ---------------------------------------------------
  // Captures the drafter's target hidden states (CaptureView) on every later prefill chunk and verify step and
  // calls `fn` after each (nullptr: off; plain decode steps never capture). Prefill chunks then also run the
  // final norm at every position (one extra launch).
  Status set_capture(CaptureFn fn);
  // Device [max_seqs]: the last sampled token of each sequence (the next input; the drafter's anchor).
  const int32_t* last_tokens_device() const { return last_tok_; }
  // One verify round: runs [anchor, d_1..d_k] of every row through the target as one chunk,
  // samples each position with the row's SampleParams on the device and accepts drafts while they equal the
  // sample (exact for every sampling setting, greedy drafts), commits d_1..d_a and the next token y, and rolls
  // the target state back to n + a + 1 positions (KV by position, local rings restored, conv frames kept).
  // Synchronizes once to return the accepted counts and tokens (a few ints per row). The caller keeps k below the
  // tokens a row may still emit (max_tokens): every committed token has been fed except the last, as in plain
  // decoding, so npast stays prompt + committed - 1.
  Status verify(const VerifyOptions& options, VerifyResult* result);

 private:
  struct SeqState {
    bool used = false;
    int cap = 0;
    int npast = 0;
    std::vector<int32_t> blocks;  // every block id the sequence owns
    SampleParams params{};
  };
  struct BatchArrays {  // device arrays of one StepBatch kind, plus its pinned host staging
    backend::Buffer dev;
    backend::Buffer host;  // pinned, same layout
    StepBatch batch;       // pointers into dev
    int32_t* h_row_seq = nullptr;
    int32_t* h_row_npast = nullptr;
    int32_t* h_row_ntok = nullptr;
    int32_t* h_row_tok0 = nullptr;
    int32_t* h_row_logit = nullptr;
    int32_t* h_tok_row = nullptr;
    int32_t* h_tok_pos = nullptr;
    int32_t* h_input_ids = nullptr;
    int32_t* h_image_row = nullptr;
    int32_t* d_image_row = nullptr;
    int rows_cap = 0, tokens_cap = 0;
  };
  // Which launches enqueue_step emits (profiling builds graphs of one component each).
  enum Part : unsigned {
    kPartEmbed = 1u << 0,
    kPartAttnInput = 1u << 1,
    kPartProject = 1u << 2,
    kPartAttention = 1u << 3,
    kPartOutProj = 1u << 4,
    kPartMlpInput = 1u << 5,
    kPartRoute = 1u << 6,
    kPartExperts = 1u << 7,
    kPartHead = 1u << 8,
    kPartSample = 1u << 9,
    kPartAdvance = 1u << 10,  // the step_end kernel (positions, token log)
    kPartAll = 0xffffffffu,
  };

  Inkling2MiniModel(backend::Device& device, const Inkling2MiniOptions& options) : dev_(device), opt_(options) {}
  Status init(const weights::WeightFile& file);
  Status init_loaded(weights::DeviceModel&& dm);
  Status pack_qkv();
  Result<void*> alloc(size_t bytes, bool zero = true);
  Status init_batch_arrays(BatchArrays* a, int rows, int tokens);
  Status upload_batch(BatchArrays* a, int rows, int tokens);  // sync copy of the host staging
  VisitCtx ctx(int visit, const StepBatch* batch);
  Status enqueue_visits(const StepBatch& batch, const VisitHook* hook, unsigned parts);
  Status enqueue_head(const StepBatch& batch, int rows, const SampleParams* params, bool sample, unsigned parts);
  Status enqueue_decode_step(int rows_bucket, int kv_bucket, unsigned parts);
  Status run_prefill_chunk(int seq, const int32_t* ids, int t0, int T, const PrefillOptions& o,
                           const std::vector<std::pair<int, int>>& want, PrefillResult* r, bool last);
  Status gather_logits(int seq, const std::vector<int>& token_rows, std::vector<float>* dst,
                       const std::vector<int>& dst_index);
  // speculative decoding (verify.cpp)
  Status capture_visit(int visit, const StepBatch& batch);
  Status capture_prefill_chunk(int seq, int npast, int T);
  Status init_verify();
  Result<backend::Buffer*> find_alloc(const void* p, size_t* off);
  Result<backend::Graph*> decode_graph(int rows_bucket, int kv_bucket, unsigned parts);
  int kv_bucket() const;
  // Tracing (trace_decode): while trace_labels_ is set, mark() enqueues a time stamp after a launcher.
  Status mark(const char* name, int visit);

  backend::Device& dev_;
  Inkling2MiniOptions opt_;
  weights::DeviceModel dm_;
  std::unique_ptr<backend::Stream> stream_;
  std::vector<backend::Buffer> allocs_;

  // state
  KvCacheView kv_{};
  ConvStateView conv_{};
  SeqTable seqtab_{};
  int num_blocks_ = 0;
  std::vector<int32_t> free_blocks_;
  std::vector<SeqState> seqs_;
  int32_t* local_table_ = nullptr;   // device [max_seqs][40][64]
  int32_t* global_table_ = nullptr;  // device [max_seqs][8][global_blocks]
  int32_t* d_cap_ = nullptr;
  uint32_t* d_error_ = nullptr;      // device [max_seqs], right after last_tok_ in one buffer (last_tokens copies both)
  // Tickets of the decode tail fusions (zero at rest), kFuseSync* words.
  static constexpr int kFuseSyncWords = 64;
  static constexpr int kFuseSyncMlpRead = 0;
  static constexpr int kFuseSyncRouteGateUp = 16;  // 11 words
  uint32_t* fuse_sync_ = nullptr;
  // sampler state
  uint16_t* counts_ = nullptr;
  uint32_t* seen_ = nullptr;
  uint64_t* rng_step_ = nullptr;
  int32_t* bias_ids_ = nullptr;
  float* bias_values_ = nullptr;
  SampleParams* d_params_ = nullptr;     // [max_batch] decode rows
  SampleParams* d_params_pf_ = nullptr;  // [1] prefill / head row
  uint32_t* allow_mask_ = nullptr;       // [max_batch][kMaskWords] constrained-sampling masks (set_allow_masks)
  backend::Buffer h_mask_;               // pinned staging, same layout
  backend::Buffer h_params_;             // pinned staging [max_batch]
  backend::Buffer h_last_;               // pinned staging [2][max_seqs]: last tokens, error words
  uint64_t token_reads_ = 0;
  uint64_t recycle_every_ = 0;           // token reads between stream replacements (TWOSTROKE_STREAM_RECYCLE, 0: never)
  int32_t* out_token_ = nullptr;         // [max_batch]
  int32_t* last_tok_ = nullptr;          // [max_seqs] last sampled id per sequence
  int32_t* tok_log_ = nullptr;           // [max_seqs][max_context] sampled ids per sequence
  int32_t* tok_count_ = nullptr;         // [max_seqs]
  int32_t* prompt_dev_ = nullptr;        // [max_context] prompt ids for seed_history

  StepBuffers buf_{};
  int moe_tiles16_ = 0, moe_tiles64_ = 0;
  BatchArrays pf_;    // prefill batch (1 row, chunk tokens)
  BatchArrays dec_;   // decode batch (max_batch rows)
  BatchArrays head_;  // head-gather batch (max_batch rows, any token rows)
  std::vector<int> dec_seqs_;
  int dec_rows_bucket_ = 0;
  std::map<std::tuple<int, int, unsigned>, std::unique_ptr<backend::Graph>> graphs_;
  // images of the prefill in progress
  std::vector<int32_t> o_image_rows_;
  backend::Buffer image_buf_;
  const uint16_t* image_features_ = nullptr;
  // speculative decoding (verify.cpp)
  CaptureFn capture_fn_;
  bool capture_on_ = false;          // set while a prefill chunk / verify step enqueues its visits
  uint16_t* cap_h_[3] = {};          // [capacity_tokens][2304] visit captures
  uint16_t* cap_final_ = nullptr;    // [capacity_tokens][2304] final normed states
  BatchArrays cap_head_;             // head-only batch over every chunk position (capacity_tokens rows)
  bool verify_ready_ = false;
  BatchArrays ver_;                  // verify batch (max_batch rows, max_batch * kMaxVerifyTokens tokens)
  BatchArrays ver_head_;             // its head batch (position-major rows)
  uint16_t* ver_raw_ = nullptr;      // [rows * T][kLogitsLd] bf16
  float* ver_logits_ = nullptr;      // [rows * T][kLogitsLd] f32, position-major
  void* ring_save_ = nullptr;
  SampleParams* ver_params_ = nullptr;  // [max_batch]
  int32_t* ver_live_ = nullptr;      // [max_batch] sampler row_seq (live rows)
  int32_t* ver_out_ = nullptr;       // [max_batch] sampled ids
  int32_t* ver_next_ = nullptr;      // [max_batch] sampler next_ids scratch
  int32_t* ver_accept_ = nullptr;    // [max_batch]
  int32_t* ver_commit_ = nullptr;    // [max_batch][kMaxVerifyTokens]
  backend::Buffer ver_host_;         // pinned readback: accepted + committed
  using VerifyGraphKey =
      std::tuple<int, int, int, bool, bool, const int32_t*, int, std::vector<int32_t>>;
  std::map<VerifyGraphKey, std::unique_ptr<backend::Graph>> verify_graphs_;
  // tracing
  uint64_t* trace_buf_ = nullptr;  // device [kTraceMax] stamps
  std::vector<std::pair<std::string, int>>* trace_labels_ = nullptr;
};

}  // namespace model
}  // namespace ts
