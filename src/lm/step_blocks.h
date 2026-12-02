// What the core needs from the device code of a model: three small interfaces whose per-step calls only queue work on
// the stream (no synchronize, allocation or copy), so a decode step can be captured. The core owns the batch arrays,
// the sequence state, the KV pool, the graphs and the reads; the blocks own their scratch memory.
//
//   ForwardModel  a family's recipe over the shared blocks: ids to logits
//   Sampler       logits to ids, with its own per-sequence history
//   CoreOps       two kernels without any model size
//
// allocate() is called once, before the KV pool takes what is left of the device memory, and clears what it allocates
// when that matters. It may use the stream; the core synchronizes after it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include "backend/backend.h"
#include "blocks/state.h"
#include "blocks/step.h"
#include "core/status.h"
#include "vision/image.h"

namespace ts {
namespace engine {
class Engine;
}
namespace lm {
struct LmEngineOptions;

struct Limits {
  int max_seqs = 0;     // sequence slots
  int max_rows = 0;     // rows of one step (decode batch)
  int max_tokens = 0;   // token rows of one step (max of the prefill chunk and max_rows)
  int max_context = 0;
};

struct ModelShape {
  int embed_rows = 0;   // valid input ids are [0, embed_rows)
  int sample_rows = 0;  // ids that may be sampled: [0, sample_rows) (the logits of other rows are never read)
  int logits_ld = 0;    // floats a logits row takes
};

struct ForwardArgs {
  blocks::StepView step;
  blocks::SeqView seqs;
  blocks::KvView kv;
  blocks::FixedView fixed;
  float* logits = nullptr;  // [rows][logits_ld], written for rows with row_logit >= 0; null: no head in this step
  // Optional GDN per-step checkpoint buffer for speculative verify (row 0 only).
  void* save_steps = nullptr;
  size_t save_step_stride = 0;
  int save_max_steps = 0;
  // Optional vision embedding override table (used when step.embed_row != nullptr).
  const uint16_t* embed_table = nullptr;
  int embed_rows = 0;
  int embed_ld = 0;
};

struct MtpDraftArgs {
  blocks::StepView step;       // decode step (rows=1, tokens=1) for the MTP layer's KV position
  blocks::SeqView seqs;
  blocks::KvView kv;
  int seq = 0;                 // sequence slot (for last_hidden_[seq])
  bool use_last_hidden = true; // true on draft 0 (backbone hidden), false on drafts 1..K-1 (prev MTP hidden)
  float* logits = nullptr;     // [1][logits_ld]
  int32_t* out_id = nullptr;   // optional device int32: if non-null, writes argmax(logits[0..sample_rows))
};

class ForwardModel {
 public:
  virtual ~ForwardModel() = default;
  virtual ModelShape shape() const = 0;
  virtual blocks::StateLayout state() const = 0;
  virtual Status allocate(backend::Device& device, backend::Stream& stream, const Limits& limits) = 0;
  // All layers and, with args.logits, the head. Queues only.
  virtual Status forward(backend::Stream& stream, const ForwardArgs& args) = 0;
  // The head alone, over the token rows of the last forward (step.row_logit, step.rows of them). For scoring a prompt.
  virtual Status head(backend::Stream&, const ForwardArgs&) { return unimplemented("this model has no separate head"); }
  // Native Multi-Token Prediction (MTP) drafter hooks.
  virtual bool has_mtp() const { return false; }
  virtual Status mtp_draft(backend::Stream&, const MtpDraftArgs&) { return unimplemented("this model has no MTP"); }
  // Fast greedy argmax over `rows` rows of `logits` ([rows][ld], checking [0, sample_rows)) into device `out_ids[rows]`.
  virtual Status argmax_logits(backend::Stream&, const float*, int /*rows*/, int /*ld*/, int32_t* /*out_ids*/) {
    return unimplemented("this model has no argmax_logits");
  }
  // After a prefill/decode/verify forward, copies token `tok_idx` of the last forward's hidden states
  // into `last_hidden_[seq]` so the next MTP draft starts from the accepted position.
  virtual Status commit_verify_hidden(backend::Stream&, int /*seq*/, int /*tok_idx*/) { return Status::ok(); }
  // Multimodal vision hooks.
  virtual bool supports_images() const { return false; }
  virtual int image_token_id() const { return -1; }
  virtual int embed_width() const { return 0; }
  virtual Status encode_images(const std::vector<vision::Image>&, std::vector<uint16_t>*,
                               std::vector<std::pair<int, int>>*) {
    return unimplemented("this model does not accept images");
  }
};

// One sequence's sampling, as plain values. The device form is the sampler's own (encode()).
constexpr int kMaxTopLogprobs = 20;

struct SampleParams {
  float temperature = 0.0f;  // 0 = greedy
  float top_p = 1.0f;
  float min_p = 0.0f;
  float presence_penalty = 0.0f;
  float frequency_penalty = 0.0f;
  float repetition_penalty = 1.0f;
  int top_k = 0;
  uint64_t seed = 0;
  bool use_mask = false;  // the row's allow mask applies
  bool ban = false;       // the sampler's banned ids apply
  int logprobs = -1;      // < 0: none; else the log-probability of the sampled id and this many alternatives (device
                          // log-probabilities only, at most kMaxTopLogprobs)
};

struct SampleArgs {
  blocks::StepView step;           // rows with row_seq < 0 or row_logit < 0 are skipped
  blocks::SeqView seqs;
  const float* logits = nullptr;   // [rows][logits_ld], not changed
  const void* params = nullptr;    // [rows][params_bytes()], read on the device at run time
  const uint32_t* allow_mask = nullptr;  // [rows][mask_words()]: bit (id & 31) of word (id >> 5) set = allowed
  int32_t* out_token = nullptr;    // [rows]
  // Set when the sampler has device log-probabilities; written for rows whose parameters ask.
  float* out_logprob = nullptr;    // [rows]
  int32_t* top_ids = nullptr;      // [rows][kMaxTopLogprobs], best first, -1 past the vocabulary
  float* top_logprobs = nullptr;   // [rows][kMaxTopLogprobs]
};

class Sampler {
 public:
  virtual ~Sampler() = default;
  virtual int mask_words() const = 0;       // (sample_rows + 31) / 32, or 0: no masks
  virtual bool can_ban() const = 0;         // it was built with banned ids
  // Log-probabilities are made on the device, of the raw logits (SampleParams::logprobs). Without it the core reads the
  // logits rows that ask.
  virtual bool device_logprobs() const { return false; }
  virtual size_t params_bytes() const = 0;  // device bytes of one row's parameters
  virtual void encode(const SampleParams& params, void* out) const = 0;
  virtual Status allocate(backend::Device& device, backend::Stream& stream, const Limits& limits,
                          const ModelShape& shape) = 0;
  // Clears a slot's history: counts, seen ids and the random position. Queues only.
  virtual Status reset(backend::Stream& stream, int seq) = 0;
  // Marks n prompt ids (a device array) as seen, on top of what the slot has. Queues only.
  virtual Status add_prompt(backend::Stream& stream, int seq, const int32_t* ids, int n) = 0;
  // Samples and updates each live row's history. Non-finite logits set the error bit. Queues only.
  virtual Status sample(backend::Stream& stream, const SampleArgs& args) = 0;
};

class CoreOps {
 public:
  virtual ~CoreOps() = default;
  // input_ids[b] = last_tok[row_seq[b]], 0 for inactive rows.
  virtual Status gather_inputs(backend::Stream& stream, int rows, const int32_t* row_seq, const int32_t* last_tok,
                               int32_t* input_ids) = 0;
  // After the sampler, for every row with row_seq[b] >= 0: last_tok[row_seq[b]] = out_token[b]; with next_ids (decode)
  // also row_npast[b] += 1, tok_pos[b] += 1 and next_ids[b] = out_token[b]. Other rows are not touched.
  virtual Status step_end(backend::Stream& stream, int rows, const int32_t* row_seq, const int32_t* out_token,
                          int32_t* last_tok, int32_t* row_npast, int32_t* tok_pos, int32_t* next_ids) = 0;
};

// A model ready for the core, and its facts. family::create() makes it.
struct LmModel {
  std::string id;             // e.g. "qwen3-8b"
  int max_context = 0;        // the model's own maximum
  int prefill_chunk = 2048;   // the family's default
  int max_prefill_chunk = 0;  // the device code's limit (0: none): the core never feeds more at once
  size_t kv_auto_limit = 0;   // the family's limit of the automatic KV pool (0: none)
  std::unique_ptr<ForwardModel> forward;
  std::unique_ptr<Sampler> sampler;
  std::unique_ptr<CoreOps> ops;
  // Optional custom engine factory for families with specialized hipGraph/MoE/speculative runners
  // (e.g. Inkling 2 Mini) that plug directly into sched::Scheduler via create_lm_engine().
  std::function<Result<std::unique_ptr<engine::Engine>>(backend::Device&, LmEngineOptions)> create_engine;
};

}  // namespace lm
}  // namespace ts
