// The DSpark drafter of Inkling 2 Mini on the GPU.
//
// Weights: a drafter .2sw file (weights/drafter_convert.h), uploaded once; the target's embedding, embed_norm
// and LM head (Q8G) are shared through model::ModelWeights.
//
// Context state per sequence, filled from the target captures of every prefill chunk and verify
// step (Drafter::consume, called from model::Model's CaptureFn on the model stream):
//  - context K (RoPE applied) and V of each drafter layer: layer 1 keeps every position, layers 0 and 2 a ring
//    of kCtxRing positions (>= 1024 + the verify chunk, so the positions of a rejected suffix never evict a
//    position the next draft step needs);
//  - C_M (the Markov segment G = C_M[p - 1]) in a ring of cm_slots positions.
// Positions a verify step processed but did not keep are simply overwritten by the next one: a draft step at
// anchor p reads context positions < p only, so the drafter needs no rollback.
//
// A draft step for R rows (row r = sequence seq[r] at anchor position pos[r]; several rows may name the same
// sequence, e.g. many anchors of one text in the acceptance test): one block pass over S = max(8, k + 1) slots
// (anchor + mask slots, 3 decoder layers, final norm), then k Markov steps, each with one target LM-head GEMV
// and an on-device argmax (greedy drafts). Everything is device data, so a step can be replayed as a graph.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <tuple>
#include <vector>

#include "backend/backend.h"
#include "core/status.h"
#include "kernels/dense/dense.h"
#include "blocks/inkling2/layout.h"
#include "blocks/inkling2/inkling2_mini.h"
#include "weights/file.h"

namespace ts {
namespace spec {

using kernels::dense::DenseWeights;

constexpr int kDHidden = 2304;
constexpr int kDLayers = 3;
constexpr int kDHeads = 24;
constexpr int kDKvHeads = 8;
constexpr int kDHeadDim = 128;
constexpr int kDQ = kDHeads * kDHeadDim;      // 3072
constexpr int kDKv = kDKvHeads * kDHeadDim;   // 1024
constexpr int kDQkv = kDQ + 2 * kDKv;         // 5120
constexpr int kDInter = 9216;
constexpr int kRank = 256;                    // markov_rank
constexpr int kZ = 2 * kRank + 2 * kDHidden;  // 5120: [s; e; Y; G]
constexpr int kTrainedSlots = 8;              // block_size: anchor + 7 mask slots
constexpr int kMaxDraft = 8;                  // proposals per step (8 = anchor plus 8 proposals, a block of 9)
constexpr int kMaxSlots = kMaxDraft + 1;
constexpr int kCtxWindow = 1024;              // layers 0 and 2 see context positions p - t < 1024
constexpr int kCtxRing = 2048;                // ring positions of layers 0 and 2 (power of two)
constexpr double kRopeTheta = 1e6;
constexpr float kDEps = 1e-6f;

struct DrafterLayer {
  DenseWeights qkv, kv_ctx, o, gate, up, down;  // BF16
  const float* dflare_norm = nullptr;           // f32 [2304] (device)
  const float* in_norm = nullptr;
  const float* post_norm = nullptr;
  const float* q_norm = nullptr;                // f32 [128]
  const float* k_norm = nullptr;
  const float* k_norm_ctx = nullptr;
};

struct DrafterWeights {
  DrafterLayer layers[kDLayers];
  const float* mask_embed = nullptr;   // f32 [2304] (exact upcast of the bf16 tensor)
  const float* norm = nullptr;         // f32 [2304]
  const float* alpha = nullptr;        // f32 [4][4] softmax of each fuse_weight row (consumer c, capture j)
  float alpha_host[4][4] = {};
  const uint16_t* markov_code = nullptr;  // bf16 [201024][256] markov_w1 rows
  DenseWeights rnn;                       // BF16 [768][5120]
  const float* rnn_bias = nullptr;        // f32 [768]
  DenseWeights hidden_out;                // BF16 [2304][256]
  const float* hidden_bias = nullptr;     // f32 [2304]
  const float* markov_norm = nullptr;     // f32 [2304]
};

struct DrafterOptions {
  int max_seqs = 16;       // sequence slots (the model's slot ids)
  int max_context = 32768; // positions per sequence (layer 1 context and, with keep_all_cm, C_M)
  int max_rows = 16;       // rows of one draft step
  int max_tokens = 2048;   // token rows of one capture (the model's prefill chunk)
  bool keep_all_cm = false;  // C_M of every position (acceptance test: anchors anywhere); else the last 16
  bool g_zero = false;     // alternative: the Markov segment G = 0
  bool causal_block = false;  // alternative: causal attention inside the block
  int window = kCtxWindow; // window of layers 0 and 2
};

struct DraftArgs {
  std::vector<int> seq;            // [rows] sequence slot
  std::vector<int> pos;            // [rows] anchor position p (context = positions 0..p-1)
  const int32_t* anchor_ids = nullptr;  // device [rows] anchor token ids, or
  const int32_t* last_tok = nullptr;    // device [max_seqs] (the model's last sampled tokens): anchor = last_tok[seq]
  int k = 7;                       // proposals 1..kMaxDraft
  // Teacher forcing (acceptance test): Markov step j > 1 takes forced[r * forced_ld + j - 2] as the previous token
  // instead of the drafted d_{j-1}.
  const int32_t* forced = nullptr;
  int forced_ld = 0;
  // Optional statistics: for target ids t[r * target_ld + j - 1], logp[r][j - 1] = log softmax(l_j)(t) at T = 1.
  const int32_t* target = nullptr;
  int target_ld = 0;
};

class Drafter {
 public:
  ~Drafter();
  Drafter(const Drafter&) = delete;
  Drafter& operator=(const Drafter&) = delete;

  // Uploads the drafter weights and allocates the context state. `target` must outlive the drafter. Work runs
  // on `stream` (the model's stream, so captures and verify steps are ordered with it).
  static Result<std::unique_ptr<Drafter>> create(backend::Device& device, backend::Stream& stream,
                                                 const weights::WeightFile& file, const model::ModelWeights& target,
                                                 const DrafterOptions& options);

  const DrafterOptions& options() const { return opt_; }
  const DrafterWeights& weights() const { return w_; }
  size_t device_bytes() const { return device_bytes_; }

  // Appends the context K/V and C_M of every token row of a capture (enqueue only). The CaptureFn of
  // model::Model::set_capture: model.set_capture([&](const model::CaptureView& v) { return d->consume(v); }).
  Status consume(const model::CaptureView& v);

  // One draft step (enqueue only; eager launches, or one graph replay per (rows, k) with graphs on).
  Status draft(const DraftArgs& args);
  void set_graphs(bool on) { graphs_ = on; }

  // Results of the last draft step, device memory, row stride kMaxDraft.
  const int32_t* drafts() const { return drafts_; }  // [rows][kMaxDraft] d_1..d_k
  const float* logp() const { return logp_; }        // [rows][kMaxDraft] (with DraftArgs::target)
  const float* pmax() const { return pmax_; }        // [rows][kMaxDraft] q_j(d_j) at temperature 1
  // Copies the last step's drafts / logp of `rows` rows to the host (synchronizes; small).
  Status read_results(int rows, std::vector<int32_t>* drafts, std::vector<float>* logp);

 private:
  Drafter(backend::Device& device, backend::Stream& stream, const model::ModelWeights& target, const DrafterOptions& o)
      : dev_(device), stream_(stream), target_(target), opt_(o) {}
  Status init(const weights::WeightFile& file);
  Result<void*> alloc(size_t bytes);
  Status enqueue_draft(int rows, int k, bool forced, bool target);
  Result<backend::Buffer*> find_alloc(const void* p, size_t* off);

  backend::Device& dev_;
  backend::Stream& stream_;
  const model::ModelWeights& target_;
  DrafterOptions opt_;
  DrafterWeights w_;
  backend::Buffer wbuf_;              // the .2sw data section
  std::vector<backend::Buffer> allocs_;
  size_t device_bytes_ = 0;
  bool graphs_ = false;

  // context state
  uint16_t* ctx_[kDLayers] = {};     // bf16 [max_seqs][positions][2][1024]: K (RoPE) then V
  int ctx_positions_[kDLayers] = {};
  uint16_t* cm_ = nullptr;           // bf16 [max_seqs][cm_slots][2304]
  int cm_slots_ = 16;
  // capture scratch
  uint16_t* fused_ = nullptr;        // bf16 [max_tokens][4][2304] C_0, C_1, C_2, C_M
  uint16_t* kvraw_ = nullptr;        // bf16 [max_tokens][2048]
  int32_t* tok_meta_ = nullptr;      // device [3][max_tokens]: seq, pos, final row
  backend::Buffer tok_meta_host_;
  // draft-step scratch
  int32_t* row_meta_ = nullptr;      // device [3][max_rows]: seq, pos, (unused)
  backend::Buffer row_meta_host_;
  float* x_ = nullptr;               // f32 [rows * S][2304] block stream
  uint16_t* a_ = nullptr;            // bf16 [rows * S][2304] normed input
  uint16_t* qkv_ = nullptr;          // bf16 [rows * S][5120]
  uint16_t* att_ = nullptr;          // bf16 [rows * S][3072]
  uint16_t* mlp_ = nullptr;          // bf16 [rows * S][9216]
  uint16_t* y_ = nullptr;            // bf16 [rows * S][2304] final-normed backbone hidden
  uint16_t* z_ = nullptr;            // bf16 [rows][5120]
  float* rnn_out_ = nullptr;         // f32 [rows][768]
  float* state_ = nullptr;           // f32 [rows][256]
  uint16_t* yhat_ = nullptr;         // bf16 [rows][2304]
  uint16_t* raw_ = nullptr;          // bf16 [rows][kLogitsLd]
  float* logits_ = nullptr;          // f32 [rows][kLogitsLd]
  int32_t* drafts_ = nullptr;        // [rows][kMaxDraft]
  float* logp_ = nullptr;            // [rows][kMaxDraft]
  float* pmax_ = nullptr;            // [rows][kMaxDraft]
  // Factored draft LM head: LM_head * (y + b_out) batched once + precomputed (LM_head * W_out) * tanh(o).
  bool factored_head_ = false;
  DenseWeights m_proj_;              // Q8_g128 [kVocab][kRank]
  uint16_t* y_bias_ = nullptr;       // bf16 [rows * kMaxDraft][kDHidden]
  float* base_logits_ = nullptr;     // f32 [kMaxDraft * rows][kLogitsLd]
  uint16_t* markov_u_ = nullptr;     // bf16 [rows][kRank]
  // the step's pointer arguments (graph replays need them fixed): copied into these device slots
  const int32_t* cur_anchor_ids_ = nullptr;
  const int32_t* cur_last_tok_ = nullptr;
  const int32_t* cur_forced_ = nullptr;
  int cur_forced_ld_ = 0;
  const int32_t* cur_target_ = nullptr;
  int cur_target_ld_ = 0;
  std::map<std::tuple<int, int, int, const void*, const void*, const void*, const void*>, std::unique_ptr<backend::Graph>>
      graphs_map_;
};

}  // namespace spec
}  // namespace ts
