// Independent CPU reference forward pass of Inkling 2 Mini (text decoder), written from
// the published model description only. Plain C++17, fp32 arithmetic with the bf16 rounding points the description
// prescribes. It reads the original safetensors checkpoint directly (mmapped) and dequantizes the
// NVFP4 / MXFP8 experts on the fly (W13 row interleave).
//
// This is a correctness reference for the GPU engine, not a fast path: one sequence, unpadded,
// layer-major over the T tokens of a call. The same function does a whole-prompt forward (fresh
// cache, T = n), chunked prefill and one-token decode.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/status.h"
#include "ref/gemm.h"
#include "ref/io.h"

namespace ts {
namespace ref {

// Model dimensions (asserted against config.json and the checkpoint at load).
constexpr int64_t kD = 2304;      // hidden size
constexpr int64_t kLayers = 24;
constexpr int64_t kHeads = 24;
constexpr int64_t kKvHeads = 8;
constexpr int64_t kHeadDim = 128;
constexpr int64_t kQDim = kHeads * kHeadDim;    // 3072
constexpr int64_t kKvDim = kKvHeads * kHeadDim; // 1024
constexpr int64_t kRelDim = 16;
constexpr int64_t kRelExtent = 1024;
constexpr int64_t kWindow = 1024;
constexpr int64_t kExperts = 128;
constexpr int64_t kTopK = 8;
constexpr int64_t kInter = 1152;
constexpr int64_t kVocab = 200058;  // unpadded vocabulary (head rows kept)
constexpr int64_t kVocabPadded = 201024;
constexpr int64_t kGateRank = 64;
constexpr int64_t kSlots = 48;
constexpr int64_t kVisits = 48;
constexpr int64_t kLoopStart = 6, kLoopEnd = 18, kPasses = 3;

// Row-major float matrix.
struct Mat {
  int64_t rows = 0, cols = 0;
  std::vector<float> v;
  Mat() = default;
  Mat(int64_t r, int64_t c) : rows(r), cols(c), v(static_cast<size_t>(r * c), 0.0f) {}
  float* row(int64_t i) { return v.data() + i * cols; }
  const float* row(int64_t i) const { return v.data() + i * cols; }
  float* data() { return v.data(); }
  const float* data() const { return v.data(); }
};

// Where visit v runs: physical layer, pass (0 = not a loop layer, 1..3) and cache slot.
struct VisitInfo {
  int layer;
  int pass;
  int slot;
};
VisitInfo visit_info(int visit);

// Per-sequence state of one cache slot. K/V keep every position (absolute index =
// position); local slots only ever read the last 1024 (any retention >= 1023 is the same math).
struct SlotState {
  std::vector<float> k, v;               // [positions, 1024], bf16-valued
  std::array<std::vector<float>, 4> conv;  // conv histories 0..3 (k, v, attn_sconv, mlp_sconv), [3, width], oldest first
};

struct Cache {
  int64_t n = 0;  // tokens processed so far (position of the next token)
  std::vector<SlotState> slots;
  Cache();
  void reset();
};

// Receives intermediate tensors. visit = -1 for the per-call tensors outside the visits
// ("embed", "final_read", "final_normed", "logits") and for the messages ("msg.<visit>").
class Tap {
 public:
  virtual ~Tap() = default;
  virtual bool wants(int visit, const std::string& name) const = 0;
  virtual void tensor(int visit, const std::string& name, const Mat& m) = 0;
};

struct LayerWeights;

class Model {
 public:
  Model();
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  // dir holds config.json and model-00001-of-00001.safetensors.
  Status load(const std::string& dir);

  // Runs the T = ids.size() new tokens on top of `cache` (positions cache.n ..), advances
  // cache.n by T and returns logits [n_logits, kVocab] for the last n_logits positions
  // (after the softcap, fp32).
  Mat forward(Cache& cache, const std::vector<int64_t>& ids, int64_t n_logits, Tap* tap = nullptr) const;

  // Pieces, exposed for teacher-forced checks against per-visit dumps.
  Mat embed(const std::vector<int64_t>& ids) const;  // normed embedding E, bf16-valued [T, D]
  // One layer visit for T tokens at positions cache.n .. cache.n + T - 1. `blocks` is
  // the block list it receives (a boundary visit pushes x_in onto it). msgs: [T, 4 * D] in
  // role order (q, k, v, mlp) on loop passes 2 and 3, otherwise nullptr. Writes the slot's KV
  // and conv state; does not advance cache.n.
  Mat run_visit(int visit, Cache& cache, const Mat& x_in, std::vector<Mat>& blocks, const Mat* msgs,
                Tap* tap = nullptr) const;
  // The 4 message rows of loop layer j (0..11) over the previous pass's [A, C]: [T, 4 * D].
  Mat messages(int j, const Mat& a_prev, const Mat& c_prev) const;
  // Final depth read over sources (blocks then partial), fp32 [T, D].
  Mat final_read(const std::vector<const Mat*>& sources) const;
  // Final norm (fp32, before the bf16 rounding) of the given rows.
  Mat final_norm(const Mat& y) const;
  // LM head + softcap on bf16-rounded normed rows.
  Mat head(const Mat& normed) const;

 private:
  Mat attention(const LayerWeights& L, int visit, SlotState& slot, int64_t n0, const Mat& uq, const Mat& uk,
                const Mat& uv, Tap* tap) const;
  Mat moe(const LayerWeights& L, int visit, const Mat& x, Tap* tap) const;
  Mat gate(const LayerWeights& L, int role, const Mat& h, const Mat& m) const;

  SafetensorsFile file_;
  std::vector<std::unique_ptr<LayerWeights>> layers_;
  Bf16Rows embed_, unembed_;
  const uint16_t* embed_norm_ = nullptr;
  const uint16_t* final_norm_ = nullptr;
  std::vector<std::vector<float>> attn_queries_;  // per layer (empty for layer 0), nq * D
  std::vector<std::vector<float>> mlp_queries_;   // per layer, D
  std::vector<float> output_query_;               // D
  std::vector<float> msg_queries_;                // [12][4][D], role order q, k, v, mlp
};

// Helpers shared with the tests.
// Static causal conv over T rows: taps w [width, 4] (tap 3 = current),
// history [3, width] (oldest first, updated in place). Returns bf16-valued output.
Mat static_conv(const Mat& z, const float* w, std::vector<float>& hist);
// tau(p) of the global layers.
float log_scale_tau(int64_t p);

}  // namespace ref
}  // namespace ts
