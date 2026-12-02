// Independent CPU reference of the plain Qwen3 family (dense text decoder), written from
// the published model description only. Plain C++17. BF16 weights are upcast exactly; everything else is
// FP32, with no rounding to BF16 anywhere. Sizes come from a Config value, so one build runs every size.
//
// The points the model description leaves open are switches in Conventions.
// The defaults are the settled answers; the other values exist so the test can show that they are wrong.
//
// One sequence, unpadded. The same forward() does a whole prompt, a chunk, or one decode step.
//
// Two ways to hold the weights, with the same arithmetic and so the same bits:
//   bind()         full mode: the tensors stay where the mapped files put them.
//   bind_stream()  layer streaming: nothing stays loaded. run_all() reads one layer with pread, takes every
//                  sequence through it and frees it, so a large model needs little memory (the largest of one
//                  layer and the head, plus the states of the sequences).
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "core/status.h"
#include "weights/safetensors.h"

namespace ts {
namespace ref {
namespace qwen3 {

struct Config {
  int64_t hidden = 0;    // D
  int64_t layers = 0;    // N_L
  int64_t heads = 0;     // H
  int64_t kv_heads = 0;  // G
  int64_t head_dim = 0;  // d
  int64_t ffn = 0;       // F
  int64_t vocab = 0;     // V, rows of the embedding and of the head
  double rms_eps = 0;
  double rope_theta = 0;
  bool tied_head = false;

  int64_t q_dim() const { return heads * head_dim; }
  int64_t kv_dim() const { return kv_heads * head_dim; }
  // Positive sizes, G divides H, d even; D, F and d are multiples of 16 (the matrix kernel needs that).
  Status validate() const;
};

// Reads the text of a config.json. Anything outside the plain family (biases, RoPE scaling, sliding
// windows, another activation) is refused.
Result<Config> parse_config(std::string_view json_text);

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

enum class LayerOrder {
  kSequential,  // a = x + Attn(N1 x); a + MLP(N2 a)
  kParallel,    // x + Attn(N1 x) + MLP(N2 x)
  kBranchNorm,  // a = x + N2(Attn(N1 x)); a + MLP(a)
};
enum class EpsPlace { kInside, kOutside, kMax };  // sqrt(m + e); sqrt(m) + e; max(sqrt(m), e)
enum class QkNorm { kRms, kLayerNorm, kL2, kNone };
enum class RopeLayout { kAdjacent, kHalfSplit };  // pair i = (2i, 2i + 1); pair i = (i, i + d/2)
enum class ScoreScale { kInvSqrtHeadDim, kOne, kInvHeadDim, kInvSqrtHiddenPerHead };
enum class Precision { kF64, kF32 };

struct Conventions {
  // transpose_*: read the matrix data with the first index fastest, instead of the last.
  bool transpose_q = false, transpose_k = false, transpose_v = false, transpose_o = false, transpose_mlp = false;
  int64_t position_start = 0, position_step = 1;
  float embed_scale = 1.0f, residual_scale = 1.0f, logit_scale = 1.0f, logit_cap = 0.0f;  // logit_cap 0: none
  LayerOrder order = LayerOrder::kSequential;
  EpsPlace eps_place = EpsPlace::kInside;
  double eps = -1.0;         // < 0: the config value
  bool interleaved_heads = false;  // head c takes c + H*j (c + G*j for k and v), not a contiguous run
  QkNorm qk_norm = QkNorm::kRms;
  double qk_eps = -1.0;            // < 0: the config value
  EpsPlace qk_eps_place = EpsPlace::kInside;
  bool norm_after_rope = false;
  RopeLayout rope_layout = RopeLayout::kHalfSplit;
  bool rope_negative = false;      // rotate by the opposite angle
  bool rope_reversed = false;      // pair i takes the frequency of pair d/2 - 1 - i
  double rope_theta = -1.0;        // < 0: the config value
  Precision rope_precision = Precision::kF64;  // p * theta_i in FP64 or FP32
  bool group_modulo = false;       // g(c) = c mod G instead of floor(c / (H / G))
  ScoreScale score_scale = ScoreScale::kInvSqrtHeadDim;
  bool silu_on_up = false;         // SiLU on the up projection instead of the gate
};

// Rotated keys and values, [tokens, G * d] each; every group's d values are contiguous.
struct LayerCache {
  std::vector<float> k, v;
};
struct Cache {
  int64_t n = 0;  // tokens processed so far (index of the next one)
  std::vector<LayerCache> layers;
};

// Receives intermediate states: (layer, name, rows = tokens of the call). layer -1: "embed", "final_norm".
// Per layer: "attn_out", "after_attn_add", "mlp_out", "after_mlp_add" (with kParallel: no "after_attn_add").
using Tap = std::function<void(int, const char*, const Mat&)>;

// One sequence of run_all.
struct Run {
  Conventions conv;
  std::vector<int64_t> ids;
  std::vector<int64_t> chunks;  // sizes of the calls the sequence is cut into, in order; empty: one call
  Tap tap;                      // once per call, as forward() does it
};

class Model {
 public:
  Model() = default;
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  // Binds every tensor of the model by name; the files stay owned by the caller and must outlive the
  // model. Missing, extra and wrongly shaped tensors are errors. A tied head that is also stored must equal
  // the embedding bit for bit.
  Status bind(const Config& config, const std::vector<const weights::SafetensorsFile*>& files);

  // The same checks (names, shapes, and a stored tied head), but the weights are read again from the files'
  // paths when needed. The files may be closed after this call.
  Status bind_stream(const Config& config, const std::vector<const weights::SafetensorsFile*>& files);
  bool streaming() const { return stream_; }

  // Streaming only (no effect in full mode): the pieces below that need a layer, or the head, work between
  // load and drop. One layer's bytes are read as a whole, and dropped from the page cache after the read.
  Status load_layer(int layer);
  void drop_layer(int layer);
  Status load_head();
  void drop_head();

  // Every run from its first token, with fresh caches, layer by layer: the final normed states of each, [T, D].
  // Equal to forward() on each, bit for bit, in both modes. `conv` is not used, each run has its own.
  Result<std::vector<Mat>> run_all(const std::vector<Run>& runs);

  const Config& config() const { return cfg_; }
  Conventions conv;  // may be changed between calls

  // Runs the new tokens on top of `cache` and returns the final normed states [T, D]. Full mode only.
  Mat forward(Cache& cache, const std::vector<int64_t>& ids, const Tap& tap = nullptr) const;
  // Logits [rows, V] of rows [row0, row0 + rows) of final normed states.
  Mat head(const Mat& normed, int64_t row0, int64_t rows) const;

  // Pieces, for teacher-forced checks. n0 is the index of the first row.
  Mat embed(const std::vector<int64_t>& ids) const;
  Mat attn_branch(int layer, LayerCache& cache, int64_t n0, const Mat& x) const;  // Attn(N1 x)
  Mat mlp_branch(int layer, const Mat& a) const;                                  // MLP(N2 a)
  Mat run_layer(int layer, LayerCache& cache, int64_t n0, const Mat& x, const Tap& tap = nullptr) const;
  Mat final_norm(const Mat& x) const;

 private:
  struct Matrix {
    const uint16_t* p = nullptr;
    int64_t rows = 0, cols = 0;
  };
  // Where a tensor's bytes are: in memory, or (streaming) in an open file.
  struct Source {
    const uint16_t* p = nullptr;
    int fd = -1;
    uint64_t offset = 0;
    int64_t n = 0;  // values
  };
  struct Slot {  // a pointer of a layer (or of the head) to fill at load time
    const uint16_t** p;
    Source src;
  };
  struct Tensors {
    std::vector<Slot> slots;
    std::vector<std::vector<uint16_t>> bytes;
  };
  struct Layer {
    const uint16_t *input_norm = nullptr, *post_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr;
    Matrix q, k, v, o, gate, up, down;
  };
  Status bind_all(const Config& config, const std::vector<const weights::SafetensorsFile*>& files);
  Status load(Tensors& t);
  void drop(Tensors& t);
  void close_files();
  Mat mul(const Mat& a, const Matrix& w, bool transposed) const;
  Mat norm(const Mat& x, const uint16_t* gain) const;
  Mat attention(const Layer& L, LayerCache& cache, int64_t n0, const Mat& h) const;
  Mat mlp(const Layer& L, const Mat& h) const;

  Config cfg_;
  Matrix embed_, head_;
  const uint16_t* final_norm_ = nullptr;
  std::vector<Layer> layers_;

  bool stream_ = false;
  std::vector<int> fds_;
  Source embed_src_;
  std::vector<Tensors> layer_tensors_;
  Tensors head_tensors_;
  std::vector<uint16_t> norm_bytes_;
};

// RMSNorm over n values: out_i = gain_i * x_i / sqrt(mean(x^2) + eps); gain is BF16, nullptr = ones.
void rms_norm(const float* x, const uint16_t* gain, int64_t n, double eps, EpsPlace place, float* out);

}  // namespace qwen3
}  // namespace ref
}  // namespace ts
