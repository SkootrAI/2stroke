// The forward pass of a plain pre-norm transformer over the shared blocks, walked from values: for every layer of the
// schedule
//   x += o(attention(qkv(rmsnorm(x))))      x += down(swiglu(rmsnorm(x)))
// between the embedding and the head. It holds sizes, matrices and pointers; no model name. Device memory is taken in
// allocate(); every other call only queues launches, so a decode step can be captured.
//
// Launches of a decode step: 7 a layer (one more for a long attention) and 3 outside the layers.
#pragma once

#include <memory>
#include <vector>

#include "blocks/matrix.h"
#include "lm/attention.h"
#include "lm/step_blocks.h"

namespace ts {
namespace lm {

struct DenseLayer {
  // Either one matrix with the rows of q, then k, then v (qkv.n > 0), or the three.
  blocks::MatrixDesc qkv, q, k, v;
  blocks::MatrixDesc o, gate, up, down;
  const uint16_t *input_norm = nullptr, *post_norm = nullptr;  // [width] BF16
  const uint16_t *q_norm = nullptr, *k_norm = nullptr;         // [head_dim] BF16
};

struct DenseModel {
  int width = 0, ffn = 0;
  int embed_rows = 0, sample_rows = 0;
  int head_rows = 0;                     // logits a row gets: sample_rows, or embed_rows to compare whole rows
  double rms_eps = 0;
  bool residual_f32 = false;
  AttentionSpec attention;
  blocks::StateLayout state;
  const uint16_t* embedding = nullptr;   // [embed_rows][width] BF16
  const uint16_t* final_norm = nullptr;  // [width] BF16
  blocks::MatrixDesc head;               // [embed_rows][width] BF16, maybe the embedding
  std::vector<DenseLayer> layers;
};

class DenseForward final : public ForwardModel {
 public:
  // Checks every matrix against the sizes. `image` is the device memory that holds them; it lives as long as this.
  static Result<std::unique_ptr<DenseForward>> create(DenseModel model, backend::Buffer image, std::unique_ptr<Attention> attention);

  ModelShape shape() const override;
  blocks::StateLayout state() const override { return m_.state; }
  Status allocate(backend::Device& device, backend::Stream& stream, const Limits& limits) override;
  Status forward(backend::Stream& stream, const ForwardArgs& args) override;
  Status head(backend::Stream& stream, const ForwardArgs& args) override;

  // Device bytes allocate() takes for these limits, without the attention's and the weights.
  size_t scratch_bytes(const Limits& limits) const;
  // A copy of it with another attention and state can make a second forward over the same weights (the first must outlive it).
  const DenseModel& model() const { return m_; }

 private:
  DenseForward(DenseModel model, backend::Buffer image, std::unique_ptr<Attention> attention);
  Status layer(backend::Stream& stream, const ForwardArgs& args, size_t index);

  DenseModel m_;
  backend::Buffer image_;
  std::unique_ptr<Attention> attention_;
  Limits limits_;
  int ld_ = 0, ld_qkv_ = 0, ld_att_ = 0, ld_mlp_ = 0, ld_logits_ = 0;
  // Activations [max_tokens][ld]; head_h_ [max_rows][ld].
  backend::Buffer x_, h_, qkv_, att_, mlp_, head_h_;
};

}  // namespace lm
}  // namespace ts
