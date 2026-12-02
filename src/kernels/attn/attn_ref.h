// CPU reference of the attention sublayer from the projection outputs to the gated attention output
// for the GPU tests and benchmarks. Plain C++17, written from the model definition only.
//
// It follows the reference's rounding points: bf16 linear outputs, conv output -> bf16, clips -> bf16, tau
// -> bf16, bf16 score / scale / bias, FP32 softmax with the sink, weights -> bf16 (selectable), o ->
// bf16, gate product -> bf16. Keys and values are additionally rounded to the KV-cache dtype (FP16 or
// FP8-E4M3), as the engine stores them, so that a test isolates the kernels.
//
// The projection rows are the deterministic test data of attn_common.h (proj_test_value), so the
// reference can compute any position of a sequence without the GPU's buffers.
#pragma once

#include <atomic>
#include <cstdint>
#include <vector>

#include "blocks/inkling2/layout.h"

namespace ts {
namespace kernels {
namespace attn {
namespace ref {

// Small per-layer attention weights, as the engine stores them (layout.h AttnWeights).
struct RefLayer {
  bool global = false;
  std::vector<float> q_scale;      // [24][128] (bf16-valued)
  std::vector<float> rel_scale;    // [24][16]
  std::vector<uint16_t> rel_table; // bf16 [1024][16], rel_table[c][i] = proj[i][c]
  std::vector<float> k_taps;       // [1024][4] lag order (bf16-valued)
  std::vector<float> v_taps;
};

// Deterministic test weights: clip scales in [0.5, 1.5], profile table in [-1, 1], static taps in
// [-1, 1] (local) or static_w in [-0.5, 0.5] (global).
RefLayer make_test_layer(bool global, uint64_t seed);

// One sequence of one cache slot.
class RefSequence {
 public:
  RefSequence(const RefLayer& layer, uint64_t proj_seed, model::KvDType dtype);

  // Raw projection element of position p (bf16-valued).
  float proj(int64_t p, int col) const;
  // Makes K / V available for positions 0..p (computed in order and kept).
  void ensure(int64_t p);
  // Key / value of position p after the cache-dtype rounding (requires ensure(p)).
  const float* key(int64_t p) const { return &k_[static_cast<size_t>(p) * model::kKvDim]; }
  const float* value(int64_t p) const { return &v_[static_cast<size_t>(p) * model::kKvDim]; }
  // Cache element codes of position p (f16 bits, or e4m3 bytes widened), [1024] each.
  uint32_t key_code(int64_t p, int c) const { return kc_[static_cast<size_t>(p) * model::kKvDim + c]; }
  uint32_t value_code(int64_t p, int c) const { return vc_[static_cast<size_t>(p) * model::kKvDim + c]; }

  // Gated attention output (bf16-valued, [3072]) of the query at position p over keys 0..p (local:
  // the last 1024). round_weights: the reference procedure (softmax weights rounded to bf16 before
  // the value product); false: weights kept in FP32 (the kernels' procedure).
  void attend(int64_t p, bool round_weights, float* out) const;
  // The same for several positions, in parallel (threads over queries and heads).
  void attend_many(const std::vector<int64_t>& positions, bool round_weights, std::vector<float>* out) const;

  // Clipped query (bf16-valued [3072]) and relative states ([384]) of position p.
  void query(int64_t p, float* q, float* rel) const;

  // How many heads the L2 clips scaled down (factor < 1) out of how many, since construction (queries and
  // relative states count once per query() call; keys once per position in ensure()).
  struct ClipCounts {
    long q_clipped = 0, q_total = 0, k_clipped = 0, k_total = 0, r_clipped = 0, r_total = 0;
  };
  ClipCounts clip_counts() const;

 private:
  void attend_head(int64_t p, int h, const float* q, const float* rel, bool round_weights, float* out) const;

  const RefLayer& L_;
  uint64_t seed_;
  model::KvDType dtype_;
  int64_t have_ = 0;
  std::vector<float> k_, v_;
  std::vector<uint32_t> kc_, vc_;
  mutable std::atomic<long> q_clip_{0}, q_tot_{0}, r_clip_{0}, r_tot_{0};
  long k_clip_ = 0, k_tot_ = 0;
};

}  // namespace ref
}  // namespace attn
}  // namespace kernels
}  // namespace ts
