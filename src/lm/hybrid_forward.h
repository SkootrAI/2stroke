// Forward pass for hybrid Gated DeltaNet (GDN) + Full-Attention pre-norm transformers (e.g. Qwen3.8-27B).
// Walks the layer schedule over shared blocks: GDN layers use per-sequence fixed recurrent state,
// full-attention layers use paged KV with optional partial RoPE and Swish output gate.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "blocks/gdn.h"
#include "blocks/matrix.h"
#include "blocks/qwen_vision.h"
#include "lm/attention.h"
#include "lm/step_blocks.h"

namespace ts {
namespace lm {

struct HybridLayer {
  bool is_linear = false;  // true: GDN recurrent layer; false: full attention
  int sub_index = 0;       // GDN index (0..N_gdn-1) or KV layer index (0..N_kv-1)

  // Shared norms and MLP
  const uint16_t* input_norm = nullptr;  // [width] BF16
  const uint16_t* post_norm = nullptr;   // [width] BF16
  blocks::MatrixDesc gate, up, down;

  // Full-attention weights (used when !is_linear)
  blocks::MatrixDesc q, k, v, o;         // q is [2*Q, width] when attn_output_gate, else [Q, width]
  blocks::MatrixDesc qkv;                // optional stacked [q, k, v] (one launch when qkv.data != nullptr)
  const uint16_t* q_norm = nullptr;      // [head_dim] BF16
  const uint16_t* k_norm = nullptr;      // [head_dim] BF16

  // GDN weights (used when is_linear)
  blocks::MatrixDesc in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj;
  blocks::MatrixDesc in_proj_qkvz, in_proj_ab;  // optional stacked [qkv, z] and [a, b] (one launch each)
  const uint16_t* conv_weight = nullptr;  // [qkv_dim][conv_kernel] BF16
  const uint16_t* a_log_bf16 = nullptr;   // [v_heads] BF16
  const float* a_log_f32 = nullptr;       // [v_heads] FP32 (optional)
  const uint16_t* dt_bias_bf16 = nullptr; // [v_heads] BF16
  const float* dt_bias_f32 = nullptr;     // [v_heads] FP32 (optional)
  const uint16_t* gdn_norm_bf16 = nullptr;// [gdn_head_dim] BF16
  const float* gdn_norm_f32 = nullptr;    // [gdn_head_dim] FP32 (optional)

  // Optional 2-stream mHC routing weights (FP32)
  const float* mhc_attn_w = nullptr;      // [8, 2*width] FP32
  const float* mhc_attn_b = nullptr;      // [8] FP32
  const float* mhc_ffn_w = nullptr;       // [8, 2*width] FP32
  const float* mhc_ffn_b = nullptr;       // [8] FP32
  bool mhc_enter = false;                 // expand single stream -> 2 streams before attn
  bool mhc_leave = false;                 // reduce 2 streams -> single stream after ffn
};

struct HybridVisit {
  int layer = 0;      // physical layer index into HybridModel::layers
  int sub_index = 0;  // virtual GDN or KV cache slot index for this visit
};

struct MtpHead {
  bool present = false;
  const uint16_t* pre_fc_norm_embed = nullptr;   // [width] BF16
  const uint16_t* pre_fc_norm_hidden = nullptr;  // [width] BF16
  blocks::MatrixDesc fc;                         // [width, 2*width] BF16
  const uint16_t* norm = nullptr;                // [width] BF16
  HybridLayer layer;                             // full-attention layer (sub_index = n_kv)
};

struct HybridModel {
  int width = 0, ffn = 0;
  int embed_rows = 0, sample_rows = 0;
  int head_rows = 0;
  double rms_eps = 1e-6;
  float norm_gain_bias = 1.0f;  // 1.0f for zero-centered (1+w) RMSNorm
  bool residual_f32 = false;
  bool attn_output_gate = true;
  AttentionSpec attention;
  blocks::GdnShape gdn;
  blocks::StateLayout state;
  const uint16_t* embedding = nullptr;
  bool embedding_q8_0 = false;
  const uint16_t* final_norm = nullptr;
  blocks::MatrixDesc head;
  std::vector<HybridLayer> layers;
  // Optional explicit execution plan for looped-core models; empty = 0..layers.size()-1 in order.
  std::vector<HybridVisit> visits;
  int mhc_iterations = 20;
  float mhc_pre_scale = 1.0f;
  MtpHead mtp;
};

class HybridForward final : public ForwardModel {
 public:
  static Result<std::unique_ptr<HybridForward>> create(HybridModel model, backend::Buffer image,
                                                       std::unique_ptr<Attention> attention,
                                                       std::unique_ptr<blocks::QwenVisionEncoder> vision = nullptr);

  ModelShape shape() const override;
  blocks::StateLayout state() const override { return m_.state; }
  Status allocate(backend::Device& device, backend::Stream& stream, const Limits& limits) override;
  Status forward(backend::Stream& stream, const ForwardArgs& args) override;
  Status head(backend::Stream& stream, const ForwardArgs& args) override;
  bool has_mtp() const override { return m_.mtp.present; }
  Status mtp_draft(backend::Stream& stream, const MtpDraftArgs& args) override;
  Status argmax_logits(backend::Stream& stream, const float* logits, int rows, int ld, int32_t* out_ids) override;
  Status transpose_ids(backend::Stream& stream, const int32_t* src, int32_t* dst, int rows, int cols) override;
  Status commit_verify_hidden(backend::Stream& stream, int seq, int tok_idx) override;
  bool uses_gdn_replay() const override;
  Status commit_fixed_states(backend::Stream& stream, void* fixed_data, size_t fixed_stride, const void* save_steps,
                             size_t save_step_stride, int save_max_steps, const int* seqs, const int* m_steps,
                             int batch) override;
  bool supports_images() const override { return vision_ != nullptr; }
  int image_token_id() const override { return 248056; }
  int embed_width() const override { return m_.width; }
  Status encode_images(const std::vector<vision::Image>& images, std::vector<uint16_t>* rows,
                       std::vector<std::pair<int, int>>* grids) override;

 private:
  HybridForward(HybridModel model, backend::Buffer image, std::unique_ptr<Attention> attention,
                std::unique_ptr<blocks::QwenVisionEncoder> vision);
  Status run_layer(backend::Stream& stream, const ForwardArgs& args, const HybridLayer& d, int sub_index,
                   backend::Buffer& x_buf);

  HybridModel m_;
  backend::Buffer image_;
  std::unique_ptr<Attention> attention_;
  std::unique_ptr<blocks::QwenVisionEncoder> vision_;
  backend::Device* dev_ = nullptr;
  Limits limits_;
  int ld_ = 0, ld_qkv_ = 0, ld_att_ = 0, ld_mlp_ = 0, ld_logits_ = 0;
  int ld_gdn_qkv_ = 0, ld_gdn_v_ = 0, ld_gdn_ab_ = 0, ld_gdn_qkvz_ = 0, ld_gdn_ab2_ = 0;
  backend::Buffer x_, h_, qkv_, att_, mlp_, head_h_;
  backend::Buffer gdn_qkv_, gdn_z_, gdn_a_, gdn_b_;
  // Optional 2-stream mHC scratch buffers (allocated only when any layer has mhc_attn_w).
  backend::Buffer mhc_res_, mhc_branch_, mhc_out_, mhc_state_;
  // MTP scratch buffers (allocated only when m_.mtp.present).
  backend::Buffer last_hidden_, mtp_x_, mtp_e_, mtp_concat_;
};

}  // namespace lm
}  // namespace ts
