// Which model a Hugging Face folder holds: family, sizes, the number format of each matrix, and the TensorPlan.
//
// Detection trusts no single label. A family is accepted only if model_type and architectures agree, every config key
// is on the family's allow list with the expected kind and value, and the tensors are exactly the ones the config calls
// for, with their shapes. Everything else is refused with the name of what was found and what is
// supported. Number formats are read from the tensors and then compared with the quantization configs.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/status.h"
#include "weights/hf_folder.h"
#include "weights/tensor_plan.h"

namespace ts {
namespace weights {

// Qwen3, plain (dense, text only).
struct Qwen3Config {
  int64_t hidden_size = 0;
  int64_t num_hidden_layers = 0;
  int64_t num_attention_heads = 0;
  int64_t num_key_value_heads = 0;
  int64_t head_dim = 0;
  int64_t intermediate_size = 0;
  int64_t vocab_size = 0;
  int64_t max_position_embeddings = 0;
  double rms_norm_eps = 0;
  double rope_theta = 0;
  bool tie_word_embeddings = false;
  int64_t bos_token_id = -1;  // -1: none
  int64_t eos_token_id = -1;
};

// generation_config.json: the model card's defaults, which a user can change. Absent values keep these defaults.
// Sampling keys that the engine cannot do are accepted only with the value that switches them off.
struct HfGeneration {
  bool present = false;
  bool has_do_sample = false, do_sample = false;
  bool has_temperature = false, has_top_k = false, has_top_p = false;
  double temperature = 0, top_p = 0;
  int64_t top_k = 0;
  std::optional<double> min_p, repetition_penalty, presence_penalty, frequency_penalty;
  std::optional<int64_t> max_new_tokens;
  int64_t bos_token_id = -1, pad_token_id = -1;
  std::vector<int64_t> eos_token_ids;
};

// What the quantization configs say. The tensors decide; a contradiction is refused.
struct HfQuantConfig {
  bool present = false;               // either file has one
  bool mixed_precision = false;       // per-layer mixed precision (NVFP4 + FP8 + BF16)
  Nvfp4Layout layout = Nvfp4Layout::kNone;
  std::vector<std::string> excluded;  // module names
  bool kv_fp8 = false;                // FP8 KV cache scales are declared (and stored)
};

// Hybrid GDN + Full-Attention model metadata (e.g. Qwen3.5 / Qwen3.8).
struct Qwen35Hybrid {
  bool present = false;
  int64_t linear_conv_kernel_dim = 0;
  int64_t linear_key_head_dim = 0;
  int64_t linear_num_key_heads = 0;
  int64_t linear_num_value_heads = 0;
  int64_t linear_value_head_dim = 0;
  double partial_rotary_factor = 1.0;
  bool attn_output_gate = false;
  int64_t mtp_num_hidden_layers = 0;
  bool has_mtp = false;
  std::vector<bool> layer_is_linear;
};

// Gemma 4 heterogeneous sliding/global attention metadata.
struct Gemma4Config {
  bool present = false;
  int64_t global_head_dim = 512;
  int64_t num_global_key_value_heads = 4;
  int64_t sliding_window = 1024;
  double sliding_rope_theta = 10000.0;
  double global_rope_theta = 1000000.0;
  double global_partial_rotary_factor = 0.25;
  bool global_rope_proportional = true;
  bool attention_k_eq_v = false;
  double final_logit_softcapping = 30.0;
  int64_t image_token_id = 258880;
  int64_t video_token_id = 258884;
  int64_t boi_token_id = 255999;
  int64_t eoi_token_id = 258882;
  int64_t vision_soft_tokens_per_image = 280;
  std::vector<bool> layer_is_global;
};

// Looped-core + optional Manifold-Constrained Hyper-Connection (mHC) metadata.
struct LoopMhcConfig {
  bool present = false;
  int64_t loop_start = 0;
  int64_t loop_end = 0;
  int64_t loop_count = 1;
  bool mhc_present = false;
  int64_t mhc_start = 0;
  int64_t mhc_end = 0;
  int64_t mhc_streams = 2;
  int64_t mhc_iterations = 20;
  double mhc_pre_scale = 1.0;
};

// Qwen4 MoE hybrid (GDN + QSA Full Attention + 4-stream Gated Residual + PLE N-gram + Sparse MoE).
struct Qwen4MoeConfig {
  bool present = false;
  int64_t hc_count = 4;
  int64_t hc_lowrank = 256;
  int64_t num_experts = 256;
  int64_t num_experts_per_tok = 8;
  int64_t moe_intermediate_size = 512;
  int64_t shared_expert_intermediate_size = 512;
  bool norm_topk_prob = true;
  bool output_gate_sigmoid = true;
  std::vector<int64_t> ple_layer_ids;  // 1-based layer ids from config (e.g. {2} -> layer_idx 1)
  int64_t ple_embed_dim = 2048;
  int64_t ple_conv_kernel_size = 4;
  int64_t ngram_size = 3;
  int64_t heads_per_ngram = 8;
  int64_t ngram_vocab_size_base = 10000000;
  int64_t make_ngram_vocab_size_divisible_by = 512;
  int64_t split_ngram_parts = 128;
  int64_t seed = 1234;
  int64_t indexer_n_heads = 4;
  int64_t indexer_kv_heads = 1;
  int64_t indexer_head_dim = 128;
  int64_t indexer_budget = 2048;
  int64_t indexer_compress_ratio = 4;
};

// MiniCPM5 MoE (GQA + optional gated attention + sparse routed/shared MoE + optional DSpark).
struct MiniCpm5MoeConfig {
  bool present = false;
  int moe_intermediate_size = 0;
  int n_routed_experts = 0;
  int n_shared_experts = 0;
  int num_experts_per_tok = 0;
  int first_k_dense_replace = 0;
  double routed_scaling_factor = 1.0;
  bool use_gated_attention = false;
  bool has_dspark = false;
};

// NemoChonk MoE (Wide Residual + GDP + NoPE MQA/DSA + Shortcut Latent MXFP4 MoE + MTP + Pixtral Vision).
struct NemoChonkConfig {
  bool present = false;
  std::string hybrid_layer_pattern;
  int64_t num_residuals = 3;
  double max_forget = 0.1;
  bool wide_embedding = false;
  bool unemb_logits_in_fp32 = true;
  // MoE
  int64_t num_experts = 512;
  int64_t num_experts_per_tok = 10;
  double routed_scale = 3.16;
  int64_t expert_hidden_dim = 4096;
  int64_t expert_latent_dim = 768;
  bool expert_latent_rms_norm = true;
  int64_t num_shared_experts = 1;
  bool shortcut_moe_pos1 = true;
  double squared_relu_tanh_clamp_scale = 16.0;
  // GDP
  int64_t gdp_n_qk_heads = 24;
  int64_t gdp_n_v_heads = 24;
  int64_t gdp_qk_head_dim = 128;
  int64_t gdp_v_head_dim = 64;
  int64_t gdp_conv_kernel_size = 4;
  int64_t gdp_num_householder = 3;
  // DSA
  int64_t dsa_topk = 2048;
  int64_t dsa_n_heads = 4;
  int64_t dsa_head_dim = 128;
  double dsa_norm_eps = 1e-6;
  bool dsa_fp8_indexer = true;
  // MTP
  bool has_mtp = false;
  int64_t mtp_n_layers = 1;
  int64_t mtp_depth = 3;
  bool mtp_is_moe = true;
  bool mtp_shortcut_moe = true;
  // Vision
  bool has_vision = false;
  int64_t vision_image_token_id = 10;
  int64_t vision_image_break_token_id = 12;
  int64_t vision_image_end_token_id = 13;
  int64_t vision_hidden_size = 2048;
  int64_t vision_intermediate_size = 6144;
  int64_t vision_num_layers = 30;
  int64_t vision_num_heads = 16;
  int64_t vision_patch_size = 14;
  int64_t vision_image_size = 1540;
  int64_t vision_spatial_merge_size = 2;
  double vision_rope_theta = 10000.0;
};

// Number formats that were measured on single devices only.
struct HfTestedRun {
  uint32_t formats;   // format_bit()s: every matrix and vector is in one of these
  Nvfp4Layout layout; // of the NVFP4 matrices: a layout is read by its own code and measured by itself
  const char* arch;   // of the device, as DeviceInfo::arch
};

// A model we know. tested_formats: format_bit() of the number formats its accuracy and serving runs were made with; 0 until then.
// A folder or a packed file is tested when every field of its config is this one's and every tensor, matrix or vector, is in these
// formats (the tensor names and shapes follow from the config, and any other tensor is refused). It is the arithmetic that was
// measured: other weight values in the same shapes and formats are tested too, another size, context, end token or format is not.
struct HfProfile {
  const char* name;
  Qwen3Config config;
  uint32_t tested_formats;             // on every device
  const HfTestedRun* runs = nullptr;   // and on single devices
  size_t num_runs = 0;
};
struct HfProfileList {
  const HfProfile* data;
  size_t size;
};
HfProfileList builtin_profiles();

struct DetectOptions {
  bool allow_untested = false;  // accept a known family without a tested profile
  HfProfileList profiles = builtin_profiles();
};

struct HfModel {
  std::string family;       // "qwen3", "qwen3_5", "qwen4_moe", "minicpm5_moe", "nemochonk_moe", "nanbeige", "gemma4", "sensenova_loop", or "inkling2"
  Qwen3Config config;
  Qwen35Hybrid hybrid;
  Gemma4Config gemma4;
  LoopMhcConfig loop;
  Qwen4MoeConfig qwen4_moe;
  MiniCpm5MoeConfig minicpm5_moe;
  NemoChonkConfig nemochonk;
  HfGeneration generation;
  HfQuantConfig quant;
  const HfProfile* profile = nullptr;  // the known model with this config, or nullptr
  bool tested = false;                 // the profile covers its matrix and vector formats, on some device (check_tested_on)
  std::vector<std::string> tested_archs;  // the devices it is tested on; empty: every one
  bool tied_head = false;              // the head is the embedding (no head item in the plan)
  uint32_t formats = 0;                // format_bit() of every matrix
  uint32_t vector_formats = 0;         // and of every norm
  TensorPlan plan;                     // points into the TensorList
};

// The number format of the matrix in "<base>.weight" and its companion tensors. Knows BF16, F32, F16, NVFP4 (both layouts) and FP8;
// anything else gets an error that lists the tensors found. Checks shapes against each other and that scalar scales are
// finite and positive. `used` (if given, size of the list) gets every tensor of the group marked.
Result<MatrixFormat> describe_matrix(const TensorList& tensors, const std::string& base, std::vector<bool>* used);

// Refuses a model that is tested, but not on this device (DeviceInfo::arch), unless allow_untested.
Status check_tested_on(const HfModel& model, const std::string& arch, bool allow_untested);

// In memory, for tests and fuzzing. Empty quant or generation text: no such file.
Result<HfModel> detect_hf_model(std::string_view config, std::string_view quant, std::string_view generation,
                                const TensorList& tensors, const DetectOptions& options = DetectOptions());
Result<HfModel> detect_hf_model(const ModelSource& source, const DetectOptions& options = DetectOptions());

}  // namespace weights
}  // namespace ts
