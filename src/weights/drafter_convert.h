// The DSpark drafter converter: mtp.safetensors (all tensors bf16) -> a drafter .2sw file in the
// device layouts the drafter kernels read (src/spec_decode/drafter.h). Every tensor is used as stored
// (no load transform); the converter only stacks matrices that share an input so one GEMV
// launch covers them:
//   layers.L.qkv     [5120][2304] = q_proj (3072 rows) | k_proj (1024) | v_proj (1024)
//   layers.L.kv_ctx  [2048][2304] = k_proj_ctx (1024) | v_proj_ctx (1024)
// The other tensors keep their checkpoint names. The file uses model id kModelInkling2MiniDrafter and dense
// mode kBF16; ModelConfig holds the drafter shapes (hidden, layers, heads, kv_heads, head_dim, inter = the MLP
// width, vocab_embed = the Markov code rows) and the meta JSON keeps the source mtp_config.
#pragma once

#include <string>

#include "core/status.h"
#include "weights/file.h"
#include "weights/format.h"
#include "weights/model_source.h"

namespace ts {
namespace weights {

constexpr uint32_t kModelInkling2MiniDrafter = 2;

struct DrafterConvertOptions {
  std::string model_dir;  // holds config.json (mtp_config) and mtp.safetensors
  std::string out_path;   // the drafter .2sw (written as <out>.tmp, then renamed)
};

struct DrafterConvertStats {
  size_t tensors = 0;
  uint64_t source_params = 0;  // parameters read from mtp.safetensors (317,897,872 for Inkling 2 Mini)
  uint64_t data_bytes = 0, file_bytes = 0;
  double seconds = 0.0;
};

// Checks mtp_config against the shapes the drafter kernels are built for and fills a ModelConfig.
Result<ModelConfig> parse_drafter_config(const std::string& config_json);

Result<DrafterConvertStats> convert_inkling2_mini_drafter(const DrafterConvertOptions& options);
Result<DrafterConvertStats> convert_inkling2_mini_drafter_source(const ModelSource& source, const std::string& out_path);

// Build an in-memory WeightFile for the embedded mtp.* DSpark drafter without writing to disk.
Status build_inkling2_drafter_memory(const ModelSource& source, WeightFile* out);

}  // namespace weights
}  // namespace ts
