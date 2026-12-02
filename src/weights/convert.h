// The Inkling 2 Mini converter: original safetensors checkpoint -> .2sw in the device layouts of
// src/model/layout.h, applying the checkpoint-to-math mapping (index shift of the
// attention-side queries, merged message queries, unembed slice, row-stacked attention inputs,
// lag-order conv taps, transposed relative table, interleaved controller forget/gain, T16 experts
// with precomputed NVFP4 global scales). Every source tensor must be used (or, for the vision
// tower with vision = false, explicitly skipped); anything else in the checkpoint is an error.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "core/status.h"
#include "kernels/dense/dense_format.h"
#include "weights/file.h"
#include "weights/format.h"
#include "weights/model_source.h"

namespace ts {
namespace weights {

struct ConvertOptions {
  std::string model_dir;  // holds config.json and model-00001-of-00001.safetensors
  std::string out_path;   // the .2sw file (written as <out>.tmp, then renamed)
  DenseMode dense = DenseMode::kQ8;
  int group = kernels::dense::kDefaultGroup;
  kernels::dense::QuantMethod method = kernels::dense::QuantMethod::kMinMse;
  bool vision = true;     // also store the vision tower (as stored, BF16, group kVision)
  int threads = 0;        // 0 = all cores
  bool progress = true;   // one log line per converted item
};

struct ConvertStats {
  size_t tensors = 0;
  uint64_t text_bytes = 0, data_bytes = 0, file_bytes = 0;
  double seconds = 0.0;
  // Q8 mode: relative RMS error ||W - Wq|| / ||W|| of every dense matrix, and the extremes.
  std::vector<std::pair<std::string, double>> q8_rel_rms;
  double q8_worst = 0.0;
  std::string q8_worst_name;
  double q8_mean = 0.0;   // element-weighted mean of the per-matrix values
  // F16 mode: values that are not exact in FP16 (subnormal loss or overflow).
  uint64_t f16_inexact = 0;
  uint64_t f16_values = 0;
};

// Parses config.json (text) into a ModelConfig; nvfp4_denominator is left 0 (it comes from the
// checkpoint). Checks the keys the layout depends on (n_shared_experts = 0, swa_* equal to the
// global head shapes, the local_layer_ids set, ...).
Result<ModelConfig> parse_model_config(const std::string& config_json);

Result<ConvertStats> convert_inkling2_mini(const ConvertOptions& options);
Result<ConvertStats> convert_inkling2_mini_source(const ModelSource& source, const ConvertOptions& options);

// Streams Inkling 2 Mini text tensors directly from `source` (accepting either pre-quantized Q8 dense
// tensors or raw BF16 dense tensors) without writing any file to disk.
// `on_ready(cfg, tensors, text_bytes)` is called once before any `on_tensor(info, bytes, nbytes)` call.
Status stream_inkling2_mini_source(
    const ModelSource& source, const ConvertOptions& options,
    std::function<Status(const ModelConfig&, const std::vector<TensorInfo>&, uint64_t)> on_ready,
    std::function<Status(const TensorInfo&, const uint8_t*, size_t)> on_tensor);

// Builds an in-memory WeightFile holding the 422 vision tensors from `source` without writing to disk.
Status build_inkling2_vision_memory(const ModelSource& source, WeightFile* out);

}  // namespace weights
}  // namespace ts
