// Inkling 2 Mini in a .2sw file: tensor names, the re-layout helpers the converter uses (and the
// tests invert), the config check, and binding a model::ModelWeights view onto the data section
// (host mapping or device copy). See src/weights/README.md for the full tensor list.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>

#include "core/status.h"
#include "blocks/inkling2/layout.h"
#include "weights/file.h"
#include "weights/format.h"

namespace ts {
namespace weights {

// ---- names ---------------------------------------------------------------------------------------
// "layers.<l>.<suffix>"
std::string layer_name(int layer, const char* suffix);
// Dense matrices are stored as "<name>.q" + "<name>.s" (Q8G) or "<name>.w" (BF16 / F16).
std::string dense_values_name(const std::string& name, DenseMode mode);  // .q or .w
std::string dense_scales_name(const std::string& name);                  // .s

// ---- T16 expert tiling (layout.h 3.2) ------------------------------------------------------------
// Tiles one expert matrix plane: src is [rows][row_bytes] row-major (as stored in the checkpoint),
// dst gets the T16 order with `unit` bytes per (row, chunk) cell: 16 for codes, 4 for scale words.
//   dst offset of (row n, byte j) = (n / 16) * 16 * row_bytes + (j / unit) * 16 * unit + (n % 16) * unit + j % unit
// rows must be a multiple of 16 and row_bytes a multiple of unit.
void t16_tile(const uint8_t* src, int rows, int row_bytes, int unit, uint8_t* dst);
// The inverse (for tests and tools).
void t16_untile(const uint8_t* src, int rows, int row_bytes, int unit, uint8_t* dst);
inline size_t t16_byte_offset(int row_bytes, int unit, int n, int j) {
  return static_cast<size_t>(n / 16) * 16 * row_bytes + static_cast<size_t>(j / unit) * 16 * unit +
         static_cast<size_t>(n % 16) * unit + static_cast<size_t>(j % unit);
}
constexpr int kT16CodeUnit = 16;
constexpr int kT16ScaleUnit = 4;

// NVFP4 global scale per expert: f32(bf16(amax)) / f32(bf16(denominator)).
float nvfp4_global_scale(float amax, float denominator);

// ---- config ----------------------------------------------------------------------------------------
// The ModelConfig the layout contract was written for (src/model/layout.h constants).
ModelConfig expected_config();
// OK if cfg matches the layout contract; otherwise names the first field that differs.
Status check_config(const ModelConfig& cfg);

// ---- binding ---------------------------------------------------------------------------------------
// Fills `out` with pointers into a copy of the data section that starts at `base` (the mapping's
// data_base() for a host view, or the device buffer for a device view). Every tensor the contract
// needs is looked up by name and its dtype, layout and shape are checked. Only the text group is
// used, so base may hold just [0, text_bytes). Fails for F16 dense files: the dense kernels have
// no F16 weight type (kernels/dense/dense_format.h WeightType); their tensors stay readable by name.
Status bind_model_weights(const WeightFile& file, const void* base, model::ModelWeights* out,
                          const std::unordered_map<std::string, float>* host_scalars = nullptr);
Status bind_model_weights(const ModelConfig& cfg, DenseMode dense_mode, uint32_t q8_group,
                          const std::vector<TensorInfo>& tensors, const void* base, model::ModelWeights* out,
                          const std::unordered_map<std::string, float>* host_scalars = nullptr);

}  // namespace weights
}  // namespace ts
