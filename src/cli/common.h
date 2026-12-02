// Shared pieces of 2stroke-run and 2stroke-parity: opening a device and a model, reading id files.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "backend/backend.h"
#include "core/status.h"
#include "blocks/inkling2/inkling2_mini.h"
#include "weights/file.h"

namespace ts {
namespace run {

struct Loaded {
  std::unique_ptr<backend::Backend> backend;
  std::unique_ptr<backend::Device> device;
  std::unique_ptr<weights::WeightFile> file;
  std::unique_ptr<model::Inkling2MiniModel> model;
  double load_seconds = 0.0;
};

// Opens device `device_index` and builds the model from the .2sw file (weights uploaded once).
Status load_model(const std::string& path, int device_index, const model::Inkling2MiniOptions& options, Loaded* out);

// Token ids from a .npy file (int64 or int32, 1-D) or a text file of whitespace-separated integers.
Result<std::vector<int32_t>> read_ids(const std::string& path);

// "f16" / "fp8"
Result<model::KvDType> parse_kv_dtype(const std::string& s);

}  // namespace run
}  // namespace ts
