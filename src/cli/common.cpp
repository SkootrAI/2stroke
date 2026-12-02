#include "common.h"

#include <cstdio>
#include <fstream>
#include <sstream>

#include "core/timer.h"
#include "ref/io.h"

namespace ts {
namespace run {

Status load_model(const std::string& path, int device_index, const model::Inkling2MiniOptions& options, Loaded* out) {
  Timer t;
  TS_ASSIGN_OR_RETURN(out->backend, backend::create_default_backend());
  if (device_index < 0 || device_index >= out->backend->device_count())
    return invalid_argument("device %d not present (%d devices)", device_index, out->backend->device_count());
  TS_ASSIGN_OR_RETURN(out->device, out->backend->open_device(device_index));
  out->file = std::make_unique<weights::WeightFile>();
  TS_RETURN_IF_ERROR(out->file->open(path));
  TS_ASSIGN_OR_RETURN(out->model, model::Inkling2MiniModel::create(*out->device, *out->file, options));
  out->load_seconds = t.elapsed_s();
  return Status::ok();
}

Result<std::vector<int32_t>> read_ids(const std::string& path) {
  std::vector<int32_t> ids;
  if (path.size() > 4 && path.compare(path.size() - 4, 4, ".npy") == 0) {
    TS_ASSIGN_OR_RETURN(ref::NpyArray a, ref::npy_load(path));
    if (a.shape.size() != 1 || a.i.empty()) return invalid_argument("%s: want a 1-D integer array", path.c_str());
    for (int64_t v : a.i) ids.push_back(static_cast<int32_t>(v));
    return ids;
  }
  std::ifstream f(path);
  if (!f) return io_error("cannot read %s", path.c_str());
  long long v;
  while (f >> v) ids.push_back(static_cast<int32_t>(v));
  if (ids.empty()) return invalid_argument("%s: no ids", path.c_str());
  return ids;
}

Result<model::KvDType> parse_kv_dtype(const std::string& s) {
  if (s == "f16" || s == "fp16") return model::KvDType::kF16;
  if (s == "fp8" || s == "e4m3") return model::KvDType::kFp8E4M3;
  if (s == "fp16+int8") return model::KvDType::kFp16Int8;
  if (s == "int8-pair" || s == "int8 pair") return model::KvDType::kInt8Pair;
  if (s == "int4") return model::KvDType::kInt4;
  if (s == "nvfp4") return model::KvDType::kNvfp4;
  if (s == "turbo4" || s == "turboquant") return model::KvDType::kTurbo4;
  return invalid_argument("unknown KV dtype '%s' (fp16, fp8, fp16+int8, int8-pair, int4, nvfp4, or turbo4)", s.c_str());
}

}  // namespace run
}  // namespace ts
