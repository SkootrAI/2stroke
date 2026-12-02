// Uploads a .2sw file to one device in one pass and binds model::ModelWeights to the copy.
//
// The data section of a .2sw file is the device image, so the upload is one device allocation and
// one sequential copy of [0, bytes): the mapped file is copied piece by piece into two pinned
// staging buffers that alternate (memcpy into one while the device copies the other), so the host
// never pins the whole file and the copy count stays small (bytes / piece_bytes, e.g. 270 copies of
// 64 MiB for 17.6 GB). Nothing is re-sent later: weights stay resident.
#pragma once

#include <cstddef>
#include <cstdint>

#include "backend/backend.h"
#include "core/status.h"
#include "blocks/inkling2/layout.h"
#include "weights/convert.h"
#include "weights/file.h"
#include "weights/model_source.h"

namespace ts {
namespace weights {

struct UploadOptions {
  bool include_vision = false;      // also upload the vision tower (the whole data section)
  size_t piece_bytes = 64u << 20;   // size of each staging buffer / copy
  int memcpy_threads = 4;           // host threads filling a staging buffer
};

struct UploadStats {
  uint64_t bytes = 0;            // bytes copied to the device
  uint64_t copies = 0;           // device copies queued
  size_t vram_used = 0;          // device free memory before the allocation minus after the upload
  size_t vram_free_after = 0;
  size_t vram_total = 0;
  double seconds = 0.0;          // allocation + copy, wall clock
  double gb_per_s() const { return seconds > 0 ? static_cast<double>(bytes) / seconds / 1e9 : 0.0; }
};

struct DeviceModel {
  backend::Buffer buffer;         // the device copy of the data section prefix
  model::ModelWeights weights;    // pointers into buffer
  UploadStats stats;
};

// Copies [0, bytes) of the data section to a new device buffer (256-byte aligned by the runtime).
// `bytes` = 0 means text_bytes (or data_bytes with include_vision).
Result<backend::Buffer> upload_data(backend::Device& device, const WeightFile& file, const UploadOptions& options,
                                    UploadStats* stats);

// upload_data + bind_model_weights. Fails before allocating if the file does not bind (e.g. a
// different layout version or a missing tensor).
Result<DeviceModel> upload_model(backend::Device& device, const WeightFile& file,
                                 const UploadOptions& options = UploadOptions());

// Streams Inkling 2 Mini text weights directly from `source` into VRAM via a reused pinned
// staging buffer (0 bytes written to disk), then binds model::ModelWeights.
Result<DeviceModel> upload_inkling2_mini_source(backend::Device& device, const ModelSource& source,
                                                const ConvertOptions& convert_options = ConvertOptions(),
                                                const UploadOptions& upload_options = UploadOptions());

}  // namespace weights
}  // namespace ts
