// The vision tower's tensors in a .2sw file (group kVision, names "vis." + the checkpoint name after
// "model.visual.", stored BF16 as in the checkpoint), and their upload to one device.
// This adds to the converter / loader (weights/convert.h, weights/loader.h) without changing them: the
// file format is unchanged, and the vision range of the data section is uploaded on its own.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/status.h"
#include "weights/file.h"

#if defined(TWOSTROKE_HAVE_GPU)
#include "backend/backend.h"
#endif

namespace ts {
namespace weights {

struct VisionLayerTensors {
  const TensorInfo* ln1_w = nullptr;
  const TensorInfo* ln1_b = nullptr;
  const TensorInfo* q_w = nullptr;
  const TensorInfo* q_b = nullptr;
  const TensorInfo* k_w = nullptr;
  const TensorInfo* k_b = nullptr;
  const TensorInfo* v_w = nullptr;
  const TensorInfo* v_b = nullptr;
  const TensorInfo* o_w = nullptr;
  const TensorInfo* o_b = nullptr;
  const TensorInfo* ls1 = nullptr;
  const TensorInfo* ln2_w = nullptr;
  const TensorInfo* ln2_b = nullptr;
  const TensorInfo* fc1_w = nullptr;
  const TensorInfo* fc1_b = nullptr;
  const TensorInfo* fc2_w = nullptr;
  const TensorInfo* fc2_b = nullptr;
  const TensorInfo* ls2 = nullptr;
};

struct VisionTensors {
  const TensorInfo* cls = nullptr;        // [1024]
  const TensorInfo* cls_pos = nullptr;    // [1024]
  const TensorInfo* patch_w = nullptr;    // [1024][1200]
  const TensorInfo* pos_table = nullptr;  // [1024][1024]
  const TensorInfo* ln_pre_w = nullptr;
  const TensorInfo* ln_pre_b = nullptr;
  std::vector<VisionLayerTensors> layers;  // 23
  const TensorInfo* proj_in = nullptr;    // [4096][4096]
  const TensorInfo* proj_out = nullptr;   // [2304][4096]
  uint64_t begin = 0;  // data-section offset of the first vision tensor
  uint64_t end = 0;    // one past the last vision byte
  size_t count = 0;    // vision tensors found (must be 422)
};

// Finds and checks every vision tensor (name, group, BF16, plain layout, shape). Fails if any is
// missing or has another shape, or if the file has vision tensors this binder does not know.
Result<VisionTensors> bind_vision_tensors(const WeightFile& file);

// Host pointer of a bound tensor's BF16 data.
inline const uint16_t* host_bf16(const WeightFile& file, const TensorInfo* t) {
  return reinterpret_cast<const uint16_t*>(file.data(*t));
}

#if defined(TWOSTROKE_HAVE_GPU)
// Copies data-section bytes [v.begin, v.end) to a new device buffer through two alternating pinned
// staging buffers of `piece_bytes` (freed on return). Device offset of tensor t = t->offset - v.begin.
Result<backend::Buffer> upload_vision(backend::Device& device, const WeightFile& file, const VisionTensors& v,
                                      size_t piece_bytes = 32u << 20, double* seconds = nullptr);
#endif

}  // namespace weights
}  // namespace ts
