// Loads the tensors of a plan into device memory through a few small pinned buffers: the host never holds more of a model
// than the pool, and the pinned buffers are made once and used over and over.
#pragma once

#include <cstddef>
#include <cstdint>

#include <functional>

#include "backend/backend.h"
#include "core/status.h"
#include "weights/tensor_plan.h"

namespace ts {
namespace lm {

// How an item lies on the device when not as stored: a permutation inside groups of `rows` rows, so a group's bytes stay in their place.
// rows 0: as stored. place() gets whole groups, `src` as read and checked, `dst` in pinned memory.
struct ItemLayout {
  uint64_t rows = 0;
  std::function<void(const uint8_t* src, uint64_t rows, uint8_t* dst)> place;
};
using LayoutFn = std::function<ItemLayout(const weights::PlanItem&)>;

struct UploadOptions {
  size_t piece_bytes = size_t{4} << 20;  // of one pinned buffer; a tensor row must fit
  int pieces = 3;                        // in flight at once
  LayoutFn layout;                       // null: every item as stored. Takes one group of host memory, once
};

struct UploadStats {
  uint64_t bytes = 0;   // tensor bytes copied
  uint64_t copies = 0;
  size_t pinned_bytes = 0;
};

// Allocates the plan's image (total_bytes) on the device and fills it. Values no model has (not finite, a negative scale)
// are refused, as read_rows() does. The stream is synchronized at the end, also after an error, so the pinned buffers and
// the image can go. On an error *image is empty.
Status upload_plan(const weights::TensorPlan& plan, backend::Device& device, backend::Stream& stream, backend::Buffer* image,
                   const UploadOptions& options = UploadOptions(), UploadStats* stats = nullptr);

}  // namespace lm
}  // namespace ts
