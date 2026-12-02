// HIP (ROCm) implementation of the backend interface. Users normally go through
// ts::backend::create_default_backend(); this header exists for code that wants HIP explicitly.
#pragma once

#include <memory>

#include "backend/backend.h"

namespace ts {
namespace backend {
namespace hip {

// Fails with kUnavailable if the HIP runtime finds no device.
Result<std::unique_ptr<Backend>> create_hip_backend();

}  // namespace hip
}  // namespace backend
}  // namespace ts
