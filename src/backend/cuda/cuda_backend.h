// CUDA (NVIDIA) implementation of the backend interface. Users normally go through
// ts::backend::create_default_backend(); this header exists for code that wants CUDA explicitly.
#pragma once

#include <memory>

#include "backend/backend.h"

namespace ts {
namespace backend {
namespace cuda {

// Fails with kUnavailable if the CUDA runtime finds no device.
Result<std::unique_ptr<Backend>> create_cuda_backend();

}  // namespace cuda
}  // namespace backend
}  // namespace ts
