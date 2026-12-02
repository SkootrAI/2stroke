// The probe's launch, for its kernel and its record process.
#pragma once

#include <cstddef>
#include <cstdint>

#include "backend/backend.h"

namespace ts {
namespace wmma_probe {

constexpr size_t kCaseBytes = 2048;  // a[256], b[256] (FP16), c[256] (FP32)
Status run_codes(backend::Stream& stream, const uint16_t* cases, float* out, int n);

}  // namespace wmma_probe
}  // namespace ts
