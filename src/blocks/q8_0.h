// Q8_0 block-32 INT8 dense linear (GEMV decode + dequant-BF16 GEMM prefill) across HIP, CUDA, and Metal.
#pragma once

#include "blocks/linear.h"
#include "blocks/mlp.h"

namespace ts {
namespace blocks {

Status q8_0_linear(backend::Stream& stream, const LinearArgs& args);
Status q8_0_swiglu(backend::Stream& stream, const SwigluArgs& args);

}  // namespace blocks
}  // namespace ts
