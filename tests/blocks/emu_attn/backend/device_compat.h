// What the attention kernels use beyond tests/blocks/emu: this directory goes before it in the include path.
#pragma once

#include_next "backend/device_compat.h"

namespace ts {
namespace emu {
struct Dim {
  unsigned x;
};
inline Dim thread_idx() { return {g.tid}; }
inline Dim block_dim() { return {g.threads}; }
}  // namespace emu
}  // namespace ts

#define blockIdx (::ts::emu::g.block)
#define threadIdx (::ts::emu::thread_idx())
#define blockDim (::ts::emu::block_dim())
#define __shared__ static

template <typename T>
T ts_shfl(T v, int src) {
  return static_cast<const T*>(ts::emu::exchange(&v, sizeof v))[src & 31];
}
inline float __expf(float x) { return std::exp(x); }
