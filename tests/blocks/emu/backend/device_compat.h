// The device layer (src/backend/device_compat.h) on the host, for tests: this directory goes before src/ in the include
// path, and the unchanged kernel sources compile as plain C++ (clang). A launch runs block after block; the threads of a
// block are fibers that switch at barriers, warp shuffles and WMMA instructions, so a kernel's logic - indices, tiles,
// reductions, edges - runs as written. What it does not show: races between blocks, memory order, speed, the hardware's
// rounding inside a WMMA, and code the device compiler would make differently.
// TS_TILE_GFX11 or TS_TILE_GFX12 picks the WMMA operand form.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>

#include "backend/backend.h"
#include "backend/host/host_backend.h"
#include "core/status.h"

#if !defined(TS_TILE_GFX11) && !defined(TS_TILE_GFX12)
#define TS_TILE_GFX12 1
#endif

#define TS_EMU 1
#define TS_GLOBAL static
#define TS_DEVICE inline
#define TS_HOST_DEVICE inline
#define TS_SHARED static  // one block runs at a time
#define TS_RESTRICT
#define TS_LAUNCH_BOUNDS(n)
#define TS_WARP_SIZE 32

struct dim3 {
  unsigned x, y, z;
  constexpr dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {}
};
struct uint2 {
  uint32_t x, y;
};
struct alignas(16) uint4 {
  uint32_t x, y, z, w;
};
struct alignas(16) float4 {
  float x, y, z, w;
};

namespace ts {
namespace emu {

struct State {
  unsigned tid = 0, threads = 0;
  dim3 block, grid;
};
extern State g;

// Every live thread of the block (barrier) or all 32 lanes of the warp (exchange) arrive before any goes on.
void barrier();
// Puts this lane's `n` bytes in and returns the 32 lanes' bytes, lane after lane, valid until this lane's next exchange.
const void* exchange(const void* mine, size_t n);
// Runs fn as every thread of every block of the grid.
void run(dim3 grid, dim3 block, const std::function<void()>& fn);

}  // namespace emu

namespace backend {
inline void* native_stream(Stream& s) { return s.native_handle(); }
}  // namespace backend
}  // namespace ts

inline uint32_t ts_thread_x() { return ts::emu::g.tid; }
inline uint32_t ts_block_x() { return ts::emu::g.block.x; }
inline uint32_t ts_block_y() { return ts::emu::g.block.y; }
inline uint32_t ts_grid_dim_x() { return ts::emu::g.grid.x; }
inline uint64_t ts_global_x() { return static_cast<uint64_t>(ts::emu::g.block.x) * ts::emu::g.threads + ts::emu::g.tid; }
inline uint64_t ts_grid_stride_x() { return static_cast<uint64_t>(ts::emu::g.grid.x) * ts::emu::g.threads; }
inline uint32_t ts_lane() { return ts::emu::g.tid % TS_WARP_SIZE; }
inline uint32_t ts_warp() { return ts::emu::g.tid / TS_WARP_SIZE; }
inline void ts_barrier() { ts::emu::barrier(); }

template <typename T>
T ts_shfl_xor(T v, int mask) {
  const unsigned lane = ts_lane();
  return static_cast<const T*>(ts::emu::exchange(&v, sizeof v))[lane ^ static_cast<unsigned>(mask)];
}
inline float ts_warp_sum(float v) {
  for (int m = TS_WARP_SIZE / 2; m > 0; m >>= 1) v += ts_shfl_xor(v, m);
  return v;
}

inline float __uint_as_float(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
inline uint32_t __float_as_uint(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}
inline _Float16 __ushort_as_half(unsigned short u) {
  _Float16 h;
  std::memcpy(&h, &u, 2);
  return h;
}
inline unsigned short __half_as_ushort(_Float16 h) {
  unsigned short u;
  std::memcpy(&u, &h, 2);
  return u;
}
inline float __half2float(_Float16 h) { return static_cast<float>(h); }
inline _Float16 __float2half(float f) { return static_cast<_Float16>(f); }
inline uint32_t atomicOr(uint32_t* p, uint32_t v) {
  const uint32_t old = *p;
  *p |= v;
  return old;
}
inline int min(int a, int b) { return a < b ? a : b; }
inline float __emu_bf16(short s) { return __uint_as_float(static_cast<uint32_t>(static_cast<unsigned short>(s)) << 16); }

// WMMA: D[16][16] = A[16][16] * B[16][16] + C, FP32 accumulation in the order of the inner index.
template <class Op, class F8>
F8 ts_emu_wmma(Op a, Op b, F8 c) {
  struct Pair {
    Op a, b;
  } mine = {a, b};
  const unsigned lane = ts_lane();
  const Pair* all = static_cast<const Pair*>(ts::emu::exchange(&mine, sizeof mine));
  constexpr int kVals = static_cast<int>(sizeof(Op) / 2);
  const auto at = [&](bool is_a, int idx, int k) {
    const Pair& p = all[kVals == 8 ? idx + 16 * (k / 8) : idx];
    return __emu_bf16((is_a ? p.a : p.b)[kVals == 8 ? k % 8 : k]);
  };
  for (int e = 0; e < 8; ++e) {
    const int row = kVals == 8 ? 8 * static_cast<int>(lane >> 4) + e : 2 * e + static_cast<int>(lane >> 4);
    float s = c[e];
    for (int k = 0; k < 16; ++k) s += at(true, row, k) * at(false, static_cast<int>(lane & 15), k);
    c[e] = s;
  }
  return c;
}
#define __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c) ts_emu_wmma(a, b, c)
#define __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c) ts_emu_wmma(a, b, c)

// Arguments by value at queue time, as a launch does.
#define TS_LAUNCH(kernel, grid, block, shared_bytes, stream, ...)                                      \
  ([&]() -> ::ts::Status {                                                                             \
    const dim3 ts_grid_ = (grid), ts_block_ = (block);                                                 \
    const auto ts_call_ = [=](auto... ts_args_) {                                                      \
      ::ts::emu::run(ts_grid_, ts_block_, [=] { kernel(ts_args_...); });                               \
    };                                                                                                 \
    ::ts::Status ts_begin_ = (stream).begin_launch(#kernel);                                           \
    if (!ts_begin_.is_ok()) return ts_begin_;                                                          \
    return ::ts::emu::queue((stream), #kernel, ts_call_, __VA_ARGS__);                                 \
  }())

namespace ts {
namespace emu {
template <class Call, class... A>
Status queue(backend::Stream& s, const char* name, const Call& call, A... args) {
  return backend::host::enqueue(s, name, [=] { call(args...); });
}
}  // namespace emu
}  // namespace ts
