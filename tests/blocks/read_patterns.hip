#include "read_patterns.h"

#include "backend/device_compat.h"
#include "blocks/block_device.h"

namespace ts {
namespace blocks_test {
namespace {

using blocks::dev::u32x4;

template <int P, int PAD_KB>
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) read_kernel(const uint8_t* w, int rows, int row_bytes, uint32_t* sink) {
  const int lane = static_cast<int>(ts_lane()), wave = static_cast<int>(ts_block_x()) * 8 + static_cast<int>(ts_warp());
  if (PAD_KB > 0) {
    TS_SHARED uint32_t pad[PAD_KB > 0 ? PAD_KB * 256 : 1];
    // Reserve the padding without accessing it. CUDA generic pointers need a 64-bit operand.
#if defined(TS_DEVICE_CUDA)
    __asm__ volatile("" : : "l"(&pad[0]) : "memory");
#else
    __asm__ volatile("" : : "r"(&pad[0]) : "memory");
#endif
  }
  if (wave * 8 >= rows) return;
  const uint8_t* base = w + static_cast<size_t>(wave) * 8 * row_bytes;
  const int iters = row_bytes / 256;
  const int turn = P == kRowsTurned || P == kRunTurned ? static_cast<int>((static_cast<uint32_t>(wave) * 2654435761u) >> 16) % iters : 0;
  u32x4 acc = {0, 0, 0, 0};
  for (int it = 0; it < iters; ++it) {
    int i = it + turn;
    if (i >= iters) i -= iters;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint8_t* at;
      if (P == kRows || P == kRowsTurned) {
        at = base + static_cast<size_t>((lane >> 4) * 4 + q) * row_bytes + static_cast<size_t>(i) * 256 + (lane & 15) * 16;
      } else if (P == kRun || P == kRunTurned) {
        at = base + static_cast<size_t>(i) * 2048 + lane * 64 + q * 16;
      } else {
        const int pair = i / (iters / 4 > 0 ? iters / 4 : 1) & 3, j = i % (iters / 4 > 0 ? iters / 4 : 1);
        at = base + static_cast<size_t>(pair * 2 + (lane >> 4)) * row_bytes + static_cast<size_t>(j) * 1024 + (lane & 15) * 64 + q * 16;
      }
      const u32x4 v = *reinterpret_cast<const u32x4*>(at);
      acc[0] ^= v[0];
      acc[1] ^= v[1];
      acc[2] ^= v[2];
      acc[3] ^= v[3];
    }
  }
  if ((acc[0] ^ acc[1] ^ acc[2] ^ acc[3]) == 0x12345678u && acc[0] == 0x9abcdef0u) sink[lane] = acc[1];  // keeps the loads
}

template <int P>
Status pads(backend::Stream& s, const void* w, int rows, int row_bytes, uint32_t* sink, int pad_kb) {
  const dim3 grid(static_cast<unsigned>((rows + 63) / 64));
  const uint8_t* b = static_cast<const uint8_t*>(w);
  switch (pad_kb) {
    case 0: return TS_LAUNCH((read_kernel<P, 0>), grid, dim3(256), 0, s, b, rows, row_bytes, sink);
    case 16: return TS_LAUNCH((read_kernel<P, 16>), grid, dim3(256), 0, s, b, rows, row_bytes, sink);
    case 32: return TS_LAUNCH((read_kernel<P, 32>), grid, dim3(256), 0, s, b, rows, row_bytes, sink);
    case 60: return TS_LAUNCH((read_kernel<P, 60>), grid, dim3(256), 0, s, b, rows, row_bytes, sink);
  }
  return invalid_argument("read_matrix: no build with %d KB", pad_kb);
}

}  // namespace

Status read_matrix(backend::Stream& s, const void* w, int rows, int row_bytes, uint32_t* sink, ReadPattern p, int pad_kb) {
  if (rows < 8 || rows % 8 != 0 || row_bytes % 1024 != 0) return invalid_argument("read_matrix: %d rows of %d bytes", rows, row_bytes);
  switch (p) {
    case kRows: return pads<kRows>(s, w, rows, row_bytes, sink, pad_kb);
    case kRowsTurned: return pads<kRowsTurned>(s, w, rows, row_bytes, sink, pad_kb);
    case kRun: return pads<kRun>(s, w, rows, row_bytes, sink, pad_kb);
    case kRunTurned: return pads<kRunTurned>(s, w, rows, row_bytes, sink, pad_kb);
    default: return pads<kRowPairs>(s, w, rows, row_bytes, sink, pad_kb);
  }
}

}  // namespace blocks_test
}  // namespace ts
