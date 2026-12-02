// Two kernels for the tests: fill the KV pool with repeatable values, and compare it with a copy of itself.
#pragma once

#include <cstddef>
#include <cstdint>

#include "backend/backend.h"
#include "blocks/rope.h"

namespace ts {
namespace attn_rig {

constexpr int kPoolLut = 4096;  // a table of values for keys, then one for values

// Which table entry element i of block b takes (n elements a block: the first half are keys). Host and device.
TS_BLK_HD size_t pool_lut_index(size_t b, size_t i, size_t n) {
  uint64_t z = (static_cast<uint64_t>(b) << 20) + i + 1;
  z *= 0x9e3779b97f4a7c15ull;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return static_cast<size_t>((z >> 40) & (kPoolLut - 1)) + (i < n / 2 ? 0 : kPoolLut);
}

Status pool_fill(backend::Stream& stream, uint16_t* pool, size_t block_elems, int num_blocks, const uint16_t* lut);
// mask[b]: bit 0 = some element of block b differs. Bit 31 of mask[0]: the block tables differ.
Status pool_diff(backend::Stream& stream, const uint16_t* pool, const uint16_t* shadow, size_t block_elems, int num_blocks,
                 const int32_t* table, const int32_t* table2, int table_len, uint32_t* mask);

}  // namespace attn_rig
}  // namespace ts
