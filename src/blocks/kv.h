// The KV element formats and how a block is laid out: what the attention blocks need to read and write
// the paged KV of blocks/state.h. The decode and the prefill attention use the same functions, so what one writes the
// other reads.
//
// A block holds kKvBlockTokens positions of one layer: K of every KV head, then V. The unit of writing is a group: the d
// values of one (position, KV head), K or V. Keys are stored rotated.
//
// A format is a struct like KvFp16 below. Attention is a template over it and the launcher picks it by KvView::codec, so
// a new format is a new struct, a case in the launchers and an entry in lm/kv_type.cpp; callers do not change. What it
// gives:
//   group_offset()  bytes from the block to a group's payload
//   group_scale()   one factor of a whole group, read beside the payload: the scores (K) or the weights (V) of that
//                   position are multiplied by it (1 when the format has none). int8: s of the group.
//   Raw64, load64(), eighth()   the 64 channels one lane reads of a key, and 8 of them as FP16 numbers for the dot
//   Raw8, load8(), values()     the 8 channels one lane reads of a value, as FP16 numbers
//   encode()        the stored form of one value; kStats says that it needs the group's max |x| first
// A finer scale (a byte per 16 or 32 values) is part of Raw64/Raw8: its product with the code is exact in FP16. A format
// that stores rotated vectors (TurboQuant) also changes q and the output: it does both around the loop of the kernel.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "blocks/rope.h"
#include "blocks/state.h"

namespace ts {
namespace blocks {

// KvLayout::codec / KvView::codec. The numbers are lm::KvType's (a test checks it).
enum KvCodec : int { kKvFp16 = 0, kKvBf16 = 1, kKvInt8 = 2, kKvInt4 = 3, kKvNvfp4 = 4, kKvTurboQuant = 5 };

TS_BLK_HD uint32_t blk_f32_bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}
TS_BLK_HD float blk_bits_f32(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
TS_BLK_HD float blk_bf16(uint16_t b) { return blk_bits_f32(static_cast<uint32_t>(b) << 16); }
// Round to nearest even; NaN stays NaN.
TS_BLK_HD uint16_t blk_to_bf16(float f) {
  uint32_t u = blk_f32_bits(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x40u);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}
TS_BLK_HD bool blk_finite(float f) { return (blk_f32_bits(f) & 0x7f800000u) != 0x7f800000u; }

// Byte offset of a group in a block whose payload is `bytes_per_group` bytes a group: K[G][16][d], then V[G][16][d].
TS_BLK_HD size_t kv_group_offset(size_t bytes_per_group, int kv_heads, bool is_v, int g, int slot) {
  return (static_cast<size_t>((is_v ? kv_heads : 0) + g) * kKvBlockTokens + static_cast<size_t>(slot)) * bytes_per_group;
}

#if defined(__HIP__) || defined(__HIPCC__) || defined(__CUDACC__) || defined(TS_EMU)
#if defined(TS_EMU) || defined(TS_DEVICE_HIP) || defined(TS_DEVICE_CUDA)  // after backend/device_compat.h

typedef _Float16 blk_half2 __attribute__((ext_vector_type(2)));
typedef _Float16 blk_half8 __attribute__((ext_vector_type(8)));
typedef uint32_t blk_u32x4 __attribute__((ext_vector_type(4)));

TS_DEVICE uint16_t blk_to_f16(float x) { return __half_as_ushort(__float2half(x)); }
TS_DEVICE void blk_set_error(uint32_t* error, int seq, uint32_t bits) { atomicOr(&error[seq], bits); }

// Two products of FP16 pairs on top of an FP32 sum.
TS_DEVICE float blk_dot2(blk_half2 a, blk_half2 b, float acc) {
#if defined(__HIP_DEVICE_COMPILE__)
  return __builtin_amdgcn_fdot2(a, b, acc, false);
#else
  return acc + static_cast<float>(a.x) * static_cast<float>(b.x) + static_cast<float>(a.y) * static_cast<float>(b.y);
#endif
}

// Block id of cache position `pos` of a slot's layer, or -1 (none, or outside the table).
TS_DEVICE int kv_block_id(const int32_t* table, int num_blocks, int layers, int layer, int blocks_per_seq, int seq,
                          int pos) {
  const int idx = pos / kKvBlockTokens;
  if (idx >= blocks_per_seq) return -1;
  const int id = table[(static_cast<size_t>(seq) * layers + layer) * blocks_per_seq + idx];
  return id < num_blocks ? id : -1;
}

struct KvFp16 {
  static constexpr int kCodec = kKvFp16;
  static constexpr bool kStats = false;
  using Code = uint16_t;  // the stored form of one value
  TS_DEVICE static size_t group_offset(int kv_heads, int d, bool is_v, int g, int slot) {
    return kv_group_offset(static_cast<size_t>(d) * 2, kv_heads, is_v, g, slot);
  }
  TS_DEVICE static float group_scale(const uint8_t*, int, int, bool, int, int) { return 1.0f; }
  TS_DEVICE static Code encode(float x) { return blk_to_f16(x); }
  // The stored form is an infinity or a NaN (out of range, or the input was not finite).
  TS_DEVICE static bool bad(Code c) { return (c & 0x7c00u) == 0x7c00u; }

  struct Raw64 {
    blk_u32x4 w[8];
  };
  // seg: which 64 channels of the group.
  TS_DEVICE static Raw64 load64(const uint8_t* group, int seg) {
    Raw64 r;
    const blk_u32x4* p = reinterpret_cast<const blk_u32x4*>(group + seg * 128);
#pragma unroll
    for (int j = 0; j < 8; ++j) r.w[j] = p[j];
    return r;
  }
  TS_DEVICE static blk_half8 eighth(const Raw64& r, int j) { return __builtin_bit_cast(blk_half8, r.w[j]); }

  using Raw8 = blk_u32x4;
  TS_DEVICE static Raw8 load8(const uint8_t* group, int eight) {
    return reinterpret_cast<const blk_u32x4*>(group)[eight];
  }
  TS_DEVICE static Raw8 zero8() { return blk_u32x4{0u, 0u, 0u, 0u}; }
  TS_DEVICE static blk_half8 values(const Raw8& r) { return __builtin_bit_cast(blk_half8, r); }
};

#endif
#endif

}  // namespace blocks
}  // namespace ts
