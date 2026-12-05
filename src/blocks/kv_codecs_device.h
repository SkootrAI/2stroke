// What a decode or prefill attention kernel needs to read and write two compressed KV formats, in the shape of KvFp16
// (kv.h): KvDevFp16Int8 (FP16 keys, int8 values) and KvDevInt8Pair (int8 keys divided by fixed pair scales, int8 values).
// The stored bytes are KvFp16Int8's and KvInt8Pair's (kv_codecs_split.h). What else a policy has: kv_kernel.h.
//
// Everything here also compiles for the host, where a test runs it lane by lane and compares bytes and values exactly.
//
// What differs from KvFp16, which a kernel has to handle:
//   - keys and values have their own code type, offsets and encode;
//   - kKeyStats / kValueStats: the group's max |x| is needed before the first value is stored (of the rotated key, after the
//     division for KvDevInt8Pair); the scale is stored once a group, at scale_offset();
//   - key_scale() / value_scale() multiply the score or the weight of a whole position, as group_scale() does;
//   - kPairScales: the key is divided by pair_scales[channel] before it is stored, and the query is multiplied by it
//     (scaled_query(), in FP32, then rounded to FP16) before the scores. Nothing else of the loop changes.
// A refusal (kv_max_abs not finite, or fits() false) is the error bit, and nothing of the group is written.
#pragma once

#include "blocks/kv_codecs_split.h"

namespace ts {
namespace blocks {

#if !defined(TS_DEVICE_HIP) && !defined(TS_DEVICE_CUDA) && !defined(TS_EMU)  // kv.h has them there
using ts_f16 = _Float16;
typedef _Float16 blk_half8 __attribute__((vector_size(16)));
typedef uint32_t blk_u32x4 __attribute__((vector_size(16)));
#endif

// One byte as FP16: exact.
TS_BLK_HD ts_f16 kv_i8_half(uint32_t word, int byte) {
  const int shift = 24 - 8 * byte;
  return static_cast<ts_f16>(static_cast<int>(word << shift) >> 24);
}
// Eight bytes of a 16-byte load (half 0 or 1) as FP16.
TS_BLK_HD blk_half8 kv_i8x8_half(blk_u32x4 w, int half) {
  blk_half8 h{};
  for (int i = 0; i < 8; ++i) h[i] = kv_i8_half(w[2 * half + (i >> 2)], i & 3);
  return h;
}
TS_BLK_HD blk_u32x4 kv_load16(const uint8_t* p) {  // 16-byte aligned
  blk_u32x4 w;
  std::memcpy(&w, p, 16);
  return w;
}
TS_BLK_HD float kv_load_f32(const uint8_t* p) {
  float f;
  std::memcpy(&f, p, 4);
  return f;
}

#if defined(TS_DEVICE_HIP) || defined(TS_DEVICE_CUDA) || defined(TS_EMU)
TS_BLK_HD uint16_t kv_dev_f16(float x) { return blk_to_f16(x); }
#else
TS_BLK_HD uint16_t kv_dev_f16(float x) { return kv_f16_bits(x); }
#endif

TS_BLK_HD void kv_store_f32(uint8_t* p, float f) { std::memcpy(p, &f, 4); }

// int8 values with one FP32 scale a group: what both formats use for values.
template <class Split>
struct KvDevInt8Values {
  static constexpr bool kValueStats = true, kValueScale = true;
  using ValueCode = int8_t;
  TS_BLK_HD static size_t value_offset(int kv_heads, int d, int g, int slot) { return Split::place(kv_heads, d, true, g, slot).codes; }
  TS_BLK_HD static size_t value_scale_offset(int kv_heads, int d, int g, int slot) { return Split::place(kv_heads, d, true, g, slot).f32; }
  TS_BLK_HD static float value_scale(const uint8_t* block, int kv_heads, int d, int g, int slot) {
    return kv_load_f32(block + value_scale_offset(kv_heads, d, g, slot));
  }
  TS_BLK_HD static float value_scale_of(float max) { return KvInt8::scale_of(max); }
  TS_BLK_HD static bool value_fits(float max) { return KvInt8::fits(KvInt8::scale_of(max)); }
  TS_BLK_HD static ValueCode encode_value(float x, float s) { return KvInt8::encode(x, s); }

  using Raw8 = blk_u32x4;  // 16 bytes: channels 16 (eight / 2) .. + 15; `eight` odd uses the upper half
  TS_BLK_HD static Raw8 zero8() { return blk_u32x4{0u, 0u, 0u, 0u}; }
  TS_BLK_HD static Raw8 load8(const uint8_t* group, int eight) { return kv_load16(group + (eight >> 1) * 16); }
  TS_BLK_HD static blk_half8 values(const Raw8& r, int eight) { return kv_i8x8_half(r, eight & 1); }

  TS_BLK_HD static void put_value(uint8_t* block, int kv_heads, int d, int g, int slot, int ci, ValueCode c) {
    block[value_offset(kv_heads, d, g, slot) + static_cast<size_t>(ci)] = static_cast<uint8_t>(c);
  }
  TS_BLK_HD static void put_value_scale(uint8_t* block, int kv_heads, int d, int g, int slot, float s) {
    kv_store_f32(block + value_scale_offset(kv_heads, d, g, slot), s);
  }
  TS_BLK_HD static Raw8 value_load(const uint8_t* block, int kv_heads, int d, int g, int slot, int eight) {
    return load8(block + value_offset(kv_heads, d, g, slot), eight);
  }
  TS_BLK_HD static Raw8 value_own(const ValueCode* codes, int eight) { return load8(reinterpret_cast<const uint8_t*>(codes), eight); }
  TS_BLK_HD static blk_half8 value_eight(const uint8_t* block, int kv_heads, int d, int g, int slot, int eight) {
    return values(value_load(block, kv_heads, d, g, slot, eight), eight);
  }
};

// FP16 keys of a format that stores its values otherwise. The group's max is only for the refusal.
template <class Split_>
struct KvDevFp16Keys {
  static constexpr bool kKeyStats = true, kKeyScale = false, kPairScales = false, kHadamard = false;
  using KeyCode = uint16_t;
  TS_BLK_HD static size_t key_offset(int kv_heads, int d, int g, int slot) { return Split_::place(kv_heads, d, false, g, slot).codes; }
  TS_BLK_HD static float key_scale(const uint8_t*, int, int, int, int) { return 1.0f; }
  TS_BLK_HD static float key_scale_of(float) { return 1.0f; }
  TS_BLK_HD static bool key_fits(float max) { return max < 65520.0f; }
  TS_BLK_HD static KeyCode encode_key(float x, float) { return kv_dev_f16(x); }

  struct Raw64 {
    blk_u32x4 w[8];
  };
  TS_BLK_HD static Raw64 load64(const uint8_t* group, int seg) {
    Raw64 r;
#if defined(__clang__)
#pragma unroll
#endif
    for (int j = 0; j < 8; ++j) r.w[j] = kv_load16(group + seg * 128 + j * 16);
    return r;
  }
  TS_BLK_HD static blk_half8 eighth(const Raw64& r, int j) {
    blk_half8 h;
    std::memcpy(&h, &r.w[j], 16);
    return h;
  }

  TS_BLK_HD static void put_key(uint8_t* block, int kv_heads, int d, int g, int slot, int ci, KeyCode c) {
    std::memcpy(block + key_offset(kv_heads, d, g, slot) + static_cast<size_t>(ci) * 2, &c, 2);
  }
  TS_BLK_HD static Raw64 key_load(const uint8_t* block, int kv_heads, int d, int g, int slot, int seg) {
    return load64(block + key_offset(kv_heads, d, g, slot), seg);
  }
  TS_BLK_HD static Raw64 key_own(const KeyCode* codes, int seg) { return load64(reinterpret_cast<const uint8_t*>(codes), seg); }
  TS_BLK_HD static blk_half8 key_eight(const uint8_t* block, int kv_heads, int d, int g, int slot, int eight) {
    const blk_u32x4 w = kv_load16(block + key_offset(kv_heads, d, g, slot) + eight * 16);
    blk_half8 h;
    std::memcpy(&h, &w, 16);
    return h;
  }
};

struct KvDevFp16Int8 : KvDevFp16Keys<KvFp16Int8>, KvDevInt8Values<KvFp16Int8> {
  using Split = KvFp16Int8;
};

struct KvDevInt8Pair : KvDevInt8Values<KvInt8Pair> {
  using Split = KvInt8Pair;
  static constexpr bool kKeyStats = true, kKeyScale = true, kPairScales = true, kHadamard = false;
  using KeyCode = int8_t;
  TS_BLK_HD static size_t key_offset(int kv_heads, int d, int g, int slot) { return Split::place(kv_heads, d, false, g, slot).codes; }
  TS_BLK_HD static size_t key_scale_offset(int kv_heads, int d, int g, int slot) { return Split::place(kv_heads, d, false, g, slot).f32; }
  TS_BLK_HD static float key_scale(const uint8_t* block, int kv_heads, int d, int g, int slot) {
    return kv_load_f32(block + key_scale_offset(kv_heads, d, g, slot));
  }
  TS_BLK_HD static float key_scale_of(float max) { return KvInt8::scale_of(max); }
  TS_BLK_HD static bool key_fits(float max) { return KvInt8::fits(KvInt8::scale_of(max)); }
  TS_BLK_HD static KeyCode encode_key(float x, float s) { return KvInt8::encode(x, s); }
  // The key before it is stored, and the query before the scores.
  TS_BLK_HD static float scaled_key(float x, float pair_scale) { return x / pair_scale; }
  TS_BLK_HD static uint16_t scaled_query(float q, float pair_scale) {  // the product in FP32, then FP16: two roundings
    TS_KV_NO_CONTRACT
    const float y = q * pair_scale;
    return kv_f16_bits(y);
  }

  struct Raw64 {
    blk_u32x4 w[4];
  };
  TS_BLK_HD static Raw64 load64(const uint8_t* group, int seg) {
    Raw64 r;
#if defined(__clang__)
#pragma unroll
#endif
    for (int j = 0; j < 4; ++j) r.w[j] = kv_load16(group + seg * 64 + j * 16);
    return r;
  }
  TS_BLK_HD static blk_half8 eighth(const Raw64& r, int j) { return kv_i8x8_half(r.w[j >> 1], j & 1); }

  TS_BLK_HD static void put_key(uint8_t* block, int kv_heads, int d, int g, int slot, int ci, KeyCode c) {
    block[key_offset(kv_heads, d, g, slot) + static_cast<size_t>(ci)] = static_cast<uint8_t>(c);
  }
  TS_BLK_HD static void put_key_scale(uint8_t* block, int kv_heads, int d, int g, int slot, float s) {
    kv_store_f32(block + key_scale_offset(kv_heads, d, g, slot), s);
  }
  TS_BLK_HD static Raw64 key_load(const uint8_t* block, int kv_heads, int d, int g, int slot, int seg) {
    return load64(block + key_offset(kv_heads, d, g, slot), seg);
  }
  TS_BLK_HD static Raw64 key_own(const KeyCode* codes, int seg) { return load64(reinterpret_cast<const uint8_t*>(codes), seg); }
  TS_BLK_HD static blk_half8 key_eight(const uint8_t* block, int kv_heads, int d, int g, int slot, int eight) {
    return kv_i8x8_half(kv_load16(block + key_offset(kv_heads, d, g, slot) + (eight >> 1) * 16), eight & 1);
  }
};

}  // namespace blocks
}  // namespace ts
