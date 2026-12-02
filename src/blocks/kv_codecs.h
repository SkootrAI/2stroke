// Compressed KV formats, host and device code in one: how a group (the d values of one
// (position, KV head), K or V) is stored and read back. kv.h has the interface they go behind and KvFp16. No launcher uses them yet, and lm/kv_type.cpp refuses them until their gates pass.
//
//   KvInt8   value = s * q                  q int8 in [-127, 127]; s FP32, one per group
//   KvInt4   value = E5M3(b) * q            q int4 in [-7, 7]; b one byte per 32 values (our own byte, below)
//   KvNvfp4  value = (E2M1(c) * E4M3(b)) * S   c 4 bits; b one byte per 16 values; S FP32, one per group
//
// A block (16 positions of one layer), G KV heads, in this order; each part is K[G][16] and then V[G][16]:
//   the codes (d or d/2 bytes a group), the scale bytes (none, d/32 or d/16 a group), the FP32 scales (4, 0 or 4 a group)
// So every code array is 16-byte aligned for d a multiple of 32, and a group's bytes belong to that group alone: writing a
// position never touches another one, and what a group holds does not depend on when or in which order groups are written.
//
// encode_group() refuses a group and writes nothing when an input is not finite (kKvNonFinite) or a value does not fit the
// format (kKvOverflow); the caller sets the sequence's error bit. All arithmetic is FP32, rounding to
// nearest, ties to even, with no contraction needed: no expression has a product and a sum.
#pragma once

#include <cstddef>
#include <cstdint>

#include "blocks/kv.h"

namespace ts {
namespace blocks {

enum KvEncodeResult : uint32_t { kKvEncodeOk = 0, kKvNonFinite = 1, kKvOverflow = 2 };

TS_BLK_HD float blk_abs(float x) { return blk_bits_f32(blk_f32_bits(x) & 0x7fffffffu); }
TS_BLK_HD float blk_rint(float x) { return __builtin_rintf(x); }  // ties to even (the default rounding mode)
// 2^e, -126 <= e <= 127.
TS_BLK_HD float blk_exp2i(int e) { return blk_bits_f32(static_cast<uint32_t>(e + 127) << 23); }

// The largest |x|, and whether every value is finite.
TS_BLK_HD float kv_max_abs(const float* x, int n, bool* finite) {
  float m = 0.0f;
  for (int i = 0; i < n; ++i) {
    const float a = blk_abs(x[i]);
    if (!blk_finite(a)) *finite = false;
    if (a > m) m = a;
  }
  return m;
}

// An unsigned 8-bit float with a 3-bit mantissa (implicit one, subnormals): exponent field 0 is m * 2^(1 - bias - 3), else
// (8 + m) * 2^(field - bias - 3). The nearest code of v >= 0, ties to the even code; `max_code` if v is larger.
TS_BLK_HD uint32_t kv_m3_encode(float v, int bias, uint32_t max_code) {
  const uint32_t u = blk_f32_bits(v);
  int e = static_cast<int>(u >> 23) - 127;       // floor(log2 v) of a normal FP32
  if (e < 1 - bias) e = 1 - bias;                // the subnormal range has the spacing of the first binade
  const float m = blk_rint(v * blk_exp2i(3 - e));  // exact product: a power of two, and v is above the FP32 subnormals here
  // m is 0..16; 16 carries into the next exponent by itself.
  const int code = ((e + bias - 1) << 3) + static_cast<int>(m);
  return code > static_cast<int>(max_code) ? max_code : static_cast<uint32_t>(code);
}
TS_BLK_HD float kv_m3_decode(uint32_t code, int bias) {
  const int field = static_cast<int>(code >> 3), m = static_cast<int>(code & 7u);
  const float v = static_cast<float>(field == 0 ? m : 8 + m);
  return v * blk_exp2i((field == 0 ? 1 : field) - bias - 3);
}

// E4M3 of a scale (the one of the NVFP4 weights): bias 7, largest 448 (0x7e); 0x7f would be the NaN.
constexpr uint32_t kE4m3Max = 0x7eu;
TS_BLK_HD uint32_t kv_e4m3_encode(float v) { return kv_m3_encode(v, 7, kE4m3Max); }
TS_BLK_HD float kv_e4m3_decode(uint32_t b) { return kv_m3_decode(b & 0x7fu, 7); }

// E5M3: our own scale byte of KvInt4. All 256 codes are numbers: 5 exponent bits with bias 19, no sign. Largest 7,680
// (times 7: 53,760, inside FP16), smallest 2^-21, so every product with a code is exact in FP16.
constexpr int kE5m3Bias = 19;
constexpr uint32_t kE5m3Max = 0xffu;
TS_BLK_HD uint32_t kv_e5m3_encode(float v) { return kv_m3_encode(v, kE5m3Bias, kE5m3Max); }
TS_BLK_HD float kv_e5m3_decode(uint32_t b) { return kv_m3_decode(b, kE5m3Bias); }

// E2M1: sign bit, then 0, 0.5, 1, 1.5, 2, 3, 4, 6. a >= 0; nearest, ties to the even code, at most 6.
TS_BLK_HD uint32_t kv_e2m1_encode(float a) {
  if (a > 5.0f) return 7u;  // 5 is a tie of 4 (code 6) and 6 (code 7)
  if (a < 2.0f) return static_cast<uint32_t>(blk_rint(a * 2.0f));          // 0..4: steps of 0.5
  if (a < 4.0f) return 4u + static_cast<uint32_t>(blk_rint(a - 2.0f));     // 2, 3, 4
  return 6u;
}
TS_BLK_HD float kv_e2m1_decode(uint32_t c) {
  const uint32_t k = c & 7u;
  const float v = k < 4u ? static_cast<float>(k) * 0.5f : (k < 6u ? static_cast<float>(k - 2u) : static_cast<float>(2u * k - 8u));
  return (c & 8u) ? -v : v;
}

// Nibble i of a code array: the even channel is the low half of its byte.
TS_BLK_HD uint32_t kv_get4(const uint8_t* p, int i) { return (static_cast<uint32_t>(p[i >> 1]) >> ((i & 1) * 4)) & 15u; }
TS_BLK_HD void kv_put4(uint8_t* p, int i, uint32_t c) {
  const int s = (i & 1) * 4;
  p[i >> 1] = static_cast<uint8_t>((p[i >> 1] & ~(15u << s)) | (c << s));
}

// Places of the parts of a block. codes, bytes: of one group.
TS_BLK_HD size_t kv_groups(int kv_heads) { return static_cast<size_t>(2 * kv_heads) * kKvBlockTokens; }
TS_BLK_HD size_t kv_group_index(int kv_heads, bool is_v, int g, int slot) {
  return static_cast<size_t>((is_v ? kv_heads : 0) + g) * kKvBlockTokens + static_cast<size_t>(slot);
}

struct KvInt8 {
  static constexpr int kCodec = kKvInt8;
  static constexpr bool kStats = true;  // encode needs the group's max |x|
  static constexpr int kGroupScales = 1;
  TS_BLK_HD static bool supports(int d) { return d > 0 && d % 32 == 0; }
  TS_BLK_HD static size_t code_bytes(int d) { return static_cast<size_t>(d); }
  TS_BLK_HD static size_t scale_bytes(int) { return 0; }
  TS_BLK_HD static size_t block_bytes(int kv_heads, int d) { return kv_groups(kv_heads) * (code_bytes(d) + 4); }
  TS_BLK_HD static size_t group_offset(int kv_heads, int d, bool is_v, int g, int slot) {
    return kv_group_index(kv_heads, is_v, g, slot) * code_bytes(d);
  }
  TS_BLK_HD static size_t f32_offset(int kv_heads, int d, bool is_v, int g, int slot) {
    return kv_groups(kv_heads) * code_bytes(d) + kv_group_index(kv_heads, is_v, g, slot) * 4;
  }
  TS_BLK_HD static float group_scale(const uint8_t* block, int kv_heads, int d, bool is_v, int g, int slot) {
    float s;
    std::memcpy(&s, block + f32_offset(kv_heads, d, is_v, g, slot), 4);
    return s;
  }
  // s = max / 127. Below the smallest normal FP32 the group is stored as zeros (s 0).
  TS_BLK_HD static float scale_of(float max) {
    const float s = max / 127.0f;
    return s < blk_exp2i(-126) ? 0.0f : s;
  }
  TS_BLK_HD static bool fits(float s) { return blk_finite(127.0f * s); }  // at the very end of FP32 the largest value is not
  TS_BLK_HD static int8_t encode(float x, float s) {
    if (s == 0.0f) return 0;
    float q = blk_rint(x / s);
    if (q > 127.0f) q = 127.0f;  // max / (max / 127) can round above 127
    if (q < -127.0f) q = -127.0f;
    return static_cast<int8_t>(q);
  }
  TS_BLK_HD static KvEncodeResult encode_group(const float* x, uint8_t* block, int kv_heads, int d, bool is_v, int g, int slot) {
    bool finite = true;
    const float max = kv_max_abs(x, d, &finite);
    if (!finite) return kKvNonFinite;
    const float s = scale_of(max);
    if (!fits(s)) return kKvOverflow;
    uint8_t* codes = block + group_offset(kv_heads, d, is_v, g, slot);
    for (int i = 0; i < d; ++i) codes[i] = static_cast<uint8_t>(encode(x[i], s));
    std::memcpy(block + f32_offset(kv_heads, d, is_v, g, slot), &s, 4);
    return kKvEncodeOk;
  }
  TS_BLK_HD static void decode_group(const uint8_t* block, int kv_heads, int d, bool is_v, int g, int slot, float* out) {
    const float s = group_scale(block, kv_heads, d, is_v, g, slot);
    const uint8_t* codes = block + group_offset(kv_heads, d, is_v, g, slot);
    for (int i = 0; i < d; ++i) out[i] = s * static_cast<float>(static_cast<int8_t>(codes[i]));
  }
};

struct KvInt4 {
  static constexpr int kCodec = kKvInt4;
  static constexpr bool kStats = true;  // encode needs max |x| of every 32 values
  static constexpr int kGroupScales = 0;
  static constexpr int kRun = 32;       // values per scale byte
  TS_BLK_HD static bool supports(int d) { return d > 0 && d % 32 == 0; }
  TS_BLK_HD static size_t code_bytes(int d) { return static_cast<size_t>(d) / 2; }
  TS_BLK_HD static size_t scale_bytes(int d) { return static_cast<size_t>(d) / kRun; }
  TS_BLK_HD static size_t block_bytes(int kv_heads, int d) { return kv_groups(kv_heads) * (code_bytes(d) + scale_bytes(d)); }
  TS_BLK_HD static size_t group_offset(int kv_heads, int d, bool is_v, int g, int slot) {
    return kv_group_index(kv_heads, is_v, g, slot) * code_bytes(d);
  }
  TS_BLK_HD static size_t scale_offset(int kv_heads, int d, bool is_v, int g, int slot) {
    return kv_groups(kv_heads) * code_bytes(d) + kv_group_index(kv_heads, is_v, g, slot) * scale_bytes(d);
  }
  TS_BLK_HD static float group_scale(const uint8_t*, int, int, bool, int, int) { return 1.0f; }
  // The byte of a run: max / 7 in FP32, then the nearest E5M3. A value above the largest byte's does not fit.
  TS_BLK_HD static bool fits(float max) { return max / 7.0f <= 7680.0f; }
  TS_BLK_HD static uint32_t scale_of(float max) { return kv_e5m3_encode(max / 7.0f); }
  TS_BLK_HD static uint32_t encode(float x, float scale) {
    if (scale == 0.0f) return 0u;
    float q = blk_rint(x / scale);
    if (q > 7.0f) q = 7.0f;  // the byte may round below max / 7
    if (q < -7.0f) q = -7.0f;
    return static_cast<uint32_t>(static_cast<int>(q)) & 15u;
  }
  // Two's complement. The encoder never writes 8 (-8).
  TS_BLK_HD static float value(uint32_t c) { return static_cast<float>(static_cast<int>(c ^ 8u) - 8); }
  TS_BLK_HD static KvEncodeResult encode_group(const float* x, uint8_t* block, int kv_heads, int d, bool is_v, int g, int slot) {
    bool finite = true;
    const float max = kv_max_abs(x, d, &finite);
    if (!finite) return kKvNonFinite;
    if (!fits(max)) return kKvOverflow;
    uint8_t* codes = block + group_offset(kv_heads, d, is_v, g, slot);
    uint8_t* bytes = block + scale_offset(kv_heads, d, is_v, g, slot);
    for (int r = 0; r < d / kRun; ++r) {
      bool ok = true;
      const uint32_t b = scale_of(kv_max_abs(x + r * kRun, kRun, &ok));
      const float scale = kv_e5m3_decode(b);
      bytes[r] = static_cast<uint8_t>(b);
      for (int i = r * kRun; i < (r + 1) * kRun; ++i) kv_put4(codes, i, encode(x[i], scale));
    }
    return kKvEncodeOk;
  }
  TS_BLK_HD static void decode_group(const uint8_t* block, int kv_heads, int d, bool is_v, int g, int slot, float* out) {
    const uint8_t* codes = block + group_offset(kv_heads, d, is_v, g, slot);
    const uint8_t* bytes = block + scale_offset(kv_heads, d, is_v, g, slot);
    for (int i = 0; i < d; ++i) out[i] = value(kv_get4(codes, i)) * kv_e5m3_decode(bytes[i / kRun]);
  }
};

struct KvNvfp4 {
  static constexpr int kCodec = kKvNvfp4;
  static constexpr bool kStats = true;  // encode needs max |x| of the group and of every 16 values
  static constexpr int kGroupScales = 1;
  static constexpr int kRun = 16;
  TS_BLK_HD static bool supports(int d) { return d > 0 && d % 32 == 0; }
  TS_BLK_HD static size_t code_bytes(int d) { return static_cast<size_t>(d) / 2; }
  TS_BLK_HD static size_t scale_bytes(int d) { return static_cast<size_t>(d) / kRun; }
  TS_BLK_HD static size_t block_bytes(int kv_heads, int d) { return kv_groups(kv_heads) * (code_bytes(d) + scale_bytes(d) + 4); }
  TS_BLK_HD static size_t group_offset(int kv_heads, int d, bool is_v, int g, int slot) {
    return kv_group_index(kv_heads, is_v, g, slot) * code_bytes(d);
  }
  TS_BLK_HD static size_t scale_offset(int kv_heads, int d, bool is_v, int g, int slot) {
    return kv_groups(kv_heads) * code_bytes(d) + kv_group_index(kv_heads, is_v, g, slot) * scale_bytes(d);
  }
  TS_BLK_HD static size_t f32_offset(int kv_heads, int d, bool is_v, int g, int slot) {
    return kv_groups(kv_heads) * (code_bytes(d) + scale_bytes(d)) + kv_group_index(kv_heads, is_v, g, slot) * 4;
  }
  TS_BLK_HD static float group_scale(const uint8_t* block, int kv_heads, int d, bool is_v, int g, int slot) {
    float s;
    std::memcpy(&s, block + f32_offset(kv_heads, d, is_v, g, slot), 4);
    return s;
  }
  // S = max * f32(1 / 2688), the rule of the NVFP4 weights with the group in the place of the matrix. Below the smallest
  // normal FP32 the group is stored as zeros (S 0).
  TS_BLK_HD static float scale_of(float max) {
    const float s = max * (1.0f / 2688.0f);
    return s < blk_exp2i(-126) ? 0.0f : s;
  }
  TS_BLK_HD static bool fits(float s) { return blk_finite(2688.0f * s); }  // at the very end of FP32 the largest value is not
  TS_BLK_HD static uint32_t block_scale_of(float run_max, float s) { return s == 0.0f ? 0u : kv_e4m3_encode(run_max / (6.0f * s)); }
  // Signed: a small negative value keeps its sign (code 8).
  TS_BLK_HD static uint32_t encode(float x, float scale) {
    const uint32_t sign = blk_f32_bits(x) >> 31 << 3;
    return sign | (scale == 0.0f ? 0u : kv_e2m1_encode(blk_abs(x) / scale));
  }
  TS_BLK_HD static KvEncodeResult encode_group(const float* x, uint8_t* block, int kv_heads, int d, bool is_v, int g, int slot) {
    bool finite = true;
    const float max = kv_max_abs(x, d, &finite);
    if (!finite) return kKvNonFinite;
    const float s = scale_of(max);
    if (!fits(s)) return kKvOverflow;
    uint8_t* codes = block + group_offset(kv_heads, d, is_v, g, slot);
    uint8_t* bytes = block + scale_offset(kv_heads, d, is_v, g, slot);
    for (int r = 0; r < d / kRun; ++r) {
      bool ok = true;
      const uint32_t b = block_scale_of(kv_max_abs(x + r * kRun, kRun, &ok), s);
      const float scale = kv_e4m3_decode(b) * s;  // FP32
      bytes[r] = static_cast<uint8_t>(b);
      for (int i = r * kRun; i < (r + 1) * kRun; ++i) kv_put4(codes, i, encode(x[i], scale));
    }
    std::memcpy(block + f32_offset(kv_heads, d, is_v, g, slot), &s, 4);
    return kKvEncodeOk;
  }
  TS_BLK_HD static void decode_group(const uint8_t* block, int kv_heads, int d, bool is_v, int g, int slot, float* out) {
    const float s = group_scale(block, kv_heads, d, is_v, g, slot);
    const uint8_t* codes = block + group_offset(kv_heads, d, is_v, g, slot);
    const uint8_t* bytes = block + scale_offset(kv_heads, d, is_v, g, slot);
    for (int i = 0; i < d; ++i) out[i] = (kv_e2m1_decode(kv_get4(codes, i)) * kv_e4m3_decode(bytes[i / kRun])) * s;
  }
};

}  // namespace blocks
}  // namespace ts
