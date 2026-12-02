// KV formats that store keys and values differently, on the parts of kv_codecs.h. Host and
// device code in one. No kernel or launcher uses them and they have no KvCodec number yet.
//
//   KvFp16Int8    (a)  K FP16, V int8 with an FP32 scale per group
//   KvInt8g16     (b)  K int8 with a scale byte per 16 channels, V int8 with an FP32 scale per group
//   KvFp16Int4    (c)  K FP16, V the 4-bit form of KvInt4
//   KvFp16Nvfp4   (d)  K FP16, V the form of KvNvfp4
//   KvFp16Int4s   (e)  K FP16, V 4-bit with a byte per 16, chosen by least squares
//   KvFp16Nvfp4s  (f)  K FP16, V as KvNvfp4 with the block scales chosen by least squares
//   KvInt8Pair    (g)  K int8 of the key divided by fixed pair scales, V int8, an FP32 scale per group
//
// A part says how one group is stored: its codes, its scale bytes, its FP32 scale. A block is, each as [G][16] groups: K
// codes, V codes, K bytes, V bytes, K scales, V scales. As in kv_codecs.h a group's bytes are its own.
#pragma once

#include "blocks/kv_codecs.h"

namespace ts {
namespace blocks {

// FP32 to FP16 bits, nearest, ties to even; too large gives infinity.
TS_BLK_HD uint16_t kv_f16_bits(float x) {
  const uint32_t u = blk_f32_bits(x), sign = (u >> 16) & 0x8000u;
  const float a = blk_abs(x);
  if (!(a < 65520.0f)) return static_cast<uint16_t>(sign | 0x7c00u);  // not finite, or rounds above the largest
  int e = static_cast<int>(blk_f32_bits(a) >> 23) - 127;
  if (e < -14) e = -14;
  const uint32_t m = static_cast<uint32_t>(blk_rint(a * blk_exp2i(10 - e)));  // 0..2048
  return static_cast<uint16_t>(sign | ((static_cast<uint32_t>(e + 14) << 10) + m));
}
TS_BLK_HD float kv_f16_value(uint16_t b) {
  const uint32_t field = (b >> 10) & 31u, m = b & 1023u;
  const float v = static_cast<float>(field == 0 ? m : 1024u + m) * blk_exp2i((field == 0 ? 1 : static_cast<int>(field)) - 25);
  return (b & 0x8000u) ? -v : v;
}

struct KvPartFp16 {
  TS_BLK_HD static size_t code_bytes(int d) { return static_cast<size_t>(d) * 2; }
  TS_BLK_HD static size_t scale_bytes(int) { return 0; }
  static constexpr size_t kF32Bytes = 0;
  TS_BLK_HD static KvEncodeResult check(const float* x, int d) {
    bool finite = true;
    const float max = kv_max_abs(x, d, &finite);
    return !finite ? kKvNonFinite : (max < 65520.0f ? kKvEncodeOk : kKvOverflow);
  }
  TS_BLK_HD static void encode(const float* x, int d, uint8_t* codes, uint8_t*, uint8_t*) {
    for (int i = 0; i < d; ++i) {
      const uint16_t h = kv_f16_bits(x[i]);
      std::memcpy(codes + 2 * i, &h, 2);
    }
  }
  TS_BLK_HD static void decode(const uint8_t* codes, const uint8_t*, const uint8_t*, int d, float* out) {
    for (int i = 0; i < d; ++i) {
      uint16_t h;
      std::memcpy(&h, codes + 2 * i, 2);
      out[i] = kv_f16_value(h);
    }
  }
};

struct KvPartInt8 {
  TS_BLK_HD static size_t code_bytes(int d) { return static_cast<size_t>(d); }
  TS_BLK_HD static size_t scale_bytes(int) { return 0; }
  static constexpr size_t kF32Bytes = 4;
  TS_BLK_HD static KvEncodeResult check(const float* x, int d) {
    bool finite = true;
    const float max = kv_max_abs(x, d, &finite);
    return !finite ? kKvNonFinite : (KvInt8::fits(KvInt8::scale_of(max)) ? kKvEncodeOk : kKvOverflow);
  }
  TS_BLK_HD static void encode(const float* x, int d, uint8_t* codes, uint8_t*, uint8_t* f32) {
    bool finite = true;
    const float s = KvInt8::scale_of(kv_max_abs(x, d, &finite));
    for (int i = 0; i < d; ++i) codes[i] = static_cast<uint8_t>(KvInt8::encode(x[i], s));
    std::memcpy(f32, &s, 4);
  }
  TS_BLK_HD static void decode(const uint8_t* codes, const uint8_t*, const uint8_t* f32, int d, float* out) {
    float s;
    std::memcpy(&s, f32, 4);
    for (int i = 0; i < d; ++i) out[i] = s * static_cast<float>(static_cast<int8_t>(codes[i]));
  }
};

// int8 with a scale byte per 16 values: value = E5M3(b) * q, q in [-127, 127]. The byte is E5M3 with bias 23 and is rounded
// up from max / 127 (FP32), so the largest value is never clamped. Codes below 16 are not used: 2^-21 is the smallest scale
// and 480 the largest (60,960 with q 127), so every product is exact in FP16 (a 7-bit code, a 4-bit significand).
struct KvPartInt8g16 {
  static constexpr int kRun = 16;
  static constexpr int kBias = 23;
  static constexpr uint32_t kMinCode = 16;
  TS_BLK_HD static size_t code_bytes(int d) { return static_cast<size_t>(d); }
  TS_BLK_HD static size_t scale_bytes(int d) { return static_cast<size_t>(d) / kRun; }
  static constexpr size_t kF32Bytes = 0;
  TS_BLK_HD static float scale(uint32_t code) { return kv_m3_decode(code, kBias); }
  // The smallest code whose scale is at least max / 127; 256 if there is none.
  TS_BLK_HD static uint32_t code_of(float max) {
    const float want = max / 127.0f;
    uint32_t c = kv_m3_encode(want, kBias, 255u);
    if (c < kMinCode) c = kMinCode;
    return scale(c) < want ? c + 1 : c;  // the nearest is at most one step too small
  }
  TS_BLK_HD static KvEncodeResult check(const float* x, int d) {
    bool finite = true;
    const float max = kv_max_abs(x, d, &finite);
    return !finite ? kKvNonFinite : (code_of(max) <= 255u ? kKvEncodeOk : kKvOverflow);
  }
  TS_BLK_HD static int8_t encode_one(float x, float s) {
    float q = blk_rint(x / s);
    if (q > 127.0f) q = 127.0f;
    if (q < -127.0f) q = -127.0f;
    return static_cast<int8_t>(q);
  }
  TS_BLK_HD static void encode(const float* x, int d, uint8_t* codes, uint8_t* bytes, uint8_t*) {
    for (int r = 0; r < d / kRun; ++r) {
      bool finite = true;
      const uint32_t c = code_of(kv_max_abs(x + r * kRun, kRun, &finite));
      const float s = scale(c);
      bytes[r] = static_cast<uint8_t>(c);
      for (int i = r * kRun; i < (r + 1) * kRun; ++i) codes[i] = static_cast<uint8_t>(encode_one(x[i], s));
    }
  }
  TS_BLK_HD static void decode(const uint8_t* codes, const uint8_t* bytes, const uint8_t*, int d, float* out) {
    for (int i = 0; i < d; ++i) out[i] = scale(bytes[i / kRun]) * static_cast<float>(static_cast<int8_t>(codes[i]));
  }
};

struct KvPartInt4 {
  TS_BLK_HD static size_t code_bytes(int d) { return static_cast<size_t>(d) / 2; }
  TS_BLK_HD static size_t scale_bytes(int d) { return static_cast<size_t>(d) / KvInt4::kRun; }
  static constexpr size_t kF32Bytes = 0;
  TS_BLK_HD static KvEncodeResult check(const float* x, int d) {
    bool finite = true;
    const float max = kv_max_abs(x, d, &finite);
    return !finite ? kKvNonFinite : (KvInt4::fits(max) ? kKvEncodeOk : kKvOverflow);
  }
  TS_BLK_HD static void encode(const float* x, int d, uint8_t* codes, uint8_t* bytes, uint8_t*) {
    for (int r = 0; r < d / KvInt4::kRun; ++r) {
      bool finite = true;
      const uint32_t b = KvInt4::scale_of(kv_max_abs(x + r * KvInt4::kRun, KvInt4::kRun, &finite));
      const float s = kv_e5m3_decode(b);
      bytes[r] = static_cast<uint8_t>(b);
      for (int i = r * KvInt4::kRun; i < (r + 1) * KvInt4::kRun; ++i) kv_put4(codes, i, KvInt4::encode(x[i], s));
    }
  }
  TS_BLK_HD static void decode(const uint8_t* codes, const uint8_t* bytes, const uint8_t*, int d, float* out) {
    for (int i = 0; i < d; ++i) out[i] = KvInt4::value(kv_get4(codes, i)) * kv_e5m3_decode(bytes[i / KvInt4::kRun]);
  }
};

struct KvPartNvfp4 {
  TS_BLK_HD static size_t code_bytes(int d) { return static_cast<size_t>(d) / 2; }
  TS_BLK_HD static size_t scale_bytes(int d) { return static_cast<size_t>(d) / KvNvfp4::kRun; }
  static constexpr size_t kF32Bytes = 4;
  TS_BLK_HD static KvEncodeResult check(const float* x, int d) {
    bool finite = true;
    const float max = kv_max_abs(x, d, &finite);
    return !finite ? kKvNonFinite : (KvNvfp4::fits(KvNvfp4::scale_of(max)) ? kKvEncodeOk : kKvOverflow);
  }
  TS_BLK_HD static void encode(const float* x, int d, uint8_t* codes, uint8_t* bytes, uint8_t* f32) {
    bool finite = true;
    const float s = KvNvfp4::scale_of(kv_max_abs(x, d, &finite));
    for (int r = 0; r < d / KvNvfp4::kRun; ++r) {
      const uint32_t b = KvNvfp4::block_scale_of(kv_max_abs(x + r * KvNvfp4::kRun, KvNvfp4::kRun, &finite), s);
      const float scale = kv_e4m3_decode(b) * s;
      bytes[r] = static_cast<uint8_t>(b);
      for (int i = r * KvNvfp4::kRun; i < (r + 1) * KvNvfp4::kRun; ++i) kv_put4(codes, i, KvNvfp4::encode(x[i], scale));
    }
    std::memcpy(f32, &s, 4);
  }
  TS_BLK_HD static void decode(const uint8_t* codes, const uint8_t* bytes, const uint8_t* f32, int d, float* out) {
    float s;
    std::memcpy(&s, f32, 4);
    for (int i = 0; i < d; ++i) out[i] = (kv_e2m1_decode(kv_get4(codes, i)) * kv_e4m3_decode(bytes[i / KvNvfp4::kRun])) * s;
  }
};

// No fused multiply-add inside: host and device must get the same bits.
#if defined(__clang__)
#define TS_KV_NO_CONTRACT _Pragma("clang fp contract(off)")
#else
#define TS_KV_NO_CONTRACT
#endif

// The sum of 16 numbers, neighbours first (what a wave's lanes do by halves).
TS_BLK_HD float kv_tree_sum16(const float* e) {
  TS_KV_NO_CONTRACT
  float a[16];
  for (int i = 0; i < 16; ++i) a[i] = e[i];
  for (int n = 8; n >= 1; n /= 2)
    for (int i = 0; i < n; ++i) a[i] = a[2 * i] + a[2 * i + 1];
  return a[0];
}

// 4-bit values with a scale byte per 16 that is chosen by least squares: of the byte of max / 7, the next larger one and
// the eight below it (a binade), the one with the smallest sum of squared errors; a tie goes to the larger byte. Reasons,
// before any measurement: an outlier of a run need not set the step of the other fifteen (a clamped outlier can cost less
// than a coarse step), and half the values behind a byte is the next size that keeps the byte count small.
struct KvPartInt4s {
  static constexpr int kRun = 16;
  TS_BLK_HD static size_t code_bytes(int d) { return static_cast<size_t>(d) / 2; }
  TS_BLK_HD static size_t scale_bytes(int d) { return static_cast<size_t>(d) / kRun; }
  static constexpr size_t kF32Bytes = 0;
  TS_BLK_HD static KvEncodeResult check(const float* x, int d) { return KvPartInt4::check(x, d); }
  TS_BLK_HD static float error(const float* x, float scale) {
    TS_KV_NO_CONTRACT
    float e[kRun];
    for (int i = 0; i < kRun; ++i) {
      const float p = scale * KvInt4::value(KvInt4::encode(x[i], scale));
      const float r = x[i] - p;
      e[i] = r * r;
    }
    return kv_tree_sum16(e);
  }
  TS_BLK_HD static uint32_t code_of(const float* x) {
    bool finite = true;
    const uint32_t b0 = KvInt4::scale_of(kv_max_abs(x, kRun, &finite));
    uint32_t best = b0;
    float best_error = -1.0f;
    for (int k = 1; k >= -8; --k) {
      const int b = static_cast<int>(b0) + k;
      if (b < 0 || b > 255) continue;
      const float e = error(x, kv_e5m3_decode(static_cast<uint32_t>(b)));
      if (best_error < 0.0f || e < best_error) {
        best = static_cast<uint32_t>(b);
        best_error = e;
      }
    }
    return best;
  }
  TS_BLK_HD static void encode(const float* x, int d, uint8_t* codes, uint8_t* bytes, uint8_t*) {
    for (int r = 0; r < d / kRun; ++r) {
      const uint32_t b = code_of(x + r * kRun);
      const float s = kv_e5m3_decode(b);
      bytes[r] = static_cast<uint8_t>(b);
      for (int i = r * kRun; i < (r + 1) * kRun; ++i) kv_put4(codes, i, KvInt4::encode(x[i], s));
    }
  }
  TS_BLK_HD static void decode(const uint8_t* codes, const uint8_t* bytes, const uint8_t*, int d, float* out) {
    for (int i = 0; i < d; ++i) out[i] = KvInt4::value(kv_get4(codes, i)) * kv_e5m3_decode(bytes[i / kRun]);
  }
};

// NVFP4 values with the block scale chosen the same way: of the code of max / (6 S), the next larger one and the eight
// below. The stored form and what reads it are KvPartNvfp4's.
struct KvPartNvfp4s {
  static constexpr int kRun = 16;
  TS_BLK_HD static size_t code_bytes(int d) { return KvPartNvfp4::code_bytes(d); }
  TS_BLK_HD static size_t scale_bytes(int d) { return KvPartNvfp4::scale_bytes(d); }
  static constexpr size_t kF32Bytes = 4;
  TS_BLK_HD static KvEncodeResult check(const float* x, int d) { return KvPartNvfp4::check(x, d); }
  TS_BLK_HD static float error(const float* x, float block_scale, float s) {
    TS_KV_NO_CONTRACT
    const float scale = block_scale * s;
    float e[kRun];
    for (int i = 0; i < kRun; ++i) {
      const float p = (kv_e2m1_decode(KvNvfp4::encode(x[i], scale)) * block_scale) * s;
      const float r = x[i] - p;
      e[i] = r * r;
    }
    return kv_tree_sum16(e);
  }
  TS_BLK_HD static uint32_t code_of(const float* x, float s) {
    if (s == 0.0f) return 0u;
    bool finite = true;
    const uint32_t b0 = KvNvfp4::block_scale_of(kv_max_abs(x, kRun, &finite), s);
    uint32_t best = b0;
    float best_error = -1.0f;
    for (int k = 1; k >= -8; --k) {
      const int b = static_cast<int>(b0) + k;
      if (b < 0 || b > static_cast<int>(kE4m3Max)) continue;
      const float e = error(x, kv_e4m3_decode(static_cast<uint32_t>(b)), s);
      if (best_error < 0.0f || e < best_error) {
        best = static_cast<uint32_t>(b);
        best_error = e;
      }
    }
    return best;
  }
  TS_BLK_HD static void encode(const float* x, int d, uint8_t* codes, uint8_t* bytes, uint8_t* f32) {
    bool finite = true;
    const float s = KvNvfp4::scale_of(kv_max_abs(x, d, &finite));
    for (int r = 0; r < d / kRun; ++r) {
      const uint32_t b = code_of(x + r * kRun, s);
      const float scale = kv_e4m3_decode(b) * s;
      bytes[r] = static_cast<uint8_t>(b);
      for (int i = r * kRun; i < (r + 1) * kRun; ++i) kv_put4(codes, i, KvNvfp4::encode(x[i], scale));
    }
    std::memcpy(f32, &s, 4);
  }
  TS_BLK_HD static void decode(const uint8_t* codes, const uint8_t* bytes, const uint8_t* f32, int d, float* out) {
    KvPartNvfp4::decode(codes, bytes, f32, d, out);
  }
};

// Keys divided by a fixed number per channel before they are stored, so that a channel that is always large does not set the
// step of the others. The number comes from the model's own key norm gains, never from data: a key is gain times a vector
// of mean square 1, rotated; the rotation mixes the channels of a pair, so both get the root mean square of the pair's two
// gains. The score is the same when the query's channels are multiplied by it instead: once a token and head, not per key.
// out[d], d even; pairs (i, i + d / 2). A pair without a gain gets 1.
TS_BLK_HD void kv_pair_scales(const float* gains, int d, float* out) {
  const int half = d / 2;
  for (int i = 0; i < half; ++i) {
    const float m = (gains[i] * gains[i] + gains[i + half] * gains[i + half]) * 0.5f;
    const float c = m > 0.0f ? __builtin_sqrtf(m) : 1.0f;
    out[i] = out[i + half] = c;
  }
}

template <class K, class V>
struct KvSplit {
  struct Place {
    size_t codes, bytes, f32;
  };
  TS_BLK_HD static bool supports(int d) { return d > 0 && d % 32 == 0; }
  TS_BLK_HD static size_t half_groups(int kv_heads) { return static_cast<size_t>(kv_heads) * kKvBlockTokens; }
  TS_BLK_HD static size_t block_bytes(int kv_heads, int d) {
    return half_groups(kv_heads) *
           (K::code_bytes(d) + V::code_bytes(d) + K::scale_bytes(d) + V::scale_bytes(d) + K::kF32Bytes + V::kF32Bytes);
  }
  TS_BLK_HD static Place place(int kv_heads, int d, bool is_v, int g, int slot) {
    const size_t n = half_groups(kv_heads), i = static_cast<size_t>(g) * kKvBlockTokens + static_cast<size_t>(slot);
    const size_t codes = n * (K::code_bytes(d) + V::code_bytes(d)), bytes = codes + n * (K::scale_bytes(d) + V::scale_bytes(d));
    Place p;
    p.codes = is_v ? n * K::code_bytes(d) + i * V::code_bytes(d) : i * K::code_bytes(d);
    p.bytes = codes + (is_v ? n * K::scale_bytes(d) + i * V::scale_bytes(d) : i * K::scale_bytes(d));
    p.f32 = bytes + (is_v ? n * K::kF32Bytes + i * V::kF32Bytes : i * K::kF32Bytes);
    return p;
  }
  TS_BLK_HD static KvEncodeResult encode_group(const float* x, uint8_t* block, int kv_heads, int d, bool is_v, int g, int slot) {
    const KvEncodeResult r = is_v ? V::check(x, d) : K::check(x, d);
    if (r != kKvEncodeOk) return r;
    const Place p = place(kv_heads, d, is_v, g, slot);
    if (is_v) V::encode(x, d, block + p.codes, block + p.bytes, block + p.f32);
    else K::encode(x, d, block + p.codes, block + p.bytes, block + p.f32);
    return kKvEncodeOk;
  }
  TS_BLK_HD static void decode_group(const uint8_t* block, int kv_heads, int d, bool is_v, int g, int slot, float* out) {
    const Place p = place(kv_heads, d, is_v, g, slot);
    if (is_v) V::decode(block + p.codes, block + p.bytes, block + p.f32, d, out);
    else K::decode(block + p.codes, block + p.bytes, block + p.f32, d, out);
  }
};

using KvSplitFp16 = KvSplit<KvPartFp16, KvPartFp16>;     // FP16, in the layout of KvFp16
using KvFp16Int8 = KvSplit<KvPartFp16, KvPartInt8>;      // (a)
using KvInt8g16 = KvSplit<KvPartInt8g16, KvPartInt8>;    // (b)
using KvFp16Int4 = KvSplit<KvPartFp16, KvPartInt4>;      // (c)
using KvFp16Nvfp4 = KvSplit<KvPartFp16, KvPartNvfp4>;    // (d)
using KvFp16Int4s = KvSplit<KvPartFp16, KvPartInt4s>;    // (e)
using KvFp16Nvfp4s = KvSplit<KvPartFp16, KvPartNvfp4s>;  // (f)
using KvInt8Pair = KvSplit<KvPartInt8, KvPartInt8>;      // (g), with the keys divided by kv_pair_scales
using KvInt4Full = KvSplit<KvPartInt4s, KvPartInt4s>;    // true 4-bit int4 K+V (72 B/head at d=128)
using KvNvfp4Full = KvSplit<KvPartNvfp4s, KvPartNvfp4s>; // true 4-bit nvfp4 K+V (76 B/head at d=128)
using KvTurbo4 = KvSplit<KvPartInt4s, KvPartInt4s>;      // FWHT-rotated Q/K + 4-bit int4 K+V (72 B/head at d=128)

}  // namespace blocks
}  // namespace ts
