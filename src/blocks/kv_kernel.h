// The KV format as a policy of the attention kernels (attn_decode.hip and attn_prefill.hip built with TS_ATTN_KV): what is
// stored, how a lane makes it, and how it is read. FP16 has kernels of its own without any of this (KvFp16 in kv.h);
// KvDevFp16 here is FP16 through the policy, for the tests that show that the policy adds nothing.
//
// A policy has:
//   Split                    the host format that says the same bytes (kv_codecs_split.h)
//   kKeyStats, kValueStats   both or neither: the group's largest |x| is needed before the first value is stored. Such a group is refused as a
//                            whole when a value is not finite or too large (key_fits, value_fits): nothing of it is written
//   kKeyScale, kValueScale   key_scale(), value_scale() are not 1 for every position
//   kPairScales              keys are divided by fixed numbers a channel and the query is multiplied by them
//                            (without: Code, encode(), bad(), group_offset() as KvFp16 has them)
//   KeyCode, ValueCode       one channel in LDS (the new token's own key and value are read back from there)
//   put_key, put_value       a channel (a pair of channels) into the block; put_*_scale: the group's scale
//   key_load, key_own, eighth            64 channels of a stored key, 8 of them as FP16 numbers
//   value_load, value_own, values        8 channels of a stored value as FP16 numbers
//   key_scale, value_scale   FP32 factors of the whole position
#pragma once

#include "backend/device_compat.h"
#include "blocks/kv_codecs_device.h"

namespace ts {
namespace blocks {

// |x| as bits: their order is the order of the numbers, infinity and NaN above all.
TS_DEVICE uint32_t kv_abs_bits(float x) { return blk_f32_bits(x) & 0x7fffffffu; }
TS_DEVICE uint32_t kv_umax(uint32_t a, uint32_t b) { return a > b ? a : b; }
// The largest of a wave's lanes, of 16 neighbours.
TS_DEVICE uint32_t kv_wave_max(uint32_t b) {
#pragma unroll
  for (int q = 1; q < 32; q <<= 1) b = kv_umax(b, ts_shfl_xor(b, q));
  return b;
}

// The exact copies of a served shape are made for this block size: what a pool uses (lm/kv_type.h rounds up to 256).
template <class C>
TS_BLK_HD constexpr size_t kv_copy_block_bytes(int kv_heads, int d) {
  return (C::Split::block_bytes(kv_heads, d) + 255) / 256 * 256;
}

// Orthogonal randomized block-32 Walsh-Hadamard transform (H_32 * D_s / sqrt(32)) across a wave's 32 lanes.
// Preserves inner products (H q)^T (H k) = q^T k exactly while spreading channel outliers for 4-bit key quantization.
TS_DEVICE float kv_fwht32(float x, int ci) {
  const uint32_t h = static_cast<uint32_t>(ci) * 2654435761u;
  if (h & 0x80000000u) x = -x;
#pragma unroll
  for (int q = 1; q < 32; q <<= 1) {
    const float other = ts_shfl_xor(x, q);
    x = (ci & q) ? (other - x) : (x + other);
  }
  return x * 0.1767766952966369f;  // 1 / sqrt(32)
}

// Stored in the loop that makes it, as KvFp16 is: no statistics.
struct KvDevFp16 : KvFp16 {
  using Split = KvSplitFp16;
  static constexpr bool kKeyStats = false, kValueStats = false, kPairScales = false, kHadamard = false;
  static constexpr bool kKeyScale = false, kValueScale = false;
  using KeyCode = uint16_t;
  using ValueCode = uint16_t;
  TS_DEVICE static size_t offset(int kv_heads, int d, bool is_v, int g, int slot) { return group_offset(kv_heads, d, is_v, g, slot); }
  TS_DEVICE static float key_scale(const uint8_t*, int, int, int, int) { return 1.0f; }
  TS_DEVICE static float value_scale(const uint8_t*, int, int, int, int) { return 1.0f; }
  TS_DEVICE static Raw64 key_load(const uint8_t* blk, int kv_heads, int d, int g, int slot, int seg) {
    return KvFp16::load64(blk + offset(kv_heads, d, false, g, slot), seg);
  }
  TS_DEVICE static Raw64 key_own(const KeyCode* codes, int seg) {
    return KvFp16::load64(reinterpret_cast<const uint8_t*>(codes), seg);
  }
  TS_DEVICE static Raw8 value_load(const uint8_t* blk, int kv_heads, int d, int g, int slot, int eight) {
    return KvFp16::load8(blk + offset(kv_heads, d, true, g, slot), eight);
  }
  TS_DEVICE static Raw8 value_own(const ValueCode* codes, int eight) {
    return KvFp16::load8(reinterpret_cast<const uint8_t*>(codes), eight);
  }
  TS_DEVICE static blk_half8 values(const Raw8& r, int) { return KvFp16::values(r); }
  // prefill: channels 8 eight .. + 7 of a stored key or value
  TS_DEVICE static blk_half8 key_eight(const uint8_t* blk, int kv_heads, int d, int g, int slot, int eight) {
    return reinterpret_cast<const blk_half8*>(blk + offset(kv_heads, d, false, g, slot))[eight];
  }
  TS_DEVICE static blk_half8 value_eight(const uint8_t* blk, int kv_heads, int d, int g, int slot, int eight) {
    return reinterpret_cast<const blk_half8*>(blk + offset(kv_heads, d, true, g, slot))[eight];
  }
};

// 4-bit values with a scale byte per 16 channels, chosen by least squares (KvPartInt4s, KvPartNvfp4s: the same numbers, by the
// lanes of a wave). Run says how one value is stored and read. encode_value() and put_value() are called by all 32 lanes of a
// wave, which hold 32 neighbouring channels.
TS_DEVICE uint32_t kv_run_max(uint32_t b) {
#pragma unroll
  for (int q = 1; q < 16; q <<= 1) b = kv_umax(b, ts_shfl_xor(b, q));
  return b;
}
TS_DEVICE float kv_run_sum(float e) {  // kv_tree_sum16
#pragma clang fp contract(off) reassociate(off)
#pragma unroll
  for (int q = 1; q < 16; q <<= 1) e = e + ts_shfl_xor(e, q);
  return e;
}

template <class Split_, class Run>
struct KvDevRunValues {
  static constexpr bool kValueStats = true, kValueScale = Run::kGroupScale;
  using ValueCode = uint16_t;  // in LDS: the code, and the run's byte above it
  TS_DEVICE static typename Split_::Place place(int kv_heads, int d, int g, int slot) { return Split_::place(kv_heads, d, true, g, slot); }
  TS_DEVICE static float value_scale_of(float max) { return Run::group_scale(max); }
  TS_DEVICE static bool value_fits(float max) { return Run::fits(max); }
  TS_DEVICE static float value_scale(const uint8_t* block, int kv_heads, int d, int g, int slot) {
    if constexpr (kValueScale) return kv_load_f32(block + place(kv_heads, d, g, slot).f32);
    else return 1.0f;
  }
  TS_DEVICE static void put_value_scale(uint8_t* block, int kv_heads, int d, int g, int slot, float s) {
    kv_store_f32(block + place(kv_heads, d, g, slot).f32, s);
  }
  TS_DEVICE static ValueCode encode_value(float x, float s) {
    const int b0 = static_cast<int>(Run::first(blk_bits_f32(kv_run_max(kv_abs_bits(x))), s));
    int best = b0;
    float best_error = -1.0f;
#pragma unroll
    for (int k = 1; k >= -8; --k) {
      const int b = b0 + k;
      const bool there = b >= 0 && b <= Run::kLast;
      const float e = kv_run_sum(Run::square_error(x, static_cast<uint32_t>(there ? b : 0), s));
      if (there && (best_error < 0.0f || e < best_error)) {
        best = b;
        best_error = e;
      }
    }
    if constexpr (Run::kGroupScale) {
      if (s == 0.0f) best = 0;
    }
    const uint32_t c = Run::encode(x, static_cast<uint32_t>(best), s);
    return static_cast<ValueCode>(c | static_cast<uint32_t>(best) << 8);
  }
  TS_DEVICE static void put_value(uint8_t* block, int kv_heads, int d, int g, int slot, int ci, ValueCode c) {
    const uint32_t other = ts_shfl_xor(static_cast<uint32_t>(c), 1);
    const typename Split_::Place p = place(kv_heads, d, g, slot);
    if ((ci & 1) == 0) block[p.codes + static_cast<size_t>(ci >> 1)] = static_cast<uint8_t>((c & 15u) | (other & 15u) << 4);
    if ((ci & 15) == 0) block[p.bytes + static_cast<size_t>(ci >> 4)] = static_cast<uint8_t>(c >> 8);
  }

  struct Raw8 {
    uint32_t codes, byte;  // channel i: nibble i
  };
  TS_DEVICE static Raw8 zero8() { return Raw8{0u, 0u}; }
  TS_DEVICE static Raw8 value_load(const uint8_t* block, int kv_heads, int d, int g, int slot, int eight) {
    const typename Split_::Place p = place(kv_heads, d, g, slot);
    return Raw8{reinterpret_cast<const uint32_t*>(block + p.codes)[eight], static_cast<uint32_t>(block[p.bytes + static_cast<size_t>(eight >> 1)])};
  }
  TS_DEVICE static Raw8 value_own(const ValueCode* codes, int eight) {
    Raw8 r{0u, static_cast<uint32_t>(codes[eight * 8]) >> 8};
#pragma unroll
    for (int i = 0; i < 8; ++i) r.codes |= (static_cast<uint32_t>(codes[eight * 8 + i]) & 15u) << (4 * i);
    return r;
  }
  TS_DEVICE static blk_half8 values(const Raw8& r, int) {
    const float scale = Run::byte_scale(r.byte);
    blk_half8 h;
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = static_cast<_Float16>(Run::value((r.codes >> (4 * i)) & 15u) * scale);  // exact
    return h;
  }
  TS_DEVICE static blk_half8 value_eight(const uint8_t* block, int kv_heads, int d, int g, int slot, int eight) {
    return values(value_load(block, kv_heads, d, g, slot, eight), eight);
  }
};

struct KvRunInt4 {
  static constexpr bool kGroupScale = false;
  static constexpr int kLast = 255;
  TS_DEVICE static float group_scale(float) { return 1.0f; }
  TS_DEVICE static bool fits(float max) { return KvInt4::fits(max); }
  TS_DEVICE static uint32_t first(float run_max, float) { return KvInt4::scale_of(run_max); }
  TS_DEVICE static float byte_scale(uint32_t b) { return kv_e5m3_decode(b); }
  TS_DEVICE static float value(uint32_t c) { return KvInt4::value(c); }
  TS_DEVICE static uint32_t encode(float x, uint32_t b, float) { return KvInt4::encode(x, byte_scale(b)); }
  TS_DEVICE static float square_error(float x, uint32_t b, float s) {
#pragma clang fp contract(off) reassociate(off)
    const float p = byte_scale(b) * value(encode(x, b, s));
    const float r = x - p;
    return r * r;
  }
};

struct KvDevFp16Int4s : KvDevFp16Keys<KvFp16Int4s>, KvDevRunValues<KvFp16Int4s, KvRunInt4> {
  using Split = KvFp16Int4s;
};

struct KvRunNvfp4 {
  static constexpr bool kGroupScale = true;
  static constexpr int kLast = static_cast<int>(kE4m3Max);
  TS_DEVICE static float group_scale(float max) { return KvNvfp4::scale_of(max); }
  TS_DEVICE static bool fits(float max) { return KvNvfp4::fits(KvNvfp4::scale_of(max)); }
  TS_DEVICE static uint32_t first(float run_max, float s) { return KvNvfp4::block_scale_of(run_max, s); }
  TS_DEVICE static float byte_scale(uint32_t b) { return kv_e4m3_decode(b); }
  TS_DEVICE static float value(uint32_t c) { return kv_e2m1_decode(c); }
  TS_DEVICE static uint32_t encode(float x, uint32_t b, float s) { return KvNvfp4::encode(x, byte_scale(b) * s); }
  TS_DEVICE static float square_error(float x, uint32_t b, float s) {
#pragma clang fp contract(off) reassociate(off)
    const float p = (value(encode(x, b, s)) * byte_scale(b)) * s;
    const float r = x - p;
    return r * r;
  }
};

struct KvDevFp16Nvfp4s : KvDevFp16Keys<KvFp16Nvfp4s>, KvDevRunValues<KvFp16Nvfp4s, KvRunNvfp4> {
  using Split = KvFp16Nvfp4s;
};

// 4-bit keys with a scale byte per 16 channels, chosen by least squares (mirror of KvDevRunValues for keys).
template <class Split_, class Run, bool kPairScales_, bool kHadamard_>
struct KvDevRunKeys {
  static constexpr bool kKeyStats = true, kKeyScale = Run::kGroupScale;
  static constexpr bool kPairScales = kPairScales_, kHadamard = kHadamard_;
  using KeyCode = uint16_t;  // in LDS: the 4-bit code, and the run's scale byte above it
  TS_DEVICE static typename Split_::Place place(int kv_heads, int d, int g, int slot) { return Split_::place(kv_heads, d, false, g, slot); }
  TS_DEVICE static float key_scale_of(float max) { return Run::group_scale(max); }
  TS_DEVICE static bool key_fits(float max) { return Run::fits(max); }
  TS_DEVICE static float scaled_key(float x, float pair_scale) { return x / pair_scale; }
  TS_DEVICE static float key_scale(const uint8_t* block, int kv_heads, int d, int g, int slot) {
    if constexpr (kKeyScale) return kv_load_f32(block + place(kv_heads, d, g, slot).f32);
    else return 1.0f;
  }
  TS_DEVICE static void put_key_scale(uint8_t* block, int kv_heads, int d, int g, int slot, float s) {
    kv_store_f32(block + place(kv_heads, d, g, slot).f32, s);
  }
  TS_DEVICE static KeyCode encode_key(float x, float s) {
    const int b0 = static_cast<int>(Run::first(blk_bits_f32(kv_run_max(kv_abs_bits(x))), s));
    int best = b0;
    float best_error = -1.0f;
#pragma unroll
    for (int k = 1; k >= -8; --k) {
      const int b = b0 + k;
      const bool there = b >= 0 && b <= Run::kLast;
      const float e = kv_run_sum(Run::square_error(x, static_cast<uint32_t>(there ? b : 0), s));
      if (there && (best_error < 0.0f || e < best_error)) {
        best = b;
        best_error = e;
      }
    }
    if constexpr (Run::kGroupScale) {
      if (s == 0.0f) best = 0;
    }
    const uint32_t c = Run::encode(x, static_cast<uint32_t>(best), s);
    return static_cast<KeyCode>(c | static_cast<uint32_t>(best) << 8);
  }
  TS_DEVICE static void put_key(uint8_t* block, int kv_heads, int d, int g, int slot, int ci, KeyCode c) {
    const uint32_t other = ts_shfl_xor(static_cast<uint32_t>(c), 1);
    const typename Split_::Place p = place(kv_heads, d, g, slot);
    if ((ci & 1) == 0) block[p.codes + static_cast<size_t>(ci >> 1)] = static_cast<uint8_t>((c & 15u) | (other & 15u) << 4);
    if ((ci & 15) == 0) block[p.bytes + static_cast<size_t>(ci >> 4)] = static_cast<uint8_t>(c >> 8);
  }

  struct Raw64 {
    uint32_t codes[8];  // 64 nibbles = 32 bytes
    uint32_t bytes;     // 4 scale bytes (1 per 16 channels)
  };
  TS_DEVICE static Raw64 key_load(const uint8_t* block, int kv_heads, int d, int g, int slot, int seg) {
    const typename Split_::Place p = place(kv_heads, d, g, slot);
    const blk_u32x4 a = kv_load16(block + p.codes + static_cast<size_t>(seg) * 32);
    const blk_u32x4 b = kv_load16(block + p.codes + static_cast<size_t>(seg) * 32 + 16);
    uint32_t sc = 0;
    std::memcpy(&sc, block + p.bytes + static_cast<size_t>(seg) * 4, 4);
    return Raw64{{a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]}, sc};
  }
  TS_DEVICE static Raw64 key_own(const KeyCode* codes, int seg) {
    Raw64 r{};
    const int base = seg * 64;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      uint32_t word = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) word |= (static_cast<uint32_t>(codes[base + w * 8 + i]) & 15u) << (4 * i);
      r.codes[w] = word;
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) r.bytes |= (static_cast<uint32_t>(codes[base + s * 16]) >> 8) << (8 * s);
    return r;
  }
  TS_DEVICE static blk_half8 eighth(const Raw64& r, int j) {
    const float scale = Run::byte_scale((r.bytes >> (8 * (j >> 1))) & 0xffu);
    const uint32_t word = r.codes[j];
    blk_half8 h;
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = static_cast<_Float16>(Run::value((word >> (4 * i)) & 15u) * scale);
    return h;
  }
  TS_DEVICE static blk_half8 key_eight(const uint8_t* block, int kv_heads, int d, int g, int slot, int eight) {
    const typename Split_::Place p = place(kv_heads, d, g, slot);
    const uint32_t word = reinterpret_cast<const uint32_t*>(block + p.codes)[eight];
    const float scale = Run::byte_scale(static_cast<uint32_t>(block[p.bytes + static_cast<size_t>(eight >> 1)]));
    blk_half8 h;
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = static_cast<_Float16>(Run::value((word >> (4 * i)) & 15u) * scale);
    return h;
  }
};

struct KvDevInt4 : KvDevRunKeys<KvInt4Full, KvRunInt4, true, false>, KvDevRunValues<KvInt4Full, KvRunInt4> {
  using Split = KvInt4Full;
};
struct KvDevNvfp4 : KvDevRunKeys<KvNvfp4Full, KvRunNvfp4, true, false>, KvDevRunValues<KvNvfp4Full, KvRunNvfp4> {
  using Split = KvNvfp4Full;
};
struct KvDevTurbo4 : KvDevRunKeys<KvTurbo4, KvRunInt4, false, true>, KvDevRunValues<KvTurbo4, KvRunInt4> {
  using Split = KvTurbo4;
};

// The FP32 product, rounded to FP32 before anything else is done with it. Without this a product that is converted to FP16 next can
// become one mixed-precision instruction, which rounds once, to FP16: in about one case of 2^13 that is another code.
TS_DEVICE float kv_f32_product(float a, float b) {
#pragma clang fp contract(off)
  float y = a * b;
#if defined(__HIP_DEVICE_COMPILE__)
  __asm__ volatile("" : "+v"(y));
#endif
  return y;
}

struct KvPair {
  float hi, lo;
};
// p times s, with the rounding error of the first product.
TS_DEVICE KvPair kv_scale_pair(KvPair p, float s) {
#pragma clang fp contract(off)
  const float hi = p.hi * s;
  const float err = fmaf(p.hi, s, -hi);
  return KvPair{hi, err + p.lo * s};
}
// The smallest power of two that is at least m (m 0 or not a normal number: 1).
TS_DEVICE float kv_pow2_above(float m) {
  const uint32_t u = blk_f32_bits(m);
  if (!(m >= blk_exp2i(-126) && m <= blk_exp2i(126))) return 1.0f;
  return blk_bits_f32((u + 0x7fffffu) & 0x7f800000u);
}

// One lane's channel of the new key or value of a format with statistics: x is the number to store (the key already divided by its
// pair scale), max_bits the group's largest |x| (kv_abs_bits). Writes the code to LDS when there is one, and to the block when
// there is one and the group is taken. Returns the error bits. All lanes of a wave call it for the same vector.
template <class C>
TS_DEVICE uint32_t kv_store_lane(float x, int ci, bool is_v, uint32_t max_bits, uint8_t* blk, int kv_heads, int d, int g, int slot,
                                 typename C::KeyCode* knew, typename C::ValueCode* vnew, float* scale_lds) {
  static_assert(C::kKeyStats && C::kValueStats, "a format without statistics is stored where it is made");
  uint32_t bad = 0;
  const float max = blk_bits_f32(max_bits);
  if (!is_v) {
    const bool take = max_bits < 0x7f800000u && C::key_fits(max);
    const float s = take ? C::key_scale_of(max) : 0.0f;
    if (!take) bad = model::kErrNonFinite;
    if constexpr (C::kKeyScale) {
      if (ci == 0 && scale_lds) scale_lds[0] = s;
      if (ci == 0 && blk && take) C::put_key_scale(blk, kv_heads, d, g, slot, s);
    }
    const typename C::KeyCode c = take ? C::encode_key(x, s) : typename C::KeyCode(0);
    if (knew) knew[ci] = c;
    if (blk && take) C::put_key(blk, kv_heads, d, g, slot, ci, c);
  } else {
    const bool take = max_bits < 0x7f800000u && C::value_fits(max);
    const float s = take ? C::value_scale_of(max) : 0.0f;
    if (!take) bad = model::kErrNonFinite;
    if constexpr (C::kValueScale) {
      if (ci == 0 && scale_lds) scale_lds[1] = s;
      if (ci == 0 && blk && take) C::put_value_scale(blk, kv_heads, d, g, slot, s);
    }
    const typename C::ValueCode c = take ? C::encode_value(x, s) : typename C::ValueCode(0);
    if (vnew) vnew[ci] = c;
    if (blk && take) C::put_value(blk, kv_heads, d, g, slot, ci, c);
  }
  return bad;
}

}  // namespace blocks
}  // namespace ts
