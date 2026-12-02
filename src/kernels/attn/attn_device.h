// Device helpers shared by the attention kernels. Include only from .hip files in this directory,
// after backend/device_compat.h.
#pragma once

#include <cstdint>

#include "backend/device_compat.h"
#include "kernels/attn/attn_common.h"
#include "kernels/attn/attn_internal.h"
#include "blocks/inkling2/layout.h"

#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__gfx1200__) || defined(__gfx1201__)
#define TS_ATTN_GFX12 1
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
#define TS_ATTN_GFX11 1
#else
#error "attention kernels are implemented for gfx11 and gfx12 only"
#endif
#endif

namespace ts {
namespace kernels {
namespace attn {
namespace dev {

using namespace ::ts::model;

typedef _Float16 half2_t __attribute__((ext_vector_type(2)));
typedef _Float16 half8_t __attribute__((ext_vector_type(8)));
typedef _Float16 half16_t __attribute__((ext_vector_type(16)));
typedef float float8_t __attribute__((ext_vector_type(8)));
typedef uint32_t u32x2_t __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4_t __attribute__((ext_vector_type(4)));
typedef uint32_t u32x8_t __attribute__((ext_vector_type(8)));

TS_DEVICE float bf(float x) { return round_bf16(x); }
TS_DEVICE float bf16f(uint16_t b) { return __uint_as_float(static_cast<uint32_t>(b) << 16); }
TS_DEVICE uint16_t to_bf16(float x) { return f32_to_bf16_bits(x); }
TS_DEVICE uint16_t to_f16(float x) { return __half_as_ushort(__float2half(x)); }
TS_DEVICE float f16f(uint16_t h) { return __half2float(__ushort_as_half(h)); }
TS_DEVICE float sigmoidf_(float x) { return 1.0f / (1.0f + __expf(-x)); }

// tau(p), the log-length scale of global layers.
TS_DEVICE float log_tau(int p) {
  float r = static_cast<float>(p + 1) / kLogScaleFloor;
  r = fmaxf(r, 1.0f);
  return logf(r) * kLogScaleAlpha + 1.0f;
}

// Four e4m3 bytes -> two packed half2 (exact): the 7 magnitude bits shifted into an f16 give the
// value times 2^-8 (normal and subnormal alike), so one packed multiply by 256 restores it.
TS_DEVICE u32x2_t e4m3x4_to_f16(uint32_t w) {
  const uint32_t lo = ((w & 0x7fu) << 7) | ((w & 0x80u) << 8) | ((w & 0x7f00u) << 15) | ((w & 0x8000u) << 16);
  const uint32_t hi = ((w & 0x7f0000u) >> 9) | ((w & 0x800000u) >> 8) | ((w & 0x7f000000u) >> 1) | (w & 0x80000000u);
  const half2_t s = {static_cast<_Float16>(256.0f), static_cast<_Float16>(256.0f)};
  const half2_t a = __builtin_bit_cast(half2_t, lo) * s;
  const half2_t b = __builtin_bit_cast(half2_t, hi) * s;
  return u32x2_t{__builtin_bit_cast(uint32_t, a), __builtin_bit_cast(uint32_t, b)};
}

enum class SlotFmt : uint8_t { kF16 = 0, kFp8 = 1, kInt8 = 2, kInt4 = 3, kNvfp4 = 4 };

template <KvDType D, bool IsV>
constexpr SlotFmt slot_fmt() {
  if constexpr (D == KvDType::kF16) return SlotFmt::kF16;
  if constexpr (D == KvDType::kFp8E4M3) return SlotFmt::kFp8;
  if constexpr (D == KvDType::kFp16Int8) return IsV ? SlotFmt::kInt8 : SlotFmt::kF16;
  if constexpr (D == KvDType::kInt8Pair) return SlotFmt::kInt8;
  if constexpr (D == KvDType::kInt4 || D == KvDType::kTurbo4) return SlotFmt::kInt4;
  return SlotFmt::kNvfp4;
}

TS_DEVICE float kv_exp2i(int e) { return __uint_as_float(static_cast<uint32_t>(e + 127) << 23); }

// Unsigned 8-bit float scale codec matching blocks/kv_codecs.h (E5M3 bias 19 for int4/turbo4, E4M3 bias 7 for nvfp4).
TS_DEVICE uint32_t kv_m3_encode(float v, int bias, uint32_t max_code) {
  if (!(v > 0.0f)) return 0u;
  const uint32_t u = __float_as_uint(v);
  int e = static_cast<int>(u >> 23) - 127;
  if (e < 1 - bias) e = 1 - bias;
  const float m = __builtin_rintf(v * kv_exp2i(3 - e));
  const int code = ((e + bias - 1) << 3) + static_cast<int>(m);
  return code > static_cast<int>(max_code) ? max_code : (code < 0 ? 0u : static_cast<uint32_t>(code));
}
TS_DEVICE float kv_m3_decode(uint32_t code, int bias) {
  const int field = static_cast<int>(code >> 3), m = static_cast<int>(code & 7u);
  const float v = static_cast<float>(field == 0 ? m : 8 + m);
  return v * kv_exp2i((field == 0 ? 1 : field) - bias - 3);
}
TS_DEVICE uint32_t kv_e5m3_encode(float v) { return kv_m3_encode(v, 19, 0xffu); }
TS_DEVICE float kv_e5m3_decode(uint32_t b) { return kv_m3_decode(b & 0xffu, 19); }
TS_DEVICE uint32_t kv_e4m3_scale_encode(float v) { return kv_m3_encode(v, 7, 0x7eu); }
TS_DEVICE float kv_e4m3_scale_decode(uint32_t b) { return kv_m3_decode(b & 0x7fu, 7); }

TS_DEVICE uint32_t kv_e2m1_encode(float x) {
  const uint32_t sign = (__float_as_uint(x) >> 28) & 8u;
  const float a = fabsf(x);
  uint32_t c;
  if (a > 5.0f) c = 7u;
  else if (a < 2.0f) c = static_cast<uint32_t>(__builtin_rintf(a * 2.0f));
  else if (a < 4.0f) c = 4u + static_cast<uint32_t>(__builtin_rintf(a - 2.0f));
  else c = 6u;
  return c == 0u ? 0u : (c | sign);
}
TS_DEVICE float kv_e2m1_decode(uint32_t c) {
  const uint32_t k = c & 7u;
  const float v = k < 4u ? static_cast<float>(k) * 0.5f : (k < 6u ? static_cast<float>(k - 2u) : static_cast<float>(2u * k - 8u));
  return (c & 8u) ? -v : v;
}

// Orthogonal randomized block-32 Walsh-Hadamard transform (matching blocks/kv_kernel.h).
TS_DEVICE float fwht32_lane(float x, int ci) {
  const uint32_t h = static_cast<uint32_t>(ci) * 2654435761u;
  if (h & 0x80000000u) x = -x;
#pragma unroll
  for (int q = 1; q < 32; q <<= 1) {
    const float other = ts_shfl_xor(x, q);
    x = (ci & q) ? (other - x) : (x + other);
  }
  return x * 0.1767766952966369f;
}

// Same H_32 transform when each lane holds 4 consecutive channels (lane * 4 + 0..3).
TS_DEVICE void fwht32_4(float x[4], int lane) {
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const uint32_t h = static_cast<uint32_t>(lane * 4 + e) * 2654435761u;
    if (h & 0x80000000u) x[e] = -x[e];
  }
  // Stride 1 (pairs 0-1, 2-3)
  float a0 = x[0] + x[1], a1 = x[0] - x[1], a2 = x[2] + x[3], a3 = x[2] - x[3];
  // Stride 2 (pairs 0-2, 1-3)
  x[0] = a0 + a2;
  x[2] = a0 - a2;
  x[1] = a1 + a3;
  x[3] = a1 - a3;
  // Strides 4, 8, 16 across lanes (bits 0, 1, 2 of lane)
#pragma unroll
  for (int q = 1; q < 8; q <<= 1) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float other = ts_shfl_xor(x[e], q);
      x[e] = (lane & q) ? (other - x[e]) : (x[e] + other);
    }
  }
#pragma unroll
  for (int e = 0; e < 4; ++e) x[e] *= 0.1767766952966369f;
}

TS_DEVICE float warp_max_f(float v) {
#pragma unroll
  for (int q = 1; q < 32; q <<= 1) v = fmaxf(v, ts_shfl_xor(v, q));
  return v;
}
TS_DEVICE float half_warp_max_f(float v) {
#pragma unroll
  for (int q = 1; q < 16; q <<= 1) v = fmaxf(v, ts_shfl_xor(v, q));
  return v;
}

// Decode 8 consecutive channels (eight * 8 .. + 7) from a K or V slot into FP16.
template <KvDType D, bool IsV>
TS_DEVICE half8_t decode_8_from_slot(const uint8_t* slot_ptr, int eight) {
  constexpr SlotFmt F = slot_fmt<D, IsV>();
  if constexpr (F == SlotFmt::kF16) {
    return *reinterpret_cast<const half8_t*>(slot_ptr + eight * 16);
  } else if constexpr (F == SlotFmt::kFp8) {
    const u32x2_t raw = *reinterpret_cast<const u32x2_t*>(slot_ptr + eight * 8);
    const u32x2_t a0 = e4m3x4_to_f16(raw.x), a1 = e4m3x4_to_f16(raw.y);
    return __builtin_bit_cast(half8_t, u32x4_t{a0.x, a0.y, a1.x, a1.y});
  } else if constexpr (F == SlotFmt::kInt8) {
    const u32x2_t raw = *reinterpret_cast<const u32x2_t*>(slot_ptr + eight * 8);
    const float sc = *reinterpret_cast<const float*>(slot_ptr + 128);
    half8_t h;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int v0 = static_cast<int>(raw.x << (24 - 8 * i)) >> 24;
      const int v1 = static_cast<int>(raw.y << (24 - 8 * i)) >> 24;
      h[i] = static_cast<_Float16>(static_cast<float>(v0) * sc);
      h[i + 4] = static_cast<_Float16>(static_cast<float>(v1) * sc);
    }
    return h;
  } else if constexpr (F == SlotFmt::kInt4) {
    const uint32_t word = reinterpret_cast<const uint32_t*>(slot_ptr)[eight];
    const float sc = kv_e5m3_decode(slot_ptr[64 + (eight >> 1)]);
    half8_t h;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int q = static_cast<int>(word << (28 - 4 * i)) >> 28;
      h[i] = static_cast<_Float16>(static_cast<float>(q) * sc);
    }
    return h;
  } else {  // kNvfp4
    const uint32_t word = reinterpret_cast<const uint32_t*>(slot_ptr)[eight];
    const float gs = *reinterpret_cast<const float*>(slot_ptr + 72);
    const float sc = kv_e4m3_scale_decode(slot_ptr[64 + (eight >> 1)]) * gs;
    half8_t h;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t c = (word >> (4 * i)) & 15u;
      h[i] = static_cast<_Float16>(kv_e2m1_decode(c) * sc);
    }
    return h;
  }
}

TS_DEVICE void set_error(const detail::Params& p, int seq, uint32_t bits) {
  if (seq >= 0 && seq < p.max_seqs) atomicOr(&p.error[seq], bits);
}

// Block id of position pos of sequence seq in this visit's slot, or -1.
TS_DEVICE int kv_block(const detail::Params& p, int seq, int pos) {
  int id;
  if (p.global) {
    const int idx = pos >> 4;
    if (idx >= p.global_blocks) return -1;
    id = p.global_table[(static_cast<size_t>(seq) * kNumGlobalSlots + p.kind_index) * p.global_blocks + idx];
  } else {
    id = p.local_table[(static_cast<size_t>(seq) * kNumLocalSlots + p.kind_index) * kLocalRingBlocks +
                       ((pos >> 4) & (kLocalRingBlocks - 1))];
  }
  return (id >= 0 && id < p.num_blocks) ? id : -1;
}

template <KvDType D>
TS_DEVICE uint8_t* kv_block_ptr(const detail::Params& p, int id) {
  return p.pool + static_cast<size_t>(id) * kv_block_bytes(D);
}

template <KvDType D>
TS_DEVICE uint8_t* kv_new_slot_ptr(const detail::Params& p, int t, int kv, int g) {
  constexpr size_t k_bytes = kv_k_slot_bytes(D);
  constexpr size_t v_bytes = kv_v_slot_bytes(D);
  const size_t base = static_cast<size_t>(t) * kv_token_bytes(D);
  if (kv == 0) return static_cast<uint8_t*>(p.kv_new) + base + static_cast<size_t>(g) * k_bytes;
  return static_cast<uint8_t*>(p.kv_new) + base + static_cast<size_t>(kKvHeads) * k_bytes + static_cast<size_t>(g) * v_bytes;
}

TS_DEVICE uint16_t* conv_ptr(const detail::Params& p, int seq, int frame) {
  return p.conv + conv_index(seq, p.slot, frame, 0);
}

// Conv input z of channel `c` (0..1023) at lag l for the token at `pos`: from the chunk
// rows in proj when the lagged position is in this step (>= n), else from the history frames, else 0.
// `off` = kProjK or kProjV; `conv_off` = kConvOffK or kConvOffV.
TS_DEVICE float conv_input(const detail::Params& p, int seq, int t, int pos, int n, int lag, int off, int conv_off,
                           int c) {
  const int q = pos - lag;
  if (q < 0) return 0.0f;
  if (q >= n) return bf16f(p.proj[static_cast<size_t>(t - lag) * kProjLd + off + c]);
  return bf16f(conv_ptr(p, seq, q & (kConvFrames - 1))[conv_off + c]);
}

// The k or v conv output (bf16-valued) of channel c for the token at row t / position pos.
// is_v selects the value conv (taps, dynamic taps and channel offsets).
TS_DEVICE float conv_output(const detail::Params& p, int seq, int t, int pos, int n, bool is_v, int c) {
  // Separate multiplies and adds, as the reference's elementwise conv (no fused multiply-add).
#pragma clang fp contract(off)
  const int off = is_v ? kProjV : kProjK;
  const int conv_off = is_v ? kConvOffV : kConvOffK;
  const uint16_t* row = p.proj + static_cast<size_t>(t) * kProjLd;
  const float4 taps = reinterpret_cast<const float4*>(is_v ? p.v_taps : p.k_taps)[c];
  const float z0 = bf16f(row[off + c]);
  const float z1 = conv_input(p, seq, t, pos, n, 1, off, conv_off, c);
  const float z2 = conv_input(p, seq, t, pos, n, 2, off, conv_off, c);
  const float z3 = conv_input(p, seq, t, pos, n, 3, off, conv_off, c);
  if (p.global) {
    // Dynamic conv: W_l = static_w[l][c] + a_t[g * 4 + l]; sum from lag 0 up; (y + z) / 3.
    const int wo = (is_v ? kProjVw : kProjKw) + (c >> 7) * 4;
    const float w0 = taps.x + bf16f(row[wo + 0]);
    const float w1 = taps.y + bf16f(row[wo + 1]);
    const float w2 = taps.z + bf16f(row[wo + 2]);
    const float w3 = taps.w + bf16f(row[wo + 3]);
    float y = w0 * z0;
    y += w1 * z1;
    y += w2 * z2;
    y += w3 * z3;
    return bf((y + z0) / kDynConvDiv);
  }
  // Static conv: tap index 3 - lag of the checkpoint, summed from the oldest lag; (y + z) / sqrt(5).
  float y = taps.w * z3;
  y += taps.z * z2;
  y += taps.y * z1;
  y += taps.x * z0;
  return bf((y + z0) / kStaticConvDiv);
}

// ---- WMMA (16 x 16 x 16, f16 inputs, f32 accumulate) --------------------------------------------------
// Operand layouts (RDNA3 / RDNA4 ISA guides, as kernels/dense/wmma_arch.h):
//   gfx11: A / B: lane l holds row (A) / column (B) l % 16 with all 16 K values; lanes 16..31 repeat
//          lanes 0..15. D: lane l holds D[2 i + l / 16][l % 16], i = 0..7.
//   gfx12: A / B: lane l holds row / column l % 16 with K values 8 (l / 16) .. +7.
//          D: lane l holds D[8 (l / 16) + i][l % 16].
#if defined(TS_ATTN_GFX11)
constexpr int kOpHalves = 16;
typedef half16_t op_t;
TS_DEVICE int d_row(int i, int lane) { return 2 * i + (lane >> 4); }
TS_DEVICE int op_k0(int /*lane*/) { return 0; }
TS_DEVICE float8_t wmma(op_t a, op_t b, float8_t c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c); }
#else
constexpr int kOpHalves = 8;
typedef half8_t op_t;
TS_DEVICE int d_row(int i, int lane) { return 8 * (lane >> 4) + i; }
TS_DEVICE int op_k0(int lane) { return 8 * (lane >> 4); }
#if defined(TS_ATTN_GFX12)
TS_DEVICE float8_t wmma(op_t a, op_t b, float8_t c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c); }
#else
TS_DEVICE float8_t wmma(op_t, op_t, float8_t c) { return c; }  // host pass only
#endif
#endif

}  // namespace dev
}  // namespace attn
}  // namespace kernels
}  // namespace ts
