// Apple Metal implementation of ts::kernels::attn (attn.h + blocks/inkling2/layout.h).
#include "kernels/attn/attn.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "backend/metal/metal_backend.h"
#include "kernels/attn/attn_common.h"

namespace ts {
namespace kernels {
namespace attn {
namespace {

namespace mtl = ts::backend::metal;
using namespace ::ts::model;

constexpr const char* kInkAttnMsl = R"msl(
#include <metal_stdlib>
using namespace metal;

constant int kHeads = 24;
constant int kKvHeads = 8;
constant int kHeadDim = 128;
constant int kQDim = 3072;
constant int kRelDim = 16;
constant int kRelExtent = 1024;
constant int kWindow = 1024;
constant int kLocalRingBlocks = 64;
constant int kLocalRingTokens = 1024;
constant int kNumLocalSlots = 40;
constant int kNumGlobalSlots = 8;
constant int kConvSlots = 48;
constant int kConvFrames = 4;
constant int kConvWidth = 6656;
constant int kConvOffK = 0;
constant int kConvOffV = 1024;

constant int kProjQ = 0;
constant int kProjGate = 3072;
constant int kProjRel = 6144;
constant int kProjSink = 6528;
constant int kProjK = 6560;
constant int kProjKw = 7584;
constant int kProjV = 7616;
constant int kProjVw = 8640;
constant int kProjLd = 8704;

constant float kQkClip = 22.627416997969522f;
constant float kRelClip = 8.0f;
constant float kClipEps = 1e-6f;
constant float kRmsEps = 1e-6f;
constant float kAttnScale = 0.08838834764831845f;
constant float kLogScaleFloor = 8192.0f;
constant float kLogScaleAlpha = 0.1f;
constant float kStaticConvDiv = 2.23606797749979f;
constant float kDynConvDiv = 3.0f;

constant uint32_t kErrPastCap = 1u << 2;
constant uint32_t kErrKvBlockMissing = 1u << 3;

inline float bf16_to_f32(uint16_t b) { return as_type<float>(uint32_t(b) << 16); }
inline uint16_t f32_to_bf16(float f) {
  uint32_t u = as_type<uint32_t>(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t(0x7fc0u);
  return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
inline float round_bf16(float f) { return bf16_to_f32(f32_to_bf16(f)); }
inline float sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float log_tau(int p) {
  const float r = max(float(p + 1) / kLogScaleFloor, 1.0f);
  return log(r) * kLogScaleAlpha + 1.0f;
}

inline float kv_exp2i(int e) { return as_type<float>(uint32_t(e + 127) << 23); }

inline uint32_t kv_m3_encode(float v, int bias, uint32_t max_code) {
  if (!(v > 0.0f)) return 0u;
  const uint32_t u = as_type<uint32_t>(v);
  int e = int(u >> 23) - 127;
  if (e < 1 - bias) e = 1 - bias;
  const float m = rint(v * kv_exp2i(3 - e));
  const int code = ((e + bias - 1) << 3) + int(m);
  return code > int(max_code) ? max_code : (code < 0 ? 0u : uint32_t(code));
}
inline float kv_m3_decode(uint32_t code, int bias) {
  const int field = int(code >> 3), m = int(code & 7u);
  const float v = float(field == 0 ? m : (8 + m));
  return v * kv_exp2i((field == 0 ? 1 : field) - bias - 3);
}
inline uint32_t kv_e5m3_encode(float v) { return kv_m3_encode(v, 19, 0xffu); }
inline float kv_e5m3_decode(uint32_t b) { return kv_m3_decode(b & 0xffu, 19); }
inline uint32_t kv_e4m3_scale_encode(float v) { return kv_m3_encode(v, 7, 0x7eu); }
inline float kv_e4m3_scale_decode(uint32_t b) { return kv_m3_decode(b & 0x7fu, 7); }

inline float fp8_e4m3_decode(uint8_t b) {
  const uint32_t s = (uint32_t(b) & 0x80u) << 24;
  const uint32_t e = (uint32_t(b) >> 3) & 0xfu;
  const uint32_t m = uint32_t(b) & 0x7u;
  if (e == 0u) {
    if (m == 0u) return as_type<float>(s);
    const float v = float(m) * (1.0f / 512.0f);
    return s ? -v : v;
  }
  return as_type<float>(s | ((e + 120u) << 23) | (m << 20));
}
inline uint8_t fp8_e4m3_encode(float f) {
  const uint32_t u = as_type<uint32_t>(f);
  const uint32_t s = (u >> 24) & 0x80u;
  const float a = fabs(f);
  if (a >= 448.0f) return uint8_t(s | 0x7eu);
  if (a < (1.0f / 1024.0f)) return uint8_t(s);
  const uint32_t code = kv_m3_encode(a, 7, 0x7eu);
  return uint8_t(s | code);
}

inline uint32_t kv_e2m1_encode(float x) {
  const uint32_t sign = (as_type<uint32_t>(x) >> 28) & 8u;
  const float a = fabs(x);
  uint32_t c;
  if (a > 5.0f) c = 7u;
  else if (a < 2.0f) c = uint32_t(rint(a * 2.0f));
  else if (a < 4.0f) c = 4u + uint32_t(rint(a - 2.0f));
  else c = 6u;
  return c == 0u ? 0u : (c | sign);
}
inline float kv_e2m1_decode(uint32_t c) {
  const uint32_t k = c & 7u;
  const float v = k < 4u ? float(k) * 0.5f : (k < 6u ? float(k - 2u) : float(2u * k - 8u));
  return (c & 8u) ? -v : v;
}

inline void fwht32_4(thread float x[4], int lane) {
  for (int e = 0; e < 4; ++e) {
    const uint32_t h = uint32_t(lane * 4 + e) * 2654435761u;
    if (h & 0x80000000u) x[e] = -x[e];
  }
  const float a0 = x[0] + x[1], a1 = x[0] - x[1], a2 = x[2] + x[3], a3 = x[2] - x[3];
  x[0] = a0 + a2; x[2] = a0 - a2;
  x[1] = a1 + a3; x[3] = a1 - a3;
  for (uint q = 1; q < 8; q <<= 1) {
    for (int e = 0; e < 4; ++e) {
      const float other = simd_shuffle_xor(x[e], q);
      x[e] = (lane & int(q)) ? (other - x[e]) : (x[e] + other);
    }
  }
  for (int e = 0; e < 4; ++e) x[e] *= 0.1767766952966369f;
}

struct InkAttnParams {
  int32_t rows;
  int32_t tokens;
  int32_t decode;
  int32_t global;
  int32_t slot;
  int32_t kind_index;
  int32_t kv_dtype;       // 0=F16, 1=FP8, 2=FP16+INT8, 3=INT8-pair, 4=INT4, 5=NVFP4, 6=TURBO4
  int32_t k_fmt;          // 0=F16, 1=FP8, 2=INT8, 3=INT4, 4=NVFP4
  int32_t v_fmt;
  int32_t k_slot_bytes;
  int32_t v_slot_bytes;
  int32_t tok_bytes;
  int32_t block_bytes;
  int32_t num_blocks;
  int32_t max_seqs;
  int32_t global_blocks;
  int32_t has_kv_f16;
};

inline int kv_block(device const int32_t* local_table, device const int32_t* global_table,
                    constant InkAttnParams& p, int seq, int pos) {
  int id;
  if (p.global) {
    const int idx = pos >> 4;
    if (idx >= p.global_blocks) return -1;
    id = global_table[(size_t(seq) * kNumGlobalSlots + size_t(p.kind_index)) * size_t(p.global_blocks) + size_t(idx)];
  } else {
    id = local_table[(size_t(seq) * kNumLocalSlots + size_t(p.kind_index)) * kLocalRingBlocks +
                     size_t((pos >> 4) & (kLocalRingBlocks - 1))];
  }
  return (id >= 0 && id < p.num_blocks) ? id : -1;
}

inline size_t kv_k_slot_off(constant InkAttnParams& p, int g, int tok) {
  return (size_t(g) * 16u + size_t(tok)) * size_t(p.k_slot_bytes);
}
inline size_t kv_v_slot_off(constant InkAttnParams& p, int g, int tok) {
  return size_t(kKvHeads) * 16u * size_t(p.k_slot_bytes) + (size_t(g) * 16u + size_t(tok)) * size_t(p.v_slot_bytes);
}

inline void encode_4_to_slot(int fmt, thread float y[4], int lane, device uint8_t* slot) {
  if (fmt == 0) {
    device half* h = reinterpret_cast<device half*>(slot + lane * 8);
    h[0] = half(y[0]); h[1] = half(y[1]); h[2] = half(y[2]); h[3] = half(y[3]);
  } else if (fmt == 1) {
    slot[lane * 4 + 0] = fp8_e4m3_encode(y[0]);
    slot[lane * 4 + 1] = fp8_e4m3_encode(y[1]);
    slot[lane * 4 + 2] = fp8_e4m3_encode(y[2]);
    slot[lane * 4 + 3] = fp8_e4m3_encode(y[3]);
  } else if (fmt == 2) {
    float mx = max(max(fabs(y[0]), fabs(y[1])), max(fabs(y[2]), fabs(y[3])));
    mx = simd_max(mx);
    const float sc = mx / 127.0f;
    const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
    for (int e = 0; e < 4; ++e) {
      const int q = int(clamp(rint(y[e] * inv), -127.0f, 127.0f));
      slot[lane * 4 + e] = uint8_t(int8_t(q));
    }
    if (lane == 0) *reinterpret_cast<device float*>(slot + 128) = sc;
  } else if (fmt == 3) {
    float mx = max(max(fabs(y[0]), fabs(y[1])), max(fabs(y[2]), fabs(y[3])));
    mx = max(mx, simd_shuffle_xor(mx, 1));
    mx = max(mx, simd_shuffle_xor(mx, 2));
    const uint32_t b = kv_e5m3_encode(mx / 7.0f);
    const float sc = kv_e5m3_decode(b);
    const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
    uint32_t packed = 0u;
    for (int e = 0; e < 4; ++e) {
      const int q = int(clamp(rint(y[e] * inv), -7.0f, 7.0f));
      packed |= (uint32_t(q) & 15u) << (4 * e);
    }
    *reinterpret_cast<device uint16_t*>(slot + lane * 2) = uint16_t(packed);
    if ((lane & 3) == 0) slot[64 + (lane >> 2)] = uint8_t(b);
  } else {
    float lmx = max(max(fabs(y[0]), fabs(y[1])), max(fabs(y[2]), fabs(y[3])));
    const float gmx = simd_max(lmx);
    const float gs = gmx > 0.0f ? (gmx / 2688.0f) : 0.0f;
    const float inv_gs = gs > 0.0f ? (1.0f / gs) : 0.0f;
    float smx = max(lmx, simd_shuffle_xor(lmx, 1));
    smx = max(smx, simd_shuffle_xor(smx, 2));
    const uint32_t b = kv_e4m3_scale_encode((smx * inv_gs) / 6.0f);
    const float sc = kv_e4m3_scale_decode(b) * gs;
    const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
    uint32_t packed = 0u;
    for (int e = 0; e < 4; ++e) packed |= kv_e2m1_encode(y[e] * inv) << (4 * e);
    *reinterpret_cast<device uint16_t*>(slot + lane * 2) = uint16_t(packed);
    if ((lane & 3) == 0) slot[64 + (lane >> 2)] = uint8_t(b);
    if (lane == 0) *reinterpret_cast<device float*>(slot + 72) = gs;
  }
}

inline void decode_4_from_slot(int fmt, device const uint8_t* slot, int lane, thread float out[4]) {
  if (fmt == 0) {
    device const half* h = reinterpret_cast<device const half*>(slot + lane * 8);
    out[0] = float(h[0]); out[1] = float(h[1]); out[2] = float(h[2]); out[3] = float(h[3]);
  } else if (fmt == 1) {
    out[0] = fp8_e4m3_decode(slot[lane * 4 + 0]);
    out[1] = fp8_e4m3_decode(slot[lane * 4 + 1]);
    out[2] = fp8_e4m3_decode(slot[lane * 4 + 2]);
    out[3] = fp8_e4m3_decode(slot[lane * 4 + 3]);
  } else if (fmt == 2) {
    const float sc = *reinterpret_cast<device const float*>(slot + 128);
    for (int e = 0; e < 4; ++e) out[e] = float(int8_t(slot[lane * 4 + e])) * sc;
  } else if (fmt == 3) {
    const uint32_t packed = uint32_t(*reinterpret_cast<device const uint16_t*>(slot + lane * 2));
    const float sc = kv_e5m3_decode(slot[64 + (lane >> 2)]);
    for (int e = 0; e < 4; ++e) {
      const int q = int((packed >> (4 * e)) & 15u);
      const int sq = (q >= 8) ? (q - 16) : q;
      out[e] = float(sq) * sc;
    }
  } else {
    const uint32_t packed = uint32_t(*reinterpret_cast<device const uint16_t*>(slot + lane * 2));
    const float gs = *reinterpret_cast<device const float*>(slot + 72);
    const float sc = kv_e4m3_scale_decode(slot[64 + (lane >> 2)]) * gs;
    for (int e = 0; e < 4; ++e) out[e] = kv_e2m1_decode((packed >> (4 * e)) & 15u) * sc;
  }
}

// 1) Post-processing: K/V conv + clip/RMS -> kv_new (or kv_pool+conv on decode), Q clip + Rel clip in place.
kernel void ink_attn_post_k(device uint16_t* proj [[buffer(0)]],
                            device const float* q_scale [[buffer(1)]],
                            device const float* rel_scale [[buffer(2)]],
                            device const float* k_taps [[buffer(3)]],
                            device const float* v_taps [[buffer(4)]],
                            device const int32_t* row_seq [[buffer(5)]],
                            device const int32_t* row_npast [[buffer(6)]],
                            device const int32_t* tok_row [[buffer(7)]],
                            device const int32_t* tok_pos [[buffer(8)]],
                            device const int32_t* cap [[buffer(9)]],
                            device atomic_uint* err [[buffer(10)]],
                            device uint16_t* conv [[buffer(11)]],
                            device uint8_t* kv_new [[buffer(12)]],
                            device uint8_t* kv_pool [[buffer(13)]],
                            device const int32_t* local_table [[buffer(14)]],
                            device const int32_t* global_table [[buffer(15)]],
                            device half* kv_f16 [[buffer(16)]],
                            constant InkAttnParams& p [[buffer(17)]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint bid [[threadgroup_position_in_grid]]) {
  const int t = int(bid);
  const int lane = int(tid & 31u);
  const int warp = int(tid >> 5);
  const int b = tok_row[t];
  if (b < 0 || b >= p.rows) return;
  const int seq = row_seq[b];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int pos = tok_pos[t];
  const int n = row_npast[b];
  if (pos < 0 || pos >= cap[seq]) {
    if (tid == 0) atomic_fetch_or_explicit(&err[seq], kErrPastCap, memory_order_relaxed);
    return;
  }

  device uint16_t* row = proj + size_t(t) * kProjLd;
  const float tau = p.global ? log_tau(pos) : 1.0f;
  const int g = warp;

  // K and V conv + clip/RMS (vectorized ushort4 loads)
  auto conv_in4 = [&](int lag, int off, int coff, int c0) -> float4 {
    const int q = pos - lag;
    if (q < 0) return float4(0.0f);
    ushort4 raw;
    if (q >= n) {
      raw = *reinterpret_cast<device const ushort4*>(proj + size_t(t - lag) * kProjLd + size_t(off + c0));
    } else {
      const size_t idx = ((size_t(seq) * kConvSlots + size_t(p.slot)) * kConvFrames + size_t(q & (kConvFrames - 1))) * kConvWidth +
                         size_t(coff + c0);
      raw = *reinterpret_cast<device const ushort4*>(conv + idx);
    }
    return float4(bf16_to_f32(raw.x), bf16_to_f32(raw.y), bf16_to_f32(raw.z), bf16_to_f32(raw.w));
  };

  for (int kv = 0; kv < 2; ++kv) {
    const int off = kv ? kProjV : kProjK;
    const int coff = kv ? kConvOffV : kConvOffK;
    device const float4* taps_arr = reinterpret_cast<device const float4*>(kv ? v_taps : k_taps);
    const int c0 = g * kHeadDim + lane * 4;
    const ushort4 raw0 = *reinterpret_cast<device const ushort4*>(row + off + c0);
    const float4 z0v = float4(bf16_to_f32(raw0.x), bf16_to_f32(raw0.y), bf16_to_f32(raw0.z), bf16_to_f32(raw0.w));
    const float4 z1v = conv_in4(1, off, coff, c0);
    const float4 z2v = conv_in4(2, off, coff, c0);
    const float4 z3v = conv_in4(3, off, coff, c0);
    float dw0 = 0.0f, dw1 = 0.0f, dw2 = 0.0f, dw3 = 0.0f;
    if (p.global) {
      const int wo = (kv ? kProjVw : kProjKw) + g * 4;
      const ushort4 dw = *reinterpret_cast<device const ushort4*>(row + wo);
      dw0 = bf16_to_f32(dw.x);
      dw1 = bf16_to_f32(dw.y);
      dw2 = bf16_to_f32(dw.z);
      dw3 = bf16_to_f32(dw.w);
    }
    float x[4];
    float ss = 0.0f;
    for (int e = 0; e < 4; ++e) {
      const float4 taps = taps_arr[c0 + e];
      const float z0 = z0v[e], z1 = z1v[e], z2 = z2v[e], z3 = z3v[e];
      float cv;
      if (p.global) {
        cv = round_bf16(((taps.x + dw0) * z0 + (taps.y + dw1) * z1 + (taps.z + dw2) * z2 + (taps.w + dw3) * z3 + z0) / kDynConvDiv);
      } else {
        cv = round_bf16((taps.w * z3 + taps.z * z2 + taps.y * z1 + taps.x * z0 + z0) / kStaticConvDiv);
      }
      x[e] = cv;
      ss = fma(cv, cv, ss);
    }
    ss = simd_sum(ss);
    const float f = kv == 0 ? min(kQkClip / (sqrt(ss) + kClipEps), 1.0f)
                            : (1.0f / sqrt(ss / float(kHeadDim) + kRmsEps));
    float y[4];
    for (int e = 0; e < 4; ++e) y[e] = round_bf16(x[e] * f);
    if (p.kv_dtype == 6 && kv == 0) fwht32_4(y, lane);
    if (p.has_kv_f16) {
      const size_t plane = size_t(kKvHeads) * size_t(p.tokens) * kHeadDim;
      *reinterpret_cast<device half4*>(kv_f16 + (kv ? plane : 0u) + (size_t(g) * size_t(p.tokens) + size_t(t)) * kHeadDim + lane * 4) =
          half4(half(y[0]), half(y[1]), half(y[2]), half(y[3]));
    }

    device uint8_t* dst = nullptr;
    if (p.decode) {
      const int id = kv_block(local_table, global_table, p, seq, pos);
      if (id < 0) {
        if (tid == 0) atomic_fetch_or_explicit(&err[seq], kErrKvBlockMissing, memory_order_relaxed);
      } else {
        device uint8_t* blk = kv_pool + size_t(id) * size_t(p.block_bytes);
        dst = blk + (kv ? kv_v_slot_off(p, g, pos & 15) : kv_k_slot_off(p, g, pos & 15));
      }
    } else {
      const size_t base = size_t(t) * size_t(p.tok_bytes);
      dst = kv_new + base + (kv ? (size_t(kKvHeads) * size_t(p.k_slot_bytes) + size_t(g) * size_t(p.v_slot_bytes))
                                : (size_t(g) * size_t(p.k_slot_bytes)));
    }
    if (dst) encode_4_to_slot(kv ? p.v_fmt : p.k_fmt, y, lane, dst);
  }

  // On decode, also update conv frame immediately (single token per row)
  if (p.decode) {
    const size_t fbase = ((size_t(seq) * kConvSlots + size_t(p.slot)) * kConvFrames + size_t(pos & (kConvFrames - 1))) * kConvWidth;
    const int c0 = int(tid) * 4;
    *reinterpret_cast<device ushort4*>(conv + fbase + kConvOffK + c0) = *reinterpret_cast<device const ushort4*>(row + kProjK + c0);
    *reinterpret_cast<device ushort4*>(conv + fbase + kConvOffV + c0) = *reinterpret_cast<device const ushort4*>(row + kProjV + c0);
  }

  // Q clip (in place, vectorized ushort4 + float4)
  for (int hh = 0; hh < 3; ++hh) {
    const int h = 3 * warp + hh;
    const int i0 = h * kHeadDim + lane * 4;
    const ushort4 rawq = *reinterpret_cast<device const ushort4*>(row + kProjQ + i0);
    const float4 qs = *reinterpret_cast<device const float4*>(q_scale + i0);
    float u[4] = {
        bf16_to_f32(rawq.x) * qs.x,
        bf16_to_f32(rawq.y) * qs.y,
        bf16_to_f32(rawq.z) * qs.z,
        bf16_to_f32(rawq.w) * qs.w,
    };
    float ss = fma(u[0], u[0], fma(u[1], u[1], fma(u[2], u[2], u[3] * u[3])));
    ss = simd_sum(ss);
    const float f = min(kQkClip / (sqrt(ss) + kClipEps), 1.0f);
    float q[4];
    for (int e = 0; e < 4; ++e) {
      q[e] = round_bf16(u[e] * f);
      if (p.global) q[e] = round_bf16(q[e] * tau);
    }
    if (p.kv_dtype == 6) fwht32_4(q, lane);
    *reinterpret_cast<device ushort4*>(row + kProjQ + i0) =
        ushort4(f32_to_bf16(q[0]), f32_to_bf16(q[1]), f32_to_bf16(q[2]), f32_to_bf16(q[3]));
  }

  // Rel clip (in place)
  for (int r = 0; r < 2; ++r) {
    const int h = 3 * warp + (r == 0 ? (lane >> 4) : 2);
    const bool act = (r == 0) || (lane < 16);
    const int i = h * kRelDim + (lane & 15);
    const float u = act ? (bf16_to_f32(row[kProjRel + i]) * rel_scale[i]) : 0.0f;
    float ss = u * u;
    ss += simd_shuffle_xor(ss, 8);
    ss += simd_shuffle_xor(ss, 4);
    ss += simd_shuffle_xor(ss, 2);
    ss += simd_shuffle_xor(ss, 1);
    if (act) {
      const float f = min(kRelClip / (sqrt(ss) + kClipEps), 1.0f);
      float v = round_bf16(u * f);
      if (p.global) v = round_bf16(v * tau);
      row[kProjRel + i] = f32_to_bf16(v);
    }
  }
}

// 2) Attention compute: Grid (kHeads, tokens), TG 256 (8 SIMD groups split keys, zero barriers in KV loop).
kernel void ink_attn_attend_k(device const uint16_t* proj [[buffer(0)]],
                              device const uint16_t* rel_table [[buffer(1)]],
                              device const int32_t* row_seq [[buffer(2)]],
                              device const int32_t* row_npast [[buffer(3)]],
                              device const int32_t* row_tok0 [[buffer(4)]],
                              device const int32_t* tok_row [[buffer(5)]],
                              device const int32_t* tok_pos [[buffer(6)]],
                              device const int32_t* cap [[buffer(7)]],
                              device const uint8_t* kv_new [[buffer(8)]],
                              device const uint8_t* kv_pool [[buffer(9)]],
                              device const int32_t* local_table [[buffer(10)]],
                              device const int32_t* global_table [[buffer(11)]],
                              device uint16_t* attn_out [[buffer(12)]],
                              constant InkAttnParams& p [[buffer(13)]],
                              uint2 tid2 [[thread_position_in_threadgroup]],
                              uint2 bid [[threadgroup_position_in_grid]]) {
  const uint tid = tid2.x;
  const int warp = int(tid >> 5);
  const int lane = int(tid & 31u);
  const int h = int(bid.x);
  const int t = int(bid.y);
  if (h >= kHeads || t >= p.tokens) return;
  const int b = tok_row[t];
  if (b < 0 || b >= p.rows) return;
  const int seq = row_seq[b];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int qpos = tok_pos[t];
  if (qpos < 0 || qpos >= cap[seq]) return;
  const int n = row_npast[b];
  const int t0 = row_tok0[b];
  const int g = h / 3;

  device const uint16_t* qr = proj + size_t(t) * kProjLd;
  float q_reg[4];
  for (int e = 0; e < 4; ++e) q_reg[e] = bf16_to_f32(qr[kProjQ + h * kHeadDim + lane * 4 + e]);
  float rel_s[16];
  for (int i = 0; i < 16; ++i) rel_s[i] = bf16_to_f32(qr[kProjRel + h * kRelDim + i]);
  const float sink = bf16_to_f32(qr[kProjSink + h]);

  const int kstart = p.global ? 0 : max(0, qpos - (kWindow - 1));
  float m_max = -INFINITY;
  float l_sum = 0.0f;
  float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (int kp = kstart + warp; kp <= qpos; kp += 8) {
    device const uint8_t* kptr = nullptr;
    device const uint8_t* vptr = nullptr;
    if (p.decode || kp < n) {
      const int id = kv_block(local_table, global_table, p, seq, kp);
      if (id < 0) continue;
      device const uint8_t* blk = kv_pool + size_t(id) * size_t(p.block_bytes);
      kptr = blk + kv_k_slot_off(p, g, kp & 15);
      vptr = blk + kv_v_slot_off(p, g, kp & 15);
    } else {
      const size_t base = size_t(t0 + kp - n) * size_t(p.tok_bytes);
      kptr = kv_new + base + size_t(g) * size_t(p.k_slot_bytes);
      vptr = kv_new + base + size_t(kKvHeads) * size_t(p.k_slot_bytes) + size_t(g) * size_t(p.v_slot_bytes);
    }
    float k_reg[4], v_reg[4];
    decode_4_from_slot(p.k_fmt, kptr, lane, k_reg);
    decode_4_from_slot(p.v_fmt, vptr, lane, v_reg);
    float dot = fma(q_reg[0], k_reg[0], fma(q_reg[1], k_reg[1], fma(q_reg[2], k_reg[2], q_reg[3] * k_reg[3])));
    dot = simd_sum(dot);
    float score = round_bf16(round_bf16(dot) * kAttnScale);
    const int delta = qpos - kp;
    if (delta < kRelExtent) {
      device const uint16_t* rt = rel_table + size_t(delta) * kRelDim;
      float bias = 0.0f;
      for (int i = 0; i < 16; ++i) bias = fma(rel_s[i], bf16_to_f32(rt[i]), bias);
      score = round_bf16(score + round_bf16(bias));
    }
    const float new_m = max(m_max, score);
    const float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - new_m);
    const float beta = exp(score - new_m);
    l_sum = l_sum * alpha + beta;
    for (int e = 0; e < 4; ++e) o_reg[e] = fma(o_reg[e], alpha, beta * v_reg[e]);
    m_max = new_m;
  }

  threadgroup float sm_m[8];
  threadgroup float sm_l[8];
  threadgroup float sm_o[8][128];
  if (lane == 0) { sm_m[warp] = m_max; sm_l[warp] = l_sum; }
  for (int e = 0; e < 4; ++e) sm_o[warp][lane * 4 + e] = o_reg[e];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (int(tid) < kHeadDim) {
    float gm = sink;
    for (int w = 0; w < 8; ++w) gm = max(gm, sm_m[w]);
    float gl = exp(sink - gm);
    float go = 0.0f;
    for (int w = 0; w < 8; ++w) {
      if (sm_l[w] > 0.0f) {
        const float f = exp(sm_m[w] - gm);
        gl += sm_l[w] * f;
        go += sm_o[w][tid] * f;
      }
    }
    const float ov = round_bf16(go / gl);
    const float gate = sigmoid_f(bf16_to_f32(qr[kProjGate + h * kHeadDim + int(tid)]));
    attn_out[size_t(t) * kQDim + h * kHeadDim + int(tid)] = f32_to_bf16(ov * gate);
  }
}

// 2b) Tiled simdgroup_half8x8 FlashAttention prefill (rows == 1, tokens >= 16):
// Grid: (kHeads, ceil(tokens / 16)), TG: 128 (4 SIMD groups).
kernel void ink_attn_prefill_fa_k(device const uint16_t* proj [[buffer(0)]],
                                  device const uint16_t* rel_table [[buffer(1)]],
                                  device const int32_t* row_seq [[buffer(2)]],
                                  device const int32_t* row_npast [[buffer(3)]],
                                  device const int32_t* row_tok0 [[buffer(4)]],
                                  device const int32_t* tok_pos [[buffer(5)]],
                                  device const int32_t* cap [[buffer(6)]],
                                  device const half* kv_f16 [[buffer(7)]],
                                  device const uint8_t* kv_pool [[buffer(8)]],
                                  device const int32_t* local_table [[buffer(9)]],
                                  device const int32_t* global_table [[buffer(10)]],
                                  device uint16_t* attn_out [[buffer(11)]],
                                  constant InkAttnParams& p [[buffer(12)]],
                                  uint2 tid2 [[thread_position_in_threadgroup]],
                                  uint2 bid [[threadgroup_position_in_grid]]) {
  const uint tid = tid2.x;
  const uint sg = tid >> 5;
  const uint lane = tid & 31u;
  const int h = int(bid.x);
  const int num_q_tiles = (p.tokens + 15) >> 4;
  const int q0 = (num_q_tiles - 1 - int(bid.y)) * 16;
  if (h >= kHeads || q0 < 0 || q0 >= p.tokens) return;
  const int nq = min(16, p.tokens - q0);
  const int seq = row_seq[0];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int n = row_npast[0];
  const int t0 = row_tok0[0];
  const int g = h / 3;

  threadgroup half q_s[16][128];
  threadgroup half kv_s[32][128];
  threadgroup float o_s[16][128];
  threadgroup float s_s[16][32];
  threadgroup half p_s[16][32];
  threadgroup float rel_s[16][16];
  threadgroup float m_s[16];
  threadgroup float l_s[16];
  threadgroup float alpha_s[16];

  // Load Q (16 x 128 BF16 -> half)
  for (int r = 0; r < 16; ++r) {
    if (r < nq) {
      device const uint16_t* qr = proj + size_t(q0 + r) * kProjLd + kProjQ + h * kHeadDim;
      q_s[r][tid] = half(bf16_to_f32(qr[tid]));
    } else {
      q_s[r][tid] = half(0.0f);
    }
    o_s[r][tid] = 0.0f;
  }
  // Load rel_s (16 x 16) and initialize sink (m_s = sink, l_s = 1.0f)
  for (int idx = int(tid); idx < 256; idx += 128) {
    const int r = idx >> 4;
    const int c = idx & 15;
    rel_s[r][c] = (r < nq) ? bf16_to_f32(proj[size_t(q0 + r) * kProjLd + kProjRel + h * kRelDim + c]) : 0.0f;
  }
  if (int(tid) < 16) {
    m_s[tid] = (int(tid) < nq) ? bf16_to_f32(proj[size_t(q0 + int(tid)) * kProjLd + kProjSink + h]) : -INFINITY;
    l_s[tid] = (int(tid) < nq) ? 1.0f : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int qpos_min = tok_pos[q0];
  const int qpos_max = tok_pos[q0 + nq - 1];
  const int kv_start = p.global ? 0 : max(0, qpos_min - (kWindow - 1));
  const int kv_end = qpos_max + 1;
  const size_t plane = size_t(kKvHeads) * size_t(p.tokens) * kHeadDim;
  device const half* ks_base = kv_f16 + size_t(g) * size_t(p.tokens) * kHeadDim;
  device const half* vs_base = kv_f16 + plane + size_t(g) * size_t(p.tokens) * kHeadDim;

  for (int kv0 = kv_start; kv0 < kv_end; kv0 += 32) {
    const int nkv = min(32, kv_end - kv0);

    // 1) Load K tile [32][128]
    {
      const int kr = int(tid >> 2);      // 0..31
      const int kc = int(tid & 3u) * 32; // 0, 32, 64, 96
      if (kr < nkv) {
        const int kp = kv0 + kr;
        if (kp >= n) {
          device const uint4* src = reinterpret_cast<device const uint4*>(ks_base + size_t(t0 + kp - n) * kHeadDim + kc);
          threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(&kv_s[kr][kc]);
          dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
        } else {
          const int id = kv_block(local_table, global_table, p, seq, kp);
          if (id >= 0) {
            device const uint8_t* kptr = kv_pool + size_t(id) * size_t(p.block_bytes) + kv_k_slot_off(p, g, kp & 15);
            for (int i = 0; i < 8; ++i) {
              float tmp[4];
              decode_4_from_slot(p.k_fmt, kptr, (kc >> 2) + i, tmp);
              kv_s[kr][kc + i * 4 + 0] = half(tmp[0]);
              kv_s[kr][kc + i * 4 + 1] = half(tmp[1]);
              kv_s[kr][kc + i * 4 + 2] = half(tmp[2]);
              kv_s[kr][kc + i * 4 + 3] = half(tmp[3]);
            }
          } else {
            for (int c = 0; c < 32; ++c) kv_s[kr][kc + c] = half(0.0f);
          }
        }
      } else {
        for (int c = 0; c < 32; ++c) kv_s[kr][kc + c] = half(0.0f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2) S = Q @ K^T (16 x 32)
    simdgroup_float8x8 s_acc[2];
    s_acc[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    s_acc[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int kk = 0; kk < 128; kk += 8) {
      simdgroup_half8x8 kb;
      simdgroup_load(kb, &kv_s[sg * 8][kk], 128, ulong2(0, 0), true);
      simdgroup_half8x8 qa0, qa1;
      simdgroup_load(qa0, &q_s[0][kk], 128);
      simdgroup_load(qa1, &q_s[8][kk], 128);
      simdgroup_multiply_accumulate(s_acc[0], qa0, kb, s_acc[0]);
      simdgroup_multiply_accumulate(s_acc[1], qa1, kb, s_acc[1]);
    }
    simdgroup_store(s_acc[0], &s_s[0][sg * 8], 32);
    simdgroup_store(s_acc[1], &s_s[8][sg * 8], 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3) Relative bias + causal/window mask + online softmax (4 warps x 4 rows = 16 rows, 32 lanes = 32 KV cols)
    for (int rb = 0; rb < 4; ++rb) {
      const int r = rb * 4 + int(sg);
      const int c = int(lane);
      const int qpos = (r < nq) ? tok_pos[q0 + r] : -1;
      const int kp = kv0 + c;
      const bool valid = (c < nkv) && (qpos >= 0) && (kp <= qpos) && (p.global || kp > qpos - kWindow);
      float sc = valid ? (s_s[r][c] * kAttnScale) : -INFINITY;
      if (valid) {
        const int delta = qpos - kp;
        if (delta < kRelExtent) {
          device const uint16_t* rt = rel_table + size_t(delta) * kRelDim;
          float bias = 0.0f;
          for (int i = 0; i < 16; ++i) bias = fma(rel_s[r][i], bf16_to_f32(rt[i]), bias);
          sc += bias;
        }
      }
      const float tile_m = simd_max(sc);
      const float old_m = m_s[r];
      const float new_m = max(old_m, tile_m);
      const float alpha = (old_m == -INFINITY) ? 0.0f : exp(old_m - new_m);
      const float pv = (sc == -INFINITY) ? 0.0f : exp(sc - new_m);
      const float tile_l = simd_sum(pv);
      if (lane == 0) {
        m_s[r] = new_m;
        l_s[r] = l_s[r] * alpha + tile_l;
        alpha_s[r] = alpha;
      }
      p_s[r][c] = half(pv);
    }

    // 4) Load V tile [32][128] and rescale o_s by alpha_s
    {
      const int kr = int(tid >> 2);
      const int kc = int(tid & 3u) * 32;
      if (kr < nkv) {
        const int kp = kv0 + kr;
        if (kp >= n) {
          device const uint4* src = reinterpret_cast<device const uint4*>(vs_base + size_t(t0 + kp - n) * kHeadDim + kc);
          threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(&kv_s[kr][kc]);
          dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
        } else {
          const int id = kv_block(local_table, global_table, p, seq, kp);
          if (id >= 0) {
            device const uint8_t* vptr = kv_pool + size_t(id) * size_t(p.block_bytes) + kv_v_slot_off(p, g, kp & 15);
            for (int i = 0; i < 8; ++i) {
              float tmp[4];
              decode_4_from_slot(p.v_fmt, vptr, (kc >> 2) + i, tmp);
              kv_s[kr][kc + i * 4 + 0] = half(tmp[0]);
              kv_s[kr][kc + i * 4 + 1] = half(tmp[1]);
              kv_s[kr][kc + i * 4 + 2] = half(tmp[2]);
              kv_s[kr][kc + i * 4 + 3] = half(tmp[3]);
            }
          } else {
            for (int c = 0; c < 32; ++c) kv_s[kr][kc + c] = half(0.0f);
          }
        }
      } else {
        for (int c = 0; c < 32; ++c) kv_s[kr][kc + c] = half(0.0f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int r = 0; r < nq; ++r) {
      o_s[r][tid] *= alpha_s[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5) O += P @ V (16 x 32 @ 32 x 128, each warp owns 32 cols of D=128)
    simdgroup_float8x8 o_acc[2][4];
    for (int rb = 0; rb < 2; ++rb)
      for (int j = 0; j < 4; ++j) simdgroup_load(o_acc[rb][j], &o_s[rb * 8][sg * 32 + j * 8], 128);
    for (int kk = 0; kk < 32; kk += 8) {
      simdgroup_half8x8 pa0, pa1;
      simdgroup_load(pa0, &p_s[0][kk], 32);
      simdgroup_load(pa1, &p_s[8][kk], 32);
      for (int j = 0; j < 4; ++j) {
        simdgroup_half8x8 vb;
        simdgroup_load(vb, &kv_s[kk][sg * 32 + j * 8], 128);
        simdgroup_multiply_accumulate(o_acc[0][j], pa0, vb, o_acc[0][j]);
        simdgroup_multiply_accumulate(o_acc[1][j], pa1, vb, o_acc[1][j]);
      }
    }
    for (int rb = 0; rb < 2; ++rb)
      for (int j = 0; j < 4; ++j) simdgroup_store(o_acc[rb][j], &o_s[rb * 8][sg * 32 + j * 8], 128);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Epilogue: normalize by l_s, apply output gate, store BF16
  for (int r = 0; r < nq; ++r) {
    const int t = q0 + r;
    const float ov = round_bf16(o_s[r][tid] / l_s[r]);
    const float gate = sigmoid_f(bf16_to_f32(proj[size_t(t) * kProjLd + kProjGate + h * kHeadDim + int(tid)]));
    attn_out[size_t(t) * kQDim + h * kHeadDim + int(tid)] = f32_to_bf16(ov * gate);
  }
}

// 3) Commit (prefill only): kv_new -> kv_pool + conv frames for last 4 positions.
kernel void ink_attn_commit_k(device const uint16_t* proj [[buffer(0)]],
                              device const int32_t* row_seq [[buffer(1)]],
                              device const int32_t* row_npast [[buffer(2)]],
                              device const int32_t* row_ntok [[buffer(3)]],
                              device const int32_t* tok_row [[buffer(4)]],
                              device const int32_t* tok_pos [[buffer(5)]],
                              device const int32_t* cap [[buffer(6)]],
                              device atomic_uint* err [[buffer(7)]],
                              device uint16_t* conv [[buffer(8)]],
                              device const uint8_t* kv_new [[buffer(9)]],
                              device uint8_t* kv_pool [[buffer(10)]],
                              device const int32_t* local_table [[buffer(11)]],
                              device const int32_t* global_table [[buffer(12)]],
                              constant InkAttnParams& p [[buffer(13)]],
                              uint tid [[thread_position_in_threadgroup]],
                              uint bid [[threadgroup_position_in_grid]]) {
  const int t = int(bid);
  const int b = tok_row[t];
  if (b < 0 || b >= p.rows) return;
  const int seq = row_seq[b];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int pos = tok_pos[t];
  const int n = row_npast[b];
  if (pos < 0 || pos >= cap[seq]) return;
  const int T = row_ntok[b];

  if (p.global || pos >= n + T - kLocalRingTokens) {
    const int id = kv_block(local_table, global_table, p, seq, pos);
    if (id < 0) {
      if (tid == 0) atomic_fetch_or_explicit(&err[seq], kErrKvBlockMissing, memory_order_relaxed);
    } else {
      device uint8_t* blk = kv_pool + size_t(id) * size_t(p.block_bytes);
      const int k_chunks = p.k_slot_bytes >> 4;
      const int v_chunks = p.v_slot_bytes >> 4;
      const int total_k = kKvHeads * k_chunks;
      const int total_v = kKvHeads * v_chunks;
      const int tok = pos & 15;
      const size_t base = size_t(t) * size_t(p.tok_bytes);
      if (int(tid) < total_k) {
        const int gg = int(tid) / k_chunks, c = int(tid) % k_chunks;
        device const uint4* src = reinterpret_cast<device const uint4*>(kv_new + base + size_t(gg) * size_t(p.k_slot_bytes) + size_t(c) * 16);
        device uint4* dst = reinterpret_cast<device uint4*>(blk + kv_k_slot_off(p, gg, tok) + size_t(c) * 16);
        *dst = *src;
      }
      if (int(tid) < total_v) {
        const int gg = int(tid) / v_chunks, c = int(tid) % v_chunks;
        device const uint4* src = reinterpret_cast<device const uint4*>(
            kv_new + base + size_t(kKvHeads) * size_t(p.k_slot_bytes) + size_t(gg) * size_t(p.v_slot_bytes) + size_t(c) * 16);
        device uint4* dst = reinterpret_cast<device uint4*>(blk + kv_v_slot_off(p, gg, tok) + size_t(c) * 16);
        *dst = *src;
      }
    }
  }
  if (pos >= n + T - kConvFrames) {
    device const uint16_t* row = proj + size_t(t) * kProjLd;
    const size_t fbase = ((size_t(seq) * kConvSlots + size_t(p.slot)) * kConvFrames + size_t(pos & (kConvFrames - 1))) * kConvWidth;
    const int c0 = int(tid) * 4;
    for (int e = 0; e < 4; ++e) {
      conv[fbase + kConvOffK + c0 + e] = row[kProjK + c0 + e];
      conv[fbase + kConvOffV + c0 + e] = row[kProjV + c0 + e];
    }
  }
}
)msl";

constexpr const char* kLib = "metal_ink_attn";

int slot_fmt_code(KvDType dt, bool is_v) {
  switch (dt) {
    case KvDType::kF16: return 0;
    case KvDType::kFp8E4M3: return 1;
    case KvDType::kFp16Int8: return is_v ? 2 : 0;
    case KvDType::kInt8Pair: return 2;
    case KvDType::kInt4:
    case KvDType::kTurbo4: return 3;
    case KvDType::kNvfp4: return 4;
  }
  return 0;
}

}  // namespace

size_t attention_workspace_bytes_with_config(int, int, const AttnConfig&) { return 0; }
size_t attention_workspace_bytes(int, int, int) { return 0; }

Status attention_with_config(backend::Stream& s, const VisitCtx& ctx, const AttnConfig&) {
  if (ctx.visit < 0 || ctx.visit >= kVisits || !ctx.layer || !ctx.batch || !ctx.buf)
    return invalid_argument("metal attn: bad ctx");
  const StepBatch& bt = *ctx.batch;
  const StepBuffers& buf = *ctx.buf;
  const AttnWeights& w = ctx.layer->attn;
  const VisitInfo vi = visit_info(ctx.visit);
  const KvCacheView& kv = ctx.kv;

  struct {
    int32_t rows, tokens, decode, global, slot, kind_index;
    int32_t kv_dtype, k_fmt, v_fmt, k_slot_bytes, v_slot_bytes, tok_bytes, block_bytes;
    int32_t num_blocks, max_seqs, global_blocks, has_kv_f16;
  } p{};
  p.rows = bt.rows;
  p.tokens = bt.tokens;
  p.decode = bt.decode ? 1 : 0;
  p.global = vi.global ? 1 : 0;
  p.slot = vi.slot;
  p.kind_index = slot_kind_index(vi.slot);
  p.kv_dtype = static_cast<int32_t>(kv.dtype);
  p.k_fmt = slot_fmt_code(kv.dtype, false);
  p.v_fmt = slot_fmt_code(kv.dtype, true);
  p.k_slot_bytes = static_cast<int32_t>(kv_k_slot_bytes(kv.dtype));
  p.v_slot_bytes = static_cast<int32_t>(kv_v_slot_bytes(kv.dtype));
  p.tok_bytes = static_cast<int32_t>(kv_token_bytes(kv.dtype));
  p.block_bytes = static_cast<int32_t>(kv_block_bytes(kv.dtype));
  p.num_blocks = kv.num_blocks;
  p.max_seqs = kv.max_seqs;
  p.global_blocks = kv.global_blocks;

  void* kv_f16_ptr = nullptr;
  const bool use_fa_prefill = (!bt.decode && bt.rows == 1 && bt.tokens >= 16);
  if (use_fa_prefill) {
    const size_t f16_bytes = size_t(2) * size_t(kKvHeads) * size_t(bt.tokens) * size_t(kHeadDim) * sizeof(uint16_t);
    kv_f16_ptr = mtl::scratch_buffer(s, "ink_kv_f16", f16_bytes);
  }
  p.has_kv_f16 = kv_f16_ptr ? 1 : 0;

  const void* dummy = buf.attn_out;
  const void* kv_new_ptr = buf.kv_new ? buf.kv_new : dummy;
  const void* lt_ptr = kv.local_table ? static_cast<const void*>(kv.local_table) : dummy;
  const void* gt_ptr = kv.global_table ? static_cast<const void*>(kv.global_table) : dummy;

  {
    mtl::BufferArg bufs[17] = {
        {0, buf.proj},    {1, w.q_clip_scale}, {2, w.rel_clip_scale}, {3, w.k_taps},
        {4, w.v_taps},    {5, bt.row_seq},     {6, bt.row_npast},     {7, bt.tok_row},
        {8, bt.tok_pos},  {9, ctx.seqs.cap},   {10, ctx.seqs.error},  {11, ctx.conv.data},
        {12, kv_new_ptr}, {13, kv.pool},       {14, lt_ptr},          {15, gt_ptr},
        {16, kv_f16_ptr ? kv_f16_ptr : dummy},
    };
    mtl::BytesArg bytes[1] = {{17, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kInkAttnMsl;
    d.kernel_name = "ink_attn_post_k";
    d.grid[0] = static_cast<uint32_t>(bt.tokens);
    d.tg[0] = 256;
    d.bufs = bufs;
    d.num_bufs = 17;
    d.bytes = bytes;
    d.num_bytes = 1;
    TS_RETURN_IF_ERROR(mtl::dispatch(s, d));
  }
  if (kv_f16_ptr) {
    mtl::BufferArg bufs[12] = {
        {0, buf.proj},    {1, w.rel_table}, {2, bt.row_seq},  {3, bt.row_npast},
        {4, bt.row_tok0}, {5, bt.tok_pos},  {6, ctx.seqs.cap}, {7, kv_f16_ptr},
        {8, kv.pool},     {9, lt_ptr},      {10, gt_ptr},      {11, buf.attn_out},
    };
    mtl::BytesArg bytes[1] = {{12, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kInkAttnMsl;
    d.kernel_name = "ink_attn_prefill_fa_k";
    d.grid[0] = static_cast<uint32_t>(kHeads);
    d.grid[1] = static_cast<uint32_t>((bt.tokens + 15) / 16);
    d.tg[0] = 128;
    d.bufs = bufs;
    d.num_bufs = 12;
    d.bytes = bytes;
    d.num_bytes = 1;
    TS_RETURN_IF_ERROR(mtl::dispatch(s, d));
  } else {
    mtl::BufferArg bufs[13] = {
        {0, buf.proj},     {1, w.rel_table}, {2, bt.row_seq},   {3, bt.row_npast},
        {4, bt.row_tok0},  {5, bt.tok_row},  {6, bt.tok_pos},   {7, ctx.seqs.cap},
        {8, kv_new_ptr},   {9, kv.pool},     {10, lt_ptr},      {11, gt_ptr},
        {12, buf.attn_out},
    };
    mtl::BytesArg bytes[1] = {{13, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kInkAttnMsl;
    d.kernel_name = "ink_attn_attend_k";
    d.grid[0] = static_cast<uint32_t>(kHeads);
    d.grid[1] = static_cast<uint32_t>(bt.tokens);
    d.tg[0] = 256;
    d.bufs = bufs;
    d.num_bufs = 13;
    d.bytes = bytes;
    d.num_bytes = 1;
    TS_RETURN_IF_ERROR(mtl::dispatch(s, d));
  }
  if (!bt.decode) {
    mtl::BufferArg bufs[13] = {
        {0, buf.proj},    {1, bt.row_seq},  {2, bt.row_npast}, {3, bt.row_ntok},
        {4, bt.tok_row},  {5, bt.tok_pos},  {6, ctx.seqs.cap}, {7, ctx.seqs.error},
        {8, ctx.conv.data}, {9, kv_new_ptr}, {10, kv.pool},    {11, lt_ptr},
        {12, gt_ptr},
    };
    mtl::BytesArg bytes[1] = {{13, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kInkAttnMsl;
    d.kernel_name = "ink_attn_commit_k";
    d.grid[0] = static_cast<uint32_t>(bt.tokens);
    d.tg[0] = 256;
    d.bufs = bufs;
    d.num_bufs = 13;
    d.bytes = bytes;
    d.num_bytes = 1;
    TS_RETURN_IF_ERROR(mtl::dispatch(s, d));
  }
  return Status::ok();
}

Status attention(backend::Stream& s, const VisitCtx& ctx) { return attention_with_config(s, ctx, AttnConfig{}); }

Status fill_proj_test(backend::Stream&, const StepBatch&, uint16_t*, uint64_t) {
  return unimplemented("metal attn::fill_proj_test");
}
Status fill_kv_random(backend::Stream&, void*, KvDType, size_t, uint64_t) {
  return unimplemented("metal attn::fill_kv_random");
}

}  // namespace attn
}  // namespace kernels
}  // namespace ts
