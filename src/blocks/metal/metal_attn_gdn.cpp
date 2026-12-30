// Apple Metal implementations of paged attention (FP16 KV) and Gated DeltaNet (GDN).
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "backend/metal/metal_backend.h"
#include "blocks/attn_kv.h"
#include "blocks/gdn.h"

namespace ts {
namespace blocks {
namespace {

namespace mtl = backend::metal;

constexpr const char* kAttnGdnMsl = R"msl(
#include <metal_stdlib>
using namespace metal;

inline float bf16_to_f32(uint16_t u) {
  return as_type<float>(uint32_t(u) << 16);
}

inline uint16_t f32_to_bf16(float f) {
  uint32_t u = as_type<uint32_t>(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x0040u);
  uint32_t r = 0x7fffu + ((u >> 16) & 1u);
  return uint16_t((u + r) >> 16);
}

inline float silu_f(float x) {
  return x / (1.0f + exp(-x));
}

inline float softplus_f(float x) {
  return x > 20.0f ? x : log(1.0f + exp(x));
}

inline void rope_sincos(uint64_t turn, int pos, thread float& c, thread float& s) {
  // turn is 2^64 * theta^(-2j/d) / (2*pi); pos * turn wraps modulo 2^64 -> fraction of full turn.
  const uint64_t prod = uint64_t(uint32_t(pos)) * turn;
  const float angle = float(uint32_t(prod >> 32)) * (6.283185307179586f / 4294967296.0f);
  c = cos(angle);
  s = sin(angle);
}

// ---- KV quantization codec helpers (bit-exact match with kv_codecs.h / kv_kernel.h) ----
// Part kinds: 0=FP16, 1=INT8, 2=INT4S (E5M3 scale/16), 3=NVFP4S (E4M3 scale/16 + FP32 group scale).
inline float kv_exp2i(int e) { return as_type<float>(uint32_t(e + 127) << 23); }

inline uint32_t kv_m3_encode(float v, int bias, uint32_t max_code) {
  const uint32_t u = as_type<uint32_t>(v);
  int e = int(u >> 23) - 127;
  if (e < 1 - bias) e = 1 - bias;
  const float m = rint(v * kv_exp2i(3 - e));
  const int code = ((e + bias - 1) << 3) + int(m);
  return code > int(max_code) ? max_code : uint32_t(code);
}

inline float kv_m3_decode(uint32_t code, int bias) {
  const int field = int(code >> 3), m = int(code & 7u);
  const float v = float(field == 0 ? m : 8 + m);
  return v * kv_exp2i((field == 0 ? 1 : field) - bias - 3);
}

inline uint32_t kv_e5m3_encode(float v) { return kv_m3_encode(v, 19, 0xffu); }
inline float kv_e5m3_decode(uint32_t b) { return kv_m3_decode(b, 19); }
inline uint32_t kv_e4m3_encode(float v) { return kv_m3_encode(v, 7, 0x7eu); }
inline float kv_e4m3_decode(uint32_t b) { return kv_m3_decode(b & 0x7fu, 7); }

inline uint32_t kv_e2m1_encode(float a) {
  if (a > 5.0f) return 7u;
  if (a < 2.0f) return uint32_t(rint(a * 2.0f));
  if (a < 4.0f) return 4u + uint32_t(rint(a - 2.0f));
  return 6u;
}

inline float kv_e2m1_decode(uint32_t c) {
  const uint32_t k = c & 7u;
  const float v = k < 4u ? float(k) * 0.5f : (k < 6u ? float(k - 2u) : float(2u * k - 8u));
  return (c & 8u) ? -v : v;
}

inline uint32_t kv_int4_encode(float x, float scale) {
  if (scale == 0.0f) return 0u;
  float q = clamp(rint(x / scale), -7.0f, 7.0f);
  return uint32_t(int(q)) & 15u;
}

inline float kv_int4_decode(uint32_t c) { return float(int(c ^ 8u) - 8); }

inline uint32_t kv_nvfp4_encode(float x, float scale) {
  const uint32_t sign = (as_type<uint32_t>(x) >> 31) << 3;
  return sign | (scale == 0.0f ? 0u : kv_e2m1_encode(fabs(x) / scale));
}

inline float kv_fwht32(float x, int ci) {
  const uint32_t h = uint32_t(ci) * 2654435761u;
  if (h & 0x80000000u) x = -x;
  for (uint q = 1; q < 32; q <<= 1) {
    const float other = simd_shuffle_xor(x, q);
    x = (ci & int(q)) ? (other - x) : (x + other);
  }
  return x * 0.1767766952966369f;
}

inline float kv_run16_max(float a) {
  for (uint q = 1; q < 16; q <<= 1) a = max(a, simd_shuffle_xor(a, q));
  return a;
}

inline float kv_run16_sum(float e) {
  for (uint q = 1; q < 16; q <<= 1) e += simd_shuffle_xor(e, q);
  return e;
}

// ---- Paged Attention (FP16 + all 7 compressed KV codecs) ----
struct AttnParams {
  int32_t rows;
  int32_t tokens;
  int32_t heads;
  int32_t kv_heads;
  int32_t head_dim;
  int32_t rot_dim;
  int32_t rope_half;
  int32_t qkv_ld;
  int32_t q_off;
  int32_t k_off;
  int32_t v_off;
  int32_t out_ld;
  int32_t has_q_gain;
  int32_t has_k_gain;
  int32_t v_norm;
  int32_t layer;
  int32_t layers;
  int32_t blocks_per_seq;
  int32_t num_blocks;
  int32_t block_bytes;
  int32_t max_seqs;
  int32_t decode;
  int32_t sliding_window;
  float norm_eps;
  float norm_gain_bias;
  float score_scale;
  int32_t k_part;           // 0=FP16, 1=INT8, 2=INT4S, 3=NVFP4S
  int32_t v_part;           // 0=FP16, 1=INT8, 2=INT4S, 3=NVFP4S
  int32_t use_pair_scales;  // divide K by pair_scales, multiply Q by pair_scales
  int32_t use_hadamard;     // apply kv_fwht32 to Q and K (turbo4)
  int32_t k_code_b;
  int32_t v_code_b;
  int32_t k_scale_b;
  int32_t v_scale_b;
  int32_t k_f32_b;
  int32_t v_f32_b;
  int32_t write_scratch;
  int32_t has_pos3;
  int32_t use_sparse;
  int32_t sparse_max_tiles;
};

struct KvPlace {
  size_t codes;
  size_t bytes;
  size_t f32;
};

inline KvPlace kv_place(constant AttnParams& p, bool is_v, int g, int slot) {
  const size_t n = size_t(p.kv_heads) * 16u;
  const size_t i = size_t(g) * 16u + size_t(slot);
  const size_t codes_end = n * size_t(p.k_code_b + p.v_code_b);
  const size_t bytes_end = codes_end + n * size_t(p.k_scale_b + p.v_scale_b);
  KvPlace pl;
  pl.codes = is_v ? (n * size_t(p.k_code_b) + i * size_t(p.v_code_b)) : (i * size_t(p.k_code_b));
  pl.bytes = codes_end + (is_v ? (n * size_t(p.k_scale_b) + i * size_t(p.v_scale_b)) : (i * size_t(p.k_scale_b)));
  pl.f32 = bytes_end + (is_v ? (n * size_t(p.k_f32_b) + i * size_t(p.v_f32_b)) : (i * size_t(p.k_f32_b)));
  return pl;
}

inline int kv_block_id(device const int32_t* table, constant AttnParams& p, int seq, int pos) {
  const int idx = pos >> 4;  // kKvBlockTokens == 16
  if (idx < 0 || idx >= p.blocks_per_seq) return -1;
  const int id = table[(size_t(seq) * p.layers + p.layer) * p.blocks_per_seq + idx];
  return (id >= 0 && id < p.num_blocks) ? id : -1;
}

// Writes K/V into paged KV cache (FP16 or any compressed codec) for every token. Grid: (kv_heads, tokens), TG: 256.
kernel void attn_kv_write_k(device const uint16_t* qkv [[buffer(0)]],
                            device const uint16_t* k_gain [[buffer(1)]],
                            device const uint64_t* rope [[buffer(2)]],
                            device const int32_t* tok_row [[buffer(3)]],
                            device const int32_t* tok_pos [[buffer(4)]],
                            device const int32_t* row_seq [[buffer(5)]],
                            device const int32_t* block_table [[buffer(6)]],
                            device uint8_t* kv_pool [[buffer(7)]],
                            device const float* pair_scales [[buffer(8)]],
                            device half* k_scratch [[buffer(9)]],
                            device half* v_scratch [[buffer(10)]],
                            device const int32_t* pos3 [[buffer(11)]],
                            constant AttnParams& p [[buffer(12)]],
                            uint2 tid2 [[thread_position_in_threadgroup]],
                            uint2 bid [[threadgroup_position_in_grid]]) {
  const uint tid = tid2.x;
  const int g = int(bid.x);
  const int t = int(bid.y);
  if (g >= p.kv_heads || t >= p.tokens) return;
  const int row = p.decode ? t : tok_row[t];
  if (row < 0 || row >= p.rows) return;
  const int seq = row_seq[row];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int pos = tok_pos[t];
  const int blk = kv_block_id(block_table, p, seq, pos);
  if (blk < 0) return;

  const int d = p.head_dim;
  const int slot = pos & 15;
  device const uint16_t* ksrc = qkv + size_t(t) * p.qkv_ld + p.k_off + g * d;
  device const uint16_t* vsrc = qkv + size_t(t) * p.qkv_ld + p.v_off + g * d;

  threadgroup float kbuf[256];
  threadgroup float vbuf[256];
  float kss = 0.0f, vss = 0.0f;
  if (int(tid) < d) {
    float kv = bf16_to_f32(ksrc[tid]);
    float vv = bf16_to_f32(vsrc[tid]);
    kbuf[tid] = kv;
    vbuf[tid] = vv;
    kss = kv * kv;
    vss = vv * vv;
  }
  kss = simd_sum(kss);
  vss = simd_sum(vss);
  threadgroup float sk[8], sv[8];
  const uint warp = tid >> 5, lane = tid & 31;
  if (lane == 0) { sk[warp] = kss; sv[warp] = vss; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (warp == 0) {
    float ak = lane < 8 ? sk[lane] : 0.0f;
    float av = lane < 8 ? sv[lane] : 0.0f;
    ak = simd_sum(ak);
    av = simd_sum(av);
    if (lane == 0) { sk[0] = ak; sv[0] = av; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float k_inv = p.has_k_gain ? rsqrt(sk[0] / float(d) + p.norm_eps) : 1.0f;
  const float v_inv = p.v_norm ? rsqrt(sv[0] / float(d) + p.norm_eps) : 1.0f;

  if (int(tid) < d) {
    if (p.has_k_gain) kbuf[tid] *= k_inv * (bf16_to_f32(k_gain[tid]) + p.norm_gain_bias);
    if (p.v_norm) vbuf[tid] *= v_inv;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // RoPE on K
  const int rdim = p.rot_dim > 0 ? p.rot_dim : d;
  const int half_r = rdim >> 1;
  if (int(tid) < half_r) {
    const int pair = int(tid);
    const int axis = (pair % 3 == 1 && pair < 33) ? 1 : (pair % 3 == 2 && pair < 30) ? 2 : 0;
    const int rpos = p.has_pos3 ? pos3[3 * t + axis] : pos;
    float c, s;
    rope_sincos(rope[tid], rpos, c, s);
    const int i0 = p.rope_half ? int(tid) : (int(tid) * 2);
    const int i1 = p.rope_half ? (int(tid) + half_r) : (int(tid) * 2 + 1);
    const float x0 = kbuf[i0], x1 = kbuf[i1];
    kbuf[i0] = x0 * c - x1 * s;
    kbuf[i1] = x1 * c + x0 * s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float kx = int(tid) < d ? kbuf[tid] : 0.0f;
  float vx = int(tid) < d ? vbuf[tid] : 0.0f;
  if (int(tid) < d) {
    if (p.use_pair_scales) kx /= pair_scales[tid];
    if (p.use_hadamard) kx = kv_fwht32(kx, int(tid));
    if (p.write_scratch) {
      const size_t soff = (size_t(g) * size_t(p.tokens) + size_t(t)) * size_t(d) + size_t(tid);
      k_scratch[soff] = half(kx);
      v_scratch[soff] = half(vx);
    }
  }

  // Group max(|k|) and max(|v|) across all d lanes (needed for INT8 and NVFP4S)
  float km = simd_max(int(tid) < d ? fabs(kx) : 0.0f);
  float vm = simd_max(int(tid) < d ? fabs(vx) : 0.0f);
  if (lane == 0) { sk[warp] = km; sv[warp] = vm; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (warp == 0) {
    float ak = lane < 8 ? sk[lane] : 0.0f;
    float av = lane < 8 ? sv[lane] : 0.0f;
    ak = simd_max(ak);
    av = simd_max(av);
    if (lane == 0) { sk[0] = ak; sv[0] = av; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float k_gmax = sk[0];
  const float v_gmax = sv[0];

  if (int(tid) >= d) return;
  device uint8_t* bptr = kv_pool + size_t(blk) * p.block_bytes;

  // Encode K
  {
    const KvPlace pl = kv_place(p, false, g, slot);
    if (p.k_part == 0) {
      reinterpret_cast<device half*>(bptr + pl.codes)[tid] = half(kx);
    } else if (p.k_part == 1) {
      const float s = (k_gmax / 127.0f) < kv_exp2i(-126) ? 0.0f : (k_gmax / 127.0f);
      const int8_t q = s == 0.0f ? int8_t(0) : int8_t(clamp(rint(kx / s), -127.0f, 127.0f));
      bptr[pl.codes + tid] = uint8_t(q);
      if (tid == 0) *reinterpret_cast<device float*>(bptr + pl.f32) = s;
    } else if (p.k_part == 2) {
      const float rmax = kv_run16_max(fabs(kx));
      const int b0 = int(kv_e5m3_encode(rmax / 7.0f));
      int best = b0;
      float best_err = -1.0f;
      for (int k = 1; k >= -8; --k) {
        const int b = b0 + k;
        const bool ok = (b >= 0 && b <= 255);
        const float sc = kv_e5m3_decode(uint32_t(ok ? b : 0));
        const float diff = kx - sc * kv_int4_decode(kv_int4_encode(kx, sc));
        const float err = kv_run16_sum(diff * diff);
        if (ok && (best_err < 0.0f || err < best_err)) { best = b; best_err = err; }
      }
      const uint32_t c = kv_int4_encode(kx, kv_e5m3_decode(uint32_t(best)));
      const uint32_t other = simd_shuffle_xor(c, 1);
      if ((tid & 1u) == 0u) bptr[pl.codes + (tid >> 1)] = uint8_t((c & 15u) | ((other & 15u) << 4));
      if ((tid & 15u) == 0u) bptr[pl.bytes + (tid >> 4)] = uint8_t(best);
    } else {
      const float gs_raw = k_gmax * (1.0f / 2688.0f);
      const float gs = gs_raw < kv_exp2i(-126) ? 0.0f : gs_raw;
      const float rmax = kv_run16_max(fabs(kx));
      const int b0 = gs == 0.0f ? 0 : int(kv_e4m3_encode(rmax / (6.0f * gs)));
      int best = b0;
      float best_err = -1.0f;
      for (int k = 1; k >= -8; --k) {
        const int b = b0 + k;
        const bool ok = (b >= 0 && b <= 0x7e);
        const float bsc = kv_e4m3_decode(uint32_t(ok ? b : 0));
        const float sc = bsc * gs;
        const float diff = kx - (kv_e2m1_decode(kv_nvfp4_encode(kx, sc)) * bsc) * gs;
        const float err = kv_run16_sum(diff * diff);
        if (ok && (best_err < 0.0f || err < best_err)) { best = b; best_err = err; }
      }
      if (gs == 0.0f) best = 0;
      const uint32_t c = kv_nvfp4_encode(kx, kv_e4m3_decode(uint32_t(best)) * gs);
      const uint32_t other = simd_shuffle_xor(c, 1);
      if ((tid & 1u) == 0u) bptr[pl.codes + (tid >> 1)] = uint8_t((c & 15u) | ((other & 15u) << 4));
      if ((tid & 15u) == 0u) bptr[pl.bytes + (tid >> 4)] = uint8_t(best);
      if (tid == 0) *reinterpret_cast<device float*>(bptr + pl.f32) = gs;
    }
  }

  // Encode V
  {
    const KvPlace pl = kv_place(p, true, g, slot);
    if (p.v_part == 0) {
      reinterpret_cast<device half*>(bptr + pl.codes)[tid] = half(vx);
    } else if (p.v_part == 1) {
      const float s = (v_gmax / 127.0f) < kv_exp2i(-126) ? 0.0f : (v_gmax / 127.0f);
      const int8_t q = s == 0.0f ? int8_t(0) : int8_t(clamp(rint(vx / s), -127.0f, 127.0f));
      bptr[pl.codes + tid] = uint8_t(q);
      if (tid == 0) *reinterpret_cast<device float*>(bptr + pl.f32) = s;
    } else if (p.v_part == 2) {
      const float rmax = kv_run16_max(fabs(vx));
      const int b0 = int(kv_e5m3_encode(rmax / 7.0f));
      int best = b0;
      float best_err = -1.0f;
      for (int k = 1; k >= -8; --k) {
        const int b = b0 + k;
        const bool ok = (b >= 0 && b <= 255);
        const float sc = kv_e5m3_decode(uint32_t(ok ? b : 0));
        const float diff = vx - sc * kv_int4_decode(kv_int4_encode(vx, sc));
        const float err = kv_run16_sum(diff * diff);
        if (ok && (best_err < 0.0f || err < best_err)) { best = b; best_err = err; }
      }
      const uint32_t c = kv_int4_encode(vx, kv_e5m3_decode(uint32_t(best)));
      const uint32_t other = simd_shuffle_xor(c, 1);
      if ((tid & 1u) == 0u) bptr[pl.codes + (tid >> 1)] = uint8_t((c & 15u) | ((other & 15u) << 4));
      if ((tid & 15u) == 0u) bptr[pl.bytes + (tid >> 4)] = uint8_t(best);
    } else {
      const float gs_raw = v_gmax * (1.0f / 2688.0f);
      const float gs = gs_raw < kv_exp2i(-126) ? 0.0f : gs_raw;
      const float rmax = kv_run16_max(fabs(vx));
      const int b0 = gs == 0.0f ? 0 : int(kv_e4m3_encode(rmax / (6.0f * gs)));
      int best = b0;
      float best_err = -1.0f;
      for (int k = 1; k >= -8; --k) {
        const int b = b0 + k;
        const bool ok = (b >= 0 && b <= 0x7e);
        const float bsc = kv_e4m3_decode(uint32_t(ok ? b : 0));
        const float sc = bsc * gs;
        const float diff = vx - (kv_e2m1_decode(kv_nvfp4_encode(vx, sc)) * bsc) * gs;
        const float err = kv_run16_sum(diff * diff);
        if (ok && (best_err < 0.0f || err < best_err)) { best = b; best_err = err; }
      }
      if (gs == 0.0f) best = 0;
      const uint32_t c = kv_nvfp4_encode(vx, kv_e4m3_decode(uint32_t(best)) * gs);
      const uint32_t other = simd_shuffle_xor(c, 1);
      if ((tid & 1u) == 0u) bptr[pl.codes + (tid >> 1)] = uint8_t((c & 15u) | ((other & 15u) << 4));
      if ((tid & 15u) == 0u) bptr[pl.bytes + (tid >> 4)] = uint8_t(best);
      if (tid == 0) *reinterpret_cast<device float*>(bptr + pl.f32) = gs;
    }
  }
}

inline float kv_decode_elem(device const uint8_t* bptr, KvPlace pl, int part, int ch) {
  if (part == 0) {
    return float(reinterpret_cast<device const half*>(bptr + pl.codes)[ch]);
  } else if (part == 1) {
    return float(int8_t(bptr[pl.codes + ch]));
  } else if (part == 2) {
    const uint32_t nib = (uint32_t(bptr[pl.codes + (ch >> 1)]) >> ((ch & 1) * 4)) & 15u;
    return kv_int4_decode(nib) * kv_e5m3_decode(uint32_t(bptr[pl.bytes + (ch >> 4)]));
  } else {
    const uint32_t nib = (uint32_t(bptr[pl.codes + (ch >> 1)]) >> ((ch & 1) * 4)) & 15u;
    return kv_e2m1_decode(nib) * kv_e4m3_decode(uint32_t(bptr[pl.bytes + (ch >> 4)]));
  }
}

// Computes Q norm + RoPE + causal paged attention (FP16 or any compressed KV codec) for one (hq, t).
// Grid: (heads, tokens), TG: 256 (for head_dim <= 256).
kernel void attn_compute_k(device const uint16_t* qkv [[buffer(0)]],
                           device const uint16_t* q_gain [[buffer(1)]],
                           device const uint64_t* rope [[buffer(2)]],
                           device const int32_t* tok_row [[buffer(3)]],
                           device const int32_t* tok_pos [[buffer(4)]],
                           device const int32_t* row_seq [[buffer(5)]],
                           device const int32_t* block_table [[buffer(6)]],
                           device const uint8_t* kv_pool [[buffer(7)]],
                           device uint16_t* out [[buffer(8)]],
                           device const float* pair_scales [[buffer(9)]],
                           device const int32_t* pos3 [[buffer(10)]],
                           constant AttnParams& p [[buffer(11)]],
                           uint2 tid2 [[thread_position_in_threadgroup]],
                           uint2 bid [[threadgroup_position_in_grid]]) {
  const uint tid = tid2.x;
  const int hq = int(bid.x);
  const int t = int(bid.y);
  if (hq >= p.heads || t >= p.tokens) return;
  const int row = p.decode ? t : tok_row[t];
  if (row < 0 || row >= p.rows) return;
  const int seq = row_seq[row];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int qpos = tok_pos[t];
  const int d = p.head_dim;
  const int g = hq / (p.heads / p.kv_heads);

  threadgroup float qbuf[256];
  device const uint16_t* qsrc = qkv + size_t(t) * p.qkv_ld + p.q_off + hq * d;
  float qss = 0.0f;
  if (int(tid) < d) {
    float qv = bf16_to_f32(qsrc[tid]);
    qbuf[tid] = qv;
    qss = qv * qv;
  }
  qss = simd_sum(qss);
  threadgroup float sq[8];
  const uint warp = tid >> 5, lane = tid & 31;
  if (lane == 0) sq[warp] = qss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (warp == 0) {
    float aq = lane < 8 ? sq[lane] : 0.0f;
    aq = simd_sum(aq);
    if (lane == 0) sq[0] = aq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float q_inv = p.has_q_gain ? rsqrt(sq[0] / float(d) + p.norm_eps) : 1.0f;
  if (int(tid) < d && p.has_q_gain) {
    qbuf[tid] *= q_inv * (bf16_to_f32(q_gain[tid]) + p.norm_gain_bias);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int rdim = p.rot_dim > 0 ? p.rot_dim : d;
  const int half_r = rdim >> 1;
  if (int(tid) < half_r) {
    const int pair = int(tid);
    const int axis = (pair % 3 == 1 && pair < 33) ? 1 : (pair % 3 == 2 && pair < 30) ? 2 : 0;
    const int rpos = p.has_pos3 ? pos3[3 * t + axis] : qpos;
    float c, s;
    rope_sincos(rope[tid], rpos, c, s);
    const int i0 = p.rope_half ? int(tid) : (int(tid) * 2);
    const int i1 = p.rope_half ? (int(tid) + half_r) : (int(tid) * 2 + 1);
    const float x0 = qbuf[i0], x1 = qbuf[i1];
    qbuf[i0] = x0 * c - x1 * s;
    qbuf[i1] = x1 * c + x0 * s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (int(tid) < d) {
    float qx = qbuf[tid];
    if (p.use_pair_scales) qx *= pair_scales[tid];
    if (p.use_hadamard) qx = kv_fwht32(qx, int(tid));
    qbuf[tid] = qx;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 8 SIMD groups parallelize across KV positions with ZERO threadgroup barriers inside the KV loop.
  const int elems = d >> 5;  // 4 (d=128) or 8 (d=256)
  float q_reg[8];
  float o_reg[8];
  for (int e = 0; e < elems; ++e) {
    q_reg[e] = qbuf[e * 32 + int(lane)];
    o_reg[e] = 0.0f;
  }
  const int k_start = (p.sliding_window > 0 && qpos >= p.sliding_window) ? (qpos - p.sliding_window + 1) : 0;

  float m_max = -INFINITY;
  float l_sum = 0.0f;

  for (int kp = k_start + int(warp); kp <= qpos; kp += 8) {
    const int blk = kv_block_id(block_table, p, seq, kp);
    if (blk < 0) continue;
    const int slot = kp & 15;
    device const uint8_t* bptr = kv_pool + size_t(blk) * p.block_bytes;
    const KvPlace kpl = kv_place(p, false, g, slot);
    const KvPlace vpl = kv_place(p, true, g, slot);

    float dot = 0.0f;
    for (int e = 0; e < elems; ++e) {
      dot = fma(q_reg[e], kv_decode_elem(bptr, kpl, p.k_part, e * 32 + int(lane)), dot);
    }
    const float k_gscale = (p.k_f32_b > 0) ? *reinterpret_cast<device const float*>(bptr + kpl.f32) : 1.0f;
    const float score = simd_sum(dot) * k_gscale * p.score_scale;
    const float new_m = max(m_max, score);
    const float alpha = exp(m_max - new_m);
    const float beta = exp(score - new_m);
    const float v_gscale = (p.v_f32_b > 0) ? *reinterpret_cast<device const float*>(bptr + vpl.f32) : 1.0f;
    const float v_wt = beta * v_gscale;
    l_sum = l_sum * alpha + beta;
    for (int e = 0; e < elems; ++e) {
      o_reg[e] = fma(o_reg[e], alpha, v_wt * kv_decode_elem(bptr, vpl, p.v_part, e * 32 + int(lane)));
    }
    m_max = new_m;
  }

  // Merge 8 SIMD groups via threadgroup memory (only 2 barriers total per query!).
  threadgroup float sm_m[8];
  threadgroup float sm_l[8];
  threadgroup float sm_o[8][256];
  if (lane == 0) {
    sm_m[warp] = m_max;
    sm_l[warp] = l_sum;
  }
  for (int e = 0; e < elems; ++e) {
    sm_o[warp][e * 32 + int(lane)] = o_reg[e];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (int(tid) < d) {
    float gm = -INFINITY;
    for (int w = 0; w < 8; ++w) gm = max(gm, sm_m[w]);
    float gl = 0.0f;
    float go = 0.0f;
    for (int w = 0; w < 8; ++w) {
      if (sm_l[w] > 0.0f) {
        const float f = exp(sm_m[w] - gm);
        gl += sm_l[w] * f;
        go += sm_o[w][tid] * f;
      }
    }
    const float res = gl > 0.0f ? (go / gl) : 0.0f;
    out[size_t(t) * p.out_ld + hq * d + tid] = f32_to_bf16(res);
  }
}

// Fast vectorized turbo4 (INT4S + E5M3) 16-channel decode helper: 1 uint2 load + 1 E5M3 scale decode -> 16 floats!
inline void kv_decode_turbo4_16(device const uint8_t* codes_base, device const uint8_t* scales_base,
                                int slot, int grp, threadgroup float* dst16, int groups = 8) {
  const uint2 raw = *reinterpret_cast<device const uint2*>(codes_base + (size_t(slot) * groups + size_t(grp)) * 8u);
  const float sc = kv_e5m3_decode(uint32_t(scales_base[size_t(slot) * groups + size_t(grp)]));
  const uint32_t w0 = raw.x, w1 = raw.y;
  dst16[0] = kv_int4_decode(w0 & 15u) * sc;
  dst16[1] = kv_int4_decode((w0 >> 4) & 15u) * sc;
  dst16[2] = kv_int4_decode((w0 >> 8) & 15u) * sc;
  dst16[3] = kv_int4_decode((w0 >> 12) & 15u) * sc;
  dst16[4] = kv_int4_decode((w0 >> 16) & 15u) * sc;
  dst16[5] = kv_int4_decode((w0 >> 20) & 15u) * sc;
  dst16[6] = kv_int4_decode((w0 >> 24) & 15u) * sc;
  dst16[7] = kv_int4_decode((w0 >> 28) & 15u) * sc;
  dst16[8] = kv_int4_decode(w1 & 15u) * sc;
  dst16[9] = kv_int4_decode((w1 >> 4) & 15u) * sc;
  dst16[10] = kv_int4_decode((w1 >> 8) & 15u) * sc;
  dst16[11] = kv_int4_decode((w1 >> 12) & 15u) * sc;
  dst16[12] = kv_int4_decode((w1 >> 16) & 15u) * sc;
  dst16[13] = kv_int4_decode((w1 >> 20) & 15u) * sc;
  dst16[14] = kv_int4_decode((w1 >> 24) & 15u) * sc;
  dst16[15] = kv_int4_decode((w1 >> 28) & 15u) * sc;
}

inline void kv_decode_turbo4_16_h(device const uint8_t* codes_base, device const uint8_t* scales_base,
                                  int slot, int grp, threadgroup half* dst16) {
  const uint2 raw = *reinterpret_cast<device const uint2*>(codes_base + size_t(slot) * 64u + size_t(grp) * 8u);
  const float sc = kv_e5m3_decode(uint32_t(scales_base[size_t(slot) * 8u + size_t(grp)]));
  const uint32_t w0 = raw.x, w1 = raw.y;
  dst16[0] = half(kv_int4_decode(w0 & 15u) * sc);
  dst16[1] = half(kv_int4_decode((w0 >> 4) & 15u) * sc);
  dst16[2] = half(kv_int4_decode((w0 >> 8) & 15u) * sc);
  dst16[3] = half(kv_int4_decode((w0 >> 12) & 15u) * sc);
  dst16[4] = half(kv_int4_decode((w0 >> 16) & 15u) * sc);
  dst16[5] = half(kv_int4_decode((w0 >> 20) & 15u) * sc);
  dst16[6] = half(kv_int4_decode((w0 >> 24) & 15u) * sc);
  dst16[7] = half(kv_int4_decode((w0 >> 28) & 15u) * sc);
  dst16[8] = half(kv_int4_decode(w1 & 15u) * sc);
  dst16[9] = half(kv_int4_decode((w1 >> 4) & 15u) * sc);
  dst16[10] = half(kv_int4_decode((w1 >> 8) & 15u) * sc);
  dst16[11] = half(kv_int4_decode((w1 >> 12) & 15u) * sc);
  dst16[12] = half(kv_int4_decode((w1 >> 16) & 15u) * sc);
  dst16[13] = half(kv_int4_decode((w1 >> 20) & 15u) * sc);
  dst16[14] = half(kv_int4_decode((w1 >> 24) & 15u) * sc);
  dst16[15] = half(kv_int4_decode((w1 >> 28) & 15u) * sc);
}

// Striped block-contiguous GQA decode attention (gqa = 2..8, head_dim = 128 or 256).
// 1 TG per (kv_head, stripe, token), gqa SIMDs sharing one KV block decode (8 slots/barrier for d=128 turbo4, 4 otherwise).
// Cuts KV DRAM reads by gqa-x, block_table lookups by 16x, and turbo4 scale decodes by 16x.
// Grid: (kv_heads, 16, tokens), TG: gqa * 32.
template <bool Turbo256>
kernel void attn_decode_gqa_impl(device const uint16_t* qkv [[buffer(0)]],
                              device const uint16_t* q_gain [[buffer(1)]],
                              device const uint64_t* rope [[buffer(2)]],
                              device const int32_t* tok_row [[buffer(3)]],
                              device const int32_t* tok_pos [[buffer(4)]],
                              device const int32_t* row_seq [[buffer(5)]],
                              device const int32_t* block_table [[buffer(6)]],
                              device const uint8_t* kv_pool [[buffer(7)]],
                              device float* part_mlo [[buffer(8)]],
                              device const float* pair_scales [[buffer(9)]],
                              constant AttnParams& p [[buffer(10)]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint3 bid [[threadgroup_position_in_grid]]) {
  constexpr int kStripes = 16;
  const int g = int(bid.x);
  const int stripe = int(bid.y);
  const int t = int(bid.z);
  const int warp = int(tid >> 5);
  const int lane = int(tid & 31u);
  const int gqa = Turbo256 ? 8 : p.heads / p.kv_heads;
  const int tg_threads = gqa * 32;
  const int hq = g * gqa + warp;
  if (g >= p.kv_heads || warp >= gqa || stripe >= kStripes || t >= p.tokens) return;
  const int d = Turbo256 ? 256 : p.head_dim;
  const size_t part_stride = size_t(d + 2);
  const size_t part_base = ((size_t(t) * size_t(p.heads) + size_t(hq)) * size_t(kStripes) + size_t(stripe)) * part_stride;
  const int row = (Turbo256 || p.decode) ? t : tok_row[t];
  if (row < 0 || row >= p.rows) {
    if (lane == 0) {
      part_mlo[part_base + 0] = -INFINITY;
      part_mlo[part_base + 1] = 0.0f;
    }
    return;
  }
  const int seq = row_seq[row];
  if (seq < 0 || seq >= p.max_seqs) {
    if (lane == 0) {
      part_mlo[part_base + 0] = -INFINITY;
      part_mlo[part_base + 1] = 0.0f;
    }
    return;
  }
  const int qpos = tok_pos[t];
  const int elems = d >> 5;  // 4 (d=128) or 8 (d=256)
  const int k_start = (p.sliding_window > 0 && qpos >= p.sliding_window) ? (qpos - p.sliding_window + 1) : 0;
  const int blk_start = k_start >> 4;
  const int blk_end = qpos >> 4;

  if (blk_start + stripe > blk_end) {
    if (lane == 0) {
      part_mlo[part_base + 0] = -INFINITY;
      part_mlo[part_base + 1] = 0.0f;
    }
    return;
  }

  // Union q_s (used only during Q prep) with batched KV decode buffer -> 8 KB total SRAM.
  threadgroup union {
    float q_s[8][256];
    struct {
      float k_s[4][256];
      float v_s[4][256];
    } kv4;
    struct {
      float k_s[8][128];
      float v_s[8][128];
    } kv8;
  } sm;

  device const uint16_t* qsrc = qkv + size_t(t) * p.qkv_ld + p.q_off + hq * d;
  float qss = 0.0f;
  for (int e = 0; e < elems; ++e) {
    const int c = e * 32 + lane;
    const float qv = bf16_to_f32(qsrc[c]);
    sm.q_s[warp][c] = qv;
    qss = fma(qv, qv, qss);
  }
  qss = simd_sum(qss);
  if (p.has_q_gain) {
    const float q_inv = rsqrt(qss / float(d) + p.norm_eps);
    for (int e = 0; e < elems; ++e) {
      const int c = e * 32 + lane;
      sm.q_s[warp][c] *= q_inv * (bf16_to_f32(q_gain[c]) + p.norm_gain_bias);
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  const int rdim = p.rot_dim > 0 ? p.rot_dim : d;
  const int half_r = rdim >> 1;
  for (int pair = lane; pair < half_r; pair += 32) {
    float cv, sv;
    rope_sincos(rope[pair], qpos, cv, sv);
    const int i0 = p.rope_half ? pair : (pair * 2);
    const int i1 = p.rope_half ? (pair + half_r) : (pair * 2 + 1);
    const float x0 = sm.q_s[warp][i0], x1 = sm.q_s[warp][i1];
    sm.q_s[warp][i0] = x0 * cv - x1 * sv;
    sm.q_s[warp][i1] = x1 * cv + x0 * sv;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  float q_reg[8];
  float o_reg[8];
  for (int e = 0; e < elems; ++e) {
    const int c = e * 32 + lane;
    float qx = sm.q_s[warp][c];
    if (!Turbo256 && p.use_pair_scales) qx *= pair_scales[c];
    if (Turbo256 || p.use_hadamard) qx = kv_fwht32(qx, c);
    q_reg[e] = qx;
    o_reg[e] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float m_max = -INFINITY;
  float l_sum = 0.0f;
  device const int32_t* bt_layer = block_table + (size_t(seq) * size_t(p.layers) + size_t(p.layer)) * size_t(p.blocks_per_seq);
  const bool fast_turbo4 = (d == 128 && p.k_part == 2 && p.v_part == 2 && p.k_f32_b == 0 && p.v_f32_b == 0);
  const size_t n_slots = size_t(p.kv_heads) * 16u;
  const size_t g_base = size_t(g) * 16u;
  const int d_shift = (d == 128) ? 7 : 8;
  const int d_mask = d - 1;

  for (int bidx = blk_start + stripe; bidx <= blk_end; bidx += kStripes) {
    if (bidx >= p.blocks_per_seq) continue;
    const int blk = bt_layer[bidx];
    if (blk < 0 || blk >= p.num_blocks) continue;
    device const uint8_t* bptr = kv_pool + size_t(blk) * size_t(p.block_bytes);
    const int s0 = (bidx == blk_start) ? (k_start & 15) : 0;
    const int s1 = (bidx == blk_end) ? (qpos & 15) : 15;

    if (fast_turbo4) {
      device const uint8_t* kc_base = bptr + g_base * 64u;
      device const uint8_t* vc_base = bptr + (n_slots + g_base) * 64u;
      device const uint8_t* ks_base = bptr + n_slots * 128u + g_base * 8u;
      device const uint8_t* vs_base = bptr + n_slots * 128u + (n_slots + g_base) * 8u;
      for (int sb = s0; sb <= s1; sb += 8) {
        const int ntok = min(8, s1 - sb + 1);
        const int n_jobs = ntok * 8;
        for (int idx = int(tid); idx < n_jobs * 2; idx += tg_threads) {
          const bool is_v = idx >= n_jobs;
          const int u = is_v ? (idx - n_jobs) : idx;
          const int j = u >> 3;
          const int grp = u & 7;
          if (!is_v) kv_decode_turbo4_16(kc_base, ks_base, sb + j, grp, &sm.kv8.k_s[j][grp * 16]);
          else kv_decode_turbo4_16(vc_base, vs_base, sb + j, grp, &sm.kv8.v_s[j][grp * 16]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int j = 0; j < ntok; ++j) {
          float dot = fma(q_reg[0], sm.kv8.k_s[j][lane],
                      fma(q_reg[1], sm.kv8.k_s[j][32 + lane],
                      fma(q_reg[2], sm.kv8.k_s[j][64 + lane], q_reg[3] * sm.kv8.k_s[j][96 + lane])));
          const float score = simd_sum(dot) * p.score_scale;
          const float new_m = max(m_max, score);
          const float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - new_m);
          const float beta = exp(score - new_m);
          l_sum = l_sum * alpha + beta;
          o_reg[0] = fma(o_reg[0], alpha, beta * sm.kv8.v_s[j][lane]);
          o_reg[1] = fma(o_reg[1], alpha, beta * sm.kv8.v_s[j][32 + lane]);
          o_reg[2] = fma(o_reg[2], alpha, beta * sm.kv8.v_s[j][64 + lane]);
          o_reg[3] = fma(o_reg[3], alpha, beta * sm.kv8.v_s[j][96 + lane]);
          m_max = new_m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    } else {
      for (int sb = s0; sb <= s1; sb += 4) {
        const int ntok = min(4, s1 - sb + 1);
        const int total = ntok * d;
        for (int idx = int(tid); idx < total; idx += tg_threads) {
          const int j = idx >> d_shift;
          const int c = idx & d_mask;
          const int slot = sb + j;
          if (Turbo256) {
            // K then V codes (128 bytes/slot), followed by K then V scales (16 bytes/slot).
            const size_t idx_k = g_base + size_t(slot);
            const size_t idx_v = n_slots + idx_k;
            const size_t scales = n_slots * 256u;
            const KvPlace kpl = {idx_k * 128u, scales + idx_k * 16u, 0u};
            const KvPlace vpl = {idx_v * 128u, scales + idx_v * 16u, 0u};
            sm.kv4.k_s[j][c] = kv_decode_elem(bptr, kpl, 2, c);
            sm.kv4.v_s[j][c] = kv_decode_elem(bptr, vpl, 2, c);
          } else {
            const KvPlace kpl = kv_place(p, false, g, slot);
            const KvPlace vpl = kv_place(p, true, g, slot);
            const float k_gscale = (p.k_f32_b > 0) ? *reinterpret_cast<device const float*>(bptr + kpl.f32) : 1.0f;
            const float v_gscale = (p.v_f32_b > 0) ? *reinterpret_cast<device const float*>(bptr + vpl.f32) : 1.0f;
            sm.kv4.k_s[j][c] = kv_decode_elem(bptr, kpl, p.k_part, c) * k_gscale;
            sm.kv4.v_s[j][c] = kv_decode_elem(bptr, vpl, p.v_part, c) * v_gscale;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int j = 0; j < ntok; ++j) {
          float dot = 0.0f;
          for (int e = 0; e < elems; ++e) {
            dot = fma(q_reg[e], sm.kv4.k_s[j][e * 32 + lane], dot);
          }
          const float score = simd_sum(dot) * p.score_scale;
          const float new_m = max(m_max, score);
          const float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - new_m);
          const float beta = exp(score - new_m);
          l_sum = l_sum * alpha + beta;
          for (int e = 0; e < elems; ++e) {
            o_reg[e] = fma(o_reg[e], alpha, beta * sm.kv4.v_s[j][e * 32 + lane]);
          }
          m_max = new_m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

  if (lane == 0) {
    part_mlo[part_base + 0] = m_max;
    part_mlo[part_base + 1] = l_sum;
  }
  for (int e = 0; e < elems; ++e) {
    part_mlo[part_base + 2 + e * 32 + lane] = o_reg[e];
  }
}

template [[host_name("attn_decode_gqa_k")]]
kernel void attn_decode_gqa_impl<false>(
    device const uint16_t*, device const uint16_t*, device const uint64_t*, device const int32_t*,
    device const int32_t*, device const int32_t*, device const int32_t*, device const uint8_t*,
    device float*, device const float*, constant AttnParams&, uint, uint3);

template [[host_name("attn_decode_gqa_fix_k")]]
kernel void attn_decode_gqa_impl<true>(
    device const uint16_t*, device const uint16_t*, device const uint64_t*, device const int32_t*,
    device const int32_t*, device const int32_t*, device const int32_t*, device const uint8_t*,
    device float*, device const float*, constant AttnParams&, uint, uint3);

// Two verify tokens share a KV decode across all GQA heads. Specialize the
// register tiles at compile time and keep the shared-memory footprint at 8 KB.
// Grid: (kv_heads, 16, ceil(tokens / 2)), TG: gqa * 32.
template<int d>
kernel void attn_decode_gqa_multi2_k(device const uint16_t* qkv [[buffer(0)]],
                                     device const uint16_t* q_gain [[buffer(1)]],
                                     device const uint64_t* rope [[buffer(2)]],
                                     device const int32_t* tok_row [[buffer(3)]],
                                     device const int32_t* tok_pos [[buffer(4)]],
                                     device const int32_t* row_seq [[buffer(5)]],
                                     device const int32_t* block_table [[buffer(6)]],
                                     device const uint8_t* kv_pool [[buffer(7)]],
                                     device float* part_mlo [[buffer(8)]],
                                     device const float* pair_scales [[buffer(9)]],
                                     constant AttnParams& p [[buffer(10)]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint3 bid [[threadgroup_position_in_grid]]) {
  constexpr int kStripes = 16;
  const int g = int(bid.x);
  const int stripe = int(bid.y);
  const int t0 = int(bid.z) * 2;
  const bool has1 = (t0 + 1) < p.tokens;
  const int warp = int(tid >> 5);
  const int lane = int(tid & 31u);
  const int gqa = p.heads / p.kv_heads;
  const int tg_threads = gqa * 32;
  const int hq = g * gqa + warp;
  if (g >= p.kv_heads || warp >= gqa || stripe >= kStripes || t0 >= p.tokens) return;

  constexpr int elems = d / 32;
  constexpr int groups = d / 16;
  constexpr int batch = 1024 / d;
  const size_t part_stride = size_t(d + 2);
  const size_t pb0 = ((size_t(t0) * size_t(p.heads) + size_t(hq)) * size_t(kStripes) + size_t(stripe)) * part_stride;
  const size_t pb1 = ((size_t(t0 + 1) * size_t(p.heads) + size_t(hq)) * size_t(kStripes) + size_t(stripe)) * part_stride;
  const int seq = row_seq[0];
  if (seq < 0 || seq >= p.max_seqs) {
    if (lane == 0) {
      part_mlo[pb0 + 0] = -INFINITY;
      part_mlo[pb0 + 1] = 0.0f;
      if (has1) {
        part_mlo[pb1 + 0] = -INFINITY;
        part_mlo[pb1 + 1] = 0.0f;
      }
    }
    return;
  }

  const int qpos0 = tok_pos[t0];
  const int qpos1 = has1 ? tok_pos[t0 + 1] : qpos0;
  const int ks0 = (p.sliding_window > 0 && qpos0 >= p.sliding_window) ? (qpos0 - p.sliding_window + 1) : 0;
  const int ks1 = (p.sliding_window > 0 && qpos1 >= p.sliding_window) ? (qpos1 - p.sliding_window + 1) : 0;
  const int min_kstart = min(ks0, ks1);
  const int max_kstart = max(ks0, ks1);
  const int min_qpos = min(qpos0, qpos1);
  const int max_qpos = max(qpos0, qpos1);
  const int blk_start = min_kstart >> 4;
  const int blk_end = max_qpos >> 4;
  const int blk_int_lo = max_kstart >> 4;
  const int blk_int_hi = min_qpos >> 4;
  if (blk_start + stripe > blk_end) {
    if (lane == 0) {
      part_mlo[pb0 + 0] = -INFINITY;
      part_mlo[pb0 + 1] = 0.0f;
      if (has1) {
        part_mlo[pb1 + 0] = -INFINITY;
        part_mlo[pb1 + 1] = 0.0f;
      }
    }
    return;
  }

  threadgroup union {
    float q_s[8][d];
    struct {
      float k_s[batch][d];
      float v_s[batch][d];
    } kv;
  } sm;

  const int rdim = p.rot_dim > 0 ? p.rot_dim : d;
  const int half_r = rdim >> 1;

  float q[2][elems] = {};
  float o[2][elems] = {};
  float m[2] = {-INFINITY, -INFINITY};
  float l[2] = {};
  const int pos[2] = {qpos0, qpos1};
  const int start[2] = {ks0, ks1};
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    if (i == 1 && !has1) break;
    device const uint16_t* qsrc = qkv + size_t(t0 + i) * p.qkv_ld + p.q_off + hq * d;
    float qss = 0.0f;
    // Preserve the original reduction order for each head dimension.
    for (int e = 0; e < elems; ++e) {
      const int c = (d == 128 ? elems - 1 - e : e) * 32 + lane;
      const float v = bf16_to_f32(qsrc[c]);
      sm.q_s[warp][c] = v;
      qss = fma(v, v, qss);
    }
    if (p.has_q_gain) {
      const float inv = rsqrt(simd_sum(qss) / float(d) + p.norm_eps);
      for (int e = 0; e < elems; ++e) {
        const int c = e * 32 + lane;
        sm.q_s[warp][c] *= inv * (bf16_to_f32(q_gain[c]) + p.norm_gain_bias);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int pair = lane; pair < half_r; pair += 32) {
      float cv, sv;
      rope_sincos(rope[pair], pos[i], cv, sv);
      const int i0 = p.rope_half ? pair : (pair * 2);
      const int i1 = p.rope_half ? (pair + half_r) : (pair * 2 + 1);
      const float x0 = sm.q_s[warp][i0], x1 = sm.q_s[warp][i1];
      sm.q_s[warp][i0] = x0 * cv - x1 * sv;
      sm.q_s[warp][i1] = x1 * cv + x0 * sv;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = 0; e < elems; ++e) {
      const int c = e * 32 + lane;
      float v = sm.q_s[warp][c];
      if (p.use_pair_scales) v *= pair_scales[c];
      if (p.use_hadamard) v = kv_fwht32(v, c);
      q[i][e] = v;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device const int32_t* bt_layer = block_table + (size_t(seq) * size_t(p.layers) + size_t(p.layer)) * size_t(p.blocks_per_seq);
  const bool fast_turbo4 = (p.k_part == 2 && p.v_part == 2 && p.k_f32_b == 0 && p.v_f32_b == 0);
  const size_t n_slots = size_t(p.kv_heads) * 16u;
  const size_t g_base = size_t(g) * 16u;

  for (int bidx = blk_start + stripe; bidx <= blk_end; bidx += kStripes) {
    if (bidx >= p.blocks_per_seq) continue;
    const int blk = bt_layer[bidx];
    if (blk < 0 || blk >= p.num_blocks) continue;
    device const uint8_t* bptr = kv_pool + size_t(blk) * size_t(p.block_bytes);
    const int s0 = (bidx == blk_start) ? (min_kstart & 15) : 0;
    const int s1 = (bidx == blk_end) ? (max_qpos & 15) : 15;
    const bool interior = (bidx > blk_int_lo && bidx < blk_int_hi);
    device const uint8_t* kc_base = bptr + g_base * (d / 2);
    device const uint8_t* vc_base = bptr + (n_slots + g_base) * (d / 2);
    device const uint8_t* ks_base = bptr + n_slots * d + g_base * groups;
    device const uint8_t* vs_base = bptr + n_slots * d + (n_slots + g_base) * groups;

    for (int sb = s0; sb <= s1; sb += batch) {
      const int ntok = min(batch, s1 - sb + 1);
      if (fast_turbo4) {
        const int n_jobs = ntok * groups;
        for (int idx = int(tid); idx < n_jobs * 2; idx += tg_threads) {
          const bool is_v = idx >= n_jobs;
          const int u = is_v ? (idx - n_jobs) : idx;
          const int j = u / groups;
          const int grp = u % groups;
          if (!is_v) kv_decode_turbo4_16(kc_base, ks_base, sb + j, grp, &sm.kv.k_s[j][grp * 16], groups);
          else kv_decode_turbo4_16(vc_base, vs_base, sb + j, grp, &sm.kv.v_s[j][grp * 16], groups);
        }
      } else {
        const int total = ntok * d;
        for (int idx = int(tid); idx < total; idx += tg_threads) {
          const int j = idx / d;
          const int c = idx % d;
          const int slot = sb + j;
          const KvPlace kpl = kv_place(p, false, g, slot);
          const KvPlace vpl = kv_place(p, true, g, slot);
          const float k_gscale = (p.k_f32_b > 0) ? *reinterpret_cast<device const float*>(bptr + kpl.f32) : 1.0f;
          const float v_gscale = (p.v_f32_b > 0) ? *reinterpret_cast<device const float*>(bptr + vpl.f32) : 1.0f;
          sm.kv.k_s[j][c] = kv_decode_elem(bptr, kpl, p.k_part, c) * k_gscale;
          sm.kv.v_s[j][c] = kv_decode_elem(bptr, vpl, p.v_part, c) * v_gscale;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (int j = 0; j < ntok; ++j) {
        const int kp = (bidx << 4) + sb + j;
        float key[elems], val[elems];
        for (int e = 0; e < elems; ++e) {
          key[e] = sm.kv.k_s[j][e * 32 + lane];
          val[e] = sm.kv.v_s[j][e * 32 + lane];
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
          if (i == 1 && !has1) break;
          if (!interior && (kp < start[i] || kp > pos[i])) continue;
          float dot = 0.0f;
          for (int e = 0; e < elems; ++e) {
            const int r = d == 128 ? elems - 1 - e : e;
            dot = fma(q[i][r], key[r], dot);
          }
          const float score = simd_sum(dot) * p.score_scale;
          const float nm = max(m[i], score);
          const float a = (m[i] == -INFINITY) ? 0.0f : exp(m[i] - nm);
          const float b = exp(score - nm);
          l[i] = l[i] * a + b;
          for (int e = 0; e < elems; ++e) {
            o[i][e] = fma(o[i][e], a, b * val[e]);
          }
          m[i] = nm;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    if (i == 1 && !has1) break;
    const size_t pb = i == 0 ? pb0 : pb1;
    if (lane == 0) {
      part_mlo[pb] = m[i];
      part_mlo[pb + 1] = l[i];
    }
    for (int e = 0; e < elems; ++e) part_mlo[pb + 2 + e * 32 + lane] = o[i][e];
  }
}

template [[host_name("attn_decode_gqa_multi2_128_k")]]
kernel void attn_decode_gqa_multi2_k<128>(
    device const uint16_t*, device const uint16_t*, device const uint64_t*, device const int32_t*,
    device const int32_t*, device const int32_t*, device const int32_t*, device const uint8_t*,
    device float*, device const float*, constant AttnParams&, uint, uint3);

template [[host_name("attn_decode_gqa_multi2_256_k")]]
kernel void attn_decode_gqa_multi2_k<256>(
    device const uint16_t*, device const uint16_t*, device const uint64_t*, device const int32_t*,
    device const int32_t*, device const int32_t*, device const int32_t*, device const uint8_t*,
    device float*, device const float*, constant AttnParams&, uint, uint3);

// Hardware-MMA FlashAttention verify kernel (T in 2..8, gqa in 2..6, d=128, turbo4 KV, 22 KB SRAM).
// Shares ONE 16-slot turbo4 KV block decode across ALL gqa * T (up to 48) query vectors using simdgroup_half8x8 MMA,
// outputting stripe partials in the exact part_mlo format consumed by attn_decode_gqa_merge_k.
// Grid: (kv_heads, 16, 1), TG: gqa * 32.
struct VerifyMmaShared {
  half q_s[48][128];
  half kv_s[16][128];
  float s_s[48][16];
  half p_s[48][16];
  float alpha_m[6][64];
};

kernel void attn_decode_gqa_mma_verify_k(device const uint16_t* qkv [[buffer(0)]],
                                         device const uint16_t* q_gain [[buffer(1)]],
                                         device const uint64_t* rope [[buffer(2)]],
                                         device const int32_t* tok_row [[buffer(3)]],
                                         device const int32_t* tok_pos [[buffer(4)]],
                                         device const int32_t* row_seq [[buffer(5)]],
                                         device const int32_t* block_table [[buffer(6)]],
                                         device const uint8_t* kv_pool [[buffer(7)]],
                                         device float* part_mlo [[buffer(8)]],
                                         device const float* pair_scales [[buffer(9)]],
                                         constant AttnParams& p [[buffer(10)]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint3 bid [[threadgroup_position_in_grid]]) {
  constexpr int kStripes = 16;
  constexpr int d = 128;
  const int g = int(bid.x);
  const int stripe = int(bid.y);
  const int sg = int(tid >> 5);
  const int lane = int(tid & 31u);
  const int gqa = p.heads / p.kv_heads;
  const int tg_threads = gqa * 32;
  const int hq = g * gqa + sg;
  const int nq = min(8, p.tokens);
  if (g >= p.kv_heads || sg >= gqa || stripe >= kStripes || nq <= 0) return;

  const size_t part_stride = size_t(d + 2);
  const int seq = row_seq[0];
  if (seq < 0 || seq >= p.max_seqs) {
    if (lane == 0) {
      for (int r = 0; r < nq; ++r) {
        const size_t pb = ((size_t(r) * size_t(p.heads) + size_t(hq)) * size_t(kStripes) + size_t(stripe)) * part_stride;
        part_mlo[pb + 0] = -INFINITY;
        part_mlo[pb + 1] = 0.0f;
      }
    }
    return;
  }

  int qpos[8];
  int kstart[8];
  int min_kstart = 0x7fffffff;
  int max_kstart = 0;
  int min_qpos = 0x7fffffff;
  int max_qpos = -1;
  for (int r = 0; r < nq; ++r) {
    qpos[r] = tok_pos[r];
    kstart[r] = (p.sliding_window > 0 && qpos[r] >= p.sliding_window) ? (qpos[r] - p.sliding_window + 1) : 0;
    min_kstart = min(min_kstart, kstart[r]);
    max_kstart = max(max_kstart, kstart[r]);
    min_qpos = min(min_qpos, qpos[r]);
    max_qpos = max(max_qpos, qpos[r]);
  }
  const int blk_start = min_kstart >> 4;
  const int blk_end = max_qpos >> 4;
  const int blk_int_lo = max_kstart >> 4;
  const int blk_int_hi = min_qpos >> 4;
  if (blk_start + stripe > blk_end) {
    if (lane == 0) {
      for (int r = 0; r < nq; ++r) {
        const size_t pb = ((size_t(r) * size_t(p.heads) + size_t(hq)) * size_t(kStripes) + size_t(stripe)) * part_stride;
        part_mlo[pb + 0] = -INFINITY;
        part_mlo[pb + 1] = 0.0f;
      }
    }
    return;
  }

  threadgroup VerifyMmaShared sm;
  const int rdim = p.rot_dim > 0 ? p.rot_dim : d;
  const int half_r = rdim >> 1;
  threadgroup float* qtmp = &sm.s_s[sg * 8][0];  // 8 * 16 = 128 floats per SIMD

  for (int r = 0; r < nq; ++r) {
    device const uint16_t* qsrc = qkv + size_t(r) * p.qkv_ld + p.q_off + hq * d;
    float ss = 0.0f;
    for (int j = 0; j < 4; ++j) {
      const int c = lane + j * 32;
      const float qv = bf16_to_f32(qsrc[c]);
      qtmp[c] = qv;
      ss = fma(qv, qv, ss);
    }
    ss = simd_sum(ss);
    if (p.has_q_gain) {
      const float q_inv = rsqrt(ss * (1.0f / 128.0f) + p.norm_eps);
      for (int j = 0; j < 4; ++j) {
        const int c = lane + j * 32;
        qtmp[c] *= q_inv * (bf16_to_f32(q_gain[c]) + p.norm_gain_bias);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = lane; idx < half_r; idx += 32) {
      float cv, sv;
      rope_sincos(rope[idx], qpos[r], cv, sv);
      const int i0 = p.rope_half ? idx : (idx * 2);
      const int i1 = p.rope_half ? (idx + half_r) : (idx * 2 + 1);
      const float x0 = qtmp[i0], x1 = qtmp[i1];
      qtmp[i0] = x0 * cv - x1 * sv;
      qtmp[i1] = x1 * cv + x0 * sv;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int j = 0; j < 4; ++j) {
      const int c = lane + j * 32;
      float qx = qtmp[c];
      if (p.use_pair_scales) qx *= pair_scales[c];
      if (p.use_hadamard) qx = kv_fwht32(qx, c);
      sm.q_s[sg * 8 + r][c] = half(qx);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (int r = nq; r < 8; ++r) {
    for (int j = 0; j < 4; ++j) sm.q_s[sg * 8 + r][lane + j * 32] = half(0.0f);
  }

  sm.alpha_m[sg][lane] = 0.0f;
  sm.alpha_m[sg][lane + 32] = 0.0f;
  float m_reg[8];
  float l_reg[8];
  for (int r = 0; r < 8; ++r) {
    m_reg[r] = -INFINITY;
    l_reg[r] = 0.0f;
  }
  simdgroup_float8x8 o_acc[16];
  for (int j = 0; j < 16; ++j) o_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device const int32_t* bt_layer = block_table + (size_t(seq) * size_t(p.layers) + size_t(p.layer)) * size_t(p.blocks_per_seq);
  const size_t n_slots = size_t(p.kv_heads) * 16u;
  const size_t g_base = size_t(g) * 16u;

  for (int bidx = blk_start + stripe; bidx <= blk_end; bidx += kStripes) {
    if (bidx >= p.blocks_per_seq) continue;
    const int blk = bt_layer[bidx];
    if (blk < 0 || blk >= p.num_blocks) continue;
    device const uint8_t* bptr = kv_pool + size_t(blk) * size_t(p.block_bytes);
    const int s0 = (bidx == blk_start) ? (min_kstart & 15) : 0;
    const int s1 = (bidx == blk_end) ? (max_qpos & 15) : 15;
    const bool interior = (bidx > blk_int_lo && bidx < blk_int_hi);
    device const uint8_t* kc_base = bptr + g_base * 64u;
    device const uint8_t* vc_base = bptr + (n_slots + g_base) * 64u;
    device const uint8_t* ks_base = bptr + n_slots * 128u + g_base * 8u;
    device const uint8_t* vs_base = bptr + n_slots * 128u + (n_slots + g_base) * 8u;

    // 2a) Cooperative turbo4 K decode: 16 slots x 8 groups = 128 jobs -> kv_s[16][128].
    for (int idx = int(tid); idx < 128; idx += tg_threads) {
      const int slot = idx >> 3;
      const int grp = idx & 7;
      if (slot >= s0 && slot <= s1) {
        kv_decode_turbo4_16_h(kc_base, ks_base, slot, grp, &sm.kv_s[slot][grp * 16]);
      } else {
        threadgroup half* dst = &sm.kv_s[slot][grp * 16];
        for (int c = 0; c < 16; ++c) dst[c] = half(0.0f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2b) S = Q @ K^T (8 x 16) via hardware MMA.
    simdgroup_float8x8 s_acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 s_acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int kk = 0; kk < 128; kk += 8) {
      simdgroup_half8x8 qa, kb0, kb1;
      simdgroup_load(qa, &sm.q_s[sg * 8][kk], 128);
      simdgroup_load(kb0, &sm.kv_s[0][kk], 128, ulong2(0, 0), true);
      simdgroup_load(kb1, &sm.kv_s[8][kk], 128, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(s_acc0, qa, kb0, s_acc0);
      simdgroup_multiply_accumulate(s_acc1, qa, kb1, s_acc1);
    }
    simdgroup_store(s_acc0, &sm.s_s[sg * 8][0], 16);
    simdgroup_store(s_acc1, &sm.s_s[sg * 8][8], 16);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 2c) Online softmax across 16 keys (lanes 0..15 hold keys 0..15; lanes 16..31 masked out).
    bool need_rescale = false;
    const int kp = (bidx << 4) + lane;
    const bool lane_in = (lane < 16) && (lane >= s0) && (lane <= s1);
    for (int r = 0; r < 8; ++r) {
      const bool valid = lane_in && (r < nq) && (interior || (kp >= kstart[r] && kp <= qpos[r]));
      const float sc = valid ? (sm.s_s[sg * 8 + r][lane] * p.score_scale) : -INFINITY;
      const float m_tile = simd_max(sc);
      const float m_old = m_reg[r];
      const float m_new = max(m_old, m_tile);
      const float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
      const float pv = (valid && m_new > -INFINITY) ? exp(sc - m_new) : 0.0f;
      const float l_tile = simd_sum(pv);
      if (lane < 16) sm.p_s[sg * 8 + r][lane] = half(pv);
      m_reg[r] = m_new;
      l_reg[r] = l_reg[r] * alpha + l_tile;
      if (m_old > -INFINITY && alpha != 1.0f) need_rescale = true;
      if (lane == 0) sm.alpha_m[sg][r * 8 + r] = alpha;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (need_rescale) {
      simdgroup_float8x8 a_diag;
      simdgroup_load(a_diag, &sm.alpha_m[sg][0], 8);
      for (int j = 0; j < 16; ++j) {
        simdgroup_float8x8 tmp;
        simdgroup_multiply(tmp, a_diag, o_acc[j]);
        o_acc[j] = tmp;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2d) Cooperative turbo4 V decode: 16 slots x 8 groups = 128 jobs -> kv_s[16][128].
    for (int idx = int(tid); idx < 128; idx += tg_threads) {
      const int slot = idx >> 3;
      const int grp = idx & 7;
      if (slot >= s0 && slot <= s1) {
        kv_decode_turbo4_16_h(vc_base, vs_base, slot, grp, &sm.kv_s[slot][grp * 16]);
      } else {
        threadgroup half* dst = &sm.kv_s[slot][grp * 16];
        for (int c = 0; c < 16; ++c) dst[c] = half(0.0f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2e) O += P @ V (8 x 16 @ 16 x 128) via hardware MMA.
    for (int kk = 0; kk < 16; kk += 8) {
      simdgroup_half8x8 pa;
      simdgroup_load(pa, &sm.p_s[sg * 8][kk], 16);
      for (int j = 0; j < 16; ++j) {
        simdgroup_half8x8 vb;
        simdgroup_load(vb, &sm.kv_s[kk][j * 8], 128);
        simdgroup_multiply_accumulate(o_acc[j], pa, vb, o_acc[j]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // 3) Store stripe (m, l, o) partials into part_mlo for attn_decode_gqa_merge_k.
  if (lane == 0) {
    for (int r = 0; r < nq; ++r) {
      const size_t pb = ((size_t(r) * size_t(p.heads) + size_t(hq)) * size_t(kStripes) + size_t(stripe)) * part_stride;
      part_mlo[pb + 0] = m_reg[r];
      part_mlo[pb + 1] = l_reg[r];
    }
  }
  for (int blk = 0; blk < 8; ++blk) {
    simdgroup_store(o_acc[blk * 2 + 0], &sm.s_s[sg * 8][0], 16);
    simdgroup_store(o_acc[blk * 2 + 1], &sm.s_s[sg * 8][8], 16);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < 16) {
      const int col = blk * 16 + lane;
      for (int r = 0; r < nq; ++r) {
        const size_t pb = ((size_t(r) * size_t(p.heads) + size_t(hq)) * size_t(kStripes) + size_t(stripe)) * part_stride;
        part_mlo[pb + 2 + col] = sm.s_s[sg * 8 + r][lane];
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Merge stripes produced by attn_decode_gqa8_k. Grid: (heads, tokens), TG: 256.
kernel void attn_decode_gqa_merge_k(device const float* part_mlo [[buffer(0)]],
                                    device uint16_t* out [[buffer(1)]],
                                    constant AttnParams& p [[buffer(2)]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint2 bid [[threadgroup_position_in_grid]]) {
  constexpr int kStripes = 16;
  const int hq = int(bid.x);
  const int t = int(bid.y);
  const int d = p.head_dim;
  if (hq >= p.heads || t >= p.tokens || int(tid) >= d) return;
  const size_t part_stride = size_t(d + 2);
  const size_t head_base = (size_t(t) * size_t(p.heads) + size_t(hq)) * size_t(kStripes) * part_stride;
  float gm = -INFINITY;
  for (int s = 0; s < kStripes; ++s) {
    gm = max(gm, part_mlo[head_base + size_t(s) * part_stride + 0]);
  }
  float gl = 0.0f;
  float go = 0.0f;
  for (int s = 0; s < kStripes; ++s) {
    const size_t sb = head_base + size_t(s) * part_stride;
    const float sl = part_mlo[sb + 1];
    if (sl > 0.0f) {
      const float f = exp(part_mlo[sb + 0] - gm);
      gl += sl * f;
      go += part_mlo[sb + 2 + tid] * f;
    }
  }
  const float res = gl > 0.0f ? (go / gl) : 0.0f;
  out[size_t(t) * p.out_ld + hq * d + tid] = f32_to_bf16(res);
}

// Tiled simdgroup_half8x8 -> float8x8 FlashAttention prefill (single-sequence prefill, D=128 or D=256).
// Reads contiguous FP16 k_scratch/v_scratch for current-chunk tokens (kp >= pos0) with zero dequantization,
// and falls back to paged kv_pool decode for cached prefix tokens (kp < pos0).
template <int kBq, int kD>
struct FaShared {
  half q_s[kBq][kD];
  half kv_s[32][128];
  float o_s[kBq][kD];
  float s_s[kBq][32];
  half p_s[kBq][32];
  float m_s[kBq];
  float l_s[kBq];
  float alpha_s[kBq];
  float qtmp[kD];
  float sq[4];
};

template <int kBq, int kD>
inline void attn_prefill_fa_impl(device const uint16_t* qkv,
                                 device const uint16_t* q_gain,
                                 device const uint64_t* rope,
                                 device const int32_t* tok_pos,
                                 device const int32_t* row_seq,
                                 device const int32_t* block_table,
                                 device const uint8_t* kv_pool,
                                 device const half* k_scratch,
                                 device const half* v_scratch,
                                 device uint16_t* out,
                                 device const float* pair_scales,
                                 device const int32_t* sparse_tiles,
                                 device const int32_t* sparse_counts,
                                 constant AttnParams& p,
                                 uint tid,
                                 uint2 bid,
                                 threadgroup FaShared<kBq, kD>& sm) {
  const int hq = int(bid.x);
  const int num_q_tiles = (p.tokens + kBq - 1) / kBq;
  const int q_tile = num_q_tiles - 1 - int(bid.y);
  const int q0 = q_tile * kBq;
  if (hq >= p.heads || q0 < 0 || q0 >= p.tokens) return;
  const int seq = row_seq[0];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int g = hq / (p.heads / p.kv_heads);
  const int pos0 = tok_pos[0];
  const int nq = min(kBq, p.tokens - q0);

  const uint sg = tid >> 5;    // 0..3
  const uint lane = tid & 31;  // 0..31

  threadgroup half (&q_s)[kBq][kD] = sm.q_s;
  threadgroup half (&kv_s)[32][128] = sm.kv_s;
  threadgroup float (&o_s)[kBq][kD] = sm.o_s;
  threadgroup float (&s_s)[kBq][32] = sm.s_s;
  threadgroup half (&p_s)[kBq][32] = sm.p_s;
  threadgroup float (&m_s)[kBq] = sm.m_s;
  threadgroup float (&l_s)[kBq] = sm.l_s;
  threadgroup float (&alpha_s)[kBq] = sm.alpha_s;
  threadgroup float (&qtmp)[kD] = sm.qtmp;
  threadgroup float (&sq)[4] = sm.sq;

  // 1) Load, RMSNorm, RoPE, pair_scales, and FWHT on the kBq query tokens into q_s[kBq][kD].
  const int rdim = p.rot_dim > 0 ? p.rot_dim : kD;
  const int half_r = rdim >> 1;
  for (int r = 0; r < nq; ++r) {
    const int t = q0 + r;
    const int qpos = tok_pos[t];
    device const uint16_t* qsrc = qkv + size_t(t) * p.qkv_ld + p.q_off + hq * kD;
    float ss = 0.0f;
    for (int c = int(tid); c < kD; c += 128) {
      const float qv = bf16_to_f32(qsrc[c]);
      qtmp[c] = qv;
      ss += qv * qv;
    }
    ss = simd_sum(ss);
    if (lane == 0) sq[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      float tot = lane < 4 ? sq[lane] : 0.0f;
      tot = simd_sum(tot);
      if (lane == 0) sq[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p.has_q_gain) {
      const float q_inv = rsqrt(sq[0] / float(kD) + p.norm_eps);
      for (int c = int(tid); c < kD; c += 128) {
        qtmp[c] *= q_inv * (bf16_to_f32(q_gain[c]) + p.norm_gain_bias);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < half_r) {
      float c_val, s_val;
      rope_sincos(rope[tid], qpos, c_val, s_val);
      const int i0 = p.rope_half ? int(tid) : (int(tid) * 2);
      const int i1 = p.rope_half ? (int(tid) + half_r) : (int(tid) * 2 + 1);
      const float x0 = qtmp[i0], x1 = qtmp[i1];
      qtmp[i0] = x0 * c_val - x1 * s_val;
      qtmp[i1] = x1 * c_val + x0 * s_val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int c = int(tid); c < kD; c += 128) {
      float qx = qtmp[c];
      if (p.use_pair_scales) qx *= pair_scales[c];
      if (p.use_hadamard) qx = kv_fwht32(qx, c);
      q_s[r][c] = half(qx);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (int r = nq; r < kBq; ++r) {
    for (int c = int(tid); c < kD; c += 128) q_s[r][c] = half(0.0f);
  }
  if (int(tid) < kBq) {
    m_s[tid] = -INFINITY;
    l_s[tid] = 0.0f;
  }
  for (int idx = int(tid); idx < kBq * kD; idx += 128) {
    o_s[idx / kD][idx % kD] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 2) Loop over KV tiles of size 32.
  const int qpos_min = tok_pos[q0];
  const int qpos_max = tok_pos[q0 + nq - 1];
  const int kv_start = (p.sliding_window > 0 && qpos_min >= p.sliding_window) ? (qpos_min - p.sliding_window + 1) : 0;
  const int kv_end = qpos_max + 1;
  device const half* ks_base = k_scratch + size_t(g) * size_t(p.tokens) * size_t(kD);
  device const half* vs_base = v_scratch + size_t(g) * size_t(p.tokens) * size_t(kD);

  const int n_iter = p.use_sparse ? sparse_counts[q_tile] : ((kv_end - kv_start + 31) / 32);
  for (int iter = 0; iter < n_iter; ++iter) {
    const int kv0 = p.use_sparse ? (sparse_tiles[size_t(q_tile) * size_t(p.sparse_max_tiles) + iter] * 32)
                                 : (kv_start + iter * 32);
    const int nkv = min(32, kv_end - kv0);
    simdgroup_float8x8 s_acc[kBq / 8];
    for (int rb = 0; rb < kBq / 8; ++rb) s_acc[rb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // 2a) S = Q @ K^T across kD/128 halves of 128 dims
    for (int dh = 0; dh < kD / 128; ++dh) {
      const int kr = int(tid >> 2);      // 0..31
      const int kc = int(tid & 3) * 32;  // 0, 32, 64, 96
      if (kr < nkv) {
        const int kp = kv0 + kr;
        if (kp >= pos0 && (kp - pos0) < p.tokens) {
          device const uint4* src = reinterpret_cast<device const uint4*>(
              ks_base + size_t(kp - pos0) * size_t(kD) + dh * 128 + kc);
          threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(&kv_s[kr][kc]);
          dst[0] = src[0];
          dst[1] = src[1];
          dst[2] = src[2];
          dst[3] = src[3];
        } else {
          const int blk = kv_block_id(block_table, p, seq, kp);
          if (blk >= 0) {
            device const uint8_t* bptr = kv_pool + size_t(blk) * p.block_bytes;
            const KvPlace kpl = kv_place(p, false, g, kp & 15);
            const float k_gscale = (p.k_f32_b > 0) ? *reinterpret_cast<device const float*>(bptr + kpl.f32) : 1.0f;
            for (int c = 0; c < 32; ++c) {
              kv_s[kr][kc + c] = half(kv_decode_elem(bptr, kpl, p.k_part, dh * 128 + kc + c) * k_gscale);
            }
          } else {
            for (int c = 0; c < 32; ++c) kv_s[kr][kc + c] = half(0.0f);
          }
        }
      } else {
        for (int c = 0; c < 32; ++c) kv_s[kr][kc + c] = half(0.0f);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (int kk = 0; kk < 128; kk += 8) {
        simdgroup_half8x8 kb;
        simdgroup_load(kb, &kv_s[sg * 8][kk], 128, ulong2(0, 0), true);
        for (int rb = 0; rb < kBq / 8; ++rb) {
          simdgroup_half8x8 qa;
          simdgroup_load(qa, &q_s[rb * 8][dh * 128 + kk], kD);
          simdgroup_multiply_accumulate(s_acc[rb], qa, kb, s_acc[rb]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int rb = 0; rb < kBq / 8; ++rb) {
      simdgroup_store(s_acc[rb], &s_s[rb * 8][sg * 8], 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2b) Online softmax on s_s[kBq][32] -> p_s[kBq][32] (1 SIMD group per row, 1 KV col per lane)
    for (int rb = 0; rb < kBq / 4; ++rb) {
      const int r = rb * 4 + int(sg);
      const int c = int(lane);
      const int qpos = (r < nq) ? tok_pos[q0 + r] : -1;
      const int kp = kv0 + c;
      const bool valid = (c < nkv) && (qpos >= 0) && (kp <= qpos) &&
                         (p.sliding_window <= 0 || kp > qpos - p.sliding_window);
      const float sc = valid ? (s_s[r][c] * p.score_scale) : -INFINITY;
      const float m_tile = simd_max(sc);
      const float m_old = m_s[r];
      const float m_new = max(m_old, m_tile);
      const float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
      const float pv = (valid && m_new > -INFINITY) ? exp(sc - m_new) : 0.0f;
      const float l_tile = simd_sum(pv);
      p_s[r][c] = half(pv);
      if (lane == 0) {
        m_s[r] = m_new;
        l_s[r] = l_s[r] * alpha + l_tile;
        alpha_s[r] = alpha;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2c) Rescale o_s[kBq][kD] by alpha_s[r]
    for (int idx = int(tid); idx < kBq * kD; idx += 128) {
      const int r = idx / kD;
      const int c = idx % kD;
      o_s[r][c] *= alpha_s[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2d) O += P @ V across kD/128 halves of 128 dims
    for (int dh = 0; dh < kD / 128; ++dh) {
      const int kr = int(tid >> 2);
      const int kc = int(tid & 3) * 32;
      if (kr < nkv) {
        const int kp = kv0 + kr;
        if (kp >= pos0 && (kp - pos0) < p.tokens) {
          device const uint4* src = reinterpret_cast<device const uint4*>(
              vs_base + size_t(kp - pos0) * size_t(kD) + dh * 128 + kc);
          threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(&kv_s[kr][kc]);
          dst[0] = src[0];
          dst[1] = src[1];
          dst[2] = src[2];
          dst[3] = src[3];
        } else {
          const int blk = kv_block_id(block_table, p, seq, kp);
          if (blk >= 0) {
            device const uint8_t* bptr = kv_pool + size_t(blk) * p.block_bytes;
            const KvPlace vpl = kv_place(p, true, g, kp & 15);
            const float v_gscale = (p.v_f32_b > 0) ? *reinterpret_cast<device const float*>(bptr + vpl.f32) : 1.0f;
            for (int c = 0; c < 32; ++c) {
              kv_s[kr][kc + c] = half(kv_decode_elem(bptr, vpl, p.v_part, dh * 128 + kc + c) * v_gscale);
            }
          } else {
            for (int c = 0; c < 32; ++c) kv_s[kr][kc + c] = half(0.0f);
          }
        }
      } else {
        for (int c = 0; c < 32; ++c) kv_s[kr][kc + c] = half(0.0f);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (int rb = 0; rb < kBq / 8; ++rb) {
        for (int j = 0; j < 4; ++j) {
          simdgroup_float8x8 o_acc;
          simdgroup_load(o_acc, &o_s[rb * 8][dh * 128 + sg * 32 + j * 8], kD);
          for (int kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 pa, vb;
            simdgroup_load(pa, &p_s[rb * 8][kk], 32);
            simdgroup_load(vb, &kv_s[kk][sg * 32 + j * 8], 128);
            simdgroup_multiply_accumulate(o_acc, pa, vb, o_acc);
          }
          simdgroup_store(o_acc, &o_s[rb * 8][dh * 128 + sg * 32 + j * 8], kD);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  // 3) Normalize by l_s[r] and store BF16 output
  for (int idx = int(tid); idx < nq * kD; idx += 128) {
    const int r = idx / kD;
    const int c = idx % kD;
    const float gl = l_s[r];
    const float res = gl > 0.0f ? (o_s[r][c] / gl) : 0.0f;
    out[size_t(q0 + r) * p.out_ld + hq * kD + c] = f32_to_bf16(res);
  }
}

// 4-head GQA prefill flash attention for head_dim=128: shares K/V tile loads across 4 query heads
// (4x fewer K/V global reads) and keeps the 8x128 output accumulator in simdgroup registers (zero o_s).
// Grid: (heads / 4, ceil(tokens / 8)), TG: 128 (4 SIMD groups, 1 query head per SIMD group).
struct FaGqa4Shared {
  half q_s[32][128];
  half kv_s[32][128];
  float s_s[32][32];
  half p_s[32][32];
  float alpha_m[4][64];
};

kernel void attn_prefill_fa128_gqa4_k(device const uint16_t* qkv [[buffer(0)]],
                                      device const uint16_t* q_gain [[buffer(1)]],
                                      device const uint64_t* rope [[buffer(2)]],
                                      device const int32_t* tok_pos [[buffer(3)]],
                                      device const int32_t* row_seq [[buffer(4)]],
                                      device const int32_t* block_table [[buffer(5)]],
                                      device const uint8_t* kv_pool [[buffer(6)]],
                                      device const half* k_scratch [[buffer(7)]],
                                      device const half* v_scratch [[buffer(8)]],
                                      device uint16_t* out [[buffer(9)]],
                                      device const float* pair_scales [[buffer(10)]],
                                      device const int32_t* sparse_tiles [[buffer(11)]],
                                      device const int32_t* sparse_counts [[buffer(12)]],
                                      constant AttnParams& p [[buffer(13)]],
                                      uint2 tid2 [[thread_position_in_threadgroup]],
                                      uint2 bid [[threadgroup_position_in_grid]]) {
  threadgroup FaGqa4Shared sm;
  const uint tid = tid2.x;
  const uint sg = tid >> 5;
  const uint lane = tid & 31;
  const int hq_base = int(bid.x) * 4;
  const int hq = hq_base + int(sg);
  const int num_q_tiles = (p.tokens + 7) / 8;
  const int q_tile = num_q_tiles - 1 - int(bid.y);
  const int q0 = q_tile * 8;
  if (hq_base >= p.heads || q0 < 0 || q0 >= p.tokens) return;
  const int seq = row_seq[0];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int g = hq_base / (p.heads / p.kv_heads);
  const int pos0 = tok_pos[0];
  const int nq = min(8, p.tokens - q0);

  // 1) Each SIMD loads, normalizes, RoPEs, and FWHTs its own head's 8 query tokens using s_s[sg*8] as scratch.
  const int rdim = p.rot_dim > 0 ? p.rot_dim : 128;
  const int half_r = rdim >> 1;
  threadgroup float* qtmp = &sm.s_s[sg * 8][0];  // 256 floats available per SIMD (> 128)
  for (int r = 0; r < nq; ++r) {
    const int t = q0 + r;
    const int qpos = tok_pos[t];
    device const uint16_t* qsrc = qkv + size_t(t) * p.qkv_ld + p.q_off + hq * 128;
    float ss = 0.0f;
    for (int j = 0; j < 4; ++j) {
      const int c = int(lane) + j * 32;
      const float qv = bf16_to_f32(qsrc[c]);
      qtmp[c] = qv;
      ss += qv * qv;
    }
    ss = simd_sum(ss);
    if (p.has_q_gain) {
      const float q_inv = rsqrt(ss * (1.0f / 128.0f) + p.norm_eps);
      for (int j = 0; j < 4; ++j) {
        const int c = int(lane) + j * 32;
        qtmp[c] *= q_inv * (bf16_to_f32(q_gain[c]) + p.norm_gain_bias);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(lane); idx < half_r; idx += 32) {
      float c_val, s_val;
      rope_sincos(rope[idx], qpos, c_val, s_val);
      const int i0 = p.rope_half ? idx : (idx * 2);
      const int i1 = p.rope_half ? (idx + half_r) : (idx * 2 + 1);
      const float x0 = qtmp[i0], x1 = qtmp[i1];
      qtmp[i0] = x0 * c_val - x1 * s_val;
      qtmp[i1] = x1 * c_val + x0 * s_val;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int j = 0; j < 4; ++j) {
      const int c = int(lane) + j * 32;
      float qx = qtmp[c];
      if (p.use_pair_scales) qx *= pair_scales[c];
      if (p.use_hadamard) qx = kv_fwht32(qx, c);
      sm.q_s[sg * 8 + r][c] = half(qx);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (int r = nq; r < 8; ++r) {
    for (int j = 0; j < 4; ++j) sm.q_s[sg * 8 + r][int(lane) + j * 32] = half(0.0f);
  }

  sm.alpha_m[sg][lane] = 0.0f;
  sm.alpha_m[sg][lane + 32] = 0.0f;
  float m_reg[8];
  float l_reg[8];
  for (int r = 0; r < 8; ++r) {
    m_reg[r] = -INFINITY;
    l_reg[r] = 0.0f;
  }
  simdgroup_float8x8 o_acc[16];
  for (int j = 0; j < 16; ++j) o_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 2) Loop over KV tiles of size 32 shared by all 4 heads.
  const int qpos_min = tok_pos[q0];
  const int qpos_max = tok_pos[q0 + nq - 1];
  const int kv_start = (p.sliding_window > 0 && qpos_min >= p.sliding_window) ? (qpos_min - p.sliding_window + 1) : 0;
  const int kv_end = qpos_max + 1;
  device const half* ks_base = k_scratch + size_t(g) * size_t(p.tokens) * 128u;
  device const half* vs_base = v_scratch + size_t(g) * size_t(p.tokens) * 128u;
  const int n_iter = (kv_end - kv_start + 31) / 32;

  for (int iter = 0; iter < n_iter; ++iter) {
    const int kv0 = kv_start + iter * 32;
    const int nkv = min(32, kv_end - kv0);

    // 2a) Cooperative K load into kv_s[32][128]
    const int kr = int(tid >> 2);      // 0..31
    const int kc = int(tid & 3) * 32;  // 0, 32, 64, 96
    if (kr < nkv) {
      const int kp = kv0 + kr;
      if (kp >= pos0 && (kp - pos0) < p.tokens) {
        device const uint4* src = reinterpret_cast<device const uint4*>(
            ks_base + size_t(kp - pos0) * 128u + kc);
        threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(&sm.kv_s[kr][kc]);
        dst[0] = src[0];
        dst[1] = src[1];
        dst[2] = src[2];
        dst[3] = src[3];
      } else {
        const int blk = kv_block_id(block_table, p, seq, kp);
        if (blk >= 0) {
          device const uint8_t* bptr = kv_pool + size_t(blk) * p.block_bytes;
          const KvPlace kpl = kv_place(p, false, g, kp & 15);
          const float k_gscale = (p.k_f32_b > 0) ? *reinterpret_cast<device const float*>(bptr + kpl.f32) : 1.0f;
          for (int c = 0; c < 32; ++c) {
            sm.kv_s[kr][kc + c] = half(kv_decode_elem(bptr, kpl, p.k_part, kc + c) * k_gscale);
          }
        } else {
          for (int c = 0; c < 32; ++c) sm.kv_s[kr][kc + c] = half(0.0f);
        }
      }
    } else {
      for (int c = 0; c < 32; ++c) sm.kv_s[kr][kc + c] = half(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2b) S = Q @ K^T (independent per SIMD group)
    simdgroup_float8x8 s_acc[4];
    for (int cb = 0; cb < 4; ++cb) s_acc[cb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int kk = 0; kk < 128; kk += 8) {
      simdgroup_half8x8 qa;
      simdgroup_load(qa, &sm.q_s[sg * 8][kk], 128);
      for (int cb = 0; cb < 4; ++cb) {
        simdgroup_half8x8 kb;
        simdgroup_load(kb, &sm.kv_s[cb * 8][kk], 128, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s_acc[cb], qa, kb, s_acc[cb]);
      }
    }
    for (int cb = 0; cb < 4; ++cb) {
      simdgroup_store(s_acc[cb], &sm.s_s[sg * 8][cb * 8], 32);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 2c) Online softmax + optional register o_acc rescaling via diag(alpha)
    bool need_rescale = false;
    const int c = int(lane);
    const int kp = kv0 + c;
    for (int r = 0; r < 8; ++r) {
      const int qpos = (r < nq) ? tok_pos[q0 + r] : -1;
      const bool valid = (c < nkv) && (qpos >= 0) && (kp <= qpos) &&
                         (p.sliding_window <= 0 || kp > qpos - p.sliding_window);
      const float sc = valid ? (sm.s_s[sg * 8 + r][c] * p.score_scale) : -INFINITY;
      const float m_tile = simd_max(sc);
      const float m_old = m_reg[r];
      const float m_new = max(m_old, m_tile);
      const float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
      const float pv = (valid && m_new > -INFINITY) ? exp(sc - m_new) : 0.0f;
      const float l_tile = simd_sum(pv);
      sm.p_s[sg * 8 + r][c] = half(pv);
      m_reg[r] = m_new;
      l_reg[r] = l_reg[r] * alpha + l_tile;
      if (m_old > -INFINITY && alpha != 1.0f) need_rescale = true;
      if (lane == 0) sm.alpha_m[sg][r * 8 + r] = alpha;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (need_rescale) {
      simdgroup_float8x8 a_diag;
      simdgroup_load(a_diag, &sm.alpha_m[sg][0], 8);
      for (int j = 0; j < 16; ++j) {
        simdgroup_float8x8 tmp;
        simdgroup_multiply(tmp, a_diag, o_acc[j]);
        o_acc[j] = tmp;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2d) Cooperative V load into kv_s[32][128]
    if (kr < nkv) {
      const int kp = kv0 + kr;
      if (kp >= pos0 && (kp - pos0) < p.tokens) {
        device const uint4* src = reinterpret_cast<device const uint4*>(
            vs_base + size_t(kp - pos0) * 128u + kc);
        threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(&sm.kv_s[kr][kc]);
        dst[0] = src[0];
        dst[1] = src[1];
        dst[2] = src[2];
        dst[3] = src[3];
      } else {
        const int blk = kv_block_id(block_table, p, seq, kp);
        if (blk >= 0) {
          device const uint8_t* bptr = kv_pool + size_t(blk) * p.block_bytes;
          const KvPlace vpl = kv_place(p, true, g, kp & 15);
          const float v_gscale = (p.v_f32_b > 0) ? *reinterpret_cast<device const float*>(bptr + vpl.f32) : 1.0f;
          for (int c2 = 0; c2 < 32; ++c2) {
            sm.kv_s[kr][kc + c2] = half(kv_decode_elem(bptr, vpl, p.v_part, kc + c2) * v_gscale);
          }
        } else {
          for (int c2 = 0; c2 < 32; ++c2) sm.kv_s[kr][kc + c2] = half(0.0f);
        }
      }
    } else {
      for (int c2 = 0; c2 < 32; ++c2) sm.kv_s[kr][kc + c2] = half(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2e) O += P @ V directly in registers
    for (int kk = 0; kk < 32; kk += 8) {
      simdgroup_half8x8 pa;
      simdgroup_load(pa, &sm.p_s[sg * 8][kk], 32);
      for (int j = 0; j < 16; ++j) {
        simdgroup_half8x8 vb;
        simdgroup_load(vb, &sm.kv_s[kk][j * 8], 128);
        simdgroup_multiply_accumulate(o_acc[j], pa, vb, o_acc[j]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // 3) Normalize in registers by 1 / l_reg[r] and store BF16 output through s_s[sg*8]
  for (int r = 0; r < 8; ++r) {
    if (lane == 0) sm.alpha_m[sg][r * 8 + r] = (l_reg[r] > 0.0f) ? (1.0f / l_reg[r]) : 0.0f;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_float8x8 inv_diag;
  simdgroup_load(inv_diag, &sm.alpha_m[sg][0], 8);
  for (int blk = 0; blk < 4; ++blk) {
    for (int jj = 0; jj < 4; ++jj) {
      simdgroup_float8x8 o_norm;
      simdgroup_multiply(o_norm, inv_diag, o_acc[blk * 4 + jj]);
      simdgroup_store(o_norm, &sm.s_s[sg * 8][jj * 8], 32);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int r = 0; r < nq; ++r) {
      out[size_t(q0 + r) * p.out_ld + hq * 128 + blk * 32 + int(lane)] = f32_to_bf16(sm.s_s[sg * 8 + r][lane]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// 6-head GQA prefill flash attention for head_dim=128 (e.g. Nanbeige 48:8 = 6:1 GQA): shares K/V tile loads
// across all 6 query heads (6x fewer K/V global reads) with 6 warps (192 threads, 30.5 KB SRAM).
// Grid: (heads / 6, ceil(tokens / 8)), TG: 192 (6 SIMD groups, 1 query head per SIMD group).
struct FaGqa6Shared {
  half q_s[48][128];
  half kv_s[32][128];
  float s_s[48][32];
  half p_s[48][32];
  float alpha_m[6][64];
};

kernel void attn_prefill_fa128_gqa6_k(device const uint16_t* qkv [[buffer(0)]],
                                      device const uint16_t* q_gain [[buffer(1)]],
                                      device const uint64_t* rope [[buffer(2)]],
                                      device const int32_t* tok_pos [[buffer(3)]],
                                      device const int32_t* row_seq [[buffer(4)]],
                                      device const int32_t* block_table [[buffer(5)]],
                                      device const uint8_t* kv_pool [[buffer(6)]],
                                      device const half* k_scratch [[buffer(7)]],
                                      device const half* v_scratch [[buffer(8)]],
                                      device uint16_t* out [[buffer(9)]],
                                      device const float* pair_scales [[buffer(10)]],
                                      device const int32_t* sparse_tiles [[buffer(11)]],
                                      device const int32_t* sparse_counts [[buffer(12)]],
                                      constant AttnParams& p [[buffer(13)]],
                                      uint2 tid2 [[thread_position_in_threadgroup]],
                                      uint2 bid [[threadgroup_position_in_grid]]) {
  threadgroup FaGqa6Shared sm;
  const uint tid = tid2.x;
  const uint sg = tid >> 5;
  const uint lane = tid & 31;
  const int hq_base = int(bid.x) * 6;
  const int hq = hq_base + int(sg);
  const int num_q_tiles = (p.tokens + 7) / 8;
  const int q_tile = num_q_tiles - 1 - int(bid.y);
  const int q0 = q_tile * 8;
  if (hq_base >= p.heads || q0 < 0 || q0 >= p.tokens) return;
  const int seq = row_seq[0];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int g = hq_base / (p.heads / p.kv_heads);
  const int pos0 = tok_pos[0];
  const int nq = min(8, p.tokens - q0);

  const int rdim = p.rot_dim > 0 ? p.rot_dim : 128;
  const int half_r = rdim >> 1;
  threadgroup float* qtmp = &sm.s_s[sg * 8][0];
  for (int r = 0; r < nq; ++r) {
    const int t = q0 + r;
    const int qpos = tok_pos[t];
    device const uint16_t* qsrc = qkv + size_t(t) * p.qkv_ld + p.q_off + hq * 128;
    float ss = 0.0f;
    for (int j = 0; j < 4; ++j) {
      const int c = int(lane) + j * 32;
      const float qv = bf16_to_f32(qsrc[c]);
      qtmp[c] = qv;
      ss += qv * qv;
    }
    ss = simd_sum(ss);
    if (p.has_q_gain) {
      const float q_inv = rsqrt(ss * (1.0f / 128.0f) + p.norm_eps);
      for (int j = 0; j < 4; ++j) {
        const int c = int(lane) + j * 32;
        qtmp[c] *= q_inv * (bf16_to_f32(q_gain[c]) + p.norm_gain_bias);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(lane); idx < half_r; idx += 32) {
      float c_val, s_val;
      rope_sincos(rope[idx], qpos, c_val, s_val);
      const int i0 = p.rope_half ? idx : (idx * 2);
      const int i1 = p.rope_half ? (idx + half_r) : (idx * 2 + 1);
      const float x0 = qtmp[i0], x1 = qtmp[i1];
      qtmp[i0] = x0 * c_val - x1 * s_val;
      qtmp[i1] = x1 * c_val + x0 * s_val;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int j = 0; j < 4; ++j) {
      const int c = int(lane) + j * 32;
      float qx = qtmp[c];
      if (p.use_pair_scales) qx *= pair_scales[c];
      if (p.use_hadamard) qx = kv_fwht32(qx, c);
      sm.q_s[sg * 8 + r][c] = half(qx);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (int r = nq; r < 8; ++r) {
    for (int j = 0; j < 4; ++j) sm.q_s[sg * 8 + r][int(lane) + j * 32] = half(0.0f);
  }

  sm.alpha_m[sg][lane] = 0.0f;
  sm.alpha_m[sg][lane + 32] = 0.0f;
  float m_reg[8];
  float l_reg[8];
  for (int r = 0; r < 8; ++r) {
    m_reg[r] = -INFINITY;
    l_reg[r] = 0.0f;
  }
  simdgroup_float8x8 o_acc[16];
  for (int j = 0; j < 16; ++j) o_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int qpos_min = tok_pos[q0];
  const int qpos_max = tok_pos[q0 + nq - 1];
  const int kv_start = (p.sliding_window > 0 && qpos_min >= p.sliding_window) ? (qpos_min - p.sliding_window + 1) : 0;
  const int kv_end = qpos_max + 1;
  device const half* ks_base = k_scratch + size_t(g) * size_t(p.tokens) * 128u;
  device const half* vs_base = v_scratch + size_t(g) * size_t(p.tokens) * 128u;
  const int n_iter = (kv_end - kv_start + 31) / 32;

  for (int iter = 0; iter < n_iter; ++iter) {
    const int kv0 = kv_start + iter * 32;
    const int nkv = min(32, kv_end - kv0);

    // 2a) Cooperative K load into kv_s[32][128] using first 128 threads (4 uint4/thread).
    if (tid < 128u) {
      const int kr = int(tid >> 2);
      const int kc = int(tid & 3u) * 32;
      if (kr < nkv) {
        const int kp = kv0 + kr;
        if (kp >= pos0 && (kp - pos0) < p.tokens) {
          device const uint4* src = reinterpret_cast<device const uint4*>(
              ks_base + size_t(kp - pos0) * 128u + kc);
          threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(&sm.kv_s[kr][kc]);
          dst[0] = src[0];
          dst[1] = src[1];
          dst[2] = src[2];
          dst[3] = src[3];
        } else {
          const int blk = kv_block_id(block_table, p, seq, kp);
          if (blk >= 0) {
            device const uint8_t* bptr = kv_pool + size_t(blk) * p.block_bytes;
            const KvPlace kpl = kv_place(p, false, g, kp & 15);
            const float k_gscale = (p.k_f32_b > 0) ? *reinterpret_cast<device const float*>(bptr + kpl.f32) : 1.0f;
            for (int c = 0; c < 32; ++c) {
              sm.kv_s[kr][kc + c] = half(kv_decode_elem(bptr, kpl, p.k_part, kc + c) * k_gscale);
            }
          } else {
            for (int c = 0; c < 32; ++c) sm.kv_s[kr][kc + c] = half(0.0f);
          }
        }
      } else {
        for (int c = 0; c < 32; ++c) sm.kv_s[kr][kc + c] = half(0.0f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 s_acc[4];
    for (int cb = 0; cb < 4; ++cb) s_acc[cb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int kk = 0; kk < 128; kk += 8) {
      simdgroup_half8x8 qa;
      simdgroup_load(qa, &sm.q_s[sg * 8][kk], 128);
      for (int cb = 0; cb < 4; ++cb) {
        simdgroup_half8x8 kb;
        simdgroup_load(kb, &sm.kv_s[cb * 8][kk], 128, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s_acc[cb], qa, kb, s_acc[cb]);
      }
    }
    for (int cb = 0; cb < 4; ++cb) {
      simdgroup_store(s_acc[cb], &sm.s_s[sg * 8][cb * 8], 32);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    bool need_rescale = false;
    const int c = int(lane);
    const int kp = kv0 + c;
    for (int r = 0; r < 8; ++r) {
      const int qpos = (r < nq) ? tok_pos[q0 + r] : -1;
      const bool valid = (c < nkv) && (qpos >= 0) && (kp <= qpos) &&
                         (p.sliding_window <= 0 || kp > qpos - p.sliding_window);
      const float sc = valid ? (sm.s_s[sg * 8 + r][c] * p.score_scale) : -INFINITY;
      const float m_tile = simd_max(sc);
      const float m_old = m_reg[r];
      const float m_new = max(m_old, m_tile);
      const float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
      const float pv = (valid && m_new > -INFINITY) ? exp(sc - m_new) : 0.0f;
      const float l_tile = simd_sum(pv);
      sm.p_s[sg * 8 + r][c] = half(pv);
      m_reg[r] = m_new;
      l_reg[r] = l_reg[r] * alpha + l_tile;
      if (m_old > -INFINITY && alpha != 1.0f) need_rescale = true;
      if (lane == 0) sm.alpha_m[sg][r * 8 + r] = alpha;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (need_rescale) {
      simdgroup_float8x8 a_diag;
      simdgroup_load(a_diag, &sm.alpha_m[sg][0], 8);
      for (int j = 0; j < 16; ++j) {
        simdgroup_float8x8 tmp;
        simdgroup_multiply(tmp, a_diag, o_acc[j]);
        o_acc[j] = tmp;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 128u) {
      const int kr = int(tid >> 2);
      const int kc = int(tid & 3u) * 32;
      if (kr < nkv) {
        const int kp2 = kv0 + kr;
        if (kp2 >= pos0 && (kp2 - pos0) < p.tokens) {
          device const uint4* src = reinterpret_cast<device const uint4*>(
              vs_base + size_t(kp2 - pos0) * 128u + kc);
          threadgroup uint4* dst = reinterpret_cast<threadgroup uint4*>(&sm.kv_s[kr][kc]);
          dst[0] = src[0];
          dst[1] = src[1];
          dst[2] = src[2];
          dst[3] = src[3];
        } else {
          const int blk = kv_block_id(block_table, p, seq, kp2);
          if (blk >= 0) {
            device const uint8_t* bptr = kv_pool + size_t(blk) * p.block_bytes;
            const KvPlace vpl = kv_place(p, true, g, kp2 & 15);
            const float v_gscale = (p.v_f32_b > 0) ? *reinterpret_cast<device const float*>(bptr + vpl.f32) : 1.0f;
            for (int c2 = 0; c2 < 32; ++c2) {
              sm.kv_s[kr][kc + c2] = half(kv_decode_elem(bptr, vpl, p.v_part, kc + c2) * v_gscale);
            }
          } else {
            for (int c2 = 0; c2 < 32; ++c2) sm.kv_s[kr][kc + c2] = half(0.0f);
          }
        }
      } else {
        for (int c2 = 0; c2 < 32; ++c2) sm.kv_s[kr][kc + c2] = half(0.0f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int kk = 0; kk < 32; kk += 8) {
      simdgroup_half8x8 pa;
      simdgroup_load(pa, &sm.p_s[sg * 8][kk], 32);
      for (int j = 0; j < 16; ++j) {
        simdgroup_half8x8 vb;
        simdgroup_load(vb, &sm.kv_s[kk][j * 8], 128);
        simdgroup_multiply_accumulate(o_acc[j], pa, vb, o_acc[j]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (int r = 0; r < 8; ++r) {
    if (lane == 0) sm.alpha_m[sg][r * 8 + r] = (l_reg[r] > 0.0f) ? (1.0f / l_reg[r]) : 0.0f;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_float8x8 inv_diag;
  simdgroup_load(inv_diag, &sm.alpha_m[sg][0], 8);
  for (int blk = 0; blk < 4; ++blk) {
    for (int jj = 0; jj < 4; ++jj) {
      simdgroup_float8x8 o_norm;
      simdgroup_multiply(o_norm, inv_diag, o_acc[blk * 4 + jj]);
      simdgroup_store(o_norm, &sm.s_s[sg * 8][jj * 8], 32);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int r = 0; r < nq; ++r) {
      out[size_t(q0 + r) * p.out_ld + hq * 128 + blk * 32 + int(lane)] = f32_to_bf16(sm.s_s[sg * 8 + r][lane]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
}

kernel void attn_prefill_fa128_k(device const uint16_t* qkv [[buffer(0)]],
                                 device const uint16_t* q_gain [[buffer(1)]],
                                 device const uint64_t* rope [[buffer(2)]],
                                 device const int32_t* tok_pos [[buffer(3)]],
                                 device const int32_t* row_seq [[buffer(4)]],
                                 device const int32_t* block_table [[buffer(5)]],
                                 device const uint8_t* kv_pool [[buffer(6)]],
                                 device const half* k_scratch [[buffer(7)]],
                                 device const half* v_scratch [[buffer(8)]],
                                 device uint16_t* out [[buffer(9)]],
                                 device const float* pair_scales [[buffer(10)]],
                                 device const int32_t* sparse_tiles [[buffer(11)]],
                                 device const int32_t* sparse_counts [[buffer(12)]],
                                 constant AttnParams& p [[buffer(13)]],
                                 uint2 tid2 [[thread_position_in_threadgroup]],
                                 uint2 bid [[threadgroup_position_in_grid]]) {
  threadgroup FaShared<16, 128> sm;
  attn_prefill_fa_impl<16, 128>(qkv, q_gain, rope, tok_pos, row_seq, block_table, kv_pool,
                                k_scratch, v_scratch, out, pair_scales, sparse_tiles, sparse_counts, p, tid2.x, bid, sm);
}

kernel void attn_prefill_fa256_k(device const uint16_t* qkv [[buffer(0)]],
                                 device const uint16_t* q_gain [[buffer(1)]],
                                 device const uint64_t* rope [[buffer(2)]],
                                 device const int32_t* tok_pos [[buffer(3)]],
                                 device const int32_t* row_seq [[buffer(4)]],
                                 device const int32_t* block_table [[buffer(5)]],
                                 device const uint8_t* kv_pool [[buffer(6)]],
                                 device const half* k_scratch [[buffer(7)]],
                                 device const half* v_scratch [[buffer(8)]],
                                 device uint16_t* out [[buffer(9)]],
                                 device const float* pair_scales [[buffer(10)]],
                                 device const int32_t* sparse_tiles [[buffer(11)]],
                                 device const int32_t* sparse_counts [[buffer(12)]],
                                 constant AttnParams& p [[buffer(13)]],
                                 uint2 tid2 [[thread_position_in_threadgroup]],
                                 uint2 bid [[threadgroup_position_in_grid]]) {
  threadgroup FaShared<8, 256> sm;
  attn_prefill_fa_impl<8, 256>(qkv, q_gain, rope, tok_pos, row_seq, block_table, kv_pool,
                               k_scratch, v_scratch, out, pair_scales, sparse_tiles, sparse_counts, p, tid2.x, bid, sm);
}

// ---- Qwen4 Block-4 Sparse Attention (QSA) prefill indexer kernels (Metal) ----
struct QsaParams {
  int32_t tokens;
  int32_t qk_ld;
  int32_t max_blocks;
  int32_t n_heads;
  int32_t rot_dim;
  int32_t valid_blocks;
  int32_t has_q_gain;
  int32_t has_k_gain;
  int32_t max_seqs;
  float eps;
  float gain_bias;
  int32_t ring_size, kv_limit;
};

kernel void qsa_update_k_cache_k(device const uint16_t* qsa_qk [[buffer(0)]],
                                 device const uint16_t* k_gain [[buffer(1)]],
                                 device const uint64_t* rope [[buffer(2)]],
                                 device const int32_t* row_npast [[buffer(3)]],
                                 device const int32_t* row_seq [[buffer(4)]],
                                 device uint16_t* k_cache [[buffer(5)]],
                                 device float* k_ring [[buffer(6)]],
                                 device const int32_t* row_ntok [[buffer(7)]],
                                 device const int32_t* row_tok0 [[buffer(8)]],
                                 device const int32_t* cap [[buffer(9)]],
                                 constant QsaParams& p [[buffer(10)]],
                                 uint2 tid [[thread_position_in_threadgroup]],
                                 uint2 bid [[threadgroup_position_in_grid]]) {
  const int lane = int(tid.x);
  const int seq = row_seq[bid.y];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int npast = row_npast[bid.y], tok0 = row_tok0[bid.y], ntok = row_ntok[bid.y];
  const int limit = min(cap[seq], p.kv_limit);
  if (npast < 0 || tok0 < 0 || ntok <= 0 || tok0 > p.tokens - ntok || ntok > limit || npast > limit - ntok) return;
  const int end = npast + ntok;
  const int b_first = npast >> 2;
  const int b_last = (end - 1) >> 2;
  const int blk = b_first + int(bid.x);
  if (blk > b_last || blk >= p.max_blocks) return;
  if ((blk * 4 + 3) >= end) return;

  const int k_base = p.n_heads * 128;
  device float* ring_seq = k_ring + size_t(seq) * size_t(p.ring_size) * 128u;
  float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int s = 0; s < 4; ++s) {
    const int pos = blk * 4 + s;
    if (pos < npast) {
      device const float* rsrc = ring_seq + (pos & (p.ring_size - 1)) * 128;
      for (int j = 0; j < 4; ++j) sum[j] += rsrc[lane + j * 32];
    } else {
      device const uint16_t* ksrc = qsa_qk + size_t(tok0 + pos - npast) * size_t(p.qk_ld) + k_base;
      for (int j = 0; j < 4; ++j) sum[j] += bf16_to_f32(ksrc[lane + j * 32]);
    }
  }
  float v[4];
  float sq = 0.0f;
  for (int j = 0; j < 4; ++j) {
    v[j] = 0.25f * sum[j];
    sq += v[j] * v[j];
  }
  const float ss = simd_sum(sq);
  const float r = rsqrt(ss * (1.0f / 128.0f) + p.eps);
  for (int j = 0; j < 4; ++j) {
    const float g = p.has_k_gain ? (bf16_to_f32(k_gain[lane + j * 32]) + p.gain_bias) : 1.0f;
    v[j] = v[j] * r * g;
  }
  if (p.rot_dim == 64) {
    float cv, sv;
    rope_sincos(rope[lane], blk * 4, cv, sv);
    const float r0 = v[0] * cv - v[1] * sv;
    const float r1 = v[1] * cv + v[0] * sv;
    v[0] = r0;
    v[1] = r1;
  }
  device uint16_t* dst = k_cache + (size_t(seq) * size_t(p.max_blocks) + size_t(blk)) * 128u;
  for (int j = 0; j < 4; ++j) dst[lane + j * 32] = f32_to_bf16(v[j]);
}

kernel void qsa_save_k_ring_k(device const uint16_t* qsa_qk [[buffer(0)]],
                              device const int32_t* row_npast [[buffer(1)]],
                              device const int32_t* row_seq [[buffer(2)]],
                              device float* k_ring [[buffer(3)]],
                              device const int32_t* row_ntok [[buffer(4)]],
                              device const int32_t* row_tok0 [[buffer(5)]],
                              device const int32_t* cap [[buffer(6)]],
                              constant QsaParams& p [[buffer(7)]],
                              uint tid [[thread_position_in_threadgroup]],
                              uint row [[threadgroup_position_in_grid]]) {
  const int lane = int(tid);
  const int seq = row_seq[row];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int npast = row_npast[row], tok0 = row_tok0[row], ntok = row_ntok[row];
  const int limit = min(cap[seq], p.kv_limit);
  if (npast < 0 || tok0 < 0 || ntok <= 0 || tok0 > p.tokens - ntok || ntok > limit || npast > limit - ntok) return;
  const int end = npast + ntok;
  const int k_base = p.n_heads * 128;
  device float* ring_seq = k_ring + size_t(seq) * size_t(p.ring_size) * 128u;
  // Speculative verification may rewind into a completed block.
  const int first = p.ring_size == 4 ? (end & ~3) : end - p.ring_size;
  for (int pos = max(npast, first); pos < end; ++pos) {
    device const uint16_t* ksrc = qsa_qk + size_t(tok0 + pos - npast) * size_t(p.qk_ld) + k_base;
    device float* rdst = ring_seq + (pos & (p.ring_size - 1)) * 128;
    for (int j = 0; j < 4; ++j) rdst[lane + j * 32] = bf16_to_f32(ksrc[lane + j * 32]);
  }
}

// Per-Q-tile (kBr=8) exact top-64 K-tile (kBc=32 -> 2048 token budget) selector over block-4 key cache.
// Grid: (ceil(tokens / 8), 1), TG: 256 (8 SIMD groups of 32 lanes).
kernel void qsa_select_tiles_k(device const uint16_t* qsa_qk [[buffer(0)]],
                               device const uint16_t* q_gain [[buffer(1)]],
                               device const uint64_t* rope [[buffer(2)]],
                               device const int32_t* tok_pos [[buffer(3)]],
                               device const int32_t* row_seq [[buffer(4)]],
                               device const uint16_t* k_cache [[buffer(5)]],
                               device int32_t* sparse_tiles [[buffer(6)]],
                               device int32_t* sparse_counts [[buffer(7)]],
                               constant QsaParams& p [[buffer(8)]],
                               uint tid_u [[thread_position_in_threadgroup]],
                               uint bid_u [[threadgroup_position_in_grid]]) {
  constexpr int kBr = 8;
  constexpr int kBc = 32;
  constexpr int kSel = 64;
  constexpr int kN = 128;
  constexpr int kMRep = 4;
  constexpr int kBlocksPerTile = kBc / 4;
  constexpr int kSinkTiles = 64 / kBc;

  const int tid = int(tid_u);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tile = int(bid_u);

  const int seq = row_seq[0];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int npast = tok_pos[0];
  const int end = npast + p.tokens;
  const int t0 = tile * kBr;
  const int p0 = npast + t0;
  const int nt = min(kBr, end - p0);
  if (nt <= 0) return;
  const int ke = min(end, p0 + nt);
  const int num_ktiles = (ke + kBc - 1) / kBc;

  device int32_t* out_tiles = sparse_tiles + size_t(tile) * size_t(kSel);
  if (num_ktiles <= kSel) {
    if (tid < num_ktiles) out_tiles[tid] = tid;
    if (tid == 0) sparse_counts[tile] = num_ktiles;
    return;
  }

  threadgroup float q_sum[kMRep][128];
  threadgroup float top_sc[kN];
  threadgroup int32_t top_id[kN];

  if (warp < kMRep) {
    const int r_off = min(((warp * 2 + 1) * kBr) / (2 * kMRep), nt - 1);
    const int rpos = p0 + r_off;
    device const uint16_t* qrow = qsa_qk + size_t(t0 + r_off) * size_t(p.qk_ld);
    float qacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float cv = 1.0f, sv = 0.0f;
    if (p.rot_dim == 64) rope_sincos(rope[lane], rpos, cv, sv);
    for (int h = 0; h < 4; ++h) {
      device const uint16_t* qh = qrow + h * 128;
      float v[4];
      float sq = 0.0f;
      for (int j = 0; j < 4; ++j) {
        v[j] = bf16_to_f32(qh[lane + j * 32]);
        sq += v[j] * v[j];
      }
      const float ss = simd_sum(sq);
      const float r = rsqrt(ss * (1.0f / 128.0f) + p.eps);
      for (int j = 0; j < 4; ++j) {
        const float g = p.has_q_gain ? (bf16_to_f32(q_gain[lane + j * 32]) + p.gain_bias) : 1.0f;
        v[j] = v[j] * r * g;
      }
      if (p.rot_dim == 64) {
        const float r0 = v[0] * cv - v[1] * sv;
        const float r1 = v[1] * cv + v[0] * sv;
        v[0] = r0;
        v[1] = r1;
      }
      for (int j = 0; j < 4; ++j) qacc[j] += v[j];
    }
    for (int j = 0; j < 4; ++j) q_sum[warp][lane + j * 32] = qacc[j];
  }
  if (tid < kSel) {
    top_sc[tid] = -INFINITY;
    top_id[tid] = -1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int n_completed_blocks = min(end >> 2, p.max_blocks);
  const int valid_lim = (p.valid_blocks >= 0) ? min(p.valid_blocks, n_completed_blocks) : n_completed_blocks;
  device const uint16_t* k_cache_seq = k_cache + size_t(seq) * size_t(p.max_blocks) * 128u;

  for (int base = 0; base < num_ktiles; base += kSel) {
    for (int i = warp; i < kSel; i += 8) {
      const int kt = base + i;
      if (kt >= num_ktiles) {
        if (lane == 0) {
          top_sc[kSel + i] = -INFINITY;
          top_id[kSel + i] = -1;
        }
      } else {
        const bool is_forced = (kt < kSinkTiles) || ((kt + 1) * kBc > p0 - 256) || ((kt + 1) * kBlocksPerTile > valid_lim);
        if (is_forced) {
          if (lane == 0) {
            top_sc[kSel + i] = 1e30f;
            top_id[kSel + i] = kt;
          }
        } else {
          float best = -INFINITY;
          for (int sb = 0; sb < kBlocksPerTile; ++sb) {
            const int blk = kt * kBlocksPerTile + sb;
            if (blk >= valid_lim) break;
            device const uint16_t* kb = k_cache_seq + size_t(blk) * 128u;
            const float k0 = bf16_to_f32(kb[lane]);
            const float k1 = bf16_to_f32(kb[lane + 32]);
            const float k2 = bf16_to_f32(kb[lane + 64]);
            const float k3 = bf16_to_f32(kb[lane + 96]);
            for (int m = 0; m < kMRep; ++m) {
              threadgroup const float* qp = q_sum[m];
              const float partial = fma(k0, qp[lane], fma(k1, qp[lane + 32], fma(k2, qp[lane + 64], k3 * qp[lane + 96])));
              const float sc = simd_sum(partial);
              best = max(best, sc);
            }
          }
          if (lane == 0) {
            top_sc[kSel + i] = best;
            top_id[kSel + i] = kt;
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Bitonic sort top_sc[0..kN-1] descending by score
    for (int size = 2; size <= kN; size <<= 1) {
      for (int stride = size >> 1; stride > 0; stride >>= 1) {
        if (tid < kN) {
          const int ixj = tid ^ stride;
          if (ixj > tid) {
            const bool asc = ((tid & size) == 0);
            const bool a_before_b = (top_sc[tid] > top_sc[ixj]) ||
                                    (top_sc[tid] == top_sc[ixj] && (top_id[ixj] < 0 || (top_id[tid] >= 0 && top_id[tid] < top_id[ixj])));
            if (asc ? !a_before_b : a_before_b) {
              const float tsc = top_sc[tid]; top_sc[tid] = top_sc[ixj]; top_sc[ixj] = tsc;
              const int32_t tidv = top_id[tid]; top_id[tid] = top_id[ixj]; top_id[ixj] = tidv;
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

  // Sort selected kSel tile IDs ascending for monotonic KV access
  for (int size = 2; size <= kSel; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      if (tid < kSel) {
        const int ixj = tid ^ stride;
        if (ixj > tid) {
          const bool asc = ((tid & size) == 0);
          bool a_before_b;
          if (top_id[tid] < 0) a_before_b = false;
          else if (top_id[ixj] < 0) a_before_b = true;
          else a_before_b = (top_id[tid] < top_id[ixj]);
          if (asc ? !a_before_b : a_before_b) {
            const float tsc = top_sc[tid]; top_sc[tid] = top_sc[ixj]; top_sc[ixj] = tsc;
            const int32_t tidv = top_id[tid]; top_id[tid] = top_id[ixj]; top_id[ixj] = tidv;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  if (tid < kSel && top_id[tid] >= 0) out_tiles[tid] = top_id[tid];
  if (tid == 0) sparse_counts[tile] = kSel;
}

// ---- Gated DeltaNet (GDN) ----
inline void load_bf16x8(uint4 v, thread float* dst) {
  dst[0] = as_type<float>(v.x << 16);
  dst[1] = as_type<float>(v.x & 0xffff0000u);
  dst[2] = as_type<float>(v.y << 16);
  dst[3] = as_type<float>(v.y & 0xffff0000u);
  dst[4] = as_type<float>(v.z << 16);
  dst[5] = as_type<float>(v.z & 0xffff0000u);
  dst[6] = as_type<float>(v.w << 16);
  dst[7] = as_type<float>(v.w & 0xffff0000u);
}

inline uint32_t pack_bf16x2(float a, float b) {
  return uint32_t(f32_to_bf16(a)) | (uint32_t(f32_to_bf16(b)) << 16);
}

inline uint4 pack_bf16x8(thread const float* s) {
  return uint4(pack_bf16x2(s[0], s[1]), pack_bf16x2(s[2], s[3]),
               pack_bf16x2(s[4], s[5]), pack_bf16x2(s[6], s[7]));
}

struct GdnParams {
  int32_t max_seqs;
  int32_t rows;
  uint64_t fixed_stride;
  uint64_t conv_offset;
  uint64_t ssm_offset;
  uint64_t save_step_stride;
  int32_t has_save;
  int32_t save_max_steps;
  int32_t has_a_log_f32;
  int32_t has_dt_bias_f32;
  int32_t has_norm_f32;
  int32_t qkv_ld;
  int32_t z_ld;
  int32_t a_ld;
  int32_t b_ld;
  int32_t out_ld;
  int32_t k_heads;
  int32_t v_heads;
  int32_t head_dim;
  int32_t qkv_dim;
  float rms_eps;
  int32_t total_tokens;
  int32_t chunk_len;
  int32_t nchunks;
  int32_t gate_sigmoid;
};

// Keys come directly from BF16 qkv. Delta is computed in FP32 and must
// retain that precision until the accepted prefix has been replayed.
struct alignas(16) GdnReplayRecord {
  uint16_t key[128];
  float delta[128];
  float decay;
};
static_assert(sizeof(GdnReplayRecord) == 784, "unexpected GDN replay record size");

inline float gdn_gate_act(float z, int32_t gate_sigmoid) {
  return gate_sigmoid ? (1.0f / (1.0f + exp(-z))) : silu_f(z);
}

kernel void gdn_conv1d_silu_k(device const int32_t* row_seq [[buffer(0)]],
                              device const int32_t* row_ntok [[buffer(1)]],
                              device const int32_t* row_tok0 [[buffer(2)]],
                              device uint8_t* fixed_base [[buffer(3)]],
                              device uint8_t* save_steps [[buffer(4)]],
                              device const uint16_t* conv_weight [[buffer(5)]],
                              device uint16_t* qkv [[buffer(6)]],
                              constant GdnParams& p [[buffer(7)]],
                              uint2 gid [[thread_position_in_grid]]) {
  const int c = int(gid.x);
  const int row = int(gid.y);
  if (c >= p.qkv_dim || row >= p.rows) return;
  const int seq = row_seq[row];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int ntok = row_ntok[row];
  if (ntok <= 0) return;
  const int tok0 = row_tok0[row];

  device uint16_t* state = reinterpret_cast<device uint16_t*>(fixed_base + size_t(seq) * p.fixed_stride + p.conv_offset);
  device const uint16_t* w = conv_weight + size_t(c) * 4;
  const float w0 = bf16_to_f32(w[0]);
  const float w1 = bf16_to_f32(w[1]);
  const float w2 = bf16_to_f32(w[2]);
  const float w3 = bf16_to_f32(w[3]);

  float s0 = bf16_to_f32(state[0 * p.qkv_dim + c]);
  float s1 = bf16_to_f32(state[1 * p.qkv_dim + c]);
  float s2 = bf16_to_f32(state[2 * p.qkv_dim + c]);

  for (int t = 0; t < ntok; ++t) {
    device uint16_t* dst = qkv + size_t(tok0 + t) * p.qkv_ld + c;
    const float x = bf16_to_f32(*dst);
    const float y = fma(w0, s0, fma(w1, s1, fma(w2, s2, w3 * x)));
    *dst = f32_to_bf16(silu_f(y));
    s0 = s1;
    s1 = s2;
    s2 = x;
    if (p.has_save && t < p.save_max_steps) {
      device uint16_t* ckpt = reinterpret_cast<device uint16_t*>(
          save_steps + size_t(row * p.save_max_steps + t) * p.save_step_stride + p.conv_offset);
      ckpt[0 * p.qkv_dim + c] = f32_to_bf16(s0);
      ckpt[1 * p.qkv_dim + c] = f32_to_bf16(s1);
      ckpt[2 * p.qkv_dim + c] = f32_to_bf16(s2);
    }
  }
  state[0 * p.qkv_dim + c] = f32_to_bf16(s0);
  state[1 * p.qkv_dim + c] = f32_to_bf16(s1);
  state[2 * p.qkv_dim + c] = f32_to_bf16(s2);
}

inline void unpack_bf16x4(uint2 v, thread float& a0, thread float& a1, thread float& a2, thread float& a3) {
  a0 = as_type<float>(v.x << 16);
  a1 = as_type<float>(v.x & 0xffff0000u);
  a2 = as_type<float>(v.y << 16);
  a3 = as_type<float>(v.y & 0xffff0000u);
}

inline float gdn_conv4_silu_f(uint2 w_packed, float s0, float s1, float s2, float x) {
  const float w0 = as_type<float>(w_packed.x << 16);
  const float w1 = as_type<float>(w_packed.x & 0xffff0000u);
  const float w2 = as_type<float>(w_packed.y << 16);
  const float w3 = as_type<float>(w_packed.y & 0xffff0000u);
  return silu_f(fma(w0, s0, fma(w1, s1, fma(w2, s2, w3 * x))));
}

// Fused conv1d + SiLU + Q/K L2-norm for decode batches (1 token per row, no save_steps).
// 1 SIMD group (32 threads) per 128-dim head, 4 consecutive channels per lane, zero TG memory/barriers.
// Grid: (qkv_dim / 128, rows), TG: 32.
kernel void gdn_conv_qk_decode_k(device const int32_t* row_seq [[buffer(0)]],
                                 device const int32_t* row_ntok [[buffer(1)]],
                                 device const int32_t* row_tok0 [[buffer(2)]],
                                 device uint8_t* fixed_base [[buffer(3)]],
                                 device uint8_t* save_steps [[buffer(4)]],
                                 device const uint16_t* conv_weight [[buffer(5)]],
                                 device uint16_t* qkv [[buffer(6)]],
                                 constant GdnParams& p [[buffer(7)]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint2 bid [[threadgroup_position_in_grid]]) {
  (void)save_steps;
  const int head = int(bid.x);
  const int row = int(bid.y);
  if (row >= p.rows) return;
  const int c0 = head * 128 + int(tid) * 4;
  if (c0 >= p.qkv_dim) return;

  const int seq = row_seq[row];
  const bool active = (seq >= 0 && seq < p.max_seqs && row_ntok[row] == 1 && row_tok0[row] == row);

  device uint2* qkv_p = reinterpret_cast<device uint2*>(qkv + size_t(row) * p.qkv_ld + c0);
  const uint2 raw_x = *qkv_p;
  uint2 out_v = raw_x;

  if (active) {
    device uint16_t* state =
        reinterpret_cast<device uint16_t*>(fixed_base + size_t(seq) * p.fixed_stride + p.conv_offset);
    device uint2* st0_p = reinterpret_cast<device uint2*>(state + 0 * p.qkv_dim + c0);
    device uint2* st1_p = reinterpret_cast<device uint2*>(state + 1 * p.qkv_dim + c0);
    device uint2* st2_p = reinterpret_cast<device uint2*>(state + 2 * p.qkv_dim + c0);
    const uint2 raw_s0 = *st0_p;
    const uint2 raw_s1 = *st1_p;
    const uint2 raw_s2 = *st2_p;

    float s0_0, s0_1, s0_2, s0_3;
    float s1_0, s1_1, s1_2, s1_3;
    float s2_0, s2_1, s2_2, s2_3;
    float x0, x1, x2, x3;
    unpack_bf16x4(raw_s0, s0_0, s0_1, s0_2, s0_3);
    unpack_bf16x4(raw_s1, s1_0, s1_1, s1_2, s1_3);
    unpack_bf16x4(raw_s2, s2_0, s2_1, s2_2, s2_3);
    unpack_bf16x4(raw_x, x0, x1, x2, x3);

    device const uint2* w_base = reinterpret_cast<device const uint2*>(conv_weight) + size_t(c0);
    const float y0 = gdn_conv4_silu_f(w_base[0], s0_0, s1_0, s2_0, x0);
    const float y1 = gdn_conv4_silu_f(w_base[1], s0_1, s1_1, s2_1, x1);
    const float y2 = gdn_conv4_silu_f(w_base[2], s0_2, s1_2, s2_2, x2);
    const float y3 = gdn_conv4_silu_f(w_base[3], s0_3, s1_3, s2_3, x3);
    out_v = uint2(pack_bf16x2(y0, y1), pack_bf16x2(y2, y3));

    *st0_p = raw_s1;
    *st1_p = raw_s2;
    *st2_p = raw_x;
  }

  if (head < 2 * p.k_heads) {
    float q0, q1, q2, q3;
    unpack_bf16x4(out_v, q0, q1, q2, q3);
    const float inv = rsqrt(simd_sum(fma(q0, q0, fma(q1, q1, fma(q2, q2, q3 * q3)))) + 1e-6f);
    const float scale = (head < p.k_heads) ? (inv * 0.08838834764831845f) : inv;
    *qkv_p = uint2(pack_bf16x2(q0 * scale, q1 * scale), pack_bf16x2(q2 * scale, q3 * scale));
  } else if (active) {
    *qkv_p = out_v;
  }
}

// Fused conv1d + SiLU + Q/K L2-norm for single-row verification / short prefill (1 <= T <= 4,
// with optional save_steps checkpoints). Preserves exact BF16 boundary before L2-norm.
// Grid: (qkv_dim / 128, 1), TG: 32.
kernel void gdn_conv_qk_verify_k(device const int32_t* row_seq [[buffer(0)]],
                                 device const int32_t* row_ntok [[buffer(1)]],
                                 device const int32_t* row_tok0 [[buffer(2)]],
                                 device uint8_t* fixed_base [[buffer(3)]],
                                 device uint8_t* save_steps [[buffer(4)]],
                                 device const uint16_t* conv_weight [[buffer(5)]],
                                 device uint16_t* qkv [[buffer(6)]],
                                 constant GdnParams& p [[buffer(7)]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint2 bid [[threadgroup_position_in_grid]]) {
  const int head = int(bid.x);
  const int c0 = head * 128 + int(tid) * 4;
  if (c0 >= p.qkv_dim) return;

  const int seq = row_seq[0];
  const int ntok = (seq < 0 || seq >= p.max_seqs) ? 0 : row_ntok[0];
  const int tok0 = row_tok0[0];
  if (tok0 < 0 || ntok < 0 || tok0 + ntok > p.total_tokens) return;

  device uint16_t* state = nullptr;
  uint2 raw_s0(0u, 0u), raw_s1(0u, 0u), raw_s2(0u, 0u);
  float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
  float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
  float s2_0 = 0.0f, s2_1 = 0.0f, s2_2 = 0.0f, s2_3 = 0.0f;
  uint2 wp0(0u, 0u), wp1(0u, 0u), wp2(0u, 0u), wp3(0u, 0u);

  if (ntok > 0) {
    state = reinterpret_cast<device uint16_t*>(fixed_base + size_t(seq) * p.fixed_stride + p.conv_offset);
    raw_s0 = *reinterpret_cast<device const uint2*>(state + 0 * p.qkv_dim + c0);
    raw_s1 = *reinterpret_cast<device const uint2*>(state + 1 * p.qkv_dim + c0);
    raw_s2 = *reinterpret_cast<device const uint2*>(state + 2 * p.qkv_dim + c0);
    unpack_bf16x4(raw_s0, s0_0, s0_1, s0_2, s0_3);
    unpack_bf16x4(raw_s1, s1_0, s1_1, s1_2, s1_3);
    unpack_bf16x4(raw_s2, s2_0, s2_1, s2_2, s2_3);
    device const uint2* w_base = reinterpret_cast<device const uint2*>(conv_weight) + size_t(c0);
    wp0 = w_base[0];
    wp1 = w_base[1];
    wp2 = w_base[2];
    wp3 = w_base[3];
  }

  for (int t = 0; t < p.total_tokens; ++t) {
    device uint2* qkv_p = reinterpret_cast<device uint2*>(qkv + size_t(t) * p.qkv_ld + c0);
    const uint2 raw_x = *qkv_p;
    uint2 out_v = raw_x;
    const int step = t - tok0;
    const bool live = (ntok > 0 && step >= 0 && step < ntok);

    if (live) {
      float x0, x1, x2, x3;
      unpack_bf16x4(raw_x, x0, x1, x2, x3);
      const float y0 = gdn_conv4_silu_f(wp0, s0_0, s1_0, s2_0, x0);
      const float y1 = gdn_conv4_silu_f(wp1, s0_1, s1_1, s2_1, x1);
      const float y2 = gdn_conv4_silu_f(wp2, s0_2, s1_2, s2_2, x2);
      const float y3 = gdn_conv4_silu_f(wp3, s0_3, s1_3, s2_3, x3);
      out_v = uint2(pack_bf16x2(y0, y1), pack_bf16x2(y2, y3));

      raw_s0 = raw_s1;
      raw_s1 = raw_s2;
      raw_s2 = raw_x;
      s0_0 = s1_0; s0_1 = s1_1; s0_2 = s1_2; s0_3 = s1_3;
      s1_0 = s2_0; s1_1 = s2_1; s1_2 = s2_2; s1_3 = s2_3;
      s2_0 = x0;   s2_1 = x1;   s2_2 = x2;   s2_3 = x3;

      if (p.has_save && step < p.save_max_steps) {
        device uint16_t* ckpt = reinterpret_cast<device uint16_t*>(
            save_steps + size_t(step) * p.save_step_stride + p.conv_offset);
        *reinterpret_cast<device uint2*>(ckpt + 0 * p.qkv_dim + c0) = raw_s0;
        *reinterpret_cast<device uint2*>(ckpt + 1 * p.qkv_dim + c0) = raw_s1;
        *reinterpret_cast<device uint2*>(ckpt + 2 * p.qkv_dim + c0) = raw_s2;
      }
    }

    if (head < 2 * p.k_heads) {
      float q0, q1, q2, q3;
      unpack_bf16x4(out_v, q0, q1, q2, q3);
      const float inv = rsqrt(simd_sum(fma(q0, q0, fma(q1, q1, fma(q2, q2, q3 * q3)))) + 1e-6f);
      const float scale = (head < p.k_heads) ? (inv * 0.08838834764831845f) : inv;
      *qkv_p = uint2(pack_bf16x2(q0 * scale, q1 * scale), pack_bf16x2(q2 * scale, q3 * scale));
    } else if (live) {
      *qkv_p = out_v;
    }
  }

  if (ntok > 0) {
    *reinterpret_cast<device uint2*>(state + 0 * p.qkv_dim + c0) = raw_s0;
    *reinterpret_cast<device uint2*>(state + 1 * p.qkv_dim + c0) = raw_s1;
    *reinterpret_cast<device uint2*>(state + 2 * p.qkv_dim + c0) = raw_s2;
  }
}

// Zero-copy parallel prefill conv1d: pass 1 saves 3-token halos per chunk + updates conv state.
kernel void gdn_conv1d_save_halo_k(device const int32_t* row_seq [[buffer(0)]],
                                   device const int32_t* row_ntok [[buffer(1)]],
                                   device const int32_t* row_tok0 [[buffer(2)]],
                                   device uint8_t* fixed_base [[buffer(3)]],
                                   device const uint16_t* qkv [[buffer(4)]],
                                   device uint16_t* halo [[buffer(5)]],
                                   constant GdnParams& p [[buffer(6)]],
                                   uint2 gid [[thread_position_in_grid]]) {
  const int c = int(gid.x);
  const int ch = int(gid.y);
  if (c >= p.qkv_dim || ch >= p.nchunks) return;
  const int seq = row_seq[0];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int ntok = row_ntok[0];
  if (ntok <= 0) return;
  const int tok0 = row_tok0[0];
  device uint16_t* state = reinterpret_cast<device uint16_t*>(fixed_base + size_t(seq) * p.fixed_stride + p.conv_offset);
  const int t_start = ch * p.chunk_len;
  device uint16_t* h = halo + size_t(ch) * 3u * size_t(p.qkv_dim);
  if (t_start < ntok) {
    for (int k = 0; k < 3; ++k) {
      const int idx = t_start - 3 + k;
      h[k * p.qkv_dim + c] = (idx < 0) ? state[(3 + idx) * p.qkv_dim + c]
                                       : qkv[size_t(tok0 + idx) * p.qkv_ld + c];
    }
  }
  if (ch == p.nchunks - 1) {
    uint16_t ns[3];
    for (int k = 0; k < 3; ++k) {
      const int idx = ntok - 3 + k;
      ns[k] = (idx < 0) ? state[(3 + idx) * p.qkv_dim + c] : qkv[size_t(tok0 + idx) * p.qkv_ld + c];
    }
    state[0 * p.qkv_dim + c] = ns[0];
    state[1 * p.qkv_dim + c] = ns[1];
    state[2 * p.qkv_dim + c] = ns[2];
  }
}

// Pass 2: reverse-walk in-place conv1d + SiLU per chunk with zero full-buffer copy.
kernel void gdn_conv1d_silu_prefill_rev_k(device const int32_t* row_seq [[buffer(0)]],
                                          device const int32_t* row_ntok [[buffer(1)]],
                                          device const int32_t* row_tok0 [[buffer(2)]],
                                          device const uint16_t* conv_weight [[buffer(3)]],
                                          device uint16_t* qkv [[buffer(4)]],
                                          device const uint16_t* halo [[buffer(5)]],
                                          constant GdnParams& p [[buffer(6)]],
                                          uint2 gid [[thread_position_in_grid]]) {
  const int c = int(gid.x);
  const int ch = int(gid.y);
  if (c >= p.qkv_dim || ch >= p.nchunks) return;
  const int seq = row_seq[0];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int ntok = row_ntok[0];
  const int t_start = ch * p.chunk_len;
  if (t_start >= ntok) return;
  const int t_end = min(ntok, t_start + p.chunk_len);
  const int tok0 = row_tok0[0];

  device const uint16_t* w = conv_weight + size_t(c) * 4;
  const float w0 = bf16_to_f32(w[0]);
  const float w1 = bf16_to_f32(w[1]);
  const float w2 = bf16_to_f32(w[2]);
  const float w3 = bf16_to_f32(w[3]);
  device const uint16_t* h = halo + size_t(ch) * 3u * size_t(p.qkv_dim);
  const float h0 = bf16_to_f32(h[0 * p.qkv_dim + c]);
  const float h1 = bf16_to_f32(h[1 * p.qkv_dim + c]);
  const float h2 = bf16_to_f32(h[2 * p.qkv_dim + c]);

  auto load_in = [&](int t) -> float {
    if (t >= t_start) return bf16_to_f32(qkv[size_t(tok0 + t) * p.qkv_ld + c]);
    const int k = t - (t_start - 3);
    return (k == 0) ? h0 : ((k == 1) ? h1 : h2);
  };

  float x3 = load_in(t_end - 1);
  float x2 = load_in(t_end - 2);
  float x1 = load_in(t_end - 3);
  for (int t = t_end - 1; t >= t_start; --t) {
    const float x0 = load_in(t - 3);
    const float y = fma(w0, x0, fma(w1, x1, fma(w2, x2, w3 * x3)));
    qkv[size_t(tok0 + t) * p.qkv_ld + c] = f32_to_bf16(silu_f(y));
    x3 = x2;
    x2 = x1;
    x1 = x0;
  }
}

// 1-simdgroup vectorized Q/K L2-norm in-place (zero barriers). Grid: div_up(k_heads * tokens, 4), TG: 128.
kernel void gdn_qk_l2norm_k(device uint16_t* qkv [[buffer(0)]],
                            constant GdnParams& p [[buffer(1)]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint bid [[threadgroup_position_in_grid]]) {
  constexpr int D = 128;
  const int warp = int(tid >> 5);
  const int lane = int(tid & 31u);
  const int item = int(bid) * 4 + warp;
  if (item >= p.k_heads * p.total_tokens) return;
  const int ti = item / p.k_heads;
  const int hk = item - ti * p.k_heads;
  const int d4 = lane * 4;
  device uint16_t* qp = qkv + size_t(ti) * p.qkv_ld + hk * D + d4;
  device uint16_t* kp = qkv + size_t(ti) * p.qkv_ld + (p.k_heads + hk) * D + d4;
  const uint2 qv = *reinterpret_cast<device const uint2*>(qp);
  const uint2 kv = *reinterpret_cast<device const uint2*>(kp);
  const float q0 = as_type<float>(qv.x << 16), q1 = as_type<float>(qv.x & 0xffff0000u);
  const float q2 = as_type<float>(qv.y << 16), q3 = as_type<float>(qv.y & 0xffff0000u);
  const float k0 = as_type<float>(kv.x << 16), k1 = as_type<float>(kv.x & 0xffff0000u);
  const float k2 = as_type<float>(kv.y << 16), k3 = as_type<float>(kv.y & 0xffff0000u);
  const float q_inv = rsqrt(simd_sum(fma(q0, q0, fma(q1, q1, fma(q2, q2, q3 * q3)))) + 1e-6f) * 0.08838834764831845f;
  const float k_inv = rsqrt(simd_sum(fma(k0, k0, fma(k1, k1, fma(k2, k2, k3 * k3)))) + 1e-6f);
  *reinterpret_cast<device uint2*>(qp) = uint2(pack_bf16x2(q0 * q_inv, q1 * q_inv), pack_bf16x2(q2 * q_inv, q3 * q_inv));
  *reinterpret_cast<device uint2*>(kp) = uint2(pack_bf16x2(k0 * k_inv, k1 * k_inv), pack_bf16x2(k2 * k_inv, k3 * k_inv));
}

// 1-simdgroup vectorized gated RMSNorm in-place (zero barriers). Grid: div_up(v_heads * tokens, 4), TG: 128.
kernel void gdn_out_norm_gate_k(device const uint8_t* norm_w [[buffer(0)]],
                                device const uint16_t* z [[buffer(1)]],
                                device uint16_t* out [[buffer(2)]],
                                constant GdnParams& p [[buffer(3)]],
                                uint tid [[thread_position_in_threadgroup]],
                                uint bid [[threadgroup_position_in_grid]]) {
  constexpr int D = 128;
  const int warp = int(tid >> 5);
  const int lane = int(tid & 31u);
  const int item = int(bid) * 4 + warp;
  if (item >= p.v_heads * p.total_tokens) return;
  const int ti = item / p.v_heads;
  const int hv = item - ti * p.v_heads;
  const int d4 = lane * 4;
  device uint16_t* op = out + size_t(ti) * p.out_ld + hv * D + d4;
  device const uint16_t* zp = z + size_t(ti) * p.z_ld + hv * D + d4;
  const uint2 yv = *reinterpret_cast<device const uint2*>(op);
  const uint2 zv = *reinterpret_cast<device const uint2*>(zp);
  const float y0 = as_type<float>(yv.x << 16), y1 = as_type<float>(yv.x & 0xffff0000u);
  const float y2 = as_type<float>(yv.y << 16), y3 = as_type<float>(yv.y & 0xffff0000u);
  const float z0 = as_type<float>(zv.x << 16), z1 = as_type<float>(zv.x & 0xffff0000u);
  const float z2 = as_type<float>(zv.y << 16), z3 = as_type<float>(zv.y & 0xffff0000u);
  const float y_tot = simd_sum(fma(y0, y0, fma(y1, y1, fma(y2, y2, y3 * y3))));
  const float y_inv = rsqrt(y_tot * (1.0f / float(D)) + p.rms_eps);
  float w0, w1, w2, w3;
  if (p.has_norm_f32) {
    const float4 wf = *reinterpret_cast<device const float4*>(reinterpret_cast<device const float*>(norm_w) + d4);
    w0 = wf.x; w1 = wf.y; w2 = wf.z; w3 = wf.w;
  } else {
    const uint2 wb = *reinterpret_cast<device const uint2*>(reinterpret_cast<device const uint16_t*>(norm_w) + d4);
    w0 = as_type<float>(wb.x << 16); w1 = as_type<float>(wb.x & 0xffff0000u);
    w2 = as_type<float>(wb.y << 16); w3 = as_type<float>(wb.y & 0xffff0000u);
  }
  *reinterpret_cast<device uint2*>(op) =
      uint2(pack_bf16x2((y0 * y_inv * w0) * gdn_gate_act(z0, p.gate_sigmoid),
                        (y1 * y_inv * w1) * gdn_gate_act(z1, p.gate_sigmoid)),
            pack_bf16x2((y2 * y_inv * w2) * gdn_gate_act(z2, p.gate_sigmoid),
                        (y3 * y_inv * w3) * gdn_gate_act(z3, p.gate_sigmoid)));
}

// Chunked zero-barrier recurrence templated on kDvSplit (4 or 8) for decode, prefill & batched MTP verify.
// Uses <= 128 threads/TG (always within Apple Silicon maxTotalThreadsPerThreadgroup) with S[32] in registers.
template <int kDvSplit, int kChunk>
inline void gdn_recurrence_prefill_impl(device const int32_t* row_seq,
                                        device const int32_t* row_ntok,
                                        device const int32_t* row_tok0,
                                        device uint8_t* fixed_base,
                                        device uint8_t* save_steps,
                                        device const uint8_t* a_log,
                                        device const uint8_t* dt_bias,
                                        device const uint16_t* qkv,
                                        device const uint16_t* a_in,
                                        device const uint16_t* b_in,
                                        device uint16_t* out,
                                        constant GdnParams& p,
                                        uint tid,
                                        uint2 bid,
                                        threadgroup float (*q_c)[128],
                                        threadgroup float (*k_c)[128],
                                        threadgroup float* dec_c,
                                        threadgroup float* bet_c) {
  constexpr int D = 128;
  constexpr int kThreads = 512 / kDvSplit;
  constexpr int kDvPerBlk = D / kDvSplit;
  const int bx = int(bid.x);
  const int hv = bx / kDvSplit;
  const int dv_blk = bx % kDvSplit;
  const int row = int(bid.y);
  if (hv >= p.v_heads || row >= p.rows) return;
  const int seq = row_seq[row];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int ntok = row_ntok[row];
  if (ntok <= 0) return;
  const int tok0 = row_tok0[row];

  const int tid_512 = dv_blk * kThreads + int(tid);
  const int dv = dv_blk * kDvPerBlk + int(tid >> 2);
  const int sub = int(tid & 3u);
  const int dk0 = sub * 32;
  const int hk = hv * p.k_heads / p.v_heads;
  const int q_off = hk * D;
  const int k_off = (p.k_heads + hk) * D;
  const int v_off = (2 * p.k_heads + hv) * D;

  const float alog = p.has_a_log_f32 ? reinterpret_cast<device const float*>(a_log)[hv]
                                     : bf16_to_f32(reinterpret_cast<device const uint16_t*>(a_log)[hv]);
  const float dtb = p.has_dt_bias_f32 ? reinterpret_cast<device const float*>(dt_bias)[hv]
                                      : bf16_to_f32(reinterpret_cast<device const uint16_t*>(dt_bias)[hv]);
  const float neg_exp_a = -exp(alog);

  device uint4* s_v4 = reinterpret_cast<device uint4*>(fixed_base + size_t(seq) * p.fixed_stride + p.ssm_offset) +
                       size_t(hv) * (D * D / 8);
  float S[32];
  for (int g = 0; g < 4; ++g) load_bf16x8(s_v4[g * 512 + tid_512], &S[g * 8]);

  for (int t0 = 0; t0 < ntok; t0 += kChunk) {
    const int nc = (t0 + kChunk <= ntok) ? kChunk : (ntok - t0);
    for (int idx = int(tid); idx < nc * D; idx += kThreads) {
      const int c = idx >> 7;
      const int d = idx & 127;
      device const uint16_t* qkv_t = qkv + size_t(tok0 + t0 + c) * p.qkv_ld;
      q_c[c][d] = bf16_to_f32(qkv_t[q_off + d]);
      k_c[c][d] = bf16_to_f32(qkv_t[k_off + d]);
    }
    if (int(tid) < nc) {
      const size_t ti = size_t(tok0 + t0 + int(tid));
      dec_c[tid] = exp(neg_exp_a * softplus_f(bf16_to_f32(a_in[ti * p.a_ld + hv]) + dtb));
      bet_c[tid] = 1.0f / (1.0f + exp(-bf16_to_f32(b_in[ti * p.b_ld + hv])));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int c = 0; c < nc; ++c) {
      const size_t ti = size_t(tok0 + t0 + c);
      const float vv = bf16_to_f32(qkv[ti * p.qkv_ld + v_off + dv]);
      const float decay = dec_c[c];
      const float beta = bet_c[c];
      threadgroup const float* ks = k_c[c] + dk0;
      threadgroup const float* qs = q_c[c] + dk0;

      float v_pred = 0.0f;
      for (int i = 0; i < 32; ++i) {
        S[i] *= decay;
        v_pred = fma(S[i], ks[i], v_pred);
      }
      v_pred += simd_shuffle_xor(v_pred, 1);
      v_pred += simd_shuffle_xor(v_pred, 2);

      const float delta = (vv - v_pred) * beta;
      float y_val = 0.0f;
      for (int i = 0; i < 32; ++i) {
        S[i] = fma(ks[i], delta, S[i]);
        y_val = fma(S[i], qs[i], y_val);
      }
      y_val += simd_shuffle_xor(y_val, 1);
      y_val += simd_shuffle_xor(y_val, 2);

      if (sub == 0) {
        out[ti * p.out_ld + hv * D + dv] = f32_to_bf16(y_val);
        const int t = t0 + c;
        if (p.has_save && t <= p.save_max_steps) {
          device GdnReplayRecord* records = reinterpret_cast<device GdnReplayRecord*>(
              save_steps + size_t(row * p.save_max_steps) * p.save_step_stride + p.ssm_offset);
          device GdnReplayRecord& rec = records[size_t(hv) * (p.save_max_steps + 1) + t];
          rec.key[dv] = f32_to_bf16(k_c[c][dv]);
          rec.delta[dv] = delta;
          if (dv == 0) rec.decay = decay;
        }
      }
    }
    if (t0 + kChunk < ntok) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (!p.has_save) {
    for (int g = 0; g < 4; ++g) s_v4[g * 512 + tid_512] = pack_bf16x8(&S[g * 8]);
  }
}

kernel void gdn_recurrence_prefill_d4_k(device const int32_t* row_seq [[buffer(0)]],
                                        device const int32_t* row_ntok [[buffer(1)]],
                                        device const int32_t* row_tok0 [[buffer(2)]],
                                        device uint8_t* fixed_base [[buffer(3)]],
                                        device uint8_t* save_steps [[buffer(4)]],
                                        device const uint8_t* a_log [[buffer(5)]],
                                        device const uint8_t* dt_bias [[buffer(6)]],
                                        device const uint16_t* qkv [[buffer(7)]],
                                        device const uint16_t* a_in [[buffer(8)]],
                                        device const uint16_t* b_in [[buffer(9)]],
                                        device uint16_t* out [[buffer(10)]],
                                        constant GdnParams& p [[buffer(11)]],
                                        uint2 tid2 [[thread_position_in_threadgroup]],
                                        uint2 bid [[threadgroup_position_in_grid]]) {
  const uint tid = tid2.x;
  threadgroup float q_c[8][128], k_c[8][128], dec_c[8], bet_c[8];
  gdn_recurrence_prefill_impl<4, 8>(row_seq, row_ntok, row_tok0, fixed_base, save_steps, a_log, dt_bias, qkv, a_in,
                                    b_in, out, p, tid, bid, q_c, k_c, dec_c, bet_c);
}

kernel void gdn_recurrence_prefill_d8_k(device const int32_t* row_seq [[buffer(0)]],
                                        device const int32_t* row_ntok [[buffer(1)]],
                                        device const int32_t* row_tok0 [[buffer(2)]],
                                        device uint8_t* fixed_base [[buffer(3)]],
                                        device uint8_t* save_steps [[buffer(4)]],
                                        device const uint8_t* a_log [[buffer(5)]],
                                        device const uint8_t* dt_bias [[buffer(6)]],
                                        device const uint16_t* qkv [[buffer(7)]],
                                        device const uint16_t* a_in [[buffer(8)]],
                                        device const uint16_t* b_in [[buffer(9)]],
                                        device uint16_t* out [[buffer(10)]],
                                        constant GdnParams& p [[buffer(11)]],
                                        uint2 tid2 [[thread_position_in_threadgroup]],
                                        uint2 bid [[threadgroup_position_in_grid]]) {
  const uint tid = tid2.x;
  threadgroup float q_c[16][128], k_c[16][128], dec_c[16], bet_c[16];
  gdn_recurrence_prefill_impl<8, 16>(row_seq, row_ntok, row_tok0, fixed_base, save_steps, a_log, dt_bias, qkv, a_in,
                                     b_in, out, p, tid, bid, q_c, k_c, dec_c, bet_c);
}

// 2-Pass Chunkwise WY GDN Prefill using Apple Silicon simdgroup_matrix (C=32, D=128).
// Pass 1: per (v_head, chunk) in parallel -> W [32,128], U_raw [32,128], M_qk [32,32] (half), G [32] (float).
// Threadgroup memory: 23.3 KB (<= 32 KB Apple Silicon limit). Grid: (v_heads, nchunks), TG: 128.
kernel void gdn_wy_prep_k(device const int32_t* row_seq [[buffer(0)]],
                          device const int32_t* row_ntok [[buffer(1)]],
                          device const int32_t* row_tok0 [[buffer(2)]],
                          device const uint8_t* a_log [[buffer(3)]],
                          device const uint8_t* dt_bias [[buffer(4)]],
                          device const uint16_t* qkv [[buffer(5)]],
                          device const uint16_t* a_in [[buffer(6)]],
                          device const uint16_t* b_in [[buffer(7)]],
                          device half* W_buf [[buffer(8)]],
                          device half* U_buf [[buffer(9)]],
                          device half* M_buf [[buffer(10)]],
                          device float* G_buf [[buffer(11)]],
                          constant GdnParams& p [[buffer(12)]],
                          uint2 tid2 [[thread_position_in_threadgroup]],
                          uint2 bid [[threadgroup_position_in_grid]]) {
  const uint tid = tid2.x;
  constexpr int D = 128;
  constexpr int C = 32;
  const int hv = int(bid.x);
  const int ch = int(bid.y);
  if (hv >= p.v_heads || ch >= p.nchunks) return;
  const int seq = row_seq[0];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int ntok = row_ntok[0];
  const int t0 = ch * C;
  if (t0 >= ntok) return;
  const int nc = min(C, ntok - t0);
  const int tok0 = row_tok0[0];

  const int hk = hv * p.k_heads / p.v_heads;
  const int q_off = hk * D;
  const int k_off = (p.k_heads + hk) * D;
  const int v_off = (2 * p.k_heads + hv) * D;
  const float alog = p.has_a_log_f32 ? reinterpret_cast<device const float*>(a_log)[hv]
                                     : bf16_to_f32(reinterpret_cast<device const uint16_t*>(a_log)[hv]);
  const float dtb = p.has_dt_bias_f32 ? reinterpret_cast<device const float*>(dt_bias)[hv]
                                      : bf16_to_f32(reinterpret_cast<device const uint16_t*>(dt_bias)[hv]);
  const float neg_exp_a = -exp(alog);

  threadgroup half k_s[C][D];
  threadgroup half qv_s[C][D];
  threadgroup float A_s[C][C];
  threadgroup half T_s[C][C];
  threadgroup float G_s[C];
  threadgroup float bet_s[C];
  threadgroup float out_tile[4][64];

  const int sg = int(tid >> 5);
  const int lane = int(tid & 31u);
  const size_t chunk_id = size_t(hv) * size_t(p.nchunks) + size_t(ch);

  if (tid < uint(C)) {
    const int c = int(tid);
    float gt = 0.0f, bt = 0.0f;
    if (c < nc) {
      const size_t ti = size_t(tok0 + t0 + c);
      gt = neg_exp_a * softplus_f(bf16_to_f32(a_in[ti * p.a_ld + hv]) + dtb);
      bt = 1.0f / (1.0f + exp(-bf16_to_f32(b_in[ti * p.b_ld + hv])));
    }
    const float g_pref = simd_prefix_inclusive_sum(gt);
    G_s[c] = g_pref;
    bet_s[c] = bt;
    G_buf[chunk_id * C + c] = g_pref;
  }

  for (int idx = int(tid); idx < (C * D) / 8; idx += 128) {
    const int c = idx >> 4, d = (idx & 15) * 8;
    threadgroup half4* qdst = reinterpret_cast<threadgroup half4*>(&qv_s[c][d]);
    threadgroup half4* kdst = reinterpret_cast<threadgroup half4*>(&k_s[c][d]);
    if (c < nc) {
      device const uint16_t* qkv_t = qkv + size_t(tok0 + t0 + c) * p.qkv_ld;
      const uint4 qv = *reinterpret_cast<device const uint4*>(qkv_t + q_off + d);
      const uint4 kv = *reinterpret_cast<device const uint4*>(qkv_t + k_off + d);
      qdst[0] = half4(as_type<float4>(uint4(qv.x << 16, qv.x & 0xffff0000u, qv.y << 16, qv.y & 0xffff0000u)));
      qdst[1] = half4(as_type<float4>(uint4(qv.z << 16, qv.z & 0xffff0000u, qv.w << 16, qv.w & 0xffff0000u)));
      kdst[0] = half4(as_type<float4>(uint4(kv.x << 16, kv.x & 0xffff0000u, kv.y << 16, kv.y & 0xffff0000u)));
      kdst[1] = half4(as_type<float4>(uint4(kv.z << 16, kv.z & 0xffff0000u, kv.w << 16, kv.w & 0xffff0000u)));
    } else {
      qdst[0] = half4(0.0h); qdst[1] = half4(0.0h);
      kdst[0] = half4(0.0h); kdst[1] = half4(0.0h);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 1) M_qk = tril(exp(G_i - G_j) * (Q * K^T)) -> M_buf
  for (int nt = 0; nt < 4; ++nt) {
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int kk = 0; kk < D; kk += 8) {
      simdgroup_half8x8 qa, kb;
      simdgroup_load(qa, &qv_s[sg * 8][kk], D, ulong2(0, 0), false);
      simdgroup_load(kb, &k_s[nt * 8][kk], D, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc, qa, kb, acc);
    }
    simdgroup_store(acc, &A_s[sg * 8][nt * 8], C);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device half* m_dst = M_buf + chunk_id * (C * C);
  for (int idx = int(tid); idx < C * C; idx += 128) {
    const int i = idx >> 5, j = idx & 31;
    m_dst[idx] = (j <= i && i < nc) ? half(A_s[i][j] * exp(G_s[i] - G_s[j])) : half(0.0f);
  }

  // 2) A = K * K^T, then invert (I + tril(beta * exp(G_i - G_j) * K K^T)) in-place in A_s
  for (int nt = 0; nt < 4; ++nt) {
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int kk = 0; kk < D; kk += 8) {
      simdgroup_half8x8 ka, kb;
      simdgroup_load(ka, &k_s[sg * 8][kk], D, ulong2(0, 0), false);
      simdgroup_load(kb, &k_s[nt * 8][kk], D, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc, ka, kb, acc);
    }
    simdgroup_store(acc, &A_s[sg * 8][nt * 8], C);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int idx = int(tid); idx < C * C; idx += 128) {
    const int i = idx >> 5, j = idx & 31;
    if (j < i && i < nc) {
      A_s[i][j] = bet_s[i] * exp(G_s[i] - G_s[j]) * A_s[i][j];
    } else {
      A_s[i][j] = (i == j) ? 1.0f : 0.0f;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Forward substitution for T = (I + L)^{-1} (row by row, 32 threads compute columns 0..i-1).
  for (int i = 1; i < nc; ++i) {
    if (tid < uint(i)) {
      const int j = int(tid);
      float sum = -A_s[i][j];
      for (int k = j + 1; k < i; ++k) sum = fma(-A_s[i][k], A_s[k][j], sum);
      A_s[i][j] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // 3) W = (T * diag(beta * exp(G))) * K -> W_buf, while loading V into qv_s.
  for (int idx = int(tid); idx < C * C; idx += 128) {
    const int i = idx >> 5, j = idx & 31;
    T_s[i][j] = (j <= i && i < nc) ? half(A_s[i][j] * bet_s[j] * exp(G_s[j])) : half(0.0f);
  }
  for (int idx = int(tid); idx < (C * D) / 8; idx += 128) {
    const int c = idx >> 4, d = (idx & 15) * 8;
    threadgroup half4* vdst = reinterpret_cast<threadgroup half4*>(&qv_s[c][d]);
    if (c < nc) {
      const uint4 vv = *reinterpret_cast<device const uint4*>(qkv + size_t(tok0 + t0 + c) * p.qkv_ld + v_off + d);
      vdst[0] = half4(as_type<float4>(uint4(vv.x << 16, vv.x & 0xffff0000u, vv.y << 16, vv.y & 0xffff0000u)));
      vdst[1] = half4(as_type<float4>(uint4(vv.z << 16, vv.z & 0xffff0000u, vv.w << 16, vv.w & 0xffff0000u)));
    } else {
      vdst[0] = half4(0.0h); vdst[1] = half4(0.0h);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device half* w_dst = W_buf + chunk_id * (C * D);
  for (int nt = 0; nt < 16; ++nt) {
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int kk = 0; kk < C; kk += 8) {
      simdgroup_half8x8 ta, kb;
      simdgroup_load(ta, &T_s[sg * 8][kk], C, ulong2(0, 0), false);
      simdgroup_load(kb, &k_s[kk][nt * 8], D, ulong2(0, 0), false);
      simdgroup_multiply_accumulate(acc, ta, kb, acc);
    }
    simdgroup_store(acc, &out_tile[sg][0], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const int r0 = lane >> 3, c0 = lane & 7;
    w_dst[(sg * 8 + r0) * D + nt * 8 + c0] = half(out_tile[sg][r0 * 8 + c0]);
    w_dst[(sg * 8 + r0 + 4) * D + nt * 8 + c0] = half(out_tile[sg][(r0 + 4) * 8 + c0]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 4) U_raw = (T * diag(beta)) * V -> U_buf
  for (int idx = int(tid); idx < C * C; idx += 128) {
    const int i = idx >> 5, j = idx & 31;
    T_s[i][j] = (j <= i && i < nc) ? half(A_s[i][j] * bet_s[j]) : half(0.0f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device half* u_dst = U_buf + chunk_id * (C * D);
  for (int nt = 0; nt < 16; ++nt) {
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (int kk = 0; kk < C; kk += 8) {
      simdgroup_half8x8 ta, vb;
      simdgroup_load(ta, &T_s[sg * 8][kk], C, ulong2(0, 0), false);
      simdgroup_load(vb, &qv_s[kk][nt * 8], D, ulong2(0, 0), false);
      simdgroup_multiply_accumulate(acc, ta, vb, acc);
    }
    simdgroup_store(acc, &out_tile[sg][0], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const int r0 = lane >> 3, c0 = lane & 7;
    u_dst[(sg * 8 + r0) * D + nt * 8 + c0] = half(out_tile[sg][r0 * 8 + c0]);
    u_dst[(sg * 8 + r0 + 4) * D + nt * 8 + c0] = half(out_tile[sg][(r0 + 4) * 8 + c0]);
  }
}

// Pass 2: 4-simdgroup (128-thread) C=32 state scan with kDvSplit=4 (kDvPerBlk=32, 192 TGs on 48 heads).
// Threadgroup memory: 24.1 KB (<= 32 KB Apple Silicon limit). Grid: (v_heads * 4, 1), TG: 128.
kernel void gdn_wy_scan_k(device const int32_t* row_seq [[buffer(0)]],
                          device const int32_t* row_ntok [[buffer(1)]],
                          device const int32_t* row_tok0 [[buffer(2)]],
                          device uint8_t* fixed_base [[buffer(3)]],
                          device const uint16_t* qkv [[buffer(4)]],
                          device uint16_t* out [[buffer(5)]],
                          device const half* W_buf [[buffer(6)]],
                          device const half* U_buf [[buffer(7)]],
                          device const half* M_buf [[buffer(8)]],
                          device const float* G_buf [[buffer(9)]],
                          constant GdnParams& p [[buffer(10)]],
                          uint tid [[thread_position_in_threadgroup]],
                          uint bid [[threadgroup_position_in_grid]]) {
  constexpr int D = 128;
  constexpr int C = 32;
  constexpr int kDvPerBlk = 32;
  const int hv = int(bid >> 2);
  const int dv_blk = int(bid & 3u);
  if (hv >= p.v_heads) return;
  const int seq = row_seq[0];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int ntok = row_ntok[0];
  if (ntok <= 0) return;
  const int tok0 = row_tok0[0];

  const int hk = hv * p.k_heads / p.v_heads;
  const int q_off = hk * D;
  const int k_off = (p.k_heads + hk) * D;
  const int sg = int(tid >> 5);
  const int dv_l = int(tid >> 2);
  const int sub = int(tid & 3u);
  const int dk0 = sub * 32;
  const int tid_512 = dv_blk * 128 + int(tid);

  threadgroup half s_s[kDvPerBlk][D];
  threadgroup half x_s[C][D];
  threadgroup half u_s[C][kDvPerBlk];
  threadgroup half M_s[C][C];
  threadgroup float tmp_s[C][kDvPerBlk];
  threadgroup float exp_g_s[C];
  threadgroup float exp_dec_s[C];

  device uint4* s_v4 = reinterpret_cast<device uint4*>(fixed_base + size_t(seq) * p.fixed_stride + p.ssm_offset) +
                       size_t(hv) * (D * D / 8);
  float S_reg[32];
  for (int g = 0; g < 4; ++g) {
    load_bf16x8(s_v4[g * 512 + tid_512], &S_reg[g * 8]);
    for (int i = 0; i < 8; ++i) s_s[dv_l][dk0 + g * 8 + i] = half(S_reg[g * 8 + i]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int ch = 0; ch < p.nchunks; ++ch) {
    const int t0 = ch * C;
    const int nc = min(C, ntok - t0);
    const size_t chunk_id = size_t(hv) * size_t(p.nchunks) + size_t(ch);
    device const half* w_src = W_buf + chunk_id * (C * D);
    device const half* u_src = U_buf + chunk_id * (C * D) + dv_blk * kDvPerBlk;
    device const half* m_src = M_buf + chunk_id * (C * C);
    const float g_end = G_buf[chunk_id * C + (nc - 1)];
    const float exp_end = exp(g_end);
    if (tid < uint(C)) {
      const float gt = (int(tid) < nc) ? G_buf[chunk_id * C + int(tid)] : 0.0f;
      exp_g_s[tid] = (int(tid) < nc) ? exp(gt) : 0.0f;
      exp_dec_s[tid] = (int(tid) < nc) ? exp(g_end - gt) : 0.0f;
    }

    // Load W -> x_s (vectorized uint4 = 8 halfs/load), U_raw -> u_s, M_qk -> M_s
    {
      device const uint4* w4 = reinterpret_cast<device const uint4*>(w_src);
      threadgroup uint4* xs4 = reinterpret_cast<threadgroup uint4*>(&x_s[0][0]);
      for (int idx = int(tid); idx < (C * D) / 8; idx += 128) xs4[idx] = w4[idx];
    }
    for (int idx = int(tid); idx < C * C; idx += 128) {
      const int c = idx >> 5, j = idx & 31;
      u_s[c][j] = u_src[c * D + j];
      M_s[c][j] = m_src[idx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 1) U = U_raw - W * S^T -> u_s [32, 32]
    for (int nt = 0; nt < 4; ++nt) {
      simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      for (int kk = 0; kk < D; kk += 8) {
        simdgroup_half8x8 wa, sb;
        simdgroup_load(wa, &x_s[sg * 8][kk], D, ulong2(0, 0), false);
        simdgroup_load(sb, &s_s[nt * 8][kk], D, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc, wa, sb, acc);
      }
      simdgroup_store(acc, &tmp_s[sg * 8][nt * 8], kDvPerBlk);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(tid); idx < C * kDvPerBlk; idx += 128) {
      const int c = idx >> 5, j = idx & 31;
      u_s[c][j] = half(float(u_s[c][j]) - tmp_s[c][j]);
    }

    // Load exp(G) * Q -> x_s (fuses exp_g_s scaling so Y = (exp(G)*Q)*S^T + M_qk*U stays in registers!)
    for (int idx = int(tid); idx < (C * D) / 8; idx += 128) {
      const int c = idx >> 4;
      const int d = (idx & 15) * 8;
      if (c < nc) {
        const float eg = exp_g_s[c];
        const uint4 qv = *reinterpret_cast<device const uint4*>(qkv + size_t(tok0 + t0 + c) * p.qkv_ld + q_off + d);
        x_s[c][d + 0] = half(as_type<float>(qv.x << 16) * eg);
        x_s[c][d + 1] = half(as_type<float>(qv.x & 0xffff0000u) * eg);
        x_s[c][d + 2] = half(as_type<float>(qv.y << 16) * eg);
        x_s[c][d + 3] = half(as_type<float>(qv.y & 0xffff0000u) * eg);
        x_s[c][d + 4] = half(as_type<float>(qv.z << 16) * eg);
        x_s[c][d + 5] = half(as_type<float>(qv.z & 0xffff0000u) * eg);
        x_s[c][d + 6] = half(as_type<float>(qv.w << 16) * eg);
        x_s[c][d + 7] = half(as_type<float>(qv.w & 0xffff0000u) * eg);
      } else {
        for (int q = 0; q < 8; ++q) x_s[c][d + q] = half(0.0f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2) Y = (exp(G) * Q) * S^T + M_qk * U -> out (fused in registers, saves 2 barriers + tmp_s round-trip)
    for (int nt = 0; nt < 4; ++nt) {
      simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      for (int kk = 0; kk < D; kk += 8) {
        simdgroup_half8x8 qa, sb;
        simdgroup_load(qa, &x_s[sg * 8][kk], D, ulong2(0, 0), false);
        simdgroup_load(sb, &s_s[nt * 8][kk], D, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc, qa, sb, acc);
      }
      for (int kk = 0; kk < C; kk += 8) {
        simdgroup_half8x8 ma, ub;
        simdgroup_load(ma, &M_s[sg * 8][kk], C, ulong2(0, 0), false);
        simdgroup_load(ub, &u_s[kk][nt * 8], kDvPerBlk, ulong2(0, 0), false);
        simdgroup_multiply_accumulate(acc, ma, ub, acc);
      }
      simdgroup_store(acc, &tmp_s[sg * 8][nt * 8], kDvPerBlk);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(tid); idx < nc * kDvPerBlk; idx += 128) {
      const int c = idx >> 5, j = idx & 31;
      out[size_t(tok0 + t0 + c) * p.out_ld + hv * D + dv_blk * kDvPerBlk + j] = f32_to_bf16(tmp_s[c][j]);
    }

    // Load K_dec = K * exp(g_end - G) -> x_s (vectorized uint4 + precomputed exp_dec_s)
    for (int idx = int(tid); idx < (C * D) / 8; idx += 128) {
      const int c = idx >> 4;
      const int d = (idx & 15) * 8;
      threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(&x_s[c][d]);
      if (c < nc) {
        const float ed = exp_dec_s[c];
        const uint4 kv = *reinterpret_cast<device const uint4*>(qkv + size_t(tok0 + t0 + c) * p.qkv_ld + k_off + d);
        xdst[0] = half4(as_type<float4>(uint4(kv.x << 16, kv.x & 0xffff0000u, kv.y << 16, kv.y & 0xffff0000u)) * ed);
        xdst[1] = half4(as_type<float4>(uint4(kv.z << 16, kv.z & 0xffff0000u, kv.w << 16, kv.w & 0xffff0000u)) * ed);
      } else {
        xdst[0] = half4(0.0h);
        xdst[1] = half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3) S = exp_end * S + U^T * K_dec (4 blocks of 32 dk-cols -> updates S_reg & s_s)
    for (int kblk = 0; kblk < 4; ++kblk) {
      for (int nt = 0; nt < 4; ++nt) {
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (int kk = 0; kk < C; kk += 8) {
          simdgroup_half8x8 ua, kb;
          simdgroup_load(ua, &u_s[kk][sg * 8], kDvPerBlk, ulong2(0, 0), true);
          simdgroup_load(kb, &x_s[kk][kblk * 32 + nt * 8], D, ulong2(0, 0), false);
          simdgroup_multiply_accumulate(acc, ua, kb, acc);
        }
        simdgroup_store(acc, &tmp_s[sg * 8][nt * 8], kDvPerBlk);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sub == kblk) {
        for (int i = 0; i < 32; ++i) {
          S_reg[i] = fma(exp_end, S_reg[i], tmp_s[dv_l][i]);
          s_s[dv_l][dk0 + i] = half(S_reg[i]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  for (int g = 0; g < 4; ++g) s_v4[g * 512 + tid_512] = pack_bf16x8(&S_reg[g * 8]);
}

struct CommitReplayParams {
  uint64_t fixed_stride;
  uint64_t save_step_stride;
  uint64_t layer_state_bytes;
  uint64_t ssm_offset;
  uint64_t conv_bytes;
  int32_t num_gdn_layers;
  int32_t v_heads;
  int32_t save_max_steps;
  int32_t seqs[8];
  int32_t m_steps[8];
};

// Compact rank-1 commit replay in the first checkpoint's SSM region.
// kDvSplit=4 (128 threads/TG, grid=(v_heads * 4 + 1, batch * num_gdn_layers)) for full Apple Silicon occupancy.
kernel void gdn_commit_replay_k(device uint8_t* fixed_base [[buffer(0)]],
                                device const uint8_t* save_steps [[buffer(1)]],
                                constant CommitReplayParams& p [[buffer(2)]],
                                uint2 tid2 [[thread_position_in_threadgroup]],
                                uint2 bid [[threadgroup_position_in_grid]]) {
  const uint tid = tid2.x;
  constexpr int D = 128;
  constexpr int kMaxSteps = 6;
  static_assert(kMaxSteps * sizeof(GdnReplayRecord) <= D * D * sizeof(uint16_t), "GDN replay exceeds SSM");
  threadgroup float k_s[kMaxSteps][D];
  threadgroup float dec_s[kMaxSteps];

  const int bx = int(bid.x);
  const int by = int(bid.y);
  const int row = by / p.num_gdn_layers;
  const int layer = by - row * p.num_gdn_layers;
  const int seq = p.seqs[row];
  const int m = p.m_steps[row];
  if (seq < 0 || m <= 0) return;

  const size_t layer_off = size_t(layer) * p.layer_state_bytes;
  if (bx == p.v_heads * 4) {
    if (m - 1 < p.save_max_steps) {
      device const uint4* src = reinterpret_cast<device const uint4*>(
          save_steps + size_t(row * p.save_max_steps + (m - 1)) * p.save_step_stride + layer_off);
      device uint4* dst = reinterpret_cast<device uint4*>(fixed_base + size_t(seq) * p.fixed_stride + layer_off);
      const size_t nvec = p.conv_bytes >> 4;
      for (size_t i = tid; i < nvec; i += 128) dst[i] = src[i];
    }
    return;
  }

  const int hv = bx >> 2;
  const int dv_blk = bx & 3;
  const int tid_512 = dv_blk * 128 + int(tid);
  const int dv = dv_blk * 32 + int(tid >> 2);
  const int dk0 = int(tid & 3u) * 32;
  device uint4* s_v4 =
      reinterpret_cast<device uint4*>(fixed_base + size_t(seq) * p.fixed_stride + layer_off + p.ssm_offset) +
      size_t(hv) * (D * D / 8);

  device const GdnReplayRecord* records = reinterpret_cast<device const GdnReplayRecord*>(
      save_steps + size_t(row * p.save_max_steps) * p.save_step_stride + layer_off + p.ssm_offset) +
      size_t(hv) * (p.save_max_steps + 1);

  for (int idx = int(tid); idx < m * D; idx += 128) {
    const int t = idx >> 7;
    const int d = idx & 127;
    k_s[t][d] = bf16_to_f32(records[t].key[d]);
    if (d == 0) dec_s[t] = records[t].decay;
  }

  float S[32];
  for (int g = 0; g < 4; ++g) load_bf16x8(s_v4[g * 512 + tid_512], &S[g * 8]);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int t = 0; t < m; ++t) {
    const float delta = records[t].delta[dv];
    const float decay = dec_s[t];
    threadgroup const float* ks = k_s[t] + dk0;
    for (int i = 0; i < 32; ++i) S[i] = fma(ks[i], delta, S[i] * decay);
  }

  for (int g = 0; g < 4; ++g) s_v4[g * 512 + tid_512] = pack_bf16x8(&S[g * 8]);
}
)msl";

constexpr const char* kLib = "metal_attn_gdn";
constexpr int kMaxReplaySteps = 6;  // Five draft tokens plus the anchor, matching gdn_commit_replay_k.

struct QsaParamsHost {
  int32_t tokens, qk_ld, max_blocks, n_heads, rot_dim, valid_blocks, has_q_gain, has_k_gain, max_seqs;
  float eps, gain_bias;
  int32_t ring_size, kv_limit;
};

Status update_qsa(backend::Stream& s, const AttnOptions& o, const StepView& step, const SeqView& seqs,
                  const KvView& kv, const uint64_t* rope, const AttnQsaArgs* qsa) {
  const int limit = static_cast<int>(std::min<int64_t>({step.kv_len, int64_t{kv.blocks_per_seq} * kKvBlockTokens,
                                                        int64_t{qsa->max_blocks} * 4}));
  QsaParamsHost qp{step.tokens, qsa->qk_ld, qsa->max_blocks, qsa->n_heads, o.rot_dim, qsa->valid_blocks,
                   qsa->q_gain ? 1 : 0, qsa->k_gain ? 1 : 0, seqs.max_seqs, static_cast<float>(o.norm_eps),
                   o.norm_gain_bias, qsa->ring_size, limit};
  mtl::BufferArg ubufs[10] = {
      {0, qsa->qk}, {1, qsa->k_gain ? qsa->k_gain : qsa->qk}, {2, rope},
      {3, step.row_npast}, {4, step.row_seq}, {5, qsa->k_cache}, {6, qsa->k_ring},
      {7, step.row_ntok}, {8, step.row_tok0}, {9, seqs.cap},
  };
  mtl::BytesArg ubytes[1] = {{10, &qp, sizeof(qp)}};
  mtl::Dispatch ud;
  ud.library_name = kLib;
  ud.msl_source = kAttnGdnMsl;
  ud.kernel_name = "qsa_update_k_cache_k";
  ud.grid[0] = (static_cast<uint32_t>(step.tokens) + 3u) / 4u + 1u;
  ud.grid[1] = static_cast<uint32_t>(step.rows);
  ud.tg[0] = 32;
  ud.bufs = ubufs;
  ud.num_bufs = 10;
  ud.bytes = ubytes;
  ud.num_bytes = 1;
  TS_RETURN_IF_ERROR(mtl::dispatch(s, ud));

  mtl::BufferArg sbufs[7] = {{0, qsa->qk}, {1, step.row_npast}, {2, step.row_seq}, {3, qsa->k_ring},
                              {4, step.row_ntok}, {5, step.row_tok0}, {6, seqs.cap}};
  mtl::BytesArg sbytes[1] = {{7, &qp, sizeof(qp)}};
  mtl::Dispatch sd;
  sd.library_name = kLib;
  sd.msl_source = kAttnGdnMsl;
  sd.kernel_name = "qsa_save_k_ring_k";
  sd.grid[0] = static_cast<uint32_t>(step.rows);
  sd.tg[0] = 32;
  sd.bufs = sbufs;
  sd.num_bufs = 7;
  sd.bytes = sbytes;
  sd.num_bytes = 1;
  return mtl::dispatch(s, sd);
}

Status run_attn(backend::Stream& s, const AttnShape& sh, const AttnOptions& o, const StepView& step, const SeqView& seqs,
                const KvView& kv, int layer, const uint16_t* qkv, int qkv_ld, int q_off, int k_off, int v_off,
                const uint16_t* q_gain, const uint16_t* k_gain, const uint64_t* rope, uint16_t* out, int out_ld,
                bool decode, const float* pair_scales = nullptr, const AttnQsaArgs* qsa = nullptr,
                bool kv_write_only = false) {
  if (sh.head_dim > 256) return unimplemented("metal attention: head_dim %d > 256", sh.head_dim);
  int32_t k_part = 0, v_part = 0, use_pair = 0, use_had = 0;
  switch (kv.codec) {
    case kKvFp16:
    case kKvPolicyFp16:       k_part = 0; v_part = 0; use_pair = 0; use_had = 0; break;
    case kKvFp16Int8Format:   k_part = 0; v_part = 1; use_pair = 0; use_had = 0; break;
    case kKvInt8PairFormat:   k_part = 1; v_part = 1; use_pair = 1; use_had = 0; break;
    case kKvFp16Int4sFormat:  k_part = 0; v_part = 2; use_pair = 0; use_had = 0; break;
    case kKvFp16Nvfp4sFormat: k_part = 0; v_part = 3; use_pair = 0; use_had = 0; break;
    case kKvInt4:             k_part = 2; v_part = 2; use_pair = 1; use_had = 0; break;
    case kKvNvfp4:            k_part = 3; v_part = 3; use_pair = 1; use_had = 0; break;
    case kKvTurboQuant:       k_part = 2; v_part = 2; use_pair = 0; use_had = 1; break;
    default:
      return unimplemented("metal attention: unsupported KV codec %d", kv.codec);
  }
  auto part_code_b = [&](int32_t pt) -> int32_t {
    return pt == 0 ? (sh.head_dim * 2) : (pt == 1 ? sh.head_dim : (sh.head_dim / 2));
  };
  auto part_scale_b = [&](int32_t pt) -> int32_t { return (pt >= 2) ? (sh.head_dim / 16) : 0; };
  auto part_f32_b = [&](int32_t pt) -> int32_t { return (pt == 1 || pt == 3) ? 4 : 0; };

  struct {
    int32_t rows, tokens, heads, kv_heads, head_dim, rot_dim, rope_half, qkv_ld, q_off, k_off, v_off, out_ld;
    int32_t has_q_gain, has_k_gain, v_norm, layer, layers, blocks_per_seq, num_blocks, block_bytes, max_seqs, decode,
        sliding_window;
    float norm_eps, norm_gain_bias, score_scale;
    int32_t k_part, v_part, use_pair_scales, use_hadamard;
    int32_t k_code_b, v_code_b, k_scale_b, v_scale_b, k_f32_b, v_f32_b, write_scratch, has_pos3, use_sparse,
        sparse_max_tiles;
  } p{};
  p.rows = step.rows;
  p.tokens = step.tokens;
  p.heads = sh.heads;
  p.kv_heads = sh.kv_heads;
  p.head_dim = sh.head_dim;
  p.rot_dim = o.rot_dim;
  p.rope_half = (o.rope_pairs == RopePairs::kHalf) ? 1 : 0;
  p.qkv_ld = qkv_ld ? qkv_ld : (sh.heads + 2 * sh.kv_heads) * sh.head_dim;
  p.q_off = q_off;
  p.k_off = k_off >= 0 ? k_off : sh.heads * sh.head_dim;
  p.v_off = v_off >= 0 ? v_off : (sh.heads + sh.kv_heads) * sh.head_dim;
  p.out_ld = out_ld ? out_ld : sh.heads * sh.head_dim;
  p.has_q_gain = q_gain ? 1 : 0;
  p.has_k_gain = k_gain ? 1 : 0;
  p.v_norm = o.v_norm ? 1 : 0;
  p.layer = layer;
  p.layers = kv.layers;
  p.blocks_per_seq = kv.blocks_per_seq;
  p.num_blocks = kv.num_blocks;
  p.block_bytes = static_cast<int32_t>(kv.block_bytes);
  p.max_seqs = seqs.max_seqs;
  p.decode = decode ? 1 : 0;
  p.sliding_window = o.sliding_window;
  p.norm_eps = static_cast<float>(o.norm_eps);
  p.norm_gain_bias = o.norm_gain_bias;
  p.score_scale = o.score_scale > 0.0f ? o.score_scale : (1.0f / std::sqrt(static_cast<float>(sh.head_dim)));
  p.k_part = k_part;
  p.v_part = v_part;
  p.use_pair_scales = (use_pair && pair_scales != nullptr) ? 1 : 0;
  p.use_hadamard = use_had;
  p.k_code_b = part_code_b(k_part);
  p.v_code_b = part_code_b(v_part);
  p.k_scale_b = part_scale_b(k_part);
  p.v_scale_b = part_scale_b(v_part);
  p.k_f32_b = part_f32_b(k_part);
  p.v_f32_b = part_f32_b(v_part);

  const bool want_fa =
      (!decode && !kv_write_only && step.rows == 1 && step.tokens >= 32 && (sh.head_dim == 128 || sh.head_dim == 256) && !step.pos3);
  const size_t kv_scratch_bytes =
      want_fa ? (static_cast<size_t>(sh.kv_heads) * static_cast<size_t>(step.tokens) * static_cast<size_t>(sh.head_dim) *
                 sizeof(uint16_t))
              : 0;
  void* k_scratch = want_fa ? mtl::scratch_buffer(s, "attn_kv_k", kv_scratch_bytes) : nullptr;
  void* v_scratch = want_fa ? mtl::scratch_buffer(s, "attn_kv_v", kv_scratch_bytes) : nullptr;
  const bool use_fa = want_fa && k_scratch && v_scratch;
  p.write_scratch = use_fa ? 1 : 0;
  p.has_pos3 = step.pos3 ? 1 : 0;

  const void* dummy = out;
  const void* ps_ptr = pair_scales ? static_cast<const void*>(pair_scales) : dummy;
  const void* pos3_ptr = step.pos3 ? static_cast<const void*>(step.pos3) : dummy;
  if (!decode && qsa && qsa->qk && qsa->update_cache && qsa->k_cache && qsa->k_ring &&
      (step.rows == 1 || qsa->ring_size == 16) && qsa->head_dim == 128 && qsa->compress_ratio == 4) {
    TS_RETURN_IF_ERROR(update_qsa(s, o, step, seqs, kv, rope, qsa));
  }
  {
    mtl::BufferArg bufs[12] = {
        {0, qkv},
        {1, k_gain ? static_cast<const void*>(k_gain) : dummy},
        {2, rope},
        {3, step.tok_row ? static_cast<const void*>(step.tok_row) : dummy},
        {4, step.tok_pos},
        {5, step.row_seq},
        {6, kv.table},
        {7, kv.pool},
        {8, ps_ptr},
        {9, use_fa ? k_scratch : dummy},
        {10, use_fa ? v_scratch : dummy},
        {11, pos3_ptr},
    };
    mtl::BytesArg bytes[1] = {{12, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kAttnGdnMsl;
    d.kernel_name = "attn_kv_write_k";
    d.grid[0] = static_cast<uint32_t>(sh.kv_heads);
    d.grid[1] = static_cast<uint32_t>(step.tokens);
    d.tg[0] = 256;
    d.bufs = bufs;
    d.num_bufs = 12;
    d.bytes = bytes;
    d.num_bytes = 1;
    TS_RETURN_IF_ERROR(mtl::dispatch(s, d));
  }
  if (kv_write_only) return Status::ok();
  if (use_fa) {
    const uint32_t bq = (sh.head_dim == 128) ? 16u : 8u;
    const uint32_t q_tiles = backend::div_up<uint32_t>(static_cast<uint32_t>(step.tokens), bq);
    const void* sparse_tiles_ptr = dummy;
    const void* sparse_counts_ptr = dummy;
    if (sh.head_dim == 256 && o.sliding_window == 0 && qsa && qsa->qk && qsa->k_cache &&
        step.kv_len > qsa->budget && qsa->head_dim == 128 && qsa->compress_ratio == 4 && qsa->n_heads == 4) {
      constexpr int32_t kSel = 64;
      const int need = static_cast<int>(q_tiles) * (kSel + 1);
      int32_t* sc = (qsa->tile_scratch && need <= qsa->tile_scratch_ints)
                        ? qsa->tile_scratch
                        : static_cast<int32_t*>(mtl::scratch_buffer(s, "qsa_tiles", static_cast<size_t>(need) * 4u));
      if (sc) {
        int32_t* sc_counts = sc + static_cast<size_t>(q_tiles) * static_cast<size_t>(kSel);
        QsaParamsHost qp{step.tokens,
                         qsa->qk_ld,
                         qsa->max_blocks,
                         qsa->n_heads,
                         o.rot_dim,
                         qsa->valid_blocks,
                         qsa->q_gain ? 1 : 0,
                         qsa->k_gain ? 1 : 0,
                         seqs.max_seqs,
                         static_cast<float>(o.norm_eps),
                         o.norm_gain_bias,
                         qsa->ring_size, step.kv_len};
        mtl::BufferArg qbufs[8] = {
            {0, qsa->qk},
            {1, qsa->q_gain ? static_cast<const void*>(qsa->q_gain) : dummy},
            {2, rope},
            {3, step.tok_pos},
            {4, step.row_seq},
            {5, qsa->k_cache},
            {6, sc},
            {7, sc_counts},
        };
        mtl::BytesArg qbytes[1] = {{8, &qp, sizeof(qp)}};
        mtl::Dispatch qd;
        qd.library_name = kLib;
        qd.msl_source = kAttnGdnMsl;
        qd.kernel_name = "qsa_select_tiles_k";
        qd.grid[0] = q_tiles;
        qd.tg[0] = 256;
        qd.bufs = qbufs;
        qd.num_bufs = 8;
        qd.bytes = qbytes;
        qd.num_bytes = 1;
        TS_RETURN_IF_ERROR(mtl::dispatch(s, qd));
        p.use_sparse = 1;
        p.sparse_max_tiles = kSel;
        sparse_tiles_ptr = sc;
        sparse_counts_ptr = sc_counts;
      }
    }
    mtl::BufferArg bufs[13] = {
        {0, qkv},
        {1, q_gain ? static_cast<const void*>(q_gain) : dummy},
        {2, rope},
        {3, step.tok_pos},
        {4, step.row_seq},
        {5, kv.table},
        {6, kv.pool},
        {7, k_scratch},
        {8, v_scratch},
        {9, out},
        {10, ps_ptr},
        {11, sparse_tiles_ptr},
        {12, sparse_counts_ptr},
    };
    mtl::BytesArg bytes[1] = {{13, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kAttnGdnMsl;
    if (sh.head_dim == 128 && sh.kv_heads > 0 && ((sh.heads / sh.kv_heads) % 6) == 0 && !p.use_sparse) {
      d.kernel_name = "attn_prefill_fa128_gqa6_k";
      d.grid[0] = static_cast<uint32_t>(sh.heads / 6);
      d.grid[1] = backend::div_up<uint32_t>(step.tokens, 8);
      d.tg[0] = 192;
    } else if (sh.head_dim == 128 && sh.kv_heads > 0 && ((sh.heads / sh.kv_heads) % 4) == 0 && !p.use_sparse) {
      d.kernel_name = "attn_prefill_fa128_gqa4_k";
      d.grid[0] = static_cast<uint32_t>(sh.heads / 4);
      d.grid[1] = backend::div_up<uint32_t>(step.tokens, 8);
      d.tg[0] = 128;
    } else {
      d.kernel_name = (sh.head_dim == 128) ? "attn_prefill_fa128_k" : "attn_prefill_fa256_k";
      d.grid[0] = static_cast<uint32_t>(sh.heads);
      d.grid[1] = q_tiles;
      d.tg[0] = 128;
    }
    d.bufs = bufs;
    d.num_bufs = 13;
    d.bytes = bytes;
    d.num_bytes = 1;
    return mtl::dispatch(s, d);
  }
  static const bool gqa_decode_enabled = []() {
    const char* v = std::getenv("TS_MTL_GQA_DECODE");
    return !(v != nullptr && v[0] == '0');
  }();
  const int gqa_ratio = (sh.kv_heads > 0) ? (sh.heads / sh.kv_heads) : 0;
  if (gqa_decode_enabled && sh.kv_heads > 0 && gqa_ratio >= 2 && gqa_ratio <= 8 &&
      sh.heads == sh.kv_heads * gqa_ratio &&
      (sh.head_dim == 128 || sh.head_dim == 256) && !step.pos3 && step.tokens <= 16) {
    // Request capacity for the full 16-token GQA decode bucket upfront so graph warmups across
    // B=1..16 reuse one stable scratch allocation.
    const size_t part_bytes =
        size_t{16} * static_cast<size_t>(sh.heads) * 16u * static_cast<size_t>(sh.head_dim + 2) *
        sizeof(float);
    void* part_mlo = mtl::scratch_buffer(s, "attn_gqa_part", part_bytes);
    if (part_mlo) {
      mtl::BufferArg bufs[10] = {
          {0, qkv},
          {1, q_gain ? static_cast<const void*>(q_gain) : dummy},
          {2, rope},
          {3, step.tok_row ? static_cast<const void*>(step.tok_row) : dummy},
          {4, step.tok_pos},
          {5, step.row_seq},
          {6, kv.table},
          {7, kv.pool},
          {8, part_mlo},
          {9, ps_ptr},
      };
      mtl::BytesArg bytes[1] = {{10, &p, sizeof(p)}};
      mtl::Dispatch d;
      d.library_name = kLib;
      d.msl_source = kAttnGdnMsl;
      const auto fits_qkv = [&](int off, int heads) {
        return off >= 0 && int64_t{off} + int64_t{heads} * 256 <= p.qkv_ld;
      };
      const bool use_fixed =
          decode && step.rows == 1 && step.tokens == 1 && gqa_ratio == 8 && sh.head_dim == 256 &&
          kv.codec == kKvTurboQuant && kv.heads == sh.kv_heads && kv.head_dim == 256 && kv.block_tokens == 16 &&
          kv.block_bytes == size_t(sh.kv_heads) * 16u * 288u && p.use_hadamard && !p.use_pair_scales &&
          !p.k_f32_b && !p.v_f32_b && fits_qkv(p.q_off, sh.heads) && fits_qkv(p.k_off, sh.kv_heads) &&
          fits_qkv(p.v_off, sh.kv_heads) && p.out_ld >= int64_t{sh.heads} * 256;
      const bool use_mma_verify =
          (!decode && step.rows == 1 && step.tokens >= 4 && step.tokens <= 8 &&
           sh.head_dim == 128 && gqa_ratio <= 6 && kv.codec == kKvTurboQuant && step.kv_len >= 256);
      const bool use_multi2 =
          (!use_mma_verify && !decode && step.rows == 1 && step.tokens >= 2);
      if (use_mma_verify) {
        d.kernel_name = "attn_decode_gqa_mma_verify_k";
        d.grid[0] = static_cast<uint32_t>(sh.kv_heads);
        d.grid[1] = 16u;
        d.grid[2] = 1u;
      } else {
        d.kernel_name = use_multi2 ? (sh.head_dim == 128 ? "attn_decode_gqa_multi2_128_k" : "attn_decode_gqa_multi2_256_k")
                                   : (use_fixed ? "attn_decode_gqa_fix_k" : "attn_decode_gqa_k");
        d.grid[0] = static_cast<uint32_t>(sh.kv_heads);
        d.grid[1] = 16u;
        d.grid[2] = use_multi2 ? backend::div_up<uint32_t>(static_cast<uint32_t>(step.tokens), 2u)
                               : static_cast<uint32_t>(step.tokens);
      }
      d.tg[0] = static_cast<uint32_t>(gqa_ratio * 32);
      d.bufs = bufs;
      d.num_bufs = 10;
      d.bytes = bytes;
      d.num_bytes = 1;
      TS_RETURN_IF_ERROR(mtl::dispatch(s, d));

      mtl::BufferArg mbufs[2] = {{0, part_mlo}, {1, out}};
      mtl::BytesArg mbytes[1] = {{2, &p, sizeof(p)}};
      mtl::Dispatch md;
      md.library_name = kLib;
      md.msl_source = kAttnGdnMsl;
      md.kernel_name = "attn_decode_gqa_merge_k";
      md.grid[0] = static_cast<uint32_t>(sh.heads);
      md.grid[1] = static_cast<uint32_t>(step.tokens);
      md.tg[0] = 256;
      md.bufs = mbufs;
      md.num_bufs = 2;
      md.bytes = mbytes;
      md.num_bytes = 1;
      return mtl::dispatch(s, md);
    }
  }
  {
    mtl::BufferArg bufs[11] = {
        {0, qkv},
        {1, q_gain ? static_cast<const void*>(q_gain) : dummy},
        {2, rope},
        {3, step.tok_row ? static_cast<const void*>(step.tok_row) : dummy},
        {4, step.tok_pos},
        {5, step.row_seq},
        {6, kv.table},
        {7, kv.pool},
        {8, out},
        {9, ps_ptr},
        {10, pos3_ptr},
    };
    mtl::BytesArg bytes[1] = {{11, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kAttnGdnMsl;
    d.kernel_name = "attn_compute_k";
    d.grid[0] = static_cast<uint32_t>(sh.heads);
    d.grid[1] = static_cast<uint32_t>(step.tokens);
    d.tg[0] = 256;
    d.bufs = bufs;
    d.num_bufs = 11;
    d.bytes = bytes;
    d.num_bytes = 1;
    return mtl::dispatch(s, d);
  }
}

}  // namespace

Status attn_qsa_update(backend::Stream& s, const AttnOptions& o, const AttnPrefillArgs& a) {
  if (!a.qsa.update_cache) return Status::ok();
  TS_RETURN_IF_ERROR(attn_qsa_update_check(o, a));
  return update_qsa(s, o, a.step, a.seqs, a.kv, a.rope, &a.qsa);
}

Status attn_decode(backend::Stream& s, const AttnShape& sh, const AttnOptions& o, const AttnArgs& a) {
  return run_attn(s, sh, o, a.step, a.seqs, a.kv, a.layer, a.qkv, a.qkv_ld, a.q_off, a.k_off, a.v_off, a.q_gain,
                  a.k_gain, a.rope, a.out, a.out_ld, true);
}

Status attn_prefill(backend::Stream& s, const AttnShape& sh, const AttnOptions& o, const AttnPrefillArgs& a) {
  if (a.qsa.qk && a.qsa.update_cache) TS_RETURN_IF_ERROR(attn_qsa_update_check(o, a));
  return run_attn(s, sh, o, a.step, a.seqs, a.kv, a.layer, a.qkv, a.qkv_ld, a.q_off, a.k_off, a.v_off, a.q_gain,
                  a.k_gain, a.rope, a.out, a.out_ld, false, nullptr, &a.qsa, a.kv_write_only);
}

Status attn_decode_kv(backend::Stream& s, const AttnShape& sh, const AttnOptions& o, const AttnArgs& a,
                      const AttnKvArgs& kv) {
  return run_attn(s, sh, o, a.step, a.seqs, a.kv, a.layer, a.qkv, a.qkv_ld, a.q_off, a.k_off, a.v_off, a.q_gain,
                  a.k_gain, a.rope, a.out, a.out_ld, true, kv.pair_scales);
}

Status attn_prefill_kv(backend::Stream& s, const AttnShape& sh, const AttnOptions& o, const AttnPrefillArgs& a,
                       const AttnKvArgs& kv) {
  if (a.qsa.qk && a.qsa.update_cache) TS_RETURN_IF_ERROR(attn_qsa_update_check(o, a));
  return run_attn(s, sh, o, a.step, a.seqs, a.kv, a.layer, a.qkv, a.qkv_ld, a.q_off, a.k_off, a.v_off, a.q_gain,
                  a.k_gain, a.rope, a.out, a.out_ld, false, kv.pair_scales, &a.qsa, a.kv_write_only);
}

Status gdn_forward(backend::Stream& s, const GdnArgs& a) {
  if (a.shape.head_dim != 128) return unimplemented("metal gdn: head_dim %d (supported: 128)", a.shape.head_dim);
  if (a.save_steps && (a.save_max_steps < 1 || a.save_max_steps >= kMaxReplaySteps))
    return invalid_argument("metal gdn: invalid replay capacity");
  const size_t conv_bytes = (a.shape.conv_state_bytes() + 255) / 256 * 256;
  struct {
    int32_t max_seqs, rows;
    uint64_t fixed_stride, conv_offset, ssm_offset, save_step_stride;
    int32_t has_save, save_max_steps, has_a_log_f32, has_dt_bias_f32, has_norm_f32;
    int32_t qkv_ld, z_ld, a_ld, b_ld, out_ld, k_heads, v_heads, head_dim, qkv_dim;
    float rms_eps;
    int32_t total_tokens, chunk_len, nchunks, gate_sigmoid;
  } p{};
  p.max_seqs = a.seqs.max_seqs;
  p.rows = a.step.rows;
  p.fixed_stride = a.fixed_stride;
  p.conv_offset = a.layer_state_offset;
  p.ssm_offset = a.layer_state_offset + conv_bytes;
  p.save_step_stride = a.save_step_stride;
  p.has_save = a.save_steps ? 1 : 0;
  p.save_max_steps = a.save_max_steps;
  p.has_a_log_f32 = a.a_log ? 1 : 0;
  p.has_dt_bias_f32 = a.dt_bias_f32 ? 1 : 0;
  p.has_norm_f32 = a.norm_weight_f32 ? 1 : 0;
  p.qkv_ld = a.qkv_ld;
  p.z_ld = a.z_ld;
  p.a_ld = a.a_ld;
  p.b_ld = a.b_ld;
  p.out_ld = a.out_ld;
  p.k_heads = a.shape.k_heads;
  p.v_heads = a.shape.v_heads;
  p.head_dim = a.shape.head_dim;
  p.qkv_dim = a.shape.qkv_dim();
  p.rms_eps = a.shape.rms_eps;
  p.total_tokens = a.step.tokens;
  p.gate_sigmoid = a.shape.gate_sigmoid ? 1 : 0;

  const void* dummy = a.out;
  const bool conv_qk_aligned =
      a.shape.conv_kernel == 4 && (p.qkv_dim & 127) == 0 && (p.qkv_ld & 3) == 0 &&
      !(reinterpret_cast<uintptr_t>(a.qkv) & 7u) && !(reinterpret_cast<uintptr_t>(a.conv_weight) & 7u) &&
      !(reinterpret_cast<uintptr_t>(a.fixed_data) & 7u) && ((p.fixed_stride & 7u) == 0) &&
      ((p.conv_offset & 7u) == 0) &&
      (!a.save_steps || (!(reinterpret_cast<uintptr_t>(a.save_steps) & 7u) && (p.save_step_stride & 7u) == 0));
  const bool fused_decode = a.step.decode && p.rows >= 1 && p.rows <= 8 && p.total_tokens == p.rows &&
                            !a.save_steps && conv_qk_aligned;
  const bool fused_verify = !a.step.decode && p.rows == 1 && p.total_tokens >= 1 && p.total_tokens <= 4 &&
                            (!a.save_steps || p.save_max_steps <= 4) && conv_qk_aligned;
  const bool fused = fused_decode || fused_verify;
  const int conv_nchunks = (p.rows == 1 && !a.save_steps && a.step.tokens >= 64)
                               ? std::min(16, backend::div_up(a.step.tokens, 64))
                               : 0;
  const size_t halo_bytes = static_cast<size_t>(conv_nchunks) * 3u * static_cast<size_t>(p.qkv_dim) * sizeof(uint16_t);
  void* halo_buf = conv_nchunks > 0 ? mtl::scratch_buffer(s, "gdn_ws", halo_bytes) : nullptr;
  if (halo_buf) {
    p.nchunks = conv_nchunks;
    p.chunk_len = backend::div_up(a.step.tokens, conv_nchunks);
    const uint32_t cb256 = backend::div_up<uint32_t>(static_cast<uint32_t>(p.qkv_dim), 256);
    {
      mtl::BufferArg bufs[6] = {
          {0, a.step.row_seq}, {1, a.step.row_ntok}, {2, a.step.row_tok0},
          {3, a.fixed_data},   {4, a.qkv},           {5, halo_buf},
      };
      mtl::BytesArg bytes[1] = {{6, &p, sizeof(p)}};
      mtl::Dispatch d;
      d.library_name = kLib;
      d.msl_source = kAttnGdnMsl;
      d.kernel_name = "gdn_conv1d_save_halo_k";
      d.grid[0] = cb256;
      d.grid[1] = static_cast<uint32_t>(conv_nchunks);
      d.tg[0] = 256;
      d.bufs = bufs;
      d.num_bufs = 6;
      d.bytes = bytes;
      d.num_bytes = 1;
      TS_RETURN_IF_ERROR(mtl::dispatch(s, d));
    }
    {
      mtl::BufferArg bufs[6] = {
          {0, a.step.row_seq}, {1, a.step.row_ntok}, {2, a.step.row_tok0},
          {3, a.conv_weight},  {4, a.qkv},           {5, halo_buf},
      };
      mtl::BytesArg bytes[1] = {{6, &p, sizeof(p)}};
      mtl::Dispatch d;
      d.library_name = kLib;
      d.msl_source = kAttnGdnMsl;
      d.kernel_name = "gdn_conv1d_silu_prefill_rev_k";
      d.grid[0] = cb256;
      d.grid[1] = static_cast<uint32_t>(conv_nchunks);
      d.tg[0] = 256;
      d.bufs = bufs;
      d.num_bufs = 6;
      d.bytes = bytes;
      d.num_bytes = 1;
      TS_RETURN_IF_ERROR(mtl::dispatch(s, d));
    }
  } else {
    mtl::BufferArg bufs[7] = {
        {0, a.step.row_seq},
        {1, a.step.row_ntok},
        {2, a.step.row_tok0},
        {3, a.fixed_data},
        {4, a.save_steps ? a.save_steps : dummy},
        {5, a.conv_weight},
        {6, a.qkv},
    };
    mtl::BytesArg bytes[1] = {{7, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kAttnGdnMsl;
    d.kernel_name = fused_decode ? "gdn_conv_qk_decode_k"
                                 : (fused_verify ? "gdn_conv_qk_verify_k" : "gdn_conv1d_silu_k");
    d.tg[0] = fused ? 32 : 256;
    d.grid[0] = fused ? static_cast<uint32_t>(p.qkv_dim / 128)
                      : backend::div_up<uint32_t>(static_cast<uint32_t>(p.qkv_dim), 256);
    d.grid[1] = static_cast<uint32_t>(p.rows);
    d.bufs = bufs;
    d.num_bufs = 7;
    d.bytes = bytes;
    d.num_bytes = 1;
    TS_RETURN_IF_ERROR(mtl::dispatch(s, d));
  }

  const void* a_log_ptr = a.a_log ? static_cast<const void*>(a.a_log) : static_cast<const void*>(a.a_log_bf16);
  const void* dt_ptr = a.dt_bias_f32 ? static_cast<const void*>(a.dt_bias_f32) : static_cast<const void*>(a.dt_bias);
  const void* nw_ptr = a.norm_weight_f32 ? static_cast<const void*>(a.norm_weight_f32)
                                         : static_cast<const void*>(a.norm_weight);

  if (!fused) {
    mtl::BufferArg bufs[1] = {{0, a.qkv}};
    mtl::BytesArg bytes[1] = {{1, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kAttnGdnMsl;
    d.kernel_name = "gdn_qk_l2norm_k";
    d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(p.k_heads * a.step.tokens), 4);
    d.tg[0] = 128;
    d.bufs = bufs;
    d.num_bufs = 1;
    d.bytes = bytes;
    d.num_bytes = 1;
    TS_RETURN_IF_ERROR(mtl::dispatch(s, d));
  }

  bool wy_done = false;
  if (p.rows == 1 && !a.save_steps && a.step.tokens >= 64) {
    const int nchunks = backend::div_up(a.step.tokens, 32);
    const size_t w_bytes = static_cast<size_t>(p.v_heads) * nchunks * 32 * 128 * sizeof(uint16_t);
    const size_t u_bytes = w_bytes;
    const size_t m_bytes = static_cast<size_t>(p.v_heads) * nchunks * 32 * 32 * sizeof(uint16_t);
    const size_t g_bytes = static_cast<size_t>(p.v_heads) * nchunks * 32 * sizeof(float);
    const size_t total_ws = w_bytes + u_bytes + m_bytes + g_bytes;
    auto* wy_ws = total_ws <= 256u * 1024u * 1024u
                      ? static_cast<uint8_t*>(mtl::scratch_buffer(s, "gdn_ws", total_ws))
                      : nullptr;
    if (wy_ws) {
      p.nchunks = nchunks;
      void* W_buf = wy_ws;
      void* U_buf = wy_ws + w_bytes;
      void* M_buf = wy_ws + w_bytes + u_bytes;
      void* G_buf = wy_ws + w_bytes + u_bytes + m_bytes;
      {
        mtl::BufferArg bufs[12] = {
            {0, a.step.row_seq}, {1, a.step.row_ntok}, {2, a.step.row_tok0},
            {3, a_log_ptr},      {4, dt_ptr},          {5, a.qkv},
            {6, a.a},            {7, a.b},             {8, W_buf},
            {9, U_buf},          {10, M_buf},          {11, G_buf},
        };
        mtl::BytesArg bytes[1] = {{12, &p, sizeof(p)}};
        mtl::Dispatch d;
        d.library_name = kLib;
        d.msl_source = kAttnGdnMsl;
        d.kernel_name = "gdn_wy_prep_k";
        d.grid[0] = static_cast<uint32_t>(p.v_heads);
        d.grid[1] = static_cast<uint32_t>(nchunks);
        d.tg[0] = 128;
        d.bufs = bufs;
        d.num_bufs = 12;
        d.bytes = bytes;
        d.num_bytes = 1;
        TS_RETURN_IF_ERROR(mtl::dispatch(s, d));
      }
      {
        mtl::BufferArg bufs[10] = {
            {0, a.step.row_seq}, {1, a.step.row_ntok}, {2, a.step.row_tok0},
            {3, a.fixed_data},   {4, a.qkv},           {5, a.out},
            {6, W_buf},          {7, U_buf},           {8, M_buf},
            {9, G_buf},
        };
        mtl::BytesArg bytes[1] = {{10, &p, sizeof(p)}};
        mtl::Dispatch d;
        d.library_name = kLib;
        d.msl_source = kAttnGdnMsl;
        d.kernel_name = "gdn_wy_scan_k";
        d.grid[0] = static_cast<uint32_t>(p.v_heads * 4);
        d.tg[0] = 128;
        d.bufs = bufs;
        d.num_bufs = 10;
        d.bytes = bytes;
        d.num_bytes = 1;
        TS_RETURN_IF_ERROR(mtl::dispatch(s, d));
      }
      wy_done = true;
    }
  }

  if (!wy_done) {
    mtl::BufferArg bufs[11] = {
        {0, a.step.row_seq},
        {1, a.step.row_ntok},
        {2, a.step.row_tok0},
        {3, a.fixed_data},
        {4, a.save_steps ? a.save_steps : dummy},
        {5, a_log_ptr},
        {6, dt_ptr},
        {7, a.qkv},
        {8, a.a},
        {9, a.b},
        {10, a.out},
    };
    mtl::BytesArg bytes[1] = {{11, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kAttnGdnMsl;
    if (p.rows <= 2 && !a.save_steps) {
      d.kernel_name = "gdn_recurrence_prefill_d8_k";
      d.grid[0] = static_cast<uint32_t>(p.v_heads * 8);
      d.tg[0] = 64;
    } else {
      d.kernel_name = "gdn_recurrence_prefill_d4_k";
      d.grid[0] = static_cast<uint32_t>(p.v_heads * 4);
      d.tg[0] = 128;
    }
    d.grid[1] = static_cast<uint32_t>(p.rows);
    d.bufs = bufs;
    d.num_bufs = 11;
    d.bytes = bytes;
    d.num_bytes = 1;
    TS_RETURN_IF_ERROR(mtl::dispatch(s, d));
  }

  {
    mtl::BufferArg bufs[3] = {{0, nw_ptr}, {1, a.z}, {2, a.out}};
    mtl::BytesArg bytes[1] = {{3, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kAttnGdnMsl;
    d.kernel_name = "gdn_out_norm_gate_k";
    d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(p.v_heads * a.step.tokens), 4);
    d.tg[0] = 128;
    d.bufs = bufs;
    d.num_bufs = 3;
    d.bytes = bytes;
    d.num_bytes = 1;
    return mtl::dispatch(s, d);
  }
}

bool gdn_supports_commit_replay() { return true; }

Status gdn_commit_replay(backend::Stream& s, const GdnCommitArgs& a) {
  if (!a.fixed_data || !a.save_steps || a.batch < 1 || a.batch > 8 || a.num_gdn_layers < 1 || a.shape.head_dim != 128)
    return invalid_argument("metal gdn_commit_replay: bad arguments");
  if (a.save_max_steps < 1 || a.save_max_steps >= kMaxReplaySteps)
    return invalid_argument("metal gdn_commit_replay: invalid replay capacity");
  struct {
    uint64_t fixed_stride, save_step_stride, layer_state_bytes, ssm_offset, conv_bytes;
    int32_t num_gdn_layers, v_heads, save_max_steps;
    int32_t seqs[8];
    int32_t m_steps[8];
  } p{};
  p.fixed_stride = a.fixed_stride;
  p.save_step_stride = a.save_step_stride;
  p.layer_state_bytes = a.shape.layer_state_bytes();
  p.ssm_offset = (a.shape.conv_state_bytes() + 255) / 256 * 256;
  p.conv_bytes = a.shape.conv_state_bytes();
  p.num_gdn_layers = a.num_gdn_layers;
  p.v_heads = a.shape.v_heads;
  p.save_max_steps = a.save_max_steps;
  for (int i = 0; i < a.batch; ++i) {
    if (a.m_steps[i] > a.save_max_steps + 1)
      return invalid_argument("metal gdn_commit_replay: accepted prefix exceeds replay capacity");
    p.seqs[i] = a.seqs[i];
    p.m_steps[i] = a.m_steps[i];
  }
  mtl::BufferArg bufs[2] = {{0, a.fixed_data}, {1, a.save_steps}};
  mtl::BytesArg bytes[1] = {{2, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kAttnGdnMsl;
  d.kernel_name = "gdn_commit_replay_k";
  d.grid[0] = static_cast<uint32_t>(a.shape.v_heads * 4 + 1);
  d.grid[1] = static_cast<uint32_t>(a.batch * a.num_gdn_layers);
  d.tg[0] = 128;
  d.bufs = bufs;
  d.num_bufs = 2;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

}  // namespace blocks
}  // namespace ts
