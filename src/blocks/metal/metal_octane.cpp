// Clean-room Apple Metal runtime decode, 2D-WHT, GEMV, grouped prefill GEMM, and MoE kernels for Octane (kOctane).
#include "blocks/octane_ops.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "backend/metal/metal_backend.h"
#include "blocks/gemm_bf16.h"

namespace ts {
namespace blocks {
namespace {

namespace mtl = backend::metal;

constexpr const char* kOctaneLib = "octane_v1";

constexpr const char* kOctaneMsl = R"msl(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct OctaneMeta {
  uint64_t bit_offset_bytes;
  uint64_t seed_in;
  uint64_t seed_out;
  uint16_t scale_f16;
  uint8_t  bpw_quarters;
  uint8_t  codec_version;
  uint8_t  state_bits;
  uint8_t  tile_m;
  uint8_t  tile_k;
  uint8_t  reserved;
};

struct MoeTile {
  int32_t expert;
  int32_t begin;
  int32_t rows;
  int32_t pad;
};

inline float bf16_to_f32(uint16_t u) {
  return as_type<float>(uint32_t(u) << 16);
}

inline uint16_t f32_to_bf16(float f) {
  uint32_t u = as_type<uint32_t>(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x0040u);
  uint32_t r = 0x7fffu + ((u >> 16) & 1u);
  return uint16_t((u + r) >> 16);
}

inline float f16_bits_to_f32(uint16_t h) {
  return float(as_type<half>(h));
}

inline float silu_f(float v) {
  return v * (1.0f / (1.0f + exp(-v)));
}

inline uint32_t pow2_div(uint32_t n) {
  return (n == 0u) ? 1u : (n & (~n + 1u));
}

inline float rademacher_sign(uint64_t seed, uint32_t idx) {
  uint64_t z = seed + uint64_t(idx + 1u) * 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  z = z ^ (z >> 31);
  return (z & 1ULL) ? 1.0f : -1.0f;
}

inline uint32_t hash_state_1024(uint32_t st) {
  return (((st * 0x9E3779B1u) ^ (st >> 5)) >> 22) & 1023u;
}

inline int octane_bit_end(int tk, int t, int bq) {
  const int base = bq >> 2;
  const int rem = bq & 3;
  const int r = t & 3;
  int extra = 0;
  if (rem == 1) extra = 1;
  else if (rem == 2) extra = (r < 2) ? 1 : 2;
  else if (rem == 3) extra = (r < 3) ? (r + 1) : 3;
  return tk * (64 * bq) + (t >> 2) * bq + (r + 1) * base + extra;
}

inline uint32_t octane_read_state(const device uint8_t* stream, int bit_end, int L, uint32_t state_mask) {
  const int b0 = bit_end - L;
  if (b0 >= 0) {
    const int byte_idx = b0 >> 3;
    const int bit_off = b0 & 7;
    uint32_t w = (uint32_t(stream[byte_idx]) << 16) |
                 (uint32_t(stream[byte_idx + 1]) << 8);
    if (bit_off + L > 16) w |= uint32_t(stream[byte_idx + 2]);
    return (w >> (24 - bit_off - L)) & state_mask;
  }
  uint32_t st = 0u;
  for (int bp = 0; bp < bit_end; ++bp) {
    const uint32_t bit = (stream[bp >> 3] >> (7 - (bp & 7))) & 1u;
    st = (st << 1) | bit;
  }
  return st & state_mask;
}

inline uint32_t octane_bswap32(uint32_t x) {
  return ((x & 0x000000FFu) << 24) | ((x & 0x0000FF00u) << 8) |
         ((x & 0x00FF0000u) >> 8)  | ((x & 0xFF000000u) >> 24);
}

inline uint32_t octane_bswap32_fast(uint32_t x) {
  uchar4 b = as_type<uchar4>(x);
  return as_type<uint32_t>(b.wzyx);
}

inline uint32_t octane_funnelshift_l(uint32_t hi, uint32_t lo, int shift) {
  return (shift == 0) ? hi : ((hi << shift) | (lo >> (32 - shift)));
}

struct OctaneBqParams {
  int e0, e1, e2, e3;
  int e0_m12, d1, d2, d3;
};

inline OctaneBqParams make_bq_params(int bq) {
  const int base = bq >> 2;
  const int rem = bq & 3;
  OctaneBqParams p;
  p.e0 = base + (rem >= 1 ? 1 : 0);
  p.e1 = 2 * base + (rem == 0 ? 0 : (rem <= 2 ? 1 : 2));
  p.e2 = 3 * base + (rem == 0 ? 0 : (rem == 1 ? 1 : (rem == 2 ? 2 : 3)));
  p.e3 = bq;
  p.e0_m12 = p.e0 - 12;
  p.d1 = p.e1 - p.e0;
  p.d2 = p.e2 - p.e0;
  p.d3 = p.e3 - p.e0;
  return p;
}

template <typename LutPtr>
inline half4 octane_decode4_f16_generic(const device uint8_t* stream, int row_stream_bytes, int bit_start,
                                        int bq, int L, uint32_t state_mask,
                                        LutPtr lut) {
  const int base = bq >> 2;
  const int rem = bq & 3;
  const int e0 = base + (rem >= 1 ? 1 : 0);
  const int e1 = 2 * base + (rem == 0 ? 0 : (rem <= 2 ? 1 : 2));
  const int e2 = 3 * base + (rem == 0 ? 0 : (rem == 1 ? 1 : (rem == 2 ? 2 : 3)));
  const int e3 = bq;
  const int b_first = bit_start + e0 - L;
  const int word_idx = b_first >> 5;
  if (b_first >= 0 && ((word_idx + 2) << 2) <= row_stream_bytes) {
    const device uint32_t* s32 = reinterpret_cast<const device uint32_t*>(stream);
    const uint64_t hi = uint64_t(octane_bswap32_fast(s32[word_idx]));
    const uint64_t lo = uint64_t(octane_bswap32_fast(s32[word_idx + 1]));
    const uint64_t win = (hi << 32) | lo;
    const int sh0 = 64 - (b_first & 31) - L;
    return half4(
        lut[uint32_t(win >> sh0) & state_mask],
        lut[uint32_t(win >> (sh0 - (e1 - e0))) & state_mask],
        lut[uint32_t(win >> (sh0 - (e2 - e0))) & state_mask],
        lut[uint32_t(win >> (sh0 - (e3 - e0))) & state_mask]);
  }
  return half4(
      lut[octane_read_state(stream, bit_start + e0, L, state_mask)],
      lut[octane_read_state(stream, bit_start + e1, L, state_mask)],
      lut[octane_read_state(stream, bit_start + e2, L, state_mask)],
      lut[octane_read_state(stream, bit_start + e3, L, state_mask)]);
}

inline void wht_radix8_inplace(thread float v[8]) {
  float a0 = v[0] + v[1], a1 = v[0] - v[1];
  float a2 = v[2] + v[3], a3 = v[2] - v[3];
  float a4 = v[4] + v[5], a5 = v[4] - v[5];
  float a6 = v[6] + v[7], a7 = v[6] - v[7];
  float b0 = a0 + a2, b2 = a0 - a2;
  float b1 = a1 + a3, b3 = a1 - a3;
  float b4 = a4 + a6, b6 = a4 - a6;
  float b5 = a5 + a7, b7 = a5 - a7;
  v[0] = b0 + b4; v[4] = b0 - b4;
  v[1] = b1 + b5; v[5] = b1 - b5;
  v[2] = b2 + b6; v[6] = b2 - b6;
  v[3] = b3 + b7; v[7] = b3 - b7;
}

inline float4 wht_radix4_f4(float4 v) {
  const float a0 = v.x + v.y, a1 = v.x - v.y;
  const float a2 = v.z + v.w, a3 = v.z - v.w;
  return float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
}

inline void wht_radix4_inplace(thread float& v0, thread float& v1, thread float& v2, thread float& v3) {
  const float a0 = v0 + v1, a1 = v0 - v1;
  const float a2 = v2 + v3, a3 = v2 - v3;
  v0 = a0 + a2; v1 = a1 + a3;
  v2 = a0 - a2; v3 = a1 - a3;
}

inline void wht_shared_inplace(threadgroup float* s_buf, int n_blk, int tid, int bdim) {
  const int lane = tid & 31;
  if (bdim == 256 && n_blk == 2048) {
    float v[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      float x = s_buf[(k << 8) + tid];
      #pragma unroll
      for (int h = 1; h < 32; h <<= 1) {
        const float p = simd_shuffle_xor(x, ushort(h));
        x = (lane & h) ? (p - x) : (x + p);
      }
      v[k] = x;
    }
    wht_radix8_inplace(v);
    #pragma unroll
    for (int k = 0; k < 8; ++k) s_buf[(k << 8) + tid] = v[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int base = ((tid >> 5) << 8) + lane;
    #pragma unroll
    for (int w = 0; w < 8; ++w) v[w] = s_buf[base + (w << 5)];
    wht_radix8_inplace(v);
    #pragma unroll
    for (int w = 0; w < 8; ++w) s_buf[base + (w << 5)] = v[w];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return;
  }
  if (bdim == 256 && n_blk == 1024) {
    float v[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      float x = s_buf[(k << 8) + tid];
      #pragma unroll
      for (int h = 1; h < 32; h <<= 1) {
        const float p = simd_shuffle_xor(x, ushort(h));
        x = (lane & h) ? (p - x) : (x + p);
      }
      v[k] = x;
    }
    const float a0 = v[0] + v[1], a1 = v[0] - v[1];
    const float a2 = v[2] + v[3], a3 = v[2] - v[3];
    s_buf[(0 << 8) + tid] = a0 + a2;
    s_buf[(1 << 8) + tid] = a1 + a3;
    s_buf[(2 << 8) + tid] = a0 - a2;
    s_buf[(3 << 8) + tid] = a1 - a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128) {
      const int base = ((tid >> 5) << 8) + lane;
      float u[8];
      #pragma unroll
      for (int w = 0; w < 8; ++w) u[w] = s_buf[base + (w << 5)];
      wht_radix8_inplace(u);
      #pragma unroll
      for (int w = 0; w < 8; ++w) s_buf[base + (w << 5)] = u[w];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return;
  }
  if (bdim == 256 && n_blk == 512) {
    float v0 = s_buf[tid];
    float v1 = s_buf[256 + tid];
    #pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
      const float p0 = simd_shuffle_xor(v0, ushort(h));
      v0 = (lane & h) ? (p0 - v0) : (v0 + p0);
      const float p1 = simd_shuffle_xor(v1, ushort(h));
      v1 = (lane & h) ? (p1 - v1) : (v1 + p1);
    }
    s_buf[tid] = v0 + v1;
    s_buf[256 + tid] = v0 - v1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64) {
      const int base = ((tid >> 5) << 8) + lane;
      float u[8];
      #pragma unroll
      for (int w = 0; w < 8; ++w) u[w] = s_buf[base + (w << 5)];
      wht_radix8_inplace(u);
      #pragma unroll
      for (int w = 0; w < 8; ++w) s_buf[base + (w << 5)] = u[w];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return;
  }
  for (int base = tid; base < n_blk; base += bdim) {
    float v = s_buf[base];
    #pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
      if (h < n_blk) {
        const float partner = simd_shuffle_xor(v, ushort(h));
        v = (lane & h) ? (partner - v) : (v + partner);
      }
    }
    s_buf[base] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int half_n = n_blk >> 1;
  for (int s = 5; (1 << s) < n_blk; ++s) {
    const int h = 1 << s;
    const int mask = h - 1;
    for (int idx = tid; idx < half_n; idx += bdim) {
      const int g = idx >> s;
      const int j = idx & mask;
      const int pos = (g << (s + 1)) | j;
      const float u = s_buf[pos];
      const float v = s_buf[pos + h];
      s_buf[pos] = u + v;
      s_buf[pos + h] = u - v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ---- Dense E = 1 kernels ----

struct WhtInParams {
  int32_t ldx;
  int32_t ld_out;
  int32_t tokens;
  int32_t N;
  int32_t out_bf16;
};

kernel void octane_wht_in_k(
    const device uint16_t* x [[buffer(0)]],
    device uint8_t* out_raw [[buffer(1)]],
    const device OctaneMeta* meta [[buffer(2)]],
    constant WhtInParams& p [[buffer(3)]],
    threadgroup float* s_buf [[threadgroup(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 bdim3 [[threads_per_threadgroup]]) {
  const uint bdim = bdim3.x;
  const int tok = int(tgid.y);
  if (tok >= p.tokens) return;
  const uint64_t seed = meta->seed_in;
  const int n_blk = int(pow2_div(uint32_t(p.N)));
  const int base = int(tgid.x) * n_blk;
  if (base >= p.N) return;

  const device uint16_t* x_row = x + size_t(tok) * p.ldx + base;
  device float* o_f32 = reinterpret_cast<device float*>(out_raw) + size_t(tok) * p.ld_out + base;
  device uint16_t* o_bf16 = reinterpret_cast<device uint16_t*>(out_raw) + size_t(tok) * p.ld_out + base;

  if (seed == 0ULL || n_blk < 16) {
    for (int i = int(tid); i < n_blk; i += int(bdim)) {
      if (p.out_bf16) o_bf16[i] = x_row[i];
      else o_f32[i] = bf16_to_f32(x_row[i]);
    }
    return;
  }

  for (int i = int(tid); i < n_blk; i += int(bdim)) {
    s_buf[i] = bf16_to_f32(x_row[i]) * rademacher_sign(seed, uint32_t(base + i));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  wht_shared_inplace(s_buf, n_blk, int(tid), int(bdim));

  const float inv_sqrt = rsqrt(float(n_blk));
  for (int i = int(tid); i < n_blk; i += int(bdim)) {
    const float v = s_buf[i] * inv_sqrt;
    if (p.out_bf16) o_bf16[i] = f32_to_bf16(v);
    else o_f32[i] = v;
  }
}

struct WhtOutParams {
  int32_t ld_in;
  int32_t ldy;
  int32_t ld_res;
  int32_t tokens;
  int32_t M;
  int32_t y_f32;
  int32_t has_res;
};

kernel void octane_wht_out_k(
    const device float* y_rot [[buffer(0)]],
    device uint8_t* y_raw [[buffer(1)]],
    const device uint8_t* res_raw [[buffer(2)]],
    const device OctaneMeta* meta [[buffer(3)]],
    constant WhtOutParams& p [[buffer(4)]],
    threadgroup float* s_buf [[threadgroup(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 bdim3 [[threads_per_threadgroup]]) {
  const uint bdim = bdim3.x;
  const int tok = int(tgid.y);
  if (tok >= p.tokens) return;
  const uint64_t seed = meta->seed_out;
  const int n_blk = int(pow2_div(uint32_t(p.M)));
  const int base = int(tgid.x) * n_blk;
  if (base >= p.M) return;

  const device float* in_row = y_rot + size_t(tok) * p.ld_in + base;
  const size_t out_off = size_t(tok) * p.ldy + base;
  const size_t res_off = p.has_res ? (size_t(tok) * p.ld_res + base) : 0u;

  auto load_res = [&](size_t idx) -> float {
    if (p.y_f32) return reinterpret_cast<const device float*>(res_raw)[idx];
    return bf16_to_f32(reinterpret_cast<const device uint16_t*>(res_raw)[idx]);
  };
  auto store_y = [&](size_t idx, float v) {
    if (p.y_f32) reinterpret_cast<device float*>(y_raw)[idx] = v;
    else reinterpret_cast<device uint16_t*>(y_raw)[idx] = f32_to_bf16(v);
  };

  if (seed == 0ULL || n_blk < 16) {
    for (int i = int(tid); i < n_blk; i += int(bdim)) {
      float v = in_row[i];
      if (p.has_res) v += load_res(res_off + i);
      store_y(out_off + i, v);
    }
    return;
  }

  for (int i = int(tid); i < n_blk; i += int(bdim)) s_buf[i] = in_row[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  wht_shared_inplace(s_buf, n_blk, int(tid), int(bdim));

  const float inv_sqrt = rsqrt(float(n_blk));
  for (int i = int(tid); i < n_blk; i += int(bdim)) {
    float v = s_buf[i] * inv_sqrt * rademacher_sign(seed, uint32_t(base + i));
    if (p.has_res) v += load_res(res_off + i);
    store_y(out_off + i, v);
  }
}

struct GemvParams {
  int32_t M;
  int32_t K;
  int32_t ld_x;
  int32_t ld_y;
  int32_t tokens;
};

kernel void octane_gemv_rot_k(
    const device uint8_t* w_bits [[buffer(0)]],
    const device OctaneMeta* meta [[buffer(1)]],
    const device float* lut1024 [[buffer(2)]],
    const device float* x_rot [[buffer(3)]],
    device float* y_rot [[buffer(4)]],
    constant GemvParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float s_lut[1024];
  for (int i = int(tid); i < 1024; i += 256) s_lut[i] = lut1024[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int tm = int(tgid.x);
  const int dr = int(tid >> 4);
  const int dc = int(tid & 15u);
  const int row = tm * 16 + dr;
  if (row >= p.M) return;

  const OctaneMeta m = *meta;
  const float scale = f16_bits_to_f32(m.scale_f16);
  const int bq = int(m.bpw_quarters);
  const int L = int(m.state_bits);
  const uint32_t state_mask = (1u << L) - 1u;
  const int n_tiles_k = p.K >> 4;
  const size_t tile_bytes = size_t(bq) * 8u;
  const device uint8_t* row_stream = w_bits + m.bit_offset_bytes + size_t(tm) * n_tiles_k * tile_bytes;

  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  if (scale != 0.0f) {
    const int t_in_tile = (dr << 4) | dc;
    for (int tk = 0; tk < n_tiles_k; ++tk) {
      const int bit_end = octane_bit_end(tk, t_in_tile, bq);
      const uint32_t st = octane_read_state(row_stream, bit_end, L, state_mask);
      const float wv = s_lut[hash_state_1024(st)];
      const int col = (tk << 4) | dc;
      for (int b = 0; b < p.tokens; ++b) {
        acc[b] = fma(wv, x_rot[size_t(b) * p.ld_x + col], acc[b]);
      }
    }
  }

  for (int b = 0; b < p.tokens; ++b) {
    float v = acc[b];
    v += simd_shuffle_xor(v, ushort(8));
    v += simd_shuffle_xor(v, ushort(4));
    v += simd_shuffle_xor(v, ushort(2));
    v += simd_shuffle_xor(v, ushort(1));
    if (dc == 0) y_rot[size_t(b) * p.ld_y + row] = v * scale;
  }
}

struct DequantParams {
  int32_t M;
  int32_t K;
};

kernel void octane_dequant_rot_bf16_k(
    const device uint8_t* w_bits [[buffer(0)]],
    const device OctaneMeta* meta [[buffer(1)]],
    const device float* lut1024 [[buffer(2)]],
    device uint16_t* w_bf16 [[buffer(3)]],
    constant DequantParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float s_lut[1024];
  for (int i = int(tid); i < 1024; i += 256) s_lut[i] = lut1024[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int tm = int(tgid.x);
  const int tk = int(tgid.y);
  const int dr = int(tid >> 4);
  const int dc = int(tid & 15u);
  const int row = tm * 16 + dr;
  const int col = tk * 16 + dc;
  if (row >= p.M || col >= p.K) return;

  const OctaneMeta m = *meta;
  const float scale = f16_bits_to_f32(m.scale_f16);
  if (scale == 0.0f) {
    w_bf16[size_t(row) * p.K + col] = 0u;
    return;
  }
  const int bq = int(m.bpw_quarters);
  const int L = int(m.state_bits);
  const uint32_t state_mask = (1u << L) - 1u;
  const int n_tiles_k = p.K >> 4;
  const size_t tile_bytes = size_t(bq) * 8u;
  const device uint8_t* row_stream = w_bits + m.bit_offset_bytes + size_t(tm) * n_tiles_k * tile_bytes;

  const int bit_end = octane_bit_end(tk, int(tid), bq);
  const uint32_t st = octane_read_state(row_stream, bit_end, L, state_mask);
  const float wv = scale * s_lut[hash_state_1024(st)];
  w_bf16[size_t(row) * p.K + col] = f32_to_bf16(wv);
}

struct SwigluFuseParams {
  int32_t ldy;
  int32_t tokens;
  int32_t N;
};

kernel void octane_swiglu_fuse_k(
    const device float* gate [[buffer(0)]],
    const device float* up [[buffer(1)]],
    device uint16_t* out [[buffer(2)]],
    constant SwigluFuseParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  const int idx = int(gid);
  const int total = p.tokens * p.N;
  if (idx >= total) return;
  const int tok = idx / p.N;
  const int col = idx % p.N;
  out[size_t(tok) * p.ldy + col] = f32_to_bf16(silu_f(gate[idx]) * up[idx]);
}

// ---- MoE WHT_in -> FP16 (supports decode, fused 64-bit dedup, and grouped prefill gather) ----

struct MoeWhtInF16Params {
  int32_t ldx;
  int32_t tokens;
  int32_t top_k;
  int32_t K;
  int32_t is_down;
  int32_t do_dedup;
  int32_t is_grouped;
};

kernel void octane_moe_wht_in_f16_k(
    const device uint16_t* x [[buffer(0)]],
    const device int32_t* topk_ids [[buffer(1)]],
    const device OctaneMeta* metas [[buffer(2)]],
    device half* x_rot_f16 [[buffer(3)]],
    const device int32_t* expert_tks [[buffer(4)]],
    device int32_t* u_expert [[buffer(5)]],
    device uint64_t* u_mask [[buffer(6)]],
    device int32_t* u_num [[buffer(7)]],
    constant MoeWhtInF16Params& p [[buffer(8)]],
    threadgroup float* s_buf [[threadgroup(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 bdim3 [[threads_per_threadgroup]]) {
  const uint bdim = bdim3.x;
  const int idx = int(tgid.y);
  const int total_slots = p.tokens * p.top_k;
  if (idx >= total_slots) return;

  // Fused on-GPU 64-bit unique-expert dedup for decode B=2..8 (total_slots <= 64).
  if (p.do_dedup != 0 && tgid.x == 0u && idx == 0 && tid < 32u) {
    if (total_slots <= 32) {
      const int my_e = (int(tid) < total_slots) ? topk_ids[tid] : -1;
      int n = 0;
      for (int s = 0; s < total_slots; ++s) {
        const int ed = simd_shuffle(my_e, ushort(s));
        const uint32_t mask = uint32_t(simd_vote::vote_t(simd_ballot(my_e == ed)));
        if (ed >= 0 && ((mask & ((1u << s) - 1u)) == 0u)) {
          if (tid == 0u) {
            u_expert[n] = ed;
            u_mask[n] = uint64_t(mask);
          }
          ++n;
        }
      }
      if (tid == 0u) {
        u_num[0] = n;
      }
    } else {
      const int e_lo = topk_ids[tid];
      const int e_hi = (int(tid) + 32 < total_slots) ? topk_ids[tid + 32] : -1;
      int n = 0;
      for (int s = 0; s < total_slots; ++s) {
        const int ed = (s < 32) ? simd_shuffle(e_lo, ushort(s)) : simd_shuffle(e_hi, ushort(s - 32));
        const uint32_t m_lo = uint32_t(simd_vote::vote_t(simd_ballot(e_lo == ed)));
        const uint32_t m_hi = uint32_t(simd_vote::vote_t(simd_ballot(e_hi == ed)));
        const uint64_t mask = uint64_t(m_lo) | (uint64_t(m_hi) << 32);
        if (ed >= 0 && ((mask & ((1ULL << s) - 1ULL)) == 0ULL)) {
          if (tid == 0u) {
            u_expert[n] = ed;
            u_mask[n] = mask;
          }
          ++n;
        }
      }
      if (tid == 0u) {
        u_num[0] = n;
      }
    }
  }

  const int slot = (p.is_grouped != 0) ? expert_tks[idx] : idx;
  const int e = topk_ids[slot];
  const uint64_t seed = metas[e].seed_in;
  const int n_blk = int(pow2_div(uint32_t(p.K)));
  const int base = int(tgid.x) * n_blk;
  if (base >= p.K) return;

  const device uint16_t* x_row = p.is_down
      ? (x + size_t(slot) * p.K + base)
      : (x + size_t(slot / p.top_k) * p.ldx + base);
  device half* o_row = x_rot_f16 + size_t(idx) * p.K + base;

  if (seed == 0ULL || n_blk < 16) {
    for (int i = int(tid); i < n_blk; i += int(bdim)) o_row[i] = half(bf16_to_f32(x_row[i]));
    return;
  }

  // 1-barrier vectorized BF16(ushort4) load + Rademacher + WHT-2048 + FP16(half4) store (tg=128).
  if (bdim == 128u && n_blk == 2048 && (p.is_down != 0 || (p.ldx & 3) == 0)) {
    const int lane = int(tid & 31u);
    const int warp = int(tid >> 5);
    const device ushort4* x4 = reinterpret_cast<const device ushort4*>(x_row);
    threadgroup float4* s_buf4 = reinterpret_cast<threadgroup float4*>(s_buf);
    float4 v[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int idx4 = (k << 7) + int(tid);
      const int col = base + (idx4 << 2);
      const ushort4 raw = x4[idx4];
      float4 r = wht_radix4_f4(float4(
          bf16_to_f32(raw.x) * rademacher_sign(seed, uint32_t(col + 0)),
          bf16_to_f32(raw.y) * rademacher_sign(seed, uint32_t(col + 1)),
          bf16_to_f32(raw.z) * rademacher_sign(seed, uint32_t(col + 2)),
          bf16_to_f32(raw.w) * rademacher_sign(seed, uint32_t(col + 3))));
      #pragma unroll
      for (int h = 1; h < 32; h <<= 1) {
        float pr;
        pr = simd_shuffle_xor(r.x, ushort(h)); r.x = (lane & h) ? (pr - r.x) : (r.x + pr);
        pr = simd_shuffle_xor(r.y, ushort(h)); r.y = (lane & h) ? (pr - r.y) : (r.y + pr);
        pr = simd_shuffle_xor(r.z, ushort(h)); r.z = (lane & h) ? (pr - r.z) : (r.z + pr);
        pr = simd_shuffle_xor(r.w, ushort(h)); r.w = (lane & h) ? (pr - r.w) : (r.w + pr);
      }
      v[k] = r;
    }
    {
      const float4 a0 = v[0] + v[1], a1 = v[0] - v[1];
      const float4 a2 = v[2] + v[3], a3 = v[2] - v[3];
      s_buf4[(0 << 7) + int(tid)] = a0 + a2;
      s_buf4[(1 << 7) + int(tid)] = a1 + a3;
      s_buf4[(2 << 7) + int(tid)] = a0 - a2;
      s_buf4[(3 << 7) + int(tid)] = a1 - a3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int base4 = (warp << 7) + lane;
    const float4 u0 = s_buf4[base4 +  0];
    const float4 u1 = s_buf4[base4 + 32];
    const float4 u2 = s_buf4[base4 + 64];
    const float4 u3 = s_buf4[base4 + 96];
    const float4 b0 = u0 + u1, b1 = u0 - u1;
    const float4 b2 = u2 + u3, b3 = u2 - u3;
    const float inv_sqrt_2048 = 0.02209708691207961f;
    device half4* o4 = reinterpret_cast<device half4*>(o_row);
    o4[base4 +  0] = half4((b0 + b2) * inv_sqrt_2048);
    o4[base4 + 32] = half4((b1 + b3) * inv_sqrt_2048);
    o4[base4 + 64] = half4((b0 - b2) * inv_sqrt_2048);
    o4[base4 + 96] = half4((b1 - b3) * inv_sqrt_2048);
    return;
  }

  // 1-barrier fused BF16 load + Rademacher + WHT-2048 + FP16 store.
  if (bdim == 256u && n_blk == 2048) {
    const int lane = int(tid & 31u);
    const int warp = int(tid >> 5);
    float v[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int pos = (k << 8) + int(tid);
      v[k] = bf16_to_f32(x_row[pos]) * rademacher_sign(seed, uint32_t(base + pos));
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      float val = v[k];
      #pragma unroll
      for (int h = 1; h < 32; h <<= 1) {
        const float pr = simd_shuffle_xor(val, ushort(h));
        val = (lane & h) ? (pr - val) : (val + pr);
      }
      v[k] = val;
    }
    wht_radix8_inplace(v);
    #pragma unroll
    for (int k = 0; k < 8; ++k) s_buf[(k << 8) + int(tid)] = v[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int wbase = (warp << 8) + lane;
    #pragma unroll
    for (int w = 0; w < 8; ++w) v[w] = s_buf[wbase + (w << 5)];
    wht_radix8_inplace(v);
    const float inv_sqrt_2048 = 0.02209708691207961f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) o_row[wbase + (w << 5)] = half(v[w] * inv_sqrt_2048);
    return;
  }

  // 1-barrier fused BF16 load + Rademacher + WHT-512 + FP16 store.
  if (bdim == 256u && n_blk == 512) {
    const int lane = int(tid & 31u);
    const int warp = int(tid >> 5);
    float v0 = bf16_to_f32(x_row[tid]) * rademacher_sign(seed, uint32_t(base + int(tid)));
    float v1 = bf16_to_f32(x_row[256u + tid]) * rademacher_sign(seed, uint32_t(base + 256 + int(tid)));
    #pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
      const float p0 = simd_shuffle_xor(v0, ushort(h));
      v0 = (lane & h) ? (p0 - v0) : (v0 + p0);
      const float p1 = simd_shuffle_xor(v1, ushort(h));
      v1 = (lane & h) ? (p1 - v1) : (v1 + p1);
    }
    s_buf[tid] = v0 + v1;
    s_buf[256u + tid] = v0 - v1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
      const int wbase = (warp << 8) + lane;
      float u[8];
      #pragma unroll
      for (int w = 0; w < 8; ++w) u[w] = s_buf[wbase + (w << 5)];
      wht_radix8_inplace(u);
      const float inv_sqrt_512 = 0.044194173824159216f;
      #pragma unroll
      for (int w = 0; w < 8; ++w) o_row[wbase + (w << 5)] = half(u[w] * inv_sqrt_512);
    }
    return;
  }

  for (int i = int(tid); i < n_blk; i += int(bdim)) {
    s_buf[i] = bf16_to_f32(x_row[i]) * rademacher_sign(seed, uint32_t(base + i));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  wht_shared_inplace(s_buf, n_blk, int(tid), int(bdim));
  const float inv_sqrt = rsqrt(float(n_blk));
  for (int i = int(tid); i < n_blk; i += int(bdim)) o_row[i] = half(s_buf[i] * inv_sqrt);
}

// ---- P2: High-Occupancy Decode GEMV for tokens == 1 (threadgroup s_lut + s_x staging, 256 threads/TG) ----

struct MoeGemvParams {
  int32_t total_slots;
  int32_t M;
  int32_t K;
};

template <int kRowsPerBlock, int kKWarps>
kernel void octane_moe_gemv_b1_t(
    const device uint8_t* w_bits [[buffer(0)]],
    const device OctaneMeta* metas [[buffer(1)]],
    const device uint16_t* lut4096_f16 [[buffer(2)]],
    const device int32_t* topk_ids [[buffer(3)]],
    const device half* x_rot_f16 [[buffer(4)]],
    device float* y_rot [[buffer(5)]],
    constant MoeGemvParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  constexpr int kThreads = kRowsPerBlock * kKWarps * 32;
  const int slot = int(tgid.y);
  if (slot >= p.total_slots) return;
  const int tm_base = int(tgid.x) * kRowsPerBlock;
  if (tm_base * 16 >= p.M) return;

  threadgroup half s_lut[4096];        // 8,192 B
  threadgroup uint4 s_x[256];          // 4,096 B (up to K=2048 FP16)
  threadgroup float s_red[kKWarps > 1 ? kRowsPerBlock : 1][kKWarps > 1 ? kKWarps : 1][kKWarps > 1 ? 16 : 1];

  const int e = topk_ids[slot];
  const OctaneMeta m = metas[e];
  const float scale = f16_bits_to_f32(m.scale_f16);

  if (scale == 0.0f) {
    if (int(tid) < kRowsPerBlock * 16) {
      const int row = tm_base * 16 + int(tid);
      if (row < p.M) y_rot[size_t(slot) * p.M + row] = 0.0f;
    }
    return;
  }

  const device uint4* xr_v4 = reinterpret_cast<const device uint4*>(x_rot_f16 + size_t(slot) * p.K);
  const int x_vec4_len = p.K >> 3;
  const bool use_sx = (x_vec4_len <= 256);

  {
    threadgroup uint4* s_lut4 = reinterpret_cast<threadgroup uint4*>(s_lut);
    const device uint4* g_lut4 = reinterpret_cast<const device uint4*>(lut4096_f16);
    #pragma unroll
    for (uint i = tid; i < 512u; i += uint(kThreads)) s_lut4[i] = g_lut4[i];
  }
  if (use_sx) {
    for (int i = int(tid); i < x_vec4_len; i += kThreads) s_x[i] = xr_v4[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int warp = int(tid >> 5);
  const int lane = int(tid & 31u);
  const int tr_local = warp / kKWarps;
  const int kw = warp % kKWarps;
  const int tm = tm_base + tr_local;
  const int row = lane >> 1;
  const int half_id = lane & 1;

  float acc = 0.0f;
  if (tm * 16 < p.M) {
    const int bq = int(m.bpw_quarters);
    const int L = int(m.state_bits);
    const int n_tiles_k = p.K >> 4;
    const int kt_per_warp = (n_tiles_k + kKWarps - 1) / kKWarps;
    const int kt0 = kw * kt_per_warp;
    const int kt1 = min(kt0 + kt_per_warp, n_tiles_k);
    const size_t tile_bytes = size_t(bq) * 8u;
    const int row_stream_bytes = int(size_t(n_tiles_k) * tile_bytes);
    const device uint8_t* row_stream = w_bits + m.bit_offset_bytes + size_t(tm) * row_stream_bytes;

    if (kt0 < kt1) {
      if (bq == 16 && L == 12) {
        const size_t off0 = size_t(kt0) << 7;
        uint32_t c_cur = (lane == 0 && kt0 > 0) ? uint32_t(row_stream[off0 - 1]) : 0u;
        const ushort src_lane = ushort((lane + 31) & 31);
        const device uint32_t* stream32 = reinterpret_cast<const device uint32_t*>(row_stream);
        uint32_t w_raw = stream32[(size_t(kt0) << 5) | uint32_t(lane)];
        for (int tk = kt0; tk < kt1; ++tk) {
          const uint32_t w_nxt = (tk + 1 < kt1) ? stream32[(size_t(tk + 1) << 5) | uint32_t(lane)] : 0u;
          const uint32_t w = octane_bswap32_fast(w_raw);
          w_raw = w_nxt;
          const uint32_t wp = simd_shuffle(w, src_lane);
          const uint32_t carry = (lane == 0) ? c_cur : (wp & 0xFFu);
          c_cur = wp & 0xFFu;
          const half4 w03 = half4(
              s_lut[((carry << 4) | (w >> 28)) & 0xFFFu],
              s_lut[((carry & 0xFu) << 8) | (w >> 24)],
              s_lut[w >> 20],
              s_lut[(w >> 16) & 0xFFFu]);
          const half4 w47 = half4(
              s_lut[(w >> 12) & 0xFFFu],
              s_lut[(w >>  8) & 0xFFFu],
              s_lut[(w >>  4) & 0xFFFu],
              s_lut[ w        & 0xFFFu]);
          const int xidx = (tk << 1) | half_id;
          const uint4 xv = use_sx ? s_x[xidx] : xr_v4[xidx];
          const half4 x03 = as_type<half4>(uint2(xv.x, xv.y));
          const half4 x47 = as_type<half4>(uint2(xv.z, xv.w));
          acc += dot(float4(w03), float4(x03)) + dot(float4(w47), float4(x47));
        }
      } else if (bq <= 20 && L == 12) {
        const OctaneBqParams bp = make_bq_params(bq);
        const int g0 = (row << 2) | (half_id << 1);
        const int bf0 = g0 * bq + bp.e0_m12 + 32;
        const int bf1 = bf0 + bq;
        const int wi0 = bf0 >> 5, bo0 = bf0 & 31;
        const int wi1 = bf1 >> 5, bo1 = bf1 & 31;
        const int sh1 = 20 - bp.d1, sh2 = 20 - bp.d2, sh3 = 20 - bp.d3;
        const int tile_words = bq * 2;
        const bool same_wi = (wi1 == wi0);
        const bool wi0_in = (wi0 < tile_words);
        const bool wi1_in = (wi1 < tile_words);
        const device uint32_t* tile32 = reinterpret_cast<const device uint32_t*>(
            row_stream + size_t(kt0) * size_t(tile_words) * 4u);
        uint32_t a0 = (wi0 == 0) ? ((kt0 > 0) ? tile32[-1] : 0u) : tile32[wi0 - 1];
        uint32_t a1 = wi0_in ? tile32[wi0] : 0u;
        uint32_t b1 = (!same_wi && wi1_in) ? tile32[wi1] : 0u;
        for (int tk = kt0; tk < kt1; ++tk) {
          const device uint32_t* nxt32 = tile32 + tile_words;
          uint32_t na0 = 0u, na1 = 0u, nb1 = 0u;
          if (tk + 1 < kt1) {
            na0 = (wi0 == 0) ? nxt32[-1] : nxt32[wi0 - 1];
            na1 = wi0_in ? nxt32[wi0] : 0u;
            nb1 = (!same_wi && wi1_in) ? nxt32[wi1] : 0u;
          }
          const uint32_t ba0 = octane_bswap32_fast(a0);
          const uint32_t ba1 = octane_bswap32_fast(a1);
          const uint32_t bb0 = same_wi ? ba0 : ba1;
          const uint32_t bb1 = same_wi ? ba1 : octane_bswap32_fast(b1);
          a0 = na0; a1 = na1; b1 = nb1;
          tile32 = nxt32;
          const uint32_t top0 = octane_funnelshift_l(ba0, ba1, bo0);
          const uint32_t top1 = octane_funnelshift_l(bb0, bb1, bo1);
          const half4 w03 = half4(
              s_lut[(top0 >> 20) & 4095u],
              s_lut[(top0 >> sh1) & 4095u],
              s_lut[(top0 >> sh2) & 4095u],
              s_lut[(top0 >> sh3) & 4095u]);
          const half4 w47 = half4(
              s_lut[(top1 >> 20) & 4095u],
              s_lut[(top1 >> sh1) & 4095u],
              s_lut[(top1 >> sh2) & 4095u],
              s_lut[(top1 >> sh3) & 4095u]);
          const int xidx = (tk << 1) | half_id;
          const uint4 xv = use_sx ? s_x[xidx] : xr_v4[xidx];
          const half4 x03 = as_type<half4>(uint2(xv.x, xv.y));
          const half4 x47 = as_type<half4>(uint2(xv.z, xv.w));
          acc += dot(float4(w03), float4(x03)) + dot(float4(w47), float4(x47));
        }
      } else {
        const uint32_t state_mask = (1u << L) - 1u;
        const int step_bits = 64 * bq;
        const int g0 = (row << 2) | (half_id << 1);
        int bs0 = kt0 * step_bits + g0 * bq;
        for (int tk = kt0; tk < kt1; ++tk) {
          const half4 w03 = octane_decode4_f16_generic(row_stream, row_stream_bytes, bs0, bq, L, state_mask, s_lut);
          const half4 w47 = octane_decode4_f16_generic(row_stream, row_stream_bytes, bs0 + bq, bq, L, state_mask, s_lut);
          const int xidx = (tk << 1) | half_id;
          const uint4 xv = use_sx ? s_x[xidx] : xr_v4[xidx];
          const half4 x03 = as_type<half4>(uint2(xv.x, xv.y));
          const half4 x47 = as_type<half4>(uint2(xv.z, xv.w));
          acc += dot(float4(w03), float4(x03)) + dot(float4(w47), float4(x47));
          bs0 += step_bits;
        }
      }
    }
    acc += simd_shuffle_xor(acc, ushort(1));
    if (kKWarps == 1) {
      if (half_id == 0) {
        const int out_row = tm * 16 + row;
        if (out_row < p.M) y_rot[size_t(slot) * p.M + out_row] = acc * scale;
      }
    } else {
      if (half_id == 0) s_red[tr_local][kw][row] = acc;
    }
  } else if (kKWarps > 1 && tm * 16 < p.M) {
    if (half_id == 0) s_red[tr_local][kw][row] = 0.0f;
  }

  if (kKWarps > 1) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < kRowsPerBlock * 16) {
      const int tr = int(tid >> 4);
      const int r = int(tid & 15u);
      const int out_row = (tm_base + tr) * 16 + r;
      if (out_row < p.M) {
        float sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < kKWarps; ++k) sum += s_red[tr][k][r];
        y_rot[size_t(slot) * p.M + out_row] = sum * scale;
      }
    }
  }
}

template [[host_name("octane_moe_gemv_b1_2x4_k")]] kernel void octane_moe_gemv_b1_t<2, 4>(
    const device uint8_t*, const device OctaneMeta*, const device uint16_t*,
    const device int32_t*, const device half*, device float*, constant MoeGemvParams&, uint3, uint);
template [[host_name("octane_moe_gemv_b1_4x2_k")]] kernel void octane_moe_gemv_b1_t<4, 2>(
    const device uint8_t*, const device OctaneMeta*, const device uint16_t*,
    const device int32_t*, const device half*, device float*, constant MoeGemvParams&, uint3, uint);
template [[host_name("octane_moe_gemv_b1_8x1_k")]] kernel void octane_moe_gemv_b1_t<8, 1>(
    const device uint8_t*, const device OctaneMeta*, const device uint16_t*,
    const device int32_t*, const device half*, device float*, constant MoeGemvParams&, uint3, uint);

// ---- P2: Grouped Dedup Decode GEMV for tokens == 2..8 (cur_slots <= 64, 4-slot compact & 2-slot high-occupancy) ----

template <int C>
inline void grouped_dot_slots(half4 w03, half4 w47, int xoff,
                              const device uint4* x_base, int o0, int o1, int o2, int o3,
                              thread float acc[4]) {
  const float4 fw03 = float4(w03);
  const float4 fw47 = float4(w47);
  {
    const uint4 xv = x_base[o0 + xoff];
    acc[0] += dot(fw03, float4(as_type<half4>(uint2(xv.x, xv.y)))) +
              dot(fw47, float4(as_type<half4>(uint2(xv.z, xv.w))));
  }
  if (C > 1) {
    const uint4 xv = x_base[o1 + xoff];
    acc[1] += dot(fw03, float4(as_type<half4>(uint2(xv.x, xv.y)))) +
              dot(fw47, float4(as_type<half4>(uint2(xv.z, xv.w))));
  }
  if (C > 2) {
    const uint4 xv = x_base[o2 + xoff];
    acc[2] += dot(fw03, float4(as_type<half4>(uint2(xv.x, xv.y)))) +
              dot(fw47, float4(as_type<half4>(uint2(xv.z, xv.w))));
  }
  if (C > 3) {
    const uint4 xv = x_base[o3 + xoff];
    acc[3] += dot(fw03, float4(as_type<half4>(uint2(xv.x, xv.y)))) +
              dot(fw47, float4(as_type<half4>(uint2(xv.z, xv.w))));
  }
}

template <int C, typename LutPtr>
inline void grouped_k_loop(const device uint8_t* row_stream, int row_stream_bytes,
                           int bq, int L, int kt0, int kt1, int lane, int row, int half_id,
                           LutPtr lut,
                           const device uint4* x_base, int o0, int o1, int o2, int o3,
                           thread float acc[4]) {
  if (bq == 16 && L == 12) {
    const size_t off0 = size_t(kt0) << 7;
    uint32_t c_cur = (lane == 0 && kt0 > 0) ? uint32_t(row_stream[off0 - 1]) : 0u;
    const ushort src_lane = ushort((lane + 31) & 31);
    const device uint32_t* stream32 = reinterpret_cast<const device uint32_t*>(row_stream);
    uint32_t w_raw = stream32[(size_t(kt0) << 5) | uint32_t(lane)];
    for (int tk = kt0; tk < kt1; ++tk) {
      const uint32_t w_nxt = (tk + 1 < kt1) ? stream32[(size_t(tk + 1) << 5) | uint32_t(lane)] : 0u;
      const uint32_t w = octane_bswap32_fast(w_raw);
      w_raw = w_nxt;
      const uint32_t wp = simd_shuffle(w, src_lane);
      const uint32_t carry = (lane == 0) ? c_cur : (wp & 0xFFu);
      c_cur = wp & 0xFFu;
      const half4 w03 = half4(
          lut[((carry << 4) | (w >> 28)) & 0xFFFu],
          lut[((carry & 0xFu) << 8) | (w >> 24)],
          lut[w >> 20],
          lut[(w >> 16) & 0xFFFu]);
      const half4 w47 = half4(
          lut[(w >> 12) & 0xFFFu],
          lut[(w >>  8) & 0xFFFu],
          lut[(w >>  4) & 0xFFFu],
          lut[ w        & 0xFFFu]);
      grouped_dot_slots<C>(w03, w47, (tk << 1) | half_id, x_base, o0, o1, o2, o3, acc);
    }
  } else if (bq <= 20 && L == 12) {
    const OctaneBqParams bp = make_bq_params(bq);
    const int g0 = (row << 2) | (half_id << 1);
    const int bf0 = g0 * bq + bp.e0_m12 + 32;
    const int bf1 = bf0 + bq;
    const int wi0 = bf0 >> 5, bo0 = bf0 & 31;
    const int wi1 = bf1 >> 5, bo1 = bf1 & 31;
    const int sh1 = 20 - bp.d1, sh2 = 20 - bp.d2, sh3 = 20 - bp.d3;
    const int tile_words = bq * 2;
    const bool same_wi = (wi1 == wi0);
    const bool wi0_in = (wi0 < tile_words);
    const bool wi1_in = (wi1 < tile_words);
    const device uint32_t* tile32 = reinterpret_cast<const device uint32_t*>(
        row_stream + size_t(kt0) * size_t(tile_words) * 4u);
    uint32_t a0 = (wi0 == 0) ? ((kt0 > 0) ? tile32[-1] : 0u) : tile32[wi0 - 1];
    uint32_t a1 = wi0_in ? tile32[wi0] : 0u;
    uint32_t b1 = (!same_wi && wi1_in) ? tile32[wi1] : 0u;
    for (int tk = kt0; tk < kt1; ++tk) {
      const device uint32_t* nxt32 = tile32 + tile_words;
      uint32_t na0 = 0u, na1 = 0u, nb1 = 0u;
      if (tk + 1 < kt1) {
        na0 = (wi0 == 0) ? nxt32[-1] : nxt32[wi0 - 1];
        na1 = wi0_in ? nxt32[wi0] : 0u;
        nb1 = (!same_wi && wi1_in) ? nxt32[wi1] : 0u;
      }
      const uint32_t ba0 = octane_bswap32_fast(a0);
      const uint32_t ba1 = octane_bswap32_fast(a1);
      const uint32_t bb0 = same_wi ? ba0 : ba1;
      const uint32_t bb1 = same_wi ? ba1 : octane_bswap32_fast(b1);
      a0 = na0; a1 = na1; b1 = nb1;
      tile32 = nxt32;
      const uint32_t top0 = octane_funnelshift_l(ba0, ba1, bo0);
      const uint32_t top1 = octane_funnelshift_l(bb0, bb1, bo1);
      const half4 w03 = half4(
          lut[(top0 >> 20) & 4095u],
          lut[(top0 >> sh1) & 4095u],
          lut[(top0 >> sh2) & 4095u],
          lut[(top0 >> sh3) & 4095u]);
      const half4 w47 = half4(
          lut[(top1 >> 20) & 4095u],
          lut[(top1 >> sh1) & 4095u],
          lut[(top1 >> sh2) & 4095u],
          lut[(top1 >> sh3) & 4095u]);
      grouped_dot_slots<C>(w03, w47, (tk << 1) | half_id, x_base, o0, o1, o2, o3, acc);
    }
  } else {
    const uint32_t state_mask = (1u << L) - 1u;
    const int step_bits = 64 * bq;
    const int g0 = (row << 2) | (half_id << 1);
    int bs0 = kt0 * step_bits + g0 * bq;
    for (int tk = kt0; tk < kt1; ++tk) {
      const half4 w03 = octane_decode4_f16_generic(row_stream, row_stream_bytes, bs0, bq, L, state_mask, lut);
      const half4 w47 = octane_decode4_f16_generic(row_stream, row_stream_bytes, bs0 + bq, bq, L, state_mask, lut);
      grouped_dot_slots<C>(w03, w47, (tk << 1) | half_id, x_base, o0, o1, o2, o3, acc);
      bs0 += step_bits;
    }
  }
}

template <int kTileRows, int kKWarps>
kernel void octane_moe_gemv_grouped_t(
    const device uint8_t* w_bits [[buffer(0)]],
    const device OctaneMeta* metas [[buffer(1)]],
    const device uint16_t* lut4096_f16 [[buffer(2)]],
    const device int32_t* u_expert [[buffer(3)]],
    const device uint64_t* u_mask [[buffer(4)]],
    const device int32_t* u_num [[buffer(5)]],
    const device half* x_rot_f16 [[buffer(6)]],
    device float* y_rot [[buffer(7)]],
    constant MoeGemvParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  constexpr int kThreads = kTileRows * kKWarps * 32;
  const int u = int(tgid.y);
  if (u >= u_num[0]) return;
  const int tm_base = int(tgid.x) * kTileRows;
  if (tm_base * 16 >= p.M) return;

  threadgroup half s_lut[4096];        // 8 KB
  threadgroup float s_red[kKWarps > 1 ? 4 : 1][kKWarps > 1 ? kTileRows : 1][kKWarps > 1 ? kKWarps : 1][kKWarps > 1 ? 16 : 1];

  const int e = u_expert[u];
  uint64_t rem = u_mask[u];
  const OctaneMeta m = metas[e];
  const float scale = f16_bits_to_f32(m.scale_f16);

  if (scale == 0.0f) {
    if (int(tid) < kTileRows * 16) {
      const int row = tm_base * 16 + int(tid);
      if (row < p.M) {
        while (rem != 0ULL) {
          const int s = int(ctz(rem));
          y_rot[size_t(s) * p.M + row] = 0.0f;
          rem &= (rem - 1ULL);
        }
      }
    }
    return;
  }

  {
    threadgroup uint4* s_lut4 = reinterpret_cast<threadgroup uint4*>(s_lut);
    const device uint4* g_lut4 = reinterpret_cast<const device uint4*>(lut4096_f16);
    #pragma unroll
    for (uint i = tid; i < 512u; i += uint(kThreads)) s_lut4[i] = g_lut4[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int warp = int(tid >> 5);
  const int lane = int(tid & 31u);
  const int tr_local = warp / kKWarps;
  const int kw = warp % kKWarps;
  const int tm = tm_base + tr_local;
  const int row = lane >> 1;
  const int half_id = lane & 1;

  const int bq = int(m.bpw_quarters);
  const int L = int(m.state_bits);
  const int n_tiles_k = p.K >> 4;
  const int kt_per_warp = (n_tiles_k + kKWarps - 1) / kKWarps;
  const int kt0 = kw * kt_per_warp;
  const int kt1 = min(kt0 + kt_per_warp, n_tiles_k);
  const size_t tile_bytes = size_t(bq) * 8u;
  const int row_stream_bytes = int(size_t(n_tiles_k) * tile_bytes);
  const device uint8_t* row_stream = w_bits + m.bit_offset_bytes + size_t(tm) * row_stream_bytes;
  const device uint4* x_base = reinterpret_cast<const device uint4*>(x_rot_f16);
  const int x_stride = p.K >> 3;

  while (rem != 0ULL) {
    int slots[4] = {0, 0, 0, 0};
    int cnt = 0;
    while (rem != 0ULL && cnt < 4) {
      const int s = int(ctz(rem));
      slots[cnt++] = s;
      rem &= (rem - 1ULL);
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (tm * 16 < p.M && kt0 < kt1) {
      const int o0 = slots[0] * x_stride;
      const int o1 = (cnt > 1) ? (slots[1] * x_stride) : o0;
      const int o2 = (cnt > 2) ? (slots[2] * x_stride) : o0;
      const int o3 = (cnt > 3) ? (slots[3] * x_stride) : o0;

      if (cnt == 1) {
        grouped_k_loop<1>(row_stream, row_stream_bytes, bq, L, kt0, kt1, lane, row, half_id, s_lut, x_base, o0, o1, o2, o3, acc);
      } else if (cnt == 2) {
        grouped_k_loop<2>(row_stream, row_stream_bytes, bq, L, kt0, kt1, lane, row, half_id, s_lut, x_base, o0, o1, o2, o3, acc);
      } else {
        grouped_k_loop<4>(row_stream, row_stream_bytes, bq, L, kt0, kt1, lane, row, half_id, s_lut, x_base, o0, o1, o2, o3, acc);
      }

      if (kKWarps == 1) {
        const int out_row = tm * 16 + row;
        for (int c = 0; c < cnt; ++c) {
          const float sum = acc[c] + simd_shuffle_xor(acc[c], ushort(1));
          if (half_id == 0 && out_row < p.M) {
            y_rot[size_t(slots[c]) * p.M + out_row] = sum * scale;
          }
        }
      } else {
        for (int c = 0; c < cnt; ++c) {
          acc[c] += simd_shuffle_xor(acc[c], ushort(1));
          if (half_id == 0) s_red[c][tr_local][kw][row] = acc[c];
        }
      }
    } else if (kKWarps > 1 && tm * 16 < p.M) {
      for (int c = 0; c < cnt; ++c) {
        if (half_id == 0) s_red[c][tr_local][kw][row] = 0.0f;
      }
    }

    if (kKWarps > 1) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (int(tid) < kTileRows * 16) {
        const int tr = int(tid >> 4);
        const int r = int(tid & 15u);
        const int out_row = (tm_base + tr) * 16 + r;
        if (out_row < p.M) {
          for (int c = 0; c < cnt; ++c) {
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < kKWarps; ++k) sum += s_red[c][tr][k][r];
            y_rot[size_t(slots[c]) * p.M + out_row] = sum * scale;
          }
        }
      }
      if (rem != 0ULL) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

template <int kTileRows, int kKWarps>
kernel void octane_moe_gemv_grouped_2s_t(
    const device uint8_t* w_bits [[buffer(0)]],
    const device OctaneMeta* metas [[buffer(1)]],
    const device uint16_t* lut4096_f16 [[buffer(2)]],
    const device int32_t* u_expert [[buffer(3)]],
    const device uint64_t* u_mask [[buffer(4)]],
    const device int32_t* u_num [[buffer(5)]],
    const device half* x_rot_f16 [[buffer(6)]],
    device float* y_rot [[buffer(7)]],
    constant MoeGemvParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  constexpr int kThreads = kTileRows * kKWarps * 32;
  const int u = int(tgid.y);
  if (u >= u_num[0]) return;
  const int tm_base = int(tgid.x) * kTileRows;
  if (tm_base * 16 >= p.M) return;

  threadgroup half s_lut[4096];        // 8 KB
  threadgroup float s_red[kKWarps > 1 ? 2 : 1][kKWarps > 1 ? kTileRows : 1][kKWarps > 1 ? kKWarps : 1][kKWarps > 1 ? 16 : 1];

  const int e = u_expert[u];
  uint64_t rem = u_mask[u];
  const OctaneMeta m = metas[e];
  const float scale = f16_bits_to_f32(m.scale_f16);

  if (scale == 0.0f) {
    if (int(tid) < kTileRows * 16) {
      const int row = tm_base * 16 + int(tid);
      if (row < p.M) {
        while (rem != 0ULL) {
          const int s = int(ctz(rem));
          y_rot[size_t(s) * p.M + row] = 0.0f;
          rem &= (rem - 1ULL);
        }
      }
    }
    return;
  }

  {
    threadgroup uint4* s_lut4 = reinterpret_cast<threadgroup uint4*>(s_lut);
    const device uint4* g_lut4 = reinterpret_cast<const device uint4*>(lut4096_f16);
    #pragma unroll
    for (uint i = tid; i < 512u; i += uint(kThreads)) s_lut4[i] = g_lut4[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int warp = int(tid >> 5);
  const int lane = int(tid & 31u);
  const int tr_local = warp / kKWarps;
  const int kw = warp % kKWarps;
  const int tm = tm_base + tr_local;
  const int row = lane >> 1;
  const int half_id = lane & 1;

  const int bq = int(m.bpw_quarters);
  const int L = int(m.state_bits);
  const int n_tiles_k = p.K >> 4;
  const int kt_per_warp = (n_tiles_k + kKWarps - 1) / kKWarps;
  const int kt0 = kw * kt_per_warp;
  const int kt1 = min(kt0 + kt_per_warp, n_tiles_k);
  const size_t tile_bytes = size_t(bq) * 8u;
  const int row_stream_bytes = int(size_t(n_tiles_k) * tile_bytes);
  const device uint8_t* row_stream = w_bits + m.bit_offset_bytes + size_t(tm) * row_stream_bytes;
  const device uint4* x_base = reinterpret_cast<const device uint4*>(x_rot_f16);
  const int x_stride = p.K >> 3;

  while (rem != 0ULL) {
    const int s0 = int(ctz(rem));
    rem &= (rem - 1ULL);
    int s1 = s0;
    const bool has1 = (rem != 0ULL);
    if (has1) {
      s1 = int(ctz(rem));
      rem &= (rem - 1ULL);
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (tm * 16 < p.M && kt0 < kt1) {
      const int o0 = s0 * x_stride;
      const int o1 = has1 ? (s1 * x_stride) : o0;
      if (has1) {
        grouped_k_loop<2>(row_stream, row_stream_bytes, bq, L, kt0, kt1, lane, row, half_id, s_lut, x_base, o0, o1, o0, o0, acc);
      } else {
        grouped_k_loop<1>(row_stream, row_stream_bytes, bq, L, kt0, kt1, lane, row, half_id, s_lut, x_base, o0, o0, o0, o0, acc);
      }

      if (kKWarps == 1) {
        const int out_row = tm * 16 + row;
        const float sum0 = acc[0] + simd_shuffle_xor(acc[0], ushort(1));
        if (half_id == 0 && out_row < p.M) y_rot[size_t(s0) * p.M + out_row] = sum0 * scale;
        if (has1) {
          const float sum1 = acc[1] + simd_shuffle_xor(acc[1], ushort(1));
          if (half_id == 0 && out_row < p.M) y_rot[size_t(s1) * p.M + out_row] = sum1 * scale;
        }
      } else {
        acc[0] += simd_shuffle_xor(acc[0], ushort(1));
        if (half_id == 0) s_red[0][tr_local][kw][row] = acc[0];
        if (has1) {
          acc[1] += simd_shuffle_xor(acc[1], ushort(1));
          if (half_id == 0) s_red[1][tr_local][kw][row] = acc[1];
        }
      }
    } else if (kKWarps > 1 && tm * 16 < p.M) {
      if (half_id == 0) {
        s_red[0][tr_local][kw][row] = 0.0f;
        if (has1) s_red[1][tr_local][kw][row] = 0.0f;
      }
    }

    if (kKWarps > 1) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (int(tid) < kTileRows * 16) {
        const int tr = int(tid >> 4);
        const int r = int(tid & 15u);
        const int out_row = (tm_base + tr) * 16 + r;
        if (out_row < p.M) {
          float sum0 = 0.0f;
          #pragma unroll
          for (int k = 0; k < kKWarps; ++k) sum0 += s_red[0][tr][k][r];
          y_rot[size_t(s0) * p.M + out_row] = sum0 * scale;
          if (has1) {
            float sum1 = 0.0f;
            #pragma unroll
            for (int k = 0; k < kKWarps; ++k) sum1 += s_red[1][tr][k][r];
            y_rot[size_t(s1) * p.M + out_row] = sum1 * scale;
          }
        }
      }
      if (rem != 0ULL) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

template [[host_name("octane_moe_gemv_grouped_4x1_k")]] kernel void octane_moe_gemv_grouped_t<4, 1>(
    const device uint8_t*, const device OctaneMeta*, const device uint16_t*,
    const device int32_t*, const device uint64_t*, const device int32_t*,
    const device half*, device float*, constant MoeGemvParams&, uint3, uint);
template [[host_name("octane_moe_gemv_grouped_2x4_k")]] kernel void octane_moe_gemv_grouped_t<2, 4>(
    const device uint8_t*, const device OctaneMeta*, const device uint16_t*,
    const device int32_t*, const device uint64_t*, const device int32_t*,
    const device half*, device float*, constant MoeGemvParams&, uint3, uint);
template [[host_name("octane_moe_gemv_grouped_4x2_k")]] kernel void octane_moe_gemv_grouped_t<4, 2>(
    const device uint8_t*, const device OctaneMeta*, const device uint16_t*,
    const device int32_t*, const device uint64_t*, const device int32_t*,
    const device half*, device float*, constant MoeGemvParams&, uint3, uint);
template [[host_name("octane_moe_gemv_grouped_8x1_k")]] kernel void octane_moe_gemv_grouped_t<8, 1>(
    const device uint8_t*, const device OctaneMeta*, const device uint16_t*,
    const device int32_t*, const device uint64_t*, const device int32_t*,
    const device half*, device float*, constant MoeGemvParams&, uint3, uint);
template [[host_name("octane_moe_gemv_grouped_2s_4x2_k")]] kernel void octane_moe_gemv_grouped_2s_t<4, 2>(
    const device uint8_t*, const device OctaneMeta*, const device uint16_t*,
    const device int32_t*, const device uint64_t*, const device int32_t*,
    const device half*, device float*, constant MoeGemvParams&, uint3, uint);
template [[host_name("octane_moe_gemv_grouped_2s_2x4_k")]] kernel void octane_moe_gemv_grouped_2s_t<2, 4>(
    const device uint8_t*, const device OctaneMeta*, const device uint16_t*,
    const device int32_t*, const device uint64_t*, const device int32_t*,
    const device half*, device float*, constant MoeGemvParams&, uint3, uint);

// ---- P0: Grouped MoE Prefill Token Grouping & Simdgroup-Matrix GEMM (BM=32, BN=64, BK=32, single-buffered + s_lut) ----

struct MoeGroupParams {
  int32_t total_slots;
  int32_t num_experts;
  int32_t tile_m;
  int32_t has_orig_to_grp;
};

kernel void octane_moe_group_tokens_k(
    const device int32_t* topk_ids [[buffer(0)]],
    device int32_t* expert_offsets [[buffer(1)]],
    device int32_t* expert_tks [[buffer(2)]],
    device MoeTile* tiles [[buffer(3)]],
    device int32_t* tile_count [[buffer(4)]],
    device int32_t* orig_to_grp [[buffer(5)]],
    constant MoeGroupParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint s_cnt[512];
  threadgroup atomic_uint s_cur[512];

  for (int e = int(tid); e < p.num_experts; e += 256) {
    atomic_store_explicit(&s_cnt[e], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int i = int(tid); i < p.total_slots; i += 256) {
    const int e = topk_ids[i];
    if (e >= 0 && e < p.num_experts) {
      atomic_fetch_add_explicit(&s_cnt[e], 1u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    int sum = 0;
    int nt = 0;
    for (int e = 0; e < p.num_experts; ++e) {
      expert_offsets[e] = sum;
      atomic_store_explicit(&s_cur[e], uint(sum), memory_order_relaxed);
      const int c = int(atomic_load_explicit(&s_cnt[e], memory_order_relaxed));
      for (int m0 = 0; m0 < c; m0 += p.tile_m) {
        const int r = min(p.tile_m, c - m0);
        tiles[nt++] = MoeTile{e, sum + m0, r, 0};
      }
      sum += c;
    }
    expert_offsets[p.num_experts] = sum;
    tile_count[0] = nt;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int i = int(tid); i < p.total_slots; i += 256) {
    const int e = topk_ids[i];
    if (e >= 0 && e < p.num_experts) {
      const int pos = int(atomic_fetch_add_explicit(&s_cur[e], 1u, memory_order_relaxed));
      expert_tks[pos] = i;
      if (p.has_orig_to_grp != 0) orig_to_grp[i] = pos;
    } else if (p.has_orig_to_grp != 0) {
      orig_to_grp[i] = -1;
    }
  }
}

struct MoeGemmParams {
  int32_t M;
  int32_t K;
};

// Pipelined B-tile decoder state for bq<=20 && L==12 (hoists bit offsets and prefetches next tk).
struct OctaneBDecodeState {
  int wi0, bo0, wi1, bo1;
  int sh1, sh2, sh3;
  int tile_words;
  bool same_wi, wi0_in, wi1_in;
  const device uint32_t* tile32;
  uint32_t a0, a1, b1;
  uint32_t c_cur;
  uint32_t w_raw_bq16;
};

inline void octane_bdec_init(thread OctaneBDecodeState& st,
                             const device uint8_t* row_stream,
                             const device uint32_t* stream32,
                             bool valid_w, int bq, int L, int lane, int wr, int wh) {
  const OctaneBqParams bp = make_bq_params(bq);
  const int g0 = (wr << 2) | (wh << 1);
  const int bf0 = g0 * bq + bp.e0_m12 + 32;
  const int bf1 = bf0 + bq;
  st.wi0 = bf0 >> 5; st.bo0 = bf0 & 31;
  st.wi1 = bf1 >> 5; st.bo1 = bf1 & 31;
  st.sh1 = 20 - bp.d1; st.sh2 = 20 - bp.d2; st.sh3 = 20 - bp.d3;
  st.tile_words = bq * 2;
  st.same_wi = (st.wi1 == st.wi0);
  st.wi0_in = (st.wi0 < st.tile_words);
  st.wi1_in = (st.wi1 < st.tile_words);
  st.tile32 = reinterpret_cast<const device uint32_t*>(row_stream);
  st.c_cur = 0u;
  st.w_raw_bq16 = (valid_w && bq == 16 && L == 12) ? stream32[lane] : 0u;
  if (valid_w && bq != 16 && bq <= 20 && L == 12) {
    st.a0 = (st.wi0 == 0) ? 0u : st.tile32[st.wi0 - 1];
    st.a1 = st.wi0_in ? st.tile32[st.wi0] : 0u;
    st.b1 = (!st.same_wi && st.wi1_in) ? st.tile32[st.wi1] : 0u;
  } else {
    st.a0 = 0u; st.a1 = 0u; st.b1 = 0u;
  }
}

template <typename LutPtr>
inline void octane_bdec_step(thread OctaneBDecodeState& st,
                             const device uint8_t* row_stream,
                             const device uint32_t* stream32,
                             int row_stream_bytes, int tk, int n_tiles_k, int bq, int L, int lane,
                             int g0, uint32_t state_mask, int step_bits,
                             LutPtr lut, thread half4& w03, thread half4& w47) {
  if (bq == 16 && L == 12) {
    const uint32_t w_nxt = (tk + 1 < n_tiles_k) ? stream32[(size_t(tk + 1) << 5) | uint32_t(lane)] : 0u;
    const uint32_t w = octane_bswap32_fast(st.w_raw_bq16);
    st.w_raw_bq16 = w_nxt;
    const uint32_t wp = simd_shuffle(w, ushort((lane + 31) & 31));
    const uint32_t carry = (lane == 0) ? st.c_cur : (wp & 0xFFu);
    st.c_cur = wp & 0xFFu;
    w03 = half4(
        lut[((carry << 4) | (w >> 28)) & 0xFFFu],
        lut[((carry & 0xFu) << 8) | (w >> 24)],
        lut[w >> 20],
        lut[(w >> 16) & 0xFFFu]);
    w47 = half4(
        lut[(w >> 12) & 0xFFFu],
        lut[(w >>  8) & 0xFFFu],
        lut[(w >>  4) & 0xFFFu],
        lut[ w        & 0xFFFu]);
  } else if (bq <= 20 && L == 12) {
    const device uint32_t* nxt32 = st.tile32 + st.tile_words;
    uint32_t na0 = 0u, na1 = 0u, nb1 = 0u;
    if (tk + 1 < n_tiles_k) {
      na0 = (st.wi0 == 0) ? nxt32[-1] : nxt32[st.wi0 - 1];
      na1 = st.wi0_in ? nxt32[st.wi0] : 0u;
      nb1 = (!st.same_wi && st.wi1_in) ? nxt32[st.wi1] : 0u;
    }
    const uint32_t ba0 = octane_bswap32_fast(st.a0);
    const uint32_t ba1 = octane_bswap32_fast(st.a1);
    const uint32_t bb0 = st.same_wi ? ba0 : ba1;
    const uint32_t bb1 = st.same_wi ? ba1 : octane_bswap32_fast(st.b1);
    st.a0 = na0; st.a1 = na1; st.b1 = nb1;
    st.tile32 = nxt32;
    const uint32_t top0 = octane_funnelshift_l(ba0, ba1, st.bo0);
    const uint32_t top1 = octane_funnelshift_l(bb0, bb1, st.bo1);
    w03 = half4(
        lut[(top0 >> 20) & 4095u],
        lut[(top0 >> st.sh1) & 4095u],
        lut[(top0 >> st.sh2) & 4095u],
        lut[(top0 >> st.sh3) & 4095u]);
    w47 = half4(
        lut[(top1 >> 20) & 4095u],
        lut[(top1 >> st.sh1) & 4095u],
        lut[(top1 >> st.sh2) & 4095u],
        lut[(top1 >> st.sh3) & 4095u]);
  } else {
    const int bs0 = tk * step_bits + g0 * bq;
    w03 = octane_decode4_f16_generic(row_stream, row_stream_bytes, bs0, bq, L, state_mask, lut);
    w47 = octane_decode4_f16_generic(row_stream, row_stream_bytes, bs0 + bq, bq, L, state_mask, lut);
  }
}

kernel void octane_moe_grouped_gemm_k(
    const device uint8_t* w_bits [[buffer(0)]],
    const device OctaneMeta* metas [[buffer(1)]],
    const device uint16_t* lut4096_f16 [[buffer(2)]],
    const device MoeTile* tiles [[buffer(3)]],
    const device int32_t* tile_count [[buffer(4)]],
    const device half* x_rot_f16 [[buffer(5)]],
    device float* y_rot [[buffer(6)]],
    constant MoeGemmParams& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const int t_idx = int(tgid.y);
  if (t_idx >= tile_count[0]) return;

  const MoeTile tile = tiles[t_idx];
  const int e = tile.expert;
  const int s0 = tile.begin;
  const int rows = tile.rows;  // 1..32
  const int tm_base = int(tgid.x) * 4;
  if (tm_base * 16 >= p.M) return;

  threadgroup half s_lut[4096];  // 8,192 B
  threadgroup union {
    struct {
      half s_A[32][40];          // 2,560 B (+8 padding -> bank-conflict-free)
      half s_B[64][40];          // 5,120 B (+8 padding -> bank-conflict-free)
    } ld;                        // 7,680 B
    float s_C[4][16][16];        // 4,096 B
  } sm;                          // Total static TG mem: 8,192 + 7,680 = 15,872 B (< 16 KB -> 2 TGs/core!)

  const int sg = int(tid >> 5);    // 0..3 -> owns N cols [sg*16 .. sg*16+15], all M rows 0..31
  const int lane = int(tid & 31u); // 0..31
  const int tm = tm_base + sg;
  const int wn_col_base = tm * 16;
  const bool valid_w = (wn_col_base < p.M);
  const bool has_r8  = (rows > 8);
  const bool has_r16 = (rows > 16);
  const bool has_r24 = (rows > 24);

  const OctaneMeta m = metas[e];
  const float scale = f16_bits_to_f32(m.scale_f16);

  simdgroup_float8x8 acc[4][2];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  const int n_tiles_k = p.K >> 4;
  if (scale != 0.0f && n_tiles_k > 0) {
    {
      threadgroup uint4* s_lut4 = reinterpret_cast<threadgroup uint4*>(s_lut);
      const device uint4* g_lut4 = reinterpret_cast<const device uint4*>(lut4096_f16);
      #pragma unroll
      for (uint i = 0; i < 4u; ++i) s_lut4[i * 128u + tid] = g_lut4[i * 128u + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int bq = int(m.bpw_quarters);
    const int L = int(m.state_bits);
    const size_t tile_bytes = size_t(bq) * 8u;
    const int row_stream_bytes = int(size_t(n_tiles_k) * tile_bytes);
    const device uint8_t* row_stream = w_bits + m.bit_offset_bytes + size_t(tm) * row_stream_bytes;
    const device uint32_t* stream32 = reinterpret_cast<const device uint32_t*>(row_stream);

    const int ar = int(tid >> 2);          // 0..31
    const int ac = int((tid & 3u) << 3);   // 0, 8, 16, 24
    const int ac4 = int(tid & 3u);         // 0..3
    const bool valid_ar = (ar < rows);
    const device uint4* a_row4 = reinterpret_cast<const device uint4*>(x_rot_f16 + size_t(s0 + ar) * p.K);
    threadgroup uint4* adst = reinterpret_cast<threadgroup uint4*>(&sm.ld.s_A[ar][ac]);
    uint4 a_cur = (valid_ar && ac < p.K) ? a_row4[ac4] : uint4(0u);

    const int wr = lane >> 1;              // 0..15
    const int wh = lane & 1;               // 0 or 1
    const int wc = wh << 3;                // 0 or 8

    if (bq == 16 && L == 12) {
      // Dedicated low-register fast loop for 4.0 bpw (bq=16, L=12) with A + B software prefetch.
      uint32_t c_cur = 0u;
      uint32_t w_raw = valid_w ? stream32[lane] : 0u;
      const ushort src_lane = ushort((lane + 31) & 31);
      for (int tk_pair = 0; tk_pair < n_tiles_k; tk_pair += 2) {
        *adst = a_cur;
        if (valid_w) {
          #pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
            const int tk = tk_pair + sub;
            half4 w03(0.0h), w47(0.0h);
            if (tk < n_tiles_k) {
              const uint32_t w_nxt = (tk + 1 < n_tiles_k) ? stream32[(size_t(tk + 1) << 5) | uint32_t(lane)] : 0u;
              const uint32_t w = octane_bswap32_fast(w_raw);
              w_raw = w_nxt;
              const uint32_t wp = simd_shuffle(w, src_lane);
              const uint32_t carry = (lane == 0) ? c_cur : (wp & 0xFFu);
              c_cur = wp & 0xFFu;
              w03 = half4(
                  s_lut[((carry << 4) | (w >> 28)) & 0xFFFu],
                  s_lut[((carry & 0xFu) << 8) | (w >> 24)],
                  s_lut[w >> 20],
                  s_lut[(w >> 16) & 0xFFFu]);
              w47 = half4(
                  s_lut[(w >> 12) & 0xFFFu],
                  s_lut[(w >>  8) & 0xFFFu],
                  s_lut[(w >>  4) & 0xFFFu],
                  s_lut[ w        & 0xFFFu]);
            }
            threadgroup half4* bdst = reinterpret_cast<threadgroup half4*>(&sm.ld.s_B[sg * 16 + wr][(sub << 4) + wc]);
            bdst[0] = w03;
            bdst[1] = w47;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int nxt_k = ((tk_pair + 2) << 4) + ac;
        const uint4 a_nxt = (valid_ar && nxt_k < p.K) ? a_row4[((tk_pair + 2) << 1) + ac4] : uint4(0u);

        if (valid_w) {
          const int b_row0 = sg * 16;
          #pragma unroll
          for (int kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 b0, b1;
            simdgroup_load(b0, &sm.ld.s_B[b_row0 + 0][kk], 40, ulong2(0, 0), true);
            simdgroup_load(b1, &sm.ld.s_B[b_row0 + 8][kk], 40, ulong2(0, 0), true);
            simdgroup_half8x8 a0;
            simdgroup_load(a0, &sm.ld.s_A[0][kk], 40);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            if (has_r8) {
              simdgroup_half8x8 a1;
              simdgroup_load(a1, &sm.ld.s_A[8][kk], 40);
              simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
              simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
            }
            if (has_r16) {
              simdgroup_half8x8 a2;
              simdgroup_load(a2, &sm.ld.s_A[16][kk], 40);
              simdgroup_multiply_accumulate(acc[2][0], a2, b0, acc[2][0]);
              simdgroup_multiply_accumulate(acc[2][1], a2, b1, acc[2][1]);
            }
            if (has_r24) {
              simdgroup_half8x8 a3;
              simdgroup_load(a3, &sm.ld.s_A[24][kk], 40);
              simdgroup_multiply_accumulate(acc[3][0], a3, b0, acc[3][0]);
              simdgroup_multiply_accumulate(acc[3][1], a3, b1, acc[3][1]);
            }
          }
        }
        a_cur = a_nxt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    } else {
      const int g0 = (wr << 2) | (wh << 1);
      const uint32_t state_mask = (1u << L) - 1u;
      const int step_bits = 64 * bq;
      OctaneBDecodeState bst;
      octane_bdec_init(bst, row_stream, stream32, valid_w, bq, L, lane, wr, wh);

      for (int tk_pair = 0; tk_pair < n_tiles_k; tk_pair += 2) {
        *adst = a_cur;
        if (valid_w) {
          #pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
            const int tk = tk_pair + sub;
            half4 w03(0.0h), w47(0.0h);
            if (tk < n_tiles_k) {
              octane_bdec_step(bst, row_stream, stream32, row_stream_bytes, tk, n_tiles_k, bq, L, lane,
                               g0, state_mask, step_bits, s_lut, w03, w47);
            }
            threadgroup half4* bdst = reinterpret_cast<threadgroup half4*>(&sm.ld.s_B[sg * 16 + wr][(sub << 4) + wc]);
            bdst[0] = w03;
            bdst[1] = w47;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int nxt_k = ((tk_pair + 2) << 4) + ac;
        const uint4 a_nxt = (valid_ar && nxt_k < p.K) ? a_row4[((tk_pair + 2) << 1) + ac4] : uint4(0u);

        if (valid_w) {
          const int b_row0 = sg * 16;
          #pragma unroll
          for (int kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 b0, b1;
            simdgroup_load(b0, &sm.ld.s_B[b_row0 + 0][kk], 40, ulong2(0, 0), true);
            simdgroup_load(b1, &sm.ld.s_B[b_row0 + 8][kk], 40, ulong2(0, 0), true);
            simdgroup_half8x8 a0;
            simdgroup_load(a0, &sm.ld.s_A[0][kk], 40);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            if (has_r8) {
              simdgroup_half8x8 a1;
              simdgroup_load(a1, &sm.ld.s_A[8][kk], 40);
              simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
              simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
            }
            if (has_r16) {
              simdgroup_half8x8 a2;
              simdgroup_load(a2, &sm.ld.s_A[16][kk], 40);
              simdgroup_multiply_accumulate(acc[2][0], a2, b0, acc[2][0]);
              simdgroup_multiply_accumulate(acc[2][1], a2, b1, acc[2][1]);
            }
            if (has_r24) {
              simdgroup_half8x8 a3;
              simdgroup_load(a3, &sm.ld.s_A[24][kk], 40);
              simdgroup_multiply_accumulate(acc[3][0], a3, b0, acc[3][0]);
              simdgroup_multiply_accumulate(acc[3][1], a3, b1, acc[3][1]);
            }
          }
        }
        a_cur = a_nxt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

  // Explicit compile-time constant acc indices prevent Metal from spilling acc[4][2] to stack DRAM.
  if (valid_w) {
    const int mr0 = min(rows, 16);
    {
      simdgroup_store(acc[0][0], &sm.s_C[sg][0][0], 16);
      simdgroup_store(acc[0][1], &sm.s_C[sg][0][8], 16);
      if (has_r8) {
        simdgroup_store(acc[1][0], &sm.s_C[sg][8][0], 16);
        simdgroup_store(acc[1][1], &sm.s_C[sg][8][8], 16);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      for (int idx = lane; idx < mr0 * 16; idx += 32) {
        const int r = idx >> 4;
        const int c = idx & 15;
        if (wn_col_base + c < p.M) {
          y_rot[size_t(s0 + r) * p.M + (wn_col_base + c)] = sm.s_C[sg][r][c] * scale;
        }
      }
    }
    if (has_r16) {
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const int mr1 = min(rows - 16, 16);
      simdgroup_store(acc[2][0], &sm.s_C[sg][0][0], 16);
      simdgroup_store(acc[2][1], &sm.s_C[sg][0][8], 16);
      if (has_r24) {
        simdgroup_store(acc[3][0], &sm.s_C[sg][8][0], 16);
        simdgroup_store(acc[3][1], &sm.s_C[sg][8][8], 16);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      for (int idx = lane; idx < mr1 * 16; idx += 32) {
        const int r = idx >> 4;
        const int c = idx & 15;
        if (wn_col_base + c < p.M) {
          y_rot[size_t(s0 + 16 + r) * p.M + (wn_col_base + c)] = sm.s_C[sg][r][c] * scale;
        }
      }
    }
  }
}

// BM=64, BN=64, BK=16 (4 warps = 128 threads, tgMem = 14,336 B < 16 KB, unspilled FP32 acc[4][4]).
// Used for large prefill chunks (cur >= 1536, tile_m = 64) to halve B-decode per output.
kernel void octane_moe_grouped_gemm_64_k(
    const device uint8_t* w_bits [[buffer(0)]],
    const device OctaneMeta* metas [[buffer(1)]],
    const device uint16_t* lut4096_f16 [[buffer(2)]],
    const device MoeTile* tiles [[buffer(3)]],
    const device int32_t* tile_count [[buffer(4)]],
    const device half* x_rot_f16 [[buffer(5)]],
    device float* y_rot [[buffer(6)]],
    constant MoeGemmParams& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const int t_idx = int(tgid.y);
  if (t_idx >= tile_count[0]) return;

  const MoeTile tile = tiles[t_idx];
  const int e = tile.expert;
  const int s0 = tile.begin;
  const int rows = tile.rows;  // 1..64
  const int tm_base = int(tgid.x) * 4;
  if (tm_base * 16 >= p.M) return;

  threadgroup half s_lut[4096];  // 8,192 B
  threadgroup union {
    struct {
      half s_A[64][24];          // 3,072 B (+8 padding -> bank-conflict-free)
      half s_B[64][24];          // 3,072 B (+8 padding -> bank-conflict-free)
    } ld;                        // 6,144 B
    float s_C[4][16][16];        // 4,096 B
  } sm;                          // Total static TG mem: 8,192 + 6,144 = 14,336 B (< 16 KB -> 2 TGs/core!)

  const int sg = int(tid >> 5);    // 0..3
  const int lane = int(tid & 31u); // 0..31
  const int tm = tm_base + sg;
  const bool valid_w = (tm * 16 < p.M);

  const int wm = sg >> 1;          // 0..1 (M rows 0..31 or 32..63)
  const int wn = sg & 1;           // 0..1 (N cols 0..31 or 32..63)
  const int wn_col_base = tm_base * 16 + wn * 32;
  const bool valid_wn = (wn_col_base < p.M);
  const bool valid_wm = (wm * 32 < rows);
  const bool has_r8   = (wm * 32 + 8 < rows);
  const bool has_hi16 = (wm * 32 + 16 < rows);
  const bool has_r24  = (wm * 32 + 24 < rows);

  const OctaneMeta m = metas[e];
  const float scale = f16_bits_to_f32(m.scale_f16);

  simdgroup_float8x8 acc[4][4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  const int n_tiles_k = p.K >> 4;
  if (scale != 0.0f && n_tiles_k > 0) {
    {
      threadgroup uint4* s_lut4 = reinterpret_cast<threadgroup uint4*>(s_lut);
      const device uint4* g_lut4 = reinterpret_cast<const device uint4*>(lut4096_f16);
      #pragma unroll
      for (uint i = 0; i < 4u; ++i) s_lut4[i * 128u + tid] = g_lut4[i * 128u + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int bq = int(m.bpw_quarters);
    const int L = int(m.state_bits);
    const size_t tile_bytes = size_t(bq) * 8u;
    const int row_stream_bytes = int(size_t(n_tiles_k) * tile_bytes);
    const device uint8_t* row_stream = w_bits + m.bit_offset_bytes + size_t(tm) * row_stream_bytes;
    const device uint32_t* stream32 = reinterpret_cast<const device uint32_t*>(row_stream);

    const int ar = int(tid >> 1);          // 0..63
    const int ac = int((tid & 1u) << 3);   // 0 or 8 (64 rows x 2 uint4 = 128 threads)
    const int ac4 = int(tid & 1u);         // 0 or 1
    const bool valid_ar = (ar < rows);
    const device uint4* a_row4 = reinterpret_cast<const device uint4*>(x_rot_f16 + size_t(s0 + ar) * p.K);
    threadgroup uint4* adst = reinterpret_cast<threadgroup uint4*>(&sm.ld.s_A[ar][ac]);

    const int wr = lane >> 1;              // 0..15
    const int wh = lane & 1;               // 0 or 1
    const int wc = wh << 3;                // 0 or 8
    threadgroup half4* bdst = reinterpret_cast<threadgroup half4*>(&sm.ld.s_B[sg * 16 + wr][wc]);

    if (bq == 16 && L == 12) {
      // Dedicated low-register fast loop for 4.0 bpw (bq=16, L=12) with A + B software prefetch.
      uint32_t c_cur = 0u;
      uint32_t w_raw = valid_w ? stream32[lane] : 0u;
      const ushort src_lane = ushort((lane + 31) & 31);
      for (int tk = 0; tk < n_tiles_k; ++tk) {
        *adst = (valid_ar && (tk << 4) + ac < p.K) ? a_row4[(tk << 1) + ac4] : uint4(0u);
        if (valid_w) {
          const uint32_t w_nxt = (tk + 1 < n_tiles_k) ? stream32[(size_t(tk + 1) << 5) | uint32_t(lane)] : 0u;
          const uint32_t w = octane_bswap32_fast(w_raw);
          w_raw = w_nxt;
          const uint32_t wp = simd_shuffle(w, src_lane);
          const uint32_t carry = (lane == 0) ? c_cur : (wp & 0xFFu);
          c_cur = wp & 0xFFu;
          bdst[0] = half4(
              s_lut[((carry << 4) | (w >> 28)) & 0xFFFu],
              s_lut[((carry & 0xFu) << 8) | (w >> 24)],
              s_lut[w >> 20],
              s_lut[(w >> 16) & 0xFFFu]);
          bdst[1] = half4(
              s_lut[(w >> 12) & 0xFFFu],
              s_lut[(w >>  8) & 0xFFFu],
              s_lut[(w >>  4) & 0xFFFu],
              s_lut[ w        & 0xFFFu]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_wn && valid_wm) {
          const int a_row0 = wm * 32;
          const int b_row0 = wn * 32;
          #pragma unroll
          for (int kk = 0; kk < 16; kk += 8) {
            simdgroup_half8x8 a0, a1, a2, a3;
            simdgroup_load(a0, &sm.ld.s_A[a_row0 + 0][kk], 24);
            if (has_r8) simdgroup_load(a1, &sm.ld.s_A[a_row0 + 8][kk], 24);
            if (has_hi16) simdgroup_load(a2, &sm.ld.s_A[a_row0 + 16][kk], 24);
            if (has_r24) simdgroup_load(a3, &sm.ld.s_A[a_row0 + 24][kk], 24);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
              simdgroup_half8x8 bj;
              simdgroup_load(bj, &sm.ld.s_B[b_row0 + j * 8][kk], 24, ulong2(0, 0), true);
              simdgroup_multiply_accumulate(acc[0][j], a0, bj, acc[0][j]);
              if (has_r8) simdgroup_multiply_accumulate(acc[1][j], a1, bj, acc[1][j]);
              if (has_hi16) simdgroup_multiply_accumulate(acc[2][j], a2, bj, acc[2][j]);
              if (has_r24) simdgroup_multiply_accumulate(acc[3][j], a3, bj, acc[3][j]);
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    } else {
      const int g0 = (wr << 2) | (wh << 1);
      const uint32_t state_mask = (1u << L) - 1u;
      const int step_bits = 64 * bq;

      OctaneBDecodeState bst;
      octane_bdec_init(bst, row_stream, stream32, valid_w, bq, L, lane, wr, wh);

      for (int tk = 0; tk < n_tiles_k; ++tk) {
        *adst = (valid_ar && (tk << 4) + ac < p.K) ? a_row4[(tk << 1) + ac4] : uint4(0u);
        if (valid_w) {
          half4 w03, w47;
          octane_bdec_step(bst, row_stream, stream32, row_stream_bytes, tk, n_tiles_k, bq, L, lane,
                           g0, state_mask, step_bits, s_lut, w03, w47);
          bdst[0] = w03;
          bdst[1] = w47;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_wn && valid_wm) {
          const int a_row0 = wm * 32;
          const int b_row0 = wn * 32;
          #pragma unroll
          for (int kk = 0; kk < 16; kk += 8) {
            simdgroup_half8x8 a0, a1, a2, a3;
            simdgroup_load(a0, &sm.ld.s_A[a_row0 + 0][kk], 24);
            if (has_r8) simdgroup_load(a1, &sm.ld.s_A[a_row0 + 8][kk], 24);
            if (has_hi16) simdgroup_load(a2, &sm.ld.s_A[a_row0 + 16][kk], 24);
            if (has_r24) simdgroup_load(a3, &sm.ld.s_A[a_row0 + 24][kk], 24);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
              simdgroup_half8x8 bj;
              simdgroup_load(bj, &sm.ld.s_B[b_row0 + j * 8][kk], 24, ulong2(0, 0), true);
              simdgroup_multiply_accumulate(acc[0][j], a0, bj, acc[0][j]);
              if (has_r8) simdgroup_multiply_accumulate(acc[1][j], a1, bj, acc[1][j]);
              if (has_hi16) simdgroup_multiply_accumulate(acc[2][j], a2, bj, acc[2][j]);
              if (has_r24) simdgroup_multiply_accumulate(acc[3][j], a3, bj, acc[3][j]);
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

  // Explicit compile-time constant acc indices prevent Metal from spilling acc[4][4] to stack DRAM.
  if (valid_wn && valid_wm) {
    const int m0 = wm * 32;
    const int mr0 = min(rows - m0, 16);
    {
      simdgroup_store(acc[0][0], &sm.s_C[sg][0][0], 16);
      simdgroup_store(acc[0][1], &sm.s_C[sg][0][8], 16);
      if (has_r8) {
        simdgroup_store(acc[1][0], &sm.s_C[sg][8][0], 16);
        simdgroup_store(acc[1][1], &sm.s_C[sg][8][8], 16);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      for (int idx = lane; idx < mr0 * 16; idx += 32) {
        const int r = idx >> 4;
        const int c = idx & 15;
        if (wn_col_base + c < p.M) {
          y_rot[size_t(s0 + m0 + r) * p.M + (wn_col_base + c)] = sm.s_C[sg][r][c] * scale;
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (wn_col_base + 16 < p.M) {
      simdgroup_store(acc[0][2], &sm.s_C[sg][0][0], 16);
      simdgroup_store(acc[0][3], &sm.s_C[sg][0][8], 16);
      if (has_r8) {
        simdgroup_store(acc[1][2], &sm.s_C[sg][8][0], 16);
        simdgroup_store(acc[1][3], &sm.s_C[sg][8][8], 16);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      for (int idx = lane; idx < mr0 * 16; idx += 32) {
        const int r = idx >> 4;
        const int c = idx & 15;
        if (wn_col_base + 16 + c < p.M) {
          y_rot[size_t(s0 + m0 + r) * p.M + (wn_col_base + 16 + c)] = sm.s_C[sg][r][c] * scale;
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (has_hi16) {
      const int m1 = m0 + 16;
      const int mr1 = min(rows - m1, 16);
      {
        simdgroup_store(acc[2][0], &sm.s_C[sg][0][0], 16);
        simdgroup_store(acc[2][1], &sm.s_C[sg][0][8], 16);
        if (has_r24) {
          simdgroup_store(acc[3][0], &sm.s_C[sg][8][0], 16);
          simdgroup_store(acc[3][1], &sm.s_C[sg][8][8], 16);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int idx = lane; idx < mr1 * 16; idx += 32) {
          const int r = idx >> 4;
          const int c = idx & 15;
          if (wn_col_base + c < p.M) {
            y_rot[size_t(s0 + m1 + r) * p.M + (wn_col_base + c)] = sm.s_C[sg][r][c] * scale;
          }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (wn_col_base + 16 < p.M) {
        simdgroup_store(acc[2][2], &sm.s_C[sg][0][0], 16);
        simdgroup_store(acc[2][3], &sm.s_C[sg][0][8], 16);
        if (has_r24) {
          simdgroup_store(acc[3][2], &sm.s_C[sg][8][0], 16);
          simdgroup_store(acc[3][3], &sm.s_C[sg][8][8], 16);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int idx = lane; idx < mr1 * 16; idx += 32) {
          const int r = idx >> 4;
          const int c = idx & 15;
          if (wn_col_base + 16 + c < p.M) {
            y_rot[size_t(s0 + m1 + r) * p.M + (wn_col_base + 16 + c)] = sm.s_C[sg][r][c] * scale;
          }
        }
      }
    }
  }
}

// ---- P3: Fused WHT_out(gate_up) + SiLU + WHT_in(down) -> FP16 x_rot_dn ----

struct MoeWhtSiluWhtInParams {
  int32_t total_slots;
  int32_t M_gu;
  int32_t is_grouped;
};

kernel void octane_moe_wht_silu_wht_in_k(
    const device float* y_rot_gu [[buffer(0)]],
    const device int32_t* topk_ids [[buffer(1)]],
    const device int32_t* expert_tks [[buffer(2)]],
    const device OctaneMeta* metas_gu [[buffer(3)]],
    const device OctaneMeta* metas_dn [[buffer(4)]],
    device half* x_rot_dn [[buffer(5)]],
    constant MoeWhtSiluWhtInParams& p [[buffer(6)]],
    threadgroup float* s_buf [[threadgroup(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 bdim3 [[threads_per_threadgroup]]) {
  const uint bdim = bdim3.x;
  const int idx = int(tgid.x);
  if (idx >= p.total_slots) return;
  const int slot = (p.is_grouped != 0) ? expert_tks[idx] : idx;
  const int e = topk_ids[slot];
  const uint64_t seed_out_gu = metas_gu[e].seed_out;
  const uint64_t seed_in_dn = metas_dn[e].seed_in;
  const int half_m = p.M_gu >> 1;

  const device float* in_row = y_rot_gu + size_t(idx) * p.M_gu;
  device half* out_row = x_rot_dn + size_t(idx) * half_m;

  const bool do_gu = (seed_out_gu != 0ULL && (p.M_gu & (p.M_gu - 1)) == 0 && p.M_gu >= 16);
  const bool do_dn = (seed_in_dn != 0ULL && (half_m & (half_m - 1)) == 0 && half_m >= 16);

  // Fast 2-barrier vectorized fused path for M_gu == 1024, K_dn == 512 (tg=128, 100% active threads).
  if (bdim == 128u && p.M_gu == 1024 && do_gu && do_dn) {
    const device float4* in4 = reinterpret_cast<const device float4*>(in_row);
    device half4* out4 = reinterpret_cast<device half4*>(out_row);
    threadgroup float4* s_buf4 = reinterpret_cast<threadgroup float4*>(s_buf);
    const int lane = int(tid & 31u);
    const int warp = int(tid >> 5);

    float4 v0 = wht_radix4_f4(in4[int(tid)]);
    float4 v1 = wht_radix4_f4(in4[128 + int(tid)]);
    #pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
      float pr;
      pr = simd_shuffle_xor(v0.x, ushort(h)); v0.x = (lane & h) ? (pr - v0.x) : (v0.x + pr);
      pr = simd_shuffle_xor(v0.y, ushort(h)); v0.y = (lane & h) ? (pr - v0.y) : (v0.y + pr);
      pr = simd_shuffle_xor(v0.z, ushort(h)); v0.z = (lane & h) ? (pr - v0.z) : (v0.z + pr);
      pr = simd_shuffle_xor(v0.w, ushort(h)); v0.w = (lane & h) ? (pr - v0.w) : (v0.w + pr);
      pr = simd_shuffle_xor(v1.x, ushort(h)); v1.x = (lane & h) ? (pr - v1.x) : (v1.x + pr);
      pr = simd_shuffle_xor(v1.y, ushort(h)); v1.y = (lane & h) ? (pr - v1.y) : (v1.y + pr);
      pr = simd_shuffle_xor(v1.z, ushort(h)); v1.z = (lane & h) ? (pr - v1.z) : (v1.z + pr);
      pr = simd_shuffle_xor(v1.w, ushort(h)); v1.w = (lane & h) ? (pr - v1.w) : (v1.w + pr);
    }
    s_buf4[int(tid)] = v0 + v1;
    s_buf4[128 + int(tid)] = v0 - v1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int base_g = (lane << 2) + warp;
    float g0 = s_buf[base_g +   0], g1 = s_buf[base_g + 128], g2 = s_buf[base_g + 256], g3 = s_buf[base_g + 384];
    float u0 = s_buf[512 + base_g +   0], u1 = s_buf[512 + base_g + 128], u2 = s_buf[512 + base_g + 256], u3 = s_buf[512 + base_g + 384];
    wht_radix4_inplace(g0, g1, g2, g3);
    wht_radix4_inplace(u0, u1, u2, u3);

    const float inv_gu = 0.03125f;
    const int c0 = base_g +   0, c1 = base_g + 128, c2 = base_g + 256, c3 = base_g + 384;
    float a0 = silu_f(g0 * inv_gu * rademacher_sign(seed_out_gu, uint32_t(c0))) * (u0 * inv_gu * rademacher_sign(seed_out_gu, uint32_t(512 + c0))) * rademacher_sign(seed_in_dn, uint32_t(c0));
    float a1 = silu_f(g1 * inv_gu * rademacher_sign(seed_out_gu, uint32_t(c1))) * (u1 * inv_gu * rademacher_sign(seed_out_gu, uint32_t(512 + c1))) * rademacher_sign(seed_in_dn, uint32_t(c1));
    float a2 = silu_f(g2 * inv_gu * rademacher_sign(seed_out_gu, uint32_t(c2))) * (u2 * inv_gu * rademacher_sign(seed_out_gu, uint32_t(512 + c2))) * rademacher_sign(seed_in_dn, uint32_t(c2));
    float a3 = silu_f(g3 * inv_gu * rademacher_sign(seed_out_gu, uint32_t(c3))) * (u3 * inv_gu * rademacher_sign(seed_out_gu, uint32_t(512 + c3))) * rademacher_sign(seed_in_dn, uint32_t(c3));

    wht_radix4_inplace(a0, a1, a2, a3);
    #pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
      float pr;
      pr = simd_shuffle_xor(a0, ushort(h)); a0 = (lane & h) ? (pr - a0) : (a0 + pr);
      pr = simd_shuffle_xor(a1, ushort(h)); a1 = (lane & h) ? (pr - a1) : (a1 + pr);
      pr = simd_shuffle_xor(a2, ushort(h)); a2 = (lane & h) ? (pr - a2) : (a2 + pr);
      pr = simd_shuffle_xor(a3, ushort(h)); a3 = (lane & h) ? (pr - a3) : (a3 + pr);
    }
    s_buf[c0] = a0; s_buf[c1] = a1; s_buf[c2] = a2; s_buf[c3] = a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float4 r = wht_radix4_f4(s_buf4[int(tid)]);
    const float inv_dn = 0.044194173824159216f;
    out4[int(tid)] = half4(r * inv_dn);
    return;
  }

  // Fast 3-barrier fused path for M_gu == 1024, K_dn == 512 (tg=256 fallback).
  if (bdim == 256u && p.M_gu == 1024 && do_gu && do_dn) {
    const int lane = int(tid & 31u);
    const int warp = int(tid >> 5);
    float v[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) v[k] = in_row[(k << 8) + int(tid)];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      float x = v[k];
      #pragma unroll
      for (int h = 1; h < 32; h <<= 1) {
        const float pr = simd_shuffle_xor(x, ushort(h));
        x = (lane & h) ? (pr - x) : (x + pr);
      }
      v[k] = x;
    }
    const float a0 = v[0] + v[1], a1 = v[0] - v[1];
    const float a2 = v[2] + v[3], a3 = v[2] - v[3];
    s_buf[(0 << 8) + int(tid)] = a0 + a2;
    s_buf[(1 << 8) + int(tid)] = a1 + a3;
    s_buf[(2 << 8) + int(tid)] = a0 - a2;
    s_buf[(3 << 8) + int(tid)] = a1 - a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128u) {
      const int base = (warp << 8) + lane;
      float u[8];
      #pragma unroll
      for (int w = 0; w < 8; ++w) u[w] = s_buf[base + (w << 5)];
      wht_radix8_inplace(u);
      #pragma unroll
      for (int w = 0; w < 8; ++w) s_buf[base + (w << 5)] = u[w];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_gu_1024 = 0.03125f;
    const float g0 = s_buf[tid] * inv_gu_1024 * rademacher_sign(seed_out_gu, uint32_t(tid));
    const float u0 = s_buf[512u + tid] * inv_gu_1024 * rademacher_sign(seed_out_gu, uint32_t(512u + tid));
    const float g1 = s_buf[256u + tid] * inv_gu_1024 * rademacher_sign(seed_out_gu, uint32_t(256u + tid));
    const float u1 = s_buf[768u + tid] * inv_gu_1024 * rademacher_sign(seed_out_gu, uint32_t(768u + tid));
    float v0 = silu_f(g0) * u0 * rademacher_sign(seed_in_dn, uint32_t(tid));
    float v1 = silu_f(g1) * u1 * rademacher_sign(seed_in_dn, uint32_t(256u + tid));
    #pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
      const float p0 = simd_shuffle_xor(v0, ushort(h));
      v0 = (lane & h) ? (p0 - v0) : (v0 + p0);
      const float p1 = simd_shuffle_xor(v1, ushort(h));
      v1 = (lane & h) ? (p1 - v1) : (v1 + p1);
    }
    s_buf[tid] = v0 + v1;
    s_buf[256u + tid] = v0 - v1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
      const int base = (warp << 8) + lane;
      float u[8];
      #pragma unroll
      for (int w = 0; w < 8; ++w) u[w] = s_buf[base + (w << 5)];
      wht_radix8_inplace(u);
      const float inv_dn_512 = 0.044194173824159216f;
      #pragma unroll
      for (int w = 0; w < 8; ++w) out_row[base + (w << 5)] = half(u[w] * inv_dn_512);
    }
    return;
  }

  for (int i = int(tid); i < p.M_gu; i += int(bdim)) s_buf[i] = in_row[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (do_gu) wht_shared_inplace(s_buf, p.M_gu, int(tid), int(bdim));

  const float inv_gu = do_gu ? rsqrt(float(p.M_gu)) : 1.0f;
  float act_v[16];
  const int n_iter = (half_m + int(bdim) - 1) / int(bdim);
  for (int k = 0; k < n_iter; ++k) {
    const int d = int(tid) + k * int(bdim);
    if (d < half_m) {
      float g = s_buf[d] * inv_gu;
      float u = s_buf[half_m + d] * inv_gu;
      if (do_gu) {
        g *= rademacher_sign(seed_out_gu, uint32_t(d));
        u *= rademacher_sign(seed_out_gu, uint32_t(half_m + d));
      }
      float v = silu_f(g) * u;
      if (do_dn) v *= rademacher_sign(seed_in_dn, uint32_t(d));
      act_v[k] = v;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int k = 0; k < n_iter; ++k) {
    const int d = int(tid) + k * int(bdim);
    if (d < half_m) s_buf[d] = act_v[k];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (do_dn) wht_shared_inplace(s_buf, half_m, int(tid), int(bdim));
  const float inv_dn = do_dn ? rsqrt(float(half_m)) : 1.0f;
  for (int d = int(tid); d < half_m; d += int(bdim)) out_row[d] = half(s_buf[d] * inv_dn);
}

// ---- P3: Fused WHT_out(down, M_dn == 2048) + Weighted Combine + Shared Expert -> BF16 out ----

struct MoeWhtOutCombineParams {
  int32_t ld_shared;
  int32_t ld_sgate;
  int32_t ld_out;
  int32_t tokens;
  int32_t top_k;
  int32_t has_shared;
  int32_t has_sgate;
  int32_t has_orig_to_grp;
};

kernel void octane_moe_wht_out_combine_2048_k(
    const device float* y_rot [[buffer(0)]],
    const device int32_t* topk_ids [[buffer(1)]],
    const device float* topk_weights [[buffer(2)]],
    const device int32_t* orig_to_grp [[buffer(3)]],
    const device OctaneMeta* metas [[buffer(4)]],
    const device uint16_t* shared_out [[buffer(5)]],
    const device uint16_t* shared_gate_logit [[buffer(6)]],
    device uint16_t* out [[buffer(7)]],
    constant MoeWhtOutCombineParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const int tok = int(tgid.x);
  if (tok >= p.tokens) return;

  // tg=128 vectorized float4/ushort4 double-buffered WHT_out_combine_2048 (16 KB -> 1 barrier/slot).
  threadgroup float4 s_buf[2][512];  // 16 KB double-buffered
  const int lane = int(tid & 31u);
  const int warp = int(tid >> 5);
  const int base4 = (warp << 7) + lane;
  const float inv_sqrt_2048 = 0.02209708691207961f;

  float4 acc0 = float4(0.0f), acc1 = float4(0.0f), acc2 = float4(0.0f), acc3 = float4(0.0f);
  int buf_idx = 0;

  for (int s = 0; s < p.top_k; ++s) {
    const int slot = tok * p.top_k + s;
    const int gpos = (p.has_orig_to_grp != 0) ? orig_to_grp[slot] : slot;
    if (gpos < 0) continue;
    const int e = topk_ids[slot];
    const float wt = topk_weights[slot];
    const uint64_t seed = metas[e].seed_out;
    const device float4* in4 = reinterpret_cast<const device float4*>(y_rot + size_t(gpos) * 2048u);

    if (seed == 0ULL) {
      const float4 wv = float4(wt);
      acc0 = fma(wv, in4[base4 +  0], acc0);
      acc1 = fma(wv, in4[base4 + 32], acc1);
      acc2 = fma(wv, in4[base4 + 64], acc2);
      acc3 = fma(wv, in4[base4 + 96], acc3);
      continue;
    }

    float4 v[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      float4 r = wht_radix4_f4(in4[(k << 7) + int(tid)]);
      #pragma unroll
      for (int h = 1; h < 32; h <<= 1) {
        float pr;
        pr = simd_shuffle_xor(r.x, ushort(h)); r.x = (lane & h) ? (pr - r.x) : (r.x + pr);
        pr = simd_shuffle_xor(r.y, ushort(h)); r.y = (lane & h) ? (pr - r.y) : (r.y + pr);
        pr = simd_shuffle_xor(r.z, ushort(h)); r.z = (lane & h) ? (pr - r.z) : (r.z + pr);
        pr = simd_shuffle_xor(r.w, ushort(h)); r.w = (lane & h) ? (pr - r.w) : (r.w + pr);
      }
      v[k] = r;
    }
    threadgroup float4* sb = s_buf[buf_idx];
    {
      const float4 a0 = v[0] + v[1], a1 = v[0] - v[1];
      const float4 a2 = v[2] + v[3], a3 = v[2] - v[3];
      sb[(0 << 7) + int(tid)] = a0 + a2;
      sb[(1 << 7) + int(tid)] = a1 + a3;
      sb[(2 << 7) + int(tid)] = a0 - a2;
      sb[(3 << 7) + int(tid)] = a1 - a3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float4 u0 = sb[base4 +  0];
    const float4 u1 = sb[base4 + 32];
    const float4 u2 = sb[base4 + 64];
    const float4 u3 = sb[base4 + 96];
    const float4 b0 = u0 + u1, b1 = u0 - u1;
    const float4 b2 = u2 + u3, b3 = u2 - u3;
    const float ws = wt * inv_sqrt_2048;
    auto accum_signed = [&](int i4, float4 val, thread float4& acc) {
      const int col = i4 << 2;
      acc.x = fma(ws, val.x * rademacher_sign(seed, uint32_t(col + 0)), acc.x);
      acc.y = fma(ws, val.y * rademacher_sign(seed, uint32_t(col + 1)), acc.y);
      acc.z = fma(ws, val.z * rademacher_sign(seed, uint32_t(col + 2)), acc.z);
      acc.w = fma(ws, val.w * rademacher_sign(seed, uint32_t(col + 3)), acc.w);
    };
    accum_signed(base4 +  0, b0 + b2, acc0);
    accum_signed(base4 + 32, b1 + b3, acc1);
    accum_signed(base4 + 64, b0 - b2, acc2);
    accum_signed(base4 + 96, b1 - b3, acc3);
    buf_idx ^= 1;
  }

  if (p.has_shared != 0) {
    float sg = 1.0f;
    if (p.has_sgate != 0) {
      const float logit = bf16_to_f32(shared_gate_logit[size_t(tok) * p.ld_sgate]);
      sg = 1.0f / (1.0f + exp(-logit));
    }
    const device uint16_t* sh_row = shared_out + size_t(tok) * p.ld_shared;
    auto add_sh = [&](int i4, thread float4& acc) {
      const int col = i4 << 2;
      if ((p.ld_shared & 3) == 0) {
        const ushort4 raw = reinterpret_cast<const device ushort4*>(sh_row)[i4];
        acc = fma(float4(sg), float4(bf16_to_f32(raw.x), bf16_to_f32(raw.y), bf16_to_f32(raw.z), bf16_to_f32(raw.w)), acc);
      } else {
        acc = fma(float4(sg), float4(bf16_to_f32(sh_row[col + 0]), bf16_to_f32(sh_row[col + 1]),
                                     bf16_to_f32(sh_row[col + 2]), bf16_to_f32(sh_row[col + 3])), acc);
      }
    };
    add_sh(base4 +  0, acc0);
    add_sh(base4 + 32, acc1);
    add_sh(base4 + 64, acc2);
    add_sh(base4 + 96, acc3);
  }

  device uint16_t* out_row = out + size_t(tok) * p.ld_out;
  auto store_bf16_4 = [&](int i4, float4 acc) {
    const ushort4 packed = ushort4(f32_to_bf16(acc.x), f32_to_bf16(acc.y), f32_to_bf16(acc.z), f32_to_bf16(acc.w));
    if ((p.ld_out & 3) == 0) {
      reinterpret_cast<device ushort4*>(out_row)[i4] = packed;
    } else {
      const int col = i4 << 2;
      out_row[col + 0] = packed.x; out_row[col + 1] = packed.y;
      out_row[col + 2] = packed.z; out_row[col + 3] = packed.w;
    }
  };
  store_bf16_4(base4 +  0, acc0);
  store_bf16_4(base4 + 32, acc1);
  store_bf16_4(base4 + 64, acc2);
  store_bf16_4(base4 + 96, acc3);
}

// ---- Fallback / Standalone MoE WHT_out, SiLU pack, and Combine kernels ----

struct MoeWhtOutParams {
  int32_t total_slots;
  int32_t M;
  int32_t is_grouped;
};

kernel void octane_moe_wht_out_k(
    const device float* y_rot [[buffer(0)]],
    const device int32_t* topk_ids [[buffer(1)]],
    const device int32_t* expert_tks [[buffer(2)]],
    const device OctaneMeta* metas [[buffer(3)]],
    device float* y_out [[buffer(4)]],
    constant MoeWhtOutParams& p [[buffer(5)]],
    threadgroup float* s_buf [[threadgroup(0)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 bdim3 [[threads_per_threadgroup]]) {
  const uint bdim = bdim3.x;
  const int idx = int(tgid.y);
  if (idx >= p.total_slots) return;
  const int slot = (p.is_grouped != 0) ? expert_tks[idx] : idx;
  const int e = topk_ids[slot];
  const uint64_t seed = metas[e].seed_out;
  const int n_blk = int(pow2_div(uint32_t(p.M)));
  const int base = int(tgid.x) * n_blk;
  if (base >= p.M) return;

  const device float* in_row = y_rot + size_t(idx) * p.M + base;
  device float* out_row = y_out + size_t(slot) * p.M + base;

  if (seed == 0ULL || n_blk < 16) {
    for (int i = int(tid); i < n_blk; i += int(bdim)) out_row[i] = in_row[i];
    return;
  }

  // 1-barrier vectorized float4 fast path for WHT-2048 -> F32 (tg=128).
  if (bdim == 128u && n_blk == 2048) {
    const device float4* in4 = reinterpret_cast<const device float4*>(in_row);
    device float4* out4 = reinterpret_cast<device float4*>(out_row);
    threadgroup float4* s_buf4 = reinterpret_cast<threadgroup float4*>(s_buf);
    const int lane = int(tid & 31u);
    const int warp = int(tid >> 5);
    float4 v[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      float4 r = wht_radix4_f4(in4[(k << 7) + int(tid)]);
      #pragma unroll
      for (int h = 1; h < 32; h <<= 1) {
        float pr;
        pr = simd_shuffle_xor(r.x, ushort(h)); r.x = (lane & h) ? (pr - r.x) : (r.x + pr);
        pr = simd_shuffle_xor(r.y, ushort(h)); r.y = (lane & h) ? (pr - r.y) : (r.y + pr);
        pr = simd_shuffle_xor(r.z, ushort(h)); r.z = (lane & h) ? (pr - r.z) : (r.z + pr);
        pr = simd_shuffle_xor(r.w, ushort(h)); r.w = (lane & h) ? (pr - r.w) : (r.w + pr);
      }
      v[k] = r;
    }
    {
      const float4 a0 = v[0] + v[1], a1 = v[0] - v[1];
      const float4 a2 = v[2] + v[3], a3 = v[2] - v[3];
      s_buf4[(0 << 7) + int(tid)] = a0 + a2;
      s_buf4[(1 << 7) + int(tid)] = a1 + a3;
      s_buf4[(2 << 7) + int(tid)] = a0 - a2;
      s_buf4[(3 << 7) + int(tid)] = a1 - a3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int base4 = (warp << 7) + lane;
    const float4 u0 = s_buf4[base4 +  0];
    const float4 u1 = s_buf4[base4 + 32];
    const float4 u2 = s_buf4[base4 + 64];
    const float4 u3 = s_buf4[base4 + 96];
    const float4 b0 = u0 + u1, b1 = u0 - u1;
    const float4 b2 = u2 + u3, b3 = u2 - u3;
    const float inv_sqrt_2048 = 0.02209708691207961f;
    auto store_signed = [&](int i4, float4 val) {
      const int col = base + (i4 << 2);
      out4[i4] = float4(
          val.x * inv_sqrt_2048 * rademacher_sign(seed, uint32_t(col + 0)),
          val.y * inv_sqrt_2048 * rademacher_sign(seed, uint32_t(col + 1)),
          val.z * inv_sqrt_2048 * rademacher_sign(seed, uint32_t(col + 2)),
          val.w * inv_sqrt_2048 * rademacher_sign(seed, uint32_t(col + 3)));
    };
    store_signed(base4 +  0, b0 + b2);
    store_signed(base4 + 32, b1 + b3);
    store_signed(base4 + 64, b0 - b2);
    store_signed(base4 + 96, b1 - b3);
    return;
  }

  // 1-barrier fast path for WHT-2048 -> F32.
  if (bdim == 256u && n_blk == 2048) {
    const int lane = int(tid & 31u);
    const int warp = int(tid >> 5);
    float v[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = in_row[(k << 8) + int(tid)];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      float x = v[k];
      #pragma unroll
      for (int h = 1; h < 32; h <<= 1) {
        const float pr = simd_shuffle_xor(x, ushort(h));
        x = (lane & h) ? (pr - x) : (x + pr);
      }
      v[k] = x;
    }
    wht_radix8_inplace(v);
    #pragma unroll
    for (int k = 0; k < 8; ++k) s_buf[(k << 8) + int(tid)] = v[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int wbase = (warp << 8) + lane;
    #pragma unroll
    for (int w = 0; w < 8; ++w) v[w] = s_buf[wbase + (w << 5)];
    wht_radix8_inplace(v);
    const float inv_sqrt_2048 = 0.02209708691207961f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      const int col = wbase + (w << 5);
      out_row[col] = v[w] * inv_sqrt_2048 * rademacher_sign(seed, uint32_t(base + col));
    }
    return;
  }

  // 1-barrier fast path for WHT-1024 -> F32.
  if (bdim == 256u && n_blk == 1024) {
    const int lane = int(tid & 31u);
    const int warp = int(tid >> 5);
    float v[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) v[k] = in_row[(k << 8) + int(tid)];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      float x = v[k];
      #pragma unroll
      for (int h = 1; h < 32; h <<= 1) {
        const float pr = simd_shuffle_xor(x, ushort(h));
        x = (lane & h) ? (pr - x) : (x + pr);
      }
      v[k] = x;
    }
    const float a0 = v[0] + v[1], a1 = v[0] - v[1];
    const float a2 = v[2] + v[3], a3 = v[2] - v[3];
    s_buf[(0 << 8) + int(tid)] = a0 + a2;
    s_buf[(1 << 8) + int(tid)] = a1 + a3;
    s_buf[(2 << 8) + int(tid)] = a0 - a2;
    s_buf[(3 << 8) + int(tid)] = a1 - a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128u) {
      const int wbase = (warp << 8) + lane;
      float u[8];
      #pragma unroll
      for (int w = 0; w < 8; ++w) u[w] = s_buf[wbase + (w << 5)];
      wht_radix8_inplace(u);
      const float inv_sqrt_1024 = 0.03125f;
      #pragma unroll
      for (int w = 0; w < 8; ++w) {
        const int col = wbase + (w << 5);
        out_row[col] = u[w] * inv_sqrt_1024 * rademacher_sign(seed, uint32_t(base + col));
      }
    }
    return;
  }

  // 1-barrier fast path for WHT-512 -> F32.
  if (bdim == 256u && n_blk == 512) {
    const int lane = int(tid & 31u);
    const int warp = int(tid >> 5);
    float v0 = in_row[tid];
    float v1 = in_row[256u + tid];
    #pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
      const float p0 = simd_shuffle_xor(v0, ushort(h));
      v0 = (lane & h) ? (p0 - v0) : (v0 + p0);
      const float p1 = simd_shuffle_xor(v1, ushort(h));
      v1 = (lane & h) ? (p1 - v1) : (v1 + p1);
    }
    s_buf[tid] = v0 + v1;
    s_buf[256u + tid] = v0 - v1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
      const int wbase = (warp << 8) + lane;
      float u[8];
      #pragma unroll
      for (int w = 0; w < 8; ++w) u[w] = s_buf[wbase + (w << 5)];
      wht_radix8_inplace(u);
      const float inv_sqrt_512 = 0.044194173824159216f;
      #pragma unroll
      for (int w = 0; w < 8; ++w) {
        const int col = wbase + (w << 5);
        out_row[col] = u[w] * inv_sqrt_512 * rademacher_sign(seed, uint32_t(base + col));
      }
    }
    return;
  }

  for (int i = int(tid); i < n_blk; i += int(bdim)) s_buf[i] = in_row[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  wht_shared_inplace(s_buf, n_blk, int(tid), int(bdim));
  const float inv_sqrt = rsqrt(float(n_blk));
  for (int i = int(tid); i < n_blk; i += int(bdim)) {
    out_row[i] = s_buf[i] * inv_sqrt * rademacher_sign(seed, uint32_t(base + i));
  }
}

struct MoeSiluParams {
  int32_t total_slots;
  int32_t half_m;
};

kernel void octane_moe_silu_pack_k(
    const device float* gu_out [[buffer(0)]],
    device uint16_t* act [[buffer(1)]],
    constant MoeSiluParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  const int idx = int(gid);
  const int total = p.total_slots * p.half_m;
  if (idx >= total) return;
  const int slot = idx / p.half_m;
  const int d = idx % p.half_m;
  const device float* row = gu_out + size_t(slot) * (2 * p.half_m);
  act[idx] = f32_to_bf16(silu_f(row[d]) * row[p.half_m + d]);
}

struct MoeCombineParams {
  int32_t ld_shared;
  int32_t ld_sgate;
  int32_t ld_out;
  int32_t tokens;
  int32_t top_k;
  int32_t D;
  int32_t has_shared;
  int32_t has_sgate;
};

kernel void octane_moe_combine_k(
    const device float* dn_slots [[buffer(0)]],
    const device float* topk_weights [[buffer(1)]],
    const device uint16_t* shared_out [[buffer(2)]],
    const device uint16_t* shared_gate_logit [[buffer(3)]],
    device uint16_t* out [[buffer(4)]],
    constant MoeCombineParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
  const int idx = int(gid);
  const int total = p.tokens * p.D;
  if (idx >= total) return;
  const int tok = idx / p.D;
  const int d = idx % p.D;
  float sum = 0.0f;
  for (int s = 0; s < p.top_k; ++s) {
    const int slot = tok * p.top_k + s;
    sum = fma(topk_weights[slot], dn_slots[size_t(slot) * p.D + d], sum);
  }
  if (p.has_shared) {
    float sg = 1.0f;
    if (p.has_sgate) {
      const float logit = bf16_to_f32(shared_gate_logit[size_t(tok) * p.ld_sgate]);
      sg = 1.0f / (1.0f + exp(-logit));
    }
    sum = fma(sg, bf16_to_f32(shared_out[size_t(tok) * p.ld_shared + d]), sum);
  }
  out[size_t(tok) * p.ld_out + d] = f32_to_bf16(sum);
}

kernel void octane_moe_combine_vec4_k(
    const device float* dn_slots [[buffer(0)]],
    const device float* topk_weights [[buffer(1)]],
    const device uint16_t* shared_out [[buffer(2)]],
    const device uint16_t* shared_gate_logit [[buffer(3)]],
    device uint16_t* out [[buffer(4)]],
    constant MoeCombineParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const int tok = int(tgid.y);
  if (tok >= p.tokens) return;
  const int d4 = int(tgid.x) * 64 + int(tid);
  const int d = d4 << 2;
  if (d >= p.D) return;

  float4 sum = float4(0.0f);
  const int slot_base = tok * p.top_k;
  const int stride4 = p.D >> 2;
  const device float4* dn4 = reinterpret_cast<const device float4*>(dn_slots);
  for (int s = 0; s < p.top_k; ++s) {
    const int slot = slot_base + s;
    sum = fma(float4(topk_weights[slot]), dn4[size_t(slot) * stride4 + d4], sum);
  }
  if (p.has_shared != 0) {
    float sg = 1.0f;
    if (p.has_sgate != 0) {
      const float logit = bf16_to_f32(shared_gate_logit[size_t(tok) * p.ld_sgate]);
      sg = 1.0f / (1.0f + exp(-logit));
    }
    const device uint16_t* sh_row = shared_out + size_t(tok) * p.ld_shared + d;
    const float4 shv = float4(bf16_to_f32(sh_row[0]), bf16_to_f32(sh_row[1]),
                              bf16_to_f32(sh_row[2]), bf16_to_f32(sh_row[3]));
    sum = fma(float4(sg), shv, sum);
  }
  device uint16_t* out_row = out + size_t(tok) * p.ld_out + d;
  out_row[0] = f32_to_bf16(sum.x);
  out_row[1] = f32_to_bf16(sum.y);
  out_row[2] = f32_to_bf16(sum.z);
  out_row[3] = f32_to_bf16(sum.w);
}
)msl";

double normal_ppf(double p) {
  static constexpr double a[6] = {
      -3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
      1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00};
  static constexpr double b[5] = {
      -5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
      6.680131188771972e+01, -1.328068155288572e+01};
  static constexpr double c[6] = {
      -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
      -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00};
  static constexpr double d[4] = {
      7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
      3.754408661907416e+00};
  constexpr double plow = 0.02425;
  constexpr double phigh = 1.0 - plow;
  if (p < plow) {
    const double q = std::sqrt(-2.0 * std::log(p));
    return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
           ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
  }
  if (p <= phigh) {
    const double q = p - 0.5;
    const double r = q * q;
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
  }
  const double q = std::sqrt(-2.0 * std::log(1.0 - p));
  return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
         ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
}

inline uint16_t host_f32_to_f16(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000u;
  int exp = static_cast<int>((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x7FFFFFu;
  if (exp <= 0) return static_cast<uint16_t>(sign);
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
  return static_cast<uint16_t>(sign | ((static_cast<uint32_t>(exp) << 10) + ((mant + 0x1000u) >> 13)));
}

const float* get_lut1024(backend::Stream& s) {
  void* ptr = mtl::scratch_buffer(s, "octane_lut1024", 1024 * sizeof(float));
  if (!ptr) return nullptr;
  auto* lut = static_cast<float*>(ptr);
  if (lut[0] == 0.0f && lut[1023] == 0.0f) {
    double var = 0.0;
    double tmp[1024];
    for (int i = 0; i < 1024; ++i) {
      tmp[i] = normal_ppf((static_cast<double>(i) + 0.5) / 1024.0);
      var += tmp[i] * tmp[i];
    }
    const double inv_std = 1.0 / std::sqrt(var / 1024.0);
    for (int i = 0; i < 1024; ++i) lut[i] = static_cast<float>(tmp[i] * inv_std);
  }
  return lut;
}

const uint16_t* get_lut4096_f16(backend::Stream& s) {
  void* ptr = mtl::scratch_buffer(s, "octane_lut4096_f16", 4096 * sizeof(uint16_t));
  if (!ptr) return nullptr;
  auto* lut = static_cast<uint16_t*>(ptr);
  if (lut[0] == 0u && lut[4095] == 0u) {
    float base_lut[1024];
    double var = 0.0;
    double tmp[1024];
    for (int i = 0; i < 1024; ++i) {
      tmp[i] = normal_ppf((static_cast<double>(i) + 0.5) / 1024.0);
      var += tmp[i] * tmp[i];
    }
    const double inv_std = 1.0 / std::sqrt(var / 1024.0);
    for (int i = 0; i < 1024; ++i) base_lut[i] = static_cast<float>(tmp[i] * inv_std);
    for (uint32_t st = 0; st < 4096u; ++st) {
      const uint32_t idx = (((st * 0x9E3779B1u) ^ (st >> 5)) >> 22) & 1023u;
      lut[st] = host_f32_to_f16(base_lut[idx]);
    }
  }
  return lut;
}

int host_pow2_div(int n) { return (n <= 0) ? 1 : (n & -n); }

Status dispatch_moe_gemv_b1(backend::Stream& stream, const MoeExpertsDesc& w,
                            const uint16_t* d_lut_f16, const int32_t* topk_ids,
                            const void* x_rot_f16, float* y_rot,
                            int cur_slots, int M, int K) {
  struct { int32_t total_slots, M, K; } gp{cur_slots, M, K};
  mtl::BufferArg bufs[6] = {{0, w.data}, {1, w.scales}, {2, d_lut_f16}, {3, topk_ids}, {4, x_rot_f16}, {5, y_rot}};
  mtl::BytesArg bytes[1] = {{6, &gp, sizeof(gp)}};
  mtl::Dispatch d;
  d.library_name = kOctaneLib;
  d.msl_source = kOctaneMsl;
  if (K > 1024 && M >= 512) {
    d.kernel_name = "octane_moe_gemv_b1_4x2_k";
    d.grid[0] = static_cast<uint32_t>((M + 63) / 64);
    d.tg[0] = 256;
  } else if (K <= 1024 && M >= 512) {
    d.kernel_name = "octane_moe_gemv_b1_8x1_k";
    d.grid[0] = static_cast<uint32_t>((M + 127) / 128);
    d.tg[0] = 256;
  } else {
    d.kernel_name = "octane_moe_gemv_b1_2x4_k";
    d.grid[0] = static_cast<uint32_t>((M + 31) / 32);
    d.tg[0] = 256;
  }
  d.grid[1] = static_cast<uint32_t>(cur_slots);
  d.bufs = bufs;
  d.num_bufs = 6;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(stream, d);
}

Status dispatch_moe_gemv_grouped(backend::Stream& stream, const MoeExpertsDesc& w,
                                 const uint16_t* d_lut_f16, const int32_t* d_uexp,
                                 const uint64_t* d_umask, const int32_t* d_unum,
                                 const void* x_rot_f16, float* y_rot,
                                 int cur_slots, int M, int K) {
  struct { int32_t total_slots, M, K; } gp{cur_slots, M, K};
  mtl::BufferArg bufs[8] = {
      {0, w.data}, {1, w.scales}, {2, d_lut_f16}, {3, d_uexp},
      {4, d_umask}, {5, d_unum}, {6, x_rot_f16}, {7, y_rot}};
  mtl::BytesArg bytes[1] = {{8, &gp, sizeof(gp)}};
  mtl::Dispatch d;
  d.library_name = kOctaneLib;
  d.msl_source = kOctaneMsl;
  if (K > 1024) {
    d.kernel_name = "octane_moe_gemv_grouped_2s_4x2_k";
    d.grid[0] = static_cast<uint32_t>((M + 63) / 64);
    d.tg[0] = 256;
  } else {
    d.kernel_name = "octane_moe_gemv_grouped_4x1_k";
    d.grid[0] = static_cast<uint32_t>((M + 63) / 64);
    d.tg[0] = 128;
  }
  d.grid[1] = static_cast<uint32_t>(cur_slots);
  d.bufs = bufs;
  d.num_bufs = 8;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(stream, d);
}

Status dispatch_moe_combine(backend::Stream& stream, const float* dn_slots,
                            const float* topk_weights, const uint16_t* shared_out, int ld_shared,
                            const uint16_t* shared_gate_logit, int ld_sgate, uint16_t* out,
                            int ld_out, int tokens, int top_k, int D) {
  struct { int32_t ld_shared, ld_sgate, ld_out, tokens, top_k, D, has_shared, has_sgate; } cp{
      ld_shared, ld_sgate, ld_out, tokens, top_k, D, shared_out ? 1 : 0, shared_gate_logit ? 1 : 0};
  mtl::BufferArg bufs[5] = {
      {0, dn_slots}, {1, topk_weights}, {2, shared_out ? shared_out : out},
      {3, shared_gate_logit ? shared_gate_logit : out}, {4, out}};
  mtl::BytesArg bytes[1] = {{5, &cp, sizeof(cp)}};
  mtl::Dispatch d;
  d.library_name = kOctaneLib;
  d.msl_source = kOctaneMsl;
  if ((D & 3) == 0) {
    d.kernel_name = "octane_moe_combine_vec4_k";
    d.grid[0] = static_cast<uint32_t>(((D >> 2) + 63) / 64);
    d.grid[1] = static_cast<uint32_t>(tokens);
    d.tg[0] = 64;
  } else {
    d.kernel_name = "octane_moe_combine_k";
    d.grid[0] = static_cast<uint32_t>((tokens * D + 255) / 256);
    d.tg[0] = 256;
  }
  d.bufs = bufs;
  d.num_bufs = 5;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(stream, d);
}

Status run_octane_linear_metal(
    backend::Stream& s, const MatrixDesc& w,
    const uint16_t* x, int ldx, int tokens,
    void* y, kernels::dense::DType y_type, int ldy,
    const void* residual, int ld_residual) {
  const float* d_lut = get_lut1024(s);
  if (!d_lut) return resource_exhausted("octane metal: failed to allocate lut1024");

  const int M = w.n;
  const int K = w.k;
  const int n_blk_k = host_pow2_div(K);
  const int n_blk_m = host_pow2_div(M);
  const uint32_t th_k = static_cast<uint32_t>(std::min(256, std::max(32, n_blk_k / 2)));
  const uint32_t th_m = static_cast<uint32_t>(std::min(256, std::max(32, n_blk_m / 2)));
  const bool y_f32 = (y_type == kernels::dense::DType::kF32);

  if (tokens <= 8) {
    const size_t x_bytes = static_cast<size_t>(tokens) * K * sizeof(float);
    const size_t y_bytes = static_cast<size_t>(tokens) * M * sizeof(float);
    const size_t off_y = (x_bytes + 255u) & ~size_t(255u);
    void* scratch = mtl::scratch_buffer(s, "octane_decode_scratch", std::max(size_t{32} << 20, off_y + y_bytes));
    if (!scratch) return resource_exhausted("octane metal: failed to allocate decode scratch");
    auto* x_rot = static_cast<uint8_t*>(scratch);
    auto* y_rot = static_cast<uint8_t*>(scratch) + off_y;

    {
      struct { int32_t ldx, ld_out, tokens, N, out_bf16; } p{ldx, K, tokens, K, 0};
      mtl::BufferArg bufs[3] = {{0, x}, {1, x_rot}, {2, w.scales}};
      mtl::BytesArg bytes[1] = {{3, &p, sizeof(p)}};
      mtl::Dispatch d;
      d.library_name = kOctaneLib; d.msl_source = kOctaneMsl; d.kernel_name = "octane_wht_in_k";
      d.grid[0] = static_cast<uint32_t>(K / n_blk_k); d.grid[1] = static_cast<uint32_t>(tokens);
      d.tg[0] = th_k; d.smem_bytes = static_cast<uint32_t>(n_blk_k * sizeof(float));
      d.bufs = bufs; d.num_bufs = 3; d.bytes = bytes; d.num_bytes = 1;
      TS_RETURN_IF_ERROR(mtl::dispatch(s, d));
    }
    {
      struct { int32_t M, K, ld_x, ld_y, tokens; } p{M, K, K, M, tokens};
      mtl::BufferArg bufs[5] = {{0, w.data}, {1, w.scales}, {2, d_lut}, {3, x_rot}, {4, y_rot}};
      mtl::BytesArg bytes[1] = {{5, &p, sizeof(p)}};
      mtl::Dispatch d;
      d.library_name = kOctaneLib; d.msl_source = kOctaneMsl; d.kernel_name = "octane_gemv_rot_k";
      d.grid[0] = static_cast<uint32_t>(M / 16); d.tg[0] = 256;
      d.bufs = bufs; d.num_bufs = 5; d.bytes = bytes; d.num_bytes = 1;
      TS_RETURN_IF_ERROR(mtl::dispatch(s, d));
    }
    {
      struct { int32_t ld_in, ldy, ld_res, tokens, M, y_f32, has_res; } p{
          M, ldy, ld_residual, tokens, M, y_f32 ? 1 : 0, residual ? 1 : 0};
      mtl::BufferArg bufs[4] = {{0, y_rot}, {1, y}, {2, residual ? residual : y}, {3, w.scales}};
      mtl::BytesArg bytes[1] = {{4, &p, sizeof(p)}};
      mtl::Dispatch d;
      d.library_name = kOctaneLib; d.msl_source = kOctaneMsl; d.kernel_name = "octane_wht_out_k";
      d.grid[0] = static_cast<uint32_t>(M / n_blk_m); d.grid[1] = static_cast<uint32_t>(tokens);
      d.tg[0] = th_m; d.smem_bytes = static_cast<uint32_t>(n_blk_m * sizeof(float));
      d.bufs = bufs; d.num_bufs = 4; d.bytes = bytes; d.num_bytes = 1;
      return mtl::dispatch(s, d);
    }
  }

  constexpr int kPrefillChunk = 512;
  const int chunk_max = std::min(tokens, kPrefillChunk);
  const size_t w_bytes = static_cast<size_t>(M) * K * sizeof(uint16_t);
  const size_t x_bytes = static_cast<size_t>(chunk_max) * K * sizeof(uint16_t);
  const size_t y_bytes = static_cast<size_t>(chunk_max) * M * sizeof(float);
  const size_t off_x = (w_bytes + 255u) & ~size_t(255u);
  const size_t off_y = (off_x + x_bytes + 255u) & ~size_t(255u);
  void* scratch = mtl::scratch_buffer(s, "octane_prefill_scratch", std::max(size_t{64} << 20, off_y + y_bytes));
  if (!scratch) return resource_exhausted("octane metal: failed to allocate prefill scratch");
  auto* w_bf16 = static_cast<uint16_t*>(scratch);
  auto* x_bf16 = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(scratch) + off_x);
  auto* y_rot = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + off_y);

  {
    struct { int32_t M, K; } p{M, K};
    mtl::BufferArg bufs[4] = {{0, w.data}, {1, w.scales}, {2, d_lut}, {3, w_bf16}};
    mtl::BytesArg bytes[1] = {{4, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kOctaneLib; d.msl_source = kOctaneMsl; d.kernel_name = "octane_dequant_rot_bf16_k";
    d.grid[0] = static_cast<uint32_t>(M / 16); d.grid[1] = static_cast<uint32_t>(K / 16); d.tg[0] = 256;
    d.bufs = bufs; d.num_bufs = 4; d.bytes = bytes; d.num_bytes = 1;
    TS_RETURN_IF_ERROR(mtl::dispatch(s, d));
  }

  const size_t y_elem = y_f32 ? 4u : 2u;
  for (int t0 = 0; t0 < tokens; t0 += kPrefillChunk) {
    const int cur = std::min(kPrefillChunk, tokens - t0);
    const uint16_t* x_cur = x + static_cast<size_t>(t0) * ldx;
    void* y_cur = static_cast<uint8_t*>(y) + static_cast<size_t>(t0) * ldy * y_elem;
    const void* res_cur = residual ? (static_cast<const uint8_t*>(residual) + static_cast<size_t>(t0) * ld_residual * y_elem) : nullptr;

    {
      struct { int32_t ldx, ld_out, tokens, N, out_bf16; } p{ldx, K, cur, K, 1};
      mtl::BufferArg bufs[3] = {{0, x_cur}, {1, x_bf16}, {2, w.scales}};
      mtl::BytesArg bytes[1] = {{3, &p, sizeof(p)}};
      mtl::Dispatch d;
      d.library_name = kOctaneLib; d.msl_source = kOctaneMsl; d.kernel_name = "octane_wht_in_k";
      d.grid[0] = static_cast<uint32_t>(K / n_blk_k); d.grid[1] = static_cast<uint32_t>(cur);
      d.tg[0] = th_k; d.smem_bytes = static_cast<uint32_t>(n_blk_k * sizeof(float));
      d.bufs = bufs; d.num_bufs = 3; d.bytes = bytes; d.num_bytes = 1;
      TS_RETURN_IF_ERROR(mtl::dispatch(s, d));
    }

    GemmBf16Args g;
    g.w = w_bf16;
    g.n = M;
    g.k = K;
    g.x = x_bf16;
    g.ldx = K;
    g.m = cur;
    g.y = y_rot;
    g.y_type = kernels::dense::DType::kF32;
    g.ldy = M;
    TS_RETURN_IF_ERROR(gemm_bf16(s, g));

    {
      struct { int32_t ld_in, ldy, ld_res, tokens, M, y_f32, has_res; } p{
          M, ldy, ld_residual, cur, M, y_f32 ? 1 : 0, res_cur ? 1 : 0};
      mtl::BufferArg bufs[4] = {{0, y_rot}, {1, y_cur}, {2, res_cur ? res_cur : y_cur}, {3, w.scales}};
      mtl::BytesArg bytes[1] = {{4, &p, sizeof(p)}};
      mtl::Dispatch d;
      d.library_name = kOctaneLib; d.msl_source = kOctaneMsl; d.kernel_name = "octane_wht_out_k";
      d.grid[0] = static_cast<uint32_t>(M / n_blk_m); d.grid[1] = static_cast<uint32_t>(cur);
      d.tg[0] = th_m; d.smem_bytes = static_cast<uint32_t>(n_blk_m * sizeof(float));
      d.bufs = bufs; d.num_bufs = 4; d.bytes = bytes; d.num_bytes = 1;
      TS_RETURN_IF_ERROR(mtl::dispatch(s, d));
    }
  }
  return Status::ok();
}

}  // namespace

Status octane_linear(backend::Stream& stream, const LinearArgs& a) {
  return run_octane_linear_metal(stream, a.w, a.x, a.ldx, a.tokens, a.y, a.y_type, a.ldy, a.residual, a.ld_residual);
}

Status octane_swiglu(backend::Stream& stream, const SwigluArgs& a) {
  const int N = a.gate.n;
  const int tokens = a.tokens;
  const int chunk_max = (tokens <= 8) ? tokens : std::min(tokens, 512);
  const size_t gate_bytes = (static_cast<size_t>(chunk_max) * N * sizeof(float) + 255u) & ~size_t(255u);
  const char* tag = (tokens <= 8) ? "octane_decode_swiglu" : "octane_prefill_swiglu";
  void* sw_buf = mtl::scratch_buffer(stream, tag, std::max(size_t{16} << 20, gate_bytes * 2u));
  if (!sw_buf) return resource_exhausted("octane metal: failed to allocate swiglu scratch");
  auto* g_f32 = static_cast<float*>(sw_buf);
  auto* u_f32 = reinterpret_cast<float*>(static_cast<uint8_t*>(sw_buf) + gate_bytes);

  for (int t0 = 0; t0 < tokens; t0 += chunk_max) {
    const int cur = std::min(chunk_max, tokens - t0);
    const uint16_t* h_cur = a.h + static_cast<size_t>(t0) * a.ldh;
    uint16_t* y_cur = a.y + static_cast<size_t>(t0) * a.ldy;
    TS_RETURN_IF_ERROR(run_octane_linear_metal(stream, a.gate, h_cur, a.ldh, cur, g_f32, kernels::dense::DType::kF32, N, nullptr, 0));
    TS_RETURN_IF_ERROR(run_octane_linear_metal(stream, a.up, h_cur, a.ldh, cur, u_f32, kernels::dense::DType::kF32, N, nullptr, 0));
    struct { int32_t ldy, tokens, N; } p{a.ldy, cur, N};
    mtl::BufferArg bufs[3] = {{0, g_f32}, {1, u_f32}, {2, y_cur}};
    mtl::BytesArg bytes[1] = {{3, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kOctaneLib; d.msl_source = kOctaneMsl; d.kernel_name = "octane_swiglu_fuse_k";
    d.grid[0] = static_cast<uint32_t>((cur * N + 255) / 256); d.tg[0] = 256;
    d.bufs = bufs; d.num_bufs = 3; d.bytes = bytes; d.num_bytes = 1;
    TS_RETURN_IF_ERROR(mtl::dispatch(stream, d));
  }
  return Status::ok();
}

Status octane_moe_gate_up_silu(backend::Stream& stream, const uint16_t* x, int ldx,
                               const MoeExpertsDesc& w, const int32_t* topk_ids,
                               uint16_t* act, int tokens, int top_k) {
  const uint16_t* d_lut_f16 = get_lut4096_f16(stream);
  if (!d_lut_f16) return resource_exhausted("octane metal: failed to allocate lut4096_f16");
  const int M = w.n, K = w.k, half_m = M / 2, E = w.num_experts;
  const bool use_prefill = (tokens > 8 && E <= 512);
  const bool use_large_chunk = (use_prefill && tokens >= 1536);
  const int chunk_max = use_prefill ? std::min(tokens, use_large_chunk ? 4608 : 1024) : tokens;
  const int max_slots = chunk_max * top_k;
  const int max_tiles = (max_slots + 31) / 32 + E;

  const size_t x_bytes = static_cast<size_t>(max_slots) * K * sizeof(uint16_t);
  const size_t y_bytes = static_cast<size_t>(max_slots) * M * sizeof(float);
  const size_t off_yrot = (x_bytes + 255u) & ~size_t(255u);
  const size_t off_yout = (off_yrot + y_bytes + 255u) & ~size_t(255u);
  const size_t off_aux = (off_yout + y_bytes + 255u) & ~size_t(255u);
  const size_t off_offs = off_aux + 1024u;
  const size_t off_tks = (off_offs + static_cast<size_t>(E + 1) * sizeof(int32_t) + 255u) & ~size_t(255u);
  const size_t off_tiles = (off_tks + static_cast<size_t>(max_slots) * sizeof(int32_t) + 255u) & ~size_t(255u);
  const size_t total_bytes = off_tiles + static_cast<size_t>(max_tiles) * 16u + 64u;
  const char* tag = (tokens <= 8) ? "octane_decode_scratch" : "octane_prefill_scratch";
  void* scratch = mtl::scratch_buffer(stream, tag, std::max(size_t{32} << 20, total_bytes));
  if (!scratch) return resource_exhausted("octane metal: failed to allocate moe scratch");
  auto* base_u8 = static_cast<uint8_t*>(scratch);
  auto* x_rot = reinterpret_cast<uint16_t*>(base_u8);
  auto* y_rot = reinterpret_cast<float*>(base_u8 + off_yrot);
  auto* y_out = reinterpret_cast<float*>(base_u8 + off_yout);
  auto* d_uexp = reinterpret_cast<int32_t*>(base_u8 + off_aux);
  auto* d_umask = reinterpret_cast<uint64_t*>(base_u8 + off_aux + 256u);
  auto* d_unum = reinterpret_cast<int32_t*>(base_u8 + off_aux + 256u + 64u * sizeof(uint64_t));
  auto* d_offs = reinterpret_cast<int32_t*>(base_u8 + off_offs);
  auto* d_tks = reinterpret_cast<int32_t*>(base_u8 + off_tks);
  auto* d_tiles = base_u8 + off_tiles;
  auto* d_ntiles = reinterpret_cast<int32_t*>(d_tiles + static_cast<size_t>(max_tiles) * 16u);

  const int n_blk_k = host_pow2_div(K), n_blk_m = host_pow2_div(M);
  const uint32_t th_k = (n_blk_k == 2048 && (ldx & 3) == 0) ? 128u : static_cast<uint32_t>(std::min(256, std::max(32, n_blk_k / 2)));
  const uint32_t th_m = (n_blk_m == 2048) ? 128u : static_cast<uint32_t>(std::min(256, std::max(32, n_blk_m / 2)));

  for (int t0 = 0; t0 < tokens; t0 += chunk_max) {
    const int cur = std::min(chunk_max, tokens - t0);
    const int cur_slots = cur * top_k;
    const bool cur_bm64 = (use_prefill && cur >= 1536);
    const int tile_m = cur_bm64 ? 64 : 32;
    const uint16_t* x_cur = x + static_cast<size_t>(t0) * ldx;
    const int32_t* ids_cur = topk_ids + static_cast<size_t>(t0) * top_k;
    uint16_t* act_cur = act + static_cast<size_t>(t0) * top_k * half_m;
    const bool use_dedup = (!use_prefill && cur > 1 && cur_slots <= 64);

    if (use_prefill) {
      struct { int32_t total_slots, num_experts, tile_m, has_orig_to_grp; } gp{cur_slots, E, tile_m, 0};
      mtl::BufferArg bufs[6] = {{0, ids_cur}, {1, d_offs}, {2, d_tks}, {3, d_tiles}, {4, d_ntiles}, {5, d_tks}};
      mtl::BytesArg bytes[1] = {{6, &gp, sizeof(gp)}};
      mtl::Dispatch d;
      d.library_name = kOctaneLib; d.msl_source = kOctaneMsl; d.kernel_name = "octane_moe_group_tokens_k";
      d.grid[0] = 1; d.tg[0] = 256;
      d.bufs = bufs; d.num_bufs = 6; d.bytes = bytes; d.num_bytes = 1;
      TS_RETURN_IF_ERROR(mtl::dispatch(stream, d));
    }

    {
      struct { int32_t ldx, tokens, top_k, K, is_down, do_dedup, is_grouped; } wp{
          ldx, cur, top_k, K, 0, use_dedup ? 1 : 0, use_prefill ? 1 : 0};
      mtl::BufferArg bufs[8] = {
          {0, x_cur}, {1, ids_cur}, {2, w.scales}, {3, x_rot},
          {4, d_tks}, {5, d_uexp}, {6, d_umask}, {7, d_unum}};
      mtl::BytesArg bytes[1] = {{8, &wp, sizeof(wp)}};
      mtl::Dispatch d;
      d.library_name = kOctaneLib; d.msl_source = kOctaneMsl; d.kernel_name = "octane_moe_wht_in_f16_k";
      d.grid[0] = static_cast<uint32_t>(K / n_blk_k); d.grid[1] = static_cast<uint32_t>(cur_slots);
      d.tg[0] = th_k; d.smem_bytes = static_cast<uint32_t>(n_blk_k * sizeof(float));
      d.bufs = bufs; d.num_bufs = 8; d.bytes = bytes; d.num_bytes = 1;
      TS_RETURN_IF_ERROR(mtl::dispatch(stream, d));
    }

    if (use_prefill) {
      const int cur_max_tiles = (cur_slots + tile_m - 1) / tile_m + E;
      struct { int32_t M, K; } mp{M, K};
      mtl::BufferArg bufs[7] = {
          {0, w.data}, {1, w.scales}, {2, d_lut_f16}, {3, d_tiles},
          {4, d_ntiles}, {5, x_rot}, {6, y_rot}};
      mtl::BytesArg bytes[1] = {{7, &mp, sizeof(mp)}};
      mtl::Dispatch d;
      d.library_name = kOctaneLib; d.msl_source = kOctaneMsl;
      d.kernel_name = cur_bm64 ? "octane_moe_grouped_gemm_64_k" : "octane_moe_grouped_gemm_k";
      d.grid[0] = static_cast<uint32_t>((M + 63) / 64); d.grid[1] = static_cast<uint32_t>(cur_max_tiles);
      d.tg[0] = 128;
      d.bufs = bufs; d.num_bufs = 7; d.bytes = bytes; d.num_bytes = 1;
      TS_RETURN_IF_ERROR(mtl::dispatch(stream, d));
    } else if (use_dedup) {
      TS_RETURN_IF_ERROR(dispatch_moe_gemv_grouped(stream, w, d_lut_f16, d_uexp, d_umask, d_unum, x_rot, y_rot, cur_slots, M, K));
    } else {
      TS_RETURN_IF_ERROR(dispatch_moe_gemv_b1(stream, w, d_lut_f16, ids_cur, x_rot, y_rot, cur_slots, M, K));
    }

    {
      struct { int32_t total_slots, M, is_grouped; } op{cur_slots, M, use_prefill ? 1 : 0};
      mtl::BufferArg bufs[5] = {{0, y_rot}, {1, ids_cur}, {2, d_tks}, {3, w.scales}, {4, y_out}};
      mtl::BytesArg bytes[1] = {{5, &op, sizeof(op)}};
      mtl::Dispatch d;
      d.library_name = kOctaneLib; d.msl_source = kOctaneMsl; d.kernel_name = "octane_moe_wht_out_k";
      d.grid[0] = static_cast<uint32_t>(M / n_blk_m); d.grid[1] = static_cast<uint32_t>(cur_slots);
      d.tg[0] = th_m; d.smem_bytes = static_cast<uint32_t>(n_blk_m * sizeof(float));
      d.bufs = bufs; d.num_bufs = 5; d.bytes = bytes; d.num_bytes = 1;
      TS_RETURN_IF_ERROR(mtl::dispatch(stream, d));
    }
    {
      struct { int32_t total_slots, half_m; } sp{cur_slots, half_m};
      mtl::BufferArg bufs[2] = {{0, y_out}, {1, act_cur}};
      mtl::BytesArg bytes[1] = {{2, &sp, sizeof(sp)}};
      mtl::Dispatch d;
      d.library_name = kOctaneLib; d.msl_source = kOctaneMsl; d.kernel_name = "octane_moe_silu_pack_k";
      d.grid[0] = static_cast<uint32_t>((cur_slots * half_m + 255) / 256); d.tg[0] = 256;
      d.bufs = bufs; d.num_bufs = 2; d.bytes = bytes; d.num_bytes = 1;
      TS_RETURN_IF_ERROR(mtl::dispatch(stream, d));
    }
  }
  return Status::ok();
}

Status octane_moe_down_combine(backend::Stream& stream, const uint16_t* act,
                               const MoeExpertsDesc& w, const int32_t* topk_ids,
                               const float* topk_weights, const uint16_t* shared_out, int ld_shared,
                               const uint16_t* shared_gate_logit, int ld_sgate, uint16_t* out,
                               int ld_out, int tokens, int top_k) {
  const uint16_t* d_lut_f16 = get_lut4096_f16(stream);
  if (!d_lut_f16) return resource_exhausted("octane metal: failed to allocate lut4096_f16");
  const int M = w.n, K = w.k, E = w.num_experts;
  const bool use_prefill = (tokens > 8 && E <= 512);
  const bool use_large_chunk = (use_prefill && tokens >= 1536);
  const int chunk_max = use_prefill ? std::min(tokens, use_large_chunk ? 4608 : 1024) : tokens;
  const int max_slots = chunk_max * top_k;
  const int max_tiles = (max_slots + 31) / 32 + E;

  const size_t x_bytes = static_cast<size_t>(max_slots) * K * sizeof(uint16_t);
  const size_t y_bytes = static_cast<size_t>(max_slots) * M * sizeof(float);
  const size_t yout_bytes = (M == 2048 && tokens > 32)
      ? (static_cast<size_t>(std::min(32, chunk_max)) * top_k * M * sizeof(float))
      : y_bytes;
  const size_t off_yrot = (x_bytes + 255u) & ~size_t(255u);
  const size_t off_yout = (off_yrot + y_bytes + 255u) & ~size_t(255u);
  const size_t off_aux = (off_yout + yout_bytes + 255u) & ~size_t(255u);
  const size_t off_offs = off_aux + 1024u;
  const size_t off_tks = (off_offs + static_cast<size_t>(E + 1) * sizeof(int32_t) + 255u) & ~size_t(255u);
  const size_t off_inv_tks = (off_tks + static_cast<size_t>(max_slots) * sizeof(int32_t) + 255u) & ~size_t(255u);
  const size_t off_tiles = (off_inv_tks + static_cast<size_t>(max_slots) * sizeof(int32_t) + 255u) & ~size_t(255u);
  const size_t total_bytes = off_tiles + static_cast<size_t>(max_tiles) * 16u + 64u;
  const char* tag = (tokens <= 8) ? "octane_decode_scratch" : "octane_prefill_scratch";
  void* scratch = mtl::scratch_buffer(stream, tag, std::max(size_t{32} << 20, total_bytes));
  if (!scratch) return resource_exhausted("octane metal: failed to allocate moe scratch");
  auto* base_u8 = static_cast<uint8_t*>(scratch);
  auto* x_rot = reinterpret_cast<uint16_t*>(base_u8);
  auto* y_rot = reinterpret_cast<float*>(base_u8 + off_yrot);
  auto* y_out = reinterpret_cast<float*>(base_u8 + off_yout);
  auto* d_uexp = reinterpret_cast<int32_t*>(base_u8 + off_aux);
  auto* d_umask = reinterpret_cast<uint64_t*>(base_u8 + off_aux + 256u);
  auto* d_unum = reinterpret_cast<int32_t*>(base_u8 + off_aux + 256u + 64u * sizeof(uint64_t));
  auto* d_offs = reinterpret_cast<int32_t*>(base_u8 + off_offs);
  auto* d_tks = reinterpret_cast<int32_t*>(base_u8 + off_tks);
  auto* d_inv_tks = reinterpret_cast<int32_t*>(base_u8 + off_inv_tks);
  auto* d_tiles = base_u8 + off_tiles;
  auto* d_ntiles = reinterpret_cast<int32_t*>(d_tiles + static_cast<size_t>(max_tiles) * 16u);

  const int n_blk_k = host_pow2_div(K), n_blk_m = host_pow2_div(M);
  const uint32_t th_k = (n_blk_k == 2048) ? 128u : static_cast<uint32_t>(std::min(256, std::max(32, n_blk_k / 2)));
  const uint32_t th_m = (n_blk_m == 2048) ? 128u : static_cast<uint32_t>(std::min(256, std::max(32, n_blk_m / 2)));

  for (int t0 = 0; t0 < tokens; t0 += chunk_max) {
    const int cur = std::min(chunk_max, tokens - t0);
    const int cur_slots = cur * top_k;
    const bool cur_bm64 = (use_prefill && cur >= 1536);
    const int tile_m = cur_bm64 ? 64 : 32;
    const uint16_t* act_cur = act + static_cast<size_t>(t0) * top_k * K;
    const int32_t* ids_cur = topk_ids + static_cast<size_t>(t0) * top_k;
    const float* wts_cur = topk_weights + static_cast<size_t>(t0) * top_k;
    const uint16_t* sh_cur = shared_out ? (shared_out + static_cast<size_t>(t0) * ld_shared) : nullptr;
    const uint16_t* sg_cur = shared_gate_logit ? (shared_gate_logit + static_cast<size_t>(t0) * ld_sgate) : nullptr;
    uint16_t* out_cur = out + static_cast<size_t>(t0) * ld_out;
    const bool use_dedup = (!use_prefill && cur > 1 && cur_slots <= 64);

    const bool use_fused_combine = (M == 2048 && cur > 32);
    if (use_prefill) {
      struct { int32_t total_slots, num_experts, tile_m, has_orig_to_grp; } gp{cur_slots, E, tile_m, use_fused_combine ? 1 : 0};
      mtl::BufferArg bufs[6] = {{0, ids_cur}, {1, d_offs}, {2, d_tks}, {3, d_tiles}, {4, d_ntiles}, {5, d_inv_tks}};
      mtl::BytesArg bytes[1] = {{6, &gp, sizeof(gp)}};
      mtl::Dispatch d;
      d.library_name = kOctaneLib; d.msl_source = kOctaneMsl; d.kernel_name = "octane_moe_group_tokens_k";
      d.grid[0] = 1; d.tg[0] = 256;
      d.bufs = bufs; d.num_bufs = 6; d.bytes = bytes; d.num_bytes = 1;
      TS_RETURN_IF_ERROR(mtl::dispatch(stream, d));
    }

    {
      struct { int32_t ldx, tokens, top_k, K, is_down, do_dedup, is_grouped; } wp{
          K, cur, top_k, K, 1, use_dedup ? 1 : 0, use_prefill ? 1 : 0};
      mtl::BufferArg bufs[8] = {
          {0, act_cur}, {1, ids_cur}, {2, w.scales}, {3, x_rot},
          {4, d_tks}, {5, d_uexp}, {6, d_umask}, {7, d_unum}};
      mtl::BytesArg bytes[1] = {{8, &wp, sizeof(wp)}};
      mtl::Dispatch d;
      d.library_name = kOctaneLib; d.msl_source = kOctaneMsl; d.kernel_name = "octane_moe_wht_in_f16_k";
      d.grid[0] = static_cast<uint32_t>(K / n_blk_k); d.grid[1] = static_cast<uint32_t>(cur_slots);
      d.tg[0] = th_k; d.smem_bytes = static_cast<uint32_t>(n_blk_k * sizeof(float));
      d.bufs = bufs; d.num_bufs = 8; d.bytes = bytes; d.num_bytes = 1;
      TS_RETURN_IF_ERROR(mtl::dispatch(stream, d));
    }

    if (use_prefill) {
      const int cur_max_tiles = (cur_slots + tile_m - 1) / tile_m + E;
      struct { int32_t M, K; } mp{M, K};
      mtl::BufferArg bufs[7] = {
          {0, w.data}, {1, w.scales}, {2, d_lut_f16}, {3, d_tiles},
          {4, d_ntiles}, {5, x_rot}, {6, y_rot}};
      mtl::BytesArg bytes[1] = {{7, &mp, sizeof(mp)}};
      mtl::Dispatch d;
      d.library_name = kOctaneLib; d.msl_source = kOctaneMsl;
      d.kernel_name = cur_bm64 ? "octane_moe_grouped_gemm_64_k" : "octane_moe_grouped_gemm_k";
      d.grid[0] = static_cast<uint32_t>((M + 63) / 64); d.grid[1] = static_cast<uint32_t>(cur_max_tiles);
      d.tg[0] = 128;
      d.bufs = bufs; d.num_bufs = 7; d.bytes = bytes; d.num_bytes = 1;
      TS_RETURN_IF_ERROR(mtl::dispatch(stream, d));
    } else if (use_dedup) {
      TS_RETURN_IF_ERROR(dispatch_moe_gemv_grouped(stream, w, d_lut_f16, d_uexp, d_umask, d_unum, x_rot, y_rot, cur_slots, M, K));
    } else {
      TS_RETURN_IF_ERROR(dispatch_moe_gemv_b1(stream, w, d_lut_f16, ids_cur, x_rot, y_rot, cur_slots, M, K));
    }

    if (use_fused_combine) {
      struct { int32_t ld_shared, ld_sgate, ld_out, tokens, top_k, has_shared, has_sgate, has_orig_to_grp; } cp{
          ld_shared, ld_sgate, ld_out, cur, top_k, sh_cur ? 1 : 0, sg_cur ? 1 : 0, use_prefill ? 1 : 0};
      mtl::BufferArg bufs[8] = {
          {0, y_rot}, {1, ids_cur}, {2, wts_cur}, {3, use_prefill ? d_inv_tks : ids_cur}, {4, w.scales},
          {5, sh_cur ? sh_cur : out_cur}, {6, sg_cur ? sg_cur : out_cur}, {7, out_cur}};
      mtl::BytesArg bytes[1] = {{8, &cp, sizeof(cp)}};
      mtl::Dispatch d;
      d.library_name = kOctaneLib; d.msl_source = kOctaneMsl;
      d.kernel_name = "octane_moe_wht_out_combine_2048_k";
      d.grid[0] = static_cast<uint32_t>(cur); d.tg[0] = 128u;
      d.bufs = bufs; d.num_bufs = 8; d.bytes = bytes; d.num_bytes = 1;
      TS_RETURN_IF_ERROR(mtl::dispatch(stream, d));
    } else {
      {
        struct { int32_t total_slots, M, is_grouped; } op{cur_slots, M, use_prefill ? 1 : 0};
        mtl::BufferArg bufs[5] = {{0, y_rot}, {1, ids_cur}, {2, d_tks}, {3, w.scales}, {4, y_out}};
        mtl::BytesArg bytes[1] = {{5, &op, sizeof(op)}};
        mtl::Dispatch d;
        d.library_name = kOctaneLib; d.msl_source = kOctaneMsl; d.kernel_name = "octane_moe_wht_out_k";
        d.grid[0] = static_cast<uint32_t>(M / n_blk_m); d.grid[1] = static_cast<uint32_t>(cur_slots);
        d.tg[0] = th_m; d.smem_bytes = static_cast<uint32_t>(n_blk_m * sizeof(float));
        d.bufs = bufs; d.num_bufs = 5; d.bytes = bytes; d.num_bytes = 1;
        TS_RETURN_IF_ERROR(mtl::dispatch(stream, d));
      }
      TS_RETURN_IF_ERROR(dispatch_moe_combine(stream, y_out, wts_cur, sh_cur, ld_shared,
                                              sg_cur, ld_sgate, out_cur, ld_out, cur, top_k, M));
    }
  }
  return Status::ok();
}

Status octane_moe_ffn(backend::Stream& stream, const uint16_t* x, int ldx,
                      const MoeExpertsDesc& w_gate_up, const MoeExpertsDesc& w_down,
                      const int32_t* topk_ids, const float* topk_weights,
                      const uint16_t* shared_out, int ld_shared,
                      const uint16_t* shared_gate_logit, int ld_sgate,
                      uint16_t* out, int ld_out, int tokens, int top_k) {
  const uint16_t* d_lut_f16 = get_lut4096_f16(stream);
  if (!d_lut_f16) return resource_exhausted("octane metal: failed to allocate lut4096_f16");

  const int M_gu = w_gate_up.n, K_gu = w_gate_up.k;
  const int M_dn = w_down.n, K_dn = w_down.k;
  const int E = w_gate_up.num_experts;
  const bool can_fuse_wht_silu = (M_gu >= 16 && M_gu <= 4096 && (M_gu & (M_gu - 1)) == 0);
  if (!can_fuse_wht_silu) {
    const int half_m = M_gu / 2;
    const size_t act_bytes = static_cast<size_t>(tokens) * top_k * half_m * sizeof(uint16_t);
    void* act_buf = mtl::scratch_buffer(stream, "octane_ffn_act", std::max(size_t{4096}, act_bytes));
    if (!act_buf) return resource_exhausted("octane metal: failed to allocate ffn act scratch");
    auto* act = static_cast<uint16_t*>(act_buf);
    TS_RETURN_IF_ERROR(octane_moe_gate_up_silu(stream, x, ldx, w_gate_up, topk_ids, act, tokens, top_k));
    return octane_moe_down_combine(stream, act, w_down, topk_ids, topk_weights, shared_out, ld_shared,
                                   shared_gate_logit, ld_sgate, out, ld_out, tokens, top_k);
  }
  const int n_blk_kgu = host_pow2_div(K_gu);
  const int n_blk_mdn = host_pow2_div(M_dn);
  const uint32_t th_kgu = (n_blk_kgu == 2048 && (ldx & 3) == 0) ? 128u : static_cast<uint32_t>(std::min(256, std::max(32, n_blk_kgu / 2)));
  const uint32_t th_mdn = (n_blk_mdn == 2048) ? 128u : static_cast<uint32_t>(std::min(256, std::max(32, n_blk_mdn / 2)));
  const uint32_t th_silu = (M_gu == 1024) ? 128u : 256u;

  // Decode path (tokens <= 8): parallel 1-barrier WHT_out (cur_slots TGs) + coalesced vec4 combine!
  if (tokens <= 8) {
    const int cur_slots = tokens * top_k;
    const bool use_dedup = (tokens > 1 && cur_slots <= 64);

    const size_t xgu_bytes = static_cast<size_t>(cur_slots) * K_gu * sizeof(uint16_t);
    const size_t yrot_bytes = static_cast<size_t>(cur_slots) * std::max(M_gu, M_dn) * sizeof(float);
    const size_t xdn_bytes = static_cast<size_t>(cur_slots) * K_dn * sizeof(uint16_t);
    const size_t yout_bytes = static_cast<size_t>(cur_slots) * M_dn * sizeof(float);
    const size_t o_yrot = (xgu_bytes + 255u) & ~size_t(255u);
    const size_t o_xdn = (o_yrot + yrot_bytes + 255u) & ~size_t(255u);
    const size_t o_yout = (o_xdn + xdn_bytes + 255u) & ~size_t(255u);
    const size_t o_aux = (o_yout + yout_bytes + 255u) & ~size_t(255u);
    const size_t total_bytes = o_aux + 1024u;

    void* scratch = mtl::scratch_buffer(stream, "octane_decode_scratch", std::max(size_t{32} << 20, total_bytes));
    if (!scratch) return resource_exhausted("octane metal: failed to allocate decode ffn scratch");
    auto* base_u8 = static_cast<uint8_t*>(scratch);
    auto* x_rot_gu = reinterpret_cast<uint16_t*>(base_u8);
    auto* y_rot = reinterpret_cast<float*>(base_u8 + o_yrot);
    auto* x_rot_dn = reinterpret_cast<uint16_t*>(base_u8 + o_xdn);
    auto* y_out_dn = reinterpret_cast<float*>(base_u8 + o_yout);
    auto* d_uexp = reinterpret_cast<int32_t*>(base_u8 + o_aux);
    auto* d_umask = reinterpret_cast<uint64_t*>(base_u8 + o_aux + 256u);
    auto* d_unum = reinterpret_cast<int32_t*>(base_u8 + o_aux + 256u + 64u * sizeof(uint64_t));

    // 1. WHT_in(gate_up) -> FP16 (+ fused 64-bit dedup for tokens == 2..8).
    {
      struct { int32_t ldx, tokens, top_k, K, is_down, do_dedup, is_grouped; } wp{
          ldx, tokens, top_k, K_gu, 0, use_dedup ? 1 : 0, 0};
      mtl::BufferArg bufs[8] = {
          {0, x}, {1, topk_ids}, {2, w_gate_up.scales}, {3, x_rot_gu},
          {4, d_uexp}, {5, d_uexp}, {6, d_umask}, {7, d_unum}};
      mtl::BytesArg bytes[1] = {{8, &wp, sizeof(wp)}};
      mtl::Dispatch d;
      d.library_name = kOctaneLib; d.msl_source = kOctaneMsl; d.kernel_name = "octane_moe_wht_in_f16_k";
      d.grid[0] = static_cast<uint32_t>(K_gu / n_blk_kgu); d.grid[1] = static_cast<uint32_t>(cur_slots);
      d.tg[0] = th_kgu; d.smem_bytes = static_cast<uint32_t>(n_blk_kgu * sizeof(float));
      d.bufs = bufs; d.num_bufs = 8; d.bytes = bytes; d.num_bytes = 1;
      TS_RETURN_IF_ERROR(mtl::dispatch(stream, d));
    }

    // 2. Gate+Up GEMV (B=1 or grouped dedup B=2..8).
    if (use_dedup) {
      TS_RETURN_IF_ERROR(dispatch_moe_gemv_grouped(stream, w_gate_up, d_lut_f16, d_uexp, d_umask, d_unum, x_rot_gu, y_rot, cur_slots, M_gu, K_gu));
    } else {
      TS_RETURN_IF_ERROR(dispatch_moe_gemv_b1(stream, w_gate_up, d_lut_f16, topk_ids, x_rot_gu, y_rot, cur_slots, M_gu, K_gu));
    }

    // 3. Fused WHT_out(gate_up) + SiLU + WHT_in(down) -> FP16 x_rot_dn.
    {
      struct { int32_t total_slots, M_gu, is_grouped; } fp{cur_slots, M_gu, 0};
      mtl::BufferArg bufs[6] = {
          {0, y_rot}, {1, topk_ids}, {2, topk_ids}, {3, w_gate_up.scales},
          {4, w_down.scales}, {5, x_rot_dn}};
      mtl::BytesArg bytes[1] = {{6, &fp, sizeof(fp)}};
      mtl::Dispatch d;
      d.library_name = kOctaneLib; d.msl_source = kOctaneMsl; d.kernel_name = "octane_moe_wht_silu_wht_in_k";
      d.grid[0] = static_cast<uint32_t>(cur_slots); d.tg[0] = th_silu;
      d.smem_bytes = static_cast<uint32_t>(M_gu * sizeof(float));
      d.bufs = bufs; d.num_bufs = 6; d.bytes = bytes; d.num_bytes = 1;
      TS_RETURN_IF_ERROR(mtl::dispatch(stream, d));
    }

    // 4. Down GEMV (B=1 or grouped dedup B=2..8).
    if (use_dedup) {
      TS_RETURN_IF_ERROR(dispatch_moe_gemv_grouped(stream, w_down, d_lut_f16, d_uexp, d_umask, d_unum, x_rot_dn, y_rot, cur_slots, M_dn, K_dn));
    } else {
      TS_RETURN_IF_ERROR(dispatch_moe_gemv_b1(stream, w_down, d_lut_f16, topk_ids, x_rot_dn, y_rot, cur_slots, M_dn, K_dn));
    }

    // 5. Parallel 1-barrier WHT_out(down) + coalesced vec4 combine -> BF16 out.
    {
      struct { int32_t total_slots, M, is_grouped; } op{cur_slots, M_dn, 0};
      mtl::BufferArg bufs[5] = {{0, y_rot}, {1, topk_ids}, {2, topk_ids}, {3, w_down.scales}, {4, y_out_dn}};
      mtl::BytesArg bytes[1] = {{5, &op, sizeof(op)}};
      mtl::Dispatch d;
      d.library_name = kOctaneLib; d.msl_source = kOctaneMsl; d.kernel_name = "octane_moe_wht_out_k";
      d.grid[0] = static_cast<uint32_t>(M_dn / n_blk_mdn); d.grid[1] = static_cast<uint32_t>(cur_slots);
      d.tg[0] = th_mdn; d.smem_bytes = static_cast<uint32_t>(n_blk_mdn * sizeof(float));
      d.bufs = bufs; d.num_bufs = 5; d.bytes = bytes; d.num_bytes = 1;
      TS_RETURN_IF_ERROR(mtl::dispatch(stream, d));
    }
    return dispatch_moe_combine(stream, y_out_dn, topk_weights, shared_out, ld_shared,
                                shared_gate_logit, ld_sgate, out, ld_out, tokens, top_k, M_dn);
  }

  // Prefill path (tokens > 8): 1024-token chunks + Grouped Simdgroup-Matrix GEMM (BM=32, BN=64, BK=32)!
  if (E > 512) {
    const int half_m = M_gu / 2;
    const size_t act_bytes = static_cast<size_t>(tokens) * top_k * half_m * sizeof(uint16_t);
    void* act_buf = mtl::scratch_buffer(stream, "octane_ffn_act", std::max(size_t{4096}, act_bytes));
    if (!act_buf) return resource_exhausted("octane metal: failed to allocate ffn act scratch");
    auto* act = static_cast<uint16_t*>(act_buf);
    TS_RETURN_IF_ERROR(octane_moe_gate_up_silu(stream, x, ldx, w_gate_up, topk_ids, act, tokens, top_k));
    return octane_moe_down_combine(stream, act, w_down, topk_ids, topk_weights, shared_out, ld_shared,
                                   shared_gate_logit, ld_sgate, out, ld_out, tokens, top_k);
  }

  const bool use_large_chunk = (tokens >= 1536);
  const int kPrefillChunk = use_large_chunk ? 4608 : 1024;
  const int chunk_max = std::min(tokens, kPrefillChunk);
  const int max_slots = chunk_max * top_k;
  const int max_tiles = (max_slots + 31) / 32 + E;

  const size_t xgu_bytes = static_cast<size_t>(max_slots) * K_gu * sizeof(uint16_t);
  const size_t yrot_bytes = static_cast<size_t>(max_slots) * std::max(M_gu, M_dn) * sizeof(float);
  const size_t xdn_bytes = static_cast<size_t>(max_slots) * K_dn * sizeof(uint16_t);
  const size_t yout_bytes = (M_dn == 2048)
      ? (static_cast<size_t>(std::min(32, chunk_max)) * top_k * M_dn * sizeof(float))
      : (static_cast<size_t>(max_slots) * M_dn * sizeof(float));
  const size_t off_bytes = static_cast<size_t>(E + 1) * sizeof(int32_t);
  const size_t tks_bytes = static_cast<size_t>(max_slots) * sizeof(int32_t);
  const size_t tile_bytes = static_cast<size_t>(max_tiles) * 16u + 64u;

  const size_t o_xgu = 0;
  const size_t o_yrot = (o_xgu + std::max(xgu_bytes, yout_bytes) + 255u) & ~size_t(255u);
  const size_t o_xdn = (o_yrot + yrot_bytes + 255u) & ~size_t(255u);
  const size_t o_offs = (o_xdn + xdn_bytes + 255u) & ~size_t(255u);
  const size_t o_tks = (o_offs + off_bytes + 255u) & ~size_t(255u);
  const size_t o_inv_tks = (o_tks + tks_bytes + 255u) & ~size_t(255u);
  const size_t o_tiles = (o_inv_tks + tks_bytes + 255u) & ~size_t(255u);
  const size_t total_bytes = o_tiles + tile_bytes;

  void* scratch = mtl::scratch_buffer(stream, "octane_prefill_scratch", std::max(size_t{64} << 20, total_bytes));
  if (!scratch) return resource_exhausted("octane metal: failed to allocate prefill ffn scratch");
  auto* base_u8 = static_cast<uint8_t*>(scratch);
  auto* x_rot_gu = reinterpret_cast<uint16_t*>(base_u8 + o_xgu);
  auto* y_out_dn = reinterpret_cast<float*>(base_u8 + o_xgu);  // safe reuse after gate_up finishes
  auto* y_rot = reinterpret_cast<float*>(base_u8 + o_yrot);
  auto* x_rot_dn = reinterpret_cast<uint16_t*>(base_u8 + o_xdn);
  auto* d_offs = reinterpret_cast<int32_t*>(base_u8 + o_offs);
  auto* d_tks = reinterpret_cast<int32_t*>(base_u8 + o_tks);
  auto* d_inv_tks = reinterpret_cast<int32_t*>(base_u8 + o_inv_tks);
  auto* d_tiles = base_u8 + o_tiles;
  auto* d_ntiles = reinterpret_cast<int32_t*>(d_tiles + static_cast<size_t>(max_tiles) * 16u);

  for (int t0 = 0; t0 < tokens; t0 += kPrefillChunk) {
    const int cur = std::min(kPrefillChunk, tokens - t0);
    const int cur_slots = cur * top_k;
    const bool cur_bm64 = (cur >= 1536);
    const int tile_m = cur_bm64 ? 64 : 32;
    const char* gemm_kernel = cur_bm64 ? "octane_moe_grouped_gemm_64_k" : "octane_moe_grouped_gemm_k";
    const int cur_max_tiles = (cur_slots + tile_m - 1) / tile_m + E;
    const bool use_fused_combine = (M_dn == 2048 && cur > 32);
    const uint16_t* x_cur = x + static_cast<size_t>(t0) * ldx;
    const int32_t* ids_cur = topk_ids + static_cast<size_t>(t0) * top_k;
    const float* wts_cur = topk_weights + static_cast<size_t>(t0) * top_k;
    const uint16_t* sh_cur = shared_out ? (shared_out + static_cast<size_t>(t0) * ld_shared) : nullptr;
    const uint16_t* sg_cur = shared_gate_logit ? (shared_gate_logit + static_cast<size_t>(t0) * ld_sgate) : nullptr;
    uint16_t* out_cur = out + static_cast<size_t>(t0) * ld_out;

    // 1. Group tokens by expert and emit tile list on GPU (zero CPU sync).
    {
      struct { int32_t total_slots, num_experts, tile_m, has_orig_to_grp; } gp{cur_slots, E, tile_m, use_fused_combine ? 1 : 0};
      mtl::BufferArg bufs[6] = {{0, ids_cur}, {1, d_offs}, {2, d_tks}, {3, d_tiles}, {4, d_ntiles}, {5, d_inv_tks}};
      mtl::BytesArg bytes[1] = {{6, &gp, sizeof(gp)}};
      mtl::Dispatch d;
      d.library_name = kOctaneLib; d.msl_source = kOctaneMsl; d.kernel_name = "octane_moe_group_tokens_k";
      d.grid[0] = 1; d.tg[0] = 256;
      d.bufs = bufs; d.num_bufs = 6; d.bytes = bytes; d.num_bytes = 1;
      TS_RETURN_IF_ERROR(mtl::dispatch(stream, d));
    }

    // 2. Gather + WHT_in(gate_up) -> FP16 in expert-grouped order.
    {
      struct { int32_t ldx, tokens, top_k, K, is_down, do_dedup, is_grouped; } wp{
          ldx, cur, top_k, K_gu, 0, 0, 1};
      mtl::BufferArg bufs[8] = {
          {0, x_cur}, {1, ids_cur}, {2, w_gate_up.scales}, {3, x_rot_gu},
          {4, d_tks}, {5, d_offs}, {6, d_offs}, {7, d_offs}};
      mtl::BytesArg bytes[1] = {{8, &wp, sizeof(wp)}};
      mtl::Dispatch d;
      d.library_name = kOctaneLib; d.msl_source = kOctaneMsl; d.kernel_name = "octane_moe_wht_in_f16_k";
      d.grid[0] = static_cast<uint32_t>(K_gu / n_blk_kgu); d.grid[1] = static_cast<uint32_t>(cur_slots);
      d.tg[0] = th_kgu; d.smem_bytes = static_cast<uint32_t>(n_blk_kgu * sizeof(float));
      d.bufs = bufs; d.num_bufs = 8; d.bytes = bytes; d.num_bytes = 1;
      TS_RETURN_IF_ERROR(mtl::dispatch(stream, d));
    }

    // 3. Grouped Simdgroup-Matrix GEMM for gate_up (BM=64 BK=16 for tokens >= 1536, else BM=32 BK=32).
    {
      struct { int32_t M, K; } mp{M_gu, K_gu};
      mtl::BufferArg bufs[7] = {
          {0, w_gate_up.data}, {1, w_gate_up.scales}, {2, d_lut_f16}, {3, d_tiles},
          {4, d_ntiles}, {5, x_rot_gu}, {6, y_rot}};
      mtl::BytesArg bytes[1] = {{7, &mp, sizeof(mp)}};
      mtl::Dispatch d;
      d.library_name = kOctaneLib; d.msl_source = kOctaneMsl; d.kernel_name = gemm_kernel;
      d.grid[0] = static_cast<uint32_t>((M_gu + 63) / 64); d.grid[1] = static_cast<uint32_t>(cur_max_tiles);
      d.tg[0] = 128;
      d.bufs = bufs; d.num_bufs = 7; d.bytes = bytes; d.num_bytes = 1;
      TS_RETURN_IF_ERROR(mtl::dispatch(stream, d));
    }

    // 4. Fused WHT_out(gate_up) + SiLU + WHT_in(down) -> FP16 x_rot_dn (stays in expert-grouped order!).
    {
      struct { int32_t total_slots, M_gu, is_grouped; } fp{cur_slots, M_gu, 1};
      mtl::BufferArg bufs[6] = {
          {0, y_rot}, {1, ids_cur}, {2, d_tks}, {3, w_gate_up.scales},
          {4, w_down.scales}, {5, x_rot_dn}};
      mtl::BytesArg bytes[1] = {{6, &fp, sizeof(fp)}};
      mtl::Dispatch d;
      d.library_name = kOctaneLib; d.msl_source = kOctaneMsl; d.kernel_name = "octane_moe_wht_silu_wht_in_k";
      d.grid[0] = static_cast<uint32_t>(cur_slots); d.tg[0] = th_silu;
      d.smem_bytes = static_cast<uint32_t>(M_gu * sizeof(float));
      d.bufs = bufs; d.num_bufs = 6; d.bytes = bytes; d.num_bytes = 1;
      TS_RETURN_IF_ERROR(mtl::dispatch(stream, d));
    }

    // 5. Grouped Simdgroup-Matrix GEMM for down (BM=64 BK=16 for tokens >= 1536, else BM=32 BK=32).
    {
      struct { int32_t M, K; } mp{M_dn, K_dn};
      mtl::BufferArg bufs[7] = {
          {0, w_down.data}, {1, w_down.scales}, {2, d_lut_f16}, {3, d_tiles},
          {4, d_ntiles}, {5, x_rot_dn}, {6, y_rot}};
      mtl::BytesArg bytes[1] = {{7, &mp, sizeof(mp)}};
      mtl::Dispatch d;
      d.library_name = kOctaneLib; d.msl_source = kOctaneMsl; d.kernel_name = gemm_kernel;
      d.grid[0] = static_cast<uint32_t>((M_dn + 63) / 64); d.grid[1] = static_cast<uint32_t>(cur_max_tiles);
      d.tg[0] = 128;
      d.bufs = bufs; d.num_bufs = 7; d.bytes = bytes; d.num_bytes = 1;
      TS_RETURN_IF_ERROR(mtl::dispatch(stream, d));
    }

    // 6. WHT_out(down) + Weighted Combine -> BF16 out (fused for M_dn==2048 && cur>32).
    if (use_fused_combine) {
      struct { int32_t ld_shared, ld_sgate, ld_out, tokens, top_k, has_shared, has_sgate, has_orig_to_grp; } cp{
          ld_shared, ld_sgate, ld_out, cur, top_k, sh_cur ? 1 : 0, sg_cur ? 1 : 0, 1};
      mtl::BufferArg bufs[8] = {
          {0, y_rot}, {1, ids_cur}, {2, wts_cur}, {3, d_inv_tks}, {4, w_down.scales},
          {5, sh_cur ? sh_cur : out_cur}, {6, sg_cur ? sg_cur : out_cur}, {7, out_cur}};
      mtl::BytesArg bytes[1] = {{8, &cp, sizeof(cp)}};
      mtl::Dispatch d;
      d.library_name = kOctaneLib; d.msl_source = kOctaneMsl;
      d.kernel_name = "octane_moe_wht_out_combine_2048_k";
      d.grid[0] = static_cast<uint32_t>(cur); d.tg[0] = 128u;
      d.bufs = bufs; d.num_bufs = 8; d.bytes = bytes; d.num_bytes = 1;
      TS_RETURN_IF_ERROR(mtl::dispatch(stream, d));
    } else {
      {
        struct { int32_t total_slots, M, is_grouped; } op{cur_slots, M_dn, 1};
        mtl::BufferArg bufs[5] = {{0, y_rot}, {1, ids_cur}, {2, d_tks}, {3, w_down.scales}, {4, y_out_dn}};
        mtl::BytesArg bytes[1] = {{5, &op, sizeof(op)}};
        mtl::Dispatch d;
        d.library_name = kOctaneLib; d.msl_source = kOctaneMsl; d.kernel_name = "octane_moe_wht_out_k";
        d.grid[0] = static_cast<uint32_t>(M_dn / n_blk_mdn); d.grid[1] = static_cast<uint32_t>(cur_slots);
        d.tg[0] = th_mdn; d.smem_bytes = static_cast<uint32_t>(n_blk_mdn * sizeof(float));
        d.bufs = bufs; d.num_bufs = 5; d.bytes = bytes; d.num_bytes = 1;
        TS_RETURN_IF_ERROR(mtl::dispatch(stream, d));
      }
      TS_RETURN_IF_ERROR(dispatch_moe_combine(stream, y_out_dn, wts_cur, sh_cur, ld_shared,
                                              sg_cur, ld_sgate, out_cur, ld_out, cur, top_k, M_dn));
    }
  }
  return Status::ok();
}

}  // namespace blocks
}  // namespace ts
