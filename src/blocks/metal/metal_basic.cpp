// Apple Metal implementations of basic shared blocks:
// embed, rmsnorm, gather_inputs, step_end, apply_silu_gate, argmax_f32,
// plus device_arch and optional family-op stubs.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

#include "backend/metal/metal_backend.h"
#include "blocks/decode_copies.h"
#include "blocks/embed.h"
#include "blocks/gdn.h"
#include "blocks/gemm_bf16.h"
#include "blocks/gemma4_ops.h"
#include "blocks/gemma4_vision.h"
#include "blocks/mhc.h"
#include "blocks/norm.h"
#include "blocks/qwen_vision.h"
#include "blocks/step_end.h"

namespace ts {
namespace blocks {
namespace {

namespace mtl = backend::metal;

constexpr const char* kBasicMsl = R"msl(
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

// ---- embed ----
struct EmbedParams {
  int32_t table_rows;
  int32_t width;
  int32_t tokens;
  int32_t ldx;
  int32_t x_f32;
  int32_t table_q8_0;
  int32_t has_tok_row;
  int32_t has_embed_row;
  int32_t embed_rows;
  int32_t embed_ld;
  int32_t max_seqs;
  int32_t has_err;
};

kernel void embed_k(device const uint16_t* table [[buffer(0)]],
                    device const int32_t* input_ids [[buffer(1)]],
                    device const int32_t* tok_row [[buffer(2)]],
                    device const int32_t* row_seq [[buffer(3)]],
                    device atomic_uint* err [[buffer(4)]],
                    device uint8_t* x_out [[buffer(5)]],
                    device const int32_t* embed_row [[buffer(6)]],
                    device const uint8_t* embed_table [[buffer(7)]],
                    constant EmbedParams& p [[buffer(8)]],
                    uint2 tid [[thread_position_in_threadgroup]],
                    uint2 bid [[threadgroup_position_in_grid]],
                    uint2 tg_size [[threads_per_threadgroup]]) {
  const int t = int(bid.y);
  if (t >= p.tokens) return;
  int seq = 0;
  if (p.has_tok_row) {
    const int row = tok_row[t];
    if (row < 0) return;
    seq = row_seq[row];
    if (seq < 0 || seq >= p.max_seqs) return;
  }
  const int i = int(bid.x) * int(tg_size.x) + int(tid.x);
  if (i >= p.width) return;

  float val = 0.0f;
  bool used_img = false;
  if (p.has_embed_row) {
    const int er = embed_row[t];
    if (er >= 0 && er < p.embed_rows) {
      used_img = true;
      if (p.x_f32) {
        val = reinterpret_cast<device const float*>(embed_table)[size_t(er) * p.embed_ld + i];
      } else {
        val = bf16_to_f32(reinterpret_cast<device const uint16_t*>(embed_table)[size_t(er) * p.embed_ld + i]);
      }
    }
  }
  if (!used_img) {
    const int id = input_ids[t];
    if (id < 0 || id >= p.table_rows) {
      if (i == 0 && p.has_err) atomic_fetch_or_explicit(&err[seq], 1u, memory_order_relaxed);
      val = 0.0f;
    } else if (p.table_q8_0) {
      const int blk = i >> 5;
      const int off = i & 31;
      const int nblk = p.width >> 5;
      device const uint8_t* bptr = reinterpret_cast<device const uint8_t*>(table) + (size_t(id) * nblk + blk) * 34;
      const uint16_t dh = uint16_t(bptr[0]) | (uint16_t(bptr[1]) << 8);
      const float scale = float(as_type<half>(dh));
      const int8_t q = as_type<int8_t>(bptr[2 + off]);
      val = scale * float(q);
    } else {
      val = bf16_to_f32(table[size_t(id) * p.width + i]);
    }
  }
  if (p.x_f32) {
    reinterpret_cast<device float*>(x_out)[size_t(t) * p.ldx + i] = val;
  } else {
    reinterpret_cast<device uint16_t*>(x_out)[size_t(t) * p.ldx + i] = f32_to_bf16(val);
  }
}

// ---- rmsnorm ----
struct NormParams {
  int32_t width;
  int32_t ldx;
  int32_t ldh;
  int32_t rows;
  int32_t x_f32;
  int32_t logit_rows;
  int32_t has_tok_row;
  int32_t max_seqs;
  int32_t has_err;
  float eps;
  float gain_bias;
};

kernel void rmsnorm_k(device const uint8_t* x_in [[buffer(0)]],
                      device const uint16_t* gain [[buffer(1)]],
                      device uint16_t* h_out [[buffer(2)]],
                      device const int32_t* tok_row [[buffer(3)]],
                      device const int32_t* row_seq [[buffer(4)]],
                      device const int32_t* row_logit [[buffer(5)]],
                      device atomic_uint* err [[buffer(6)]],
                      constant NormParams& p [[buffer(7)]],
                      uint tid [[thread_position_in_threadgroup]],
                      uint bid [[threadgroup_position_in_grid]],
                      uint tg_size [[threads_per_threadgroup]]) {
  const int r = int(bid);
  if (r >= p.rows) return;
  int src_row = r;
  int seq = 0;
  if (p.logit_rows) {
    seq = row_seq[r];
    const int lr = row_logit[r];
    if (seq < 0 || seq >= p.max_seqs || lr < 0) {
      for (int i = int(tid); i < p.width; i += int(tg_size)) {
        h_out[size_t(r) * p.ldh + i] = 0;
      }
      return;
    }
    src_row = lr;
  } else if (p.has_tok_row) {
    const int br = tok_row[r];
    if (br < 0) return;
    seq = row_seq[br];
    if (seq < 0 || seq >= p.max_seqs) return;
  }

  float ss = 0.0f;
  if (p.x_f32) {
    device const float* xr = reinterpret_cast<device const float*>(x_in) + size_t(src_row) * p.ldx;
    for (int i = int(tid); i < p.width; i += int(tg_size)) {
      float v = xr[i];
      ss = fma(v, v, ss);
    }
  } else {
    device const uint16_t* xr = reinterpret_cast<device const uint16_t*>(x_in) + size_t(src_row) * p.ldx;
    for (int i = int(tid); i < p.width; i += int(tg_size)) {
      float v = bf16_to_f32(xr[i]);
      ss = fma(v, v, ss);
    }
  }
  ss = simd_sum(ss);
  threadgroup float smem[32];
  const uint warp = tid >> 5;
  const uint lane = tid & 31;
  if (lane == 0) smem[warp] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (warp == 0) {
    const uint nw = tg_size >> 5;
    float s = lane < nw ? smem[lane] : 0.0f;
    s = simd_sum(s);
    if (lane == 0) smem[0] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float tot = smem[0];
  if (!isfinite(tot) && tid == 0 && p.has_err) {
    atomic_fetch_or_explicit(&err[seq], 4u, memory_order_relaxed);
  }
  const float inv = rsqrt(tot / float(p.width) + p.eps);
  device uint16_t* hr = h_out + size_t(r) * p.ldh;
  if (p.x_f32) {
    device const float* xr = reinterpret_cast<device const float*>(x_in) + size_t(src_row) * p.ldx;
    for (int i = int(tid); i < p.width; i += int(tg_size)) {
      float g = bf16_to_f32(gain[i]) + p.gain_bias;
      hr[i] = f32_to_bf16(xr[i] * inv * g);
    }
  } else {
    device const uint16_t* xr = reinterpret_cast<device const uint16_t*>(x_in) + size_t(src_row) * p.ldx;
    for (int i = int(tid); i < p.width; i += int(tg_size)) {
      float g = bf16_to_f32(gain[i]) + p.gain_bias;
      hr[i] = f32_to_bf16(bf16_to_f32(xr[i]) * inv * g);
    }
  }
}

// ---- gather_inputs / step_end ----
kernel void gather_inputs_k(device const int32_t* row_seq [[buffer(0)]],
                            device const int32_t* last_tok [[buffer(1)]],
                            device int32_t* input_ids [[buffer(2)]],
                            constant int32_t& rows [[buffer(3)]],
                            uint i [[thread_position_in_grid]]) {
  if (int(i) >= rows) return;
  const int seq = row_seq[i];
  input_ids[i] = seq >= 0 ? last_tok[seq] : 0;
}

struct StepEndParams {
  int32_t rows;
  int32_t has_next;
};

kernel void step_end_k(device const int32_t* row_seq [[buffer(0)]],
                       device const int32_t* out_token [[buffer(1)]],
                       device int32_t* last_tok [[buffer(2)]],
                       device int32_t* row_npast [[buffer(3)]],
                       device int32_t* tok_pos [[buffer(4)]],
                       device int32_t* next_ids [[buffer(5)]],
                       constant StepEndParams& p [[buffer(6)]],
                       uint i [[thread_position_in_grid]]) {
  if (int(i) >= p.rows) return;
  const int seq = row_seq[i];
  if (seq < 0) return;
  const int tok = out_token[i];
  last_tok[seq] = tok;
  if (p.has_next) {
    row_npast[i] += 1;
    tok_pos[i] += 1;
    next_ids[i] = tok;
  }
}

// ---- apply_silu_gate (sigmoid output gate) ----
struct GateParams {
  int32_t ldy;
  int32_t ldg;
  int32_t tokens;
  int32_t width;
};

kernel void silu_gate_k(device uint16_t* y [[buffer(0)]],
                        device const uint16_t* gate [[buffer(1)]],
                        constant GateParams& p [[buffer(2)]],
                        uint2 tid [[thread_position_in_grid]]) {
  const int i = int(tid.x);
  const int t = int(tid.y);
  if (t >= p.tokens || i >= p.width) return;
  const float yv = bf16_to_f32(y[size_t(t) * p.ldy + i]);
  const float gv = bf16_to_f32(gate[size_t(t) * p.ldg + i]);
  const float sig = 1.0f / (1.0f + exp(-gv));
  y[size_t(t) * p.ldy + i] = f32_to_bf16(yv * sig);
}

// ---- argmax_f32 ----
struct ArgmaxParams {
  int32_t ld;
  int32_t n;
  int32_t chunks;
};

kernel void argmax_f32_part_k(device const float* logits [[buffer(0)]],
                              device float* part_v [[buffer(1)]],
                              device int32_t* part_i [[buffer(2)]],
                              constant ArgmaxParams& p [[buffer(3)]],
                              uint2 tid2 [[thread_position_in_threadgroup]],
                              uint2 bid [[threadgroup_position_in_grid]]) {
  const uint tid = tid2.x;
  const int chunk = int(bid.x);
  const int row = int(bid.y);
  const int lane = int(tid & 31u), warp = int(tid >> 5);
  device const float* src = logits + size_t(row) * size_t(p.ld);

  const int n4 = p.n >> 2;
  const int per = (n4 + p.chunks - 1) / p.chunks;
  const int beg4 = chunk * per;
  const int end4 = min(n4, beg4 + per);
  device const float4* src4 = reinterpret_cast<device const float4*>(src);

  float bv = -INFINITY;
  int bi = 0;
  for (int i = beg4 + int(tid); i < end4; i += 256) {
    const float4 v = src4[i];
    const int base = i << 2;
    if (v.x > bv || (v.x == bv && base < bi)) { bv = v.x; bi = base; }
    if (v.y > bv || (v.y == bv && base + 1 < bi)) { bv = v.y; bi = base + 1; }
    if (v.z > bv || (v.z == bv && base + 2 < bi)) { bv = v.z; bi = base + 2; }
    if (v.w > bv || (v.w == bv && base + 3 < bi)) { bv = v.w; bi = base + 3; }
  }
  if (chunk == p.chunks - 1) {
    for (int i = (n4 << 2) + int(tid); i < p.n; i += 256) {
      const float v = src[i];
      if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
  }
  for (uint off = 16; off > 0; off >>= 1) {
    float ov = simd_shuffle_xor(bv, off);
    int oi = simd_shuffle_xor(bi, off);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  threadgroup float sv[8];
  threadgroup int si[8];
  if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (warp == 0) {
    float fv = lane < 8 ? sv[lane] : -INFINITY;
    int fi = lane < 8 ? si[lane] : 0;
    for (uint off = 4; off > 0; off >>= 1) {
      float ov = simd_shuffle_xor(fv, off);
      int oi = simd_shuffle_xor(fi, off);
      if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
    }
    if (lane == 0) {
      part_v[row * p.chunks + chunk] = fv;
      part_i[row * p.chunks + chunk] = fi;
    }
  }
}

kernel void argmax_f32_final_k(device const float* part_v [[buffer(0)]],
                               device const int32_t* part_i [[buffer(1)]],
                               device int32_t* out_ids [[buffer(2)]],
                               constant int32_t& chunks [[buffer(3)]],
                               uint lane [[thread_position_in_threadgroup]],
                               uint bid [[threadgroup_position_in_grid]]) {
  const int row = int(bid);
  float fv = int(lane) < chunks ? part_v[row * chunks + int(lane)] : -INFINITY;
  int fi = int(lane) < chunks ? part_i[row * chunks + int(lane)] : 0;
  for (uint off = 16; off > 0; off >>= 1) {
    float ov = simd_shuffle_xor(fv, off);
    int oi = simd_shuffle_xor(fi, off);
    if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
  }
  if (lane == 0) out_ids[row] = fi;
}

kernel void argmax_f32_rows_k(device const float* logits [[buffer(0)]],
                              device int32_t* out_ids [[buffer(1)]],
                              constant ArgmaxParams& p [[buffer(2)]],
                              uint tid [[thread_position_in_threadgroup]],
                              uint tg_size [[threads_per_threadgroup]],
                              uint bid [[threadgroup_position_in_grid]]) {
  const int row = int(bid);
  device const float* src = logits + size_t(row) * size_t(p.ld);
  float bv = -INFINITY;
  int bi = 0;
  for (int i = int(tid); i < p.n; i += int(tg_size)) {
    const float v = src[i];
    if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
  }
  threadgroup float sv[32];
  threadgroup int si[32];
  const uint warp = tid >> 5;
  const uint lane = tid & 31;
  for (uint off = 16; off > 0; off >>= 1) {
    float ov = simd_shuffle_xor(bv, off);
    int oi = simd_shuffle_xor(bi, off);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (warp == 0) {
    const uint nw = tg_size >> 5;
    bv = lane < nw ? sv[lane] : -INFINITY;
    bi = lane < nw ? si[lane] : 0;
    for (uint off = 16; off > 0; off >>= 1) {
      float ov = simd_shuffle_xor(bv, off);
      int oi = simd_shuffle_xor(bi, off);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) out_ids[row] = bi;
  }
}

// ---- mHC (SenseNova-Loop) ----
struct MhcParams {
  int32_t tokens;
  int32_t width;
  int32_t ld;
  int32_t iterations;
  int32_t has_merge;
  float pre_scale;
  float norm_eps;
  float norm_gain_bias;
};

inline float logsumexp2(float a, float b) {
  const float m = max(a, b);
  return m + log(exp(a - m) + exp(b - m));
}

kernel void mhc_enter_k(device const uint16_t* x [[buffer(0)]],
                        device uint16_t* res [[buffer(1)]],
                        constant MhcParams& p [[buffer(2)]],
                        uint2 gid [[thread_position_in_grid]]) {
  const int d = int(gid.x), t = int(gid.y);
  if (t >= p.tokens || d >= p.width) return;
  const uint16_t v = x[size_t(t) * p.ld + d];
  res[(size_t(t) * 2 + 0) * p.ld + d] = v;
  res[(size_t(t) * 2 + 1) * p.ld + d] = v;
}

kernel void mhc_leave_k(device const uint16_t* res [[buffer(0)]],
                        device uint16_t* x [[buffer(1)]],
                        constant MhcParams& p [[buffer(2)]],
                        uint2 gid [[thread_position_in_grid]]) {
  const int d = int(gid.x), t = int(gid.y);
  if (t >= p.tokens || d >= p.width) return;
  const float s0 = bf16_to_f32(res[(size_t(t) * 2 + 0) * p.ld + d]);
  const float s1 = bf16_to_f32(res[(size_t(t) * 2 + 1) * p.ld + d]);
  x[size_t(t) * p.ld + d] = f32_to_bf16(0.5f * (s0 + s1));
}

kernel void mhc_merge_k(device uint16_t* res [[buffer(0)]],
                        device const uint16_t* branch_out [[buffer(1)]],
                        device const float* state [[buffer(2)]],
                        constant MhcParams& p [[buffer(3)]],
                        uint2 gid [[thread_position_in_grid]]) {
  const int d = int(gid.x), t = int(gid.y);
  if (t >= p.tokens || d >= p.width) return;
  device const float* st = state + size_t(t) * 6;
  const size_t i0 = (size_t(t) * 2 + 0) * p.ld + d;
  const size_t i1 = (size_t(t) * 2 + 1) * p.ld + d;
  const float r0 = bf16_to_f32(res[i0]);
  const float r1 = bf16_to_f32(res[i1]);
  const float b = bf16_to_f32(branch_out[size_t(t) * p.ld + d]);
  res[i0] = f32_to_bf16(st[2] * r0 + st[3] * r1 + st[0] * b);
  res[i1] = f32_to_bf16(st[4] * r0 + st[5] * r1 + st[1] * b);
}

kernel void mhc_route_norm_k(device uint16_t* res [[buffer(0)]],
                             device const uint16_t* prev_out [[buffer(1)]],
                             device const float* weight [[buffer(2)]],
                             device const float* bias [[buffer(3)]],
                             device float* state [[buffer(4)]],
                             device const uint16_t* norm_gain [[buffer(5)]],
                             device uint16_t* h_out [[buffer(6)]],
                             constant MhcParams& p [[buffer(7)]],
                             uint tid [[thread_position_in_threadgroup]],
                             uint bid [[threadgroup_position_in_grid]]) {
  const int t = int(bid);
  if (t >= p.tokens) return;
  device uint16_t* r0_ptr = res + (size_t(t) * 2 + 0) * p.ld;
  device uint16_t* r1_ptr = res + (size_t(t) * 2 + 1) * p.ld;
  const int flat_len = 2 * p.width;
  const uint lane = tid & 31u, warp = tid >> 5;
  threadgroup float s_red[8];
  threadgroup float s_dots[8][8];
  threadgroup float s_pre[2];

  if (p.has_merge) {
    device const float* st = state + size_t(t) * 6;
    const float post0 = st[0], post1 = st[1];
    const float m00 = st[2], m01 = st[3], m10 = st[4], m11 = st[5];
    device const uint16_t* po = prev_out + size_t(t) * p.ld;
    for (int d = int(tid); d < p.width; d += 256) {
      const float r0 = bf16_to_f32(r0_ptr[d]);
      const float r1 = bf16_to_f32(r1_ptr[d]);
      const float b = bf16_to_f32(po[d]);
      r0_ptr[d] = f32_to_bf16(m00 * r0 + m01 * r1 + post0 * b);
      r1_ptr[d] = f32_to_bf16(m10 * r0 + m11 * r1 + post1 * b);
    }
    threadgroup_barrier(mem_flags::mem_device);
  }

  float sq = 0.0f;
  for (int d = int(tid); d < p.width; d += 256) {
    const float v0 = bf16_to_f32(r0_ptr[d]);
    const float v1 = bf16_to_f32(r1_ptr[d]);
    sq = fma(v0, v0, fma(v1, v1, sq));
  }
  sq = simd_sum(sq);
  if (lane == 0) s_red[warp] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot_sq = 0.0f;
  for (int i = 0; i < 8; ++i) tot_sq += s_red[i];
  const float inv = rsqrt(tot_sq / float(flat_len) + 1e-6f);

  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int d = int(tid); d < p.width; d += 256) {
    const float n0 = bf16_to_f32(r0_ptr[d]) * inv;
    const float n1 = bf16_to_f32(r1_ptr[d]) * inv;
    for (int o = 0; o < 8; ++o) {
      device const float* wo = weight + size_t(o) * flat_len;
      acc[o] = fma(wo[d], n0, fma(wo[p.width + d], n1, acc[o]));
    }
  }
  for (int o = 0; o < 8; ++o) {
    const float wsum = simd_sum(acc[o]);
    if (lane == 0) s_dots[o][warp] = wsum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0) {
    float logits[8];
    for (int o = 0; o < 8; ++o) {
      float s = bias[o];
      for (int i = 0; i < 8; ++i) s += s_dots[o][i];
      logits[o] = s;
    }
    s_pre[0] = 1.0f / (1.0f + exp(-logits[0]));
    s_pre[1] = 1.0f / (1.0f + exp(-logits[1]));
    const float post0 = 2.0f / (1.0f + exp(-logits[2]));
    const float post1 = 2.0f / (1.0f + exp(-logits[3]));
    float m00 = logits[4], m01 = logits[5], m10 = logits[6], m11 = logits[7];
    for (int it = 0; it < p.iterations; ++it) {
      const float r0_lse = logsumexp2(m00, m01);
      const float r1_lse = logsumexp2(m10, m11);
      m00 -= r0_lse; m01 -= r0_lse; m10 -= r1_lse; m11 -= r1_lse;
      const float c0_lse = logsumexp2(m00, m10);
      const float c1_lse = logsumexp2(m01, m11);
      m00 -= c0_lse; m10 -= c0_lse; m01 -= c1_lse; m11 -= c1_lse;
    }
    device float* st = state + size_t(t) * 6;
    st[0] = post0; st[1] = post1;
    st[2] = exp(m00); st[3] = exp(m01); st[4] = exp(m10); st[5] = exp(m11);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float p0 = s_pre[0] * p.pre_scale;
  const float p1 = s_pre[1] * p.pre_scale;
  float bsq = 0.0f;
  for (int d = int(tid); d < p.width; d += 256) {
    const float b = p0 * bf16_to_f32(r0_ptr[d]) + p1 * bf16_to_f32(r1_ptr[d]);
    bsq = fma(b, b, bsq);
  }
  bsq = simd_sum(bsq);
  if (lane == 0) s_red[warp] = bsq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot_bsq = 0.0f;
  for (int i = 0; i < 8; ++i) tot_bsq += s_red[i];
  const float inv_b = rsqrt(tot_bsq / float(p.width) + p.norm_eps);

  device uint16_t* dst = h_out + size_t(t) * p.ld;
  for (int d = int(tid); d < p.width; d += 256) {
    const float b = p0 * bf16_to_f32(r0_ptr[d]) + p1 * bf16_to_f32(r1_ptr[d]);
    const float g = bf16_to_f32(norm_gain[d]) + p.norm_gain_bias;
    dst[d] = f32_to_bf16(b * inv_b * g);
  }
}

// ---- Gemma4 ops ----
struct Gemma4OpParams {
  int32_t rows;
  int32_t width;
  int32_t ld_in;
  int32_t ld_out;
  int32_t has_aux;
  float scale;
  float inv_cap;
};

kernel void geglu_mul_k(device const uint16_t* gate [[buffer(0)]],
                        device const uint16_t* up [[buffer(1)]],
                        device uint16_t* y [[buffer(2)]],
                        constant Gemma4OpParams& p [[buffer(3)]],
                        uint2 gid [[thread_position_in_grid]]) {
  const int i = int(gid.x), t = int(gid.y);
  if (t >= p.rows || i >= p.width) return;
  const size_t in_idx = size_t(t) * p.ld_in + i;
  const float g = bf16_to_f32(gate[in_idx]);
  const float u = bf16_to_f32(up[in_idx]);
  const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
  y[size_t(t) * p.ld_out + i] = f32_to_bf16(0.5f * g * (1.0f + tanh(inner)) * u);
}

kernel void bf16_scale_text_rows_k(device uint16_t* x [[buffer(0)]],
                                   device const int32_t* embed_row [[buffer(1)]],
                                   constant Gemma4OpParams& p [[buffer(2)]],
                                   uint2 gid [[thread_position_in_grid]]) {
  const int i = int(gid.x), t = int(gid.y);
  if (t >= p.rows || i >= p.width) return;
  if (p.has_aux && embed_row[t] >= 0) return;
  const size_t idx = size_t(t) * p.ld_in + i;
  x[idx] = f32_to_bf16(bf16_to_f32(x[idx]) * p.scale);
}

kernel void bf16_add_scale_k(device uint16_t* x [[buffer(0)]],
                             device const uint16_t* delta [[buffer(1)]],
                             device const uint16_t* d_scalar [[buffer(2)]],
                             constant Gemma4OpParams& p [[buffer(3)]],
                             uint2 gid [[thread_position_in_grid]]) {
  const int i = int(gid.x), t = int(gid.y);
  if (t >= p.rows || i >= p.width) return;
  const float s = p.has_aux ? bf16_to_f32(*d_scalar) : 1.0f;
  const size_t idx = size_t(t) * p.ld_in + i;
  x[idx] = f32_to_bf16((bf16_to_f32(x[idx]) + bf16_to_f32(delta[idx])) * s);
}

kernel void logit_softcap_k(device float* logits [[buffer(0)]],
                            constant Gemma4OpParams& p [[buffer(1)]],
                            uint2 gid [[thread_position_in_grid]]) {
  const int i = int(gid.x), r = int(gid.y);
  if (r >= p.rows || i >= p.width) return;
  const size_t idx = size_t(r) * p.ld_in + i;
  logits[idx] = p.scale * tanh(logits[idx] * p.inv_cap);
}
)msl";

constexpr const char* kLib = "metal_basic";

}  // namespace

Status embed(backend::Stream& s, const EmbedArgs& a) {
  if (!a.table || !a.x || !a.step.input_ids || a.step.tokens < 1 || a.width < 1)
    return invalid_argument("metal embed: bad arguments");
  struct {
    int32_t table_rows, width, tokens, ldx, x_f32, table_q8_0, has_tok_row, has_embed_row, embed_rows, embed_ld,
        max_seqs, has_err;
  } p{a.table_rows,
      a.width,
      a.step.tokens,
      a.ldx,
      a.x_type == kernels::dense::DType::kF32 ? 1 : 0,
      a.table_q8_0 ? 1 : 0,
      a.step.tok_row ? 1 : 0,
      (a.step.embed_row && a.embed_table) ? 1 : 0,
      a.embed_rows,
      a.embed_ld,
      a.seqs.max_seqs,
      a.seqs.error ? 1 : 0};
  const void* dummy = a.x;
  mtl::BufferArg bufs[8] = {
      {0, a.table},
      {1, a.step.input_ids},
      {2, a.step.tok_row ? static_cast<const void*>(a.step.tok_row) : dummy},
      {3, a.step.row_seq ? static_cast<const void*>(a.step.row_seq) : dummy},
      {4, a.seqs.error ? static_cast<const void*>(a.seqs.error) : dummy},
      {5, a.x},
      {6, a.step.embed_row ? static_cast<const void*>(a.step.embed_row) : dummy},
      {7, a.embed_table ? a.embed_table : dummy},
  };
  mtl::BytesArg bytes[1] = {{8, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kBasicMsl;
  d.kernel_name = "embed_k";
  d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(a.width), 256);
  d.grid[1] = static_cast<uint32_t>(a.step.tokens);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 8;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status rmsnorm(backend::Stream& s, const NormArgs& a) {
  const int rows = a.logit_rows ? a.step.rows : a.step.tokens;
  if (!a.x || !a.gain || !a.h || rows < 1 || a.width < 1)
    return invalid_argument("metal rmsnorm: bad arguments");
  struct {
    int32_t width, ldx, ldh, rows, x_f32, logit_rows, has_tok_row, max_seqs, has_err;
    float eps, gain_bias;
  } p{a.width,
      a.ldx,
      a.ldh,
      rows,
      a.x_type == kernels::dense::DType::kF32 ? 1 : 0,
      a.logit_rows ? 1 : 0,
      a.step.tok_row ? 1 : 0,
      a.seqs.max_seqs,
      a.seqs.error ? 1 : 0,
      a.eps,
      a.gain_bias};
  const void* dummy = a.h;
  mtl::BufferArg bufs[7] = {
      {0, a.x},
      {1, a.gain},
      {2, a.h},
      {3, a.step.tok_row ? static_cast<const void*>(a.step.tok_row) : dummy},
      {4, a.step.row_seq ? static_cast<const void*>(a.step.row_seq) : dummy},
      {5, a.step.row_logit ? static_cast<const void*>(a.step.row_logit) : dummy},
      {6, a.seqs.error ? static_cast<const void*>(a.seqs.error) : dummy},
  };
  mtl::BytesArg bytes[1] = {{7, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kBasicMsl;
  d.kernel_name = "rmsnorm_k";
  d.grid[0] = static_cast<uint32_t>(rows);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 7;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status gather_inputs(backend::Stream& s, int rows, const int32_t* row_seq, const int32_t* last_tok, int32_t* input_ids) {
  if (rows <= 0) return Status::ok();
  int32_t r = rows;
  mtl::BufferArg bufs[3] = {{0, row_seq}, {1, last_tok}, {2, input_ids}};
  mtl::BytesArg bytes[1] = {{3, &r, sizeof(r)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kBasicMsl;
  d.kernel_name = "gather_inputs_k";
  d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(rows), 64);
  d.tg[0] = 64;
  d.bufs = bufs;
  d.num_bufs = 3;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status step_end(backend::Stream& s, int rows, const int32_t* row_seq, const int32_t* out_token, int32_t* last_tok,
                int32_t* row_npast, int32_t* tok_pos, int32_t* next_ids) {
  if (rows <= 0) return Status::ok();
  struct { int32_t rows, has_next; } p{rows, next_ids ? 1 : 0};
  const void* dummy = last_tok;
  mtl::BufferArg bufs[6] = {
      {0, row_seq},
      {1, out_token},
      {2, last_tok},
      {3, row_npast ? static_cast<const void*>(row_npast) : dummy},
      {4, tok_pos ? static_cast<const void*>(tok_pos) : dummy},
      {5, next_ids ? static_cast<const void*>(next_ids) : dummy},
  };
  mtl::BytesArg bytes[1] = {{6, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kBasicMsl;
  d.kernel_name = "step_end_k";
  d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(rows), 64);
  d.tg[0] = 64;
  d.bufs = bufs;
  d.num_bufs = 6;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status apply_silu_gate(backend::Stream& s, uint16_t* y, int ldy, const uint16_t* gate, int ldg, int tokens, int width) {
  if (tokens <= 0 || width <= 0) return Status::ok();
  struct { int32_t ldy, ldg, tokens, width; } p{ldy, ldg, tokens, width};
  mtl::BufferArg bufs[2] = {{0, y}, {1, gate}};
  mtl::BytesArg bytes[1] = {{2, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kBasicMsl;
  d.kernel_name = "silu_gate_k";
  d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(width), 256);
  d.grid[1] = static_cast<uint32_t>(tokens);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 2;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status argmax_f32(backend::Stream& s, const float* logits, int n, int32_t* out_id) {
  return argmax_f32_rows(s, logits, 1, n, n, out_id);
}

Status argmax_f32_rows(backend::Stream& s, const float* logits, int rows, int ld, int n, int32_t* out_ids) {
  if (!logits || rows < 1 || ld < n || n < 1 || !out_ids) return invalid_argument("metal argmax_f32_rows: bad arguments");
  struct { int32_t ld, n, chunks; } p{ld, n, 16};
  if (n >= 16384 && rows <= 64 && (ld & 3) == 0) {
    constexpr int kChunks = 16;
    auto* ws = static_cast<uint8_t*>(mtl::scratch_buffer(s, "argmax_ws", 64u * kChunks * 8u));
    if (ws) {
      float* pv = reinterpret_cast<float*>(ws);
      int32_t* pi = reinterpret_cast<int32_t*>(ws + 64u * kChunks * 4u);
      {
        mtl::BufferArg bufs[3] = {{0, logits}, {1, pv}, {2, pi}};
        mtl::BytesArg bytes[1] = {{3, &p, sizeof(p)}};
        mtl::Dispatch d;
        d.library_name = kLib;
        d.msl_source = kBasicMsl;
        d.kernel_name = "argmax_f32_part_k";
        d.grid[0] = kChunks;
        d.grid[1] = static_cast<uint32_t>(rows);
        d.tg[0] = 256;
        d.bufs = bufs;
        d.num_bufs = 3;
        d.bytes = bytes;
        d.num_bytes = 1;
        TS_RETURN_IF_ERROR(mtl::dispatch(s, d));
      }
      {
        int32_t c32 = kChunks;
        mtl::BufferArg bufs[3] = {{0, pv}, {1, pi}, {2, out_ids}};
        mtl::BytesArg bytes[1] = {{3, &c32, sizeof(c32)}};
        mtl::Dispatch d;
        d.library_name = kLib;
        d.msl_source = kBasicMsl;
        d.kernel_name = "argmax_f32_final_k";
        d.grid[0] = static_cast<uint32_t>(rows);
        d.tg[0] = 32;
        d.bufs = bufs;
        d.num_bufs = 3;
        d.bytes = bytes;
        d.num_bytes = 1;
        return mtl::dispatch(s, d);
      }
    }
  }
  mtl::BufferArg bufs[2] = {{0, logits}, {1, out_ids}};
  mtl::BytesArg bytes[1] = {{2, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kBasicMsl;
  d.kernel_name = "argmax_f32_rows_k";
  d.grid[0] = static_cast<uint32_t>(rows);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 2;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status bf16_tiny_n_mma(backend::Stream&, const uint16_t*, const uint16_t*, int, uint16_t*, int, int, int, int) {
  return unimplemented("metal: bf16_tiny_n_mma not used");
}

Status transpose_i32(backend::Stream&, const int32_t* src, int32_t* dst, int rows, int cols) {
  if (!src || !dst || rows < 1 || cols < 1) return invalid_argument("metal transpose_i32: bad arguments");
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c) dst[c * rows + r] = src[r * cols + c];
  return Status::ok();
}

const char* device_arch(backend::Stream&) { return "apple_metal"; }
kernels::dense::GemvConfig decode_config(backend::Stream&, const kernels::dense::GemvArgs&) { return {}; }
bool has_decode_copy(const kernels::dense::GemvArgs&) { return false; }
bool has_split_copy(const kernels::dense::GemvArgs&, const kernels::dense::GemvConfig&) { return false; }
Status decode_split_copy(backend::Stream& s, const kernels::dense::GemvArgs& a, const kernels::dense::GemvConfig&) {
  return decode(s, a);
}

// Optional family ops (mHC, Gemma4).
Status mhc_enter(backend::Stream& s, const uint16_t* x, uint16_t* res, int tokens, int width, int ld) {
  if (tokens < 1 || width < 1) return Status::ok();
  struct { int32_t tokens, width, ld, iterations, has_merge; float pre_scale, norm_eps, norm_gain_bias; } p{
      tokens, width, ld, 0, 0, 0.0f, 0.0f, 0.0f};
  mtl::BufferArg bufs[2] = {{0, x}, {1, res}};
  mtl::BytesArg bytes[1] = {{2, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib; d.msl_source = kBasicMsl; d.kernel_name = "mhc_enter_k";
  d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(width), 256);
  d.grid[1] = static_cast<uint32_t>(tokens); d.tg[0] = 256;
  d.bufs = bufs; d.num_bufs = 2; d.bytes = bytes; d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status mhc_route_norm(backend::Stream& s, uint16_t* res, const uint16_t* prev_branch_out, const float* weight,
                      const float* bias, float* state, const uint16_t* norm_gain, uint16_t* h_out, int tokens,
                      int width, int ld, int iterations, float pre_scale, float norm_eps, float norm_gain_bias) {
  if (tokens < 1 || width < 1) return Status::ok();
  struct { int32_t tokens, width, ld, iterations, has_merge; float pre_scale, norm_eps, norm_gain_bias; } p{
      tokens, width, ld, iterations, prev_branch_out ? 1 : 0, pre_scale, norm_eps, norm_gain_bias};
  mtl::BufferArg bufs[7] = {
      {0, res}, {1, prev_branch_out ? static_cast<const void*>(prev_branch_out) : static_cast<const void*>(res)},
      {2, weight}, {3, bias}, {4, state}, {5, norm_gain}, {6, h_out}};
  mtl::BytesArg bytes[1] = {{7, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib; d.msl_source = kBasicMsl; d.kernel_name = "mhc_route_norm_k";
  d.grid[0] = static_cast<uint32_t>(tokens); d.tg[0] = 256;
  d.bufs = bufs; d.num_bufs = 7; d.bytes = bytes; d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status mhc_merge(backend::Stream& s, uint16_t* res, const uint16_t* branch_out, const float* state, int tokens,
                 int width, int ld) {
  if (tokens < 1 || width < 1) return Status::ok();
  struct { int32_t tokens, width, ld, iterations, has_merge; float pre_scale, norm_eps, norm_gain_bias; } p{
      tokens, width, ld, 0, 0, 0.0f, 0.0f, 0.0f};
  mtl::BufferArg bufs[3] = {{0, res}, {1, branch_out}, {2, state}};
  mtl::BytesArg bytes[1] = {{3, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib; d.msl_source = kBasicMsl; d.kernel_name = "mhc_merge_k";
  d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(width), 256);
  d.grid[1] = static_cast<uint32_t>(tokens); d.tg[0] = 256;
  d.bufs = bufs; d.num_bufs = 3; d.bytes = bytes; d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status mhc_leave(backend::Stream& s, const uint16_t* res, uint16_t* x, int tokens, int width, int ld) {
  if (tokens < 1 || width < 1) return Status::ok();
  struct { int32_t tokens, width, ld, iterations, has_merge; float pre_scale, norm_eps, norm_gain_bias; } p{
      tokens, width, ld, 0, 0, 0.0f, 0.0f, 0.0f};
  mtl::BufferArg bufs[2] = {{0, res}, {1, x}};
  mtl::BytesArg bytes[1] = {{2, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib; d.msl_source = kBasicMsl; d.kernel_name = "mhc_leave_k";
  d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(width), 256);
  d.grid[1] = static_cast<uint32_t>(tokens); d.tg[0] = 256;
  d.bufs = bufs; d.num_bufs = 2; d.bytes = bytes; d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status geglu_mul(backend::Stream& s, const uint16_t* gate, const uint16_t* up, uint16_t* y, int tokens, int width,
                 int ld_in, int ld_out) {
  if (tokens <= 0 || width <= 0) return Status::ok();
  struct { int32_t rows, width, ld_in, ld_out, has_aux; float scale, inv_cap; } p{
      tokens, width, ld_in, ld_out, 0, 0.0f, 0.0f};
  mtl::BufferArg bufs[3] = {{0, gate}, {1, up}, {2, y}};
  mtl::BytesArg bytes[1] = {{3, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib; d.msl_source = kBasicMsl; d.kernel_name = "geglu_mul_k";
  d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(width), 256);
  d.grid[1] = static_cast<uint32_t>(tokens); d.tg[0] = 256;
  d.bufs = bufs; d.num_bufs = 3; d.bytes = bytes; d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status bf16_scale_text_rows(backend::Stream& s, uint16_t* x, const int32_t* embed_row, int tokens, int width, int ld,
                            float scale) {
  if (tokens <= 0 || width <= 0) return Status::ok();
  struct { int32_t rows, width, ld_in, ld_out, has_aux; float scale, inv_cap; } p{
      tokens, width, ld, ld, embed_row ? 1 : 0, scale, 0.0f};
  mtl::BufferArg bufs[2] = {{0, x}, {1, embed_row ? static_cast<const void*>(embed_row) : static_cast<const void*>(x)}};
  mtl::BytesArg bytes[1] = {{2, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib; d.msl_source = kBasicMsl; d.kernel_name = "bf16_scale_text_rows_k";
  d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(width), 256);
  d.grid[1] = static_cast<uint32_t>(tokens); d.tg[0] = 256;
  d.bufs = bufs; d.num_bufs = 2; d.bytes = bytes; d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status bf16_add_scale(backend::Stream& s, uint16_t* x, const uint16_t* delta, const uint16_t* d_scalar, int tokens,
                      int width, int ld) {
  if (tokens <= 0 || width <= 0) return Status::ok();
  struct { int32_t rows, width, ld_in, ld_out, has_aux; float scale, inv_cap; } p{
      tokens, width, ld, ld, d_scalar ? 1 : 0, 1.0f, 0.0f};
  mtl::BufferArg bufs[3] = {{0, x}, {1, delta},
                            {2, d_scalar ? static_cast<const void*>(d_scalar) : static_cast<const void*>(x)}};
  mtl::BytesArg bytes[1] = {{3, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib; d.msl_source = kBasicMsl; d.kernel_name = "bf16_add_scale_k";
  d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(width), 256);
  d.grid[1] = static_cast<uint32_t>(tokens); d.tg[0] = 256;
  d.bufs = bufs; d.num_bufs = 3; d.bytes = bytes; d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status logit_softcap(backend::Stream& s, float* logits, int rows, int vocab, int ld, float cap) {
  if (rows <= 0 || vocab <= 0 || !(cap > 0.0f)) return Status::ok();
  struct { int32_t rows, width, ld_in, ld_out, has_aux; float scale, inv_cap; } p{
      rows, vocab, ld, ld, 0, cap, 1.0f / cap};
  mtl::BufferArg bufs[1] = {{0, logits}};
  mtl::BytesArg bytes[1] = {{1, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib; d.msl_source = kBasicMsl; d.kernel_name = "logit_softcap_k";
  d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(vocab), 256);
  d.grid[1] = static_cast<uint32_t>(rows); d.tg[0] = 256;
  d.bufs = bufs; d.num_bufs = 1; d.bytes = bytes; d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

namespace {

constexpr const char* kVisionLib = "metal_qwen_vision";
constexpr const char* kVisionMsl = R"msl(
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

inline float approx_erf(float x) {
  const float ax = fabs(x);
  const float t = 1.0f / (1.0f + 0.3275911f * ax);
  const float poly =
      ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
  const float y = 1.0f - poly * exp(-ax * ax);
  return x < 0.0f ? -y : y;
}

struct VitLnParams {
  int32_t ldx, ldy, rows, width;
  float eps;
};

kernel void vit_layernorm_bf16_k(device const uint16_t* x [[buffer(0)]],
                                 device const uint16_t* w [[buffer(1)]],
                                 device const uint16_t* b [[buffer(2)]],
                                 device uint16_t* y [[buffer(3)]],
                                 constant VitLnParams& p [[buffer(4)]],
                                 uint tid [[thread_position_in_threadgroup]],
                                 uint bid [[threadgroup_position_in_grid]]) {
  threadgroup float s_sum[8];
  threadgroup float s_sq[8];
  const int r = int(bid);
  const uint lane = tid & 31u;
  const uint warp = tid >> 5;
  if (r >= p.rows) return;
  device const uint16_t* xr = x + size_t(r) * size_t(p.ldx);
  float sum = 0.0f, sq = 0.0f;
  for (int c = int(tid); c < p.width; c += 256) {
    const float v = bf16_to_f32(xr[c]);
    sum += v;
    sq = fma(v, v, sq);
  }
  sum = simd_sum(sum);
  sq = simd_sum(sq);
  if (lane == 0u) {
    s_sum[warp] = sum;
    s_sq[warp] = sq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot_sum = 0.0f, tot_sq = 0.0f;
  for (int i = 0; i < 8; ++i) {
    tot_sum += s_sum[i];
    tot_sq += s_sq[i];
  }
  const float mean = tot_sum / float(p.width);
  const float var = max(0.0f, tot_sq / float(p.width) - mean * mean);
  const float inv = rsqrt(var + p.eps);
  device uint16_t* yr = y + size_t(r) * size_t(p.ldy);
  for (int c = int(tid); c < p.width; c += 256) {
    const float v = (bf16_to_f32(xr[c]) - mean) * inv * bf16_to_f32(w[c]) + bf16_to_f32(b[c]);
    yr[c] = f32_to_bf16(v);
  }
}

struct VitBiasParams {
  int32_t ldy, ld_add, rows, width, act_mode, has_add;
};

kernel void vit_bias_act_k(device uint16_t* y [[buffer(0)]],
                           device const uint16_t* bias [[buffer(1)]],
                           device const uint16_t* add [[buffer(2)]],
                           constant VitBiasParams& p [[buffer(3)]],
                           uint2 gid [[thread_position_in_grid]]) {
  const int c = int(gid.x);
  const int r = int(gid.y);
  if (c >= p.width || r >= p.rows) return;
  device uint16_t* yp = y + size_t(r) * size_t(p.ldy) + size_t(c);
  float v = bf16_to_f32(*yp) + bf16_to_f32(bias[c]);
  if (p.act_mode == 1) {
    const float k = 0.7978845608028654f;
    const float inner = clamp(k * (v + 0.044715f * v * v * v), -20.0f, 20.0f);
    v = 0.5f * v * (1.0f + tanh(inner));
  } else if (p.act_mode == 2) {
    v = 0.5f * v * (1.0f + approx_erf(v * 0.7071067811865475f));
  }
  if (p.has_add) v += bf16_to_f32(add[size_t(r) * size_t(p.ld_add) + size_t(c)]);
  *yp = f32_to_bf16(v);
}

struct VitRopeParams {
  int32_t ld_qkv, n_patches, heads, head_dim;
};

kernel void vit_rope_2d_k(device uint16_t* qkv [[buffer(0)]],
                          device const float* cos_tab [[buffer(1)]],
                          device const float* sin_tab [[buffer(2)]],
                          constant VitRopeParams& p [[buffer(3)]],
                          uint2 gid [[thread_position_in_grid]]) {
  const int half_d = p.head_dim / 2;
  const int idx = int(gid.x);
  const int patch = int(gid.y);
  const int total = 2 * p.heads * half_d;
  if (idx >= total || patch >= p.n_patches) return;
  const int is_k = idx / (p.heads * half_d);
  const int rem = idx % (p.heads * half_d);
  const int h = rem / half_d;
  const int d = rem % half_d;
  const float c = cos_tab[patch * half_d + d];
  const float s = sin_tab[patch * half_d + d];
  device uint16_t* base =
      qkv + size_t(patch) * size_t(p.ld_qkv) + size_t(is_k * p.heads + h) * size_t(p.head_dim);
  const float x0 = bf16_to_f32(base[d]);
  const float x1 = bf16_to_f32(base[d + half_d]);
  base[d] = f32_to_bf16(x0 * c - x1 * s);
  base[d + half_d] = f32_to_bf16(x1 * c + x0 * s);
}

struct VitAttnParams {
  int32_t ld_qkv, ld_out, n_patches, heads, head_dim;
  float scale;
};

kernel void vit_attn_k(device const uint16_t* qkv [[buffer(0)]],
                       device uint16_t* out [[buffer(1)]],
                       constant VitAttnParams& p [[buffer(2)]],
                       uint2 tid2 [[thread_position_in_threadgroup]],
                       uint2 bid [[threadgroup_position_in_grid]]) {
  threadgroup float q_s[96];
  threadgroup float scores[128];
  threadgroup float red[4];

  const uint tid = tid2.x;
  const int q_pos = int(bid.x);
  const int h = int(bid.y);
  const uint lane = tid & 31u;
  const uint warp = tid >> 5;
  if (q_pos >= p.n_patches || h >= p.heads) return;

  const int dim = p.heads * p.head_dim;
  device const uint16_t* q_ptr = qkv + size_t(q_pos) * size_t(p.ld_qkv) + size_t(h * p.head_dim);
  if (int(tid) < p.head_dim) q_s[tid] = bf16_to_f32(q_ptr[tid]) * p.scale;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float m_cur = -INFINITY;
  float l_cur = 0.0f;
  float o_val = 0.0f;

  for (int k0 = 0; k0 < p.n_patches; k0 += 128) {
    const int k = k0 + int(tid);
    float sc = -INFINITY;
    if (k < p.n_patches) {
      device const uint16_t* k_ptr = qkv + size_t(k) * size_t(p.ld_qkv) + size_t(dim + h * p.head_dim);
      float dot = 0.0f;
      for (int d = 0; d < p.head_dim; ++d) dot = fma(q_s[d], bf16_to_f32(k_ptr[d]), dot);
      sc = dot;
    }
    scores[tid] = sc;
    float wm = simd_max(sc);
    if (lane == 0u) red[warp] = wm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float blk_max = max(max(red[0], red[1]), max(red[2], red[3]));
    const float m_new = max(m_cur, blk_max);
    const float alpha = (m_cur == -INFINITY) ? 0.0f : exp(m_cur - m_new);
    const float pv = (k < p.n_patches) ? exp(scores[tid] - m_new) : 0.0f;
    scores[tid] = pv;
    float ws = simd_sum(pv);
    if (lane == 0u) red[warp] = ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float blk_sum = red[0] + red[1] + red[2] + red[3];

    if (int(tid) < p.head_dim) {
      o_val *= alpha;
      const int kend = min(128, p.n_patches - k0);
      for (int j = 0; j < kend; ++j) {
        device const uint16_t* v_ptr = qkv + size_t(k0 + j) * size_t(p.ld_qkv) + size_t(2 * dim + h * p.head_dim);
        o_val = fma(scores[j], bf16_to_f32(v_ptr[tid]), o_val);
      }
    }
    l_cur = l_cur * alpha + blk_sum;
    m_cur = m_new;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (int(tid) < p.head_dim) {
    out[size_t(q_pos) * size_t(p.ld_out) + size_t(h * p.head_dim) + size_t(tid)] = f32_to_bf16(o_val / l_cur);
  }
}
)msl";

}  // namespace

std::pair<int, int> qwen_vision_grid(uint32_t width, uint32_t height, int max_image_tokens) {
  constexpr int kFactor = 32;
  const double min_px = 65536.0;
  const double max_px = static_cast<double>(std::max(64, max_image_tokens)) * kFactor * kFactor;
  double w = std::max(1.0, static_cast<double>(width));
  double h = std::max(1.0, static_cast<double>(height));
  int h_bar = std::max(kFactor, static_cast<int>(std::llround(h / kFactor)) * kFactor);
  int w_bar = std::max(kFactor, static_cast<int>(std::llround(w / kFactor)) * kFactor);
  if (static_cast<double>(h_bar) * w_bar > max_px) {
    const double beta = std::sqrt((h * w) / max_px);
    h_bar = std::max(kFactor, static_cast<int>(std::floor(h / beta / kFactor)) * kFactor);
    w_bar = std::max(kFactor, static_cast<int>(std::floor(w / beta / kFactor)) * kFactor);
  } else if (static_cast<double>(h_bar) * w_bar < min_px) {
    const double beta = std::sqrt(min_px / (h * w));
    h_bar = std::max(kFactor, static_cast<int>(std::ceil(h * beta / kFactor)) * kFactor);
    w_bar = std::max(kFactor, static_cast<int>(std::ceil(w * beta / kFactor)) * kFactor);
  }
  return {h_bar / 16, w_bar / 16};
}

struct QwenVisionEncoder::Impl {
  static constexpr int kDepth = 27;
  static constexpr int kHidden = 1152;
  static constexpr int kHeads = 16;
  static constexpr int kHeadDim = 72;
  static constexpr int kMlp = 4304;
  static constexpr int kMlpPad = 4352;
  static constexpr int kPatchDim = 1536;
  static constexpr int kMergeIn = 4608;
  static constexpr int kPosGrid = 48;
  int out_dim = 5120;

  backend::Device* dev = nullptr;
  std::unique_ptr<backend::Stream> stream;
  int max_tokens = 1024;
  int max_patches = 4096;

  backend::Buffer weights;
  const uint16_t* patch_w = nullptr;
  const uint16_t* patch_b = nullptr;
  const uint16_t* merger_norm_w = nullptr;
  const uint16_t* merger_norm_b = nullptr;
  const uint16_t* merger_fc1_w = nullptr;
  const uint16_t* merger_fc1_b = nullptr;
  const uint16_t* merger_fc2_w = nullptr;
  const uint16_t* merger_fc2_b = nullptr;

  struct BlockW {
    const uint16_t *norm1_w, *norm1_b, *qkv_w, *qkv_b, *proj_w, *proj_b;
    const uint16_t *norm2_w, *norm2_b, *fc1_w, *fc1_b, *fc2_w, *fc2_b;
  };
  BlockW blocks[kDepth];
  std::vector<float> pos_embed_host;

  backend::Buffer d_patches, d_pos, d_cos, d_sin;
  backend::Buffer d_x, d_h, d_qkv, d_att, d_mlp, d_merge_mid, d_out;
};

QwenVisionEncoder::QwenVisionEncoder(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
QwenVisionEncoder::~QwenVisionEncoder() = default;
int QwenVisionEncoder::out_dim() const { return impl_->out_dim; }
int QwenVisionEncoder::max_image_tokens() const { return impl_->max_tokens; }

Result<std::unique_ptr<QwenVisionEncoder>> QwenVisionEncoder::create(backend::Device& device,
                                                                     const weights::TensorList& tensors,
                                                                     int max_image_tokens) {
  auto impl = std::make_unique<Impl>();
  impl->dev = &device;
  impl->max_tokens = std::max(64, max_image_tokens);
  impl->max_patches = impl->max_tokens * 4;
  TS_ASSIGN_OR_RETURN(impl->stream, device.create_stream());

  auto find = [&](const std::string& name) -> Result<const weights::StTensor*> {
    const weights::StTensor* t = tensors.find(name);
    if (!t || !t->data) return not_found("vision: missing tensor '%s'", name.c_str());
    return t;
  };

  TS_ASSIGN_OR_RETURN(const weights::StTensor* pe, find("model.visual.pos_embed.weight"));
  const size_t want_pe = static_cast<size_t>(Impl::kPosGrid) * Impl::kPosGrid * Impl::kHidden;
  if (pe->nbytes != want_pe * 2)
    return unimplemented("vision: pos_embed has %llu bytes, expected %zu",
                         static_cast<unsigned long long>(pe->nbytes), want_pe * 2);
  impl->pos_embed_host.resize(want_pe);
  for (size_t i = 0; i < impl->pos_embed_host.size(); ++i) {
    uint16_t u = 0;
    std::memcpy(&u, pe->data + 2 * i, 2);
    const uint32_t w = static_cast<uint32_t>(u) << 16;
    std::memcpy(&impl->pos_embed_host[i], &w, 4);
  }

  std::vector<uint8_t> staging;
  auto align256 = [](size_t n) { return (n + 255) / 256 * 256; };
  auto append_raw = [&](const weights::StTensor* t) -> size_t {
    const size_t off = align256(staging.size());
    staging.resize(off + static_cast<size_t>(t->nbytes), 0);
    std::memcpy(staging.data() + off, t->data, static_cast<size_t>(t->nbytes));
    return off;
  };
  auto append_padded_fc2 = [&](const weights::StTensor* t) -> size_t {
    const size_t off = align256(staging.size());
    const size_t rows = Impl::kHidden;
    const size_t src_rb = Impl::kMlp * 2;
    const size_t dst_rb = Impl::kMlpPad * 2;
    staging.resize(off + rows * dst_rb, 0);
    for (size_t r = 0; r < rows; ++r) {
      std::memcpy(staging.data() + off + r * dst_rb, t->data + r * src_rb, src_rb);
    }
    return off;
  };

  struct Offsets {
    size_t patch_w, patch_b, merger_norm_w, merger_norm_b, merger_fc1_w, merger_fc1_b, merger_fc2_w, merger_fc2_b;
    struct B {
      size_t norm1_w, norm1_b, qkv_w, qkv_b, proj_w, proj_b, norm2_w, norm2_b, fc1_w, fc1_b, fc2_w, fc2_b;
    } b[Impl::kDepth];
  } off{};

  TS_ASSIGN_OR_RETURN(const weights::StTensor* pw, find("model.visual.patch_embed.proj.weight"));
  TS_ASSIGN_OR_RETURN(const weights::StTensor* pb, find("model.visual.patch_embed.proj.bias"));
  TS_ASSIGN_OR_RETURN(const weights::StTensor* mnw, find("model.visual.merger.norm.weight"));
  TS_ASSIGN_OR_RETURN(const weights::StTensor* mnb, find("model.visual.merger.norm.bias"));
  TS_ASSIGN_OR_RETURN(const weights::StTensor* m1w, find("model.visual.merger.linear_fc1.weight"));
  TS_ASSIGN_OR_RETURN(const weights::StTensor* m1b, find("model.visual.merger.linear_fc1.bias"));
  TS_ASSIGN_OR_RETURN(const weights::StTensor* m2w, find("model.visual.merger.linear_fc2.weight"));
  TS_ASSIGN_OR_RETURN(const weights::StTensor* m2b, find("model.visual.merger.linear_fc2.bias"));
  if (m2w->shape.size() != 2 || m2w->shape[0] < 64 || (m2w->shape[0] % 64) != 0)
    return unimplemented("vision: merger output width %llu must be a positive multiple of 64",
                         m2w->shape.empty() ? 0ull : static_cast<unsigned long long>(m2w->shape[0]));
  impl->out_dim = static_cast<int>(m2w->shape[0]);
  off.patch_w = append_raw(pw);
  off.patch_b = append_raw(pb);
  off.merger_norm_w = append_raw(mnw);
  off.merger_norm_b = append_raw(mnb);
  off.merger_fc1_w = append_raw(m1w);
  off.merger_fc1_b = append_raw(m1b);
  off.merger_fc2_w = append_raw(m2w);
  off.merger_fc2_b = append_raw(m2b);

  for (int l = 0; l < Impl::kDepth; ++l) {
    const std::string p = "model.visual.blocks." + std::to_string(l) + ".";
    auto get = [&](const char* suf) { return find(p + suf); };
    TS_ASSIGN_OR_RETURN(auto n1w, get("norm1.weight"));
    TS_ASSIGN_OR_RETURN(auto n1b, get("norm1.bias"));
    TS_ASSIGN_OR_RETURN(auto qw, get("attn.qkv.weight"));
    TS_ASSIGN_OR_RETURN(auto qb, get("attn.qkv.bias"));
    TS_ASSIGN_OR_RETURN(auto prw, get("attn.proj.weight"));
    TS_ASSIGN_OR_RETURN(auto prb, get("attn.proj.bias"));
    TS_ASSIGN_OR_RETURN(auto n2w, get("norm2.weight"));
    TS_ASSIGN_OR_RETURN(auto n2b, get("norm2.bias"));
    TS_ASSIGN_OR_RETURN(auto f1w, get("mlp.linear_fc1.weight"));
    TS_ASSIGN_OR_RETURN(auto f1b, get("mlp.linear_fc1.bias"));
    TS_ASSIGN_OR_RETURN(auto f2w, get("mlp.linear_fc2.weight"));
    TS_ASSIGN_OR_RETURN(auto f2b, get("mlp.linear_fc2.bias"));
    off.b[l].norm1_w = append_raw(n1w);
    off.b[l].norm1_b = append_raw(n1b);
    off.b[l].qkv_w = append_raw(qw);
    off.b[l].qkv_b = append_raw(qb);
    off.b[l].proj_w = append_raw(prw);
    off.b[l].proj_b = append_raw(prb);
    off.b[l].norm2_w = append_raw(n2w);
    off.b[l].norm2_b = append_raw(n2b);
    off.b[l].fc1_w = append_raw(f1w);
    off.b[l].fc1_b = append_raw(f1b);
    off.b[l].fc2_w = append_padded_fc2(f2w);
    off.b[l].fc2_b = append_raw(f2b);
  }

  TS_ASSIGN_OR_RETURN(impl->weights, device.alloc(staging.size()));
  TS_RETURN_IF_ERROR(device.copy_to_device(impl->weights, 0, staging.data(), staging.size()));
  const uint8_t* base = impl->weights.as<uint8_t>();
  auto ptr = [&](size_t o) { return reinterpret_cast<const uint16_t*>(base + o); };
  impl->patch_w = ptr(off.patch_w);
  impl->patch_b = ptr(off.patch_b);
  impl->merger_norm_w = ptr(off.merger_norm_w);
  impl->merger_norm_b = ptr(off.merger_norm_b);
  impl->merger_fc1_w = ptr(off.merger_fc1_w);
  impl->merger_fc1_b = ptr(off.merger_fc1_b);
  impl->merger_fc2_w = ptr(off.merger_fc2_w);
  impl->merger_fc2_b = ptr(off.merger_fc2_b);
  for (int l = 0; l < Impl::kDepth; ++l) {
    impl->blocks[l] = {ptr(off.b[l].norm1_w), ptr(off.b[l].norm1_b), ptr(off.b[l].qkv_w),  ptr(off.b[l].qkv_b),
                       ptr(off.b[l].proj_w),  ptr(off.b[l].proj_b),  ptr(off.b[l].norm2_w), ptr(off.b[l].norm2_b),
                       ptr(off.b[l].fc1_w),   ptr(off.b[l].fc1_b),   ptr(off.b[l].fc2_w),   ptr(off.b[l].fc2_b)};
  }

  const size_t P = static_cast<size_t>(impl->max_patches);
  const size_t M = static_cast<size_t>(impl->max_tokens);
  TS_ASSIGN_OR_RETURN(impl->d_patches, device.alloc(P * Impl::kPatchDim * 2));
  TS_ASSIGN_OR_RETURN(impl->d_pos, device.alloc(P * Impl::kHidden * 2));
  TS_ASSIGN_OR_RETURN(impl->d_cos, device.alloc(P * (Impl::kHeadDim / 2) * 4));
  TS_ASSIGN_OR_RETURN(impl->d_sin, device.alloc(P * (Impl::kHeadDim / 2) * 4));
  TS_ASSIGN_OR_RETURN(impl->d_x, device.alloc(P * Impl::kHidden * 2));
  TS_ASSIGN_OR_RETURN(impl->d_h, device.alloc(P * Impl::kHidden * 2));
  TS_ASSIGN_OR_RETURN(impl->d_qkv, device.alloc(P * 3 * Impl::kHidden * 2));
  TS_ASSIGN_OR_RETURN(impl->d_att, device.alloc(P * Impl::kHidden * 2));
  TS_ASSIGN_OR_RETURN(impl->d_mlp, device.alloc(P * Impl::kMlpPad * 2));
  TS_RETURN_IF_ERROR(device.fill_bytes_async(impl->d_mlp, 0, 0, P * Impl::kMlpPad * 2, *impl->stream));
  TS_ASSIGN_OR_RETURN(impl->d_merge_mid, device.alloc(M * Impl::kMergeIn * 2));
  TS_ASSIGN_OR_RETURN(impl->d_out, device.alloc(M * static_cast<size_t>(impl->out_dim) * 2));
  TS_RETURN_IF_ERROR(impl->stream->synchronize());
  return std::unique_ptr<QwenVisionEncoder>(new QwenVisionEncoder(std::move(impl)));
}

Status QwenVisionEncoder::encode(const vision::Image& img, std::vector<uint16_t>* rows, int* merged_h, int* merged_w) {
  if (img.width == 0 || img.height == 0 || img.rgb.size() < static_cast<size_t>(img.width) * img.height * 3)
    return invalid_argument("vision: empty or invalid image");
  const auto [gh, gw] = qwen_vision_grid(img.width, img.height, impl_->max_tokens);
  const int mh = gh / 2, mw = gw / 2;
  const int n_lm = mh * mw;
  const int n_p = gh * gw;
  if (n_lm > impl_->max_tokens)
    return resource_exhausted("vision: image needs %d tokens (max %d)", n_lm, impl_->max_tokens);

  const int H = gh * 16, W = gw * 16;
  std::vector<float> resized(static_cast<size_t>(H) * W * 3);
  const double sy = static_cast<double>(img.height) / static_cast<double>(H);
  const double sx = static_cast<double>(img.width) / static_cast<double>(W);
  for (int y = 0; y < H; ++y) {
    const double fy = std::clamp((y + 0.5) * sy - 0.5, 0.0, static_cast<double>(img.height - 1));
    const int y0 = static_cast<int>(std::floor(fy)), y1 = std::min(y0 + 1, static_cast<int>(img.height - 1));
    const float wy = static_cast<float>(fy - y0);
    for (int x = 0; x < W; ++x) {
      const double fx = std::clamp((x + 0.5) * sx - 0.5, 0.0, static_cast<double>(img.width - 1));
      const int x0 = static_cast<int>(std::floor(fx)), x1 = std::min(x0 + 1, static_cast<int>(img.width - 1));
      const float wx = static_cast<float>(fx - x0);
      for (int c = 0; c < 3; ++c) {
        const float v00 = img.rgb[(static_cast<size_t>(y0) * img.width + x0) * 3 + c];
        const float v01 = img.rgb[(static_cast<size_t>(y0) * img.width + x1) * 3 + c];
        const float v10 = img.rgb[(static_cast<size_t>(y1) * img.width + x0) * 3 + c];
        const float v11 = img.rgb[(static_cast<size_t>(y1) * img.width + x1) * 3 + c];
        const float v = (1.0f - wy) * ((1.0f - wx) * v00 + wx * v01) + wy * ((1.0f - wx) * v10 + wx * v11);
        resized[(static_cast<size_t>(y) * W + x) * 3 + c] = (v / 255.0f - 0.5f) / 0.5f;
      }
    }
  }

  auto f32_to_bf16 = [](float f) -> uint16_t {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
  };

  std::vector<uint16_t> h_patches(static_cast<size_t>(n_p) * Impl::kPatchDim);
  std::vector<uint16_t> h_pos(static_cast<size_t>(n_p) * Impl::kHidden);
  constexpr int kHalf = Impl::kHeadDim / 2;
  constexpr int kAxisPairs = kHalf / 2;
  std::vector<float> inv_freq(kAxisPairs);
  for (int i = 0; i < kAxisPairs; ++i)
    inv_freq[static_cast<size_t>(i)] = static_cast<float>(std::pow(10000.0, -2.0 * i / static_cast<double>(kHalf)));
  std::vector<float> h_cos(static_cast<size_t>(n_p) * kHalf), h_sin(static_cast<size_t>(n_p) * kHalf);

  int pidx = 0;
  for (int bh = 0; bh < mh; ++bh) {
    for (int bw = 0; bw < mw; ++bw) {
      for (int sh = 0; sh < 2; ++sh) {
        for (int sw = 0; sw < 2; ++sw) {
          const int pr = bh * 2 + sh;
          const int pc = bw * 2 + sw;
          uint16_t* dst_p = h_patches.data() + static_cast<size_t>(pidx) * Impl::kPatchDim;
          for (int c = 0; c < 3; ++c) {
            for (int t = 0; t < 2; ++t) {
              for (int dy = 0; dy < 16; ++dy) {
                for (int dx = 0; dx < 16; ++dx) {
                  const float val = resized[(static_cast<size_t>(pr * 16 + dy) * W + (pc * 16 + dx)) * 3 + c];
                  dst_p[((c * 2 + t) * 16 + dy) * 16 + dx] = f32_to_bf16(val);
                }
              }
            }
          }
          const double gy = gh > 1 ? static_cast<double>(pr) * (Impl::kPosGrid - 1) / (gh - 1) : 0.0;
          const double gx = gw > 1 ? static_cast<double>(pc) * (Impl::kPosGrid - 1) / (gw - 1) : 0.0;
          const int gy0 = static_cast<int>(std::floor(gy)), gy1 = std::min(gy0 + 1, Impl::kPosGrid - 1);
          const int gx0 = static_cast<int>(std::floor(gx)), gx1 = std::min(gx0 + 1, Impl::kPosGrid - 1);
          const float wy = static_cast<float>(gy - gy0), wx = static_cast<float>(gx - gx0);
          const float* p00 = impl_->pos_embed_host.data() + (gy0 * Impl::kPosGrid + gx0) * Impl::kHidden;
          const float* p01 = impl_->pos_embed_host.data() + (gy0 * Impl::kPosGrid + gx1) * Impl::kHidden;
          const float* p10 = impl_->pos_embed_host.data() + (gy1 * Impl::kPosGrid + gx0) * Impl::kHidden;
          const float* p11 = impl_->pos_embed_host.data() + (gy1 * Impl::kPosGrid + gx1) * Impl::kHidden;
          uint16_t* dst_pos = h_pos.data() + static_cast<size_t>(pidx) * Impl::kHidden;
          for (int d = 0; d < Impl::kHidden; ++d) {
            const float v = (1.0f - wy) * ((1.0f - wx) * p00[d] + wx * p01[d]) + wy * ((1.0f - wx) * p10[d] + wx * p11[d]);
            dst_pos[d] = f32_to_bf16(v);
          }
          for (int i = 0; i < kAxisPairs; ++i) {
            const float ah = static_cast<float>(pr) * inv_freq[static_cast<size_t>(i)];
            const float aw = static_cast<float>(pc) * inv_freq[static_cast<size_t>(i)];
            h_cos[static_cast<size_t>(pidx) * kHalf + i] = std::cos(ah);
            h_sin[static_cast<size_t>(pidx) * kHalf + i] = std::sin(ah);
            h_cos[static_cast<size_t>(pidx) * kHalf + kAxisPairs + i] = std::cos(aw);
            h_sin[static_cast<size_t>(pidx) * kHalf + kAxisPairs + i] = std::sin(aw);
          }
          ++pidx;
        }
      }
    }
  }

  backend::Stream& s = *impl_->stream;
  TS_RETURN_IF_ERROR(impl_->dev->copy_to_device_async(impl_->d_patches, 0, h_patches.data(), h_patches.size() * 2, s));
  TS_RETURN_IF_ERROR(impl_->dev->copy_to_device_async(impl_->d_pos, 0, h_pos.data(), h_pos.size() * 2, s));
  TS_RETURN_IF_ERROR(impl_->dev->copy_to_device_async(impl_->d_cos, 0, h_cos.data(), h_cos.size() * 4, s));
  TS_RETURN_IF_ERROR(impl_->dev->copy_to_device_async(impl_->d_sin, 0, h_sin.data(), h_sin.size() * 4, s));

  auto run_gemm = [&](const uint16_t* w, int n, int k, const uint16_t* x, int ldx, uint16_t* y, int ldy, int m) {
    GemmBf16Args g;
    g.w = w; g.n = n; g.k = k; g.x = x; g.ldx = ldx; g.m = m;
    g.y = y; g.y_type = kernels::dense::DType::kBF16; g.ldy = ldy;
    return gemm_bf16(s, g);
  };
  auto run_bias = [&](uint16_t* y, int ldy, const uint16_t* bias, const uint16_t* add, int ld_add, int m, int w, int act) {
    struct { int32_t ldy, ld_add, rows, width, act_mode, has_add; } p{ldy, ld_add, m, w, act, add ? 1 : 0};
    mtl::BufferArg bufs[3] = {{0, y}, {1, bias}, {2, add ? static_cast<const void*>(add) : static_cast<const void*>(y)}};
    mtl::BytesArg bytes[1] = {{3, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kVisionLib; d.msl_source = kVisionMsl; d.kernel_name = "vit_bias_act_k";
    d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(w), 256);
    d.grid[1] = static_cast<uint32_t>(m); d.tg[0] = 256;
    d.bufs = bufs; d.num_bufs = 3; d.bytes = bytes; d.num_bytes = 1;
    return mtl::dispatch(s, d);
  };
  auto run_ln = [&](const uint16_t* x, int ldx, const uint16_t* w, const uint16_t* b, uint16_t* y, int ldy, int m, int width) {
    struct { int32_t ldx, ldy, rows, width; float eps; } p{ldx, ldy, m, width, 1e-6f};
    mtl::BufferArg bufs[4] = {{0, x}, {1, w}, {2, b}, {3, y}};
    mtl::BytesArg bytes[1] = {{4, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kVisionLib; d.msl_source = kVisionMsl; d.kernel_name = "vit_layernorm_bf16_k";
    d.grid[0] = static_cast<uint32_t>(m); d.tg[0] = 256;
    d.bufs = bufs; d.num_bufs = 4; d.bytes = bytes; d.num_bytes = 1;
    return mtl::dispatch(s, d);
  };

  TS_RETURN_IF_ERROR(run_gemm(impl_->patch_w, Impl::kHidden, Impl::kPatchDim, impl_->d_patches.as<uint16_t>(), Impl::kPatchDim,
                              impl_->d_x.as<uint16_t>(), Impl::kHidden, n_p));
  TS_RETURN_IF_ERROR(run_bias(impl_->d_x.as<uint16_t>(), Impl::kHidden, impl_->patch_b, impl_->d_pos.as<uint16_t>(),
                              Impl::kHidden, n_p, Impl::kHidden, 0));

  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(Impl::kHeadDim));
  const uint32_t rope_bx = backend::div_up<uint32_t>(static_cast<uint32_t>(2 * Impl::kHeads * (Impl::kHeadDim / 2)), 256);
  for (int l = 0; l < Impl::kDepth; ++l) {
    const auto& b = impl_->blocks[l];
    TS_RETURN_IF_ERROR(run_ln(impl_->d_x.as<uint16_t>(), Impl::kHidden, b.norm1_w, b.norm1_b, impl_->d_h.as<uint16_t>(),
                              Impl::kHidden, n_p, Impl::kHidden));
    TS_RETURN_IF_ERROR(run_gemm(b.qkv_w, 3 * Impl::kHidden, Impl::kHidden, impl_->d_h.as<uint16_t>(), Impl::kHidden,
                                impl_->d_qkv.as<uint16_t>(), 3 * Impl::kHidden, n_p));
    TS_RETURN_IF_ERROR(run_bias(impl_->d_qkv.as<uint16_t>(), 3 * Impl::kHidden, b.qkv_b, nullptr, 0, n_p, 3 * Impl::kHidden, 0));
    {
      struct { int32_t ld_qkv, n_patches, heads, head_dim; } p{3 * Impl::kHidden, n_p, Impl::kHeads, Impl::kHeadDim};
      mtl::BufferArg bufs[3] = {{0, impl_->d_qkv.data()}, {1, impl_->d_cos.data()}, {2, impl_->d_sin.data()}};
      mtl::BytesArg bytes[1] = {{3, &p, sizeof(p)}};
      mtl::Dispatch d;
      d.library_name = kVisionLib; d.msl_source = kVisionMsl; d.kernel_name = "vit_rope_2d_k";
      d.grid[0] = rope_bx; d.grid[1] = static_cast<uint32_t>(n_p); d.tg[0] = 256;
      d.bufs = bufs; d.num_bufs = 3; d.bytes = bytes; d.num_bytes = 1;
      TS_RETURN_IF_ERROR(mtl::dispatch(s, d));
    }
    {
      struct { int32_t ld_qkv, ld_out, n_patches, heads, head_dim; float scale; } p{
          3 * Impl::kHidden, Impl::kHidden, n_p, Impl::kHeads, Impl::kHeadDim, attn_scale};
      mtl::BufferArg bufs[2] = {{0, impl_->d_qkv.data()}, {1, impl_->d_att.data()}};
      mtl::BytesArg bytes[1] = {{2, &p, sizeof(p)}};
      mtl::Dispatch d;
      d.library_name = kVisionLib; d.msl_source = kVisionMsl; d.kernel_name = "vit_attn_k";
      d.grid[0] = static_cast<uint32_t>(n_p); d.grid[1] = static_cast<uint32_t>(Impl::kHeads); d.tg[0] = 128;
      d.bufs = bufs; d.num_bufs = 2; d.bytes = bytes; d.num_bytes = 1;
      TS_RETURN_IF_ERROR(mtl::dispatch(s, d));
    }
    TS_RETURN_IF_ERROR(run_gemm(b.proj_w, Impl::kHidden, Impl::kHidden, impl_->d_att.as<uint16_t>(), Impl::kHidden,
                                impl_->d_h.as<uint16_t>(), Impl::kHidden, n_p));
    TS_RETURN_IF_ERROR(run_bias(impl_->d_h.as<uint16_t>(), Impl::kHidden, b.proj_b, impl_->d_x.as<uint16_t>(), Impl::kHidden,
                                n_p, Impl::kHidden, 0));
    TS_RETURN_IF_ERROR(impl_->dev->copy_device_async(impl_->d_x, 0, impl_->d_h, 0, static_cast<size_t>(n_p) * Impl::kHidden * 2, s));

    TS_RETURN_IF_ERROR(run_ln(impl_->d_x.as<uint16_t>(), Impl::kHidden, b.norm2_w, b.norm2_b, impl_->d_h.as<uint16_t>(),
                              Impl::kHidden, n_p, Impl::kHidden));
    TS_RETURN_IF_ERROR(run_gemm(b.fc1_w, Impl::kMlp, Impl::kHidden, impl_->d_h.as<uint16_t>(), Impl::kHidden,
                                impl_->d_mlp.as<uint16_t>(), Impl::kMlpPad, n_p));
    TS_RETURN_IF_ERROR(run_bias(impl_->d_mlp.as<uint16_t>(), Impl::kMlpPad, b.fc1_b, nullptr, 0, n_p, Impl::kMlp, 1));
    TS_RETURN_IF_ERROR(run_gemm(b.fc2_w, Impl::kHidden, Impl::kMlpPad, impl_->d_mlp.as<uint16_t>(), Impl::kMlpPad,
                                impl_->d_h.as<uint16_t>(), Impl::kHidden, n_p));
    TS_RETURN_IF_ERROR(run_bias(impl_->d_h.as<uint16_t>(), Impl::kHidden, b.fc2_b, impl_->d_x.as<uint16_t>(), Impl::kHidden,
                                n_p, Impl::kHidden, 0));
    TS_RETURN_IF_ERROR(impl_->dev->copy_device_async(impl_->d_x, 0, impl_->d_h, 0, static_cast<size_t>(n_p) * Impl::kHidden * 2, s));
  }

  TS_RETURN_IF_ERROR(run_ln(impl_->d_x.as<uint16_t>(), Impl::kHidden, impl_->merger_norm_w, impl_->merger_norm_b,
                            impl_->d_h.as<uint16_t>(), Impl::kHidden, n_p, Impl::kHidden));
  TS_RETURN_IF_ERROR(run_gemm(impl_->merger_fc1_w, Impl::kMergeIn, Impl::kMergeIn, impl_->d_h.as<uint16_t>(), Impl::kMergeIn,
                              impl_->d_merge_mid.as<uint16_t>(), Impl::kMergeIn, n_lm));
  TS_RETURN_IF_ERROR(run_bias(impl_->d_merge_mid.as<uint16_t>(), Impl::kMergeIn, impl_->merger_fc1_b, nullptr, 0, n_lm,
                              Impl::kMergeIn, 2));
  const int out_dim = impl_->out_dim;
  TS_RETURN_IF_ERROR(run_gemm(impl_->merger_fc2_w, out_dim, Impl::kMergeIn, impl_->d_merge_mid.as<uint16_t>(),
                              Impl::kMergeIn, impl_->d_out.as<uint16_t>(), out_dim, n_lm));
  TS_RETURN_IF_ERROR(run_bias(impl_->d_out.as<uint16_t>(), out_dim, impl_->merger_fc2_b, nullptr, 0, n_lm, out_dim, 0));

  const size_t base_out = rows->size();
  rows->resize(base_out + static_cast<size_t>(n_lm) * out_dim);
  TS_RETURN_IF_ERROR(impl_->dev->copy_to_host_async(rows->data() + base_out, impl_->d_out, 0,
                                                    static_cast<size_t>(n_lm) * out_dim * 2, s));
  TS_RETURN_IF_ERROR(s.synchronize());
  if (merged_h) *merged_h = mh;
  if (merged_w) *merged_w = mw;
  return Status::ok();
}

struct Gemma4VisionEncoder::Impl {};
Gemma4VisionEncoder::Gemma4VisionEncoder(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Gemma4VisionEncoder::~Gemma4VisionEncoder() = default;
Result<std::unique_ptr<Gemma4VisionEncoder>> Gemma4VisionEncoder::create(backend::Device&, const weights::TensorList&, int) {
  return unimplemented("metal: Gemma4VisionEncoder not yet implemented");
}
int Gemma4VisionEncoder::out_dim() const { return 0; }
int Gemma4VisionEncoder::max_soft_tokens() const { return 0; }
Status Gemma4VisionEncoder::encode(const vision::Image&, std::vector<uint16_t>*, int*, int*) {
  return unimplemented("metal: Gemma4VisionEncoder not yet implemented");
}

}  // namespace blocks
}  // namespace ts
