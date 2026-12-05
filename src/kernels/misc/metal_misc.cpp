// Apple Metal implementation of ts::kernels::misc (misc.h + blocks/inkling2/layout.h).
#include "kernels/misc/misc.h"

#include <algorithm>
#include <cstring>

#include "backend/metal/metal_backend.h"
#include "kernels/dense/dense.h"

namespace ts {
namespace kernels {
namespace misc {
namespace {

namespace mtl = ts::backend::metal;
using namespace model;

constexpr const char* kMiscMsl = R"msl(
#include <metal_stdlib>
using namespace metal;

constant int kHidden = 2304;
constant int kVocab = 200058;
constant int kLogitsLd = 200064;
constant float kRmsEps = 1e-6f;
constant float kDepthScale = 0.020833333333333332f;  // 1 / sqrt(2304) = 1 / 48
constant float kLogitCap = 30.0f;
constant float kStaticConvDiv = 2.23606797749979f;   // sqrt(5)
constant int kGateRank = 64;
constant int kConvFrames = 4;
constant int kConvWidth = 6656;
constant int kConvSlots = 48;
constant int kMaxDepthSources = 5;
constant uint32_t kErrBadToken = 1u;

inline float bf16_to_f32(uint16_t b) { return as_type<float>(uint32_t(b) << 16); }
inline uint16_t f32_to_bf16(float f) {
  uint32_t u = as_type<uint32_t>(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x40u);
  return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
inline float round_bf16(float f) { return bf16_to_f32(f32_to_bf16(f)); }
inline float rms_scale_from_sumsq(float ss) { return 1.0f / sqrt(ss / float(kHidden) + kRmsEps); }

// 256 threads per row (8 SIMD groups), 9 channels per thread: c = tid + 256 * i
template <int N>
inline void block_sum_n(thread float* v, threadgroup float* red, uint tid) {
  const uint lane = tid & 31u;
  const uint warp = tid >> 5;
  for (int i = 0; i < N; ++i) v[i] = simd_sum(v[i]);
  if (lane == 0) {
    for (int i = 0; i < N; ++i) red[warp * N + i] = v[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = 0; i < N; ++i) {
    float s = red[i];
    for (int w = 1; w < 8; ++w) s += red[w * N + i];
    v[i] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline void load_bf16_row(device const uint16_t* row, thread float* x, uint tid) {
  for (int i = 0; i < 9; ++i) x[i] = bf16_to_f32(row[tid + 256u * uint(i)]);
}
inline void load_f32_row(device const float* row, thread float* x, uint tid) {
  for (int i = 0; i < 9; ++i) x[i] = row[tid + 256u * uint(i)];
}
inline void store_f32_row(device float* row, thread const float* x, uint tid) {
  for (int i = 0; i < 9; ++i) row[tid + 256u * uint(i)] = x[i];
}
inline void norm_store_bf16(thread const float* x, device const float* w, device uint16_t* out,
                            threadgroup float* red, uint tid) {
  float ss[1] = {0.0f};
  for (int i = 0; i < 9; ++i) ss[0] = fma(x[i], x[i], ss[0]);
  block_sum_n<1>(ss, red, tid);
  const float r = rms_scale_from_sumsq(ss[0]);
  for (int i = 0; i < 9; ++i) {
    const uint c = tid + 256u * uint(i);
    out[c] = f32_to_bf16(w[c] * (x[i] * r));
  }
}

template <int MAXS>
inline void depth_norm_sources(int ns, thread float (*s)[9], threadgroup float* red, uint tid) {
  float ss[MAXS];
  for (int j = 0; j < MAXS; ++j) {
    ss[j] = 0.0f;
    if (j < ns) {
      for (int i = 0; i < 9; ++i) ss[j] = fma(s[j][i], s[j][i], ss[j]);
    }
  }
  block_sum_n<MAXS>(ss, red, tid);
  for (int j = 0; j < MAXS; ++j) {
    if (j < ns) {
      const float r = rms_scale_from_sumsq(ss[j]);
      for (int i = 0; i < 9; ++i) s[j][i] *= r;
    }
  }
}

template <int MAXS>
inline void depth_read_one(int ns, thread const float (*s)[9], device const float* q, thread float* out,
                           threadgroup float* red, uint tid) {
  float d[MAXS];
  for (int j = 0; j < MAXS; ++j) d[j] = 0.0f;
  for (int i = 0; i < 9; ++i) {
    const float qv = q[int(tid) + 256 * i];
    for (int j = 0; j < MAXS; ++j) {
      if (j < ns) d[j] = fma(qv, s[j][i], d[j]);
    }
  }
  block_sum_n<MAXS>(d, red, tid);
  float e[MAXS];
  float mx = -INFINITY;
  for (int j = 0; j < MAXS; ++j) {
    e[j] = d[j] * kDepthScale;
    if (j < ns) mx = max(mx, e[j]);
  }
  float sum = 0.0f;
  for (int j = 0; j < MAXS; ++j) {
    e[j] = j < ns ? exp(e[j] - mx) : 0.0f;
    sum += e[j];
  }
  const float inv_sum = 1.0f / sum;
  for (int i = 0; i < 9; ++i) out[i] = 0.0f;
  for (int j = 0; j < MAXS; ++j) {
    if (j < ns) {
      const float a = e[j] * inv_sum;
      for (int i = 0; i < 9; ++i) out[i] = fma(a, s[j][i], out[i]);
    }
  }
}

// ---- embed ----
struct EmbedParams {
  int32_t has_image;
  int32_t has_errors;
  int32_t max_seqs;
};

kernel void misc_embed_k(device const uint16_t* table [[buffer(0)]],
                         device const float* norm [[buffer(1)]],
                         device const int32_t* tok_row [[buffer(2)]],
                         device const int32_t* row_seq [[buffer(3)]],
                         device const int32_t* ids [[buffer(4)]],
                         device const int32_t* image_row [[buffer(5)]],
                         device const uint16_t* image_features [[buffer(6)]],
                         device uint16_t* out [[buffer(7)]],
                         device atomic_uint* errors [[buffer(8)]],
                         constant EmbedParams& p [[buffer(9)]],
                         uint tid [[thread_position_in_threadgroup]],
                         uint bid [[threadgroup_position_in_grid]]) {
  threadgroup float red[8];
  const int t = int(bid);
  const int b = tok_row[t];
  if (b < 0) return;
  device uint16_t* dst = out + size_t(t) * kHidden;
  const int img = p.has_image ? image_row[t] : -1;
  if (img >= 0) {
    device const uint16_t* src = image_features + size_t(img) * kHidden;
    for (int c = int(tid); c < kHidden; c += 256) dst[c] = src[c];
    return;
  }
  const int id = ids[t];
  if (id < 0 || id >= kVocab) {
    if (tid == 0 && p.has_errors) {
      const int s = row_seq[b];
      if (s >= 0 && s < p.max_seqs) atomic_fetch_or_explicit(&errors[s], kErrBadToken, memory_order_relaxed);
    }
    for (int c = int(tid); c < kHidden; c += 256) dst[c] = 0;
    return;
  }
  float x[9];
  load_bf16_row(table + size_t(id) * kHidden, x, tid);
  norm_store_bf16(x, norm, dst, red, tid);
}

// ---- final_output ----
kernel void misc_final_k(device const uint16_t* s0 [[buffer(0)]],
                         device const uint16_t* s1 [[buffer(1)]],
                         device const uint16_t* s2 [[buffer(2)]],
                         device const uint16_t* s3 [[buffer(3)]],
                         device const uint16_t* s4 [[buffer(4)]],
                         device const float* query [[buffer(5)]],
                         device const float* norm [[buffer(6)]],
                         device const int32_t* row_seq [[buffer(7)]],
                         device const int32_t* row_logit [[buffer(8)]],
                         device uint16_t* out [[buffer(9)]],
                         uint tid [[thread_position_in_threadgroup]],
                         uint bid [[threadgroup_position_in_grid]]) {
  threadgroup float red[8 * 5];
  const int b = int(bid);
  const int t = row_logit[b];
  if (row_seq[b] < 0 || t < 0) return;
  float s[5][9];
  load_bf16_row(s0 + size_t(t) * kHidden, s[0], tid);
  load_bf16_row(s1 + size_t(t) * kHidden, s[1], tid);
  load_bf16_row(s2 + size_t(t) * kHidden, s[2], tid);
  load_bf16_row(s3 + size_t(t) * kHidden, s[3], tid);
  load_bf16_row(s4 + size_t(t) * kHidden, s[4], tid);
  float y[9];
  depth_norm_sources<5>(5, s, red, tid);
  depth_read_one<5>(5, s, query, y, red, tid);
  norm_store_bf16(y, norm, out + size_t(b) * kHidden, red, tid);
}

// ---- head_softcap ----
kernel void misc_head_softcap_k(device const uint16_t* raw [[buffer(0)]],
                                device float* logits [[buffer(1)]],
                                uint2 gid [[thread_position_in_grid]]) {
  const int i = int(gid.x);
  const size_t row = size_t(gid.y);
  if (i >= kVocab) return;
  const float v = bf16_to_f32(raw[row * kLogitsLd + size_t(i)]);
  logits[row * kLogitsLd + size_t(i)] = kLogitCap * tanh(v / kLogitCap);
}

// ---- branch_conv ----
struct ConvParams {
  int32_t max_seqs;
  int32_t slot;
  int32_t offset;
  int32_t branch;    // 0=attn, 1=mlp
  int32_t boundary;
  int32_t rows;
};

kernel void misc_branch_conv_k(device const int32_t* row_seq [[buffer(0)]],
                               device const int32_t* row_npast [[buffer(1)]],
                               device const int32_t* row_ntok [[buffer(2)]],
                               device const int32_t* row_tok0 [[buffer(3)]],
                               device uint16_t* conv [[buffer(4)]],
                               device const float* taps_buf [[buffer(5)]],
                               device const uint16_t* z [[buffer(6)]],
                               device const uint16_t* x_in [[buffer(7)]],
                               device float* h [[buffer(8)]],
                               device uint16_t* x_out [[buffer(9)]],
                               constant ConvParams& p [[buffer(10)]],
                               uint2 gid [[thread_position_in_grid]]) {
  const int c = int(gid.x);
  const int chunk = int(gid.y) / p.rows;
  const int b = int(gid.y) - chunk * p.rows;
  if (c >= kHidden || b >= p.rows) return;
  const int seq = row_seq[b];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int n = row_ntok[b];
  const int i0 = chunk * 32;
  if (i0 >= n) return;
  const int i1 = min(i0 + 32, n);
  const int t0 = row_tok0[b];
  const int p0 = row_npast[b];
  const float4 taps = *reinterpret_cast<device const float4*>(taps_buf + size_t(c) * 4);
  device uint16_t* hist = conv + (size_t(seq) * kConvSlots + size_t(p.slot)) * (kConvFrames * kConvWidth) + size_t(p.offset + c);
  auto hread = [&](int pos) -> float {
    return pos < 0 ? 0.0f : bf16_to_f32(hist[size_t(pos & (kConvFrames - 1)) * kConvWidth]);
  };
  auto zread = [&](int i) -> float {
    if (i < 0) return hread(p0 + i);
    return bf16_to_f32(z[size_t(t0 + i) * kHidden + size_t(c)]);
  };
  float z3 = zread(i0 - 3);
  float z2 = zread(i0 - 2);
  float z1 = zread(i0 - 1);
  for (int i = i0; i < i1; ++i) {
    const size_t e = size_t(t0 + i) * kHidden + size_t(c);
    const uint16_t zb = z[e];
    const float z0 = bf16_to_f32(zb);
    const float y = round_bf16((((taps.w * z3 + taps.z * z2) + taps.y * z1) + taps.x * z0 + z0) / kStaticConvDiv);
    if (p.branch == 0) {
      h[e] = p.boundary ? y : (bf16_to_f32(x_in[e]) + y);
    } else {
      x_out[e] = f32_to_bf16(h[e] + y);
    }
    if (i >= n - kConvFrames) hist[size_t((p0 + i) & (kConvFrames - 1)) * kConvWidth] = zb;
    z3 = z2; z2 = z1; z1 = z0;
  }
}

// ---- non-gated attn_input (NQ=1 or NQ=3) and mlp_read ----
struct PlainParams {
  int32_t nb;    // -1 for layer 0 (a = x_in), else 0..4 blocks + partial
  int32_t nq;    // 1 or 3
  int32_t is_mlp;
};

kernel void misc_plain_read_k(device const uint16_t* b0 [[buffer(0)]],
                              device const uint16_t* b1 [[buffer(1)]],
                              device const uint16_t* b2 [[buffer(2)]],
                              device const uint16_t* b3 [[buffer(3)]],
                              device const uint16_t* x_in [[buffer(4)]],
                              device const float* h_in [[buffer(5)]],
                              device const float* query [[buffer(6)]],
                              device const float* norm0 [[buffer(7)]],
                              device const float* norm1 [[buffer(8)]],
                              device const float* norm2 [[buffer(9)]],
                              device uint16_t* out0 [[buffer(10)]],
                              device uint16_t* out1 [[buffer(11)]],
                              device uint16_t* out2 [[buffer(12)]],
                              device const int32_t* tok_row [[buffer(13)]],
                              constant PlainParams& p [[buffer(14)]],
                              uint tid [[thread_position_in_threadgroup]],
                              uint bid [[threadgroup_position_in_grid]]) {
  threadgroup float red[8 * 3 * 5];
  const int t = int(bid);
  if (tok_row[t] < 0) return;
  const size_t row = size_t(t);
  if (p.nb < 0) {
    float a[9];
    load_bf16_row(x_in + row * kHidden, a, tid);
    norm_store_bf16(a, norm0, out0 + row * kHidden, red, tid);
    return;
  }
  float s[5][9];
  for (int j = 0; j < 5; ++j) {
    if (j < p.nb) {
      device const uint16_t* ptr = (j == 0) ? b0 : ((j == 1) ? b1 : ((j == 2) ? b2 : b3));
      load_bf16_row(ptr + row * kHidden, s[j], tid);
    } else if (j == p.nb) {
      if (p.is_mlp) load_f32_row(h_in + row * kHidden, s[j], tid);
      else load_bf16_row(x_in + row * kHidden, s[j], tid);
    } else {
      for (int i = 0; i < 9; ++i) s[j][i] = 0.0f;
    }
  }
  const int ns = p.nb + 1;
  depth_norm_sources<5>(ns, s, red, tid);
  float a[9];
  for (int r = 0; r < p.nq; ++r) {
    depth_read_one<5>(ns, s, query + size_t(r) * kHidden, a, red, tid);
    device const float* nw = (r == 0) ? norm0 : ((r == 1) ? norm1 : norm2);
    device uint16_t* dst = (r == 0) ? out0 : ((r == 1) ? out1 : out2);
    norm_store_bf16(a, nw, dst + row * kHidden, red, tid);
  }
}

// ---- gated visits: 3 clean sequential stages (zero spin-waits, deadlock-free) ----
struct GateParams {
  int32_t nb;
  int32_t side;   // 0=attn_local (R=3, NQ=1), 1=attn_global (R=3, NQ=3), 2=mlp (R=1, NQ=1)
  int32_t tokens;
  int32_t cap;
};

// Stage 1 (fused): bid.y == 0 -> depth reader, bid.y == 1 -> msg reader (attention side only, runs in parallel!).
kernel void misc_gate_readers_k(device const uint16_t* b0 [[buffer(0)]],
                                device const uint16_t* b1 [[buffer(1)]],
                                device const uint16_t* b2 [[buffer(2)]],
                                device const uint16_t* b3 [[buffer(3)]],
                                device const uint16_t* x_in [[buffer(4)]],
                                device const float* h_in [[buffer(5)]],
                                device const float* query [[buffer(6)]],
                                device const uint16_t* msg_a [[buffer(7)]],
                                device const uint16_t* msg_c [[buffer(8)]],
                                device const float* msg_q [[buffer(9)]],
                                device float* msg [[buffer(10)]],
                                device float* depth [[buffer(11)]],
                                device float* gated [[buffer(12)]],
                                constant GateParams& p [[buffer(13)]],
                                uint2 tid2 [[thread_position_in_threadgroup]],
                                uint2 bid [[threadgroup_position_in_grid]]) {
  threadgroup float red[8 * 5];
  const uint tid = tid2.x;
  const int t = int(bid.x);
  if (t >= p.tokens) return;
  const size_t row = size_t(t);
  const size_t cap = size_t(p.cap);

  if (bid.y == 1) {
    // Message reader (attention side only) -> writes msg[0..3][t] and m-half of u in gated[0..2][t]
    float ms[2][9];
    load_bf16_row(msg_a + row * kHidden, ms[0], tid);
    load_bf16_row(msg_c + row * kHidden, ms[1], tid);
    depth_norm_sources<2>(2, ms, red, tid);
    float m[9];
    for (int r = 0; r < 4; ++r) {
      depth_read_one<2>(2, ms, msg_q + size_t(r) * kHidden, m, red, tid);
      store_f32_row(msg + (size_t(r) * cap + row) * kHidden, m, tid);
      if (r < 3) {
        float ss[1] = {0.0f};
        for (int i = 0; i < 9; ++i) ss[0] = fma(m[i], m[i], ss[0]);
        block_sum_n<1>(ss, red, tid);
        const float rm = rms_scale_from_sumsq(ss[0]);
        device uint16_t* u = reinterpret_cast<device uint16_t*>(gated + (size_t(r) * cap + row) * kHidden);
        for (int i = 0; i < 9; ++i) u[kHidden + int(tid) + 256 * i] = f32_to_bf16(m[i] * rm);
      }
    }
    return;
  }

  // Depth reader -> writes depth[q][t], and h-half of u in gated[r][t] (and m-half for MLP side).
  float s[5][9];
  for (int j = 0; j < 5; ++j) {
    if (j < p.nb) {
      device const uint16_t* ptr = (j == 0) ? b0 : ((j == 1) ? b1 : ((j == 2) ? b2 : b3));
      load_bf16_row(ptr + row * kHidden, s[j], tid);
    } else if (j == p.nb) {
      if (p.side == 2) load_f32_row(h_in + row * kHidden, s[j], tid);
      else load_bf16_row(x_in + row * kHidden, s[j], tid);
    } else {
      for (int i = 0; i < 9; ++i) s[j][i] = 0.0f;
    }
  }
  const int ns = p.nb + 1;
  depth_norm_sources<5>(ns, s, red, tid);
  float a[9];
  if (p.side == 1) {
    for (int r = 0; r < 3; ++r) {
      depth_read_one<5>(ns, s, query + size_t(r) * kHidden, a, red, tid);
      store_f32_row(depth + (size_t(r) * cap + row) * kHidden, a, tid);
      float ss[1] = {0.0f};
      for (int i = 0; i < 9; ++i) ss[0] = fma(a[i], a[i], ss[0]);
      block_sum_n<1>(ss, red, tid);
      const float rh = rms_scale_from_sumsq(ss[0]);
      device uint16_t* u = reinterpret_cast<device uint16_t*>(gated + (size_t(r) * cap + row) * kHidden);
      for (int i = 0; i < 9; ++i) u[tid + 256u * uint(i)] = f32_to_bf16(a[i] * rh);
    }
  } else {
    depth_read_one<5>(ns, s, query, a, red, tid);
    store_f32_row(depth + row * kHidden, a, tid);
    float ss[1] = {0.0f};
    for (int i = 0; i < 9; ++i) ss[0] = fma(a[i], a[i], ss[0]);
    block_sum_n<1>(ss, red, tid);
    const float rh = rms_scale_from_sumsq(ss[0]);
    const int nroles = (p.side == 2) ? 1 : 3;
    for (int r = 0; r < nroles; ++r) {
      device uint16_t* u = reinterpret_cast<device uint16_t*>(gated + (size_t(r) * cap + row) * kHidden);
      for (int i = 0; i < 9; ++i) u[tid + 256u * uint(i)] = f32_to_bf16(a[i] * rh);
    }
    if (p.side == 2) {
      load_f32_row(msg + (3u * cap + row) * kHidden, a, tid);
      float sm[1] = {0.0f};
      for (int i = 0; i < 9; ++i) sm[0] = fma(a[i], a[i], sm[0]);
      block_sum_n<1>(sm, red, tid);
      const float rm = rms_scale_from_sumsq(sm[0]);
      device uint16_t* u = reinterpret_cast<device uint16_t*>(gated + row * kHidden);
      for (int i = 0; i < 9; ++i) u[kHidden + int(tid) + 256 * i] = f32_to_bf16(a[i] * rm);
    }
  }
}

// Stage 2 (decode): gate_down z = bf16(D u). Grid: (kGateRank = 64, tokens * R), TG: 128 (4 warps K-split per row!).
kernel void misc_gate_down_k(device const uint16_t* down [[buffer(0)]],
                             device const float* gated [[buffer(1)]],
                             device float* gate_z [[buffer(2)]],
                             constant GateParams& p [[buffer(3)]],
                             uint2 tid2 [[thread_position_in_threadgroup]],
                             uint2 bid [[threadgroup_position_in_grid]]) {
  threadgroup float part[4];
  const uint tid = tid2.x;
  const int warp = int(tid >> 5);
  const int lane = int(tid & 31u);
  const int k = int(bid.x);
  if (k >= kGateRank) return;
  const int R = (p.side == 2) ? 1 : 3;
  const int t = int(bid.y) / R;
  const int role = int(bid.y) - t * R;
  if (t >= p.tokens) return;
  const int wr = (p.side == 2) ? 3 : role;

  device const uint16_t* drow = down + (size_t(wr) * kGateRank + size_t(k)) * (2 * kHidden);
  device const uint16_t* u = reinterpret_cast<device const uint16_t*>(gated + (size_t(role) * size_t(p.cap) + size_t(t)) * kHidden);
  float acc = 0.0f;
  const int nvec = (2 * kHidden) >> 3;  // 4608 / 8 = 576
  for (int v = int(tid); v < nvec; v += 128) {
    const uint4 wv = reinterpret_cast<device const uint4*>(drow)[v];
    const uint4 uv = reinterpret_cast<device const uint4*>(u)[v];
    acc = fma(as_type<float>(wv.x << 16), as_type<float>(uv.x << 16), acc);
    acc = fma(as_type<float>(wv.x & 0xffff0000u), as_type<float>(uv.x & 0xffff0000u), acc);
    acc = fma(as_type<float>(wv.y << 16), as_type<float>(uv.y << 16), acc);
    acc = fma(as_type<float>(wv.y & 0xffff0000u), as_type<float>(uv.y & 0xffff0000u), acc);
    acc = fma(as_type<float>(wv.z << 16), as_type<float>(uv.z << 16), acc);
    acc = fma(as_type<float>(wv.z & 0xffff0000u), as_type<float>(uv.z & 0xffff0000u), acc);
    acc = fma(as_type<float>(wv.w << 16), as_type<float>(uv.w << 16), acc);
    acc = fma(as_type<float>(wv.w & 0xffff0000u), as_type<float>(uv.w & 0xffff0000u), acc);
  }
  acc = simd_sum(acc);
  if (lane == 0) part[warp] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    const float tot = (part[0] + part[1]) + (part[2] + part[3]);
    gate_z[(size_t(t) * 4 + size_t(wr)) * kGateRank + size_t(k)] = round_bf16(tot);
  }
}

// Stage 2 (prefill GEMM): 32 M x 64 N x 32 K simdgroup_half8x8 -> float8x8. Grid: (1, ceil(tokens/32) * R), TG: 128.
kernel void misc_gate_down_prefill_k(device const uint16_t* down [[buffer(0)]],
                                     device const float* gated [[buffer(1)]],
                                     device float* gate_z [[buffer(2)]],
                                     constant GateParams& p [[buffer(3)]],
                                     uint2 tid2 [[thread_position_in_threadgroup]],
                                     uint2 bid [[threadgroup_position_in_grid]]) {
  threadgroup union {
    struct { half a[32 * 32]; half b[64 * 32]; } ab;
    float c[32 * 64];
  } sm;
  const uint tid = tid2.x;
  const int R = (p.side == 2) ? 1 : 3;
  const int tile_m = int(bid.y) / R;
  const int role = int(bid.y) - tile_m * R;
  const int m0 = tile_m * 32;
  if (m0 >= p.tokens) return;
  const int m_lim = min(32, p.tokens - m0);
  const int wr = (p.side == 2) ? 3 : role;
  const int warp = int(tid >> 5);
  const int wy = warp >> 1;  // 0..1 (16 M)
  const int wx = warp & 1;   // 0..1 (32 N)

  simdgroup_float8x8 acc[2][4];
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 4; ++j) acc[i][j] = simdgroup_float8x8(0.0f);

  device const uint16_t* dbase = down + size_t(wr) * kGateRank * (2 * kHidden);
  constexpr int Ktot = 2 * kHidden;  // 4608
  for (int k0 = 0; k0 < Ktot; k0 += 32) {
    // Load A (32x32) = u[m0..m0+31][k0..k0+31], 128 threads x 8 elements = 1024
    {
      const int row = int(tid >> 2);         // 0..31
      const int col = int((tid & 3u) * 8u);  // 0,8,16,24
      if (row < m_lim) {
        device const uint16_t* u = reinterpret_cast<device const uint16_t*>(gated + (size_t(role) * size_t(p.cap) + size_t(m0 + row)) * kHidden) + k0 + col;
        const uint4 uv = *reinterpret_cast<device const uint4*>(u);
        sm.ab.a[row * 32 + col + 0] = half(as_type<float>(uv.x << 16));
        sm.ab.a[row * 32 + col + 1] = half(as_type<float>(uv.x & 0xffff0000u));
        sm.ab.a[row * 32 + col + 2] = half(as_type<float>(uv.y << 16));
        sm.ab.a[row * 32 + col + 3] = half(as_type<float>(uv.y & 0xffff0000u));
        sm.ab.a[row * 32 + col + 4] = half(as_type<float>(uv.z << 16));
        sm.ab.a[row * 32 + col + 5] = half(as_type<float>(uv.z & 0xffff0000u));
        sm.ab.a[row * 32 + col + 6] = half(as_type<float>(uv.w << 16));
        sm.ab.a[row * 32 + col + 7] = half(as_type<float>(uv.w & 0xffff0000u));
      } else {
        for (int e = 0; e < 8; ++e) sm.ab.a[row * 32 + col + e] = half(0.0h);
      }
    }
    // Load B (64x32) = down[0..63][k0..k0+31], 128 threads x 16 elements = 2048
    for (int step = 0; step < 2; ++step) {
      const int idx = int(tid) + step * 128;
      const int row = idx >> 2;            // 0..63
      const int col = (idx & 3) * 8;       // 0,8,16,24
      device const uint16_t* dr = dbase + size_t(row) * Ktot + k0 + col;
      const uint4 wv = *reinterpret_cast<device const uint4*>(dr);
      sm.ab.b[row * 32 + col + 0] = half(as_type<float>(wv.x << 16));
      sm.ab.b[row * 32 + col + 1] = half(as_type<float>(wv.x & 0xffff0000u));
      sm.ab.b[row * 32 + col + 2] = half(as_type<float>(wv.y << 16));
      sm.ab.b[row * 32 + col + 3] = half(as_type<float>(wv.y & 0xffff0000u));
      sm.ab.b[row * 32 + col + 4] = half(as_type<float>(wv.z << 16));
      sm.ab.b[row * 32 + col + 5] = half(as_type<float>(wv.z & 0xffff0000u));
      sm.ab.b[row * 32 + col + 6] = half(as_type<float>(wv.w << 16));
      sm.ab.b[row * 32 + col + 7] = half(as_type<float>(wv.w & 0xffff0000u));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int kk = 0; kk < 32; kk += 8) {
      simdgroup_half8x8 ma[2];
      simdgroup_half8x8 mb[4];
      for (int i = 0; i < 2; ++i) simdgroup_load(ma[i], &sm.ab.a[(wy * 16 + i * 8) * 32 + kk], 32);
      for (int j = 0; j < 4; ++j) simdgroup_load(mb[j], &sm.ab.b[(wx * 32 + j * 8) * 32 + kk], 32, ulong2(0), true);
      for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 4; ++j)
      simdgroup_store(acc[i][j], &sm.c[(wy * 16 + i * 8) * 64 + (wx * 32 + j * 8)], 64);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int idx = int(tid); idx < m_lim * 64; idx += 128) {
    const int rm = idx >> 6;
    const int k = idx & 63;
    gate_z[(size_t(m0 + rm) * 4 + size_t(wr)) * kGateRank + size_t(k)] = round_bf16(sm.c[rm * 64 + k]);
  }
}

// Stage 3a (prefill GEMM): 32 M x 64 N (32 F + 32 G) x 64 K simdgroup_half8x8 -> float8x8.
// Grid: (kHidden / 32 = 72, ceil(tokens/32) * R), TG: 128.
kernel void misc_gate_apply_prefill_k(device const uint16_t* fg [[buffer(0)]],
                                      device const float* depth [[buffer(1)]],
                                      device const float* msg [[buffer(2)]],
                                      device const float* gate_z [[buffer(3)]],
                                      device float* gated [[buffer(4)]],
                                      device const int32_t* tok_row [[buffer(5)]],
                                      constant GateParams& p [[buffer(6)]],
                                      uint2 tid2 [[thread_position_in_threadgroup]],
                                      uint2 bid [[threadgroup_position_in_grid]]) {
  threadgroup union {
    struct { half a[32 * 32]; half b[64 * 32]; } ab;
    float c[32 * 64];
  } sm;
  const uint tid = tid2.x;
  const int R = (p.side == 2) ? 1 : 3;
  const int tile_m = int(bid.y) / R;
  const int role = int(bid.y) - tile_m * R;
  const int m0 = tile_m * 32;
  if (m0 >= p.tokens) return;
  const int m_lim = min(32, p.tokens - m0);
  const int wr = (p.side == 2) ? 3 : role;
  const int hplane = (p.side == 1) ? role : 0;
  const int mplane = (p.side == 2) ? 3 : role;
  const size_t cap = size_t(p.cap);
  const int c0 = int(bid.x) * 32;
  const int warp = int(tid >> 5);
  const int wy = warp >> 1;
  const int wx = warp & 1;

  simdgroup_float8x8 acc[2][4];
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 4; ++j) acc[i][j] = simdgroup_float8x8(0.0f);

  for (int k0 = 0; k0 < kGateRank; k0 += 32) {
    // Load A (32x32) = gate_z[m0..m0+31][k0..k0+31]
    {
      const int row = int(tid >> 2);
      const int col = int((tid & 3u) * 8u);
      if (row < m_lim) {
        device const float* zr = gate_z + (size_t(m0 + row) * 4 + size_t(wr)) * kGateRank + k0 + col;
        for (int e = 0; e < 8; ++e) sm.ab.a[row * 32 + col + e] = half(zr[e]);
      } else {
        for (int e = 0; e < 8; ++e) sm.ab.a[row * 32 + col + e] = half(0.0h);
      }
    }
    // Load B (64x32): rows 0..31 = F[c0..c0+31][k0..k0+31], rows 32..63 = G[c0..c0+31][k0..k0+31]
    for (int step = 0; step < 2; ++step) {
      const int idx = int(tid) + step * 128;
      const int row = idx >> 2;          // 0..63
      const int col = (idx & 3) * 8;     // 0,8,16,24
      const int c = c0 + (row & 31);
      const int fg_off = (row >= 32) ? kGateRank : 0;
      device const uint16_t* fgr = fg + (size_t(wr) * kHidden + size_t(c)) * (2 * kGateRank) + fg_off + k0 + col;
      const uint4 wv = *reinterpret_cast<device const uint4*>(fgr);
      sm.ab.b[row * 32 + col + 0] = half(as_type<float>(wv.x << 16));
      sm.ab.b[row * 32 + col + 1] = half(as_type<float>(wv.x & 0xffff0000u));
      sm.ab.b[row * 32 + col + 2] = half(as_type<float>(wv.y << 16));
      sm.ab.b[row * 32 + col + 3] = half(as_type<float>(wv.y & 0xffff0000u));
      sm.ab.b[row * 32 + col + 4] = half(as_type<float>(wv.z << 16));
      sm.ab.b[row * 32 + col + 5] = half(as_type<float>(wv.z & 0xffff0000u));
      sm.ab.b[row * 32 + col + 6] = half(as_type<float>(wv.w << 16));
      sm.ab.b[row * 32 + col + 7] = half(as_type<float>(wv.w & 0xffff0000u));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int kk = 0; kk < 32; kk += 8) {
      simdgroup_half8x8 ma[2];
      simdgroup_half8x8 mb[4];
      for (int i = 0; i < 2; ++i) simdgroup_load(ma[i], &sm.ab.a[(wy * 16 + i * 8) * 32 + kk], 32);
      for (int j = 0; j < 4; ++j) simdgroup_load(mb[j], &sm.ab.b[(wx * 32 + j * 8) * 32 + kk], 32, ulong2(0), true);
      for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 4; ++j)
      simdgroup_store(acc[i][j], &sm.c[(wy * 16 + i * 8) * 64 + (wx * 32 + j * 8)], 64);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int idx = int(tid); idx < m_lim * 32; idx += 128) {
    const int rm = idx >> 5;
    const int cl = idx & 31;
    const int t = m0 + rm;
    if (tok_row[t] < 0) continue;
    const int c = c0 + cl;
    const float fz = sm.c[rm * 64 + cl];
    const float gz = sm.c[rm * 64 + 32 + cl];
    const float hv = depth[(size_t(hplane) * cap + size_t(t)) * kHidden + size_t(c)];
    const float mv = msg[(size_t(mplane) * cap + size_t(t)) * kHidden + size_t(c)];
    gated[(size_t(role) * cap + size_t(t)) * kHidden + size_t(c)] = (1.0f - tanh(fz)) * hv + tanh(gz) * mv;
  }
}

// Stage 3a: parallel coalesced gate_apply -> writes y to gated[role][t][c].
// Grid: (kHidden / 32 = 72, tokens * R), TG: 256 (8 warps x 4 rows = 32 channels/TG, 32 lanes read 128 halfs contiguously!).
kernel void misc_gate_apply_par_k(device const uint16_t* fg [[buffer(0)]],
                                  device const float* depth [[buffer(1)]],
                                  device const float* msg [[buffer(2)]],
                                  device const float* gate_z [[buffer(3)]],
                                  device float* gated [[buffer(4)]],
                                  device const int32_t* tok_row [[buffer(5)]],
                                  constant GateParams& p [[buffer(6)]],
                                  uint2 tid2 [[thread_position_in_threadgroup]],
                                  uint2 bid [[threadgroup_position_in_grid]]) {
  threadgroup float z_s[kGateRank];
  const uint tid = tid2.x;
  const int R = (p.side == 2) ? 1 : 3;
  const int t = int(bid.y) / R;
  const int role = int(bid.y) - t * R;
  if (t >= p.tokens || tok_row[t] < 0) return;
  const int wr = (p.side == 2) ? 3 : role;
  const int hplane = (p.side == 1) ? role : 0;
  const int mplane = (p.side == 2) ? 3 : role;
  const size_t cap = size_t(p.cap);

  if (int(tid) < kGateRank) z_s[tid] = gate_z[(size_t(t) * 4 + size_t(wr)) * kGateRank + size_t(tid)];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int warp = int(tid >> 5);
  const int lane = int(tid & 31u);
  const int c0 = int(bid.x) * 32;
  device const float* hrow = depth + (size_t(hplane) * cap + size_t(t)) * kHidden;
  device const float* mrow = msg + (size_t(mplane) * cap + size_t(t)) * kHidden;
  device float* yrow = gated + (size_t(role) * cap + size_t(t)) * kHidden;

  // Each warp processes 4 channels (c0 + warp + 8*i); 32 lanes read 2 elements each (64 F + 64 G) 100% coalesced!
  for (int i = 0; i < 4; ++i) {
    const int c = c0 + warp + 8 * i;
    device const uint16_t* fgr = fg + (size_t(wr) * kHidden + size_t(c)) * (2 * kGateRank);
    const uint32_t f2 = reinterpret_cast<device const uint32_t*>(fgr)[lane];
    const uint32_t g2 = reinterpret_cast<device const uint32_t*>(fgr + kGateRank)[lane];
    float fz = fma(as_type<float>(f2 << 16), z_s[lane * 2], as_type<float>(f2 & 0xffff0000u) * z_s[lane * 2 + 1]);
    float gz = fma(as_type<float>(g2 << 16), z_s[lane * 2], as_type<float>(g2 & 0xffff0000u) * z_s[lane * 2 + 1]);
    fz = simd_sum(fz);
    gz = simd_sum(gz);
    if (lane == 0) {
      yrow[c] = (1.0f - tanh(fz)) * hrow[c] + tanh(gz) * mrow[c];
    }
  }
}

// Stage 3b: weighted RMSNorm of gated[role][t] -> out[role][t]. Grid: (tokens, R), TG: 256.
kernel void misc_gate_norm_k(device const float* gated [[buffer(0)]],
                             device const float* norm0 [[buffer(1)]],
                             device const float* norm1 [[buffer(2)]],
                             device const float* norm2 [[buffer(3)]],
                             device uint16_t* out0 [[buffer(4)]],
                             device uint16_t* out1 [[buffer(5)]],
                             device uint16_t* out2 [[buffer(6)]],
                             device const int32_t* tok_row [[buffer(7)]],
                             constant GateParams& p [[buffer(8)]],
                             uint2 tid2 [[thread_position_in_threadgroup]],
                             uint2 bid [[threadgroup_position_in_grid]]) {
  threadgroup float red[8];
  const uint tid = tid2.x;
  const int t = int(bid.x);
  const int role = int(bid.y);
  if (t >= p.tokens || tok_row[t] < 0) return;
  float y[9];
  load_f32_row(gated + (size_t(role) * size_t(p.cap) + size_t(t)) * kHidden, y, tid);
  device const float* nw = (role == 0) ? norm0 : ((role == 1) ? norm1 : norm2);
  device uint16_t* dst = (role == 0) ? out0 : ((role == 1) ? out1 : out2);
  norm_store_bf16(y, nw, dst + size_t(t) * kHidden, red, tid);
}

// ---- reset_sequence ----
struct ResetParams {
  uint64_t n16;
  int32_t has_err;
};

kernel void misc_reset_k(device uint4* conv [[buffer(0)]],
                         device uint32_t* err [[buffer(1)]],
                         constant ResetParams& p [[buffer(2)]],
                         uint gid [[thread_position_in_grid]]) {
  if (uint64_t(gid) < p.n16) conv[gid] = uint4(0);
  if (gid == 0 && p.has_err) *err = 0u;
}
)msl";

constexpr const char* kLib = "metal_misc";

Status check_batch(const StepBatch* b, const char* who) {
  if (!b) return invalid_argument("%s: batch is null", who);
  if (b->rows <= 0 || b->tokens <= 0) return invalid_argument("%s: bad rows/tokens", who);
  if (!b->row_seq || !b->row_npast || !b->row_ntok || !b->row_tok0 || !b->tok_row || !b->input_ids)
    return invalid_argument("%s: batch device arrays must be set", who);
  return Status::ok();
}

Status run_gated(backend::Stream& s, const VisitCtx& ctx, int side) {
  const VisitInfo vi = visit_info(ctx.visit);
  const LayerWeights& L = *ctx.layer;
  const StepBatch& bt = *ctx.batch;
  const StepBuffers& b = *ctx.buf;
  const int R = (side == 2) ? 1 : 3;

  struct {
    int32_t nb, side, tokens, cap;
  } p{side == 2 ? vi.mlp_blocks : vi.attn_blocks, side, bt.tokens, b.capacity_tokens};
  const void* dummy = b.depth;

  auto blk_ptr = [&](int idx) -> const void* {
    if (idx < p.nb) {
      const void* ptr = b.role[static_cast<int>(vi.blocks[idx])];
      if (ptr) return ptr;
    }
    return dummy;
  };
  const void* xin_ptr = (side == 2) ? dummy : static_cast<const void*>(b.role[static_cast<int>(vi.x_in)]);
  const void* hin_ptr = (side == 2) ? static_cast<const void*>(b.h) : dummy;

  // Stage 1 (fused): depth reader (bid.y=0) + msg reader (bid.y=1, attn side only, parallel!)
  {
    const void* msg_a = (side != 2) ? static_cast<const void*>(b.role[static_cast<int>(vi.msg_a)]) : dummy;
    const void* msg_c = (side != 2) ? static_cast<const void*>(b.role[static_cast<int>(vi.msg_c)]) : dummy;
    const void* msg_q =
        (side != 2) ? static_cast<const void*>(ctx.msg_queries + static_cast<size_t>(vi.layer - kLoopBegin) * 4 * kHidden) : dummy;
    mtl::BufferArg bufs[13] = {
        {0, blk_ptr(0)}, {1, blk_ptr(1)}, {2, blk_ptr(2)}, {3, blk_ptr(3)},
        {4, xin_ptr},    {5, hin_ptr},    {6, side == 2 ? L.mlp_query : L.attn_query},
        {7, msg_a},      {8, msg_c},      {9, msg_q},
        {10, b.msg},     {11, b.depth},   {12, b.gated},
    };
    mtl::BytesArg bytes[1] = {{13, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kMiscMsl;
    d.kernel_name = "misc_gate_readers_k";
    d.grid[0] = static_cast<uint32_t>(bt.tokens);
    d.grid[1] = (side != 2) ? 2u : 1u;
    d.tg[0] = 256;
    d.bufs = bufs;
    d.num_bufs = 13;
    d.bytes = bytes;
    d.num_bytes = 1;
    TS_RETURN_IF_ERROR(mtl::dispatch(s, d));
  }
  // Stage 2: gate_down (AMX GEMM for prefill tokens >= 16, 4-warp K-split per row for decode)
  {
    mtl::BufferArg bufs[3] = {{0, L.gates.down}, {1, b.gated}, {2, b.gate_z}};
    mtl::BytesArg bytes[1] = {{3, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kMiscMsl;
    if (bt.tokens >= 16) {
      d.kernel_name = "misc_gate_down_prefill_k";
      d.grid[0] = 1;
      d.grid[1] = backend::div_up<uint32_t>(static_cast<uint32_t>(bt.tokens), 32u) * static_cast<uint32_t>(R);
      d.tg[0] = 128;
    } else {
      d.kernel_name = "misc_gate_down_k";
      d.grid[0] = static_cast<uint32_t>(kGateRank);
      d.grid[1] = static_cast<uint32_t>(bt.tokens * R);
      d.tg[0] = 128;
    }
    d.bufs = bufs;
    d.num_bufs = 3;
    d.bytes = bytes;
    d.num_bytes = 1;
    TS_RETURN_IF_ERROR(mtl::dispatch(s, d));
  }
  // Stage 3a: gate_apply -> gated (AMX GEMM for prefill tokens >= 16, parallel coalesced for decode)
  {
    mtl::BufferArg bufs[6] = {
        {0, L.gates.fg}, {1, b.depth}, {2, b.msg}, {3, b.gate_z}, {4, b.gated}, {5, bt.tok_row},
    };
    mtl::BytesArg bytes[1] = {{6, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kMiscMsl;
    if (bt.tokens >= 16) {
      d.kernel_name = "misc_gate_apply_prefill_k";
      d.grid[0] = static_cast<uint32_t>(kHidden / 32);  // 72
      d.grid[1] = backend::div_up<uint32_t>(static_cast<uint32_t>(bt.tokens), 32u) * static_cast<uint32_t>(R);
      d.tg[0] = 128;
    } else {
      d.kernel_name = "misc_gate_apply_par_k";
      d.grid[0] = static_cast<uint32_t>(kHidden / 32);  // 72
      d.grid[1] = static_cast<uint32_t>(bt.tokens * R);
      d.tg[0] = 256;
    }
    d.bufs = bufs;
    d.num_bufs = 6;
    d.bytes = bytes;
    d.num_bytes = 1;
    TS_RETURN_IF_ERROR(mtl::dispatch(s, d));
  }
  // Stage 3b: weighted RMSNorm of gated -> out
  {
    const float* n0 = (side == 2) ? L.mlp_norm : L.in_norm[0];
    const float* n1 = (side == 2) ? L.mlp_norm : L.in_norm[1];
    const float* n2 = (side == 2) ? L.mlp_norm : L.in_norm[2];
    uint16_t* o0 = (side == 2) ? b.moe_x : b.u[0];
    uint16_t* o1 = (side == 2) ? b.moe_x : b.u[1];
    uint16_t* o2 = (side == 2) ? b.moe_x : b.u[2];
    mtl::BufferArg bufs[8] = {
        {0, b.gated}, {1, n0}, {2, n1}, {3, n2}, {4, o0}, {5, o1}, {6, o2}, {7, bt.tok_row},
    };
    mtl::BytesArg bytes[1] = {{8, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kMiscMsl;
    d.kernel_name = "misc_gate_norm_k";
    d.grid[0] = static_cast<uint32_t>(bt.tokens);
    d.grid[1] = static_cast<uint32_t>(R);
    d.tg[0] = 256;
    d.bufs = bufs;
    d.num_bufs = 8;
    d.bytes = bytes;
    d.num_bytes = 1;
    return mtl::dispatch(s, d);
  }
}

}  // namespace

size_t attn_input_workspace_bytes(int) { return 256; }
size_t mlp_input_workspace_bytes(int) { return 256; }
void debug_set_gate_trace(uint64_t*) {}

Status embed(backend::Stream& s, const EmbedArgs& a) {
  TS_RETURN_IF_ERROR(check_batch(a.batch, "misc::embed"));
  if (!a.w || !a.w->embed || !a.w->embed_norm || !a.out) return invalid_argument("misc::embed: null argument");
  struct {
    int32_t has_image, has_errors, max_seqs;
  } p{a.batch->image_row ? 1 : 0, a.seqs.error ? 1 : 0, a.seqs.max_seqs};
  const void* dummy = a.out;
  mtl::BufferArg bufs[9] = {
      {0, a.w->embed},
      {1, a.w->embed_norm},
      {2, a.batch->tok_row},
      {3, a.batch->row_seq},
      {4, a.batch->input_ids},
      {5, a.batch->image_row ? static_cast<const void*>(a.batch->image_row) : dummy},
      {6, a.image_features ? static_cast<const void*>(a.image_features) : dummy},
      {7, a.out},
      {8, a.seqs.error ? static_cast<const void*>(a.seqs.error) : dummy},
  };
  mtl::BytesArg bytes[1] = {{9, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kMiscMsl;
  d.kernel_name = "misc_embed_k";
  d.grid[0] = static_cast<uint32_t>(a.batch->tokens);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 9;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status attn_input(backend::Stream& s, const VisitCtx& ctx) {
  if (!ctx.layer || !ctx.buf || ctx.visit < 0 || ctx.visit >= kVisits)
    return invalid_argument("misc::attn_input: bad ctx");
  TS_RETURN_IF_ERROR(check_batch(ctx.batch, "misc::attn_input"));
  const VisitInfo vi = visit_info(ctx.visit);
  if (vi.gated) return run_gated(s, ctx, vi.global ? 1 : 0);

  const LayerWeights& L = *ctx.layer;
  const StepBuffers& b = *ctx.buf;
  const int nq = vi.global ? 3 : 1;
  struct {
    int32_t nb, nq, is_mlp;
  } p{vi.attn_blocks, nq, 0};
  const void* dummy = b.u[0];
  auto blk_ptr = [&](int idx) -> const void* {
    return (idx < vi.attn_blocks) ? static_cast<const void*>(b.role[static_cast<int>(vi.blocks[idx])]) : dummy;
  };
  mtl::BufferArg bufs[14] = {
      {0, blk_ptr(0)},
      {1, blk_ptr(1)},
      {2, blk_ptr(2)},
      {3, blk_ptr(3)},
      {4, b.role[static_cast<int>(vi.x_in)]},
      {5, dummy},
      {6, L.attn_query ? static_cast<const void*>(L.attn_query) : dummy},
      {7, L.in_norm[0]},
      {8, nq == 3 ? static_cast<const void*>(L.in_norm[1]) : static_cast<const void*>(L.in_norm[0])},
      {9, nq == 3 ? static_cast<const void*>(L.in_norm[2]) : static_cast<const void*>(L.in_norm[0])},
      {10, b.u[0]},
      {11, nq == 3 ? static_cast<const void*>(b.u[1]) : static_cast<const void*>(b.u[0])},
      {12, nq == 3 ? static_cast<const void*>(b.u[2]) : static_cast<const void*>(b.u[0])},
      {13, ctx.batch->tok_row},
  };
  mtl::BytesArg bytes[1] = {{14, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kMiscMsl;
  d.kernel_name = "misc_plain_read_k";
  d.grid[0] = static_cast<uint32_t>(ctx.batch->tokens);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 14;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status mlp_input(backend::Stream& s, const VisitCtx& ctx) {
  if (!ctx.layer || !ctx.buf || ctx.visit < 0 || ctx.visit >= kVisits)
    return invalid_argument("misc::mlp_input: bad ctx");
  TS_RETURN_IF_ERROR(check_batch(ctx.batch, "misc::mlp_input"));
  return run_gated(s, ctx, 2);
}

Status mlp_read(backend::Stream& s, const VisitCtx& ctx) {
  if (!ctx.layer || !ctx.buf || ctx.visit < 0 || ctx.visit >= kVisits)
    return invalid_argument("misc::mlp_read: bad ctx");
  TS_RETURN_IF_ERROR(check_batch(ctx.batch, "misc::mlp_read"));
  const VisitInfo vi = visit_info(ctx.visit);
  const LayerWeights& L = *ctx.layer;
  const StepBuffers& b = *ctx.buf;
  struct {
    int32_t nb, nq, is_mlp;
  } p{vi.mlp_blocks, 1, 1};
  const void* dummy = b.moe_x;
  auto blk_ptr = [&](int idx) -> const void* {
    return (idx < vi.mlp_blocks) ? static_cast<const void*>(b.role[static_cast<int>(vi.blocks[idx])]) : dummy;
  };
  mtl::BufferArg bufs[14] = {
      {0, blk_ptr(0)},  {1, blk_ptr(1)}, {2, blk_ptr(2)}, {3, blk_ptr(3)},
      {4, dummy},       {5, b.h},        {6, L.mlp_query},
      {7, L.mlp_norm},  {8, L.mlp_norm}, {9, L.mlp_norm},
      {10, b.moe_x},    {11, b.moe_x},   {12, b.moe_x},
      {13, ctx.batch->tok_row},
  };
  mtl::BytesArg bytes[1] = {{14, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kMiscMsl;
  d.kernel_name = "misc_plain_read_k";
  d.grid[0] = static_cast<uint32_t>(ctx.batch->tokens);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 14;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status final_output(backend::Stream& s, const FinalArgs& a) {
  TS_RETURN_IF_ERROR(check_batch(a.batch, "misc::final_output"));
  if (!a.w || !a.buf || !a.out || !a.batch->row_logit) return invalid_argument("misc::final_output: null arg");
  mtl::BufferArg bufs[10] = {
      {0, a.buf->role[static_cast<int>(kFinalSources[0])]},
      {1, a.buf->role[static_cast<int>(kFinalSources[1])]},
      {2, a.buf->role[static_cast<int>(kFinalSources[2])]},
      {3, a.buf->role[static_cast<int>(kFinalSources[3])]},
      {4, a.buf->role[static_cast<int>(kFinalSources[4])]},
      {5, a.w->output_query},
      {6, a.w->final_norm},
      {7, a.batch->row_seq},
      {8, a.batch->row_logit},
      {9, a.out},
  };
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kMiscMsl;
  d.kernel_name = "misc_final_k";
  d.grid[0] = static_cast<uint32_t>(a.batch->rows);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 10;
  return mtl::dispatch(s, d);
}

Status lm_head(backend::Stream& s, const HeadArgs& a) {
  if (!a.w || !a.y || !a.raw || !a.logits || a.rows <= 0) return invalid_argument("misc::lm_head: bad args");
  dense::GemvArgs g;
  g.w = a.w->lm_head;
  g.x = a.y;
  g.x_type = dense::DType::kBF16;
  g.ldx = kHidden;
  g.batch = a.rows;
  g.y = a.raw;
  g.y_type = dense::DType::kBF16;
  g.ldy = kLogitsLd;
  TS_RETURN_IF_ERROR(dense::gemv(s, g));
  mtl::BufferArg bufs[2] = {{0, a.raw}, {1, a.logits}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kMiscMsl;
  d.kernel_name = "misc_head_softcap_k";
  d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(kVocab), 256);
  d.grid[1] = static_cast<uint32_t>(a.rows);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 2;
  return mtl::dispatch(s, d);
}

Status branch_conv(backend::Stream& s, const VisitCtx& ctx, ConvBranch branch, const uint16_t* z) {
  if (!ctx.layer || !ctx.buf || !z || !ctx.conv.data) return invalid_argument("misc::branch_conv: null arg");
  TS_RETURN_IF_ERROR(check_batch(ctx.batch, "misc::branch_conv"));
  const VisitInfo vi = visit_info(ctx.visit);
  struct {
    int32_t max_seqs, slot, offset, branch, boundary, rows;
  } p{ctx.conv.max_seqs, vi.slot, branch == ConvBranch::kAttn ? kConvOffAttn : kConvOffMlp,
      static_cast<int32_t>(branch), vi.boundary ? 1 : 0, ctx.batch->rows};
  const float* taps = branch == ConvBranch::kAttn ? ctx.layer->attn_sconv_taps : ctx.layer->mlp_sconv_taps;
  const void* dummy = ctx.buf->h;
  const void* xin = (branch == ConvBranch::kAttn && !vi.boundary) ? static_cast<const void*>(ctx.buf->role[static_cast<int>(vi.x_in)]) : dummy;
  const void* xout = (branch == ConvBranch::kMlp) ? static_cast<const void*>(ctx.buf->role[static_cast<int>(vi.x_out)]) : dummy;
  mtl::BufferArg bufs[10] = {
      {0, ctx.batch->row_seq},
      {1, ctx.batch->row_npast},
      {2, ctx.batch->row_ntok},
      {3, ctx.batch->row_tok0},
      {4, ctx.conv.data},
      {5, taps},
      {6, z},
      {7, xin},
      {8, ctx.buf->h},
      {9, xout},
  };
  mtl::BytesArg bytes[1] = {{10, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kMiscMsl;
  d.kernel_name = "misc_branch_conv_k";
  d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(kHidden), 256);
  const uint32_t nchunks = backend::div_up<uint32_t>(static_cast<uint32_t>(ctx.batch->tokens), 32u);
  d.grid[1] = static_cast<uint32_t>(ctx.batch->rows) * nchunks;
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 10;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status reset_sequence(backend::Stream& s, const ConvStateView& conv, const SeqTable& seqs, int seq) {
  if (!conv.data || seq < 0 || seq >= conv.max_seqs) return invalid_argument("misc::reset_sequence: bad args");
  const size_t seq_bytes = static_cast<size_t>(kSlots) * kConvFrames * kConvWidth * sizeof(uint16_t);
  uint8_t* conv_seq = reinterpret_cast<uint8_t*>(conv.data) + static_cast<size_t>(seq) * seq_bytes;
  uint32_t* err_ptr = (seqs.error && seq < seqs.max_seqs) ? (seqs.error + seq) : nullptr;
  struct {
    uint64_t n16;
    int32_t has_err;
  } p{seq_bytes / 16, err_ptr ? 1 : 0};
  mtl::BufferArg bufs[2] = {{0, conv_seq}, {1, err_ptr ? static_cast<void*>(err_ptr) : static_cast<void*>(conv_seq)}};
  mtl::BytesArg bytes[1] = {{2, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kMiscMsl;
  d.kernel_name = "misc_reset_k";
  d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(p.n16), 256);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 2;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

}  // namespace misc
}  // namespace kernels
}  // namespace ts
