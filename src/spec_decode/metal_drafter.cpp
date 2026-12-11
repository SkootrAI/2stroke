// Apple Metal implementation of ts::spec::dk (spec_decode/drafter_kernels.h).
#include <algorithm>
#include <cmath>
#include <cstring>

#include "backend/metal/metal_backend.h"
#include "blocks/inkling2/layout.h"
#include "spec_decode/drafter.h"
#include "spec_decode/drafter_kernels.h"

namespace ts {
namespace spec {
namespace dk {
namespace {

namespace mtl = ts::backend::metal;

constexpr const char* kDraftMsl = R"msl(
#include <metal_stdlib>
using namespace metal;

constant int H = 2304;
constant int kPer = 9;
constant int kDHeads = 24;
constant int kDKvHeads = 8;
constant int kDHeadDim = 128;
constant int kDQ = 3072;
constant int kDKv = 1024;
constant int kDQkv = 5120;
constant int kRank = 256;
constant int kZ = 5120;
constant int kMaxSlots = 9;
constant int kMaxDraft = 8;
constant int kVocabEmbed = 200064;
constant int kVocab = 200058;
constant int kLogitsLd = 200064;
constant float kDEps = 1e-6f;

inline float bf(uint16_t b) { return as_type<float>(uint32_t(b) << 16); }
inline uint16_t tobf(float f) {
  uint32_t u = as_type<uint32_t>(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t(0x7fc0u);
  return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
inline float rbf(float f) { return bf(tobf(f)); }

inline float block_sum_256(float v, threadgroup float* red, uint tid) {
  v = simd_sum(v);
  if ((tid & 31u) == 0u) red[tid >> 5] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t = 0.0f;
  for (int i = 0; i < 8; ++i) t += red[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return t;
}

inline void rope_cs(int pos, int k, thread float& c, thread float& s) {
  const float inv = exp(-2.0f * float(k) / float(kDHeadDim) * 13.815510557964274f);
  const float ang = float(pos) * inv;
  c = cos(ang);
  s = sin(ang);
}

inline void head_norm_rope(device const uint16_t* in, device uint16_t* out, device const float* w, int pos, int L) {
  float x[4];
  float ss = 0.0f;
  for (int e = 0; e < 4; ++e) {
    x[e] = bf(in[4 * L + e]);
    ss += x[e] * x[e];
  }
  ss = simd_sum(ss);
  const float r = 1.0f / sqrt(ss / float(kDHeadDim) + kDEps);
  for (int e = 0; e < 4; ++e) x[e] = rbf(x[e] * r * w[4 * L + e]);
  float p[4];
  for (int e = 0; e < 4; ++e) p[e] = simd_shuffle_xor(x[e], 16);
  for (int e = 0; e < 4; ++e) {
    const int d = 4 * L + e;
    const int k = d & 63;
    float c, s;
    rope_cs(pos, k, c, s);
    const float v = (d < 64) ? (x[e] * c - p[e] * s) : (x[e] * c + p[e] * s);
    out[d] = tobf(v);
  }
}

struct FuseP {
  int32_t max_seqs;
  int32_t cm_slots;
  int32_t has_cm;
};

kernel void dk_fuse_k(device const uint16_t* h0 [[buffer(0)]],
                      device const uint16_t* h1 [[buffer(1)]],
                      device const uint16_t* h2 [[buffer(2)]],
                      device const uint16_t* final_y [[buffer(3)]],
                      device const int32_t* tok_seq [[buffer(4)]],
                      device const int32_t* tok_pos [[buffer(5)]],
                      device const int32_t* tok_final [[buffer(6)]],
                      device const float* alpha [[buffer(7)]],
                      device const float* n0 [[buffer(8)]],
                      device const float* n1 [[buffer(9)]],
                      device const float* n2 [[buffer(10)]],
                      device const float* n3 [[buffer(11)]],
                      device uint16_t* fused [[buffer(12)]],
                      device uint16_t* cm [[buffer(13)]],
                      constant FuseP& p [[buffer(14)]],
                      uint tid [[thread_position_in_threadgroup]],
                      uint bid [[threadgroup_position_in_grid]]) {
  threadgroup float red[8];
  const int t = int(bid);
  float hv[4][kPer];
  const int fr = tok_final[t];
  for (int e = 0; e < kPer; ++e) {
    const int d = int(tid) + 256 * e;
    hv[0][e] = bf(h0[size_t(t) * H + size_t(d)]);
    hv[1][e] = bf(h1[size_t(t) * H + size_t(d)]);
    hv[2][e] = bf(h2[size_t(t) * H + size_t(d)]);
    hv[3][e] = bf(final_y[size_t(fr) * H + size_t(d)]);
  }
  const int seq = tok_seq[t], pos = tok_pos[t];
  for (int c = 0; c < 4; ++c) {
    float f[kPer];
    float ss = 0.0f;
    for (int e = 0; e < kPer; ++e) {
      float v = alpha[c * 4 + 0] * hv[0][e];
      v = fma(alpha[c * 4 + 1], hv[1][e], v);
      v = fma(alpha[c * 4 + 2], hv[2][e], v);
      v = fma(alpha[c * 4 + 3], hv[3][e], v);
      f[e] = v;
      ss += v * v;
    }
    ss = block_sum_256(ss, red, tid);
    const float r = 1.0f / sqrt(ss / float(H) + kDEps);
    device const float* nw = (c == 0) ? n0 : ((c == 1) ? n1 : ((c == 2) ? n2 : n3));
    device uint16_t* o = fused + (size_t(t) * 4 + size_t(c)) * H;
    const bool wcm = (c == 3 && p.has_cm && seq >= 0 && seq < p.max_seqs);
    device uint16_t* cmo = wcm ? (cm + (size_t(seq) * size_t(p.cm_slots) + size_t(pos % p.cm_slots)) * H) : nullptr;
    for (int e = 0; e < kPer; ++e) {
      const int d = int(tid) + 256 * e;
      const uint16_t b = tobf(f[e] * r * nw[d]);
      o[d] = b;
      if (wcm) cmo[d] = b;
    }
  }
}

struct CtxPostP {
  int32_t max_seqs;
  int32_t positions;
  int32_t ring;
};

kernel void dk_ctx_post_k(device const uint16_t* kvraw [[buffer(0)]],
                          device const int32_t* tok_seq [[buffer(1)]],
                          device const int32_t* tok_pos [[buffer(2)]],
                          device const float* k_norm [[buffer(3)]],
                          device uint16_t* ctx [[buffer(4)]],
                          constant CtxPostP& p [[buffer(5)]],
                          uint tid [[thread_position_in_threadgroup]],
                          uint bid [[threadgroup_position_in_grid]]) {
  const int t = int(bid);
  const int seq = tok_seq[t], pos = tok_pos[t];
  if (seq < 0 || seq >= p.max_seqs || pos < 0) return;
  const int slot = p.ring ? (pos & (p.positions - 1)) : pos;
  if (slot >= p.positions) return;
  device uint16_t* dst = ctx + (size_t(seq) * size_t(p.positions) + size_t(slot)) * (2 * kDKv);
  device const uint16_t* src = kvraw + size_t(t) * (2 * kDKv);
  const int g = int(tid >> 5);
  const int L = int(tid & 31u);
  head_norm_rope(src + g * kDHeadDim, dst + g * kDHeadDim, k_norm, pos, L);
  for (int i = int(tid); i < kDKv; i += 256) dst[kDKv + i] = src[kDKv + i];
}

struct BlockInP {
  int32_t S;
  int32_t has_anchor;
};

kernel void dk_block_input_k(device const int32_t* row_seq [[buffer(0)]],
                             device const int32_t* anchor_ids [[buffer(1)]],
                             device const int32_t* last_tok [[buffer(2)]],
                             device const uint16_t* embed [[buffer(3)]],
                             device const float* embed_norm [[buffer(4)]],
                             device const float* mask_embed [[buffer(5)]],
                             device float* x_out [[buffer(6)]],
                             constant BlockInP& p [[buffer(7)]],
                             uint tid [[thread_position_in_threadgroup]],
                             uint bid [[threadgroup_position_in_grid]]) {
  threadgroup float red[8];
  const int row = int(bid);
  const int r = row / p.S, i = row - r * p.S;
  device float* x = x_out + size_t(row) * H;
  if (i > 0) {
    for (int e = 0; e < kPer; ++e) x[int(tid) + 256 * e] = mask_embed[int(tid) + 256 * e];
    return;
  }
  int id = p.has_anchor ? anchor_ids[r] : last_tok[row_seq[r]];
  if (id < 0 || id >= kVocabEmbed) id = 0;
  device const uint16_t* er = embed + size_t(id) * H;
  float v[kPer];
  float ss = 0.0f;
  for (int e = 0; e < kPer; ++e) {
    v[e] = bf(er[int(tid) + 256 * e]);
    ss += v[e] * v[e];
  }
  ss = block_sum_256(ss, red, tid);
  const float rr = 1.0f / sqrt(ss / float(H) + kDEps);
  for (int e = 0; e < kPer; ++e) x[int(tid) + 256 * e] = rbf(embed_norm[int(tid) + 256 * e] * (v[e] * rr));
}

kernel void dk_rmsnorm_k(device const float* x [[buffer(0)]],
                         device const float* w [[buffer(1)]],
                         device uint16_t* out [[buffer(2)]],
                         uint tid [[thread_position_in_threadgroup]],
                         uint bid [[threadgroup_position_in_grid]]) {
  threadgroup float red[8];
  const int row = int(bid);
  device const float* xr = x + size_t(row) * H;
  float v[kPer];
  float ss = 0.0f;
  for (int e = 0; e < kPer; ++e) {
    v[e] = xr[int(tid) + 256 * e];
    ss += v[e] * v[e];
  }
  ss = block_sum_256(ss, red, tid);
  const float rr = 1.0f / sqrt(ss / float(H) + kDEps);
  for (int e = 0; e < kPer; ++e) out[size_t(row) * H + int(tid) + 256 * e] = tobf(v[e] * rr * w[int(tid) + 256 * e]);
}

kernel void dk_block_post_k(device uint16_t* qkv [[buffer(0)]],
                            device const int32_t* row_pos [[buffer(1)]],
                            device const float* q_norm [[buffer(2)]],
                            device const float* k_norm [[buffer(3)]],
                            constant int32_t& S [[buffer(4)]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint bid [[threadgroup_position_in_grid]]) {
  const int row = int(bid);
  const int r = row / S, i = row - r * S;
  const int pos = row_pos[r] + i;
  device uint16_t* q = qkv + size_t(row) * kDQkv;
  const int warp = int(tid >> 5);
  const int L = int(tid & 31u);
  for (int hh = warp; hh < kDHeads + kDKvHeads; hh += 8) {
    device uint16_t* ptr = hh < kDHeads ? (q + hh * kDHeadDim) : (q + kDQ + (hh - kDHeads) * kDHeadDim);
    head_norm_rope(ptr, ptr, hh < kDHeads ? q_norm : k_norm, pos, L);
  }
}

struct BlockAttnP {
  int32_t S;
  int32_t max_seqs;
  int32_t positions;
  int32_t window;
  int32_t ring;
  int32_t causal;
};

kernel void dk_block_attn_k(device const uint16_t* qkv_all [[buffer(0)]],
                            device const int32_t* row_seq [[buffer(1)]],
                            device const int32_t* row_pos [[buffer(2)]],
                            device const uint16_t* ctx [[buffer(3)]],
                            device uint16_t* out [[buffer(4)]],
                            constant BlockAttnP& a [[buffer(5)]],
                            uint2 tid2 [[thread_position_in_threadgroup]],
                            uint2 bid [[threadgroup_position_in_grid]]) {
  const uint tid = tid2.x;
  const int r = int(bid.x);
  const int h = int(bid.y);
  const int g = h / 3;
  const int S = a.S;
  const int seq = row_seq[r];
  const int p = row_pos[r];
  device const uint16_t* qkv = qkv_all + size_t(r) * size_t(S) * kDQkv;

  threadgroup float qs[kMaxSlots][kDHeadDim];
  for (int e = int(tid); e < S * kDHeadDim; e += 256) {
    const int s = e / kDHeadDim, d = e - s * kDHeadDim;
    qs[s][d] = bf(qkv[size_t(s) * kDQkv + h * kDHeadDim + d]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const bool ctx_ok = (seq >= 0 && seq < a.max_seqs);
  const int lo = a.window > 0 ? max(0, p - a.window + 1) : 0;
  const int nctx = ctx_ok ? max(0, p - lo) : 0;
  const int n = nctx + S;
  const float scale = 0.08838834764831845f;

  // 8 warps split keys u = 0..n-1; each lane handles 4 dims (lane*4 .. +3)
  const int warp = int(tid >> 5);
  const int lane = int(tid & 31u);
  threadgroup float sm_m[8];
  threadgroup float sm_l[8];
  threadgroup float sm_o[8][kDHeadDim];

  for (int s = 0; s < S; ++s) {
    float q_r[4];
    for (int e = 0; e < 4; ++e) q_r[e] = qs[s][lane * 4 + e];
    float m_max = -INFINITY, l_sum = 0.0f;
    float o_r[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int u_end = a.causal ? (nctx + s + 1) : n;
    for (int u = warp; u < u_end; u += 8) {
      device const uint16_t* kbase;
      device const uint16_t* vbase;
      if (u < nctx) {
        const int t = lo + u;
        const int slot = a.ring ? (t & (a.positions - 1)) : t;
        kbase = ctx + (size_t(seq) * size_t(a.positions) + size_t(slot)) * (2 * kDKv) + g * kDHeadDim;
        vbase = kbase + kDKv;
      } else {
        kbase = qkv + size_t(u - nctx) * kDQkv + kDQ + g * kDHeadDim;
        vbase = kbase + kDKv;
      }
      float dot = 0.0f;
      for (int e = 0; e < 4; ++e) dot = fma(q_r[e], bf(kbase[lane * 4 + e]), dot);
      const float sc = simd_sum(dot) * scale;
      const float nm = max(m_max, sc);
      const float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - nm);
      const float beta = exp(sc - nm);
      l_sum = l_sum * alpha + beta;
      for (int e = 0; e < 4; ++e) o_r[e] = fma(o_r[e], alpha, beta * bf(vbase[lane * 4 + e]));
      m_max = nm;
    }
    if (lane == 0) { sm_m[warp] = m_max; sm_l[warp] = l_sum; }
    for (int e = 0; e < 4; ++e) sm_o[warp][lane * 4 + e] = o_r[e];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (int(tid) < kDHeadDim) {
      float gm = -INFINITY;
      for (int w = 0; w < 8; ++w) gm = max(gm, sm_m[w]);
      float gl = 0.0f, go = 0.0f;
      for (int w = 0; w < 8; ++w) {
        if (sm_l[w] > 0.0f) {
          const float f = exp(sm_m[w] - gm);
          gl += sm_l[w] * f;
          go += sm_o[w][tid] * f;
        }
      }
      out[(size_t(r) * size_t(S) + size_t(s)) * kDQ + h * kDHeadDim + int(tid)] = tobf(gl > 0.0f ? (go / gl) : 0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

struct MarkovZP {
  int32_t S;
  int32_t j;
  int32_t prev_ld;
  int32_t cm_slots;
  int32_t has_anchor;
  int32_t g_zero;
};

kernel void dk_markov_z_k(device const int32_t* row_seq [[buffer(0)]],
                          device const int32_t* row_pos [[buffer(1)]],
                          device const int32_t* anchor_ids [[buffer(2)]],
                          device const int32_t* last_tok [[buffer(3)]],
                          device const int32_t* prev_buf [[buffer(4)]],
                          device const float* state [[buffer(5)]],
                          device const uint16_t* code [[buffer(6)]],
                          device const uint16_t* y_all [[buffer(7)]],
                          device const uint16_t* cm [[buffer(8)]],
                          device uint16_t* z_all [[buffer(9)]],
                          constant MarkovZP& a [[buffer(10)]],
                          uint tid [[thread_position_in_threadgroup]],
                          uint bid [[threadgroup_position_in_grid]]) {
  const int r = int(bid);
  device uint16_t* z = z_all + size_t(r) * kZ;
  const int seq = row_seq[r];
  int prev = (a.j == 1) ? (a.has_anchor ? anchor_ids[r] : last_tok[seq])
                        : prev_buf[size_t(r) * size_t(a.prev_ld) + size_t(a.j - 2)];
  if (prev < 0 || prev >= kVocabEmbed) prev = 0;
  z[tid] = (a.j == 1) ? 0 : tobf(state[size_t(r) * kRank + tid]);
  z[kRank + tid] = code[size_t(prev) * kRank + tid];
  device const uint16_t* y = y_all + (size_t(r) * size_t(a.S) + size_t(a.j)) * H;
  const int p = row_pos[r];
  const bool has_g = (!a.g_zero && p >= 1 && seq >= 0);
  device const uint16_t* gsrc = has_g ? (cm + (size_t(seq) * size_t(a.cm_slots) + size_t((p - 1) % a.cm_slots)) * H) : nullptr;
  for (int e = int(tid); e < H; e += 256) {
    z[2 * kRank + e] = y[e];
    z[2 * kRank + H + e] = has_g ? gsrc[e] : 0;
  }
}

struct MarkovCellP {
  int32_t S;
  int32_t j;
};

kernel void dk_markov_cell_k(device const float* rnn_out [[buffer(0)]],
                             device const float* rnn_bias [[buffer(1)]],
                             device float* state [[buffer(2)]],
                             device const uint16_t* w_out [[buffer(3)]],
                             device const float* b_out [[buffer(4)]],
                             device const uint16_t* y_all [[buffer(5)]],
                             device uint16_t* yhat [[buffer(6)]],
                             constant MarkovCellP& a [[buffer(7)]],
                             uint2 tid2 [[thread_position_in_threadgroup]],
                             uint2 bid [[threadgroup_position_in_grid]]) {
  threadgroup float to[kRank];
  const uint tid = tid2.x;
  const int r = int(bid.y);
  device const float* ro = rnn_out + size_t(r) * (3 * kRank);
  {
    const float o = rbf(ro[2 * kRank + int(tid)] + rnn_bias[2 * kRank + int(tid)]);
    to[tid] = rbf(tanh(o));
  }
  if (bid.x == 0) {
    const float g = rbf(ro[tid] + rnn_bias[tid]);
    const float c = rbf(ro[kRank + int(tid)] + rnn_bias[kRank + int(tid)]);
    const float sg = 1.0f / (1.0f + exp(-g));
    const float sold = (a.j == 1) ? 0.0f : state[size_t(r) * kRank + tid];
    state[size_t(r) * kRank + tid] = sg * sold + (1.0f - sg) * tanh(c);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int warp = int(tid >> 5);
  const int L = int(tid & 31u);
  device const uint16_t* y = y_all + (size_t(r) * size_t(a.S) + size_t(a.j)) * H;
  for (int n = int(bid.x) * 64 + warp; n < min(H, (int(bid.x) + 1) * 64); n += 8) {
    const uint4 w4 = *reinterpret_cast<device const uint4*>(w_out + size_t(n) * kRank + L * 8);
    float acc = 0.0f;
    acc = fma(as_type<float>(w4.x << 16), to[L * 8 + 0], acc);
    acc = fma(as_type<float>(w4.x & 0xffff0000u), to[L * 8 + 1], acc);
    acc = fma(as_type<float>(w4.y << 16), to[L * 8 + 2], acc);
    acc = fma(as_type<float>(w4.y & 0xffff0000u), to[L * 8 + 3], acc);
    acc = fma(as_type<float>(w4.z << 16), to[L * 8 + 4], acc);
    acc = fma(as_type<float>(w4.z & 0xffff0000u), to[L * 8 + 5], acc);
    acc = fma(as_type<float>(w4.w << 16), to[L * 8 + 6], acc);
    acc = fma(as_type<float>(w4.w & 0xffff0000u), to[L * 8 + 7], acc);
    acc = simd_sum(acc);
    if (L == 0) {
      const float lin = rbf(acc + b_out[n]);
      yhat[size_t(r) * H + size_t(n)] = tobf(bf(y[n]) + lin);
    }
  }
}

struct FillMetaP {
  int32_t rows;
  int32_t T;
  uint64_t cap;
};

kernel void dk_fill_verify_meta_k(device const int32_t* d_row_seq [[buffer(0)]],
                                  device const int32_t* d_tok_pos [[buffer(1)]],
                                  device int32_t* tok_meta [[buffer(2)]],
                                  constant FillMetaP& p [[buffer(3)]],
                                  uint tid [[thread_position_in_threadgroup]]) {
  const int t = int(tid);
  if (t >= p.rows * p.T) return;
  const int b = t / p.T, i = t - b * p.T;
  tok_meta[t] = d_row_seq[b];
  tok_meta[p.cap + size_t(t)] = d_tok_pos[t];
  tok_meta[2 * p.cap + size_t(t)] = i * p.rows + b;
}

struct AddBiasSlotsP {
  int32_t rows;
  int32_t S;
  int32_t k;
};

kernel void dk_add_bias_slots_k(device const uint16_t* y [[buffer(0)]],
                                device const float* b_out [[buffer(1)]],
                                device uint16_t* y_bias [[buffer(2)]],
                                constant AddBiasSlotsP& p [[buffer(3)]],
                                uint tid [[thread_position_in_threadgroup]],
                                uint bid [[threadgroup_position_in_grid]]) {
  const int slot = int(bid);
  if (slot >= p.rows * p.k) return;
  const int j = slot / p.rows + 1;
  const int r = slot % p.rows;
  device const uint16_t* src = y + (size_t(r) * size_t(p.S) + size_t(j)) * H;
  device uint16_t* dst = y_bias + size_t(slot) * H;
  for (int h = int(tid); h < H; h += 256) {
    dst[h] = tobf(bf(src[h]) + b_out[h]);
  }
}

struct MarkovStepUP {
  int32_t rows;
  int32_t j;
};

kernel void dk_markov_step_u_k(device const float* rnn_out [[buffer(0)]],
                               device const float* rnn_bias [[buffer(1)]],
                               device float* state [[buffer(2)]],
                               device uint16_t* u_out [[buffer(3)]],
                               constant MarkovStepUP& p [[buffer(4)]],
                               uint tid [[thread_position_in_threadgroup]],
                               uint bid [[threadgroup_position_in_grid]]) {
  const int r = int(bid);
  const int t = int(tid);
  if (r >= p.rows || t >= kRank) return;
  device const float* ro = rnn_out + size_t(r) * (3 * kRank);
  const float g = rbf(ro[t] + rnn_bias[t]);
  const float c = rbf(ro[kRank + t] + rnn_bias[kRank + t]);
  const float o = rbf(ro[2 * kRank + t] + rnn_bias[2 * kRank + t]);
  const float sg = 1.0f / (1.0f + exp(-g));
  const float sold = (p.j == 1) ? 0.0f : state[size_t(r) * kRank + size_t(t)];
  state[size_t(r) * kRank + size_t(t)] = sg * sold + (1.0f - sg) * tanh(c);
  u_out[size_t(r) * kRank + size_t(t)] = tobf(tanh(o));
}

kernel void dk_softcap_inplace_k(device float* logits [[buffer(0)]],
                                 uint2 tid2 [[thread_position_in_threadgroup]],
                                 uint2 bid [[threadgroup_position_in_grid]],
                                 uint2 tg2 [[threads_per_threadgroup]],
                                 uint2 grid2 [[threadgroups_per_grid]]) {
  const size_t row = size_t(bid.y);
  const int stride = int(grid2.x * tg2.x);
  for (int i = int(bid.x * tg2.x + tid2.x); i < kVocab; i += stride) {
    const float v = logits[row * kLogitsLd + size_t(i)];
    logits[row * kLogitsLd + size_t(i)] = 30.0f * tanh(v * (1.0f / 30.0f));
  }
}

struct SelectP {
  int32_t j;
  int32_t target_ld;
  int32_t has_target;
  int32_t has_pmax;
};

kernel void dk_select_k(device const float* logits [[buffer(0)]],
                        device int32_t* drafts [[buffer(1)]],
                        device const int32_t* target [[buffer(2)]],
                        device float* logp [[buffer(3)]],
                        device float* pmax [[buffer(4)]],
                        constant SelectP& a [[buffer(5)]],
                        uint tid [[thread_position_in_threadgroup]],
                        uint bid [[threadgroup_position_in_grid]]) {
  threadgroup float rv[8];
  threadgroup int ri[8];
  threadgroup float bmax;
  const int r = int(bid);
  const int warp = int(tid >> 5), lane = int(tid & 31u);
  device const float* l = logits + size_t(r) * kLogitsLd;
  float best = -INFINITY;
  int bi = 0x7fffffff;
  for (int v = int(tid); v < kVocab; v += 256) {
    const float x = l[v];
    if (x > best || (x == best && v < bi)) { best = x; bi = v; }
  }
  for (uint o = 16; o > 0; o >>= 1) {
    const float ob = simd_shuffle_xor(best, o);
    const int oi = simd_shuffle_xor(bi, o);
    if (ob > best || (ob == best && oi < bi)) { best = ob; bi = oi; }
  }
  if (lane == 0) { rv[warp] = best; ri[warp] = bi; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float b = rv[0]; int i0 = ri[0];
    for (int w = 1; w < 8; ++w) {
      if (rv[w] > b || (rv[w] == b && ri[w] < i0)) { b = rv[w]; i0 = ri[w]; }
    }
    drafts[size_t(r) * kMaxDraft + size_t(a.j - 1)] = (i0 == 0x7fffffff) ? 0 : i0;
    bmax = b;
  }
  if (!a.has_target && !a.has_pmax) return;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float m = bmax;
  float s = 0.0f;
  for (int v = int(tid); v < kVocab; v += 256) s += exp(l[v] - m);
  s = simd_sum(s);
  if (lane == 0) rv[warp] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float t = 0.0f;
    for (int w = 0; w < 8; ++w) t += rv[w];
    if (a.has_pmax) pmax[size_t(r) * kMaxDraft + size_t(a.j - 1)] = 1.0f / t;
    if (a.has_target) {
      const int tg = target[size_t(r) * size_t(a.target_ld) + size_t(a.j - 1)];
      float lp = -INFINITY;
      if (tg >= 0 && tg < kVocab) lp = l[tg] - m - log(t);
      logp[size_t(r) * kMaxDraft + size_t(a.j - 1)] = lp;
    }
  }
}

// Fast 2-stage parallel argmax + online-softmax (handles pmax and target logp too!): 64 TGs/row across all GPU cores!
kernel void dk_select_part_k(device const float* logits [[buffer(0)]],
                             device float* part_val [[buffer(1)]],
                             device int32_t* part_idx [[buffer(2)]],
                             device float* part_sum [[buffer(3)]],
                             constant SelectP& a [[buffer(4)]],
                             uint2 tid2 [[thread_position_in_threadgroup]],
                             uint2 bid [[threadgroup_position_in_grid]]) {
  threadgroup float rv[8];
  threadgroup int ri[8];
  threadgroup float rs[8];
  const uint tid = tid2.x;
  const int blk = int(bid.x);
  const int r = int(bid.y);
  const int warp = int(tid >> 5), lane = int(tid & 31u);
  device const float* l = logits + size_t(r) * kLogitsLd;
  const int chunk = (kVocab + 63) / 64;
  const int v0 = blk * chunk;
  const int v1 = min(kVocab, v0 + chunk);
  float best = -INFINITY;
  int bi = 0x7fffffff;
  for (int v = v0 + int(tid); v < v1; v += 256) {
    const float x = l[v];
    if (x > best || (x == best && v < bi)) { best = x; bi = v; }
  }
  for (uint o = 16; o > 0; o >>= 1) {
    const float ob = simd_shuffle_xor(best, o);
    const int oi = simd_shuffle_xor(bi, o);
    if (ob > best || (ob == best && oi < bi)) { best = ob; bi = oi; }
  }
  if (lane == 0) { rv[warp] = best; ri[warp] = bi; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float bmax = rv[0];
  int bidx = ri[0];
  for (int w = 1; w < 8; ++w) {
    if (rv[w] > bmax || (rv[w] == bmax && ri[w] < bidx)) { bmax = rv[w]; bidx = ri[w]; }
  }
  if (a.has_target || a.has_pmax) {
    float s = 0.0f;
    for (int v = v0 + int(tid); v < v1; v += 256) s += exp(l[v] - bmax);
    s = simd_sum(s);
    if (lane == 0) rs[warp] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      float tot = 0.0f;
      for (int w = 0; w < 8; ++w) tot += rs[w];
      part_val[r * 64 + blk] = bmax;
      part_idx[r * 64 + blk] = bidx;
      part_sum[r * 64 + blk] = tot;
    }
  } else if (tid == 0) {
    part_val[r * 64 + blk] = bmax;
    part_idx[r * 64 + blk] = bidx;
  }
}

kernel void dk_select_fin_k(device const float* logits [[buffer(0)]],
                            device const float* part_val [[buffer(1)]],
                            device const int32_t* part_idx [[buffer(2)]],
                            device const float* part_sum [[buffer(3)]],
                            device int32_t* drafts [[buffer(4)]],
                            device const int32_t* target [[buffer(5)]],
                            device float* logp [[buffer(6)]],
                            device float* pmax [[buffer(7)]],
                            constant SelectP& a [[buffer(8)]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint bid [[threadgroup_position_in_grid]]) {
  threadgroup float rv[2];
  threadgroup int ri[2];
  threadgroup float rs[2];
  const int r = int(bid);
  const int warp = int(tid >> 5), lane = int(tid & 31u);
  const float my_v = part_val[r * 64 + int(tid)];
  const int my_i = part_idx[r * 64 + int(tid)];
  float best = my_v;
  int bi = my_i;
  for (uint o = 16; o > 0; o >>= 1) {
    const float ob = simd_shuffle_xor(best, o);
    const int oi = simd_shuffle_xor(bi, o);
    if (ob > best || (ob == best && oi < bi)) { best = ob; bi = oi; }
  }
  if (lane == 0) { rv[warp] = best; ri[warp] = bi; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const bool take1 = (rv[1] > rv[0]) || (rv[1] == rv[0] && ri[1] < ri[0]);
  const float gm = take1 ? rv[1] : rv[0];
  const int gi = take1 ? ri[1] : ri[0];
  if (tid == 0) {
    drafts[size_t(r) * kMaxDraft + size_t(a.j - 1)] = (gi == 0x7fffffff) ? 0 : gi;
  }
  if (!a.has_target && !a.has_pmax) return;
  float s = part_sum[r * 64 + int(tid)] * exp(my_v - gm);
  s = simd_sum(s);
  if (lane == 0) rs[warp] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    const float t = rs[0] + rs[1];
    if (a.has_pmax) pmax[size_t(r) * kMaxDraft + size_t(a.j - 1)] = 1.0f / t;
    if (a.has_target) {
      const int tg = target[size_t(r) * size_t(a.target_ld) + size_t(a.j - 1)];
      float lp = -INFINITY;
      if (tg >= 0 && tg < kVocab) lp = logits[size_t(r) * kLogitsLd + size_t(tg)] - gm - log(t);
      logp[size_t(r) * kMaxDraft + size_t(a.j - 1)] = lp;
    }
  }
}
)msl";

constexpr const char* kLib = "metal_drafter";

}  // namespace

Status fuse_context(backend::Stream& s, const FuseArgs& a) {
  if (a.tokens <= 0) return Status::ok();
  struct {
    int32_t max_seqs, cm_slots, has_cm;
  } p{a.max_seqs, a.cm_slots, a.cm ? 1 : 0};
  mtl::BufferArg bufs[14] = {
      {0, a.h[0]},     {1, a.h[1]},     {2, a.h[2]},     {3, a.final_y},
      {4, a.tok_seq},  {5, a.tok_pos},  {6, a.tok_final},{7, a.alpha},
      {8, a.norm[0]},  {9, a.norm[1]},  {10, a.norm[2]}, {11, a.norm[3]},
      {12, a.fused},   {13, a.cm ? static_cast<const void*>(a.cm) : static_cast<const void*>(a.fused)},
  };
  mtl::BytesArg bytes[1] = {{14, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kDraftMsl;
  d.kernel_name = "dk_fuse_k";
  d.grid[0] = static_cast<uint32_t>(a.tokens);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 14;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status ctx_post(backend::Stream& s, const CtxPostArgs& a) {
  if (a.tokens <= 0) return Status::ok();
  struct {
    int32_t max_seqs, positions, ring;
  } p{a.max_seqs, a.positions, a.ring ? 1 : 0};
  mtl::BufferArg bufs[5] = {{0, a.kvraw}, {1, a.tok_seq}, {2, a.tok_pos}, {3, a.k_norm}, {4, a.ctx}};
  mtl::BytesArg bytes[1] = {{5, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kDraftMsl;
  d.kernel_name = "dk_ctx_post_k";
  d.grid[0] = static_cast<uint32_t>(a.tokens);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 5;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status block_input(backend::Stream& s, const BlockInputArgs& a) {
  struct {
    int32_t S, has_anchor;
  } p{a.S, a.anchor_ids ? 1 : 0};
  const void* dummy = a.x;
  mtl::BufferArg bufs[7] = {
      {0, a.row_seq},
      {1, a.anchor_ids ? static_cast<const void*>(a.anchor_ids) : dummy},
      {2, a.last_tok ? static_cast<const void*>(a.last_tok) : dummy},
      {3, a.embed},
      {4, a.embed_norm},
      {5, a.mask_embed},
      {6, a.x},
  };
  mtl::BytesArg bytes[1] = {{7, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kDraftMsl;
  d.kernel_name = "dk_block_input_k";
  d.grid[0] = static_cast<uint32_t>(a.rows * a.S);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 7;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status rmsnorm_rows(backend::Stream& s, const float* x, int rows, const float* w, uint16_t* out) {
  mtl::BufferArg bufs[3] = {{0, x}, {1, w}, {2, out}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kDraftMsl;
  d.kernel_name = "dk_rmsnorm_k";
  d.grid[0] = static_cast<uint32_t>(rows);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 3;
  return mtl::dispatch(s, d);
}

Status block_post(backend::Stream& s, const BlockPostArgs& a) {
  int32_t S = a.S;
  mtl::BufferArg bufs[4] = {{0, a.qkv}, {1, a.row_pos}, {2, a.q_norm}, {3, a.k_norm}};
  mtl::BytesArg bytes[1] = {{4, &S, sizeof(S)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kDraftMsl;
  d.kernel_name = "dk_block_post_k";
  d.grid[0] = static_cast<uint32_t>(a.rows * a.S);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 4;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status block_attention(backend::Stream& s, const BlockAttnArgs& a) {
  struct {
    int32_t S, max_seqs, positions, window, ring, causal;
  } p{a.S, a.max_seqs, a.positions, a.window, a.ring ? 1 : 0, a.causal ? 1 : 0};
  mtl::BufferArg bufs[5] = {{0, a.qkv}, {1, a.row_seq}, {2, a.row_pos}, {3, a.ctx}, {4, a.out}};
  mtl::BytesArg bytes[1] = {{5, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kDraftMsl;
  d.kernel_name = "dk_block_attn_k";
  d.grid[0] = static_cast<uint32_t>(a.rows);
  d.grid[1] = static_cast<uint32_t>(kDHeads);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 5;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status markov_z(backend::Stream& s, const MarkovZArgs& a) {
  struct {
    int32_t S, j, prev_ld, cm_slots, has_anchor, g_zero;
  } p{a.S, a.j, a.prev_ld, a.cm_slots, a.anchor_ids ? 1 : 0, a.g_zero ? 1 : 0};
  const void* dummy = a.z;
  mtl::BufferArg bufs[10] = {
      {0, a.row_seq},
      {1, a.row_pos},
      {2, a.anchor_ids ? static_cast<const void*>(a.anchor_ids) : dummy},
      {3, a.last_tok ? static_cast<const void*>(a.last_tok) : dummy},
      {4, a.prev ? static_cast<const void*>(a.prev) : dummy},
      {5, a.state ? static_cast<const void*>(a.state) : dummy},
      {6, a.code},
      {7, a.y},
      {8, a.cm ? static_cast<const void*>(a.cm) : dummy},
      {9, a.z},
  };
  mtl::BytesArg bytes[1] = {{10, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kDraftMsl;
  d.kernel_name = "dk_markov_z_k";
  d.grid[0] = static_cast<uint32_t>(a.rows);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 10;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status markov_cell(backend::Stream& s, const MarkovCellArgs& a) {
  struct {
    int32_t S, j;
  } p{a.S, a.j};
  mtl::BufferArg bufs[7] = {{0, a.rnn_out}, {1, a.rnn_bias}, {2, a.state}, {3, a.w_out},
                            {4, a.b_out},   {5, a.y},        {6, a.yhat}};
  mtl::BytesArg bytes[1] = {{7, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kDraftMsl;
  d.kernel_name = "dk_markov_cell_k";
  d.grid[0] = static_cast<uint32_t>((kDHidden + 63) / 64);
  d.grid[1] = static_cast<uint32_t>(a.rows);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 7;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status fill_verify_meta(backend::Stream& s, int rows, int T, const int32_t* d_row_seq, const int32_t* d_tok_pos,
                        int32_t* tok_meta, size_t cap) {
  const int total = rows * T;
  if (total <= 0 || total > 1024) return invalid_argument("metal dk::fill_verify_meta: bad args");
  struct {
    int32_t rows, T;
    uint64_t cap;
  } p{rows, T, static_cast<uint64_t>(cap)};
  mtl::BufferArg bufs[3] = {{0, d_row_seq}, {1, d_tok_pos}, {2, tok_meta}};
  mtl::BytesArg bytes[1] = {{3, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kDraftMsl;
  d.kernel_name = "dk_fill_verify_meta_k";
  d.grid[0] = 1;
  d.tg[0] = static_cast<uint32_t>((total + 63) & ~63);
  d.bufs = bufs;
  d.num_bufs = 3;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status select(backend::Stream& s, const SelectArgs& a) {
  struct {
    int32_t j, target_ld, has_target, has_pmax;
  } p{a.j, a.target_ld, a.target ? 1 : 0, a.pmax ? 1 : 0};
  const void* dummy = a.drafts;
  if (a.rows > 0) {
    const size_t nbytes = static_cast<size_t>(a.rows) * 64u * sizeof(float);
    void* pval = mtl::scratch_buffer(s, "dk_sel_val", nbytes);
    void* pidx = mtl::scratch_buffer(s, "dk_sel_idx", nbytes);
    void* psum = mtl::scratch_buffer(s, "dk_sel_sum", nbytes);
    if (pval && pidx && psum) {
      {
        mtl::BufferArg bufs[4] = {{0, a.logits}, {1, pval}, {2, pidx}, {3, psum}};
        mtl::BytesArg bytes[1] = {{4, &p, sizeof(p)}};
        mtl::Dispatch d;
        d.library_name = kLib;
        d.msl_source = kDraftMsl;
        d.kernel_name = "dk_select_part_k";
        d.grid[0] = 64;
        d.grid[1] = static_cast<uint32_t>(a.rows);
        d.tg[0] = 256;
        d.bufs = bufs;
        d.num_bufs = 4;
        d.bytes = bytes;
        d.num_bytes = 1;
        TS_RETURN_IF_ERROR(mtl::dispatch(s, d));
      }
      {
        mtl::BufferArg bufs[8] = {
            {0, a.logits},
            {1, pval},
            {2, pidx},
            {3, psum},
            {4, a.drafts},
            {5, a.target ? static_cast<const void*>(a.target) : dummy},
            {6, a.logp ? static_cast<const void*>(a.logp) : dummy},
            {7, a.pmax ? static_cast<const void*>(a.pmax) : dummy},
        };
        mtl::BytesArg bytes[1] = {{8, &p, sizeof(p)}};
        mtl::Dispatch d;
        d.library_name = kLib;
        d.msl_source = kDraftMsl;
        d.kernel_name = "dk_select_fin_k";
        d.grid[0] = static_cast<uint32_t>(a.rows);
        d.tg[0] = 64;
        d.bufs = bufs;
        d.num_bufs = 8;
        d.bytes = bytes;
        d.num_bytes = 1;
        return mtl::dispatch(s, d);
      }
    }
  }
  mtl::BufferArg bufs[5] = {
      {0, a.logits},
      {1, a.drafts},
      {2, a.target ? static_cast<const void*>(a.target) : dummy},
      {3, a.logp ? static_cast<const void*>(a.logp) : dummy},
      {4, a.pmax ? static_cast<const void*>(a.pmax) : dummy},
  };
  mtl::BytesArg bytes[1] = {{5, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kDraftMsl;
  d.kernel_name = "dk_select_k";
  d.grid[0] = static_cast<uint32_t>(a.rows);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 5;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status add_bias_slots(backend::Stream& s, const uint16_t* y, const float* b_out, uint16_t* y_bias,
                      int rows, int S, int k) {
  if (rows <= 0 || S <= 0 || k <= 0 || !y || !b_out || !y_bias)
    return invalid_argument("dk::add_bias_slots: bad arguments");
  struct { int32_t rows, S, k; } p{rows, S, k};
  mtl::BufferArg bufs[3] = {{0, y}, {1, b_out}, {2, y_bias}};
  mtl::BytesArg bytes[1] = {{3, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kDraftMsl;
  d.kernel_name = "dk_add_bias_slots_k";
  d.grid[0] = static_cast<uint32_t>(rows * k);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 3;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status markov_step_u(backend::Stream& s, const float* rnn_out, const float* rnn_bias, float* state,
                     uint16_t* u_out, int rows, int j) {
  if (rows <= 0 || j < 1 || !rnn_out || !rnn_bias || !state || !u_out)
    return invalid_argument("dk::markov_step_u: bad arguments");
  struct { int32_t rows, j; } p{rows, j};
  mtl::BufferArg bufs[4] = {{0, rnn_out}, {1, rnn_bias}, {2, state}, {3, u_out}};
  mtl::BytesArg bytes[1] = {{4, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kDraftMsl;
  d.kernel_name = "dk_markov_step_u_k";
  d.grid[0] = static_cast<uint32_t>(rows);
  d.tg[0] = kRank;
  d.bufs = bufs;
  d.num_bufs = 4;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status softcap_inplace(backend::Stream& s, float* logits, int rows) {
  if (rows <= 0 || !logits) return invalid_argument("dk::softcap_inplace: bad arguments");
  mtl::BufferArg bufs[1] = {{0, logits}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kDraftMsl;
  d.kernel_name = "dk_softcap_inplace_k";
  d.grid[0] = backend::div_up<uint32_t>(model::kVocab, 256 * 8);
  d.grid[1] = static_cast<uint32_t>(rows);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 1;
  return mtl::dispatch(s, d);
}

}  // namespace dk
}  // namespace spec
}  // namespace ts
