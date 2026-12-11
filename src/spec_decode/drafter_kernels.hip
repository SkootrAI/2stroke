// Device kernels of the DSpark drafter (spec_decode/drafter_kernels.h).
#include <cmath>

#include "backend/device_compat.h"
#include "blocks/inkling2/layout.h"
#include "spec_decode/drafter.h"
#include "spec_decode/drafter_kernels.h"

namespace ts {
namespace spec {
namespace dk {
namespace {

constexpr int H = kDHidden;  // 2304
constexpr int kPer = H / 256;  // 9 values per thread in 256-thread row kernels

TS_DEVICE float bf(uint32_t b) { return __uint_as_float(b << 16); }
TS_DEVICE uint16_t tobf(float f) {
  const uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
  return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
TS_DEVICE float rbf(float f) { return bf(tobf(f)); }

// Sum over the 256 threads of a block (8 warps); red has >= 8 floats. Every thread gets the sum.
TS_DEVICE float block_sum(float v, float* red) {
  for (int o = 16; o > 0; o >>= 1) v += ts_shfl_xor(v, o);
  ts_barrier();
  if (ts_lane() == 0) red[ts_warp()] = v;
  ts_barrier();
  float t = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) t += red[i];
  return t;
}
TS_DEVICE float warp_sum(float v) {
  for (int o = 16; o > 0; o >>= 1) v += ts_shfl_xor(v, o);
  return v;
}

// cos / sin of position * theta^(-2k/128) for the rotate-half pair k (0..63).
TS_DEVICE void rope_cs(int pos, int k, float* c, float* s) {
  // the angle in double, reduced to [0, 2 pi) before the fp32 sin / cos (exact to ~1e-7 at any position)
  const double inv = exp(-2.0 * k / kDHeadDim * 13.815510557964274);  // ln(1e6)
  const double ang = static_cast<double>(pos) * inv;
  const double two_pi = 6.283185307179586;
  const float red = static_cast<float>(ang - floor(ang / two_pi) * two_pi);
  sincosf(red, s, c);
}

// One 128-wide head held by a warp, 4 consecutive dims per lane (dims 4L..4L+3): per-head RMSNorm with
// weight w (bf16 rounding), then RoPE at `pos` (rotate-half: dim d < 64 pairs with d + 64; lane L < 16 pairs
// with lane L + 16), rounded to bf16 into out.
TS_DEVICE void head_norm_rope(const uint16_t* in, uint16_t* out, const float* w, int pos, bool rope) {
  const int L = static_cast<int>(ts_lane());
  float x[4];
  float ss = 0.0f;
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    x[e] = bf(in[4 * L + e]);
    ss += x[e] * x[e];
  }
  ss = warp_sum(ss);
  const float r = 1.0f / sqrtf(ss / static_cast<float>(kDHeadDim) + kDEps);
#pragma unroll
  for (int e = 0; e < 4; ++e) x[e] = rbf(x[e] * r * w[4 * L + e]);
  if (!rope) {
#pragma unroll
    for (int e = 0; e < 4; ++e) out[4 * L + e] = tobf(x[e]);
    return;
  }
  float p[4];
#pragma unroll
  for (int e = 0; e < 4; ++e) p[e] = ts_shfl_xor(x[e], 16);
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int d = 4 * L + e;
    const int k = d & 63;
    float c, s;
    rope_cs(pos, k, &c, &s);
    // first half: x1 c - x2 s; second half: x2 c + x1 s (x2 = this lane's value, x1 = the partner's)
    const float v = d < 64 ? x[e] * c - p[e] * s : x[e] * c + p[e] * s;
    out[d] = tobf(v);
  }
}

// ---- fuse ----
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) fuse_kernel(FuseArgs a) {
  TS_SHARED float red[8];
  const int t = static_cast<int>(ts_block_x());
  const int tid = static_cast<int>(ts_thread_x());
  float hv[4][kPer];
  const int fr = a.tok_final[t];
#pragma unroll
  for (int e = 0; e < kPer; ++e) {
    const int d = tid + 256 * e;
    for (int j = 0; j < 3; ++j) hv[j][e] = bf(a.h[j][static_cast<size_t>(t) * H + d]);
    hv[3][e] = bf(a.final_y[static_cast<size_t>(fr) * H + d]);
  }
  const int seq = a.tok_seq[t], pos = a.tok_pos[t];
  for (int c = 0; c < 4; ++c) {
    float f[kPer];
    float ss = 0.0f;
#pragma unroll
    for (int e = 0; e < kPer; ++e) {
      float v = a.alpha[c * 4 + 0] * hv[0][e];
      v = fmaf(a.alpha[c * 4 + 1], hv[1][e], v);
      v = fmaf(a.alpha[c * 4 + 2], hv[2][e], v);
      v = fmaf(a.alpha[c * 4 + 3], hv[3][e], v);
      f[e] = v;
      ss += v * v;
    }
    ss = block_sum(ss, red);
    const float r = 1.0f / sqrtf(ss / static_cast<float>(H) + kDEps);
    uint16_t* o = a.fused + (static_cast<size_t>(t) * 4 + c) * H;
    uint16_t* cmo = (c == 3 && seq >= 0 && seq < a.max_seqs && a.cm)
                        ? a.cm + (static_cast<size_t>(seq) * a.cm_slots + pos % a.cm_slots) * H
                        : nullptr;
#pragma unroll
    for (int e = 0; e < kPer; ++e) {
      const int d = tid + 256 * e;
      const uint16_t b = tobf(f[e] * r * a.norm[c][d]);
      o[d] = b;
      if (cmo) cmo[d] = b;
    }
  }
}

// ---- context K / V ----
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) ctx_post_kernel(CtxPostArgs a) {
  const int t = static_cast<int>(ts_block_x());
  const int seq = a.tok_seq[t], pos = a.tok_pos[t];
  if (seq < 0 || seq >= a.max_seqs || pos < 0) return;
  const int slot = a.ring ? (pos & (a.positions - 1)) : pos;
  if (slot >= a.positions) return;
  uint16_t* dst = a.ctx + (static_cast<size_t>(seq) * a.positions + slot) * 2 * kDKv;
  const uint16_t* src = a.kvraw + static_cast<size_t>(t) * 2 * kDKv;
  const int g = static_cast<int>(ts_warp());  // 8 warps = 8 kv heads
  head_norm_rope(src + g * kDHeadDim, dst + g * kDHeadDim, a.k_norm, pos, true);
  for (int i = static_cast<int>(ts_thread_x()); i < kDKv; i += 256) dst[kDKv + i] = src[kDKv + i];
}

// ---- block input ----
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) block_input_kernel(BlockInputArgs a) {
  TS_SHARED float red[8];
  const int row = static_cast<int>(ts_block_x());  // r * S + i
  const int r = row / a.S, i = row % a.S;
  const int tid = static_cast<int>(ts_thread_x());
  float* x = a.x + static_cast<size_t>(row) * H;
  if (i > 0) {
    for (int e = 0; e < kPer; ++e) x[tid + 256 * e] = a.mask_embed[tid + 256 * e];
    return;
  }
  int id = a.anchor_ids ? a.anchor_ids[r] : a.last_tok[a.row_seq[r]];
  if (id < 0 || id >= model::kVocabEmbed) id = 0;
  const uint16_t* er = a.embed + static_cast<size_t>(id) * H;
  float v[kPer];
  float ss = 0.0f;
  for (int e = 0; e < kPer; ++e) {
    v[e] = bf(er[tid + 256 * e]);
    ss += v[e] * v[e];
  }
  ss = block_sum(ss, red);
  const float rr = 1.0f / sqrtf(ss / static_cast<float>(H) + kDEps);
  for (int e = 0; e < kPer; ++e) x[tid + 256 * e] = rbf(a.embed_norm[tid + 256 * e] * (v[e] * rr));
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) rmsnorm_kernel(const float* x, const float* w, uint16_t* out) {
  TS_SHARED float red[8];
  const int row = static_cast<int>(ts_block_x());
  const int tid = static_cast<int>(ts_thread_x());
  const float* xr = x + static_cast<size_t>(row) * H;
  float v[kPer];
  float ss = 0.0f;
  for (int e = 0; e < kPer; ++e) {
    v[e] = xr[tid + 256 * e];
    ss += v[e] * v[e];
  }
  ss = block_sum(ss, red);
  const float rr = 1.0f / sqrtf(ss / static_cast<float>(H) + kDEps);
  for (int e = 0; e < kPer; ++e) out[static_cast<size_t>(row) * H + tid + 256 * e] = tobf(v[e] * rr * w[tid + 256 * e]);
}

// ---- block q / k norm + RoPE ----
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) block_post_kernel(BlockPostArgs a) {
  const int row = static_cast<int>(ts_block_x());
  const int r = row / a.S, i = row % a.S;
  const int pos = a.row_pos[r] + i;
  uint16_t* q = a.qkv + static_cast<size_t>(row) * kDQkv;
  // 32 heads (24 q, 8 k) over 8 warps
  for (int hh = static_cast<int>(ts_warp()); hh < kDHeads + kDKvHeads; hh += 8) {
    uint16_t* p = hh < kDHeads ? q + hh * kDHeadDim : q + kDQ + (hh - kDHeads) * kDHeadDim;
    head_norm_rope(p, p, hh < kDHeads ? a.q_norm : a.k_norm, pos, true);
  }
}

// ---- block attention ----
constexpr int kKT = 64;           // keys per tile
constexpr int kKPad = kDHeadDim + 2;  // LDS row stride (bank spread)

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) block_attn_kernel(BlockAttnArgs a) {
  TS_SHARED float qs[kMaxSlots][kDHeadDim];
  TS_SHARED uint16_t ks[kKT][kKPad];
  TS_SHARED uint16_t vs[kKT][kDHeadDim];
  TS_SHARED float sc[kMaxSlots][kKT];
  TS_SHARED float mrun[kMaxSlots], lrun[kMaxSlots], corr[kMaxSlots];
  const int r = static_cast<int>(ts_block_x());
  const int h = static_cast<int>(ts_block_y());
  const int g = h / 3;
  const int tid = static_cast<int>(ts_thread_x());
  const int S = a.S;
  const int seq = a.row_seq[r];
  const int p = a.row_pos[r];
  const uint16_t* qkv = a.qkv + static_cast<size_t>(r) * S * kDQkv;
  for (int e = tid; e < S * kDHeadDim; e += 256) {
    const int s = e / kDHeadDim, d = e % kDHeadDim;
    qs[s][d] = bf(qkv[static_cast<size_t>(s) * kDQkv + h * kDHeadDim + d]);
  }
  if (tid < kMaxSlots) {
    mrun[tid] = -INFINITY;
    lrun[tid] = 0.0f;
  }
  const bool ctx_ok = seq >= 0 && seq < a.max_seqs;
  const int lo = a.window > 0 ? max(0, p - a.window + 1) : 0;
  const int nctx = ctx_ok ? max(0, p - lo) : 0;
  const int n = nctx + S;
  const float scale = 0.08838834764831845f;  // 1 / sqrt(128)
  // accumulators: thread -> dim d = tid & 127, queries qh = tid >> 7, qh + 2, ...
  const int d = tid & 127, qh = tid >> 7;
  float acc[5] = {0, 0, 0, 0, 0};
  for (int k0 = 0; k0 < n; k0 += kKT) {
    ts_barrier();
    // load the tile: 64 keys x 128 dims of K and V, 8 elements per thread-step
    for (int e = tid; e < kKT * (kDHeadDim / 8); e += 256) {
      const int kk = e / (kDHeadDim / 8), c8 = (e % (kDHeadDim / 8)) * 8;
      const int u = k0 + kk;
      uint4 kv4 = make_uint4(0, 0, 0, 0), vv4 = make_uint4(0, 0, 0, 0);
      if (u < nctx) {
        const int t = lo + u;
        const int slot = a.ring ? (t & (a.positions - 1)) : t;
        const uint16_t* base = a.ctx + (static_cast<size_t>(seq) * a.positions + slot) * 2 * kDKv + g * kDHeadDim + c8;
        kv4 = *reinterpret_cast<const uint4*>(base);
        vv4 = *reinterpret_cast<const uint4*>(base + kDKv);
      } else if (u < n) {
        const uint16_t* base = qkv + static_cast<size_t>(u - nctx) * kDQkv + kDQ + g * kDHeadDim + c8;
        kv4 = *reinterpret_cast<const uint4*>(base);
        vv4 = *reinterpret_cast<const uint4*>(base + kDKv);
      }
      const uint32_t kw[4] = {kv4.x, kv4.y, kv4.z, kv4.w};
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        ks[kk][c8 + 2 * w] = static_cast<uint16_t>(kw[w] & 0xffffu);
        ks[kk][c8 + 2 * w + 1] = static_cast<uint16_t>(kw[w] >> 16);
      }
      *reinterpret_cast<uint4*>(&vs[kk][c8]) = vv4;
    }
    ts_barrier();
    // scores
    {
      const int kk = tid & (kKT - 1);
      const int u = k0 + kk;
      for (int s = tid >> 6; s < S; s += 4) {
        float dot = 0.0f;
        for (int e = 0; e < kDHeadDim; ++e) dot = fmaf(qs[s][e], bf(ks[kk][e]), dot);
        bool vis = u < n;
        if (vis && a.causal && u >= nctx && (u - nctx) > s) vis = false;
        sc[s][kk] = vis ? dot * scale : -INFINITY;
      }
    }
    ts_barrier();
    // online softmax per query (warp w: queries w, w + 8)
    for (int s = static_cast<int>(ts_warp()); s < S; s += 8) {
      const int L = static_cast<int>(ts_lane());
      float m = fmaxf(sc[s][L], sc[s][L + 32]);
      for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, ts_shfl_xor(m, o));
      const float mold = mrun[s];
      const float mnew = fmaxf(mold, m);
      const float p0 = mnew == -INFINITY ? 0.0f : expf(sc[s][L] - mnew);
      const float p1 = mnew == -INFINITY ? 0.0f : expf(sc[s][L + 32] - mnew);
      sc[s][L] = p0;
      sc[s][L + 32] = p1;
      const float sum = warp_sum(p0 + p1);
      if (L == 0) {
        const float c = mold == -INFINITY ? 0.0f : expf(mold - mnew);
        corr[s] = c;
        lrun[s] = lrun[s] * c + sum;
        mrun[s] = mnew;
      }
    }
    ts_barrier();
    for (int q = qh, qi = 0; q < S; q += 2, ++qi) {
      float v = acc[qi] * corr[q];
      for (int kk = 0; kk < kKT; ++kk) v = fmaf(sc[q][kk], bf(vs[kk][d]), v);
      acc[qi] = v;
    }
  }
  for (int q = qh, qi = 0; q < S; q += 2, ++qi) {
    const float l = lrun[q];
    a.out[(static_cast<size_t>(r) * S + q) * kDQ + h * kDHeadDim + d] = tobf(l > 0.0f ? acc[qi] / l : 0.0f);
  }
}

// ---- Markov ----
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) markov_z_kernel(MarkovZArgs a) {
  const int r = static_cast<int>(ts_block_x());
  const int tid = static_cast<int>(ts_thread_x());
  uint16_t* z = a.z + static_cast<size_t>(r) * kZ;
  const int seq = a.row_seq[r];
  int prev = a.j == 1 ? (a.anchor_ids ? a.anchor_ids[r] : a.last_tok[seq]) : a.prev[static_cast<size_t>(r) * a.prev_ld + a.j - 2];
  if (prev < 0 || prev >= model::kVocabEmbed) prev = 0;
  z[tid] = a.j == 1 ? 0 : tobf(a.state[static_cast<size_t>(r) * kRank + tid]);
  z[kRank + tid] = a.code[static_cast<size_t>(prev) * kRank + tid];
  const uint16_t* y = a.y + (static_cast<size_t>(r) * a.S + a.j) * H;
  const int p = a.row_pos[r];
  const uint16_t* gsrc = (a.g_zero || p < 1 || seq < 0) ? nullptr
                                                        : a.cm + (static_cast<size_t>(seq) * a.cm_slots + (p - 1) % a.cm_slots) * H;
  for (int e = tid; e < H; e += 256) {
    z[2 * kRank + e] = y[e];
    z[2 * kRank + H + e] = gsrc ? gsrc[e] : 0;
  }
}

constexpr int kCellRows = 64;  // output rows of hidden_out per workgroup

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) markov_cell_kernel(MarkovCellArgs a) {
  TS_SHARED float to[kRank];
  const int r = static_cast<int>(ts_block_y());
  const int tid = static_cast<int>(ts_thread_x());
  const float* ro = a.rnn_out + static_cast<size_t>(r) * 3 * kRank;
  {
    const float o = rbf(ro[2 * kRank + tid] + a.rnn_bias[2 * kRank + tid]);
    to[tid] = rbf(tanhf(o));
  }
  if (ts_block_x() == 0) {
    const float g = rbf(ro[tid] + a.rnn_bias[tid]);
    const float c = rbf(ro[kRank + tid] + a.rnn_bias[kRank + tid]);
    const float sg = 1.0f / (1.0f + expf(-g));
    const float sold = a.j == 1 ? 0.0f : a.state[static_cast<size_t>(r) * kRank + tid];
    a.state[static_cast<size_t>(r) * kRank + tid] = sg * sold + (1.0f - sg) * tanhf(c);
  }
  ts_barrier();
  const int L = static_cast<int>(ts_lane());
  const uint16_t* y = a.y + (static_cast<size_t>(r) * a.S + a.j) * H;
  for (int n = static_cast<int>(ts_block_x()) * kCellRows + static_cast<int>(ts_warp()); n < min(H, (static_cast<int>(ts_block_x()) + 1) * kCellRows); n += 8) {
    const uint4 w4 = *reinterpret_cast<const uint4*>(a.w_out + static_cast<size_t>(n) * kRank + L * 8);
    const uint32_t ww[4] = {w4.x, w4.y, w4.z, w4.w};
    float acc = 0.0f;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      acc = fmaf(bf(ww[e] & 0xffffu), to[L * 8 + 2 * e], acc);
      acc = fmaf(bf(ww[e] >> 16), to[L * 8 + 2 * e + 1], acc);
    }
    acc = warp_sum(acc);
    if (L == 0) {
      const float lin = rbf(acc + a.b_out[n]);
      a.yhat[static_cast<size_t>(r) * H + n] = tobf(bf(y[n]) + lin);
    }
  }
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) add_bias_slots_kernel(const uint16_t* y, const float* b_out, uint16_t* y_bias,
                                                           int rows, int S, int k) {
  const int slot = static_cast<int>(ts_block_x());  // 0 .. rows*k - 1
  if (slot >= rows * k) return;
  const int j = slot / rows + 1;  // 1..k
  const int r = slot % rows;
  const uint16_t* src = y + (static_cast<size_t>(r) * S + j) * H;
  uint16_t* dst = y_bias + static_cast<size_t>(slot) * H;
  for (int h = static_cast<int>(ts_thread_x()); h < H; h += 256) {
    dst[h] = tobf(bf(src[h]) + b_out[h]);
  }
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) markov_step_u_kernel(const float* rnn_out, const float* rnn_bias, float* state,
                                                          uint16_t* u_out, int rows, int j) {
  const int r = static_cast<int>(ts_block_x());
  const int tid = static_cast<int>(ts_thread_x());
  if (r >= rows || tid >= kRank) return;
  const float* ro = rnn_out + static_cast<size_t>(r) * 3 * kRank;
  const float g = rbf(ro[tid] + rnn_bias[tid]);
  const float c = rbf(ro[kRank + tid] + rnn_bias[kRank + tid]);
  const float o = rbf(ro[2 * kRank + tid] + rnn_bias[2 * kRank + tid]);
  const float sg = 1.0f / (1.0f + expf(-g));
  const float sold = j == 1 ? 0.0f : state[static_cast<size_t>(r) * kRank + tid];
  state[static_cast<size_t>(r) * kRank + tid] = sg * sold + (1.0f - sg) * tanhf(c);
  u_out[static_cast<size_t>(r) * kRank + tid] = tobf(tanhf(o));
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) softcap_inplace_kernel(float* logits) {
  const size_t row = ts_block_y();
  for (int i = static_cast<int>(ts_global_x()); i < model::kVocab; i += static_cast<int>(ts_grid_stride_x())) {
    const float v = logits[row * model::kLogitsLd + i];
    logits[row * model::kLogitsLd + i] = model::kLogitCap * tanhf(v / model::kLogitCap);
  }
}

// ---- select ----
TS_GLOBAL void TS_LAUNCH_BOUNDS(1024) select_kernel(SelectArgs a) {
  TS_SHARED float rv[32];
  TS_SHARED int ri[32];
  TS_SHARED float bmax;
  const int r = static_cast<int>(ts_block_x());
  const int tid = static_cast<int>(ts_thread_x());
  const float* l = a.logits + static_cast<size_t>(r) * model::kLogitsLd;
  float best = -INFINITY;
  int bi = 0x7fffffff;
  for (int v = tid; v < model::kVocab; v += 1024) {
    const float x = l[v];
    if (x > best || (x == best && v < bi)) {
      best = x;
      bi = v;
    }
  }
  for (int o = 16; o > 0; o >>= 1) {
    const float ob = ts_shfl_xor(best, o);
    const int oi = ts_shfl_xor(bi, o);
    if (ob > best || (ob == best && oi < bi)) {
      best = ob;
      bi = oi;
    }
  }
  if (ts_lane() == 0) {
    rv[ts_warp()] = best;
    ri[ts_warp()] = bi;
  }
  ts_barrier();
  if (tid == 0) {
    float b = rv[0];
    int i0 = ri[0];
    for (int w = 1; w < 32; ++w)
      if (rv[w] > b || (rv[w] == b && ri[w] < i0)) {
        b = rv[w];
        i0 = ri[w];
      }
    a.drafts[static_cast<size_t>(r) * kMaxDraft + a.j - 1] = i0 == 0x7fffffff ? 0 : i0;
    bmax = b;
  }
  if (!a.target && !a.pmax) return;
  ts_barrier();
  const float m = bmax;
  float s = 0.0f;
  for (int v = tid; v < model::kVocab; v += 1024) s += expf(l[v] - m);
  s = warp_sum(s);
  ts_barrier();
  if (ts_lane() == 0) rv[ts_warp()] = s;
  ts_barrier();
  if (tid == 0) {
    float t = 0.0f;
    for (int w = 0; w < 32; ++w) t += rv[w];
    if (a.pmax) a.pmax[static_cast<size_t>(r) * kMaxDraft + a.j - 1] = 1.0f / t;
    if (a.target) {
      const int tg = a.target[static_cast<size_t>(r) * a.target_ld + a.j - 1];
      float lp = -INFINITY;
      if (tg >= 0 && tg < model::kVocab) lp = l[tg] - m - logf(t);
      a.logp[static_cast<size_t>(r) * kMaxDraft + a.j - 1] = lp;
    }
  }
}

}  // namespace

Status fuse_context(backend::Stream& s, const FuseArgs& a) {
  if (a.tokens <= 0) return Status::ok();
  if (!a.h[0] || !a.h[1] || !a.h[2] || !a.final_y || !a.tok_seq || !a.tok_pos || !a.tok_final || !a.alpha || !a.fused ||
      !a.norm[0] || !a.norm[1] || !a.norm[2] || !a.norm[3] || a.cm_slots <= 0)
    return invalid_argument("dk::fuse_context: bad arguments");
  return TS_LAUNCH(fuse_kernel, dim3(a.tokens), dim3(256), 0, s, a);
}

Status ctx_post(backend::Stream& s, const CtxPostArgs& a) {
  if (a.tokens <= 0) return Status::ok();
  if (!a.kvraw || !a.tok_seq || !a.tok_pos || !a.k_norm || !a.ctx || a.positions <= 0 ||
      (a.ring && (a.positions & (a.positions - 1))))
    return invalid_argument("dk::ctx_post: bad arguments");
  return TS_LAUNCH(ctx_post_kernel, dim3(a.tokens), dim3(256), 0, s, a);
}

Status block_input(backend::Stream& s, const BlockInputArgs& a) {
  if (a.rows <= 0 || a.S <= 0 || !a.row_seq || (!a.anchor_ids && !a.last_tok) || !a.embed || !a.embed_norm || !a.mask_embed || !a.x)
    return invalid_argument("dk::block_input: bad arguments");
  return TS_LAUNCH(block_input_kernel, dim3(a.rows * a.S), dim3(256), 0, s, a);
}

Status rmsnorm_rows(backend::Stream& s, const float* x, int rows, const float* w, uint16_t* out) {
  if (!x || !w || !out || rows <= 0) return invalid_argument("dk::rmsnorm_rows: bad arguments");
  return TS_LAUNCH(rmsnorm_kernel, dim3(rows), dim3(256), 0, s, x, w, out);
}

Status block_post(backend::Stream& s, const BlockPostArgs& a) {
  if (!a.qkv || a.rows <= 0 || a.S <= 0 || !a.row_pos || !a.q_norm || !a.k_norm) return invalid_argument("dk::block_post: bad arguments");
  return TS_LAUNCH(block_post_kernel, dim3(a.rows * a.S), dim3(256), 0, s, a);
}

Status block_attention(backend::Stream& s, const BlockAttnArgs& a) {
  if (!a.qkv || !a.out || a.rows <= 0 || a.S <= 0 || a.S > kMaxSlots || !a.row_seq || !a.row_pos || !a.ctx || a.positions <= 0)
    return invalid_argument("dk::block_attention: bad arguments");
  return TS_LAUNCH(block_attn_kernel, dim3(a.rows, kDHeads), dim3(256), 0, s, a);
}

Status markov_z(backend::Stream& s, const MarkovZArgs& a) {
  if (a.rows <= 0 || a.j < 1 || !a.row_seq || !a.row_pos || (a.j == 1 && !a.anchor_ids && !a.last_tok) ||
      (a.j > 1 && (!a.prev || !a.state)) || !a.code || !a.y || (!a.g_zero && !a.cm) || !a.z)
    return invalid_argument("dk::markov_z: bad arguments");
  return TS_LAUNCH(markov_z_kernel, dim3(a.rows), dim3(256), 0, s, a);
}

Status markov_cell(backend::Stream& s, const MarkovCellArgs& a) {
  if (a.rows <= 0 || !a.rnn_out || !a.rnn_bias || !a.state || !a.w_out || !a.b_out || !a.y || !a.yhat)
    return invalid_argument("dk::markov_cell: bad arguments");
  return TS_LAUNCH(markov_cell_kernel, dim3((H + kCellRows - 1) / kCellRows, a.rows), dim3(256), 0, s, a);
}

Status add_bias_slots(backend::Stream& s, const uint16_t* y, const float* b_out, uint16_t* y_bias,
                      int rows, int S, int k) {
  if (rows <= 0 || S <= 0 || k <= 0 || !y || !b_out || !y_bias)
    return invalid_argument("dk::add_bias_slots: bad arguments");
  return TS_LAUNCH(add_bias_slots_kernel, dim3(rows * k), dim3(256), 0, s, y, b_out, y_bias, rows, S, k);
}

Status markov_step_u(backend::Stream& s, const float* rnn_out, const float* rnn_bias, float* state,
                     uint16_t* u_out, int rows, int j) {
  if (rows <= 0 || j < 1 || !rnn_out || !rnn_bias || !state || !u_out)
    return invalid_argument("dk::markov_step_u: bad arguments");
  return TS_LAUNCH(markov_step_u_kernel, dim3(rows), dim3(kRank), 0, s, rnn_out, rnn_bias, state, u_out, rows, j);
}

Status softcap_inplace(backend::Stream& s, float* logits, int rows) {
  if (rows <= 0 || !logits) return invalid_argument("dk::softcap_inplace: bad arguments");
  const int blocks = static_cast<int>(backend::div_up(model::kVocab, 256 * 8));
  return TS_LAUNCH(softcap_inplace_kernel, dim3(blocks, rows), dim3(256), 0, s, logits);
}

TS_GLOBAL void fill_verify_meta_kernel(int rows, int T, const int32_t* d_row_seq, const int32_t* d_tok_pos,
                                       int32_t* tok_meta, size_t cap) {
  const int t = static_cast<int>(ts_thread_x());
  const int total = rows * T;
  if (t >= total) return;
  const int b = t / T;
  const int i = t % T;
  tok_meta[t] = d_row_seq[b];
  tok_meta[cap + t] = d_tok_pos[t];
  tok_meta[2 * cap + t] = i * rows + b;
}

Status fill_verify_meta(backend::Stream& s, int rows, int T, const int32_t* d_row_seq, const int32_t* d_tok_pos,
                        int32_t* tok_meta, size_t cap) {
  const int total = rows * T;
  if (total <= 0 || total > 1024 || !d_row_seq || !d_tok_pos || !tok_meta)
    return invalid_argument("dk::fill_verify_meta: bad arguments");
  const int threads = (total + 63) & ~63;
  return TS_LAUNCH(fill_verify_meta_kernel, dim3(1), dim3(threads), 0, s, rows, T, d_row_seq, d_tok_pos, tok_meta, cap);
}

Status select(backend::Stream& s, const SelectArgs& a) {
  if (a.rows <= 0 || a.j < 1 || a.j > kMaxDraft || !a.logits || !a.drafts || (a.target && !a.logp))
    return invalid_argument("dk::select: bad arguments");
  return TS_LAUNCH(select_kernel, dim3(a.rows), dim3(1024), 0, s, a);
}

}  // namespace dk
}  // namespace spec
}  // namespace ts
