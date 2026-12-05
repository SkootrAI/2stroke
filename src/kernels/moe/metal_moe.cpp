// Apple Metal implementation of ts::kernels::moe (moe.h + blocks/inkling2/layout.h).
#include "kernels/moe/moe.h"

#include <algorithm>
#include <cstring>

#include "backend/metal/metal_backend.h"

namespace ts {
namespace kernels {
namespace moe {
namespace {

namespace mtl = ts::backend::metal;
using namespace ::ts::model;

constexpr const char* kMoeMsl = R"msl(
#include <metal_stdlib>
using namespace metal;

constant int kHidden = 2304;
constant int kInter = 1152;
constant int kExperts = 128;
constant int kTopK = 8;
constant float kRmsEps = 1e-6f;
constant float kDepthScale = 0.020833333333333332f;
constant float kStaticConvDiv = 2.23606797749979f;
constant int kConvSlots = 48;
constant int kConvFrames = 4;
constant int kConvWidth = 6656;
constant int kConvOffMlp = 4352;

inline float bf16_to_f32(uint16_t b) { return as_type<float>(uint32_t(b) << 16); }
inline uint16_t f32_to_bf16(float f) {
  uint32_t u = as_type<uint32_t>(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t(0x7fc0u);
  return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
inline float round_bf16(float f) { return bf16_to_f32(f32_to_bf16(f)); }
inline float sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }

inline float softcap_swiglu(float g, float u) {
  const float gc = 4.0f * tanh(g * 0.25f);
  const float uc = 25.0f * tanh(u * 0.04f);
  return round_bf16(gc * sigmoid_f(g) * uc);
}

inline float e4m3_to_f32(uint32_t b) {
  const uint32_t s = (b & 0x80u) << 24;
  const uint32_t e = (b >> 3) & 0xfu;
  const uint32_t m = b & 0x7u;
  if (e == 0u) {
    if (m == 0u) return as_type<float>(s);
    const float v = float(m) * (1.0f / 512.0f);
    return s ? -v : v;
  }
  return as_type<float>(s | ((e + 120u) << 23) | (m << 20));
}
inline float ue8m0_to_f32(uint8_t s) { return as_type<float>(uint32_t(s) << 23); }

constant float kE2M1[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

// ---- Route stage 1: optional depth read + router logits + top-8 + xh copy ----
struct RouteParams {
  int32_t tokens;
  int32_t has_live;
  int32_t has_tok_row;
  int32_t has_depth;
  int32_t nblocks;
  int32_t has_x_out;
  int32_t has_xh;
  int32_t tile_tokens;
  int32_t max_tiles;
};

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

// 1 TG of 256 threads per token t: computes x (optional depth read), router logits[128], top-8 ascending, writes xh.
kernel void moe_route_tok_k(device const int32_t* live_tokens [[buffer(0)]],
                            device const int32_t* tok_row [[buffer(1)]],
                            device const uint16_t* x_in [[buffer(2)]],
                            device const uint16_t* b0 [[buffer(3)]],
                            device const uint16_t* b1 [[buffer(4)]],
                            device const uint16_t* b2 [[buffer(5)]],
                            device const uint16_t* b3 [[buffer(6)]],
                            device const float* h_in [[buffer(7)]],
                            device const float* mlp_query [[buffer(8)]],
                            device const float* mlp_norm [[buffer(9)]],
                            device uint16_t* x_out [[buffer(10)]],
                            device const uint16_t* router [[buffer(11)]],
                            device const float* bias [[buffer(12)]],
                            device half* xh [[buffer(13)]],
                            device float* logits [[buffer(14)]],
                            device int32_t* topk_expert [[buffer(15)]],
                            device float* topk_weight [[buffer(16)]],
                            constant RouteParams& p [[buffer(17)]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint bid [[threadgroup_position_in_grid]]) {
  threadgroup float x_s[kHidden];
  threadgroup float lg_s[kExperts];
  threadgroup float red[8 * 5];

  const int t = int(bid);
  if (t >= p.tokens) return;
  const bool live = (!p.has_live || t < live_tokens[0]) && (!p.has_tok_row || tok_row[t] >= 0);
  if (!live) {
    if (int(tid) < kTopK) {
      topk_expert[t * kTopK + int(tid)] = -1;
      topk_weight[t * kTopK + int(tid)] = 0.0f;
    }
    return;
  }

  if (p.has_depth) {
    float s[5][9];
    for (int j = 0; j < 5; ++j) {
      if (j < p.nblocks) {
        device const uint16_t* bp = (j == 0) ? b0 : ((j == 1) ? b1 : ((j == 2) ? b2 : b3));
        for (int i = 0; i < 9; ++i) s[j][i] = bf16_to_f32(bp[size_t(t) * kHidden + tid + 256u * uint(i)]);
      } else if (j == p.nblocks) {
        for (int i = 0; i < 9; ++i) s[j][i] = h_in[size_t(t) * kHidden + tid + 256u * uint(i)];
      } else {
        for (int i = 0; i < 9; ++i) s[j][i] = 0.0f;
      }
    }
    const int ns = p.nblocks + 1;
    float ss[5];
    for (int j = 0; j < 5; ++j) {
      ss[j] = 0.0f;
      for (int i = 0; i < 9; ++i) ss[j] = fma(s[j][i], s[j][i], ss[j]);
    }
    block_sum_n<5>(ss, red, tid);
    for (int j = 0; j < ns; ++j) {
      const float r = 1.0f / sqrt(ss[j] / float(kHidden) + kRmsEps);
      for (int i = 0; i < 9; ++i) s[j][i] *= r;
    }
    float d[5];
    for (int j = 0; j < 5; ++j) {
      float acc = 0.0f;
      if (j < ns) {
        for (int i = 0; i < 9; ++i) acc = fma(mlp_query[tid + 256u * uint(i)], s[j][i], acc);
      }
      d[j] = acc;
    }
    block_sum_n<5>(d, red, tid);
    float mx = -INFINITY;
    float ew[5];
    for (int j = 0; j < 5; ++j) {
      ew[j] = d[j] * kDepthScale;
      if (j < ns) mx = max(mx, ew[j]);
    }
    float esum = 0.0f;
    for (int j = 0; j < 5; ++j) {
      ew[j] = j < ns ? exp(ew[j] - mx) : 0.0f;
      esum += ew[j];
    }
    float y[9];
    float yss[1] = {0.0f};
    for (int i = 0; i < 9; ++i) {
      float v = 0.0f;
      for (int j = 0; j < ns; ++j) v += (ew[j] / esum) * s[j][i];
      y[i] = v;
      yss[0] = fma(v, v, yss[0]);
    }
    block_sum_n<1>(yss, red, tid);
    const float yr = 1.0f / sqrt(yss[0] / float(kHidden) + kRmsEps);
    for (int i = 0; i < 9; ++i) {
      const uint c = tid + 256u * uint(i);
      const uint16_t b = f32_to_bf16(mlp_norm[c] * (y[i] * yr));
      const float xf = bf16_to_f32(b);
      x_s[c] = xf;
      if (p.has_x_out) x_out[size_t(t) * kHidden + c] = b;
      if (p.has_xh) xh[size_t(t) * kHidden + c] = half(xf);
    }
  } else {
    device const uint16_t* xr = x_in + size_t(t) * kHidden;
    for (int i = 0; i < 9; ++i) {
      const uint c = tid + 256u * uint(i);
      const float xf = bf16_to_f32(xr[c]);
      x_s[c] = xf;
      if (p.has_xh) xh[size_t(t) * kHidden + c] = half(xf);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Router GEMV: 8 warps compute 128 logits (16 experts per warp)
  const int warp = int(tid >> 5);
  const int lane = int(tid & 31u);
  for (int e = warp; e < kExperts; e += 8) {
    device const uint16_t* rr = router + size_t(e) * kHidden;
    float acc = 0.0f;
    for (int c = lane * 8; c < kHidden; c += 256) {
      const uint4 rv = *reinterpret_cast<device const uint4*>(rr + c);
      acc = fma(as_type<float>(rv.x << 16), x_s[c + 0], acc);
      acc = fma(as_type<float>(rv.x & 0xffff0000u), x_s[c + 1], acc);
      acc = fma(as_type<float>(rv.y << 16), x_s[c + 2], acc);
      acc = fma(as_type<float>(rv.y & 0xffff0000u), x_s[c + 3], acc);
      acc = fma(as_type<float>(rv.z << 16), x_s[c + 4], acc);
      acc = fma(as_type<float>(rv.z & 0xffff0000u), x_s[c + 5], acc);
      acc = fma(as_type<float>(rv.w << 16), x_s[c + 6], acc);
      acc = fma(as_type<float>(rv.w & 0xffff0000u), x_s[c + 7], acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) {
      lg_s[e] = acc;
      logits[size_t(t) * kExperts + size_t(e)] = acc;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Parallel top-8 selection across 128 threads (4 warps of 32 lanes)
  threadgroup float wk[4];
  threadgroup int we[4];
  threadgroup int chosen_e_s[kTopK];
  threadgroup float chosen_s_s[kTopK];
  const bool in128 = int(tid) < kExperts;
  const float my_sig = in128 ? sigmoid_f(lg_s[tid]) : 0.0f;
  const float my_key0 = in128 ? (my_sig + bias[tid]) : -INFINITY;
  bool active = in128;
  for (int k = 0; k < kTopK; ++k) {
    float bk = active ? my_key0 : -INFINITY;
    int be = int(tid);
    for (uint o = 16; o > 0; o >>= 1) {
      const float ok = simd_shuffle_xor(bk, o);
      const int oe = simd_shuffle_xor(be, o);
      if (ok > bk || (ok == bk && oe < be)) { bk = ok; be = oe; }
    }
    if (lane == 0 && warp < 4) { wk[warp] = bk; we[warp] = be; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gk = wk[0];
    int ge = we[0];
    for (int w = 1; w < 4; ++w) {
      if (wk[w] > gk || (wk[w] == gk && we[w] < ge)) { gk = wk[w]; ge = we[w]; }
    }
    if (int(tid) == ge) {
      active = false;
      chosen_e_s[k] = ge;
      chosen_s_s[k] = my_sig;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) {
    int chosen[kTopK];
    float chosen_s[kTopK];
    for (int k = 0; k < kTopK; ++k) { chosen[k] = chosen_e_s[k]; chosen_s[k] = chosen_s_s[k]; }
    for (int i = 0; i < kTopK; ++i) {
      for (int j = i + 1; j < kTopK; ++j) {
        if (chosen[j] < chosen[i]) {
          int ti = chosen[i]; chosen[i] = chosen[j]; chosen[j] = ti;
          float ts = chosen_s[i]; chosen_s[i] = chosen_s[j]; chosen_s[j] = ts;
        }
      }
    }
    float ssum = 0.0f;
    for (int k = 0; k < kTopK; ++k) ssum += chosen_s[k];
    const float denom = ssum + 1e-20f;
    for (int k = 0; k < kTopK; ++k) {
      topk_expert[t * kTopK + k] = chosen[k];
      topk_weight[t * kTopK + k] = (8.0f * chosen_s[k]) / denom;
    }
  }
}

// Route stage 2: build expert_count, expert_offset, sorted_pair, and tiles (1 TG of 256 threads, coalesced atomic histogram + scatter).
kernel void moe_route_dispatch_k(device const int32_t* topk_expert [[buffer(0)]],
                                 device int32_t* expert_count [[buffer(1)]],
                                 device int32_t* expert_offset [[buffer(2)]],
                                 device int32_t* sorted_pair [[buffer(3)]],
                                 device int32_t* num_tiles [[buffer(4)]],
                                 device int32_t* tile_expert [[buffer(5)]],
                                 device int32_t* tile_begin [[buffer(6)]],
                                 device int32_t* tile_len [[buffer(7)]],
                                 constant RouteParams& p [[buffer(8)]],
                                 uint tid [[thread_position_in_threadgroup]]) {
  threadgroup atomic_int cnt_s[kExperts];
  threadgroup atomic_int cur_s[kExperts];
  const int n = p.tokens * kTopK;
  if (tid < uint(kExperts)) atomic_store_explicit(&cnt_s[tid], 0, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int i = int(tid); i < n; i += 256) {
    const int e = topk_expert[i];
    if (e >= 0 && e < kExperts) atomic_fetch_add_explicit(&cnt_s[e], 1, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0) {
    int sum = 0;
    int nt = 0;
    for (int i = 0; i < kExperts; ++i) {
      const int c = atomic_load_explicit(&cnt_s[i], memory_order_relaxed);
      expert_count[i] = c;
      expert_offset[i] = sum;
      atomic_store_explicit(&cur_s[i], sum, memory_order_relaxed);
      for (int b = 0; b < c; b += p.tile_tokens) {
        if (nt < p.max_tiles) {
          tile_expert[nt] = i;
          tile_begin[nt] = sum + b;
          tile_len[nt] = min(p.tile_tokens, c - b);
        }
        ++nt;
      }
      sum += c;
    }
    expert_offset[kExperts] = sum;
    num_tiles[0] = nt;
    for (int i = sum; i < n; ++i) sorted_pair[i] = -1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int i = int(tid); i < n; i += 256) {
    const int e = topk_expert[i];
    if (e >= 0 && e < kExperts) {
      const int pos = atomic_fetch_add_explicit(&cur_s[e], 1, memory_order_relaxed);
      sorted_pair[pos] = i;
    }
  }
}

// Fast parallel decode route (tokens <= 8, xh != nullptr):
// 1a) moe_route_prep_k: Grid (tokens), TG 256. Computes x_out (optional depth read) and xh.
kernel void moe_route_prep_k(device const int32_t* live_tokens [[buffer(0)]],
                             device const int32_t* tok_row [[buffer(1)]],
                             device const uint16_t* x_in [[buffer(2)]],
                             device const uint16_t* b0 [[buffer(3)]],
                             device const uint16_t* b1 [[buffer(4)]],
                             device const uint16_t* b2 [[buffer(5)]],
                             device const uint16_t* b3 [[buffer(6)]],
                             device const float* h_in [[buffer(7)]],
                             device const float* mlp_query [[buffer(8)]],
                             device const float* mlp_norm [[buffer(9)]],
                             device uint16_t* x_out [[buffer(10)]],
                             device half* xh [[buffer(11)]],
                             constant RouteParams& p [[buffer(12)]],
                             uint tid [[thread_position_in_threadgroup]],
                             uint bid [[threadgroup_position_in_grid]]) {
  threadgroup float red[8 * 5];
  const int t = int(bid);
  if (t >= p.tokens) return;
  const bool live = (!p.has_live || t < live_tokens[0]) && (!p.has_tok_row || tok_row[t] >= 0);
  if (!live) return;

  if (p.has_depth) {
    float s[5][9];
    for (int j = 0; j < 5; ++j) {
      if (j < p.nblocks) {
        device const uint16_t* bp = (j == 0) ? b0 : ((j == 1) ? b1 : ((j == 2) ? b2 : b3));
        for (int i = 0; i < 9; ++i) s[j][i] = bf16_to_f32(bp[size_t(t) * kHidden + tid + 256u * uint(i)]);
      } else if (j == p.nblocks) {
        for (int i = 0; i < 9; ++i) s[j][i] = h_in[size_t(t) * kHidden + tid + 256u * uint(i)];
      } else {
        for (int i = 0; i < 9; ++i) s[j][i] = 0.0f;
      }
    }
    const int ns = p.nblocks + 1;
    float ss[5];
    for (int j = 0; j < 5; ++j) {
      ss[j] = 0.0f;
      for (int i = 0; i < 9; ++i) ss[j] = fma(s[j][i], s[j][i], ss[j]);
    }
    block_sum_n<5>(ss, red, tid);
    for (int j = 0; j < ns; ++j) {
      const float r = 1.0f / sqrt(ss[j] / float(kHidden) + kRmsEps);
      for (int i = 0; i < 9; ++i) s[j][i] *= r;
    }
    float d[5];
    for (int j = 0; j < 5; ++j) {
      float acc = 0.0f;
      if (j < ns) {
        for (int i = 0; i < 9; ++i) acc = fma(mlp_query[tid + 256u * uint(i)], s[j][i], acc);
      }
      d[j] = acc;
    }
    block_sum_n<5>(d, red, tid);
    float mx = -INFINITY;
    float ew[5];
    for (int j = 0; j < 5; ++j) {
      ew[j] = d[j] * kDepthScale;
      if (j < ns) mx = max(mx, ew[j]);
    }
    float esum = 0.0f;
    for (int j = 0; j < 5; ++j) {
      ew[j] = j < ns ? exp(ew[j] - mx) : 0.0f;
      esum += ew[j];
    }
    float y[9];
    float yss[1] = {0.0f};
    for (int i = 0; i < 9; ++i) {
      float v = 0.0f;
      for (int j = 0; j < ns; ++j) v += (ew[j] / esum) * s[j][i];
      y[i] = v;
      yss[0] = fma(v, v, yss[0]);
    }
    block_sum_n<1>(yss, red, tid);
    const float yr = 1.0f / sqrt(yss[0] / float(kHidden) + kRmsEps);
    for (int i = 0; i < 9; ++i) {
      const uint c = tid + 256u * uint(i);
      const uint16_t b = f32_to_bf16(mlp_norm[c] * (y[i] * yr));
      if (p.has_x_out) x_out[size_t(t) * kHidden + c] = b;
      xh[size_t(t) * kHidden + c] = half(bf16_to_f32(b));
    }
  } else {
    device const uint16_t* xr = x_in + size_t(t) * kHidden;
    for (int i = 0; i < 9; ++i) {
      const uint c = tid + 256u * uint(i);
      xh[size_t(t) * kHidden + c] = half(bf16_to_f32(xr[c]));
    }
  }
}

// 1b) moe_route_gemv_k: Grid (16, tokens), TG 256 (8 warps = 8 experts per TG).
// When !p.has_depth, reads BF16 x_in directly and TG bid.x==0 also writes xh (skipping moe_route_prep_k!).
kernel void moe_route_gemv_k(device const int32_t* live_tokens [[buffer(0)]],
                             device const int32_t* tok_row [[buffer(1)]],
                             device const uint16_t* x_in [[buffer(2)]],
                             device half* xh [[buffer(3)]],
                             device const uint16_t* router [[buffer(4)]],
                             device float* logits [[buffer(5)]],
                             constant RouteParams& p [[buffer(6)]],
                             uint2 tid2 [[thread_position_in_threadgroup]],
                             uint2 bid [[threadgroup_position_in_grid]]) {
  const uint tid = tid2.x;
  const int t = int(bid.y);
  if (t >= p.tokens) return;
  if ((p.has_live && t >= live_tokens[0]) || (p.has_tok_row && tok_row[t] < 0)) return;
  threadgroup half x_s[kHidden];
  if (p.has_depth) {
    device const half* xr = xh + size_t(t) * kHidden;
    for (int i = 0; i < 9; ++i) x_s[tid + 256u * uint(i)] = xr[tid + 256u * uint(i)];
  } else {
    device const uint16_t* xr = x_in + size_t(t) * kHidden;
    device half* xhd = xh + size_t(t) * kHidden;
    const bool write_xh = (bid.x == 0);
    for (int i = 0; i < 9; ++i) {
      const uint c = tid + 256u * uint(i);
      const half h = half(bf16_to_f32(xr[c]));
      x_s[c] = h;
      if (write_xh) xhd[c] = h;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int warp = int(tid >> 5);
  const int lane = int(tid & 31u);
  const int e = int(bid.x) * 8 + warp;
  if (e >= kExperts) return;
  device const uint16_t* rr = router + size_t(e) * kHidden;
  float acc = 0.0f;
  for (int c = lane * 8; c < kHidden; c += 256) {
    const uint4 rv = *reinterpret_cast<device const uint4*>(rr + c);
    acc = fma(as_type<float>(rv.x << 16), float(x_s[c + 0]), acc);
    acc = fma(as_type<float>(rv.x & 0xffff0000u), float(x_s[c + 1]), acc);
    acc = fma(as_type<float>(rv.y << 16), float(x_s[c + 2]), acc);
    acc = fma(as_type<float>(rv.y & 0xffff0000u), float(x_s[c + 3]), acc);
    acc = fma(as_type<float>(rv.z << 16), float(x_s[c + 4]), acc);
    acc = fma(as_type<float>(rv.z & 0xffff0000u), float(x_s[c + 5]), acc);
    acc = fma(as_type<float>(rv.w << 16), float(x_s[c + 6]), acc);
    acc = fma(as_type<float>(rv.w & 0xffff0000u), float(x_s[c + 7]), acc);
  }
  acc = simd_sum(acc);
  if (lane == 0) logits[size_t(t) * kExperts + size_t(e)] = acc;
}

// 1c-fast) moe_route_topk1_k: Grid 1, TG 32 (single SIMD group, ZERO threadgroup_barrier, ZERO SRAM!).
kernel void moe_route_topk1_k(device const int32_t* live_tokens [[buffer(0)]],
                              device const int32_t* tok_row [[buffer(1)]],
                              device const float* logits [[buffer(2)]],
                              device const float* bias [[buffer(3)]],
                              device int32_t* topk_expert [[buffer(4)]],
                              device float* topk_weight [[buffer(5)]],
                              device int32_t* sorted_pair [[buffer(6)]],
                              device int32_t* num_tiles [[buffer(7)]],
                              device int32_t* tile_expert [[buffer(8)]],
                              device int32_t* tile_begin [[buffer(9)]],
                              device int32_t* tile_len [[buffer(10)]],
                              constant RouteParams& p [[buffer(11)]],
                              uint lane [[thread_position_in_threadgroup]]) {
  const bool live = (!p.has_live || 0 < live_tokens[0]) && (!p.has_tok_row || tok_row[0] >= 0);
  if (!live) {
    if (lane < uint(kTopK)) {
      topk_expert[lane] = -1;
      topk_weight[lane] = 0.0f;
    }
    if (lane == 0) num_tiles[0] = 0;
    return;
  }
  float sig[4];
  float key[4];
  for (int i = 0; i < 4; ++i) {
    const int e = int(lane) + i * 32;
    const float s = sigmoid_f(logits[e]);
    sig[i] = s;
    key[i] = s + bias[e];
  }
  uint mask = 15u;
  int chosen_e[kTopK];
  float chosen_s[kTopK];
  for (int k = 0; k < kTopK; ++k) {
    float bk = -INFINITY;
    float bs = 0.0f;
    int be = kExperts;
    int bi = 0;
    for (int i = 0; i < 4; ++i) {
      if ((mask & (1u << i)) != 0u) {
        const float ki = key[i];
        const int ei = int(lane) + i * 32;
        if (ki > bk || (ki == bk && ei < be)) {
          bk = ki;
          bs = sig[i];
          be = ei;
          bi = i;
        }
      }
    }
    float gk = bk;
    float gs = bs;
    int ge = be;
    for (uint o = 16; o > 0; o >>= 1) {
      const float ok = simd_shuffle_xor(gk, o);
      const float os = simd_shuffle_xor(gs, o);
      const int oe = simd_shuffle_xor(ge, o);
      if (ok > gk || (ok == gk && oe < ge)) {
        gk = ok;
        gs = os;
        ge = oe;
      }
    }
    if (be == ge) mask &= ~(1u << bi);
    chosen_e[k] = ge;
    chosen_s[k] = gs;
  }
  if (lane == 0) {
    for (int i = 0; i < kTopK; ++i) {
      for (int j = i + 1; j < kTopK; ++j) {
        if (chosen_e[j] < chosen_e[i]) {
          int ti = chosen_e[i]; chosen_e[i] = chosen_e[j]; chosen_e[j] = ti;
          float ts = chosen_s[i]; chosen_s[i] = chosen_s[j]; chosen_s[j] = ts;
        }
      }
    }
    float ssum = 0.0f;
    for (int k = 0; k < kTopK; ++k) ssum += chosen_s[k];
    const float denom = ssum + 1e-20f;
    num_tiles[0] = kTopK;
    for (int k = 0; k < kTopK; ++k) {
      topk_expert[k] = chosen_e[k];
      topk_weight[k] = (8.0f * chosen_s[k]) / denom;
      tile_expert[k] = chosen_e[k];
      tile_begin[k] = k;
      tile_len[k] = 1;
      sorted_pair[k] = k;
    }
  }
}

// 1c) moe_route_topk_dispatch_k: Grid 1, TG 256 (8 SIMD groups = up to 8 tokens in parallel, ZERO per-token barriers!) + atomic dispatch build.
kernel void moe_route_topk_dispatch_k(device const int32_t* live_tokens [[buffer(0)]],
                                      device const int32_t* tok_row [[buffer(1)]],
                                      device const float* logits [[buffer(2)]],
                                      device const float* bias [[buffer(3)]],
                                      device int32_t* topk_expert [[buffer(4)]],
                                      device float* topk_weight [[buffer(5)]],
                                      device int32_t* expert_count [[buffer(6)]],
                                      device int32_t* expert_offset [[buffer(7)]],
                                      device int32_t* sorted_pair [[buffer(8)]],
                                      device int32_t* num_tiles [[buffer(9)]],
                                      device int32_t* tile_expert [[buffer(10)]],
                                      device int32_t* tile_begin [[buffer(11)]],
                                      device int32_t* tile_len [[buffer(12)]],
                                      constant RouteParams& p [[buffer(13)]],
                                      uint tid [[thread_position_in_threadgroup]]) {
  threadgroup atomic_int cnt_s[kExperts];
  threadgroup atomic_int cur_s[kExperts];
  threadgroup float bias_s[kExperts];
  const int warp = int(tid >> 5);
  const int lane = int(tid & 31u);
  if (tid < uint(kExperts)) {
    bias_s[tid] = bias[tid];
    atomic_store_explicit(&cnt_s[tid], 0, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int t = warp; t < p.tokens; t += 8) {
    const bool live = (!p.has_live || t < live_tokens[0]) && (!p.has_tok_row || tok_row[t] >= 0);
    if (!live) {
      if (lane < kTopK) {
        topk_expert[t * kTopK + lane] = -1;
        topk_weight[t * kTopK + lane] = 0.0f;
      }
      continue;
    }
    float sig[4];
    float key[4];
    device const float* lt = logits + size_t(t) * kExperts;
    for (int i = 0; i < 4; ++i) {
      const int ei = lane + i * 32;
      const float s = sigmoid_f(lt[ei]);
      sig[i] = s;
      key[i] = s + bias_s[ei];
    }
    uint mask = 15u;
    int chosen_e[kTopK];
    float chosen_s[kTopK];
    for (int k = 0; k < kTopK; ++k) {
      float bk = -INFINITY;
      float bs = 0.0f;
      int be = kExperts;
      int bi = 0;
      for (int i = 0; i < 4; ++i) {
        if ((mask & (1u << i)) != 0u) {
          const float ki = key[i];
          const int ei = lane + i * 32;
          if (ki > bk || (ki == bk && ei < be)) {
            bk = ki; bs = sig[i]; be = ei; bi = i;
          }
        }
      }
      float gk = bk, gs = bs;
      int ge = be;
      for (uint o = 16; o > 0; o >>= 1) {
        const float ok = simd_shuffle_xor(gk, o);
        const float os = simd_shuffle_xor(gs, o);
        const int oe = simd_shuffle_xor(ge, o);
        if (ok > gk || (ok == gk && oe < ge)) { gk = ok; gs = os; ge = oe; }
      }
      if (be == ge) mask &= ~(1u << bi);
      chosen_e[k] = ge;
      chosen_s[k] = gs;
    }
    if (lane == 0) {
      for (int i = 0; i < kTopK; ++i) {
        for (int j = i + 1; j < kTopK; ++j) {
          if (chosen_e[j] < chosen_e[i]) {
            int ti = chosen_e[i]; chosen_e[i] = chosen_e[j]; chosen_e[j] = ti;
            float ts = chosen_s[i]; chosen_s[i] = chosen_s[j]; chosen_s[j] = ts;
          }
        }
      }
      float ssum = 0.0f;
      for (int k = 0; k < kTopK; ++k) ssum += chosen_s[k];
      const float denom = ssum + 1e-20f;
      for (int k = 0; k < kTopK; ++k) {
        const int ce = chosen_e[k];
        topk_expert[t * kTopK + k] = ce;
        topk_weight[t * kTopK + k] = (8.0f * chosen_s[k]) / denom;
        atomic_fetch_add_explicit(&cnt_s[ce], 1, memory_order_relaxed);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  const int n = p.tokens * kTopK;
  if (tid == 0) {
    int sum = 0;
    int nt = 0;
    for (int i = 0; i < kExperts; ++i) {
      const int c = atomic_load_explicit(&cnt_s[i], memory_order_relaxed);
      expert_count[i] = c;
      expert_offset[i] = sum;
      atomic_store_explicit(&cur_s[i], sum, memory_order_relaxed);
      for (int b = 0; b < c; b += p.tile_tokens) {
        if (nt < p.max_tiles) {
          tile_expert[nt] = i;
          tile_begin[nt] = sum + b;
          tile_len[nt] = min(p.tile_tokens, c - b);
        }
        ++nt;
      }
      sum += c;
    }
    expert_offset[kExperts] = sum;
    num_tiles[0] = nt;
    for (int i = sum; i < n; ++i) sorted_pair[i] = -1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int i = int(tid); i < n; i += 256) {
    const int e = topk_expert[i];
    if (e >= 0 && e < kExperts) {
      const int pos = atomic_fetch_add_explicit(&cur_s[e], 1, memory_order_relaxed);
      sorted_pair[pos] = i;
    }
  }
}

struct ExpertParams {
  int32_t format;      // 0=NVFP4, 1=MXFP8
  int32_t x_is_f16;    // 1=half (decode xh/act), 0=bf16 (prefill x/act)
  int32_t out_is_f16;  // 1=half (decode act), 0=bf16 (prefill act / expert_out)
  int32_t has_debug;
  uint64_t code_plane;
  uint64_t scale_plane;
};

// ---- Band-coalesced T16 decode MoE (16 lanes = 16 contiguous rows of a T16 band, 8 K-slices across 128 threads) ----
// Grid: (kHidden / 16 = 144, max_tiles), TG: 128 (4 SIMD groups).
kernel void moe_gate_up_decode_k(device const uint8_t* codes [[buffer(0)]],
                                 device const uint8_t* scales [[buffer(1)]],
                                 device const float* gscale [[buffer(2)]],
                                 device const int32_t* num_tiles [[buffer(3)]],
                                 device const int32_t* tile_expert [[buffer(4)]],
                                 device const int32_t* tile_begin [[buffer(5)]],
                                 device const int32_t* tile_len [[buffer(6)]],
                                 device const int32_t* sorted_pair [[buffer(7)]],
                                 device const uint16_t* x_buf [[buffer(8)]],
                                 device uint16_t* act_out [[buffer(9)]],
                                 device uint16_t* debug_gu [[buffer(10)]],
                                 constant ExpertParams& p [[buffer(11)]],
                                 uint2 tid2 [[thread_position_in_threadgroup]],
                                 uint2 bid [[threadgroup_position_in_grid]]) {
  const int tile = int(bid.y);
  if (tile >= num_tiles[0]) return;
  const int e = tile_expert[tile];
  const int beg = tile_begin[tile];
  const int len = tile_len[tile];
  const uint tid = tid2.x;
  const int warp = int(tid >> 5);       // 0..3
  const int lane = int(tid & 31u);      // 0..31
  const int r = lane & 15;              // 0..15 (16 contiguous rows in T16 band!)
  const int k_id = warp * 2 + (lane >> 4);  // 0..7 K-slice
  const int band = int(bid.x);          // 0..143
  const int row = band * 16 + r;

  device const uint8_t* ec = codes + size_t(e) * size_t(p.code_plane);
  device const uint8_t* es = scales + size_t(e) * size_t(p.scale_plane);
  const float gs = (p.format == 0) ? gscale[e] : 1.0f;

  threadgroup half2 lut_s[256];       // 1 KB byte->half2 E2M1 LUT (2x fewer lookups, 497 GB/s!)
  threadgroup float part[8][16][4];   // 2 KB (total 3 KB SRAM -> max occupancy on M1!)
  lut_s[tid] = half2(half(kE2M1[tid & 15u]), half(kE2M1[(tid >> 4) & 15u]));
  lut_s[tid + 128u] = half2(half(kE2M1[(tid + 128u) & 15u]), half(kE2M1[((tid + 128u) >> 4) & 15u]));
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int ti = 0; ti < len; ti += 4) {
    const int nb = min(4, len - ti);
    int toks[4];
    for (int b = 0; b < nb; ++b) toks[b] = sorted_pair[beg + ti + b] >> 3;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (p.format == 0) {
      constexpr int rcb = kHidden >> 1;
      constexpr int rsb = kHidden >> 4;
      constexpr int nchunks = rcb >> 4;  // 72
      device const uint8_t* cb_base = ec + size_t(band) * 16u * size_t(rcb) + size_t(r) * 16u;
      device const uint8_t* sb_base = es + size_t(band) * 16u * size_t(rsb) + size_t(r) * 4u;
      for (int ch = k_id; ch < nchunks; ch += 8) {
        const uint4 q = *reinterpret_cast<device const uint4*>(cb_base + size_t(ch) * 256u);
        const int blk0 = ch * 2;
        const uint32_t sw = *reinterpret_cast<device const uint32_t*>(sb_base + size_t(blk0 >> 2) * 64u);
        const float s0 = e4m3_to_f32((sw >> ((blk0 & 3) * 8)) & 0xffu);
        const float s1 = e4m3_to_f32((sw >> (((blk0 + 1) & 3) * 8)) & 0xffu);
        const int k0 = ch * 32;
        const half4 w0(lut_s[q.x & 255u], lut_s[(q.x >> 8) & 255u]);
        const half4 w1(lut_s[(q.x >> 16) & 255u], lut_s[(q.x >> 24) & 255u]);
        const half4 w2(lut_s[q.y & 255u], lut_s[(q.y >> 8) & 255u]);
        const half4 w3(lut_s[(q.y >> 16) & 255u], lut_s[(q.y >> 24) & 255u]);
        const half4 w4(lut_s[q.z & 255u], lut_s[(q.z >> 8) & 255u]);
        const half4 w5(lut_s[(q.z >> 16) & 255u], lut_s[(q.z >> 24) & 255u]);
        const half4 w6(lut_s[q.w & 255u], lut_s[(q.w >> 8) & 255u]);
        const half4 w7(lut_s[(q.w >> 16) & 255u], lut_s[(q.w >> 24) & 255u]);
        for (int b = 0; b < nb; ++b) {
          if (p.x_is_f16) {
            device const half4* xb = reinterpret_cast<device const half4*>(x_buf + size_t(toks[b]) * kHidden + k0);
            const float p0 = (float(dot(w0, xb[0])) + float(dot(w1, xb[1]))) + (float(dot(w2, xb[2])) + float(dot(w3, xb[3])));
            const float p1 = (float(dot(w4, xb[4])) + float(dot(w5, xb[5]))) + (float(dot(w6, xb[6])) + float(dot(w7, xb[7])));
            acc[b] = fma(p0, s0, fma(p1, s1, acc[b]));
          } else {
            device const uint4* xb = reinterpret_cast<device const uint4*>(x_buf + size_t(toks[b]) * kHidden + k0);
            auto ld4 = [&](int idx) -> half4 {
              const uint4 v = xb[idx >> 1];
              return (idx & 1) ? half4(half(as_type<float>(v.z << 16)), half(as_type<float>(v.z & 0xffff0000u)),
                                       half(as_type<float>(v.w << 16)), half(as_type<float>(v.w & 0xffff0000u)))
                               : half4(half(as_type<float>(v.x << 16)), half(as_type<float>(v.x & 0xffff0000u)),
                                       half(as_type<float>(v.y << 16)), half(as_type<float>(v.y & 0xffff0000u)));
            };
            const float p0 = (float(dot(w0, ld4(0))) + float(dot(w1, ld4(1)))) + (float(dot(w2, ld4(2))) + float(dot(w3, ld4(3))));
            const float p1 = (float(dot(w4, ld4(4))) + float(dot(w5, ld4(5)))) + (float(dot(w6, ld4(6))) + float(dot(w7, ld4(7))));
            acc[b] = fma(p0, s0, fma(p1, s1, acc[b]));
          }
        }
      }
    } else {
      constexpr int rcb = kHidden;
      constexpr int rsb = kHidden >> 5;
      constexpr int nchunks = rcb >> 4;  // 144
      device const uint8_t* cb_base = ec + size_t(band) * 16u * size_t(rcb) + size_t(r) * 16u;
      device const uint8_t* sb_base = es + size_t(band) * 16u * size_t(rsb) + size_t(r) * 4u;
      for (int ch = k_id; ch < nchunks; ch += 8) {
        const uint4 q = *reinterpret_cast<device const uint4*>(cb_base + size_t(ch) * 256u);
        const int blk = ch >> 1;
        const uint32_t sw = *reinterpret_cast<device const uint32_t*>(sb_base + size_t(blk >> 2) * 64u);
        const float sc = ue8m0_to_f32(uint8_t((sw >> ((blk & 3) * 8)) & 0xffu));
        const int k0 = ch * 16;
        float wf[16];
        for (int w = 0; w < 4; ++w) {
          const uint32_t cw = q[w];
          wf[w * 4 + 0] = e4m3_to_f32(cw & 0xffu);
          wf[w * 4 + 1] = e4m3_to_f32((cw >> 8) & 0xffu);
          wf[w * 4 + 2] = e4m3_to_f32((cw >> 16) & 0xffu);
          wf[w * 4 + 3] = e4m3_to_f32((cw >> 24) & 0xffu);
        }
        for (int b = 0; b < nb; ++b) {
          device const uint16_t* xr = x_buf + size_t(toks[b]) * kHidden + k0;
          float ps = 0.0f;
          for (int i = 0; i < 16; ++i) {
            const float xv = p.x_is_f16 ? float(reinterpret_cast<device const half*>(xr)[i]) : bf16_to_f32(xr[i]);
            ps = fma(wf[i], xv, ps);
          }
          acc[b] = fma(ps, sc, acc[b]);
        }
      }
    }

    for (int b = 0; b < nb; ++b) part[k_id][r][b] = acc[b];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (k_id == 0) {
      for (int b = 0; b < nb; ++b) {
        float tot = part[0][r][b] + part[1][r][b] + part[2][r][b] + part[3][r][b] +
                    part[4][r][b] + part[5][r][b] + part[6][r][b] + part[7][r][b];
        const float v = round_bf16(tot * gs);
        if (p.has_debug) debug_gu[size_t(beg + ti + b) * kHidden + size_t(row)] = f32_to_bf16(v);
        const float partner = simd_shuffle_xor(v, 1);
        if ((r & 1) == 0) {
          const float a = softcap_swiglu(v, partner);
          const int idx = row >> 1;
          if (p.out_is_f16) reinterpret_cast<device half*>(act_out)[size_t(beg + ti + b) * kInter + size_t(idx)] = half(a);
          else act_out[size_t(beg + ti + b) * kInter + size_t(idx)] = f32_to_bf16(a);
        }
      }
    }
    if (ti + 4 < len) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Band-coalesced T16 decode Down kernel: Grid (kHidden / 16 = 144, max_tiles), TG 128.
kernel void moe_down_decode_k(device const uint8_t* codes [[buffer(0)]],
                              device const uint8_t* scales [[buffer(1)]],
                              device const float* gscale [[buffer(2)]],
                              device const int32_t* num_tiles [[buffer(3)]],
                              device const int32_t* tile_expert [[buffer(4)]],
                              device const int32_t* tile_begin [[buffer(5)]],
                              device const int32_t* tile_len [[buffer(6)]],
                              device const int32_t* sorted_pair [[buffer(7)]],
                              device const uint16_t* act_in [[buffer(8)]],
                              device uint16_t* expert_out [[buffer(9)]],
                              constant ExpertParams& p [[buffer(10)]],
                              uint2 tid2 [[thread_position_in_threadgroup]],
                              uint2 bid [[threadgroup_position_in_grid]]) {
  const int tile = int(bid.y);
  if (tile >= num_tiles[0]) return;
  const int e = tile_expert[tile];
  const int beg = tile_begin[tile];
  const int len = tile_len[tile];
  const uint tid = tid2.x;
  const int warp = int(tid >> 5);
  const int lane = int(tid & 31u);
  const int r = lane & 15;
  const int k_id = warp * 2 + (lane >> 4);
  const int band = int(bid.x);
  const int row = band * 16 + r;

  device const uint8_t* ec = codes + size_t(e) * size_t(p.code_plane);
  device const uint8_t* es = scales + size_t(e) * size_t(p.scale_plane);
  const float gs = (p.format == 0) ? gscale[e] : 1.0f;

  threadgroup half2 lut_s[256];       // 1 KB byte->half2 E2M1 LUT
  threadgroup float part[8][16][4];   // 2 KB (total 3 KB SRAM -> max occupancy!)
  lut_s[tid] = half2(half(kE2M1[tid & 15u]), half(kE2M1[(tid >> 4) & 15u]));
  lut_s[tid + 128u] = half2(half(kE2M1[(tid + 128u) & 15u]), half(kE2M1[((tid + 128u) >> 4) & 15u]));
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int ti = 0; ti < len; ti += 4) {
    const int nb = min(4, len - ti);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (p.format == 0) {
      constexpr int rcb = kInter >> 1;
      constexpr int rsb = kInter >> 4;
      constexpr int nchunks = rcb >> 4;  // 36
      device const uint8_t* cb_base = ec + size_t(band) * 16u * size_t(rcb) + size_t(r) * 16u;
      device const uint8_t* sb_base = es + size_t(band) * 16u * size_t(rsb) + size_t(r) * 4u;
      for (int ch = k_id; ch < nchunks; ch += 8) {
        const uint4 q = *reinterpret_cast<device const uint4*>(cb_base + size_t(ch) * 256u);
        const int blk0 = ch * 2;
        const uint32_t sw = *reinterpret_cast<device const uint32_t*>(sb_base + size_t(blk0 >> 2) * 64u);
        const float s0 = e4m3_to_f32((sw >> ((blk0 & 3) * 8)) & 0xffu);
        const float s1 = e4m3_to_f32((sw >> (((blk0 + 1) & 3) * 8)) & 0xffu);
        const int k0 = ch * 32;
        const half4 w0(lut_s[q.x & 255u], lut_s[(q.x >> 8) & 255u]);
        const half4 w1(lut_s[(q.x >> 16) & 255u], lut_s[(q.x >> 24) & 255u]);
        const half4 w2(lut_s[q.y & 255u], lut_s[(q.y >> 8) & 255u]);
        const half4 w3(lut_s[(q.y >> 16) & 255u], lut_s[(q.y >> 24) & 255u]);
        const half4 w4(lut_s[q.z & 255u], lut_s[(q.z >> 8) & 255u]);
        const half4 w5(lut_s[(q.z >> 16) & 255u], lut_s[(q.z >> 24) & 255u]);
        const half4 w6(lut_s[q.w & 255u], lut_s[(q.w >> 8) & 255u]);
        const half4 w7(lut_s[(q.w >> 16) & 255u], lut_s[(q.w >> 24) & 255u]);
        for (int b = 0; b < nb; ++b) {
          if (p.x_is_f16) {
            device const half4* xb = reinterpret_cast<device const half4*>(act_in + size_t(beg + ti + b) * kInter + k0);
            const float p0 = (float(dot(w0, xb[0])) + float(dot(w1, xb[1]))) + (float(dot(w2, xb[2])) + float(dot(w3, xb[3])));
            const float p1 = (float(dot(w4, xb[4])) + float(dot(w5, xb[5]))) + (float(dot(w6, xb[6])) + float(dot(w7, xb[7])));
            acc[b] = fma(p0, s0, fma(p1, s1, acc[b]));
          } else {
            device const uint4* xb = reinterpret_cast<device const uint4*>(act_in + size_t(beg + ti + b) * kInter + k0);
            auto ld4 = [&](int idx) -> half4 {
              const uint4 v = xb[idx >> 1];
              return (idx & 1) ? half4(half(as_type<float>(v.z << 16)), half(as_type<float>(v.z & 0xffff0000u)),
                                       half(as_type<float>(v.w << 16)), half(as_type<float>(v.w & 0xffff0000u)))
                               : half4(half(as_type<float>(v.x << 16)), half(as_type<float>(v.x & 0xffff0000u)),
                                       half(as_type<float>(v.y << 16)), half(as_type<float>(v.y & 0xffff0000u)));
            };
            const float p0 = (float(dot(w0, ld4(0))) + float(dot(w1, ld4(1)))) + (float(dot(w2, ld4(2))) + float(dot(w3, ld4(3))));
            const float p1 = (float(dot(w4, ld4(4))) + float(dot(w5, ld4(5)))) + (float(dot(w6, ld4(6))) + float(dot(w7, ld4(7))));
            acc[b] = fma(p0, s0, fma(p1, s1, acc[b]));
          }
        }
      }
    } else {
      constexpr int rcb = kInter;
      constexpr int rsb = kInter >> 5;
      constexpr int nchunks = rcb >> 4;  // 72
      device const uint8_t* cb_base = ec + size_t(band) * 16u * size_t(rcb) + size_t(r) * 16u;
      device const uint8_t* sb_base = es + size_t(band) * 16u * size_t(rsb) + size_t(r) * 4u;
      for (int ch = k_id; ch < nchunks; ch += 8) {
        const uint4 q = *reinterpret_cast<device const uint4*>(cb_base + size_t(ch) * 256u);
        const int blk = ch >> 1;
        const uint32_t sw = *reinterpret_cast<device const uint32_t*>(sb_base + size_t(blk >> 2) * 64u);
        const float sc = ue8m0_to_f32(uint8_t((sw >> ((blk & 3) * 8)) & 0xffu));
        const int k0 = ch * 16;
        float wf[16];
        for (int w = 0; w < 4; ++w) {
          const uint32_t cw = q[w];
          wf[w * 4 + 0] = e4m3_to_f32(cw & 0xffu);
          wf[w * 4 + 1] = e4m3_to_f32((cw >> 8) & 0xffu);
          wf[w * 4 + 2] = e4m3_to_f32((cw >> 16) & 0xffu);
          wf[w * 4 + 3] = e4m3_to_f32((cw >> 24) & 0xffu);
        }
        for (int b = 0; b < nb; ++b) {
          device const uint16_t* ar = act_in + size_t(beg + ti + b) * kInter + k0;
          float ps = 0.0f;
          for (int i = 0; i < 16; ++i) {
            const float xv = p.x_is_f16 ? float(reinterpret_cast<device const half*>(ar)[i]) : bf16_to_f32(ar[i]);
            ps = fma(wf[i], xv, ps);
          }
          acc[b] = fma(ps, sc, acc[b]);
        }
      }
    }

    for (int b = 0; b < nb; ++b) part[k_id][r][b] = acc[b];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (k_id == 0) {
      for (int b = 0; b < nb; ++b) {
        const int pair = sorted_pair[beg + ti + b];
        float tot = part[0][r][b] + part[1][r][b] + part[2][r][b] + part[3][r][b] +
                    part[4][r][b] + part[5][r][b] + part[6][r][b] + part[7][r][b];
        expert_out[size_t(pair) * kHidden + size_t(row)] = f32_to_bf16(tot * gs);
      }
    }
    if (ti + 4 < len) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Specialized 1-token NVFP4 T16 MoE decode (exact 497 GB/s lut256 loop: 4 bands/TG, 1 KB lut_s, ZERO part[], ZERO reduction barrier).
// Grid: (kHidden / 64 = 36, max_tiles), TG: 128 (4 SIMD groups = 4 T16 bands = 64 rows/TG).
kernel void moe_gate_up_decode1_k(device const uint8_t* codes [[buffer(0)]],
                                  device const uint8_t* scales [[buffer(1)]],
                                  device const float* gscale [[buffer(2)]],
                                  device const int32_t* num_tiles [[buffer(3)]],
                                  device const int32_t* tile_expert [[buffer(4)]],
                                  device const int32_t* tile_begin [[buffer(5)]],
                                  device const int32_t* sorted_pair [[buffer(6)]],
                                  device const half* xh [[buffer(7)]],
                                  device half* act_out [[buffer(8)]],
                                  constant ExpertParams& p [[buffer(9)]],
                                  uint2 tid2 [[thread_position_in_threadgroup]],
                                  uint2 bid [[threadgroup_position_in_grid]]) {
  const int tile = int(bid.y);
  if (tile >= num_tiles[0]) return;
  const uint tid = tid2.x;
  threadgroup half2 lut_s[256];
  lut_s[tid] = half2(half(kE2M1[tid & 15u]), half(kE2M1[(tid >> 4) & 15u]));
  lut_s[tid + 128u] = half2(half(kE2M1[(tid + 128u) & 15u]), half(kE2M1[((tid + 128u) >> 4) & 15u]));
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int e = tile_expert[tile];
  const int beg = tile_begin[tile];
  const int tok = sorted_pair[beg] >> 3;
  const int warp = int(tid >> 5);
  const int lane = int(tid & 31u);
  const int r = lane & 15;
  const int kh = lane >> 4;
  const int band = int(bid.x) * 4 + warp;
  const int row = band * 16 + r;

  constexpr int rcb = kHidden >> 1;
  constexpr int rsb = kHidden >> 4;
  constexpr int nchunks = rcb >> 4;  // 72
  device const uint8_t* cb_base = codes + size_t(e) * size_t(p.code_plane) + size_t(band) * 16u * size_t(rcb) + size_t(r) * 16u;
  device const uint8_t* sb_base = scales + size_t(e) * size_t(p.scale_plane) + size_t(band) * 16u * size_t(rsb) + size_t(r) * 4u;
  device const half4* xb_all = reinterpret_cast<device const half4*>(xh + size_t(tok) * kHidden);
  const float gs = gscale[e];

  float acc = 0.0f;
  for (int ch = kh; ch < nchunks; ch += 2) {
    const uint4 q = *reinterpret_cast<device const uint4*>(cb_base + size_t(ch) * 256u);
    const int blk0 = ch * 2;
    const uint32_t sw = *reinterpret_cast<device const uint32_t*>(sb_base + size_t(blk0 >> 2) * 64u);
    const float s0 = e4m3_to_f32((sw >> ((blk0 & 3) * 8)) & 0xffu);
    const float s1 = e4m3_to_f32((sw >> (((blk0 + 1) & 3) * 8)) & 0xffu);
    device const half4* xb = xb_all + ch * 8;
    const float p0 = (float(dot(half4(lut_s[q.x & 255u], lut_s[(q.x >> 8) & 255u]), xb[0])) +
                      float(dot(half4(lut_s[(q.x >> 16) & 255u], lut_s[(q.x >> 24) & 255u]), xb[1]))) +
                     (float(dot(half4(lut_s[q.y & 255u], lut_s[(q.y >> 8) & 255u]), xb[2])) +
                      float(dot(half4(lut_s[(q.y >> 16) & 255u], lut_s[(q.y >> 24) & 255u]), xb[3])));
    const float p1 = (float(dot(half4(lut_s[q.z & 255u], lut_s[(q.z >> 8) & 255u]), xb[4])) +
                      float(dot(half4(lut_s[(q.z >> 16) & 255u], lut_s[(q.z >> 24) & 255u]), xb[5]))) +
                     (float(dot(half4(lut_s[q.w & 255u], lut_s[(q.w >> 8) & 255u]), xb[6])) +
                      float(dot(half4(lut_s[(q.w >> 16) & 255u], lut_s[(q.w >> 24) & 255u]), xb[7])));
    acc = fma(p0, s0, fma(p1, s1, acc));
  }
  const float tot = acc + simd_shuffle_xor(acc, 16);
  const float v = round_bf16(tot * gs);
  const float partner = simd_shuffle_xor(v, 1);
  if (kh == 0 && (r & 1) == 0) {
    act_out[size_t(beg) * kInter + size_t(row >> 1)] = half(softcap_swiglu(v, partner));
  }
}

kernel void moe_down_decode1_k(device const uint8_t* codes [[buffer(0)]],
                               device const uint8_t* scales [[buffer(1)]],
                               device const float* gscale [[buffer(2)]],
                               device const int32_t* num_tiles [[buffer(3)]],
                               device const int32_t* tile_expert [[buffer(4)]],
                               device const int32_t* tile_begin [[buffer(5)]],
                               device const int32_t* sorted_pair [[buffer(6)]],
                               device const half* act_in [[buffer(7)]],
                               device uint16_t* expert_out [[buffer(8)]],
                               constant ExpertParams& p [[buffer(9)]],
                               uint2 tid2 [[thread_position_in_threadgroup]],
                               uint2 bid [[threadgroup_position_in_grid]]) {
  const int tile = int(bid.y);
  if (tile >= num_tiles[0]) return;
  const uint tid = tid2.x;
  threadgroup half2 lut_s[256];
  lut_s[tid] = half2(half(kE2M1[tid & 15u]), half(kE2M1[(tid >> 4) & 15u]));
  lut_s[tid + 128u] = half2(half(kE2M1[(tid + 128u) & 15u]), half(kE2M1[((tid + 128u) >> 4) & 15u]));
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int e = tile_expert[tile];
  const int beg = tile_begin[tile];
  const int pair = sorted_pair[beg];
  const int warp = int(tid >> 5);
  const int lane = int(tid & 31u);
  const int r = lane & 15;
  const int kh = lane >> 4;
  const int band = int(bid.x) * 4 + warp;
  const int row = band * 16 + r;

  constexpr int rcb = kInter >> 1;
  constexpr int rsb = kInter >> 4;
  constexpr int nchunks = rcb >> 4;  // 36
  device const uint8_t* cb_base = codes + size_t(e) * size_t(p.code_plane) + size_t(band) * 16u * size_t(rcb) + size_t(r) * 16u;
  device const uint8_t* sb_base = scales + size_t(e) * size_t(p.scale_plane) + size_t(band) * 16u * size_t(rsb) + size_t(r) * 4u;
  device const half4* xb_all = reinterpret_cast<device const half4*>(act_in + size_t(beg) * kInter);
  const float gs = gscale[e];

  float acc = 0.0f;
  for (int ch = kh; ch < nchunks; ch += 2) {
    const uint4 q = *reinterpret_cast<device const uint4*>(cb_base + size_t(ch) * 256u);
    const int blk0 = ch * 2;
    const uint32_t sw = *reinterpret_cast<device const uint32_t*>(sb_base + size_t(blk0 >> 2) * 64u);
    const float s0 = e4m3_to_f32((sw >> ((blk0 & 3) * 8)) & 0xffu);
    const float s1 = e4m3_to_f32((sw >> (((blk0 + 1) & 3) * 8)) & 0xffu);
    device const half4* xb = xb_all + ch * 8;
    const float p0 = (float(dot(half4(lut_s[q.x & 255u], lut_s[(q.x >> 8) & 255u]), xb[0])) +
                      float(dot(half4(lut_s[(q.x >> 16) & 255u], lut_s[(q.x >> 24) & 255u]), xb[1]))) +
                     (float(dot(half4(lut_s[q.y & 255u], lut_s[(q.y >> 8) & 255u]), xb[2])) +
                      float(dot(half4(lut_s[(q.y >> 16) & 255u], lut_s[(q.y >> 24) & 255u]), xb[3])));
    const float p1 = (float(dot(half4(lut_s[q.z & 255u], lut_s[(q.z >> 8) & 255u]), xb[4])) +
                      float(dot(half4(lut_s[(q.z >> 16) & 255u], lut_s[(q.z >> 24) & 255u]), xb[5]))) +
                     (float(dot(half4(lut_s[q.w & 255u], lut_s[(q.w >> 8) & 255u]), xb[6])) +
                      float(dot(half4(lut_s[(q.w >> 16) & 255u], lut_s[(q.w >> 24) & 255u]), xb[7])));
    acc = fma(p0, s0, fma(p1, s1, acc));
  }
  const float tot = acc + simd_shuffle_xor(acc, 16);
  if (kh == 0) {
    expert_out[size_t(pair) * kHidden + size_t(row)] = f32_to_bf16(tot * gs);
  }
}

struct DownCombine1Params {
  uint64_t code_plane;
  uint64_t scale_plane;
  int32_t max_seqs;
  int32_t slot;
  int32_t has_conv;
  int32_t has_y;
  int32_t has_live;
};

// Fused 1-token NVFP4 T16 MoE down + top-8 combine + mlp_sconv + residual!
// Grid: (kHidden / 16 = 144, 1), TG: 256 (8 warps = 8 active experts in parallel, 1 KB shared lut_s + 512 B acc_s).
// Eliminates moe_combine_decode_k dispatch AND all expert_out DRAM traffic!
kernel void moe_down_combine_decode1_k(device const uint8_t* codes [[buffer(0)]],
                                       device const uint8_t* scales [[buffer(1)]],
                                       device const float* gscale [[buffer(2)]],
                                       device const int32_t* num_tiles [[buffer(3)]],
                                       device const int32_t* tile_expert [[buffer(4)]],
                                       device const int32_t* tile_begin [[buffer(5)]],
                                       device const half* act_in [[buffer(6)]],
                                       device const float* topk_weight [[buffer(7)]],
                                       device const int32_t* live_tokens [[buffer(8)]],
                                       device const int32_t* tok_row [[buffer(9)]],
                                       device const int32_t* row_seq [[buffer(10)]],
                                       device const int32_t* tok_pos [[buffer(11)]],
                                       device uint16_t* y_out [[buffer(12)]],
                                       device uint16_t* conv [[buffer(13)]],
                                       device const float* taps_buf [[buffer(14)]],
                                       device const float* h_in [[buffer(15)]],
                                       device uint16_t* x_out [[buffer(16)]],
                                       constant DownCombine1Params& p [[buffer(17)]],
                                       uint tid [[thread_position_in_threadgroup]],
                                       uint bid [[threadgroup_position_in_grid]]) {
  if (p.has_live && 0 >= live_tokens[0]) return;
  const int b = tok_row[0];
  if (b < 0) return;

  threadgroup half2 lut_s[256];
  threadgroup float acc_s[kTopK][16];
  lut_s[tid] = half2(half(kE2M1[tid & 15u]), half(kE2M1[(tid >> 4) & 15u]));
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int warp = int(tid >> 5);   // 0..7 = expert index k
  const int lane = int(tid & 31u);
  const int r = lane & 15;
  const int kh = lane >> 4;
  const int band = int(bid);
  const int row = band * 16 + r;

  if (warp < num_tiles[0]) {
    const int e = tile_expert[warp];
    const int beg = tile_begin[warp];
    constexpr int rcb = kInter >> 1;
    constexpr int rsb = kInter >> 4;
    constexpr int nchunks = rcb >> 4;  // 36
    device const uint8_t* cb_base = codes + size_t(e) * size_t(p.code_plane) + size_t(band) * 16u * size_t(rcb) + size_t(r) * 16u;
    device const uint8_t* sb_base = scales + size_t(e) * size_t(p.scale_plane) + size_t(band) * 16u * size_t(rsb) + size_t(r) * 4u;
    device const half4* xb_all = reinterpret_cast<device const half4*>(act_in + size_t(beg) * kInter);
    const float gs = gscale[e];

    float acc = 0.0f;
    for (int ch = kh; ch < nchunks; ch += 2) {
      const uint4 q = *reinterpret_cast<device const uint4*>(cb_base + size_t(ch) * 256u);
      const int blk0 = ch * 2;
      const uint32_t sw = *reinterpret_cast<device const uint32_t*>(sb_base + size_t(blk0 >> 2) * 64u);
      const float s0 = e4m3_to_f32((sw >> ((blk0 & 3) * 8)) & 0xffu);
      const float s1 = e4m3_to_f32((sw >> (((blk0 + 1) & 3) * 8)) & 0xffu);
      device const half4* xb = xb_all + ch * 8;
      const float p0 = (float(dot(half4(lut_s[q.x & 255u], lut_s[(q.x >> 8) & 255u]), xb[0])) +
                        float(dot(half4(lut_s[(q.x >> 16) & 255u], lut_s[(q.x >> 24) & 255u]), xb[1]))) +
                       (float(dot(half4(lut_s[q.y & 255u], lut_s[(q.y >> 8) & 255u]), xb[2])) +
                        float(dot(half4(lut_s[(q.y >> 16) & 255u], lut_s[(q.y >> 24) & 255u]), xb[3])));
      const float p1 = (float(dot(half4(lut_s[q.z & 255u], lut_s[(q.z >> 8) & 255u]), xb[4])) +
                        float(dot(half4(lut_s[(q.z >> 16) & 255u], lut_s[(q.z >> 24) & 255u]), xb[5]))) +
                       (float(dot(half4(lut_s[q.w & 255u], lut_s[(q.w >> 8) & 255u]), xb[6])) +
                        float(dot(half4(lut_s[(q.w >> 16) & 255u], lut_s[(q.w >> 24) & 255u]), xb[7])));
      acc = fma(p0, s0, fma(p1, s1, acc));
    }
    const float tot = acc + simd_shuffle_xor(acc, 16);
    if (kh == 0) {
      acc_s[warp][r] = topk_weight[warp] * round_bf16(tot * gs);
    }
  } else if (kh == 0) {
    acc_s[warp][r] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < 16u) {
    const int c = band * 16 + int(tid);
    float sum = 0.0f;
    for (int j = 0; j < kTopK; ++j) sum += acc_s[j][tid];
    const uint16_t yb = f32_to_bf16(sum);
    if (p.has_y) y_out[c] = yb;
    if (!p.has_conv) return;
    const int seq = row_seq[b];
    if (seq < 0 || seq >= p.max_seqs) return;
    const int pos = tok_pos[0];
    const float z0 = bf16_to_f32(yb);
    const float4 taps = *reinterpret_cast<device const float4*>(taps_buf + size_t(c) * 4);
    device uint16_t* hist = conv + (size_t(seq) * kConvSlots + size_t(p.slot)) * (kConvFrames * kConvWidth) + size_t(kConvOffMlp + c);
    const float z1 = (pos - 1 < 0) ? 0.0f : bf16_to_f32(hist[size_t((pos - 1) & 3) * kConvWidth]);
    const float z2 = (pos - 2 < 0) ? 0.0f : bf16_to_f32(hist[size_t((pos - 2) & 3) * kConvWidth]);
    const float z3 = (pos - 3 < 0) ? 0.0f : bf16_to_f32(hist[size_t((pos - 3) & 3) * kConvWidth]);
    const float d = round_bf16((((taps.w * z3 + taps.z * z2) + taps.y * z1) + taps.x * z0 + z0) / kStaticConvDiv);
    x_out[c] = f32_to_bf16(h_in[c] + d);
    hist[size_t(pos & 3) * kConvWidth] = yb;
  }
}

// Specialized batched NVFP4 T16 MoE decode (2..8 tokens): 4 bands/TG, 1.5 KB LUTs, ZERO part[], ZERO reduction barrier,
// shares weight loads + LUT decode across up to 4 tokens per tile pass!
// Grid: (kHidden / 64 = 36, max_tiles), TG: 128.
kernel void moe_gate_up_decodeN_k(device const uint8_t* codes [[buffer(0)]],
                                  device const uint8_t* scales [[buffer(1)]],
                                  device const float* gscale [[buffer(2)]],
                                  device const int32_t* num_tiles [[buffer(3)]],
                                  device const int32_t* tile_expert [[buffer(4)]],
                                  device const int32_t* tile_begin [[buffer(5)]],
                                  device const int32_t* tile_len [[buffer(6)]],
                                  device const int32_t* sorted_pair [[buffer(7)]],
                                  device const half* xh [[buffer(8)]],
                                  device half* act_out [[buffer(9)]],
                                  constant ExpertParams& p [[buffer(10)]],
                                  uint2 tid2 [[thread_position_in_threadgroup]],
                                  uint2 bid [[threadgroup_position_in_grid]]) {
  const int tile = int(bid.y);
  if (tile >= num_tiles[0]) return;
  const int len = tile_len[tile];
  if (len <= 0) return;
  const uint tid = tid2.x;
  threadgroup half2 lut_s[256];
  threadgroup half fp8_lut[256];
  lut_s[tid] = half2(half(kE2M1[tid & 15u]), half(kE2M1[(tid >> 4) & 15u]));
  lut_s[tid + 128u] = half2(half(kE2M1[(tid + 128u) & 15u]), half(kE2M1[((tid + 128u) >> 4) & 15u]));
  fp8_lut[tid] = half(e4m3_to_f32(tid));
  fp8_lut[tid + 128u] = half(e4m3_to_f32(tid + 128u));
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int e = tile_expert[tile];
  const int beg = tile_begin[tile];
  const int warp = int(tid >> 5);
  const int lane = int(tid & 31u);
  const int r = lane & 15;
  const int kh = lane >> 4;
  const int band = int(bid.x) * 4 + warp;
  const int row = band * 16 + r;

  constexpr int rcb = kHidden >> 1;
  constexpr int rsb = kHidden >> 4;
  constexpr int nchunks = rcb >> 4;  // 72
  device const uint8_t* cb_base = codes + size_t(e) * size_t(p.code_plane) + size_t(band) * 16u * size_t(rcb) + size_t(r) * 16u;
  device const uint8_t* sb_base = scales + size_t(e) * size_t(p.scale_plane) + size_t(band) * 16u * size_t(rsb) + size_t(r) * 4u;
  const float gs = gscale[e];

  for (int m0 = 0; m0 < len; m0 += 4) {
    const int nm = min(4, len - m0);
    int toks[4];
    for (int mi = 0; mi < 4; ++mi) toks[mi] = (mi < nm) ? (sorted_pair[beg + m0 + mi] >> 3) : 0;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int ch = kh; ch < nchunks; ch += 2) {
      const uint4 q = *reinterpret_cast<device const uint4*>(cb_base + size_t(ch) * 256u);
      const int blk0 = ch * 2;
      const uint32_t sw = *reinterpret_cast<device const uint32_t*>(sb_base + size_t(blk0 >> 2) * 64u);
      const float s0 = float(fp8_lut[(sw >> ((blk0 & 3) * 8)) & 0xffu]);
      const float s1 = float(fp8_lut[(sw >> (((blk0 + 1) & 3) * 8)) & 0xffu]);
      const half4 w0(lut_s[q.x & 255u], lut_s[(q.x >> 8) & 255u]);
      const half4 w1(lut_s[(q.x >> 16) & 255u], lut_s[(q.x >> 24) & 255u]);
      const half4 w2(lut_s[q.y & 255u], lut_s[(q.y >> 8) & 255u]);
      const half4 w3(lut_s[(q.y >> 16) & 255u], lut_s[(q.y >> 24) & 255u]);
      const half4 w4(lut_s[q.z & 255u], lut_s[(q.z >> 8) & 255u]);
      const half4 w5(lut_s[(q.z >> 16) & 255u], lut_s[(q.z >> 24) & 255u]);
      const half4 w6(lut_s[q.w & 255u], lut_s[(q.w >> 8) & 255u]);
      const half4 w7(lut_s[(q.w >> 16) & 255u], lut_s[(q.w >> 24) & 255u]);
      for (int mi = 0; mi < nm; ++mi) {
        device const half4* xb = reinterpret_cast<device const half4*>(xh + size_t(toks[mi]) * kHidden) + ch * 8;
        const float p0 = (float(dot(w0, xb[0])) + float(dot(w1, xb[1]))) + (float(dot(w2, xb[2])) + float(dot(w3, xb[3])));
        const float p1 = (float(dot(w4, xb[4])) + float(dot(w5, xb[5]))) + (float(dot(w6, xb[6])) + float(dot(w7, xb[7])));
        acc[mi] = fma(p0, s0, fma(p1, s1, acc[mi]));
      }
    }
    for (int mi = 0; mi < nm; ++mi) {
      const float tot = acc[mi] + simd_shuffle_xor(acc[mi], 16);
      const float v = round_bf16(tot * gs);
      const float partner = simd_shuffle_xor(v, 1);
      if (kh == 0 && (r & 1) == 0) {
        act_out[size_t(beg + m0 + mi) * kInter + size_t(row >> 1)] = half(softcap_swiglu(v, partner));
      }
    }
  }
}

kernel void moe_down_decodeN_k(device const uint8_t* codes [[buffer(0)]],
                               device const uint8_t* scales [[buffer(1)]],
                               device const float* gscale [[buffer(2)]],
                               device const int32_t* num_tiles [[buffer(3)]],
                               device const int32_t* tile_expert [[buffer(4)]],
                               device const int32_t* tile_begin [[buffer(5)]],
                               device const int32_t* tile_len [[buffer(6)]],
                               device const int32_t* sorted_pair [[buffer(7)]],
                               device const half* act_in [[buffer(8)]],
                               device uint16_t* expert_out [[buffer(9)]],
                               constant ExpertParams& p [[buffer(10)]],
                               uint2 tid2 [[thread_position_in_threadgroup]],
                               uint2 bid [[threadgroup_position_in_grid]]) {
  const int tile = int(bid.y);
  if (tile >= num_tiles[0]) return;
  const int len = tile_len[tile];
  if (len <= 0) return;
  const uint tid = tid2.x;
  threadgroup half2 lut_s[256];
  threadgroup half fp8_lut[256];
  lut_s[tid] = half2(half(kE2M1[tid & 15u]), half(kE2M1[(tid >> 4) & 15u]));
  lut_s[tid + 128u] = half2(half(kE2M1[(tid + 128u) & 15u]), half(kE2M1[((tid + 128u) >> 4) & 15u]));
  fp8_lut[tid] = half(e4m3_to_f32(tid));
  fp8_lut[tid + 128u] = half(e4m3_to_f32(tid + 128u));
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int e = tile_expert[tile];
  const int beg = tile_begin[tile];
  const int warp = int(tid >> 5);
  const int lane = int(tid & 31u);
  const int r = lane & 15;
  const int kh = lane >> 4;
  const int band = int(bid.x) * 4 + warp;
  const int row = band * 16 + r;

  constexpr int rcb = kInter >> 1;
  constexpr int rsb = kInter >> 4;
  constexpr int nchunks = rcb >> 4;  // 36
  device const uint8_t* cb_base = codes + size_t(e) * size_t(p.code_plane) + size_t(band) * 16u * size_t(rcb) + size_t(r) * 16u;
  device const uint8_t* sb_base = scales + size_t(e) * size_t(p.scale_plane) + size_t(band) * 16u * size_t(rsb) + size_t(r) * 4u;
  const float gs = gscale[e];

  for (int m0 = 0; m0 < len; m0 += 4) {
    const int nm = min(4, len - m0);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int ch = kh; ch < nchunks; ch += 2) {
      const uint4 q = *reinterpret_cast<device const uint4*>(cb_base + size_t(ch) * 256u);
      const int blk0 = ch * 2;
      const uint32_t sw = *reinterpret_cast<device const uint32_t*>(sb_base + size_t(blk0 >> 2) * 64u);
      const float s0 = float(fp8_lut[(sw >> ((blk0 & 3) * 8)) & 0xffu]);
      const float s1 = float(fp8_lut[(sw >> (((blk0 + 1) & 3) * 8)) & 0xffu]);
      const half4 w0(lut_s[q.x & 255u], lut_s[(q.x >> 8) & 255u]);
      const half4 w1(lut_s[(q.x >> 16) & 255u], lut_s[(q.x >> 24) & 255u]);
      const half4 w2(lut_s[q.y & 255u], lut_s[(q.y >> 8) & 255u]);
      const half4 w3(lut_s[(q.y >> 16) & 255u], lut_s[(q.y >> 24) & 255u]);
      const half4 w4(lut_s[q.z & 255u], lut_s[(q.z >> 8) & 255u]);
      const half4 w5(lut_s[(q.z >> 16) & 255u], lut_s[(q.z >> 24) & 255u]);
      const half4 w6(lut_s[q.w & 255u], lut_s[(q.w >> 8) & 255u]);
      const half4 w7(lut_s[(q.w >> 16) & 255u], lut_s[(q.w >> 24) & 255u]);
      for (int mi = 0; mi < nm; ++mi) {
        device const half4* xb = reinterpret_cast<device const half4*>(act_in + size_t(beg + m0 + mi) * kInter) + ch * 8;
        const float p0 = (float(dot(w0, xb[0])) + float(dot(w1, xb[1]))) + (float(dot(w2, xb[2])) + float(dot(w3, xb[3])));
        const float p1 = (float(dot(w4, xb[4])) + float(dot(w5, xb[5]))) + (float(dot(w6, xb[6])) + float(dot(w7, xb[7])));
        acc[mi] = fma(p0, s0, fma(p1, s1, acc[mi]));
      }
    }
    for (int mi = 0; mi < nm; ++mi) {
      const float tot = acc[mi] + simd_shuffle_xor(acc[mi], 16);
      if (kh == 0) {
        const int pair = sorted_pair[beg + m0 + mi];
        expert_out[size_t(pair) * kHidden + size_t(row)] = f32_to_bf16(tot * gs);
      }
    }
  }
}

// ---- Grouped simdgroup_half8x8 -> float8x8 MoE prefill GEMM (32 M x 64 N x 32 K, 128 threads, 9 KB SRAM) ----
// Grid: (kHidden / 64 = 36, max_tiles * 2), TG: 128.
template <bool kIsDown>
inline void moe_prefill_sg_impl(device const uint8_t* codes,
                                device const uint8_t* scales,
                                device const float* gscale,
                                device const int32_t* num_tiles,
                                device const int32_t* tile_expert,
                                device const int32_t* tile_begin,
                                device const int32_t* tile_len,
                                device const int32_t* sorted_pair,
                                device const uint16_t* x_buf,
                                device uint16_t* out_buf,
                                constant ExpertParams& p,
                                uint tid,
                                uint2 bid,
                                threadgroup half (*xs)[40],
                                threadgroup half (*ws)[40],
                                threadgroup float (*out_s)[64],
                                threadgroup half2* lut_s,
                                threadgroup half* fp8_lut) {
  const int tile = int(bid.y >> 1);
  if (tile >= num_tiles[0]) return;
  const int m0 = int(bid.y & 1u) * 32;
  const int len = tile_len[tile];
  if (m0 >= len) return;
  const int nm = min(32, len - m0);
  const int e = tile_expert[tile];
  const int beg = tile_begin[tile] + m0;
  const int n0 = int(bid.x) * 64;
  const int band0 = n0 >> 4;  // 4 T16 bands of 16 rows

  lut_s[tid] = half2(half(kE2M1[tid & 15u]), half(kE2M1[(tid >> 4) & 15u]));
  lut_s[tid + 128u] = half2(half(kE2M1[(tid + 128u) & 15u]), half(kE2M1[((tid + 128u) >> 4) & 15u]));
  fp8_lut[tid] = half(e4m3_to_f32(tid));
  fp8_lut[tid + 128u] = half(e4m3_to_f32(tid + 128u));
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr int kCols = kIsDown ? kInter : kHidden;
  device const uint8_t* ec = codes + size_t(e) * size_t(p.code_plane);
  device const uint8_t* es = scales + size_t(e) * size_t(p.scale_plane);
  const float gs = (p.format == 0) ? gscale[e] : 1.0f;

  const int warp = int(tid >> 5);
  const int wm = warp >> 1;
  const int wn = warp & 1;

  simdgroup_float8x8 acc[2][4];
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  for (int k0 = 0; k0 < kCols; k0 += 32) {
    // Load 32 M x 32 K of X (BF16) -> half xs[32][32]
    {
      const int xr = int(tid >> 2);
      const int xc = int(tid & 3u) * 8;
      threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(&xs[xr][xc]);
      if (xr < nm) {
        const int sidx = beg + xr;
        const int src_row = kIsDown ? sidx : (sorted_pair[sidx] >> 3);
        const uint4 xv = *reinterpret_cast<device const uint4*>(x_buf + size_t(src_row) * kCols + k0 + xc);
        xdst[0] = half4(half(as_type<float>(xv.x << 16)), half(as_type<float>(xv.x & 0xffff0000u)),
                        half(as_type<float>(xv.y << 16)), half(as_type<float>(xv.y & 0xffff0000u)));
        xdst[1] = half4(half(as_type<float>(xv.z << 16)), half(as_type<float>(xv.z & 0xffff0000u)),
                        half(as_type<float>(xv.w << 16)), half(as_type<float>(xv.w & 0xffff0000u)));
      } else {
        xdst[0] = half4(0.0h); xdst[1] = half4(0.0h);
      }
    }

    // Load 64 N x 32 K of T16 weights -> half ws[64][32] (128 threads, 16 elements per thread)
    {
      const int local_r = int(tid >> 1);  // 0..63
      const int sub = int(tid & 1u);      // 0 or 1 (16 cols each)
      const int band = band0 + (local_r >> 4);
      const int r = local_r & 15;
      threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(&ws[local_r][sub * 16]);
      if (p.format == 0) {
        constexpr int rcb = kCols >> 1;
        constexpr int rsb = kCols >> 4;
        const int ch = k0 >> 5;
        const int blk = ch * 2 + sub;
        device const uint8_t* cb = ec + size_t(band) * 16u * size_t(rcb) + size_t(ch) * 256u + size_t(r) * 16u + size_t(sub) * 8u;
        device const uint8_t* sb = es + size_t(band) * 16u * size_t(rsb) + size_t(blk >> 2) * 64u + size_t(r) * 4u;
        const uint2 q = *reinterpret_cast<device const uint2*>(cb);
        const uint32_t sw = *reinterpret_cast<device const uint32_t*>(sb);
        const half sch = fp8_lut[(sw >> ((blk & 3) * 8)) & 0xffu];
        dst4[0] = half4(lut_s[q.x & 255u], lut_s[(q.x >> 8) & 255u]) * sch;
        dst4[1] = half4(lut_s[(q.x >> 16) & 255u], lut_s[(q.x >> 24) & 255u]) * sch;
        dst4[2] = half4(lut_s[q.y & 255u], lut_s[(q.y >> 8) & 255u]) * sch;
        dst4[3] = half4(lut_s[(q.y >> 16) & 255u], lut_s[(q.y >> 24) & 255u]) * sch;
      } else {
        constexpr int rcb = kCols;
        constexpr int rsb = kCols >> 5;
        const int ch = (k0 >> 4) + sub;
        const int blk = ch >> 1;
        device const uint8_t* cb = ec + size_t(band) * 16u * size_t(rcb) + size_t(ch) * 256u + size_t(r) * 16u;
        device const uint8_t* sb = es + size_t(band) * 16u * size_t(rsb) + size_t(blk >> 2) * 64u + size_t(r) * 4u;
        const uint4 q = *reinterpret_cast<device const uint4*>(cb);
        const uint32_t sw = *reinterpret_cast<device const uint32_t*>(sb);
        const float sc = ue8m0_to_f32(uint8_t((sw >> ((blk & 3) * 8)) & 0xffu));
        for (int w = 0; w < 4; ++w) {
          const uint32_t cw = q[w];
          dst4[w] = half4(float4(e4m3_to_f32(cw & 0xffu), e4m3_to_f32((cw >> 8) & 0xffu),
                                 e4m3_to_f32((cw >> 16) & 0xffu), e4m3_to_f32((cw >> 24) & 0xffu)) * sc);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int kk = 0; kk < 32; kk += 8) {
      simdgroup_half8x8 a0, a1;
      simdgroup_load(a0, &xs[wm * 16 + 0][kk], 40);
      simdgroup_load(a1, &xs[wm * 16 + 8][kk], 40);
      for (int j = 0; j < 4; ++j) {
        simdgroup_half8x8 b;
        simdgroup_load(b, &ws[wn * 32 + j * 8][kk], 40, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc[0][j], a0, b, acc[0][j]);
        simdgroup_multiply_accumulate(acc[1][j], a1, b, acc[1][j]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 4; ++j) simdgroup_store(acc[i][j], &out_s[wm * 16 + i * 8][wn * 32 + j * 8], 64);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (kIsDown) {
    for (int idx = int(tid); idx < nm * 64; idx += 128) {
      const int mr = idx >> 6, nc = idx & 63;
      const int pair = sorted_pair[beg + mr];
      out_buf[size_t(pair) * kHidden + size_t(n0 + nc)] = f32_to_bf16(out_s[mr][nc] * gs);
    }
  } else {
    for (int idx = int(tid); idx < nm * 32; idx += 128) {
      const int mr = idx >> 5, cc = idx & 31;
      const float g = round_bf16(out_s[mr][2 * cc] * gs);
      const float u = round_bf16(out_s[mr][2 * cc + 1] * gs);
      out_buf[size_t(beg + mr) * kInter + size_t((n0 >> 1) + cc)] = f32_to_bf16(softcap_swiglu(g, u));
    }
  }
}

kernel void moe_gate_up_prefill_k(device const uint8_t* codes [[buffer(0)]],
                                  device const uint8_t* scales [[buffer(1)]],
                                  device const float* gscale [[buffer(2)]],
                                  device const int32_t* num_tiles [[buffer(3)]],
                                  device const int32_t* tile_expert [[buffer(4)]],
                                  device const int32_t* tile_begin [[buffer(5)]],
                                  device const int32_t* tile_len [[buffer(6)]],
                                  device const int32_t* sorted_pair [[buffer(7)]],
                                  device const uint16_t* x_buf [[buffer(8)]],
                                  device uint16_t* act_out [[buffer(9)]],
                                  constant ExpertParams& p [[buffer(10)]],
                                  uint2 tid2 [[thread_position_in_threadgroup]],
                                  uint2 bid [[threadgroup_position_in_grid]]) {
  threadgroup union {
    struct {
      half xs[32][40];
      half ws[64][40];
    } ld;
    float out_s[32][64];
  } sm;
  threadgroup half2 lut_s[256];
  threadgroup half fp8_lut[256];
  moe_prefill_sg_impl<false>(codes, scales, gscale, num_tiles, tile_expert, tile_begin, tile_len,
                             sorted_pair, x_buf, act_out, p, tid2.x, bid, sm.ld.xs, sm.ld.ws, sm.out_s, lut_s, fp8_lut);
}

kernel void moe_down_prefill_k(device const uint8_t* codes [[buffer(0)]],
                               device const uint8_t* scales [[buffer(1)]],
                               device const float* gscale [[buffer(2)]],
                               device const int32_t* num_tiles [[buffer(3)]],
                               device const int32_t* tile_expert [[buffer(4)]],
                               device const int32_t* tile_begin [[buffer(5)]],
                               device const int32_t* tile_len [[buffer(6)]],
                               device const int32_t* sorted_pair [[buffer(7)]],
                               device const uint16_t* act_in [[buffer(8)]],
                               device uint16_t* expert_out [[buffer(9)]],
                               constant ExpertParams& p [[buffer(10)]],
                               uint2 tid2 [[thread_position_in_threadgroup]],
                               uint2 bid [[threadgroup_position_in_grid]]) {
  threadgroup union {
    struct {
      half xs[32][40];
      half ws[64][40];
    } ld;
    float out_s[32][64];
  } sm;
  threadgroup half2 lut_s[256];
  threadgroup half fp8_lut[256];
  moe_prefill_sg_impl<true>(codes, scales, gscale, num_tiles, tile_expert, tile_begin, tile_len,
                            sorted_pair, act_in, expert_out, p, tid2.x, bid, sm.ld.xs, sm.ld.ws, sm.out_s, lut_s, fp8_lut);
}

// ---- Combine + mlp_sconv + residual ----
struct CombineParams {
  int32_t tokens;
  int32_t rows;
  int32_t max_seqs;
  int32_t slot;
  int32_t has_conv;
  int32_t has_y;
  int32_t decode;
  int32_t has_live;
};

// Decode combine: Grid (kHidden / 256 = 9, tokens), TG 256.
kernel void moe_combine_decode_k(device const int32_t* live_tokens [[buffer(0)]],
                                 device const int32_t* tok_row [[buffer(1)]],
                                 device const int32_t* row_seq [[buffer(2)]],
                                 device const int32_t* tok_pos [[buffer(3)]],
                                 device const float* topk_weight [[buffer(4)]],
                                 device const uint16_t* expert_out [[buffer(5)]],
                                 device uint16_t* y_out [[buffer(6)]],
                                 device uint16_t* conv [[buffer(7)]],
                                 device const float* taps_buf [[buffer(8)]],
                                 device const float* h_in [[buffer(9)]],
                                 device uint16_t* x_out [[buffer(10)]],
                                 constant CombineParams& p [[buffer(11)]],
                                 uint2 gid [[thread_position_in_grid]]) {
  const int c = int(gid.x);
  const int t = int(gid.y);
  if (c >= kHidden || t >= p.tokens) return;
  if (p.has_live && t >= live_tokens[0]) return;
  const int b = tok_row[t];
  if (b < 0) return;

  float sum = 0.0f;
  for (int j = 0; j < kTopK; ++j) {
    const float w = topk_weight[t * kTopK + j];
    const float o = bf16_to_f32(expert_out[size_t(t * kTopK + j) * kHidden + size_t(c)]);
    sum += w * o;
  }
  const uint16_t yb = f32_to_bf16(sum);
  if (p.has_y) y_out[size_t(t) * kHidden + size_t(c)] = yb;
  if (!p.has_conv) return;

  const int seq = row_seq[b];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int pos = tok_pos[t];
  const float z0 = bf16_to_f32(yb);
  const float4 taps = *reinterpret_cast<device const float4*>(taps_buf + size_t(c) * 4);
  device uint16_t* hist = conv + (size_t(seq) * kConvSlots + size_t(p.slot)) * (kConvFrames * kConvWidth) + size_t(kConvOffMlp + c);
  auto hread = [&](int pp) -> float {
    return pp < 0 ? 0.0f : bf16_to_f32(hist[size_t(pp & (kConvFrames - 1)) * kConvWidth]);
  };
  const float z1 = hread(pos - 1), z2 = hread(pos - 2), z3 = hread(pos - 3);
  const float d = round_bf16((((taps.w * z3 + taps.z * z2) + taps.y * z1) + taps.x * z0 + z0) / kStaticConvDiv);
  x_out[size_t(t) * kHidden + size_t(c)] = f32_to_bf16(h_in[size_t(t) * kHidden + size_t(c)] + d);
  hist[size_t(pos & (kConvFrames - 1)) * kConvWidth] = yb;
}

// Prefill combine: Grid (kHidden / 256 = 9, rows * ceil(tokens/32)), TG 256. 32-token chunks with 3-token causal halo!
kernel void moe_combine_prefill_k(device const int32_t* row_seq [[buffer(0)]],
                                  device const int32_t* row_npast [[buffer(1)]],
                                  device const int32_t* row_ntok [[buffer(2)]],
                                  device const int32_t* row_tok0 [[buffer(3)]],
                                  device const float* topk_weight [[buffer(4)]],
                                  device const uint16_t* expert_out [[buffer(5)]],
                                  device uint16_t* y_out [[buffer(6)]],
                                  device uint16_t* conv [[buffer(7)]],
                                  device const float* taps_buf [[buffer(8)]],
                                  device const float* h_in [[buffer(9)]],
                                  device uint16_t* x_out [[buffer(10)]],
                                  constant CombineParams& p [[buffer(11)]],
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
  device uint16_t* hist = conv + (size_t(seq) * kConvSlots + size_t(p.slot)) * (kConvFrames * kConvWidth) + size_t(kConvOffMlp + c);
  auto hread = [&](int pp) -> float {
    return pp < 0 ? 0.0f : bf16_to_f32(hist[size_t(pp & (kConvFrames - 1)) * kConvWidth]);
  };
  auto comb_tok = [&](int i) -> uint16_t {
    const int t = t0 + i;
    float sum = 0.0f;
    for (int j = 0; j < kTopK; ++j) {
      const float w = topk_weight[t * kTopK + j];
      const float o = bf16_to_f32(expert_out[size_t(t * kTopK + j) * kHidden + size_t(c)]);
      sum = fma(w, o, sum);
    }
    return f32_to_bf16(sum);
  };
  auto halo_f = [&](int i) -> float {
    if (i < 0) return hread(p0 + i);
    return bf16_to_f32(comb_tok(i));
  };
  float z3 = halo_f(i0 - 3);
  float z2 = halo_f(i0 - 2);
  float z1 = halo_f(i0 - 1);
  for (int i = i0; i < i1; ++i) {
    const int t = t0 + i;
    const uint16_t yb = comb_tok(i);
    if (p.has_y) y_out[size_t(t) * kHidden + size_t(c)] = yb;
    const float z0 = bf16_to_f32(yb);
    const float d = round_bf16((((taps.w * z3 + taps.z * z2) + taps.y * z1) + taps.x * z0 + z0) / kStaticConvDiv);
    x_out[size_t(t) * kHidden + size_t(c)] = f32_to_bf16(h_in[size_t(t) * kHidden + size_t(c)] + d);
    if (i >= n - kConvFrames) hist[size_t((p0 + i) & (kConvFrames - 1)) * kConvWidth] = yb;
    z3 = z2; z2 = z1; z1 = z0;
  }
}
)msl";

constexpr const char* kLib = "metal_moe";

Status dispatch_gate_up(backend::Stream& s, const ExpertMatrix& w13, const MoeDispatch& disp,
                        const uint16_t* x_buf, bool x_is_f16, uint16_t* act_out, bool out_is_f16,
                        uint16_t* debug_gu, bool prefill, int tokens = 0) {
  struct {
    int32_t format, x_is_f16, out_is_f16, has_debug;
    uint64_t code_plane, scale_plane;
  } p{w13.format == ExpertFormat::kNvfp4 ? 0 : 1, x_is_f16 ? 1 : 0, out_is_f16 ? 1 : 0, debug_gu ? 1 : 0,
      w13.code_plane(), w13.scale_plane()};
  const void* dummy = act_out;
  if (!prefill && tokens == 1 && w13.format == ExpertFormat::kNvfp4 && x_is_f16 && out_is_f16 && !debug_gu) {
    mtl::BufferArg bufs[9] = {
        {0, w13.codes}, {1, w13.scales}, {2, w13.gscale}, {3, disp.num_tiles},
        {4, disp.tile_expert}, {5, disp.tile_begin}, {6, disp.sorted_pair}, {7, x_buf}, {8, act_out},
    };
    mtl::BytesArg bytes[1] = {{9, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kMoeMsl;
    d.kernel_name = "moe_gate_up_decode1_k";
    d.grid[0] = static_cast<uint32_t>(kHidden / 64);  // 36
    d.grid[1] = static_cast<uint32_t>(disp.max_tiles);
    d.tg[0] = 128;
    d.bufs = bufs;
    d.num_bufs = 9;
    d.bytes = bytes;
    d.num_bytes = 1;
    return mtl::dispatch(s, d);
  }
  if (!prefill && tokens >= 2 && tokens <= 32 && w13.format == ExpertFormat::kNvfp4 && x_is_f16 && out_is_f16 && !debug_gu) {
    mtl::BufferArg bufs[10] = {
        {0, w13.codes}, {1, w13.scales}, {2, w13.gscale}, {3, disp.num_tiles},
        {4, disp.tile_expert}, {5, disp.tile_begin}, {6, disp.tile_len}, {7, disp.sorted_pair},
        {8, x_buf}, {9, act_out},
    };
    mtl::BytesArg bytes[1] = {{10, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kMoeMsl;
    d.kernel_name = "moe_gate_up_decodeN_k";
    d.grid[0] = static_cast<uint32_t>(kHidden / 64);  // 36
    d.grid[1] = static_cast<uint32_t>(disp.max_tiles);
    d.tg[0] = 128;
    d.bufs = bufs;
    d.num_bufs = 10;
    d.bytes = bytes;
    d.num_bytes = 1;
    return mtl::dispatch(s, d);
  }
  if (prefill && !debug_gu) {
    mtl::BufferArg bufs[10] = {
        {0, w13.codes},
        {1, w13.scales},
        {2, w13.gscale ? static_cast<const void*>(w13.gscale) : dummy},
        {3, disp.num_tiles},
        {4, disp.tile_expert},
        {5, disp.tile_begin},
        {6, disp.tile_len},
        {7, disp.sorted_pair},
        {8, x_buf},
        {9, act_out},
    };
    mtl::BytesArg bytes[1] = {{10, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kMoeMsl;
    d.kernel_name = "moe_gate_up_prefill_k";
    d.grid[0] = static_cast<uint32_t>(kHidden / 64);  // 36
    d.grid[1] = static_cast<uint32_t>(disp.max_tiles * 2);
    d.tg[0] = 128;
    d.bufs = bufs;
    d.num_bufs = 10;
    d.bytes = bytes;
    d.num_bytes = 1;
    return mtl::dispatch(s, d);
  }
  mtl::BufferArg bufs[11] = {
      {0, w13.codes},
      {1, w13.scales},
      {2, w13.gscale ? static_cast<const void*>(w13.gscale) : dummy},
      {3, disp.num_tiles},
      {4, disp.tile_expert},
      {5, disp.tile_begin},
      {6, disp.tile_len},
      {7, disp.sorted_pair},
      {8, x_buf},
      {9, act_out},
      {10, debug_gu ? static_cast<const void*>(debug_gu) : dummy},
  };
  mtl::BytesArg bytes[1] = {{11, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kMoeMsl;
  d.kernel_name = "moe_gate_up_decode_k";
  d.grid[0] = static_cast<uint32_t>(kHidden / 16);  // 144
  d.grid[1] = static_cast<uint32_t>(disp.max_tiles);
  d.tg[0] = 128;
  d.bufs = bufs;
  d.num_bufs = 11;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status dispatch_down(backend::Stream& s, const ExpertMatrix& w2, const MoeDispatch& disp,
                     const uint16_t* act_in, bool x_is_f16, uint16_t* expert_out, bool prefill, int tokens = 0) {
  struct {
    int32_t format, x_is_f16, out_is_f16, has_debug;
    uint64_t code_plane, scale_plane;
  } p{w2.format == ExpertFormat::kNvfp4 ? 0 : 1, x_is_f16 ? 1 : 0, 0, 0, w2.code_plane(), w2.scale_plane()};
  const void* dummy = expert_out;
  if (!prefill && tokens == 1 && w2.format == ExpertFormat::kNvfp4 && x_is_f16) {
    mtl::BufferArg bufs[9] = {
        {0, w2.codes}, {1, w2.scales}, {2, w2.gscale}, {3, disp.num_tiles},
        {4, disp.tile_expert}, {5, disp.tile_begin}, {6, disp.sorted_pair}, {7, act_in}, {8, expert_out},
    };
    mtl::BytesArg bytes[1] = {{9, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kMoeMsl;
    d.kernel_name = "moe_down_decode1_k";
    d.grid[0] = static_cast<uint32_t>(kHidden / 64);  // 36
    d.grid[1] = static_cast<uint32_t>(disp.max_tiles);
    d.tg[0] = 128;
    d.bufs = bufs;
    d.num_bufs = 9;
    d.bytes = bytes;
    d.num_bytes = 1;
    return mtl::dispatch(s, d);
  }
  if (!prefill && tokens >= 2 && tokens <= 32 && w2.format == ExpertFormat::kNvfp4 && x_is_f16) {
    mtl::BufferArg bufs[10] = {
        {0, w2.codes}, {1, w2.scales}, {2, w2.gscale}, {3, disp.num_tiles},
        {4, disp.tile_expert}, {5, disp.tile_begin}, {6, disp.tile_len}, {7, disp.sorted_pair},
        {8, act_in}, {9, expert_out},
    };
    mtl::BytesArg bytes[1] = {{10, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kMoeMsl;
    d.kernel_name = "moe_down_decodeN_k";
    d.grid[0] = static_cast<uint32_t>(kHidden / 64);  // 36
    d.grid[1] = static_cast<uint32_t>(disp.max_tiles);
    d.tg[0] = 128;
    d.bufs = bufs;
    d.num_bufs = 10;
    d.bytes = bytes;
    d.num_bytes = 1;
    return mtl::dispatch(s, d);
  }
  mtl::BufferArg bufs[10] = {
      {0, w2.codes},
      {1, w2.scales},
      {2, w2.gscale ? static_cast<const void*>(w2.gscale) : dummy},
      {3, disp.num_tiles},
      {4, disp.tile_expert},
      {5, disp.tile_begin},
      {6, disp.tile_len},
      {7, disp.sorted_pair},
      {8, act_in},
      {9, expert_out},
  };
  mtl::BytesArg bytes[1] = {{10, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kMoeMsl;
  if (prefill) {
    d.kernel_name = "moe_down_prefill_k";
    d.grid[0] = static_cast<uint32_t>(kHidden / 64);  // 36
    d.grid[1] = static_cast<uint32_t>(disp.max_tiles * 2);
    d.tg[0] = 128;
  } else {
    d.kernel_name = "moe_down_decode_k";
    d.grid[0] = static_cast<uint32_t>(kHidden / 16);  // 144
    d.grid[1] = static_cast<uint32_t>(disp.max_tiles);
    d.tg[0] = 128;
  }
  d.bufs = bufs;
  d.num_bufs = 10;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

}  // namespace

size_t route_workspace_bytes(int tokens) {
  const size_t lg = (static_cast<size_t>(tokens) * kExperts * sizeof(float) + 255) & ~size_t{255};
  const size_t xh = (static_cast<size_t>(tokens) * kHidden * sizeof(uint16_t) + 255) & ~size_t{255};
  return lg + xh;
}

Status route(backend::Stream& s, const RouteArgs& a) {
  if (a.tokens <= 0 || !a.router || !a.bias || !a.logits || !a.dispatch.topk_expert || !a.dispatch.topk_weight)
    return invalid_argument("metal moe::route: bad arguments");
  struct {
    int32_t tokens, has_live, has_tok_row, has_depth, nblocks, has_x_out, has_xh, tile_tokens, max_tiles;
  } p{a.tokens,
      a.live_tokens ? 1 : 0,
      a.tok_row ? 1 : 0,
      a.depth.query ? 1 : 0,
      a.depth.nblocks,
      a.x_out ? 1 : 0,
      a.xh ? 1 : 0,
      a.dispatch.tile_tokens,
      a.dispatch.max_tiles};
  const void* dummy = a.logits;
  auto bp = [&](int i) -> const void* {
    return (a.depth.query && i < a.depth.nblocks && a.depth.blocks[i]) ? static_cast<const void*>(a.depth.blocks[i]) : dummy;
  };
  if (a.tokens <= 32 && a.xh) {
    if (a.depth.query) {
      mtl::BufferArg bufs[12] = {
          {0, a.live_tokens ? static_cast<const void*>(a.live_tokens) : dummy},
          {1, a.tok_row ? static_cast<const void*>(a.tok_row) : dummy},
          {2, a.x ? static_cast<const void*>(a.x) : dummy},
          {3, bp(0)},
          {4, bp(1)},
          {5, bp(2)},
          {6, bp(3)},
          {7, a.depth.h ? static_cast<const void*>(a.depth.h) : dummy},
          {8, a.depth.query ? static_cast<const void*>(a.depth.query) : dummy},
          {9, a.depth.norm ? static_cast<const void*>(a.depth.norm) : dummy},
          {10, a.x_out ? static_cast<const void*>(a.x_out) : dummy},
          {11, a.xh},
      };
      mtl::BytesArg bytes[1] = {{12, &p, sizeof(p)}};
      mtl::Dispatch d;
      d.library_name = kLib;
      d.msl_source = kMoeMsl;
      d.kernel_name = "moe_route_prep_k";
      d.grid[0] = static_cast<uint32_t>(a.tokens);
      d.tg[0] = 256;
      d.bufs = bufs;
      d.num_bufs = 12;
      d.bytes = bytes;
      d.num_bytes = 1;
      TS_RETURN_IF_ERROR(mtl::dispatch(s, d));
    }
    {
      mtl::BufferArg bufs[6] = {
          {0, a.live_tokens ? static_cast<const void*>(a.live_tokens) : dummy},
          {1, a.tok_row ? static_cast<const void*>(a.tok_row) : dummy},
          {2, a.x ? static_cast<const void*>(a.x) : dummy},
          {3, a.xh},
          {4, a.router},
          {5, a.logits},
      };
      mtl::BytesArg bytes[1] = {{6, &p, sizeof(p)}};
      mtl::Dispatch d;
      d.library_name = kLib;
      d.msl_source = kMoeMsl;
      d.kernel_name = "moe_route_gemv_k";
      d.grid[0] = 16;
      d.grid[1] = static_cast<uint32_t>(a.tokens);
      d.tg[0] = 256;
      d.bufs = bufs;
      d.num_bufs = 6;
      d.bytes = bytes;
      d.num_bytes = 1;
      TS_RETURN_IF_ERROR(mtl::dispatch(s, d));
    }
    if (a.tokens == 1) {
      mtl::BufferArg bufs[11] = {
          {0, a.live_tokens ? static_cast<const void*>(a.live_tokens) : dummy},
          {1, a.tok_row ? static_cast<const void*>(a.tok_row) : dummy},
          {2, a.logits},
          {3, a.bias},
          {4, a.dispatch.topk_expert},
          {5, a.dispatch.topk_weight},
          {6, a.dispatch.sorted_pair},
          {7, a.dispatch.num_tiles},
          {8, a.dispatch.tile_expert},
          {9, a.dispatch.tile_begin},
          {10, a.dispatch.tile_len},
      };
      mtl::BytesArg bytes[1] = {{11, &p, sizeof(p)}};
      mtl::Dispatch d;
      d.library_name = kLib;
      d.msl_source = kMoeMsl;
      d.kernel_name = "moe_route_topk1_k";
      d.grid[0] = 1;
      d.tg[0] = 32;
      d.bufs = bufs;
      d.num_bufs = 11;
      d.bytes = bytes;
      d.num_bytes = 1;
      return mtl::dispatch(s, d);
    }
    {
      mtl::BufferArg bufs[13] = {
          {0, a.live_tokens ? static_cast<const void*>(a.live_tokens) : dummy},
          {1, a.tok_row ? static_cast<const void*>(a.tok_row) : dummy},
          {2, a.logits},
          {3, a.bias},
          {4, a.dispatch.topk_expert},
          {5, a.dispatch.topk_weight},
          {6, a.dispatch.expert_count},
          {7, a.dispatch.expert_offset},
          {8, a.dispatch.sorted_pair},
          {9, a.dispatch.num_tiles},
          {10, a.dispatch.tile_expert},
          {11, a.dispatch.tile_begin},
          {12, a.dispatch.tile_len},
      };
      mtl::BytesArg bytes[1] = {{13, &p, sizeof(p)}};
      mtl::Dispatch d;
      d.library_name = kLib;
      d.msl_source = kMoeMsl;
      d.kernel_name = "moe_route_topk_dispatch_k";
      d.grid[0] = 1;
      d.tg[0] = 256;
      d.bufs = bufs;
      d.num_bufs = 13;
      d.bytes = bytes;
      d.num_bytes = 1;
      return mtl::dispatch(s, d);
    }
  }
  {
    mtl::BufferArg bufs[17] = {
        {0, a.live_tokens ? static_cast<const void*>(a.live_tokens) : dummy},
        {1, a.tok_row ? static_cast<const void*>(a.tok_row) : dummy},
        {2, a.x ? static_cast<const void*>(a.x) : dummy},
        {3, bp(0)},
        {4, bp(1)},
        {5, bp(2)},
        {6, bp(3)},
        {7, a.depth.h ? static_cast<const void*>(a.depth.h) : dummy},
        {8, a.depth.query ? static_cast<const void*>(a.depth.query) : dummy},
        {9, a.depth.norm ? static_cast<const void*>(a.depth.norm) : dummy},
        {10, a.x_out ? static_cast<const void*>(a.x_out) : dummy},
        {11, a.router},
        {12, a.bias},
        {13, a.xh ? static_cast<const void*>(a.xh) : dummy},
        {14, a.logits},
        {15, a.dispatch.topk_expert},
        {16, a.dispatch.topk_weight},
    };
    mtl::BytesArg bytes[1] = {{17, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kMoeMsl;
    d.kernel_name = "moe_route_tok_k";
    d.grid[0] = static_cast<uint32_t>(a.tokens);
    d.tg[0] = 256;
    d.bufs = bufs;
    d.num_bufs = 17;
    d.bytes = bytes;
    d.num_bytes = 1;
    TS_RETURN_IF_ERROR(mtl::dispatch(s, d));
  }
  {
    mtl::BufferArg bufs[8] = {
        {0, a.dispatch.topk_expert},
        {1, a.dispatch.expert_count},
        {2, a.dispatch.expert_offset},
        {3, a.dispatch.sorted_pair},
        {4, a.dispatch.num_tiles},
        {5, a.dispatch.tile_expert},
        {6, a.dispatch.tile_begin},
        {7, a.dispatch.tile_len},
    };
    mtl::BytesArg bytes[1] = {{8, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kMoeMsl;
    d.kernel_name = "moe_route_dispatch_k";
    d.grid[0] = 1;
    d.tg[0] = 256;
    d.bufs = bufs;
    d.num_bufs = 8;
    d.bytes = bytes;
    d.num_bytes = 1;
    return mtl::dispatch(s, d);
  }
}

Status gate_up_decode(backend::Stream& s, const ExpertsDecodeArgs& a) {
  return dispatch_gate_up(s, a.w.w13, a.dispatch, a.xh, true, a.act, true, a.debug_gate_up, false, a.tokens);
}

Status route_gate_up_decode(backend::Stream& s, const RouteGateUpArgs& a) {
  RouteArgs ra;
  ra.tokens = 1;
  ra.live_tokens = a.live_tokens;
  ra.tok_row = a.tok_row;
  ra.x = a.x;
  ra.router = a.router;
  ra.bias = a.bias;
  ra.format = a.w.w13.format;
  ra.xh = a.xh;
  ra.logits = a.logits;
  ra.dispatch = a.dispatch;
  TS_RETURN_IF_ERROR(route(s, ra));
  ExpertsDecodeArgs ea;
  ea.w = a.w;
  ea.dispatch = a.dispatch;
  ea.tokens = 1;
  ea.xh = a.xh;
  ea.act = a.act;
  return gate_up_decode(s, ea);
}

Status down_combine_decode(backend::Stream& s, const DownCombineArgs& a) {
  if (a.tokens <= 0 || !a.act) return invalid_argument("metal moe::down_combine_decode: bad args");
  if (a.tokens == 1 && !a.expert_out && a.w.w2.format == ExpertFormat::kNvfp4 && (a.y || a.conv.data)) {
    struct {
      uint64_t code_plane, scale_plane;
      int32_t max_seqs, slot, has_conv, has_y, has_live;
    } p{a.w.w2.code_plane(), a.w.w2.scale_plane(), a.conv.max_seqs, a.slot,
        a.conv.data ? 1 : 0, a.y ? 1 : 0, a.live_tokens ? 1 : 0};
    const void* dummy = a.act;
    mtl::BufferArg bufs[17] = {
        {0, a.w.w2.codes},
        {1, a.w.w2.scales},
        {2, a.w.w2.gscale},
        {3, a.dispatch.num_tiles},
        {4, a.dispatch.tile_expert},
        {5, a.dispatch.tile_begin},
        {6, a.act},
        {7, a.dispatch.topk_weight},
        {8, a.live_tokens ? static_cast<const void*>(a.live_tokens) : dummy},
        {9, a.tok_row ? static_cast<const void*>(a.tok_row) : dummy},
        {10, a.row_seq ? static_cast<const void*>(a.row_seq) : dummy},
        {11, a.tok_pos ? static_cast<const void*>(a.tok_pos) : dummy},
        {12, a.y ? static_cast<const void*>(a.y) : dummy},
        {13, a.conv.data ? static_cast<const void*>(a.conv.data) : dummy},
        {14, a.taps ? static_cast<const void*>(a.taps) : dummy},
        {15, a.h ? static_cast<const void*>(a.h) : dummy},
        {16, a.x_out ? static_cast<const void*>(a.x_out) : dummy},
    };
    mtl::BytesArg bytes[1] = {{17, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kMoeMsl;
    d.kernel_name = "moe_down_combine_decode1_k";
    d.grid[0] = static_cast<uint32_t>(kHidden / 16);  // 144
    d.tg[0] = 256;
    d.bufs = bufs;
    d.num_bufs = 17;
    d.bytes = bytes;
    d.num_bytes = 1;
    return mtl::dispatch(s, d);
  }
  const size_t eo_bytes = static_cast<size_t>(a.tokens) * kTopK * kHidden * sizeof(uint16_t);
  uint16_t* eo = a.expert_out ? a.expert_out : static_cast<uint16_t*>(mtl::scratch_buffer(s, "moe_eo", eo_bytes));
  if (!eo) return internal_error("metal moe::down_combine_decode: scratch alloc failed");
  TS_RETURN_IF_ERROR(dispatch_down(s, a.w.w2, a.dispatch, a.act, true, eo, false, a.tokens));
  if (!a.y && !a.conv.data) return Status::ok();

  struct {
    int32_t tokens, rows, max_seqs, slot, has_conv, has_y, decode, has_live;
  } p{a.tokens, 0, a.conv.max_seqs, a.slot, a.conv.data ? 1 : 0, a.y ? 1 : 0, 1, a.live_tokens ? 1 : 0};
  const void* dummy = eo;
  mtl::BufferArg bufs[11] = {
      {0, a.live_tokens ? static_cast<const void*>(a.live_tokens) : dummy},
      {1, a.tok_row ? static_cast<const void*>(a.tok_row) : dummy},
      {2, a.row_seq ? static_cast<const void*>(a.row_seq) : dummy},
      {3, a.tok_pos ? static_cast<const void*>(a.tok_pos) : dummy},
      {4, a.dispatch.topk_weight},
      {5, eo},
      {6, a.y ? static_cast<const void*>(a.y) : dummy},
      {7, a.conv.data ? static_cast<const void*>(a.conv.data) : dummy},
      {8, a.taps ? static_cast<const void*>(a.taps) : dummy},
      {9, a.h ? static_cast<const void*>(a.h) : dummy},
      {10, a.x_out ? static_cast<const void*>(a.x_out) : dummy},
  };
  mtl::BytesArg bytes[1] = {{11, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kMoeMsl;
  d.kernel_name = "moe_combine_decode_k";
  d.grid[0] = static_cast<uint32_t>(kHidden / 256);
  d.grid[1] = static_cast<uint32_t>(a.tokens);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 11;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status gate_up_prefill(backend::Stream& s, const ExpertsPrefillArgs& a) {
  return dispatch_gate_up(s, a.w.w13, a.dispatch, a.x, false, a.act, false, nullptr, true);
}

Status down_prefill(backend::Stream& s, const ExpertsPrefillArgs& a) {
  return dispatch_down(s, a.w.w2, a.dispatch, a.act, false, a.expert_out, true);
}

Status combine_prefill(backend::Stream& s, const CombineArgs& a) {
  if (!a.batch || !a.expert_out || !a.conv.data || !a.taps || !a.h || !a.x_out)
    return invalid_argument("metal moe::combine_prefill: bad args");
  struct {
    int32_t tokens, rows, max_seqs, slot, has_conv, has_y, decode, has_live;
  } p{a.tokens, a.rows, a.conv.max_seqs, a.slot, 1, a.y ? 1 : 0, 0, 0};
  const void* dummy = a.x_out;
  mtl::BufferArg bufs[11] = {
      {0, a.batch->row_seq},
      {1, a.batch->row_npast},
      {2, a.batch->row_ntok},
      {3, a.batch->row_tok0},
      {4, a.dispatch.topk_weight},
      {5, a.expert_out},
      {6, a.y ? static_cast<const void*>(a.y) : dummy},
      {7, a.conv.data},
      {8, a.taps},
      {9, a.h},
      {10, a.x_out},
  };
  mtl::BytesArg bytes[1] = {{11, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kMoeMsl;
  d.kernel_name = "moe_combine_prefill_k";
  d.grid[0] = static_cast<uint32_t>(kHidden / 256);
  const uint32_t nchunks = backend::div_up<uint32_t>(static_cast<uint32_t>(a.tokens), 32u);
  d.grid[1] = static_cast<uint32_t>(a.rows) * nchunks;
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 11;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status fill_random_experts(backend::Stream&, const ExpertMatrix&, int, uint64_t) {
  return unimplemented("metal moe::fill_random_experts");
}

}  // namespace moe
}  // namespace kernels
}  // namespace ts
