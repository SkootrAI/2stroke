// Clean-room CUDA/HIP kernels for Qwen4 MoE (Qwen4-35B-A3B).
#include "blocks/qwen4_ops.h"

#include <cmath>

#include "blocks/block_device.h"
#include "blocks/wmma_f16.h"
#if defined(TS_DEVICE_CUDA)
#include <atomic>
#include <mutex>
#endif

namespace ts {
namespace blocks {
namespace qwen4_detail {

TS_DEVICE float load_bf16(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }

TS_DEVICE float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }

TS_DEVICE float e2m1_f(uint32_t code) {
  static constexpr float kE2M1[16] = {
      0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
  };
  return kE2M1[code & 15u];
}

TS_DEVICE ts_half2_v e2m1_pair_h2(uint32_t byte) {
  static constexpr uint16_t kE2M1_F16[16] = {
      0x0000u, 0x3800u, 0x3c00u, 0x3e00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u,
      0x8000u, 0xb800u, 0xbc00u, 0xbe00u, 0xc000u, 0xc200u, 0xc400u, 0xc600u,
  };
  const uint32_t u = static_cast<uint32_t>(kE2M1_F16[byte & 0xfu]) |
                     (static_cast<uint32_t>(kE2M1_F16[(byte >> 4) & 0xfu]) << 16);
  return ts_bit_cast<ts_half2_v>(u);
}

TS_DEVICE ts_half2_v splat_h2(float f) {
  const uint16_t h = ts_bit_cast<uint16_t>(ts_float_to_half(f));
  const uint32_t u = static_cast<uint32_t>(h) | (static_cast<uint32_t>(h) << 16);
  return ts_bit_cast<ts_half2_v>(u);
}

TS_DEVICE uint32_t pack_bf16x2(float a, float b) {
  return static_cast<uint32_t>(static_cast<uint16_t>(dev::to_bf16(a))) |
         (static_cast<uint32_t>(static_cast<uint16_t>(dev::to_bf16(b))) << 16);
}

TS_DEVICE float e4m3_f(uint8_t b) {
  const uint32_t sign = (static_cast<uint32_t>(b) >> 7) & 1u;
  const uint32_t exp = (static_cast<uint32_t>(b) >> 3) & 0xfu;
  const uint32_t man = static_cast<uint32_t>(b) & 0x7u;
  if (exp == 0) {
    const float v = static_cast<float>(man) * (1.0f / 512.0f);
    return sign ? -v : v;
  }
  const uint32_t bits = (sign << 31) | ((exp + 120u) << 23) | (man << 20);
  return __uint_as_float(bits);
}

// ---- 1. Hyper-Connections (4-stream Gated Residual) ----

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) hc_expand_kernel(const uint16_t* x, int ldx, uint16_t* hyper, int tokens,
                                                      int hc_count, int width) {
  const int d = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  const int t = static_cast<int>(ts_block_y());
  if (d >= width || t >= tokens) return;
  const uint16_t v = x[static_cast<size_t>(t) * ldx + d];
  uint16_t* dst = hyper + static_cast<size_t>(t) * (hc_count * width);
  for (int c = 0; c < hc_count; ++c) dst[c * width + d] = v;
}

// Grid: (groups, tokens), Block: 256. Single-pass 16-byte vectorized path for group_size == 2048.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) grouped_rmsnorm_kernel(const uint16_t* x, const uint16_t* gain, uint16_t* out,
                                                            int tokens, int groups, int group_size, float eps,
                                                            float gain_bias) {
  const int g = static_cast<int>(ts_block_x());
  const int t = static_cast<int>(ts_block_y());
  const int tid = static_cast<int>(ts_thread_x());
  if (g >= groups || t >= tokens) return;

  const size_t base = (static_cast<size_t>(t) * groups + g) * group_size;
  const uint16_t* xp = x + base;
  const uint16_t* gp = gain + static_cast<size_t>(g) * group_size;
  uint16_t* op = out + base;

  TS_SHARED float red[256 / TS_WARP_SIZE];
  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;

  if (group_size == 2048) {
    // Single-pass vectorized path: 256 threads x 8 BF16 (16 bytes) = 2048.
    const dev::u32x4 xv = reinterpret_cast<const dev::u32x4*>(xp)[tid];
    const float v0 = __uint_as_float(xv[0] << 16), v1 = __uint_as_float(xv[0] & 0xffff0000u);
    const float v2 = __uint_as_float(xv[1] << 16), v3 = __uint_as_float(xv[1] & 0xffff0000u);
    const float v4 = __uint_as_float(xv[2] << 16), v5 = __uint_as_float(xv[2] & 0xffff0000u);
    const float v6 = __uint_as_float(xv[3] << 16), v7 = __uint_as_float(xv[3] & 0xffff0000u);
    const float ss =
        fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3, fmaf(v4, v4, fmaf(v5, v5, fmaf(v6, v6, v7 * v7)))))));
    const float wsum = ts_warp_sum(ss);
    if (lane == 0) red[warp] = wsum;
    ts_barrier();
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 256 / TS_WARP_SIZE; ++w) total += red[w];
    const float inv = rsqrtf(total * (1.0f / 2048.0f) + eps);
    const dev::u32x4 gv = reinterpret_cast<const dev::u32x4*>(gp)[tid];
    dev::u32x4 ov;
    ov[0] = pack_bf16x2(v0 * inv * (gain_bias + __uint_as_float(gv[0] << 16)),
                        v1 * inv * (gain_bias + __uint_as_float(gv[0] & 0xffff0000u)));
    ov[1] = pack_bf16x2(v2 * inv * (gain_bias + __uint_as_float(gv[1] << 16)),
                        v3 * inv * (gain_bias + __uint_as_float(gv[1] & 0xffff0000u)));
    ov[2] = pack_bf16x2(v4 * inv * (gain_bias + __uint_as_float(gv[2] << 16)),
                        v5 * inv * (gain_bias + __uint_as_float(gv[2] & 0xffff0000u)));
    ov[3] = pack_bf16x2(v6 * inv * (gain_bias + __uint_as_float(gv[3] << 16)),
                        v7 * inv * (gain_bias + __uint_as_float(gv[3] & 0xffff0000u)));
    reinterpret_cast<dev::u32x4*>(op)[tid] = ov;
    return;
  }

  float ss = 0.0f;
  if ((group_size & 1) == 0) {
    const uint32_t* xp2 = reinterpret_cast<const uint32_t*>(xp);
    const int n2 = group_size >> 1;
    for (int i = tid; i < n2; i += 256) {
      const uint32_t v = xp2[i];
      const float v0 = __uint_as_float(v << 16);
      const float v1 = __uint_as_float(v & 0xffff0000u);
      ss = fmaf(v0, v0, fmaf(v1, v1, ss));
    }
  } else {
    for (int i = tid; i < group_size; i += 256) {
      const float v = load_bf16(xp[i]);
      ss = fmaf(v, v, ss);
    }
  }
  const float wsum = ts_warp_sum(ss);
  if (lane == 0) red[warp] = wsum;
  ts_barrier();
  float total = 0.0f;
  for (int w = 0; w < 256 / TS_WARP_SIZE; ++w) total += red[w];
  const float inv = rsqrtf(total / static_cast<float>(group_size) + eps);

  if ((group_size & 1) == 0) {
    const uint32_t* xp2 = reinterpret_cast<const uint32_t*>(xp);
    const uint32_t* gp2 = reinterpret_cast<const uint32_t*>(gp);
    uint32_t* op2 = reinterpret_cast<uint32_t*>(op);
    const int n2 = group_size >> 1;
    for (int i = tid; i < n2; i += 256) {
      const uint32_t xv = xp2[i];
      const uint32_t gv = gp2[i];
      const float o0 = __uint_as_float(xv << 16) * inv * (gain_bias + __uint_as_float(gv << 16));
      const float o1 = __uint_as_float(xv & 0xffff0000u) * inv * (gain_bias + __uint_as_float(gv & 0xffff0000u));
      op2[i] = pack_bf16x2(o0, o1);
    }
  } else {
    for (int i = tid; i < group_size; i += 256) {
      const float v = load_bf16(xp[i]) * inv * (gain_bias + load_bf16(gp[i]));
      op[i] = static_cast<uint16_t>(dev::to_bf16(v));
    }
  }
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) silu_scale_inplace_kernel(uint16_t* x, int count, float scale) {
  const int i = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  if (i >= count) return;
  float v = load_bf16(x[i]) * scale;
  x[i] = static_cast<uint16_t>(dev::to_bf16(dev::silu(v)));
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) hc_mix_streams_kernel(const uint16_t* h_norm, const uint16_t* up_logits,
                                                           uint16_t* out, int ld_out, int tokens, int hc_count,
                                                           int width) {
  const int d2 = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  const int t = static_cast<int>(ts_block_y());
  if (d2 * 2 >= width || t >= tokens) return;
  const size_t base2 = (static_cast<size_t>(t) * (hc_count * width)) >> 1;
  const int w2 = width >> 1;
  const uint32_t* h2 = reinterpret_cast<const uint32_t*>(h_norm) + base2 + d2;
  const uint32_t* u2 = reinterpret_cast<const uint32_t*>(up_logits) + base2 + d2;
  float acc0 = 0.0f, acc1 = 0.0f;
  for (int c = 0; c < hc_count; ++c) {
    const uint32_t uv = u2[static_cast<size_t>(c) * w2];
    const uint32_t hv = h2[static_cast<size_t>(c) * w2];
    acc0 = fmaf(sigmoid_f(__uint_as_float(uv << 16)), __uint_as_float(hv << 16), acc0);
    acc1 = fmaf(sigmoid_f(__uint_as_float(uv & 0xffff0000u)), __uint_as_float(hv & 0xffff0000u), acc1);
  }
  const float inv_c = 1.0f / static_cast<float>(hc_count);
  reinterpret_cast<uint32_t*>(out + static_cast<size_t>(t) * ld_out)[d2] = pack_bf16x2(acc0 * inv_c, acc1 * inv_c);
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) hc_inject_kernel(uint16_t* hyper, const uint16_t* sub_out, int ld_sub,
                                                      const uint16_t* inject_logits, int ld_inj, int tokens,
                                                      int hc_count, int width) {
  const int d2 = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  const int t = static_cast<int>(ts_block_y());
  if (d2 * 2 >= width || t >= tokens) return;
  const uint32_t sv = reinterpret_cast<const uint32_t*>(sub_out + static_cast<size_t>(t) * ld_sub)[d2];
  const float s0 = __uint_as_float(sv << 16);
  const float s1 = __uint_as_float(sv & 0xffff0000u);
  const float inv_c = 1.0f / static_cast<float>(hc_count);
  const int w2 = width >> 1;
  uint32_t* hp2 = reinterpret_cast<uint32_t*>(hyper + static_cast<size_t>(t) * (hc_count * width)) + d2;
  const uint16_t* ip = inject_logits + static_cast<size_t>(t) * ld_inj;
  for (int c = 0; c < hc_count; ++c) {
    const float w = 2.0f * sigmoid_f(load_bf16(ip[c]) * inv_c);
    const uint32_t hv = hp2[static_cast<size_t>(c) * w2];
    const float o0 = fmaf(w, s0, __uint_as_float(hv << 16));
    const float o1 = fmaf(w, s1, __uint_as_float(hv & 0xffff0000u));
    hp2[static_cast<size_t>(c) * w2] = pack_bf16x2(o0, o1);
  }
}

// Fused HC silu_scale + BF16 up_proj + hc_mix_streams: 3 launches -> 1 launch.
// Grid: (div_up(width, 256 / TS_WARP_SIZE), tokens), Block: 256.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) hc_silu_up_mix_kernel(const uint16_t* h_norm, const uint16_t* hc_down, int ld_down,
                                                           const uint16_t* up_w, uint16_t* out, int ld_out, int tokens,
                                                           int hc_count, int width, int hc_lowrank) {
  constexpr int kWarps = 256 / TS_WARP_SIZE;
  TS_SHARED __attribute__((aligned(16))) float s_x[512];
  const int tid = static_cast<int>(ts_thread_x());
  const int t = static_cast<int>(ts_block_y());
  if (t >= tokens) return;

  const float inv_c = 1.0f / static_cast<float>(hc_count);
  const uint16_t* dp = hc_down + static_cast<size_t>(t) * ld_down;
  for (int k = tid; k < hc_lowrank; k += 256) {
    const float v = load_bf16(dp[k]) * inv_c;
    s_x[k] = load_bf16(static_cast<uint16_t>(dev::to_bf16(dev::silu(v))));
  }
  ts_barrier();

  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;
  const int d = static_cast<int>(ts_block_x()) * kWarps + warp;
  if (d >= width) return;

  float acc = 0.0f;
  const uint16_t* hn_t = h_norm + static_cast<size_t>(t) * (hc_count * width) + d;
  if ((hc_lowrank & 7) == 0) {
    const int k8_end = hc_lowrank >> 3;
    const float4* sx4 = reinterpret_cast<const float4*>(s_x);
    for (int c = 0; c < hc_count; ++c) {
      const dev::u32x4* wr = reinterpret_cast<const dev::u32x4*>(
          up_w + (static_cast<size_t>(c) * width + d) * hc_lowrank);
      float dot = 0.0f;
      for (int k8 = lane; k8 < k8_end; k8 += TS_WARP_SIZE) {
        const dev::u32x4 wv = wr[k8];
        const float4 x0 = sx4[k8 * 2];
        const float4 x1 = sx4[k8 * 2 + 1];
        dot = fmaf(__uint_as_float(wv[0] << 16), x0.x, dot);
        dot = fmaf(__uint_as_float(wv[0] & 0xffff0000u), x0.y, dot);
        dot = fmaf(__uint_as_float(wv[1] << 16), x0.z, dot);
        dot = fmaf(__uint_as_float(wv[1] & 0xffff0000u), x0.w, dot);
        dot = fmaf(__uint_as_float(wv[2] << 16), x1.x, dot);
        dot = fmaf(__uint_as_float(wv[2] & 0xffff0000u), x1.y, dot);
        dot = fmaf(__uint_as_float(wv[3] << 16), x1.z, dot);
        dot = fmaf(__uint_as_float(wv[3] & 0xffff0000u), x1.w, dot);
      }
      const float up_val = load_bf16(static_cast<uint16_t>(dev::to_bf16(ts_warp_sum(dot))));
      if (lane == 0) {
        acc = fmaf(sigmoid_f(up_val), load_bf16(hn_t[static_cast<size_t>(c) * width]), acc);
      }
    }
  } else {
    for (int c = 0; c < hc_count; ++c) {
      const uint16_t* wr = up_w + (static_cast<size_t>(c) * width + d) * hc_lowrank;
      float dot = 0.0f;
      for (int k = lane; k < hc_lowrank; k += TS_WARP_SIZE) {
        dot = fmaf(load_bf16(wr[k]), s_x[k], dot);
      }
      const float up_val = load_bf16(static_cast<uint16_t>(dev::to_bf16(ts_warp_sum(dot))));
      if (lane == 0) {
        acc = fmaf(sigmoid_f(up_val), load_bf16(hn_t[static_cast<size_t>(c) * width]), acc);
      }
    }
  }
  if (lane == 0) {
    out[static_cast<size_t>(t) * ld_out + d] = static_cast<uint16_t>(dev::to_bf16(acc * inv_c));
  }
}

// Fused HC inject + next grouped RMSNorm: 2 launches -> 1 launch, zero hyper re-read.
// Grid: (hc_count, tokens), Block: 256.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) hc_inject_rmsnorm_kernel(
    uint16_t* hyper, const uint16_t* sub_out, int ld_sub, const uint16_t* inject_logits, int ld_inj,
    const uint16_t* next_gain, uint16_t* hc_norm_out, int tokens, int hc_count, int width, float eps, float gain_bias) {
  const int c = static_cast<int>(ts_block_x());
  const int t = static_cast<int>(ts_block_y());
  const int tid = static_cast<int>(ts_thread_x());
  if (c >= hc_count || t >= tokens) return;

  const float inv_c = 1.0f / static_cast<float>(hc_count);
  const float w = 2.0f * sigmoid_f(load_bf16(inject_logits[static_cast<size_t>(t) * ld_inj + c]) * inv_c);
  const size_t base = (static_cast<size_t>(t) * hc_count + c) * width;
  uint16_t* hp = hyper + base;
  const uint16_t* sp = sub_out + static_cast<size_t>(t) * ld_sub;
  const uint16_t* gp = next_gain + static_cast<size_t>(c) * width;
  uint16_t* op = hc_norm_out + base;

  TS_SHARED float red[256 / TS_WARP_SIZE];
  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;

  if (width == 2048) {
    const dev::u32x4 hv = reinterpret_cast<const dev::u32x4*>(hp)[tid];
    const dev::u32x4 sv = reinterpret_cast<const dev::u32x4*>(sp)[tid];
    dev::u32x4 nv;
    nv[0] = pack_bf16x2(fmaf(w, __uint_as_float(sv[0] << 16), __uint_as_float(hv[0] << 16)),
                        fmaf(w, __uint_as_float(sv[0] & 0xffff0000u), __uint_as_float(hv[0] & 0xffff0000u)));
    nv[1] = pack_bf16x2(fmaf(w, __uint_as_float(sv[1] << 16), __uint_as_float(hv[1] << 16)),
                        fmaf(w, __uint_as_float(sv[1] & 0xffff0000u), __uint_as_float(hv[1] & 0xffff0000u)));
    nv[2] = pack_bf16x2(fmaf(w, __uint_as_float(sv[2] << 16), __uint_as_float(hv[2] << 16)),
                        fmaf(w, __uint_as_float(sv[2] & 0xffff0000u), __uint_as_float(hv[2] & 0xffff0000u)));
    nv[3] = pack_bf16x2(fmaf(w, __uint_as_float(sv[3] << 16), __uint_as_float(hv[3] << 16)),
                        fmaf(w, __uint_as_float(sv[3] & 0xffff0000u), __uint_as_float(hv[3] & 0xffff0000u)));
    reinterpret_cast<dev::u32x4*>(hp)[tid] = nv;

    const float v0 = __uint_as_float(nv[0] << 16), v1 = __uint_as_float(nv[0] & 0xffff0000u);
    const float v2 = __uint_as_float(nv[1] << 16), v3 = __uint_as_float(nv[1] & 0xffff0000u);
    const float v4 = __uint_as_float(nv[2] << 16), v5 = __uint_as_float(nv[2] & 0xffff0000u);
    const float v6 = __uint_as_float(nv[3] << 16), v7 = __uint_as_float(nv[3] & 0xffff0000u);
    const float ss =
        fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3, fmaf(v4, v4, fmaf(v5, v5, fmaf(v6, v6, v7 * v7)))))));
    const float wsum = ts_warp_sum(ss);
    if (lane == 0) red[warp] = wsum;
    ts_barrier();
    float total = 0.0f;
#pragma unroll
    for (int i = 0; i < 256 / TS_WARP_SIZE; ++i) total += red[i];
    const float inv = rsqrtf(total * (1.0f / 2048.0f) + eps);

    const dev::u32x4 gv = reinterpret_cast<const dev::u32x4*>(gp)[tid];
    dev::u32x4 ov;
    ov[0] = pack_bf16x2(v0 * inv * (gain_bias + __uint_as_float(gv[0] << 16)),
                        v1 * inv * (gain_bias + __uint_as_float(gv[0] & 0xffff0000u)));
    ov[1] = pack_bf16x2(v2 * inv * (gain_bias + __uint_as_float(gv[1] << 16)),
                        v3 * inv * (gain_bias + __uint_as_float(gv[1] & 0xffff0000u)));
    ov[2] = pack_bf16x2(v4 * inv * (gain_bias + __uint_as_float(gv[2] << 16)),
                        v5 * inv * (gain_bias + __uint_as_float(gv[2] & 0xffff0000u)));
    ov[3] = pack_bf16x2(v6 * inv * (gain_bias + __uint_as_float(gv[3] << 16)),
                        v7 * inv * (gain_bias + __uint_as_float(gv[3] & 0xffff0000u)));
    reinterpret_cast<dev::u32x4*>(op)[tid] = ov;
    return;
  }

  float ss = 0.0f;
  for (int i = tid; i < width; i += 256) {
    const uint16_t hb = static_cast<uint16_t>(dev::to_bf16(fmaf(w, load_bf16(sp[i]), load_bf16(hp[i]))));
    hp[i] = hb;
    const float v = load_bf16(hb);
    ss = fmaf(v, v, ss);
  }
  const float wsum = ts_warp_sum(ss);
  if (lane == 0) red[warp] = wsum;
  ts_barrier();
  float total = 0.0f;
  for (int i = 0; i < 256 / TS_WARP_SIZE; ++i) total += red[i];
  const float inv = rsqrtf(total / static_cast<float>(width) + eps);
  for (int i = tid; i < width; i += 256) {
    const float v = load_bf16(hp[i]) * inv * (gain_bias + load_bf16(gp[i]));
    op[i] = static_cast<uint16_t>(dev::to_bf16(v));
  }
}

// ---- 2. PLE Gating + Dilated Causal Conv1D ----

// Grid: (hc_count, tokens), Block: 256.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) ple_gate_kernel(const uint16_t* key_normed, const uint16_t* query_normed,
                                                     const uint16_t* value, int ld_val, uint16_t* gv_out, int tokens,
                                                     int hc_count, int width) {
  const int c = static_cast<int>(ts_block_x());
  const int t = static_cast<int>(ts_block_y());
  const int tid = static_cast<int>(ts_thread_x());
  if (c >= hc_count || t >= tokens) return;

  const size_t base = (static_cast<size_t>(t) * hc_count + c) * width;
  const uint16_t* kp = key_normed + base;
  const uint16_t* qp = query_normed + base;
  const uint16_t* vp = value + static_cast<size_t>(t) * ld_val;
  uint16_t* gp = gv_out + base;

  float dot = 0.0f;
  for (int i = tid; i < width; i += 256) {
    dot = fmaf(load_bf16(kp[i]), load_bf16(qp[i]), dot);
  }
  const float wsum = ts_warp_sum(dot);
  TS_SHARED float red[256 / TS_WARP_SIZE];
  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;
  if (lane == 0) red[warp] = wsum;
  ts_barrier();
  float total = 0.0f;
  for (int w = 0; w < 256 / TS_WARP_SIZE; ++w) total += red[w];
  const float scaled = total * rsqrtf(static_cast<float>(width));
  const float abs_g = fabsf(scaled);
  const float sign_g = scaled > 0.0f ? 1.0f : (scaled < 0.0f ? -1.0f : 0.0f);
  const float gate = sigmoid_f(sqrtf(abs_g > 1e-6f ? abs_g : 1e-6f) * sign_g);

  for (int i = tid; i < width; i += 256) {
    gp[i] = static_cast<uint16_t>(dev::to_bf16(gate * load_bf16(vp[i])));
  }
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) hc_add_broadcast_kernel(uint16_t* hyper, const uint16_t* x, int ldx, int tokens,
                                                             int hc_count, int width) {
  const int d = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  const int t = static_cast<int>(ts_block_y());
  if (d >= width || t >= tokens) return;
  const float xv = load_bf16(x[static_cast<size_t>(t) * ldx + d]);
  uint16_t* dst = hyper + static_cast<size_t>(t) * (hc_count * width);
  for (int c = 0; c < hc_count; ++c) {
    dst[c * width + d] = static_cast<uint16_t>(dev::to_bf16(load_bf16(dst[c * width + d]) + xv));
  }
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) gather_bf16_rows_kernel(const uint16_t* src, const int32_t* row_indices,
                                                             uint16_t* dst, int rows, int row_width, int max_src_rows) {
  const int d = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  const int r = static_cast<int>(ts_block_y());
  if (d >= row_width || r >= rows) return;
  const int idx = row_indices[r];
  dst[static_cast<size_t>(r) * row_width + d] =
      (idx >= 0 && idx < max_src_rows) ? src[static_cast<size_t>(idx) * row_width + d] : static_cast<uint16_t>(0);
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) copy_u32_kernel(uint32_t* dst, const uint32_t* src, size_t count) {
  const size_t i = static_cast<size_t>(ts_block_x()) * 256 + static_cast<size_t>(ts_thread_x());
  if (i < count) dst[i] = src[i];
}

// Grid: (div_up(channels, 256), rows), Block: 256.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) ple_dilated_conv_add_kernel(
    const uint16_t* gv_normed, const uint16_t* gv, const uint16_t* conv_weight, uint8_t* fixed_base,
    size_t fixed_stride, size_t ple_state_offset, uint16_t* hyper, const int32_t* row_seq, const int32_t* row_ntok,
    const int32_t* row_tok0, int max_seqs, int rows, int channels, int kernel_size, int dilation, uint8_t* save_steps,
    size_t save_step_stride, int save_max_steps) {
  const int ch = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  const int row = static_cast<int>(ts_block_y());
  if (ch >= channels || row >= rows) return;
  const int seq = row_seq[row];
  if (seq < 0 || seq >= max_seqs) return;
  const int ntok = row_ntok[row];
  if (ntok <= 0) return;
  const int tok0 = row_tok0[row];

  const int state_len = (kernel_size - 1) * dilation;  // 9 for kernel=4, dilation=3
  uint16_t* state = reinterpret_cast<uint16_t*>(fixed_base + static_cast<size_t>(seq) * fixed_stride + ple_state_offset);
  const uint16_t* w = conv_weight + static_cast<size_t>(ch) * kernel_size;

  // Load weights & state into registers (state_len <= 16).
  float wf[8];
  for (int k = 0; k < kernel_size; ++k) wf[k] = load_bf16(w[k]);
  float st[16];
  for (int s = 0; s < state_len; ++s) st[s] = load_bf16(state[static_cast<size_t>(s) * channels + ch]);

  for (int t = 0; t < ntok; ++t) {
    const size_t idx = static_cast<size_t>(tok0 + t) * channels + ch;
    const float x = load_bf16(gv_normed[idx]);
    // Causal dilated conv: tap k=0..kernel_size-2 from st[k * dilation], tap k=kernel_size-1 from x.
    float y = wf[kernel_size - 1] * x;
    for (int k = 0; k < kernel_size - 1; ++k) {
      y = fmaf(wf[k], st[k * dilation], y);
    }
    const float out_val = load_bf16(gv[idx]) + dev::silu(y);
    hyper[idx] = static_cast<uint16_t>(dev::to_bf16(load_bf16(hyper[idx]) + out_val));
    // Shift state left by 1 and push x at newest slot.
    for (int s = 0; s + 1 < state_len; ++s) st[s] = st[s + 1];
    if (state_len > 0) st[state_len - 1] = x;
    if (save_steps && t < save_max_steps) {
      uint16_t* dst_st = reinterpret_cast<uint16_t*>(
          save_steps + (static_cast<size_t>(row) * save_max_steps + t) * save_step_stride + ple_state_offset);
      for (int s = 0; s < state_len; ++s) {
        dst_st[static_cast<size_t>(s) * channels + ch] = static_cast<uint16_t>(dev::to_bf16(st[s]));
      }
    }
  }
  for (int s = 0; s < state_len; ++s) {
    state[static_cast<size_t>(s) * channels + ch] = static_cast<uint16_t>(dev::to_bf16(st[s]));
  }
}

// ---- 3. Sparse MoE (256 experts, top-8, stacked 3D weights) ----

// Grid: (tokens), Block: 256 (one thread per expert for E <= 256, or strided).
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) moe_topk_kernel(const uint16_t* logits, int ld_logits, int32_t* topk_ids,
                                                     float* topk_weights, int tokens, int num_experts, int top_k,
                                                     int norm_topk_prob) {
  const int t = static_cast<int>(ts_block_x());
  const int tid = static_cast<int>(ts_thread_x());
  if (t >= tokens) return;

  TS_SHARED float probs[512];  // supports up to 512 experts
  const uint16_t* lp = logits + static_cast<size_t>(t) * ld_logits;

  // Step 1: max
  float mx = -1e38f;
  for (int e = tid; e < num_experts; e += 256) {
    float v = load_bf16(lp[e]);
    if (v > mx) mx = v;
  }
  // Warp + block max
  for (int off = TS_WARP_SIZE / 2; off > 0; off >>= 1) {
    float o = ts_shfl_xor(mx, off);
    if (o > mx) mx = o;
  }
  TS_SHARED float red[256 / TS_WARP_SIZE];
  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;
  if (lane == 0) red[warp] = mx;
  ts_barrier();
  float gmax = red[0];
  for (int w = 1; w < 256 / TS_WARP_SIZE; ++w)
    if (red[w] > gmax) gmax = red[w];

  // Step 2: exp and sum
  float expsum = 0.0f;
  for (int e = tid; e < num_experts; e += 256) {
    float ev = expf(load_bf16(lp[e]) - gmax);
    probs[e] = ev;
    expsum += ev;
  }
  const float wsum = ts_warp_sum(expsum);
  if (lane == 0) red[warp] = wsum;
  ts_barrier();
  float total = 0.0f;
  for (int w = 0; w < 256 / TS_WARP_SIZE; ++w) total += red[w];
  const float inv_sum = 1.0f / total;
  for (int e = tid; e < num_experts; e += 256) probs[e] *= inv_sum;
  ts_barrier();

  // Step 3: parallel block-wide top_k selection (deterministic: ties break to lower expert id).
  TS_SHARED float red_v[256 / TS_WARP_SIZE];
  TS_SHARED int32_t red_e[256 / TS_WARP_SIZE];
  int32_t ids[16];
  float vals[16];
  float w_tot = 0.0f;
  float my_p = (tid < num_experts) ? probs[tid] : -2.0f;
  const bool fast_256 = (num_experts <= 256);

  for (int k = 0; k < top_k; ++k) {
    float bv = -2.0f;
    int32_t be = num_experts;
    if (fast_256) {
      bv = my_p;
      be = tid;
    } else {
      for (int e = tid; e < num_experts; e += 256) {
        const float v = probs[e];
        if (v > bv || (v == bv && e < be)) {
          bv = v;
          be = e;
        }
      }
    }
    for (int off = TS_WARP_SIZE / 2; off > 0; off >>= 1) {
      const float ov = ts_shfl_xor(bv, off);
      const int32_t oe = ts_shfl_xor(be, off);
      if (ov > bv || (ov == bv && oe < be)) {
        bv = ov;
        be = oe;
      }
    }
    if (lane == 0) {
      red_v[warp] = bv;
      red_e[warp] = be;
    }
    ts_barrier();
    float gv = red_v[0];
    int32_t ge = red_e[0];
    for (int w = 1; w < 256 / TS_WARP_SIZE; ++w) {
      const float ov = red_v[w];
      const int32_t oe = red_e[w];
      if (ov > gv || (ov == gv && oe < ge)) {
        gv = ov;
        ge = oe;
      }
    }
    if (fast_256) {
      if (tid == ge) my_p = -2.0f;
    } else {
      if (tid == 0) probs[ge] = -2.0f;
    }
    if (tid == 0) {
      ids[k] = ge;
      vals[k] = gv;
      w_tot += gv;
    }
    ts_barrier();
  }

  if (tid == 0) {
    const float norm = (norm_topk_prob && w_tot > 0.0f) ? (1.0f / w_tot) : 1.0f;
    for (int k = 0; k < top_k; ++k) {
      topk_ids[static_cast<size_t>(t) * top_k + k] = ids[k];
      // Round through BF16 to match reference router_top_value.to(router_logits.dtype)
      topk_weights[static_cast<size_t>(t) * top_k + k] = load_bf16(static_cast<uint16_t>(dev::to_bf16(vals[k] * norm)));
    }
  }
}

// Dot product helper for one row of an expert weight matrix (one warp per row).
TS_DEVICE float expert_row_dot_bf16(const uint16_t* w_row, const uint16_t* x, int K, int lane) {
  float acc = 0.0f;
  for (int c = lane * 2; c < K; c += TS_WARP_SIZE * 2) {
    const uint32_t wv = *reinterpret_cast<const uint32_t*>(w_row + c);
    const uint32_t xv = *reinterpret_cast<const uint32_t*>(x + c);
    const float w0 = __uint_as_float(wv << 16);
    const float w1 = __uint_as_float(wv & 0xffff0000u);
    const float x0 = __uint_as_float(xv << 16);
    const float x1 = __uint_as_float(xv & 0xffff0000u);
    acc = fmaf(w0, x0, fmaf(w1, x1, acc));
  }
  return ts_warp_sum(acc);
}

TS_DEVICE float expert_row_dot_nvfp4(const uint8_t* w_codes_row, const uint8_t* w_scales_row, float gscale,
                                     const uint16_t* x, int K, int lane) {
  float acc = 0.0f;
  const int n_blocks = K / 16;
  const uint64_t* wc64 = reinterpret_cast<const uint64_t*>(w_codes_row);
  for (int b = lane; b < n_blocks; b += TS_WARP_SIZE) {
    const float bs = e4m3_f(w_scales_row[b]) * gscale;
    const uint64_t packed = wc64[b];
    const uint32_t* xp32 = reinterpret_cast<const uint32_t*>(x + b * 16);
    float bsum = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint32_t byte = static_cast<uint32_t>((packed >> (j * 8)) & 0xffu);
      const uint32_t xv = xp32[j];
      const float x0 = __uint_as_float(xv << 16);
      const float x1 = __uint_as_float(xv & 0xffff0000u);
      bsum = fmaf(e2m1_f(byte & 0xfu), x0, fmaf(e2m1_f((byte >> 4) & 0xfu), x1, bsum));
    }
    acc = fmaf(bs, bsum, acc);
  }
  return ts_warp_sum(acc);
}

TS_DEVICE float expert_row_dot_nvfp4_bf16smem(const uint8_t* w_codes_row, const uint8_t* w_scales_row, float gscale,
                                              const uint16_t* s_x, int K, int lane) {
  float acc = 0.0f;
  const int n_blocks = K / 16;
  const uint64_t* wc64 = reinterpret_cast<const uint64_t*>(w_codes_row);
  const uint32_t* sx32 = reinterpret_cast<const uint32_t*>(s_x);
  for (int b = lane; b < n_blocks; b += TS_WARP_SIZE) {
    const float bs = e4m3_f(w_scales_row[b]) * gscale;
    const uint64_t packed = wc64[b];
    const uint32_t* xp32 = sx32 + b * 8;
    float bsum = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint32_t byte = static_cast<uint32_t>((packed >> (j * 8)) & 0xffu);
      const uint32_t xv = xp32[j];
      const float x0 = __uint_as_float(xv << 16);
      const float x1 = __uint_as_float(xv & 0xffff0000u);
      bsum = fmaf(e2m1_f(byte & 0xfu), x0, fmaf(e2m1_f((byte >> 4) & 0xfu), x1, bsum));
    }
    acc = fmaf(bs, bsum, acc);
  }
  return ts_warp_sum(acc);
}

// Fast NVFP4 decode gate_up + SiLU: 8 warps/block sharing BF16 s_x[K] (4 KB LDS for K=2048 -> max occupancy).
// Fuses gate and up dot products in a single pass over s_x to halve LDS reads + BF16 unpacks and double weight MLP.
// Grid: (div_up(moe_ffn, 8), tokens * top_k), Block: 8 * TS_WARP_SIZE (256).
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) moe_gate_up_silu_nvfp4_decode_kernel(
    const uint16_t* x, int ldx, const uint8_t* w_codes, const uint8_t* w_scales, const float* w_gscales, int moe_ffn,
    int K, const int32_t* topk_ids, uint16_t* act, int tokens, int top_k) {
  TS_SHARED __attribute__((aligned(16))) uint16_t s_x[4096];
  const int tid = static_cast<int>(ts_thread_x());
  const int bdim = 8 * TS_WARP_SIZE;
  const int tk = static_cast<int>(ts_block_y());
  if (tk >= tokens * top_k) return;
  const int t = tk / top_k;
  const uint32_t* xp32 = reinterpret_cast<const uint32_t*>(x + static_cast<size_t>(t) * ldx);
  uint32_t* sx32 = reinterpret_cast<uint32_t*>(s_x);
  const int K2 = K / 2;
  for (int c = tid; c < K2; c += bdim) sx32[c] = xp32[c];
  ts_barrier();

  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;
  const int m = static_cast<int>(ts_block_x()) * 8 + warp;
  if (m >= moe_ffn) return;

  const int e = topk_ids[tk];
  const int N = 2 * moe_ffn;
  const int n_blocks = K / 16;
  const uint8_t* wc = w_codes + static_cast<size_t>(e) * N * (K / 2);
  const uint8_t* ws = w_scales + static_cast<size_t>(e) * N * n_blocks;
  const float gs = w_gscales[e];
  const uint64_t* wg64 = reinterpret_cast<const uint64_t*>(wc + static_cast<size_t>(m) * (K / 2));
  const uint64_t* wu64 = reinterpret_cast<const uint64_t*>(wc + static_cast<size_t>(moe_ffn + m) * (K / 2));
  const uint8_t* wsg = ws + static_cast<size_t>(m) * n_blocks;
  const uint8_t* wsu = ws + static_cast<size_t>(moe_ffn + m) * n_blocks;

  float acc_g = 0.0f;
  float acc_u = 0.0f;
  for (int b = lane; b < n_blocks; b += TS_WARP_SIZE) {
    const float bsg = e4m3_f(wsg[b]) * gs;
    const float bsu = e4m3_f(wsu[b]) * gs;
    const uint64_t pg = wg64[b];
    const uint64_t pu = wu64[b];
    const uint32_t* sx_b = sx32 + b * 8;
    float sum_g = 0.0f;
    float sum_u = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint32_t xv = sx_b[j];
      const float x0 = __uint_as_float(xv << 16);
      const float x1 = __uint_as_float(xv & 0xffff0000u);
      const uint32_t bg = static_cast<uint32_t>((pg >> (j * 8)) & 0xffu);
      const uint32_t bu = static_cast<uint32_t>((pu >> (j * 8)) & 0xffu);
      sum_g = fmaf(e2m1_f(bg & 0xfu), x0, fmaf(e2m1_f((bg >> 4) & 0xfu), x1, sum_g));
      sum_u = fmaf(e2m1_f(bu & 0xfu), x0, fmaf(e2m1_f((bu >> 4) & 0xfu), x1, sum_u));
    }
    acc_g = fmaf(bsg, sum_g, acc_g);
    acc_u = fmaf(bsu, sum_u, acc_u);
  }
  const float g = ts_warp_sum(acc_g);
  const float u = ts_warp_sum(acc_u);
  if (lane == 0) {
    act[static_cast<size_t>(tk) * moe_ffn + m] = static_cast<uint16_t>(dev::to_bf16(dev::silu(g) * u));
  }
}

// Fast NVFP4 decode down_proj + top_k combine + shared_expert_gate: 8 warps/block.
// When top_k * moe_ffn <= 4096 (e.g. Qwen4 8 * 512 = 4096 = 8 KB LDS), loads all top_k activations in a single
// barrier instead of 2*top_k barriers so all experts stream back-to-back without synchronization stalls.
// Grid: (div_up(width, 8), tokens), Block: 8 * TS_WARP_SIZE (256).
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) moe_down_combine_nvfp4_decode_kernel(
    const uint16_t* act, const uint8_t* w_codes, const uint8_t* w_scales, const float* w_gscales, int width,
    int moe_ffn, const int32_t* topk_ids, const float* topk_weights, const uint16_t* shared_out, int ld_shared,
    const uint16_t* shared_gate_logit, int ld_sgate, uint16_t* out, int ld_out, int tokens, int top_k) {
  TS_SHARED __attribute__((aligned(16))) uint16_t s_act[4096];
  const int tid = static_cast<int>(ts_thread_x());
  const int bdim = 8 * TS_WARP_SIZE;
  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;
  const int d = static_cast<int>(ts_block_x()) * 8 + warp;
  const int t = static_cast<int>(ts_block_y());
  if (t >= tokens) return;

  float acc = 0.0f;
  uint32_t* sa32 = reinterpret_cast<uint32_t*>(s_act);
  if (top_k * moe_ffn <= 4096) {
    const uint32_t* ap32 = reinterpret_cast<const uint32_t*>(act + static_cast<size_t>(t) * top_k * moe_ffn);
    const int tot2 = (top_k * moe_ffn) / 2;
    for (int c = tid; c < tot2; c += bdim) sa32[c] = ap32[c];
    ts_barrier();
    if (d < width) {
      const int n_blocks = moe_ffn / 16;
      const size_t row_cbytes = static_cast<size_t>(moe_ffn / 2);
      const size_t row_sbytes = static_cast<size_t>(n_blocks);
      float lane_acc = 0.0f;
      for (int k = 0; k < top_k; ++k) {
        const int tk = t * top_k + k;
        const int e = topk_ids[tk];
        const float w_tok = topk_weights[tk] * w_gscales[e];
        const size_t row_idx = static_cast<size_t>(e) * width + d;
        const uint64_t* wc64 = reinterpret_cast<const uint64_t*>(w_codes + row_idx * row_cbytes);
        const uint8_t* ws = w_scales + row_idx * row_sbytes;
        const uint32_t* sa_k = sa32 + k * (moe_ffn / 2);
        for (int b = lane; b < n_blocks; b += TS_WARP_SIZE) {
          const float bs = e4m3_f(ws[b]) * w_tok;
          const uint64_t packed = wc64[b];
          const uint32_t* xp32 = sa_k + b * 8;
          float bsum = 0.0f;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const uint32_t byte = static_cast<uint32_t>((packed >> (j * 8)) & 0xffu);
            const uint32_t xv = xp32[j];
            const float x0 = __uint_as_float(xv << 16);
            const float x1 = __uint_as_float(xv & 0xffff0000u);
            bsum = fmaf(e2m1_f(byte & 0xfu), x0, fmaf(e2m1_f((byte >> 4) & 0xfu), x1, bsum));
          }
          lane_acc = fmaf(bs, bsum, lane_acc);
        }
      }
      acc = ts_warp_sum(lane_acc);
    }
  } else {
    const int M2 = moe_ffn / 2;
    for (int k = 0; k < top_k; ++k) {
      const int tk = t * top_k + k;
      const uint32_t* ap32 = reinterpret_cast<const uint32_t*>(act + static_cast<size_t>(tk) * moe_ffn);
      for (int c = tid; c < M2; c += bdim) sa32[c] = ap32[c];
      ts_barrier();
      if (d < width) {
        const int e = topk_ids[tk];
        const size_t row_idx = static_cast<size_t>(e) * width + d;
        const float val = expert_row_dot_nvfp4_bf16smem(w_codes + row_idx * (moe_ffn / 2),
                                                        w_scales + row_idx * (moe_ffn / 16), w_gscales[e], s_act,
                                                        moe_ffn, lane);
        if (lane == 0) acc = fmaf(topk_weights[tk], val, acc);
      }
      ts_barrier();
    }
  }
  if (d < width && lane == 0) {
    if (shared_out && shared_gate_logit) {
      const float sg = sigmoid_f(load_bf16(shared_gate_logit[static_cast<size_t>(t) * ld_sgate]));
      acc = fmaf(sg, load_bf16(shared_out[static_cast<size_t>(t) * ld_shared + d]), acc);
    }
    out[static_cast<size_t>(t) * ld_out + d] = static_cast<uint16_t>(dev::to_bf16(acc));
  }
}

// ---- Token-Grouped Prefill MoE (NVFP4, TILE_T=16 weight reuse in registers) ----

// Single-block token grouping: fills expert_offsets[0..num_experts] and expert_tks[0..total_tk).
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) moe_group_tokens_kernel(const int32_t* topk_ids, int total_tk, int num_experts,
                                                             int32_t* expert_offsets, int32_t* expert_tks) {
  TS_SHARED int32_t s_counts[512];
  TS_SHARED int32_t s_cursor[512];
  const int tid = static_cast<int>(ts_thread_x());
  for (int e = tid; e < num_experts; e += 256) s_counts[e] = 0;
  ts_barrier();

  for (int tk = tid; tk < total_tk; tk += 256) {
    const int e = topk_ids[tk];
    if (e >= 0 && e < num_experts) atomicAdd(&s_counts[e], 1);
  }
  ts_barrier();

  if (tid == 0) {
    int32_t sum = 0;
    for (int e = 0; e < num_experts; ++e) {
      expert_offsets[e] = sum;
      s_cursor[e] = sum;
      sum += s_counts[e];
    }
    expert_offsets[num_experts] = sum;
  }
  ts_barrier();

  for (int tk = tid; tk < total_tk; tk += 256) {
    const int e = topk_ids[tk];
    if (e >= 0 && e < num_experts) {
      const int pos = atomicAdd(&s_cursor[e], 1);
      expert_tks[pos] = tk;
    }
  }
}

// WMMA tensor-core grouped gate_up + SiLU (NVFP4, BM=64 (4x16), BN=64, BK=32, 2-stage double-buffered LDS).
// Hides global memory latency behind WMMA compute and cuts barriers from 2 -> 1 per K-step.
// Grid: (div_up(moe_ffn, 64), num_experts), Block: 4 * 32 = 128 threads.
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) moe_gate_up_silu_grouped_wmma_nvfp4_kernel(
    const uint16_t* x, int ldx, const uint8_t* w_codes, const uint8_t* w_scales, const float* w_gscales, int moe_ffn,
    int K, int top_k, const int32_t* expert_offsets, const int32_t* expert_tks, uint16_t* act) {
  const int e = static_cast<int>(ts_block_y());
  const int start = expert_offsets[e];
  const int end = expert_offsets[e + 1];
  if (start >= end) return;

  constexpr int kBM = 64;
  constexpr int kMTiles = 4;   // 4 * 16 = 64 tokens per pass
  constexpr int kStride = 40;  // 32 + 8 ts_f16 bank-conflict padding
#if defined(TS_TILE_GFX11)
  constexpr int kStages = 1;   // gfx11 (Strix Halo): 15 KB LDS preserves higher CU occupancy
#else
  constexpr int kStages = 2;   // gfx12 (R9700) / CUDA: 2-stage double-buffered LDS (+9% 8K prefill)
#endif
  TS_SHARED __attribute__((aligned(16))) ts_f16 s_x[kStages][kBM][kStride];
  TS_SHARED __attribute__((aligned(16))) ts_f16 s_wg[kStages][4][16][kStride];
  TS_SHARED __attribute__((aligned(16))) ts_f16 s_wu[kStages][4][16][kStride];
  TS_SHARED int32_t s_tk[kBM];
  TS_SHARED int32_t s_tok[kBM];

  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int m0 = static_cast<int>(ts_block_x()) * 64 + warp * 16;
  const int N = 2 * moe_ffn;
  const int n_blocks = K / 16;
  const int n_steps = K / 32;
  const uint8_t* wc_base = w_codes + static_cast<size_t>(e) * N * (K / 2);
  const uint8_t* ws_base = w_scales + static_cast<size_t>(e) * N * n_blocks;
  const float gs = w_gscales[e];

  const int r = lane & 15;
  const int blk = lane >> 4;  // 0 or 1 (2 blocks of 16 = 32 K-elements)
  const int row_g = (m0 + r < moe_ffn) ? (m0 + r) : (moe_ffn - 1);
  const int row_u = moe_ffn + row_g;
  const uint64_t* wc_g = reinterpret_cast<const uint64_t*>(wc_base + static_cast<size_t>(row_g) * (K / 2));
  const uint8_t* ws_g = ws_base + static_cast<size_t>(row_g) * n_blocks;
  const uint64_t* wc_u = reinterpret_cast<const uint64_t*>(wc_base + static_cast<size_t>(row_u) * (K / 2));
  const uint8_t* ws_u = ws_base + static_cast<size_t>(row_u) * n_blocks;

  const int x_col = (tid & 7) << 2;  // 0,4,8,...,28
  const int base_row = tid >> 3;     // 0..15

  auto load_stage = [&](int stage, int k0, int n_mtiles) {
    for (int mt = 0; mt < n_mtiles; ++mt) {
      const int x_row = mt * 16 + base_row;
      const int tok = s_tok[x_row];
      uint32_t* dx32 = reinterpret_cast<uint32_t*>(&s_x[stage][x_row][x_col]);
      if (tok >= 0) {
        const uint32_t* xp32 = reinterpret_cast<const uint32_t*>(x + static_cast<size_t>(tok) * ldx + k0 + x_col);
        const uint32_t v0 = xp32[0];
        const uint32_t v1 = xp32[1];
        const ts_f16 h0 = ts_float_to_half(__uint_as_float(v0 << 16));
        const ts_f16 h1 = ts_float_to_half(__uint_as_float(v0 & 0xffff0000u));
        const ts_f16 h2 = ts_float_to_half(__uint_as_float(v1 << 16));
        const ts_f16 h3 = ts_float_to_half(__uint_as_float(v1 & 0xffff0000u));
        dx32[0] = static_cast<uint32_t>(ts_bit_cast<uint16_t>(h0)) |
                  (static_cast<uint32_t>(ts_bit_cast<uint16_t>(h1)) << 16);
        dx32[1] = static_cast<uint32_t>(ts_bit_cast<uint16_t>(h2)) |
                  (static_cast<uint32_t>(ts_bit_cast<uint16_t>(h3)) << 16);
      } else {
        dx32[0] = 0u;
        dx32[1] = 0u;
      }
    }
    const int b_idx = (k0 >> 4) + blk;
    const ts_half2_v h2_sg = splat_h2(e4m3_f(ws_g[b_idx]));
    const ts_half2_v h2_su = splat_h2(e4m3_f(ws_u[b_idx]));
    const uint64_t pg = wc_g[b_idx];
    const uint64_t pu = wc_u[b_idx];
    ts_half2_v* dg2 = reinterpret_cast<ts_half2_v*>(&s_wg[stage][warp][r][blk * 16]);
    ts_half2_v* du2 = reinterpret_cast<ts_half2_v*>(&s_wu[stage][warp][r][blk * 16]);
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      const uint32_t bg_byte = static_cast<uint32_t>((pg >> (p * 8)) & 0xffu);
      const uint32_t bu_byte = static_cast<uint32_t>((pu >> (p * 8)) & 0xffu);
      dg2[p] = e2m1_pair_h2(bg_byte) * h2_sg;
      du2[p] = e2m1_pair_h2(bu_byte) * h2_su;
    }
  };

  for (int i = start; i < end; i += kBM) {
    const int nt = (end - i < kBM) ? (end - i) : kBM;
    const int n_mtiles = (nt + 15) >> 4;
    if (tid < kBM) {
      if (tid < nt) {
        const int tk = expert_tks[i + tid];
        s_tk[tid] = tk;
        s_tok[tid] = tk / top_k;
      } else {
        s_tk[tid] = -1;
        s_tok[tid] = -1;
      }
    }
    ts_barrier();

    wmma16::float8 acc_g[kMTiles];
    wmma16::float8 acc_u[kMTiles];
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
      acc_g[mt] = wmma16::zero8();
      acc_u[mt] = wmma16::zero8();
    }

    // Prologue: fill stage 0.
    load_stage(0, 0, n_mtiles);
    ts_barrier();

    for (int step = 0; step < n_steps; ++step) {
      const int cur = (kStages == 2) ? (step & 1) : 0;
      const int nxt = (kStages == 2) ? (cur ^ 1) : 0;

#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int off = sub * 16;
        const auto bg = wmma16::load_b(&s_wg[cur][warp][0][off], kStride, lane);
        const auto bu = wmma16::load_b(&s_wu[cur][warp][0][off], kStride, lane);
#pragma unroll
        for (int mt = 0; mt < kMTiles; ++mt) {
          if (mt < n_mtiles) {
            const auto a = wmma16::load_a(&s_x[cur][mt * 16][off], kStride, lane);
            acc_g[mt] = wmma16::mul_add(a, bg, acc_g[mt]);
            acc_u[mt] = wmma16::mul_add(a, bu, acc_u[mt]);
          }
        }
      }
      if (step + 1 < n_steps) {
        if (kStages == 1) ts_barrier();
        load_stage(nxt, (step + 1) * 32, n_mtiles);
        ts_barrier();
      }
    }

#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
      if (mt < n_mtiles) {
#pragma unroll
        for (int el = 0; el < 8; ++el) {
          const int j = mt * 16 + wmma16::result_row(lane, el);
          const int mr = wmma16::result_col(lane, el);
          if (j < nt && m0 + mr < moe_ffn) {
            const float gv = acc_g[mt][el] * gs;
            const float uv = acc_u[mt][el] * gs;
            act[static_cast<size_t>(s_tk[j]) * moe_ffn + m0 + mr] =
                static_cast<uint16_t>(dev::to_bf16(dev::silu(gv) * uv));
          }
        }
      }
    }
    ts_barrier();
  }
}

// WMMA tensor-core grouped down_proj (NVFP4, BM=64 (4x16), BN=64, BK=32, 2-stage double-buffered LDS).
// Grid: (div_up(width, 64), num_experts), Block: 4 * 32 = 128 threads.
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) moe_down_grouped_wmma_nvfp4_kernel(
    const uint16_t* act, const uint8_t* w_codes, const uint8_t* w_scales, const float* w_gscales, int width,
    int moe_ffn, int top_k, const float* topk_weights, const int32_t* expert_offsets, const int32_t* expert_tks,
    float* down_accum) {
  const int e = static_cast<int>(ts_block_y());
  const int start = expert_offsets[e];
  const int end = expert_offsets[e + 1];
  if (start >= end) return;

  constexpr int kBM = 64;
  constexpr int kMTiles = 4;
  constexpr int kStride = 40;
#if defined(TS_TILE_GFX11)
  constexpr int kStages = 1;
#else
  constexpr int kStages = 2;
#endif
  TS_SHARED __attribute__((aligned(16))) ts_f16 s_a[kStages][kBM][kStride];
  TS_SHARED __attribute__((aligned(16))) ts_f16 s_wd[kStages][4][16][kStride];
  TS_SHARED int32_t s_tk[kBM];
  TS_SHARED int32_t s_tok[kBM];
  TS_SHARED float s_wt[kBM];

  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int d0 = static_cast<int>(ts_block_x()) * 64 + warp * 16;
  const int n_blocks = moe_ffn / 16;
  const int n_steps = moe_ffn / 32;
  const float gs = w_gscales[e];

  const int r = lane & 15;
  const int blk = lane >> 4;
  const int row_d = (d0 + r < width) ? (d0 + r) : (width - 1);
  const size_t row_idx = static_cast<size_t>(e) * width + row_d;
  const uint64_t* wc = reinterpret_cast<const uint64_t*>(w_codes + row_idx * (moe_ffn / 2));
  const uint8_t* ws = w_scales + row_idx * n_blocks;

  const int a_col = (tid & 7) << 2;
  const int base_row = tid >> 3;

  auto load_stage = [&](int stage, int k0, int n_mtiles) {
    for (int mt = 0; mt < n_mtiles; ++mt) {
      const int a_row = mt * 16 + base_row;
      const int tk = s_tk[a_row];
      uint32_t* da32 = reinterpret_cast<uint32_t*>(&s_a[stage][a_row][a_col]);
      if (tk >= 0) {
        const uint32_t* ap32 = reinterpret_cast<const uint32_t*>(act + static_cast<size_t>(tk) * moe_ffn + k0 + a_col);
        const uint32_t v0 = ap32[0];
        const uint32_t v1 = ap32[1];
        const ts_f16 h0 = ts_float_to_half(__uint_as_float(v0 << 16));
        const ts_f16 h1 = ts_float_to_half(__uint_as_float(v0 & 0xffff0000u));
        const ts_f16 h2 = ts_float_to_half(__uint_as_float(v1 << 16));
        const ts_f16 h3 = ts_float_to_half(__uint_as_float(v1 & 0xffff0000u));
        da32[0] = static_cast<uint32_t>(ts_bit_cast<uint16_t>(h0)) |
                  (static_cast<uint32_t>(ts_bit_cast<uint16_t>(h1)) << 16);
        da32[1] = static_cast<uint32_t>(ts_bit_cast<uint16_t>(h2)) |
                  (static_cast<uint32_t>(ts_bit_cast<uint16_t>(h3)) << 16);
      } else {
        da32[0] = 0u;
        da32[1] = 0u;
      }
    }
    const int b_idx = (k0 >> 4) + blk;
    const ts_half2_v h2_sd = splat_h2(e4m3_f(ws[b_idx]));
    const uint64_t pd = wc[b_idx];
    ts_half2_v* dd2 = reinterpret_cast<ts_half2_v*>(&s_wd[stage][warp][r][blk * 16]);
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      const uint32_t bd_byte = static_cast<uint32_t>((pd >> (p * 8)) & 0xffu);
      dd2[p] = e2m1_pair_h2(bd_byte) * h2_sd;
    }
  };

  for (int i = start; i < end; i += kBM) {
    const int nt = (end - i < kBM) ? (end - i) : kBM;
    const int n_mtiles = (nt + 15) >> 4;
    if (tid < kBM) {
      if (tid < nt) {
        const int tk = expert_tks[i + tid];
        s_tk[tid] = tk;
        s_tok[tid] = tk / top_k;
        s_wt[tid] = topk_weights[tk] * gs;
      } else {
        s_tk[tid] = -1;
        s_tok[tid] = -1;
        s_wt[tid] = 0.0f;
      }
    }
    ts_barrier();

    wmma16::float8 acc[kMTiles];
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) acc[mt] = wmma16::zero8();

    load_stage(0, 0, n_mtiles);
    ts_barrier();

    for (int step = 0; step < n_steps; ++step) {
      const int cur = (kStages == 2) ? (step & 1) : 0;
      const int nxt = (kStages == 2) ? (cur ^ 1) : 0;

#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int off = sub * 16;
        const auto bd = wmma16::load_b(&s_wd[cur][warp][0][off], kStride, lane);
#pragma unroll
        for (int mt = 0; mt < kMTiles; ++mt) {
          if (mt < n_mtiles) {
            const auto a = wmma16::load_a(&s_a[cur][mt * 16][off], kStride, lane);
            acc[mt] = wmma16::mul_add(a, bd, acc[mt]);
          }
        }
      }
      if (step + 1 < n_steps) {
        if (kStages == 1) ts_barrier();
        load_stage(nxt, (step + 1) * 32, n_mtiles);
        ts_barrier();
      }
    }

#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
      if (mt < n_mtiles) {
#pragma unroll
        for (int el = 0; el < 8; ++el) {
          const int j = mt * 16 + wmma16::result_row(lane, el);
          const int dr = wmma16::result_col(lane, el);
          if (j < nt && d0 + dr < width) {
            atomicAdd(&down_accum[static_cast<size_t>(s_tok[j]) * width + d0 + dr], s_wt[j] * acc[mt][el]);
          }
        }
      }
    }
    ts_barrier();
  }
}

#if defined(TS_DEVICE_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
#define TS_QWEN4_FP4_MMA 1
#else
#define TS_QWEN4_FP4_MMA 0
#endif

#if TS_QWEN4_FP4_MMA
TS_DEVICE uint32_t q4_cvt_f32x8_to_e2m1x8(const float* v, float inv_sc) {
  uint32_t out;
  asm("{ .reg .b8 b0, b1, b2, b3; \n"
      "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1; \n"
      "  cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3; \n"
      "  cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5; \n"
      "  cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7; \n"
      "  mov.b32 %0, {b0, b1, b2, b3}; }\n"
      : "=r"(out)
      : "f"(v[0] * inv_sc), "f"(v[1] * inv_sc), "f"(v[2] * inv_sc), "f"(v[3] * inv_sc),
        "f"(v[4] * inv_sc), "f"(v[5] * inv_sc), "f"(v[6] * inv_sc), "f"(v[7] * inv_sc));
  return out;
}

TS_DEVICE uint8_t q4_cvt_f32_to_ue4m3(float x) {
  uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n"
      : "=h"(out)
      : "f"(x), "f"(0.0f));
  return static_cast<uint8_t>(out & 0x7fu);
}

TS_DEVICE void q4_cp_async_16(void* dst_smem, const void* src_gmem) {
  const uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s_addr), "l"(src_gmem) : "memory");
}

TS_DEVICE void q4_cp_async_16_ca(void* dst_smem, const void* src_gmem) {
  const uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(s_addr), "l"(src_gmem) : "memory");
}

TS_DEVICE void q4_cp_async_8(void* dst_smem, const void* src_gmem) {
  const uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(s_addr), "l"(src_gmem) : "memory");
}

TS_DEVICE void q4_cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

TS_DEVICE void q4_cp_async_wait0() {
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}
#endif

#if defined(TS_DEVICE_CUDA)
struct Q4Fp4ActScratch {
  static constexpr size_t kCapBytes = 32u * 1024u * 1024u;
  std::atomic<uint8_t*> ptr{nullptr};
};

uint8_t* get_q4_fp4_act_scratch() {
  static std::mutex mu;
  static Q4Fp4ActScratch slots[16];
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return nullptr;
  if (uint8_t* cur = slots[dev].ptr.load(std::memory_order_acquire)) return cur;
  std::lock_guard<std::mutex> lock(mu);
  uint8_t* cur = slots[dev].ptr.load(std::memory_order_relaxed);
  if (!cur) {
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    (void)cudaThreadExchangeStreamCaptureMode(&mode);
    void* p = nullptr;
    if (cudaMalloc(&p, Q4Fp4ActScratch::kCapBytes) == cudaSuccess) {
      cur = static_cast<uint8_t*>(p);
      slots[dev].ptr.store(cur, std::memory_order_release);
    }
    (void)cudaThreadExchangeStreamCaptureMode(&mode);
  }
  return cur;
}

// Pre-quantize BF16 activations [rows, K] -> NVFP4 codes [rows, K/2] + ue4m3 scales [rows, K/16] ONCE per layer.
// Eliminates 32x redundant quantization in gate_up and 16x in down during grouped FP4 MMA prefill!
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) q4_quant_bf16_to_nvfp4_kernel(
    const uint16_t* x, int ldx, int rows, int K, uint8_t* out_fp4, uint8_t* out_sc) {
#if TS_QWEN4_FP4_MMA
  const int n_blocks = K >> 4;
  const size_t idx = static_cast<size_t>(ts_block_x()) * 256u + ts_thread_x();
  const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(n_blocks);
  if (idx >= total) return;
  const int r = static_cast<int>(idx / static_cast<size_t>(n_blocks));
  const int b = static_cast<int>(idx - static_cast<size_t>(r) * static_cast<size_t>(n_blocks));

  const uint4* xp4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(r) * ldx + b * 16);
  const uint4 w0 = xp4[0];
  const uint4 w1 = xp4[1];
  float v[16];
  v[0] = __uint_as_float(w0.x << 16);   v[1] = __uint_as_float(w0.x & 0xffff0000u);
  v[2] = __uint_as_float(w0.y << 16);   v[3] = __uint_as_float(w0.y & 0xffff0000u);
  v[4] = __uint_as_float(w0.z << 16);   v[5] = __uint_as_float(w0.z & 0xffff0000u);
  v[6] = __uint_as_float(w0.w << 16);   v[7] = __uint_as_float(w0.w & 0xffff0000u);
  v[8] = __uint_as_float(w1.x << 16);   v[9] = __uint_as_float(w1.x & 0xffff0000u);
  v[10] = __uint_as_float(w1.y << 16);  v[11] = __uint_as_float(w1.y & 0xffff0000u);
  v[12] = __uint_as_float(w1.z << 16);  v[13] = __uint_as_float(w1.z & 0xffff0000u);
  v[14] = __uint_as_float(w1.w << 16);  v[15] = __uint_as_float(w1.w & 0xffff0000u);
  float amax = 0.0f;
#pragma unroll
  for (int p = 0; p < 16; ++p) amax = fmaxf(amax, fabsf(v[p]));
  const uint8_t sc_u8 = q4_cvt_f32_to_ue4m3(amax * (1.0f / 6.0f));
  uint32_t h2_sc;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_sc) : "h"(static_cast<uint16_t>(sc_u8)));
  const float sc_f = __half2float(*reinterpret_cast<const __half*>(&h2_sc));
  const float inv = (sc_u8 != 0u) ? __frcp_rn(sc_f) : 0.0f;
  uint2 q;
  q.x = q4_cvt_f32x8_to_e2m1x8(v, inv);
  q.y = q4_cvt_f32x8_to_e2m1x8(v + 8, inv);
  reinterpret_cast<uint2*>(out_fp4)[idx] = q;
  out_sc[idx] = sc_u8;
#endif
}

// Blackwell sm_120a native FP4 Tensor Core MMA grouped gate_up + SiLU (BM=64, BN=64, BK=128, 2-stage cp.async).
// 4 warps/block (128 threads, 27.6 KB smem -> 3 blocks/SM, 8 N-blocks/expert -> 2x parallelism on hot experts).
// Consumes pre-quantized NVFP4 x_fp4/x_sc via cp.async.ca overlapped with weight cp.async.cg.
// Grid: (div_up(moe_ffn, 64), num_experts), Block: 4 * 32 = 128 threads.
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) moe_gate_up_silu_grouped_fp4mma_kernel(
    const uint8_t* x_fp4, const uint8_t* x_sc, const uint8_t* w_codes, const uint8_t* w_scales, const float* w_gscales,
    int moe_ffn, int K, int top_k, const int32_t* expert_offsets, const int32_t* expert_tks, uint16_t* act) {
#if TS_QWEN4_FP4_MMA
  const int e = static_cast<int>(ts_block_y());
  const int start = expert_offsets[e];
  const int end = expert_offsets[e + 1];
  if (start >= end) return;

  constexpr int kBM = 64;
  constexpr int kMTiles = 4;
  TS_SHARED alignas(128) uint32_t xs_fp4[2][2][2][kBM][4];     // 8 KB (stage, sub, half, row, u32x4)
  TS_SHARED alignas(128) uint32_t bs_g_fp4[2][4][2][2][16][4]; // 8 KB (stage, warp, sub, half, row, u32x4)
  TS_SHARED alignas(128) uint32_t bs_u_fp4[2][4][2][2][16][4]; // 8 KB (stage, warp, sub, half, row, u32x4)
  TS_SHARED uint32_t xs_sc[2][2][kBM];                         // 1 KB
  TS_SHARED alignas(8) uint32_t bs_g_sc[2][4][16][2];          // 1 KB
  TS_SHARED alignas(8) uint32_t bs_u_sc[2][4][16][2];          // 1 KB
  TS_SHARED int32_t s_tk[kBM];
  TS_SHARED int32_t s_tok[kBM];

  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int ld_r = lane & 15;
  const int ld_h = lane >> 4;
  const int g_lane = lane >> 2;
  const int t4_lane = lane & 3;
  const int m0 = static_cast<int>(ts_block_x()) * 64 + warp * 16;
  const int N = 2 * moe_ffn;
  const int n_blocks = K / 16;
  const int n_steps = K / 128;
  const uint8_t* wc_base = w_codes + static_cast<size_t>(e) * N * (K / 2);
  const uint8_t* ws_base = w_scales + static_cast<size_t>(e) * N * n_blocks;
  const float gs = w_gscales[e];

  const int w_r = lane >> 2;
  const int w_c = lane & 3;
  const int w_sub = w_c >> 1;
  const int w_half = w_c & 1;
  const int row_g0 = (m0 + w_r < moe_ffn) ? (m0 + w_r) : (moe_ffn - 1);
  const int row_g1 = (m0 + 8 + w_r < moe_ffn) ? (m0 + 8 + w_r) : (moe_ffn - 1);
  const uint8_t* wc_g_p0 = wc_base + static_cast<size_t>(row_g0) * (K / 2) + w_c * 16;
  const uint8_t* wc_g_p1 = wc_base + static_cast<size_t>(row_g1) * (K / 2) + w_c * 16;
  const uint8_t* wc_u_p0 = wc_base + static_cast<size_t>(moe_ffn + row_g0) * (K / 2) + w_c * 16;
  const uint8_t* wc_u_p1 = wc_base + static_cast<size_t>(moe_ffn + row_g1) * (K / 2) + w_c * 16;

  const int sc_row_g = (m0 + ld_r < moe_ffn) ? (m0 + ld_r) : (moe_ffn - 1);
  const uint8_t* ws_g_row = ws_base + static_cast<size_t>(sc_row_g) * n_blocks;
  const uint8_t* ws_u_row = ws_base + static_cast<size_t>(moe_ffn + sc_row_g) * n_blocks;

  // 128 threads: q_row in 0..63, q_sub in 0..1 -> each thread copies 32B (2x16B) + 4B scale.
  const int q_row = tid >> 1;
  const int q_sub = tid & 1;

  auto issue_stage = [&](int stage, int st128, int n_mtiles) {
    const int k_byte = st128 * 64;
    q4_cp_async_16(&bs_g_fp4[stage][warp][w_sub][w_half][w_r][0], wc_g_p0 + k_byte);
    q4_cp_async_16(&bs_g_fp4[stage][warp][w_sub][w_half][8 + w_r][0], wc_g_p1 + k_byte);
    q4_cp_async_16(&bs_u_fp4[stage][warp][w_sub][w_half][w_r][0], wc_u_p0 + k_byte);
    q4_cp_async_16(&bs_u_fp4[stage][warp][w_sub][w_half][8 + w_r][0], wc_u_p1 + k_byte);
    if (ld_h == 0) {
      q4_cp_async_8(&bs_g_sc[stage][warp][ld_r][0], ws_g_row + st128 * 8);
      q4_cp_async_8(&bs_u_sc[stage][warp][ld_r][0], ws_u_row + st128 * 8);
    }
    if (q_row < n_mtiles * 16) {
      const int tok = s_tok[q_row];
      if (tok >= 0) {
        const uint8_t* xp = x_fp4 + static_cast<size_t>(tok) * (K >> 1) + k_byte + q_sub * 32;
        q4_cp_async_16_ca(&xs_fp4[stage][q_sub][0][q_row][0], xp);
        q4_cp_async_16_ca(&xs_fp4[stage][q_sub][1][q_row][0], xp + 16);
        xs_sc[stage][q_sub][q_row] =
            *reinterpret_cast<const uint32_t*>(x_sc + static_cast<size_t>(tok) * n_blocks + st128 * 8 + q_sub * 4);
      } else {
        *reinterpret_cast<uint4*>(&xs_fp4[stage][q_sub][0][q_row][0]) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&xs_fp4[stage][q_sub][1][q_row][0]) = make_uint4(0u, 0u, 0u, 0u);
        xs_sc[stage][q_sub][q_row] = 0u;
      }
    }
    q4_cp_async_commit();
  };

  for (int i = start; i < end; i += kBM) {
    const int nt = (end - i < kBM) ? (end - i) : kBM;
    const int n_mtiles = (nt + 15) >> 4;
    if (tid < kBM) {
      if (tid < nt) {
        const int tk = expert_tks[i + tid];
        s_tk[tid] = tk;
        s_tok[tid] = tk / top_k;
      } else {
        s_tk[tid] = -1;
        s_tok[tid] = -1;
      }
    }
    ts_barrier();

    float acc_g[kMTiles][8];
    float acc_u[kMTiles][8];
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt)
#pragma unroll
      for (int el = 0; el < 8; ++el) {
        acc_g[mt][el] = 0.0f;
        acc_u[mt][el] = 0.0f;
      }

    if (n_steps > 0) {
      issue_stage(0, 0, n_mtiles);
      q4_cp_async_wait0();
      ts_barrier();
    }

    for (int st = 0; st < n_steps; ++st) {
      const int buf = st & 1;
      const int nbuf = buf ^ 1;
      if (st + 1 < n_steps) {
        issue_stage(nbuf, st + 1, n_mtiles);
      }

#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        uint32_t bg_lo0, bg_hi0, bg_lo1, bg_hi1;
        uint32_t bu_lo0, bu_hi0, bu_lo1, bu_hi1;
        const uint32_t bg_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&bs_g_fp4[buf][warp][sub][ld_h][ld_r][0]));
        const uint32_t bu_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&bs_u_fp4[buf][warp][sub][ld_h][ld_r][0]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(bg_lo0), "=r"(bg_hi0), "=r"(bg_lo1), "=r"(bg_hi1)
                     : "r"(bg_addr));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(bu_lo0), "=r"(bu_hi0), "=r"(bu_lo1), "=r"(bu_hi1)
                     : "r"(bu_addr));
        const uint32_t sfbg_lo = bs_g_sc[buf][warp][g_lane][sub];
        const uint32_t sfbg_hi = bs_g_sc[buf][warp][g_lane + 8][sub];
        const uint32_t sfbu_lo = bs_u_sc[buf][warp][g_lane][sub];
        const uint32_t sfbu_hi = bs_u_sc[buf][warp][g_lane + 8][sub];

#pragma unroll
        for (int mt = 0; mt < kMTiles; ++mt) {
          if (mt < n_mtiles) {
            uint32_t a0, a1, a2, a3;
            const uint32_t a_addr =
                static_cast<uint32_t>(__cvta_generic_to_shared(&xs_fp4[buf][sub][ld_h][mt * 16 + ld_r][0]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                         : "r"(a_addr));
            const uint32_t sfa = xs_sc[buf][sub][mt * 16 + g_lane + ((t4_lane & 1) ? 8 : 0)];
            asm volatile(
                "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                : "+f"(acc_g[mt][0]), "+f"(acc_g[mt][1]), "+f"(acc_g[mt][2]), "+f"(acc_g[mt][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bg_lo0), "r"(bg_lo1), "r"(sfa), "r"(sfbg_lo));
            asm volatile(
                "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                : "+f"(acc_g[mt][4]), "+f"(acc_g[mt][5]), "+f"(acc_g[mt][6]), "+f"(acc_g[mt][7])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bg_hi0), "r"(bg_hi1), "r"(sfa), "r"(sfbg_hi));
            asm volatile(
                "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                : "+f"(acc_u[mt][0]), "+f"(acc_u[mt][1]), "+f"(acc_u[mt][2]), "+f"(acc_u[mt][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bu_lo0), "r"(bu_lo1), "r"(sfa), "r"(sfbu_lo));
            asm volatile(
                "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                : "+f"(acc_u[mt][4]), "+f"(acc_u[mt][5]), "+f"(acc_u[mt][6]), "+f"(acc_u[mt][7])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bu_hi0), "r"(bu_hi1), "r"(sfa), "r"(sfbu_hi));
          }
        }
      }

      if (st + 1 < n_steps) {
        q4_cp_async_wait0();
        ts_barrier();
      }
    }

#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
      if (mt < n_mtiles) {
#pragma unroll
        for (int el = 0; el < 8; ++el) {
          const int j = mt * 16 + g_lane + ((el & 2) ? 8 : 0);
          const int mr = ((el & 4) ? 8 : 0) + 2 * t4_lane + (el & 1);
          if (j < nt && m0 + mr < moe_ffn) {
            const float gv = acc_g[mt][el] * gs;
            const float uv = acc_u[mt][el] * gs;
            act[static_cast<size_t>(s_tk[j]) * moe_ffn + m0 + mr] =
                static_cast<uint16_t>(dev::to_bf16(dev::silu(gv) * uv));
          }
        }
      }
    }
    ts_barrier();
  }
#endif
}

// Blackwell sm_120a native FP4 Tensor Core MMA grouped down_proj (BM=64, BN=128, BK=128, 2-stage cp.async).
// Consumes pre-quantized NVFP4 act_fp4/act_sc via cp.async.ca overlapped with weight cp.async.cg.
// Grid: (div_up(width, 128), num_experts), Block: 8 * 32 = 256 threads.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) moe_down_grouped_fp4mma_kernel(
    const uint8_t* act_fp4, const uint8_t* act_sc, const uint8_t* w_codes, const uint8_t* w_scales,
    const float* w_gscales, int width, int moe_ffn, int top_k, const float* topk_weights, const int32_t* expert_offsets,
    const int32_t* expert_tks, float* down_accum) {
#if TS_QWEN4_FP4_MMA
  const int e = static_cast<int>(ts_block_y());
  const int start = expert_offsets[e];
  const int end = expert_offsets[e + 1];
  if (start >= end) return;

  constexpr int kBM = 64;
  constexpr int kMTiles = 4;
  TS_SHARED alignas(128) uint32_t as_fp4[2][2][2][kBM][4];   // 8 KB (stage, sub, half, row, u32x4)
  TS_SHARED alignas(128) uint32_t bs_fp4[2][8][2][2][16][4]; // 16 KB (stage, warp, sub, half, row, u32x4)
  TS_SHARED uint32_t as_sc[2][2][kBM];                       // 1 KB
  TS_SHARED alignas(8) uint32_t bs_sc[2][8][16][2];          // 2 KB
  TS_SHARED int32_t s_tk[kBM];
  TS_SHARED int32_t s_tok[kBM];
  TS_SHARED float s_wt[kBM];

  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int ld_r = lane & 15;
  const int ld_h = lane >> 4;
  const int g_lane = lane >> 2;
  const int t4_lane = lane & 3;
  const int d0 = static_cast<int>(ts_block_x()) * 128 + warp * 16;
  const int n_blocks = moe_ffn / 16;
  const int n_steps = moe_ffn / 128;
  const float gs = w_gscales[e];

  const int w_r = lane >> 2;
  const int w_c = lane & 3;
  const int w_sub = w_c >> 1;
  const int w_half = w_c & 1;
  const int row_d0 = (d0 + w_r < width) ? (d0 + w_r) : (width - 1);
  const int row_d1 = (d0 + 8 + w_r < width) ? (d0 + 8 + w_r) : (width - 1);
  const uint8_t* wc_p0 = w_codes + (static_cast<size_t>(e) * width + row_d0) * (moe_ffn / 2) + w_c * 16;
  const uint8_t* wc_p1 = w_codes + (static_cast<size_t>(e) * width + row_d1) * (moe_ffn / 2) + w_c * 16;

  const int sc_row_d = (d0 + ld_r < width) ? (d0 + ld_r) : (width - 1);
  const uint8_t* ws_row = w_scales + (static_cast<size_t>(e) * width + sc_row_d) * n_blocks;

  const int q_row = tid >> 2;
  const int q_c = tid & 3;
  const int q_sub = q_c >> 1;
  const int q_half = q_c & 1;

  auto issue_stage = [&](int stage, int st128, int n_mtiles) {
    const int k_byte = st128 * 64;
    q4_cp_async_16(&bs_fp4[stage][warp][w_sub][w_half][w_r][0], wc_p0 + k_byte);
    q4_cp_async_16(&bs_fp4[stage][warp][w_sub][w_half][8 + w_r][0], wc_p1 + k_byte);
    if (ld_h == 0) {
      q4_cp_async_8(&bs_sc[stage][warp][ld_r][0], ws_row + st128 * 8);
    }
    if (q_row < n_mtiles * 16) {
      const int tk = s_tk[q_row];
      if (tk >= 0) {
        q4_cp_async_16_ca(&as_fp4[stage][q_sub][q_half][q_row][0],
                          act_fp4 + static_cast<size_t>(tk) * (moe_ffn >> 1) + k_byte + q_c * 16);
        if (q_half == 0) {
          as_sc[stage][q_sub][q_row] =
              *reinterpret_cast<const uint32_t*>(act_sc + static_cast<size_t>(tk) * n_blocks + st128 * 8 + q_sub * 4);
        }
      } else {
        *reinterpret_cast<uint4*>(&as_fp4[stage][q_sub][q_half][q_row][0]) = make_uint4(0u, 0u, 0u, 0u);
        if (q_half == 0) as_sc[stage][q_sub][q_row] = 0u;
      }
    }
    q4_cp_async_commit();
  };

  for (int i = start; i < end; i += kBM) {
    const int nt = (end - i < kBM) ? (end - i) : kBM;
    const int n_mtiles = (nt + 15) >> 4;
    if (tid < kBM) {
      if (tid < nt) {
        const int tk = expert_tks[i + tid];
        s_tk[tid] = tk;
        s_tok[tid] = tk / top_k;
        s_wt[tid] = topk_weights[tk] * gs;
      } else {
        s_tk[tid] = -1;
        s_tok[tid] = -1;
        s_wt[tid] = 0.0f;
      }
    }
    ts_barrier();

    float acc[kMTiles][8];
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt)
#pragma unroll
      for (int el = 0; el < 8; ++el) acc[mt][el] = 0.0f;

    if (n_steps > 0) {
      issue_stage(0, 0, n_mtiles);
      q4_cp_async_wait0();
      ts_barrier();
    }

    for (int st = 0; st < n_steps; ++st) {
      const int buf = st & 1;
      const int nbuf = buf ^ 1;
      if (st + 1 < n_steps) {
        issue_stage(nbuf, st + 1, n_mtiles);
      }

#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        uint32_t b_lo0, b_hi0, b_lo1, b_hi1;
        const uint32_t b_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&bs_fp4[buf][warp][sub][ld_h][ld_r][0]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(b_lo0), "=r"(b_hi0), "=r"(b_lo1), "=r"(b_hi1)
                     : "r"(b_addr));
        const uint32_t sfb_lo = bs_sc[buf][warp][g_lane][sub];
        const uint32_t sfb_hi = bs_sc[buf][warp][g_lane + 8][sub];

#pragma unroll
        for (int mt = 0; mt < kMTiles; ++mt) {
          if (mt < n_mtiles) {
            uint32_t a0, a1, a2, a3;
            const uint32_t a_addr =
                static_cast<uint32_t>(__cvta_generic_to_shared(&as_fp4[buf][sub][ld_h][mt * 16 + ld_r][0]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                         : "r"(a_addr));
            const uint32_t sfa = as_sc[buf][sub][mt * 16 + g_lane + ((t4_lane & 1) ? 8 : 0)];
            asm volatile(
                "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                : "+f"(acc[mt][0]), "+f"(acc[mt][1]), "+f"(acc[mt][2]), "+f"(acc[mt][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b_lo0), "r"(b_lo1), "r"(sfa), "r"(sfb_lo));
            asm volatile(
                "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                : "+f"(acc[mt][4]), "+f"(acc[mt][5]), "+f"(acc[mt][6]), "+f"(acc[mt][7])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b_hi0), "r"(b_hi1), "r"(sfa), "r"(sfb_hi));
          }
        }
      }

      if (st + 1 < n_steps) {
        q4_cp_async_wait0();
        ts_barrier();
      }
    }

#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
      if (mt < n_mtiles) {
#pragma unroll
        for (int el = 0; el < 8; ++el) {
          const int j = mt * 16 + g_lane + ((el & 2) ? 8 : 0);
          const int dr = ((el & 4) ? 8 : 0) + 2 * t4_lane + (el & 1);
          if (j < nt && d0 + dr < width) {
            atomicAdd(&down_accum[static_cast<size_t>(s_tok[j]) * width + d0 + dr], s_wt[j] * acc[mt][el]);
          }
        }
      }
    }
    ts_barrier();
  }
#endif
}

// ---- CUDA sm_120a NVFP4 Decode & Qwen4 Aux Kernels ----

#if TS_QWEN4_FP4_MMA
TS_DEVICE float q4_e4m3_to_f32_ptx(uint8_t b) {
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(static_cast<uint16_t>(b)));
  return __half2float(*reinterpret_cast<const __half*>(&h2));
}

TS_DEVICE float q4_e2m1x8_dot_bf16_ptx(uint32_t w32, const uint4& xv) {
  uint32_t h0, h1, h2, h3;
  asm("{ .reg .b8 b0, b1, b2, b3;\n"
      "  mov.b32 {b0, b1, b2, b3}, %4;\n"
      "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
      "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
      "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
      "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
      : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
      : "r"(w32));
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
  const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
  const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
  float s0 = fmaf(f0.x, __uint_as_float(xv.x << 16), f0.y * __uint_as_float(xv.x & 0xffff0000u));
  float s1 = fmaf(f1.x, __uint_as_float(xv.y << 16), f1.y * __uint_as_float(xv.y & 0xffff0000u));
  s0 = fmaf(f2.x, __uint_as_float(xv.z << 16), fmaf(f2.y, __uint_as_float(xv.z & 0xffff0000u), s0));
  s1 = fmaf(f3.x, __uint_as_float(xv.w << 16), fmaf(f3.y, __uint_as_float(xv.w & 0xffff0000u), s1));
  return s0 + s1;
}
#endif

// Blackwell sm_120a NVFP4 decode gate_up + SiLU: 4 warps/block (1024 blocks for 512x8),
// PTX cvt.rn.f16x2.e2m1x2 + cvt.rn.f16x2.e4m3x2, __ldcs streaming weight loads, 2-stage prefetch.
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) moe_gate_up_silu_nvfp4_decode_cuda_kernel(
    const uint16_t* x, int ldx, const uint8_t* w_codes, const uint8_t* w_scales, const float* w_gscales, int moe_ffn,
    int K, const int32_t* topk_ids, uint16_t* act, int tokens, int top_k) {
#if TS_QWEN4_FP4_MMA
  TS_SHARED alignas(16) uint16_t s_x[4096];
  const int tid = static_cast<int>(ts_thread_x());
  const int tk = static_cast<int>(ts_block_y());
  if (tk >= tokens * top_k) return;
  const int t = tk / top_k;
  const uint4* xp4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(t) * ldx);
  uint4* sx4 = reinterpret_cast<uint4*>(s_x);
  const int K8 = K >> 3;
  for (int c = tid; c < K8; c += 128) sx4[c] = xp4[c];
  ts_barrier();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int m = static_cast<int>(ts_block_x()) * 4 + warp;
  if (m >= moe_ffn) return;

  const int e = topk_ids[tk];
  const int N = 2 * moe_ffn;
  const int n_blocks = K >> 4;
  const uint8_t* wc = w_codes + static_cast<size_t>(e) * N * (K >> 1);
  const uint8_t* ws = w_scales + static_cast<size_t>(e) * N * n_blocks;
  const float gs = w_gscales[e];
  const uint2* wg2 = reinterpret_cast<const uint2*>(wc + static_cast<size_t>(m) * (K >> 1));
  const uint2* wu2 = reinterpret_cast<const uint2*>(wc + static_cast<size_t>(moe_ffn + m) * (K >> 1));
  const uint8_t* wsg = ws + static_cast<size_t>(m) * n_blocks;
  const uint8_t* wsu = ws + static_cast<size_t>(moe_ffn + m) * n_blocks;

  float acc_g = 0.0f;
  float acc_u = 0.0f;
  int b = lane;
  if (b < n_blocks) {
    uint2 pg_cur = __ldcs(wg2 + b);
    uint2 pu_cur = __ldcs(wu2 + b);
    uint8_t sg_cur = __ldcs(wsg + b);
    uint8_t su_cur = __ldcs(wsu + b);
    for (; b < n_blocks; b += 32) {
      const int bn = b + 32;
      uint2 pg_nxt, pu_nxt;
      uint8_t sg_nxt = 0, su_nxt = 0;
      if (bn < n_blocks) {
        pg_nxt = __ldcs(wg2 + bn);
        pu_nxt = __ldcs(wu2 + bn);
        sg_nxt = __ldcs(wsg + bn);
        su_nxt = __ldcs(wsu + bn);
      }
      const uint4 x0 = sx4[b * 2];
      const uint4 x1 = sx4[b * 2 + 1];
      const float sum_g = q4_e2m1x8_dot_bf16_ptx(pg_cur.x, x0) + q4_e2m1x8_dot_bf16_ptx(pg_cur.y, x1);
      const float sum_u = q4_e2m1x8_dot_bf16_ptx(pu_cur.x, x0) + q4_e2m1x8_dot_bf16_ptx(pu_cur.y, x1);
      acc_g = fmaf(q4_e4m3_to_f32_ptx(sg_cur) * gs, sum_g, acc_g);
      acc_u = fmaf(q4_e4m3_to_f32_ptx(su_cur) * gs, sum_u, acc_u);
      pg_cur = pg_nxt;
      pu_cur = pu_nxt;
      sg_cur = sg_nxt;
      su_cur = su_nxt;
    }
  }
  const float g = ts_warp_sum(acc_g);
  const float u = ts_warp_sum(acc_u);
  if (lane == 0) {
    act[static_cast<size_t>(tk) * moe_ffn + m] = static_cast<uint16_t>(dev::to_bf16(dev::silu(g) * u));
  }
#endif
}

// Blackwell sm_120a NVFP4 decode down_proj + top_k combine + shared_expert_gate:
// 2 warps/block (64 threads) -> 1024 blocks for width=2048,
// PTX cvt.rn.f16x2.e2m1x2 + cvt.rn.f16x2.e4m3x2, __ldcs + 2-stage prefetch across top_k experts.
TS_GLOBAL void TS_LAUNCH_BOUNDS(64) moe_down_combine_nvfp4_decode_cuda_kernel(
    const uint16_t* act, const uint8_t* w_codes, const uint8_t* w_scales, const float* w_gscales, int width,
    int moe_ffn, const int32_t* topk_ids, const float* topk_weights, const uint16_t* shared_out, int ld_shared,
    const uint16_t* shared_gate_logit, int ld_sgate, uint16_t* out, int ld_out, int tokens, int top_k) {
#if TS_QWEN4_FP4_MMA
  TS_SHARED alignas(16) uint16_t s_act[4096];
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int d = static_cast<int>(ts_block_x()) * 2 + warp;
  const int t = static_cast<int>(ts_block_y());
  if (t >= tokens) return;

  const uint4* ap4 = reinterpret_cast<const uint4*>(act + static_cast<size_t>(t) * top_k * moe_ffn);
  uint4* sa4 = reinterpret_cast<uint4*>(s_act);
  const int tot8 = (top_k * moe_ffn) >> 3;
  for (int c = tid; c < tot8; c += 64) sa4[c] = ap4[c];
  ts_barrier();

  if (d >= width) return;
  const int n_blocks = moe_ffn >> 4;
  const size_t row_cbytes = static_cast<size_t>(moe_ffn >> 1);
  const size_t row_sbytes = static_cast<size_t>(n_blocks);
  float lane_acc = 0.0f;

  if (n_blocks == 32 && top_k > 0) {
    int e_cur = topk_ids[t * top_k];
    float w_cur = topk_weights[t * top_k] * w_gscales[e_cur];
    size_t r_cur = static_cast<size_t>(e_cur) * width + d;
    uint2 p_cur = __ldcs(reinterpret_cast<const uint2*>(w_codes + r_cur * row_cbytes) + lane);
    uint8_t s_cur = __ldcs(w_scales + r_cur * row_sbytes + lane);

    for (int k = 0; k < top_k; ++k) {
      uint2 p_nxt;
      uint8_t s_nxt = 0;
      float w_nxt = 0.0f;
      if (k + 1 < top_k) {
        const int tk_n = t * top_k + k + 1;
        const int e_n = topk_ids[tk_n];
        w_nxt = topk_weights[tk_n] * w_gscales[e_n];
        const size_t r_n = static_cast<size_t>(e_n) * width + d;
        p_nxt = __ldcs(reinterpret_cast<const uint2*>(w_codes + r_n * row_cbytes) + lane);
        s_nxt = __ldcs(w_scales + r_n * row_sbytes + lane);
      }
      const uint4* sa_k = sa4 + k * 64 + lane * 2;
      const float bsum = q4_e2m1x8_dot_bf16_ptx(p_cur.x, sa_k[0]) + q4_e2m1x8_dot_bf16_ptx(p_cur.y, sa_k[1]);
      lane_acc = fmaf(q4_e4m3_to_f32_ptx(s_cur) * w_cur, bsum, lane_acc);
      p_cur = p_nxt;
      s_cur = s_nxt;
      w_cur = w_nxt;
    }
  } else {
    for (int k = 0; k < top_k; ++k) {
      const int tk = t * top_k + k;
      const int e = topk_ids[tk];
      const float w_tok = topk_weights[tk] * w_gscales[e];
      const size_t row_idx = static_cast<size_t>(e) * width + d;
      const uint2* wc2 = reinterpret_cast<const uint2*>(w_codes + row_idx * row_cbytes);
      const uint8_t* ws = w_scales + row_idx * row_sbytes;
      const uint4* sa_k = sa4 + k * (moe_ffn >> 3);
      for (int b = lane; b < n_blocks; b += 32) {
        const uint2 p = __ldcs(wc2 + b);
        const uint8_t sb = __ldcs(ws + b);
        const float bsum = q4_e2m1x8_dot_bf16_ptx(p.x, sa_k[b * 2]) + q4_e2m1x8_dot_bf16_ptx(p.y, sa_k[b * 2 + 1]);
        lane_acc = fmaf(q4_e4m3_to_f32_ptx(sb) * w_tok, bsum, lane_acc);
      }
    }
  }

  float acc = ts_warp_sum(lane_acc);
  if (lane == 0) {
    if (shared_out && shared_gate_logit) {
      const float sg = sigmoid_f(load_bf16(shared_gate_logit[static_cast<size_t>(t) * ld_sgate]));
      acc = fmaf(sg, load_bf16(shared_out[static_cast<size_t>(t) * ld_shared + d]), acc);
    }
    out[static_cast<size_t>(t) * ld_out + d] = static_cast<uint16_t>(dev::to_bf16(acc));
  }
#endif
}

// Fast CUDA 128-bit vectorized grouped_rmsnorm for group_size == 2048 (caches x in registers: 1 read instead of 2!).
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) grouped_rmsnorm_vec8_cuda_kernel(
    const uint16_t* x, const uint16_t* gain, uint16_t* out, int tokens, int groups, int group_size, float eps,
    float gain_bias) {
  const int g = static_cast<int>(ts_block_x());
  const int t = static_cast<int>(ts_block_y());
  const int tid = static_cast<int>(ts_thread_x());
  if (g >= groups || t >= tokens) return;

  const size_t base = (static_cast<size_t>(t) * groups + g) * group_size;
  const uint4* xp4 = reinterpret_cast<const uint4*>(x + base);
  const uint4* gp4 = reinterpret_cast<const uint4*>(gain + static_cast<size_t>(g) * group_size);
  uint4* op4 = reinterpret_cast<uint4*>(out + base);

  // 128 threads * 2 uint4 (16 BF16 elements) = 2048 elements cached in registers.
  const uint4 xv0 = xp4[tid];
  const uint4 xv1 = xp4[tid + 128];
  float f[16];
  f[0] = __uint_as_float(xv0.x << 16);   f[1] = __uint_as_float(xv0.x & 0xffff0000u);
  f[2] = __uint_as_float(xv0.y << 16);   f[3] = __uint_as_float(xv0.y & 0xffff0000u);
  f[4] = __uint_as_float(xv0.z << 16);   f[5] = __uint_as_float(xv0.z & 0xffff0000u);
  f[6] = __uint_as_float(xv0.w << 16);   f[7] = __uint_as_float(xv0.w & 0xffff0000u);
  f[8] = __uint_as_float(xv1.x << 16);   f[9] = __uint_as_float(xv1.x & 0xffff0000u);
  f[10] = __uint_as_float(xv1.y << 16);  f[11] = __uint_as_float(xv1.y & 0xffff0000u);
  f[12] = __uint_as_float(xv1.z << 16);  f[13] = __uint_as_float(xv1.z & 0xffff0000u);
  f[14] = __uint_as_float(xv1.w << 16);  f[15] = __uint_as_float(xv1.w & 0xffff0000u);

  float ss = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) ss = fmaf(f[i], f[i], ss);
  const float wsum = ts_warp_sum(ss);
  TS_SHARED float red[4];
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) red[warp] = wsum;
  ts_barrier();
  const float total = red[0] + red[1] + red[2] + red[3];
  const float inv = rsqrtf(total / static_cast<float>(group_size) + eps);

  const uint4 gv0 = gp4[tid];
  const uint4 gv1 = gp4[tid + 128];
  uint4 ov0, ov1;
  ov0.x = pack_bf16x2(f[0] * inv * (gain_bias + __uint_as_float(gv0.x << 16)),
                      f[1] * inv * (gain_bias + __uint_as_float(gv0.x & 0xffff0000u)));
  ov0.y = pack_bf16x2(f[2] * inv * (gain_bias + __uint_as_float(gv0.y << 16)),
                      f[3] * inv * (gain_bias + __uint_as_float(gv0.y & 0xffff0000u)));
  ov0.z = pack_bf16x2(f[4] * inv * (gain_bias + __uint_as_float(gv0.z << 16)),
                      f[5] * inv * (gain_bias + __uint_as_float(gv0.z & 0xffff0000u)));
  ov0.w = pack_bf16x2(f[6] * inv * (gain_bias + __uint_as_float(gv0.w << 16)),
                      f[7] * inv * (gain_bias + __uint_as_float(gv0.w & 0xffff0000u)));
  ov1.x = pack_bf16x2(f[8] * inv * (gain_bias + __uint_as_float(gv1.x << 16)),
                      f[9] * inv * (gain_bias + __uint_as_float(gv1.x & 0xffff0000u)));
  ov1.y = pack_bf16x2(f[10] * inv * (gain_bias + __uint_as_float(gv1.y << 16)),
                      f[11] * inv * (gain_bias + __uint_as_float(gv1.y & 0xffff0000u)));
  ov1.z = pack_bf16x2(f[12] * inv * (gain_bias + __uint_as_float(gv1.z << 16)),
                      f[13] * inv * (gain_bias + __uint_as_float(gv1.z & 0xffff0000u)));
  ov1.w = pack_bf16x2(f[14] * inv * (gain_bias + __uint_as_float(gv1.w << 16)),
                      f[15] * inv * (gain_bias + __uint_as_float(gv1.w & 0xffff0000u)));
  op4[tid] = ov0;
  op4[tid + 128] = ov1;
}
#endif  // defined(TS_DEVICE_CUDA)

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) moe_zero_f32_kernel(float* buf, int count) {
  const int i = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  if (i < count) buf[i] = 0.0f;
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) moe_finalize_shared_kernel(const float* down_accum, const uint16_t* shared_out,
                                                                int ld_shared, const uint16_t* shared_gate_logit,
                                                                int ld_sgate, uint16_t* out, int ld_out, int tokens,
                                                                int width) {
  const int d = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  const int t = static_cast<int>(ts_block_y());
  if (d >= width || t >= tokens) return;
  float acc = down_accum[static_cast<size_t>(t) * width + d];
  if (shared_out && shared_gate_logit) {
    const float sg = sigmoid_f(load_bf16(shared_gate_logit[static_cast<size_t>(t) * ld_sgate]));
    acc = fmaf(sg, load_bf16(shared_out[static_cast<size_t>(t) * ld_shared + d]), acc);
  }
  out[static_cast<size_t>(t) * ld_out + d] = static_cast<uint16_t>(dev::to_bf16(acc));
}

TS_DEVICE float expert_row_dot_fp8_b128(const uint8_t* w_row, const float* w_scale_row, const uint16_t* x, int K,
                                        int lane) {
  float acc = 0.0f;
  for (int c = lane; c < K; c += TS_WARP_SIZE) {
    const float w = e4m3_f(w_row[c]) * w_scale_row[c >> 7];
    acc = fmaf(w, load_bf16(x[c]), acc);
  }
  return ts_warp_sum(acc);
}

// Fused gate_up + SiLU: 4 warps/block -> 4 output rows per block.
// Grid: (div_up(moe_ffn, 4), tokens * top_k), Block: 4 * TS_WARP_SIZE.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) moe_gate_up_silu_kernel(
    const uint16_t* x, int ldx, const void* w_data, const void* w_scales, const float* w_gscales, int format,
    int moe_ffn, int K, const int32_t* topk_ids, uint16_t* act, int tokens, int top_k) {
  const int warp = static_cast<int>(ts_thread_x()) / TS_WARP_SIZE;
  const int lane = static_cast<int>(ts_thread_x()) % TS_WARP_SIZE;
  const int m = static_cast<int>(ts_block_x()) * 4 + warp;
  const int tk = static_cast<int>(ts_block_y());
  if (m >= moe_ffn || tk >= tokens * top_k) return;

  const int t = tk / top_k;
  const int e = topk_ids[tk];
  const uint16_t* xp = x + static_cast<size_t>(t) * ldx;
  const int N = 2 * moe_ffn;

  float g = 0.0f, u = 0.0f;
  if (format == static_cast<int>(Qwen4ExpertFormat::kBF16)) {
    const uint16_t* wb = reinterpret_cast<const uint16_t*>(w_data) + (static_cast<size_t>(e) * N) * K;
    g = expert_row_dot_bf16(wb + static_cast<size_t>(m) * K, xp, K, lane);
    u = expert_row_dot_bf16(wb + static_cast<size_t>(moe_ffn + m) * K, xp, K, lane);
  } else if (format == static_cast<int>(Qwen4ExpertFormat::kNVFP4)) {
    const size_t e_code_off = static_cast<size_t>(e) * N * (K / 2);
    const size_t e_scale_off = static_cast<size_t>(e) * N * (K / 16);
    const uint8_t* wc = reinterpret_cast<const uint8_t*>(w_data) + e_code_off;
    const uint8_t* ws = reinterpret_cast<const uint8_t*>(w_scales) + e_scale_off;
    const float gs = w_gscales[e];
    g = expert_row_dot_nvfp4(wc + static_cast<size_t>(m) * (K / 2), ws + static_cast<size_t>(m) * (K / 16), gs, xp, K,
                             lane);
    u = expert_row_dot_nvfp4(wc + static_cast<size_t>(moe_ffn + m) * (K / 2),
                             ws + static_cast<size_t>(moe_ffn + m) * (K / 16), gs, xp, K, lane);
  } else {
    const int nb = (N + 127) / 128;
    const int kb = (K + 127) / 128;
    const uint8_t* wf = reinterpret_cast<const uint8_t*>(w_data) + (static_cast<size_t>(e) * N) * K;
    const float* ws = reinterpret_cast<const float*>(w_scales) + (static_cast<size_t>(e) * nb) * kb;
    g = expert_row_dot_fp8_b128(wf + static_cast<size_t>(m) * K, ws + static_cast<size_t>(m >> 7) * kb, xp, K, lane);
    u = expert_row_dot_fp8_b128(wf + static_cast<size_t>(moe_ffn + m) * K,
                                ws + static_cast<size_t>((moe_ffn + m) >> 7) * kb, xp, K, lane);
  }
  if (lane == 0) {
    act[static_cast<size_t>(tk) * moe_ffn + m] = static_cast<uint16_t>(dev::to_bf16(dev::silu(g) * u));
  }
}

// Fused MoE down_proj + top_k weighted combine + sigmoid(shared_gate) * shared_out.
// Grid: (div_up(width, 4), tokens), Block: 4 * TS_WARP_SIZE.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) moe_down_combine_kernel(
    const uint16_t* act, const void* w_data, const void* w_scales, const float* w_gscales, int format, int width,
    int moe_ffn, const int32_t* topk_ids, const float* topk_weights, const uint16_t* shared_out, int ld_shared,
    const uint16_t* shared_gate_logit, int ld_sgate, uint16_t* out, int ld_out, int tokens, int top_k) {
  const int warp = static_cast<int>(ts_thread_x()) / TS_WARP_SIZE;
  const int lane = static_cast<int>(ts_thread_x()) % TS_WARP_SIZE;
  const int d = static_cast<int>(ts_block_x()) * 4 + warp;
  const int t = static_cast<int>(ts_block_y());
  if (d >= width || t >= tokens) return;

  float acc = 0.0f;
  for (int k = 0; k < top_k; ++k) {
    const int tk = t * top_k + k;
    const int e = topk_ids[tk];
    const float w_tok = topk_weights[tk];
    const uint16_t* ap = act + static_cast<size_t>(tk) * moe_ffn;
    float val = 0.0f;
    if (format == static_cast<int>(Qwen4ExpertFormat::kBF16)) {
      const uint16_t* wb =
          reinterpret_cast<const uint16_t*>(w_data) + (static_cast<size_t>(e) * width + d) * moe_ffn;
      val = expert_row_dot_bf16(wb, ap, moe_ffn, lane);
    } else if (format == static_cast<int>(Qwen4ExpertFormat::kNVFP4)) {
      const size_t row_idx = static_cast<size_t>(e) * width + d;
      const uint8_t* wc = reinterpret_cast<const uint8_t*>(w_data) + row_idx * (moe_ffn / 2);
      const uint8_t* ws = reinterpret_cast<const uint8_t*>(w_scales) + row_idx * (moe_ffn / 16);
      val = expert_row_dot_nvfp4(wc, ws, w_gscales[e], ap, moe_ffn, lane);
    } else {
      const int nb = (width + 127) / 128;
      const int kb = (moe_ffn + 127) / 128;
      const uint8_t* wf = reinterpret_cast<const uint8_t*>(w_data) + (static_cast<size_t>(e) * width + d) * moe_ffn;
      const float* ws = reinterpret_cast<const float*>(w_scales) + (static_cast<size_t>(e) * nb + (d >> 7)) * kb;
      val = expert_row_dot_fp8_b128(wf, ws, ap, moe_ffn, lane);
    }
    if (lane == 0) acc = fmaf(w_tok, val, acc);
  }
  if (lane == 0) {
    if (shared_out && shared_gate_logit) {
      const float sg = sigmoid_f(load_bf16(shared_gate_logit[static_cast<size_t>(t) * ld_sgate]));
      acc = fmaf(sg, load_bf16(shared_out[static_cast<size_t>(t) * ld_shared + d]), acc);
    }
    out[static_cast<size_t>(t) * ld_out + d] = static_cast<uint16_t>(dev::to_bf16(acc));
  }
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(128) ngram_gather_kernel(const uint8_t* table_data, const float* table_scales,
                                                         int table_dtype, int64_t total_rows, const int64_t* row_ids,
                                                         uint16_t* out, int tokens, int ngram_heads, int head_dim) {
  const int th = static_cast<int>(ts_block_x());
  const int d = static_cast<int>(ts_thread_x());
  if (th >= tokens * ngram_heads || d >= head_dim) return;
  const int64_t row = row_ids[th];
  uint16_t val = 0;
  if (row >= 0 && row < total_rows) {
    const size_t idx = static_cast<size_t>(row) * static_cast<size_t>(head_dim) + static_cast<size_t>(d);
    if (table_dtype == 0) {
      val = reinterpret_cast<const uint16_t*>(table_data)[idx];
    } else if (table_dtype == 1) {
      const float sc = table_scales ? table_scales[row] : 1.0f;
      val = static_cast<uint16_t>(dev::to_bf16(static_cast<float>(reinterpret_cast<const int8_t*>(table_data)[idx]) * sc));
    } else if (table_dtype == 3) {
      const float sc = table_scales ? table_scales[row] : 1.0f;
      const uint8_t b = table_data[static_cast<size_t>(row) * static_cast<size_t>(head_dim >> 1) + static_cast<size_t>(d >> 1)];
      const int q = static_cast<int>((d & 1) ? ((b >> 4) & 0xf) : (b & 0xf)) - 8;
      val = static_cast<uint16_t>(dev::to_bf16(static_cast<float>(q) * sc));
    } else {
      const float sc = table_scales ? table_scales[row] : 1.0f;
      val = static_cast<uint16_t>(dev::to_bf16(e4m3_f(table_data[idx]) * sc));
    }
  }
  out[static_cast<size_t>(th) * static_cast<size_t>(head_dim) + static_cast<size_t>(d)] = val;
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) ngram_hash_tokens_kernel(
    const int32_t* row_seq, const int32_t* row_npast, const int32_t* row_ntok, const int32_t* row_tok0,
    const int32_t* tok_row, const int32_t* input_ids, const int64_t* prev_ctx, const int64_t* multipliers,
    const int64_t* head_vocab_sizes, const int64_t* head_offsets, int64_t eos_token_id, int rows, int tokens,
    int ngram_size, int heads_per_ngram, int max_seqs, int64_t* out_row_ids) {
  const int tid = static_cast<int>(ts_block_x() * ts_block_dim_x() + ts_thread_x());
  if (tid >= tokens) return;
  const int ngram_heads = (ngram_size - 1) * heads_per_ngram;
  int64_t* dst = out_row_ids + static_cast<size_t>(tid) * static_cast<size_t>(ngram_heads);
  const int r = tok_row[tid];
  if (r < 0 || r >= rows) {
    for (int h = 0; h < ngram_heads; ++h) dst[h] = -1;
    return;
  }
  const int seq = row_seq[r];
  const int ntok = row_ntok[r];
  const int tok0 = row_tok0[r];
  if (seq < 0 || seq >= max_seqs || ntok <= 0 || tid < tok0 || tid >= tok0 + ntok) {
    for (int h = 0; h < ngram_heads; ++h) dst[h] = -1;
    return;
  }
  const int npast = row_npast[r];
  const int context_len = ngram_size - 1;
  const int t = tid - tok0;
  const int pos = context_len + t;
  const int64_t* ctx = prev_ctx + static_cast<size_t>(seq) * static_cast<size_t>(context_len);
  auto get_hist = [&](int idx) -> int64_t {
    if (idx < context_len) return (npast == 0) ? eos_token_id : ctx[idx];
    return static_cast<int64_t>(input_ids[tok0 + idx - context_len]);
  };
  int64_t shifted[8];
  shifted[0] = get_hist(pos);
  bool masked = false;
  for (int sh = 1; sh < ngram_size; ++sh) {
    const int64_t prev = (pos >= sh) ? get_hist(pos - sh) : eos_token_id;
    if (prev == eos_token_id) masked = true;
    shifted[sh] = masked ? eos_token_id : prev;
  }
  for (int ngram = 2; ngram <= ngram_size; ++ngram) {
    const int start_h = (ngram - 2) * heads_per_ngram;
    uint64_t mixed = static_cast<uint64_t>(shifted[0] * multipliers[0]);
    for (int p = 1; p < ngram; ++p) {
      mixed ^= static_cast<uint64_t>(shifted[p] * multipliers[p]);
    }
    for (int k = 0; k < heads_per_ngram; ++k) {
      const int h = start_h + k;
      const uint64_t vsize = static_cast<uint64_t>(head_vocab_sizes[h]);
      dst[h] = static_cast<int64_t>(mixed % vsize) + head_offsets[h];
    }
  }
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(64) ngram_update_ctx_kernel(const int32_t* row_seq, const int32_t* row_npast,
                                                            const int32_t* row_ntok, const int32_t* row_tok0,
                                                            const int32_t* input_ids, int64_t* prev_ctx,
                                                            int64_t eos_token_id, int rows, int context_len,
                                                            int max_seqs) {
  const int r = static_cast<int>(ts_block_x() * ts_block_dim_x() + ts_thread_x());
  if (r >= rows) return;
  const int seq = row_seq[r];
  const int ntok = row_ntok[r];
  if (seq < 0 || seq >= max_seqs || ntok <= 0) return;
  const int tok0 = row_tok0[r];
  const int npast = row_npast[r];
  int64_t* ctx = prev_ctx + static_cast<size_t>(seq) * static_cast<size_t>(context_len);
  int64_t old_ctx[8];
  for (int i = 0; i < context_len; ++i) old_ctx[i] = (npast == 0) ? eos_token_id : ctx[i];
  for (int i = 0; i < context_len; ++i) {
    const int idx = ntok + i;
    ctx[i] = (idx < context_len) ? old_ctx[idx] : static_cast<int64_t>(input_ids[tok0 + idx - context_len]);
  }
}

// Fused 1-block n-gram hash + per-seq context update for decode and spec verify (tokens <= 64 && rows <= 64).
// Uses a single block with ts_barrier() so all reads of prev_ctx complete before any context update writes.
TS_GLOBAL void TS_LAUNCH_BOUNDS(64) ngram_hash_and_update_ctx_kernel(
    const int32_t* row_seq, const int32_t* row_npast, const int32_t* row_ntok, const int32_t* row_tok0,
    const int32_t* tok_row, const int32_t* input_ids, int64_t* prev_ctx, const int64_t* multipliers,
    const int64_t* head_vocab_sizes, const int64_t* head_offsets, int64_t eos_token_id, int rows, int tokens,
    int ngram_size, int heads_per_ngram, int max_seqs, int64_t* out_row_ids) {
  const int tid = static_cast<int>(ts_thread_x());
  const int context_len = ngram_size - 1;

  if (tid < tokens) {
    const int ngram_heads = context_len * heads_per_ngram;
    int64_t* dst = out_row_ids + static_cast<size_t>(tid) * static_cast<size_t>(ngram_heads);
    const int r = tok_row[tid];
    bool valid = (r >= 0 && r < rows);
    int seq = -1, ntok = 0, tok0 = 0;
    if (valid) {
      seq = row_seq[r];
      ntok = row_ntok[r];
      tok0 = row_tok0[r];
      if (seq < 0 || seq >= max_seqs || ntok <= 0 || tid < tok0 || tid >= tok0 + ntok) valid = false;
    }
    if (!valid) {
      for (int h = 0; h < ngram_heads; ++h) dst[h] = -1;
    } else {
      const int npast = row_npast[r];
      const int t = tid - tok0;
      const int pos = context_len + t;
      const int64_t* ctx = prev_ctx + static_cast<size_t>(seq) * static_cast<size_t>(context_len);
      auto get_hist = [&](int idx) -> int64_t {
        if (idx < context_len) return (npast == 0) ? eos_token_id : ctx[idx];
        return static_cast<int64_t>(input_ids[tok0 + idx - context_len]);
      };
      int64_t shifted[8];
      shifted[0] = get_hist(pos);
      bool masked = false;
      for (int sh = 1; sh < ngram_size; ++sh) {
        const int64_t prev = (pos >= sh) ? get_hist(pos - sh) : eos_token_id;
        if (prev == eos_token_id) masked = true;
        shifted[sh] = masked ? eos_token_id : prev;
      }
      for (int ngram = 2; ngram <= ngram_size; ++ngram) {
        const int start_h = (ngram - 2) * heads_per_ngram;
        uint64_t mixed = static_cast<uint64_t>(shifted[0] * multipliers[0]);
        for (int p = 1; p < ngram; ++p) {
          mixed ^= static_cast<uint64_t>(shifted[p] * multipliers[p]);
        }
        for (int k = 0; k < heads_per_ngram; ++k) {
          const int h = start_h + k;
          const uint64_t vsize = static_cast<uint64_t>(head_vocab_sizes[h]);
          dst[h] = static_cast<int64_t>(mixed % vsize) + head_offsets[h];
        }
      }
    }
  }

  ts_barrier();

  if (tid < rows) {
    const int seq = row_seq[tid];
    const int ntok = row_ntok[tid];
    if (seq >= 0 && seq < max_seqs && ntok > 0) {
      const int tok0 = row_tok0[tid];
      const int npast = row_npast[tid];
      int64_t* ctx = prev_ctx + static_cast<size_t>(seq) * static_cast<size_t>(context_len);
      int64_t old_ctx[8];
      for (int i = 0; i < context_len; ++i) old_ctx[i] = (npast == 0) ? eos_token_id : ctx[i];
      for (int i = 0; i < context_len; ++i) {
        const int idx = ntok + i;
        ctx[i] = (idx < context_len) ? old_ctx[idx] : static_cast<int64_t>(input_ids[tok0 + idx - context_len]);
      }
    }
  }
}

#if defined(TS_DEVICE_CUDA)
bool is_sm120_device() {
  static int cached = -1;
  if (cached < 0) {
    int dev = 0, maj = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
      cached = (maj >= 12) ? 1 : 0;
    } else {
      cached = 0;
    }
  }
  return cached == 1;
}
#endif

}  // namespace qwen4_detail

Status qwen4_hc_expand(backend::Stream& stream, const uint16_t* x, int ldx, uint16_t* hyper, int tokens, int hc_count,
                       int width) {
  if (tokens <= 0 || hc_count <= 0 || width <= 0) return Status::ok();
  const unsigned bx = static_cast<unsigned>(backend::div_up(width, 256));
  return TS_LAUNCH(qwen4_detail::hc_expand_kernel, dim3(bx, static_cast<unsigned>(tokens)), dim3(256), 0, stream, x,
                   ldx, hyper, tokens, hc_count, width);
}

Status qwen4_grouped_rmsnorm(backend::Stream& stream, const uint16_t* x, const uint16_t* gain, uint16_t* out,
                             int tokens, int groups, int group_size, float eps, float gain_bias) {
  if (tokens <= 0 || groups <= 0 || group_size <= 0) return Status::ok();
#if defined(TS_DEVICE_CUDA)
  if (group_size == 2048 &&
      ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(gain) | reinterpret_cast<uintptr_t>(out)) &
       15u) == 0u) {
    return TS_LAUNCH(qwen4_detail::grouped_rmsnorm_vec8_cuda_kernel,
                     dim3(static_cast<unsigned>(groups), static_cast<unsigned>(tokens)), dim3(128), 0, stream, x, gain,
                     out, tokens, groups, group_size, eps, gain_bias);
  }
#endif
  return TS_LAUNCH(qwen4_detail::grouped_rmsnorm_kernel,
                   dim3(static_cast<unsigned>(groups), static_cast<unsigned>(tokens)), dim3(256), 0, stream, x, gain,
                   out, tokens, groups, group_size, eps, gain_bias);
}

Status qwen4_silu_scale_inplace(backend::Stream& stream, uint16_t* x, int count, float scale) {
  if (count <= 0) return Status::ok();
  const unsigned bx = static_cast<unsigned>(backend::div_up(count, 256));
  return TS_LAUNCH(qwen4_detail::silu_scale_inplace_kernel, dim3(bx), dim3(256), 0, stream, x, count, scale);
}

Status qwen4_hc_mix_streams(backend::Stream& stream, const uint16_t* h_norm, const uint16_t* up_logits, uint16_t* out,
                            int ld_out, int tokens, int hc_count, int width) {
  if (tokens <= 0 || hc_count <= 0 || width <= 0) return Status::ok();
  const unsigned bx = static_cast<unsigned>(backend::div_up(width / 2, 256));
  return TS_LAUNCH(qwen4_detail::hc_mix_streams_kernel, dim3(bx, static_cast<unsigned>(tokens)), dim3(256), 0, stream,
                   h_norm, up_logits, out, ld_out, tokens, hc_count, width);
}

Status qwen4_hc_inject(backend::Stream& stream, uint16_t* hyper, const uint16_t* sub_out, int ld_sub,
                       const uint16_t* inject_logits, int ld_inj, int tokens, int hc_count, int width) {
  if (tokens <= 0 || hc_count <= 0 || width <= 0) return Status::ok();
  const unsigned bx = static_cast<unsigned>(backend::div_up(width / 2, 256));
  return TS_LAUNCH(qwen4_detail::hc_inject_kernel, dim3(bx, static_cast<unsigned>(tokens)), dim3(256), 0, stream, hyper,
                   sub_out, ld_sub, inject_logits, ld_inj, tokens, hc_count, width);
}

Status qwen4_hc_silu_up_mix(backend::Stream& stream, const uint16_t* h_norm, const uint16_t* hc_down, int ld_down,
                            const uint16_t* up_w, uint16_t* out, int ld_out, int tokens, int hc_count, int width,
                            int hc_lowrank) {
  if (tokens <= 0 || hc_count <= 0 || width <= 0 || hc_lowrank <= 0) return Status::ok();
  if (hc_lowrank > 512)
    return unimplemented("qwen4_hc_silu_up_mix: hc_lowrank %d > 512", hc_lowrank);
  constexpr int kWarps = 256 / TS_WARP_SIZE;
  const unsigned bx = static_cast<unsigned>(backend::div_up(width, kWarps));
  return TS_LAUNCH(qwen4_detail::hc_silu_up_mix_kernel, dim3(bx, static_cast<unsigned>(tokens)), dim3(256), 0, stream,
                   h_norm, hc_down, ld_down, up_w, out, ld_out, tokens, hc_count, width, hc_lowrank);
}

Status qwen4_hc_inject_rmsnorm(backend::Stream& stream, uint16_t* hyper, const uint16_t* sub_out, int ld_sub,
                               const uint16_t* inject_logits, int ld_inj, const uint16_t* next_gain,
                               uint16_t* hc_norm_out, int tokens, int hc_count, int width, float eps, float gain_bias) {
  if (tokens <= 0 || hc_count <= 0 || width <= 0) return Status::ok();
  return TS_LAUNCH(qwen4_detail::hc_inject_rmsnorm_kernel,
                   dim3(static_cast<unsigned>(hc_count), static_cast<unsigned>(tokens)), dim3(256), 0, stream, hyper,
                   sub_out, ld_sub, inject_logits, ld_inj, next_gain, hc_norm_out, tokens, hc_count, width, eps,
                   gain_bias);
}

Status qwen4_ple_gate(backend::Stream& stream, const uint16_t* key_normed, const uint16_t* query_normed,
                      const uint16_t* value, int ld_val, uint16_t* gv_out, int tokens, int hc_count, int width) {
  if (tokens <= 0 || hc_count <= 0 || width <= 0) return Status::ok();
  return TS_LAUNCH(qwen4_detail::ple_gate_kernel, dim3(static_cast<unsigned>(hc_count), static_cast<unsigned>(tokens)),
                   dim3(256), 0, stream, key_normed, query_normed, value, ld_val, gv_out, tokens, hc_count, width);
}

Status qwen4_hc_add_broadcast(backend::Stream& stream, uint16_t* hyper, const uint16_t* x, int ldx, int tokens,
                              int hc_count, int width) {
  if (tokens <= 0 || hc_count <= 0 || width <= 0) return Status::ok();
  const unsigned bx = static_cast<unsigned>(backend::div_up(width, 256));
  return TS_LAUNCH(qwen4_detail::hc_add_broadcast_kernel, dim3(bx, static_cast<unsigned>(tokens)), dim3(256), 0, stream,
                   hyper, x, ldx, tokens, hc_count, width);
}

Status qwen4_gather_bf16_rows(backend::Stream& stream, const uint16_t* src, const int32_t* row_indices, uint16_t* dst,
                              int rows, int row_width, int max_src_rows) {
  if (rows <= 0 || row_width <= 0) return Status::ok();
  const unsigned bx = static_cast<unsigned>(backend::div_up(row_width, 256));
  return TS_LAUNCH(qwen4_detail::gather_bf16_rows_kernel, dim3(bx, static_cast<unsigned>(rows)), dim3(256), 0, stream,
                   src, row_indices, dst, rows, row_width, max_src_rows);
}

Status qwen4_restore_ple_state(backend::Stream& stream, void* fixed_data, size_t fixed_stride, const void* save_steps,
                               size_t save_step_stride, size_t ple_state_offset, size_t ple_state_bytes,
                               int save_max_steps, int seq, int row_idx, int m_accepted) {
  if (!fixed_data || !save_steps || ple_state_bytes == 0 || m_accepted - 1 >= save_max_steps || m_accepted < 1)
    return Status::ok();
  uint32_t* dst = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(fixed_data) +
                                              static_cast<size_t>(seq) * fixed_stride + ple_state_offset);
  const uint32_t* src = reinterpret_cast<const uint32_t*>(
      static_cast<const uint8_t*>(save_steps) +
      (static_cast<size_t>(row_idx) * static_cast<size_t>(save_max_steps) + static_cast<size_t>(m_accepted - 1)) *
          save_step_stride +
      ple_state_offset);
  const size_t count = ple_state_bytes / 4;
  return TS_LAUNCH(qwen4_detail::copy_u32_kernel, dim3(static_cast<unsigned>(backend::div_up<size_t>(count, 256))),
                   dim3(256), 0, stream, dst, src, count);
}

Status qwen4_ple_dilated_conv_add(backend::Stream& stream, const uint16_t* gv_normed, const uint16_t* gv,
                                  const uint16_t* conv_weight, void* fixed_data, size_t fixed_stride,
                                  size_t ple_state_offset, uint16_t* hyper, const StepView& step, const SeqView& seqs,
                                  int channels, int kernel_size, int dilation, void* save_steps,
                                  size_t save_step_stride, int save_max_steps) {
  if (step.rows <= 0 || channels <= 0) return Status::ok();
  const unsigned bx = static_cast<unsigned>(backend::div_up(channels, 256));
  return TS_LAUNCH(qwen4_detail::ple_dilated_conv_add_kernel, dim3(bx, static_cast<unsigned>(step.rows)), dim3(256), 0,
                   stream, gv_normed, gv, conv_weight, static_cast<uint8_t*>(fixed_data), fixed_stride,
                   ple_state_offset, hyper, step.row_seq, step.row_ntok, step.row_tok0, seqs.max_seqs, step.rows,
                   channels, kernel_size, dilation, static_cast<uint8_t*>(save_steps), save_step_stride,
                   save_max_steps);
}

Status qwen4_moe_topk(backend::Stream& stream, const uint16_t* router_logits, int ld_logits, int32_t* topk_ids,
                      float* topk_weights, int tokens, int num_experts, int top_k, bool norm_topk_prob) {
  if (tokens <= 0 || num_experts <= 0 || top_k <= 0) return Status::ok();
  if (num_experts > 512 || top_k > 16)
    return unimplemented("qwen4_moe_topk: num_experts=%d top_k=%d exceeds limits (512, 16)", num_experts, top_k);
  return TS_LAUNCH(qwen4_detail::moe_topk_kernel, dim3(static_cast<unsigned>(tokens)), dim3(256), 0, stream,
                   router_logits, ld_logits, topk_ids, topk_weights, tokens, num_experts, top_k,
                   norm_topk_prob ? 1 : 0);
}

Status qwen4_moe_gate_up_silu(backend::Stream& stream, const uint16_t* x, int ldx, const Qwen4ExpertsDesc& w_gate_up,
                              const int32_t* topk_ids, uint16_t* act, int tokens, int top_k,
                              const Qwen4MoeScratch* scratch) {
  if (tokens <= 0 || top_k <= 0) return Status::ok();
  const int moe_ffn = w_gate_up.n / 2;
  if (w_gate_up.format == Qwen4ExpertFormat::kNVFP4) {
    if (tokens > 16 && scratch && scratch->expert_offsets && scratch->expert_tks && w_gate_up.num_experts <= 512 &&
        (w_gate_up.k % 32) == 0) {
      TS_RETURN_IF_ERROR(TS_LAUNCH(qwen4_detail::moe_group_tokens_kernel, dim3(1), dim3(256), 0, stream, topk_ids,
                                   tokens * top_k, w_gate_up.num_experts, scratch->expert_offsets,
                                   scratch->expert_tks));
      const unsigned bx = static_cast<unsigned>(backend::div_up(moe_ffn, 64));
#if defined(TS_DEVICE_CUDA) && defined(TS_CUDA_HAVE_SM120A)
      const bool fp4_aligned =
          ((reinterpret_cast<uintptr_t>(x) | (static_cast<uintptr_t>(ldx) * 2u) |
            reinterpret_cast<uintptr_t>(w_gate_up.data)) &
           15u) == 0u &&
          (reinterpret_cast<uintptr_t>(w_gate_up.scales) & 7u) == 0u;
      if ((w_gate_up.k % 128) == 0 && fp4_aligned && qwen4_detail::is_sm120_device()) {
        const size_t fp4_bytes =
            (static_cast<size_t>(tokens) * static_cast<size_t>(w_gate_up.k >> 1) + 255u) & ~size_t(255);
        const size_t sc_bytes = static_cast<size_t>(tokens) * static_cast<size_t>(w_gate_up.k >> 4);
        uint8_t* act_scratch = qwen4_detail::get_q4_fp4_act_scratch();
        if (act_scratch && fp4_bytes + sc_bytes <= qwen4_detail::Q4Fp4ActScratch::kCapBytes) {
          uint8_t* x_fp4 = act_scratch;
          uint8_t* x_sc = act_scratch + fp4_bytes;
          const size_t q_blocks = static_cast<size_t>(tokens) * static_cast<size_t>(w_gate_up.k >> 4);
          TS_RETURN_IF_ERROR(TS_LAUNCH(qwen4_detail::q4_quant_bf16_to_nvfp4_kernel,
                                       dim3(static_cast<unsigned>(backend::div_up<size_t>(q_blocks, 256u))), dim3(256),
                                       0, stream, x, ldx, tokens, w_gate_up.k, x_fp4, x_sc));
          const unsigned bx_fp4 = static_cast<unsigned>(backend::div_up(moe_ffn, 64));
          return TS_LAUNCH(qwen4_detail::moe_gate_up_silu_grouped_fp4mma_kernel,
                           dim3(bx_fp4, static_cast<unsigned>(w_gate_up.num_experts)), dim3(128), 0, stream, x_fp4,
                           x_sc, static_cast<const uint8_t*>(w_gate_up.data),
                           static_cast<const uint8_t*>(w_gate_up.scales), w_gate_up.global_scales, moe_ffn, w_gate_up.k,
                           top_k, scratch->expert_offsets, scratch->expert_tks, act);
        }
      }
#endif
      return TS_LAUNCH(qwen4_detail::moe_gate_up_silu_grouped_wmma_nvfp4_kernel,
                       dim3(bx, static_cast<unsigned>(w_gate_up.num_experts)), dim3(128), 0, stream, x, ldx,
                       static_cast<const uint8_t*>(w_gate_up.data), static_cast<const uint8_t*>(w_gate_up.scales),
                       w_gate_up.global_scales, moe_ffn, w_gate_up.k, top_k, scratch->expert_offsets,
                       scratch->expert_tks, act);
    }
    if (w_gate_up.k <= 4096) {
#if defined(TS_DEVICE_CUDA) && defined(TS_CUDA_HAVE_SM120A)
      if ((w_gate_up.k & 15) == 0 && (ldx & 7) == 0 && (reinterpret_cast<uintptr_t>(x) & 15u) == 0u &&
          (reinterpret_cast<uintptr_t>(w_gate_up.data) & 7u) == 0u && qwen4_detail::is_sm120_device()) {
        const unsigned bx = static_cast<unsigned>(backend::div_up(moe_ffn, 4));
        const unsigned by = static_cast<unsigned>(tokens * top_k);
        return TS_LAUNCH(qwen4_detail::moe_gate_up_silu_nvfp4_decode_cuda_kernel, dim3(bx, by), dim3(128), 0, stream, x,
                         ldx, static_cast<const uint8_t*>(w_gate_up.data),
                         static_cast<const uint8_t*>(w_gate_up.scales), w_gate_up.global_scales, moe_ffn, w_gate_up.k,
                         topk_ids, act, tokens, top_k);
      }
#endif
      const unsigned bx = static_cast<unsigned>(backend::div_up(moe_ffn, 8));
      const unsigned by = static_cast<unsigned>(tokens * top_k);
      const unsigned bdim = static_cast<unsigned>(8 * TS_WARP_SIZE);
      return TS_LAUNCH(qwen4_detail::moe_gate_up_silu_nvfp4_decode_kernel, dim3(bx, by), dim3(bdim), 0, stream, x, ldx,
                       static_cast<const uint8_t*>(w_gate_up.data), static_cast<const uint8_t*>(w_gate_up.scales),
                       w_gate_up.global_scales, moe_ffn, w_gate_up.k, topk_ids, act, tokens, top_k);
    }
  }
  const unsigned bx = static_cast<unsigned>(backend::div_up(moe_ffn, 4));
  const unsigned by = static_cast<unsigned>(tokens * top_k);
  const unsigned bdim = static_cast<unsigned>(4 * TS_WARP_SIZE);
  return TS_LAUNCH(qwen4_detail::moe_gate_up_silu_kernel, dim3(bx, by), dim3(bdim), 0, stream, x, ldx, w_gate_up.data,
                   w_gate_up.scales, w_gate_up.global_scales, static_cast<int>(w_gate_up.format), moe_ffn, w_gate_up.k,
                   topk_ids, act, tokens, top_k);
}

Status qwen4_moe_down_combine(backend::Stream& stream, const uint16_t* act, const Qwen4ExpertsDesc& w_down,
                              const int32_t* topk_ids, const float* topk_weights, const uint16_t* shared_out,
                              int ld_shared, const uint16_t* shared_gate_logit, int ld_sgate, uint16_t* out,
                              int ld_out, int tokens, int top_k, const Qwen4MoeScratch* scratch) {
  if (tokens <= 0 || top_k <= 0) return Status::ok();
  if (w_down.format == Qwen4ExpertFormat::kNVFP4) {
    if (tokens > 16 && scratch && scratch->expert_offsets && scratch->expert_tks && scratch->down_accum &&
        w_down.num_experts <= 512 && (w_down.k % 32) == 0) {
      const int total_f = tokens * w_down.n;
      TS_RETURN_IF_ERROR(TS_LAUNCH(qwen4_detail::moe_zero_f32_kernel,
                                   dim3(static_cast<unsigned>(backend::div_up(total_f, 256))), dim3(256), 0, stream,
                                   scratch->down_accum, total_f));
      const unsigned bx = static_cast<unsigned>(backend::div_up(w_down.n, 64));
      bool ran_fp4mma = false;
#if defined(TS_DEVICE_CUDA) && defined(TS_CUDA_HAVE_SM120A)
      const bool fp4_aligned =
          ((reinterpret_cast<uintptr_t>(act) | reinterpret_cast<uintptr_t>(w_down.data)) & 15u) == 0u &&
          (reinterpret_cast<uintptr_t>(w_down.scales) & 7u) == 0u;
      if ((w_down.k % 128) == 0 && fp4_aligned && qwen4_detail::is_sm120_device()) {
        const int act_rows = tokens * top_k;
        const size_t fp4_bytes =
            (static_cast<size_t>(act_rows) * static_cast<size_t>(w_down.k >> 1) + 255u) & ~size_t(255);
        const size_t sc_bytes = static_cast<size_t>(act_rows) * static_cast<size_t>(w_down.k >> 4);
        uint8_t* act_scratch = qwen4_detail::get_q4_fp4_act_scratch();
        if (act_scratch && fp4_bytes + sc_bytes <= qwen4_detail::Q4Fp4ActScratch::kCapBytes) {
          uint8_t* act_fp4 = act_scratch;
          uint8_t* act_sc = act_scratch + fp4_bytes;
          const size_t q_blocks = static_cast<size_t>(act_rows) * static_cast<size_t>(w_down.k >> 4);
          TS_RETURN_IF_ERROR(TS_LAUNCH(qwen4_detail::q4_quant_bf16_to_nvfp4_kernel,
                                       dim3(static_cast<unsigned>(backend::div_up<size_t>(q_blocks, 256u))), dim3(256),
                                       0, stream, act, w_down.k, act_rows, w_down.k, act_fp4, act_sc));
          const unsigned bx_fp4 = static_cast<unsigned>(backend::div_up(w_down.n, 128));
          TS_RETURN_IF_ERROR(TS_LAUNCH(qwen4_detail::moe_down_grouped_fp4mma_kernel,
                                       dim3(bx_fp4, static_cast<unsigned>(w_down.num_experts)), dim3(256), 0, stream,
                                       act_fp4, act_sc, static_cast<const uint8_t*>(w_down.data),
                                       static_cast<const uint8_t*>(w_down.scales), w_down.global_scales, w_down.n,
                                       w_down.k, top_k, topk_weights, scratch->expert_offsets, scratch->expert_tks,
                                       scratch->down_accum));
          ran_fp4mma = true;
        }
      }
#endif
      if (!ran_fp4mma) {
        TS_RETURN_IF_ERROR(TS_LAUNCH(qwen4_detail::moe_down_grouped_wmma_nvfp4_kernel,
                                     dim3(bx, static_cast<unsigned>(w_down.num_experts)), dim3(128), 0, stream, act,
                                     static_cast<const uint8_t*>(w_down.data),
                                     static_cast<const uint8_t*>(w_down.scales), w_down.global_scales, w_down.n,
                                     w_down.k, top_k, topk_weights, scratch->expert_offsets, scratch->expert_tks,
                                     scratch->down_accum));
      }
      return TS_LAUNCH(qwen4_detail::moe_finalize_shared_kernel,
                       dim3(static_cast<unsigned>(backend::div_up(w_down.n, 256)), static_cast<unsigned>(tokens)),
                       dim3(256), 0, stream, scratch->down_accum, shared_out, ld_shared, shared_gate_logit, ld_sgate,
                       out, ld_out, tokens, w_down.n);
    }
    if (w_down.k <= 1024) {
#if defined(TS_DEVICE_CUDA) && defined(TS_CUDA_HAVE_SM120A)
      if (top_k * w_down.k <= 4096 && (w_down.k & 15) == 0 && (reinterpret_cast<uintptr_t>(act) & 15u) == 0u &&
          (reinterpret_cast<uintptr_t>(w_down.data) & 7u) == 0u && qwen4_detail::is_sm120_device()) {
        const unsigned bx = static_cast<unsigned>(backend::div_up(w_down.n, 2));
        const unsigned by = static_cast<unsigned>(tokens);
        return TS_LAUNCH(qwen4_detail::moe_down_combine_nvfp4_decode_cuda_kernel, dim3(bx, by), dim3(64), 0, stream,
                         act, static_cast<const uint8_t*>(w_down.data), static_cast<const uint8_t*>(w_down.scales),
                         w_down.global_scales, w_down.n, w_down.k, topk_ids, topk_weights, shared_out, ld_shared,
                         shared_gate_logit, ld_sgate, out, ld_out, tokens, top_k);
      }
#endif
      const unsigned bx = static_cast<unsigned>(backend::div_up(w_down.n, 8));
      const unsigned by = static_cast<unsigned>(tokens);
      const unsigned bdim = static_cast<unsigned>(8 * TS_WARP_SIZE);
      return TS_LAUNCH(qwen4_detail::moe_down_combine_nvfp4_decode_kernel, dim3(bx, by), dim3(bdim), 0, stream, act,
                       static_cast<const uint8_t*>(w_down.data), static_cast<const uint8_t*>(w_down.scales),
                       w_down.global_scales, w_down.n, w_down.k, topk_ids, topk_weights, shared_out, ld_shared,
                       shared_gate_logit, ld_sgate, out, ld_out, tokens, top_k);
    }
  }
  const unsigned bx = static_cast<unsigned>(backend::div_up(w_down.n, 4));
  const unsigned by = static_cast<unsigned>(tokens);
  const unsigned bdim = static_cast<unsigned>(4 * TS_WARP_SIZE);
  return TS_LAUNCH(qwen4_detail::moe_down_combine_kernel, dim3(bx, by), dim3(bdim), 0, stream, act, w_down.data,
                   w_down.scales, w_down.global_scales, static_cast<int>(w_down.format), w_down.n, w_down.k, topk_ids,
                   topk_weights, shared_out, ld_shared, shared_gate_logit, ld_sgate, out, ld_out, tokens, top_k);
}

Status qwen4_ngram_gather(backend::Stream& stream, const void* table_data, const float* table_scales, int table_dtype,
                          int64_t total_rows, const int64_t* row_ids, uint16_t* out, int tokens, int ngram_heads,
                          int head_dim) {
  if (tokens <= 0 || ngram_heads <= 0 || head_dim <= 0) return Status::ok();
  if (head_dim > 128) return unimplemented("qwen4_ngram_gather: head_dim %d > 128", head_dim);
  return TS_LAUNCH(qwen4_detail::ngram_gather_kernel, dim3(static_cast<unsigned>(tokens * ngram_heads)),
                   dim3(static_cast<unsigned>(head_dim)), 0, stream, static_cast<const uint8_t*>(table_data),
                   table_scales, table_dtype, total_rows, row_ids, out, tokens, ngram_heads, head_dim);
}

Status qwen4_ngram_hash(backend::Stream& stream, const StepView& step, int64_t* prev_ctx, const int64_t* multipliers,
                        const int64_t* head_vocab_sizes, const int64_t* head_offsets, int64_t eos_token_id,
                        int ngram_size, int heads_per_ngram, int max_seqs, int64_t* out_row_ids) {
  if (step.tokens <= 0 || step.rows <= 0 || ngram_size < 2 || ngram_size > 8 || heads_per_ngram <= 0)
    return Status::ok();
  if (step.tokens <= 64 && step.rows <= 64) {
    return TS_LAUNCH(qwen4_detail::ngram_hash_and_update_ctx_kernel, dim3(1), dim3(64), 0, stream, step.row_seq,
                     step.row_npast, step.row_ntok, step.row_tok0, step.tok_row, step.input_ids, prev_ctx, multipliers,
                     head_vocab_sizes, head_offsets, eos_token_id, step.rows, step.tokens, ngram_size, heads_per_ngram,
                     max_seqs, out_row_ids);
  }
  TS_RETURN_IF_ERROR(TS_LAUNCH(qwen4_detail::ngram_hash_tokens_kernel,
                               dim3(static_cast<unsigned>(backend::div_up(step.tokens, 256))), dim3(256), 0, stream,
                               step.row_seq, step.row_npast, step.row_ntok, step.row_tok0, step.tok_row,
                               step.input_ids, prev_ctx, multipliers, head_vocab_sizes, head_offsets, eos_token_id,
                               step.rows, step.tokens, ngram_size, heads_per_ngram, max_seqs, out_row_ids));
  return TS_LAUNCH(qwen4_detail::ngram_update_ctx_kernel,
                   dim3(static_cast<unsigned>(backend::div_up(step.rows, 64))), dim3(64), 0, stream, step.row_seq,
                   step.row_npast, step.row_ntok, step.row_tok0, step.input_ids, prev_ctx, eos_token_id, step.rows,
                   ngram_size - 1, max_seqs);
}

}  // namespace blocks
}  // namespace ts
