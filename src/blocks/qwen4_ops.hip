// Clean-room CUDA/HIP kernels for Qwen4 MoE (Qwen4-35B-A3B).
#include "blocks/qwen4_ops.h"

#include <cmath>
#include <cstring>

#include "blocks/block_device.h"
#include "blocks/decode_copies.h"
#include "blocks/qwen4_router_device.h"
#include "blocks/wmma_f16.h"
#include "core/log.h"
#if defined(TS_DEVICE_CUDA)
#include <atomic>
#include <mutex>
#else
#include "blocks/fp8.h"
#endif

namespace ts {
namespace blocks {
namespace qwen4_detail {

TS_DEVICE float load_bf16(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }

TS_DEVICE float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }

#if defined(TS_DEVICE_CUDA)
TS_DEVICE float fast_sigmoid_cuda(float x) { return __fdividef(1.0f, 1.0f + __expf(-x)); }
TS_DEVICE float fast_silu_cuda(float x) { return x * __fdividef(1.0f, 1.0f + __expf(-x)); }
#endif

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

#if defined(TS_DEVICE_CUDA)
// Vectorized 128-bit CUDA hc_mix_streams: 8 BF16 elements per thread, hardware __expf/__fdividef.
// Grid: (div_up(width / 8, 256), tokens), Block: 256.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) hc_mix_streams_vec8_cuda_kernel(
    const uint16_t* h_norm, const uint16_t* up_logits, uint16_t* out, int ld_out, int tokens, int hc_count, int width) {
  const int d8 = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  const int t = static_cast<int>(ts_block_y());
  const int w8 = width >> 3;
  if (d8 >= w8 || t >= tokens) return;

  const size_t base8 = (static_cast<size_t>(t) * (static_cast<size_t>(hc_count) * width)) >> 3;
  const uint4* h4 = reinterpret_cast<const uint4*>(h_norm) + base8 + d8;
  const uint4* u4 = reinterpret_cast<const uint4*>(up_logits) + base8 + d8;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  if (hc_count == 4) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint4 uv = __ldcs(u4 + static_cast<size_t>(c) * w8);
      const uint4 hv = __ldcs(h4 + static_cast<size_t>(c) * w8);
      acc[0] = fmaf(fast_sigmoid_cuda(__uint_as_float(uv.x << 16)), __uint_as_float(hv.x << 16), acc[0]);
      acc[1] = fmaf(fast_sigmoid_cuda(__uint_as_float(uv.x & 0xffff0000u)), __uint_as_float(hv.x & 0xffff0000u), acc[1]);
      acc[2] = fmaf(fast_sigmoid_cuda(__uint_as_float(uv.y << 16)), __uint_as_float(hv.y << 16), acc[2]);
      acc[3] = fmaf(fast_sigmoid_cuda(__uint_as_float(uv.y & 0xffff0000u)), __uint_as_float(hv.y & 0xffff0000u), acc[3]);
      acc[4] = fmaf(fast_sigmoid_cuda(__uint_as_float(uv.z << 16)), __uint_as_float(hv.z << 16), acc[4]);
      acc[5] = fmaf(fast_sigmoid_cuda(__uint_as_float(uv.z & 0xffff0000u)), __uint_as_float(hv.z & 0xffff0000u), acc[5]);
      acc[6] = fmaf(fast_sigmoid_cuda(__uint_as_float(uv.w << 16)), __uint_as_float(hv.w << 16), acc[6]);
      acc[7] = fmaf(fast_sigmoid_cuda(__uint_as_float(uv.w & 0xffff0000u)), __uint_as_float(hv.w & 0xffff0000u), acc[7]);
    }
  } else {
    for (int c = 0; c < hc_count; ++c) {
      const uint4 uv = __ldcs(u4 + static_cast<size_t>(c) * w8);
      const uint4 hv = __ldcs(h4 + static_cast<size_t>(c) * w8);
      acc[0] = fmaf(fast_sigmoid_cuda(__uint_as_float(uv.x << 16)), __uint_as_float(hv.x << 16), acc[0]);
      acc[1] = fmaf(fast_sigmoid_cuda(__uint_as_float(uv.x & 0xffff0000u)), __uint_as_float(hv.x & 0xffff0000u), acc[1]);
      acc[2] = fmaf(fast_sigmoid_cuda(__uint_as_float(uv.y << 16)), __uint_as_float(hv.y << 16), acc[2]);
      acc[3] = fmaf(fast_sigmoid_cuda(__uint_as_float(uv.y & 0xffff0000u)), __uint_as_float(hv.y & 0xffff0000u), acc[3]);
      acc[4] = fmaf(fast_sigmoid_cuda(__uint_as_float(uv.z << 16)), __uint_as_float(hv.z << 16), acc[4]);
      acc[5] = fmaf(fast_sigmoid_cuda(__uint_as_float(uv.z & 0xffff0000u)), __uint_as_float(hv.z & 0xffff0000u), acc[5]);
      acc[6] = fmaf(fast_sigmoid_cuda(__uint_as_float(uv.w << 16)), __uint_as_float(hv.w << 16), acc[6]);
      acc[7] = fmaf(fast_sigmoid_cuda(__uint_as_float(uv.w & 0xffff0000u)), __uint_as_float(hv.w & 0xffff0000u), acc[7]);
    }
  }

  const float inv_c = 1.0f / static_cast<float>(hc_count);
  uint4 ov;
  ov.x = pack_bf16x2(acc[0] * inv_c, acc[1] * inv_c);
  ov.y = pack_bf16x2(acc[2] * inv_c, acc[3] * inv_c);
  ov.z = pack_bf16x2(acc[4] * inv_c, acc[5] * inv_c);
  ov.w = pack_bf16x2(acc[6] * inv_c, acc[7] * inv_c);
  reinterpret_cast<uint4*>(out + static_cast<size_t>(t) * ld_out)[d8] = ov;
}
#endif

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

// Exact E4M3FN x4 -> 2x FP16x2 scaled by 2^-8 (caller multiplies sum by 256.0f).
TS_DEVICE void hc_e4m3x4_to_h2(uint32_t u, ts_half2_v* h0, ts_half2_v* h1) {
#if defined(__HIP_DEVICE_COMPILE__)
  const uint32_t p0 = __builtin_amdgcn_perm(0u, u, 0x0c010c00u);
  const uint32_t p1 = __builtin_amdgcn_perm(0u, u, 0x0c030c02u);
  const uint32_t lo = ((p0 & 0x007f007fu) << 7) | ((p0 & 0x00800080u) << 8);
  const uint32_t hi = ((p1 & 0x007f007fu) << 7) | ((p1 & 0x00800080u) << 8);
#else
  const uint32_t lo = ((u & 0x7fu) << 7) | ((u & 0x80u) << 8) | ((u & 0x7f00u) << 15) | ((u & 0x8000u) << 16);
  const uint32_t hi = ((u & 0x7f0000u) >> 9) | ((u & 0x800000u) >> 8) | ((u & 0x7f000000u) >> 1) | (u & 0x80000000u);
#endif
  *h0 = ts_bit_cast<ts_half2_v>(lo);
  *h1 = ts_bit_cast<ts_half2_v>(hi);
}

struct HcFp8Segs {
  int num = 0;
  int row_begin[kMaxScaleSegments] = {};
  int row_end[kMaxScaleSegments] = {};
  int row_step[kMaxScaleSegments] = {};
  float scale[kMaxScaleSegments] = {};
};

TS_DEVICE float hc_fp8_seg_scale(const HcFp8Segs& s, int row) {
  for (int i = 0; i < s.num; ++i) {
    if (row >= s.row_begin[i] && row < s.row_end[i] && ((row - s.row_begin[i]) % s.row_step[i]) == 0) {
      return s.scale[i];
    }
  }
  return 1.0f;
}

#if defined(TS_DEVICE_HIP)
template <int Lane>
TS_DEVICE float hc_quad_scale(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
  constexpr int pattern = 0x55 * Lane;
  return ts_bit_cast<float>(__builtin_amdgcn_mov_dpp(ts_bit_cast<uint32_t>(v), pattern, 15, 15, false));
#else
  return ts_shfl(v, (static_cast<int>(ts_thread_x()) & 28) + Lane);
#endif
}

// One 16-lane group per output. Reuse the same two packed activation vectors across all four streams.
template <bool Rotate, bool Broadcast = false>
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) hc_mix_packed_kernel(const uint16_t* h_norm, const uint16_t* packed,
    const uint8_t* up_w, const float* row_scale, HcFp8Segs seg, uint16_t* out) {
  const int tid = static_cast<int>(ts_thread_x());
  const int slane = tid & 15;
  const int d = static_cast<int>(ts_block_x()) * 16 + (tid >> 4);
  // In each four-lane group, read one scale per lane in the rotated stream order.
  float local_scale = 0.0f;
  if constexpr (Broadcast) {
    static_assert(Rotate && TS_WARP_SIZE == 32);
    const int c = ((slane & 3) + static_cast<int>(ts_block_x())) & 3;
    local_scale = row_scale[c * 2048 + d];
  }
  const auto* xp = reinterpret_cast<const dev::u32x4*>(packed);
  const dev::u32x4 x0 = xp[2 * slane], x1 = xp[2 * slane + 1];
  float scales[4];
  if constexpr (Broadcast) {
#if defined(__HIP_DEVICE_COMPILE__)
    __asm__ volatile("" ::: "memory");
#endif
    scales[0] = hc_quad_scale<0>(local_scale);
    scales[1] = hc_quad_scale<1>(local_scale);
    scales[2] = hc_quad_scale<2>(local_scale);
    scales[3] = hc_quad_scale<3>(local_scale);
  }
  float acc = 0.0f;
  float gates[4];
  auto mix_stream = [&](int p) {
    const int c = Rotate ? ((p + static_cast<int>(ts_block_x())) & 3) : p;
    const int row = c * 2048 + d;
    const float sc = 256.0f * (Broadcast ? scales[p] : (row_scale ? row_scale[row] : hc_fp8_seg_scale(seg, row)));
    const dev::u32x4 wv = ts_nt_load(reinterpret_cast<const dev::u32x4*>(up_w) + row * 16 + slane);
    ts_half2_v wh[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) hc_e4m3x4_to_h2(wv[i], &wh[2 * i], &wh[2 * i + 1]);
    float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      d0 = ts_fdot2(ts_bit_cast<ts_half2_v>(x0[i]), wh[i], d0);
      d1 = ts_fdot2(ts_bit_cast<ts_half2_v>(x1[i]), wh[4 + i], d1);
    }
    float v = d0 + d1;
    v += ts_shfl_xor(v, 8);
    v += ts_shfl_xor(v, 4);
    v += ts_shfl_xor(v, 2);
    v += ts_shfl_xor(v, 1);
    if (slane == 0) {
      const float up_val = load_bf16(static_cast<uint16_t>(dev::to_bf16(v * sc)));
      if constexpr (Rotate) {
        gates[p] = sigmoid_f(up_val);
      } else {
        const float hn = load_bf16(h_norm[row]);
        acc = fmaf(sigmoid_f(up_val), hn, acc);
      }
    }
  };
  if constexpr (Broadcast) {
#pragma unroll
    for (int p = 0; p < 4; ++p) mix_stream(p);
  } else {
    for (int p = 0; p < 4; ++p) mix_stream(p);
  }
  if (slane == 0) {
    if constexpr (Rotate) {
      // Undo the block rotation before accumulating in the original stream order.
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int off = (c - static_cast<int>(ts_block_x())) & 3;
        const float gate = off == 0 ? gates[0] : off == 1 ? gates[1] : off == 2 ? gates[2] : gates[3];
        acc = fmaf(gate, load_bf16(h_norm[c * 2048 + d]), acc);
      }
    }
    out[d] = static_cast<uint16_t>(dev::to_bf16(acc * 0.25f));
  }
}
#endif

// Fused HC silu_scale + FP8 (E4M3FN) up_proj + hc_mix_streams: 3 launches -> 1 launch.
// Each group of 16 lanes produces one output column.
template <int B, bool Fixed = false, int Threads = 128>
TS_GLOBAL void TS_LAUNCH_BOUNDS(Threads) hc_silu_up_mix_fp8_kernel(
    const uint16_t* h_norm, const uint16_t* hc_down, int ld_down, const uint8_t* up_w, const float* row_scale,
    HcFp8Segs seg, uint16_t* out, int ld_out, int tokens, int hc_count, int width, int hc_lowrank) {
  // One 16-lane group spans the full rank in a single vector pass for each of four streams.
  if constexpr (Fixed) {
    tokens = B;
    hc_count = 4;
    width = 2048;
    hc_lowrank = 256;
  }
  TS_SHARED __attribute__((aligned(16))) uint16_t s_x[B][Fixed ? 256 : 512];
  const int tid = static_cast<int>(ts_thread_x());
  const float inv_c = 1.0f / static_cast<float>(hc_count);

  for (int b = 0; b < tokens; ++b) {
    const uint16_t* dp = hc_down + static_cast<size_t>(b) * ld_down;
    for (int k = tid; k < hc_lowrank; k += Threads) {
      const float v = load_bf16(dp[k]) * inv_c;
      const float act = load_bf16(static_cast<uint16_t>(dev::to_bf16(dev::silu(v))));
      s_x[b][k] = ts_bit_cast<uint16_t>(ts_float_to_half(act));
    }
  }
  ts_barrier();

  const int sub = tid >> 4;
  const int slane = tid & 15;
  const int d = static_cast<int>(ts_block_x()) * (Threads / 16) + sub;
  if (d >= width) return;

  // In the fixed T3/T4 kernel each four-lane group mixes one token.
  constexpr bool Parallel = Fixed && B > 1;
  static_assert(!Parallel || ((B == 3 || B == 4) && Threads == 256));
  const int token = slane >> 2;
  const bool leader = (slane & 3) == 0 && token < B;
  float mixed = 0.0f;
  float acc[B];
#pragma unroll
  for (int b = 0; b < B; ++b) acc[b] = 0.0f;

  if ((hc_lowrank & 15) == 0) {
    const int k16_end = hc_lowrank >> 4;
    for (int c = 0; c < hc_count; ++c) {
      const int row = c * width + d;
      const float sc = 256.0f * (((Fixed && B == 1) || row_scale) ? row_scale[row] : hc_fp8_seg_scale(seg, row));
      const uint8_t* wrow = up_w + static_cast<size_t>(row) * hc_lowrank;
      float dot[B];
#pragma unroll
      for (int b = 0; b < B; ++b) dot[b] = 0.0f;

      for (int k16 = slane; k16 < k16_end; k16 += 16) {
#if defined(TS_DEVICE_CUDA)
        const uint4 w0 = __ldcs(reinterpret_cast<const uint4*>(wrow) + k16);
        const dev::u32x4 wv{w0.x, w0.y, w0.z, w0.w};
#else
        const dev::u32x4 wv = ts_nt_load(reinterpret_cast<const dev::u32x4*>(wrow) + k16);
#endif
        ts_half2_v wh[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) hc_e4m3x4_to_h2(wv[i], &wh[2 * i], &wh[2 * i + 1]);
#pragma unroll
        for (int b = 0; b < B; ++b) {
          if (b < tokens) {
            const dev::u32x4 x0 = reinterpret_cast<const dev::u32x4*>(s_x[b])[2 * k16];
            const dev::u32x4 x1 = reinterpret_cast<const dev::u32x4*>(s_x[b])[2 * k16 + 1];
            float d0 = dot[b];
            float d1 = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              d0 = ts_fdot2(ts_bit_cast<ts_half2_v>(x0[i]), wh[i], d0);
              d1 = ts_fdot2(ts_bit_cast<ts_half2_v>(x1[i]), wh[4 + i], d1);
            }
            dot[b] = d0 + d1;
          }
        }
      }

      float selected = 0.0f;
#pragma unroll
      for (int b = 0; b < B; ++b) {
        float v = dot[b];
#if defined(TS_DEVICE_CUDA)
        const unsigned hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
        v += __shfl_xor_sync(hmask, v, 8, 32);
        v += __shfl_xor_sync(hmask, v, 4, 32);
        v += __shfl_xor_sync(hmask, v, 2, 32);
        v += __shfl_xor_sync(hmask, v, 1, 32);
#else
        v += ts_shfl_xor(v, 8);
        v += ts_shfl_xor(v, 4);
        v += ts_shfl_xor(v, 2);
        v += ts_shfl_xor(v, 1);
#endif
        if constexpr (Parallel) {
          // Every leader reads the original lane-zero sum from its own half-wave.
          v = ts_shfl(v, (tid & 16) | (slane & 3));
          if (token == b) selected = v;
        } else if (slane == 0 && b < tokens) {
          const float up_val = load_bf16(static_cast<uint16_t>(dev::to_bf16(v * sc)));
          const float hn = load_bf16(h_norm[(static_cast<size_t>(b) * hc_count + c) * width + d]);
          acc[b] = fmaf(sigmoid_f(up_val), hn, acc[b]);
        }
      }
      if constexpr (Parallel) {
        if (leader) {
          const float up_val = load_bf16(static_cast<uint16_t>(dev::to_bf16(selected * sc)));
          const float hn = load_bf16(h_norm[(static_cast<size_t>(token) * hc_count + c) * width + d]);
          mixed = fmaf(sigmoid_f(up_val), hn, mixed);
        }
      }
    }
  } else {
    for (int c = 0; c < hc_count; ++c) {
      const int row = c * width + d;
      const float sc = row_scale ? row_scale[row] : hc_fp8_seg_scale(seg, row);
      const uint8_t* wrow = up_w + static_cast<size_t>(row) * hc_lowrank;
      float dot[B];
#pragma unroll
      for (int b = 0; b < B; ++b) dot[b] = 0.0f;
      for (int k = slane; k < hc_lowrank; k += 16) {
        const float wv = e4m3_f(wrow[k]);
#pragma unroll
        for (int b = 0; b < B; ++b) {
          if (b < tokens) dot[b] = fmaf(wv, ts_half_to_float(ts_bit_cast<ts_half>(s_x[b][k])), dot[b]);
        }
      }
#pragma unroll
      for (int b = 0; b < B; ++b) {
        float v = dot[b];
#if defined(TS_DEVICE_CUDA)
        const unsigned hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
        v += __shfl_xor_sync(hmask, v, 8, 32);
        v += __shfl_xor_sync(hmask, v, 4, 32);
        v += __shfl_xor_sync(hmask, v, 2, 32);
        v += __shfl_xor_sync(hmask, v, 1, 32);
#else
        v += ts_shfl_xor(v, 8);
        v += ts_shfl_xor(v, 4);
        v += ts_shfl_xor(v, 2);
        v += ts_shfl_xor(v, 1);
#endif
        if (slane == 0 && b < tokens) {
          const float up_val = load_bf16(static_cast<uint16_t>(dev::to_bf16(v * sc)));
          const float hn = load_bf16(h_norm[(static_cast<size_t>(b) * hc_count + c) * width + d]);
          acc[b] = fmaf(sigmoid_f(up_val), hn, acc[b]);
        }
      }
    }
  }

  if constexpr (Parallel) {
    if (leader)
      out[static_cast<size_t>(token) * ld_out + d] = static_cast<uint16_t>(dev::to_bf16(mixed * inv_c));
  } else if (slane == 0) {
#pragma unroll
    for (int b = 0; b < B; ++b) {
      if (b < tokens) {
        out[static_cast<size_t>(b) * ld_out + d] = static_cast<uint16_t>(dev::to_bf16(acc[b] * inv_c));
      }
    }
  }
}

#if defined(TS_DEVICE_CUDA)
constexpr float kHcFp8H2InvScale = 0.03125f;
constexpr float kHcFp8H2Scale = 32.0f;

TS_DEVICE uint4 hc_fp8_ld_evict_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint4 v;
  asm("ld.global.L1::evict_first.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr));
  return v;
#else
  return __ldcs(ptr);
#endif
}

TS_DEVICE void hc_e4m3x4_to_h2x2_cuda(uint32_t w32, __half2& h0, __half2& h1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t r0, r1;
  asm("{ .reg .b16 lo, hi;\n"
      "  mov.b32 {lo, hi}, %2;\n"
      "  cvt.rn.f16x2.e4m3x2 %0, lo;\n"
      "  cvt.rn.f16x2.e4m3x2 %1, hi; }\n"
      : "=r"(r0), "=r"(r1)
      : "r"(w32));
  h0 = *reinterpret_cast<const __half2*>(&r0);
  h1 = *reinterpret_cast<const __half2*>(&r1);
#else
  const uint16_t u0 = static_cast<uint16_t>(w32 & 0xffffu);
  const uint16_t u1 = static_cast<uint16_t>(w32 >> 16);
  const uint32_t lo0 = ((u0 & 0x7fu) << 7) | ((u0 & 0x80u) << 8) |
                       ((u0 & 0x7f00u) << 15) | ((u0 & 0x8000u) << 16);
  const uint32_t lo1 = ((u1 & 0x7fu) << 7) | ((u1 & 0x80u) << 8) |
                       ((u1 & 0x7f00u) << 15) | ((u1 & 0x8000u) << 16);
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&lo0));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&lo1));
  h0 = __floats2half2_rn(f0.x * 256.0f, f0.y * 256.0f);
  h1 = __floats2half2_rn(f1.x * 256.0f, f1.y * 256.0f);
#endif
}

TS_DEVICE void hc_fma_e4m3_16_h2(const uint4& wv, const __half2 xh[8], float& acc0, float& acc1) {
  __half2 w0, w1, w2, w3, w4, w5, w6, w7;
  hc_e4m3x4_to_h2x2_cuda(wv.x, w0, w1);
  hc_e4m3x4_to_h2x2_cuda(wv.y, w2, w3);
  hc_e4m3x4_to_h2x2_cuda(wv.z, w4, w5);
  hc_e4m3x4_to_h2x2_cuda(wv.w, w6, w7);

  __half2 s0 = __hmul2(w0, xh[0]);
  __half2 s1 = __hmul2(w4, xh[4]);
  s0 = __hfma2(w1, xh[1], s0);
  s1 = __hfma2(w5, xh[5], s1);
  s0 = __hfma2(w2, xh[2], s0);
  s1 = __hfma2(w6, xh[6], s1);
  s0 = __hfma2(w3, xh[3], s0);
  s1 = __hfma2(w7, xh[7], s1);

  const float2 f0 = __half22float2(s0);
  const float2 f1 = __half22float2(s1);
  acc0 += f0.x + f0.y;
  acc1 += f1.x + f1.y;
}

template <int B>
TS_DEVICE void hc_fma_e4m3_16_h2_batch(const uint4& wv, const __half2 xh[B][8], float acc0[B], float acc1[B]) {
  __half2 w0, w1, w2, w3, w4, w5, w6, w7;
  hc_e4m3x4_to_h2x2_cuda(wv.x, w0, w1);
  hc_e4m3x4_to_h2x2_cuda(wv.y, w2, w3);
  hc_e4m3x4_to_h2x2_cuda(wv.z, w4, w5);
  hc_e4m3x4_to_h2x2_cuda(wv.w, w6, w7);
#pragma unroll
  for (int b = 0; b < B; ++b) {
    __half2 s0 = __hmul2(w0, xh[b][0]);
    __half2 s1 = __hmul2(w4, xh[b][4]);
    s0 = __hfma2(w1, xh[b][1], s0);
    s1 = __hfma2(w5, xh[b][5], s1);
    s0 = __hfma2(w2, xh[b][2], s0);
    s1 = __hfma2(w6, xh[b][6], s1);
    s0 = __hfma2(w3, xh[b][3], s0);
    s1 = __hfma2(w7, xh[b][7], s1);
    const float2 f0 = __half22float2(s0);
    const float2 f1 = __half22float2(s1);
    acc0[b] += f0.x + f0.y;
    acc1[b] += f1.x + f1.y;
  }
}

// Single packed token, four streams of width 2048. Each half-warp loads its two rows
// together. Only lanes 0 and 16 read scales and normalized inputs.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) hc_mix_packed_t1_cuda_kernel(
    const uint16_t* h_norm, const uint16_t* hc_down, const uint8_t* up_w,
    const float* row_scale, HcFp8Segs seg, uint16_t* out) {
  const int tid = static_cast<int>(ts_thread_x());
  const int d = static_cast<int>(ts_block_x()) * 8 + (tid >> 5);
  const int side = (tid >> 4) & 1;
  const int slane = tid & 15;
  const int row = side * 2048 + d;
  const uint4* base = reinterpret_cast<const uint4*>(up_w) + row * 16 + slane;
  const uint4 w0 = hc_fp8_ld_evict_u4(base);
  const uint4 w1 = hc_fp8_ld_evict_u4(base + 4096 * 16);
  float sc0 = 0, sc1 = 0, hn0 = 0, hn1 = 0;
  if (!slane) {
    const float r0 = row_scale ? row_scale[row] : hc_fp8_seg_scale(seg, row);
    const float r1 = row_scale ? row_scale[row + 4096] : hc_fp8_seg_scale(seg, row + 4096);
    hn0 = load_bf16(h_norm[row]);
    hn1 = load_bf16(h_norm[row + 4096]);
    sc0 = r0 * kHcFp8H2Scale;
    sc1 = r1 * kHcFp8H2Scale;
  }

  const uint4 x0 = reinterpret_cast<const uint4*>(hc_down)[2 * slane];
  const uint4 x1 = reinterpret_cast<const uint4*>(hc_down)[2 * slane + 1];
  __half2 xh[8];
  xh[0] = *reinterpret_cast<const __half2*>(&x0.x);
  xh[1] = *reinterpret_cast<const __half2*>(&x0.y);
  xh[2] = *reinterpret_cast<const __half2*>(&x0.z);
  xh[3] = *reinterpret_cast<const __half2*>(&x0.w);
  xh[4] = *reinterpret_cast<const __half2*>(&x1.x);
  xh[5] = *reinterpret_cast<const __half2*>(&x1.y);
  xh[6] = *reinterpret_cast<const __half2*>(&x1.z);
  xh[7] = *reinterpret_cast<const __half2*>(&x1.w);
  float lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0;
  hc_fma_e4m3_16_h2(w0, xh, lo0, hi0);
  hc_fma_e4m3_16_h2(w1, xh, lo1, hi1);
  float v0 = lo0 + hi0, v1 = lo1 + hi1;
#pragma unroll
  for (int offset = 8; offset; offset >>= 1) {
    v0 += __shfl_xor_sync(0xffffffffu, v0, offset, 16);
    v1 += __shfl_xor_sync(0xffffffffu, v1, offset, 16);
  }
  if (!slane) {
    const float gate0 = sigmoid_f(load_bf16(static_cast<uint16_t>(dev::to_bf16(v0 * sc0))));
    const float gate1 = sigmoid_f(load_bf16(static_cast<uint16_t>(dev::to_bf16(v1 * sc1))));
    const float odd0 = __shfl_sync(0x00010001u, gate0, 16);
    const float odd1 = __shfl_sync(0x00010001u, gate1, 16);
    const float norm0 = __shfl_sync(0x00010001u, hn0, 16);
    const float norm1 = __shfl_sync(0x00010001u, hn1, 16);
    // Interleave the two halves to preserve stream order 0, 1, 2, 3.
    if (!side) {
      float acc = fmaf(gate0, hn0, 0.0f);
      acc = fmaf(odd0, norm0, acc);
      acc = fmaf(gate1, hn1, acc);
      acc = fmaf(odd1, norm1, acc);
      out[d] = static_cast<uint16_t>(dev::to_bf16(acc * 0.25f));
    }
  }
}

// CUDA/Blackwell fused HC silu_scale + FP8 (E4M3FN) up_proj + hc_mix_streams.
// Uses hardware cvt.rn.f16x2.e4m3x2 + __hfma2 + ld.global.L1::evict_first.L2::256B.
// Each block computes THREADS / 16 outputs, or THREADS / 32 in paired mode.
template <int B, int THREADS>
TS_GLOBAL void TS_LAUNCH_BOUNDS(THREADS) hc_silu_up_mix_fp8_cuda_kernel(
    const uint16_t* h_norm, const uint16_t* hc_down, int ld_down, const uint8_t* up_w, const float* row_scale,
    HcFp8Segs seg, uint16_t* out, int ld_out, int tokens, int hc_count, int width, int hc_lowrank) {
  constexpr bool Paired = (THREADS == 256);
  static_assert(!Paired || B == 3);
  // In paired mode the two half-warps own streams 0/2 and 1/3 of the same output.
  constexpr int kLanes = Paired ? 32 : 16;
  constexpr int kSubs = THREADS / kLanes;
  constexpr int kStreams = Paired ? 2 : 4;
  TS_SHARED __attribute__((aligned(16))) uint16_t s_x[B][512];
  const int tid = static_cast<int>(ts_thread_x());
  const int sub = tid / kLanes;
  const int side = Paired ? ((tid >> 4) & 1) : 0;
  const int slane = tid & 15;
  const int d = static_cast<int>(ts_block_x()) * kSubs + sub;
  uint4 wv[kStreams];
  auto load_weights = [&] {
#pragma unroll
    for (int c = 0; c < kStreams; ++c) {
      const int stream = Paired ? 2 * c + side : c;
      const int row = stream * width + d;
      wv[c] = hc_fp8_ld_evict_u4(reinterpret_cast<const uint4*>(up_w + static_cast<size_t>(row) * 256) + slane);
    }
  };
  // The paired T3 launch covers exactly 2048 outputs, with no partial block.
  if constexpr (Paired) load_weights();

  const float inv_c = 1.0f / static_cast<float>(hc_count);

  if constexpr (!Paired) {
    for (int b = 0; b < tokens; ++b) {
      const uint16_t* dp = hc_down + static_cast<size_t>(b) * ld_down;
      for (int k = tid; k < hc_lowrank; k += THREADS) {
        const float v = load_bf16(dp[k]) * inv_c;
        const float act = load_bf16(static_cast<uint16_t>(dev::to_bf16(dev::silu(v))));
        s_x[b][k] = ts_bit_cast<uint16_t>(__float2half_rn(act * kHcFp8H2InvScale));
      }
    }
    ts_barrier();
  }

  if (d >= width) return;
  const unsigned hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;

  float acc[B];
#pragma unroll
  for (int b = 0; b < B; ++b) acc[b] = 0.0f;

  if (Paired || (hc_count == 4 && hc_lowrank == 256)) {
    if constexpr (!Paired) load_weights();

    float acc0[kStreams][B];
    float acc1[kStreams][B];
#pragma unroll
    for (int c = 0; c < kStreams; ++c)
#pragma unroll
      for (int b = 0; b < B; ++b) acc0[c][b] = acc1[c][b] = 0.0f;

    if constexpr (B == 1) {
      const auto* x = reinterpret_cast<const uint4*>(s_x[0]);
      const uint4 x0 = x[2 * slane];
      const uint4 x1 = x[2 * slane + 1];
      __half2 xh[8];
      xh[0] = *reinterpret_cast<const __half2*>(&x0.x);
      xh[1] = *reinterpret_cast<const __half2*>(&x0.y);
      xh[2] = *reinterpret_cast<const __half2*>(&x0.z);
      xh[3] = *reinterpret_cast<const __half2*>(&x0.w);
      xh[4] = *reinterpret_cast<const __half2*>(&x1.x);
      xh[5] = *reinterpret_cast<const __half2*>(&x1.y);
      xh[6] = *reinterpret_cast<const __half2*>(&x1.z);
      xh[7] = *reinterpret_cast<const __half2*>(&x1.w);
#pragma unroll
      for (int c = 0; c < kStreams; ++c) hc_fma_e4m3_16_h2(wv[c], xh, acc0[c][0], acc1[c][0]);
    } else if constexpr (B <= 4) {
      __half2 xh[B][8];
#pragma unroll
      for (int b = 0; b < B; ++b) {
        const int bb = (b < tokens) ? b : (tokens - 1);
        const auto* x = reinterpret_cast<const uint4*>(Paired ? hc_down + static_cast<size_t>(bb) * ld_down : s_x[bb]);
        const uint4 x0 = x[2 * slane];
        const uint4 x1 = x[2 * slane + 1];
        xh[b][0] = *reinterpret_cast<const __half2*>(&x0.x);
        xh[b][1] = *reinterpret_cast<const __half2*>(&x0.y);
        xh[b][2] = *reinterpret_cast<const __half2*>(&x0.z);
        xh[b][3] = *reinterpret_cast<const __half2*>(&x0.w);
        xh[b][4] = *reinterpret_cast<const __half2*>(&x1.x);
        xh[b][5] = *reinterpret_cast<const __half2*>(&x1.y);
        xh[b][6] = *reinterpret_cast<const __half2*>(&x1.z);
        xh[b][7] = *reinterpret_cast<const __half2*>(&x1.w);
      }
#pragma unroll
      for (int c = 0; c < kStreams; ++c) hc_fma_e4m3_16_h2_batch<B>(wv[c], xh, acc0[c], acc1[c]);
    } else {
#pragma unroll
      for (int c = 0; c < kStreams; ++c) {
        __half2 w0, w1, w2, w3, w4, w5, w6, w7;
        hc_e4m3x4_to_h2x2_cuda(wv[c].x, w0, w1);
        hc_e4m3x4_to_h2x2_cuda(wv[c].y, w2, w3);
        hc_e4m3x4_to_h2x2_cuda(wv[c].z, w4, w5);
        hc_e4m3x4_to_h2x2_cuda(wv[c].w, w6, w7);
#pragma unroll
        for (int b = 0; b < B; ++b) {
          if (b < tokens) {
            const uint4 x0 = reinterpret_cast<const uint4*>(s_x[b])[2 * slane];
            const uint4 x1 = reinterpret_cast<const uint4*>(s_x[b])[2 * slane + 1];
            __half2 s0 = __hmul2(w0, *reinterpret_cast<const __half2*>(&x0.x));
            __half2 s1 = __hmul2(w4, *reinterpret_cast<const __half2*>(&x1.x));
            s0 = __hfma2(w1, *reinterpret_cast<const __half2*>(&x0.y), s0);
            s1 = __hfma2(w5, *reinterpret_cast<const __half2*>(&x1.y), s1);
            s0 = __hfma2(w2, *reinterpret_cast<const __half2*>(&x0.z), s0);
            s1 = __hfma2(w6, *reinterpret_cast<const __half2*>(&x1.z), s1);
            s0 = __hfma2(w3, *reinterpret_cast<const __half2*>(&x0.w), s0);
            s1 = __hfma2(w7, *reinterpret_cast<const __half2*>(&x1.w), s1);
            const float2 f0 = __half22float2(s0);
            const float2 f1 = __half22float2(s1);
            acc0[c][b] = f0.x + f0.y;
            acc1[c][b] = f1.x + f1.y;
          }
        }
      }
    }

#pragma unroll
    for (int c = 0; c < kStreams; ++c) {
      const int stream = Paired ? 2 * c + side : c;
      const int row = stream * width + d;
      const float sc = (row_scale ? row_scale[row] : hc_fp8_seg_scale(seg, row)) * kHcFp8H2Scale;
#pragma unroll
      for (int b = 0; b < B; ++b) {
        float v = acc0[c][b] + acc1[c][b];
        v += __shfl_xor_sync(hmask, v, 8, 32);
        v += __shfl_xor_sync(hmask, v, 4, 32);
        v += __shfl_xor_sync(hmask, v, 2, 32);
        v += __shfl_xor_sync(hmask, v, 1, 32);
        if (slane == 0 && b < tokens) {
          const float up_val = load_bf16(static_cast<uint16_t>(dev::to_bf16(v * sc)));
          const float hn = load_bf16(h_norm[(static_cast<size_t>(b) * 4 + stream) * width + d]);
          const float gate = sigmoid_f(up_val);
          if constexpr (Paired) {
            // Lanes 0 and 16 participate. Lane 0 accumulates in stream order 0, 1, 2, 3.
            const float odd_gate = __shfl_sync(0x00010001u, gate, 16);
            const float odd_hn = __shfl_sync(0x00010001u, hn, 16);
            if (side == 0) {
              acc[b] = fmaf(gate, hn, acc[b]);
              acc[b] = fmaf(odd_gate, odd_hn, acc[b]);
            }
          } else {
            acc[b] = fmaf(gate, hn, acc[b]);
          }
        }
      }
    }
  } else if ((hc_lowrank & 15) == 0) {
    const int k16_end = hc_lowrank >> 4;
    for (int c = 0; c < hc_count; ++c) {
      const int row = c * width + d;
      const float sc = (row_scale ? row_scale[row] : hc_fp8_seg_scale(seg, row)) * kHcFp8H2Scale;
      const uint4* wrow4 = reinterpret_cast<const uint4*>(up_w + static_cast<size_t>(row) * hc_lowrank);
      float dot0[B], dot1[B];
#pragma unroll
      for (int b = 0; b < B; ++b) dot0[b] = dot1[b] = 0.0f;

      for (int k16 = slane; k16 < k16_end; k16 += 16) {
        const uint4 wv = hc_fp8_ld_evict_u4(wrow4 + k16);
        __half2 w0, w1, w2, w3, w4, w5, w6, w7;
        hc_e4m3x4_to_h2x2_cuda(wv.x, w0, w1);
        hc_e4m3x4_to_h2x2_cuda(wv.y, w2, w3);
        hc_e4m3x4_to_h2x2_cuda(wv.z, w4, w5);
        hc_e4m3x4_to_h2x2_cuda(wv.w, w6, w7);
#pragma unroll
        for (int b = 0; b < B; ++b) {
          if (b < tokens) {
            const uint4 x0 = reinterpret_cast<const uint4*>(s_x[b])[2 * k16];
            const uint4 x1 = reinterpret_cast<const uint4*>(s_x[b])[2 * k16 + 1];
            __half2 s0 = __hmul2(w0, *reinterpret_cast<const __half2*>(&x0.x));
            __half2 s1 = __hmul2(w4, *reinterpret_cast<const __half2*>(&x1.x));
            s0 = __hfma2(w1, *reinterpret_cast<const __half2*>(&x0.y), s0);
            s1 = __hfma2(w5, *reinterpret_cast<const __half2*>(&x1.y), s1);
            s0 = __hfma2(w2, *reinterpret_cast<const __half2*>(&x0.z), s0);
            s1 = __hfma2(w6, *reinterpret_cast<const __half2*>(&x1.z), s1);
            s0 = __hfma2(w3, *reinterpret_cast<const __half2*>(&x0.w), s0);
            s1 = __hfma2(w7, *reinterpret_cast<const __half2*>(&x1.w), s1);
            const float2 f0 = __half22float2(s0);
            const float2 f1 = __half22float2(s1);
            dot0[b] += f0.x + f0.y;
            dot1[b] += f1.x + f1.y;
          }
        }
      }

#pragma unroll
      for (int b = 0; b < B; ++b) {
        float v = dot0[b] + dot1[b];
        v += __shfl_xor_sync(hmask, v, 8, 32);
        v += __shfl_xor_sync(hmask, v, 4, 32);
        v += __shfl_xor_sync(hmask, v, 2, 32);
        v += __shfl_xor_sync(hmask, v, 1, 32);
        if (slane == 0 && b < tokens) {
          const float up_val = load_bf16(static_cast<uint16_t>(dev::to_bf16(v * sc)));
          const float hn = load_bf16(h_norm[(static_cast<size_t>(b) * hc_count + c) * width + d]);
          acc[b] = fmaf(sigmoid_f(up_val), hn, acc[b]);
        }
      }
    }
  } else {
    for (int c = 0; c < hc_count; ++c) {
      const int row = c * width + d;
      const float sc = (row_scale ? row_scale[row] : hc_fp8_seg_scale(seg, row)) * kHcFp8H2Scale;
      const uint8_t* wrow = up_w + static_cast<size_t>(row) * hc_lowrank;
      float dot[B];
#pragma unroll
      for (int b = 0; b < B; ++b) dot[b] = 0.0f;
      for (int k = slane; k < hc_lowrank; k += 16) {
        const float wv = e4m3_f(wrow[k]);
#pragma unroll
        for (int b = 0; b < B; ++b) {
          if (b < tokens) dot[b] = fmaf(wv, ts_half_to_float(ts_bit_cast<ts_half>(s_x[b][k])), dot[b]);
        }
      }
#pragma unroll
      for (int b = 0; b < B; ++b) {
        float v = dot[b];
        v += __shfl_xor_sync(hmask, v, 8, 32);
        v += __shfl_xor_sync(hmask, v, 4, 32);
        v += __shfl_xor_sync(hmask, v, 2, 32);
        v += __shfl_xor_sync(hmask, v, 1, 32);
        if (slane == 0 && b < tokens) {
          const float up_val = load_bf16(static_cast<uint16_t>(dev::to_bf16(v * sc)));
          const float hn = load_bf16(h_norm[(static_cast<size_t>(b) * hc_count + c) * width + d]);
          acc[b] = fmaf(sigmoid_f(up_val), hn, acc[b]);
        }
      }
    }
  }

  if (slane == 0 && side == 0) {
#pragma unroll
    for (int b = 0; b < B; ++b) {
      if (b < tokens) {
        out[static_cast<size_t>(b) * ld_out + d] = static_cast<uint16_t>(dev::to_bf16(acc[b] * inv_c));
      }
    }
  }
}
#endif

#if defined(TS_DEVICE_CUDA)
// Match moe_finalize_shared_kernel, including the BF16 rounding before HC injection.
TS_DEVICE dev::u32x4 hc_finalize_moe(dev::u32x4 shared, int t, int tid, const float* down_accum,
                                    const uint16_t* gate, int ld_gate) {
  const float sg = sigmoid_f(load_bf16(gate[static_cast<size_t>(t) * ld_gate]));
  const float4* row = reinterpret_cast<const float4*>(down_accum + t * 2048) + 2 * tid;
  const float4 a = row[0], b = row[1];
  const float acc[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
  dev::u32x4 result;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float lo = load_bf16(static_cast<uint16_t>(shared[i]));
    const float hi = load_bf16(static_cast<uint16_t>(shared[i] >> 16));
    result[i] = pack_bf16x2(fmaf(sg, lo, acc[2 * i]), fmaf(sg, hi, acc[2 * i + 1]));
  }
  return result;
}
#endif

#if defined(TS_DEVICE_HIP)
TS_DEVICE void hc_prefetch_row(int row, int tid, const void* weights) {
  const auto* ptr = static_cast<const dev::u32x4*>(weights) + row * 512 + tid;
#if defined(__HIP_DEVICE_COMPILE__)
  const dev::u32x4 a = ptr[0], b = ptr[256];
  __asm__ volatile("" : : "v"(a) : "memory");
  __asm__ volatile("" : : "v"(b) : "memory");
#else
  (void)ptr;
#endif
}
#endif

// Fused HC inject + next grouped RMSNorm: 2 launches -> 1 launch, zero hyper re-read.
// Grid: (hc_count, tokens), Block: 256.
template <bool EarlyGain, typename... Finalize>
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) hc_inject_rmsnorm_kernel(
    uint16_t* hyper, const uint16_t* sub_out, int ld_sub, const uint16_t* inject_logits, int ld_inj,
    const uint16_t* next_gain, uint16_t* hc_norm_out, int tokens, int hc_count, int width, float eps, float gain_bias,
    Finalize... finalize) {
  const int c = static_cast<int>(ts_block_x());
#if defined(TS_DEVICE_HIP)
  constexpr bool Fixed = EarlyGain;
#else
  constexpr bool Fixed = false;
#endif
  const int t = Fixed ? 0 : static_cast<int>(ts_block_y());
  const int tid = static_cast<int>(ts_thread_x());
#if defined(TS_DEVICE_HIP)
  // Extra workgroups only touch immutable weights, independently of the four residual streams.
  if constexpr (sizeof...(Finalize) == 1) {
    static_assert(Fixed);
    if (c >= 4) {
      hc_prefetch_row(c - 4, tid, finalize...);
      return;
    }
  }
#endif
  if constexpr (Fixed) {
    hc_count = 4;
    width = 2048;
  } else if (c >= hc_count || t >= tokens) return;

  const float inv_c = 1.0f / static_cast<float>(hc_count);
  const uint16_t logit = inject_logits[static_cast<size_t>(t) * ld_inj + c];
  auto weight = [&]() { return 2.0f * sigmoid_f(load_bf16(logit) * inv_c); };
  float w = 0.0f;
  if constexpr (!Fixed) w = weight();
  const size_t base = (static_cast<size_t>(t) * hc_count + c) * width;
  uint16_t* hp = hyper + base;
  const uint16_t* sp = sub_out + static_cast<size_t>(t) * ld_sub;
  const uint16_t* gp = next_gain + static_cast<size_t>(c) * width;
  uint16_t* op = hc_norm_out + base;

  TS_SHARED float red[256 / TS_WARP_SIZE];
  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;

  if (width == 2048) {
    dev::u32x4 gv;
    if constexpr (EarlyGain && !Fixed) gv = reinterpret_cast<const dev::u32x4*>(gp)[tid];
    const dev::u32x4 hv = reinterpret_cast<const dev::u32x4*>(hp)[tid];
    dev::u32x4 sv = reinterpret_cast<const dev::u32x4*>(sp)[tid];
    if constexpr (Fixed) {
      gv = reinterpret_cast<const dev::u32x4*>(gp)[tid];
#if defined(__HIP_DEVICE_COMPILE__)
      __asm__ volatile("" ::: "memory");
#endif
      w = weight();
    }
#if defined(TS_DEVICE_CUDA)
    if constexpr (sizeof...(Finalize)) sv = hc_finalize_moe(sv, t, tid, finalize...);
#endif
    dev::u32x4 nv;
    nv[0] = pack_bf16x2(fmaf(w, __uint_as_float(sv[0] << 16), __uint_as_float(hv[0] << 16)),
                        fmaf(w, __uint_as_float(sv[0] & 0xffff0000u), __uint_as_float(hv[0] & 0xffff0000u)));
    nv[1] = pack_bf16x2(fmaf(w, __uint_as_float(sv[1] << 16), __uint_as_float(hv[1] << 16)),
                        fmaf(w, __uint_as_float(sv[1] & 0xffff0000u), __uint_as_float(hv[1] & 0xffff0000u)));
    nv[2] = pack_bf16x2(fmaf(w, __uint_as_float(sv[2] << 16), __uint_as_float(hv[2] << 16)),
                        fmaf(w, __uint_as_float(sv[2] & 0xffff0000u), __uint_as_float(hv[2] & 0xffff0000u)));
    nv[3] = pack_bf16x2(fmaf(w, __uint_as_float(sv[3] << 16), __uint_as_float(hv[3] << 16)),
                        fmaf(w, __uint_as_float(sv[3] & 0xffff0000u), __uint_as_float(hv[3] & 0xffff0000u)));
    if constexpr (!Fixed) reinterpret_cast<dev::u32x4*>(hp)[tid] = nv;

    const float v0 = __uint_as_float(nv[0] << 16), v1 = __uint_as_float(nv[0] & 0xffff0000u);
    const float v2 = __uint_as_float(nv[1] << 16), v3 = __uint_as_float(nv[1] & 0xffff0000u);
    const float v4 = __uint_as_float(nv[2] << 16), v5 = __uint_as_float(nv[2] & 0xffff0000u);
    const float v6 = __uint_as_float(nv[3] << 16), v7 = __uint_as_float(nv[3] & 0xffff0000u);
    const float ss =
        fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3, fmaf(v4, v4, fmaf(v5, v5, fmaf(v6, v6, v7 * v7)))))));
    const float wsum = ts_warp_sum(ss);
    if (lane == 0) red[warp] = wsum;

    // On gfx1151 prepare the FP32 factors before the reduction barrier and
    // defer the residual store so the barrier need not wait for it.
    float factors[8];
    auto prepare_gain = [&]() {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        factors[2 * i] = gain_bias + __uint_as_float(gv[i] << 16);
        factors[2 * i + 1] = gain_bias + __uint_as_float(gv[i] & 0xffff0000u);
#if defined(__HIP_DEVICE_COMPILE__)
        if constexpr (Fixed) __asm__ volatile("" : "+v"(factors[2 * i]), "+v"(factors[2 * i + 1]));
#endif
      }
    };
    if constexpr (Fixed) prepare_gain();
    ts_barrier();
    if constexpr (Fixed) reinterpret_cast<dev::u32x4*>(hp)[tid] = nv;
    float total = 0.0f;
#pragma unroll
    for (int i = 0; i < 256 / TS_WARP_SIZE; ++i) total += red[i];
    const float inv = rsqrtf(total * (1.0f / 2048.0f) + eps);

    if constexpr (!EarlyGain) gv = reinterpret_cast<const dev::u32x4*>(gp)[tid];
    if constexpr (!Fixed) prepare_gain();
    dev::u32x4 ov;
    ov[0] = pack_bf16x2(v0 * inv * factors[0], v1 * inv * factors[1]);
    ov[1] = pack_bf16x2(v2 * inv * factors[2], v3 * inv * factors[3]);
    ov[2] = pack_bf16x2(v4 * inv * factors[4], v5 * inv * factors[5]);
    ov[3] = pack_bf16x2(v6 * inv * factors[6], v7 * inv * factors[7]);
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

#if defined(TS_DEVICE_CUDA)
// Barrier-free CUDA prefill hc_inject_rmsnorm for width == 2048, hc_count == 4.
// Grid: (tokens), Block: 128 (4 warps: 1 warp per HC stream, zero SMEM, zero __syncthreads,
// sub_out stays L1-resident across all 4 warps in the CTA).
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) hc_inject_rmsnorm_warp_cuda_kernel(
    uint16_t* hyper, const uint16_t* sub_out, int ld_sub, const uint16_t* inject_logits, int ld_inj,
    const uint16_t* next_gain, uint16_t* hc_norm_out, int tokens, float eps, float gain_bias) {
  const int t = static_cast<int>(ts_block_x());
  if (t >= tokens) return;
  const int tid = static_cast<int>(ts_thread_x());
  const int c = tid >> 5;
  const int lane = tid & 31;

  const float w = 2.0f * fast_sigmoid_cuda(load_bf16(inject_logits[static_cast<size_t>(t) * ld_inj + c]) * 0.25f);
  const size_t base = (static_cast<size_t>(t) * 4u + static_cast<size_t>(c)) * 2048u;
  uint4* hp4 = reinterpret_cast<uint4*>(hyper + base);
  const uint4* sp4 = reinterpret_cast<const uint4*>(sub_out + static_cast<size_t>(t) * ld_sub);
  const uint4* gp4 = reinterpret_cast<const uint4*>(next_gain + static_cast<size_t>(c) * 2048u);
  uint4* op4 = reinterpret_cast<uint4*>(hc_norm_out + base);

  uint4 nv[8];
  float ss = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int idx = i * 32 + lane;
    const uint4 hv = hp4[idx];
    const uint4 sv = sp4[idx];
    uint4 r;
    r.x = pack_bf16x2(fmaf(w, __uint_as_float(sv.x << 16), __uint_as_float(hv.x << 16)),
                      fmaf(w, __uint_as_float(sv.x & 0xffff0000u), __uint_as_float(hv.x & 0xffff0000u)));
    r.y = pack_bf16x2(fmaf(w, __uint_as_float(sv.y << 16), __uint_as_float(hv.y << 16)),
                      fmaf(w, __uint_as_float(sv.y & 0xffff0000u), __uint_as_float(hv.y & 0xffff0000u)));
    r.z = pack_bf16x2(fmaf(w, __uint_as_float(sv.z << 16), __uint_as_float(hv.z << 16)),
                      fmaf(w, __uint_as_float(sv.z & 0xffff0000u), __uint_as_float(hv.z & 0xffff0000u)));
    r.w = pack_bf16x2(fmaf(w, __uint_as_float(sv.w << 16), __uint_as_float(hv.w << 16)),
                      fmaf(w, __uint_as_float(sv.w & 0xffff0000u), __uint_as_float(hv.w & 0xffff0000u)));
    hp4[idx] = r;
    nv[i] = r;

    const float v0 = __uint_as_float(r.x << 16), v1 = __uint_as_float(r.x & 0xffff0000u);
    const float v2 = __uint_as_float(r.y << 16), v3 = __uint_as_float(r.y & 0xffff0000u);
    const float v4 = __uint_as_float(r.z << 16), v5 = __uint_as_float(r.z & 0xffff0000u);
    const float v6 = __uint_as_float(r.w << 16), v7 = __uint_as_float(r.w & 0xffff0000u);
    ss = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3, fmaf(v4, v4, fmaf(v5, v5, fmaf(v6, v6, fmaf(v7, v7, ss))))))));
  }

  const float total = ts_warp_sum(ss);
  const float inv = rsqrtf(total * (1.0f / 2048.0f) + eps);

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int idx = i * 32 + lane;
    const uint4 gv = gp4[idx];
    const uint4 r = nv[i];
    uint4 ov;
    ov.x = pack_bf16x2(__uint_as_float(r.x << 16) * inv * (gain_bias + __uint_as_float(gv.x << 16)),
                       __uint_as_float(r.x & 0xffff0000u) * inv * (gain_bias + __uint_as_float(gv.x & 0xffff0000u)));
    ov.y = pack_bf16x2(__uint_as_float(r.y << 16) * inv * (gain_bias + __uint_as_float(gv.y << 16)),
                       __uint_as_float(r.y & 0xffff0000u) * inv * (gain_bias + __uint_as_float(gv.y & 0xffff0000u)));
    ov.z = pack_bf16x2(__uint_as_float(r.z << 16) * inv * (gain_bias + __uint_as_float(gv.z << 16)),
                       __uint_as_float(r.z & 0xffff0000u) * inv * (gain_bias + __uint_as_float(gv.z & 0xffff0000u)));
    ov.w = pack_bf16x2(__uint_as_float(r.w << 16) * inv * (gain_bias + __uint_as_float(gv.w << 16)),
                       __uint_as_float(r.w & 0xffff0000u) * inv * (gain_bias + __uint_as_float(gv.w & 0xffff0000u)));
    op4[idx] = ov;
  }
}
#endif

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

#if defined(TS_DEVICE_CUDA)
// Parallel-over-tokens 128-bit vectorized CUDA prefill PLE dilated causal FIR conv + add.
// Eliminates serial token loop (32 CTAs -> 8192 CTAs for pp4096) and vectorizes 8 channels/thread.
// Grid: (div_up(channels / 8, 128), div_up(tokens, 4)), Block: 128.
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) ple_dilated_conv_add_prefill_cuda_kernel(
    const uint16_t* gv_normed, const uint16_t* gv, const uint16_t* conv_weight, const uint8_t* fixed_base,
    size_t fixed_stride, size_t ple_state_offset, uint16_t* hyper, const int32_t* tok_row, const int32_t* row_seq,
    const int32_t* row_ntok, const int32_t* row_tok0, int max_seqs, int rows, int tokens, int channels,
    int kernel_size, int dilation) {
  constexpr int kTokTile = 4;
  const int vec_idx = static_cast<int>(ts_block_x()) * 128 + static_cast<int>(ts_thread_x());
  const int ch8 = channels >> 3;
  if (vec_idx >= ch8) return;
  const int tok_start = static_cast<int>(ts_block_y()) * kTokTile;
  if (tok_start >= tokens) return;

  const int ch0 = vec_idx << 3;
  const uint4* gv_normed4 = reinterpret_cast<const uint4*>(gv_normed);
  const uint4* gv4 = reinterpret_cast<const uint4*>(gv);
  uint4* hyper4 = reinterpret_cast<uint4*>(hyper);

  if (kernel_size == 4) {
    float wf[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint2 wu = reinterpret_cast<const uint2*>(conv_weight + static_cast<size_t>(ch0 + j) * 4u)[0];
      wf[j][0] = __uint_as_float(wu.x << 16);
      wf[j][1] = __uint_as_float(wu.x & 0xffff0000u);
      wf[j][2] = __uint_as_float(wu.y << 16);
      wf[j][3] = __uint_as_float(wu.y & 0xffff0000u);
    }

    for (int dt = 0; dt < kTokTile; ++dt) {
      const int tok = tok_start + dt;
      if (tok >= tokens) break;
      const int row = tok_row[tok];
      if (row < 0 || row >= rows) continue;
      const int seq = row_seq[row];
      if (seq < 0 || seq >= max_seqs) continue;
      const int tok0 = row_tok0[row];
      const int ntok = row_ntok[row];
      const int t = tok - tok0;
      if (t < 0 || t >= ntok) continue;

      const size_t cur_off = static_cast<size_t>(tok) * ch8 + vec_idx;
      const uint4 xv = gv_normed4[cur_off];
      const uint4 gvv = gv4[cur_off];
      const uint4 hv = hyper4[cur_off];
      const uint4* state4 =
          reinterpret_cast<const uint4*>(fixed_base + static_cast<size_t>(seq) * fixed_stride + ple_state_offset);

      float y[8];
      y[0] = wf[0][3] * __uint_as_float(xv.x << 16);
      y[1] = wf[1][3] * __uint_as_float(xv.x & 0xffff0000u);
      y[2] = wf[2][3] * __uint_as_float(xv.y << 16);
      y[3] = wf[3][3] * __uint_as_float(xv.y & 0xffff0000u);
      y[4] = wf[4][3] * __uint_as_float(xv.z << 16);
      y[5] = wf[5][3] * __uint_as_float(xv.z & 0xffff0000u);
      y[6] = wf[6][3] * __uint_as_float(xv.w << 16);
      y[7] = wf[7][3] * __uint_as_float(xv.w & 0xffff0000u);

#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const int lag = (3 - k) * dilation;
        const uint4 tv = (t >= lag) ? gv_normed4[static_cast<size_t>(tok - lag) * ch8 + vec_idx]
                                    : state4[static_cast<size_t>(t + k * dilation) * ch8 + vec_idx];
        y[0] = fmaf(wf[0][k], __uint_as_float(tv.x << 16), y[0]);
        y[1] = fmaf(wf[1][k], __uint_as_float(tv.x & 0xffff0000u), y[1]);
        y[2] = fmaf(wf[2][k], __uint_as_float(tv.y << 16), y[2]);
        y[3] = fmaf(wf[3][k], __uint_as_float(tv.y & 0xffff0000u), y[3]);
        y[4] = fmaf(wf[4][k], __uint_as_float(tv.z << 16), y[4]);
        y[5] = fmaf(wf[5][k], __uint_as_float(tv.z & 0xffff0000u), y[5]);
        y[6] = fmaf(wf[6][k], __uint_as_float(tv.w << 16), y[6]);
        y[7] = fmaf(wf[7][k], __uint_as_float(tv.w & 0xffff0000u), y[7]);
      }

      uint4 ov;
      ov.x = pack_bf16x2(__uint_as_float(hv.x << 16) + (__uint_as_float(gvv.x << 16) + fast_silu_cuda(y[0])),
                         __uint_as_float(hv.x & 0xffff0000u) + (__uint_as_float(gvv.x & 0xffff0000u) + fast_silu_cuda(y[1])));
      ov.y = pack_bf16x2(__uint_as_float(hv.y << 16) + (__uint_as_float(gvv.y << 16) + fast_silu_cuda(y[2])),
                         __uint_as_float(hv.y & 0xffff0000u) + (__uint_as_float(gvv.y & 0xffff0000u) + fast_silu_cuda(y[3])));
      ov.z = pack_bf16x2(__uint_as_float(hv.z << 16) + (__uint_as_float(gvv.z << 16) + fast_silu_cuda(y[4])),
                         __uint_as_float(hv.z & 0xffff0000u) + (__uint_as_float(gvv.z & 0xffff0000u) + fast_silu_cuda(y[5])));
      ov.w = pack_bf16x2(__uint_as_float(hv.w << 16) + (__uint_as_float(gvv.w << 16) + fast_silu_cuda(y[6])),
                         __uint_as_float(hv.w & 0xffff0000u) + (__uint_as_float(gvv.w & 0xffff0000u) + fast_silu_cuda(y[7])));
      hyper4[cur_off] = ov;
    }
    return;
  }

  for (int dt = 0; dt < kTokTile; ++dt) {
    const int tok = tok_start + dt;
    if (tok >= tokens) break;
    const int row = tok_row[tok];
    if (row < 0 || row >= rows) continue;
    const int seq = row_seq[row];
    if (seq < 0 || seq >= max_seqs) continue;
    const int tok0 = row_tok0[row];
    const int ntok = row_ntok[row];
    const int t = tok - tok0;
    if (t < 0 || t >= ntok) continue;

    const size_t cur_off = static_cast<size_t>(tok) * ch8 + vec_idx;
    const uint4 xv = gv_normed4[cur_off];
    const uint4 gvv = gv4[cur_off];
    const uint4 hv = hyper4[cur_off];
    const uint4* state4 =
        reinterpret_cast<const uint4*>(fixed_base + static_cast<size_t>(seq) * fixed_stride + ple_state_offset);

    const float xf[8] = {
        __uint_as_float(xv.x << 16), __uint_as_float(xv.x & 0xffff0000u),
        __uint_as_float(xv.y << 16), __uint_as_float(xv.y & 0xffff0000u),
        __uint_as_float(xv.z << 16), __uint_as_float(xv.z & 0xffff0000u),
        __uint_as_float(xv.w << 16), __uint_as_float(xv.w & 0xffff0000u),
    };
    float y[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      y[j] = load_bf16(conv_weight[static_cast<size_t>(ch0 + j) * kernel_size + (kernel_size - 1)]) * xf[j];
    }
    for (int k = 0; k < kernel_size - 1; ++k) {
      const int lag = (kernel_size - 1 - k) * dilation;
      const uint4 tv = (t >= lag) ? gv_normed4[static_cast<size_t>(tok - lag) * ch8 + vec_idx]
                                  : state4[static_cast<size_t>(t + k * dilation) * ch8 + vec_idx];
      const float tf[8] = {
          __uint_as_float(tv.x << 16), __uint_as_float(tv.x & 0xffff0000u),
          __uint_as_float(tv.y << 16), __uint_as_float(tv.y & 0xffff0000u),
          __uint_as_float(tv.z << 16), __uint_as_float(tv.z & 0xffff0000u),
          __uint_as_float(tv.w << 16), __uint_as_float(tv.w & 0xffff0000u),
      };
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        y[j] = fmaf(load_bf16(conv_weight[static_cast<size_t>(ch0 + j) * kernel_size + k]), tf[j], y[j]);
      }
    }
    uint4 ov;
    ov.x = pack_bf16x2(__uint_as_float(hv.x << 16) + (__uint_as_float(gvv.x << 16) + fast_silu_cuda(y[0])),
                       __uint_as_float(hv.x & 0xffff0000u) + (__uint_as_float(gvv.x & 0xffff0000u) + fast_silu_cuda(y[1])));
    ov.y = pack_bf16x2(__uint_as_float(hv.y << 16) + (__uint_as_float(gvv.y << 16) + fast_silu_cuda(y[2])),
                       __uint_as_float(hv.y & 0xffff0000u) + (__uint_as_float(gvv.y & 0xffff0000u) + fast_silu_cuda(y[3])));
    ov.z = pack_bf16x2(__uint_as_float(hv.z << 16) + (__uint_as_float(gvv.z << 16) + fast_silu_cuda(y[4])),
                       __uint_as_float(hv.z & 0xffff0000u) + (__uint_as_float(gvv.z & 0xffff0000u) + fast_silu_cuda(y[5])));
    ov.w = pack_bf16x2(__uint_as_float(hv.w << 16) + (__uint_as_float(gvv.w << 16) + fast_silu_cuda(y[6])),
                       __uint_as_float(hv.w & 0xffff0000u) + (__uint_as_float(gvv.w & 0xffff0000u) + fast_silu_cuda(y[7])));
    hyper4[cur_off] = ov;
  }
}

// Updates final PLE conv state after ple_dilated_conv_add_prefill_cuda_kernel.
// Grid: (div_up(channels / 8, 128), rows), Block: 128.
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) ple_dilated_conv_update_state_cuda_kernel(
    const uint16_t* gv_normed, uint8_t* fixed_base, size_t fixed_stride, size_t ple_state_offset,
    const int32_t* row_seq, const int32_t* row_ntok, const int32_t* row_tok0, int max_seqs, int rows, int channels,
    int state_len) {
  const int vec_idx = static_cast<int>(ts_block_x()) * 128 + static_cast<int>(ts_thread_x());
  const int row = static_cast<int>(ts_block_y());
  const int ch8 = channels >> 3;
  if (vec_idx >= ch8 || row >= rows || state_len <= 0) return;
  const int seq = row_seq[row];
  if (seq < 0 || seq >= max_seqs) return;
  const int ntok = row_ntok[row];
  if (ntok <= 0) return;
  const int tok0 = row_tok0[row];

  const uint4* gv_normed4 = reinterpret_cast<const uint4*>(gv_normed);
  uint4* state4 = reinterpret_cast<uint4*>(fixed_base + static_cast<size_t>(seq) * fixed_stride + ple_state_offset);
  if (ntok >= state_len) {
    const int base_tok = tok0 + ntok - state_len;
    for (int s = 0; s < state_len; ++s) {
      state4[static_cast<size_t>(s) * ch8 + vec_idx] = gv_normed4[static_cast<size_t>(base_tok + s) * ch8 + vec_idx];
    }
  } else {
    uint4 old_st[16];
    for (int s = 0; s < state_len; ++s) {
      old_st[s] = state4[static_cast<size_t>(s) * ch8 + vec_idx];
    }
    for (int s = 0; s < state_len; ++s) {
      const int idx = ntok + s;
      state4[static_cast<size_t>(s) * ch8 + vec_idx] =
          (idx < state_len) ? old_st[idx] : gv_normed4[static_cast<size_t>(tok0 + idx - state_len) * ch8 + vec_idx];
    }
  }
}
#endif

// ---- 3. Sparse MoE (256 experts, top-8, stacked 3D weights) ----

#if defined(TS_DEVICE_HIP)
// Two 128-thread row reductions in the same four waves. Read each x vector once.
template <int B>
TS_GLOBAL void TS_LAUNCH_BOUNDS(128)
paired_router_sgate_kernel(const uint16_t* w, const uint16_t* x, int ldx,
                          uint16_t* y, int ldy) {
  static_assert(TS_WARP_SIZE == 32 && (B == 3 || B == 4));
  const int r = 2 * ts_block_x(), tid = ts_thread_x();
  if (r == 256) {
    router_sgate_rows<B, 1>(w, x, ldx, y, ldy, B, 257, 2048, 256);
    return;
  }
  float a[2][B]{};
#pragma unroll
  for (int step = 0; step < 2; ++step) {
    const int k = tid + step * 128;
    const auto* wp = reinterpret_cast<const dev::u32x4*>(w) + r * 256 + k;
    const dev::u32x4 ww[2] = {ts_nt_load(wp), ts_nt_load(wp + 256)};
#pragma unroll
    for (int b = 0; b < B; ++b) {
      const auto xv = reinterpret_cast<const dev::u32x4*>(x + size_t(b) * ldx)[k];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          a[j][b] = fmaf(__uint_as_float(ww[j][i] << 16), __uint_as_float(xv[i] << 16), a[j][b]);
          a[j][b] = fmaf(__uint_as_float(ww[j][i] & 0xffff0000u), __uint_as_float(xv[i] & 0xffff0000u), a[j][b]);
        }
      }
    }
  }
  TS_SHARED float partial[4][2 * B];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
#pragma unroll
    for (int b = 0; b < B; ++b) {
      const float sum = ts_warp_sum(a[j][b]);
      if (!ts_lane()) partial[ts_warp()][j * B + b] = sum;
    }
  }
  ts_barrier();
  if (tid < 2 * B) {
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) sum += partial[i][tid];
    y[size_t(tid % B) * ldy + r + tid / B] = static_cast<uint16_t>(dev::to_bf16(sum));
  }
}
#endif

// High-CTA BF16 router (+ stacked shared_expert_gate) GEMV:
// 1 CTA per output row (e.g. 257 CTAs for 256 experts + 1 shared gate), 128 threads splitting K.
// Reuses weight row across B tokens (B in {1, 2, 3, 4, 8}).
template <int B>
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) router_sgate_bf16_kernel(const uint16_t* w, const uint16_t* x, int ldx,
                                                              uint16_t* y, int ldy, int tokens, int n, int k) {
  qwen4_detail::router_sgate_rows<B, 1>(w, x, ldx, y, ldy, tokens, n, k, static_cast<int>(ts_block_x()));
}

#if defined(TS_DEVICE_CUDA)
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

int cuda_sm_count() {
  static int cached = -1;
  if (cached < 0) {
    int dev = 0, sms = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess) {
      cached = sms;
    } else {
      cached = 0;
    }
  }
  return cached;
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
#if defined(TS_DEVICE_CUDA)
  if ((width & 7) == 0 && (ld_out & 7) == 0 &&
      ((reinterpret_cast<uintptr_t>(h_norm) | reinterpret_cast<uintptr_t>(up_logits) |
        reinterpret_cast<uintptr_t>(out)) &
       15u) == 0u) {
    const unsigned bx = static_cast<unsigned>(backend::div_up(width >> 3, 256));
    return TS_LAUNCH(qwen4_detail::hc_mix_streams_vec8_cuda_kernel, dim3(bx, static_cast<unsigned>(tokens)), dim3(256),
                     0, stream, h_norm, up_logits, out, ld_out, tokens, hc_count, width);
  }
#endif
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

static qwen4_detail::HcFp8Segs hc_fp8_segments(const MatrixDesc& up_w) {
  qwen4_detail::HcFp8Segs seg;
  seg.num = up_w.num_segments;
  for (int i = 0; i < up_w.num_segments && i < kMaxScaleSegments; ++i) {
    seg.row_begin[i] = up_w.segments[i].row_begin;
    seg.row_end[i] = up_w.segments[i].row_end;
    seg.row_step[i] = up_w.segments[i].row_step;
    seg.scale[i] = up_w.segments[i].scale;
  }
  return seg;
}

#if defined(TS_DEVICE_CUDA) || defined(TS_DEVICE_HIP)
namespace qwen4_detail {
Status hc_mix_packed(backend::Stream& s, const uint16_t* norm, const uint16_t* packed, int ld_down,
                     const MatrixDesc& up, uint16_t* out, int ld_out, int tokens) {
  const auto seg = hc_fp8_segments(up);
#if defined(TS_DEVICE_HIP)
  if (tokens == 1 && ld_down >= 260 && ld_out >= 2048 && up.n == 8192 && up.k == 256 &&
      up.format == MatrixFormat::kFP8 &&
      !((reinterpret_cast<uintptr_t>(packed) | reinterpret_cast<uintptr_t>(up.data)) & 15u) &&
      std::strcmp(device_arch(s), "gfx1151") == 0) {
    if (up.scales && !(reinterpret_cast<uintptr_t>(up.scales) & 3u))
      return TS_LAUNCH((hc_mix_packed_kernel<true, true>), dim3(128), dim3(256), 0, s, norm, packed,
                       static_cast<const uint8_t*>(up.data), static_cast<const float*>(up.scales), seg, out);
    return TS_LAUNCH(hc_mix_packed_kernel<true>, dim3(128), dim3(256), 0, s, norm, packed,
                     static_cast<const uint8_t*>(up.data), static_cast<const float*>(up.scales), seg, out);
  }
  return TS_LAUNCH(hc_mix_packed_kernel<false>, dim3(128), dim3(256), 0, s, norm, packed,
                   static_cast<const uint8_t*>(up.data), static_cast<const float*>(up.scales), seg, out);
#else
  const auto* w = static_cast<const uint8_t*>(up.data);
  const auto* scales = static_cast<const float*>(up.scales);
  if (tokens == 3)
    return TS_LAUNCH((hc_silu_up_mix_fp8_cuda_kernel<3, 256>), dim3(256), dim3(256), 0, s,
                     norm, packed, ld_down, w, scales, seg, out, ld_out, 3, 4, 2048, 256);
  return TS_LAUNCH(hc_mix_packed_t1_cuda_kernel, dim3(256), dim3(256), 0, s, norm, packed, w, scales, seg, out);
#endif
}
}  // namespace qwen4_detail
#endif

Status qwen4_hc_silu_up_mix_fp8(backend::Stream& stream, const uint16_t* h_norm, const uint16_t* hc_down, int ld_down,
                                const MatrixDesc& up_w, uint16_t* out, int ld_out, int tokens, int hc_count, int width,
                                int hc_lowrank) {
  if (tokens <= 0 || hc_count <= 0 || width <= 0 || hc_lowrank <= 0) return Status::ok();
  if (up_w.format != MatrixFormat::kFP8)
    return invalid_argument("qwen4_hc_silu_up_mix_fp8: expected FP8 matrix");
  if (hc_lowrank > 512)
    return unimplemented("qwen4_hc_silu_up_mix_fp8: hc_lowrank %d > 512", hc_lowrank);
  const auto seg = hc_fp8_segments(up_w);
  const uint8_t* wptr = static_cast<const uint8_t*>(up_w.data);
  const float* rscale = static_cast<const float*>(up_w.scales);
#if defined(TS_DEVICE_CUDA)
  const bool use_t64 = (qwen4_detail::cuda_sm_count() >= 96);
  const unsigned bx = static_cast<unsigned>(backend::div_up(width, use_t64 ? 4 : 8));
#else
  const unsigned bx = static_cast<unsigned>(backend::div_up(width, 8));
  if ((tokens == 3 || tokens == 4) && hc_count == 4 && width == 2048 && hc_lowrank == 256 &&
      up_w.n == 8192 && up_w.k == 256 && ld_down >= 256 && ld_out >= 2048 &&
      out != h_norm && out != hc_down && (reinterpret_cast<uintptr_t>(wptr) & 15u) == 0 &&
      std::strcmp(device_arch(stream), "gfx1151") == 0) {
    if (tokens == 3)
      return TS_LAUNCH((qwen4_detail::hc_silu_up_mix_fp8_kernel<3, true, 256>), dim3(128), dim3(256), 0, stream,
                       h_norm, hc_down, ld_down, wptr, rscale, seg, out, ld_out, tokens, hc_count, width, hc_lowrank);
    return TS_LAUNCH((qwen4_detail::hc_silu_up_mix_fp8_kernel<4, true, 256>), dim3(128), dim3(256), 0, stream,
                     h_norm, hc_down, ld_down, wptr, rscale, seg, out, ld_out, tokens, hc_count, width, hc_lowrank);
  }
  if (tokens == 1 && hc_count == 4 && width == 2048 && hc_lowrank == 256 &&
      up_w.n == 8192 && up_w.k == 256 && ld_down >= hc_lowrank && ld_out >= width &&
      (reinterpret_cast<uintptr_t>(wptr) & 15u) == 0 && std::strcmp(device_arch(stream), "gfx1151") == 0)
    return TS_LAUNCH((qwen4_detail::hc_silu_up_mix_fp8_kernel<1, false, 256>), dim3(width / 16), dim3(256), 0, stream,
                     h_norm, hc_down, ld_down, wptr, rscale, seg, out, ld_out, tokens, hc_count, width, hc_lowrank);
#endif
  for (int off = 0; off < tokens; off += 8) {
    const int nb = (tokens - off < 8) ? (tokens - off) : 8;
    const uint16_t* hn_p = h_norm + static_cast<size_t>(off) * (hc_count * width);
    const uint16_t* dn_p = hc_down + static_cast<size_t>(off) * ld_down;
    uint16_t* out_p = out + static_cast<size_t>(off) * ld_out;
    Status st;
#if defined(TS_DEVICE_CUDA)
    if (use_t64) {
      if (nb == 1) {
        st = TS_LAUNCH((qwen4_detail::hc_silu_up_mix_fp8_cuda_kernel<1, 64>), dim3(bx), dim3(64), 0, stream, hn_p, dn_p,
                       ld_down, wptr, rscale, seg, out_p, ld_out, nb, hc_count, width, hc_lowrank);
      } else if (nb == 2) {
        st = TS_LAUNCH((qwen4_detail::hc_silu_up_mix_fp8_cuda_kernel<2, 64>), dim3(bx), dim3(64), 0, stream, hn_p, dn_p,
                       ld_down, wptr, rscale, seg, out_p, ld_out, nb, hc_count, width, hc_lowrank);
      } else if (nb == 3) {
        st = TS_LAUNCH((qwen4_detail::hc_silu_up_mix_fp8_cuda_kernel<3, 64>), dim3(bx), dim3(64), 0, stream, hn_p, dn_p,
                       ld_down, wptr, rscale, seg, out_p, ld_out, nb, hc_count, width, hc_lowrank);
      } else if (nb == 4) {
        st = TS_LAUNCH((qwen4_detail::hc_silu_up_mix_fp8_cuda_kernel<4, 64>), dim3(bx), dim3(64), 0, stream, hn_p, dn_p,
                       ld_down, wptr, rscale, seg, out_p, ld_out, nb, hc_count, width, hc_lowrank);
      } else {
        st = TS_LAUNCH((qwen4_detail::hc_silu_up_mix_fp8_cuda_kernel<8, 64>), dim3(bx), dim3(64), 0, stream, hn_p, dn_p,
                       ld_down, wptr, rscale, seg, out_p, ld_out, nb, hc_count, width, hc_lowrank);
      }
    } else {
      if (nb == 1) {
        st = TS_LAUNCH((qwen4_detail::hc_silu_up_mix_fp8_cuda_kernel<1, 128>), dim3(bx), dim3(128), 0, stream, hn_p,
                       dn_p, ld_down, wptr, rscale, seg, out_p, ld_out, nb, hc_count, width, hc_lowrank);
      } else if (nb == 2) {
        st = TS_LAUNCH((qwen4_detail::hc_silu_up_mix_fp8_cuda_kernel<2, 128>), dim3(bx), dim3(128), 0, stream, hn_p,
                       dn_p, ld_down, wptr, rscale, seg, out_p, ld_out, nb, hc_count, width, hc_lowrank);
      } else if (nb == 3) {
        st = TS_LAUNCH((qwen4_detail::hc_silu_up_mix_fp8_cuda_kernel<3, 128>), dim3(bx), dim3(128), 0, stream, hn_p,
                       dn_p, ld_down, wptr, rscale, seg, out_p, ld_out, nb, hc_count, width, hc_lowrank);
      } else if (nb == 4) {
        st = TS_LAUNCH((qwen4_detail::hc_silu_up_mix_fp8_cuda_kernel<4, 128>), dim3(bx), dim3(128), 0, stream, hn_p,
                       dn_p, ld_down, wptr, rscale, seg, out_p, ld_out, nb, hc_count, width, hc_lowrank);
      } else {
        st = TS_LAUNCH((qwen4_detail::hc_silu_up_mix_fp8_cuda_kernel<8, 128>), dim3(bx), dim3(128), 0, stream, hn_p,
                       dn_p, ld_down, wptr, rscale, seg, out_p, ld_out, nb, hc_count, width, hc_lowrank);
      }
    }
#else
    if (nb == 1) {
      st = TS_LAUNCH((qwen4_detail::hc_silu_up_mix_fp8_kernel<1>), dim3(bx), dim3(128), 0, stream, hn_p, dn_p, ld_down,
                     wptr, rscale, seg, out_p, ld_out, nb, hc_count, width, hc_lowrank);
    } else if (nb == 2) {
      st = TS_LAUNCH((qwen4_detail::hc_silu_up_mix_fp8_kernel<2>), dim3(bx), dim3(128), 0, stream, hn_p, dn_p, ld_down,
                     wptr, rscale, seg, out_p, ld_out, nb, hc_count, width, hc_lowrank);
    } else if (nb == 3) {
      st = TS_LAUNCH((qwen4_detail::hc_silu_up_mix_fp8_kernel<3>), dim3(bx), dim3(128), 0, stream, hn_p, dn_p, ld_down,
                     wptr, rscale, seg, out_p, ld_out, nb, hc_count, width, hc_lowrank);
    } else if (nb == 4) {
      st = TS_LAUNCH((qwen4_detail::hc_silu_up_mix_fp8_kernel<4>), dim3(bx), dim3(128), 0, stream, hn_p, dn_p, ld_down,
                     wptr, rscale, seg, out_p, ld_out, nb, hc_count, width, hc_lowrank);
    } else {
      st = TS_LAUNCH((qwen4_detail::hc_silu_up_mix_fp8_kernel<8>), dim3(bx), dim3(128), 0, stream, hn_p, dn_p, ld_down,
                     wptr, rscale, seg, out_p, ld_out, nb, hc_count, width, hc_lowrank);
    }
#endif
    TS_RETURN_IF_ERROR(st);
  }
  return Status::ok();
}

#if defined(TS_DEVICE_CUDA)
static bool hc_early_gain(backend::Stream& stream, int tokens) {
  return (tokens == 1 || tokens == 3) && std::strcmp(device_arch(stream), "sm_120") == 0;
}
#endif

Status qwen4_hc_inject_rmsnorm(backend::Stream& stream, uint16_t* hyper, const uint16_t* sub_out, int ld_sub,
                               const uint16_t* inject_logits, int ld_inj, const uint16_t* next_gain,
                               uint16_t* hc_norm_out, int tokens, int hc_count, int width, float eps, float gain_bias) {
#if defined(TS_DEVICE_HIP)
  const void* ignored = nullptr;
  return qwen4_hc_inject_rmsnorm(stream, hyper, sub_out, ld_sub, inject_logits, ld_inj, next_gain, hc_norm_out,
                                tokens, hc_count, width, eps, gain_bias, nullptr, ignored);
}

Status qwen4_hc_inject_rmsnorm(backend::Stream& stream, uint16_t* hyper, const uint16_t* sub_out, int ld_sub,
                               const uint16_t* inject_logits, int ld_inj, const uint16_t* next_gain,
                               uint16_t* hc_norm_out, int tokens, int hc_count, int width, float eps, float gain_bias,
                               const MatrixDesc* next_down, const void*& prefetched) {
  prefetched = nullptr;
#endif
  if (tokens <= 0 || hc_count <= 0 || width <= 0) return Status::ok();
#if defined(TS_DEVICE_CUDA)
  if (tokens >= 16 && width == 2048 && hc_count == 4 && (ld_sub & 7) == 0 &&
      ((reinterpret_cast<uintptr_t>(hyper) | reinterpret_cast<uintptr_t>(sub_out) |
        reinterpret_cast<uintptr_t>(next_gain) | reinterpret_cast<uintptr_t>(hc_norm_out)) &
       15u) == 0u) {
    return TS_LAUNCH(qwen4_detail::hc_inject_rmsnorm_warp_cuda_kernel, dim3(static_cast<unsigned>(tokens)), dim3(128),
                     0, stream, hyper, sub_out, ld_sub, inject_logits, ld_inj, next_gain, hc_norm_out, tokens, eps,
                     gain_bias);
  }
#endif
#if defined(TS_DEVICE_CUDA)
  if (hc_early_gain(stream, tokens) && width == 2048 && hc_count == 4 && hyper != next_gain) {
    return TS_LAUNCH((qwen4_detail::hc_inject_rmsnorm_kernel<true>), dim3(4, tokens), dim3(256), 0, stream, hyper,
                     sub_out, ld_sub, inject_logits, ld_inj, next_gain, hc_norm_out, tokens, hc_count, width, eps,
                     gain_bias);
  }
#endif
#if defined(TS_DEVICE_HIP)
  if (tokens == 1 && hc_count == 4 && width == 2048 && ld_sub >= 2048 && ld_inj >= 4 &&
      hyper && sub_out && inject_logits && next_gain && hc_norm_out &&
      !((reinterpret_cast<uintptr_t>(hyper) | reinterpret_cast<uintptr_t>(sub_out) |
         reinterpret_cast<uintptr_t>(next_gain) | reinterpret_cast<uintptr_t>(hc_norm_out)) & 15u) &&
      std::strcmp(device_arch(stream), "gfx1151") == 0) {
    auto disjoint = [](const uint16_t* dst, const uint16_t* src, size_t words) {
      const uintptr_t a = reinterpret_cast<uintptr_t>(dst), b = reinterpret_cast<uintptr_t>(src);
      return a < b ? b - a >= 8192 * sizeof(uint16_t) : a - b >= words * sizeof(uint16_t);
    };
    auto safe = [&](const uint16_t* dst) {
      return disjoint(dst, sub_out, 2048) && disjoint(dst, inject_logits, 4) && disjoint(dst, next_gain, 8192);
    };
    if (safe(hyper) && safe(hc_norm_out) && disjoint(hyper, hc_norm_out, 8192)) {
      if (next_down && next_down->format == MatrixFormat::kFP8 && next_down->n == 260 && next_down->k == 8192 &&
          next_down->data && next_down->scales && !(reinterpret_cast<uintptr_t>(next_down->data) & 15u)) {
        const auto* data = static_cast<const uint16_t*>(next_down->data);
        constexpr size_t words = kHcPrefetchRows * 8192 / sizeof(uint16_t);
        if (disjoint(hyper, data, words) && disjoint(hc_norm_out, data, words)) {
          TS_RETURN_IF_ERROR(check_matrix(*next_down, "HC prefetch"));
          TS_RETURN_IF_ERROR(TS_LAUNCH((qwen4_detail::hc_inject_rmsnorm_kernel<true, const void*>),
                                       dim3(4 + kHcPrefetchRows), dim3(256), 0, stream, hyper, sub_out, ld_sub,
                                       inject_logits, ld_inj, next_gain, hc_norm_out, tokens, hc_count, width,
                                       eps, gain_bias, next_down->data));
          prefetched = next_down->data;
          return Status::ok();
        }
      }
      return TS_LAUNCH((qwen4_detail::hc_inject_rmsnorm_kernel<true>), dim3(4), dim3(256), 0, stream, hyper,
                       sub_out, ld_sub, inject_logits, ld_inj, next_gain, hc_norm_out, tokens, hc_count, width, eps,
                       gain_bias);
    }
  }
#endif
  return TS_LAUNCH((qwen4_detail::hc_inject_rmsnorm_kernel<false>),
                   dim3(static_cast<unsigned>(hc_count), static_cast<unsigned>(tokens)), dim3(256), 0, stream, hyper,
                   sub_out, ld_sub, inject_logits, ld_inj, next_gain, hc_norm_out, tokens, hc_count, width, eps,
                   gain_bias);
}

#if defined(TS_DEVICE_CUDA)
Status qwen4_moe_finalize_hc(backend::Stream& stream, uint16_t* hyper, const uint16_t* shared_out, int ld_shared,
                             const uint16_t* inject, int ld_inj, const uint16_t* next_gain, uint16_t* hc_norm_out,
                             float eps, const float* down_accum, const uint16_t* gate, int ld_gate) {
  if (hc_early_gain(stream, 3) && hyper != next_gain) {
    return TS_LAUNCH((qwen4_detail::hc_inject_rmsnorm_kernel<true, const float*, const uint16_t*, int>),
                     dim3(4, 3), dim3(256), 0, stream, hyper, shared_out, ld_shared, inject, ld_inj, next_gain,
                     hc_norm_out, 3, 4, 2048, eps, 1.0f, down_accum, gate, ld_gate);
  }
  return TS_LAUNCH((qwen4_detail::hc_inject_rmsnorm_kernel<false, const float*, const uint16_t*, int>),
                   dim3(4, 3), dim3(256), 0, stream, hyper, shared_out, ld_shared, inject, ld_inj, next_gain,
                   hc_norm_out, 3, 4, 2048, eps, 1.0f, down_accum, gate, ld_gate);
}
#endif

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
#if defined(TS_DEVICE_CUDA)
  const int state_len = (kernel_size - 1) * dilation;
  const bool ple_vec_aligned =
      (channels & 7) == 0 &&
      ((reinterpret_cast<uintptr_t>(gv_normed) | reinterpret_cast<uintptr_t>(gv) | reinterpret_cast<uintptr_t>(hyper) |
        reinterpret_cast<uintptr_t>(fixed_data) | fixed_stride | ple_state_offset) &
       15u) == 0u &&
      (kernel_size != 4 || (reinterpret_cast<uintptr_t>(conv_weight) & 7u) == 0u);
  if (!step.decode && step.tokens >= 64 && save_steps == nullptr && step.tok_row != nullptr && kernel_size >= 1 &&
      kernel_size <= 8 && state_len >= 0 && state_len <= 16 && ple_vec_aligned) {
    const unsigned bx_vec = static_cast<unsigned>(backend::div_up(channels >> 3, 128));
    const unsigned by_tok = static_cast<unsigned>(backend::div_up(step.tokens, 4));
    TS_RETURN_IF_ERROR(TS_LAUNCH(qwen4_detail::ple_dilated_conv_add_prefill_cuda_kernel, dim3(bx_vec, by_tok),
                                 dim3(128), 0, stream, gv_normed, gv, conv_weight,
                                 static_cast<const uint8_t*>(fixed_data), fixed_stride, ple_state_offset, hyper,
                                 step.tok_row, step.row_seq, step.row_ntok, step.row_tok0, seqs.max_seqs, step.rows,
                                 step.tokens, channels, kernel_size, dilation));
    if (state_len > 0) {
      return TS_LAUNCH(qwen4_detail::ple_dilated_conv_update_state_cuda_kernel,
                       dim3(bx_vec, static_cast<unsigned>(step.rows)), dim3(128), 0, stream, gv_normed,
                       static_cast<uint8_t*>(fixed_data), fixed_stride, ple_state_offset, step.row_seq, step.row_ntok,
                       step.row_tok0, seqs.max_seqs, step.rows, channels, state_len);
    }
    return Status::ok();
  }
#endif
  const unsigned bx = static_cast<unsigned>(backend::div_up(channels, 256));
  return TS_LAUNCH(qwen4_detail::ple_dilated_conv_add_kernel, dim3(bx, static_cast<unsigned>(step.rows)), dim3(256), 0,
                   stream, gv_normed, gv, conv_weight, static_cast<uint8_t*>(fixed_data), fixed_stride,
                   ple_state_offset, hyper, step.row_seq, step.row_ntok, step.row_tok0, seqs.max_seqs, step.rows,
                   channels, kernel_size, dilation, static_cast<uint8_t*>(save_steps), save_step_stride,
                   save_max_steps);
}

Status qwen4_router_sgate_bf16(backend::Stream& stream, const uint16_t* w, const uint16_t* x, int ldx, uint16_t* y,
                               int ldy, int tokens, int n, int k) {
  if (tokens <= 0 || n <= 0 || k <= 0) return Status::ok();
  if ((k & 7) != 0 || (ldx & 7) != 0)
    return invalid_argument("qwen4_router_sgate_bf16: k=%d ldx=%d must be multiples of 8", k, ldx);
#if defined(TS_DEVICE_HIP)
  if ((tokens == 3 || tokens == 4) && n == 257 && k == 2048 && ldx >= k && ldy >= n && w && x && y &&
      !((reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(x)) & 15u) &&
      std::strcmp(device_arch(stream), "gfx1151") == 0) {
    if (tokens == 3)
      return TS_LAUNCH(qwen4_detail::paired_router_sgate_kernel<3>, dim3(129), dim3(128), 0, stream,
                       w, x, ldx, y, ldy);
    return TS_LAUNCH(qwen4_detail::paired_router_sgate_kernel<4>, dim3(129), dim3(128), 0, stream,
                     w, x, ldx, y, ldy);
  }
#endif
  for (int off = 0; off < tokens; off += 8) {
    const int nb = (tokens - off < 8) ? (tokens - off) : 8;
    const uint16_t* xp = x + static_cast<size_t>(off) * ldx;
    uint16_t* yp = y + static_cast<size_t>(off) * ldy;
    Status st;
    if (nb == 1) {
      st = TS_LAUNCH((qwen4_detail::router_sgate_bf16_kernel<1>), dim3(static_cast<unsigned>(n)), dim3(128), 0, stream,
                     w, xp, ldx, yp, ldy, nb, n, k);
    } else if (nb == 2) {
      st = TS_LAUNCH((qwen4_detail::router_sgate_bf16_kernel<2>), dim3(static_cast<unsigned>(n)), dim3(128), 0, stream,
                     w, xp, ldx, yp, ldy, nb, n, k);
    } else if (nb == 3) {
      st = TS_LAUNCH((qwen4_detail::router_sgate_bf16_kernel<3>), dim3(static_cast<unsigned>(n)), dim3(128), 0, stream,
                     w, xp, ldx, yp, ldy, nb, n, k);
    } else if (nb == 4) {
      st = TS_LAUNCH((qwen4_detail::router_sgate_bf16_kernel<4>), dim3(static_cast<unsigned>(n)), dim3(128), 0, stream,
                     w, xp, ldx, yp, ldy, nb, n, k);
    } else {
      st = TS_LAUNCH((qwen4_detail::router_sgate_bf16_kernel<8>), dim3(static_cast<unsigned>(n)), dim3(128), 0, stream,
                     w, xp, ldx, yp, ldy, nb, n, k);
    }
    TS_RETURN_IF_ERROR(st);
  }
  return Status::ok();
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
