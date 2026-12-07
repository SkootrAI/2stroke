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

// Fused HC silu_scale + FP8 (E4M3FN) up_proj + hc_mix_streams: 3 launches -> 1 launch.
// Grid: (div_up(width, 8), 1), Block: 128 (8 sub-warps of 16 lanes -> 8 output d per CTA, weight reused across B tokens).
template <int B>
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) hc_silu_up_mix_fp8_kernel(
    const uint16_t* h_norm, const uint16_t* hc_down, int ld_down, const uint8_t* up_w, const float* row_scale,
    HcFp8Segs seg, uint16_t* out, int ld_out, int tokens, int hc_count, int width, int hc_lowrank) {
  TS_SHARED __attribute__((aligned(16))) uint16_t s_x[B][512];
  const int tid = static_cast<int>(ts_thread_x());
  const float inv_c = 1.0f / static_cast<float>(hc_count);

  for (int b = 0; b < tokens; ++b) {
    const uint16_t* dp = hc_down + static_cast<size_t>(b) * ld_down;
    for (int k = tid; k < hc_lowrank; k += 128) {
      const float v = load_bf16(dp[k]) * inv_c;
      const float act = load_bf16(static_cast<uint16_t>(dev::to_bf16(dev::silu(v))));
      s_x[b][k] = ts_bit_cast<uint16_t>(ts_float_to_half(act));
    }
  }
  ts_barrier();

  const int sub = tid >> 4;
  const int slane = tid & 15;
  const int d = static_cast<int>(ts_block_x()) * 8 + sub;
  if (d >= width) return;

  float acc[B];
#pragma unroll
  for (int b = 0; b < B; ++b) acc[b] = 0.0f;

  if ((hc_lowrank & 15) == 0) {
    const int k16_end = hc_lowrank >> 4;
    for (int c = 0; c < hc_count; ++c) {
      const int row = c * width + d;
      const float sc = 256.0f * (row_scale ? row_scale[row] : hc_fp8_seg_scale(seg, row));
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

  if (slane == 0) {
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

// CUDA/Blackwell fused HC silu_scale + FP8 (E4M3FN) up_proj + hc_mix_streams.
// Uses hardware cvt.rn.f16x2.e4m3x2 + __hfma2 + ld.global.L1::evict_first.L2::256B.
// Grid: (div_up(width, THREADS / 16), 1), Block: THREADS (64 on >=96 SMs -> 512 CTAs; 128 on <96 SMs -> 256 CTAs).
template <int B, int THREADS>
TS_GLOBAL void TS_LAUNCH_BOUNDS(THREADS) hc_silu_up_mix_fp8_cuda_kernel(
    const uint16_t* h_norm, const uint16_t* hc_down, int ld_down, const uint8_t* up_w, const float* row_scale,
    HcFp8Segs seg, uint16_t* out, int ld_out, int tokens, int hc_count, int width, int hc_lowrank) {
  constexpr int kSubs = THREADS / 16;
  TS_SHARED __attribute__((aligned(16))) uint16_t s_x[B][512];
  const int tid = static_cast<int>(ts_thread_x());
  const float inv_c = 1.0f / static_cast<float>(hc_count);

  for (int b = 0; b < tokens; ++b) {
    const uint16_t* dp = hc_down + static_cast<size_t>(b) * ld_down;
    for (int k = tid; k < hc_lowrank; k += THREADS) {
      const float v = load_bf16(dp[k]) * inv_c;
      const float act = load_bf16(static_cast<uint16_t>(dev::to_bf16(dev::silu(v))));
      s_x[b][k] = ts_bit_cast<uint16_t>(__float2half_rn(act * kHcFp8H2InvScale));
    }
  }
  ts_barrier();

  const int sub = tid >> 4;
  const int slane = tid & 15;
  const int d = static_cast<int>(ts_block_x()) * kSubs + sub;
  if (d >= width) return;
  const unsigned hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;

  float acc[B];
#pragma unroll
  for (int b = 0; b < B; ++b) acc[b] = 0.0f;

  if (hc_count == 4 && hc_lowrank == 256) {
    // Issue all 4 stream weight loads up front so all 4 global loads overlap in flight.
    uint4 wv[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int row = c * width + d;
      wv[c] = hc_fp8_ld_evict_u4(reinterpret_cast<const uint4*>(up_w + static_cast<size_t>(row) * 256) + slane);
    }

    float acc0[4][B];
    float acc1[4][B];
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
      for (int b = 0; b < B; ++b) acc0[c][b] = acc1[c][b] = 0.0f;

    if constexpr (B == 1) {
      const uint4 x0 = reinterpret_cast<const uint4*>(s_x[0])[2 * slane];
      const uint4 x1 = reinterpret_cast<const uint4*>(s_x[0])[2 * slane + 1];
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
      for (int c = 0; c < 4; ++c) hc_fma_e4m3_16_h2(wv[c], xh, acc0[c][0], acc1[c][0]);
    } else if constexpr (B <= 4) {
      __half2 xh[B][8];
#pragma unroll
      for (int b = 0; b < B; ++b) {
        const int bb = (b < tokens) ? b : (tokens - 1);
        const uint4 x0 = reinterpret_cast<const uint4*>(s_x[bb])[2 * slane];
        const uint4 x1 = reinterpret_cast<const uint4*>(s_x[bb])[2 * slane + 1];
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
      for (int c = 0; c < 4; ++c) hc_fma_e4m3_16_h2_batch<B>(wv[c], xh, acc0[c], acc1[c]);
    } else {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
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
    for (int c = 0; c < 4; ++c) {
      const int row = c * width + d;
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
          const float hn = load_bf16(h_norm[(static_cast<size_t>(b) * 4 + c) * width + d]);
          acc[b] = fmaf(sigmoid_f(up_val), hn, acc[b]);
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

  if (slane == 0) {
#pragma unroll
    for (int b = 0; b < B; ++b) {
      if (b < tokens) {
        out[static_cast<size_t>(b) * ld_out + d] = static_cast<uint16_t>(dev::to_bf16(acc[b] * inv_c));
      }
    }
  }
}
#endif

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

// High-CTA BF16 router (+ stacked shared_expert_gate) GEMV:
// 1 CTA per output row (e.g. 257 CTAs for 256 experts + 1 shared gate), 128 threads splitting K.
// Reuses weight row across B tokens (B in {1, 2, 3, 4, 8}).
template <int B>
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) router_sgate_bf16_kernel(const uint16_t* w, const uint16_t* x, int ldx,
                                                              uint16_t* y, int ldy, int tokens, int n, int k) {
  const int row = static_cast<int>(ts_block_x());
  if (row >= n) return;
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;

  const uint16_t* wrow = w + static_cast<size_t>(row) * k;
  const int k8 = k >> 3;
  float acc[B];
#pragma unroll
  for (int b = 0; b < B; ++b) acc[b] = 0.0f;

  for (int i = tid; i < k8; i += 128) {
#if defined(TS_DEVICE_CUDA)
    const uint4 w0 = __ldcs(reinterpret_cast<const uint4*>(wrow) + i);
    const dev::u32x4 wv{w0.x, w0.y, w0.z, w0.w};
#else
    const dev::u32x4 wv = ts_nt_load(reinterpret_cast<const dev::u32x4*>(wrow) + i);
#endif
    const float f0 = __uint_as_float(wv[0] << 16);
    const float f1 = __uint_as_float(wv[0] & 0xffff0000u);
    const float f2 = __uint_as_float(wv[1] << 16);
    const float f3 = __uint_as_float(wv[1] & 0xffff0000u);
    const float f4 = __uint_as_float(wv[2] << 16);
    const float f5 = __uint_as_float(wv[2] & 0xffff0000u);
    const float f6 = __uint_as_float(wv[3] << 16);
    const float f7 = __uint_as_float(wv[3] & 0xffff0000u);
#pragma unroll
    for (int b = 0; b < B; ++b) {
      if (b < tokens) {
        const dev::u32x4 xv = reinterpret_cast<const dev::u32x4*>(x + static_cast<size_t>(b) * ldx)[i];
        float a = acc[b];
        a = fmaf(f0, __uint_as_float(xv[0] << 16), a);
        a = fmaf(f1, __uint_as_float(xv[0] & 0xffff0000u), a);
        a = fmaf(f2, __uint_as_float(xv[1] << 16), a);
        a = fmaf(f3, __uint_as_float(xv[1] & 0xffff0000u), a);
        a = fmaf(f4, __uint_as_float(xv[2] << 16), a);
        a = fmaf(f5, __uint_as_float(xv[2] & 0xffff0000u), a);
        a = fmaf(f6, __uint_as_float(xv[3] << 16), a);
        a = fmaf(f7, __uint_as_float(xv[3] & 0xffff0000u), a);
        acc[b] = a;
      }
    }
  }

  TS_SHARED float red[128 / TS_WARP_SIZE][B];
#pragma unroll
  for (int b = 0; b < B; ++b) {
    const float ws = ts_warp_sum(acc[b]);
    if (lane == 0) red[warp][b] = ws;
  }
  ts_barrier();
  if (tid < tokens) {
    float tot = 0.0f;
#pragma unroll
    for (int w_i = 0; w_i < 128 / TS_WARP_SIZE; ++w_i) tot += red[w_i][tid];
    y[static_cast<size_t>(tid) * ldy + row] = static_cast<uint16_t>(dev::to_bf16(tot));
  }
}

// Fast 1-warp (32-lane), zero-barrier, zero-SMEM top-k softmax for num_experts <= 256.
// Grid: (tokens), Block: 32 (1 warp per token; 8 experts per lane in registers).
TS_GLOBAL void TS_LAUNCH_BOUNDS(32) moe_topk_warp_kernel(const uint16_t* logits, int ld_logits, int32_t* topk_ids,
                                                         float* topk_weights, int tokens, int num_experts, int top_k,
                                                         int norm_topk_prob) {
  const int t = static_cast<int>(ts_block_x());
  const int lane = static_cast<int>(ts_thread_x());
  if (t >= tokens) return;

  const uint16_t* lp = logits + static_cast<size_t>(t) * ld_logits;
  float v[8];
  float mx = -1e38f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int e = lane + i * 32;
    const float lv = (e < num_experts) ? load_bf16(lp[e]) : -1e38f;
    v[i] = lv;
    if (lv > mx) mx = lv;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float o = ts_shfl_xor(mx, off);
    if (o > mx) mx = o;
  }

  float esum = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int e = lane + i * 32;
    const float ev = (e < num_experts) ? expf(v[i] - mx) : 0.0f;
    v[i] = ev;
    esum += ev;
  }
  const float inv_sum = 1.0f / ts_warp_sum(esum);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int e = lane + i * 32;
    v[i] = (e < num_experts) ? (v[i] * inv_sum) : -2.0f;
  }

  int32_t ids[16];
  float vals[16];
  float w_tot = 0.0f;
  for (int k = 0; k < top_k; ++k) {
    float bv = -2.0f;
    int32_t be = num_experts;
    int bi = -1;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int e = lane + i * 32;
      if (v[i] > bv || (v[i] == bv && e < be)) {
        bv = v[i];
        be = e;
        bi = i;
      }
    }
    float gv = bv;
    int32_t ge = be;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = ts_shfl_xor(gv, off);
      const int32_t oe = ts_shfl_xor(ge, off);
      if (ov > gv || (ov == gv && oe < ge)) {
        gv = ov;
        ge = oe;
      }
    }
    if (ge == be && bi >= 0) v[bi] = -2.0f;
    if (lane == 0) {
      ids[k] = ge;
      vals[k] = gv;
      w_tot += gv;
    }
  }

  if (lane == 0) {
    const float norm = (norm_topk_prob && w_tot > 0.0f) ? (1.0f / w_tot) : 1.0f;
    for (int k = 0; k < top_k; ++k) {
      topk_ids[static_cast<size_t>(t) * top_k + k] = ids[k];
      topk_weights[static_cast<size_t>(t) * top_k + k] = load_bf16(static_cast<uint16_t>(dev::to_bf16(vals[k] * norm)));
    }
  }
}

#if defined(TS_DEVICE_CUDA)
// Fast 8-warp (256-thread, 1 expert/thread) parallel top-k softmax for num_experts <= 256.
// Eliminates probs[512] SMEM, runs all 256 expf in parallel, uses 3-shuffle cross-warp reduction
// with double-buffered 8-slot candidate arrays (1 barrier per round instead of 2).
// Grid: (tokens), Block: 256.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) moe_topk_256_cuda_kernel(const uint16_t* logits, int ld_logits, int32_t* topk_ids,
                                                              float* topk_weights, int tokens, int num_experts,
                                                              int top_k, int norm_topk_prob) {
  const int t = static_cast<int>(ts_block_x());
  const int tid = static_cast<int>(ts_thread_x());
  if (t >= tokens) return;

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const uint16_t* lp = logits + static_cast<size_t>(t) * ld_logits;

  TS_SHARED float s_red[2][8];
  TS_SHARED float s_v[2][8];
  TS_SHARED int32_t s_e[2][8];

  // Step 1: parallel 8-warp global max (5 + 3 shuffles, 1 barrier).
  const float lv = (tid < num_experts) ? load_bf16(lp[tid]) : -1e38f;
  float mx = lv;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
  }
  if (lane == 0) s_red[0][warp] = mx;
  ts_barrier();
  float gmax = s_red[0][lane & 7];
#pragma unroll
  for (int off = 4; off > 0; off >>= 1) {
    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, off));
  }

  // Step 2: parallel 256-way expf + 8-warp sum (5 + 3 shuffles, 1 barrier).
  const float ev = (tid < num_experts) ? expf(lv - gmax) : 0.0f;
  const float wsum = ts_warp_sum(ev);
  if (lane == 0) s_red[1][warp] = wsum;
  ts_barrier();
  float total = s_red[1][lane & 7];
#pragma unroll
  for (int off = 4; off > 0; off >>= 1) {
    total += __shfl_xor_sync(0xffffffffu, total, off);
  }
  float my_p = (tid < num_experts) ? (ev * (1.0f / total)) : -2.0f;

  // Step 3: parallel 8-warp top-k selection with double-buffered candidate buffers (1 barrier/round).
  int32_t ids[16];
  float vals[16];
  float w_tot = 0.0f;
  for (int k = 0; k < top_k; ++k) {
    const int buf = k & 1;
    float bv = my_p;
    int32_t be = tid;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      const int32_t oe = __shfl_xor_sync(0xffffffffu, be, off);
      if (ov > bv || (ov == bv && oe < be)) {
        bv = ov;
        be = oe;
      }
    }
    if (lane == 0) {
      s_v[buf][warp] = bv;
      s_e[buf][warp] = be;
    }
    ts_barrier();

    float gv = s_v[buf][lane & 7];
    int32_t ge = s_e[buf][lane & 7];
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, gv, off);
      const int32_t oe = __shfl_xor_sync(0xffffffffu, ge, off);
      if (ov > gv || (ov == gv && oe < ge)) {
        gv = ov;
        ge = oe;
      }
    }
    if (tid == ge) my_p = -2.0f;
    if (tid == 0) {
      ids[k] = ge;
      vals[k] = gv;
      w_tot += gv;
    }
  }

  if (tid == 0) {
    const float norm = (norm_topk_prob && w_tot > 0.0f) ? (1.0f / w_tot) : 1.0f;
    for (int k = 0; k < top_k; ++k) {
      topk_ids[static_cast<size_t>(t) * top_k + k] = ids[k];
      topk_weights[static_cast<size_t>(t) * top_k + k] = load_bf16(static_cast<uint16_t>(dev::to_bf16(vals[k] * norm)));
    }
  }
}
#endif

// Fast 1-warp (32-lane), zero-barrier, zero-SMEM, zero-atomic expert packer for total_tk <= 64
// (covers tokens <= 8 with top_k == 8, i.e. spec=1..7).
// Writes expert_offsets[0] = n_active, expert_offsets[1 + idx] = (e << 16) | (start << 8) | count,
// and expert_tks[start .. start + count) = tk indices routed to expert e.
TS_GLOBAL void TS_LAUNCH_BOUNDS(32) moe_pack_smallb_warp_kernel(const int32_t* topk_ids, int total_tk, int num_experts,
                                                                int32_t* expert_offsets, int32_t* expert_tks) {
  const int lane = static_cast<int>(ts_thread_x());
  int e0 = (lane < total_tk) ? topk_ids[lane] : -1;
  if (e0 < 0 || e0 >= num_experts) e0 = -1;
  int e1 = (lane + 32 < total_tk) ? topk_ids[lane + 32] : -1;
  if (e1 < 0 || e1 >= num_experts) e1 = -1;

  uint32_t rem0 = ts_ballot(e0 >= 0);
  uint32_t rem1 = ts_ballot(e1 >= 0);
  const uint32_t below_mask = (1u << lane) - 1u;

  int n_active = 0;
  int start = 0;
  while ((rem0 | rem1) != 0u) {
    int e_cur;
    if (rem0 != 0u) {
      const int first_lane = __ffs(static_cast<int>(rem0)) - 1;
      e_cur = ts_shfl(e0, first_lane);
    } else {
      const int first_lane = __ffs(static_cast<int>(rem1)) - 1;
      e_cur = ts_shfl(e1, first_lane);
    }
    const uint32_t m0 = ts_ballot(e0 == e_cur) & rem0;
    const uint32_t m1 = ts_ballot(e1 == e_cur) & rem1;
    const int cnt0 = __popc(m0);
    const int cnt1 = __popc(m1);
    const int cnt = cnt0 + cnt1;

    if ((m0 >> lane) & 1u) {
      const int r0 = __popc(m0 & below_mask);
      expert_tks[start + r0] = lane;
    }
    if ((m1 >> lane) & 1u) {
      const int r1 = __popc(m1 & below_mask);
      expert_tks[start + cnt0 + r1] = lane + 32;
    }
    if (lane == 0) {
      expert_offsets[1 + n_active] = (e_cur << 16) | (start << 8) | cnt;
    }
    rem0 &= ~m0;
    rem1 &= ~m1;
    start += cnt;
    ++n_active;
  }
  if (lane == 0) expert_offsets[0] = n_active;
}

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

#if !defined(__CUDACC__)
// ---- ROCm Wave32 Sub-Wave NVFP4 MoE Decode & Small-B Verify Kernels (gfx1201 / gfx1151) ----

TS_DEVICE ts_half2_v q4_bf16x2_to_h2(uint32_t u) {
#if defined(__HIP_DEVICE_COMPILE__)
  return ts_bit_cast<ts_half2_v>(__builtin_amdgcn_cvt_pkrtz(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u)));
#else
  return ts_half2_v{static_cast<ts_f16>(ts_float_to_half(__uint_as_float(u << 16))),
                    static_cast<ts_f16>(ts_float_to_half(__uint_as_float(u & 0xffff0000u)))};
#endif
}

TS_DEVICE dev::u32x4 q4_bf16x8_to_h2x4(const dev::u32x4& xv) {
  dev::u32x4 out;
#pragma unroll
  for (int i = 0; i < 4; ++i) out[i] = ts_bit_cast<uint32_t>(q4_bf16x2_to_h2(xv[i]));
  return out;
}

// Branchless E2M1 pair -> FP16x2 scaled by 2^-14 (exact for all 16 E2M1 codes).
TS_DEVICE ts_half2_v q4_e2m1_pair_h2(uint32_t word, int j) {
  const uint32_t b = word >> (8 * j);
  const uint32_t u = ((b << 9) & 0x0e00u) | ((b << 12) & 0x8000u) | ((b << 21) & 0x0e000000u) | ((b << 24) & 0x80000000u);
  return ts_bit_cast<ts_half2_v>(u);
}

// Branchless E4M3 byte -> FP32 scaled by 2^-8 (caller folds 2^22 = 4194304.0f into global scale).
TS_DEVICE float q4_e4m3_fast_f(uint32_t b) {
  const uint32_t h = ((b & 0x7fu) << 7) | ((b & 0x80u) << 8);
  return ts_half_to_float(ts_bit_cast<ts_half>(static_cast<uint16_t>(h)));
}

TS_DEVICE void q4_issue_before(dev::u32x4& q) {
#if defined(__HIP_DEVICE_COMPILE__)
  __asm__ volatile("" : "+v"(q) : : "memory");
#else
  (void)q;
#endif
}

TS_DEVICE dev::u32x4 q4_load_w4(const dev::u32x4* p) {
  return ts_nt_load(p);
}

TS_DEVICE int q4_first_step(int id, int nsteps) {
  return static_cast<int>((static_cast<uint32_t>(id) * 2654435761u) >> 16) % nsteps;
}

constexpr bool q4_turned() {
#if defined(__gfx1151__)
  return true;
#else
  return false;
#endif
}

// 16 E2M1 weights (2x u32) dot 16 FP16 activations (2x u32x4) using v_dot2_f32_f16 with dual accumulators.
TS_DEVICE float nvfp4_u32x2_dot_h2x8(uint32_t w0, uint32_t w1, const dev::u32x4& x0, const dev::u32x4& x1) {
  float s0 = 0.0f;
  float s1 = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    s0 = ts_fdot2(ts_bit_cast<ts_half2_v>(x0[j]), q4_e2m1_pair_h2(w0, j), s0);
    s1 = ts_fdot2(ts_bit_cast<ts_half2_v>(x1[j]), q4_e2m1_pair_h2(w1, j), s1);
  }
  return s0 + s1;
}

TS_DEVICE float subwave16_sum(float v) {
  v += ts_shfl_xor(v, 8);
  v += ts_shfl_xor(v, 4);
  v += ts_shfl_xor(v, 2);
  v += ts_shfl_xor(v, 1);
  return v;
}

TS_DEVICE float subwave8_sum(float v) {
  v += ts_shfl_xor(v, 4);
  v += ts_shfl_xor(v, 2);
  v += ts_shfl_xor(v, 1);
  return v;
}

// Wave32 16-lane sub-wave NVFP4 decode gate_up + SiLU:
// 8 waves (256 threads) = 16 sub-waves of 16 lanes -> 16 output rows per block, 4 KB FP16 LDS for K=2048.
// Branchless E2M1/E4M3 decode + v_dot2_f32_f16 + 2-stage prefetch + gfx1151 K-stagger + NT weight loads.
// Grid: (div_up(moe_ffn, 16), tokens * top_k), Block: 256.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) moe_gate_up_silu_nvfp4_subwave_rocm_kernel(
    const uint16_t* x, int ldx, const uint8_t* w_codes, const uint8_t* w_scales, const float* w_gscales, int moe_ffn,
    int K, const int32_t* topk_ids, uint16_t* act, int tokens, int top_k) {
  TS_SHARED __attribute__((aligned(16))) uint16_t s_x[4096];
  const int tid = static_cast<int>(ts_thread_x());
  const int tk = static_cast<int>(ts_block_y());
  if (tk >= tokens * top_k) return;
  const int t = tk / top_k;
  const dev::u32x4* xp4 = reinterpret_cast<const dev::u32x4*>(x + static_cast<size_t>(t) * ldx);
  dev::u32x4* sx4 = reinterpret_cast<dev::u32x4*>(s_x);
  const int K8 = K >> 3;
  for (int c = tid; c < K8; c += 256) sx4[c] = q4_bf16x8_to_h2x4(xp4[c]);
  ts_barrier();

  const int sub = tid >> 4;
  const int slane = tid & 15;
  const int m = static_cast<int>(ts_block_x()) * 16 + sub;
  if (m >= moe_ffn) return;

  const int e = topk_ids[tk];
  const int N = 2 * moe_ffn;
  const int n_blocks = K >> 4;
  const int n_pairs = n_blocks >> 1;
  const uint8_t* wc = w_codes + static_cast<size_t>(e) * N * (K >> 1);
  const uint8_t* ws = w_scales + static_cast<size_t>(e) * N * n_blocks;
  const float gs = w_gscales[e] * 4194304.0f;
  const dev::u32x4* wg4 = reinterpret_cast<const dev::u32x4*>(wc + static_cast<size_t>(m) * (K >> 1));
  const dev::u32x4* wu4 = reinterpret_cast<const dev::u32x4*>(wc + static_cast<size_t>(moe_ffn + m) * (K >> 1));
  const uint16_t* wsg2 = reinterpret_cast<const uint16_t*>(ws + static_cast<size_t>(m) * n_blocks);
  const uint16_t* wsu2 = reinterpret_cast<const uint16_t*>(ws + static_cast<size_t>(moe_ffn + m) * n_blocks);

  float acc_g = 0.0f;
  float acc_u = 0.0f;
  const int nfull = n_pairs >> 4;
  constexpr bool kTurned = q4_turned();
  const int turn = (kTurned && nfull > 1) ? q4_first_step(tk * moe_ffn + m, nfull) : 0;
  auto step_p = [&](int it) -> int {
    int st = it;
    if constexpr (kTurned) {
      st += turn;
      if (st >= nfull) st -= nfull;
    }
    return (st << 4) + slane;
  };
  if (nfull > 0) {
    int p_cur = step_p(0);
    dev::u32x4 pg_cur = q4_load_w4(wg4 + p_cur);
    dev::u32x4 pu_cur = q4_load_w4(wu4 + p_cur);
    uint16_t sg_cur = wsg2[p_cur];
    uint16_t su_cur = wsu2[p_cur];
    for (int it = 0; it < nfull; ++it) {
      int p_nxt = p_cur;
      dev::u32x4 pg_nxt = {};
      dev::u32x4 pu_nxt = {};
      uint16_t sg_nxt = 0;
      uint16_t su_nxt = 0;
      if (it + 1 < nfull) {
        p_nxt = step_p(it + 1);
        pg_nxt = q4_load_w4(wg4 + p_nxt);
        pu_nxt = q4_load_w4(wu4 + p_nxt);
        sg_nxt = wsg2[p_nxt];
        su_nxt = wsu2[p_nxt];
      }
      q4_issue_before(pg_cur);
      q4_issue_before(pu_cur);
      const dev::u32x4 x0 = sx4[p_cur * 4];
      const dev::u32x4 x1 = sx4[p_cur * 4 + 1];
      const dev::u32x4 x2 = sx4[p_cur * 4 + 2];
      const dev::u32x4 x3 = sx4[p_cur * 4 + 3];
      const float sg0 = q4_e4m3_fast_f(sg_cur & 0xffu) * gs;
      const float sg1 = q4_e4m3_fast_f(sg_cur >> 8) * gs;
      const float su0 = q4_e4m3_fast_f(su_cur & 0xffu) * gs;
      const float su1 = q4_e4m3_fast_f(su_cur >> 8) * gs;
      const float dg0 = nvfp4_u32x2_dot_h2x8(pg_cur[0], pg_cur[1], x0, x1);
      const float dg1 = nvfp4_u32x2_dot_h2x8(pg_cur[2], pg_cur[3], x2, x3);
      const float du0 = nvfp4_u32x2_dot_h2x8(pu_cur[0], pu_cur[1], x0, x1);
      const float du1 = nvfp4_u32x2_dot_h2x8(pu_cur[2], pu_cur[3], x2, x3);
      acc_g = fmaf(sg0, dg0, fmaf(sg1, dg1, acc_g));
      acc_u = fmaf(su0, du0, fmaf(su1, du1, acc_u));
      p_cur = p_nxt;
      pg_cur = pg_nxt;
      pu_cur = pu_nxt;
      sg_cur = sg_nxt;
      su_cur = su_nxt;
    }
  }
  const int p_tail = (nfull << 4) + slane;
  if (p_tail < n_pairs) {
    const dev::u32x4 pg = q4_load_w4(wg4 + p_tail);
    const dev::u32x4 pu = q4_load_w4(wu4 + p_tail);
    const uint16_t sg2 = wsg2[p_tail];
    const uint16_t su2 = wsu2[p_tail];
    const dev::u32x4 x0 = sx4[p_tail * 4];
    const dev::u32x4 x1 = sx4[p_tail * 4 + 1];
    const dev::u32x4 x2 = sx4[p_tail * 4 + 2];
    const dev::u32x4 x3 = sx4[p_tail * 4 + 3];
    acc_g = fmaf(q4_e4m3_fast_f(sg2 & 0xffu) * gs, nvfp4_u32x2_dot_h2x8(pg[0], pg[1], x0, x1),
                 fmaf(q4_e4m3_fast_f(sg2 >> 8) * gs, nvfp4_u32x2_dot_h2x8(pg[2], pg[3], x2, x3), acc_g));
    acc_u = fmaf(q4_e4m3_fast_f(su2 & 0xffu) * gs, nvfp4_u32x2_dot_h2x8(pu[0], pu[1], x0, x1),
                 fmaf(q4_e4m3_fast_f(su2 >> 8) * gs, nvfp4_u32x2_dot_h2x8(pu[2], pu[3], x2, x3), acc_u));
  }
  const float g = subwave16_sum(acc_g);
  const float u = subwave16_sum(acc_u);
  if (slane == 0) {
    act[static_cast<size_t>(tk) * moe_ffn + m] = static_cast<uint16_t>(dev::to_bf16(dev::silu(g) * u));
  }
}

// Wave32 8-lane sub-wave NVFP4 decode down_proj + top_k combine + shared_expert_gate:
// 4 waves (128 threads) = 16 sub-waves of 8 lanes -> 16 output rows per block, 8 KB FP16 LDS for 8*512.
// Avoids 256-block cliff on gfx1201 (gridDim.x = 128 for width = 2048), halves s_act traffic, uses v_dot2_f32_f16.
// Grid: (div_up(width, 16), tokens), Block: 128.
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) moe_down_combine_nvfp4_subwave_rocm_kernel(
    const uint16_t* act, const uint8_t* w_codes, const uint8_t* w_scales, const float* w_gscales, int width,
    int moe_ffn, const int32_t* topk_ids, const float* topk_weights, const uint16_t* shared_out, int ld_shared,
    const uint16_t* shared_gate_logit, int ld_sgate, uint16_t* out, int ld_out, int tokens, int top_k) {
  TS_SHARED __attribute__((aligned(16))) uint16_t s_act[4096];
  const int tid = static_cast<int>(ts_thread_x());
  const int t = static_cast<int>(ts_block_y());
  if (t >= tokens) return;

  const dev::u32x4* ap4 = reinterpret_cast<const dev::u32x4*>(act + static_cast<size_t>(t) * top_k * moe_ffn);
  dev::u32x4* sa4 = reinterpret_cast<dev::u32x4*>(s_act);
  const int tot8 = (top_k * moe_ffn) >> 3;
  for (int c = tid; c < tot8; c += 128) sa4[c] = q4_bf16x8_to_h2x4(ap4[c]);
  ts_barrier();

  const int sub = tid >> 3;
  const int slane = tid & 7;
  const int d = static_cast<int>(ts_block_x()) * 16 + sub;
  if (d >= width) return;

  const int n_blocks = moe_ffn >> 4;
  const int n_pairs = n_blocks >> 1;
  const size_t row_cbytes = static_cast<size_t>(moe_ffn >> 1);
  const size_t row_sbytes = static_cast<size_t>(n_blocks);
  float lane_acc = 0.0f;

  if (moe_ffn == 512 && top_k > 0) {
    // Fast path: 16 pairs = 2x 128-bit loads per lane, 2-stage prefetch across top_k experts.
    constexpr bool kTurned = q4_turned();
    const int turn = (kTurned && top_k > 1) ? q4_first_step(d, top_k) : 0;
    auto step_k = [&](int it) -> int {
      int k = it;
      if constexpr (kTurned) {
        k += turn;
        if (k >= top_k) k -= top_k;
      }
      return k;
    };
    int k_cur = step_k(0);
    int e_cur = topk_ids[t * top_k + k_cur];
    float w_cur = topk_weights[t * top_k + k_cur] * w_gscales[e_cur] * 4194304.0f;
    size_t r_cur = static_cast<size_t>(e_cur) * width + d;
    const dev::u32x4* wc4 = reinterpret_cast<const dev::u32x4*>(w_codes + r_cur * row_cbytes);
    const uint16_t* ws2 = reinterpret_cast<const uint16_t*>(w_scales + r_cur * row_sbytes);
    dev::u32x4 p0_cur = q4_load_w4(wc4 + slane);
    dev::u32x4 p1_cur = q4_load_w4(wc4 + slane + 8);
    uint16_t s0_cur = ws2[slane];
    uint16_t s1_cur = ws2[slane + 8];

    for (int it = 0; it < top_k; ++it) {
      int k_nxt = k_cur;
      dev::u32x4 p0_nxt = {};
      dev::u32x4 p1_nxt = {};
      uint16_t s0_nxt = 0;
      uint16_t s1_nxt = 0;
      float w_nxt = 0.0f;
      if (it + 1 < top_k) {
        k_nxt = step_k(it + 1);
        const int tk_n = t * top_k + k_nxt;
        const int e_n = topk_ids[tk_n];
        w_nxt = topk_weights[tk_n] * w_gscales[e_n] * 4194304.0f;
        const size_t r_n = static_cast<size_t>(e_n) * width + d;
        const dev::u32x4* wc4_n = reinterpret_cast<const dev::u32x4*>(w_codes + r_n * row_cbytes);
        const uint16_t* ws2_n = reinterpret_cast<const uint16_t*>(w_scales + r_n * row_sbytes);
        p0_nxt = q4_load_w4(wc4_n + slane);
        p1_nxt = q4_load_w4(wc4_n + slane + 8);
        s0_nxt = ws2_n[slane];
        s1_nxt = ws2_n[slane + 8];
      }
      q4_issue_before(p0_cur);
      q4_issue_before(p1_cur);
      const dev::u32x4* sa_k = sa4 + k_cur * 64;
      const int idx0 = slane * 4;
      const int idx1 = (slane + 8) * 4;
      const float d00 = nvfp4_u32x2_dot_h2x8(p0_cur[0], p0_cur[1], sa_k[idx0], sa_k[idx0 + 1]);
      const float d01 = nvfp4_u32x2_dot_h2x8(p0_cur[2], p0_cur[3], sa_k[idx0 + 2], sa_k[idx0 + 3]);
      const float d10 = nvfp4_u32x2_dot_h2x8(p1_cur[0], p1_cur[1], sa_k[idx1], sa_k[idx1 + 1]);
      const float d11 = nvfp4_u32x2_dot_h2x8(p1_cur[2], p1_cur[3], sa_k[idx1 + 2], sa_k[idx1 + 3]);
      float esum = q4_e4m3_fast_f(s0_cur & 0xffu) * d00;
      esum = fmaf(q4_e4m3_fast_f(s0_cur >> 8), d01, esum);
      esum = fmaf(q4_e4m3_fast_f(s1_cur & 0xffu), d10, esum);
      esum = fmaf(q4_e4m3_fast_f(s1_cur >> 8), d11, esum);
      lane_acc = fmaf(w_cur, esum, lane_acc);
      k_cur = k_nxt;
      p0_cur = p0_nxt;
      p1_cur = p1_nxt;
      s0_cur = s0_nxt;
      s1_cur = s1_nxt;
      w_cur = w_nxt;
    }
  } else {
    for (int k = 0; k < top_k; ++k) {
      const int tk = t * top_k + k;
      const int e = topk_ids[tk];
      const float w_tok = topk_weights[tk] * w_gscales[e] * 4194304.0f;
      const size_t row_idx = static_cast<size_t>(e) * width + d;
      const dev::u32x4* wc4 = reinterpret_cast<const dev::u32x4*>(w_codes + row_idx * row_cbytes);
      const uint16_t* ws2 = reinterpret_cast<const uint16_t*>(w_scales + row_idx * row_sbytes);
      const dev::u32x4* sa_k = sa4 + k * (moe_ffn >> 3);
      for (int p = slane; p < n_pairs; p += 8) {
        const dev::u32x4 pd = q4_load_w4(wc4 + p);
        const uint16_t sd = ws2[p];
        const float d0 = nvfp4_u32x2_dot_h2x8(pd[0], pd[1], sa_k[p * 4], sa_k[p * 4 + 1]);
        const float d1 = nvfp4_u32x2_dot_h2x8(pd[2], pd[3], sa_k[p * 4 + 2], sa_k[p * 4 + 3]);
        const float bs0 = q4_e4m3_fast_f(sd & 0xffu) * w_tok;
        const float bs1 = q4_e4m3_fast_f(sd >> 8) * w_tok;
        lane_acc = fmaf(bs0, d0, fmaf(bs1, d1, lane_acc));
      }
    }
  }

  float acc = subwave8_sum(lane_acc);
  if (slane == 0) {
    if (shared_out && shared_gate_logit) {
      const float sg = sigmoid_f(load_bf16(shared_gate_logit[static_cast<size_t>(t) * ld_sgate]));
      acc = fmaf(sg, load_bf16(shared_out[static_cast<size_t>(t) * ld_shared + d]), acc);
    }
    out[static_cast<size_t>(t) * ld_out + d] = static_cast<uint16_t>(dev::to_bf16(acc));
  }
}

// Compact single-block expert packer for small-B verify (tokens in 2..16, total_tk < 256, total_tk <= num_experts):
// Writes expert_offsets[0] = n_active, expert_offsets[1 + idx] = (e << 16) | (start << 8) | count,
// and expert_tks[start .. start + count) = tk indices routed to expert e.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) moe_pack_smallb_rocm_kernel(const int32_t* topk_ids, int total_tk, int num_experts,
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
    int32_t n_active = 0;
    for (int e = 0; e < num_experts; ++e) {
      const int32_t cnt = s_counts[e];
      s_cursor[e] = sum;
      if (cnt > 0) {
        expert_offsets[1 + n_active] = (e << 16) | (sum << 8) | cnt;
        ++n_active;
      }
      sum += cnt;
    }
    expert_offsets[0] = n_active;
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

// Small-B (B = 2..16) expert-grouped NVFP4 gate_up + SiLU:
// Reuses each active expert's weight loads across up to 4 tokens sharing that expert.
// Grid: (div_up(moe_ffn, 8), total_tk), Block: 128 (8 sub-waves of 16 lanes).
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) moe_gate_up_silu_smallb_rocm_kernel(
    const uint16_t* x, int ldx, const uint8_t* w_codes, const uint8_t* w_scales, const float* w_gscales, int moe_ffn,
    int K, int top_k, const int32_t* expert_offsets, const int32_t* expert_tks, uint16_t* act) {
  const int by = static_cast<int>(ts_block_y());
  const int n_active = expert_offsets[0];
  if (by >= n_active) return;

  const int32_t desc = expert_offsets[1 + by];
  const int e = (desc >> 16) & 0xffff;
  const int start = (desc >> 8) & 0xff;
  const int count = desc & 0xff;

  TS_SHARED __attribute__((aligned(16))) uint16_t s_x[4][2048];
  TS_SHARED int32_t s_tk[4];

  const int tid = static_cast<int>(ts_thread_x());
  const int sub = tid >> 4;
  const int slane = tid & 15;
  const int m = static_cast<int>(ts_block_x()) * 8 + sub;

  const int N = 2 * moe_ffn;
  const int n_blocks = K >> 4;
  const int n_pairs = n_blocks >> 1;
  const int K8 = K >> 3;
  const uint8_t* wc = w_codes + static_cast<size_t>(e) * N * (K >> 1);
  const uint8_t* ws = w_scales + static_cast<size_t>(e) * N * n_blocks;
  const float gs = w_gscales[e] * 4194304.0f;
  const int mr = (m < moe_ffn) ? m : (moe_ffn - 1);
  const dev::u32x4* wg4 = reinterpret_cast<const dev::u32x4*>(wc + static_cast<size_t>(mr) * (K >> 1));
  const dev::u32x4* wu4 = reinterpret_cast<const dev::u32x4*>(wc + static_cast<size_t>(moe_ffn + mr) * (K >> 1));
  const uint16_t* wsg2 = reinterpret_cast<const uint16_t*>(ws + static_cast<size_t>(mr) * n_blocks);
  const uint16_t* wsu2 = reinterpret_cast<const uint16_t*>(ws + static_cast<size_t>(moe_ffn + mr) * n_blocks);

  for (int c0 = 0; c0 < count; c0 += 4) {
    const int nc = (count - c0 < 4) ? (count - c0) : 4;
    if (tid < nc) s_tk[tid] = expert_tks[start + c0 + tid];
    ts_barrier();

    for (int c = 0; c < nc; ++c) {
      const int tok = s_tk[c] / top_k;
      const dev::u32x4* xp4 = reinterpret_cast<const dev::u32x4*>(x + static_cast<size_t>(tok) * ldx);
      dev::u32x4* sx4 = reinterpret_cast<dev::u32x4*>(s_x[c]);
      for (int i = tid; i < K8; i += 128) sx4[i] = q4_bf16x8_to_h2x4(xp4[i]);
    }
    ts_barrier();

    if (m < moe_ffn) {
      if (nc == 1) {
        const dev::u32x4* sx4 = reinterpret_cast<const dev::u32x4*>(s_x[0]);
        float acc_g = 0.0f;
        float acc_u = 0.0f;
        int p = slane;
        if (p < n_pairs) {
          dev::u32x4 pg_cur = q4_load_w4(wg4 + p);
          dev::u32x4 pu_cur = q4_load_w4(wu4 + p);
          uint16_t sg_cur = wsg2[p];
          uint16_t su_cur = wsu2[p];
          for (; p < n_pairs; p += 16) {
            const int pn = p + 16;
            dev::u32x4 pg_nxt = {};
            dev::u32x4 pu_nxt = {};
            uint16_t sg_nxt = 0;
            uint16_t su_nxt = 0;
            if (pn < n_pairs) {
              pg_nxt = q4_load_w4(wg4 + pn);
              pu_nxt = q4_load_w4(wu4 + pn);
              sg_nxt = wsg2[pn];
              su_nxt = wsu2[pn];
            }
            q4_issue_before(pg_cur);
            q4_issue_before(pu_cur);
            const dev::u32x4 x0 = sx4[p * 4];
            const dev::u32x4 x1 = sx4[p * 4 + 1];
            const dev::u32x4 x2 = sx4[p * 4 + 2];
            const dev::u32x4 x3 = sx4[p * 4 + 3];
            const float sg0 = q4_e4m3_fast_f(sg_cur & 0xffu) * gs;
            const float sg1 = q4_e4m3_fast_f(sg_cur >> 8) * gs;
            const float su0 = q4_e4m3_fast_f(su_cur & 0xffu) * gs;
            const float su1 = q4_e4m3_fast_f(su_cur >> 8) * gs;
            const float dg0 = nvfp4_u32x2_dot_h2x8(pg_cur[0], pg_cur[1], x0, x1);
            const float dg1 = nvfp4_u32x2_dot_h2x8(pg_cur[2], pg_cur[3], x2, x3);
            const float du0 = nvfp4_u32x2_dot_h2x8(pu_cur[0], pu_cur[1], x0, x1);
            const float du1 = nvfp4_u32x2_dot_h2x8(pu_cur[2], pu_cur[3], x2, x3);
            acc_g = fmaf(sg0, dg0, fmaf(sg1, dg1, acc_g));
            acc_u = fmaf(su0, du0, fmaf(su1, du1, acc_u));
            pg_cur = pg_nxt;
            pu_cur = pu_nxt;
            sg_cur = sg_nxt;
            su_cur = su_nxt;
          }
        }
        const float g = subwave16_sum(acc_g);
        const float u = subwave16_sum(acc_u);
        if (slane == 0) {
          act[static_cast<size_t>(s_tk[0]) * moe_ffn + m] = static_cast<uint16_t>(dev::to_bf16(dev::silu(g) * u));
        }
      } else {
        float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int p = slane;
        if (p < n_pairs) {
          dev::u32x4 pg_cur = q4_load_w4(wg4 + p);
          dev::u32x4 pu_cur = q4_load_w4(wu4 + p);
          uint16_t sg_cur = wsg2[p];
          uint16_t su_cur = wsu2[p];
          for (; p < n_pairs; p += 16) {
            const int pn = p + 16;
            dev::u32x4 pg_nxt = {};
            dev::u32x4 pu_nxt = {};
            uint16_t sg_nxt = 0;
            uint16_t su_nxt = 0;
            if (pn < n_pairs) {
              pg_nxt = q4_load_w4(wg4 + pn);
              pu_nxt = q4_load_w4(wu4 + pn);
              sg_nxt = wsg2[pn];
              su_nxt = wsu2[pn];
            }
            q4_issue_before(pg_cur);
            q4_issue_before(pu_cur);
            const float sg0 = q4_e4m3_fast_f(sg_cur & 0xffu) * gs;
            const float sg1 = q4_e4m3_fast_f(sg_cur >> 8) * gs;
            const float su0 = q4_e4m3_fast_f(su_cur & 0xffu) * gs;
            const float su1 = q4_e4m3_fast_f(su_cur >> 8) * gs;
            for (int c = 0; c < nc; ++c) {
              const dev::u32x4* sx4 = reinterpret_cast<const dev::u32x4*>(s_x[c]);
              const dev::u32x4 x0 = sx4[p * 4];
              const dev::u32x4 x1 = sx4[p * 4 + 1];
              const dev::u32x4 x2 = sx4[p * 4 + 2];
              const dev::u32x4 x3 = sx4[p * 4 + 3];
              const float dg0 = nvfp4_u32x2_dot_h2x8(pg_cur[0], pg_cur[1], x0, x1);
              const float dg1 = nvfp4_u32x2_dot_h2x8(pg_cur[2], pg_cur[3], x2, x3);
              const float du0 = nvfp4_u32x2_dot_h2x8(pu_cur[0], pu_cur[1], x0, x1);
              const float du1 = nvfp4_u32x2_dot_h2x8(pu_cur[2], pu_cur[3], x2, x3);
              acc_g[c] = fmaf(sg0, dg0, fmaf(sg1, dg1, acc_g[c]));
              acc_u[c] = fmaf(su0, du0, fmaf(su1, du1, acc_u[c]));
            }
            pg_cur = pg_nxt;
            pu_cur = pu_nxt;
            sg_cur = sg_nxt;
            su_cur = su_nxt;
          }
        }
        for (int c = 0; c < nc; ++c) {
          const float g = subwave16_sum(acc_g[c]);
          const float u = subwave16_sum(acc_u[c]);
          if (slane == 0) {
            act[static_cast<size_t>(s_tk[c]) * moe_ffn + m] = static_cast<uint16_t>(dev::to_bf16(dev::silu(g) * u));
          }
        }
      }
    }
    if (c0 + 4 < count) ts_barrier();
  }
}

// Small-B (B = 2..16) expert-grouped NVFP4 down_proj:
// Reuses each active expert's down weight loads across up to 4 tokens sharing that expert.
// Grid: (div_up(width, 16), total_tk), Block: 128 (16 sub-waves of 8 lanes).
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) moe_down_smallb_rocm_kernel(
    const uint16_t* act, const uint8_t* w_codes, const uint8_t* w_scales, const float* w_gscales, int width,
    int moe_ffn, int top_k, const float* topk_weights, const int32_t* expert_offsets, const int32_t* expert_tks,
    float* down_accum) {
  const int by = static_cast<int>(ts_block_y());
  const int n_active = expert_offsets[0];
  if (by >= n_active) return;

  const int32_t desc = expert_offsets[1 + by];
  const int e = (desc >> 16) & 0xffff;
  const int start = (desc >> 8) & 0xff;
  const int count = desc & 0xff;

  TS_SHARED __attribute__((aligned(16))) uint16_t s_act[4][1024];
  TS_SHARED int32_t s_tk[4];
  TS_SHARED int32_t s_tok[4];
  TS_SHARED float s_wt[4];

  const int tid = static_cast<int>(ts_thread_x());
  const int sub = tid >> 3;
  const int slane = tid & 7;
  const int d = static_cast<int>(ts_block_x()) * 16 + sub;

  const int n_blocks = moe_ffn >> 4;
  const int n_pairs = n_blocks >> 1;
  const int M8 = moe_ffn >> 3;
  const float gs = w_gscales[e] * 4194304.0f;
  const int dr = (d < width) ? d : (width - 1);
  const size_t row_idx = static_cast<size_t>(e) * width + dr;
  const dev::u32x4* wc4 = reinterpret_cast<const dev::u32x4*>(w_codes + row_idx * static_cast<size_t>(moe_ffn >> 1));
  const uint16_t* ws2 = reinterpret_cast<const uint16_t*>(w_scales + row_idx * static_cast<size_t>(n_blocks));

  for (int c0 = 0; c0 < count; c0 += 4) {
    const int nc = (count - c0 < 4) ? (count - c0) : 4;
    if (tid < nc) {
      const int tk = expert_tks[start + c0 + tid];
      s_tk[tid] = tk;
      s_tok[tid] = tk / top_k;
      s_wt[tid] = topk_weights[tk] * gs;
    }
    ts_barrier();

    for (int c = 0; c < nc; ++c) {
      const dev::u32x4* ap4 = reinterpret_cast<const dev::u32x4*>(act + static_cast<size_t>(s_tk[c]) * moe_ffn);
      dev::u32x4* sa4 = reinterpret_cast<dev::u32x4*>(s_act[c]);
      for (int i = tid; i < M8; i += 128) sa4[i] = q4_bf16x8_to_h2x4(ap4[i]);
    }
    ts_barrier();

    if (d < width) {
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      int p = slane;
      if (p < n_pairs) {
        dev::u32x4 pd_cur = q4_load_w4(wc4 + p);
        uint16_t sd_cur = ws2[p];
        for (; p < n_pairs; p += 8) {
          const int pn = p + 8;
          dev::u32x4 pd_nxt = {};
          uint16_t sd_nxt = 0;
          if (pn < n_pairs) {
            pd_nxt = q4_load_w4(wc4 + pn);
            sd_nxt = ws2[pn];
          }
          q4_issue_before(pd_cur);
          const float s0 = q4_e4m3_fast_f(sd_cur & 0xffu);
          const float s1 = q4_e4m3_fast_f(sd_cur >> 8);
          for (int c = 0; c < nc; ++c) {
            const dev::u32x4* sa4 = reinterpret_cast<const dev::u32x4*>(s_act[c]);
            const float d0 = nvfp4_u32x2_dot_h2x8(pd_cur[0], pd_cur[1], sa4[p * 4], sa4[p * 4 + 1]);
            const float d1 = nvfp4_u32x2_dot_h2x8(pd_cur[2], pd_cur[3], sa4[p * 4 + 2], sa4[p * 4 + 3]);
            acc[c] = fmaf(s0, d0, fmaf(s1, d1, acc[c]));
          }
          pd_cur = pd_nxt;
          sd_cur = sd_nxt;
        }
      }
      for (int c = 0; c < nc; ++c) {
        const float v = subwave8_sum(acc[c]);
        if (slane == 0) {
          atomicAdd(&down_accum[static_cast<size_t>(s_tok[c]) * width + d], s_wt[c] * v);
        }
      }
    }
    if (c0 + 4 < count) ts_barrier();
  }
}
#endif  // !defined(__CUDACC__)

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
#if !defined(__CUDACC__)
        dx32[0] = ts_bit_cast<uint32_t>(q4_bf16x2_to_h2(v0));
        dx32[1] = ts_bit_cast<uint32_t>(q4_bf16x2_to_h2(v1));
#else
        const ts_f16 h0 = ts_float_to_half(__uint_as_float(v0 << 16));
        const ts_f16 h1 = ts_float_to_half(__uint_as_float(v0 & 0xffff0000u));
        const ts_f16 h2 = ts_float_to_half(__uint_as_float(v1 << 16));
        const ts_f16 h3 = ts_float_to_half(__uint_as_float(v1 & 0xffff0000u));
        dx32[0] = static_cast<uint32_t>(ts_bit_cast<uint16_t>(h0)) |
                  (static_cast<uint32_t>(ts_bit_cast<uint16_t>(h1)) << 16);
        dx32[1] = static_cast<uint32_t>(ts_bit_cast<uint16_t>(h2)) |
                  (static_cast<uint32_t>(ts_bit_cast<uint16_t>(h3)) << 16);
#endif
      } else {
        dx32[0] = 0u;
        dx32[1] = 0u;
      }
    }
    const int b_idx = (k0 >> 4) + blk;
#if !defined(__CUDACC__)
    const ts_half2_v h2_sg = splat_h2(q4_e4m3_fast_f(ws_g[b_idx]) * 256.0f);
    const ts_half2_v h2_su = splat_h2(q4_e4m3_fast_f(ws_u[b_idx]) * 256.0f);
#else
    const ts_half2_v h2_sg = splat_h2(e4m3_f(ws_g[b_idx]));
    const ts_half2_v h2_su = splat_h2(e4m3_f(ws_u[b_idx]));
#endif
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
#if !defined(__CUDACC__)
        da32[0] = ts_bit_cast<uint32_t>(q4_bf16x2_to_h2(v0));
        da32[1] = ts_bit_cast<uint32_t>(q4_bf16x2_to_h2(v1));
#else
        const ts_f16 h0 = ts_float_to_half(__uint_as_float(v0 << 16));
        const ts_f16 h1 = ts_float_to_half(__uint_as_float(v0 & 0xffff0000u));
        const ts_f16 h2 = ts_float_to_half(__uint_as_float(v1 << 16));
        const ts_f16 h3 = ts_float_to_half(__uint_as_float(v1 & 0xffff0000u));
        da32[0] = static_cast<uint32_t>(ts_bit_cast<uint16_t>(h0)) |
                  (static_cast<uint32_t>(ts_bit_cast<uint16_t>(h1)) << 16);
        da32[1] = static_cast<uint32_t>(ts_bit_cast<uint16_t>(h2)) |
                  (static_cast<uint32_t>(ts_bit_cast<uint16_t>(h3)) << 16);
#endif
      } else {
        da32[0] = 0u;
        da32[1] = 0u;
      }
    }
    const int b_idx = (k0 >> 4) + blk;
#if !defined(__CUDACC__)
    const ts_half2_v h2_sd = splat_h2(q4_e4m3_fast_f(ws[b_idx]) * 256.0f);
#else
    const ts_half2_v h2_sd = splat_h2(e4m3_f(ws[b_idx]));
#endif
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

TS_DEVICE void q4_cp_async_4_ca(void* dst_smem, const void* src_gmem) {
  const uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(s_addr), "l"(src_gmem) : "memory");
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
  int r, b;
  if ((n_blocks & (n_blocks - 1)) == 0) {
    const int sh = __ffs(n_blocks) - 1;
    r = static_cast<int>(idx >> sh);
    b = static_cast<int>(idx & static_cast<size_t>(n_blocks - 1));
  } else {
    r = static_cast<int>(idx / static_cast<size_t>(n_blocks));
    b = static_cast<int>(idx - static_cast<size_t>(r) * static_cast<size_t>(n_blocks));
  }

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

// Blackwell sm_120a native FP4 Tensor Core MMA grouped gate_up + SiLU (BM=64 or 128, BN=64, BK=128, 2-stage cp.async).
// 8 warps/block (256 threads: warps 0..3 compute gate, warps 4..7 compute up; 27.5 KB smem for BM=64 -> 3 blocks/SM,
// 37.0 KB smem for BM=128 -> 2 blocks/SM, halving weight reloads for large prefill).
// Supports m_splits parallel token-tile splits per expert (by = e * m_splits + m_split) for L2 weight sharing
// and shorter hot-expert tails.
// Grid: (div_up(moe_ffn, 64), num_experts * m_splits), Block: 8 * 32 = 256 threads.
template <int kBM>
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) moe_gate_up_silu_grouped_fp4mma_kernel(
    const uint8_t* x_fp4, const uint8_t* x_sc, const uint8_t* w_codes, const uint8_t* w_scales, const float* w_gscales,
    int moe_ffn, int K, int top_k, int m_splits, const int32_t* expert_offsets, const int32_t* expert_tks,
    uint16_t* act) {
#if TS_QWEN4_FP4_MMA
  const int by = static_cast<int>(ts_block_y());
  const int e = (m_splits > 1) ? (by / m_splits) : by;
  const int m_split = (m_splits > 1) ? (by - e * m_splits) : 0;
  const int start = expert_offsets[e] + m_split * kBM;
  const int end = expert_offsets[e + 1];
  if (start >= end) return;

  constexpr int kMTiles = kBM / 16;
  constexpr int kRowPasses = kBM / 64;
  union BsOrUp {
    uint32_t fp4[2][8][2][2][16][4];  // 16 KB (stage, warp, sub, half, row, u32x4)
    float up_acc[4][4][8][32];        // 16 KB (w_col, lm, el, lane) - bank-conflict-free epilogue handoff
  };
  TS_SHARED alignas(128) uint32_t xs_fp4[2][2][2][kBM][4];  // 8 KB (BM=64) or 16 KB (BM=128)
  TS_SHARED alignas(128) BsOrUp bs_buf;                     // 16 KB
  TS_SHARED alignas(8) uint32_t xs_sc[2][kBM][2];           // 1 KB or 2 KB (8B per row -> single cp.async.8)
  TS_SHARED alignas(8) uint32_t bs_sc[2][8][16][2];         // 2 KB
  TS_SHARED int32_t s_tk[kBM];
  TS_SHARED int32_t s_tok[kBM];

  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int is_up = warp >> 2;
  const int w_col = warp & 3;
  const int ld_r = lane & 15;
  const int ld_h = lane >> 4;
  const int g_lane = lane >> 2;
  const int t4_lane = lane & 3;
  const int m0 = static_cast<int>(ts_block_x()) * 64 + w_col * 16;
  const int N = 2 * moe_ffn;
  const int n_blocks = K / 16;
  const int n_steps = K / 128;
  const uint8_t* wc_base = w_codes + static_cast<size_t>(e) * N * (K / 2);
  const uint8_t* ws_base = w_scales + static_cast<size_t>(e) * N * n_blocks;
  const float gs = w_gscales[e];

  const int row_off = is_up ? moe_ffn : 0;
  const int w_r = lane >> 2;
  const int w_c = lane & 3;
  const int w_sub = w_c >> 1;
  const int w_half = w_c & 1;
  const int row_0 = (m0 + w_r < moe_ffn) ? (m0 + w_r) : (moe_ffn - 1);
  const int row_1 = (m0 + 8 + w_r < moe_ffn) ? (m0 + 8 + w_r) : (moe_ffn - 1);
  const uint8_t* wc_p0 = wc_base + static_cast<size_t>(row_off + row_0) * (K / 2) + w_c * 16;
  const uint8_t* wc_p1 = wc_base + static_cast<size_t>(row_off + row_1) * (K / 2) + w_c * 16;

  const int sc_row = (m0 + ld_r < moe_ffn) ? (m0 + ld_r) : (moe_ffn - 1);
  const uint8_t* ws_row = ws_base + static_cast<size_t>(row_off + sc_row) * n_blocks;

  // 256 threads: q_row in 0..63, q_c in 0..3 -> each thread copies 16B FP4 per row-pass + (q_c==0) 8B scale.
  const int q_row = tid >> 2;
  const int q_c = tid & 3;
  const int q_sub = q_c >> 1;
  const int q_half = q_c & 1;
  const bool act_vec2_ok = ((moe_ffn & 1) == 0) && ((reinterpret_cast<uintptr_t>(act) & 3u) == 0u);
  const int m_step = kBM * m_splits;
  const int sc_lane_row = g_lane + ((t4_lane & 1) ? 8 : 0);

  for (int i = start; i < end; i += m_step) {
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

    const uint8_t* x_fp4_row[kRowPasses];
    const uint8_t* x_sc_row[kRowPasses];
#pragma unroll
    for (int rp = 0; rp < kRowPasses; ++rp) {
      const int row = rp * 64 + q_row;
      const int tok = (row < nt) ? s_tok[row] : -1;
      x_fp4_row[rp] = (tok >= 0) ? (x_fp4 + static_cast<size_t>(tok) * (K >> 1) + q_c * 16) : nullptr;
      x_sc_row[rp] = (tok >= 0) ? (x_sc + static_cast<size_t>(tok) * n_blocks) : nullptr;
    }

    auto issue_stage = [&](int stage, int st128) {
      const int k_byte = st128 * 64;
      q4_cp_async_16(&bs_buf.fp4[stage][warp][w_sub][w_half][w_r][0], wc_p0 + k_byte);
      q4_cp_async_16(&bs_buf.fp4[stage][warp][w_sub][w_half][8 + w_r][0], wc_p1 + k_byte);
      if (ld_h == 0) {
        q4_cp_async_8(&bs_sc[stage][warp][ld_r][0], ws_row + st128 * 8);
      }
      const int active_rows = n_mtiles * 16;
#pragma unroll
      for (int rp = 0; rp < kRowPasses; ++rp) {
        const int row = rp * 64 + q_row;
        if (row < active_rows) {
          if (x_fp4_row[rp]) {
            q4_cp_async_16_ca(&xs_fp4[stage][q_sub][q_half][row][0], x_fp4_row[rp] + k_byte);
            if (q_c == 0) {
              q4_cp_async_8(&xs_sc[stage][row][0], x_sc_row[rp] + st128 * 8);
            }
          } else {
            *reinterpret_cast<uint4*>(&xs_fp4[stage][q_sub][q_half][row][0]) = make_uint4(0u, 0u, 0u, 0u);
            if (q_c == 0) {
              xs_sc[stage][row][0] = 0u;
              xs_sc[stage][row][1] = 0u;
            }
          }
        }
      }
      q4_cp_async_commit();
    };

    float acc[kMTiles][8];
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt)
#pragma unroll
      for (int el = 0; el < 8; ++el) acc[mt][el] = 0.0f;

    if (n_steps > 0) {
      issue_stage(0, 0);
      q4_cp_async_wait0();
      ts_barrier();
    }

#pragma unroll 1
    for (int st = 0; st < n_steps; ++st) {
      const int buf = st & 1;
      const int nbuf = buf ^ 1;
      if (st + 1 < n_steps) {
        issue_stage(nbuf, st + 1);
      }

      if (n_mtiles == kMTiles) {
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          uint32_t b_lo0, b_hi0, b_lo1, b_hi1;
          const uint32_t b_addr =
              static_cast<uint32_t>(__cvta_generic_to_shared(&bs_buf.fp4[buf][warp][sub][ld_h][ld_r][0]));
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(b_lo0), "=r"(b_hi0), "=r"(b_lo1), "=r"(b_hi1)
                       : "r"(b_addr));
          const uint32_t sfb_lo = bs_sc[buf][warp][g_lane][sub];
          const uint32_t sfb_hi = bs_sc[buf][warp][g_lane + 8][sub];

          uint32_t a0, a1, a2, a3;
          const uint32_t a0_addr =
              static_cast<uint32_t>(__cvta_generic_to_shared(&xs_fp4[buf][sub][ld_h][ld_r][0]));
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                       : "r"(a0_addr));
          uint32_t sfa = xs_sc[buf][sc_lane_row][sub];

#pragma unroll
          for (int mt = 0; mt < kMTiles; ++mt) {
            uint32_t na0, na1, na2, na3, nsfa;
            if (mt + 1 < kMTiles) {
              const uint32_t na_addr = static_cast<uint32_t>(
                  __cvta_generic_to_shared(&xs_fp4[buf][sub][ld_h][(mt + 1) * 16 + ld_r][0]));
              asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                           : "=r"(na0), "=r"(na1), "=r"(na2), "=r"(na3)
                           : "r"(na_addr));
              nsfa = xs_sc[buf][(mt + 1) * 16 + sc_lane_row][sub];
            }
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
            if (mt + 1 < kMTiles) {
              a0 = na0;
              a1 = na1;
              a2 = na2;
              a3 = na3;
              sfa = nsfa;
            }
          }
        }
      } else {
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          uint32_t b_lo0, b_hi0, b_lo1, b_hi1;
          const uint32_t b_addr =
              static_cast<uint32_t>(__cvta_generic_to_shared(&bs_buf.fp4[buf][warp][sub][ld_h][ld_r][0]));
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
                  static_cast<uint32_t>(__cvta_generic_to_shared(&xs_fp4[buf][sub][ld_h][mt * 16 + ld_r][0]));
              asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                           : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                           : "r"(a_addr));
              const uint32_t sfa = xs_sc[buf][mt * 16 + sc_lane_row][sub];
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
      }

      if (st + 1 < n_steps) {
        q4_cp_async_wait0();
        ts_barrier();
      }
    }

    // Epilogue handoff: reuse bs_buf (16 KB) in static 4-tile chunks so UP warps pass accumulators to GATE warps
    // with zero extra SMEM and strictly static register indexing of acc[mt][el].
#pragma unroll
    for (int chunk = 0; chunk < kMTiles / 4; ++chunk) {
      if (chunk * 4 < n_mtiles) {
        ts_barrier();
        if (is_up) {
#pragma unroll
          for (int lm = 0; lm < 4; ++lm) {
            const int mt = chunk * 4 + lm;
            if (mt < n_mtiles) {
#pragma unroll
              for (int el = 0; el < 8; ++el) {
                bs_buf.up_acc[w_col][lm][el][lane] = acc[mt][el];
              }
            }
          }
        }
        ts_barrier();
        if (!is_up) {
#pragma unroll
          for (int lm = 0; lm < 4; ++lm) {
            const int mt = chunk * 4 + lm;
            if (mt < n_mtiles) {
#pragma unroll
              for (int pair = 0; pair < 4; ++pair) {
                const int el0 = pair * 2;
                const int j = mt * 16 + g_lane + ((el0 & 2) ? 8 : 0);
                const int mr = ((el0 & 4) ? 8 : 0) + 2 * t4_lane;
                if (j < nt && m0 + mr < moe_ffn) {
                  const float gv0 = acc[mt][el0] * gs;
                  const float uv0 = bs_buf.up_acc[w_col][lm][el0][lane] * gs;
                  const float out0 = fast_silu_cuda(gv0) * uv0;
                  uint16_t* dst = act + static_cast<size_t>(s_tk[j]) * moe_ffn + m0 + mr;
                  if (act_vec2_ok && m0 + mr + 1 < moe_ffn) {
                    const float gv1 = acc[mt][el0 + 1] * gs;
                    const float uv1 = bs_buf.up_acc[w_col][lm][el0 + 1][lane] * gs;
                    *reinterpret_cast<uint32_t*>(dst) = pack_bf16x2(out0, fast_silu_cuda(gv1) * uv1);
                  } else {
                    dst[0] = static_cast<uint16_t>(dev::to_bf16(out0));
                    if (m0 + mr + 1 < moe_ffn) {
                      const float gv1 = acc[mt][el0 + 1] * gs;
                      const float uv1 = bs_buf.up_acc[w_col][lm][el0 + 1][lane] * gs;
                      dst[1] = static_cast<uint16_t>(dev::to_bf16(fast_silu_cuda(gv1) * uv1));
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
    if (i + m_step < end) {
      ts_barrier();
    }
  }
#endif
}

// Blackwell sm_120a native FP4 Tensor Core MMA grouped down_proj (BM=64 or 128, BN=128, BK=128, 2-stage cp.async).
// Consumes pre-quantized NVFP4 act_fp4/act_sc via cp.async.ca overlapped with weight cp.async.cg.
// Supports m_splits parallel token-tile splits per expert (by = e * m_splits + m_split).
// Grid: (div_up(width, 128), num_experts * m_splits), Block: 8 * 32 = 256 threads.
template <int kBM>
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) moe_down_grouped_fp4mma_kernel(
    const uint8_t* act_fp4, const uint8_t* act_sc, const uint8_t* w_codes, const uint8_t* w_scales,
    const float* w_gscales, int width, int moe_ffn, int top_k, int m_splits, const float* topk_weights,
    const int32_t* expert_offsets, const int32_t* expert_tks, float* down_accum) {
#if TS_QWEN4_FP4_MMA
  const int by = static_cast<int>(ts_block_y());
  const int e = (m_splits > 1) ? (by / m_splits) : by;
  const int m_split = (m_splits > 1) ? (by - e * m_splits) : 0;
  const int start = expert_offsets[e] + m_split * kBM;
  const int end = expert_offsets[e + 1];
  if (start >= end) return;

  constexpr int kMTiles = kBM / 16;
  constexpr int kRowPasses = kBM / 64;
  TS_SHARED alignas(128) uint32_t as_fp4[2][2][2][kBM][4];    // 8 KB (BM=64) or 16 KB (BM=128)
  TS_SHARED alignas(128) uint32_t bs_fp4[2][8][2][2][16][4];  // 16 KB (stage, warp, sub, half, row, u32x4)
  TS_SHARED alignas(8) uint32_t as_sc[2][kBM][2];             // 1 KB or 2 KB (8B per row -> single cp.async.8)
  TS_SHARED alignas(8) uint32_t bs_sc[2][8][16][2];           // 2 KB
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
  const int m_step = kBM * m_splits;
  const int sc_lane_row = g_lane + ((t4_lane & 1) ? 8 : 0);

  for (int i = start; i < end; i += m_step) {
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

    const uint8_t* act_fp4_row[kRowPasses];
    const uint8_t* act_sc_row[kRowPasses];
#pragma unroll
    for (int rp = 0; rp < kRowPasses; ++rp) {
      const int row = rp * 64 + q_row;
      const int tk = (row < nt) ? s_tk[row] : -1;
      act_fp4_row[rp] = (tk >= 0) ? (act_fp4 + static_cast<size_t>(tk) * (moe_ffn >> 1) + q_c * 16) : nullptr;
      act_sc_row[rp] = (tk >= 0) ? (act_sc + static_cast<size_t>(tk) * n_blocks) : nullptr;
    }

    auto issue_stage = [&](int stage, int st128) {
      const int k_byte = st128 * 64;
      q4_cp_async_16(&bs_fp4[stage][warp][w_sub][w_half][w_r][0], wc_p0 + k_byte);
      q4_cp_async_16(&bs_fp4[stage][warp][w_sub][w_half][8 + w_r][0], wc_p1 + k_byte);
      if (ld_h == 0) {
        q4_cp_async_8(&bs_sc[stage][warp][ld_r][0], ws_row + st128 * 8);
      }
      const int active_rows = n_mtiles * 16;
#pragma unroll
      for (int rp = 0; rp < kRowPasses; ++rp) {
        const int row = rp * 64 + q_row;
        if (row < active_rows) {
          if (act_fp4_row[rp]) {
            q4_cp_async_16_ca(&as_fp4[stage][q_sub][q_half][row][0], act_fp4_row[rp] + k_byte);
            if (q_c == 0) {
              q4_cp_async_8(&as_sc[stage][row][0], act_sc_row[rp] + st128 * 8);
            }
          } else {
            *reinterpret_cast<uint4*>(&as_fp4[stage][q_sub][q_half][row][0]) = make_uint4(0u, 0u, 0u, 0u);
            if (q_c == 0) {
              as_sc[stage][row][0] = 0u;
              as_sc[stage][row][1] = 0u;
            }
          }
        }
      }
      q4_cp_async_commit();
    };

    float acc[kMTiles][8];
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt)
#pragma unroll
      for (int el = 0; el < 8; ++el) acc[mt][el] = 0.0f;

    if (n_steps > 0) {
      issue_stage(0, 0);
      q4_cp_async_wait0();
      ts_barrier();
    }

#pragma unroll 1
    for (int st = 0; st < n_steps; ++st) {
      const int buf = st & 1;
      const int nbuf = buf ^ 1;
      if (st + 1 < n_steps) {
        issue_stage(nbuf, st + 1);
      }

      if (n_mtiles == kMTiles) {
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          uint32_t b_lo0, b_hi0, b_lo1, b_hi1;
          const uint32_t b_addr =
              static_cast<uint32_t>(__cvta_generic_to_shared(&bs_fp4[buf][warp][sub][ld_h][ld_r][0]));
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(b_lo0), "=r"(b_hi0), "=r"(b_lo1), "=r"(b_hi1)
                       : "r"(b_addr));
          const uint32_t sfb_lo = bs_sc[buf][warp][g_lane][sub];
          const uint32_t sfb_hi = bs_sc[buf][warp][g_lane + 8][sub];

          uint32_t a0, a1, a2, a3;
          const uint32_t a0_addr =
              static_cast<uint32_t>(__cvta_generic_to_shared(&as_fp4[buf][sub][ld_h][ld_r][0]));
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                       : "r"(a0_addr));
          uint32_t sfa = as_sc[buf][sc_lane_row][sub];

#pragma unroll
          for (int mt = 0; mt < kMTiles; ++mt) {
            uint32_t na0, na1, na2, na3, nsfa;
            if (mt + 1 < kMTiles) {
              const uint32_t na_addr = static_cast<uint32_t>(
                  __cvta_generic_to_shared(&as_fp4[buf][sub][ld_h][(mt + 1) * 16 + ld_r][0]));
              asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                           : "=r"(na0), "=r"(na1), "=r"(na2), "=r"(na3)
                           : "r"(na_addr));
              nsfa = as_sc[buf][(mt + 1) * 16 + sc_lane_row][sub];
            }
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
            if (mt + 1 < kMTiles) {
              a0 = na0;
              a1 = na1;
              a2 = na2;
              a3 = na3;
              sfa = nsfa;
            }
          }
        }
      } else {
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          uint32_t b_lo0, b_hi0, b_lo1, b_hi1;
          const uint32_t b_addr =
              static_cast<uint32_t>(__cvta_generic_to_shared(&bs_fp4[buf][warp][sub][ld_h][ld_r][0]));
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
              const uint32_t sfa = as_sc[buf][mt * 16 + sc_lane_row][sub];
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
    if (i + m_step < end) {
      ts_barrier();
    }
  }
#endif
}

// ---- CUDA sm_120a NVFP4 Decode, Small-B Expert Deduplication & Qwen4 Aux Kernels ----

#if TS_QWEN4_FP4_MMA
TS_DEVICE uint4 q4_ld_evict_u4(const uint4* ptr) {
  uint4 v;
  asm("ld.global.L1::evict_first.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr));
  return v;
}

TS_DEVICE uint2 q4_ld_evict_u2(const uint2* ptr) {
  uint2 v;
  asm("ld.global.L1::evict_first.L2::256B.v2.u32 {%0, %1}, [%2];"
      : "=r"(v.x), "=r"(v.y)
      : "l"(ptr));
  return v;
}

TS_DEVICE uint16_t q4_ld_evict_u16(const uint16_t* ptr) {
  uint16_t v;
  asm("ld.global.L1::evict_first.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
  return v;
}

TS_DEVICE uint8_t q4_ld_evict_u8(const uint8_t* ptr) {
  uint32_t v;
  asm("ld.global.L1::evict_first.u8 %0, [%1];" : "=r"(v) : "l"(ptr));
  return static_cast<uint8_t>(v);
}

TS_DEVICE float q4_e4m3_to_f32_ptx(uint8_t b) {
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(static_cast<uint16_t>(b)));
  return __half2float(*reinterpret_cast<const __half*>(&h2));
}

TS_DEVICE float2 q4_e4m3x2_to_f32x2_ptx(uint16_t s2) {
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(s2));
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

TS_DEVICE uint32_t q4_bf16x2_to_h2(uint32_t b2) {
  const __half2 h2 = __floats2half2_rn(__uint_as_float(b2 << 16), __uint_as_float(b2 & 0xffff0000u));
  return *reinterpret_cast<const uint32_t*>(&h2);
}

TS_DEVICE uint4 q4_bf16x8_to_h2x4(const uint4& xv) {
  return make_uint4(q4_bf16x2_to_h2(xv.x), q4_bf16x2_to_h2(xv.y), q4_bf16x2_to_h2(xv.z), q4_bf16x2_to_h2(xv.w));
}

TS_DEVICE void q4_e2m1x8_to_h2x4_ptx(uint32_t w32, __half2& w0, __half2& w1, __half2& w2, __half2& w3) {
  uint32_t h0, h1, h2, h3;
  asm("{ .reg .b8 b0, b1, b2, b3;\n"
      "  mov.b32 {b0, b1, b2, b3}, %4;\n"
      "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
      "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
      "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
      "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
      : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
      : "r"(w32));
  w0 = *reinterpret_cast<const __half2*>(&h0);
  w1 = *reinterpret_cast<const __half2*>(&h1);
  w2 = *reinterpret_cast<const __half2*>(&h2);
  w3 = *reinterpret_cast<const __half2*>(&h3);
}

TS_DEVICE float q4_h2x4_dot(const __half2& w0, const __half2& w1, const __half2& w2, const __half2& w3,
                            const uint4& xh) {
  const __half2 x0 = *reinterpret_cast<const __half2*>(&xh.x);
  const __half2 x1 = *reinterpret_cast<const __half2*>(&xh.y);
  const __half2 x2 = *reinterpret_cast<const __half2*>(&xh.z);
  const __half2 x3 = *reinterpret_cast<const __half2*>(&xh.w);
  __half2 acc = __hmul2(w0, x0);
  acc = __hfma2(w1, x1, acc);
  acc = __hfma2(w2, x2, acc);
  acc = __hfma2(w3, x3, acc);
  const float2 f = __half22float2(acc);
  return f.x + f.y;
}

TS_DEVICE float q4_e2m1x8_dot_h2x4_ptx(uint32_t w32, const uint4& xh) {
  __half2 w0, w1, w2, w3;
  q4_e2m1x8_to_h2x4_ptx(w32, w0, w1, w2, w3);
  return q4_h2x4_dot(w0, w1, w2, w3, xh);
}

TS_DEVICE float q4_subwarp16_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}
#endif

// Compact single-block expert packer for CUDA small-B verify (tokens in 2..16, total_tk < 256, total_tk <= num_experts):
// Writes expert_offsets[0] = n_active, expert_offsets[1 + idx] = (e << 16) | (start << 8) | count,
// and expert_tks[start .. start + count) = tk indices routed to expert e. 0 host syncs, CUDA-graph safe.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) moe_pack_smallb_cuda_kernel(const int32_t* topk_ids, int total_tk, int num_experts,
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
    int32_t n_active = 0;
    for (int e = 0; e < num_experts; ++e) {
      const int32_t cnt = s_counts[e];
      s_cursor[e] = sum;
      if (cnt > 0) {
        expert_offsets[1 + n_active] = (e << 16) | (sum << 8) | cnt;
        ++n_active;
      }
      sum += cnt;
    }
    expert_offsets[0] = n_active;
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

// Blackwell sm_120a small-B (B = 2..16) expert-grouped NVFP4 gate_up + SiLU:
// Loads each unique active expert's NVFP4 weights ONCE with L1::evict_first.L2::256B and multiplies
// against up to 4 tokens sharing that expert in registers (dequantized once per chunk).
// Grid: (div_up(moe_ffn, 4), total_tk), Block: 128 (4 warps/block).
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) moe_gate_up_silu_smallb_cuda_kernel(
    const uint16_t* x, int ldx, const uint8_t* w_codes, const uint8_t* w_scales, const float* w_gscales, int moe_ffn,
    int K, int top_k, const int32_t* expert_offsets, const int32_t* expert_tks, uint16_t* act) {
#if TS_QWEN4_FP4_MMA
  const int by = static_cast<int>(ts_block_y());
  const int n_active = expert_offsets[0];
  if (by >= n_active) return;

  const int32_t desc = expert_offsets[1 + by];
  const int e = (desc >> 16) & 0xffff;
  const int start = (desc >> 8) & 0xff;
  const int count = desc & 0xff;

  TS_SHARED alignas(16) uint32_t s_x[4][1024];  // 4 tokens x 2048 FP16 = 16 KiB
  TS_SHARED int32_t s_tk[4];

  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int m = static_cast<int>(ts_block_x()) * 4 + warp;

  const int N = 2 * moe_ffn;
  const int n_blocks = K >> 4;
  const int n_pairs = n_blocks >> 1;
  const int K8 = K >> 3;
  const uint8_t* wc = w_codes + static_cast<size_t>(e) * N * (K >> 1);
  const uint8_t* ws = w_scales + static_cast<size_t>(e) * N * n_blocks;
  const float gs = w_gscales[e];
  const int mr = (m < moe_ffn) ? m : (moe_ffn - 1);
  const uint4* wg4 = reinterpret_cast<const uint4*>(wc + static_cast<size_t>(mr) * (K >> 1));
  const uint4* wu4 = reinterpret_cast<const uint4*>(wc + static_cast<size_t>(moe_ffn + mr) * (K >> 1));
  const uint16_t* wsg2 = reinterpret_cast<const uint16_t*>(ws + static_cast<size_t>(mr) * n_blocks);
  const uint16_t* wsu2 = reinterpret_cast<const uint16_t*>(ws + static_cast<size_t>(moe_ffn + mr) * n_blocks);

  for (int c0 = 0; c0 < count; c0 += 4) {
    const int nc = (count - c0 < 4) ? (count - c0) : 4;
    if (tid < nc) s_tk[tid] = expert_tks[start + c0 + tid];
    ts_barrier();

    for (int c = 0; c < nc; ++c) {
      const int tok = s_tk[c] / top_k;
      const uint4* xp4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(tok) * ldx);
      uint4* sx4 = reinterpret_cast<uint4*>(s_x[c]);
      for (int i = tid; i < K8; i += 128) sx4[i] = q4_bf16x8_to_h2x4(xp4[i]);
    }
    ts_barrier();

    if (m < moe_ffn) {
      if (nc == 1) {
        const uint4* sx4 = reinterpret_cast<const uint4*>(s_x[0]);
        float acc_g = 0.0f;
        float acc_u = 0.0f;
        int p = lane;
        if (p < n_pairs) {
          uint4 pg_cur = q4_ld_evict_u4(wg4 + p);
          uint4 pu_cur = q4_ld_evict_u4(wu4 + p);
          uint16_t sg_cur = q4_ld_evict_u16(wsg2 + p);
          uint16_t su_cur = q4_ld_evict_u16(wsu2 + p);
          for (; p < n_pairs; p += 32) {
            const int pn = p + 32;
            uint4 pg_nxt = make_uint4(0, 0, 0, 0);
            uint4 pu_nxt = make_uint4(0, 0, 0, 0);
            uint16_t sg_nxt = 0;
            uint16_t su_nxt = 0;
            if (pn < n_pairs) {
              pg_nxt = q4_ld_evict_u4(wg4 + pn);
              pu_nxt = q4_ld_evict_u4(wu4 + pn);
              sg_nxt = q4_ld_evict_u16(wsg2 + pn);
              su_nxt = q4_ld_evict_u16(wsu2 + pn);
            }
            const float2 sg = q4_e4m3x2_to_f32x2_ptx(sg_cur);
            const float2 su = q4_e4m3x2_to_f32x2_ptx(su_cur);
            const uint4 x0 = sx4[p * 4];
            const uint4 x1 = sx4[p * 4 + 1];
            const uint4 x2 = sx4[p * 4 + 2];
            const uint4 x3 = sx4[p * 4 + 3];
            const float dg0 = q4_e2m1x8_dot_h2x4_ptx(pg_cur.x, x0) + q4_e2m1x8_dot_h2x4_ptx(pg_cur.y, x1);
            const float dg1 = q4_e2m1x8_dot_h2x4_ptx(pg_cur.z, x2) + q4_e2m1x8_dot_h2x4_ptx(pg_cur.w, x3);
            const float du0 = q4_e2m1x8_dot_h2x4_ptx(pu_cur.x, x0) + q4_e2m1x8_dot_h2x4_ptx(pu_cur.y, x1);
            const float du1 = q4_e2m1x8_dot_h2x4_ptx(pu_cur.z, x2) + q4_e2m1x8_dot_h2x4_ptx(pu_cur.w, x3);
            acc_g = fmaf(sg.x, dg0, fmaf(sg.y, dg1, acc_g));
            acc_u = fmaf(su.x, du0, fmaf(su.y, du1, acc_u));
            pg_cur = pg_nxt;
            pu_cur = pu_nxt;
            sg_cur = sg_nxt;
            su_cur = su_nxt;
          }
        }
        const float g = ts_warp_sum(acc_g) * gs;
        const float u = ts_warp_sum(acc_u) * gs;
        if (lane == 0) {
          act[static_cast<size_t>(s_tk[0]) * moe_ffn + m] = static_cast<uint16_t>(dev::to_bf16(dev::silu(g) * u));
        }
      } else {
        float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int p = lane;
        if (p < n_pairs) {
          uint4 pg_cur = q4_ld_evict_u4(wg4 + p);
          uint4 pu_cur = q4_ld_evict_u4(wu4 + p);
          uint16_t sg_cur = q4_ld_evict_u16(wsg2 + p);
          uint16_t su_cur = q4_ld_evict_u16(wsu2 + p);
          for (; p < n_pairs; p += 32) {
            const int pn = p + 32;
            uint4 pg_nxt = make_uint4(0, 0, 0, 0);
            uint4 pu_nxt = make_uint4(0, 0, 0, 0);
            uint16_t sg_nxt = 0;
            uint16_t su_nxt = 0;
            if (pn < n_pairs) {
              pg_nxt = q4_ld_evict_u4(wg4 + pn);
              pu_nxt = q4_ld_evict_u4(wu4 + pn);
              sg_nxt = q4_ld_evict_u16(wsg2 + pn);
              su_nxt = q4_ld_evict_u16(wsu2 + pn);
            }
            const float2 sg = q4_e4m3x2_to_f32x2_ptx(sg_cur);
            const float2 su = q4_e4m3x2_to_f32x2_ptx(su_cur);
            // Dequantize each 8-element slice ONCE and reuse across all nc tokens.
            __half2 g0, g1, g2, g3, u0, u1, u2, u3;
            q4_e2m1x8_to_h2x4_ptx(pg_cur.x, g0, g1, g2, g3);
            q4_e2m1x8_to_h2x4_ptx(pu_cur.x, u0, u1, u2, u3);
            float dg0[4], du0[4];
            for (int c = 0; c < nc; ++c) {
              const uint4 x0 = reinterpret_cast<const uint4*>(s_x[c])[p * 4];
              dg0[c] = q4_h2x4_dot(g0, g1, g2, g3, x0);
              du0[c] = q4_h2x4_dot(u0, u1, u2, u3, x0);
            }
            q4_e2m1x8_to_h2x4_ptx(pg_cur.y, g0, g1, g2, g3);
            q4_e2m1x8_to_h2x4_ptx(pu_cur.y, u0, u1, u2, u3);
            for (int c = 0; c < nc; ++c) {
              const uint4 x1 = reinterpret_cast<const uint4*>(s_x[c])[p * 4 + 1];
              acc_g[c] = fmaf(sg.x, dg0[c] + q4_h2x4_dot(g0, g1, g2, g3, x1), acc_g[c]);
              acc_u[c] = fmaf(su.x, du0[c] + q4_h2x4_dot(u0, u1, u2, u3, x1), acc_u[c]);
            }
            q4_e2m1x8_to_h2x4_ptx(pg_cur.z, g0, g1, g2, g3);
            q4_e2m1x8_to_h2x4_ptx(pu_cur.z, u0, u1, u2, u3);
            for (int c = 0; c < nc; ++c) {
              const uint4 x2 = reinterpret_cast<const uint4*>(s_x[c])[p * 4 + 2];
              dg0[c] = q4_h2x4_dot(g0, g1, g2, g3, x2);
              du0[c] = q4_h2x4_dot(u0, u1, u2, u3, x2);
            }
            q4_e2m1x8_to_h2x4_ptx(pg_cur.w, g0, g1, g2, g3);
            q4_e2m1x8_to_h2x4_ptx(pu_cur.w, u0, u1, u2, u3);
            for (int c = 0; c < nc; ++c) {
              const uint4 x3 = reinterpret_cast<const uint4*>(s_x[c])[p * 4 + 3];
              acc_g[c] = fmaf(sg.y, dg0[c] + q4_h2x4_dot(g0, g1, g2, g3, x3), acc_g[c]);
              acc_u[c] = fmaf(su.y, du0[c] + q4_h2x4_dot(u0, u1, u2, u3, x3), acc_u[c]);
            }
            pg_cur = pg_nxt;
            pu_cur = pu_nxt;
            sg_cur = sg_nxt;
            su_cur = su_nxt;
          }
        }
        for (int c = 0; c < nc; ++c) {
          const float g = ts_warp_sum(acc_g[c]) * gs;
          const float u = ts_warp_sum(acc_u[c]) * gs;
          if (lane == 0) {
            act[static_cast<size_t>(s_tk[c]) * moe_ffn + m] = static_cast<uint16_t>(dev::to_bf16(dev::silu(g) * u));
          }
        }
      }
    }
    if (c0 + 4 < count) ts_barrier();
  }
#else
  (void)x; (void)ldx; (void)w_codes; (void)w_scales; (void)w_gscales; (void)moe_ffn;
  (void)K; (void)top_k; (void)expert_offsets; (void)expert_tks; (void)act;
#endif
}

// Blackwell sm_120a small-B (B = 2..16) expert-grouped NVFP4 down_proj:
// 8 sub-warps of 16 lanes per 128-thread block -> 8 output rows per block.
// Loads each unique active expert's down weights ONCE with L1::evict_first.L2::256B and multiplies
// against up to 4 tokens sharing that expert in registers.
// Grid: (div_up(width, 8), total_tk), Block: 128.
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) moe_down_smallb_cuda_kernel(
    const uint16_t* act, const uint8_t* w_codes, const uint8_t* w_scales, const float* w_gscales, int width,
    int moe_ffn, int top_k, const float* topk_weights, const int32_t* expert_offsets, const int32_t* expert_tks,
    float* down_accum) {
#if TS_QWEN4_FP4_MMA
  const int by = static_cast<int>(ts_block_y());
  const int n_active = expert_offsets[0];
  if (by >= n_active) return;

  const int32_t desc = expert_offsets[1 + by];
  const int e = (desc >> 16) & 0xffff;
  const int start = (desc >> 8) & 0xff;
  const int count = desc & 0xff;

  TS_SHARED alignas(16) uint32_t s_act[4][512];  // 4 tokens x 1024 FP16 = 8 KiB
  TS_SHARED int32_t s_tk[4];
  TS_SHARED int32_t s_tok[4];
  TS_SHARED float s_wt[4];

  const int tid = static_cast<int>(ts_thread_x());
  const int sub = tid >> 4;
  const int slane = tid & 15;
  const int d = static_cast<int>(ts_block_x()) * 8 + sub;

  const int n_blocks = moe_ffn >> 4;
  const int n_pairs = n_blocks >> 1;
  const int M8 = moe_ffn >> 3;
  const float gs = w_gscales[e];
  const int dr = (d < width) ? d : (width - 1);
  const size_t row_idx = static_cast<size_t>(e) * width + dr;
  const uint4* wc4 = reinterpret_cast<const uint4*>(w_codes + row_idx * static_cast<size_t>(moe_ffn >> 1));
  const uint16_t* ws2 = reinterpret_cast<const uint16_t*>(w_scales + row_idx * static_cast<size_t>(n_blocks));

  for (int c0 = 0; c0 < count; c0 += 4) {
    const int nc = (count - c0 < 4) ? (count - c0) : 4;
    if (tid < nc) {
      const int tk = expert_tks[start + c0 + tid];
      s_tk[tid] = tk;
      s_tok[tid] = tk / top_k;
      s_wt[tid] = topk_weights[tk] * gs;
    }
    ts_barrier();

    for (int c = 0; c < nc; ++c) {
      const uint4* ap4 = reinterpret_cast<const uint4*>(act + static_cast<size_t>(s_tk[c]) * moe_ffn);
      uint4* sa4 = reinterpret_cast<uint4*>(s_act[c]);
      for (int i = tid; i < M8; i += 128) sa4[i] = q4_bf16x8_to_h2x4(ap4[i]);
    }
    ts_barrier();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int p = slane;
    if (p < n_pairs) {
      uint4 pd_cur = q4_ld_evict_u4(wc4 + p);
      uint16_t sd_cur = q4_ld_evict_u16(ws2 + p);
      for (; p < n_pairs; p += 16) {
        const int pn = p + 16;
        uint4 pd_nxt = make_uint4(0, 0, 0, 0);
        uint16_t sd_nxt = 0;
        if (pn < n_pairs) {
          pd_nxt = q4_ld_evict_u4(wc4 + pn);
          sd_nxt = q4_ld_evict_u16(ws2 + pn);
        }
        const float2 sd = q4_e4m3x2_to_f32x2_ptx(sd_cur);
        __half2 w0, w1, w2, w3;
        float d0[4];
        q4_e2m1x8_to_h2x4_ptx(pd_cur.x, w0, w1, w2, w3);
        for (int c = 0; c < nc; ++c) {
          d0[c] = q4_h2x4_dot(w0, w1, w2, w3, reinterpret_cast<const uint4*>(s_act[c])[p * 4]);
        }
        q4_e2m1x8_to_h2x4_ptx(pd_cur.y, w0, w1, w2, w3);
        for (int c = 0; c < nc; ++c) {
          acc[c] = fmaf(sd.x, d0[c] + q4_h2x4_dot(w0, w1, w2, w3, reinterpret_cast<const uint4*>(s_act[c])[p * 4 + 1]),
                        acc[c]);
        }
        q4_e2m1x8_to_h2x4_ptx(pd_cur.z, w0, w1, w2, w3);
        for (int c = 0; c < nc; ++c) {
          d0[c] = q4_h2x4_dot(w0, w1, w2, w3, reinterpret_cast<const uint4*>(s_act[c])[p * 4 + 2]);
        }
        q4_e2m1x8_to_h2x4_ptx(pd_cur.w, w0, w1, w2, w3);
        for (int c = 0; c < nc; ++c) {
          acc[c] = fmaf(sd.y, d0[c] + q4_h2x4_dot(w0, w1, w2, w3, reinterpret_cast<const uint4*>(s_act[c])[p * 4 + 3]),
                        acc[c]);
        }
        pd_cur = pd_nxt;
        sd_cur = sd_nxt;
      }
    }
    for (int c = 0; c < nc; ++c) {
      const float v = q4_subwarp16_sum(acc[c]);
      if (d < width && slane == 0) {
        atomicAdd(&down_accum[static_cast<size_t>(s_tok[c]) * width + d], s_wt[c] * v);
      }
    }
    if (c0 + 4 < count) ts_barrier();
  }
#else
  (void)act; (void)w_codes; (void)w_scales; (void)w_gscales; (void)width;
  (void)moe_ffn; (void)top_k; (void)topk_weights; (void)expert_offsets; (void)expert_tks; (void)down_accum;
#endif
}

// Blackwell sm_120a NVFP4 decode gate_up + SiLU: 4 warps/block (1024 blocks for 512x8),
// PTX cvt.rn.f16x2.e2m1x2 + cvt.rn.f16x2.e4m3x2, __hfma2, L1::evict_first.L2::256B loads, hoisted gs, 2-stage prefetch.
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) moe_gate_up_silu_nvfp4_decode_cuda_kernel(
    const uint16_t* x, int ldx, const uint8_t* w_codes, const uint8_t* w_scales, const float* w_gscales, int moe_ffn,
    int K, const int32_t* topk_ids, uint16_t* act, int tokens, int top_k) {
#if TS_QWEN4_FP4_MMA
  TS_SHARED alignas(16) uint32_t s_x[2048];  // up to 4096 FP16
  const int tid = static_cast<int>(ts_thread_x());
  const int tk = static_cast<int>(ts_block_y());
  if (tk >= tokens * top_k) return;
  const int t = tk / top_k;
  const uint4* xp4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(t) * ldx);
  uint4* sx4 = reinterpret_cast<uint4*>(s_x);
  const int K8 = K >> 3;
  for (int c = tid; c < K8; c += 128) sx4[c] = q4_bf16x8_to_h2x4(xp4[c]);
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
  const uint8_t* wg_ptr = wc + static_cast<size_t>(m) * (K >> 1);
  const uint8_t* wu_ptr = wc + static_cast<size_t>(moe_ffn + m) * (K >> 1);
  const uint8_t* wsg = ws + static_cast<size_t>(m) * n_blocks;
  const uint8_t* wsu = ws + static_cast<size_t>(moe_ffn + m) * n_blocks;

  float acc_g = 0.0f;
  float acc_u = 0.0f;
  const bool use_vec16 = ((n_blocks & 1) == 0) &&
                         (((reinterpret_cast<uintptr_t>(wg_ptr) | reinterpret_cast<uintptr_t>(wu_ptr)) & 15u) == 0u) &&
                         (((reinterpret_cast<uintptr_t>(wsg) | reinterpret_cast<uintptr_t>(wsu)) & 1u) == 0u);
  if (use_vec16) {
    const int n_pairs = n_blocks >> 1;
    const uint4* wg4 = reinterpret_cast<const uint4*>(wg_ptr);
    const uint4* wu4 = reinterpret_cast<const uint4*>(wu_ptr);
    const uint16_t* wsg2 = reinterpret_cast<const uint16_t*>(wsg);
    const uint16_t* wsu2 = reinterpret_cast<const uint16_t*>(wsu);
    int p = lane;
    if (p < n_pairs) {
      uint4 pg_cur = q4_ld_evict_u4(wg4 + p);
      uint4 pu_cur = q4_ld_evict_u4(wu4 + p);
      uint16_t sg_cur = q4_ld_evict_u16(wsg2 + p);
      uint16_t su_cur = q4_ld_evict_u16(wsu2 + p);
      for (; p < n_pairs; p += 32) {
        const int pn = p + 32;
        uint4 pg_nxt = make_uint4(0, 0, 0, 0);
        uint4 pu_nxt = make_uint4(0, 0, 0, 0);
        uint16_t sg_nxt = 0;
        uint16_t su_nxt = 0;
        if (pn < n_pairs) {
          pg_nxt = q4_ld_evict_u4(wg4 + pn);
          pu_nxt = q4_ld_evict_u4(wu4 + pn);
          sg_nxt = q4_ld_evict_u16(wsg2 + pn);
          su_nxt = q4_ld_evict_u16(wsu2 + pn);
        }
        const float2 sg = q4_e4m3x2_to_f32x2_ptx(sg_cur);
        const float2 su = q4_e4m3x2_to_f32x2_ptx(su_cur);
        const uint4 x0 = sx4[p * 4];
        const uint4 x1 = sx4[p * 4 + 1];
        const uint4 x2 = sx4[p * 4 + 2];
        const uint4 x3 = sx4[p * 4 + 3];
        const float dg0 = q4_e2m1x8_dot_h2x4_ptx(pg_cur.x, x0) + q4_e2m1x8_dot_h2x4_ptx(pg_cur.y, x1);
        const float dg1 = q4_e2m1x8_dot_h2x4_ptx(pg_cur.z, x2) + q4_e2m1x8_dot_h2x4_ptx(pg_cur.w, x3);
        const float du0 = q4_e2m1x8_dot_h2x4_ptx(pu_cur.x, x0) + q4_e2m1x8_dot_h2x4_ptx(pu_cur.y, x1);
        const float du1 = q4_e2m1x8_dot_h2x4_ptx(pu_cur.z, x2) + q4_e2m1x8_dot_h2x4_ptx(pu_cur.w, x3);
        acc_g = fmaf(sg.x, dg0, fmaf(sg.y, dg1, acc_g));
        acc_u = fmaf(su.x, du0, fmaf(su.y, du1, acc_u));
        pg_cur = pg_nxt;
        pu_cur = pu_nxt;
        sg_cur = sg_nxt;
        su_cur = su_nxt;
      }
    }
  } else {
    const uint2* wg2 = reinterpret_cast<const uint2*>(wg_ptr);
    const uint2* wu2 = reinterpret_cast<const uint2*>(wu_ptr);
    int b = lane;
    if (b < n_blocks) {
      uint2 pg_cur = q4_ld_evict_u2(wg2 + b);
      uint2 pu_cur = q4_ld_evict_u2(wu2 + b);
      uint8_t sg_cur = q4_ld_evict_u8(wsg + b);
      uint8_t su_cur = q4_ld_evict_u8(wsu + b);
      for (; b < n_blocks; b += 32) {
        const int bn = b + 32;
        uint2 pg_nxt = make_uint2(0, 0);
        uint2 pu_nxt = make_uint2(0, 0);
        uint8_t sg_nxt = 0;
        uint8_t su_nxt = 0;
        if (bn < n_blocks) {
          pg_nxt = q4_ld_evict_u2(wg2 + bn);
          pu_nxt = q4_ld_evict_u2(wu2 + bn);
          sg_nxt = q4_ld_evict_u8(wsg + bn);
          su_nxt = q4_ld_evict_u8(wsu + bn);
        }
        const uint4 x0 = sx4[b * 2];
        const uint4 x1 = sx4[b * 2 + 1];
        const float sum_g = q4_e2m1x8_dot_h2x4_ptx(pg_cur.x, x0) + q4_e2m1x8_dot_h2x4_ptx(pg_cur.y, x1);
        const float sum_u = q4_e2m1x8_dot_h2x4_ptx(pu_cur.x, x0) + q4_e2m1x8_dot_h2x4_ptx(pu_cur.y, x1);
        acc_g = fmaf(q4_e4m3_to_f32_ptx(sg_cur), sum_g, acc_g);
        acc_u = fmaf(q4_e4m3_to_f32_ptx(su_cur), sum_u, acc_u);
        pg_cur = pg_nxt;
        pu_cur = pu_nxt;
        sg_cur = sg_nxt;
        su_cur = su_nxt;
      }
    }
  }
  const float g = ts_warp_sum(acc_g) * gs;
  const float u = ts_warp_sum(acc_u) * gs;
  if (lane == 0) {
    act[static_cast<size_t>(tk) * moe_ffn + m] = static_cast<uint16_t>(dev::to_bf16(dev::silu(g) * u));
  }
#else
  (void)x; (void)ldx; (void)w_codes; (void)w_scales; (void)w_gscales; (void)moe_ffn;
  (void)K; (void)topk_ids; (void)act; (void)tokens; (void)top_k;
#endif
}

// Blackwell sm_120a NVFP4 decode down_proj + top_k combine + shared_expert_gate:
// 2 warps/block (64 threads) -> 1024 blocks for width=2048,
// PTX cvt.rn.f16x2.e2m1x2 + cvt.rn.f16x2.e4m3x2, __hfma2, L1::evict_first.L2::256B loads + 2-stage prefetch.
TS_GLOBAL void TS_LAUNCH_BOUNDS(64) moe_down_combine_nvfp4_decode_cuda_kernel(
    const uint16_t* act, const uint8_t* w_codes, const uint8_t* w_scales, const float* w_gscales, int width,
    int moe_ffn, const int32_t* topk_ids, const float* topk_weights, const uint16_t* shared_out, int ld_shared,
    const uint16_t* shared_gate_logit, int ld_sgate, uint16_t* out, int ld_out, int tokens, int top_k) {
#if TS_QWEN4_FP4_MMA
  TS_SHARED alignas(16) uint32_t s_act[2048];  // up to 4096 FP16
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int d = static_cast<int>(ts_block_x()) * 2 + warp;
  const int t = static_cast<int>(ts_block_y());
  if (t >= tokens) return;

  const uint4* ap4 = reinterpret_cast<const uint4*>(act + static_cast<size_t>(t) * top_k * moe_ffn);
  uint4* sa4 = reinterpret_cast<uint4*>(s_act);
  const int tot8 = (top_k * moe_ffn) >> 3;
  for (int c = tid; c < tot8; c += 64) sa4[c] = q4_bf16x8_to_h2x4(ap4[c]);
  ts_barrier();

  if (d >= width) return;
  const int n_blocks = moe_ffn >> 4;
  const size_t row_cbytes = static_cast<size_t>(moe_ffn >> 1);
  const size_t row_sbytes = static_cast<size_t>(n_blocks);
  float lane_acc = 0.0f;

  if (n_blocks == 32 && top_k > 0) {
    const int32_t* tk_ids = topk_ids + t * top_k;
    const float* tk_weights = topk_weights + t * top_k;
    int e_cur = tk_ids[0];
    float w_cur = tk_weights[0] * w_gscales[e_cur];
    size_t r_cur = static_cast<size_t>(e_cur) * width + d;
    uint2 p_cur = q4_ld_evict_u2(reinterpret_cast<const uint2*>(w_codes + r_cur * row_cbytes) + lane);
    uint8_t s_cur = q4_ld_evict_u8(w_scales + r_cur * row_sbytes + lane);

#pragma unroll 1
    for (int k = 0; k < top_k; ++k) {
      uint2 p_nxt = make_uint2(0, 0);
      uint8_t s_nxt = 0;
      float w_nxt = 0.0f;
      if (k + 1 < top_k) {
        const int e_n = tk_ids[k + 1];
        w_nxt = tk_weights[k + 1] * w_gscales[e_n];
        const size_t r_n = static_cast<size_t>(e_n) * width + d;
        p_nxt = q4_ld_evict_u2(reinterpret_cast<const uint2*>(w_codes + r_n * row_cbytes) + lane);
        s_nxt = q4_ld_evict_u8(w_scales + r_n * row_sbytes + lane);
      }
      const uint4* sa_k = sa4 + k * 64 + lane * 2;
      const float bsum = q4_e2m1x8_dot_h2x4_ptx(p_cur.x, sa_k[0]) + q4_e2m1x8_dot_h2x4_ptx(p_cur.y, sa_k[1]);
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
      float k_acc = 0.0f;
      for (int b = lane; b < n_blocks; b += 32) {
        const uint2 p = q4_ld_evict_u2(wc2 + b);
        const uint8_t sb = q4_ld_evict_u8(ws + b);
        const float bsum = q4_e2m1x8_dot_h2x4_ptx(p.x, sa_k[b * 2]) + q4_e2m1x8_dot_h2x4_ptx(p.y, sa_k[b * 2 + 1]);
        k_acc = fmaf(q4_e4m3_to_f32_ptx(sb), bsum, k_acc);
      }
      lane_acc = fmaf(w_tok, k_acc, lane_acc);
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
#else
  (void)act; (void)w_codes; (void)w_scales; (void)w_gscales; (void)width;
  (void)moe_ffn; (void)topk_ids; (void)topk_weights; (void)shared_out; (void)ld_shared;
  (void)shared_gate_logit; (void)ld_sgate; (void)out; (void)ld_out; (void)tokens; (void)top_k;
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

Status qwen4_hc_silu_up_mix_fp8(backend::Stream& stream, const uint16_t* h_norm, const uint16_t* hc_down, int ld_down,
                                const MatrixDesc& up_w, uint16_t* out, int ld_out, int tokens, int hc_count, int width,
                                int hc_lowrank) {
  if (tokens <= 0 || hc_count <= 0 || width <= 0 || hc_lowrank <= 0) return Status::ok();
  if (up_w.format != MatrixFormat::kFP8)
    return invalid_argument("qwen4_hc_silu_up_mix_fp8: expected FP8 matrix");
  if (hc_lowrank > 512)
    return unimplemented("qwen4_hc_silu_up_mix_fp8: hc_lowrank %d > 512", hc_lowrank);
  qwen4_detail::HcFp8Segs seg;
  seg.num = up_w.num_segments;
  for (int i = 0; i < up_w.num_segments && i < kMaxScaleSegments; ++i) {
    seg.row_begin[i] = up_w.segments[i].row_begin;
    seg.row_end[i] = up_w.segments[i].row_end;
    seg.row_step[i] = up_w.segments[i].row_step;
    seg.scale[i] = up_w.segments[i].scale;
  }
  const uint8_t* wptr = static_cast<const uint8_t*>(up_w.data);
  const float* rscale = static_cast<const float*>(up_w.scales);
#if defined(TS_DEVICE_CUDA)
  const bool use_t64 = (qwen4_detail::cuda_sm_count() >= 96);
  const unsigned bx = static_cast<unsigned>(backend::div_up(width, use_t64 ? 4 : 8));
#else
  const unsigned bx = static_cast<unsigned>(backend::div_up(width, 8));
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

Status qwen4_hc_inject_rmsnorm(backend::Stream& stream, uint16_t* hyper, const uint16_t* sub_out, int ld_sub,
                               const uint16_t* inject_logits, int ld_inj, const uint16_t* next_gain,
                               uint16_t* hc_norm_out, int tokens, int hc_count, int width, float eps, float gain_bias) {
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

Status qwen4_moe_topk(backend::Stream& stream, const uint16_t* router_logits, int ld_logits, int32_t* topk_ids,
                      float* topk_weights, int tokens, int num_experts, int top_k, bool norm_topk_prob) {
  if (tokens <= 0 || num_experts <= 0 || top_k <= 0) return Status::ok();
  if (num_experts > 512 || top_k > 16)
    return unimplemented("qwen4_moe_topk: num_experts=%d top_k=%d exceeds limits (512, 16)", num_experts, top_k);
  if (num_experts <= 256) {
#if defined(TS_DEVICE_CUDA)
    return TS_LAUNCH(qwen4_detail::moe_topk_256_cuda_kernel, dim3(static_cast<unsigned>(tokens)), dim3(256), 0, stream,
                     router_logits, ld_logits, topk_ids, topk_weights, tokens, num_experts, top_k,
                     norm_topk_prob ? 1 : 0);
#else
    return TS_LAUNCH(qwen4_detail::moe_topk_warp_kernel, dim3(static_cast<unsigned>(tokens)), dim3(TS_WARP_SIZE), 0,
                     stream, router_logits, ld_logits, topk_ids, topk_weights, tokens, num_experts, top_k,
                     norm_topk_prob ? 1 : 0);
#endif
  }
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
          const int avg_tok_per_expert = (tokens * top_k) / w_gate_up.num_experts;
          if (avg_tok_per_expert >= 64) {
            const int m_splits = (avg_tok_per_expert >= 96) ? 2 : 1;
            return TS_LAUNCH((qwen4_detail::moe_gate_up_silu_grouped_fp4mma_kernel<128>),
                             dim3(bx_fp4, static_cast<unsigned>(w_gate_up.num_experts * m_splits)), dim3(256), 0,
                             stream, x_fp4, x_sc, static_cast<const uint8_t*>(w_gate_up.data),
                             static_cast<const uint8_t*>(w_gate_up.scales), w_gate_up.global_scales, moe_ffn,
                             w_gate_up.k, top_k, m_splits, scratch->expert_offsets, scratch->expert_tks, act);
          }
          return TS_LAUNCH((qwen4_detail::moe_gate_up_silu_grouped_fp4mma_kernel<64>),
                           dim3(bx_fp4, static_cast<unsigned>(w_gate_up.num_experts)), dim3(256), 0, stream, x_fp4,
                           x_sc, static_cast<const uint8_t*>(w_gate_up.data),
                           static_cast<const uint8_t*>(w_gate_up.scales), w_gate_up.global_scales, moe_ffn, w_gate_up.k,
                           top_k, 1, scratch->expert_offsets, scratch->expert_tks, act);
        }
      }
#endif
      return TS_LAUNCH(qwen4_detail::moe_gate_up_silu_grouped_wmma_nvfp4_kernel,
                       dim3(bx, static_cast<unsigned>(w_gate_up.num_experts)), dim3(128), 0, stream, x, ldx,
                       static_cast<const uint8_t*>(w_gate_up.data), static_cast<const uint8_t*>(w_gate_up.scales),
                       w_gate_up.global_scales, moe_ffn, w_gate_up.k, top_k, scratch->expert_offsets,
                       scratch->expert_tks, act);
    }
#if !defined(__CUDACC__)
    if (scratch) scratch->smallb_packed = false;
    if (tokens >= 2 && tokens <= 16 && scratch && scratch->expert_offsets && scratch->expert_tks &&
        w_gate_up.num_experts <= 512 && tokens * top_k < 256 && tokens * top_k <= w_gate_up.num_experts &&
        w_gate_up.k <= 2048 && (w_gate_up.k & 31) == 0 && (ldx & 7) == 0 &&
        ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w_gate_up.data)) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(w_gate_up.scales) & 1u) == 0u) {
      if (tokens * top_k <= 64) {
        TS_RETURN_IF_ERROR(TS_LAUNCH(qwen4_detail::moe_pack_smallb_warp_kernel, dim3(1), dim3(TS_WARP_SIZE), 0, stream,
                                     topk_ids, tokens * top_k, w_gate_up.num_experts, scratch->expert_offsets,
                                     scratch->expert_tks));
      } else {
        TS_RETURN_IF_ERROR(TS_LAUNCH(qwen4_detail::moe_pack_smallb_rocm_kernel, dim3(1), dim3(256), 0, stream, topk_ids,
                                     tokens * top_k, w_gate_up.num_experts, scratch->expert_offsets,
                                     scratch->expert_tks));
      }
      scratch->smallb_packed = true;
      const unsigned bx = static_cast<unsigned>(backend::div_up(moe_ffn, 8));
      const unsigned by = static_cast<unsigned>(tokens * top_k);
      return TS_LAUNCH(qwen4_detail::moe_gate_up_silu_smallb_rocm_kernel, dim3(bx, by), dim3(128), 0, stream, x, ldx,
                       static_cast<const uint8_t*>(w_gate_up.data), static_cast<const uint8_t*>(w_gate_up.scales),
                       w_gate_up.global_scales, moe_ffn, w_gate_up.k, top_k, scratch->expert_offsets,
                       scratch->expert_tks, act);
    }
    if (w_gate_up.k <= 4096 && (w_gate_up.k & 31) == 0 && (ldx & 7) == 0 &&
        ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w_gate_up.data)) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(w_gate_up.scales) & 1u) == 0u) {
      const unsigned bx = static_cast<unsigned>(backend::div_up(moe_ffn, 16));
      const unsigned by = static_cast<unsigned>(tokens * top_k);
      return TS_LAUNCH(qwen4_detail::moe_gate_up_silu_nvfp4_subwave_rocm_kernel, dim3(bx, by), dim3(256), 0, stream, x,
                       ldx, static_cast<const uint8_t*>(w_gate_up.data),
                       static_cast<const uint8_t*>(w_gate_up.scales), w_gate_up.global_scales, moe_ffn, w_gate_up.k,
                       topk_ids, act, tokens, top_k);
    }
#endif
    if (w_gate_up.k <= 4096) {
#if defined(TS_DEVICE_CUDA) && defined(TS_CUDA_HAVE_SM120A)
      if (scratch) scratch->smallb_packed = false;
      if (tokens >= 2 && tokens <= 16 && scratch && scratch->expert_offsets && scratch->expert_tks &&
          w_gate_up.num_experts <= 512 && tokens * top_k < 256 && tokens * top_k <= w_gate_up.num_experts &&
          w_gate_up.k <= 2048 && (w_gate_up.k & 31) == 0 && (ldx & 7) == 0 &&
          ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w_gate_up.data)) & 15u) == 0u &&
          (reinterpret_cast<uintptr_t>(w_gate_up.scales) & 1u) == 0u && qwen4_detail::is_sm120_device()) {
        if (tokens * top_k <= 64) {
          TS_RETURN_IF_ERROR(TS_LAUNCH(qwen4_detail::moe_pack_smallb_warp_kernel, dim3(1), dim3(TS_WARP_SIZE), 0,
                                       stream, topk_ids, tokens * top_k, w_gate_up.num_experts, scratch->expert_offsets,
                                       scratch->expert_tks));
        } else {
          TS_RETURN_IF_ERROR(TS_LAUNCH(qwen4_detail::moe_pack_smallb_cuda_kernel, dim3(1), dim3(256), 0, stream,
                                       topk_ids, tokens * top_k, w_gate_up.num_experts, scratch->expert_offsets,
                                       scratch->expert_tks));
        }
        scratch->smallb_packed = true;
        const unsigned bx = static_cast<unsigned>(backend::div_up(moe_ffn, 4));
        const unsigned by = static_cast<unsigned>(tokens * top_k);
        return TS_LAUNCH(qwen4_detail::moe_gate_up_silu_smallb_cuda_kernel, dim3(bx, by), dim3(128), 0, stream, x, ldx,
                         static_cast<const uint8_t*>(w_gate_up.data), static_cast<const uint8_t*>(w_gate_up.scales),
                         w_gate_up.global_scales, moe_ffn, w_gate_up.k, top_k, scratch->expert_offsets,
                         scratch->expert_tks, act);
      }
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
          const int avg_tok_per_expert = (tokens * top_k) / w_down.num_experts;
          if (avg_tok_per_expert >= 64) {
            const int m_splits = (avg_tok_per_expert >= 96) ? 2 : 1;
            TS_RETURN_IF_ERROR(TS_LAUNCH((qwen4_detail::moe_down_grouped_fp4mma_kernel<128>),
                                         dim3(bx_fp4, static_cast<unsigned>(w_down.num_experts * m_splits)), dim3(256),
                                         0, stream, act_fp4, act_sc, static_cast<const uint8_t*>(w_down.data),
                                         static_cast<const uint8_t*>(w_down.scales), w_down.global_scales, w_down.n,
                                         w_down.k, top_k, m_splits, topk_weights, scratch->expert_offsets,
                                         scratch->expert_tks, scratch->down_accum));
          } else {
            TS_RETURN_IF_ERROR(TS_LAUNCH((qwen4_detail::moe_down_grouped_fp4mma_kernel<64>),
                                         dim3(bx_fp4, static_cast<unsigned>(w_down.num_experts)), dim3(256), 0, stream,
                                         act_fp4, act_sc, static_cast<const uint8_t*>(w_down.data),
                                         static_cast<const uint8_t*>(w_down.scales), w_down.global_scales, w_down.n,
                                         w_down.k, top_k, 1, topk_weights, scratch->expert_offsets, scratch->expert_tks,
                                         scratch->down_accum));
          }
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
#if !defined(__CUDACC__)
    if (tokens >= 2 && tokens <= 16 && scratch && scratch->smallb_packed && scratch->expert_offsets &&
        scratch->expert_tks && scratch->down_accum && w_down.num_experts <= 512 && tokens * top_k < 256 &&
        tokens * top_k <= w_down.num_experts && w_down.n <= 2048 && w_down.k <= 1024 && (w_down.k & 31) == 0 &&
        ((reinterpret_cast<uintptr_t>(act) | reinterpret_cast<uintptr_t>(w_down.data)) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(w_down.scales) & 1u) == 0u) {
      const int total_f = tokens * w_down.n;
      TS_RETURN_IF_ERROR(TS_LAUNCH(qwen4_detail::moe_zero_f32_kernel,
                                   dim3(static_cast<unsigned>(backend::div_up(total_f, 256))), dim3(256), 0, stream,
                                   scratch->down_accum, total_f));
      const unsigned bx = static_cast<unsigned>(backend::div_up(w_down.n, 16));
      const unsigned by = static_cast<unsigned>(tokens * top_k);
      TS_RETURN_IF_ERROR(TS_LAUNCH(qwen4_detail::moe_down_smallb_rocm_kernel, dim3(bx, by), dim3(128), 0, stream, act,
                                   static_cast<const uint8_t*>(w_down.data),
                                   static_cast<const uint8_t*>(w_down.scales), w_down.global_scales, w_down.n,
                                   w_down.k, top_k, topk_weights, scratch->expert_offsets, scratch->expert_tks,
                                   scratch->down_accum));
      return TS_LAUNCH(qwen4_detail::moe_finalize_shared_kernel,
                       dim3(static_cast<unsigned>(backend::div_up(w_down.n, 256)), static_cast<unsigned>(tokens)),
                       dim3(256), 0, stream, scratch->down_accum, shared_out, ld_shared, shared_gate_logit, ld_sgate,
                       out, ld_out, tokens, w_down.n);
    }
    if (top_k * w_down.k <= 4096 && (w_down.k & 31) == 0 &&
        ((reinterpret_cast<uintptr_t>(act) | reinterpret_cast<uintptr_t>(w_down.data)) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(w_down.scales) & 1u) == 0u) {
      const unsigned bx = static_cast<unsigned>(backend::div_up(w_down.n, 16));
      const unsigned by = static_cast<unsigned>(tokens);
      return TS_LAUNCH(qwen4_detail::moe_down_combine_nvfp4_subwave_rocm_kernel, dim3(bx, by), dim3(128), 0, stream, act,
                       static_cast<const uint8_t*>(w_down.data), static_cast<const uint8_t*>(w_down.scales),
                       w_down.global_scales, w_down.n, w_down.k, topk_ids, topk_weights, shared_out, ld_shared,
                       shared_gate_logit, ld_sgate, out, ld_out, tokens, top_k);
    }
#endif
    if (w_down.k <= 1024) {
#if defined(TS_DEVICE_CUDA) && defined(TS_CUDA_HAVE_SM120A)
      if (tokens >= 2 && tokens <= 16 && scratch && scratch->smallb_packed && scratch->expert_offsets &&
          scratch->expert_tks && scratch->down_accum && w_down.num_experts <= 512 && tokens * top_k < 256 &&
          tokens * top_k <= w_down.num_experts && (w_down.k & 31) == 0 &&
          ((reinterpret_cast<uintptr_t>(act) | reinterpret_cast<uintptr_t>(w_down.data)) & 15u) == 0u &&
          (reinterpret_cast<uintptr_t>(w_down.scales) & 1u) == 0u && qwen4_detail::is_sm120_device()) {
        const int total_f = tokens * w_down.n;
        TS_RETURN_IF_ERROR(TS_LAUNCH(qwen4_detail::moe_zero_f32_kernel,
                                     dim3(static_cast<unsigned>(backend::div_up(total_f, 256))), dim3(256), 0, stream,
                                     scratch->down_accum, total_f));
        const unsigned bx = static_cast<unsigned>(backend::div_up(w_down.n, 8));
        const unsigned by = static_cast<unsigned>(tokens * top_k);
        TS_RETURN_IF_ERROR(TS_LAUNCH(qwen4_detail::moe_down_smallb_cuda_kernel, dim3(bx, by), dim3(128), 0, stream, act,
                                     static_cast<const uint8_t*>(w_down.data),
                                     static_cast<const uint8_t*>(w_down.scales), w_down.global_scales, w_down.n,
                                     w_down.k, top_k, topk_weights, scratch->expert_offsets, scratch->expert_tks,
                                     scratch->down_accum));
        return TS_LAUNCH(qwen4_detail::moe_finalize_shared_kernel,
                         dim3(static_cast<unsigned>(backend::div_up(w_down.n, 256)), static_cast<unsigned>(tokens)),
                         dim3(256), 0, stream, scratch->down_accum, shared_out, ld_shared, shared_gate_logit, ld_sgate,
                         out, ld_out, tokens, w_down.n);
      }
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
