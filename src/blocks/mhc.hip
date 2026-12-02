#include "blocks/mhc.h"

#include <cmath>

#include "backend/device_compat.h"
#include "blocks/block_device.h"

namespace ts {
namespace blocks {
namespace {

TS_DEVICE float mhc_bf16(uint16_t b) { return __uint_as_float(static_cast<uint32_t>(b) << 16); }

TS_DEVICE uint16_t mhc_to_bf16(float f) { return static_cast<uint16_t>(dev::to_bf16(f)); }

TS_DEVICE float logsumexp2(float a, float b) {
  const float m = fmaxf(a, b);
  return m + logf(expf(a - m) + expf(b - m));
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256)
mhc_enter_kernel(const uint16_t* TS_RESTRICT x, uint16_t* TS_RESTRICT res, int tokens, int width, int ld) {
  const int t = static_cast<int>(ts_block_y());
  const int d = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  if (t >= tokens || d >= width) return;
  const uint16_t v = x[static_cast<size_t>(t) * ld + d];
  res[(static_cast<size_t>(t) * 2 + 0) * ld + d] = v;
  res[(static_cast<size_t>(t) * 2 + 1) * ld + d] = v;
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256)
mhc_leave_kernel(const uint16_t* TS_RESTRICT res, uint16_t* TS_RESTRICT x, int tokens, int width, int ld) {
  const int t = static_cast<int>(ts_block_y());
  const int d = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  if (t >= tokens || d >= width) return;
  const float s0 = mhc_bf16(res[(static_cast<size_t>(t) * 2 + 0) * ld + d]);
  const float s1 = mhc_bf16(res[(static_cast<size_t>(t) * 2 + 1) * ld + d]);
  x[static_cast<size_t>(t) * ld + d] = mhc_to_bf16(0.5f * (s0 + s1));
}

// One block of 256 threads per token t:
// 1. Compute RMS of flat(res[t]) across 2*width elements.
// 2. Compute 8 FP32 dot products W[0..7] . normalized(flat(res[t])) + bias[0..7].
// 3. Thread 0 runs sigmoid + 20-iter 2x2 Sinkhorn in log space and writes state[t][0..5].
// 4. All threads compute branch[t][d] = pre_scale * (pre[0]*r0 + pre[1]*r1).
TS_GLOBAL void TS_LAUNCH_BOUNDS(256)
mhc_route_kernel(const uint16_t* TS_RESTRICT res, const float* TS_RESTRICT weight, const float* TS_RESTRICT bias,
                 uint16_t* TS_RESTRICT branch, float* TS_RESTRICT state, int tokens, int width, int ld,
                 int iterations, float pre_scale) {
  const int t = static_cast<int>(ts_block_x());
  const int tid = static_cast<int>(ts_thread_x());
  if (t >= tokens) return;

  const uint16_t* r0 = res + (static_cast<size_t>(t) * 2 + 0) * ld;
  const uint16_t* r1 = res + (static_cast<size_t>(t) * 2 + 1) * ld;
  const int flat_len = 2 * width;

  TS_SHARED float s_red[8];
  TS_SHARED float s_dots[8][8];
  TS_SHARED float s_pre[2];

  const int lane = tid & 31, warp = tid >> 5;
  float sq = 0.0f;
  for (int d = tid; d < width; d += 256) {
    const float v0 = mhc_bf16(r0[d]);
    const float v1 = mhc_bf16(r1[d]);
    sq = fmaf(v0, v0, sq);
    sq = fmaf(v1, v1, sq);
  }
  sq = ts_warp_sum(sq);
  if (lane == 0) s_red[warp] = sq;
  ts_barrier();
  float tot_sq = 0.0f;
  for (int i = 0; i < 8; ++i) tot_sq += s_red[i];
  const float inv = rsqrtf(tot_sq / static_cast<float>(flat_len) + 1e-6f);

  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int d = tid; d < width; d += 256) {
    const float n0 = mhc_bf16(r0[d]) * inv;
    const float n1 = mhc_bf16(r1[d]) * inv;
    for (int o = 0; o < 8; ++o) {
      const float* wo = weight + static_cast<size_t>(o) * flat_len;
      acc[o] = fmaf(wo[d], n0, acc[o]);
      acc[o] = fmaf(wo[width + d], n1, acc[o]);
    }
  }
  for (int o = 0; o < 8; ++o) {
    const float wsum = ts_warp_sum(acc[o]);
    if (lane == 0) s_dots[o][warp] = wsum;
  }
  ts_barrier();

  if (tid == 0) {
    float logits[8];
    for (int o = 0; o < 8; ++o) {
      float s = bias[o];
      for (int i = 0; i < 8; ++i) s += s_dots[o][i];
      logits[o] = s;
    }
    s_pre[0] = 1.0f / (1.0f + expf(-logits[0]));
    s_pre[1] = 1.0f / (1.0f + expf(-logits[1]));
    const float post0 = 2.0f / (1.0f + expf(-logits[2]));
    const float post1 = 2.0f / (1.0f + expf(-logits[3]));
    float m00 = logits[4], m01 = logits[5], m10 = logits[6], m11 = logits[7];
    for (int it = 0; it < iterations; ++it) {
      const float r0_lse = logsumexp2(m00, m01);
      const float r1_lse = logsumexp2(m10, m11);
      m00 -= r0_lse;
      m01 -= r0_lse;
      m10 -= r1_lse;
      m11 -= r1_lse;
      const float c0_lse = logsumexp2(m00, m10);
      const float c1_lse = logsumexp2(m01, m11);
      m00 -= c0_lse;
      m10 -= c0_lse;
      m01 -= c1_lse;
      m11 -= c1_lse;
    }
    float* st = state + static_cast<size_t>(t) * 6;
    st[0] = post0;
    st[1] = post1;
    st[2] = expf(m00);
    st[3] = expf(m01);
    st[4] = expf(m10);
    st[5] = expf(m11);
  }
  ts_barrier();

  const float p0 = s_pre[0] * pre_scale;
  const float p1 = s_pre[1] * pre_scale;
  uint16_t* dst = branch + static_cast<size_t>(t) * ld;
  for (int d = tid; d < width; d += 256) {
    dst[d] = mhc_to_bf16(p0 * mhc_bf16(r0[d]) + p1 * mhc_bf16(r1[d]));
  }
}

// Fused (optional) mhc_merge + mhc_route + RMSNorm.
// Uses 512 threads per token with float4 vectorized weight loads. For width <= 4096 (8 elems/thread),
// r0 and r1 stay in registers across merge, RMS, 8-way router dot product, branch mix, and output RMSNorm.
template <bool kMerge>
TS_GLOBAL void TS_LAUNCH_BOUNDS(512)
mhc_route_norm_kernel(uint16_t* TS_RESTRICT res, const uint16_t* TS_RESTRICT prev_out, const float* TS_RESTRICT weight,
                      const float* TS_RESTRICT bias, float* TS_RESTRICT state, const uint16_t* TS_RESTRICT norm_gain,
                      uint16_t* TS_RESTRICT h_out, int tokens, int width, int ld, int iterations, float pre_scale,
                      float norm_eps, float norm_gain_bias) {
  const int t = static_cast<int>(ts_block_x());
  const int tid = static_cast<int>(ts_thread_x());
  if (t >= tokens) return;

  uint16_t* r0_ptr = res + (static_cast<size_t>(t) * 2 + 0) * ld;
  uint16_t* r1_ptr = res + (static_cast<size_t>(t) * 2 + 1) * ld;
  const int flat_len = 2 * width;
  const int lane = tid & 31, warp = tid >> 5;  // 16 warps (512 threads)

  TS_SHARED float s_red[16];
  TS_SHARED float s_dots[8][16];
  TS_SHARED float s_pre[2];

  float post0 = 0.0f, post1 = 0.0f, pm00 = 0.0f, pm01 = 0.0f, pm10 = 0.0f, pm11 = 0.0f;
  const uint16_t* po_ptr = nullptr;
  if constexpr (kMerge) {
    const float* st = state + static_cast<size_t>(t) * 6;
    post0 = st[0];
    post1 = st[1];
    pm00 = st[2];
    pm01 = st[3];
    pm10 = st[4];
    pm11 = st[5];
    po_ptr = prev_out + static_cast<size_t>(t) * ld;
  }

  // Fast register-resident path when width == 4096 (each of 512 threads holds 2 float4s = 8 elements).
  if (width == 4096) {
    float r0[8], r1[8];
    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int d = (k * 512 + tid) * 4;
      uint2 u0 = *reinterpret_cast<const uint2*>(r0_ptr + d);
      uint2 u1 = *reinterpret_cast<const uint2*>(r1_ptr + d);
      float a0 = mhc_bf16(static_cast<uint16_t>(u0.x & 0xffffu));
      float a1 = mhc_bf16(static_cast<uint16_t>(u0.x >> 16));
      float a2 = mhc_bf16(static_cast<uint16_t>(u0.y & 0xffffu));
      float a3 = mhc_bf16(static_cast<uint16_t>(u0.y >> 16));
      float b0 = mhc_bf16(static_cast<uint16_t>(u1.x & 0xffffu));
      float b1 = mhc_bf16(static_cast<uint16_t>(u1.x >> 16));
      float b2 = mhc_bf16(static_cast<uint16_t>(u1.y & 0xffffu));
      float b3 = mhc_bf16(static_cast<uint16_t>(u1.y >> 16));
      if constexpr (kMerge) {
        uint2 up = *reinterpret_cast<const uint2*>(po_ptr + d);
        float p0 = mhc_bf16(static_cast<uint16_t>(up.x & 0xffffu));
        float p1 = mhc_bf16(static_cast<uint16_t>(up.x >> 16));
        float p2 = mhc_bf16(static_cast<uint16_t>(up.y & 0xffffu));
        float p3 = mhc_bf16(static_cast<uint16_t>(up.y >> 16));
        float na0 = pm00 * a0 + pm01 * b0 + post0 * p0;
        float nb0 = pm10 * a0 + pm11 * b0 + post1 * p0;
        float na1 = pm00 * a1 + pm01 * b1 + post0 * p1;
        float nb1 = pm10 * a1 + pm11 * b1 + post1 * p1;
        float na2 = pm00 * a2 + pm01 * b2 + post0 * p2;
        float nb2 = pm10 * a2 + pm11 * b2 + post1 * p2;
        float na3 = pm00 * a3 + pm01 * b3 + post0 * p3;
        float nb3 = pm10 * a3 + pm11 * b3 + post1 * p3;
        uint2 nu0, nu1;
        nu0.x = static_cast<uint32_t>(mhc_to_bf16(na0)) | (static_cast<uint32_t>(mhc_to_bf16(na1)) << 16);
        nu0.y = static_cast<uint32_t>(mhc_to_bf16(na2)) | (static_cast<uint32_t>(mhc_to_bf16(na3)) << 16);
        nu1.x = static_cast<uint32_t>(mhc_to_bf16(nb0)) | (static_cast<uint32_t>(mhc_to_bf16(nb1)) << 16);
        nu1.y = static_cast<uint32_t>(mhc_to_bf16(nb2)) | (static_cast<uint32_t>(mhc_to_bf16(nb3)) << 16);
        *reinterpret_cast<uint2*>(r0_ptr + d) = nu0;
        *reinterpret_cast<uint2*>(r1_ptr + d) = nu1;
        a0 = mhc_bf16(static_cast<uint16_t>(nu0.x & 0xffffu));
        a1 = mhc_bf16(static_cast<uint16_t>(nu0.x >> 16));
        a2 = mhc_bf16(static_cast<uint16_t>(nu0.y & 0xffffu));
        a3 = mhc_bf16(static_cast<uint16_t>(nu0.y >> 16));
        b0 = mhc_bf16(static_cast<uint16_t>(nu1.x & 0xffffu));
        b1 = mhc_bf16(static_cast<uint16_t>(nu1.x >> 16));
        b2 = mhc_bf16(static_cast<uint16_t>(nu1.y & 0xffffu));
        b3 = mhc_bf16(static_cast<uint16_t>(nu1.y >> 16));
      }
      r0[k * 4 + 0] = a0; r0[k * 4 + 1] = a1; r0[k * 4 + 2] = a2; r0[k * 4 + 3] = a3;
      r1[k * 4 + 0] = b0; r1[k * 4 + 1] = b1; r1[k * 4 + 2] = b2; r1[k * 4 + 3] = b3;
      sq = fmaf(a0, a0, sq); sq = fmaf(a1, a1, sq); sq = fmaf(a2, a2, sq); sq = fmaf(a3, a3, sq);
      sq = fmaf(b0, b0, sq); sq = fmaf(b1, b1, sq); sq = fmaf(b2, b2, sq); sq = fmaf(b3, b3, sq);
    }
    sq = ts_warp_sum(sq);
    if (lane == 0) s_red[warp] = sq;
    ts_barrier();
    float tot_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) tot_sq += s_red[i];
    const float inv = rsqrtf(tot_sq / static_cast<float>(flat_len) + 1e-6f);

    float n0[8], n1[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      n0[i] = r0[i] * inv;
      n1[i] = r1[i] * inv;
    }

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (int o = 0; o < 8; ++o) {
      const float* wo = weight + static_cast<size_t>(o) * flat_len;
      float s = 0.0f;
      #pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int d = (k * 512 + tid) * 4;
        float4 w0 = *reinterpret_cast<const float4*>(wo + d);
        float4 w1 = *reinterpret_cast<const float4*>(wo + width + d);
        s = fmaf(w0.x, n0[k * 4 + 0], s);
        s = fmaf(w0.y, n0[k * 4 + 1], s);
        s = fmaf(w0.z, n0[k * 4 + 2], s);
        s = fmaf(w0.w, n0[k * 4 + 3], s);
        s = fmaf(w1.x, n1[k * 4 + 0], s);
        s = fmaf(w1.y, n1[k * 4 + 1], s);
        s = fmaf(w1.z, n1[k * 4 + 2], s);
        s = fmaf(w1.w, n1[k * 4 + 3], s);
      }
      acc[o] = s;
    }
    #pragma unroll
    for (int o = 0; o < 8; ++o) {
      const float wsum = ts_warp_sum(acc[o]);
      if (lane == 0) s_dots[o][warp] = wsum;
    }
    ts_barrier();

    if (tid == 0) {
      float logits[8];
      for (int o = 0; o < 8; ++o) {
        float s = bias[o];
        for (int i = 0; i < 16; ++i) s += s_dots[o][i];
        logits[o] = s;
      }
      s_pre[0] = 1.0f / (1.0f + expf(-logits[0]));
      s_pre[1] = 1.0f / (1.0f + expf(-logits[1]));
      const float npost0 = 2.0f / (1.0f + expf(-logits[2]));
      const float npost1 = 2.0f / (1.0f + expf(-logits[3]));
      float m00 = logits[4], m01 = logits[5], m10 = logits[6], m11 = logits[7];
      for (int it = 0; it < iterations; ++it) {
        const float r0_lse = logsumexp2(m00, m01);
        const float r1_lse = logsumexp2(m10, m11);
        m00 -= r0_lse; m01 -= r0_lse; m10 -= r1_lse; m11 -= r1_lse;
        const float c0_lse = logsumexp2(m00, m10);
        const float c1_lse = logsumexp2(m01, m11);
        m00 -= c0_lse; m10 -= c0_lse; m01 -= c1_lse; m11 -= c1_lse;
      }
      float* st = state + static_cast<size_t>(t) * 6;
      st[0] = npost0; st[1] = npost1;
      st[2] = expf(m00); st[3] = expf(m01); st[4] = expf(m10); st[5] = expf(m11);
    }
    ts_barrier();

    const float p0 = s_pre[0] * pre_scale;
    const float p1 = s_pre[1] * pre_scale;
    float br[8];
    float bsq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      br[i] = p0 * r0[i] + p1 * r1[i];
      bsq = fmaf(br[i], br[i], bsq);
    }
    bsq = ts_warp_sum(bsq);
    if (lane == 0) s_red[warp] = bsq;
    ts_barrier();
    float tot_bsq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) tot_bsq += s_red[i];
    const float inv_b = rsqrtf(tot_bsq / static_cast<float>(width) + norm_eps);

    uint16_t* dst = h_out + static_cast<size_t>(t) * ld;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int d = (k * 512 + tid) * 4;
      uint2 ug = *reinterpret_cast<const uint2*>(norm_gain + d);
      float g0 = mhc_bf16(static_cast<uint16_t>(ug.x & 0xffffu)) + norm_gain_bias;
      float g1 = mhc_bf16(static_cast<uint16_t>(ug.x >> 16)) + norm_gain_bias;
      float g2 = mhc_bf16(static_cast<uint16_t>(ug.y & 0xffffu)) + norm_gain_bias;
      float g3 = mhc_bf16(static_cast<uint16_t>(ug.y >> 16)) + norm_gain_bias;
      uint2 ho;
      ho.x = static_cast<uint32_t>(mhc_to_bf16(br[k * 4 + 0] * inv_b * g0)) |
             (static_cast<uint32_t>(mhc_to_bf16(br[k * 4 + 1] * inv_b * g1)) << 16);
      ho.y = static_cast<uint32_t>(mhc_to_bf16(br[k * 4 + 2] * inv_b * g2)) |
             (static_cast<uint32_t>(mhc_to_bf16(br[k * 4 + 3] * inv_b * g3)) << 16);
      *reinterpret_cast<uint2*>(dst + d) = ho;
    }
    return;
  }

  // Generic fallback for any width != 4096.
  float sq = 0.0f;
  for (int d = tid; d < width; d += 512) {
    float v0 = mhc_bf16(r0_ptr[d]);
    float v1 = mhc_bf16(r1_ptr[d]);
    if constexpr (kMerge) {
      const float b = mhc_bf16(po_ptr[d]);
      const uint16_t nv0 = mhc_to_bf16(pm00 * v0 + pm01 * v1 + post0 * b);
      const uint16_t nv1 = mhc_to_bf16(pm10 * v0 + pm11 * v1 + post1 * b);
      r0_ptr[d] = nv0;
      r1_ptr[d] = nv1;
      v0 = mhc_bf16(nv0);
      v1 = mhc_bf16(nv1);
    }
    sq = fmaf(v0, v0, sq);
    sq = fmaf(v1, v1, sq);
  }
  sq = ts_warp_sum(sq);
  if (lane == 0) s_red[warp] = sq;
  ts_barrier();
  float tot_sq = 0.0f;
  for (int i = 0; i < 16; ++i) tot_sq += s_red[i];
  const float inv = rsqrtf(tot_sq / static_cast<float>(flat_len) + 1e-6f);

  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int d = tid; d < width; d += 512) {
    const float n0 = mhc_bf16(r0_ptr[d]) * inv;
    const float n1 = mhc_bf16(r1_ptr[d]) * inv;
    for (int o = 0; o < 8; ++o) {
      const float* wo = weight + static_cast<size_t>(o) * flat_len;
      acc[o] = fmaf(wo[d], n0, acc[o]);
      acc[o] = fmaf(wo[width + d], n1, acc[o]);
    }
  }
  for (int o = 0; o < 8; ++o) {
    const float wsum = ts_warp_sum(acc[o]);
    if (lane == 0) s_dots[o][warp] = wsum;
  }
  ts_barrier();

  if (tid == 0) {
    float logits[8];
    for (int o = 0; o < 8; ++o) {
      float s = bias[o];
      for (int i = 0; i < 16; ++i) s += s_dots[o][i];
      logits[o] = s;
    }
    s_pre[0] = 1.0f / (1.0f + expf(-logits[0]));
    s_pre[1] = 1.0f / (1.0f + expf(-logits[1]));
    const float npost0 = 2.0f / (1.0f + expf(-logits[2]));
    const float npost1 = 2.0f / (1.0f + expf(-logits[3]));
    float m00 = logits[4], m01 = logits[5], m10 = logits[6], m11 = logits[7];
    for (int it = 0; it < iterations; ++it) {
      const float r0_lse = logsumexp2(m00, m01);
      const float r1_lse = logsumexp2(m10, m11);
      m00 -= r0_lse; m01 -= r0_lse; m10 -= r1_lse; m11 -= r1_lse;
      const float c0_lse = logsumexp2(m00, m10);
      const float c1_lse = logsumexp2(m01, m11);
      m00 -= c0_lse; m10 -= c0_lse; m01 -= c1_lse; m11 -= c1_lse;
    }
    float* st = state + static_cast<size_t>(t) * 6;
    st[0] = npost0; st[1] = npost1;
    st[2] = expf(m00); st[3] = expf(m01); st[4] = expf(m10); st[5] = expf(m11);
  }
  ts_barrier();

  const float p0 = s_pre[0] * pre_scale;
  const float p1 = s_pre[1] * pre_scale;
  float bsq = 0.0f;
  for (int d = tid; d < width; d += 512) {
    const float b = p0 * mhc_bf16(r0_ptr[d]) + p1 * mhc_bf16(r1_ptr[d]);
    bsq = fmaf(b, b, bsq);
  }
  bsq = ts_warp_sum(bsq);
  if (lane == 0) s_red[warp] = bsq;
  ts_barrier();
  float tot_bsq = 0.0f;
  for (int i = 0; i < 16; ++i) tot_bsq += s_red[i];
  const float inv_b = rsqrtf(tot_bsq / static_cast<float>(width) + norm_eps);

  uint16_t* dst = h_out + static_cast<size_t>(t) * ld;
  for (int d = tid; d < width; d += 512) {
    const float b = p0 * mhc_bf16(r0_ptr[d]) + p1 * mhc_bf16(r1_ptr[d]);
    const float g = mhc_bf16(norm_gain[d]) + norm_gain_bias;
    dst[d] = mhc_to_bf16(b * inv_b * g);
  }
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256)
mhc_merge_kernel(uint16_t* TS_RESTRICT res, const uint16_t* TS_RESTRICT branch_out, const float* TS_RESTRICT state,
                 int tokens, int width, int ld) {
  const int t = static_cast<int>(ts_block_y());
  const int d = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  if (t >= tokens || d >= width) return;
  const float* st = state + static_cast<size_t>(t) * 6;
  const float post0 = st[0], post1 = st[1];
  const float m00 = st[2], m01 = st[3], m10 = st[4], m11 = st[5];
  const size_t i0 = (static_cast<size_t>(t) * 2 + 0) * ld + d;
  const size_t i1 = (static_cast<size_t>(t) * 2 + 1) * ld + d;
  const float r0 = mhc_bf16(res[i0]);
  const float r1 = mhc_bf16(res[i1]);
  const float b = mhc_bf16(branch_out[static_cast<size_t>(t) * ld + d]);
  res[i0] = mhc_to_bf16(m00 * r0 + m01 * r1 + post0 * b);
  res[i1] = mhc_to_bf16(m10 * r0 + m11 * r1 + post1 * b);
}

}  // namespace

Status mhc_enter(backend::Stream& stream, const uint16_t* x, uint16_t* res, int tokens, int width, int ld) {
  if (tokens < 1 || width < 1) return Status::ok();
  hipStream_t hs = static_cast<hipStream_t>(stream.native_handle());
  hipLaunchKernelGGL(mhc_enter_kernel, dim3((width + 255) / 256, tokens), dim3(256), 0, hs, x, res, tokens, width, ld);
  return Status::ok();
}

Status mhc_leave(backend::Stream& stream, const uint16_t* res, uint16_t* x, int tokens, int width, int ld) {
  if (tokens < 1 || width < 1) return Status::ok();
  hipStream_t hs = static_cast<hipStream_t>(stream.native_handle());
  hipLaunchKernelGGL(mhc_leave_kernel, dim3((width + 255) / 256, tokens), dim3(256), 0, hs, res, x, tokens, width, ld);
  return Status::ok();
}

Status mhc_route(backend::Stream& stream, const uint16_t* res, const float* weight, const float* bias,
                 uint16_t* branch, float* state, int tokens, int width, int ld, int iterations, float pre_scale) {
  if (tokens < 1 || width < 1) return Status::ok();
  hipStream_t hs = static_cast<hipStream_t>(stream.native_handle());
  hipLaunchKernelGGL(mhc_route_kernel, dim3(tokens), dim3(256), 0, hs, res, weight, bias, branch, state, tokens, width,
                     ld, iterations, pre_scale);
  return Status::ok();
}

Status mhc_route_norm(backend::Stream& stream, uint16_t* res, const uint16_t* prev_branch_out, const float* weight,
                      const float* bias, float* state, const uint16_t* norm_gain, uint16_t* h_out, int tokens,
                      int width, int ld, int iterations, float pre_scale, float norm_eps, float norm_gain_bias) {
  if (tokens < 1 || width < 1) return Status::ok();
  hipStream_t hs = static_cast<hipStream_t>(stream.native_handle());
  if (prev_branch_out) {
    hipLaunchKernelGGL(mhc_route_norm_kernel<true>, dim3(tokens), dim3(512), 0, hs, res, prev_branch_out, weight, bias,
                       state, norm_gain, h_out, tokens, width, ld, iterations, pre_scale, norm_eps, norm_gain_bias);
  } else {
    hipLaunchKernelGGL(mhc_route_norm_kernel<false>, dim3(tokens), dim3(512), 0, hs, res, nullptr, weight, bias,
                       state, norm_gain, h_out, tokens, width, ld, iterations, pre_scale, norm_eps, norm_gain_bias);
  }
  return Status::ok();
}

Status mhc_merge(backend::Stream& stream, uint16_t* res, const uint16_t* branch_out, const float* state,
                 int tokens, int width, int ld) {
  if (tokens < 1 || width < 1) return Status::ok();
  hipStream_t hs = static_cast<hipStream_t>(stream.native_handle());
  hipLaunchKernelGGL(mhc_merge_kernel, dim3((width + 255) / 256, tokens), dim3(256), 0, hs, res, branch_out, state,
                     tokens, width, ld);
  return Status::ok();
}

}  // namespace blocks
}  // namespace ts
