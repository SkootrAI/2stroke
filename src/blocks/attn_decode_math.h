// The FP32 recipe of q, k and v of one token: what the attention kernels (decode, and prefill later) and the host
// emulation of the tests run. The order of every operation is fixed and nothing is fused unless written as fmaf, so host
// and device get the same bits, and so do decode and prefill: the stored keys do not depend on the path.
//
//   ss = sum of u^2: 32 channels by halves (lanes l and l ^ 16, then ^ 8, 4, 2, 1), then the 32-groups in order
//   r  = 1 / sqrt(ss / d + eps);  y = (u r) gain;  rotate y (rope.h);  round to the KV format, q to FP16
#pragma once

#include <cmath>

#include "blocks/kv.h"
#include "blocks/rope.h"

namespace ts {
namespace blocks {

TS_BLK_HD float attn_square(float u) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  return u * u;
}

TS_BLK_HD float attn_norm_factor(float ss, int d, float eps) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const float m = ss / static_cast<float>(d);
  const float a = m + eps;
  return 1.0f / sqrtf(a);
}

TS_BLK_HD float attn_norm_apply(float u, float r, float gain) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const float y = u * r;
  return y * gain;
}

// Sum of squares of d values, the order of the kernels.
inline float attn_sum_squares(const float* u, int d) {
  float ss = 0.0f;
  for (int w = 0; w < d / 32; ++w) {
    float lane[32];
    for (int i = 0; i < 32; ++i) lane[i] = attn_square(u[w * 32 + i]);
    for (int m = 16; m > 0; m >>= 1)
      for (int i = 0; i < m; ++i) lane[i] = lane[i] + lane[i + m];
    ss = ss + lane[0];
  }
  return ss;
}

// One head vector: normalized (gain not null) and rotated. out must not alias u.
inline void attn_norm_rotate(const float* u, const uint16_t* gain, int d, float eps, const uint64_t* turns, int32_t pos,
                             float* out) {
  const float r = gain ? attn_norm_factor(attn_sum_squares(u, d), d, eps) : 0.0f;
  const int half = d / 2;
  for (int j = 0; j < d; ++j) {
    const int p = rope_partner(j, half);
    const float own = gain ? attn_norm_apply(u[j], r, blk_bf16(gain[j])) : u[j];
    const float par = gain ? attn_norm_apply(u[p], r, blk_bf16(gain[p])) : u[p];
    out[j] = rope_rotate(rope_cs(turns[j & (half - 1)], pos), j >= half, own, par);
  }
}

}  // namespace blocks
}  // namespace ts
