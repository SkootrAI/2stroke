// The RMSNorm kernel and its launch plan (norm.hip; the fixed-size builds of the 2 % gate). .hip files only.
#pragma once

#include "blocks/block_device.h"
#include "blocks/norm.h"

namespace ts {
namespace blocks {
namespace norm_detail {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / TS_WARP_SIZE;
constexpr int kChunks = kMaxNormWidth / 8 / kThreads;  // chunks of 8 elements a thread keeps in registers

struct Params {
  const char* x;
  int ldx;
  const uint16_t* gain;
  int width;
  float eps;
  float rcp_width;
  int tokens;
  uint16_t* h;
  int ldh;
  const int32_t* row_logit;
  RowErrors rows;
  float gain_bias;
};

// One block per output row: sum of squares over the block, then scale.
// F32: the input is FP32. LOGIT: output rows are batch rows (the head). TAIL: the width is not a multiple of 8.
template <bool F32, bool LOGIT, bool TAIL, class Shape>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) norm_kernel(Params p) {
  TS_SHARED float part[kWarps];
  Shape::apply(p);
  const int t = static_cast<int>(ts_thread_x());
  const int row = static_cast<int>(ts_block_x());
  const int nc = (p.width + 7) / 8;
  uint16_t* dst = p.h + static_cast<size_t>(row) * p.ldh;

  int src = row, seq;
  if constexpr (LOGIT) {
    src = p.row_logit[row];
    seq = p.rows.row_seq ? p.rows.row_seq[row] : -1;
    if (seq >= p.rows.max_seqs) seq = -1;
    if (src < 0) {
      for (int c = t; c < nc; c += kThreads)
        for (int j = 0; j < 8; ++j)
          if (c * 8 + j < p.width) dst[c * 8 + j] = 0;
      return;
    }
  } else {
    seq = dev::live_seq(p.rows, row);
    if (seq == -1) return;
  }

  const char* xr = p.x + static_cast<size_t>(src) * p.ldx * (F32 ? 4 : 2);
  float v[kChunks][8];
  float ss = 0.0f;
#pragma unroll
  for (int i = 0; i < kChunks; ++i) {
    const int c = t + i * kThreads;
    if (c < nc) {
      if constexpr (F32) {
        const dev::u32x4 a = reinterpret_cast<const dev::u32x4*>(xr)[2 * c], b = reinterpret_cast<const dev::u32x4*>(xr)[2 * c + 1];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          v[i][j] = __uint_as_float(a[j]);
          v[i][4 + j] = __uint_as_float(b[j]);
        }
      } else {
        const dev::u32x4 a = reinterpret_cast<const dev::u32x4*>(xr)[c];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          v[i][2 * j] = __uint_as_float(a[j] << 16);
          v[i][2 * j + 1] = __uint_as_float(a[j] & 0xffff0000u);
        }
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (TAIL && c * 8 + j >= p.width) v[i][j] = 0.0f;  // past the width: padding, whatever it holds
        ss = fmaf(v[i][j], v[i][j], ss);
      }
    }
  }
  ss = ts_warp_sum(ss);
  if (ts_lane() == 0) part[ts_warp()] = ss;
  ts_barrier();
  float total = 0.0f;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) total += part[w];
  if (t == 0 && !(total <= 3.402823466e38f)) dev::set_error(p.rows, seq, model::kErrNonFinite);
  const float inv = 1.0f / sqrtf(fmaf(total, p.rcp_width, p.eps));

#pragma unroll
  for (int i = 0; i < kChunks; ++i) {
    const int c = t + i * kThreads;
    if (c < nc) {
      const dev::u32x4 g = reinterpret_cast<const dev::u32x4*>(p.gain)[c];
      uint32_t o[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        o[2 * j] = dev::to_bf16((__uint_as_float(g[j] << 16) + p.gain_bias) * (v[i][2 * j] * inv));
        o[2 * j + 1] = dev::to_bf16((__uint_as_float(g[j] & 0xffff0000u) + p.gain_bias) * (v[i][2 * j + 1] * inv));
      }
      if (!TAIL || c * 8 + 8 <= p.width) {
        const dev::u32x4 q = {o[0] | (o[1] << 16), o[2] | (o[3] << 16), o[4] | (o[5] << 16), o[6] | (o[7] << 16)};
        reinterpret_cast<dev::u32x4*>(dst)[c] = q;
      } else {
        for (int j = 0; j < 8; ++j)
          if (c * 8 + j < p.width) dst[c * 8 + j] = static_cast<uint16_t>(o[j]);
      }
    }
  }
}

Status plan(const NormArgs& a, Params* p);

template <bool F32, bool LOGIT, class Shape>
Status launch_tail(backend::Stream& s, const Params& p) {
  const dim3 grid(static_cast<unsigned>(p.tokens));
  if (p.width % 8 != 0) return TS_LAUNCH((norm_kernel<F32, LOGIT, true, Shape>), grid, dim3(kThreads), 0, s, p);
  return TS_LAUNCH((norm_kernel<F32, LOGIT, false, Shape>), grid, dim3(kThreads), 0, s, p);
}

template <class Shape>
Status launch(backend::Stream& s, const Params& p, bool f32) {
  if (p.row_logit) return f32 ? launch_tail<true, true, Shape>(s, p) : launch_tail<false, true, Shape>(s, p);
  return f32 ? launch_tail<true, false, Shape>(s, p) : launch_tail<false, false, Shape>(s, p);
}

}  // namespace norm_detail
}  // namespace blocks
}  // namespace ts
