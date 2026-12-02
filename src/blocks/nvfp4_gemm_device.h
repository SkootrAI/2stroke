// The NVFP4 source of the prefill GEMM (gemm_bf16_device.h) and its launch plan. .hip files only.
//
// A thread fetches T16 chunks: the 8 warps of a block own the 8 bands of a tile (128 rows), and lane l has row l % 16 and
// the chunks of half l / 16 of a step, so a warp's load is 512 contiguous bytes. put() expands 32 codes times their two
// block scales to BF16, which is exact, so the WMMA sees the stored values and S multiplies the finished FP32 sum.
#pragma once

#include "blocks/gemm_bf16_device.h"
#include "blocks/nvfp4_device.h"

namespace ts {
namespace blocks {
namespace nvfp4_detail {

// The members of gemm_detail::Params (the kernel uses the same names), with the NVFP4 planes.
struct GemmParams {
  const uint16_t* x;
  int ldx;
  int m;
  const uint8_t* codes;
  const uint8_t* scales;
  const uint8_t* codes_up;
  const uint8_t* scales_up;
  int n;
  int k;
  void* y;
  dev::DType y_type;
  int ldy;
  const void* residual;
  int ld_residual;
  int glu;
  int m_first;
  Segments seg;
  Segments seg_up;
};

// Eight codes (one word) times a block scale (e4m3_f, which carries 2^14) as eight BF16 values.
TS_DEVICE dev::u32x4 expand_word(uint32_t word, float s) {
  dev::u32x4 o;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t pr = e2m1_pair(word, j);
    o[j] = (__float_as_uint(half_lo(pr) * s) >> 16) | (__float_as_uint(half_hi(pr) * s) & 0xffff0000u);
  }
  return o;
}

template <class T>
struct Nvfp4Source {
  using P = GemmParams;
  static_assert(T::kBN == 128 && T::kKB % 64 == 0, "a warp a band, whole scale words");
  static constexpr int kC = T::kKB / 64;  // chunks of 32 codes a thread moves per step
  int wr, wc;
  const uint8_t *cp, *sp;
  dev::u32x4 q[kC];
  uint32_t s[kC];
  template <bool GLU>
  TS_DEVICE void init(const P& p, int t, int n0) {
    const int lane = t & 31, r = lane & 15, h = lane >> 4, warp = t >> 5;
    wr = warp * 16 + r;
    wc = h * (T::kKB / 2);
    const int bands = p.n / 16;
    const int band = n0 / 16 + (GLU ? warp & 3 : warp);
    const size_t live = static_cast<size_t>(band < bands ? band : n0 / 16);
    const bool up = GLU && warp >= 4;
    cp = (up ? p.codes_up : p.codes) + live * 8 * p.k + r * 16 + static_cast<size_t>(h) * kC * 256;
    sp = (up ? p.scales_up : p.scales) + live * p.k + r * 4;
    half_ = h;
  }
  TS_DEVICE void fetch(int kt) {
    const int c0 = kt * (T::kKB / 32);  // the step's first chunk; this thread's are c0 + h * kC + i
#pragma unroll
    for (int i = 0; i < kC; ++i) {
      q[i] = *reinterpret_cast<const dev::u32x4*>(cp + static_cast<size_t>(c0 + i) * 256);
      const int c = c0 + half_ * kC + i;
      s[i] = *reinterpret_cast<const uint32_t*>(sp + static_cast<size_t>(c >> 1) * 64) >> (16 * (c & 1));
    }
  }
  TS_DEVICE void put(dev::u32x4* d) const {
#pragma unroll
    for (int i = 0; i < kC; ++i) {
      const float s0 = e4m3_f(s[i]), s1 = e4m3_f(s[i] >> 8);
#pragma unroll
      for (int w = 0; w < 4; ++w) d[i * 4 + w] = expand_word(q[i][w], w < 2 ? s0 : s1);
    }
  }
  static TS_DEVICE float finish(const P& p, float sum, int n, bool up) { return sum * segment_scale(up ? p.seg_up : p.seg, n); }

 private:
  int half_;
};

Status plan_gemm(const Nvfp4Args& a, GemmParams* p);

}  // namespace nvfp4_detail
}  // namespace blocks
}  // namespace ts
