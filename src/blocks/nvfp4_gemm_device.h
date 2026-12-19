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
  const uint8_t* next_codes;
  const uint8_t* next_scales;
  int next_n;
  int next_k;
  float sq_relu_clamp = 0.0f;
};

// Eight codes (one word) times a block scale as eight BF16 values.
TS_DEVICE dev::u32x4 expand_word(uint32_t word, float s) {
  dev::u32x4 o;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
  uint32_t pr[4];
  asm("{ .reg .b8 b0, b1, b2, b3; \n"
      "  mov.b32 {b0, b1, b2, b3}, %4; \n"
      "  cvt.rn.f16x2.e2m1x2 %0, b0; \n"
      "  cvt.rn.f16x2.e2m1x2 %1, b1; \n"
      "  cvt.rn.f16x2.e2m1x2 %2, b2; \n"
      "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
      : "=r"(pr[0]), "=r"(pr[1]), "=r"(pr[2]), "=r"(pr[3])
      : "r"(word));
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float f0 = half_lo(pr[j]) * s;
    const float f1 = half_hi(pr[j]) * s;
    o[j] = (__float_as_uint(f0) >> 16) | (__float_as_uint(f1) & 0xffff0000u);
  }
#else
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t pr = e2m1_pair(word, j);
    o[j] = (__float_as_uint(half_lo(pr) * s) >> 16) | (__float_as_uint(half_hi(pr) * s) & 0xffff0000u);
  }
#endif
  return o;
}

template <class T>
struct Nvfp4Source {
  using P = GemmParams;
  static constexpr bool kWantsSqReluEpi = true;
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
      const float s0 = half_lo(((s[i] & 0x7fu) << 7) | ((s[i] & 0x80u) << 8)) * 256.0f;
      const float s1 = half_lo((((s[i] >> 8) & 0x7fu) << 7) | (((s[i] >> 8) & 0x80u) << 8)) * 256.0f;
#else
      const float s0 = e4m3_f(s[i]), s1 = e4m3_f(s[i] >> 8);
#endif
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
