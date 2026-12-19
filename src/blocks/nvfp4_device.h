// NVFP4 numbers on the device and the decode kernel. .hip files only.
//
// Decode kernel: y[b] = round(residual[b] + S * sum_k (e s) x[b][k]) for up to 4 rows of x in BF16, reading W once. A warp
// walks one band (16 rows) in T16 order: lane l has row l % 16 and reads the 16-byte chunk 2 i + l / 16 (32 codes), so a
// step of a warp is 512 contiguous bytes. Arithmetic is FP32 throughout: the codes' block sums, times the block scale
// (exact values), and S on the finished sum. The warps of a block can split K, and with SwiGLU half of them take the gate
// bands and half the same bands of up; partial sums meet in LDS.
#pragma once

#include <climits>

#include "blocks/block_device.h"
#include "blocks/nvfp4.h"

namespace ts {
namespace blocks {
namespace nvfp4_detail {

using half2 = ts_half2_v;

// Streaming weight load helpers: avoid polluting L1 with single-use weights and hint 256B L2 fetch on Blackwell.
TS_DEVICE dev::u32x4 nvfp4_ld_u32x4(const uint8_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  dev::u32x4 v;
  asm("ld.global.L1::evict_first.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
      : "l"(ptr));
  return v;
#else
  return *reinterpret_cast<const dev::u32x4*>(ptr);
#endif
}

TS_DEVICE uint32_t nvfp4_ld_u32(const uint8_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint32_t v;
  asm("ld.global.L1::evict_first.L2::256B.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
#else
  return *reinterpret_cast<const uint32_t*>(ptr);
#endif
}

// No load moves down across this, and what needs `q` comes after it.
TS_DEVICE void issue_before(dev::u32x4& q) {
#if defined(__HIP_DEVICE_COMPILE__)
  __asm__ volatile("" : "+v"(q) : : "memory");
#else
  (void)q;
#endif
}

// Byte j of a code word (elements 2j, 2j + 1) as two FP16 of value E2M1 * 2^-14: exponent and mantissa bits moved up;
// E2M1 subnormals become FP16 subnormals.
TS_DEVICE uint32_t e2m1_pair(uint32_t word, int j) {
  const uint32_t b = word >> (8 * j);
  return ((b << 9) & 0x0e00u) | ((b << 12) & 0x8000u) | ((b << 21) & 0x0e000000u) | ((b << 24) & 0x80000000u);
}
TS_DEVICE float half_lo(uint32_t pair) { return ts_half_to_float(ts_bit_cast<ts_half>(static_cast<uint16_t>(pair & 0xffffu))); }
TS_DEVICE float half_hi(uint32_t pair) { return ts_half_to_float(ts_bit_cast<ts_half>(static_cast<uint16_t>(pair >> 16))); }

// E4M3 byte times 2^14: as FP16 it is the value times 2^-8.
TS_DEVICE float e4m3_f(uint32_t byte) {
  return half_lo(((byte & 0x7fu) << 7) | ((byte & 0x80u) << 8)) * 4194304.0f;  // 2^8 and 2^14 for the codes
}

struct Segments {
  int end[kMaxScaleSegments];  // rows below end[i] (and not below end[i - 1]) have scale[i]
  float scale[kMaxScaleSegments];
};

TS_DEVICE float segment_scale(const Segments& s, int row) {
  float v = s.scale[kMaxScaleSegments - 1];
#pragma unroll
  for (int i = kMaxScaleSegments - 2; i >= 0; --i)
    if (row < s.end[i]) v = s.scale[i];
  return v;
}

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / TS_WARP_SIZE;
#if defined(TS_DEVICE_CUDA)
constexpr int kTargetWarps = 2048;  // saturate high-SM NVIDIA GPUs without over-splitting medium/large N
#else
constexpr int kTargetWarps = 1024;  // keep all SIMDs well-occupied (e.g. 64 CUs / 128 SIMDs on gfx1201)
#endif

struct GemvParams {
  const uint8_t* codes;
  const uint8_t* scales;
  const uint8_t* codes_up;
  const uint8_t* scales_up;
  int n;
  int k;
  const uint16_t* x;
  int ldx;
  int nb;
  void* y;
  dev::DType y_type;
  int ldy;
  const void* residual;
  int ld_residual;
  Segments seg;
  Segments seg_up;
  int ks_shift;
  int glu;
  const uint16_t* x_seg[2];
  int seg_row[2];
  float sq_relu_clamp = 0.0f;
};

// The waves a SIMD the decode kernel is scheduled and limited to, for b rows (TS_NVFP4_WAVES below), an architecture's own. It is
// chosen by measurement over every shape of the gate (bench_linear.cpp, mode nvfp4-waves), not by one.
constexpr int nvfp4_waves(int b) {
#if defined(__gfx1151__)
  return b == 1 ? 8 : b == 2 ? 9 : 6;
#else
  return b == 1 ? 12 : b == 2 ? 9 : 6;
#endif
}

// Whether every wave starts its run at another step and goes round, so that the waves of a launch do not walk their runs in step: a
// matter of how a memory answers (read patterns of bench_linear.cpp, mode memory). On gfx1151, where with the K split of
// nvfp4_split() it takes 22 to 39 % off every decode shape of Qwen3-8B at 1, 2 and 4 rows (bench_linear.cpp, mode nvfp4-cuts).
//
// The order of the sum. The first step of a wave is a function of its band and slice alone, so a row's sum does not depend on the
// rows beside it. The sum is of the same products in another order. A block sum of 16 products adds them one after the other (16
// roundings at most), a lane adds its k / (32 ks) block sums in turn (one rounding each; the factor of the block is fused), 1 step
// joins the two lanes of a row and ks - 1 the slices: no product meets more than 16 + k / (32 ks) + 1 + ks roundings (with the zero
// each starts from), whatever step comes first. At ks = 4 that is 53 at 4,096 inputs and 117 at 12,288, where one slice meets 146
// and 402. The worst-case error, that many times 2^-24 of the sum of |products|, is smaller than with one slice or two at every
// width from 1,024 inputs on.
constexpr bool nvfp4_turned() {
#if defined(__gfx1151__)
  return true;
#else
  return false;
#endif
}
// The first of n steps.
TS_DEVICE int first_step(int band, int kslice, int n) {
  return static_cast<int>(((static_cast<uint32_t>(band) * 8 + static_cast<uint32_t>(kslice)) * 2654435761u) >> 16) % n;
}

// What a build may do to the loop besides its sizes (tests/blocks/linear_fixed_nvfp4.hip tries them).
template <class Shape>
struct LoopTune {
  static constexpr int waves(int b) { return nvfp4_waves(b); }
  static constexpr bool kTurned = nvfp4_turned();
  TS_DEVICE static void before_loop() {}
};

// The waves a SIMD the kernel is scheduled for. Without it the compiler decides for the whole kernel from the region that needs
// the most registers: here it took 12, 9 and 6 for 1, 2 and 4 rows by itself, and 16, 16 and 10 as soon as any one size was a
// constant. The loop was then the same code ordered for few registers, with its loads and dependent products back to back,
// 5 to 33 % slower. The numbers say what the loop needs.
#if defined(__HIP_DEVICE_COMPILE__)
#define TS_NVFP4_WAVES(n) __attribute__((amdgpu_waves_per_eu(2, n)))
#else
#define TS_NVFP4_WAVES(n)
#endif
template <int B, class Shape>
TS_DEVICE void gemv_body(GemvParams p, int blk_idx) {
  TS_SHARED float part[kWarps][16][B];
  Shape::apply(p);
  const int lane = static_cast<int>(ts_lane());
  const int warp = static_cast<int>(ts_warp());
  const int r = lane & 15, h = lane >> 4;
  const int ks = 1 << p.ks_shift;
  const int kslice = warp & (ks - 1);
  const int unit = warp >> p.ks_shift;            // row warps of this block
  const int units = kWarps >> p.ks_shift;
  const int mat = p.glu ? unit & 1 : 0;           // 0 gate or the matrix, 1 up
  const int outs = p.glu ? units / 2 : units;     // output bands of a block
  const int band = blk_idx * outs + (p.glu ? unit >> 1 : unit);
  // Bands past the matrix read the last one; their sums are never stored.
  const int live_band = (band + 1) * 16 <= p.n ? band : p.n / 16 - 1;
  const uint8_t* cband = (mat ? p.codes_up : p.codes) + static_cast<size_t>(live_band) * 8 * p.k + lane * 16;
  const uint8_t* sband = (mat ? p.scales_up : p.scales) + static_cast<size_t>(live_band) * p.k + r * 4;

  const int words = p.k / 64;  // a step: one scale word, 64 inputs
  const int per = (words + ks - 1) >> p.ks_shift;
  const int beg = kslice * per;
  const int end = min(words, beg + per);
  const int band_row = live_band * 16;
  const uint16_t* xbase = (p.x_seg[1] && band_row >= p.seg_row[1]) ? p.x_seg[1]
                        : (p.x_seg[0] && band_row >= p.seg_row[0]) ? p.x_seg[0]
                                                                   : p.x;
  const uint16_t* xrow[B];
#pragma unroll
  for (int b = 0; b < B; ++b) xrow[b] = xbase + static_cast<size_t>(b < p.nb ? b : p.nb - 1) * p.ldx + h * 32;

  float acc[B];
#pragma unroll
  for (int b = 0; b < B; ++b) acc[b] = 0.0f;
  constexpr bool kTurned = LoopTune<Shape>::kTurned;
  const int turn = kTurned && end > beg ? first_step(p.glu ? band * 2 + mat : band, kslice, end - beg) : 0;
  LoopTune<Shape>::before_loop();
  const int nsteps = end - beg;
  if (nsteps > 0) {
    auto step_idx = [&](int it) {
      int i = it;
      if constexpr (kTurned) {
        i += turn;
        if (i >= end) i -= nsteps;
      }
      return i;
    };
    int i_cur = step_idx(beg);
    dev::u32x4 q_cur = nvfp4_ld_u32x4(cband + static_cast<size_t>(i_cur) * 512);
    uint32_t sw_cur = nvfp4_ld_u32(sband + static_cast<size_t>(i_cur) * 64) >> (16 * h);
    constexpr bool kPrefetchX = (B <= 2);
    dev::u32x4 xv_cur[kPrefetchX ? B : 1][4];
    if constexpr (kPrefetchX) {
#pragma unroll
      for (int b = 0; b < B; ++b) {
        const dev::u32x4* xp = reinterpret_cast<const dev::u32x4*>(xrow[b] + static_cast<size_t>(i_cur) * 64);
#pragma unroll
        for (int w = 0; w < 4; ++w) xv_cur[b][w] = xp[w];
      }
    }

    for (int it = beg; it < end; ++it) {
      dev::u32x4 q_nxt;
      uint32_t sw_nxt = 0;
      dev::u32x4 xv_nxt[kPrefetchX ? B : 1][4];
      const bool has_next = (it + 1) < end;
      int i_nxt = i_cur;
      if (has_next) {
        i_nxt = step_idx(it + 1);
        q_nxt = nvfp4_ld_u32x4(cband + static_cast<size_t>(i_nxt) * 512);
        sw_nxt = nvfp4_ld_u32(sband + static_cast<size_t>(i_nxt) * 64) >> (16 * h);
        if constexpr (kPrefetchX) {
#pragma unroll
          for (int b = 0; b < B; ++b) {
            const dev::u32x4* xp = reinterpret_cast<const dev::u32x4*>(xrow[b] + static_cast<size_t>(i_nxt) * 64);
#pragma unroll
            for (int w = 0; w < 4; ++w) xv_nxt[b][w] = xp[w];
          }
        }
      }
      issue_before(q_cur);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
      // Scale x by 2^-3 in __hfma2 to keep FP16 accumulation overflow-free; fold *8.0f into E4M3 scale (256 * 8 = 2048).
      const float s0 = half_lo(((sw_cur & 0x7fu) << 7) | ((sw_cur & 0x80u) << 8)) * 2048.0f;
      const float s1 = half_lo((((sw_cur >> 8) & 0x7fu) << 7) | (((sw_cur >> 8) & 0x80u) << 8)) * 2048.0f;
#pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        __half2 h0[B], h1[B];
#pragma unroll
        for (int w = 2 * blk; w < 2 * blk + 2; ++w) {
          uint32_t pr[4];
          asm("{ .reg .b8 b0, b1, b2, b3; \n"
              "  mov.b32 {b0, b1, b2, b3}, %4; \n"
              "  cvt.rn.f16x2.e2m1x2 %0, b0; \n"
              "  cvt.rn.f16x2.e2m1x2 %1, b1; \n"
              "  cvt.rn.f16x2.e2m1x2 %2, b2; \n"
              "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
              : "=r"(pr[0]), "=r"(pr[1]), "=r"(pr[2]), "=r"(pr[3])
              : "r"(q_cur[w]));
          const __half2 w0 = *reinterpret_cast<const __half2*>(&pr[0]);
          const __half2 w1 = *reinterpret_cast<const __half2*>(&pr[1]);
          const __half2 w2 = *reinterpret_cast<const __half2*>(&pr[2]);
          const __half2 w3 = *reinterpret_cast<const __half2*>(&pr[3]);
#pragma unroll
          for (int b = 0; b < B; ++b) {
            const dev::u32x4 xv =
                kPrefetchX ? xv_cur[b][w]
                           : reinterpret_cast<const dev::u32x4*>(xrow[b] + static_cast<size_t>(i_cur) * 64)[w];
            const __half2 x0 = __floats2half2_rn(__uint_as_float(xv[0] << 16) * 0.125f, __uint_as_float(xv[0] & 0xffff0000u) * 0.125f);
            const __half2 x1 = __floats2half2_rn(__uint_as_float(xv[1] << 16) * 0.125f, __uint_as_float(xv[1] & 0xffff0000u) * 0.125f);
            const __half2 x2 = __floats2half2_rn(__uint_as_float(xv[2] << 16) * 0.125f, __uint_as_float(xv[2] & 0xffff0000u) * 0.125f);
            const __half2 x3 = __floats2half2_rn(__uint_as_float(xv[3] << 16) * 0.125f, __uint_as_float(xv[3] & 0xffff0000u) * 0.125f);
            if (w == 2 * blk) {
              h0[b] = __hfma2(w1, x1, __hmul2(w0, x0));
              h1[b] = __hfma2(w3, x3, __hmul2(w2, x2));
            } else {
              h0[b] = __hfma2(w1, x1, __hfma2(w0, x0, h0[b]));
              h1[b] = __hfma2(w3, x3, __hfma2(w2, x2, h1[b]));
            }
          }
        }
        const float sc = blk ? s1 : s0;
#pragma unroll
        for (int b = 0; b < B; ++b) {
          const float2 f = __half22float2(__hadd2(h0[b], h1[b]));
          acc[b] = fmaf(sc, f.x + f.y, acc[b]);
        }
      }
#else
      const float s0 = e4m3_f(sw_cur), s1 = e4m3_f(sw_cur >> 8);
#pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        float v0[B], v1[B];
#pragma unroll
        for (int b = 0; b < B; ++b) v0[b] = v1[b] = 0.0f;
#pragma unroll
        for (int w = 2 * blk; w < 2 * blk + 2; ++w) {
          float e[8];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const uint32_t pr = e2m1_pair(q_cur[w], j);
            e[2 * j] = half_lo(pr);
            e[2 * j + 1] = half_hi(pr);
          }
#pragma unroll
          for (int b = 0; b < B; ++b) {
            const dev::u32x4 xv =
                kPrefetchX ? xv_cur[b][w]
                           : reinterpret_cast<const dev::u32x4*>(xrow[b] + static_cast<size_t>(i_cur) * 64)[w];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              v0[b] = fmaf(e[2 * j], __uint_as_float(xv[j] << 16), v0[b]);
              v1[b] = fmaf(e[2 * j + 1], __uint_as_float(xv[j] & 0xffff0000u), v1[b]);
            }
          }
        }
        const float sc = blk ? s1 : s0;
#pragma unroll
        for (int b = 0; b < B; ++b) acc[b] = fmaf(sc, v0[b] + v1[b], acc[b]);
      }
#endif
      if (has_next) {
        i_cur = i_nxt;
        q_cur = q_nxt;
        sw_cur = sw_nxt;
        if constexpr (kPrefetchX) {
#pragma unroll
          for (int b = 0; b < B; ++b)
#pragma unroll
            for (int w = 0; w < 4; ++w) xv_cur[b][w] = xv_nxt[b][w];
        }
      }
    }
  }
#pragma unroll
  for (int b = 0; b < B; ++b) acc[b] += ts_shfl_xor(acc[b], 16);
  if (p.ks_shift == 0 && !p.glu) {
    if (lane >= 16) return;
    const int row = band * 16 + lane;
    if (row >= p.n) return;
    const float sc = segment_scale(p.seg, row);
#pragma unroll
    for (int b = 0; b < B; ++b) {
      if (b >= p.nb) break;
      float v = acc[b] * sc;
      if (p.residual) v += dev::load_elem(p.y_type, p.residual, static_cast<size_t>(b) * p.ld_residual + row);
      if (p.sq_relu_clamp > 0.0f) {
        if (v <= 0.0f) {
          v = 0.0f;
        } else {
          const float t = p.sq_relu_clamp * tanhf(v / p.sq_relu_clamp);
          v = t * t;
        }
      }
      dev::store_elem(p.y_type, p.y, static_cast<size_t>(b) * p.ldy + row, v);
    }
    return;
  }
#pragma unroll
  for (int b = 0; b < B; ++b) {
    if (lane < 16) part[warp][lane][b] = acc[b];
  }
  ts_barrier();

  if (kslice != 0 || mat != 0 || lane >= 16) return;
  const int row = band * 16 + lane;
  if (row >= p.n) return;
#pragma unroll
  for (int b = 0; b < B; ++b) {
    if (b >= p.nb) break;
    float v = 0.0f;
    for (int j = 0; j < ks; ++j) v += part[warp + j][lane][b];
    v *= segment_scale(p.seg, row);
    if (p.glu) {
      float u = 0.0f;
      for (int j = 0; j < ks; ++j) u += part[warp + ks + j][lane][b];
      v = dev::silu(v) * (u * segment_scale(p.seg_up, row));
    }
    if (p.residual) v += dev::load_elem(p.y_type, p.residual, static_cast<size_t>(b) * p.ld_residual + row);
    if (p.sq_relu_clamp > 0.0f) {
      if (v <= 0.0f) {
        v = 0.0f;
      } else {
        const float t = p.sq_relu_clamp * tanhf(v / p.sq_relu_clamp);
        v = t * t;
      }
    }
    dev::store_elem(p.y_type, p.y, static_cast<size_t>(b) * p.ldy + row, v);
  }
}

template <int B, class Shape>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) TS_NVFP4_WAVES(LoopTune<Shape>::waves(B)) gemv_kernel(GemvParams p) {
  gemv_body<B, Shape>(p, static_cast<int>(ts_block_x()));
}

#if defined(TS_DEVICE_CUDA)
template <int B, int BF16_KS>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads)
nvfp4_bf16_paired_gemv_kernel(GemvParams p, const uint16_t* w_bf16, int n_bf16, uint16_t* y_bf16, int ld_bf16,
                              int bf16_blocks) {
  static_assert(kWarps % BF16_KS == 0 && TS_WARP_SIZE == 32);
  const int blk = static_cast<int>(ts_block_x());
  if (blk < bf16_blocks) {
    const int lane = static_cast<int>(ts_lane());
    const int warp = static_cast<int>(ts_warp());
    const int kslice = warp % BF16_KS;
    const int unit = warp / BF16_KS;
    constexpr int kUnits = kWarps / BF16_KS;
    const int row = blk * kUnits + unit;
    const int live_row = row < n_bf16 ? row : (n_bf16 - 1);

    const int total_vec8 = p.k >> 3;  // p.k % 64 == 0
    const int per_slice = (total_vec8 + BF16_KS - 1) / BF16_KS;
    const int beg = kslice * per_slice;
    const int end = min(total_vec8, beg + per_slice);

    const uint8_t* wrow = reinterpret_cast<const uint8_t*>(w_bf16 + static_cast<size_t>(live_row) * p.k);
    const uint16_t* xrow[B];
#pragma unroll
    for (int b = 0; b < B; ++b) xrow[b] = p.x + static_cast<size_t>(b < p.nb ? b : p.nb - 1) * p.ldx;

    float acc[B];
#pragma unroll
    for (int b = 0; b < B; ++b) acc[b] = 0.0f;

    for (int v = beg + lane; v < end; v += TS_WARP_SIZE) {
      const dev::u32x4 wv = nvfp4_ld_u32x4(wrow + static_cast<size_t>(v) * 16u);
      float wf[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        wf[2 * j] = __uint_as_float(wv[j] << 16);
        wf[2 * j + 1] = __uint_as_float(wv[j] & 0xffff0000u);
      }
#pragma unroll
      for (int b = 0; b < B; ++b) {
        const dev::u32x4 xv = reinterpret_cast<const dev::u32x4*>(xrow[b])[v];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          acc[b] = fmaf(wf[2 * j], __uint_as_float(xv[j] << 16), acc[b]);
          acc[b] = fmaf(wf[2 * j + 1], __uint_as_float(xv[j] & 0xffff0000u), acc[b]);
        }
      }
    }

    if constexpr (BF16_KS == 1) {
      if (row >= n_bf16) return;
#pragma unroll
      for (int b = 0; b < B; ++b) {
        if (b >= p.nb) break;
        const float sum = ts_warp_sum(acc[b]);
        if (lane == 0) y_bf16[static_cast<size_t>(b) * ld_bf16 + row] = static_cast<uint16_t>(dev::to_bf16(sum));
      }
    } else {
      TS_SHARED float bpart[kWarps][B];
#pragma unroll
      for (int b = 0; b < B; ++b) {
        const float sum = ts_warp_sum(acc[b]);
        if (lane == 0) bpart[warp][b] = sum;
      }
      ts_barrier();
      if (kslice == 0 && lane == 0 && row < n_bf16) {
#pragma unroll
        for (int b = 0; b < B; ++b) {
          if (b >= p.nb) break;
          float total = 0.0f;
#pragma unroll
          for (int j = 0; j < BF16_KS; ++j) total += bpart[warp + j][b];
          y_bf16[static_cast<size_t>(b) * ld_bf16 + row] = static_cast<uint16_t>(dev::to_bf16(total));
        }
      }
    }
    return;
  }
  gemv_body<B, dev::RuntimeShape>(p, blk - bf16_blocks);
}
#endif

Segments segments_of(const MatrixDesc& m);
Status plan_gemv(const Nvfp4Args& a, GemvParams* p, int* blocks);
// Splits a planned call by 2^split.
inline void split_gemv(int split, GemvParams* p, int* blocks) {
  p->ks_shift = split;
  *blocks = backend::div_up(p->n / 16, (kWarps >> split) / (p->glu ? 2 : 1));
}
// plan_gemv() with the split of the stream's device.
Status plan_gemv_on(backend::Stream& s, const Nvfp4Args& a, GemvParams* p, int* blocks);

template <int B, class Shape>
Status launch_gemv(backend::Stream& s, const GemvParams& p, int blocks) {
  return TS_LAUNCH((gemv_kernel<B, Shape>), dim3(static_cast<unsigned>(blocks)), dim3(kThreads), 0, s, p);
}

}  // namespace nvfp4_detail
}  // namespace blocks
}  // namespace ts
