// Batched decode GEMV on WMMA: Y[b][n] = epilogue(sum_k X[b][k] W[n][k]) for 2..16 FP16 or BF16
// activation columns over Q8G weights, reading W once.
//
// Why: the FP32 GEMV spends about (2 + B) ALU operations per weight byte, which at B >= 8 exceeds
// what the R9700 can issue at full memory bandwidth (~15 operations per byte). Here the multiply
// is a 16 x 16 x 16 WMMA with the batch as the A rows (padded with zeros to 16) and 16 weight
// rows as the B columns, so the cost per weight is only the int8 -> FP16/BF16 conversion (exact)
// and the result is the same math as the FP32 GEMV: exact int8 * x products, FP32 sums, and the
// group scale applied to each group's FP32 partial sum.
//
// Work split: a warp owns T tiles of 16 weight rows (T = 1; 2 for GLU gate/up pairs) and a K
// slice, stepping K by KB = 128 (64 when K or the group needs it). Lane l loads the bytes of row
// (l % 16) that its WMMA operand needs and the matching x values of batch row (l % 16). The K
// positions inside a block are permuted per half-wave on gfx12 (lane half h holds
// k = KB/2 h .. KB/2 h + KB/2 - 1 and feeds 8 of them per WMMA step); A and B use the same
// mapping, so the sum is unchanged. On gfx11 both half-waves must hold the same data, so each
// lane loads all KB bytes (the duplicate addresses in one load instruction cost no extra memory
// traffic). With KB = 128 each step reads a full 128-byte line of each of the 16 rows.
// The warps of a block split K when there are few rows, and add their partial sums through LDS.
#include "backend/device_compat.h"
#include "kernels/dense/dense.h"
#include "kernels/dense/dense_device.h"
#include "kernels/dense/gemv_internal.h"
#include "kernels/dense/wmma_arch.h"

namespace ts {
namespace kernels {
namespace dense {
namespace {

constexpr int kThreads = 256;
[[maybe_unused]] constexpr int kWarps = kThreads / TS_WARP_SIZE;

// KB = K elements per loop step (64 or 128). On gfx12 a lane holds KB / 2 consecutive bytes of its
// row (k = KB/2 * h ..); on gfx11 all KB bytes (both half-waves hold the same data).
#if defined(TS_WMMA_GFX11)
template <int KB>
constexpr int w_loads() { return KB / 16; }  // u32x4_t of W per lane per tile per step
template <int KB>
constexpr int x_loads() { return KB / 8; }   // u32x4_t of x per lane per step
#else
template <int KB>
constexpr int w_loads() { return KB / 32; }
template <int KB>
constexpr int x_loads() { return KB / 16; }
#endif

template <DType XT, int T, int KB>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) gemv_wmma_kernel(WmmaGemvParams p) {
  [[maybe_unused]] constexpr int kWLoads = w_loads<KB>();
  [[maybe_unused]] constexpr int kXLoads = x_loads<KB>();
#if defined(TS_WMMA_GFX11) || defined(TS_WMMA_GFX12)
  using namespace wmma;
  const int lane = static_cast<int>(ts_lane());
  const int warp = static_cast<int>(ts_warp());
  const int kslice = warp & ((1 << p.ks_shift) - 1);
  const int rowgroup = static_cast<int>(ts_block_x()) * (kWarps >> p.ks_shift) + (warp >> p.ks_shift);
  const int col = lane & 15;
  const int half = lane >> 4;
  // GLU: tiles (2u, 2u + 1) are the gate and up rows of the same 16 outputs.
  const int out0 = rowgroup * (p.glu ? T * 8 : T * 16);

  // Weight row of tile t for this lane (rows past n are clamped and never stored).
  const uint8_t* wrow[T];
  const float* srow[T];
#pragma unroll
  for (int t = 0; t < T; ++t) {
    const bool up = p.glu && (t & 1);
    int n = p.glu ? out0 + (t / 2) * 16 + col : out0 + t * 16 + col;
    n = n < p.n ? n : p.n - 1;
    wrow[t] = (up ? p.w_up : p.w) + static_cast<size_t>(n) * p.k;
    srow[t] = (up ? p.s_up : p.s) + static_cast<size_t>(n) * p.ngroups;
  }
#if defined(TS_WMMA_GFX11)
  const int kofs = 0;
#else
  const int kofs = (KB / 2) * half;
#endif
  const bool xvalid = col < p.nb;
  // The warp's rows lie in one segment (segment starts are multiples of 32 outputs).
  const void* xbase = out0 >= p.seg2 ? p.x2 : out0 >= p.seg1 ? p.x1 : p.x;
  const uint8_t* xrow = static_cast<const uint8_t*>(xbase) + static_cast<size_t>(xvalid ? col : 0) * p.ldx * 2;

  const int blocks = p.k / KB;
  const int per_slice = (blocks + (1 << p.ks_shift) - 1) >> p.ks_shift;
  const int bb = kslice * per_slice;
  const int be = min(blocks, bb + per_slice);

  float8_t acc[T], part[T];
#pragma unroll
  for (int t = 0; t < T; ++t)
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      acc[t][e] = 0.0f;
      part[t][e] = 0.0f;
    }
  int group = bb < be ? (bb * KB) >> p.gshift : 0;
  // The scale of the group being accumulated, loaded with the weights of its first block so the
  // flush at the group's end never waits on memory.
  float cur_sc[T];
#pragma unroll
  for (int t = 0; t < T; ++t) cur_sc[t] = 0.0f;

  for (int blk = bb; blk < be; ++blk) {
    const int kb = blk * KB;
    u32x4_t wv[T][kWLoads];
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
      for (int i = 0; i < kWLoads; ++i) wv[t][i] = *reinterpret_cast<const u32x4_t*>(wrow[t] + kb + kofs + 16 * i);
    u32x4_t xv[kXLoads];
#pragma unroll
    for (int i = 0; i < kXLoads; ++i)
      xv[i] = xvalid ? *reinterpret_cast<const u32x4_t*>(xrow + static_cast<size_t>(kb + kofs) * 2 + 16 * i)
                     : u32x4_t{0, 0, 0, 0};

    const int g = kb >> p.gshift;
    float new_sc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) new_sc[t] = srow[t][g];
    if (g != group || blk == bb) {
      if (blk != bb) {
#pragma unroll
        for (int t = 0; t < T; ++t)
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            acc[t][e] = fmaf(part[t][e], cur_sc[t], acc[t][e]);
            part[t][e] = 0.0f;
          }
      }
#pragma unroll
      for (int t = 0; t < T; ++t) cur_sc[t] = new_sc[t];
      group = g;
    }

#pragma unroll
    for (int s = 0; s < KB / 16; ++s) {
#if defined(TS_WMMA_GFX12)
      // Step s: K slots = bytes 8 s .. 8 s + 7 of this lane's KB / 2 (words 2 s, 2 s + 1), and
      // the x values 8 s .. 8 s + 7 of its KB / 2 (u32x4_t number s).
      const u32x4_t xs = xv[s];
#pragma unroll
      for (int t = 0; t < T; ++t) {
        const u32x4_t c = wv[t][s >> 1];
        const uint32_t lo = (s & 1) ? c.z : c.x;
        const uint32_t hi = (s & 1) ? c.w : c.y;
        if constexpr (XT == DType::kF16) {
          const u32x2_t a = int8x4_to_f16(lo), b = int8x4_to_f16(hi);
          const half8_t bw = __builtin_bit_cast(half8_t, u32x4_t{a.x, a.y, b.x, b.y});
          part[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(half8_t, xs), bw, part[t]);
        } else {
          const u32x2_t a = int8x4_to_bf16(lo), b = int8x4_to_bf16(hi);
          const short8_t bw = __builtin_bit_cast(short8_t, u32x4_t{a.x, a.y, b.x, b.y});
          part[t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(__builtin_bit_cast(short8_t, xs), bw, part[t]);
        }
      }
#else
      // Step s: K = 16 s .. 16 s + 15 of the block: W u32x4_t number s, x u32x4_t numbers 2 s, 2 s + 1.
      const u32x8_t xa = {xv[2 * s].x, xv[2 * s].y, xv[2 * s].z, xv[2 * s].w,
                          xv[2 * s + 1].x, xv[2 * s + 1].y, xv[2 * s + 1].z, xv[2 * s + 1].w};
#pragma unroll
      for (int t = 0; t < T; ++t) {
        const u32x4_t c = wv[t][s];
        if constexpr (XT == DType::kF16) {
          const u32x2_t a = int8x4_to_f16(c.x), b = int8x4_to_f16(c.y), d = int8x4_to_f16(c.z), e = int8x4_to_f16(c.w);
          const u32x8_t bw = {a.x, a.y, b.x, b.y, d.x, d.y, e.x, e.y};
          part[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(__builtin_bit_cast(half16_t, xa),
                                                               __builtin_bit_cast(half16_t, bw), part[t]);
        } else {
          const u32x2_t a = int8x4_to_bf16(c.x), b = int8x4_to_bf16(c.y), d = int8x4_to_bf16(c.z), e = int8x4_to_bf16(c.w);
          const u32x8_t bw = {a.x, a.y, b.x, b.y, d.x, d.y, e.x, e.y};
          part[t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(__builtin_bit_cast(short16_t, xa),
                                                                __builtin_bit_cast(short16_t, bw), part[t]);
        }
      }
#endif
    }
  }
  if (bb < be) {
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[t][e] = fmaf(part[t][e], cur_sc[t], acc[t][e]);
  }

  if (p.ks_shift > 0) {
    TS_SHARED float red[kWarps][T][8][TS_WARP_SIZE];
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
      for (int e = 0; e < 8; ++e) red[warp][t][e][lane] = acc[t][e];
    ts_barrier();
    if (kslice != 0) return;
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        float v = 0.0f;
        for (int j = 0; j < (1 << p.ks_shift); ++j) v += red[warp + j][t][e][lane];
        acc[t][e] = v;
      }
  }

  // Lane l holds column (weight row) l % 16 of each tile, for batch rows b(e).
#pragma unroll
  for (int t = 0; t < T; ++t) {
    if (p.glu && (t & 1)) continue;
    const int n = p.glu ? out0 + (t / 2) * 16 + col : out0 + t * 16 + col;
    if (n >= p.n) continue;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
#if defined(TS_WMMA_GFX11)
      const int b = 2 * e + half;
#else
      const int b = 8 * half + e;
#endif
      if (b >= p.nb) continue;
      const float g = acc[t][e];
      const float u = p.glu ? acc[(t + 1) % T][e] : 0.0f;
      const float v = dev::epilogue(p.ep, p.y_type, g, u, static_cast<size_t>(b) * p.ep.ld_aux + n);
      dev::store_elem(p.y_type, p.y, static_cast<size_t>(b) * p.ldy + n, v);
    }
  }
#else
  (void)p;
#endif
}

}  // namespace

Status launch_gemv_wmma(backend::Stream& stream, const WmmaGemvParams& p, DType x_type, int tiles, int kblock,
                        int blocks) {
#define TS_WMMA_LAUNCH(XT, T, KB) \
  return TS_LAUNCH((gemv_wmma_kernel<XT, T, KB>), dim3(blocks), dim3(kThreads), 0, stream, p)
  const bool f16 = x_type == DType::kF16;
  if (tiles == 1) {
    if (kblock == 128) {
      if (f16) TS_WMMA_LAUNCH(DType::kF16, 1, 128);
      TS_WMMA_LAUNCH(DType::kBF16, 1, 128);
    }
    if (f16) TS_WMMA_LAUNCH(DType::kF16, 1, 64);
    TS_WMMA_LAUNCH(DType::kBF16, 1, 64);
  }
  if (kblock == 128) {
    if (f16) TS_WMMA_LAUNCH(DType::kF16, 2, 128);
    TS_WMMA_LAUNCH(DType::kBF16, 2, 128);
  }
  if (f16) TS_WMMA_LAUNCH(DType::kF16, 2, 64);
  TS_WMMA_LAUNCH(DType::kBF16, 2, 64);
#undef TS_WMMA_LAUNCH
}

}  // namespace dense
}  // namespace kernels
}  // namespace ts
