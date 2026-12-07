// The FP32 decode GEMV kernel (gemv.hip) as a template with an output policy, so other kernel families
// can fuse their own per-output epilogue into it (e.g. model/fused.hip: the attn_sconv after wo).
// Include from .hip files only.
//
// An output policy is a class with a trivially copyable `Args` (passed as a kernel argument) and
//   static TS_DEVICE void store(const GemvParams& p, const Args& a, int b, int o, float acc, float acc_up);
// called once per (batch column b < nb, output row o < n) with the FP32 sums (acc_up: GLU up sum), and
//   static constexpr bool kTail;  static TS_DEVICE void tail(const GemvParams& p, const Args& a);
// with kTail, tail() runs at the end of every block with all kThreads threads (after the block's stores), e.g.
// a last-block ticket that runs a small consumer of the whole output (model/fused.hip).
#pragma once

#include <cstdint>

#include "backend/device_compat.h"
#include "kernels/dense/dense.h"
#include "kernels/dense/dense_device.h"

namespace ts {
namespace kernels {
namespace dense {
namespace gemv_detail {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / TS_WARP_SIZE;
constexpr int kMaxBatch = 16;
constexpr int kMinLanesPerRow = 4;  // so a warp has at most 8 slots (LDS reduction buffer size)
// Automatic K split: split until the launch has this many warps (~6 per CU on the R9700; higher
// on CUDA to saturate high-SM GPUs like Blackwell).
#if defined(TWOSTROKE_HAVE_CUDA)
constexpr int kTargetWarps = 2048;
#else
constexpr int kTargetWarps = 384;
#endif

struct GemvParams {
  const uint8_t* w;
  const uint8_t* w_up;
  const float* s;
  const float* s_up;
  int n;
  int k;
  int gshift;   // chunk index >> gshift = group index (30 for per-row scales)
  int ngroups;  // scales per row
  const void* x;
  const void* x1;  // segment inputs (GemvArgs::x_seg): rows >= seg1 read x1, rows >= seg2 read x2
  const void* x2;
  int seg1;
  int seg2;
  int ldx;
  int nb;  // batch columns in this call (<= the template batch B)
  void* y;
  DType y_type;
  int ldy;
  Epilogue ep;
  int lpr_shift;  // log2(lanes per row)
  int ks_shift;   // log2(ksplit)
  int glu;
};

TS_DEVICE uint32_t word_of(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

template <WeightType WT>
struct WTraits;

template <>
struct WTraits<WeightType::kQ8> {
  static constexpr int kPerChunk = 16;
  static constexpr int kElemBytes = 1;
  static constexpr bool kScaled = true;
  // Weights 4s..4s+3 of the chunk. q is stored as int8; (q ^ 0x80) is q + 128 as an unsigned byte,
  // so w = (u - 128) * s = fma(u, s, -128 s): exact products, one rounding, same as q * s.
  static TS_DEVICE void dequant4(const uint4& c, int s, float scale, float w[4]) {
    const uint32_t u = word_of(c, s) ^ 0x80808080u;
    const float off = -128.0f * scale;
    w[0] = fmaf(static_cast<float>(u & 0xffu), scale, off);
    w[1] = fmaf(static_cast<float>((u >> 8) & 0xffu), scale, off);
    w[2] = fmaf(static_cast<float>((u >> 16) & 0xffu), scale, off);
    w[3] = fmaf(static_cast<float>(u >> 24), scale, off);
  }
};

template <>
struct WTraits<WeightType::kBF16> {
  static constexpr int kPerChunk = 8;
  static constexpr int kElemBytes = 2;
  static constexpr bool kScaled = false;
  static TS_DEVICE void dequant4(const uint4& c, int s, float, float w[4]) {
    const uint32_t a = word_of(c, 2 * s), b = word_of(c, 2 * s + 1);
    w[0] = __uint_as_float(a << 16);
    w[1] = __uint_as_float(a & 0xffff0000u);
    w[2] = __uint_as_float(b << 16);
    w[3] = __uint_as_float(b & 0xffff0000u);
  }
};

template <>
struct WTraits<WeightType::kF32> {
  static constexpr int kPerChunk = 4;
  static constexpr int kElemBytes = 4;
  static constexpr bool kScaled = false;
  static TS_DEVICE void dequant4(const uint4& c, int, float, float w[4]) {
    w[0] = __uint_as_float(c.x);
    w[1] = __uint_as_float(c.y);
    w[2] = __uint_as_float(c.z);
    w[3] = __uint_as_float(c.w);
  }
};

template <DType T>
constexpr int dtype_bytes() {
  return T == DType::kF32 ? 4 : 2;
}

template <WeightType WT, DType XT, int B, int RW, class Out>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) gemv_kernel(GemvParams p, typename Out::Args oa) {
  using Tr = WTraits<WT>;
  constexpr int kSub = Tr::kPerChunk / 4;  // 4-element sub-steps per chunk
  constexpr int kXBytes = dtype_bytes<XT>();

  const int lane = static_cast<int>(ts_lane());
  const int warp = static_cast<int>(ts_warp());
  const int kslice = warp & ((1 << p.ks_shift) - 1);
  const int rowwarp = warp >> p.ks_shift;
  const int lpr = 1 << p.lpr_shift;
  const int slot = lane >> p.lpr_shift;
  const int sl = lane & (lpr - 1);
  const int slots = TS_WARP_SIZE >> p.lpr_shift;
  const int outs = p.glu ? RW / 2 : RW;
  const int out0 = ((static_cast<int>(ts_block_x()) * (kWarps >> p.ks_shift) + rowwarp) * slots + slot) * outs;

  // Row pointers. Rows past n are clamped to the last row (loaded, never stored), so the inner
  // loop has no branches.
  const size_t row_bytes = static_cast<size_t>(p.k) * Tr::kElemBytes;
  const uint8_t* wrow[RW];
  const float* srow[RW];
#pragma unroll
  for (int r = 0; r < RW; ++r) {
    const bool up = p.glu && (r & 1);
    int o = out0 + (p.glu ? r / 2 : r);
    o = o < p.n ? o : p.n - 1;
    wrow[r] = (up ? p.w_up : p.w) + static_cast<size_t>(o) * row_bytes;
    srow[r] = Tr::kScaled ? (up ? p.s_up : p.s) + static_cast<size_t>(o) * p.ngroups : nullptr;
  }
  // The slot's rows lie in one segment (segment starts are multiples of 32 outputs).
  const void* xbase = out0 >= p.seg2 ? p.x2 : out0 >= p.seg1 ? p.x1 : p.x;
  const char* xrow[B];
#pragma unroll
  for (int b = 0; b < B; ++b) {
    const int bb = b < p.nb ? b : p.nb - 1;
    xrow[b] = static_cast<const char*>(xbase) + static_cast<size_t>(bb) * p.ldx * kXBytes;
  }

  const int chunks = p.k / Tr::kPerChunk;
  const int per_slice = (chunks + (1 << p.ks_shift) - 1) >> p.ks_shift;
  const int cbeg = kslice * per_slice;
  const int cend = min(chunks, cbeg + per_slice);

  float acc[RW][B];
#pragma unroll
  for (int r = 0; r < RW; ++r)
#pragma unroll
    for (int b = 0; b < B; ++b) acc[r][b] = 0.0f;

  for (int c = cbeg + sl; c < cend; c += lpr) {
    uint4 wv[RW];
    float sc[RW];
#if defined(TS_DEVICE_CUDA)
#pragma unroll
    for (int r = 0; r < RW; ++r) wv[r] = ts_nt_load(reinterpret_cast<const uint4*>(wrow[r] + static_cast<size_t>(c) * 16));
#else
#pragma unroll
    for (int r = 0; r < RW; ++r) wv[r] = *reinterpret_cast<const uint4*>(wrow[r] + static_cast<size_t>(c) * 16);
#endif
#pragma unroll
    for (int r = 0; r < RW; ++r) sc[r] = Tr::kScaled ? srow[r][c >> p.gshift] : 1.0f;
#if defined(TS_DEVICE_CUDA)
    if constexpr (WT == WeightType::kQ8) {
      float c_acc[RW][B];
#pragma unroll
      for (int r = 0; r < RW; ++r)
#pragma unroll
        for (int b = 0; b < B; ++b) c_acc[r][b] = 0.0f;
#pragma unroll
      for (int s = 0; s < kSub; ++s) {
        const size_t k0 = static_cast<size_t>(c) * Tr::kPerChunk + 4 * s;
        float xv[B][4];
#pragma unroll
        for (int b = 0; b < B; ++b) dev::load4<XT>(xrow[b] + k0 * kXBytes, xv[b]);
#pragma unroll
        for (int r = 0; r < RW; ++r) {
          const uint32_t w4 = word_of(wv[r], s);
          const float wf0 = static_cast<float>(static_cast<int8_t>(w4 & 0xffu));
          const float wf1 = static_cast<float>(static_cast<int8_t>((w4 >> 8) & 0xffu));
          const float wf2 = static_cast<float>(static_cast<int8_t>((w4 >> 16) & 0xffu));
          const float wf3 = static_cast<float>(static_cast<int8_t>(w4 >> 24));
#pragma unroll
          for (int b = 0; b < B; ++b) {
            c_acc[r][b] = fmaf(wf0, xv[b][0], c_acc[r][b]);
            c_acc[r][b] = fmaf(wf1, xv[b][1], c_acc[r][b]);
            c_acc[r][b] = fmaf(wf2, xv[b][2], c_acc[r][b]);
            c_acc[r][b] = fmaf(wf3, xv[b][3], c_acc[r][b]);
          }
        }
      }
#pragma unroll
      for (int r = 0; r < RW; ++r)
#pragma unroll
        for (int b = 0; b < B; ++b) acc[r][b] = fmaf(c_acc[r][b], sc[r], acc[r][b]);
      continue;
    }
    if constexpr (WT == WeightType::kBF16 && XT == DType::kBF16) {
      if (((reinterpret_cast<uintptr_t>(xbase) | (static_cast<uintptr_t>(p.ldx) * 2u)) & 15u) == 0u) {
        uint4 xv[B];
#pragma unroll
        for (int b = 0; b < B; ++b) xv[b] = *reinterpret_cast<const uint4*>(xrow[b] + static_cast<size_t>(c) * 16);
#pragma unroll
        for (int r = 0; r < RW; ++r) {
          const float w0 = __uint_as_float(wv[r].x << 16);
          const float w1 = __uint_as_float(wv[r].x & 0xffff0000u);
          const float w2 = __uint_as_float(wv[r].y << 16);
          const float w3 = __uint_as_float(wv[r].y & 0xffff0000u);
          const float w4 = __uint_as_float(wv[r].z << 16);
          const float w5 = __uint_as_float(wv[r].z & 0xffff0000u);
          const float w6 = __uint_as_float(wv[r].w << 16);
          const float w7 = __uint_as_float(wv[r].w & 0xffff0000u);
#pragma unroll
          for (int b = 0; b < B; ++b) {
            float a = acc[r][b];
            a = fmaf(w0, __uint_as_float(xv[b].x << 16), a);
            a = fmaf(w1, __uint_as_float(xv[b].x & 0xffff0000u), a);
            a = fmaf(w2, __uint_as_float(xv[b].y << 16), a);
            a = fmaf(w3, __uint_as_float(xv[b].y & 0xffff0000u), a);
            a = fmaf(w4, __uint_as_float(xv[b].z << 16), a);
            a = fmaf(w5, __uint_as_float(xv[b].z & 0xffff0000u), a);
            a = fmaf(w6, __uint_as_float(xv[b].w << 16), a);
            a = fmaf(w7, __uint_as_float(xv[b].w & 0xffff0000u), a);
            acc[r][b] = a;
          }
        }
        continue;
      }
    }
#endif
#if defined(TS_DEVICE_CUDA)
    if constexpr (WT != WeightType::kQ8)
#endif
    {
#pragma unroll
      for (int s = 0; s < kSub; ++s) {
        const size_t k0 = static_cast<size_t>(c) * Tr::kPerChunk + 4 * s;
        float xv[B][4];
#pragma unroll
        for (int b = 0; b < B; ++b) dev::load4<XT>(xrow[b] + k0 * kXBytes, xv[b]);
#pragma unroll
        for (int r = 0; r < RW; ++r) {
          float wf[4];
          Tr::dequant4(wv[r], s, sc[r], wf);
#pragma unroll
          for (int b = 0; b < B; ++b)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[r][b] = fmaf(wf[j], xv[b][j], acc[r][b]);
        }
      }
    }
  }

  // Sum over the slot's lanes (butterfly: every lane gets the total).
#pragma unroll
  for (int r = 0; r < RW; ++r)
#pragma unroll
    for (int b = 0; b < B; ++b)
      for (int m = lpr >> 1; m > 0; m >>= 1) acc[r][b] += ts_shfl_xor(acc[r][b], m);

  if (p.ks_shift > 0) {
    // Add the K slices through LDS; warp kslice 0 of each row group finishes.
    TS_SHARED float red[kWarps][TS_WARP_SIZE / kMinLanesPerRow][RW * B];
    if (sl == 0) {
#pragma unroll
      for (int r = 0; r < RW; ++r)
#pragma unroll
        for (int b = 0; b < B; ++b) red[warp][slot][r * B + b] = acc[r][b];
    }
    ts_barrier();
    if constexpr (!Out::kTail) {
      if (kslice != 0) return;
    }
    if (kslice == 0) {
#pragma unroll
      for (int r = 0; r < RW; ++r)
#pragma unroll
        for (int b = 0; b < B; ++b) {
          float v = 0.0f;
          for (int j = 0; j < (1 << p.ks_shift); ++j) v += red[warp + j][slot][r * B + b];
          acc[r][b] = v;
        }
    }
  }

  // Epilogue and store; the slot's lanes share the outputs.
  if (kslice == 0) {
#pragma unroll
    for (int j = 0; j < RW; ++j) {
      const int o = out0 + j;
#pragma unroll
      for (int b = 0; b < B; ++b) {
        if (j < outs && ((j * B + b) & (lpr - 1)) == sl && b < p.nb && o < p.n) {
          const float g = p.glu ? acc[(2 * j) % RW][b] : acc[j][b];
          const float u = p.glu ? acc[(2 * j + 1) % RW][b] : 0.0f;
          Out::store(p, oa, b, o, g, u);
        }
      }
    }
  }
  // Policies with a tail: every thread of the block arrives here after its stores.
  if constexpr (Out::kTail) Out::tail(p, oa);
}

// Rows of one weight per lane slot, by batch template. Four rows only at batch 1: from batch 2 on,
// 4 rows x B accumulators measured slower than 2 rows on every shape but one (bench_dense gemv, FP32
// x on the R9700; e.g. 3072x2304 at batch 4: 28.5 us with 4 rows, 19.1 us with 2).
template <int B>
constexpr int rows_per_slot() {
  return B <= 1 ? 4 : 2;
}

// The library's own output: the Epilogue of GemvArgs, stored as y_type.
struct StdOut {
  struct Args {};
  static constexpr bool kTail = false;
  static TS_DEVICE void tail(const GemvParams&, const Args&) {}
  static TS_DEVICE void store(const GemvParams& p, const Args&, int b, int o, float g, float u) {
    const float v = dev::epilogue(p.ep, p.y_type, g, u, static_cast<size_t>(b) * p.ep.ld_aux + o);
    dev::store_elem(p.y_type, p.y, static_cast<size_t>(b) * p.ldy + o, v);
  }
};


// One planned scalar-path launch (gemv.hip plan_scalar): parameters, batch template and grid.
struct ScalarPlan {
  GemvParams p;
  int bt = 1;      // batch template (1..8, 12, 16)
  int blocks = 0;
};
// Plans the FP32 (scalar) path for batch columns [0, min(batch, 16)) of `a` (validated as gemv() does).
// Fails if the arguments are invalid.
Status plan_scalar(const GemvArgs& a, const GemvConfig& cfg, ScalarPlan* out);

template <WeightType WT, DType XT, int B, class Out>
Status launch_scalar_typed(backend::Stream& stream, const GemvParams& p, const typename Out::Args& oa, int blocks) {
#if defined(TWOSTROKE_HAVE_CUDA)
  if constexpr (WT == WeightType::kBF16 && B <= 2) {
    if (!p.glu && p.n <= 256 && p.k >= 2048) {
      return TS_LAUNCH((gemv_kernel<WT, XT, B, 1, Out>), dim3(blocks), dim3(kThreads), 0, stream, p, oa);
    }
  }
#endif
  return TS_LAUNCH((gemv_kernel<WT, XT, B, rows_per_slot<B>(), Out>), dim3(blocks), dim3(kThreads), 0, stream, p, oa);
}

}  // namespace gemv_detail
}  // namespace dense
}  // namespace kernels
}  // namespace ts
