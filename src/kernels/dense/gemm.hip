// Prefill GEMM: Y[m][n] = epilogue(sum_k X[m][k] * W[n][k]) with FP16 X, Q8G W, and FP16 WMMA
// (16x16x16, FP32 accumulation).
//
// The int8 weights go into the WMMA as FP16 integers (exact: |q| <= 127), and the group scales
// are applied to FP32 partial sums at the end of each group: acc += scale[n][g] * sum_{k in g} x q.
// So the result is the same math as the decode GEMV over w = q * scale, with no FP16 rounding of
// the weights, and the in-kernel dequantization is two bit operations per weight pair.
//
// Tiling: a block of 256 threads (8 warps) computes a 128 (M) x 128 (N) tile of Y, stepping K by 64.
// The warps form a 2 x 4 grid; each warp owns 64 x 32 of the tile = 4 x 2 WMMA tiles. X (FP16) and
// W (int8, converted when the B operands are read) go through double-buffered LDS: while the
// warps multiply tile kt, the global loads for tile kt + 1 are in flight, and after the multiply
// they are stored into the other buffer (one barrier per K step). Keeping W as int8 in LDS halves
// its footprint, which is what lets a 64-deep K step (twice the WMMA work per global round trip)
// fit double-buffered in 64 KB.
//
// WMMA operand layouts: see wmma_arch.h.
#include "backend/device_compat.h"
#include "kernels/dense/dense.h"
#include "kernels/dense/dense_device.h"
#include "kernels/dense/wmma_arch.h"

namespace ts {
namespace kernels {
namespace dense {
namespace {

#if defined(TS_DEVICE_HIP) || defined(TS_DEVICE_CUDA)

constexpr int kThreads = 256;
constexpr int kBM = 128;
constexpr int kBN = 128;
constexpr int kBK = 64;
constexpr int kXStride = kBK + 8;    // halves per X row in LDS (144 bytes): spreads rows over banks
constexpr int kWStride = kBK + 16;   // bytes per W row in LDS (80 bytes)
constexpr int kWarpM = 64;           // warp tile
constexpr int kWarpN = 32;
constexpr int kTilesM = kWarpM / 16;
constexpr int kTilesN = kWarpN / 16;
static_assert(2 * kBM * kXStride * 2 >= 64 * kBN * 4, "the epilogue reuses the X buffers for 64 x kBN floats");

using wmma::float8_t;
using wmma::u32x2_t;
using wmma::u32x4_t;
using wmma::half16_t;
using wmma::half8_t;

struct GemmParams {
  const ts_f16* x;
  int ldx;
  int m;
  const int8_t* q;
  const float* s;
  int n;
  int k;
  int ngroups;
  int tiles_per_group;  // K tiles per scale group
  void* y;
  DType y_type;
  int ldy;
  Epilogue ep;
};

// One thread's share of a K tile: 32 halves of X and 32 int8 of W, both from row t / 2.
struct Staged {
  u32x4_t x[4];
  u32x4_t w[2];
};

TS_DEVICE uint32_t bf16x2_to_f16x2(uint32_t u) {
#if defined(__HIP_DEVICE_COMPILE__)
  return ts_bit_cast<uint32_t>(
      __builtin_amdgcn_cvt_pkrtz(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u)));
#else
  const uint16_t h0 = ts_bit_cast<uint16_t>(ts_float_to_half(__uint_as_float(u << 16)));
  const uint16_t h1 = ts_bit_cast<uint16_t>(ts_float_to_half(__uint_as_float(u & 0xffff0000u)));
  return static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
#endif
}

template <bool kIsQ6, bool kXIsBF16>
TS_DEVICE Staged load_tile(const GemmParams& p, int m0, int n0, int k0) {
  const int t = static_cast<int>(ts_thread_x());
  const int r = t >> 1;
  const int kk = k0 + (t & 1) * 32;
  Staged st;
  const int xm = m0 + r;
  const u32x4_t zero = u32x4_t{0, 0, 0, 0};
  const u32x4_t* xsrc = reinterpret_cast<const u32x4_t*>(p.x + static_cast<size_t>(xm < p.m ? xm : 0) * p.ldx + kk);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    u32x4_t xv = xm < p.m ? xsrc[i] : zero;
    if constexpr (kXIsBF16) {
#pragma unroll
      for (int c = 0; c < 4; ++c) xv[c] = bf16x2_to_f16x2(xv[c]);
    }
    st.x[i] = xv;
  }
  const int wn = n0 + r;
  if constexpr (kIsQ6) {
    if (wn < p.n) {
      const int g = kk >> 7;
      const int sub = (kk >> 5) & 3;
      const uint8_t* grp = reinterpret_cast<const uint8_t*>(p.q) +
                           (static_cast<size_t>(wn) * p.ngroups + g) * kQ6BytesPerGroup;
      const u32x4_t ql4 = *reinterpret_cast<const u32x4_t*>(grp + sub * 16);
      const u32x2_t qh2 = *reinterpret_cast<const u32x2_t*>(grp + 64 + sub * 8);
      uint32_t w_words[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const uint32_t ql_w = ql4[i >> 1];
        const uint32_t ql16 = (i & 1) ? (ql_w >> 16) : (ql_w & 0xffffu);
        const uint32_t qh_w = qh2[i >> 2];
        const uint32_t qh8 = (qh_w >> ((i & 3) * 8)) & 0xffu;
        const uint32_t b0 = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>((ql16 & 0xfu) | ((qh8 & 3u) << 4)) - 32));
        const uint32_t b1 = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(((ql16 >> 4) & 0xfu) | (((qh8 >> 2) & 3u) << 4)) - 32));
        const uint32_t b2 = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(((ql16 >> 8) & 0xfu) | (((qh8 >> 4) & 3u) << 4)) - 32));
        const uint32_t b3 = static_cast<uint8_t>(static_cast<int8_t>(static_cast<int>(((ql16 >> 12) & 0xfu) | (((qh8 >> 6) & 3u) << 4)) - 32));
        w_words[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
      }
      st.w[0] = u32x4_t{w_words[0], w_words[1], w_words[2], w_words[3]};
      st.w[1] = u32x4_t{w_words[4], w_words[5], w_words[6], w_words[7]};
    } else {
      st.w[0] = zero;
      st.w[1] = zero;
    }
  } else {
    const u32x4_t* wsrc = reinterpret_cast<const u32x4_t*>(p.q + static_cast<size_t>(wn < p.n ? wn : 0) * p.k + kk);
#pragma unroll
    for (int i = 0; i < 2; ++i) st.w[i] = wn < p.n ? wsrc[i] : zero;
  }
  return st;
}

TS_DEVICE void store_tile(const Staged& st, ts_f16* xs, uint8_t* ws) {
  const int t = static_cast<int>(ts_thread_x());
  const int r = t >> 1;
  u32x4_t* xd = reinterpret_cast<u32x4_t*>(xs + r * kXStride + (t & 1) * 32);
#pragma unroll
  for (int i = 0; i < 4; ++i) xd[i] = st.x[i];
  u32x4_t* wd = reinterpret_cast<u32x4_t*>(ws + r * kWStride + (t & 1) * 32);
#pragma unroll
  for (int i = 0; i < 2; ++i) wd[i] = st.w[i];
}

template <bool kIsQ6, bool kXIsBF16>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) gemm_q8_wmma_kernel(GemmParams p) {
#if defined(TS_DEVICE_CUDA)
  extern __shared__ ts_f16 xs_dyn[];
  auto xs = reinterpret_cast<ts_f16 (*)[kBM * kXStride]>(xs_dyn);
#else
  TS_SHARED __attribute__((aligned(16))) ts_f16 xs[2][kBM * kXStride];
#endif
  TS_SHARED __attribute__((aligned(16))) uint8_t ws[2][kBN * kWStride];

  const int n0 = static_cast<int>(ts_block_x()) * kBN;
  const int m0 = static_cast<int>(ts_block_y()) * kBM;
  const int warp = static_cast<int>(ts_warp());
  const int lane = static_cast<int>(ts_lane());
  [[maybe_unused]] const int wm = (warp >> 2) * kWarpM;  // 2 x 4 warp grid
  const int wn = (warp & 3) * kWarpN;

  // part: this group's integer-weight sums; acc: the scaled total.
  float8_t acc[kTilesM * kTilesN], part[kTilesM * kTilesN];  // [i * kTilesN + j]
#pragma unroll
  for (int i = 0; i < kTilesM; ++i)
#pragma unroll
    for (int j = 0; j < kTilesN; ++j)
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        acc[i * kTilesN + j][e] = 0.0f;
        part[i * kTilesN + j][e] = 0.0f;
      }
  // Scale rows of this lane's columns (one per 16-wide N tile).
#if defined(TS_WMMA_CUDA)
  const int g_lane = lane >> 2;
  const int t4_lane = lane & 3;
  const float* srow[kTilesN][4];
#pragma unroll
  for (int j = 0; j < kTilesN; ++j) {
    const int cols[4] = {2 * t4_lane, 2 * t4_lane + 1, 8 + 2 * t4_lane, 8 + 2 * t4_lane + 1};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int n = n0 + wn + j * 16 + cols[c];
      srow[j][c] = n < p.n ? p.s + static_cast<size_t>(n) * p.ngroups : nullptr;
    }
  }
  int group = 0, tile_in_group = 0;
  float cur_sc[kTilesN][4];
#pragma unroll
  for (int j = 0; j < kTilesN; ++j)
#pragma unroll
    for (int c = 0; c < 4; ++c) cur_sc[j][c] = srow[j][c] ? srow[j][c][0] : 0.0f;
#else
  const float* srow[kTilesN];
#pragma unroll
  for (int j = 0; j < kTilesN; ++j) {
    const int n = n0 + wn + j * 16 + (lane & 15);
    srow[j] = n < p.n ? p.s + static_cast<size_t>(n) * p.ngroups : nullptr;
  }
  int group = 0, tile_in_group = 0;
  // Scales of the current group, loaded at its start so the flush at its end does not wait.
  float cur_sc[kTilesN];
#pragma unroll
  for (int j = 0; j < kTilesN; ++j) cur_sc[j] = srow[j] ? srow[j][0] : 0.0f;
#endif

  const int ktiles = p.k / kBK;
  Staged st = load_tile<kIsQ6, kXIsBF16>(p, m0, n0, 0);
  store_tile(st, xs[0], ws[0]);
  ts_barrier();

  for (int kt = 0; kt < ktiles; ++kt) {
    const int buf = kt & 1;
    if (kt + 1 < ktiles) st = load_tile<kIsQ6, kXIsBF16>(p, m0, n0, (kt + 1) * kBK);
    const ts_f16* xb = xs[buf];
    const uint8_t* wb = ws[buf];
#pragma unroll
    for (int ks = 0; ks < kBK; ks += 16) {
#if defined(TS_WMMA_CUDA)
      uint32_t a[kTilesM][4];
      uint32_t b_lo[kTilesN][2], b_hi[kTilesN][2];
#pragma unroll
      for (int i = 0; i < kTilesM; ++i) {
        const ts_f16* r0 = xb + (wm + i * 16 + g_lane) * kXStride + ks;
        const ts_f16* r1 = xb + (wm + i * 16 + g_lane + 8) * kXStride + ks;
        a[i][0] = *reinterpret_cast<const uint32_t*>(r0 + 2 * t4_lane);
        a[i][1] = *reinterpret_cast<const uint32_t*>(r1 + 2 * t4_lane);
        a[i][2] = *reinterpret_cast<const uint32_t*>(r0 + 8 + 2 * t4_lane);
        a[i][3] = *reinterpret_cast<const uint32_t*>(r1 + 8 + 2 * t4_lane);
      }
#pragma unroll
      for (int j = 0; j < kTilesN; ++j) {
        const uint8_t* w0 = wb + (wn + j * 16 + g_lane) * kWStride + ks;
        const uint8_t* w1 = wb + (wn + j * 16 + g_lane + 8) * kWStride + ks;
        const uint32_t q0 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(w0 + 2 * t4_lane)) |
                            (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(w0 + 8 + 2 * t4_lane)) << 16);
        const uint32_t q1 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(w1 + 2 * t4_lane)) |
                            (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(w1 + 8 + 2 * t4_lane)) << 16);
        const u32x2_t h0 = wmma::int8x4_to_f16(q0);
        const u32x2_t h1 = wmma::int8x4_to_f16(q1);
        b_lo[j][0] = h0[0];
        b_lo[j][1] = h0[1];
        b_hi[j][0] = h1[0];
        b_hi[j][1] = h1[1];
      }
#pragma unroll
      for (int i = 0; i < kTilesM; ++i) {
#pragma unroll
        for (int j = 0; j < kTilesN; ++j) {
          float8_t& c = part[i * kTilesN + j];
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
              "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
              : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
              : "r"(a[i][0]), "r"(a[i][1]), "r"(a[i][2]), "r"(a[i][3]),
                "r"(b_lo[j][0]), "r"(b_lo[j][1]));
          asm volatile(
              "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
              "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
              : "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
              : "r"(a[i][0]), "r"(a[i][1]), "r"(a[i][2]), "r"(a[i][3]),
                "r"(b_hi[j][0]), "r"(b_hi[j][1]));
        }
      }
#elif defined(TS_WMMA_GFX12)
      const int koff = ks + (lane >> 4) * 8;
      half8_t a[kTilesM], b[kTilesN];
#pragma unroll
      for (int i = 0; i < kTilesM; ++i)
        a[i] = *reinterpret_cast<const half8_t*>(xb + (wm + i * 16 + (lane & 15)) * kXStride + koff);
#pragma unroll
      for (int j = 0; j < kTilesN; ++j) {
        const u32x2_t q = *reinterpret_cast<const u32x2_t*>(wb + (wn + j * 16 + (lane & 15)) * kWStride + koff);
        const u32x2_t lo = wmma::int8x4_to_f16(q[0]), hi = wmma::int8x4_to_f16(q[1]);
        b[j] = ts_bit_cast<half8_t>(u32x4_t{lo[0], lo[1], hi[0], hi[1]});
      }
#pragma unroll
      for (int i = 0; i < kTilesM; ++i)
#pragma unroll
        for (int j = 0; j < kTilesN; ++j) {
          part[i * kTilesN + j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a[i], b[j], part[i * kTilesN + j]);
        }
#elif defined(TS_WMMA_GFX11)
      half16_t a[kTilesM], b[kTilesN];
#pragma unroll
      for (int i = 0; i < kTilesM; ++i) {
        const ts_f16* src = xb + (wm + i * 16 + (lane & 15)) * kXStride + ks;
        const half8_t lo = *reinterpret_cast<const half8_t*>(src);
        const half8_t hi = *reinterpret_cast<const half8_t*>(src + 8);
        a[i] = __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
      }
#pragma unroll
      for (int j = 0; j < kTilesN; ++j) {
        const u32x4_t q = *reinterpret_cast<const u32x4_t*>(wb + (wn + j * 16 + (lane & 15)) * kWStride + ks);
        const u32x2_t c0 = wmma::int8x4_to_f16(q.x), c1 = wmma::int8x4_to_f16(q.y);
        const u32x2_t c2 = wmma::int8x4_to_f16(q.z), c3 = wmma::int8x4_to_f16(q.w);
        const wmma::u32x8_t v = {c0.x, c0.y, c1.x, c1.y, c2.x, c2.y, c3.x, c3.y};
        b[j] = __builtin_bit_cast(half16_t, v);
      }
#pragma unroll
      for (int i = 0; i < kTilesM; ++i)
#pragma unroll
        for (int j = 0; j < kTilesN; ++j) part[i * kTilesN + j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[i], b[j], part[i * kTilesN + j]);
#else
      (void)xb;
      (void)wb;
      (void)lane;
#endif
    }
    if (++tile_in_group == p.tiles_per_group || kt + 1 == ktiles) {
      // End of a scale group: acc += scale * part.
#if defined(TS_WMMA_CUDA)
#pragma unroll
      for (int j = 0; j < kTilesN; ++j) {
        const float sc0 = cur_sc[j][0], sc1 = cur_sc[j][1], sc2 = cur_sc[j][2], sc3 = cur_sc[j][3];
#pragma unroll
        for (int i = 0; i < kTilesM; ++i) {
          float8_t& a_acc = acc[i * kTilesN + j];
          float8_t& p_acc = part[i * kTilesN + j];
          a_acc[0] = fmaf(p_acc[0], sc0, a_acc[0]);
          a_acc[1] = fmaf(p_acc[1], sc1, a_acc[1]);
          a_acc[2] = fmaf(p_acc[2], sc0, a_acc[2]);
          a_acc[3] = fmaf(p_acc[3], sc1, a_acc[3]);
          a_acc[4] = fmaf(p_acc[4], sc2, a_acc[4]);
          a_acc[5] = fmaf(p_acc[5], sc3, a_acc[5]);
          a_acc[6] = fmaf(p_acc[6], sc2, a_acc[6]);
          a_acc[7] = fmaf(p_acc[7], sc3, a_acc[7]);
#pragma unroll
          for (int e = 0; e < 8; ++e) p_acc[e] = 0.0f;
        }
      }
      ++group;
      tile_in_group = 0;
      if (group < p.ngroups) {
#pragma unroll
        for (int j = 0; j < kTilesN; ++j)
#pragma unroll
          for (int c = 0; c < 4; ++c) cur_sc[j][c] = srow[j][c] ? srow[j][c][group] : 0.0f;
      }
#else
#pragma unroll
      for (int j = 0; j < kTilesN; ++j) {
#pragma unroll
        for (int i = 0; i < kTilesM; ++i)
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            acc[i * kTilesN + j][e] = fmaf(part[i * kTilesN + j][e], cur_sc[j], acc[i * kTilesN + j][e]);
            part[i * kTilesN + j][e] = 0.0f;
          }
      }
      ++group;
      tile_in_group = 0;
      if (group < p.ngroups) {
#pragma unroll
        for (int j = 0; j < kTilesN; ++j) cur_sc[j] = srow[j] ? srow[j][group] : 0.0f;
      }
#endif
    }
    if (kt + 1 < ktiles) store_tile(st, xs[buf ^ 1], ws[buf ^ 1]);
    ts_barrier();
  }

  // Epilogue, in two halves of 64 rows: the warps of that half put their accumulators into LDS
  // (lane l holds column l % 16 of each 16 x 16 tile), then all threads apply the epilogue and
  // store rows of consecutive n (coalesced). This also keeps `acc` indexed only by constants.
  float* out = reinterpret_cast<float*>(&xs[0][0]);  // 64 x 128 floats = 32 KB of the X buffers
  const int col = lane & 15;
  for (int half = 0; half < 2; ++half) {
    if ((warp >> 2) == half) {
#if defined(TS_WMMA_CUDA)
#pragma unroll
      for (int i = 0; i < kTilesM; ++i) {
        const int r0 = i * 16 + g_lane;
        const int r1 = r0 + 8;
#pragma unroll
        for (int j = 0; j < kTilesN; ++j) {
          const int c0 = wn + j * 16 + 2 * t4_lane;
          const int c1 = c0 + 8;
          const float8_t& a_acc = acc[i * kTilesN + j];
          out[r0 * kBN + c0] = a_acc[0];
          out[r0 * kBN + c0 + 1] = a_acc[1];
          out[r1 * kBN + c0] = a_acc[2];
          out[r1 * kBN + c0 + 1] = a_acc[3];
          out[r0 * kBN + c1] = a_acc[4];
          out[r0 * kBN + c1 + 1] = a_acc[5];
          out[r1 * kBN + c1] = a_acc[6];
          out[r1 * kBN + c1 + 1] = a_acc[7];
        }
      }
#else
#pragma unroll
      for (int i = 0; i < kTilesM; ++i)
#pragma unroll
        for (int j = 0; j < kTilesN; ++j)
#pragma unroll
          for (int e = 0; e < 8; ++e) {
#if defined(TS_WMMA_GFX11)
            const int row = i * 16 + 2 * e + (lane >> 4);
#else
            const int row = i * 16 + 8 * (lane >> 4) + e;
#endif
            out[row * kBN + wn + j * 16 + col] = acc[i * kTilesN + j][e];
          }
#endif
    }
    ts_barrier();
    for (int idx = static_cast<int>(ts_thread_x()); idx < kWarpM * kBN; idx += kThreads) {
      const int m = m0 + half * kWarpM + idx / kBN;
      const int n = n0 + idx % kBN;
      if (m < p.m && n < p.n) {
        const float v = dev::epilogue(p.ep, p.y_type, out[idx], 0.0f, static_cast<size_t>(m) * p.ep.ld_aux + n);
        dev::store_elem(p.y_type, p.y, static_cast<size_t>(m) * p.ldy + n, v);
      }
    }
    ts_barrier();
  }
}

#endif  // TS_DEVICE_HIP

}  // namespace

Status gemm_prefill(backend::Stream& stream, const GemmArgs& a) {
#if defined(TS_DEVICE_HIP) || defined(TS_DEVICE_CUDA)
  if (a.w.type != WeightType::kQ8 && a.w.type != WeightType::kQ6)
    return invalid_argument("gemm_prefill: weights must be q8 or q6");
  if (a.w.type == WeightType::kQ6) {
    TS_RETURN_IF_ERROR(check_q6_shape(a.w.n, a.w.k, a.w.group));
  } else {
    TS_RETURN_IF_ERROR(check_q8_shape(a.w.n, a.w.k, a.w.group));
  }
  if (a.x_type != DType::kF16 && a.x_type != DType::kBF16)
    return invalid_argument("gemm_prefill: x_type must be f16 or bf16");
  if (a.w.k % kBK != 0) return invalid_argument("gemm_prefill: K = %d must be a multiple of %d", a.w.k, kBK);
  if (a.w.group != 0 && a.w.group < kBK) return invalid_argument("gemm_prefill: group must be >= %d", kBK);
  if (!a.w.data || !a.w.scales || !a.x || !a.y) return invalid_argument("gemm_prefill: null pointer");
  if (a.m <= 0) return invalid_argument("gemm_prefill: m = %d must be positive", a.m);
  if (a.ldx < a.w.k || a.ldx % 8 != 0 || reinterpret_cast<uintptr_t>(a.x) % 16 != 0)
    return invalid_argument("gemm_prefill: x rows must be 16-byte aligned (ldx %d >= K, multiple of 8)", a.ldx);
  if (reinterpret_cast<uintptr_t>(a.w.data) % 16 != 0) return invalid_argument("gemm_prefill: w must be 16-byte aligned");
  if (a.ldy < a.w.n) return invalid_argument("gemm_prefill: ldy %d must be >= N", a.ldy);
  if (a.ep.glu != GluKind::kNone) return unimplemented("gemm_prefill: GLU epilogues are not supported");
  if ((a.ep.mul || a.ep.residual) && a.ep.ld_aux < a.w.n) return invalid_argument("gemm_prefill: ld_aux must be >= N");

  GemmParams p{};
  p.x = static_cast<const ts_f16*>(a.x);
  p.ldx = a.ldx;
  p.m = a.m;
  p.q = static_cast<const int8_t*>(a.w.data);
  p.s = a.w.scales;
  p.n = a.w.n;
  p.k = a.w.k;
  p.ngroups = groups_per_row(a.w.k, a.w.group);
  p.tiles_per_group = a.w.group == 0 ? a.w.k / kBK : a.w.group / kBK;
  p.y = a.y;
  p.y_type = a.y_type;
  p.ldy = a.ldy;
  p.ep = a.ep;
  const dim3 grid((a.w.n + kBN - 1) / kBN, (a.m + kBM - 1) / kBM);
  size_t dyn_smem = 0;
  const bool is_q6 = (a.w.type == WeightType::kQ6);
  const bool x_bf16 = (a.x_type == DType::kBF16);
  auto launch = [&](auto fn) -> Status {
#if defined(TS_DEVICE_CUDA)
    dyn_smem = static_cast<size_t>(2) * kBM * kXStride * sizeof(ts_f16);
    const cudaError_t err =
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(dyn_smem));
    if (err != cudaSuccess) {
      return device_error("gemm_prefill: cudaFuncSetAttribute(MaxDynamicSharedMemorySize=%zu) failed: %s",
                          dyn_smem, cudaGetErrorString(err));
    }
#endif
    return TS_LAUNCH(fn, grid, dim3(kThreads), dyn_smem, stream, p);
  };
  if (is_q6) {
    return x_bf16 ? launch(gemm_q8_wmma_kernel<true, true>) : launch(gemm_q8_wmma_kernel<true, false>);
  }
  return x_bf16 ? launch(gemm_q8_wmma_kernel<false, true>) : launch(gemm_q8_wmma_kernel<false, false>);
#else
  (void)stream;
  (void)a;
  return unimplemented("gemm_prefill: WMMA kernels exist for AMD gfx11/gfx12 only");
#endif
}

}  // namespace dense
}  // namespace kernels
}  // namespace ts
