// The prefill GEMM kernel and its launch plan (gemm_bf16.hip, nvfp4_gemm.hip; the fixed-size builds of the 2 % gate). .hip
// only. The matrix format is a source policy: what a thread fetches from global memory per step, and how it becomes BF16
// rows in LDS (Bf16Source here, Nvfp4Source in nvfp4_gemm_device.h). Everything else is one kernel.
//
// A block of 256 threads (8 warps) computes a tile of BM rows of X by BN rows of W, stepping the inner dimension by KB.
// The warps form a GM x GN grid; each owns TM x TN WMMA tiles. X and W go through LDS. With one buffer (NBUF 1) the next
// step's global loads are issued before the multiply and stored after it, between two barriers; with two buffers they go
// into the other one and one barrier is enough. Two tiles are used: 128 x 128 for prefill, and 16 x 128 with a deep step
// for the few rows of a decode batch, where memory is the limit and little is multiplied.
//
// The blocks of a grid row share one matrix: they run next to each other and read it from the cache, and the other
// matrix is read again for every grid row. So the smaller matrix is the one that is read again (Params::m_first; on
// gfx1201 at 2,048 rows 6 to 64 % faster than the other order).
//
// SwiGLU: the 128 W rows of a tile are 64 gate rows and the same 64 up rows, so X is read as often as without it and
// the two sums meet in the epilogue of one block.
#pragma once

#include <type_traits>

#include "blocks/block_device.h"
#if defined(TS_DEVICE_HIP)
#include <cstdlib>
#include <cstring>

#include "blocks/decode_copies.h"
#endif
#include "blocks/gemm_bf16.h"
#include "blocks/wmma_tile.h"

namespace ts {
namespace blocks {
namespace gemm_detail {

constexpr int kThreads = 256;

template <int TM_, int GM_, int TN_, int GN_, int KB_, int NBUF_>
struct Tile {
  static constexpr int kTM = TM_, kGM = GM_, kTN = TN_, kGN = GN_, kKB = KB_, kNBuf = NBUF_;
  static constexpr int kBM = GM_ * TM_ * 16;
  static constexpr int kBN = GN_ * TN_ * 16;
  static_assert(GM_ * GN_ * TS_WARP_SIZE == kThreads, "every warp has a place in the grid");
};
using BigTile = Tile<4, 2, 2, 4, 64, 1>;
using SmallTile = Tile<1, 1, 1, 8, 128, 1>;  // needs k % 128 == 0

#if defined(TS_DEVICE_HIP)
// HC injection and shared gates need only four or one of the usual 128 columns.
using NarrowTile = Tile<1, 8, 1, 1, 128, 1>;
template <class P>
inline bool use_narrow_tile(backend::Stream& s, const P& p) {
  return !p.glu && !p.residual && p.y_type == dev::DType::kBF16 &&
         std::strcmp(device_arch(s), "gfx1151") == 0;
}
#endif

// Inputs per run of WMMA accumulation. The WMMA loses about 1.4e-10 of relative accuracy per input in one long sum
// (measured on gfx1201, linear in the length: 5.8e-7 at 4,096 inputs, 2.7e-6 at 17,408; the decode kernel stays at
// 2.9e-7), so a long sum is made of runs. gfx11 cuts the accumulator towards zero once for each 16 inputs, an error that grows
// with the length of a run (2.6e-6 of random sums of 4,096 inputs in runs of 2,048, recorded on gfx1151, and the same when that rule
// is computed; 6e-7 computed in runs of 512).
#if defined(TS_TILE_GFX11)
constexpr int kFlush = 512;
#else
constexpr int kFlush = 2048;
#endif

struct Params {
  const uint16_t* x;
  int ldx;
  int m;
  const uint16_t* w;
  const uint16_t* w_up;
  int n;
  int k;
  void* y;
  dev::DType y_type;
  int ldy;
  const void* residual;
  int ld_residual;
  int glu;
  int m_first;  // grid x steps through M, y through N
};

// What happens to a finished sum. Options are template parameters, so a kernel's inner epilogue has no branches on them.
enum class Epi : int { kNone, kResidual, kSwiglu, kHcMix, kHcMixDirect, kSqRelu };

template <class Src, class = void>
struct WantsSqReluEpi : std::false_type {};
template <class Src>
struct WantsSqReluEpi<Src, std::enable_if_t<Src::kWantsSqReluEpi>> : std::true_type {};

// A source's put() writes this thread's share of a step, kWv vectors of 8 BF16 values from row wr(), column wc() of the
// tile on, and finish() turns a finished sum of output row n (second matrix of SwiGLU: up) into its value.
template <class T>
struct Bf16Source {
  using P = Params;
  static constexpr int kVec = T::kKB / 8, kWv = T::kBN * kVec / kThreads;
  static_assert(kWv >= 1 && kVec % kWv == 0, "a thread's vectors lie in one row");
  int wr, wc;
  const uint16_t* row;
  dev::u32x4 v[kWv];
  template <bool GLU>
  TS_DEVICE void init(const P& p, int t, int n0) {
    wr = t * kWv / kVec;
    wc = t * kWv % kVec * 8;
    const int wl = n0 + (GLU ? wr & (T::kBN / 2 - 1) : wr);
    row = (GLU && wr >= T::kBN / 2 ? p.w_up : p.w) + static_cast<size_t>(wl < p.n ? wl : n0) * p.k + wc;
  }
  TS_DEVICE void fetch(int kt) {
#pragma unroll
    for (int i = 0; i < kWv; ++i) v[i] = reinterpret_cast<const dev::u32x4*>(row + kt * T::kKB)[i];
  }
  TS_DEVICE void put(dev::u32x4* d) const {
#pragma unroll
    for (int i = 0; i < kWv; ++i) d[i] = v[i];
  }
  static TS_DEVICE float finish(const P&, float sum, int, bool) { return sum; }
};

template <class T, class Src, Epi EPI, bool YF32, class Shape, bool Grouped = false>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) gemm_kernel(typename Src::P p) {
  constexpr bool kGlu = EPI == Epi::kSwiglu;
  constexpr dev::DType kY = YF32 ? dev::DType::kF32 : dev::DType::kBF16;
  constexpr int KB = T::kKB, NBUF = T::kNBuf, kBM = T::kBM, kBN = T::kBN;
  constexpr int kTilesM = T::kTM, kTilesN = T::kTN, kWarpM = kTilesM * 16;
  constexpr int kStride = KB + 8;  // bf16 per LDS row: the 16 bytes more put the rows on different banks
  constexpr int kVec = KB / 8;     // 16-byte vectors per row and step
  constexpr int kXv = kBM * kVec / kThreads;  // vectors of X a thread moves per step
  static_assert(kXv >= 1 && kVec % kXv == 0, "a thread's vectors lie in one row");
  static_assert(kFlush % KB == 0, "a run is whole steps");
  // [NBUF][X rows, then W rows][kStride]; the epilogue reuses it for kWarpM x kBN floats.
  constexpr int kOneBuf = (kBM + kBN) * kStride;
  constexpr int kOut = kWarpM * kBN * 2;
  TS_SHARED __attribute__((aligned(16))) uint16_t lds[NBUF * kOneBuf > kOut ? NBUF * kOneBuf : kOut];
  Shape::apply(p);

  const int t = static_cast<int>(ts_thread_x());
  const int lane = t & 31, warp = t >> 5;
  constexpr bool kDirect = EPI == Epi::kHcMixDirect;
  constexpr int nout = (kDirect || EPI == Epi::kHcMix) ? kBN / 4 : (kGlu ? kBN / 2 : kBN);
  // A grouped grid keeps adjacent M tiles on the same weight tile before advancing N.
  const int n0 = static_cast<int>((Grouped || p.m_first) ? ts_block_y() : ts_block_x()) * nout;
  const int m0 = static_cast<int>(Grouped ? ts_block_z() * ts_grid_dim_x() + ts_block_x()
                                         : (p.m_first ? ts_block_x() : ts_block_y())) * kBM;
  const int wm = (warp / T::kGN) * kWarpM;
  const int wn = (warp % T::kGN) * (kDirect ? 16 : kTilesN * 16);

  // This thread's vectors of a step. Rows past the live ones read the first row of the tile instead (always live);
  // their sums are never stored.
  const int xr = t * kXv / kVec, xc = t * kXv % kVec * 8;
  const uint16_t* xrow = p.x + static_cast<size_t>(m0 + xr < p.m ? m0 + xr : m0) * p.ldx + xc;
  Src w;
  w.template init<kGlu>(p, t, n0);
  dev::u32x4 sx[kXv];
  const auto fetch = [&](int kt) {
#pragma unroll
    for (int i = 0; i < kXv; ++i) sx[i] = reinterpret_cast<const dev::u32x4*>(xrow + kt * KB)[i];
    w.fetch(kt);
  };
  const auto put = [&](int buf) {
    dev::u32x4* xd = reinterpret_cast<dev::u32x4*>(lds + buf * kOneBuf + xr * kStride + xc);
#pragma unroll
    for (int i = 0; i < kXv; ++i) xd[i] = sx[i];
    w.put(reinterpret_cast<dev::u32x4*>(lds + buf * kOneBuf + (kBM + w.wr) * kStride + w.wc));
  };

  tile::float8 acc[kTilesM * kTilesN], total[kTilesM * kTilesN];
  const tile::float8 zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
  for (int i = 0; i < kTilesM * kTilesN; ++i) acc[i] = total[i] = zero8;

  const int steps = kDirect ? 256 / KB : p.k / KB;
  fetch(0);
  put(0);
  ts_barrier();
  for (int kt = 0; kt < steps; ++kt) {
    const int buf = NBUF == 2 ? kt & 1 : 0;
    const bool more = kt + 1 < steps;
    if (more) fetch(kt + 1);
    const uint16_t* xb = lds + buf * kOneBuf;
    const uint16_t* wb = lds + buf * kOneBuf + kBM * kStride;
#pragma unroll
    for (int ks = 0; ks < KB; ks += 16) {
      tile::Operand a[kTilesM], b[kTilesN];
#pragma unroll
      for (int i = 0; i < kTilesM; ++i) a[i] = tile::load_a(xb + (wm + i * 16) * kStride + ks, kStride, lane);
#pragma unroll
      for (int j = 0; j < kTilesN; ++j)
        b[j] = tile::load_b(wb + (wn + j * (kDirect ? 32 : 16)) * kStride + ks, kStride, lane);
#pragma unroll
      for (int i = 0; i < kTilesM; ++i)
#pragma unroll
        for (int j = 0; j < kTilesN; ++j) acc[i * kTilesN + j] = tile::mul_add(a[i], b[j], acc[i * kTilesN + j]);
      // The sums of this step exist before the next operands are loaded. Without it the compiler moves all loads of the
      // tile up and the multiplies behind the barrier: more registers than gfx11 has, and nothing overlaps the fetch.
#pragma unroll
      for (int i = 0; i < kTilesM * kTilesN; ++i) tile::pin(acc[i]);
    }
    if ((kt + 1) % (kFlush / KB) == 0 || !more) {
#pragma unroll
      for (int i = 0; i < kTilesM * kTilesN; ++i) {
        total[i] += acc[i];
        acc[i] = zero8;
      }
    }
    if (NBUF == 1) ts_barrier();
    if (more) put(NBUF == 2 ? buf ^ 1 : 0);
    ts_barrier();
  }

  if constexpr (kDirect) {
    // Full 4096 x 8192 x 256 projection. Each lane has all four streams
    // of one feature, so no LDS exchange is needed before the mix.
    static_assert(!Grouped && !YF32 && KB == 64 && kBM == 64 && kBN == 128 && kTilesM == 1 && kTilesN == 4);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int m = m0 + wm + tile::result_row(lane, e);
      const int n = n0 + wn + tile::result_col(lane, e);
      const float sums[] = {total[0][e], total[1][e], total[2][e], total[3][e]};
      dev::store_elem(kY, p.y, static_cast<size_t>(m) * p.ldy + n, Src::template mix<1>(p, sums, m, n));
    }
    return;
  }

  // Epilogue, one row of the warp grid at a time: its warps put their sums into LDS, then all threads apply the
  // epilogue and store runs of consecutive columns.
  float* out = reinterpret_cast<float*>(lds);
  for (int h = 0; h < T::kGM; ++h) {
    if (warp / T::kGN == h) {
#pragma unroll
      for (int i = 0; i < kTilesM; ++i)
#pragma unroll
        for (int j = 0; j < kTilesN; ++j)
#pragma unroll
          for (int e = 0; e < 8; ++e)
            out[(i * 16 + tile::result_row(lane, e)) * kBN + wn + j * 16 + tile::result_col(lane, e)] = total[i * kTilesN + j][e];
    }
    ts_barrier();
    for (int idx = t; idx < kWarpM * nout; idx += kThreads) {
      const int lr = idx / nout, c = idx % nout;
      const int m = m0 + h * kWarpM + lr;
      const int n = n0 + c;
      if (m < p.m && n < p.n) {
        float v;
        if constexpr (EPI == Epi::kHcMix)
          v = Src::mix(p, out + lr * kBN + c, m, n);
        else
          v = Src::finish(p, out[lr * kBN + c], n, false);
        if (kGlu) v = dev::silu(v) * Src::finish(p, out[lr * kBN + kBN / 2 + c], n, true);
        if constexpr (EPI == Epi::kResidual) {
          v += dev::load_elem(kY, p.residual, static_cast<size_t>(m) * p.ld_residual + n);
        } else if constexpr (EPI == Epi::kSqRelu) {
          if (p.sq_relu_clamp > 0.0f) {
            if (v <= 0.0f) {
              v = 0.0f;
            } else {
              const float t = p.sq_relu_clamp * tanhf(v / p.sq_relu_clamp);
              v = t * t;
            }
          }
        }
        dev::store_elem(kY, p.y, static_cast<size_t>(m) * p.ldy + n, v);
      }
    }
    ts_barrier();
  }
}

Status plan(const GemmBf16Args& a, Params* p);

template <class T, class Src, Epi EPI, bool YF32, class Shape>
Status launch_one(backend::Stream& s, const typename Src::P& p) {
  const unsigned gn = static_cast<unsigned>(backend::div_up(p.n, EPI == Epi::kSwiglu ? T::kBN / 2 : T::kBN));
  const unsigned gm = static_cast<unsigned>(backend::div_up(p.m, T::kBM));
  return TS_LAUNCH((gemm_kernel<T, Src, EPI, YF32, Shape>), p.m_first ? dim3(gm, gn) : dim3(gn, gm), dim3(kThreads), 0, s, p);
}

template <class T, class Shape, class Src = Bf16Source<T>>
Status launch(backend::Stream& s, const typename Src::P& p) {
  const bool f32 = p.y_type == dev::DType::kF32;
#define TS_GEMM_LAUNCH(E) (f32 ? launch_one<T, Src, E, true, Shape>(s, p) : launch_one<T, Src, E, false, Shape>(s, p))
  if (p.glu) return TS_GEMM_LAUNCH(Epi::kSwiglu);
  if (p.residual) return TS_GEMM_LAUNCH(Epi::kResidual);
  if constexpr (WantsSqReluEpi<Src>::value) {
    if (p.sq_relu_clamp > 0.0f) return TS_GEMM_LAUNCH(Epi::kSqRelu);
  }
  return TS_GEMM_LAUNCH(Epi::kNone);
#undef TS_GEMM_LAUNCH
}

}  // namespace gemm_detail
}  // namespace blocks
}  // namespace ts
