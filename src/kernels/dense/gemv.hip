// Decode GEMV / skinny GEMM: y[b] = epilogue(W x[b]) for up to 16 columns, reading W once.
//
// Work split. A block has 8 warps. Each warp splits into 32 / LPR "slots" of LPR lanes; a slot
// owns RW weight rows and walks their K range in 16-byte chunks (16 int8, 8 bf16 or 4 f32
// weights), lane sl taking chunks sl, sl + LPR, ... The RW rows share each loaded x value, so x
// traffic per weight byte drops by RW. LPR is 16 when it divides the chunks per row, else the
// largest power of two <= 32 that does, so lanes stay busy (K = 2304 int8: 144 chunks -> LPR 16,
// 9 chunks per lane). For short, wide matrices (few rows, long K) the warps of a block can also
// split K ("ksplit") and add their partial sums through LDS, so enough warps run to saturate
// memory. This is the path for batch 1, FP32 activations and BF16/FP32 weights; Q8 weights with
// FP16/BF16 activations at batch >= 2 use the WMMA GEMV (gemv_wmma.hip).
//
// Each lane accumulates in FP32: acc += (q * scale) * x, with q * scale computed exactly as the
// CPU dequantization (one float rounding), so the CPU reference differs only in summation order.
#include <climits>

#include "backend/device_compat.h"
#include "kernels/dense/dense.h"
#include "kernels/dense/dense_device.h"
#include "kernels/dense/gemv_device.h"
#include "kernels/dense/gemv_internal.h"

namespace ts {
namespace kernels {
namespace dense {
namespace {

using namespace gemv_detail;

template <WeightType WT, DType XT, int B>
Status launch_typed(backend::Stream& stream, const GemvParams& p, int blocks) {
  return launch_scalar_typed<WT, XT, B, StdOut>(stream, p, StdOut::Args{}, blocks);
}

template <WeightType WT, DType XT>
Status launch_batch(backend::Stream& stream, const GemvParams& p, int bt, int blocks) {
  switch (bt) {
    case 1: return launch_typed<WT, XT, 1>(stream, p, blocks);
    case 2: return launch_typed<WT, XT, 2>(stream, p, blocks);
    case 3: return launch_typed<WT, XT, 3>(stream, p, blocks);
    case 4: return launch_typed<WT, XT, 4>(stream, p, blocks);
    case 5: return launch_typed<WT, XT, 5>(stream, p, blocks);
    case 6: return launch_typed<WT, XT, 6>(stream, p, blocks);
    case 7: return launch_typed<WT, XT, 7>(stream, p, blocks);
    case 8: return launch_typed<WT, XT, 8>(stream, p, blocks);
    case 12: return launch_typed<WT, XT, 12>(stream, p, blocks);
    case 16: return launch_typed<WT, XT, 16>(stream, p, blocks);
  }
  return internal_error("gemv: no kernel for batch template %d", bt);
}

template <WeightType WT>
Status launch_x(backend::Stream& stream, DType xt, const GemvParams& p, int bt, int blocks) {
  switch (xt) {
    case DType::kF32: return launch_batch<WT, DType::kF32>(stream, p, bt, blocks);
    case DType::kF16: return launch_batch<WT, DType::kF16>(stream, p, bt, blocks);
    case DType::kBF16: return launch_batch<WT, DType::kBF16>(stream, p, bt, blocks);
  }
  return invalid_argument("gemv: bad x dtype");
}

int batch_template(int nb) {
  if (nb <= 8) return nb;
  return nb <= 12 ? 12 : 16;
}

int per_chunk(WeightType t) { return t == WeightType::kQ8 ? 16 : t == WeightType::kBF16 ? 8 : 4; }

int log2i(int v) {
  int s = 0;
  while ((1 << s) < v) ++s;
  return s;
}

bool aligned(const void* p, size_t a) { return (reinterpret_cast<uintptr_t>(p) % a) == 0; }

Status check_weights(const DenseWeights& w, const char* what) {
  if (!w.data) return invalid_argument("gemv: %s weight data is null", what);
  if (!aligned(w.data, 16)) return invalid_argument("gemv: %s weight data must be 16-byte aligned", what);
  if (w.type == WeightType::kQ8) {
    TS_RETURN_IF_ERROR(check_q8_shape(w.n, w.k, w.group));
    if (!w.scales) return invalid_argument("gemv: %s q8 weight has no scales", what);
  } else if (w.type == WeightType::kQ6) {
    TS_RETURN_IF_ERROR(check_q6_shape(w.n, w.k, w.group));
    if (!w.scales) return invalid_argument("gemv: %s q6 weight has no scales", what);
  } else if (w.n <= 0 || w.k <= 0 || w.k % 16 != 0) {
    return invalid_argument("gemv: %s weight shape %d x %d (K must be a positive multiple of 16)", what, w.n, w.k);
  }
  return Status::ok();
}

// One WMMA GEMV launch for batch columns [b0, b0 + nb).
Status launch_wmma(backend::Stream& stream, const GemvArgs& a, const GemvConfig& cfg, int b0, int nb, bool glu) {
  // One 16-row tile per warp measured best (bench_dense wtune); GLU needs the gate/up pair.
  const int tiles = cfg.wmma_tiles == 0 ? (glu ? 2 : 1) : cfg.wmma_tiles;
  if (tiles != 1 && tiles != 2) return invalid_argument("gemv: wmma_tiles %d must be 1 or 2", tiles);
  if (glu && tiles != 2) return invalid_argument("gemv: GLU on the WMMA path needs wmma_tiles 2");
  // 128-element steps read a full 128-byte line of each row per step; they need the K blocks to
  // align with the scale groups.
  int kblock = cfg.wmma_kblock;
  if (kblock == 0) kblock = (a.w.k % 128 == 0 && (a.w.group == 0 || a.w.group >= 128)) ? 128 : 64;
  if (kblock != 64 && kblock != 128) return invalid_argument("gemv: wmma_kblock %d must be 64 or 128", kblock);
  if (a.w.k % kblock != 0 || (a.w.group != 0 && a.w.group < kblock))
    return invalid_argument("gemv: wmma_kblock %d needs K and the group to be multiples of it", kblock);
  const int rows_per_warp = glu ? tiles * 8 : tiles * 16;
  const int rowgroups = (a.w.n + rows_per_warp - 1) / rows_per_warp;
  const int kblocks = a.w.k / kblock;
  int ks = cfg.ksplit;
  if (ks == 0) {
    // Smallest K split that gives >= kTargetWarps warps, keeping >= 2 K blocks per slice.
    ks = 1;
    while (ks < kWarps) {
      const int blocks = (rowgroups + kWarps / ks - 1) / (kWarps / ks);
      if (blocks * kWarps >= kTargetWarps || kblocks / (ks * 2) < 2) break;
      ks *= 2;
    }
  }
  if (ks < 1 || ks > kWarps || (ks & (ks - 1)) != 0) return invalid_argument("gemv: ksplit %d must be 1, 2, 4 or 8", ks);
  WmmaGemvParams p{};
  p.w = static_cast<const uint8_t*>(a.w.data);
  p.w_up = glu ? static_cast<const uint8_t*>(a.w_up.data) : nullptr;
  p.s = a.w.scales;
  p.s_up = glu ? a.w_up.scales : nullptr;
  p.n = a.w.n;
  p.k = a.w.k;
  p.ngroups = groups_per_row(a.w.k, a.w.group);
  p.gshift = a.w.group == 0 ? 30 : log2i(a.w.group);
  p.x = static_cast<const char*>(a.x) + static_cast<size_t>(b0) * a.ldx * 2;
  p.x1 = a.x_seg[0] ? static_cast<const char*>(a.x_seg[0]) + static_cast<size_t>(b0) * a.ldx * 2 : nullptr;
  p.x2 = a.x_seg[1] ? static_cast<const char*>(a.x_seg[1]) + static_cast<size_t>(b0) * a.ldx * 2 : nullptr;
  p.seg1 = a.x_seg[0] ? a.seg_row[0] : INT_MAX;
  p.seg2 = a.x_seg[1] ? a.seg_row[1] : INT_MAX;
  p.ldx = a.ldx;
  p.nb = nb;
  p.y = static_cast<char*>(a.y) + static_cast<size_t>(b0) * a.ldy * dtype_size(a.y_type);
  p.y_type = a.y_type;
  p.ldy = a.ldy;
  p.ep = a.ep;
  const size_t aux_off = static_cast<size_t>(b0) * a.ep.ld_aux * dtype_size(a.y_type);
  if (a.ep.mul) p.ep.mul = static_cast<const char*>(a.ep.mul) + aux_off;
  if (a.ep.residual) p.ep.residual = static_cast<const char*>(a.ep.residual) + aux_off;
  p.ks_shift = log2i(ks);
  p.glu = glu ? 1 : 0;
  const int blocks = (rowgroups + kWarps / ks - 1) / (kWarps / ks);
  return launch_gemv_wmma(stream, p, a.x_type, tiles, kblock, blocks);
}

// Validation and the launch-independent parameters of every path.
Status prepare(const GemvArgs& a, const GemvConfig& cfg, GemvParams* pp, int* lpr_out, bool* wmma_ok_out) {
  TS_RETURN_IF_ERROR(check_weights(a.w, "gate/main"));
  const bool glu = a.ep.glu != GluKind::kNone;
  if (glu) {
    TS_RETURN_IF_ERROR(check_weights(a.w_up, "up"));
    if (a.w_up.type != a.w.type || a.w_up.n != a.w.n || a.w_up.k != a.w.k ||
        (a.w.type == WeightType::kQ8 && a.w_up.group != a.w.group))
      return invalid_argument("gemv: GLU up weight must match the gate weight's type, shape and group");
    if (a.ep.softcap > 0.0f || a.ep.act != Activation::kNone)
      return invalid_argument("gemv: softcap / activation cannot be combined with a GLU epilogue");
  }
  if (a.batch < 1) return invalid_argument("gemv: batch %d must be >= 1", a.batch);
  if (!a.x || !a.y) return invalid_argument("gemv: x and y must be set");
  if (a.ldx < a.w.k || a.ldx % 4 != 0) return invalid_argument("gemv: ldx %d must be >= K and a multiple of 4", a.ldx);
  if (a.ldy < a.w.n) return invalid_argument("gemv: ldy %d must be >= N", a.ldy);
  if (!aligned(a.x, 4 * dtype_size(a.x_type))) return invalid_argument("gemv: x must be aligned to 4 elements");
  if ((a.ep.mul || a.ep.residual) && a.ep.ld_aux < a.w.n) return invalid_argument("gemv: ld_aux must be >= N");
  if (a.x_seg[0] || a.x_seg[1]) {
    if (!a.x_seg[0] || a.seg_row[0] <= 0 || a.seg_row[0] % 32 != 0 ||
        (a.x_seg[1] && (a.seg_row[1] <= a.seg_row[0] || a.seg_row[1] % 32 != 0)))
      return invalid_argument("gemv: segment rows %d, %d must be increasing positive multiples of 32", a.seg_row[0],
                              a.seg_row[1]);
    for (const void* xs : a.x_seg)
      if (xs && (!aligned(xs, 16) || (glu)))
        return invalid_argument("gemv: segment inputs must be 16-byte aligned (and not GLU)");
  }

  const int chunks = a.w.k / per_chunk(a.w.type);
  int lpr = cfg.lanes_per_row;
  if (lpr == 0) {
    // 16 lanes per row when they divide the row evenly (measured a little faster than 32: two
    // rows per load instruction, more rows per warp); else the largest power of two that does.
    // For tiny-N projections (e.g. GDN in_proj_a/b, N <= 256), use full warp per row so K-split
    // doubles the block count and saturates more SMs instead of leaving >75% of the GPU idle.
    if (a.w.n <= 256 && chunks % TS_WARP_SIZE == 0) {
      lpr = TS_WARP_SIZE;
    } else {
      lpr = chunks % 16 == 0 ? 16 : TS_WARP_SIZE;
    }
    while (lpr > kMinLanesPerRow && chunks % lpr != 0) lpr >>= 1;
  }
  if (lpr < kMinLanesPerRow || lpr > TS_WARP_SIZE || (lpr & (lpr - 1)) != 0)
    return invalid_argument("gemv: lanes_per_row %d must be a power of two in [4, 32]", lpr);

  GemvParams& p = *pp;
  p = GemvParams{};
  p.w = static_cast<const uint8_t*>(a.w.data);
  p.w_up = glu ? static_cast<const uint8_t*>(a.w_up.data) : nullptr;
  p.s = a.w.scales;
  p.s_up = glu ? a.w_up.scales : nullptr;
  p.n = a.w.n;
  p.k = a.w.k;
  p.ngroups = a.w.type == WeightType::kQ8 ? groups_per_row(a.w.k, a.w.group) : 1;
  p.gshift = (a.w.type != WeightType::kQ8 || a.w.group == 0) ? 30 : log2i(a.w.group) - 4;
  p.ldx = a.ldx;
  p.y_type = a.y_type;
  p.ldy = a.ldy;
  p.lpr_shift = log2i(lpr);
  p.glu = glu ? 1 : 0;

  const bool wmma_ok = a.w.type == WeightType::kQ8 && (a.x_type == DType::kF16 || a.x_type == DType::kBF16) &&
                       a.w.k % 64 == 0 && (a.w.group == 0 || a.w.group >= 64) && aligned(a.x, 16) && a.ldx % 8 == 0;
  if (cfg.path == GemvPath::kWmma && !wmma_ok)
    return invalid_argument("gemv: the WMMA path needs q8 weights, f16/bf16 x, K %% 64 == 0, group 0 or >= 64, "
                            "16-byte aligned x rows");

  *lpr_out = lpr;
  *wmma_ok_out = wmma_ok;
  return Status::ok();
}

// The scalar-path launch of batch columns [b0, b0 + nb): K split, grid and the column-offset pointers.
Status plan_chunk(const GemvArgs& a, const GemvConfig& cfg, int lpr, int b0, int nb, GemvParams* pp, int* bt_out,
                  int* blocks_out) {
  GemvParams& p = *pp;
  const bool glu = a.ep.glu != GluKind::kNone;
  const int chunks = a.w.k / per_chunk(a.w.type);
  const int bt = batch_template(nb);
#if defined(TWOSTROKE_HAVE_CUDA)
  const bool wide_k_bf16 = (bt <= 2 && a.w.type == WeightType::kBF16 && !glu && a.w.n <= 256 && a.w.k >= 2048);
#else
  const bool wide_k_bf16 = false;
#endif
  const int rw = wide_k_bf16 ? 1 : (bt <= 1 ? 4 : 2);  // rows_per_slot<bt>()
  const int outs = glu ? rw / 2 : rw;
  const int rows_per_warp = (TS_WARP_SIZE / lpr) * outs;

  int ks = cfg.ksplit;
  if (ks == 0) {
    // Smallest K split that gives >= kTargetWarps warps, keeping >= 2 chunks per lane per slice
    // (or >= 1 chunk per lane for wide_k_bf16 so N=32..256, K=2048 saturates all SMs on Blackwell).
    const int min_chunks_per_lane = wide_k_bf16 ? 1 : 2;
    ks = 1;
    while (ks < kWarps) {
      const int blocks = (a.w.n + rows_per_warp * (kWarps / ks) - 1) / (rows_per_warp * (kWarps / ks));
      if (blocks * kWarps >= kTargetWarps || chunks / (ks * 2) < min_chunks_per_lane * lpr) break;
      ks *= 2;
    }
  }
  if (ks < 1 || ks > kWarps || (ks & (ks - 1)) != 0) return invalid_argument("gemv: ksplit %d must be 1, 2, 4 or 8", ks);
  p.ks_shift = log2i(ks);
  const int rows_per_block = rows_per_warp * (kWarps / ks);
  *blocks_out = (a.w.n + rows_per_block - 1) / rows_per_block;
  *bt_out = bt;

  const size_t xoff = static_cast<size_t>(b0) * a.ldx * dtype_size(a.x_type);
  p.x = static_cast<const char*>(a.x) + xoff;
  p.x1 = a.x_seg[0] ? static_cast<const char*>(a.x_seg[0]) + xoff : nullptr;
  p.x2 = a.x_seg[1] ? static_cast<const char*>(a.x_seg[1]) + xoff : nullptr;
  p.seg1 = a.x_seg[0] ? a.seg_row[0] : INT_MAX;
  p.seg2 = a.x_seg[1] ? a.seg_row[1] : INT_MAX;
  p.y = static_cast<char*>(a.y) + static_cast<size_t>(b0) * a.ldy * dtype_size(a.y_type);
  p.nb = nb;
  p.ep = a.ep;
  const size_t aux_off = static_cast<size_t>(b0) * a.ep.ld_aux * dtype_size(a.y_type);
  if (a.ep.mul) p.ep.mul = static_cast<const char*>(a.ep.mul) + aux_off;
  if (a.ep.residual) p.ep.residual = static_cast<const char*>(a.ep.residual) + aux_off;
  return Status::ok();
}

// Q6_g128 GEMV kernel for HIP and CUDA: 1 warp (32 lanes) per output row (or gate+up pair when GLU).
// Each lane unpacks 4 elements per 128-element group (96 bytes: 64B ql + 32B qh -> 32 lanes * 4 = 128).
template <DType XT, int B, bool GLU>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) gemv_q6_kernel(GemvParams p) {
  static_assert(TS_WARP_SIZE == 32, "gemv_q6_kernel requires 32-lane warps");
  const int lane = static_cast<int>(ts_lane());
  const int warp = static_cast<int>(ts_warp());
  const int o = static_cast<int>(ts_block_x()) * kWarps + warp;
  if (o >= p.n) return;

  const int ng = p.k / kQ6Group;
  const size_t row_bytes = static_cast<size_t>(ng) * kQ6BytesPerGroup;
  const uint8_t* wg = p.w + static_cast<size_t>(o) * row_bytes;
  const float* sg = p.s + static_cast<size_t>(o) * ng;
  const uint8_t* wu = GLU ? (p.w_up + static_cast<size_t>(o) * row_bytes) : nullptr;
  const float* su = GLU ? (p.s_up + static_cast<size_t>(o) * ng) : nullptr;

  const void* xbase = o >= p.seg2 ? p.x2 : o >= p.seg1 ? p.x1 : p.x;
  constexpr int kXBytes = XT == DType::kF32 ? 4 : 2;
  const char* xrow[B];
#pragma unroll
  for (int b = 0; b < B; ++b) {
    const int bb = b < p.nb ? b : p.nb - 1;
    xrow[b] = static_cast<const char*>(xbase) + static_cast<size_t>(bb) * p.ldx * kXBytes;
  }

  float acc_g[B];
  float acc_u[B];
#pragma unroll
  for (int b = 0; b < B; ++b) {
    acc_g[b] = 0.0f;
    acc_u[b] = 0.0f;
  }

  for (int g = 0; g < ng; ++g) {
    const uint8_t* grp_g = wg + static_cast<size_t>(g) * kQ6BytesPerGroup;
    const uint16_t lo_g = reinterpret_cast<const uint16_t*>(grp_g)[lane];
    const uint8_t hi_g = grp_g[64 + lane];
    const float fg0 = static_cast<float>(static_cast<int>((lo_g & 0xFu) | ((hi_g & 0x3u) << 4)) - 32);
    const float fg1 = static_cast<float>(static_cast<int>(((lo_g >> 4) & 0xFu) | (((hi_g >> 2) & 0x3u) << 4)) - 32);
    const float fg2 = static_cast<float>(static_cast<int>(((lo_g >> 8) & 0xFu) | (((hi_g >> 4) & 0x3u) << 4)) - 32);
    const float fg3 = static_cast<float>(static_cast<int>(((lo_g >> 12) & 0xFu) | (((hi_g >> 6) & 0x3u) << 4)) - 32);
    const float sc_g = sg[g];

    float fu0 = 0.0f, fu1 = 0.0f, fu2 = 0.0f, fu3 = 0.0f, sc_u = 0.0f;
    if constexpr (GLU) {
      const uint8_t* grp_u = wu + static_cast<size_t>(g) * kQ6BytesPerGroup;
      const uint16_t lo_u = reinterpret_cast<const uint16_t*>(grp_u)[lane];
      const uint8_t hi_u = grp_u[64 + lane];
      fu0 = static_cast<float>(static_cast<int>((lo_u & 0xFu) | ((hi_u & 0x3u) << 4)) - 32);
      fu1 = static_cast<float>(static_cast<int>(((lo_u >> 4) & 0xFu) | (((hi_u >> 2) & 0x3u) << 4)) - 32);
      fu2 = static_cast<float>(static_cast<int>(((lo_u >> 8) & 0xFu) | (((hi_u >> 4) & 0x3u) << 4)) - 32);
      fu3 = static_cast<float>(static_cast<int>(((lo_u >> 12) & 0xFu) | (((hi_u >> 6) & 0x3u) << 4)) - 32);
      sc_u = su[g];
    }

    const int k0 = g * kQ6Group + lane * 4;
#pragma unroll
    for (int b = 0; b < B; ++b) {
      float x0, x1, x2, x3;
      if constexpr (XT == DType::kBF16) {
        const uint2 xv = *reinterpret_cast<const uint2*>(xrow[b] + static_cast<size_t>(k0) * 2);
        x0 = __uint_as_float(xv.x << 16);
        x1 = __uint_as_float(xv.x & 0xffff0000u);
        x2 = __uint_as_float(xv.y << 16);
        x3 = __uint_as_float(xv.y & 0xffff0000u);
      } else if constexpr (XT == DType::kF16) {
        const uint16_t* xp = reinterpret_cast<const uint16_t*>(xrow[b]) + k0;
        x0 = dev::half_to_float(xp[0]);
        x1 = dev::half_to_float(xp[1]);
        x2 = dev::half_to_float(xp[2]);
        x3 = dev::half_to_float(xp[3]);
      } else {
        const float4 xv = *reinterpret_cast<const float4*>(xrow[b] + static_cast<size_t>(k0) * 4);
        x0 = xv.x; x1 = xv.y; x2 = xv.z; x3 = xv.w;
      }
      const float dg = fmaf(fg0, x0, fmaf(fg1, x1, fmaf(fg2, x2, fg3 * x3)));
      acc_g[b] = fmaf(sc_g, dg, acc_g[b]);
      if constexpr (GLU) {
        const float du = fmaf(fu0, x0, fmaf(fu1, x1, fmaf(fu2, x2, fu3 * x3)));
        acc_u[b] = fmaf(sc_u, du, acc_u[b]);
      }
    }
  }

#pragma unroll
  for (int b = 0; b < B; ++b) {
    acc_g[b] = ts_warp_sum(acc_g[b]);
    if constexpr (GLU) acc_u[b] = ts_warp_sum(acc_u[b]);
  }
  if (lane == 0) {
    StdOut::Args oa{};
#pragma unroll
    for (int b = 0; b < B; ++b) {
      if (b < p.nb) StdOut::store(p, oa, b, o, acc_g[b], GLU ? acc_u[b] : 0.0f);
    }
  }
}

template <DType XT, bool GLU>
Status launch_q6_batch(backend::Stream& stream, const GemvParams& p, int nb) {
  const unsigned blocks = static_cast<unsigned>((p.n + kWarps - 1) / kWarps);
  if (nb == 1) return TS_LAUNCH((gemv_q6_kernel<XT, 1, GLU>), dim3(blocks), dim3(kThreads), 0, stream, p);
  if (nb <= 2) return TS_LAUNCH((gemv_q6_kernel<XT, 2, GLU>), dim3(blocks), dim3(kThreads), 0, stream, p);
  if (nb <= 4) return TS_LAUNCH((gemv_q6_kernel<XT, 4, GLU>), dim3(blocks), dim3(kThreads), 0, stream, p);
  if (nb <= 8) return TS_LAUNCH((gemv_q6_kernel<XT, 8, GLU>), dim3(blocks), dim3(kThreads), 0, stream, p);
  return TS_LAUNCH((gemv_q6_kernel<XT, 16, GLU>), dim3(blocks), dim3(kThreads), 0, stream, p);
}

Status launch_q6(backend::Stream& stream, DType xt, const GemvParams& p, int nb, bool glu) {
  if (glu) {
    switch (xt) {
      case DType::kBF16: return launch_q6_batch<DType::kBF16, true>(stream, p, nb);
      case DType::kF16: return launch_q6_batch<DType::kF16, true>(stream, p, nb);
      case DType::kF32: return launch_q6_batch<DType::kF32, true>(stream, p, nb);
    }
  } else {
    switch (xt) {
      case DType::kBF16: return launch_q6_batch<DType::kBF16, false>(stream, p, nb);
      case DType::kF16: return launch_q6_batch<DType::kF16, false>(stream, p, nb);
      case DType::kF32: return launch_q6_batch<DType::kF32, false>(stream, p, nb);
    }
  }
  return invalid_argument("gemv: bad x dtype");
}

}  // namespace

namespace gemv_detail {
Status plan_scalar(const GemvArgs& a, const GemvConfig& cfg, ScalarPlan* out) {
  int lpr = 0;
  bool wmma_ok = false;
  TS_RETURN_IF_ERROR(prepare(a, cfg, &out->p, &lpr, &wmma_ok));
  return plan_chunk(a, cfg, lpr, 0, a.batch < kMaxBatch ? a.batch : kMaxBatch, &out->p, &out->bt, &out->blocks);
}
}  // namespace gemv_detail

Status gemv(backend::Stream& stream, const GemvArgs& a, const GemvConfig& cfg) {
  if (a.w.type == WeightType::kQ6 && a.batch > kMaxBatch && a.ep.glu == GluKind::kNone &&
      (a.x_type == DType::kBF16 || a.x_type == DType::kF16) && a.ldx >= a.w.k && (a.ldx % 8) == 0 &&
      (reinterpret_cast<uintptr_t>(a.x) % 16) == 0 && (reinterpret_cast<uintptr_t>(a.w.data) % 16) == 0) {
    GemmArgs ga;
    ga.w = a.w;
    ga.x = a.x;
    ga.x_type = a.x_type;
    ga.ldx = a.ldx;
    ga.m = a.batch;
    ga.y = a.y;
    ga.y_type = a.y_type;
    ga.ldy = a.ldy;
    ga.ep = a.ep;
    return gemm_prefill(stream, ga);
  }
  GemvParams p{};
  int lpr = 0;
  bool wmma_ok = false;
  TS_RETURN_IF_ERROR(prepare(a, cfg, &p, &lpr, &wmma_ok));
  const bool glu = a.ep.glu != GluKind::kNone;
  for (int b0 = 0; b0 < a.batch; b0 += kMaxBatch) {
    const int nb = a.batch - b0 < kMaxBatch ? a.batch - b0 : kMaxBatch;
    const bool use_wmma = cfg.path == GemvPath::kWmma ||
                          (cfg.path == GemvPath::kAuto && wmma_ok && nb >= kGemvWmmaMinBatch);
    if (use_wmma) {
      TS_RETURN_IF_ERROR(launch_wmma(stream, a, cfg, b0, nb, glu));
      continue;
    }
    int bt = 1, blocks = 0;
    TS_RETURN_IF_ERROR(plan_chunk(a, cfg, lpr, b0, nb, &p, &bt, &blocks));
    Status st;
    switch (a.w.type) {
      case WeightType::kQ8: st = launch_x<WeightType::kQ8>(stream, a.x_type, p, bt, blocks); break;
      case WeightType::kBF16: st = launch_x<WeightType::kBF16>(stream, a.x_type, p, bt, blocks); break;
      case WeightType::kF32: st = launch_x<WeightType::kF32>(stream, a.x_type, p, bt, blocks); break;
      case WeightType::kNvfp4: return invalid_argument("gemv: kNvfp4 uses blocks::nvfp4_gemv/nvfp4_gemm");
      case WeightType::kQ6: st = launch_q6(stream, a.x_type, p, nb, glu); break;
    }
    TS_RETURN_IF_ERROR(st);
  }
  return Status::ok();
}

}  // namespace dense
}  // namespace kernels
}  // namespace ts
