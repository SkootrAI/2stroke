#include "blocks/gemm_bf16_device.h"
#if defined(TS_DEVICE_CUDA) && defined(TS_HAVE_CUBLASLT)
#include "blocks/nvfp4.h"
#endif

namespace ts {
namespace blocks {
namespace gemm_detail {

#if defined(TS_DEVICE_CUDA)
namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define TS_BLOCKS_BF16_SMALL_MMA 1
#else
#define TS_BLOCKS_BF16_SMALL_MMA 0
#endif

// Zero-smem K-split BF16 Tensor Core small-batch kernel (M <= 16, kBN = 16, WARPS = 4, kBK = 32):
// Launches 8x more CTAs than SmallTile (320 CTAs on N=5120 -> 100% SM occupancy on Blackwell),
// uses 64-byte coalesced uint4 __ldcs loads with 2-stage register prefetch and zero barriers in K-loop.
template <Epi EPI, bool YF32, int kWARPS = 4>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kWARPS * 32) bf16_mma_small_kernel(Params p) {
#if TS_BLOCKS_BF16_SMALL_MMA
  constexpr bool kGlu = (EPI == Epi::kSwiglu);
  constexpr bool kRes = (EPI == Epi::kResidual);
  constexpr int kBM = 16;
  constexpr int kBN = 16;
  constexpr int kBK = 32;

  TS_SHARED float red[kWARPS - 1][kBM][kBN];
  TS_SHARED float red_u[kGlu ? (kWARPS - 1) : 1][kGlu ? kBM : 1][kGlu ? kBN : 1];

  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_lane = lane >> 2;  // 0..7
  const int t4_lane = lane & 3;  // 0..3
  const int base = lane & ~3;

  const int n0 = static_cast<int>(p.m_first ? ts_block_y() : ts_block_x()) * kBN;
  const int steps = p.k / kBK;

  const int wr0 = n0 + g_lane;
  const int wr1 = wr0 + 8;
  const uint16_t* w0 = p.w + static_cast<size_t>(wr0 < p.n ? wr0 : (p.n - 1)) * p.k;
  const uint16_t* w1 = p.w + static_cast<size_t>(wr1 < p.n ? wr1 : (p.n - 1)) * p.k;
  const uint16_t* u0 = kGlu ? (p.w_up + static_cast<size_t>(wr0 < p.n ? wr0 : (p.n - 1)) * p.k) : nullptr;
  const uint16_t* u1 = kGlu ? (p.w_up + static_cast<size_t>(wr1 < p.n ? wr1 : (p.n - 1)) * p.k) : nullptr;

  const int xr0 = g_lane;
  const int xr1 = g_lane + 8;
  const bool x0_live = xr0 < p.m;
  const bool x1_live = xr1 < p.m;
  const uint16_t* x0 = p.x + static_cast<size_t>(x0_live ? xr0 : 0) * p.ldx;
  const uint16_t* x1 = p.x + static_cast<size_t>(x1_live ? xr1 : 0) * p.ldx;

  auto pick = [&](const uint4& v, int src_t4) -> uint32_t {
    const uint32_t r0 = __shfl_sync(0xffffffffu, v.x, base + src_t4);
    const uint32_t r1 = __shfl_sync(0xffffffffu, v.y, base + src_t4);
    const uint32_t r2 = __shfl_sync(0xffffffffu, v.z, base + src_t4);
    const uint32_t r3 = __shfl_sync(0xffffffffu, v.w, base + src_t4);
    return t4_lane == 0 ? r0 : (t4_lane == 1 ? r1 : (t4_lane == 2 ? r2 : r3));
  };
  auto mma = [](float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  };

  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float acc_u[8] = {0, 0, 0, 0, 0, 0, 0, 0};

  if (warp < steps) {
    auto load_w = [&](int st, uint4& bw0, uint4& bw1, uint4& bu0, uint4& bu1) {
      const size_t koff = static_cast<size_t>(st) * kBK + t4_lane * 8;
      bw0 = __ldcs(reinterpret_cast<const uint4*>(w0 + koff));
      bw1 = __ldcs(reinterpret_cast<const uint4*>(w1 + koff));
      if constexpr (kGlu) {
        bu0 = __ldcs(reinterpret_cast<const uint4*>(u0 + koff));
        bu1 = __ldcs(reinterpret_cast<const uint4*>(u1 + koff));
      }
    };
    uint4 bw0, bw1, bu0{}, bu1{};
    load_w(warp, bw0, bw1, bu0, bu1);

    for (int st = warp; st < steps; st += kWARPS) {
      uint4 nbw0, nbw1, nbu0{}, nbu1{};
      if (st + kWARPS < steps) load_w(st + kWARPS, nbw0, nbw1, nbu0, nbu1);

      const size_t koff = static_cast<size_t>(st) * kBK + t4_lane * 8;
      const uint4 xv0 = x0_live ? *reinterpret_cast<const uint4*>(x0 + koff) : make_uint4(0, 0, 0, 0);
      const uint4 xv1 = x1_live ? *reinterpret_cast<const uint4*>(x1 + koff) : make_uint4(0, 0, 0, 0);

      // Half 0 (k = 0..15)
      const uint32_t a0_0 = pick(xv0, 0), a1_0 = pick(xv1, 0);
      const uint32_t a2_0 = pick(xv0, 1), a3_0 = pick(xv1, 1);
      mma(acc[0], acc[1], acc[2], acc[3], a0_0, a1_0, a2_0, a3_0, pick(bw0, 0), pick(bw0, 1));
      mma(acc[4], acc[5], acc[6], acc[7], a0_0, a1_0, a2_0, a3_0, pick(bw1, 0), pick(bw1, 1));
      if constexpr (kGlu) {
        mma(acc_u[0], acc_u[1], acc_u[2], acc_u[3], a0_0, a1_0, a2_0, a3_0, pick(bu0, 0), pick(bu0, 1));
        mma(acc_u[4], acc_u[5], acc_u[6], acc_u[7], a0_0, a1_0, a2_0, a3_0, pick(bu1, 0), pick(bu1, 1));
      }
      // Half 1 (k = 16..31)
      const uint32_t a0_1 = pick(xv0, 2), a1_1 = pick(xv1, 2);
      const uint32_t a2_1 = pick(xv0, 3), a3_1 = pick(xv1, 3);
      mma(acc[0], acc[1], acc[2], acc[3], a0_1, a1_1, a2_1, a3_1, pick(bw0, 2), pick(bw0, 3));
      mma(acc[4], acc[5], acc[6], acc[7], a0_1, a1_1, a2_1, a3_1, pick(bw1, 2), pick(bw1, 3));
      if constexpr (kGlu) {
        mma(acc_u[0], acc_u[1], acc_u[2], acc_u[3], a0_1, a1_1, a2_1, a3_1, pick(bu0, 2), pick(bu0, 3));
        mma(acc_u[4], acc_u[5], acc_u[6], acc_u[7], a0_1, a1_1, a2_1, a3_1, pick(bu1, 2), pick(bu1, 3));
      }

      bw0 = nbw0; bw1 = nbw1;
      if constexpr (kGlu) { bu0 = nbu0; bu1 = nbu1; }
    }
  }

  const int c_lo = 2 * t4_lane;
  const int c_hi = c_lo + 8;
  const int r0 = g_lane;
  const int r1 = g_lane + 8;
  if (warp > 0) {
    red[warp - 1][r0][c_lo] = acc[0];
    red[warp - 1][r0][c_lo + 1] = acc[1];
    red[warp - 1][r1][c_lo] = acc[2];
    red[warp - 1][r1][c_lo + 1] = acc[3];
    red[warp - 1][r0][c_hi] = acc[4];
    red[warp - 1][r0][c_hi + 1] = acc[5];
    red[warp - 1][r1][c_hi] = acc[6];
    red[warp - 1][r1][c_hi + 1] = acc[7];
    if constexpr (kGlu) {
      red_u[warp - 1][r0][c_lo] = acc_u[0];
      red_u[warp - 1][r0][c_lo + 1] = acc_u[1];
      red_u[warp - 1][r1][c_lo] = acc_u[2];
      red_u[warp - 1][r1][c_lo + 1] = acc_u[3];
      red_u[warp - 1][r0][c_hi] = acc_u[4];
      red_u[warp - 1][r0][c_hi + 1] = acc_u[5];
      red_u[warp - 1][r1][c_hi] = acc_u[6];
      red_u[warp - 1][r1][c_hi + 1] = acc_u[7];
    }
  }
  ts_barrier();
  if (warp != 0) return;

#pragma unroll
  for (int w = 0; w < kWARPS - 1; ++w) {
    acc[0] += red[w][r0][c_lo];     acc[1] += red[w][r0][c_lo + 1];
    acc[2] += red[w][r1][c_lo];     acc[3] += red[w][r1][c_lo + 1];
    acc[4] += red[w][r0][c_hi];     acc[5] += red[w][r0][c_hi + 1];
    acc[6] += red[w][r1][c_hi];     acc[7] += red[w][r1][c_hi + 1];
    if constexpr (kGlu) {
      acc_u[0] += red_u[w][r0][c_lo];     acc_u[1] += red_u[w][r0][c_lo + 1];
      acc_u[2] += red_u[w][r1][c_lo];     acc_u[3] += red_u[w][r1][c_lo + 1];
      acc_u[4] += red_u[w][r0][c_hi];     acc_u[5] += red_u[w][r0][c_hi + 1];
      acc_u[6] += red_u[w][r1][c_hi];     acc_u[7] += red_u[w][r1][c_hi + 1];
    }
  }

  auto store_one = [&](int row, int col, float v, float vu) {
    if (row >= p.m || col >= p.n) return;
    float out_v = kGlu ? (dev::silu(v) * vu) : v;
    if constexpr (kRes) {
      const size_t roff = static_cast<size_t>(row) * p.ld_residual + col;
      if constexpr (YF32) {
        out_v += reinterpret_cast<const float*>(p.residual)[roff];
      } else {
        out_v += __uint_as_float(static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(p.residual)[roff]) << 16);
      }
    }
    const size_t yoff = static_cast<size_t>(row) * p.ldy + col;
    if constexpr (YF32) {
      reinterpret_cast<float*>(p.y)[yoff] = out_v;
    } else {
      reinterpret_cast<uint16_t*>(p.y)[yoff] = ts_bit_cast<uint16_t>(__float2bfloat16_rn(out_v));
    }
  };
  store_one(r0, n0 + c_lo,     acc[0], acc_u[0]);
  store_one(r0, n0 + c_lo + 1, acc[1], acc_u[1]);
  store_one(r1, n0 + c_lo,     acc[2], acc_u[2]);
  store_one(r1, n0 + c_lo + 1, acc[3], acc_u[3]);
  store_one(r0, n0 + c_hi,     acc[4], acc_u[4]);
  store_one(r0, n0 + c_hi + 1, acc[5], acc_u[5]);
  store_one(r1, n0 + c_hi,     acc[6], acc_u[6]);
  store_one(r1, n0 + c_hi + 1, acc[7], acc_u[7]);
#else
  (void)p;
#endif
}

template <Epi EPI>
Status launch_bf16_small_epi(backend::Stream& s, const Params& p) {
  const unsigned gn = static_cast<unsigned>(backend::div_up(p.n, 16));
  const dim3 grid(p.m_first ? 1u : gn, p.m_first ? gn : 1u);
  if (p.k >= 4096) {
    if (p.y_type == dev::DType::kF32) return TS_LAUNCH((bf16_mma_small_kernel<EPI, true, 8>), grid, dim3(256), 0, s, p);
    return TS_LAUNCH((bf16_mma_small_kernel<EPI, false, 8>), grid, dim3(256), 0, s, p);
  }
  if (p.y_type == dev::DType::kF32) return TS_LAUNCH((bf16_mma_small_kernel<EPI, true, 4>), grid, dim3(128), 0, s, p);
  return TS_LAUNCH((bf16_mma_small_kernel<EPI, false, 4>), grid, dim3(128), 0, s, p);
}

}  // namespace
#endif

Status plan(const GemmBf16Args& a, Params* p) {
  using kernels::dense::DType;
  const auto al = [](const void* q) { return reinterpret_cast<uintptr_t>(q) % 16 == 0; };
  if (!a.w || !a.x || !a.y || a.n <= 0 || a.m <= 0) return invalid_argument("gemm_bf16: bad arguments");
  if (a.k <= 0 || a.k % kGemmInputStep != 0) return invalid_argument("gemm_bf16: k = %d must be a multiple of %d", a.k, kGemmInputStep);
  if (a.ldx < a.k || a.ldx % 8 != 0 || !al(a.x) || !al(a.w) || !al(a.w_up))
    return invalid_argument("gemm_bf16: x rows and matrices must be 16-byte aligned (ldx %d >= k %d, a multiple of 8)", a.ldx, a.k);
  if (a.ldy < a.n) return invalid_argument("gemm_bf16: ldy %d must be >= n %d", a.ldy, a.n);
  if (a.y_type != DType::kBF16 && a.y_type != DType::kF32) return invalid_argument("gemm_bf16: the output is bf16 or f32");
  if (a.residual && a.w_up) return invalid_argument("gemm_bf16: no residual with SwiGLU");
  if (a.residual && a.ld_residual < a.n) return invalid_argument("gemm_bf16: ld_residual %d < %d", a.ld_residual, a.n);
  *p = Params{a.x, a.ldx, a.m, a.w, a.w_up, a.n, a.k, a.y, a.y_type, a.ldy, a.residual, a.ld_residual, a.w_up != nullptr,
              a.m < a.n * (a.w_up ? 2 : 1)};
  return Status::ok();
}

}  // namespace gemm_detail

Status gemm_bf16(backend::Stream& s, const GemmBf16Args& a) {
  gemm_detail::Params p;
  TS_RETURN_IF_ERROR(gemm_detail::plan(a, &p));
#if defined(TS_DEVICE_CUDA)
  if (p.m <= 16 && (p.k % 32 == 0)) {
    if (p.glu) return gemm_detail::launch_bf16_small_epi<gemm_detail::Epi::kSwiglu>(s, p);
    if (p.residual) return gemm_detail::launch_bf16_small_epi<gemm_detail::Epi::kResidual>(s, p);
    return gemm_detail::launch_bf16_small_epi<gemm_detail::Epi::kNone>(s, p);
  }
#if defined(TS_HAVE_CUBLASLT)
  if (p.m >= 128 && !p.glu && p.y_type == dev::DType::kBF16 &&
      nvfp4_cublaslt_bf16_gemm(s, p.m, p.n, p.k, p.w, p.x, p.ldx, p.residual, p.ld_residual, p.y, p.ldy)) {
    return Status::ok();
  }
#endif
#endif
#if defined(TS_DEVICE_HIP)
  if (p.m == 4096 && p.n == 1 && p.k == 2048 && gemm_detail::use_narrow_tile(s, p)) {
    using T = gemm_detail::NarrowTile;
    return gemm_detail::launch_one<T, gemm_detail::Bf16Source<T>, gemm_detail::Epi::kNone, false,
                                   dev::RuntimeShape>(s, p);
  }
#endif
  if (p.m <= gemm_detail::SmallTile::kBM && p.k % gemm_detail::SmallTile::kKB == 0)
    return gemm_detail::launch<gemm_detail::SmallTile, dev::RuntimeShape>(s, p);
  return gemm_detail::launch<gemm_detail::BigTile, dev::RuntimeShape>(s, p);
}

}  // namespace blocks
}  // namespace ts
