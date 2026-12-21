#include "blocks/decode_copies.h"
#include "blocks/nvfp4_gemm_device.h"
#include "blocks/nvfp4_table.h"
#if defined(TS_DEVICE_HIP)
#include "blocks/nvfp4_table_device.h"
#endif
#include "core/log.h"

#include <cstring>
#include <mutex>
#include <unordered_map>

#if defined(TS_DEVICE_CUDA) && defined(TS_HAVE_CUBLASLT)
#include <cublasLt.h>
#endif

namespace ts {
namespace blocks {
namespace nvfp4_detail {

#if defined(TS_DEVICE_CUDA)
namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
#define TS_BLOCKS_FP4_MMA 1
#else
#define TS_BLOCKS_FP4_MMA 0
#endif

#if TS_BLOCKS_FP4_MMA
TS_DEVICE uint32_t cvt_f32x8_to_e2m1x8(const float v[8], float inv_sc) {
  uint32_t out;
  asm("{ .reg .b8 b0, b1, b2, b3; \n"
      "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1; \n"
      "  cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3; \n"
      "  cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5; \n"
      "  cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7; \n"
      "  mov.b32 %0, {b0, b1, b2, b3}; }\n"
      : "=r"(out)
      : "f"(v[0] * inv_sc), "f"(v[1] * inv_sc), "f"(v[2] * inv_sc), "f"(v[3] * inv_sc),
        "f"(v[4] * inv_sc), "f"(v[5] * inv_sc), "f"(v[6] * inv_sc), "f"(v[7] * inv_sc));
  return out;
}

TS_DEVICE uint32_t cvt_f32x2_to_e2m1x2_u32(float v0, float v1) {
  uint32_t out;
  asm("{ .reg .b8 b0; \n"
      "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1; \n"
      "  mov.b32 %0, {b0, 0, 0, 0}; }\n"
      : "=r"(out)
      : "f"(v0), "f"(v1));
  return out;
}

TS_DEVICE uint8_t cvt_f32_to_ue4m3(float x) {
  uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n"
      : "=h"(out)
      : "f"(x), "f"(0.0f));
  return static_cast<uint8_t>(out & 0x7fu);
}

TS_DEVICE float ue4m3_to_f32(uint8_t b) {
  return half_lo(((static_cast<uint32_t>(b) & 0x7fu) << 7) | ((static_cast<uint32_t>(b) & 0x80u) << 8)) * 256.0f;
}
TS_DEVICE void tma_mbar_init(uint64_t* bar, uint32_t count) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(count) : "memory");
}

TS_DEVICE void tma_mbar_arrive_tx(uint64_t* bar, uint32_t tx_bytes) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(addr), "r"(tx_bytes) : "memory");
}

TS_DEVICE void tma_bulk_copy(void* dst_smem, const void* src_gmem, uint32_t bytes, uint64_t* bar) {
  const uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
  const uint32_t b_addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               :: "r"(s_addr), "l"(src_gmem), "r"(bytes), "r"(b_addr) : "memory");
}

TS_DEVICE void tma_mbar_wait(uint64_t* bar, uint32_t phase) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "LAB_TMA_WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra LAB_TMA_WAIT;\n"
      "}\n"
      :: "r"(addr), "r"(phase) : "memory");
}

TS_DEVICE float apply_sq_relu_clamp(float v, float c) {
  if (c > 0.0f) {
    if (v <= 0.0f) return 0.0f;
    const float t = c * tanhf(v / c);
    return t * t;
  }
  return v;
}
#endif

// 1D TMA (cp.async.bulk) kBK=128 2-stage 128x128x128 Blackwell FP4 Tensor Core GEMM (256 threads = 8 MMA warps).
// Thread 0 issues 12 large TMA bulk copies per k=128 step (1,024B/band for B, 2,048B/half for A); scales use direct LDG.32.
template <gemm_detail::Epi EPI, bool YF32>
TS_GLOBAL void TS_LAUNCH_BOUNDS(256)
fp4_mma_gemm_kernel(GemmParams p, const uint32_t* x_fp4, const uint32_t* x_sc, int m_pad) {
#if TS_BLOCKS_FP4_MMA
  constexpr int kBM = 128;
  constexpr int kBN = 128;
  constexpr int kBK = 64;
  constexpr int kStages = 2;
  constexpr bool kGlu = (EPI == gemm_detail::Epi::kSwiglu);
  constexpr bool kRes = (EPI == gemm_detail::Epi::kResidual);
  constexpr bool kSqRelu = (EPI == gemm_detail::Epi::kSqRelu);
  constexpr int kNOut = kGlu ? (kBN / 2) : kBN;

  TS_SHARED alignas(128) uint32_t xs_fp4[kStages][2][2][kBM][4];     // 16 KB (stage, sub, half, row, u32x4)
  TS_SHARED alignas(128) uint32_t bs_fp4[kStages][8][2][2][16][4];   // 16 KB (stage, band, sub, half, row, u32x4)
  TS_SHARED uint32_t xs_sc[kStages][2][kBM];                         // 2 KB
  TS_SHARED uint32_t bs_sc[kStages][8][2][16];                       // 2 KB (total = 36 KB -> 2 CTAs/SM)
  TS_SHARED alignas(8) uint64_t bar[kStages];

  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_lane = lane >> 2;
  const int t4_lane = lane & 3;

  const int m0 = static_cast<int>(p.m_first ? ts_block_x() : ts_block_y()) * kBM;
  const int n0 = static_cast<int>(p.m_first ? ts_block_y() : ts_block_x()) * kNOut;
  const int bands = p.n >> 4;
  const int steps64 = p.k / kBK;
  const int steps128 = (steps64 + 1) >> 1;
  const int m_rows = (m0 + kBM <= m_pad) ? kBM : (m_pad - m0);
  const uint32_t a_half_bytes = static_cast<uint32_t>(m_rows) * 16u;

  if (tid < kStages) tma_mbar_init(&bar[tid], 1);
  ts_barrier();

  // Scale loader indices (all 256 threads participate: 1 LDG.32 per thread, zero tiny TMA commands!)
  const int sc_sub = tid >> 7;        // 0..1
  const int sc_row = tid & 127;       // 0..127
  const bool sc_a_live = (m0 + sc_row < m_pad);
  const int sc_b = sc_row >> 4;       // 0..7
  const int sc_br = sc_row & 15;      // 0..15
  const int sc_b_rel = kGlu ? (sc_b & 3) : sc_b;
  const bool sc_b_up = kGlu && (sc_b >= 4);
  const int sc_b_band = (n0 >> 4) + sc_b_rel;
  const int sc_b_live = sc_b_band < bands ? sc_b_band : (n0 >> 4);
  const uint8_t* sc_b_base = (sc_b_up ? p.scales_up : p.scales) + static_cast<size_t>(sc_b_live) * p.k + sc_br * 4;

  auto issue_tma = [&](int s_buf, int s128) {
    const int s64_0 = s128 * 2;
    const bool has_sub1 = (s64_0 + 1 < steps64);
    const uint32_t b_bytes = has_sub1 ? 1024u : 512u;
    const uint32_t tx_bytes = (has_sub1 ? 4u : 2u) * a_half_bytes + 8u * b_bytes;
    tma_mbar_arrive_tx(&bar[s_buf], tx_bytes);
    const uint32_t* x00 = x_fp4 + ((static_cast<size_t>(s64_0) * 2 + 0) * m_pad + m0) * 4;
    const uint32_t* x01 = x00 + static_cast<size_t>(m_pad) * 4;
    tma_bulk_copy(&xs_fp4[s_buf][0][0][0][0], x00, a_half_bytes, &bar[s_buf]);
    tma_bulk_copy(&xs_fp4[s_buf][0][1][0][0], x01, a_half_bytes, &bar[s_buf]);
    if (has_sub1) {
      const uint32_t* x10 = x01 + static_cast<size_t>(m_pad) * 4;
      const uint32_t* x11 = x10 + static_cast<size_t>(m_pad) * 4;
      tma_bulk_copy(&xs_fp4[s_buf][1][0][0][0], x10, a_half_bytes, &bar[s_buf]);
      tma_bulk_copy(&xs_fp4[s_buf][1][1][0][0], x11, a_half_bytes, &bar[s_buf]);
    }
#pragma unroll
    for (int b = 0; b < 8; ++b) {
      const int b_rel = kGlu ? (b & 3) : b;
      const bool b_up = kGlu && (b >= 4);
      const int b_band = (n0 >> 4) + b_rel;
      const int b_live = b_band < bands ? b_band : (n0 >> 4);
      const uint8_t* bc = (b_up ? p.codes_up : p.codes) + static_cast<size_t>(b_live) * 8 * p.k + static_cast<size_t>(s64_0) * 512;
      tma_bulk_copy(&bs_fp4[s_buf][b][0][0][0][0], bc, b_bytes, &bar[s_buf]);
    }
  };

  auto fetch_sc = [&](int s128, uint32_t& asv, uint32_t& bsv) {
    const int s64 = s128 * 2 + sc_sub;
    if (s64 < steps64) {
      asv = sc_a_live ? x_sc[static_cast<size_t>(s64) * m_pad + (m0 + sc_row)] : 0u;
      bsv = __ldcs(reinterpret_cast<const uint32_t*>(sc_b_base + static_cast<size_t>(s64) * 64));
    } else {
      asv = 0u;
      bsv = 0u;
    }
  };
  auto put_sc = [&](int s_buf, uint32_t asv, uint32_t bsv) {
    xs_sc[s_buf][sc_sub][sc_row] = asv;
    bs_sc[s_buf][sc_b][sc_sub][sc_br] = bsv;
  };

  uint32_t asv = 0u, bsv = 0u;
  if (steps128 > 0) {
    if (tid == 0) issue_tma(0, 0);
    fetch_sc(0, asv, bsv);
    put_sc(0, asv, bsv);
    ts_barrier();
  }

  // Warp tile assignment: 2x4 warp grid (GM=2 -> 64 M-rows/warp, GN=4 -> 2 N-bands/warp).
  const int wm = (warp >> 2) * 64;
  const int wn = warp & 3;  // 0..3
  const int b_idx[2] = {kGlu ? wn : (wn * 2), kGlu ? (4 + wn) : (wn * 2 + 1)};
  const int ld_r = lane & 15;
  const int ld_h = lane >> 4;

  float acc[4][2][8];
#pragma unroll
  for (int m = 0; m < 4; ++m)
#pragma unroll
    for (int bn = 0; bn < 2; ++bn)
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[m][bn][e] = 0.0f;

  uint32_t phase[2] = {0u, 0u};
  for (int st = 0; st < steps128; ++st) {
    const int buf = st & 1;
    const int nbuf = buf ^ 1;
    if (st + 1 < steps128) {
      if (tid == 0) issue_tma(nbuf, st + 1);
      fetch_sc(st + 1, asv, bsv);
    }
    tma_mbar_wait(&bar[buf], phase[buf]);
    phase[buf] ^= 1u;

    const int nsub = (st * 2 + 1 < steps64) ? 2 : 1;
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      if (sub >= nsub) break;
      uint32_t b_lo0[2], b_lo1[2], b_hi0[2], b_hi1[2], sfb_lo[2], sfb_hi[2];
#pragma unroll
      for (int bn = 0; bn < 2; ++bn) {
        const uint32_t b_addr =
            static_cast<uint32_t>(__cvta_generic_to_shared(&bs_fp4[buf][b_idx[bn]][sub][ld_h][ld_r][0]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(b_lo0[bn]), "=r"(b_hi0[bn]), "=r"(b_lo1[bn]), "=r"(b_hi1[bn])
                     : "r"(b_addr));
        sfb_lo[bn] = bs_sc[buf][b_idx[bn]][sub][g_lane];
        sfb_hi[bn] = bs_sc[buf][b_idx[bn]][sub][g_lane + 8];
      }

#pragma unroll
      for (int m = 0; m < 4; ++m) {
        uint32_t a0, a1, a2, a3;
        const uint32_t a_addr =
            static_cast<uint32_t>(__cvta_generic_to_shared(&xs_fp4[buf][sub][ld_h][wm + m * 16 + ld_r][0]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                     : "r"(a_addr));
        const uint32_t sfa = xs_sc[buf][sub][wm + m * 16 + g_lane + ((t4_lane & 1) ? 8 : 0)];
#pragma unroll
        for (int bn = 0; bn < 2; ++bn) {
          asm volatile(
              "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
              "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
              "%10, {0, 0}, %11, {0, 0};\n"
              : "+f"(acc[m][bn][0]), "+f"(acc[m][bn][1]), "+f"(acc[m][bn][2]), "+f"(acc[m][bn][3])
              : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b_lo0[bn]), "r"(b_lo1[bn]), "r"(sfa), "r"(sfb_lo[bn]));
          asm volatile(
              "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
              "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
              "%10, {0, 0}, %11, {0, 0};\n"
              : "+f"(acc[m][bn][4]), "+f"(acc[m][bn][5]), "+f"(acc[m][bn][6]), "+f"(acc[m][bn][7])
              : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b_hi0[bn]), "r"(b_hi1[bn]), "r"(sfa), "r"(sfb_hi[bn]));
        }
      }
    }

    if (st + 1 < steps128) {
      put_sc(nbuf, asv, bsv);
      ts_barrier();
    }
  }

  auto store_one = [&](int row, int col, float v, float vu, float sg, float su) {
    if (row >= p.m || col >= p.n) return;
    float out_v = v * sg;
    if constexpr (kGlu) {
      const float g = out_v;
      const float u = vu * su;
      out_v = (g / (1.0f + expf(-g))) * u;
    } else if constexpr (kRes) {
      const size_t roff = static_cast<size_t>(row) * p.ld_residual + col;
      if constexpr (YF32) {
        out_v += reinterpret_cast<const float*>(p.residual)[roff];
      } else {
        out_v += __uint_as_float(static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(p.residual)[roff]) << 16);
      }
    } else if constexpr (kSqRelu) {
      out_v = apply_sq_relu_clamp(out_v, p.sq_relu_clamp);
    }
    const size_t yoff = static_cast<size_t>(row) * p.ldy + col;
    if constexpr (YF32) {
      reinterpret_cast<float*>(p.y)[yoff] = out_v;
    } else {
      reinterpret_cast<uint16_t*>(p.y)[yoff] = ts_bit_cast<uint16_t>(__float2bfloat16_rn(out_v));
    }
  };

  if constexpr (kGlu) {
    const int col_lo0 = n0 + wn * 16 + 2 * t4_lane;
    const int col_hi0 = col_lo0 + 8;
    const float sg_lo0 = segment_scale(p.seg, col_lo0);
    const float sg_lo1 = segment_scale(p.seg, col_lo0 + 1);
    const float sg_hi0 = segment_scale(p.seg, col_hi0);
    const float sg_hi1 = segment_scale(p.seg, col_hi0 + 1);
    const float su_lo0 = segment_scale(p.seg_up, col_lo0);
    const float su_lo1 = segment_scale(p.seg_up, col_lo0 + 1);
    const float su_hi0 = segment_scale(p.seg_up, col_hi0);
    const float su_hi1 = segment_scale(p.seg_up, col_hi0 + 1);
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const int r0 = m0 + wm + m * 16 + g_lane;
      const int r1 = r0 + 8;
      store_one(r0, col_lo0, acc[m][0][0], acc[m][1][0], sg_lo0, su_lo0);
      store_one(r0, col_lo0 + 1, acc[m][0][1], acc[m][1][1], sg_lo1, su_lo1);
      store_one(r1, col_lo0, acc[m][0][2], acc[m][1][2], sg_lo0, su_lo0);
      store_one(r1, col_lo0 + 1, acc[m][0][3], acc[m][1][3], sg_lo1, su_lo1);
      store_one(r0, col_hi0, acc[m][0][4], acc[m][1][4], sg_hi0, su_hi0);
      store_one(r0, col_hi0 + 1, acc[m][0][5], acc[m][1][5], sg_hi1, su_hi1);
      store_one(r1, col_hi0, acc[m][0][6], acc[m][1][6], sg_hi0, su_hi0);
      store_one(r1, col_hi0 + 1, acc[m][0][7], acc[m][1][7], sg_hi1, su_hi1);
    }
  } else {
#pragma unroll
    for (int bn = 0; bn < 2; ++bn) {
      const int col_lo0 = n0 + wn * 32 + bn * 16 + 2 * t4_lane;
      const int col_hi0 = col_lo0 + 8;
      const float sg_lo0 = segment_scale(p.seg, col_lo0);
      const float sg_lo1 = segment_scale(p.seg, col_lo0 + 1);
      const float sg_hi0 = segment_scale(p.seg, col_hi0);
      const float sg_hi1 = segment_scale(p.seg, col_hi0 + 1);
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const int r0 = m0 + wm + m * 16 + g_lane;
        const int r1 = r0 + 8;
        store_one(r0, col_lo0, acc[m][bn][0], 0.0f, sg_lo0, 1.0f);
        store_one(r0, col_lo0 + 1, acc[m][bn][1], 0.0f, sg_lo1, 1.0f);
        store_one(r1, col_lo0, acc[m][bn][2], 0.0f, sg_lo0, 1.0f);
        store_one(r1, col_lo0 + 1, acc[m][bn][3], 0.0f, sg_lo1, 1.0f);
        store_one(r0, col_hi0, acc[m][bn][4], 0.0f, sg_hi0, 1.0f);
        store_one(r0, col_hi0 + 1, acc[m][bn][5], 0.0f, sg_hi1, 1.0f);
        store_one(r1, col_hi0, acc[m][bn][6], 0.0f, sg_hi0, 1.0f);
        store_one(r1, col_hi0 + 1, acc[m][bn][7], 0.0f, sg_hi1, 1.0f);
      }
    }
  }
#else
  (void)p;
  (void)x_fp4;
  (void)x_sc;
  (void)m_pad;
#endif
}

// Pre-quantize activation matrix X [m, k] (bf16) once into step-major NVFP4 codes
// [steps][2][m_pad][4] (u32) + packed ue4m3 scales [steps][m_pad] (u32).
// Step-major layout lets every warp load a0/a1/a2/a3 in 4 single 128-byte coalesced L1/L2
// transactions with zero branches and zero out-of-bounds checks (rows >= m are zero-filled).
TS_GLOBAL void TS_LAUNCH_BOUNDS(256)
nvfp4_quant_x_kernel(const uint16_t* x, int ldx, int m, int m_pad, int steps, uint32_t* x_fp4, uint32_t* x_sc) {
#if TS_BLOCKS_FP4_MMA
  const int tid = static_cast<int>(ts_block_x() * 256 + ts_thread_x());
  const int blk = tid & 3;
  const int rs = tid >> 2;
  const int st = rs / m_pad;
  const int r = rs - st * m_pad;

  uint8_t sc_b = 0u;
  uint32_t q0 = 0u, q1 = 0u;
  if (st < steps && r < m) {
    const uint16_t* xp = x + static_cast<size_t>(r) * ldx + st * 64 + blk * 16;
    const dev::u32x4 v0 = *reinterpret_cast<const dev::u32x4*>(xp);
    const dev::u32x4 v1 = *reinterpret_cast<const dev::u32x4*>(xp + 8);
    float f0[8], f1[8];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      f0[2 * i] = __uint_as_float(v0[i] << 16);
      f0[2 * i + 1] = __uint_as_float(v0[i] & 0xffff0000u);
      f1[2 * i] = __uint_as_float(v1[i] << 16);
      f1[2 * i + 1] = __uint_as_float(v1[i] & 0xffff0000u);
      amax = fmaxf(amax, fmaxf(fabsf(f0[2 * i]), fabsf(f0[2 * i + 1])));
      amax = fmaxf(amax, fmaxf(fabsf(f1[2 * i]), fabsf(f1[2 * i + 1])));
    }
    sc_b = amax > 0.0f ? cvt_f32_to_ue4m3(amax * (1.0f / 6.0f)) : 0u;
    const float sc_q = ue4m3_to_f32(sc_b);
    const float inv_sc = sc_q > 0.0f ? __frcp_rn(sc_q) : 0.0f;
    q0 = cvt_f32x8_to_e2m1x8(f0, inv_sc);
    q1 = cvt_f32x8_to_e2m1x8(f1, inv_sc);
  }
  if (st < steps) {
    const int h = blk >> 1;
    const int w4 = (blk & 1) * 2;
    uint32_t* dst = x_fp4 + ((static_cast<size_t>(st) * 2 + h) * m_pad + r) * 4 + w4;
    dst[0] = q0;
    dst[1] = q1;
  }

  const int base_lane = (static_cast<int>(ts_thread_x()) & 31) & ~3;
  const uint32_t s0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_b), base_lane + 0);
  const uint32_t s1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_b), base_lane + 1);
  const uint32_t s2 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_b), base_lane + 2);
  const uint32_t s3 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_b), base_lane + 3);
  if (st < steps && blk == 0) {
    x_sc[static_cast<size_t>(st) * m_pad + r] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
  }
#else
  (void)x;
  (void)ldx;
  (void)m;
  (void)m_pad;
  (void)steps;
  (void)x_fp4;
  (void)x_sc;
#endif
}

// Per-device fixed 48 MB scratch for pre-quantized activations (covers up to M=4096, K=17408; CUDA-graph safe).
// Split into two 24 MB halves (slots 0 and 1) for small-batch decode/verify caching and ping-pong fused epilogues.
struct Fp4QuantScratch {
  static constexpr size_t kCapBytes = 48u * 1024u * 1024u;
  static constexpr size_t kHalfBytes = 24u * 1024u * 1024u;
  struct Slot {
    const void* x_ptr = nullptr;
    int m = 0;
    int k = 0;
    int ld = 0;
  };
  uint8_t* ptr = nullptr;
  Slot cached[2];
};

Fp4QuantScratch* get_fp4_quant_scratch_ctx(backend::Stream& s) {
  (void)s;
  static std::mutex mu;
  static Fp4QuantScratch slots[16];
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return nullptr;
  if (slots[dev].ptr) return &slots[dev];
  std::lock_guard<std::mutex> lock(mu);
  if (!slots[dev].ptr) {
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    const cudaError_t ex_err = cudaThreadExchangeStreamCaptureMode(&mode);
    if (ex_err != cudaSuccess) {
      TS_LOG_WARN("get_fp4_quant_scratch_ctx: cudaThreadExchangeStreamCaptureMode enter failed: %s",
                  cudaGetErrorString(ex_err));
    }
    void* p = nullptr;
    const cudaError_t alloc_err = cudaMalloc(&p, Fp4QuantScratch::kCapBytes);
    if (alloc_err == cudaSuccess) {
      slots[dev].ptr = static_cast<uint8_t*>(p);
    } else {
      TS_LOG_WARN("get_fp4_quant_scratch_ctx: cudaMalloc(%zu) failed: %s",
                  Fp4QuantScratch::kCapBytes, cudaGetErrorString(alloc_err));
    }
    if (ex_err == cudaSuccess) {
      const cudaError_t res_err = cudaThreadExchangeStreamCaptureMode(&mode);
      if (res_err != cudaSuccess) {
        TS_LOG_WARN("get_fp4_quant_scratch_ctx: cudaThreadExchangeStreamCaptureMode restore failed: %s",
                    cudaGetErrorString(res_err));
      }
    }
  }
  return slots[dev].ptr ? &slots[dev] : nullptr;
}

// Small-batch (m <= 64) fused SwiGLU FP4 MMA kernel: zero shared memory and zero syncs in K-loop!
// 1 T16 band (16 output cols) per CTA with WARPS independent warps splitting K; pre-quantized X
// streams from L2 and T16 B codes stream in 128-byte coalesced warp transactions.
// When out_fp4 != nullptr, quantizes SwiGLU output directly into FP4 scratch for down_proj (skips BF16 y write!).
template <gemm_detail::Epi EPI, bool YF32, int MTILES, int WARPS = 4>
TS_GLOBAL void TS_LAUNCH_BOUNDS(WARPS * 32)
fp4_mma_small_kernel(GemmParams p, const uint32_t* x_fp4, const uint32_t* x_sc, uint32_t* out_fp4, uint32_t* out_sc) {
#if TS_BLOCKS_FP4_MMA
  constexpr int kBM = 16 * MTILES;
  constexpr int kNOut = 16;
  constexpr int kBK = 64;

  TS_SHARED float red_g[WARPS - 1][kBM][kNOut];
  TS_SHARED float red_u[WARPS - 1][kBM][kNOut];

  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_lane = lane >> 2;
  const int t4_lane = lane & 3;

  const int m0 = static_cast<int>(p.m_first ? ts_block_x() : ts_block_y()) * kBM;
  const int n0 = static_cast<int>(p.m_first ? ts_block_y() : ts_block_x()) * kNOut;
  const int b_band = n0 >> 4;
  const int b_live = b_band < (p.n >> 4) ? b_band : 0;
  const int steps = p.k / kBK;

  const uint8_t* bg_c = p.codes + static_cast<size_t>(b_live) * 8 * p.k;
  const uint8_t* bg_s = p.scales + static_cast<size_t>(b_live) * p.k;
  const uint8_t* bu_c = p.codes_up + static_cast<size_t>(b_live) * 8 * p.k;
  const uint8_t* bu_s = p.scales_up + static_cast<size_t>(b_live) * p.k;
  const int m_pad = (p.m + 15) & ~15;
  const int sc_off = m0 + g_lane + ((t4_lane & 1) ? 8 : 0);

  float acc_g[MTILES][8], acc_u[MTILES][8];
#pragma unroll
  for (int mt = 0; mt < MTILES; ++mt)
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      acc_g[mt][e] = 0.0f;
      acc_u[mt][e] = 0.0f;
    }

  if (warp < steps) {
    auto load_b = [&](int s_idx, uint32_t& gl0, uint32_t& gh0, uint32_t& gl1, uint32_t& gh1, uint32_t& sgl,
                      uint32_t& sgh, uint32_t& ul0, uint32_t& uh0, uint32_t& ul1, uint32_t& uh1, uint32_t& sul,
                      uint32_t& suh) {
      const uint32_t* bgc = reinterpret_cast<const uint32_t*>(bg_c + static_cast<size_t>(s_idx) * 512);
      const uint32_t* bgs = reinterpret_cast<const uint32_t*>(bg_s + static_cast<size_t>(s_idx) * 64);
      const uint32_t* buc = reinterpret_cast<const uint32_t*>(bu_c + static_cast<size_t>(s_idx) * 512);
      const uint32_t* bus = reinterpret_cast<const uint32_t*>(bu_s + static_cast<size_t>(s_idx) * 64);
      gl0 = __ldcs(bgc + lane);
      gh0 = __ldcs(bgc + 32 + lane);
      gl1 = __ldcs(bgc + 64 + lane);
      gh1 = __ldcs(bgc + 96 + lane);
      sgl = __ldcs(bgs + g_lane);
      sgh = __ldcs(bgs + 8 + g_lane);
      ul0 = __ldcs(buc + lane);
      uh0 = __ldcs(buc + 32 + lane);
      ul1 = __ldcs(buc + 64 + lane);
      uh1 = __ldcs(buc + 96 + lane);
      sul = __ldcs(bus + g_lane);
      suh = __ldcs(bus + 8 + g_lane);
    };

    uint32_t bg_lo0, bg_hi0, bg_lo1, bg_hi1, sfg_lo, sfg_hi;
    uint32_t bu_lo0, bu_hi0, bu_lo1, bu_hi1, sfu_lo, sfu_hi;
    load_b(warp, bg_lo0, bg_hi0, bg_lo1, bg_hi1, sfg_lo, sfg_hi, bu_lo0, bu_hi0, bu_lo1, bu_hi1, sfu_lo, sfu_hi);

    for (int st = warp; st < steps; st += WARPS) {
      uint32_t n_gl0, n_gh0, n_gl1, n_gh1, n_sgl, n_sgh;
      uint32_t n_ul0, n_uh0, n_ul1, n_uh1, n_sul, n_suh;
      if (st + WARPS < steps) {
        load_b(st + WARPS, n_gl0, n_gh0, n_gl1, n_gh1, n_sgl, n_sgh, n_ul0, n_uh0, n_ul1, n_uh1, n_sul, n_suh);
      }

      const uint32_t* x0_base = x_fp4 + (static_cast<size_t>(st) * 2 * m_pad + m0) * 4;
      const uint32_t* x1_base = x0_base + static_cast<size_t>(m_pad) * 4;
      const uint32_t* xs_base = x_sc + static_cast<size_t>(st) * m_pad + sc_off;
#pragma unroll
      for (int mt = 0; mt < MTILES; ++mt) {
        const uint32_t a0 = x0_base[mt * 64 + lane];
        const uint32_t a1 = x0_base[mt * 64 + 32 + lane];
        const uint32_t a2 = x1_base[mt * 64 + lane];
        const uint32_t a3 = x1_base[mt * 64 + 32 + lane];
        const uint32_t sfa = xs_base[mt * 16];
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
            : "+f"(acc_g[mt][0]), "+f"(acc_g[mt][1]), "+f"(acc_g[mt][2]), "+f"(acc_g[mt][3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bg_lo0), "r"(bg_lo1), "r"(sfa), "r"(sfg_lo));
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
            : "+f"(acc_g[mt][4]), "+f"(acc_g[mt][5]), "+f"(acc_g[mt][6]), "+f"(acc_g[mt][7])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bg_hi0), "r"(bg_hi1), "r"(sfa), "r"(sfg_hi));
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
            : "+f"(acc_u[mt][0]), "+f"(acc_u[mt][1]), "+f"(acc_u[mt][2]), "+f"(acc_u[mt][3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bu_lo0), "r"(bu_lo1), "r"(sfa), "r"(sfu_lo));
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
            : "+f"(acc_u[mt][4]), "+f"(acc_u[mt][5]), "+f"(acc_u[mt][6]), "+f"(acc_u[mt][7])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bu_hi0), "r"(bu_hi1), "r"(sfa), "r"(sfu_hi));
      }

      bg_lo0 = n_gl0; bg_hi0 = n_gh0; bg_lo1 = n_gl1; bg_hi1 = n_gh1; sfg_lo = n_sgl; sfg_hi = n_sgh;
      bu_lo0 = n_ul0; bu_hi0 = n_uh0; bu_lo1 = n_ul1; bu_hi1 = n_uh1; sfu_lo = n_sul; sfu_hi = n_suh;
    }
  }

  const int c_lo = 2 * t4_lane;
  const int c_hi = c_lo + 8;
  if (warp > 0) {
#pragma unroll
    for (int mt = 0; mt < MTILES; ++mt) {
      const int r0 = mt * 16 + g_lane;
      const int r1 = r0 + 8;
      red_g[warp - 1][r0][c_lo] = acc_g[mt][0];
      red_g[warp - 1][r0][c_lo + 1] = acc_g[mt][1];
      red_g[warp - 1][r1][c_lo] = acc_g[mt][2];
      red_g[warp - 1][r1][c_lo + 1] = acc_g[mt][3];
      red_g[warp - 1][r0][c_hi] = acc_g[mt][4];
      red_g[warp - 1][r0][c_hi + 1] = acc_g[mt][5];
      red_g[warp - 1][r1][c_hi] = acc_g[mt][6];
      red_g[warp - 1][r1][c_hi + 1] = acc_g[mt][7];

      red_u[warp - 1][r0][c_lo] = acc_u[mt][0];
      red_u[warp - 1][r0][c_lo + 1] = acc_u[mt][1];
      red_u[warp - 1][r1][c_lo] = acc_u[mt][2];
      red_u[warp - 1][r1][c_lo + 1] = acc_u[mt][3];
      red_u[warp - 1][r0][c_hi] = acc_u[mt][4];
      red_u[warp - 1][r0][c_hi + 1] = acc_u[mt][5];
      red_u[warp - 1][r1][c_hi] = acc_u[mt][6];
      red_u[warp - 1][r1][c_hi + 1] = acc_u[mt][7];
    }
  }
  ts_barrier();
  if (warp != 0) return;

  auto calc_glu = [](float vg, float vu, float sg, float su) -> float {
    const float g = vg * sg;
    const float u = vu * su;
    return (g / (1.0f + expf(-g))) * u;
  };
  auto store_glu = [&](int row, int col, float out_v) {
    if (row >= p.m || col >= p.n) return;
    const size_t yoff = static_cast<size_t>(row) * p.ldy + col;
    if constexpr (YF32) {
      reinterpret_cast<float*>(p.y)[yoff] = out_v;
    } else {
      reinterpret_cast<uint16_t*>(p.y)[yoff] = ts_bit_cast<uint16_t>(__float2bfloat16_rn(out_v));
    }
  };
  const int base_lane = g_lane * 4;
  const int out_st = b_band >> 2;
  const int out_blk = b_band & 3;
  const int out_h = out_blk >> 1;
  const int out_w4 = (out_blk & 1) * 2;
  auto quant_row = [&](int row, float v0, float v1, float v4, float v5) {
    const bool live = (row < p.m);
    float am = live ? fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v4), fabsf(v5))) : 0.0f;
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    const uint8_t sc_b = (live && am > 0.0f) ? cvt_f32_to_ue4m3(am * (1.0f / 6.0f)) : 0u;
    const float sc_q = ue4m3_to_f32(sc_b);
    const float inv_sc = sc_q > 0.0f ? __frcp_rn(sc_q) : 0.0f;
    const uint32_t blo = live ? cvt_f32x2_to_e2m1x2_u32(v0 * inv_sc, v1 * inv_sc) : 0u;
    const uint32_t bhi = live ? cvt_f32x2_to_e2m1x2_u32(v4 * inv_sc, v5 * inv_sc) : 0u;
    const uint32_t q0 = __shfl_sync(0xffffffffu, blo, base_lane + 0) |
                        (__shfl_sync(0xffffffffu, blo, base_lane + 1) << 8) |
                        (__shfl_sync(0xffffffffu, blo, base_lane + 2) << 16) |
                        (__shfl_sync(0xffffffffu, blo, base_lane + 3) << 24);
    const uint32_t q1 = __shfl_sync(0xffffffffu, bhi, base_lane + 0) |
                        (__shfl_sync(0xffffffffu, bhi, base_lane + 1) << 8) |
                        (__shfl_sync(0xffffffffu, bhi, base_lane + 2) << 16) |
                        (__shfl_sync(0xffffffffu, bhi, base_lane + 3) << 24);
    if (t4_lane == 0 && row < m_pad) {
      uint32_t* dst = out_fp4 + ((static_cast<size_t>(out_st) * 2 + out_h) * m_pad + row) * 4 + out_w4;
      dst[0] = q0;
      dst[1] = q1;
      reinterpret_cast<uint8_t*>(out_sc)[(static_cast<size_t>(out_st) * m_pad + row) * 4 + out_blk] = sc_b;
    }
  };

  const int col_lo = n0 + c_lo;
  const int col_hi = n0 + c_hi;
  const float sg_lo0 = segment_scale(p.seg, col_lo), sg_lo1 = segment_scale(p.seg, col_lo + 1);
  const float sg_hi0 = segment_scale(p.seg, col_hi), sg_hi1 = segment_scale(p.seg, col_hi + 1);
  const float su_lo0 = segment_scale(p.seg_up, col_lo), su_lo1 = segment_scale(p.seg_up, col_lo + 1);
  const float su_hi0 = segment_scale(p.seg_up, col_hi), su_hi1 = segment_scale(p.seg_up, col_hi + 1);
#pragma unroll
  for (int mt = 0; mt < MTILES; ++mt) {
    const int r0 = mt * 16 + g_lane;
    const int r1 = r0 + 8;
#pragma unroll
    for (int w = 0; w < WARPS - 1; ++w) {
      acc_g[mt][0] += red_g[w][r0][c_lo];     acc_u[mt][0] += red_u[w][r0][c_lo];
      acc_g[mt][1] += red_g[w][r0][c_lo + 1]; acc_u[mt][1] += red_u[w][r0][c_lo + 1];
      acc_g[mt][2] += red_g[w][r1][c_lo];     acc_u[mt][2] += red_u[w][r1][c_lo];
      acc_g[mt][3] += red_g[w][r1][c_lo + 1]; acc_u[mt][3] += red_u[w][r1][c_lo + 1];
      acc_g[mt][4] += red_g[w][r0][c_hi];     acc_u[mt][4] += red_u[w][r0][c_hi];
      acc_g[mt][5] += red_g[w][r0][c_hi + 1]; acc_u[mt][5] += red_u[w][r0][c_hi + 1];
      acc_g[mt][6] += red_g[w][r1][c_hi];     acc_u[mt][6] += red_u[w][r1][c_hi];
      acc_g[mt][7] += red_g[w][r1][c_hi + 1]; acc_u[mt][7] += red_u[w][r1][c_hi + 1];
    }
    const float y00 = calc_glu(acc_g[mt][0], acc_u[mt][0], sg_lo0, su_lo0);
    const float y01 = calc_glu(acc_g[mt][1], acc_u[mt][1], sg_lo1, su_lo1);
    const float y10 = calc_glu(acc_g[mt][2], acc_u[mt][2], sg_lo0, su_lo0);
    const float y11 = calc_glu(acc_g[mt][3], acc_u[mt][3], sg_lo1, su_lo1);
    const float y04 = calc_glu(acc_g[mt][4], acc_u[mt][4], sg_hi0, su_hi0);
    const float y05 = calc_glu(acc_g[mt][5], acc_u[mt][5], sg_hi1, su_hi1);
    const float y14 = calc_glu(acc_g[mt][6], acc_u[mt][6], sg_hi0, su_hi0);
    const float y15 = calc_glu(acc_g[mt][7], acc_u[mt][7], sg_hi1, su_hi1);
    if (out_fp4) {
      quant_row(m0 + r0, y00, y01, y04, y05);
      quant_row(m0 + r1, y10, y11, y14, y15);
    } else {
      store_glu(m0 + r0, col_lo,     y00);
      store_glu(m0 + r0, col_lo + 1, y01);
      store_glu(m0 + r1, col_lo,     y10);
      store_glu(m0 + r1, col_lo + 1, y11);
      store_glu(m0 + r0, col_hi,     y04);
      store_glu(m0 + r0, col_hi + 1, y05);
      store_glu(m0 + r1, col_hi,     y14);
      store_glu(m0 + r1, col_hi + 1, y15);
    }
  }
#else
  (void)p;
  (void)x_fp4;
  (void)x_sc;
  (void)out_fp4;
  (void)out_sc;
#endif
}

// Small-batch (m <= 64) linear/residual FP4 MMA kernel: zero shared memory and zero syncs in K-loop!
template <gemm_detail::Epi EPI, bool YF32, int MTILES, int WARPS = 4, int NBANDS = 1>
TS_GLOBAL void TS_LAUNCH_BOUNDS(WARPS * 32)
fp4_mma_small_linear_kernel(GemmParams p, const uint32_t* x_fp4, const uint32_t* x_sc,
                            uint32_t* out_fp4 = nullptr, uint32_t* out_sc = nullptr) {
#if TS_BLOCKS_FP4_MMA
  constexpr bool kRes = (EPI == gemm_detail::Epi::kResidual);
  constexpr bool kSqRelu = (EPI == gemm_detail::Epi::kSqRelu);
  constexpr int kBM = 16 * MTILES;
  constexpr int kNOut = 16 * NBANDS;
  constexpr int kBK = 64;

  TS_SHARED float red[WARPS - 1][NBANDS][kBM][16];

  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_lane = lane >> 2;
  const int t4_lane = lane & 3;

  const int m0 = static_cast<int>(p.m_first ? ts_block_x() : ts_block_y()) * kBM;
  const int n0 = static_cast<int>(p.m_first ? ts_block_y() : ts_block_x()) * kNOut;
  const int b_band0 = n0 >> 4;
  const int steps = p.k / kBK;

  const uint8_t* bc_base[NBANDS];
  const uint8_t* bs_base[NBANDS];
#pragma unroll
  for (int nb = 0; nb < NBANDS; ++nb) {
    const int b_live = (b_band0 + nb) < (p.n >> 4) ? (b_band0 + nb) : 0;
    bc_base[nb] = p.codes + static_cast<size_t>(b_live) * 8 * p.k;
    bs_base[nb] = p.scales + static_cast<size_t>(b_live) * p.k;
  }
  const int m_pad = (p.m + 15) & ~15;
  const int sc_off = m0 + g_lane + ((t4_lane & 1) ? 8 : 0);

  float acc[NBANDS][MTILES][8];
#pragma unroll
  for (int nb = 0; nb < NBANDS; ++nb)
#pragma unroll
    for (int mt = 0; mt < MTILES; ++mt)
#pragma unroll
      for (int e = 0; e < 8; ++e) acc[nb][mt][e] = 0.0f;

  if (warp < steps) {
    auto load_b = [&](int s_idx, uint32_t bl0[NBANDS], uint32_t bh0[NBANDS], uint32_t bl1[NBANDS], uint32_t bh1[NBANDS],
                      uint32_t sfl[NBANDS], uint32_t sfh[NBANDS]) {
#pragma unroll
      for (int nb = 0; nb < NBANDS; ++nb) {
        const uint32_t* bc = reinterpret_cast<const uint32_t*>(bc_base[nb] + static_cast<size_t>(s_idx) * 512);
        const uint32_t* bs = reinterpret_cast<const uint32_t*>(bs_base[nb] + static_cast<size_t>(s_idx) * 64);
        bl0[nb] = __ldcs(bc + lane);
        bh0[nb] = __ldcs(bc + 32 + lane);
        bl1[nb] = __ldcs(bc + 64 + lane);
        bh1[nb] = __ldcs(bc + 96 + lane);
        sfl[nb] = __ldcs(bs + g_lane);
        sfh[nb] = __ldcs(bs + 8 + g_lane);
      }
    };

    uint32_t b_lo0[NBANDS], b_hi0[NBANDS], b_lo1[NBANDS], b_hi1[NBANDS], sfb_lo[NBANDS], sfb_hi[NBANDS];
    load_b(warp, b_lo0, b_hi0, b_lo1, b_hi1, sfb_lo, sfb_hi);

    for (int st = warp; st < steps; st += WARPS) {
      uint32_t n_bl0[NBANDS], n_bh0[NBANDS], n_bl1[NBANDS], n_bh1[NBANDS], n_sfl[NBANDS], n_sfh[NBANDS];
      if (st + WARPS < steps) {
        load_b(st + WARPS, n_bl0, n_bh0, n_bl1, n_bh1, n_sfl, n_sfh);
      }

      const uint32_t* x0_base = x_fp4 + (static_cast<size_t>(st) * 2 * m_pad + m0) * 4;
      const uint32_t* x1_base = x0_base + static_cast<size_t>(m_pad) * 4;
      const uint32_t* xs_base = x_sc + static_cast<size_t>(st) * m_pad + sc_off;
#pragma unroll
      for (int mt = 0; mt < MTILES; ++mt) {
        const uint32_t a0 = x0_base[mt * 64 + lane];
        const uint32_t a1 = x0_base[mt * 64 + 32 + lane];
        const uint32_t a2 = x1_base[mt * 64 + lane];
        const uint32_t a3 = x1_base[mt * 64 + 32 + lane];
        const uint32_t sfa = xs_base[mt * 16];
#pragma unroll
        for (int nb = 0; nb < NBANDS; ++nb) {
          asm volatile(
              "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
              "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
              "%10, {0, 0}, %11, {0, 0};\n"
              : "+f"(acc[nb][mt][0]), "+f"(acc[nb][mt][1]), "+f"(acc[nb][mt][2]), "+f"(acc[nb][mt][3])
              : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b_lo0[nb]), "r"(b_lo1[nb]), "r"(sfa), "r"(sfb_lo[nb]));
          asm volatile(
              "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
              "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
              "%10, {0, 0}, %11, {0, 0};\n"
              : "+f"(acc[nb][mt][4]), "+f"(acc[nb][mt][5]), "+f"(acc[nb][mt][6]), "+f"(acc[nb][mt][7])
              : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b_hi0[nb]), "r"(b_hi1[nb]), "r"(sfa), "r"(sfb_hi[nb]));
        }
      }

#pragma unroll
      for (int nb = 0; nb < NBANDS; ++nb) {
        b_lo0[nb] = n_bl0[nb]; b_hi0[nb] = n_bh0[nb]; b_lo1[nb] = n_bl1[nb]; b_hi1[nb] = n_bh1[nb];
        sfb_lo[nb] = n_sfl[nb]; sfb_hi[nb] = n_sfh[nb];
      }
    }
  }

  const int c_lo = 2 * t4_lane;
  const int c_hi = c_lo + 8;
  if (warp > 0) {
#pragma unroll
    for (int nb = 0; nb < NBANDS; ++nb) {
#pragma unroll
      for (int mt = 0; mt < MTILES; ++mt) {
        const int r0 = mt * 16 + g_lane;
        const int r1 = r0 + 8;
        red[warp - 1][nb][r0][c_lo] = acc[nb][mt][0];
        red[warp - 1][nb][r0][c_lo + 1] = acc[nb][mt][1];
        red[warp - 1][nb][r1][c_lo] = acc[nb][mt][2];
        red[warp - 1][nb][r1][c_lo + 1] = acc[nb][mt][3];
        red[warp - 1][nb][r0][c_hi] = acc[nb][mt][4];
        red[warp - 1][nb][r0][c_hi + 1] = acc[nb][mt][5];
        red[warp - 1][nb][r1][c_hi] = acc[nb][mt][6];
        red[warp - 1][nb][r1][c_hi + 1] = acc[nb][mt][7];
      }
    }
  }
  ts_barrier();
  if (warp != 0) return;

  auto store_one = [&](int row, int col, float v, float sg) {
    if (row >= p.m || col >= p.n) return;
    float out_v = v * sg;
    if constexpr (kRes) {
      const size_t roff = static_cast<size_t>(row) * p.ld_residual + col;
      if constexpr (YF32) {
        out_v += reinterpret_cast<const float*>(p.residual)[roff];
      } else {
        out_v += __uint_as_float(static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(p.residual)[roff]) << 16);
      }
    } else if constexpr (kSqRelu) {
      out_v = apply_sq_relu_clamp(out_v, p.sq_relu_clamp);
    }
    const size_t yoff = static_cast<size_t>(row) * p.ldy + col;
    if constexpr (YF32) {
      reinterpret_cast<float*>(p.y)[yoff] = out_v;
    } else {
      reinterpret_cast<uint16_t*>(p.y)[yoff] = ts_bit_cast<uint16_t>(__float2bfloat16_rn(out_v));
    }
  };

  const int base_lane = g_lane * 4;
  const int out_st = b_band0 >> 2;
  const int out_blk = b_band0 & 3;
  const int out_h = out_blk >> 1;
  const int out_w4 = (out_blk & 1) * 2;
  auto quant_row = [&](int row, float v0, float v1, float v4, float v5) {
    const bool live = (row < p.m);
    float am = live ? fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v4), fabsf(v5))) : 0.0f;
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    const uint8_t sc_b = (live && am > 0.0f) ? cvt_f32_to_ue4m3(am * (1.0f / 6.0f)) : 0u;
    const float sc_q = ue4m3_to_f32(sc_b);
    const float inv_sc = sc_q > 0.0f ? __frcp_rn(sc_q) : 0.0f;
    const uint32_t blo = live ? cvt_f32x2_to_e2m1x2_u32(v0 * inv_sc, v1 * inv_sc) : 0u;
    const uint32_t bhi = live ? cvt_f32x2_to_e2m1x2_u32(v4 * inv_sc, v5 * inv_sc) : 0u;
    const uint32_t q0 = __shfl_sync(0xffffffffu, blo, base_lane + 0) |
                        (__shfl_sync(0xffffffffu, blo, base_lane + 1) << 8) |
                        (__shfl_sync(0xffffffffu, blo, base_lane + 2) << 16) |
                        (__shfl_sync(0xffffffffu, blo, base_lane + 3) << 24);
    const uint32_t q1 = __shfl_sync(0xffffffffu, bhi, base_lane + 0) |
                        (__shfl_sync(0xffffffffu, bhi, base_lane + 1) << 8) |
                        (__shfl_sync(0xffffffffu, bhi, base_lane + 2) << 16) |
                        (__shfl_sync(0xffffffffu, bhi, base_lane + 3) << 24);
    if (t4_lane == 0 && row < m_pad) {
      uint32_t* dst = out_fp4 + ((static_cast<size_t>(out_st) * 2 + out_h) * m_pad + row) * 4 + out_w4;
      dst[0] = q0;
      dst[1] = q1;
      reinterpret_cast<uint8_t*>(out_sc)[(static_cast<size_t>(out_st) * m_pad + row) * 4 + out_blk] = sc_b;
    }
  };

#pragma unroll
  for (int nb = 0; nb < NBANDS; ++nb) {
    const int col_lo = n0 + nb * 16 + c_lo;
    const int col_hi = n0 + nb * 16 + c_hi;
    const float sg_lo0 = segment_scale(p.seg, col_lo);
    const float sg_lo1 = segment_scale(p.seg, col_lo + 1);
    const float sg_hi0 = segment_scale(p.seg, col_hi);
    const float sg_hi1 = segment_scale(p.seg, col_hi + 1);
#pragma unroll
    for (int mt = 0; mt < MTILES; ++mt) {
      const int r0 = mt * 16 + g_lane;
      const int r1 = r0 + 8;
#pragma unroll
      for (int w = 0; w < WARPS - 1; ++w) {
        acc[nb][mt][0] += red[w][nb][r0][c_lo];
        acc[nb][mt][1] += red[w][nb][r0][c_lo + 1];
        acc[nb][mt][2] += red[w][nb][r1][c_lo];
        acc[nb][mt][3] += red[w][nb][r1][c_lo + 1];
        acc[nb][mt][4] += red[w][nb][r0][c_hi];
        acc[nb][mt][5] += red[w][nb][r0][c_hi + 1];
        acc[nb][mt][6] += red[w][nb][r1][c_hi];
        acc[nb][mt][7] += red[w][nb][r1][c_hi + 1];
      }
      if constexpr (kSqRelu && NBANDS == 1) {
        if (out_fp4) {
          const float y00 = apply_sq_relu_clamp(acc[0][mt][0] * sg_lo0, p.sq_relu_clamp);
          const float y01 = apply_sq_relu_clamp(acc[0][mt][1] * sg_lo1, p.sq_relu_clamp);
          const float y10 = apply_sq_relu_clamp(acc[0][mt][2] * sg_lo0, p.sq_relu_clamp);
          const float y11 = apply_sq_relu_clamp(acc[0][mt][3] * sg_lo1, p.sq_relu_clamp);
          const float y04 = apply_sq_relu_clamp(acc[0][mt][4] * sg_hi0, p.sq_relu_clamp);
          const float y05 = apply_sq_relu_clamp(acc[0][mt][5] * sg_hi1, p.sq_relu_clamp);
          const float y14 = apply_sq_relu_clamp(acc[0][mt][6] * sg_hi0, p.sq_relu_clamp);
          const float y15 = apply_sq_relu_clamp(acc[0][mt][7] * sg_hi1, p.sq_relu_clamp);
          quant_row(m0 + r0, y00, y01, y04, y05);
          quant_row(m0 + r1, y10, y11, y14, y15);
          continue;
        }
      }
      store_one(m0 + r0, col_lo, acc[nb][mt][0], sg_lo0);
      store_one(m0 + r0, col_lo + 1, acc[nb][mt][1], sg_lo1);
      store_one(m0 + r1, col_lo, acc[nb][mt][2], sg_lo0);
      store_one(m0 + r1, col_lo + 1, acc[nb][mt][3], sg_lo1);
      store_one(m0 + r0, col_hi, acc[nb][mt][4], sg_hi0);
      store_one(m0 + r0, col_hi + 1, acc[nb][mt][5], sg_hi1);
      store_one(m0 + r1, col_hi, acc[nb][mt][6], sg_hi0);
      store_one(m0 + r1, col_hi + 1, acc[nb][mt][7], sg_hi1);
    }
  }
#else
  (void)p;
  (void)x_fp4;
  (void)x_sc;
  (void)out_fp4;
  (void)out_sc;
#endif
}

template <gemm_detail::Epi EPI>
Status launch_fp4_mma_epi(backend::Stream& s, const GemmParams& p, dim3 grid, int small_mtiles,
                          const uint32_t* x_fp4, const uint32_t* x_sc, uint32_t* out_fp4, uint32_t* out_sc,
                          int m_pad) {
  // Each warp steps by kBK=64, so K>=3072 divisible by 512 (8 * kBK) splits evenly across 8 warps on high-SM parts;
  // on 48-SM sm_121 (GB10), keep 4 warps (1.5 KB smem) for K=3072 to preserve occupancy.
  const char* arch = device_arch(s);
  const bool is_sm121 = (arch && std::strncmp(arch, "sm_121", 6) == 0);
  const bool w8 = (p.k >= 4096) || (!is_sm121 && p.k >= 3072 && (p.k % 512) == 0);
  if (small_mtiles == 1) {
    if constexpr (EPI == gemm_detail::Epi::kSwiglu) {
      if (w8) {
        if (p.y_type == dev::DType::kF32)
          return TS_LAUNCH((fp4_mma_small_kernel<EPI, true, 1, 8>), grid, dim3(256), 0, s, p, x_fp4, x_sc, out_fp4, out_sc);
        return TS_LAUNCH((fp4_mma_small_kernel<EPI, false, 1, 8>), grid, dim3(256), 0, s, p, x_fp4, x_sc, out_fp4, out_sc);
      }
      if (p.y_type == dev::DType::kF32)
        return TS_LAUNCH((fp4_mma_small_kernel<EPI, true, 1, 4>), grid, dim3(128), 0, s, p, x_fp4, x_sc, out_fp4, out_sc);
      return TS_LAUNCH((fp4_mma_small_kernel<EPI, false, 1, 4>), grid, dim3(128), 0, s, p, x_fp4, x_sc, out_fp4, out_sc);
    } else if (w8) {
      if (p.y_type == dev::DType::kF32)
        return TS_LAUNCH((fp4_mma_small_linear_kernel<EPI, true, 1, 8>), grid, dim3(256), 0, s, p, x_fp4, x_sc, out_fp4, out_sc);
      return TS_LAUNCH((fp4_mma_small_linear_kernel<EPI, false, 1, 8>), grid, dim3(256), 0, s, p, x_fp4, x_sc, out_fp4, out_sc);
    } else {
      if (p.y_type == dev::DType::kF32)
        return TS_LAUNCH((fp4_mma_small_linear_kernel<EPI, true, 1, 4>), grid, dim3(128), 0, s, p, x_fp4, x_sc, out_fp4, out_sc);
      return TS_LAUNCH((fp4_mma_small_linear_kernel<EPI, false, 1, 4>), grid, dim3(128), 0, s, p, x_fp4, x_sc, out_fp4, out_sc);
    }
  }
  if (small_mtiles == 2) {
    if constexpr (EPI == gemm_detail::Epi::kSwiglu) {
      if (w8) {
        if (p.y_type == dev::DType::kF32)
          return TS_LAUNCH((fp4_mma_small_kernel<EPI, true, 2, 8>), grid, dim3(256), 0, s, p, x_fp4, x_sc, out_fp4, out_sc);
        return TS_LAUNCH((fp4_mma_small_kernel<EPI, false, 2, 8>), grid, dim3(256), 0, s, p, x_fp4, x_sc, out_fp4, out_sc);
      }
      if (p.y_type == dev::DType::kF32)
        return TS_LAUNCH((fp4_mma_small_kernel<EPI, true, 2, 4>), grid, dim3(128), 0, s, p, x_fp4, x_sc, out_fp4, out_sc);
      return TS_LAUNCH((fp4_mma_small_kernel<EPI, false, 2, 4>), grid, dim3(128), 0, s, p, x_fp4, x_sc, out_fp4, out_sc);
    } else if (w8) {
      if (p.y_type == dev::DType::kF32)
        return TS_LAUNCH((fp4_mma_small_linear_kernel<EPI, true, 2, 8, 1>), grid, dim3(256), 0, s, p, x_fp4, x_sc, out_fp4, out_sc);
      return TS_LAUNCH((fp4_mma_small_linear_kernel<EPI, false, 2, 8, 1>), grid, dim3(256), 0, s, p, x_fp4, x_sc, out_fp4, out_sc);
    } else {
      if (p.y_type == dev::DType::kF32)
        return TS_LAUNCH((fp4_mma_small_linear_kernel<EPI, true, 2, 4>), grid, dim3(128), 0, s, p, x_fp4, x_sc, out_fp4, out_sc);
      return TS_LAUNCH((fp4_mma_small_linear_kernel<EPI, false, 2, 4>), grid, dim3(128), 0, s, p, x_fp4, x_sc, out_fp4, out_sc);
    }
  }
  if (small_mtiles == 3) {
    if constexpr (EPI == gemm_detail::Epi::kSwiglu) {
      if (p.y_type == dev::DType::kF32)
        return TS_LAUNCH((fp4_mma_small_kernel<EPI, true, 3, 4>), grid, dim3(128), 0, s, p, x_fp4, x_sc, out_fp4, out_sc);
      return TS_LAUNCH((fp4_mma_small_kernel<EPI, false, 3, 4>), grid, dim3(128), 0, s, p, x_fp4, x_sc, out_fp4, out_sc);
    } else if (w8) {
      if (p.y_type == dev::DType::kF32)
        return TS_LAUNCH((fp4_mma_small_linear_kernel<EPI, true, 3, 8>), grid, dim3(256), 0, s, p, x_fp4, x_sc, out_fp4, out_sc);
      return TS_LAUNCH((fp4_mma_small_linear_kernel<EPI, false, 3, 8>), grid, dim3(256), 0, s, p, x_fp4, x_sc, out_fp4, out_sc);
    } else {
      if (p.y_type == dev::DType::kF32)
        return TS_LAUNCH((fp4_mma_small_linear_kernel<EPI, true, 3, 4>), grid, dim3(128), 0, s, p, x_fp4, x_sc, out_fp4, out_sc);
      return TS_LAUNCH((fp4_mma_small_linear_kernel<EPI, false, 3, 4>), grid, dim3(128), 0, s, p, x_fp4, x_sc, out_fp4, out_sc);
    }
  }
  if (p.y_type == dev::DType::kF32)
    return TS_LAUNCH((fp4_mma_gemm_kernel<EPI, true>), grid, dim3(256), 0, s, p, x_fp4, x_sc, m_pad);
  return TS_LAUNCH((fp4_mma_gemm_kernel<EPI, false>), grid, dim3(256), 0, s, p, x_fp4, x_sc, m_pad);
}

Status launch_fp4_mma_custom(backend::Stream& s, const GemmParams& p) {
  Fp4QuantScratch* qctx = get_fp4_quant_scratch_ctx(s);
  uint8_t* scratch = qctx ? qctx->ptr : nullptr;
  const int steps = p.k / 64;
  const int m_pad = (p.m + 15) & ~15;
  const size_t fp4_bytes = ((static_cast<size_t>(m_pad) * steps * 32 + 255) & ~size_t(255));
  const size_t sc_bytes = static_cast<size_t>(m_pad) * steps * 4;
  if (!scratch || fp4_bytes + sc_bytes > Fp4QuantScratch::kCapBytes) {
    return invalid_argument("nvfp4: pre-quant scratch exceeded (%zu bytes)", fp4_bytes + sc_bytes);
  }
  int hit_slot = -1;
  if (fp4_bytes + sc_bytes <= Fp4QuantScratch::kHalfBytes) {
    for (int sl = 0; sl < 2; ++sl) {
      const auto& c = qctx->cached[sl];
      if (c.x_ptr == p.x && c.m == p.m && c.k == p.k && c.ld == p.ldx) {
        hit_slot = sl;
        break;
      }
    }
  }

  int input_slot = 0;
  uint32_t* d_fp4 = nullptr;
  uint32_t* d_sc = nullptr;
  if (hit_slot >= 0) {
    input_slot = hit_slot;
    uint8_t* base = scratch + (hit_slot == 1 ? Fp4QuantScratch::kHalfBytes : 0u);
    d_fp4 = reinterpret_cast<uint32_t*>(base);
    d_sc = reinterpret_cast<uint32_t*>(base + fp4_bytes);
    qctx->cached[hit_slot] = {};
  } else {
    input_slot = 0;
    d_fp4 = reinterpret_cast<uint32_t*>(scratch);
    d_sc = reinterpret_cast<uint32_t*>(scratch + fp4_bytes);
    const int qthreads = m_pad * steps * 4;
    TS_RETURN_IF_ERROR(TS_LAUNCH(nvfp4_quant_x_kernel, dim3(backend::div_up(qthreads, 256)), dim3(256), 0, s, p.x,
                                 p.ldx, p.m, m_pad, steps, d_fp4, d_sc));
    qctx->cached[0] = {};
    if (fp4_bytes + sc_bytes > Fp4QuantScratch::kHalfBytes) {
      qctx->cached[1] = {};
    }
  }
  for (int sl = 0; sl < 2; ++sl) {
    if (qctx->cached[sl].x_ptr == p.y) qctx->cached[sl] = {};
  }

  const int small_mtiles = (p.m <= 16 ? 1 : (p.m <= 32 ? 2 : (p.m <= 48 ? 3 : (p.m <= 64 ? 2 : 0))));
  const int gm = backend::div_up(p.m, small_mtiles ? (16 * small_mtiles) : 128);
  const int gn = backend::div_up(p.n, small_mtiles ? 16 : (p.glu ? 64 : 128));
  const dim3 grid(p.m_first ? gm : gn, p.m_first ? gn : gm);

  uint32_t* out_fp4 = nullptr;
  uint32_t* out_sc = nullptr;
  if ((p.glu || p.sq_relu_clamp > 0.0f) && small_mtiles > 0 && p.next_codes && (p.n % 64) == 0 &&
      p.y_type == dev::DType::kBF16) {
    const int out_steps = p.n / 64;
    const size_t out_fp4_bytes = ((static_cast<size_t>(m_pad) * out_steps * 32 + 255) & ~size_t(255));
    const size_t out_sc_bytes = static_cast<size_t>(m_pad) * out_steps * 4;
    if (fp4_bytes + sc_bytes <= Fp4QuantScratch::kHalfBytes &&
        out_fp4_bytes + out_sc_bytes <= Fp4QuantScratch::kHalfBytes) {
      const int out_slot = 1 - input_slot;
      uint8_t* out_base = scratch + (out_slot == 1 ? Fp4QuantScratch::kHalfBytes : 0u);
      out_fp4 = reinterpret_cast<uint32_t*>(out_base);
      out_sc = reinterpret_cast<uint32_t*>(out_base + out_fp4_bytes);
      qctx->cached[out_slot] = {p.y, p.m, p.n, p.ldy};
    }
  }

  if (p.glu) return launch_fp4_mma_epi<gemm_detail::Epi::kSwiglu>(s, p, grid, small_mtiles, d_fp4, d_sc, out_fp4, out_sc, m_pad);
  if (p.residual) return launch_fp4_mma_epi<gemm_detail::Epi::kResidual>(s, p, grid, small_mtiles, d_fp4, d_sc, nullptr, nullptr, m_pad);
  if (p.sq_relu_clamp > 0.0f) return launch_fp4_mma_epi<gemm_detail::Epi::kSqRelu>(s, p, grid, small_mtiles, d_fp4, d_sc, out_fp4, out_sc, m_pad);
  return launch_fp4_mma_epi<gemm_detail::Epi::kNone>(s, p, grid, small_mtiles, d_fp4, d_sc, nullptr, nullptr, m_pad);
}

#if defined(TS_HAVE_CUBLASLT)
TS_GLOBAL void TS_LAUNCH_BOUNDS(256)
nvfp4_quant_x_lt_kernel(const uint16_t* x, int ldx, int m, int m_pad, int m_pad128, int kb_n, int k_tiles, uint2* x_fp4,
                        uint8_t* x_sc_swz) {
#if TS_BLOCKS_FP4_MMA
  const size_t idx = static_cast<size_t>(ts_block_x()) * 256u + ts_thread_x();
  const int r = static_cast<int>(idx / static_cast<size_t>(kb_n));
  if (r >= m_pad128) return;
  const int kb = static_cast<int>(idx - static_cast<size_t>(r) * static_cast<size_t>(kb_n));
  const size_t swz_off =
      ((static_cast<size_t>(r >> 7) * static_cast<size_t>(k_tiles) + static_cast<size_t>(kb >> 2)) << 9) +
      static_cast<size_t>((r & 31) << 4) + static_cast<size_t>(((r & 127) >> 5) << 2) + static_cast<size_t>(kb & 3);
  if (r >= m) {
    if (r < m_pad) {
      x_fp4[static_cast<size_t>(r) * static_cast<size_t>(kb_n) + static_cast<size_t>(kb)] = make_uint2(0u, 0u);
    }
    x_sc_swz[swz_off] = 0u;
    return;
  }
  const uint16_t* xp = x + static_cast<size_t>(r) * static_cast<size_t>(ldx) + static_cast<size_t>(kb) * 16u;
  const dev::u32x4 v0 = *reinterpret_cast<const dev::u32x4*>(xp);
  const dev::u32x4 v1 = *reinterpret_cast<const dev::u32x4*>(xp + 8);
  float f[16];
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    f[2 * i] = __uint_as_float(v0[i] << 16);
    f[2 * i + 1] = __uint_as_float(v0[i] & 0xffff0000u);
    f[8 + 2 * i] = __uint_as_float(v1[i] << 16);
    f[8 + 2 * i + 1] = __uint_as_float(v1[i] & 0xffff0000u);
    amax = fmaxf(amax, fmaxf(fabsf(f[2 * i]), fabsf(f[2 * i + 1])));
    amax = fmaxf(amax, fmaxf(fabsf(f[8 + 2 * i]), fabsf(f[8 + 2 * i + 1])));
  }
  const uint8_t sc_u8 = cvt_f32_to_ue4m3(amax * (1.0f / 6.0f));
  const float sc_q = ue4m3_to_f32(sc_u8);
  const float inv = sc_q > 0.0f ? (1.0f / sc_q) : 0.0f;
  const uint32_t q0 = cvt_f32x8_to_e2m1x8(&f[0], inv);
  const uint32_t q1 = cvt_f32x8_to_e2m1x8(&f[8], inv);
  x_fp4[static_cast<size_t>(r) * static_cast<size_t>(kb_n) + static_cast<size_t>(kb)] = make_uint2(q0, q1);
  x_sc_swz[swz_off] = sc_u8;
#else
  (void)x; (void)ldx; (void)m; (void)m_pad; (void)m_pad128; (void)kb_n; (void)k_tiles; (void)x_fp4; (void)x_sc_swz;
#endif
}

// Coalesced T16-band -> cuBLASLt row-major codes + 128x4 swizzled scales (1 band x 8 steps per CTA).
TS_GLOBAL void TS_LAUNCH_BOUNDS(256)
nvfp4_detile_w_lt_kernel(const uint8_t* codes, const uint8_t* scales, int steps, uint4* w_fp4, uint32_t* w_sc_swz) {
  TS_SHARED uint4 smem[16][17];
  const int band = static_cast<int>(ts_block_x());
  const int step0 = static_cast<int>(ts_block_y()) * 8;
  const int tid = static_cast<int>(ts_thread_x());

  const int s_rel = tid >> 5;       // 0..7
  const int h_r = tid & 31;
  const int half = h_r >> 4;        // 0..1
  const int r_in = h_r & 15;        // 0..15
  const int st = step0 + s_rel;
  if (st < steps) {
    const size_t src_idx = ((static_cast<size_t>(band) * steps + st) * 2u + half) * 16u + r_in;
    smem[r_in][s_rel * 2 + half] = __ldcs(reinterpret_cast<const uint4*>(codes) + src_idx);
    if (half == 0) {
      const int row = band * 16 + r_in;
      const uint32_t sc4 =
          __ldcs(reinterpret_cast<const uint32_t*>(scales) + (static_cast<size_t>(band) * steps + st) * 16u + r_in);
      const size_t swz_u32 =
          ((static_cast<size_t>(row >> 7) * static_cast<size_t>(steps) + static_cast<size_t>(st)) << 7) +
          static_cast<size_t>((row & 31) << 2) + static_cast<size_t>((row & 127) >> 5);
      w_sc_swz[swz_u32] = sc4;
    }
  }
  ts_barrier();

  const int r_out = tid >> 4;       // 0..15
  const int c_out = tid & 15;       // 0..15
  const int st_out = step0 + (c_out >> 1);
  if (st_out < steps) {
    const int row = band * 16 + r_out;
    w_fp4[static_cast<size_t>(row) * static_cast<size_t>(steps * 2) + static_cast<size_t>(st_out * 2 + (c_out & 1))] =
        smem[r_out][c_out];
  }
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256)
nvfp4_swiglu_quant_bf16_kernel(const uint16_t* gate, uint16_t* y, int m, int m_pad, int m_pad128, int n, int ldy,
                               int kb_n, int k_tiles, bool uniform_g, bool uniform_u, bool skip_y_bf16, Segments seg_g,
                               Segments seg_u, uint2* out_fp4, uint8_t* out_sc_swz) {
#if TS_BLOCKS_FP4_MMA
  const size_t idx = static_cast<size_t>(ts_block_x()) * 256u + ts_thread_x();
  const int r = static_cast<int>(idx / static_cast<size_t>(kb_n));
  if (r >= m_pad128) return;
  const int kb = static_cast<int>(idx - static_cast<size_t>(r) * static_cast<size_t>(kb_n));
  const size_t swz_off =
      ((static_cast<size_t>(r >> 7) * static_cast<size_t>(k_tiles) + static_cast<size_t>(kb >> 2)) << 9) +
      static_cast<size_t>((r & 31) << 4) + static_cast<size_t>(((r & 127) >> 5) << 2) + static_cast<size_t>(kb & 3);
  uint8_t sc_u8 = 0u;
  if (r < m) {
    const int c = kb * 16;
    const uint16_t* gp = gate + static_cast<size_t>(r) * n + c;
    uint16_t* yp = y + static_cast<size_t>(r) * ldy + c;
    const dev::u32x4 g0 = *reinterpret_cast<const dev::u32x4*>(gp);
    const dev::u32x4 g1 = *reinterpret_cast<const dev::u32x4*>(gp + 8);
    const dev::u32x4 u0 = *reinterpret_cast<const dev::u32x4*>(yp);
    const dev::u32x4 u1 = *reinterpret_cast<const dev::u32x4*>(yp + 8);
    float f[16];
    float amax = 0.0f;
    dev::u32x4 o0, o1;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float gv0 = __uint_as_float(g0[i] << 16) * (uniform_g ? 1.0f : segment_scale(seg_g, c + 2 * i));
      const float gv1 = __uint_as_float(g0[i] & 0xffff0000u) * (uniform_g ? 1.0f : segment_scale(seg_g, c + 2 * i + 1));
      const float uv0 = __uint_as_float(u0[i] << 16) * (uniform_u ? 1.0f : segment_scale(seg_u, c + 2 * i));
      const float uv1 = __uint_as_float(u0[i] & 0xffff0000u) * (uniform_u ? 1.0f : segment_scale(seg_u, c + 2 * i + 1));
      const float y0 = dev::silu(gv0) * uv0;
      const float y1 = dev::silu(gv1) * uv1;
      f[2 * i] = y0;
      f[2 * i + 1] = y1;
      amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
      if (!skip_y_bf16) {
        o0[i] = static_cast<uint32_t>(ts_bit_cast<uint16_t>(__float2bfloat16_rn(y0))) |
                (static_cast<uint32_t>(ts_bit_cast<uint16_t>(__float2bfloat16_rn(y1))) << 16);
      }

      const float gv2 = __uint_as_float(g1[i] << 16) * (uniform_g ? 1.0f : segment_scale(seg_g, c + 8 + 2 * i));
      const float gv3 = __uint_as_float(g1[i] & 0xffff0000u) * (uniform_g ? 1.0f : segment_scale(seg_g, c + 8 + 2 * i + 1));
      const float uv2 = __uint_as_float(u1[i] << 16) * (uniform_u ? 1.0f : segment_scale(seg_u, c + 8 + 2 * i));
      const float uv3 = __uint_as_float(u1[i] & 0xffff0000u) * (uniform_u ? 1.0f : segment_scale(seg_u, c + 8 + 2 * i + 1));
      const float y2 = dev::silu(gv2) * uv2;
      const float y3 = dev::silu(gv3) * uv3;
      f[8 + 2 * i] = y2;
      f[8 + 2 * i + 1] = y3;
      amax = fmaxf(amax, fmaxf(fabsf(y2), fabsf(y3)));
      if (!skip_y_bf16) {
        o1[i] = static_cast<uint32_t>(ts_bit_cast<uint16_t>(__float2bfloat16_rn(y2))) |
                (static_cast<uint32_t>(ts_bit_cast<uint16_t>(__float2bfloat16_rn(y3))) << 16);
      }
    }
    if (!skip_y_bf16) {
      *reinterpret_cast<dev::u32x4*>(yp) = o0;
      *reinterpret_cast<dev::u32x4*>(yp + 8) = o1;
    }
    sc_u8 = cvt_f32_to_ue4m3(amax * (1.0f / 6.0f));
    const float sc_q = ue4m3_to_f32(sc_u8);
    const float inv = sc_q > 0.0f ? (1.0f / sc_q) : 0.0f;
    const uint32_t q0 = cvt_f32x8_to_e2m1x8(&f[0], inv);
    const uint32_t q1 = cvt_f32x8_to_e2m1x8(&f[8], inv);
    out_fp4[static_cast<size_t>(r) * static_cast<size_t>(kb_n) + static_cast<size_t>(kb)] = make_uint2(q0, q1);
  } else if (r < m_pad) {
    out_fp4[static_cast<size_t>(r) * static_cast<size_t>(kb_n) + static_cast<size_t>(kb)] = make_uint2(0u, 0u);
  }
  // Pack 4 adjacent scale bytes (kb & 3 == 0..3) into a single aligned uint32_t store!
  const int base_lane = (static_cast<int>(ts_thread_x()) & 31) & ~3;
  const uint32_t s0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_u8), base_lane + 0);
  const uint32_t s1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_u8), base_lane + 1);
  const uint32_t s2 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_u8), base_lane + 2);
  const uint32_t s3 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_u8), base_lane + 3);
  if ((kb & 3) == 0) {
    *reinterpret_cast<uint32_t*>(out_sc_swz + swz_off) = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
  }
#else
  (void)gate; (void)y; (void)m; (void)m_pad; (void)m_pad128; (void)n; (void)ldy; (void)kb_n; (void)k_tiles;
  (void)uniform_g; (void)uniform_u; (void)skip_y_bf16; (void)seg_g; (void)seg_u; (void)out_fp4; (void)out_sc_swz;
#endif
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256)
nvfp4_swiglu_bf16_kernel(const uint16_t* gate, uint16_t* y, int m, int n, int ldy, bool uniform_g, bool uniform_u,
                         Segments seg_g, Segments seg_u) {
  const size_t idx = static_cast<size_t>(ts_block_x()) * 256u + ts_thread_x();
  const int n8 = n >> 3;
  const int r = static_cast<int>(idx / static_cast<size_t>(n8));
  if (r >= m) return;
  const int c = static_cast<int>(idx - static_cast<size_t>(r) * static_cast<size_t>(n8)) * 8;
  const dev::u32x4 gv = *reinterpret_cast<const dev::u32x4*>(gate + static_cast<size_t>(r) * n + c);
  const dev::u32x4 uv = *reinterpret_cast<const dev::u32x4*>(y + static_cast<size_t>(r) * ldy + c);
  dev::u32x4 ov;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float g0 = __uint_as_float(gv[i] << 16) * (uniform_g ? 1.0f : segment_scale(seg_g, c + 2 * i));
    const float g1 = __uint_as_float(gv[i] & 0xffff0000u) * (uniform_g ? 1.0f : segment_scale(seg_g, c + 2 * i + 1));
    const float u0 = __uint_as_float(uv[i] << 16) * (uniform_u ? 1.0f : segment_scale(seg_u, c + 2 * i));
    const float u1 = __uint_as_float(uv[i] & 0xffff0000u) * (uniform_u ? 1.0f : segment_scale(seg_u, c + 2 * i + 1));
    const uint16_t b0 = ts_bit_cast<uint16_t>(__float2bfloat16_rn(dev::silu(g0) * u0));
    const uint16_t b1 = ts_bit_cast<uint16_t>(__float2bfloat16_rn(dev::silu(g1) * u1));
    ov[i] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
  }
  *reinterpret_cast<dev::u32x4*>(y + static_cast<size_t>(r) * ldy + c) = ov;
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256)
nvfp4_sq_relu_clamp_bf16_kernel(uint16_t* y, int m, int n, int ldy, float clamp) {
  const size_t idx = static_cast<size_t>(ts_block_x()) * 256u + ts_thread_x();
  const int n8 = n >> 3;
  const int r = static_cast<int>(idx / static_cast<size_t>(n8));
  if (r >= m) return;
  const int c = static_cast<int>(idx - static_cast<size_t>(r) * static_cast<size_t>(n8)) * 8;
  uint16_t* yp = y + static_cast<size_t>(r) * ldy + c;
  const dev::u32x4 yv = *reinterpret_cast<const dev::u32x4*>(yp);
  dev::u32x4 ov;
  const float inv_c = 1.0f / clamp;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float v0 = __uint_as_float(yv[i] << 16);
    float v1 = __uint_as_float(yv[i] & 0xffff0000u);
    if (v0 <= 0.0f) {
      v0 = 0.0f;
    } else {
      const float t = clamp * tanhf(v0 * inv_c);
      v0 = t * t;
    }
    if (v1 <= 0.0f) {
      v1 = 0.0f;
    } else {
      const float t = clamp * tanhf(v1 * inv_c);
      v1 = t * t;
    }
    const uint16_t b0 = ts_bit_cast<uint16_t>(__float2bfloat16_rn(v0));
    const uint16_t b1 = ts_bit_cast<uint16_t>(__float2bfloat16_rn(v1));
    ov[i] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
  }
  *reinterpret_cast<dev::u32x4*>(yp) = ov;
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256)
nvfp4_sq_relu_clamp_quant_bf16_kernel(uint16_t* y, int m, int m_pad, int m_pad128, int ldy, int kb_n, int k_tiles,
                                      float clamp, bool uniform, bool skip_y_bf16, Segments seg, uint2* out_fp4,
                                      uint8_t* out_sc_swz) {
#if TS_BLOCKS_FP4_MMA
  const size_t idx = static_cast<size_t>(ts_block_x()) * 256u + ts_thread_x();
  const int r = static_cast<int>(idx / static_cast<size_t>(kb_n));
  if (r >= m_pad128) return;
  const int kb = static_cast<int>(idx - static_cast<size_t>(r) * static_cast<size_t>(kb_n));
  const size_t swz_off =
      ((static_cast<size_t>(r >> 7) * static_cast<size_t>(k_tiles) + static_cast<size_t>(kb >> 2)) << 9) +
      static_cast<size_t>((r & 31) << 4) + static_cast<size_t>(((r & 127) >> 5) << 2) + static_cast<size_t>(kb & 3);
  uint8_t sc_u8 = 0u;
  if (r < m) {
    const int c = kb * 16;
    uint16_t* yp = y + static_cast<size_t>(r) * static_cast<size_t>(ldy) + c;
    const dev::u32x4 y0 = *reinterpret_cast<const dev::u32x4*>(yp);
    const dev::u32x4 y1 = *reinterpret_cast<const dev::u32x4*>(yp + 8);
    const float inv_c = 1.0f / clamp;
    auto act = [&](float v) -> float {
      if (v <= 0.0f) return 0.0f;
      const float t = clamp * tanhf(v * inv_c);
      return t * t;
    };
    float f[16];
    float amax = 0.0f;
    dev::u32x4 o0, o1;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float v0 = act(__uint_as_float(y0[i] << 16) * (uniform ? 1.0f : segment_scale(seg, c + 2 * i)));
      const float v1 = act(__uint_as_float(y0[i] & 0xffff0000u) * (uniform ? 1.0f : segment_scale(seg, c + 2 * i + 1)));
      f[2 * i] = v0;
      f[2 * i + 1] = v1;
      amax = fmaxf(amax, fmaxf(v0, v1));
      if (!skip_y_bf16) {
        o0[i] = static_cast<uint32_t>(ts_bit_cast<uint16_t>(__float2bfloat16_rn(v0))) |
                (static_cast<uint32_t>(ts_bit_cast<uint16_t>(__float2bfloat16_rn(v1))) << 16);
      }

      const float v2 = act(__uint_as_float(y1[i] << 16) * (uniform ? 1.0f : segment_scale(seg, c + 8 + 2 * i)));
      const float v3 = act(__uint_as_float(y1[i] & 0xffff0000u) * (uniform ? 1.0f : segment_scale(seg, c + 8 + 2 * i + 1)));
      f[8 + 2 * i] = v2;
      f[8 + 2 * i + 1] = v3;
      amax = fmaxf(amax, fmaxf(v2, v3));
      if (!skip_y_bf16) {
        o1[i] = static_cast<uint32_t>(ts_bit_cast<uint16_t>(__float2bfloat16_rn(v2))) |
                (static_cast<uint32_t>(ts_bit_cast<uint16_t>(__float2bfloat16_rn(v3))) << 16);
      }
    }
    if (!skip_y_bf16) {
      *reinterpret_cast<dev::u32x4*>(yp) = o0;
      *reinterpret_cast<dev::u32x4*>(yp + 8) = o1;
    }
    sc_u8 = cvt_f32_to_ue4m3(amax * (1.0f / 6.0f));
    const float sc_q = ue4m3_to_f32(sc_u8);
    const float inv = sc_q > 0.0f ? (1.0f / sc_q) : 0.0f;
    const uint32_t q0 = cvt_f32x8_to_e2m1x8(&f[0], inv);
    const uint32_t q1 = cvt_f32x8_to_e2m1x8(&f[8], inv);
    out_fp4[static_cast<size_t>(r) * static_cast<size_t>(kb_n) + static_cast<size_t>(kb)] = make_uint2(q0, q1);
  } else if (r < m_pad) {
    out_fp4[static_cast<size_t>(r) * static_cast<size_t>(kb_n) + static_cast<size_t>(kb)] = make_uint2(0u, 0u);
  }
  // Pack 4 adjacent scale bytes (kb & 3 == 0..3) into a single aligned uint32_t store!
  const int base_lane = (static_cast<int>(ts_thread_x()) & 31) & ~3;
  const uint32_t s0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_u8), base_lane + 0);
  const uint32_t s1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_u8), base_lane + 1);
  const uint32_t s2 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_u8), base_lane + 2);
  const uint32_t s3 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_u8), base_lane + 3);
  if ((kb & 3) == 0) {
    *reinterpret_cast<uint32_t*>(out_sc_swz + swz_off) = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
  }
#else
  (void)y; (void)m; (void)m_pad; (void)m_pad128; (void)ldy; (void)kb_n; (void)k_tiles;
  (void)clamp; (void)uniform; (void)skip_y_bf16; (void)seg; (void)out_fp4; (void)out_sc_swz;
#endif
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256)
nvfp4_apply_seg_bf16_kernel(uint16_t* y, const uint16_t* residual, int m, int n, int ldy, int ld_res, Segments seg,
                            float sq_relu_clamp) {
  const size_t idx = static_cast<size_t>(ts_block_x()) * 256u + ts_thread_x();
  const int n8 = n >> 3;
  const int r = static_cast<int>(idx / static_cast<size_t>(n8));
  if (r >= m) return;
  const int c = static_cast<int>(idx - static_cast<size_t>(r) * static_cast<size_t>(n8)) * 8;
  const dev::u32x4 yv = *reinterpret_cast<const dev::u32x4*>(y + static_cast<size_t>(r) * ldy + c);
  dev::u32x4 rv{0, 0, 0, 0};
  if (residual) rv = *reinterpret_cast<const dev::u32x4*>(residual + static_cast<size_t>(r) * ld_res + c);
  dev::u32x4 ov;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float v0 = __uint_as_float(yv[i] << 16) * segment_scale(seg, c + 2 * i);
    float v1 = __uint_as_float(yv[i] & 0xffff0000u) * segment_scale(seg, c + 2 * i + 1);
    if (residual) {
      v0 += __uint_as_float(rv[i] << 16);
      v1 += __uint_as_float(rv[i] & 0xffff0000u);
    } else if (sq_relu_clamp > 0.0f) {
      if (v0 <= 0.0f) {
        v0 = 0.0f;
      } else {
        const float t = sq_relu_clamp * tanhf(v0 / sq_relu_clamp);
        v0 = t * t;
      }
      if (v1 <= 0.0f) {
        v1 = 0.0f;
      } else {
        const float t = sq_relu_clamp * tanhf(v1 / sq_relu_clamp);
        v1 = t * t;
      }
    }
    const uint16_t b0 = ts_bit_cast<uint16_t>(__float2bfloat16_rn(v0));
    const uint16_t b1 = ts_bit_cast<uint16_t>(__float2bfloat16_rn(v1));
    ov[i] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
  }
  *reinterpret_cast<dev::u32x4*>(y + static_cast<size_t>(r) * ldy + c) = ov;
}

struct LtKey {
  int m, n, k, ldc, ldd;
  bool has_beta;
  bool operator==(const LtKey& o) const {
    return m == o.m && n == o.n && k == o.k && ldc == o.ldc && ldd == o.ldd && has_beta == o.has_beta;
  }
};

struct LtKeyHash {
  size_t operator()(const LtKey& k) const {
    size_t h = static_cast<size_t>(k.m) * 1000003u ^ static_cast<size_t>(k.n);
    h = h * 1000003u ^ static_cast<size_t>(k.k);
    h = h * 1000003u ^ static_cast<size_t>(k.ldc);
    h = h * 1000003u ^ static_cast<size_t>(k.ldd);
    return h * 2u + (k.has_beta ? 1u : 0u);
  }
};

struct CublasLtFp4Ctx {
  static constexpr size_t kWsBytes = 32u * 1024u * 1024u;
  static constexpr size_t kScratchBytes = 496u * 1024u * 1024u;
  static constexpr size_t kXRegionBytes = 96u * 1024u * 1024u;
  static constexpr size_t kWRegionBytes = 56u * 1024u * 1024u;
  cublasLtHandle_t handle = nullptr;
  uint8_t* ws = nullptr;
  uint8_t* scratch = nullptr;
  cudaStream_t detile_stream = nullptr;
  cudaEvent_t ev_start = nullptr;
  cudaEvent_t ev_up_ready = nullptr;
  const void* cached_x_ptr = nullptr;
  int cached_x_m = 0;
  int cached_x_k = 0;
  int cached_x_ld = 0;
  const uint8_t* cached_w_codes = nullptr;
  int cached_w_n = 0;
  int cached_w_k = 0;
  int cached_w_slot = 0;
  bool detile_a_pending = false;
  bool init_failed = false;
  std::mutex algo_mu;
  std::unordered_map<LtKey, cublasLtMatmulAlgo_t, LtKeyHash> algos;
};

CublasLtFp4Ctx* get_cublaslt_fp4_ctx() {
  static std::mutex mu;
  static CublasLtFp4Ctx slots[16];
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return nullptr;
  CublasLtFp4Ctx& ctx = slots[dev];
  if (ctx.handle) return &ctx;
  if (ctx.init_failed) return nullptr;
  std::lock_guard<std::mutex> lock(mu);
  if (!ctx.handle && !ctx.init_failed) {
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    const cudaError_t ex_err = cudaThreadExchangeStreamCaptureMode(&mode);
    if (ex_err != cudaSuccess) {
      TS_LOG_WARN("get_cublaslt_fp4_ctx: cudaThreadExchangeStreamCaptureMode enter failed: %s",
                  cudaGetErrorString(ex_err));
    }
    void* p_ws = nullptr;
    void* p_sc = nullptr;
    cublasLtHandle_t h = nullptr;
    if (cublasLtCreate(&h) == CUBLAS_STATUS_SUCCESS &&
        cudaMalloc(&p_ws, CublasLtFp4Ctx::kWsBytes) == cudaSuccess &&
        cudaMalloc(&p_sc, CublasLtFp4Ctx::kScratchBytes) == cudaSuccess) {
      ctx.ws = static_cast<uint8_t*>(p_ws);
      ctx.scratch = static_cast<uint8_t*>(p_sc);
      const cudaError_t s_err = cudaStreamCreateWithFlags(&ctx.detile_stream, cudaStreamNonBlocking);
      if (s_err != cudaSuccess) {
        TS_LOG_WARN("get_cublaslt_fp4_ctx: cudaStreamCreateWithFlags failed: %s", cudaGetErrorString(s_err));
        ctx.detile_stream = nullptr;
      }
      const cudaError_t e1_err = cudaEventCreateWithFlags(&ctx.ev_start, cudaEventDisableTiming);
      if (e1_err != cudaSuccess) {
        TS_LOG_WARN("get_cublaslt_fp4_ctx: cudaEventCreateWithFlags(ev_start) failed: %s", cudaGetErrorString(e1_err));
        ctx.ev_start = nullptr;
      }
      const cudaError_t e2_err = cudaEventCreateWithFlags(&ctx.ev_up_ready, cudaEventDisableTiming);
      if (e2_err != cudaSuccess) {
        TS_LOG_WARN("get_cublaslt_fp4_ctx: cudaEventCreateWithFlags(ev_up_ready) failed: %s", cudaGetErrorString(e2_err));
        ctx.ev_up_ready = nullptr;
      }
      ctx.handle = h;
    } else {
      if (p_ws) {
        const cudaError_t f_err = cudaFree(p_ws);
        if (f_err != cudaSuccess) TS_LOG_WARN("get_cublaslt_fp4_ctx: cudaFree(ws) failed: %s", cudaGetErrorString(f_err));
      }
      if (p_sc) {
        const cudaError_t f_err = cudaFree(p_sc);
        if (f_err != cudaSuccess) TS_LOG_WARN("get_cublaslt_fp4_ctx: cudaFree(scratch) failed: %s", cudaGetErrorString(f_err));
      }
      if (h) {
        const cublasStatus_t d_err = cublasLtDestroy(h);
        if (d_err != CUBLAS_STATUS_SUCCESS) TS_LOG_WARN("get_cublaslt_fp4_ctx: cublasLtDestroy failed (%d)", static_cast<int>(d_err));
      }
      ctx.init_failed = true;
    }
    if (ex_err == cudaSuccess) {
      const cudaError_t res_err = cudaThreadExchangeStreamCaptureMode(&mode);
      if (res_err != cudaSuccess) {
        TS_LOG_WARN("get_cublaslt_fp4_ctx: cudaThreadExchangeStreamCaptureMode restore failed: %s",
                    cudaGetErrorString(res_err));
      }
    }
  }
  return ctx.handle ? &ctx : nullptr;
}

bool run_cublaslt_fp4_one(CublasLtFp4Ctx& ctx, cudaStream_t stream, int m, int n, int k, float alpha, float beta,
                          const void* dA, const void* dASc, const void* dB, const void* dBSc, const void* dC, int ldc,
                          void* dD, int ldd) {
  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr, layD = nullptr;
  bool ok = false;
  do {
    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) break;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulMatrixScale_t scMode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) != CUBLAS_STATUS_SUCCESS) break;
    if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) != CUBLAS_STATUS_SUCCESS) break;
    if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scMode, sizeof(scMode)) != CUBLAS_STATUS_SUCCESS) break;
    if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scMode, sizeof(scMode)) != CUBLAS_STATUS_SUCCESS) break;
    if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dASc, sizeof(dASc)) != CUBLAS_STATUS_SUCCESS) break;
    if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dBSc, sizeof(dBSc)) != CUBLAS_STATUS_SUCCESS) break;

    if (cublasLtMatrixLayoutCreate(&layA, CUDA_R_4F_E2M1, k, n, k) != CUBLAS_STATUS_SUCCESS) break;
    if (cublasLtMatrixLayoutCreate(&layB, CUDA_R_4F_E2M1, k, m, k) != CUBLAS_STATUS_SUCCESS) break;
    if (cublasLtMatrixLayoutCreate(&layC, CUDA_R_16BF, n, m, ldc) != CUBLAS_STATUS_SUCCESS) break;
    if (cublasLtMatrixLayoutCreate(&layD, CUDA_R_16BF, n, m, ldd) != CUBLAS_STATUS_SUCCESS) break;

    const LtKey key{m, n, k, ldc, ldd, beta != 0.0f};
    cublasLtMatmulAlgo_t algo{};
    bool cached = false;
    {
      std::lock_guard<std::mutex> lock(ctx.algo_mu);
      auto it = ctx.algos.find(key);
      if (it != ctx.algos.end()) {
        algo = it->second;
        cached = true;
      }
    }
    if (!cached) {
      cublasLtMatmulPreference_t pref = nullptr;
      if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) break;
      size_t ws_sz = CublasLtFp4Ctx::kWsBytes;
      const cublasStatus_t pref_err =
          cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz));
      cublasLtMatmulHeuristicResult_t res{};
      int found = 0;
      const cublasStatus_t st =
          (pref_err == CUBLAS_STATUS_SUCCESS)
              ? cublasLtMatmulAlgoGetHeuristic(ctx.handle, desc, layA, layB, layC, layD, pref, 1, &res, &found)
              : pref_err;
      const cublasStatus_t d_err = cublasLtMatmulPreferenceDestroy(pref);
      if (d_err != CUBLAS_STATUS_SUCCESS) {
        TS_LOG_WARN("run_cublaslt_fp4_one: cublasLtMatmulPreferenceDestroy failed (%d)", static_cast<int>(d_err));
      }
      if (st != CUBLAS_STATUS_SUCCESS || found == 0) break;
      algo = res.algo;
      std::lock_guard<std::mutex> lock(ctx.algo_mu);
      ctx.algos[key] = algo;
    }

    if (cublasLtMatmul(ctx.handle, desc, &alpha, dA, layA, dB, layB, &beta, dC, layC, dD, layD, &algo, ctx.ws,
                       CublasLtFp4Ctx::kWsBytes, stream) != CUBLAS_STATUS_SUCCESS) {
      break;
    }
    ok = true;
  } while (false);

  if (layD) cublasLtMatrixLayoutDestroy(layD);
  if (layC) cublasLtMatrixLayoutDestroy(layC);
  if (layB) cublasLtMatrixLayoutDestroy(layB);
  if (layA) cublasLtMatrixLayoutDestroy(layA);
  if (desc) cublasLtMatmulDescDestroy(desc);
  return ok;
}

bool try_launch_fp4_cublaslt(backend::Stream& s, const GemmParams& p, Status* out_status) {
  const int n_lt = p.n & ~127;
  const int n_tail = p.n - n_lt;
  if (p.m < 512 || n_lt == 0 || n_tail != 0 || (p.k & 63) != 0 || (p.m < 768 && (p.k & 127) != 0) ||
      p.y_type != dev::DType::kBF16)
    return false;
  if (n_tail != 0 && (p.glu || p.sq_relu_clamp > 0.0f || (n_tail & 15) != 0 || (p.k & 127) != 0))
    return false;
  if (p.sq_relu_clamp > 0.0f &&
      (p.glu || p.residual != nullptr || (p.ldy & 7) != 0 || (reinterpret_cast<uintptr_t>(p.y) & 15u) != 0))
    return false;
  const int m_pad = (p.m + 15) & ~15;
  const bool pad_m = (m_pad != p.m);
  if (n_tail != 0 && !pad_m && ((p.ldy & 7) != 0 || (p.residual != nullptr && (p.ld_residual & 7) != 0)))
    return false;
  CublasLtFp4Ctx* ctx = get_cublaslt_fp4_ctx();
  if (!ctx) return false;

  const int steps = p.k / 64;
  const int kb_n = p.k / 16;
  const int m_pad128 = (p.m + 127) & ~127;
  auto align256 = [](size_t x) { return (x + 255u) & ~size_t(255u); };

  if (n_tail != 0) {
    Fp4QuantScratch* qctx = get_fp4_quant_scratch_ctx(s);
    const size_t t_fp4 = align256(static_cast<size_t>(m_pad) * static_cast<size_t>(steps) * 32u);
    const size_t t_sc = static_cast<size_t>(m_pad) * static_cast<size_t>(steps) * 4u;
    if (!qctx || !qctx->ptr || t_fp4 + t_sc > Fp4QuantScratch::kCapBytes) return false;
  }

  const size_t x_fp4_bytes = align256(static_cast<size_t>(m_pad) * static_cast<size_t>(p.k / 2));
  const size_t x_sc_bytes = align256(static_cast<size_t>(m_pad128) * static_cast<size_t>(kb_n));
  const size_t w_fp4_bytes = align256(static_cast<size_t>(n_lt) * static_cast<size_t>(p.k / 2));
  const size_t w_sc_bytes = align256(static_cast<size_t>(n_lt) * static_cast<size_t>(kb_n));
  const size_t gate_bytes = p.glu ? align256(static_cast<size_t>(m_pad) * static_cast<size_t>(n_lt) * 2u) : 0u;
  const size_t out_pad_bytes = pad_m ? align256(static_cast<size_t>(m_pad) * static_cast<size_t>(n_lt) * 2u) : 0u;
  constexpr size_t kGateOff = CublasLtFp4Ctx::kXRegionBytes + 2u * CublasLtFp4Ctx::kWRegionBytes;
  if (x_fp4_bytes + x_sc_bytes > CublasLtFp4Ctx::kXRegionBytes ||
      w_fp4_bytes + w_sc_bytes > CublasLtFp4Ctx::kWRegionBytes ||
      kGateOff + gate_bytes + out_pad_bytes > CublasLtFp4Ctx::kScratchBytes) {
    return false;
  }

  uint2* d_x_fp4 = reinterpret_cast<uint2*>(ctx->scratch);
  uint8_t* d_x_sc = ctx->scratch + x_fp4_bytes;
  uint4* d_w_fp4_a = reinterpret_cast<uint4*>(ctx->scratch + CublasLtFp4Ctx::kXRegionBytes);
  uint32_t* d_w_sc_a = reinterpret_cast<uint32_t*>(ctx->scratch + CublasLtFp4Ctx::kXRegionBytes + w_fp4_bytes);
  uint4* d_w_fp4_b = reinterpret_cast<uint4*>(ctx->scratch + CublasLtFp4Ctx::kXRegionBytes + CublasLtFp4Ctx::kWRegionBytes);
  uint32_t* d_w_sc_b =
      reinterpret_cast<uint32_t*>(ctx->scratch + CublasLtFp4Ctx::kXRegionBytes + CublasLtFp4Ctx::kWRegionBytes + w_fp4_bytes);
  uint16_t* d_gate = p.glu ? reinterpret_cast<uint16_t*>(ctx->scratch + kGateOff) : nullptr;
  uint16_t* d_out_pad = pad_m ? reinterpret_cast<uint16_t*>(ctx->scratch + kGateOff + gate_bytes) : nullptr;

  const bool hit_cache =
      !p.glu && (ctx->cached_x_ptr == p.x) && (ctx->cached_x_m == p.m) && (ctx->cached_x_k == p.k) && (ctx->cached_x_ld == p.ldx);
  ctx->cached_x_ptr = nullptr;
  const bool hit_w_cache =
      !p.glu && n_tail == 0 && (ctx->cached_w_codes == p.codes) && (ctx->cached_w_n == p.n) && (ctx->cached_w_k == p.k);
  const int cur_w_slot = hit_w_cache ? ctx->cached_w_slot : 0;
  ctx->cached_w_codes = nullptr;
  ctx->cached_w_slot = 0;
  uint4* cur_w_fp4 = (cur_w_slot == 0) ? d_w_fp4_a : d_w_fp4_b;
  uint32_t* cur_w_sc = (cur_w_slot == 0) ? d_w_sc_a : d_w_sc_b;

  const dim3 detile_grid(n_lt / 16, backend::div_up(steps, 8));
  cudaStream_t cu_stream = static_cast<cudaStream_t>(s.native_handle());
  const bool async_detile = (ctx->detile_stream && ctx->ev_start && ctx->ev_up_ready);

  auto check_cu = [&](cudaError_t err, const char* op) -> bool {
    if (err == cudaSuccess) return true;
    *out_status = device_error("nvfp4_cublaslt: %s failed: %s", op, cudaGetErrorString(err));
    return false;
  };
  auto copy_rows_2d = [&](void* dst, int dst_ld, const void* src, int src_ld, int rows, int cols,
                          const char* op) -> bool {
    if (dst_ld == cols && src_ld == cols) {
      return check_cu(
          cudaMemcpyAsync(dst, src, static_cast<size_t>(rows) * static_cast<size_t>(cols) * sizeof(uint16_t),
                          cudaMemcpyDeviceToDevice, cu_stream),
          op);
    }
    return check_cu(cudaMemcpy2DAsync(dst, static_cast<size_t>(dst_ld) * sizeof(uint16_t), src,
                                      static_cast<size_t>(src_ld) * sizeof(uint16_t),
                                      static_cast<size_t>(cols) * sizeof(uint16_t), static_cast<size_t>(rows),
                                      cudaMemcpyDeviceToDevice, cu_stream),
                    op);
  };
  auto launch_tail = [&]() -> bool {
    if (n_tail == 0) return true;
    GemmParams tp = p;
    tp.codes = p.codes + static_cast<size_t>(n_lt) * static_cast<size_t>(p.k / 2);
    tp.scales = p.scales + static_cast<size_t>(n_lt) * static_cast<size_t>(p.k / 16);
    tp.n = n_tail;
    tp.y = static_cast<uint16_t*>(p.y) + n_lt;
    tp.residual = p.residual ? static_cast<const uint16_t*>(p.residual) + n_lt : nullptr;
    tp.m_first = static_cast<int64_t>(tp.m) * 32 < static_cast<int64_t>(tp.n) * 9;
    for (int i = 0; i < kMaxScaleSegments; ++i) {
      tp.seg.end[i] = (p.seg.end[i] > n_lt) ? (p.seg.end[i] - n_lt) : 0;
    }
    tp.next_codes = nullptr;
    tp.next_scales = nullptr;
    tp.next_n = 0;
    tp.next_k = 0;
    *out_status = launch_fp4_mma_custom(s, tp);
    return out_status->is_ok();
  };

  if (ctx->detile_a_pending) {
    if (!check_cu(cudaStreamWaitEvent(cu_stream, ctx->ev_up_ready, 0), "cudaStreamWaitEvent(pending)")) return true;
    ctx->detile_a_pending = false;
  }

  Status st = Status::ok();
  if (!hit_cache && !hit_w_cache && async_detile) {
    // Run detile(codes) on detile_stream concurrently with quant_x_lt on cu_stream!
    if (!check_cu(cudaEventRecord(ctx->ev_start, cu_stream), "cudaEventRecord(ev_start)")) return true;
    if (!check_cu(cudaStreamWaitEvent(ctx->detile_stream, ctx->ev_start, 0), "cudaStreamWaitEvent(detile)")) return true;
    nvfp4_detile_w_lt_kernel<<<detile_grid, dim3(256), 0, ctx->detile_stream>>>(p.codes, p.scales, steps, d_w_fp4_a,
                                                                                d_w_sc_a);
    if (!check_cu(cudaGetLastError(), "nvfp4_detile_w_lt_kernel")) return true;
    if (!check_cu(cudaEventRecord(ctx->ev_up_ready, ctx->detile_stream), "cudaEventRecord(ev_up_ready)")) return true;
    const size_t q_total = static_cast<size_t>(m_pad128) * static_cast<size_t>(kb_n);
    st = TS_LAUNCH(nvfp4_quant_x_lt_kernel, dim3(static_cast<uint32_t>((q_total + 255u) / 256u)), dim3(256), 0, s,
                   p.x, p.ldx, p.m, m_pad, m_pad128, kb_n, steps, d_x_fp4, d_x_sc);
    if (!st.is_ok()) { *out_status = st; return true; }
    if (!check_cu(cudaStreamWaitEvent(cu_stream, ctx->ev_up_ready, 0), "cudaStreamWaitEvent(ev_up_ready)")) return true;
  } else {
    if (!hit_cache) {
      const size_t q_total = static_cast<size_t>(m_pad128) * static_cast<size_t>(kb_n);
      st = TS_LAUNCH(nvfp4_quant_x_lt_kernel, dim3(static_cast<uint32_t>((q_total + 255u) / 256u)), dim3(256), 0, s,
                     p.x, p.ldx, p.m, m_pad, m_pad128, kb_n, steps, d_x_fp4, d_x_sc);
      if (!st.is_ok()) { *out_status = st; return true; }
    }
    if (!hit_w_cache) {
      st = TS_LAUNCH(nvfp4_detile_w_lt_kernel, detile_grid, dim3(256), 0, s, p.codes, p.scales, steps, d_w_fp4_a, d_w_sc_a);
      if (!st.is_ok()) { *out_status = st; return true; }
    }
  }

  if (p.glu) {
    const bool uniform_g = p.seg.end[0] >= p.n;
    const bool uniform_u = p.seg_up.end[0] >= p.n;

    // Overlap detile(up) on detile_stream concurrently with cublasLt(gate) on cu_stream!
    if (async_detile) {
      if (!check_cu(cudaEventRecord(ctx->ev_start, cu_stream), "cudaEventRecord(ev_start glu)")) return true;
      if (!check_cu(cudaStreamWaitEvent(ctx->detile_stream, ctx->ev_start, 0), "cudaStreamWaitEvent(detile glu)")) return true;
      nvfp4_detile_w_lt_kernel<<<detile_grid, dim3(256), 0, ctx->detile_stream>>>(p.codes_up, p.scales_up, steps,
                                                                                   d_w_fp4_b, d_w_sc_b);
      if (!check_cu(cudaGetLastError(), "nvfp4_detile_w_lt_kernel(up)")) return true;
      if (!check_cu(cudaEventRecord(ctx->ev_up_ready, ctx->detile_stream), "cudaEventRecord(ev_up_ready glu)")) return true;
    }

    if (!run_cublaslt_fp4_one(*ctx, cu_stream, m_pad, p.n, p.k, uniform_g ? p.seg.scale[0] : 1.0f, 0.0f, d_w_fp4_a,
                              d_w_sc_a, d_x_fp4, d_x_sc, d_gate, p.n, d_gate, p.n)) {
      return false;
    }

    if (async_detile) {
      if (!check_cu(cudaStreamWaitEvent(cu_stream, ctx->ev_up_ready, 0), "cudaStreamWaitEvent(ev_up_ready glu)")) return true;
    } else {
      st = TS_LAUNCH(nvfp4_detile_w_lt_kernel, detile_grid, dim3(256), 0, s, p.codes_up, p.scales_up, steps, d_w_fp4_b,
                     d_w_sc_b);
      if (!st.is_ok()) { *out_status = st; return true; }
    }

    // Now d_w_fp4_a is free! Overlap detile(next_down) on detile_stream concurrently with cublasLt(up) + SwiGLU!
    if (async_detile && p.next_codes && p.next_k == p.n && (p.next_n & 127) == 0 && (p.next_k & 63) == 0) {
      const size_t nw_fp4_bytes = align256(static_cast<size_t>(p.next_n) * static_cast<size_t>(p.next_k / 2));
      const size_t nw_sc_bytes = align256(static_cast<size_t>(p.next_n) * static_cast<size_t>(p.next_k / 16));
      if (nw_fp4_bytes + nw_sc_bytes <= CublasLtFp4Ctx::kWRegionBytes) {
        const int next_steps = p.next_k / 64;
        const dim3 next_grid(p.next_n / 16, backend::div_up(next_steps, 8));
        uint4* nw_fp4 = reinterpret_cast<uint4*>(ctx->scratch + CublasLtFp4Ctx::kXRegionBytes);
        uint32_t* nw_sc = reinterpret_cast<uint32_t*>(ctx->scratch + CublasLtFp4Ctx::kXRegionBytes + nw_fp4_bytes);
        if (!check_cu(cudaEventRecord(ctx->ev_start, cu_stream), "cudaEventRecord(ev_start next)")) return true;
        if (!check_cu(cudaStreamWaitEvent(ctx->detile_stream, ctx->ev_start, 0), "cudaStreamWaitEvent(detile next)")) return true;
        nvfp4_detile_w_lt_kernel<<<next_grid, dim3(256), 0, ctx->detile_stream>>>(p.next_codes, p.next_scales, next_steps,
                                                                                  nw_fp4, nw_sc);
        if (!check_cu(cudaGetLastError(), "nvfp4_detile_w_lt_kernel(next)")) return true;
        if (!check_cu(cudaEventRecord(ctx->ev_up_ready, ctx->detile_stream), "cudaEventRecord(ev_up_ready next)")) return true;
        ctx->cached_w_codes = p.next_codes;
        ctx->cached_w_n = p.next_n;
        ctx->cached_w_k = p.next_k;
        ctx->cached_w_slot = 0;
        ctx->detile_a_pending = true;
      }
    }

    void* up_d = pad_m ? static_cast<void*>(d_out_pad) : p.y;
    const int up_ld = pad_m ? p.n : p.ldy;
    if (!run_cublaslt_fp4_one(*ctx, cu_stream, m_pad, p.n, p.k, uniform_u ? p.seg_up.scale[0] : 1.0f, 0.0f, d_w_fp4_b,
                              d_w_sc_b, d_x_fp4, d_x_sc, up_d, up_ld, up_d, up_ld)) {
      return false;
    }
    if (pad_m) {
      if (!copy_rows_2d(p.y, p.ldy, d_out_pad, p.n, p.m, p.n, "copy d_out_pad(glu)")) return true;
    }

    // Fused SwiGLU epilogue + pre-quantize output for the immediately-following down_proj!
    const int out_kb = p.n / 16;
    const int out_ktiles = p.n / 64;
    const size_t out_fp4_bytes = align256(static_cast<size_t>(m_pad) * static_cast<size_t>(p.n / 2));
    const size_t out_sc_bytes = align256(static_cast<size_t>(m_pad128) * static_cast<size_t>(out_kb));
    if ((p.n & 63) == 0 && out_fp4_bytes + out_sc_bytes <= CublasLtFp4Ctx::kXRegionBytes) {
      uint2* out_fp4 = reinterpret_cast<uint2*>(ctx->scratch);
      uint8_t* out_sc = ctx->scratch + out_fp4_bytes;
      const size_t sq_total = static_cast<size_t>(m_pad128) * static_cast<size_t>(out_kb);
      const bool skip_y = (p.next_codes != nullptr);
      *out_status = TS_LAUNCH(nvfp4_swiglu_quant_bf16_kernel, dim3(static_cast<uint32_t>((sq_total + 255u) / 256u)),
                              dim3(256), 0, s, d_gate, static_cast<uint16_t*>(p.y), p.m, m_pad, m_pad128, p.n, p.ldy,
                              out_kb, out_ktiles, uniform_g, uniform_u, skip_y, p.seg, p.seg_up, out_fp4, out_sc);
      if (out_status->is_ok()) {
        ctx->cached_x_ptr = p.y;
        ctx->cached_x_m = p.m;
        ctx->cached_x_k = p.n;
        ctx->cached_x_ld = p.ldy;
      }
      return true;
    }
    const size_t e_total = static_cast<size_t>(p.m) * static_cast<size_t>(p.n / 8);
    *out_status = TS_LAUNCH(nvfp4_swiglu_bf16_kernel, dim3(static_cast<uint32_t>((e_total + 255u) / 256u)), dim3(256),
                            0, s, d_gate, static_cast<uint16_t*>(p.y), p.m, p.n, p.ldy, uniform_g, uniform_u, p.seg,
                            p.seg_up);
    return true;
  }

  // Overlap detile(next_w) into the opposite W region on detile_stream concurrently with cublasLt!
  bool next_w_fits = false;
  if (n_tail == 0 && p.next_codes && p.next_k == p.n && (p.next_n & 127) == 0 && (p.next_k & 63) == 0 &&
      (p.m >= 768 || (p.next_k & 127) == 0)) {
    const size_t nw_fp4_bytes = align256(static_cast<size_t>(p.next_n) * static_cast<size_t>(p.next_k / 2));
    const size_t nw_sc_bytes = align256(static_cast<size_t>(p.next_n) * static_cast<size_t>(p.next_k / 16));
    if (nw_fp4_bytes + nw_sc_bytes <= CublasLtFp4Ctx::kWRegionBytes) {
      next_w_fits = true;
      if (async_detile) {
        const int next_w_slot = 1 - cur_w_slot;
        const size_t next_w_off =
            CublasLtFp4Ctx::kXRegionBytes + static_cast<size_t>(next_w_slot) * CublasLtFp4Ctx::kWRegionBytes;
        const int next_steps = p.next_k / 64;
        const dim3 next_grid(p.next_n / 16, backend::div_up(next_steps, 8));
        uint4* nw_fp4 = reinterpret_cast<uint4*>(ctx->scratch + next_w_off);
        uint32_t* nw_sc = reinterpret_cast<uint32_t*>(ctx->scratch + next_w_off + nw_fp4_bytes);
        if (!check_cu(cudaEventRecord(ctx->ev_start, cu_stream), "cudaEventRecord(ev_start next)")) return true;
        if (!check_cu(cudaStreamWaitEvent(ctx->detile_stream, ctx->ev_start, 0), "cudaStreamWaitEvent(detile next)")) return true;
        nvfp4_detile_w_lt_kernel<<<next_grid, dim3(256), 0, ctx->detile_stream>>>(p.next_codes, p.next_scales, next_steps,
                                                                                  nw_fp4, nw_sc);
        if (!check_cu(cudaGetLastError(), "nvfp4_detile_w_lt_kernel(next)")) return true;
        if (!check_cu(cudaEventRecord(ctx->ev_up_ready, ctx->detile_stream), "cudaEventRecord(ev_up_ready next)")) return true;
        ctx->cached_w_codes = p.next_codes;
        ctx->cached_w_n = p.next_n;
        ctx->cached_w_k = p.next_k;
        ctx->cached_w_slot = next_w_slot;
        ctx->detile_a_pending = true;
      }
    }
  }

  auto launch_sq_relu_epilogue = [&](bool is_uniform) {
    const int out_kb = p.n / 16;
    const int out_ktiles = p.n / 64;
    const size_t out_fp4_bytes = align256(static_cast<size_t>(m_pad) * static_cast<size_t>(p.n / 2));
    const size_t out_sc_bytes = align256(static_cast<size_t>(m_pad128) * static_cast<size_t>(out_kb));
    if (p.next_codes != nullptr && !p.residual && (p.n & 63) == 0 &&
        out_fp4_bytes + out_sc_bytes <= CublasLtFp4Ctx::kXRegionBytes) {
      uint2* out_fp4 = reinterpret_cast<uint2*>(ctx->scratch);
      uint8_t* out_sc = ctx->scratch + out_fp4_bytes;
      const size_t sq_total = static_cast<size_t>(m_pad128) * static_cast<size_t>(out_kb);
      const bool skip_y = next_w_fits;
      *out_status = TS_LAUNCH(nvfp4_sq_relu_clamp_quant_bf16_kernel,
                              dim3(static_cast<uint32_t>((sq_total + 255u) / 256u)), dim3(256), 0, s,
                              static_cast<uint16_t*>(p.y), p.m, m_pad, m_pad128, p.ldy, out_kb, out_ktiles,
                              p.sq_relu_clamp, is_uniform, skip_y, p.seg, out_fp4, out_sc);
      if (out_status->is_ok()) {
        ctx->cached_x_ptr = p.y;
        ctx->cached_x_m = p.m;
        ctx->cached_x_k = p.n;
        ctx->cached_x_ld = p.ldy;
      }
      return;
    }
    const size_t e_total = static_cast<size_t>(p.m) * static_cast<size_t>(p.n / 8);
    if (is_uniform) {
      *out_status = TS_LAUNCH(nvfp4_sq_relu_clamp_bf16_kernel,
                              dim3(static_cast<uint32_t>((e_total + 255u) / 256u)), dim3(256), 0, s,
                              static_cast<uint16_t*>(p.y), p.m, p.n, p.ldy, p.sq_relu_clamp);
    } else {
      *out_status = TS_LAUNCH(nvfp4_apply_seg_bf16_kernel,
                              dim3(static_cast<uint32_t>((e_total + 255u) / 256u)), dim3(256), 0, s,
                              static_cast<uint16_t*>(p.y), static_cast<const uint16_t*>(p.residual), p.m, p.n, p.ldy,
                              p.ld_residual, p.seg, p.sq_relu_clamp);
    }
  };

  const bool uniform = p.seg.end[0] >= n_lt;
  if (!uniform) {
    // Run per-segment cuBLASLt when every segment boundary is 128-row aligned (e.g. in_proj_qkvz, qkv).
    // This applies each segment's global scale in cuBLASLt's FP32 epilogue and eliminates nvfp4_apply_seg_bf16_kernel!
    bool segs_aligned = true;
    int seg_start[kMaxScaleSegments], seg_len[kMaxScaleSegments];
    float seg_sc[kMaxScaleSegments];
    int nsegs = 0;
    int prev = 0;
    for (int i = 0; i < kMaxScaleSegments && prev < n_lt; ++i) {
      const int e = (p.seg.end[i] < n_lt) ? p.seg.end[i] : n_lt;
      if (e <= prev) continue;
      if (((e - prev) & 127) != 0 || (prev & 127) != 0) {
        segs_aligned = false;
        break;
      }
      seg_start[nsegs] = prev;
      seg_len[nsegs] = e - prev;
      seg_sc[nsegs] = p.seg.scale[i];
      ++nsegs;
      prev = e;
    }
    if (segs_aligned && prev == n_lt && nsegs > 1) {
      const uint8_t* w_fp4_base = reinterpret_cast<const uint8_t*>(cur_w_fp4);
      const uint8_t* w_sc_base = reinterpret_cast<const uint8_t*>(cur_w_sc);
      const bool has_res = (p.residual != nullptr);
      if (pad_m && has_res) {
        if (!copy_rows_2d(d_out_pad, n_lt, p.residual, p.ld_residual, p.m, n_lt, "copy residual(seg)")) return true;
        if (!check_cu(cudaMemsetAsync(d_out_pad + static_cast<size_t>(p.m) * static_cast<size_t>(n_lt), 0,
                                      static_cast<size_t>(m_pad - p.m) * static_cast<size_t>(n_lt) * sizeof(uint16_t),
                                      cu_stream),
                      "zero residual pad(seg)")) {
          return true;
        }
      }
      uint16_t* y_u16 = pad_m ? d_out_pad : static_cast<uint16_t*>(p.y);
      const int ldy_lt = pad_m ? n_lt : p.ldy;
      const uint16_t* r_u16 = pad_m ? d_out_pad : static_cast<const uint16_t*>(p.residual);
      const int ldr_lt = pad_m ? n_lt : p.ld_residual;
      bool all_ok = true;
      for (int si = 0; si < nsegs; ++si) {
        const int sr = seg_start[si];
        const int ln = seg_len[si];
        const void* wa = w_fp4_base + static_cast<size_t>(sr) * static_cast<size_t>(p.k / 2);
        const void* wsa = w_sc_base + static_cast<size_t>(sr) * static_cast<size_t>(p.k / 16);
        void* dy = y_u16 + sr;
        const void* dc = has_res ? static_cast<const void*>(r_u16 + sr) : dy;
        const int ldc_s = has_res ? ldr_lt : ldy_lt;
        if (!run_cublaslt_fp4_one(*ctx, cu_stream, m_pad, ln, p.k, seg_sc[si], has_res ? 1.0f : 0.0f, wa, wsa, d_x_fp4,
                                  d_x_sc, dc, ldc_s, dy, ldy_lt)) {
          all_ok = false;
          break;
        }
      }
      if (all_ok) {
        if (pad_m) {
          if (!copy_rows_2d(p.y, p.ldy, d_out_pad, n_lt, p.m, n_lt, "copy d_out_pad(seg)")) return true;
        }
        if (!launch_tail()) return true;
        if (p.sq_relu_clamp > 0.0f) {
          launch_sq_relu_epilogue(true);
        } else {
          *out_status = Status::ok();
        }
        return true;
      }
    }
  }
  const bool fuse_res = uniform && (p.residual != nullptr);
  if (pad_m && fuse_res) {
    if (!copy_rows_2d(d_out_pad, n_lt, p.residual, p.ld_residual, p.m, n_lt, "copy residual")) return true;
    if (!check_cu(cudaMemsetAsync(d_out_pad + static_cast<size_t>(p.m) * static_cast<size_t>(n_lt), 0,
                                  static_cast<size_t>(m_pad - p.m) * static_cast<size_t>(n_lt) * sizeof(uint16_t),
                                  cu_stream),
                  "zero residual pad")) {
      return true;
    }
  }
  void* d_ptr = pad_m ? static_cast<void*>(d_out_pad) : p.y;
  const int ldd = pad_m ? n_lt : p.ldy;
  const void* c_ptr = fuse_res ? (pad_m ? static_cast<const void*>(d_out_pad) : p.residual) : d_ptr;
  const int ldc = fuse_res ? (pad_m ? n_lt : p.ld_residual) : ldd;
  if (!run_cublaslt_fp4_one(*ctx, cu_stream, m_pad, n_lt, p.k, uniform ? p.seg.scale[0] : 1.0f, fuse_res ? 1.0f : 0.0f,
                            cur_w_fp4, cur_w_sc, d_x_fp4, d_x_sc, c_ptr, ldc, d_ptr, ldd)) {
    return false;
  }
  if (pad_m) {
    if (!copy_rows_2d(p.y, p.ldy, d_out_pad, n_lt, p.m, n_lt, "copy d_out_pad")) return true;
  }
  if (!uniform) {
    if (p.sq_relu_clamp > 0.0f && !p.residual) {
      launch_sq_relu_epilogue(false);
    } else {
      const size_t e_total = static_cast<size_t>(p.m) * static_cast<size_t>(n_lt / 8);
      *out_status = TS_LAUNCH(nvfp4_apply_seg_bf16_kernel, dim3(static_cast<uint32_t>((e_total + 255u) / 256u)),
                              dim3(256), 0, s, static_cast<uint16_t*>(p.y), static_cast<const uint16_t*>(p.residual),
                              p.m, n_lt, p.ldy, p.ld_residual, p.seg, p.sq_relu_clamp);
    }
    if (out_status->is_ok()) (void)launch_tail();
    return true;
  }
  if (!launch_tail()) return true;
  if (p.sq_relu_clamp > 0.0f) {
    launch_sq_relu_epilogue(true);
    return true;
  }
  *out_status = Status::ok();
  return true;
}
#endif

Status launch_fp4_mma(backend::Stream& s, const GemmParams& p) {
#if defined(TS_HAVE_CUBLASLT)
  {
    Status lt_st;
    if (try_launch_fp4_cublaslt(s, p, &lt_st)) return lt_st;
  }
#endif
  return launch_fp4_mma_custom(s, p);
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256)
nvfp4_rmsnorm_quant_kernel(const uint16_t* x, int ldx, const uint16_t* gain, uint16_t* h, int ldh, int m, int m_pad,
                           int width, float rcp_width, float eps, float gain_bias, uint32_t* x_fp4, uint32_t* x_sc) {
#if TS_BLOCKS_FP4_MMA
  TS_SHARED float part[8];
  const int r = static_cast<int>(ts_block_x());
  const int tid = static_cast<int>(ts_thread_x());
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int base_lane = lane & ~3;
  const int kb_n = width >> 4;
  if (r >= m_pad) return;

  if (r >= m) {
    for (int kb = tid; kb < kb_n; kb += 256) {
      const int st = kb >> 2;
      const int blk = kb & 3;
      const int h_idx = blk >> 1;
      const int w4 = (blk & 1) * 2;
      uint32_t* dst = x_fp4 + ((static_cast<size_t>(st) * 2 + h_idx) * m_pad + r) * 4 + w4;
      dst[0] = 0u;
      dst[1] = 0u;
      if (blk == 0) x_sc[static_cast<size_t>(st) * m_pad + r] = 0u;
    }
    return;
  }

  const uint16_t* xr = x + static_cast<size_t>(r) * ldx;
  uint16_t* hr = h + static_cast<size_t>(r) * ldh;
  float v[2][16];
  float ss = 0.0f;
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int kb = tid + it * 256;
    if (kb < kb_n) {
      const dev::u32x4 a0 = *reinterpret_cast<const dev::u32x4*>(xr + kb * 16);
      const dev::u32x4 a1 = *reinterpret_cast<const dev::u32x4*>(xr + kb * 16 + 8);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        v[it][2 * j] = __uint_as_float(a0[j] << 16);
        v[it][2 * j + 1] = __uint_as_float(a0[j] & 0xffff0000u);
        v[it][8 + 2 * j] = __uint_as_float(a1[j] << 16);
        v[it][8 + 2 * j + 1] = __uint_as_float(a1[j] & 0xffff0000u);
      }
#pragma unroll
      for (int j = 0; j < 16; ++j) ss = fmaf(v[it][j], v[it][j], ss);
    }
  }
  ss = ts_warp_sum(ss);
  if (lane == 0) part[warp] = ss;
  ts_barrier();
  float total = part[0] + part[1] + part[2] + part[3] + part[4] + part[5] + part[6] + part[7];
  const float inv = rsqrtf(fmaf(total, rcp_width, eps));

#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int kb = tid + it * 256;
    uint8_t sc_b = 0u;
    if (kb < kb_n) {
      const dev::u32x4 g0 = *reinterpret_cast<const dev::u32x4*>(gain + kb * 16);
      const dev::u32x4 g1 = *reinterpret_cast<const dev::u32x4*>(gain + kb * 16 + 8);
      float f[16];
      float amax = 0.0f;
      dev::u32x4 o0, o1;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float y0 = (__uint_as_float(g0[j] << 16) + gain_bias) * (v[it][2 * j] * inv);
        const float y1 = (__uint_as_float(g0[j] & 0xffff0000u) + gain_bias) * (v[it][2 * j + 1] * inv);
        f[2 * j] = y0;
        f[2 * j + 1] = y1;
        amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
        o0[j] = static_cast<uint32_t>(ts_bit_cast<uint16_t>(__float2bfloat16_rn(y0))) |
                (static_cast<uint32_t>(ts_bit_cast<uint16_t>(__float2bfloat16_rn(y1))) << 16);

        const float y2 = (__uint_as_float(g1[j] << 16) + gain_bias) * (v[it][8 + 2 * j] * inv);
        const float y3 = (__uint_as_float(g1[j] & 0xffff0000u) + gain_bias) * (v[it][8 + 2 * j + 1] * inv);
        f[8 + 2 * j] = y2;
        f[8 + 2 * j + 1] = y3;
        amax = fmaxf(amax, fmaxf(fabsf(y2), fabsf(y3)));
        o1[j] = static_cast<uint32_t>(ts_bit_cast<uint16_t>(__float2bfloat16_rn(y2))) |
                (static_cast<uint32_t>(ts_bit_cast<uint16_t>(__float2bfloat16_rn(y3))) << 16);
      }
      *reinterpret_cast<dev::u32x4*>(hr + kb * 16) = o0;
      *reinterpret_cast<dev::u32x4*>(hr + kb * 16 + 8) = o1;
      sc_b = amax > 0.0f ? cvt_f32_to_ue4m3(amax * (1.0f / 6.0f)) : 0u;
      const float sc_q = ue4m3_to_f32(sc_b);
      const float inv_sc = sc_q > 0.0f ? __frcp_rn(sc_q) : 0.0f;
      const uint32_t q0 = cvt_f32x8_to_e2m1x8(&f[0], inv_sc);
      const uint32_t q1 = cvt_f32x8_to_e2m1x8(&f[8], inv_sc);
      const int st = kb >> 2;
      const int blk = kb & 3;
      const int h_idx = blk >> 1;
      const int w4 = (blk & 1) * 2;
      uint32_t* dst = x_fp4 + ((static_cast<size_t>(st) * 2 + h_idx) * m_pad + r) * 4 + w4;
      dst[0] = q0;
      dst[1] = q1;
    }
    const uint32_t s0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_b), base_lane + 0);
    const uint32_t s1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_b), base_lane + 1);
    const uint32_t s2 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_b), base_lane + 2);
    const uint32_t s3 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_b), base_lane + 3);
    if (kb < kb_n && (kb & 3) == 0) {
      x_sc[static_cast<size_t>(kb >> 2) * m_pad + r] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
  }
#else
  (void)x; (void)ldx; (void)gain; (void)h; (void)ldh; (void)m; (void)m_pad;
  (void)width; (void)rcp_width; (void)eps; (void)gain_bias; (void)x_fp4; (void)x_sc;
#endif
}

}  // namespace
#endif  // TS_DEVICE_CUDA

#if defined(TS_DEVICE_HIP)
namespace {

// Dequantize T16 NVFP4 weights once into tiled BF16 layout [padded_n/128, k/64, 128, 8 vectors] for grouped prefill.
// Block scales are folded into the exact BF16 values; global segment scales remain in the WMMA epilogue.
// Rows with row >= n_rows are zero-filled so runtime N does not need to be a multiple of 128.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256)
pack_nvfp4_prefill_weights(const uint8_t* codes, const uint8_t* scales, dev::u32x4* tiles, int n_rows, int k) {
  const int nt = static_cast<int>(ts_block_x());
  const int step = static_cast<int>(ts_block_y());
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int r = lane & 15;
  const int h = lane >> 4;
  const int band = nt * 8 + warp;
  const int row = band * 16 + r;
  const size_t k_steps = static_cast<size_t>(k >> 6);
  dev::u32x4* dst =
      tiles +
      ((static_cast<size_t>(nt) * k_steps + static_cast<size_t>(step)) * 128u + static_cast<size_t>(warp * 16 + r)) *
          8u +
      static_cast<size_t>(h * 4);
  if (row < n_rows) {
    const dev::u32x4 q = *reinterpret_cast<const dev::u32x4*>(
        codes + static_cast<size_t>(band) * 8u * static_cast<size_t>(k) + static_cast<size_t>(step) * 512u +
        static_cast<size_t>(h) * 256u + static_cast<size_t>(r) * 16u);
    const uint32_t sw = *reinterpret_cast<const uint32_t*>(
                            scales + static_cast<size_t>(band) * static_cast<size_t>(k) +
                            static_cast<size_t>(step) * 64u + static_cast<size_t>(r) * 4u) >>
                        (16 * h);
    const MagTable t0 = mag_table(e4m3_f(sw));
    const MagTable t1 = mag_table(e4m3_f(sw >> 8));
#pragma unroll
    for (int w = 0; w < 4; ++w) dst[w] = expand_word(q[w], w < 2 ? t0 : t1);
  } else {
#pragma unroll
    for (int w = 0; w < 4; ++w) dst[w] = dev::u32x4{0u, 0u, 0u, 0u};
  }
}

struct PackedNvfp4PrefillSource {
  using P = GemmParams;
  static constexpr bool kWantsSqReluEpi = true;
  int wr, wc;
  const dev::u32x4* row;
  dev::u32x4 data[4];
  template <bool GLU>
  TS_DEVICE void init(const P& p, int t, int n0) {
    static_assert(!GLU);
    wr = t / 2;
    wc = (t & 1) * 32;
    row = reinterpret_cast<const dev::u32x4*>(p.codes) + static_cast<size_t>(n0) * static_cast<size_t>(p.k >> 3) +
          wr * 8 + (wc >> 3);
  }
  TS_DEVICE void fetch(int kt) {
#pragma unroll
    for (int i = 0; i < 4; ++i) data[i] = row[static_cast<size_t>(kt) * 1024u + i];
  }
  TS_DEVICE void put(dev::u32x4* dst) const {
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[i] = data[i];
  }
  static TS_DEVICE float finish(const P& p, float sum, int n, bool up) {
    return sum * segment_scale(up ? p.seg_up : p.seg, n);
  }
};

bool try_grouped_prefill(backend::Stream& s, const GemmParams& p, void* scratch, size_t scratch_bytes,
                         Status* out_status) {
  using T = gemm_detail::Tile<4, 2, 2, 4, 64, 1>;
  static_assert(T::kBM == 128 && T::kBN == 128 && T::kKB == 64);
  if (!scratch) return false;
  const int padded_n = (p.n + 127) & ~127;
  const size_t need_bytes = static_cast<size_t>(padded_n) * static_cast<size_t>(p.k) * sizeof(uint16_t);
  if (scratch_bytes < need_bytes) return false;
  if ((reinterpret_cast<uintptr_t>(p.codes) | reinterpret_cast<uintptr_t>(scratch)) & 15u) return false;

  const unsigned gn = static_cast<unsigned>(padded_n / T::kBN);
  const unsigned k_steps = static_cast<unsigned>(p.k / T::kKB);
  Status st = TS_LAUNCH(pack_nvfp4_prefill_weights, dim3(gn, k_steps), dim3(256), 0, s, p.codes, p.scales,
                        static_cast<dev::u32x4*>(scratch), p.n, p.k);
  if (!st.is_ok()) {
    *out_status = st;
    return true;
  }
  GemmParams q = p;
  q.codes = static_cast<const uint8_t*>(scratch);
  const unsigned gm = static_cast<unsigned>(backend::div_up(p.m, T::kBM));
  const unsigned group = (gm % 4u == 0u) ? 4u : ((gm % 2u == 0u) ? 2u : 1u);
  const dim3 packed_grid(group, gn, gm / group);
  if (p.residual) {
    *out_status = TS_LAUNCH((gemm_detail::gemm_kernel<T, PackedNvfp4PrefillSource, gemm_detail::Epi::kResidual, false,
                                                      dev::RuntimeShape, true>),
                            packed_grid, dim3(256), 0, s, q);
  } else if (p.sq_relu_clamp > 0.0f) {
    *out_status = TS_LAUNCH((gemm_detail::gemm_kernel<T, PackedNvfp4PrefillSource, gemm_detail::Epi::kSqRelu, false,
                                                      dev::RuntimeShape, true>),
                            packed_grid, dim3(256), 0, s, q);
  } else {
    *out_status = TS_LAUNCH((gemm_detail::gemm_kernel<T, PackedNvfp4PrefillSource, gemm_detail::Epi::kNone, false,
                                                      dev::RuntimeShape, true>),
                            packed_grid, dim3(256), 0, s, q);
  }
  return true;
}

}  // namespace
#endif  // TS_DEVICE_HIP

Status plan_gemm(const Nvfp4Args& a, GemmParams* out) {
  if ((a.residual || a.glu) && a.sq_relu_clamp > 0.0f) {
    return invalid_argument("nvfp4: sq_relu_clamp cannot be combined with glu or residual");
  }
  // The shared checks, without the row limit of the decode kernel.
  GemvParams g;
  int blocks = 0;
  Nvfp4Args one = a;
  one.tokens = a.tokens > 0 ? 1 : a.tokens;
  TS_RETURN_IF_ERROR(plan_gemv(one, &g, &blocks));
  GemmParams p{};
  p.x = g.x;
  p.ldx = g.ldx;
  p.m = a.tokens;
  p.codes = g.codes;
  p.scales = g.scales;
  p.codes_up = g.codes_up;
  p.scales_up = g.scales_up;
  p.n = g.n;
  p.k = g.k;
  p.y = g.y;
  p.y_type = g.y_type;
  p.ldy = g.ldy;
  p.residual = g.residual;
  p.ld_residual = g.ld_residual;
  p.glu = g.glu;
  // The smaller matrix is the one that is read again (gemm_bf16_device.h): X has 2 bytes a value, W 9 / 16.
  p.m_first = static_cast<int64_t>(p.m) * 32 < static_cast<int64_t>(p.n) * (p.glu ? 18 : 9);
  p.seg = g.seg;
  p.seg_up = g.seg_up;
  p.next_codes = nullptr;
  p.next_scales = nullptr;
  p.next_n = 0;
  p.next_k = 0;
  if (a.next_w && a.next_w->format == MatrixFormat::kNVFP4 && a.next_w->data && a.next_w->scales) {
    p.next_codes = static_cast<const uint8_t*>(a.next_w->data);
    p.next_scales = static_cast<const uint8_t*>(a.next_w->scales);
    p.next_n = a.next_w->n;
    p.next_k = a.next_w->k;
  }
  p.sq_relu_clamp = a.sq_relu_clamp;
  *out = p;
  return Status::ok();
}

}  // namespace nvfp4_detail

Status nvfp4_gemm_plain(backend::Stream& s, const Nvfp4Args& a) {
  using namespace nvfp4_detail;
  using gemm_detail::BigTile;
  using gemm_detail::Epi;
  using gemm_detail::SmallTile;
  GemmParams p;
  TS_RETURN_IF_ERROR(plan_gemm(a, &p));
  const bool f32 = p.y_type == dev::DType::kF32;
  if (p.m <= SmallTile::kBM && p.k % SmallTile::kKB == 0) {
    if (p.sq_relu_clamp > 0.0f) {
      return f32 ? gemm_detail::launch_one<SmallTile, Nvfp4Source<SmallTile>, Epi::kSqRelu, true, dev::RuntimeShape>(s, p)
                 : gemm_detail::launch_one<SmallTile, Nvfp4Source<SmallTile>, Epi::kSqRelu, false, dev::RuntimeShape>(s, p);
    }
    return gemm_detail::launch<SmallTile, dev::RuntimeShape, Nvfp4Source<SmallTile>>(s, p);
  }
  if (p.sq_relu_clamp > 0.0f) {
    return f32 ? gemm_detail::launch_one<BigTile, Nvfp4Source<BigTile>, Epi::kSqRelu, true, dev::RuntimeShape>(s, p)
               : gemm_detail::launch_one<BigTile, Nvfp4Source<BigTile>, Epi::kSqRelu, false, dev::RuntimeShape>(s, p);
  }
  return gemm_detail::launch<BigTile, dev::RuntimeShape, Nvfp4Source<BigTile>>(s, p);
}

bool nvfp4_gemm_by_table(backend::Stream& s, const Nvfp4Args& a) {
  const bool batch_tile = a.tokens <= gemm_detail::SmallTile::kBM && a.w.k % gemm_detail::SmallTile::kKB == 0;
  return !batch_tile && nvfp4_table(device_arch(s), has_table_copy(a));
}

Status nvfp4_gemm(backend::Stream& s, const Nvfp4Args& a) {
#if defined(TS_DEVICE_CUDA) && defined(TS_CUDA_HAVE_SM120A)
  if (a.tokens > nvfp4_auto_gemv_max(device_arch(s)) && a.w.k % 64 == 0 && std::strncmp(device_arch(s), "sm_12", 5) == 0) {
    nvfp4_detail::GemmParams p;
    TS_RETURN_IF_ERROR(nvfp4_detail::plan_gemm(a, &p));
    return nvfp4_detail::launch_fp4_mma(s, p);
  }
#endif
#if defined(TS_DEVICE_HIP)
  if (a.tokens <= gemm_detail::SmallTile::kBM && a.w.k % gemm_detail::SmallTile::kKB == 0 &&
      std::strcmp(device_arch(s), "gfx1151") == 0) {
    nvfp4_detail::GemmParams p;
    TS_RETURN_IF_ERROR(nvfp4_detail::plan_gemm(a, &p));
    return gemm_detail::launch<gemm_detail::SmallTile, dev::RuntimeShape,
                               nvfp4_detail::Nvfp4TableSource<gemm_detail::SmallTile>>(s, p);
  }
  if (a.prefill_scratch && a.tokens >= 1024 && (a.w.k % 64) == 0 && !a.glu &&
      a.y_type == kernels::dense::DType::kBF16 && std::strcmp(device_arch(s), "gfx1151") == 0) {
    nvfp4_detail::GemmParams p;
    TS_RETURN_IF_ERROR(nvfp4_detail::plan_gemm(a, &p));
    Status grouped_st;
    if (nvfp4_detail::try_grouped_prefill(s, p, a.prefill_scratch, a.prefill_scratch_bytes, &grouped_st))
      return grouped_st;
  }
#endif
  return nvfp4_gemm_by_table(s, a) ? nvfp4_gemm_table(s, a, true) : nvfp4_gemm_plain(s, a);
}

void nvfp4_warm_cublaslt() {
#if defined(TS_DEVICE_CUDA) && defined(TS_HAVE_CUBLASLT)
  if (auto* ctx = nvfp4_detail::get_cublaslt_fp4_ctx()) {
    // Trigger one tiny NVFP4 and one tiny BF16 matmul so cuBLASLt finishes lazy module loading during model load.
    uint8_t* ptr = ctx->scratch;
    (void)nvfp4_detail::run_cublaslt_fp4_one(*ctx, nullptr, 128, 128, 128, 1.0f, 0.0f, ptr, ptr + 16384, ptr + 32768,
                                             ptr + 49152, ptr + 65536, 128, ptr + 65536, 128);
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS) {
      cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
      const bool attrs_ok =
          cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS;
      if (attrs_ok &&
          cublasLtMatrixLayoutCreate(&layA, CUDA_R_16BF, 128, 128, 128) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatrixLayoutCreate(&layB, CUDA_R_16BF, 128, 128, 128) == CUBLAS_STATUS_SUCCESS &&
          cublasLtMatrixLayoutCreate(&layC, CUDA_R_16BF, 128, 128, 128) == CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulPreference_t pref = nullptr;
        if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
          size_t ws_sz = nvfp4_detail::CublasLtFp4Ctx::kWsBytes;
          if (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz,
                                                   sizeof(ws_sz)) == CUBLAS_STATUS_SUCCESS) {
            cublasLtMatmulHeuristicResult_t res{};
            int found = 0;
            if (cublasLtMatmulAlgoGetHeuristic(ctx->handle, desc, layA, layB, layC, layC, pref, 1, &res, &found) ==
                    CUBLAS_STATUS_SUCCESS &&
                found > 0) {
              float one = 1.0f, zero = 0.0f;
              const cublasStatus_t mm_err = cublasLtMatmul(ctx->handle, desc, &one, ptr, layA, ptr + 32768, layB, &zero,
                                                           ptr + 65536, layC, ptr + 65536, layC, &res.algo, ctx->ws,
                                                           nvfp4_detail::CublasLtFp4Ctx::kWsBytes, nullptr);
              if (mm_err != CUBLAS_STATUS_SUCCESS) {
                TS_LOG_WARN("nvfp4_warm_cublaslt: cublasLtMatmul failed (%d)", static_cast<int>(mm_err));
              }
            }
          }
          const cublasStatus_t p_err = cublasLtMatmulPreferenceDestroy(pref);
          if (p_err != CUBLAS_STATUS_SUCCESS) {
            TS_LOG_WARN("nvfp4_warm_cublaslt: cublasLtMatmulPreferenceDestroy failed (%d)", static_cast<int>(p_err));
          }
        }
      }
      if (layC) cublasLtMatrixLayoutDestroy(layC);
      if (layB) cublasLtMatrixLayoutDestroy(layB);
      if (layA) cublasLtMatrixLayoutDestroy(layA);
      cublasLtMatmulDescDestroy(desc);
    }
    const cudaError_t sync_err = cudaDeviceSynchronize();
    if (sync_err != cudaSuccess) {
      TS_LOG_WARN("nvfp4_warm_cublaslt: cudaDeviceSynchronize failed: %s", cudaGetErrorString(sync_err));
    }
  }
#endif
}

bool nvfp4_rmsnorm_quant(backend::Stream& s, const NormArgs& a, Status* out_status) {
#if defined(TS_DEVICE_CUDA) && defined(TS_CUDA_HAVE_SM120A)
  if (a.logit_rows || a.x_type != kernels::dense::DType::kBF16 || a.step.tokens < 3 || a.step.tokens > 64 ||
      a.width <= 0 || a.width > 8192 || (a.width & 63) != 0 || !a.x || !a.gain || !a.h ||
      std::strncmp(device_arch(s), "sm_12", 5) != 0) {
    return false;
  }
  auto* qctx = nvfp4_detail::get_fp4_quant_scratch_ctx(s);
  if (!qctx || !qctx->ptr) return false;
  const int steps = a.width / 64;
  const int m_pad = (a.step.tokens + 15) & ~15;
  const size_t fp4_bytes = ((static_cast<size_t>(m_pad) * steps * 32 + 255) & ~size_t(255));
  const size_t sc_bytes = static_cast<size_t>(m_pad) * steps * 4;
  if (fp4_bytes + sc_bytes > nvfp4_detail::Fp4QuantScratch::kHalfBytes) return false;
  uint32_t* d_fp4 = reinterpret_cast<uint32_t*>(qctx->ptr);
  uint32_t* d_sc = reinterpret_cast<uint32_t*>(qctx->ptr + fp4_bytes);
  *out_status = TS_LAUNCH(nvfp4_detail::nvfp4_rmsnorm_quant_kernel, dim3(static_cast<unsigned>(m_pad)), dim3(256), 0, s,
                          static_cast<const uint16_t*>(a.x), a.ldx, a.gain, a.h, a.ldh, a.step.tokens, m_pad, a.width,
                          1.0f / static_cast<float>(a.width), a.eps, a.gain_bias, d_fp4, d_sc);
  if (out_status->is_ok()) {
    qctx->cached[0] = {a.h, a.step.tokens, a.width, a.ldh};
  }
  return true;
#else
  (void)s; (void)a; (void)out_status;
  return false;
#endif
}

bool nvfp4_quant_cache_slot(backend::Stream& s, const void* x_ptr, int m, int k, int ldx,
                            Nvfp4QuantSlot* out, int slot_idx) {
#if defined(TS_DEVICE_CUDA) && defined(TS_CUDA_HAVE_SM120A)
  if (!x_ptr || !out || m < 3 || m > 64 || k <= 0 || (k & 63) != 0 || slot_idx < 0 || slot_idx > 1 ||
      std::strncmp(device_arch(s), "sm_12", 5) != 0) {
    return false;
  }
  auto* qctx = nvfp4_detail::get_fp4_quant_scratch_ctx(s);
  if (!qctx || !qctx->ptr) return false;
  const int steps = k / 64;
  const int m_pad = (m + 15) & ~15;
  const size_t fp4_bytes = ((static_cast<size_t>(m_pad) * steps * 32 + 255) & ~size_t(255));
  const size_t sc_bytes = static_cast<size_t>(m_pad) * steps * 4;
  if (fp4_bytes + sc_bytes > nvfp4_detail::Fp4QuantScratch::kHalfBytes) return false;
  uint8_t* base = qctx->ptr + (slot_idx == 1 ? nvfp4_detail::Fp4QuantScratch::kHalfBytes : 0u);
  out->x_fp4 = reinterpret_cast<uint32_t*>(base);
  out->x_sc = reinterpret_cast<uint32_t*>(base + fp4_bytes);
  out->m_pad = m_pad;
  qctx->cached[slot_idx] = {x_ptr, m, k, ldx};
  return true;
#else
  (void)s; (void)x_ptr; (void)m; (void)k; (void)ldx; (void)out; (void)slot_idx;
  return false;
#endif
}

void nvfp4_prefetch_detile(backend::Stream& s, const MatrixDesc& w, int tokens) {
#if defined(TS_DEVICE_CUDA) && defined(TS_HAVE_CUBLASLT)
  if (tokens < 512 || (tokens < 768 && (w.k & 127) != 0) || w.format != MatrixFormat::kNVFP4 || !w.data || !w.scales ||
      (w.n & 127) != 0 || (w.k & 63) != 0)
    return;
  auto* ctx = nvfp4_detail::get_cublaslt_fp4_ctx();
  if (!ctx || !ctx->detile_stream || !ctx->ev_start || !ctx->ev_up_ready) return;
  auto align256 = [](size_t x) { return (x + 255u) & ~size_t(255u); };
  const size_t w_fp4_bytes = align256(static_cast<size_t>(w.n) * static_cast<size_t>(w.k / 2));
  const size_t w_sc_bytes = align256(static_cast<size_t>(w.n) * static_cast<size_t>(w.k / 16));
  if (w_fp4_bytes + w_sc_bytes > nvfp4_detail::CublasLtFp4Ctx::kWRegionBytes) return;
  cudaStream_t cu_stream = static_cast<cudaStream_t>(s.native_handle());
  if (ctx->detile_a_pending) {
    const cudaError_t err = cudaStreamWaitEvent(cu_stream, ctx->ev_up_ready, 0);
    if (err != cudaSuccess) {
      TS_LOG_WARN("nvfp4_prefetch_detile: cudaStreamWaitEvent(pending) failed: %s", cudaGetErrorString(err));
      return;
    }
    ctx->detile_a_pending = false;
  }
  const int steps = w.k / 64;
  const dim3 grid(w.n / 16, backend::div_up(steps, 8));
  uint4* d_w_fp4_a = reinterpret_cast<uint4*>(ctx->scratch + nvfp4_detail::CublasLtFp4Ctx::kXRegionBytes);
  uint32_t* d_w_sc_a = reinterpret_cast<uint32_t*>(ctx->scratch + nvfp4_detail::CublasLtFp4Ctx::kXRegionBytes + w_fp4_bytes);
  cudaError_t err = cudaEventRecord(ctx->ev_start, cu_stream);
  if (err != cudaSuccess) {
    TS_LOG_WARN("nvfp4_prefetch_detile: cudaEventRecord(ev_start) failed: %s", cudaGetErrorString(err));
    return;
  }
  err = cudaStreamWaitEvent(ctx->detile_stream, ctx->ev_start, 0);
  if (err != cudaSuccess) {
    TS_LOG_WARN("nvfp4_prefetch_detile: cudaStreamWaitEvent(detile) failed: %s", cudaGetErrorString(err));
    return;
  }
  nvfp4_detail::nvfp4_detile_w_lt_kernel<<<grid, dim3(256), 0, ctx->detile_stream>>>(
      static_cast<const uint8_t*>(w.data), static_cast<const uint8_t*>(w.scales), steps, d_w_fp4_a, d_w_sc_a);
  err = cudaGetLastError();
  if (err != cudaSuccess) {
    TS_LOG_WARN("nvfp4_prefetch_detile: kernel launch failed: %s", cudaGetErrorString(err));
    return;
  }
  err = cudaEventRecord(ctx->ev_up_ready, ctx->detile_stream);
  if (err != cudaSuccess) {
    TS_LOG_WARN("nvfp4_prefetch_detile: cudaEventRecord(ev_up_ready) failed: %s", cudaGetErrorString(err));
    return;
  }
  ctx->cached_w_codes = static_cast<const uint8_t*>(w.data);
  ctx->cached_w_n = w.n;
  ctx->cached_w_k = w.k;
  ctx->cached_w_slot = 0;
  ctx->detile_a_pending = true;
#else
  (void)s; (void)w; (void)tokens;
#endif
}

#if defined(TS_DEVICE_CUDA) && defined(TS_HAVE_CUBLASLT)
bool nvfp4_cublaslt_bf16_gemm(backend::Stream& s, int m, int n, int k, const void* w, const void* x, int ldx,
                              const void* res, int ld_res, void* y, int ldy) {
  auto* ctx = nvfp4_detail::get_cublaslt_fp4_ctx();
  if (!ctx) return false;
  cublasLtMatmulDesc_t desc = nullptr;
  cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr, layD = nullptr;
  bool ok = false;
  do {
    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) break;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) != CUBLAS_STATUS_SUCCESS) break;
    if (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) != CUBLAS_STATUS_SUCCESS) break;
    const void* c_ptr = res ? res : y;
    const int ldc = res ? ld_res : ldy;
    if (cublasLtMatrixLayoutCreate(&layA, CUDA_R_16BF, k, n, k) != CUBLAS_STATUS_SUCCESS) break;
    if (cublasLtMatrixLayoutCreate(&layB, CUDA_R_16BF, k, m, ldx) != CUBLAS_STATUS_SUCCESS) break;
    if (cublasLtMatrixLayoutCreate(&layC, CUDA_R_16BF, n, m, ldc) != CUBLAS_STATUS_SUCCESS) break;
    if (cublasLtMatrixLayoutCreate(&layD, CUDA_R_16BF, n, m, ldy) != CUBLAS_STATUS_SUCCESS) break;
    // Cache BF16 heuristics using negative m key to avoid colliding with FP4 algo cache entries.
    const nvfp4_detail::LtKey key{-m, n, k, ldc, ldy, res != nullptr};
    cublasLtMatmulAlgo_t algo{};
    bool cached = false;
    {
      std::lock_guard<std::mutex> lock(ctx->algo_mu);
      auto it = ctx->algos.find(key);
      if (it != ctx->algos.end()) {
        algo = it->second;
        cached = true;
      }
    }
    if (!cached) {
      cublasLtMatmulPreference_t pref = nullptr;
      if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) break;
      size_t ws_sz = nvfp4_detail::CublasLtFp4Ctx::kWsBytes;
      const cublasStatus_t pref_err =
          cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz));
      cublasLtMatmulHeuristicResult_t hres{};
      int found = 0;
      const cublasStatus_t st =
          (pref_err == CUBLAS_STATUS_SUCCESS)
              ? cublasLtMatmulAlgoGetHeuristic(ctx->handle, desc, layA, layB, layC, layD, pref, 1, &hres, &found)
              : pref_err;
      const cublasStatus_t d_err = cublasLtMatmulPreferenceDestroy(pref);
      if (d_err != CUBLAS_STATUS_SUCCESS) {
        TS_LOG_WARN("nvfp4_cublaslt_bf16_gemm: cublasLtMatmulPreferenceDestroy failed (%d)", static_cast<int>(d_err));
      }
      if (st != CUBLAS_STATUS_SUCCESS || found == 0) break;
      algo = hres.algo;
      std::lock_guard<std::mutex> lock(ctx->algo_mu);
      ctx->algos[key] = algo;
    }
    float one = 1.0f, beta = res ? 1.0f : 0.0f;
    cudaStream_t cu_stream = static_cast<cudaStream_t>(s.native_handle());
    if (cublasLtMatmul(ctx->handle, desc, &one, w, layA, x, layB, &beta, c_ptr, layC, y, layD, &algo, ctx->ws,
                       nvfp4_detail::CublasLtFp4Ctx::kWsBytes, cu_stream) != CUBLAS_STATUS_SUCCESS) {
      break;
    }
    ok = true;
  } while (false);
  if (layD) cublasLtMatrixLayoutDestroy(layD);
  if (layC) cublasLtMatrixLayoutDestroy(layC);
  if (layB) cublasLtMatrixLayoutDestroy(layB);
  if (layA) cublasLtMatrixLayoutDestroy(layA);
  if (desc) cublasLtMatmulDescDestroy(desc);
  return ok;
}
#endif

}  // namespace blocks
}  // namespace ts
