// Prefill experts: grouped FP16 WMMA GEMMs over the dispatch tiles (<= 64 pairs of one expert).
//
// Workgroup = (one dispatch tile) x (128 weight rows = 8 T16 bands); 8 waves, wave w owns band w and all
// 64 tile rows (4 x 16 x 16 WMMA output tiles). K advances by 64 per step:
//  - A (the tile's inputs): gathered rows (gate_up: moe_x rows of the tile's tokens; down: the tile's act
//    rows, contiguous in sorted order), bf16 -> fp16, staged through double-buffered LDS.
//  - B (weights): each lane reads its band row's T16 chunks straight from global memory (one 256-byte
//    slab per 16 rows x 32 / 16 k) and turns the codes into fp16 in registers:
//      NVFP4: w16 = fp16(E2M1 * 2^-14) * fp16(blk * gs * 2^14 * C_e), C_e = a power of two near 1 / (448 gs)
//             (one fp16 rounding of the weight: 11 bits; the reference rounds to 8);
//      MXFP8: w16 = E4M3 * 2^-8 (exact); the 2^(s-127) block scale multiplies the WMMA partial of each
//             32-k block (per output column, so per lane).
//  - Epilogue: gate_up: bf16 gate/up, softcapped SwiGLU via a lane shuffle, bf16 act rows (sorted order);
//    down: bf16 o -> expert_out[pair].
// WMMA operand layouts (AMD RDNA3 / RDNA4 ISA guides):
//   gfx12: A/B lane l holds row/column l % 16, K = 8 (l / 16) .. + 7; D lane l holds rows 8 (l / 16) + i.
//   gfx11: A/B lane l holds row/column l % 16, all 16 K (lanes 16..31 repeat); D rows 2 i + l / 16.
#include "backend/device_compat.h"
#include "kernels/moe/moe.h"
#include "kernels/moe/moe_device.h"

namespace ts {
namespace kernels {
namespace moe {
namespace {

using model::ExpertFormat;
constexpr int kThreads = 256;
constexpr int kBM = 64;    // tile rows (pairs)
constexpr int kBN = 128;   // weight rows per workgroup
constexpr int kBK = 64;    // K per step
constexpr int kXStride = kBK + 8;  // halves per LDS row

struct PrefillParams {
  const uint8_t* codes;
  const uint8_t* scales;
  const float* gscale;
  size_t code_plane, scale_plane;
  int rcb, rsb;     // row code / scale bytes
  int K;            // reduction length (2304 or 1152)
  const int32_t* num_tiles;
  const int32_t* tile_expert;
  const int32_t* tile_begin;
  const int32_t* tile_len;
  const int32_t* sorted_pair;
  const uint16_t* x;  // bf16; gate_up: [tokens][2304] gathered by token; down: [pairs][1152] by sorted row
  uint16_t* out;      // gate_up: act [pairs][1152]; down: expert_out [pairs][2304]
};

// 8 bf16 -> 8 fp16 (natural order), packed in 4 words.
TS_DEVICE dev::u32x4_t bf16x8_to_f16(dev::u32x4_t v) {
  dev::u32x4_t r;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t lo = dev::float_to_half(__uint_as_float(v[i] << 16));
    const uint32_t hi = dev::float_to_half(__uint_as_float(v[i] & 0xffff0000u));
    r[i] = lo | (hi << 16);
  }
  return r;
}

// NVFP4 word (8 codes, k ascending) -> 4 fp16 pairs, natural order, each code as E2M1 * 2^-14.
TS_DEVICE void e2m1_word_f16(uint32_t q, uint32_t out[4]) {
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t b = q >> (8 * j);
    out[j] = ((b << 9) & 0x0e00u) | ((b << 12) & 0x8000u) | ((b << 21) & 0x0e000000u) | ((b << 24) & 0x80000000u);
  }
}
// MXFP8 word (4 codes) -> 2 fp16 pairs, natural order, each as E4M3 * 2^-8.
TS_DEVICE void e4m3_word_f16(uint32_t q, uint32_t out[2]) {
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const uint32_t b = q >> (16 * j);
    out[j] = ((b << 7) & 0x3f80u) | ((b << 8) & 0x8000u) | ((b << 15) & 0x3f800000u) | ((b << 16) & 0x80000000u);
  }
}

TS_DEVICE uint32_t mul_pk(uint32_t a, uint32_t s2) {
#if defined(TS_DEVICE_CUDA)
  return ts_bit_cast<uint32_t>(__hmul2(ts_bit_cast<__half2>(a), ts_bit_cast<__half2>(s2)));
#else
  return __builtin_bit_cast(uint32_t, __builtin_bit_cast(dev::half2_t, a) * __builtin_bit_cast(dev::half2_t, s2));
#endif
}

#if defined(TS_MOE_GFX12) || defined(TS_DEVICE_CUDA)
using AOp = dev::half8_t;
TS_DEVICE dev::float8_t wmma(AOp a, AOp b, dev::float8_t c) {
#if defined(TS_DEVICE_CUDA)
  return ts_wmma_f16_16x16x16(a, b, c);
#else
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#endif
}
constexpr int kOpWords = 4;
#else
using AOp = dev::half16_t;
TS_DEVICE dev::float8_t wmma(AOp a, AOp b, dev::float8_t c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c); }
constexpr int kOpWords = 8;
#endif

template <int N>
TS_DEVICE AOp as_op(const uint32_t (&w)[N]) {
  static_assert(N == kOpWords, "operand size");
  AOp r;
  dev::half2_t* h = reinterpret_cast<dev::half2_t*>(&r);
#pragma unroll
  for (int i = 0; i < N; ++i) h[i] = __builtin_bit_cast(dev::half2_t, w[i]);
  return r;
}

// A operand of row tile m, k16 sub-step ks, from the staged fp16 rows.
TS_DEVICE AOp load_a_op(const uint32_t (*xb)[kXStride / 2], int m, int ks, int r, int hl) {
  uint32_t aw[kOpWords];
  const uint32_t* row = xb[m * 16 + r];
#if defined(TS_MOE_GFX12) || defined(TS_DEVICE_CUDA)
  const dev::u32x4_t v = *reinterpret_cast<const dev::u32x4_t*>(row + ks * 8 + hl * 4);
  aw[0] = v[0], aw[1] = v[1], aw[2] = v[2], aw[3] = v[3];
#else
  (void)hl;
  const dev::u32x4_t v0 = *reinterpret_cast<const dev::u32x4_t*>(row + ks * 8);
  const dev::u32x4_t v1 = *reinterpret_cast<const dev::u32x4_t*>(row + ks * 8 + 4);
  aw[0] = v0[0], aw[1] = v0[1], aw[2] = v0[2], aw[3] = v0[3];
  aw[4] = v1[0], aw[5] = v1[1], aw[6] = v1[2], aw[7] = v1[3];
#endif
  return as_op(aw);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
#define TS_CUDA_FP4_MMA 1
#else
#define TS_CUDA_FP4_MMA 0
#endif

#if TS_CUDA_FP4_MMA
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

TS_DEVICE uint8_t cvt_f32_to_ue4m3(float x) {
  uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n"
      : "=h"(out)
      : "f"(x), "f"(0.0f));
  return static_cast<uint8_t>(out & 0x7fu);
}
#endif

template <ExpertFormat F, bool kGateUp>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) prefill_kernel(PrefillParams p) {
#if TS_CUDA_FP4_MMA
  if constexpr (F == ExpertFormat::kNvfp4) {
    // Blackwell sm_120a native FP4 Tensor Core path (m16n8k64.kind::mxf4nvf4.block_scale).
    // A is quantized on the fly per 16-element block to e2m1 + ue4m3 scale in LDS;
    // B codes and ue4m3 scales are consumed directly from global memory with zero dequant.
    TS_SHARED uint32_t xs_fp4[2][kBM][8];  // 64 rows x 64 e2m1 = 64 x 8 u32 (2 KB per buf)
    TS_SHARED uint8_t xs_sc[2][kBM][4];    // 64 rows x 4 ue4m3 block scales (256 B per buf)
    const int tile = static_cast<int>(ts_block_y());
    if (tile >= *p.num_tiles) return;
    const int e = p.tile_expert[tile];
    const int b0 = p.tile_begin[tile];
    const int len = p.tile_len[tile];
    const int tid = static_cast<int>(ts_thread_x());
    const int warp = static_cast<int>(ts_warp());
    const int lane = static_cast<int>(ts_lane());
    const int band = static_cast<int>(ts_block_x()) * (kBN / 16) + warp;
    const int g_lane = lane >> 2;
    const int t4_lane = lane & 3;

    const int arow = tid >> 2;
    const int ablk = tid & 3;  // 0..3 -> 16-element block
    const uint16_t* asrc = nullptr;
    if (arow < len) {
      const int64_t row = kGateUp ? (p.sorted_pair[b0 + arow] >> 3) : (b0 + arow);
      asrc = p.x + row * p.K + ablk * 16;
    }
    auto load_a = [&](int k0, dev::u32x4_t v[2]) {
      if (asrc) {
        v[0] = *reinterpret_cast<const dev::u32x4_t*>(asrc + k0);
        v[1] = *reinterpret_cast<const dev::u32x4_t*>(asrc + k0 + 8);
      } else {
        v[0] = v[1] = dev::u32x4_t{0, 0, 0, 0};
      }
    };
    auto store_a_fp4 = [&](int buf, const dev::u32x4_t v[2]) {
      float f0[8], f1[8];
      float amax = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        f0[2 * i] = __uint_as_float(v[0][i] << 16);
        f0[2 * i + 1] = __uint_as_float(v[0][i] & 0xffff0000u);
        f1[2 * i] = __uint_as_float(v[1][i] << 16);
        f1[2 * i + 1] = __uint_as_float(v[1][i] & 0xffff0000u);
        amax = fmaxf(amax, fmaxf(fabsf(f0[2 * i]), fabsf(f0[2 * i + 1])));
        amax = fmaxf(amax, fmaxf(fabsf(f1[2 * i]), fabsf(f1[2 * i + 1])));
      }
      const uint8_t sc_b = amax > 0.0f ? cvt_f32_to_ue4m3(amax * (1.0f / 6.0f)) : 0u;
      const float sc_q = dev::e4m3_scaled(sc_b) * 256.0f;
      const float inv_sc = sc_q > 0.0f ? (1.0f / sc_q) : 0.0f;
      xs_fp4[buf][arow][ablk * 2] = cvt_f32x8_to_e2m1x8(f0, inv_sc);
      xs_fp4[buf][arow][ablk * 2 + 1] = cvt_f32x8_to_e2m1x8(f1, inv_sc);
      xs_sc[buf][arow][ablk] = sc_b;
    };

    const uint8_t* cband_base = p.codes + e * p.code_plane + static_cast<size_t>(band) * 16 * p.rcb;
    const uint8_t* sband_base = p.scales + e * p.scale_plane + static_cast<size_t>(band) * 16 * p.rsb;
    const float out_scale = p.gscale[e];

    dev::float8_t acc[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) acc[m] = dev::float8_t{0, 0, 0, 0, 0, 0, 0, 0};

    const int steps = p.K / kBK;
    dev::u32x4_t av[2];
    load_a(0, av);
    store_a_fp4(0, av);
    ts_barrier();
    for (int st = 0; st < steps; ++st) {
      const int buf = st & 1;
      if (st + 1 < steps) load_a((st + 1) * kBK, av);
      const uint8_t* cb0 = cband_base + static_cast<size_t>(st * 2) * 256;
      const uint32_t b_lo0 = *reinterpret_cast<const uint32_t*>(cb0 + g_lane * 16 + t4_lane * 4);
      const uint32_t b_lo1 = *reinterpret_cast<const uint32_t*>(cb0 + 256 + g_lane * 16 + t4_lane * 4);
      const uint32_t b_hi0 = *reinterpret_cast<const uint32_t*>(cb0 + (g_lane + 8) * 16 + t4_lane * 4);
      const uint32_t b_hi1 = *reinterpret_cast<const uint32_t*>(cb0 + 256 + (g_lane + 8) * 16 + t4_lane * 4);
      const uint32_t sfb_lo = *reinterpret_cast<const uint32_t*>(sband_base + st * 64 + g_lane * 4);
      const uint32_t sfb_hi = *reinterpret_cast<const uint32_t*>(sband_base + st * 64 + (g_lane + 8) * 4);
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const uint32_t a0 = xs_fp4[buf][m * 16 + g_lane][t4_lane];
        const uint32_t a1 = xs_fp4[buf][m * 16 + g_lane + 8][t4_lane];
        const uint32_t a2 = xs_fp4[buf][m * 16 + g_lane][4 + t4_lane];
        const uint32_t a3 = xs_fp4[buf][m * 16 + g_lane + 8][4 + t4_lane];
        const uint32_t sfa = *reinterpret_cast<const uint32_t*>(xs_sc[buf][m * 16 + g_lane + ((t4_lane & 1) ? 8 : 0)]);
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
            "%10, {0, 0}, %11, {0, 0};\n"
            : "+f"(acc[m][0]), "+f"(acc[m][1]), "+f"(acc[m][2]), "+f"(acc[m][3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b_lo0), "r"(b_lo1), "r"(sfa), "r"(sfb_lo));
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
            "%10, {0, 0}, %11, {0, 0};\n"
            : "+f"(acc[m][4]), "+f"(acc[m][5]), "+f"(acc[m][6]), "+f"(acc[m][7])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b_hi0), "r"(b_hi1), "r"(sfa), "r"(sfb_hi));
      }
      if (st + 1 < steps) store_a_fp4(buf ^ 1, av);
      ts_barrier();
    }

#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const int r0 = m * 16 + g_lane;
      const int r1 = r0 + 8;
      if constexpr (kGateUp) {
        auto emit_gu = [&](int tm, int inter_col, float g_acc, float u_acc) {
          if (tm < len) {
            const float gv = dev::bf16_round(g_acc * out_scale);
            const float uv = dev::bf16_round(u_acc * out_scale);
            const float a = dev::bf16_round(dev::swiglu(gv, uv));
            p.out[static_cast<size_t>(b0 + tm) * model::kInter + inter_col] = static_cast<uint16_t>(dev::float_to_bf16(a));
          }
        };
        emit_gu(r0, band * 8 + t4_lane, acc[m][0], acc[m][1]);
        emit_gu(r1, band * 8 + t4_lane, acc[m][2], acc[m][3]);
        emit_gu(r0, band * 8 + 4 + t4_lane, acc[m][4], acc[m][5]);
        emit_gu(r1, band * 8 + 4 + t4_lane, acc[m][6], acc[m][7]);
      } else {
        auto emit_dn = [&](int tm, int h_col, float a0, float a1) {
          if (tm < len) {
            const int pair = p.sorted_pair[b0 + tm];
            const float v0 = dev::bf16_round(a0 * out_scale);
            const float v1 = dev::bf16_round(a1 * out_scale);
            p.out[static_cast<size_t>(pair) * model::kHidden + h_col] = static_cast<uint16_t>(dev::float_to_bf16(v0));
            p.out[static_cast<size_t>(pair) * model::kHidden + h_col + 1] = static_cast<uint16_t>(dev::float_to_bf16(v1));
          }
        };
        emit_dn(r0, band * 16 + 2 * t4_lane, acc[m][0], acc[m][1]);
        emit_dn(r1, band * 16 + 2 * t4_lane, acc[m][2], acc[m][3]);
        emit_dn(r0, band * 16 + 8 + 2 * t4_lane, acc[m][4], acc[m][5]);
        emit_dn(r1, band * 16 + 8 + 2 * t4_lane, acc[m][6], acc[m][7]);
      }
    }
    return;
  }
#endif
  TS_SHARED uint32_t xs[2][kBM][kXStride / 2];
  const int tile = static_cast<int>(ts_block_y());
  if (tile >= *p.num_tiles) return;
  const int e = p.tile_expert[tile];
  const int b0 = p.tile_begin[tile];
  const int len = p.tile_len[tile];
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = static_cast<int>(ts_warp());
  const int lane = static_cast<int>(ts_lane());
  const int band = static_cast<int>(ts_block_x()) * (kBN / 16) + warp;
  const int r = lane & 15;
  const int hl = lane >> 4;

  // A staging: thread -> (row tid / 4, 16 k at (tid % 4) * 16).
  const int arow = tid >> 2;
  const int ak = (tid & 3) * 16;
  const uint16_t* asrc = nullptr;
  if (arow < len) {
    const int64_t row = kGateUp ? (p.sorted_pair[b0 + arow] >> 3) : (b0 + arow);
    asrc = p.x + row * p.K + ak;
  }
  auto load_a = [&](int k0, dev::u32x4_t v[2]) {
    if (asrc) {
      v[0] = *reinterpret_cast<const dev::u32x4_t*>(asrc + k0);
      v[1] = *reinterpret_cast<const dev::u32x4_t*>(asrc + k0 + 8);
    } else {
      v[0] = v[1] = dev::u32x4_t{0, 0, 0, 0};
    }
  };
  auto store_a = [&](int buf, const dev::u32x4_t v[2]) {
    *reinterpret_cast<dev::u32x4_t*>(&xs[buf][arow][ak / 2]) = bf16x8_to_f16(v[0]);
    *reinterpret_cast<dev::u32x4_t*>(&xs[buf][arow][ak / 2 + 4]) = bf16x8_to_f16(v[1]);
  };

#if defined(TS_DEVICE_CUDA)
  const int g_lane = lane >> 2;
  const int t4_lane = lane & 3;
  const uint8_t* cband_base = p.codes + e * p.code_plane + static_cast<size_t>(band) * 16 * p.rcb;
  const uint8_t* sband_base = p.scales + e * p.scale_plane + static_cast<size_t>(band) * 16 * p.rsb;
#else
  const uint8_t* cband = p.codes + e * p.code_plane + static_cast<size_t>(band) * 16 * p.rcb + r * 16;
  const uint8_t* sband = p.scales + e * p.scale_plane + static_cast<size_t>(band) * 16 * p.rsb + r * 4;
#endif
  // NVFP4: fp16 block-scale factor gs * 2^14 * C with C = 2^-ilogb(448 gs); the output undoes C.
  float sfac = 1.0f, out_scale = 256.0f;
  if constexpr (F == ExpertFormat::kNvfp4) {
    const float gs = p.gscale[e];
    const int ex = ilogbf(448.0f * gs);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
    sfac = gs * ldexpf(1.0f, -ex);
#else
    sfac = gs * 16384.0f * ldexpf(1.0f, -ex);
#endif
    out_scale = ldexpf(1.0f, ex);
  }

  dev::float8_t acc[4];
#pragma unroll
  for (int m = 0; m < 4; ++m) acc[m] = dev::float8_t{0, 0, 0, 0, 0, 0, 0, 0};

  const int steps = p.K / kBK;
  dev::u32x4_t av[2];
  load_a(0, av);
  store_a(0, av);
  ts_barrier();
  for (int st = 0; st < steps; ++st) {
    const int buf = st & 1;
    if (st + 1 < steps) load_a((st + 1) * kBK, av);
#if defined(TS_DEVICE_CUDA)
    auto mma_step = [&](int ks, uint32_t b_lo0, uint32_t b_lo1, uint32_t b_hi0, uint32_t b_hi1, dev::float8_t (&dst)[4]) {
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const uint32_t a0 = xs[buf][m * 16 + g_lane][ks * 8 + t4_lane];
        const uint32_t a1 = xs[buf][m * 16 + g_lane + 8][ks * 8 + t4_lane];
        const uint32_t a2 = xs[buf][m * 16 + g_lane][ks * 8 + 4 + t4_lane];
        const uint32_t a3 = xs[buf][m * 16 + g_lane + 8][ks * 8 + 4 + t4_lane];
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(dst[m][0]), "+f"(dst[m][1]), "+f"(dst[m][2]), "+f"(dst[m][3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b_lo0), "r"(b_lo1));
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+f"(dst[m][4]), "+f"(dst[m][5]), "+f"(dst[m][6]), "+f"(dst[m][7])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b_hi0), "r"(b_hi1));
      }
    };
    if constexpr (F == ExpertFormat::kNvfp4) {
      const uint32_t sw_lo = *reinterpret_cast<const uint32_t*>(sband_base + st * 64 + g_lane * 4);
      const uint32_t sw_hi = *reinterpret_cast<const uint32_t*>(sband_base + st * 64 + (g_lane + 8) * 4);
      const uint8_t* cb0 = cband_base + static_cast<size_t>(st * 2) * 256;
      const dev::u32x4_t q_lo0 = ts_nt_load(reinterpret_cast<const dev::u32x4_t*>(cb0 + g_lane * 16));
      const dev::u32x4_t q_hi0 = ts_nt_load(reinterpret_cast<const dev::u32x4_t*>(cb0 + (g_lane + 8) * 16));
      const dev::u32x4_t q_lo1 = ts_nt_load(reinterpret_cast<const dev::u32x4_t*>(cb0 + 256 + g_lane * 16));
      const dev::u32x4_t q_hi1 = ts_nt_load(reinterpret_cast<const dev::u32x4_t*>(cb0 + 256 + (g_lane + 8) * 16));
      auto e2m1_byte_f16 = [](uint32_t b) -> uint32_t {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
        uint32_t out;
        const uint16_t b16 = static_cast<uint16_t>(b);
        asm("{ .reg .b8 lo, hi; \n"
            "  mov.b16 {lo, hi}, %1; \n"
            "  cvt.rn.f16x2.e2m1x2 %0, lo; }\n"
            : "=r"(out)
            : "h"(b16));
        return out;
#else
        return ((b << 9) & 0x0e00u) | ((b << 12) & 0x8000u) | ((b << 21) & 0x0e000000u) | ((b << 24) & 0x80000000u);
#endif
      };
      const uint32_t sh = 8u * static_cast<uint32_t>(t4_lane);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const dev::u32x4_t& ql = (ks < 2) ? q_lo0 : q_lo1;
        const dev::u32x4_t& qh = (ks < 2) ? q_hi0 : q_hi1;
        const int w0 = (ks & 1) * 2;
        const uint32_t s16_lo = dev::float_to_half(dev::e4m3_scaled(sw_lo >> (8 * ks)) * 256.0f * sfac);
        const uint32_t s16_hi = dev::float_to_half(dev::e4m3_scaled(sw_hi >> (8 * ks)) * 256.0f * sfac);
        const uint32_t s2_lo = s16_lo | (s16_lo << 16);
        const uint32_t s2_hi = s16_hi | (s16_hi << 16);
        const uint32_t b_lo0 = mul_pk(e2m1_byte_f16((ql[w0] >> sh) & 0xffu), s2_lo);
        const uint32_t b_lo1 = mul_pk(e2m1_byte_f16((ql[w0 + 1] >> sh) & 0xffu), s2_lo);
        const uint32_t b_hi0 = mul_pk(e2m1_byte_f16((qh[w0] >> sh) & 0xffu), s2_hi);
        const uint32_t b_hi1 = mul_pk(e2m1_byte_f16((qh[w0 + 1] >> sh) & 0xffu), s2_hi);
        mma_step(ks, b_lo0, b_lo1, b_hi0, b_hi1, acc);
      }
    }
    if constexpr (F == ExpertFormat::kMxfp8) {
      auto e4m3_pair_f16 = [](uint32_t b) -> uint32_t {
        return ((b << 7) & 0x3f80u) | ((b << 8) & 0x8000u) | ((b << 15) & 0x3f800000u) | ((b << 16) & 0x80000000u);
      };
      const uint32_t sw0 = *reinterpret_cast<const uint32_t*>(sband_base + (st >> 1) * 64 + (2 * t4_lane) * 4) >> (16 * (st & 1));
      const uint32_t sw1 = *reinterpret_cast<const uint32_t*>(sband_base + (st >> 1) * 64 + (2 * t4_lane + 1) * 4) >> (16 * (st & 1));
      const uint32_t sw2 = *reinterpret_cast<const uint32_t*>(sband_base + (st >> 1) * 64 + (8 + 2 * t4_lane) * 4) >> (16 * (st & 1));
      const uint32_t sw3 = *reinterpret_cast<const uint32_t*>(sband_base + (st >> 1) * 64 + (8 + 2 * t4_lane + 1) * 4) >> (16 * (st & 1));
#pragma unroll
      for (int blkp = 0; blkp < 2; ++blkp) {
        const float sc0 = dev::ue8m0(sw0 >> (8 * blkp));
        const float sc1 = dev::ue8m0(sw1 >> (8 * blkp));
        const float sc2 = dev::ue8m0(sw2 >> (8 * blkp));
        const float sc3 = dev::ue8m0(sw3 >> (8 * blkp));
        dev::float8_t part[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) part[m] = dev::float8_t{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          const int ks = 2 * blkp + kk;
          const uint8_t* p_lo = cband_base + static_cast<size_t>(st * 4 + ks) * 256 + g_lane * 16;
          const uint8_t* p_hi = p_lo + 8 * 16;
          const uint32_t b_lo0 = e4m3_pair_f16(*reinterpret_cast<const uint16_t*>(p_lo + 2 * t4_lane));
          const uint32_t b_lo1 = e4m3_pair_f16(*reinterpret_cast<const uint16_t*>(p_lo + 8 + 2 * t4_lane));
          const uint32_t b_hi0 = e4m3_pair_f16(*reinterpret_cast<const uint16_t*>(p_hi + 2 * t4_lane));
          const uint32_t b_hi1 = e4m3_pair_f16(*reinterpret_cast<const uint16_t*>(p_hi + 8 + 2 * t4_lane));
          mma_step(ks, b_lo0, b_lo1, b_hi0, b_hi1, part);
        }
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          acc[m][0] = fmaf(sc0, part[m][0], acc[m][0]);
          acc[m][1] = fmaf(sc1, part[m][1], acc[m][1]);
          acc[m][2] = fmaf(sc0, part[m][2], acc[m][2]);
          acc[m][3] = fmaf(sc1, part[m][3], acc[m][3]);
          acc[m][4] = fmaf(sc2, part[m][4], acc[m][4]);
          acc[m][5] = fmaf(sc3, part[m][5], acc[m][5]);
          acc[m][6] = fmaf(sc2, part[m][6], acc[m][6]);
          acc[m][7] = fmaf(sc3, part[m][7], acc[m][7]);
        }
      }
    }
#else
    // B: this lane's row r chunks of the step.
    constexpr int kChunks = F == ExpertFormat::kNvfp4 ? 2 : 4;
    dev::u32x4_t q[kChunks];
#pragma unroll
    for (int c = 0; c < kChunks; ++c)
      q[c] = ts_nt_load(reinterpret_cast<const dev::u32x4_t*>(cband + static_cast<size_t>(st * kChunks + c) * 256));
    uint32_t sw;
    if constexpr (F == ExpertFormat::kNvfp4) {
      sw = *reinterpret_cast<const uint32_t*>(sband + st * 64);  // blocks 4 st .. 4 st + 3
    } else {
      sw = *reinterpret_cast<const uint32_t*>(sband + (st >> 1) * 64) >> (16 * (st & 1));  // blocks 2 st, 2 st + 1
    }
    if constexpr (F == ExpertFormat::kNvfp4) {
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        // B operand of k16 sub-step ks = NVFP4 block 4 st + ks of this lane's row.
        const dev::u32x4_t qc = q[ks >> 1];
        const int kh = ks & 1;
        const float blk = dev::e4m3_scaled(sw >> (8 * ks)) * 256.0f;
        const uint32_t s16 = dev::float_to_half(blk * sfac);
        const uint32_t s2 = s16 | (s16 << 16);
        uint32_t bw[kOpWords];
        uint32_t t4[4];
#if defined(TS_MOE_GFX12)
        e2m1_word_f16(qc[2 * kh + hl], t4);
#pragma unroll
        for (int i = 0; i < 4; ++i) bw[i] = mul_pk(t4[i], s2);
#else
        e2m1_word_f16(qc[2 * kh], t4);
#pragma unroll
        for (int i = 0; i < 4; ++i) bw[i] = mul_pk(t4[i], s2);
        e2m1_word_f16(qc[2 * kh + 1], t4);
#pragma unroll
        for (int i = 0; i < 4; ++i) bw[4 + i] = mul_pk(t4[i], s2);
#endif
        const AOp b = as_op(bw);
#pragma unroll
        for (int m = 0; m < 4; ++m) acc[m] = wmma(load_a_op(xs[buf], m, ks, r, hl), b, acc[m]);
      }
    }
    if constexpr (F == ExpertFormat::kMxfp8) {
      // MXFP8: one partial per 32-k block (sub-steps 2 blkp, 2 blkp + 1), times the block scale.
#pragma unroll
      for (int blkp = 0; blkp < 2; ++blkp) {
        const float sc = dev::ue8m0(sw >> (8 * blkp));
        dev::float8_t part[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) part[m] = dev::float8_t{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          const int ks = 2 * blkp + kk;
          const dev::u32x4_t qc = q[ks];
          uint32_t bw[kOpWords];
#if defined(TS_MOE_GFX12)
          uint32_t t2[2];
          e4m3_word_f16(qc[2 * hl], t2);
          bw[0] = t2[0], bw[1] = t2[1];
          e4m3_word_f16(qc[2 * hl + 1], t2);
          bw[2] = t2[0], bw[3] = t2[1];
#else
          uint32_t t2[2];
#pragma unroll
          for (int w = 0; w < 4; ++w) {
            e4m3_word_f16(qc[w], t2);
            bw[2 * w] = t2[0], bw[2 * w + 1] = t2[1];
          }
#endif
          const AOp b = as_op(bw);
#pragma unroll
          for (int m = 0; m < 4; ++m) part[m] = wmma(load_a_op(xs[buf], m, ks, r, hl), b, part[m]);
        }
#pragma unroll
        for (int m = 0; m < 4; ++m)
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[m][i] = fmaf(sc, part[m][i], acc[m][i]);
      }
    }
#endif
    if (st + 1 < steps) store_a(buf ^ 1, av);
    ts_barrier();
  }

  // Epilogue.
#if defined(TS_DEVICE_CUDA)
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const int r0 = m * 16 + g_lane;
    const int r1 = r0 + 8;
    if constexpr (kGateUp) {
      auto emit_gu = [&](int tm, int inter_col, float g_acc, float u_acc) {
        if (tm < len) {
          const float gv = dev::bf16_round(g_acc * out_scale);
          const float uv = dev::bf16_round(u_acc * out_scale);
          const float a = dev::bf16_round(dev::swiglu(gv, uv));
          p.out[static_cast<size_t>(b0 + tm) * model::kInter + inter_col] = static_cast<uint16_t>(dev::float_to_bf16(a));
        }
      };
      emit_gu(r0, band * 8 + t4_lane, acc[m][0], acc[m][1]);
      emit_gu(r1, band * 8 + t4_lane, acc[m][2], acc[m][3]);
      emit_gu(r0, band * 8 + 4 + t4_lane, acc[m][4], acc[m][5]);
      emit_gu(r1, band * 8 + 4 + t4_lane, acc[m][6], acc[m][7]);
    } else {
      auto emit_dn = [&](int tm, int h_col, float a0, float a1) {
        if (tm < len) {
          const int pair = p.sorted_pair[b0 + tm];
          const float v0 = dev::bf16_round(a0 * out_scale);
          const float v1 = dev::bf16_round(a1 * out_scale);
          p.out[static_cast<size_t>(pair) * model::kHidden + h_col] = static_cast<uint16_t>(dev::float_to_bf16(v0));
          p.out[static_cast<size_t>(pair) * model::kHidden + h_col + 1] = static_cast<uint16_t>(dev::float_to_bf16(v1));
        }
      };
      emit_dn(r0, band * 16 + 2 * t4_lane, acc[m][0], acc[m][1]);
      emit_dn(r1, band * 16 + 2 * t4_lane, acc[m][2], acc[m][3]);
      emit_dn(r0, band * 16 + 8 + 2 * t4_lane, acc[m][4], acc[m][5]);
      emit_dn(r1, band * 16 + 8 + 2 * t4_lane, acc[m][6], acc[m][7]);
    }
  }
#else
  // Lane l holds column (weight row) 16 band + r and tile rows tm(m, i).
#pragma unroll
  for (int m = 0; m < 4; ++m) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#if defined(TS_MOE_GFX12)
      const int tm = m * 16 + 8 * hl + i;
#else
      const int tm = m * 16 + 2 * i + hl;
#endif
      const float v = dev::bf16_round(acc[m][i] * out_scale);
      if constexpr (kGateUp) {
        const float other = ts_shfl_xor(v, 1);
        if (tm < len && (r & 1) == 0) {
          const float a = dev::bf16_round(dev::swiglu(v, other));
          p.out[static_cast<size_t>(b0 + tm) * model::kInter + band * 8 + (r >> 1)] = static_cast<uint16_t>(dev::float_to_bf16(a));
        }
      } else {
        if (tm < len) {
          const int pair = p.sorted_pair[b0 + tm];
          p.out[static_cast<size_t>(pair) * model::kHidden + band * 16 + r] = static_cast<uint16_t>(dev::float_to_bf16(v));
        }
      }
    }
  }
#endif
}

Status check(const model::ExpertMatrix& m, int rows, int cols, const model::MoeDispatch& d, const ExpertsPrefillArgs& a,
             const char* what) {
  if (!m.codes || !m.scales || m.rows != rows || m.cols != cols) return invalid_argument("%s: bad expert matrix", what);
  if (m.format == ExpertFormat::kNvfp4 && !m.gscale) return invalid_argument("%s: NVFP4 needs gscale", what);
  if (!d.num_tiles || !d.tile_expert || !d.tile_begin || !d.tile_len || !d.sorted_pair || d.max_tiles <= 0)
    return invalid_argument("%s: dispatch arrays are null", what);
  if (d.tile_tokens < 1 || d.tile_tokens > kBM) return invalid_argument("%s: tile_tokens %d not in 1..%d", what, d.tile_tokens, kBM);
  if (a.tokens <= 0) return invalid_argument("%s: tokens must be > 0", what);
  return Status::ok();
}

PrefillParams params(const model::ExpertMatrix& m, const model::MoeDispatch& d, const uint16_t* x, uint16_t* out) {
  PrefillParams p{};
  p.codes = m.codes;
  p.scales = m.scales;
  p.gscale = m.gscale;
  p.code_plane = m.code_plane();
  p.scale_plane = m.scale_plane();
  p.rcb = model::expert_row_code_bytes(m.format, m.cols);
  p.rsb = model::expert_row_scale_bytes(m.format, m.cols);
  p.K = m.cols;
  p.num_tiles = d.num_tiles;
  p.tile_expert = d.tile_expert;
  p.tile_begin = d.tile_begin;
  p.tile_len = d.tile_len;
  p.sorted_pair = d.sorted_pair;
  p.x = x;
  p.out = out;
  return p;
}

}  // namespace

Status gate_up_prefill(backend::Stream& stream, const ExpertsPrefillArgs& a) {
  Status st = check(a.w.w13, model::kW13Rows, model::kHidden, a.dispatch, a, "gate_up_prefill");
  if (!st.is_ok()) return st;
  if (!a.x || !a.act) return invalid_argument("gate_up_prefill: x and act are required");
  const PrefillParams p = params(a.w.w13, a.dispatch, a.x, a.act);
  const dim3 grid(model::kW13Rows / kBN, a.dispatch.max_tiles);
  return a.w.w13.format == ExpertFormat::kNvfp4
             ? TS_LAUNCH((prefill_kernel<ExpertFormat::kNvfp4, true>), grid, dim3(kThreads), 0, stream, p)
             : TS_LAUNCH((prefill_kernel<ExpertFormat::kMxfp8, true>), grid, dim3(kThreads), 0, stream, p);
}

Status down_prefill(backend::Stream& stream, const ExpertsPrefillArgs& a) {
  Status st = check(a.w.w2, model::kHidden, model::kInter, a.dispatch, a, "down_prefill");
  if (!st.is_ok()) return st;
  if (!a.act || !a.expert_out) return invalid_argument("down_prefill: act and expert_out are required");
  const PrefillParams p = params(a.w.w2, a.dispatch, a.act, a.expert_out);
  const dim3 grid(model::kHidden / kBN, a.dispatch.max_tiles);
  return a.w.w2.format == ExpertFormat::kNvfp4
             ? TS_LAUNCH((prefill_kernel<ExpertFormat::kNvfp4, false>), grid, dim3(kThreads), 0, stream, p)
             : TS_LAUNCH((prefill_kernel<ExpertFormat::kMxfp8, false>), grid, dim3(kThreads), 0, stream, p);
}

}  // namespace moe
}  // namespace kernels
}  // namespace ts
