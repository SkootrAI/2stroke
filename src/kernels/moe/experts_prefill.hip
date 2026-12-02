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
  return __builtin_bit_cast(uint32_t, __builtin_bit_cast(dev::half2_t, a) * __builtin_bit_cast(dev::half2_t, s2));
}

#if defined(TS_MOE_GFX12)
using AOp = dev::half8_t;
TS_DEVICE dev::float8_t wmma(AOp a, AOp b, dev::float8_t c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c); }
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
#if defined(TS_MOE_GFX12)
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

template <ExpertFormat F, bool kGateUp>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) prefill_kernel(PrefillParams p) {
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

  const uint8_t* cband = p.codes + e * p.code_plane + static_cast<size_t>(band) * 16 * p.rcb + r * 16;
  const uint8_t* sband = p.scales + e * p.scale_plane + static_cast<size_t>(band) * 16 * p.rsb + r * 4;
  // NVFP4: fp16 block-scale factor gs * 2^14 * C with C = 2^-ilogb(448 gs); the output undoes C.
  float sfac = 1.0f, out_scale = 256.0f;
  if constexpr (F == ExpertFormat::kNvfp4) {
    const float gs = p.gscale[e];
    const int ex = ilogbf(448.0f * gs);
    sfac = gs * 16384.0f * ldexpf(1.0f, -ex);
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
    // B: this lane's row r chunks of the step.
    constexpr int kChunks = F == ExpertFormat::kNvfp4 ? 2 : 4;
    dev::u32x4_t q[kChunks];
#pragma unroll
    for (int c = 0; c < kChunks; ++c)
      q[c] = __builtin_nontemporal_load(reinterpret_cast<const dev::u32x4_t*>(cband + static_cast<size_t>(st * kChunks + c) * 256));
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
    if (st + 1 < steps) store_a(buf ^ 1, av);
    ts_barrier();
  }

  // Epilogue. Lane l holds column (weight row) 16 band + r and tile rows tm(m, i).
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
