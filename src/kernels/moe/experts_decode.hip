// Decode experts: GEMVs over T16 expert bands for the tokens of each dispatch tile.
//
// Work split. A wave owns one 16-row band of one expert matrix. Lane l takes row l % 16 and the
// column chunks of parity l / 16, so each 16-byte load of the wave reads 512 contiguous bytes (two
// T16 chunks of all 16 rows). The lane turns its 32 (NVFP4) or 16 (MXFP8) codes into FP16 pairs with
// bit operations (moe_device.h) once, then runs v_dot2_f32_f16 against every token of the tile; a
// block scale multiplies the block's partial sum, the global scale the row sum. The two lanes of a row
// add their halves with one shuffle.
//
//  - gate_up_decode: workgroup = 8 bands of W13 for one dispatch tile (grid 18 x max_tiles). Rows 2i
//    and 2i + 1 (gate / up of channel i) sit in adjacent lanes, so the SwiGLU is one more shuffle.
//  - down_combine_decode: workgroup = one band of W2 (16 output channels) for ALL tiles (grid 144); its
//    8 waves take the tiles round robin and leave o in LDS, then the workgroup sums the 8 contributions
//    of each token in ascending expert order and applies mlp_sconv and the residual. No atomics, so the
//    result does not depend on scheduling.
//  - route_gate_up_decode (one token row): the router and gate_up as ONE launch. Workgroups take dynamic
//    tickets; tickets 0..15 compute 8 router logits each (moe::route's arithmetic), the last of them selects
//    the top 8 and writes the dispatch, then raises a ready word; the other tickets are gate_up workgroups
//    that wait for it. Same results as route_x + gate_up_decode, bit for bit.
#include "backend/device_compat.h"
#include "kernels/moe/moe.h"
#include "kernels/moe/moe_device.h"
#include "kernels/moe/route_device.h"

namespace ts {
namespace kernels {
namespace moe {
namespace {

using model::ExpertFormat;
constexpr int kThreads = 256;
constexpr int kWaves = kThreads / TS_WARP_SIZE;
#if defined(TWOSTROKE_HAVE_CUDA)
constexpr int kGateUpThreads = 64;
#else
constexpr int kGateUpThreads = 256;
#endif
constexpr int kGateUpWaves = kGateUpThreads / TS_WARP_SIZE;
constexpr int kTileMax = 16;  // tokens per decode tile (MoeDispatch::tile_tokens)

struct TileView {
  const int32_t* num_tiles;
  const int32_t* tile_expert;
  const int32_t* tile_begin;
  const int32_t* tile_len;
  const int32_t* sorted_pair;
};

struct MatView {
  const uint8_t* codes;
  const uint8_t* scales;
  const float* gscale;
  size_t code_plane;
  size_t scale_plane;
};

// Codes per row in 16-byte chunks: W13 2304 columns, W2 1152.
template <ExpertFormat F, int COLS>
struct Shape {
  static constexpr int kRowCodeBytes = F == ExpertFormat::kNvfp4 ? COLS / 2 : COLS;
  static constexpr int kRowScaleBytes = COLS / (F == ExpertFormat::kNvfp4 ? 16 : 32);
  static constexpr int kLoads = kRowCodeBytes / 32;   // wave loads per band (2 chunks each)
  static constexpr int kKPerChunk = F == ExpertFormat::kNvfp4 ? 32 : 16;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
#define TS_CUDA_FP4_CVT 1
#else
#define TS_CUDA_FP4_CVT 0
#endif

// Partial row sums of one band for the tokens xrow[0..len-1]: lane result before the final scale.
// x rows are FP16 pair order, COLS wide.
template <ExpertFormat F, int COLS, int MT>
TS_DEVICE void band_dot(const uint8_t* TS_RESTRICT cband, const uint8_t* TS_RESTRICT sband, const uint16_t* const* xrow,
                        int len, float acc[MT]) {
  using S = Shape<F, COLS>;
  const int lane = static_cast<int>(ts_lane());
  const int r = lane & 15;
  const int h = lane >> 4;
  const uint8_t* cp = cband + lane * 16;
#pragma unroll
  for (int t = 0; t < MT; ++t) acc[t] = 0.0f;

#pragma unroll 2
  for (int i = 0; i < S::kLoads; ++i) {
    const dev::u32x4_t q = ts_nt_load(reinterpret_cast<const dev::u32x4_t*>(cp + static_cast<size_t>(i) * 512));
    const int chunk = 2 * i + h;
    const int k0 = chunk * S::kKPerChunk;
    if constexpr (F == ExpertFormat::kNvfp4) {
      // Scale word i of row r holds blocks 4i..4i+3; this lane's chunk 2i + h has blocks 2(2i+h), +1.
      const uint32_t sw = *reinterpret_cast<const uint32_t*>(sband + i * 64 + r * 4);
      const float s0 = dev::e4m3_scaled(sw >> (16 * h));
      const float s1 = dev::e4m3_scaled(sw >> (16 * h + 8));
#if TS_CUDA_FP4_CVT
      uint32_t p[16];
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        uint32_t r0, r1, r2, r3;
        asm("{ .reg .b8 b0, b1, b2, b3; \n"
            "  mov.b32 {b0, b1, b2, b3}, %4; \n"
            "  cvt.rn.f16x2.e2m1x2 %0, b0; \n"
            "  cvt.rn.f16x2.e2m1x2 %1, b1; \n"
            "  cvt.rn.f16x2.e2m1x2 %2, b2; \n"
            "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
            : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
            : "r"(q[w]));
        p[w * 4 + 0] = __byte_perm(r0, r2, 0x5410u);
        p[w * 4 + 1] = __byte_perm(r0, r2, 0x7632u);
        p[w * 4 + 2] = __byte_perm(r1, r3, 0x5410u);
        p[w * 4 + 3] = __byte_perm(r1, r3, 0x7632u);
      }
#else
      uint32_t p[16];
#pragma unroll
      for (int w = 0; w < 4; ++w)
#pragma unroll
        for (int j = 0; j < 4; ++j) p[w * 4 + j] = dev::e2m1_pair(q[w], j);
#endif
#pragma unroll
      for (int t = 0; t < MT; ++t) {
        if (t < len) {
          const dev::u32x4_t* xp = reinterpret_cast<const dev::u32x4_t*>(xrow[t] + k0);
          const dev::u32x4_t x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
          float b0 = 0.0f, b1 = 0.0f;
#pragma unroll
          for (int j = 0; j < 4; ++j) b0 = dev::dot2(p[j], x0[j], b0);
#pragma unroll
          for (int j = 0; j < 4; ++j) b0 = dev::dot2(p[4 + j], x1[j], b0);
#pragma unroll
          for (int j = 0; j < 4; ++j) b1 = dev::dot2(p[8 + j], x2[j], b1);
#pragma unroll
          for (int j = 0; j < 4; ++j) b1 = dev::dot2(p[12 + j], x3[j], b1);
          acc[t] = fmaf(s0, b0, acc[t]);
          acc[t] = fmaf(s1, b1, acc[t]);
        }
      }
    } else {
      // Block i (32 k = chunks 2i, 2i + 1) has scale byte i: word i / 4, byte i % 4.
      const uint32_t sw = *reinterpret_cast<const uint32_t*>(sband + (i >> 2) * 64 + r * 4);
      const float sc = dev::ue8m0(sw >> (8 * (i & 3)));
      uint32_t p[8];
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        p[2 * w] = dev::e4m3_pair0(q[w]);
        p[2 * w + 1] = dev::e4m3_pair1(q[w]);
      }
#pragma unroll
      for (int t = 0; t < MT; ++t) {
        if (t < len) {
          const dev::u32x4_t* xp = reinterpret_cast<const dev::u32x4_t*>(xrow[t] + k0);
          const dev::u32x4_t x0 = xp[0], x1 = xp[1];
          float b = 0.0f;
#pragma unroll
          for (int j = 0; j < 4; ++j) b = dev::dot2(p[j], x0[j], b);
#pragma unroll
          for (int j = 0; j < 4; ++j) b = dev::dot2(p[4 + j], x1[j], b);
          acc[t] = fmaf(sc, b, acc[t]);
        }
      }
    }
  }
}

// The decode act copy is fp16(act * 2^8): |act| < 100, so the values stay below 65504 and act down to
// 2^-22 keeps full FP16 precision (unscaled, everything below 2^-14 would be subnormal).
constexpr float kActScale = 256.0f;

// Row-sum multiplier: NVFP4 undoes 2^-14 (codes) and 2^-8 (block scales) and applies gs; MXFP8 undoes
// 2^-8 (codes). The W2 input carries the act scale.
template <ExpertFormat F, bool kW2>
TS_DEVICE float final_scale(const float* gscale, int e) {
  constexpr float kIn = kW2 ? 1.0f / kActScale : 1.0f;
#if TS_CUDA_FP4_CVT
  if constexpr (F == ExpertFormat::kNvfp4) return gscale[e] * (256.0f * kIn);
#else
  if constexpr (F == ExpertFormat::kNvfp4) return gscale[e] * (4194304.0f * kIn);
#endif
  return 256.0f * kIn;
}

// ---- gate_up --------------------------------------------------------------------------------------------
struct GateUpParams {
  MatView w;
  TileView d;
  const uint16_t* xh;
  uint16_t* act;
  uint16_t* debug_gu;
};

template <ExpertFormat F, int MT>
TS_DEVICE void gate_up_band(const GateUpParams& p, int e, int b0, int len, const uint16_t* const (&xrow)[MT], int bx);

template <ExpertFormat F, int MT>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kGateUpThreads) gate_up_decode_kernel(GateUpParams p) {
  const int tile = static_cast<int>(ts_block_y());
  if (tile >= *p.d.num_tiles) return;
  const int e = p.d.tile_expert[tile];
  const int b0 = p.d.tile_begin[tile];
  const int len = p.d.tile_len[tile];
  const uint16_t* xrow[MT];
#pragma unroll
  for (int t = 0; t < MT; ++t) {
    const int pr = p.d.sorted_pair[b0 + (t < len ? t : 0)];
    xrow[t] = p.xh + static_cast<size_t>(pr >> 3) * model::kHidden;
  }
  gate_up_band<F, MT>(p, e, b0, len, xrow, static_cast<int>(ts_block_x()));
}

// The kGateUpWaves bands of expert e's W13 (one per wave) for the tile's tokens: rows b0 .. b0 + len - 1
// of act, inputs xrow[t]. gate_up_decode_kernel and the fused router + gate_up kernel.
template <ExpertFormat F, int MT>
TS_DEVICE void gate_up_band(const GateUpParams& p, int e, int b0, int len, const uint16_t* const (&xrow)[MT], int bx) {
  using S = Shape<F, model::kHidden>;
  const int band = bx * kGateUpWaves + static_cast<int>(ts_warp());
  const int lane = static_cast<int>(ts_lane());
  const uint8_t* cband = p.w.codes + e * p.w.code_plane + static_cast<size_t>(band) * 16 * S::kRowCodeBytes;
  const uint8_t* sband = p.w.scales + e * p.w.scale_plane + static_cast<size_t>(band) * 16 * S::kRowScaleBytes;
  float acc[MT];
  band_dot<F, model::kHidden, MT>(cband, sband, xrow, len, acc);

  const float fs = final_scale<F, false>(p.w.gscale, e);
  const int r = lane & 15;
#pragma unroll
  for (int t = 0; t < MT; ++t) {
    if (t >= len) break;
    float v = acc[t] * fs;
    v += ts_shfl_xor(v, 16);
    const float vb = dev::bf16_round(v);       // gate (even r) or up (odd r)
    const float other = ts_shfl_xor(vb, 1);
    const size_t row = static_cast<size_t>(b0 + t);
    if (lane < 16) {
      if (p.debug_gu) p.debug_gu[row * model::kW13Rows + band * 16 + r] = static_cast<uint16_t>(dev::float_to_bf16(vb));
      if ((r & 1) == 0) {
        const float a = dev::bf16_round(dev::swiglu(vb, other));
        const int ch = band * 8 + (r >> 1);
        p.act[row * model::kInter + dev::pair_pos<F>(ch)] = static_cast<uint16_t>(dev::float_to_half(a * kActScale));
      }
    }
  }
}

// ---- fused router + gate_up (one token row) ------------------------------------------------------------
constexpr int kRgRouteWgs = model::kExperts / kGateUpWaves;      // router workgroups, kGateUpWaves experts each
constexpr int kRgBandGroups = model::kW13Rows / 16 / kGateUpWaves;  // gate_up workgroups per tile
static_assert(kRgRouteWgs * kGateUpWaves == model::kExperts, "one router logit per wave");
// sync words: [0] ticket, [1] router workgroups done, [2 + i] tile i: expert + 1 (kRgNoTile: the row is not
// routed), [10] workgroups finished. The waiting gate_up workgroups read their expert from their word.
constexpr int kRgSyncWords = 2 + model::kTopK + 1;
constexpr int kRgSyncFin = 2 + model::kTopK;
constexpr uint32_t kRgNoTile = 0x80000000u;

struct RouteGateUpParams {
  GateUpParams gu;
  const uint16_t* x;        // bf16 [1][2304] router input (moe_x)
  const uint16_t* router;   // bf16 [128][2304]
  const float* bias;        // [128]
  float* logits;            // [1][128]
  uint16_t* xh;             // fp16 [1][2304] pair order (gate_up's input)
  const int32_t* live_tokens;
  const int32_t* tok_row;
  model::MoeDispatch d;
  uint32_t* sync;           // kRgSyncWords, zero at rest
};

// Polls *w until it is nonzero (bounded: a broken schedule must not hang the device; it then reads 0).
TS_DEVICE uint32_t rg_wait(const uint32_t* w) {
  uint32_t v = 0;
  for (uint32_t i = 0; i < (1u << 24); ++i) {
    v = ts_atomic_load_relaxed(w);
    if (v != 0) break;
    ts_sleep_short();
  }
  ts_fence_agent_acquire();
  return v;
}

template <ExpertFormat F>
TS_DEVICE void rg_route(const RouteGateUpParams& p, int split) {
  constexpr int H = model::kHidden;
  constexpr int E = model::kExperts;
  constexpr int K8 = model::kTopK;
  TS_SHARED uint32_t xs[H / 2];
  TS_SHARED float selk[E + K8];
  TS_SHARED int last;
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = static_cast<int>(ts_warp());
  const int lane = static_cast<int>(ts_lane());
  const int live = p.live_tokens ? min(*p.live_tokens, 1) : 1;
  const bool lv = 0 < live && (!p.tok_row || p.tok_row[0] >= 0);
  // 1. the input row (8 channels per thread step), and split 0 writes the fp16 pair-order copy
  for (int i = tid; i < H / 8; i += kGateUpThreads) {
    const int c0 = i * 8;
    dev::u32x4_t v{0u, 0u, 0u, 0u};
    if (lv) v = *reinterpret_cast<const dev::u32x4_t*>(p.x + c0);
    *reinterpret_cast<dev::u32x4_t*>(&xs[c0 / 2]) = v;
    if (split == 0 && lv) *reinterpret_cast<dev::u32x4_t*>(p.xh + c0) = dev::bf16x8_to_pair_f16<F>(v);
  }
  ts_barrier();
  // 2. one logit per wave (moe::route's order: 9 groups of 256 channels, then the wave sum)
  {
    const int e = split * kGateUpWaves + warp;
    float acc = 0.0f;
    const uint16_t* wrow = p.router + static_cast<size_t>(e) * H;
#pragma unroll 3
    for (int g = 0; g < H / (8 * TS_WARP_SIZE); ++g) {
      const int c0 = (g * TS_WARP_SIZE + lane) * 8;
      const dev::u32x4_t wv = *reinterpret_cast<const dev::u32x4_t*>(wrow + c0);
      const dev::u32x4_t xv = *reinterpret_cast<const dev::u32x4_t*>(&xs[c0 / 2]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc = fmaf(__uint_as_float(wv[i] << 16), __uint_as_float(xv[i] << 16), acc);
        acc = fmaf(__uint_as_float(wv[i] & 0xffff0000u), __uint_as_float(xv[i] & 0xffff0000u), acc);
      }
    }
    const float v = ts_warp_sum(acc);
    if (lane == 0) p.logits[e] = v;
  }
  ts_fence_device();
  ts_barrier();
  if (tid == 0) last = ts_atomic_fetch_add_acq_rel(p.sync + 1, 1u) == kRgRouteWgs - 1;
  ts_barrier();
  if (!last) return;
  ts_fence_device();
  // 3. the last router workgroup: selection and the one-token dispatch
  if (warp == 0) {
    dev::select_top8(p.bias, p.d.topk_expert, p.d.topk_weight, p.logits, 0, lv, selk, selk + E);
    ts_fence_wave_acquire();
    // Release the gate_up workgroups at once: tile i's word carries its expert.
    if (lane < K8) {
      const uint32_t w = lv ? static_cast<uint32_t>(p.d.topk_expert[lane]) + 1u : kRgNoTile;
      ts_atomic_store_release(p.sync + 2 + lane, w);
    }
  }
  ts_fence_device();
  ts_barrier();
  // One token: its 8 experts (ascending) are 8 tiles of one pair each; pair j is sorted position j.
  for (int i = tid; i <= E; i += kGateUpThreads) {
    int below = 0;
    bool sel = false;
    if (lv)
      for (int j = 0; j < K8; ++j) {
        const int ej = p.d.topk_expert[j];
        below += ej < i ? 1 : 0;
        sel = sel || ej == i;
      }
    p.d.expert_offset[i] = i == E ? (lv ? K8 : 0) : below;
    if (i < E) p.d.expert_count[i] = sel ? 1 : 0;
  }
  if (tid < K8) {
    if (lv) {
      p.d.tile_expert[tid] = p.d.topk_expert[tid];
      p.d.tile_begin[tid] = tid;
      p.d.tile_len[tid] = 1;
    }
    p.d.sorted_pair[tid] = tid;
  }
  if (tid == 0) *p.d.num_tiles = lv ? K8 : 0;
}

template <ExpertFormat F>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kGateUpThreads) route_gate_up_decode_kernel(RouteGateUpParams p) {
  TS_SHARED uint32_t ticket;
  if (ts_thread_x() == 0) ticket = ts_atomic_fetch_add_acq_rel(p.sync, 1u);
  ts_barrier();
  const int id = static_cast<int>(ticket);
  if (id < kRgRouteWgs) {
    rg_route<F>(p, id);
  } else {
    const int g = id - kRgRouteWgs;
    const int tile = g / kRgBandGroups;
    TS_SHARED uint32_t word;
    if (ts_thread_x() == 0) word = rg_wait(p.sync + 2 + tile);
    ts_barrier();
    ts_fence_agent_acquire();
    const uint32_t w = word;
    if (w != 0 && w != kRgNoTile) {
      const uint16_t* xrow[1] = {p.xh};  // one token: pair j of row 0 is sorted position j (= the tile)
      gate_up_band<F, 1>(p.gu, static_cast<int>(w - 1u), tile, 1, xrow, g % kRgBandGroups);
    }
  }
  // The last workgroup to finish returns the sync words to zero.
  ts_barrier();
  TS_SHARED uint32_t fin;
  if (ts_thread_x() == 0) fin = ts_atomic_fetch_add_acq_rel(p.sync + kRgSyncFin, 1u);
  ts_barrier();
  if (fin != static_cast<uint32_t>(ts_grid_dim_x()) - 1) return;
  if (ts_thread_x() < kRgSyncWords) p.sync[ts_thread_x()] = 0;
}

// ---- down + weighted sum + conv + residual ------------------------------------------------------------------
struct DownParams {
  MatView w;
  TileView d;
  const int32_t* topk_expert;
  const float* topk_weight;
  const int32_t* expert_offset;
  int tokens;
  const int32_t* live_tokens;
  const uint16_t* act;
  uint16_t* y;
  uint16_t* expert_out;
  uint16_t* conv;
  int slot;
  const float* taps;
  const int32_t* tok_row;
  const int32_t* row_seq;
  const int32_t* tok_pos;
  const float* h;
  uint16_t* x_out;
};

template <ExpertFormat F, int MT, int kDownThreads = kThreads>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kDownThreads) down_combine_decode_kernel(DownParams p) {
  using S = Shape<F, model::kInter>;
  constexpr int kDownWaves = kDownThreads / TS_WARP_SIZE;
  TS_SHARED float obuf[kMaxDecodeTokens * model::kTopK][16];
  TS_SHARED int inv[kMaxDecodeTokens * model::kTopK];
  const int band = static_cast<int>(ts_block_x());
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = static_cast<int>(ts_warp());
  const int lane = static_cast<int>(ts_lane());
  const int npairs = p.expert_offset[model::kExperts];
  for (int s = tid; s < npairs; s += kDownThreads) inv[p.d.sorted_pair[s]] = s;

  const int ntiles = *p.d.num_tiles;
  for (int tile = warp; tile < ntiles; tile += kDownWaves) {
    const int e = p.d.tile_expert[tile];
    const int b0 = p.d.tile_begin[tile];
    const int len = p.d.tile_len[tile];
    const uint16_t* xrow[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) xrow[t] = p.act + static_cast<size_t>(b0 + (t < len ? t : 0)) * model::kInter;
    const uint8_t* cband = p.w.codes + e * p.w.code_plane + static_cast<size_t>(band) * 16 * S::kRowCodeBytes;
    const uint8_t* sband = p.w.scales + e * p.w.scale_plane + static_cast<size_t>(band) * 16 * S::kRowScaleBytes;
    float acc[MT];
    band_dot<F, model::kInter, MT>(cband, sband, xrow, len, acc);
    const float fs = final_scale<F, true>(p.w.gscale, e);
#pragma unroll
    for (int t = 0; t < MT; ++t) {
      if (t >= len) break;
      float v = acc[t] * fs;
      v += ts_shfl_xor(v, 16);
      if (lane < 16) obuf[b0 + t][lane] = dev::bf16_round(v);
    }
  }
  ts_barrier();

  const int live = p.live_tokens ? min(*p.live_tokens, p.tokens) : p.tokens;
  for (int idx = tid; idx < live * 16; idx += kDownThreads) {
    // The weighted sum and the conv keep the reference's separate f32 roundings (no FMA contraction).
    const int t = idx >> 4;
    const int r = idx & 15;
    if (p.topk_expert[t * model::kTopK] < 0) continue;  // not routed
    const int n = band * 16 + r;
    float y = 0.0f;
#pragma unroll
    for (int j = 0; j < model::kTopK; ++j) {
      const float o = obuf[inv[t * model::kTopK + j]][r];
      y = y + dev::mul_rn(p.topk_weight[t * model::kTopK + j], o);
      if (p.expert_out)
        p.expert_out[static_cast<size_t>(t * model::kTopK + j) * model::kHidden + n] = static_cast<uint16_t>(dev::float_to_bf16(o));
    }
    const float yb = dev::bf16_round(y);
    const size_t at = static_cast<size_t>(t) * model::kHidden + n;
    if (p.y) p.y[at] = static_cast<uint16_t>(dev::float_to_bf16(yb));
    if (!p.conv) continue;
    const int b = p.tok_row ? p.tok_row[t] : t;
    if (b < 0) continue;
    const int seq = p.row_seq[b];
    if (seq < 0) continue;
    const int pos = p.tok_pos[t];
    uint16_t* hist = p.conv + model::conv_index(seq, p.slot, 0, model::kConvOffMlp + n);
    const float z1 = dev::bf16_to_float(hist[static_cast<size_t>((pos - 1) & (model::kConvFrames - 1)) * model::kConvWidth]);
    const float z2 = dev::bf16_to_float(hist[static_cast<size_t>((pos - 2) & (model::kConvFrames - 1)) * model::kConvWidth]);
    const float z3 = dev::bf16_to_float(hist[static_cast<size_t>((pos - 3) & (model::kConvFrames - 1)) * model::kConvWidth]);
    const float4 tp = *reinterpret_cast<const float4*>(p.taps + static_cast<size_t>(n) * 4);
    float c = dev::mul_rn(tp.w, z3);
    c = c + dev::mul_rn(tp.z, z2);
    c = c + dev::mul_rn(tp.y, z1);
    c = c + dev::mul_rn(tp.x, yb);
    const float d = dev::bf16_round((c + yb) / model::kStaticConvDiv);
    hist[static_cast<size_t>(pos & (model::kConvFrames - 1)) * model::kConvWidth] = static_cast<uint16_t>(dev::float_to_bf16(yb));
    p.x_out[at] = static_cast<uint16_t>(dev::float_to_bf16(p.h[at] + d));
  }
}

// ---- host side -------------------------------------------------------------------------------------------------
Status check_matrix(const model::ExpertMatrix& m, int rows, int cols, const char* what) {
  if (!m.codes || !m.scales) return invalid_argument("%s: null codes or scales", what);
  if (m.rows != rows || m.cols != cols) return invalid_argument("%s: shape %d x %d, expected %d x %d", what, m.rows, m.cols, rows, cols);
  if (m.format == ExpertFormat::kNvfp4 && !m.gscale) return invalid_argument("%s: NVFP4 needs gscale", what);
  if (reinterpret_cast<uintptr_t>(m.codes) % 256 || reinterpret_cast<uintptr_t>(m.scales) % 256)
    return invalid_argument("%s: codes and scales must be 256-byte aligned", what);
  return Status::ok();
}

Status check_dispatch(const model::MoeDispatch& d, bool need_topk) {
  if (!d.num_tiles || !d.tile_expert || !d.tile_begin || !d.tile_len || !d.sorted_pair)
    return invalid_argument("moe: dispatch tile arrays are null");
  if (need_topk && (!d.topk_expert || !d.topk_weight || !d.expert_offset)) return invalid_argument("moe: dispatch topk arrays are null");
  if (d.max_tiles <= 0) return invalid_argument("moe: dispatch.max_tiles must be > 0");
  return Status::ok();
}

MatView view(const model::ExpertMatrix& m) {
  return MatView{m.codes, m.scales, m.gscale, m.code_plane(), m.scale_plane()};
}
TileView tiles(const model::MoeDispatch& d) {
  return TileView{d.num_tiles, d.tile_expert, d.tile_begin, d.tile_len, d.sorted_pair};
}

int mt_for(int tile_tokens) { return tile_tokens <= 1 ? 1 : tile_tokens <= 2 ? 2 : tile_tokens <= 4 ? 4 : tile_tokens <= 8 ? 8 : 16; }

template <ExpertFormat F>
Status launch_gate_up(backend::Stream& s, const GateUpParams& p, int mt, int max_tiles) {
  const dim3 grid(model::kW13Rows / 16 / kGateUpWaves, max_tiles);
  switch (mt) {
    case 1: return TS_LAUNCH((gate_up_decode_kernel<F, 1>), grid, dim3(kGateUpThreads), 0, s, p);
    case 2: return TS_LAUNCH((gate_up_decode_kernel<F, 2>), grid, dim3(kGateUpThreads), 0, s, p);
    case 4: return TS_LAUNCH((gate_up_decode_kernel<F, 4>), grid, dim3(kGateUpThreads), 0, s, p);
    case 8: return TS_LAUNCH((gate_up_decode_kernel<F, 8>), grid, dim3(kGateUpThreads), 0, s, p);
    default: return TS_LAUNCH((gate_up_decode_kernel<F, 16>), grid, dim3(kGateUpThreads), 0, s, p);
  }
}

template <ExpertFormat F>
Status launch_down(backend::Stream& s, const DownParams& p, int mt) {
  const dim3 grid(model::kHidden / 16);
#if defined(TWOSTROKE_HAVE_CUDA)
  constexpr int kMultiThreads = 512;
#else
  constexpr int kMultiThreads = kThreads;
#endif
  switch (mt) {
    case 1: return TS_LAUNCH((down_combine_decode_kernel<F, 1, kThreads>), grid, dim3(kThreads), 0, s, p);
    case 2: return TS_LAUNCH((down_combine_decode_kernel<F, 2, kMultiThreads>), grid, dim3(kMultiThreads), 0, s, p);
    case 4: return TS_LAUNCH((down_combine_decode_kernel<F, 4, kMultiThreads>), grid, dim3(kMultiThreads), 0, s, p);
    case 8: return TS_LAUNCH((down_combine_decode_kernel<F, 8, kMultiThreads>), grid, dim3(kMultiThreads), 0, s, p);
    default: return TS_LAUNCH((down_combine_decode_kernel<F, 16, kMultiThreads>), grid, dim3(kMultiThreads), 0, s, p);
  }
}

}  // namespace

Status gate_up_decode(backend::Stream& stream, const ExpertsDecodeArgs& a) {
  Status st = check_matrix(a.w.w13, model::kW13Rows, model::kHidden, "gate_up_decode w13");
  if (!st.is_ok()) return st;
  st = check_dispatch(a.dispatch, false);
  if (!st.is_ok()) return st;
  if (!a.xh || !a.act) return invalid_argument("gate_up_decode: xh and act are required");
  if (a.tokens <= 0 || a.tokens > kMaxDecodeTokens) return invalid_argument("gate_up_decode: tokens %d not in 1..%d", a.tokens, kMaxDecodeTokens);
  if (a.dispatch.tile_tokens < 1 || a.dispatch.tile_tokens > kTileMax)
    return invalid_argument("gate_up_decode: tile_tokens %d not in 1..%d", a.dispatch.tile_tokens, kTileMax);
  GateUpParams p{view(a.w.w13), tiles(a.dispatch), a.xh, a.act, a.debug_gate_up};
  const int mt = mt_for(std::min(a.dispatch.tile_tokens, a.tokens));
  return a.w.w13.format == ExpertFormat::kNvfp4 ? launch_gate_up<ExpertFormat::kNvfp4>(stream, p, mt, a.dispatch.max_tiles)
                                                : launch_gate_up<ExpertFormat::kMxfp8>(stream, p, mt, a.dispatch.max_tiles);
}

Status route_gate_up_decode(backend::Stream& stream, const RouteGateUpArgs& a) {
  Status st = check_matrix(a.w.w13, model::kW13Rows, model::kHidden, "route_gate_up_decode w13");
  if (!st.is_ok()) return st;
  st = check_dispatch(a.dispatch, true);
  if (!st.is_ok()) return st;
  const model::MoeDispatch& d = a.dispatch;
  if (!d.expert_count || !d.topk_weight) return invalid_argument("route_gate_up_decode: dispatch arrays are null");
  if (!a.x || !a.router || !a.bias || !a.logits || !a.xh || !a.act || !a.sync)
    return invalid_argument("route_gate_up_decode: x, router, bias, logits, xh, act and sync are required");
  if (d.max_tiles < model::kTopK) return invalid_argument("route_gate_up_decode: max_tiles %d < 8", d.max_tiles);
  RouteGateUpParams p{};
  p.gu = GateUpParams{view(a.w.w13), tiles(d), a.xh, a.act, nullptr};
  p.x = a.x;
  p.router = a.router;
  p.bias = a.bias;
  p.logits = a.logits;
  p.xh = a.xh;
  p.live_tokens = a.live_tokens;
  p.tok_row = a.tok_row;
  p.d = d;
  p.sync = a.sync;
  const dim3 grid(kRgRouteWgs + kRgBandGroups * model::kTopK);
  return a.w.w13.format == ExpertFormat::kNvfp4
             ? TS_LAUNCH(route_gate_up_decode_kernel<ExpertFormat::kNvfp4>, grid, dim3(kGateUpThreads), 0, stream, p)
             : TS_LAUNCH(route_gate_up_decode_kernel<ExpertFormat::kMxfp8>, grid, dim3(kGateUpThreads), 0, stream, p);
}

Status down_combine_decode(backend::Stream& stream, const DownCombineArgs& a) {
  Status st = check_matrix(a.w.w2, model::kHidden, model::kInter, "down_combine_decode w2");
  if (!st.is_ok()) return st;
  st = check_dispatch(a.dispatch, true);
  if (!st.is_ok()) return st;
  if (!a.act) return invalid_argument("down_combine_decode: act is required");
  if (a.tokens <= 0 || a.tokens > kMaxDecodeTokens)
    return invalid_argument("down_combine_decode: tokens %d not in 1..%d", a.tokens, kMaxDecodeTokens);
  if (a.dispatch.tile_tokens < 1 || a.dispatch.tile_tokens > kTileMax)
    return invalid_argument("down_combine_decode: tile_tokens %d not in 1..%d", a.dispatch.tile_tokens, kTileMax);
  if (a.conv.data && (!a.taps || !a.row_seq || !a.tok_pos || !a.h || !a.x_out))
    return invalid_argument("down_combine_decode: the conv needs taps, row_seq, tok_pos, h and x_out");
  if (a.conv.data && (a.slot < 0 || a.slot >= model::kSlots)) return invalid_argument("down_combine_decode: bad slot %d", a.slot);
  DownParams p{view(a.w.w2), tiles(a.dispatch), a.dispatch.topk_expert, a.dispatch.topk_weight, a.dispatch.expert_offset,
               a.tokens, a.live_tokens, a.act, a.y, a.expert_out, a.conv.data, a.slot, a.taps, a.tok_row, a.row_seq,
               a.tok_pos, a.h, a.x_out};
  const int mt = mt_for(std::min(a.dispatch.tile_tokens, a.tokens));
  return a.w.w2.format == ExpertFormat::kNvfp4 ? launch_down<ExpertFormat::kNvfp4>(stream, p, mt)
                                               : launch_down<ExpertFormat::kMxfp8>(stream, p, mt);
}

}  // namespace moe
}  // namespace kernels
}  // namespace ts
