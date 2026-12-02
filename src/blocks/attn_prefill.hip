// Prefill attention (attn_prefill.h), two launches and a combine.
//
// post    per (token, KV head): q, k and v of the group in the decode kernel's recipe; q codes to the workspace, K and V
//         codes into the KV blocks.
// attend  per (tile of up to 16 tokens of one batch row, query head, key split), one wave. It walks the split's KV blocks
//         (16 keys each): scores with three FP16 WMMA products a step of 16 channels (attn_prefill.h: the sum does not depend
//         on the order inside a step), an online softmax on score pairs, and values with each weight as two FP16 numbers.
// combine per (token, query head), when there is more than one split: merges the partials in split order.
//
// A lane of attend holds the scores of 8 tokens for one key (a WMMA result), which are also the tokens whose sums it holds, so
// the running maximum and its decay stay in registers. The weights are transposed through LDS, and the values too: WMMA wants
// a lane to hold one token (or one channel) over several keys.
#include "backend/device_compat.h"
#include "blocks/attn_decode_math.h"
#include "blocks/attn_prefill.h"
#include "blocks/wmma_f16.h"
#include "core/device_error.h"
#if defined(TS_ATTN_KV)
#include "blocks/attn_kv.h"
#include "blocks/kv_kernel.h"
#endif

namespace ts {
namespace blocks {
namespace prefill_copy_32x8x128 {
Status attn_prefill(backend::Stream&, const AttnShape&, const AttnOptions&, const AttnPrefillArgs&);
}
namespace prefill_copy_16x8x128 {
Status attn_prefill(backend::Stream&, const AttnShape&, const AttnOptions&, const AttnPrefillArgs&);
}
#if defined(TS_PREFILL_FIXED_NS)
namespace TS_PREFILL_FIXED_NS {  // an exact copy (or the baseline of its speed gate): this shape compiled in
#elif defined(TS_ATTN_KV)
namespace TS_ATTN_KV_NS {  // the kernels of one compressed format (kv_kernel.h)
#endif
namespace prefill_detail {

constexpr int kTile = 16;      // tokens of a tile, and keys of a block
constexpr int kPostThreads = 256;
constexpr int kPartHead = 4;   // a partial: maximum (hi, lo), sum, pad, o[d]
static_assert(kKvBlockTokens == kTile, "a key tile is a KV block");

struct Params {
  const int32_t *row_seq, *row_npast, *row_ntok, *row_tok0, *tok_row, *tok_pos, *pos3, *cap;
  uint32_t* error;
  uint8_t* pool;
  const int32_t* table;
  const uint16_t *qkv, *q_gain, *k_gain;
  const uint64_t* turns;
  uint16_t *q, *out, *q_codes;
  float *part, *out_f32;
  size_t block_bytes;
  float scale, scale_lo, eps, gain_bias;
  int max_seqs, num_blocks, layers, layer, blocks_per_seq;
  int qkv_ld, q_off, k_off, v_off, out_ld;
  int rows, tokens, kv_len, G, R, rot_dim, nsplit, chunk, window;
  bool v_norm;
#if defined(TS_ATTN_KV)
  const float* pair_scales;
#endif
};

// The sizes a kernel uses. Runtime (kR 0): head dim compiled (the tile loops), all else launch arguments.
template <int kR, int kDim>
struct Shape {
  static constexpr int D = kDim;
  static constexpr int kMaxR = kR ? kR : kMaxQueriesPerGroup;
#if defined(TS_PREFILL_FIXED_NS)
  static constexpr int kG = TS_PREFILL_FIXED_HKV;
  TS_DEVICE static int G(const Params&) { return kG; }
  TS_DEVICE static int R(const Params&) { return kR; }
  TS_DEVICE static int qkv_ld(const Params&) { return kG * (kR + 2) * D; }
  TS_DEVICE static int q_off(const Params&) { return 0; }
  TS_DEVICE static int k_off(const Params&) { return kG * kR * D; }
  TS_DEVICE static int v_off(const Params&) { return kG * (kR + 1) * D; }
  TS_DEVICE static int out_ld(const Params&) { return kG * kR * D; }
#if defined(TS_ATTN_KV)
  TS_DEVICE static size_t block_bytes(const Params&) { return kv_copy_block_bytes<TS_ATTN_KV>(kG, D); }
#else
  TS_DEVICE static size_t block_bytes(const Params&) { return size_t{4} * kG * kKvBlockTokens * D; }
#endif
  TS_DEVICE static float eps(const Params&) { return 1e-6f; }
  TS_DEVICE static float gain_bias(const Params&) { return 0.0f; }
  TS_DEVICE static int rot_dim(const Params&) { return D; }
  TS_DEVICE static float scale(const Params&) { return D == 128 ? 0.088388347648318447f : 0.0625f; }
  TS_DEVICE static float scale_lo(const Params&) {
    return D == 128 ? static_cast<float>(0.088388347648318440550 - static_cast<double>(0.088388347648318447f)) : 0.0f;
  }
  TS_DEVICE static int chunk(const Params& p) { return p.chunk; }
  TS_DEVICE static bool q_norm(const Params&) { return true; }
  TS_DEVICE static bool k_norm(const Params&) { return true; }
  TS_DEVICE static uint16_t* q_codes(const Params&) { return nullptr; }
  TS_DEVICE static float* out_f32(const Params&) { return nullptr; }
#else
  TS_DEVICE static int G(const Params& p) { return p.G; }
  TS_DEVICE static int R(const Params& p) { return p.R; }
  TS_DEVICE static int qkv_ld(const Params& p) { return p.qkv_ld; }
  TS_DEVICE static int q_off(const Params& p) { return p.q_off; }
  TS_DEVICE static int k_off(const Params& p) { return p.k_off; }
  TS_DEVICE static int v_off(const Params& p) { return p.v_off; }
  TS_DEVICE static int out_ld(const Params& p) { return p.out_ld; }
  TS_DEVICE static size_t block_bytes(const Params& p) { return p.block_bytes; }
  TS_DEVICE static float eps(const Params& p) { return p.eps; }
  TS_DEVICE static float gain_bias(const Params& p) { return p.gain_bias; }
  TS_DEVICE static int rot_dim(const Params& p) { return p.rot_dim; }
  TS_DEVICE static float scale(const Params& p) { return p.scale; }
  TS_DEVICE static float scale_lo(const Params& p) { return p.scale_lo; }
  TS_DEVICE static int chunk(const Params& p) { return p.chunk; }
  TS_DEVICE static bool q_norm(const Params& p) { return p.q_gain != nullptr; }
  TS_DEVICE static bool k_norm(const Params& p) { return p.k_gain != nullptr; }
  TS_DEVICE static uint16_t* q_codes(const Params& p) { return p.q_codes; }
  TS_DEVICE static float* out_f32(const Params& p) { return p.out_f32; }
#endif
};

struct RowView {
  int seq;    // -1: touch nothing
  int npast, ntok, tok0, end;
};

// A row's slot and range, or seq -1 (inactive, or past a limit: the bit is set by the caller that asks for it).
TS_DEVICE RowView row_view(const Params& p, int b, bool report) {
  RowView r{-1, 0, 0, 0, 0};
  const int seq = p.row_seq[b];
  if (seq < 0 || seq >= p.max_seqs) return r;
  r.npast = p.row_npast[b];
  r.ntok = p.row_ntok[b];
  r.tok0 = p.row_tok0[b];
  r.end = r.npast + r.ntok;
  if (r.npast < 0 || r.ntok <= 0 || r.end > p.cap[seq] || r.end > p.blocks_per_seq * kKvBlockTokens || r.end > p.kv_len) {
    if (report && r.ntok > 0) blk_set_error(p.error, seq, model::kErrPastCap);
    return r;
  }
  r.seq = seq;
  return r;
}

TS_DEVICE int block_at(const Params& p, int seq, int pos) {
  return kv_block_id(p.table, p.num_blocks, p.layers, p.layer, p.blocks_per_seq, seq, pos);
}

// ---- post ------------------------------------------------------------------------------------------------------------

template <class S, class Codec>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kPostThreads) post_kernel(Params p) {
  constexpr int D = S::D, kMaxR = S::kMaxR;
  constexpr int kPasses = ((kMaxR + 2) * D + kPostThreads - 1) / kPostThreads;
#if defined(TS_ATTN_KV)
  constexpr bool kStats = Codec::kKeyStats || Codec::kValueStats;
  TS_SHARED uint32_t max_bits[kStats ? 2 : 1][D / 32];
  float xs[kStats ? kPasses : 1];  // the key or value to store
#else
  static_assert(sizeof(typename Codec::Code) == 2 && !Codec::kStats, "a KV format with a group scale: reduce max |x| first");
#endif
  TS_SHARED float red[kMaxR + 2][D / 32];
  const int t = static_cast<int>(ts_block_x()), g = static_cast<int>(ts_block_y());
  const int tid = static_cast<int>(ts_thread_x()), lane = tid & 31;
  const int b = p.tok_row[t];
  if (b < 0) return;
  const RowView rv = row_view(p, b, g == 0 && tid == 0 && t == p.row_tok0[b]);
  if (rv.seq < 0) return;
  const int pos = rv.npast + (t - rv.tok0);
  if (pos < rv.npast || pos >= rv.end) return;
  const uint16_t* row = p.qkv + static_cast<size_t>(t) * S::qkv_ld(p);

  // Vectors k, v, q of the group's heads; a thread takes elements tid, tid + 256, ... The order of every operation is
  // the decode kernel's (attn_decode_math.h), so are the bits.
  const int E = (S::R(p) + 2) * D, rot_dim = S::rot_dim(p), half = rot_dim >> 1;
  const bool q_norm = S::q_norm(p), k_norm = S::k_norm(p);
  const float gbias = S::gain_bias(p);
  float u[kPasses], w[kPasses];
#pragma unroll
  for (int j = 0; j < kPasses; ++j) {
    const int e = tid + j * kPostThreads, vec = e / D, ci = e % D;
    const bool do_rot = ci < rot_dim;
    const int cp = do_rot ? rope_partner(ci, half) : ci;
    u[j] = w[j] = 0.0f;
    if (e < E) {
      const uint16_t* base = vec == 0 ? row + S::k_off(p) + g * D : vec == 1 ? row + S::v_off(p) + g * D : row + S::q_off(p) + (g * S::R(p) + vec - 2) * D;
      u[j] = blk_bf16(base[ci]);
      if (vec != 1 && do_rot) w[j] = blk_bf16(base[cp]);
    }
    const float sq = ts_warp_sum(attn_square(u[j]));
    if (lane == 0 && e < E) red[vec][ci >> 5] = sq;
  }
  ts_barrier();
  uint32_t bad = 0;
  uint8_t* blk = nullptr;
  const int id = block_at(p, rv.seq, pos);
  if (id >= 0) blk = p.pool + static_cast<size_t>(id) * S::block_bytes(p);
  else if (tid == 0) bad |= model::kErrKvBlockMissing;
#pragma unroll
  for (int j = 0; j < kPasses; ++j) {
    const int e = tid + j * kPostThreads;
    if (e >= E) continue;
    const int vec = e / D, ci = e % D;
    const bool do_rot = ci < rot_dim;
    const int cp = do_rot ? rope_partner(ci, half) : ci;
    const bool is_k = vec == 0, is_v = vec == 1;
    float x = u[j];
    if (!is_v) {
      float own = u[j], partner = w[j];
      if (is_k ? k_norm : q_norm) {
        const uint16_t* gain = is_k ? p.k_gain : p.q_gain;
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < D / 32; ++i) ss += red[vec][i];
        const float r = attn_norm_factor(ss, D, S::eps(p));
        own = attn_norm_apply(own, r, blk_bf16(gain[ci]) + gbias);
        if (do_rot) partner = attn_norm_apply(partner, r, blk_bf16(gain[cp]) + gbias);
      }
      if (do_rot) {
        const int pair = ci < half ? ci : ci - half;
        const int axis = (pair % 3 == 1 && pair < 33) ? 1 : (pair % 3 == 2 && pair < 30) ? 2 : 0;
        const int32_t rpos = p.pos3 ? p.pos3[3 * t + axis] : p.tok_pos[t];
        x = rope_rotate(rope_cs(p.turns[pair], rpos), ci >= half, own, partner);
      } else {
        x = own;
      }
    } else if (p.v_norm) {
      float ss = 0.0f;
#pragma unroll
      for (int i = 0; i < D / 32; ++i) ss += red[vec][i];
      x = x * attn_norm_factor(ss, D, S::eps(p));
    }
#if defined(TS_ATTN_KV)
    if constexpr (Codec::kPairScales) {
      if (vec >= 2) x = kv_f32_product(x, p.pair_scales[ci]);
      if (is_k) x = Codec::scaled_key(x, p.pair_scales[ci]);
    }
    if constexpr (Codec::kHadamard) {
      if (!is_v) x = kv_fwht32(x, ci);
    }
#endif
    if (vec >= 2) {
      const uint16_t h = blk_to_f16(x);
      if ((h & 0x7c00u) == 0x7c00u) bad |= model::kErrNonFinite;
      const size_t at = (static_cast<size_t>(t) * S::G(p) * S::R(p) + g * S::R(p) + vec - 2) * D + ci;
      p.q[at] = h;
      if (S::q_codes(p)) S::q_codes(p)[at] = h;
    } else {
#if defined(TS_ATTN_KV)
      if constexpr (kStats) {
        xs[j] = x;
        const uint32_t m = kv_wave_max(kv_abs_bits(x));
        if (lane == 0) max_bits[is_v][ci >> 5] = m;
      } else {
        const typename Codec::Code c = Codec::encode(x);
        if (Codec::bad(c)) bad |= model::kErrNonFinite;
        if (blk) reinterpret_cast<typename Codec::Code*>(blk + Codec::group_offset(S::G(p), D, is_v, g, pos % kKvBlockTokens))[ci] = c;
      }
#else
      const typename Codec::Code c = Codec::encode(x);
      if (Codec::bad(c)) bad |= model::kErrNonFinite;
      if (blk) reinterpret_cast<typename Codec::Code*>(blk + Codec::group_offset(S::G(p), D, is_v, g, pos % kKvBlockTokens))[ci] = c;
#endif
    }
  }
#if defined(TS_ATTN_KV)
  if constexpr (kStats) {
    ts_barrier();
#pragma unroll
    for (int j = 0; j < (2 * D + kPostThreads - 1) / kPostThreads; ++j) {
      const int e = tid + j * kPostThreads;
      if (e >= 2 * D) continue;
      const bool is_v = e >= D;
      uint32_t m = 0;
#pragma unroll
      for (int i = 0; i < D / 32; ++i) m = kv_umax(m, max_bits[is_v][i]);
      bad |= kv_store_lane<Codec>(xs[j], e % D, is_v, m, blk, S::G(p), D, g, pos % kKvBlockTokens, nullptr, nullptr, nullptr);
    }
  }
#endif
  if (bad) blk_set_error(p.error, rv.seq, bad);
}

// ---- attend ----------------------------------------------------------------------------------------------------------
// Standard FlashAttention-2 style prefill: one workgroup of kW waves shares K and V across kW query heads of the same
// KV head group, using 1 FP16->FP32 WMMA per 16-channel step for Q*K^T and 1 for P*V, with FP32 online softmax.

using wmma16::float8;
using wmma16::half8;
using wmma16::Operand;

template <class S, class Codec, int kW>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kW * 32) attend_kernel(Params p) {
  constexpr int D = S::D, kSteps = D / 16;
  constexpr int kThreads = kW * 32;
  constexpr int kKvStride = D + 8;       // +16 bytes avoids LDS bank conflicts on column reads of V
  constexpr int kWStride = kTile + 8;
  constexpr bool kQInRegs = D <= 128;
  constexpr bool kQInLds = (D > 128 && D <= 256);
  constexpr bool kSharedKvLds = D > 256;
  constexpr bool kSumsInLds = D > 128;
#if !defined(TS_ATTN_KV)
  static_assert(sizeof(typename Codec::Code) == 2, "codes are read as FP16");
#endif
  TS_SHARED __attribute__((aligned(16))) _Float16 k_lds[kTile][kKvStride];
  TS_SHARED __attribute__((aligned(16))) _Float16 v_lds[kSharedKvLds ? 1 : kTile][kSharedKvLds ? 1 : kKvStride];
  TS_SHARED __attribute__((aligned(16))) _Float16 w_lds[kW][kTile][kWStride];
  TS_SHARED __attribute__((aligned(16))) _Float16 q_lds[kQInLds ? kW : 1][kQInLds ? kTile : 1][kQInLds ? D : 1];
  TS_SHARED __attribute__((aligned(16))) float4 o_lds[kSumsInLds ? kW : 1][kSumsInLds ? kSteps : 1][32][2];
#if defined(TS_ATTN_KV)
  TS_SHARED float k_scale_lds[kTile];
  TS_SHARED float v_scale_lds[kTile];
  TS_SHARED float vn_lds;
#endif
  const int tid = static_cast<int>(ts_thread_x());
  const int wave = tid >> 5, lane = tid & 31, idx = lane & 15;

  // The tile: tiles are counted row by row of the batch.
  int tile = static_cast<int>(ts_block_x());
  const int blk_g = static_cast<int>(ts_block_y()), s = static_cast<int>(ts_block_z());
  int b = 0;
  for (; b < p.rows; ++b) {
    const int n = p.row_seq[b] >= 0 && p.row_ntok[b] > 0 ? (p.row_ntok[b] + kTile - 1) / kTile : 0;
    if (tile < n) break;
    tile -= n;
  }
  if (b == p.rows) return;
  const RowView rv = row_view(p, b, false);
  if (rv.seq < 0) return;
  const int t0 = rv.tok0 + tile * kTile;  // first token row
  const int p0 = rv.npast + tile * kTile;  // and its position
  const int nt = min(kTile, rv.end - p0);
  const int win_lo = p.window > 0 ? max(0, p0 - p.window + 1) : 0;
  const int kb = max(s * S::chunk(p), win_lo & ~(kTile - 1));
  const int ke = min(s * S::chunk(p) + S::chunk(p), p0 + nt);  // keys any token of the tile may see
  if (kb >= ke) return;

  const int R = S::R(p), G = S::G(p);
  const int sub_groups = (R + kW - 1) / kW;
  const int g = blk_g / sub_groups;
  const int r_base = (blk_g % sub_groups) * kW;
  const int r = r_base + wave;
  const bool wave_live = r < R;
  const int hq = g * R + (wave_live ? r : 0);

  // Load this wave's Q tile (16 tokens x D) into registers (D <= 128) or LDS (D == 256); D == 512 reads L1 directly.
  Operand q_reg[kQInRegs ? kSteps : 1];
  const _Float16* q_row_gmem = nullptr;
  if (wave_live) {
    const size_t q_row_off = (static_cast<size_t>(t0 + min(idx, nt - 1)) * G * R + hq) * D;
    const _Float16* q_row = reinterpret_cast<const _Float16*>(p.q) + q_row_off;
    q_row_gmem = q_row;
    if constexpr (kQInRegs) {
#pragma unroll
      for (int st = 0; st < kSteps; ++st) q_reg[st] = wmma16::load(q_row + st * 16, lane);
    } else if constexpr (kQInLds) {
      const int part = (lane >> 4) * (D / 2);
      const half8* src = reinterpret_cast<const half8*>(q_row + part);
#pragma unroll
      for (int i = 0; i < D / 16; ++i) *reinterpret_cast<half8*>(&q_lds[wave][idx][part + i * 8]) = src[i];
    }
  }

  float m[8], l[8];
  float8 o[kSumsInLds ? 1 : kSteps];
  const auto get_o = [&](int st) -> float8 {
    if constexpr (!kSumsInLds) return o[st];
    const float4 a = o_lds[wave][st][lane][0], bv = o_lds[wave][st][lane][1];
    return float8{a.x, a.y, a.z, a.w, bv.x, bv.y, bv.z, bv.w};
  };
  const auto set_o = [&](int st, float8 x) {
    if constexpr (!kSumsInLds) {
      o[st] = x;
      return;
    }
    o_lds[wave][st][lane][0] = float4{x[0], x[1], x[2], x[3]};
    o_lds[wave][st][lane][1] = float4{x[4], x[5], x[6], x[7]};
  };
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    m[e] = -INFINITY;
    l[e] = 0.0f;
  }
#pragma unroll
  for (int st = 0; st < kSteps; ++st) set_o(st, wmma16::zero8());

  const float scale = S::scale(p);
  constexpr int kTotalVec8 = kTile * (D / 8);

  for (int k0 = kb; k0 < ke; k0 += kTile) {
    const int id = block_at(p, rv.seq, k0);
    if (id < 0) {
      if (tid == 0) blk_set_error(p.error, rv.seq, model::kErrKvBlockMissing);
      continue;
    }
    const uint8_t* blk = p.pool + static_cast<size_t>(id) * S::block_bytes(p);

    // Cooperative load of K (and V when not sharing LDS) for the whole GQA group into LDS.
#pragma unroll
    for (int idx8 = tid; idx8 < kTotalVec8; idx8 += kThreads) {
      const int key = idx8 / (D / 8);
      const int c8 = idx8 % (D / 8);
      const bool live = k0 + key < rv.end;
#if defined(TS_ATTN_KV)
      half8 kv = live ? Codec::key_eight(blk, G, D, g, key, c8) : half8{0, 0, 0, 0, 0, 0, 0, 0};
#else
      half8 kv = live ? reinterpret_cast<const half8*>(blk + Codec::group_offset(G, D, false, g, key))[c8]
                      : half8{0, 0, 0, 0, 0, 0, 0, 0};
#endif
      *reinterpret_cast<half8*>(&k_lds[key][c8 * 8]) = kv;
      if constexpr (!kSharedKvLds) {
#if defined(TS_ATTN_KV)
        half8 vv = live ? Codec::value_eight(blk, G, D, g, key, c8) : half8{0, 0, 0, 0, 0, 0, 0, 0};
#else
        half8 vv = live ? reinterpret_cast<const half8*>(blk + Codec::group_offset(G, D, true, g, key))[c8]
                        : half8{0, 0, 0, 0, 0, 0, 0, 0};
#endif
        *reinterpret_cast<half8*>(&v_lds[key][c8 * 8]) = vv;
      }
    }
#if defined(TS_ATTN_KV)
    if (wave == 0) {
      const bool key_live = k0 + idx < rv.end;
      if constexpr (Codec::kKeyScale) {
        if (lane < kTile) k_scale_lds[idx] = key_live ? scale * Codec::key_scale(blk, G, D, g, idx) : scale;
      }
      if constexpr (Codec::kValueScale) {
        const float vs = key_live ? Codec::value_scale(blk, G, D, g, idx) : 0.0f;
        float mv = vs;
#pragma unroll
        for (int q = 1; q < 16; q <<= 1) mv = fmaxf(mv, ts_shfl_xor(mv, q));
        const float vn = kv_pow2_above(mv);
        if (lane == 0) vn_lds = vn;
        if (lane < kTile) v_scale_lds[idx] = vs * (1.0f / vn);
      }
    }
#endif
    ts_barrier();

    if (wave_live) {
      // Scores: 1 FP16->FP32 WMMA per 16-channel step.
      float8 sc = wmma16::zero8();
#pragma unroll
      for (int st = 0; st < kSteps; ++st) {
        wmma16::use_before_next();
        const Operand q_op = [&]() {
          if constexpr (kQInRegs) return q_reg[st];
          else if constexpr (kQInLds) return wmma16::load(&q_lds[wave][idx][st * 16], lane);
          else return wmma16::load(q_row_gmem + st * 16, lane);
        }();
        const Operand k_op = wmma16::load(&k_lds[idx][st * 16], lane);
        sc = wmma16::mul_add(q_op, k_op, sc);
        wmma16::pin(sc);
      }

      // Online softmax in FP32.
      float sc_scale = scale;
#if defined(TS_ATTN_KV)
      if constexpr (Codec::kKeyScale) sc_scale = k_scale_lds[idx];
      const float vs = Codec::kValueScale ? v_scale_lds[idx] : 1.0f;
      const float vn = Codec::kValueScale ? vn_lds : 1.0f;
#endif
      const int key = k0 + idx;
      const bool full_block = (nt == kTile) && (k0 + kTile <= p0 + 1) && (k0 + kTile <= ke) &&
                              (p.window == 0 || (p0 - k0 < p.window));
      float8 alpha;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int tok = wmma16::result_row(lane, e);
        float x = sc[e] * sc_scale;
        const bool in_win = (p.window == 0) || ((p0 + tok) - key < p.window);
        if (!full_block && !(tok < nt && key < ke && key <= p0 + tok && in_win)) x = -INFINITY;
        float mn = x;
#pragma unroll
        for (int q = 1; q < 16; q <<= 1) mn = fmaxf(mn, ts_shfl_xor(mn, q));
        mn = fmaxf(m[e], mn);
        alpha[e] = m[e] == -INFINITY ? 0.0f : __expf(m[e] - mn);
        m[e] = mn;
        const float w = x == -INFINITY ? 0.0f : __expf(x - mn);
        float sum = w;
#pragma unroll
        for (int q = 1; q < 16; q <<= 1) sum += ts_shfl_xor(sum, q);
        l[e] = l[e] * alpha[e] + sum;
#if defined(TS_ATTN_KV)
        w_lds[wave][tok][idx] = static_cast<_Float16>(Codec::kValueScale ? w * vs : w);
#else
        w_lds[wave][tok][idx] = static_cast<_Float16>(w);
#endif
        wmma16::pin(l[e]);
      }
#if defined(__HIP_DEVICE_COMPILE__)
      __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif

      if constexpr (kSharedKvLds) {
        ts_barrier();
#pragma unroll
        for (int idx8 = tid; idx8 < kTotalVec8; idx8 += kThreads) {
          const int key = idx8 / (D / 8);
          const int c8 = idx8 % (D / 8);
          const bool live = k0 + key < rv.end;
#if defined(TS_ATTN_KV)
          half8 vv = live ? Codec::value_eight(blk, G, D, g, key, c8) : half8{0, 0, 0, 0, 0, 0, 0, 0};
#else
          half8 vv = live ? reinterpret_cast<const half8*>(blk + Codec::group_offset(G, D, true, g, key))[c8]
                          : half8{0, 0, 0, 0, 0, 0, 0, 0};
#endif
          *reinterpret_cast<half8*>(&k_lds[key][c8 * 8]) = vv;
        }
        ts_barrier();
      }
      // Values: 1 FP16->FP32 WMMA per 16-channel step.
      const Operand w_op = wmma16::load(&w_lds[wave][idx][0], lane);
#pragma unroll
      for (int st = 0; st < kSteps; ++st) {
        wmma16::use_before_next();
        Operand v_op;
        if constexpr (kSharedKvLds) {
#pragma unroll
          for (int i = 0; i < wmma16::kInner; ++i) v_op[i] = k_lds[wmma16::inner0(lane) + i][st * 16 + idx];
        } else {
#pragma unroll
          for (int i = 0; i < wmma16::kInner; ++i) v_op[i] = v_lds[wmma16::inner0(lane) + i][st * 16 + idx];
        }
        const float8 pv = wmma16::mul_add(w_op, v_op, wmma16::zero8());
        float8 sum = get_o(st);
#if defined(TS_ATTN_KV)
#pragma unroll
        for (int e = 0; e < 8; ++e) sum[e] = sum[e] * alpha[e] + (Codec::kValueScale ? pv[e] * vn : pv[e]);
#else
#pragma unroll
        for (int e = 0; e < 8; ++e) sum[e] = sum[e] * alpha[e] + pv[e];
#endif
        wmma16::pin(sum);
        set_o(st, sum);
      }
    }
    ts_barrier();
  }

  if (!wave_live) return;
  // -- the output (one split) or a partial
  uint32_t bad = 0;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int tok = wmma16::result_row(lane, e);
    if (tok >= nt) continue;
    const size_t t = static_cast<size_t>(t0 + tok);
    if (p.nsplit > 1) {
      float* part = p.part + ((t * G * R + hq) * p.nsplit + s) * (D + kPartHead);
      if (idx == 0) {
        part[0] = m[e];
        part[1] = 0.0f;
        part[2] = l[e];
      }
#pragma unroll
      for (int st = 0; st < kSteps; ++st) part[kPartHead + st * 16 + idx] = get_o(st)[e];
    } else {
#pragma unroll
      for (int st = 0; st < kSteps; ++st) {
        const float ov = get_o(st)[e] / l[e];
        if (!blk_finite(ov)) bad |= model::kErrNonFinite;
        const size_t c = static_cast<size_t>(hq) * D + st * 16 + idx;
        p.out[t * S::out_ld(p) + c] = blk_to_bf16(ov);
        if (S::out_f32(p)) S::out_f32(p)[t * G * R * D + c] = ov;
      }
    }
  }
  if (bad) blk_set_error(p.error, rv.seq, bad);
}

// ---- combine ---------------------------------------------------------------------------------------------------------

template <class S>
TS_GLOBAL void TS_LAUNCH_BOUNDS(S::D) combine_kernel(Params p) {
  constexpr int D = S::D;
  const int t = static_cast<int>(ts_block_x()), hq = static_cast<int>(ts_block_y()), d = static_cast<int>(ts_thread_x());
  const int b = p.tok_row[t];
  if (b < 0) return;
  const RowView rv = row_view(p, b, false);
  if (rv.seq < 0) return;
  const int pos = rv.npast + (t - rv.tok0);
  if (pos < rv.npast || pos >= rv.end) return;
  // The splits its tile wrote: those up to the tile's last token; the ones this token cannot see are empty (-inf).
  const int last = min(rv.end, rv.npast + ((t - rv.tok0) / kTile + 1) * kTile);
  const int ns = (last - 1) / S::chunk(p) + 1;
  const size_t stride = D + kPartHead;
  const float* part = p.part + (static_cast<size_t>(t) * S::G(p) * S::R(p) + hq) * p.nsplit * stride;
  Score2 mx{-INFINITY, 0.0f};
  for (int s = 0; s < ns; ++s) mx = attn_score_max(mx, Score2{part[s * stride], part[s * stride + 1]});
  float l = 0.0f, acc = 0.0f;
  for (int s = 0; s < ns; ++s) {
    const Score2 ms{part[s * stride], part[s * stride + 1]};
    const float f = ms.hi == -INFINITY ? 0.0f : __expf(attn_score_diff(ms, mx));
    l += part[s * stride + 2] * f;
    acc += part[s * stride + kPartHead + d] * f;
  }
  const float ov = acc / l;
  if (!blk_finite(ov)) blk_set_error(p.error, rv.seq, model::kErrNonFinite);
  const size_t c = static_cast<size_t>(hq) * D + d;
  p.out[static_cast<size_t>(t) * S::out_ld(p) + c] = blk_to_bf16(ov);
  if (S::out_f32(p)) S::out_f32(p)[static_cast<size_t>(t) * S::G(p) * S::R(p) * D + c] = ov;
}

// ---- launch ----------------------------------------------------------------------------------------------------------

template <class S, class Codec>
Status launch_attend(backend::Stream& stream, const Params& p, unsigned tiles) {
  const unsigned G = static_cast<unsigned>(p.G), nsplit = static_cast<unsigned>(p.nsplit);
  const int R = p.R;
  if constexpr (S::D <= 128) {
    if (R % 4 == 0)
      return TS_LAUNCH((attend_kernel<S, Codec, 4>), dim3(tiles, G * static_cast<unsigned>(R / 4), nsplit), dim3(128), 0, stream, p);
    if (R % 3 == 0)
      return TS_LAUNCH((attend_kernel<S, Codec, 3>), dim3(tiles, G * static_cast<unsigned>(R / 3), nsplit), dim3(96), 0, stream, p);
    if (R % 2 == 0)
      return TS_LAUNCH((attend_kernel<S, Codec, 2>), dim3(tiles, G * static_cast<unsigned>(R / 2), nsplit), dim3(64), 0, stream, p);
  }
  return TS_LAUNCH((attend_kernel<S, Codec, 1>), dim3(tiles, G * static_cast<unsigned>(R), nsplit), dim3(32), 0, stream, p);
}

template <class S>
Status launch(backend::Stream& stream, const Params& p) {
  const unsigned T = static_cast<unsigned>(p.tokens), G = static_cast<unsigned>(p.G), H = static_cast<unsigned>(p.G * p.R);
#if defined(TS_ATTN_KV)
  TS_RETURN_IF_ERROR(TS_LAUNCH((post_kernel<S, TS_ATTN_KV>), dim3(T, G), dim3(kPostThreads), 0, stream, p));
#else
  TS_RETURN_IF_ERROR(TS_LAUNCH((post_kernel<S, KvFp16>), dim3(T, G), dim3(kPostThreads), 0, stream, p));
#endif
  // Every row starts a new tile: at most one more tile a row than the tokens alone need.
  const unsigned tiles = T / kTile + static_cast<unsigned>(p.rows);
#if defined(TS_ATTN_KV)
  TS_RETURN_IF_ERROR((launch_attend<S, TS_ATTN_KV>(stream, p, tiles)));
#else
  TS_RETURN_IF_ERROR((launch_attend<S, KvFp16>(stream, p, tiles)));
#endif
  if (p.nsplit == 1) return Status::ok();
  return TS_LAUNCH((combine_kernel<S>), dim3(T, H), dim3(S::D), 0, stream, p);
}

}  // namespace prefill_detail

#if defined(TS_ATTN_KV)
Status attn_prefill_kv(backend::Stream& stream, const AttnShape& shape, const AttnOptions& o, const AttnPrefillArgs& a, const AttnKvArgs& kv) {
#else
Status attn_prefill(backend::Stream& stream, const AttnShape& shape, const AttnOptions& o, const AttnPrefillArgs& a) {
  TS_RETURN_IF_ERROR(attn_prefill_check(shape, o, a));
#endif
#if !defined(TS_PREFILL_FIXED_NS) && !defined(TS_ATTN_KV)
  if (o.build == AttnBuild::kAuto || o.build == AttnBuild::kCopy) {
    const std::string copy = attn_prefill_copy(shape, o, a);
    if (copy == "32x8x128") return prefill_copy_32x8x128::attn_prefill(stream, shape, o, a);
    if (copy == "16x8x128") return prefill_copy_16x8x128::attn_prefill(stream, shape, o, a);
    if (o.build == AttnBuild::kCopy) return unimplemented("prefill attention: no exact copy for this step");
  }
#endif
  prefill_detail::Params p{};
  p.row_seq = a.step.row_seq;
  p.row_npast = a.step.row_npast;
  p.row_ntok = a.step.row_ntok;
  p.row_tok0 = a.step.row_tok0;
  p.tok_row = a.step.tok_row;
  p.tok_pos = a.step.tok_pos;
  p.pos3 = a.step.pos3;
  p.cap = a.seqs.cap;
  p.error = a.seqs.error;
  p.max_seqs = a.seqs.max_seqs;
  p.pool = static_cast<uint8_t*>(a.kv.pool);
  p.table = a.kv.table;
  p.num_blocks = a.kv.num_blocks;
  p.layers = a.kv.layers;
  p.layer = a.layer;
  p.blocks_per_seq = a.kv.blocks_per_seq;
  p.block_bytes = a.kv.block_bytes;
  p.R = shape.heads / shape.kv_heads;
  p.G = shape.kv_heads;
  const int d = shape.head_dim, qdim = shape.heads * d, kdim = shape.kv_heads * d;
  p.qkv = a.qkv;
  p.qkv_ld = a.qkv_ld ? a.qkv_ld : qdim + 2 * kdim;
  p.q_off = a.q_off;
  p.k_off = a.k_off >= 0 ? a.k_off : qdim;
  p.v_off = a.v_off >= 0 ? a.v_off : qdim + kdim;
  p.q_gain = a.q_gain;
  p.k_gain = a.k_gain;
  p.turns = a.rope;
  p.out = a.out;
  p.out_ld = a.out_ld ? a.out_ld : qdim;
  p.out_f32 = a.out_f32;
  p.q_codes = a.q_codes;
  // The score scale as a pair: 1 / sqrt(d) is not an FP32 number.
  const double exact = o.score_scale > 0 ? static_cast<double>(o.score_scale) : 1.0 / sqrt(static_cast<double>(d));
  p.scale = static_cast<float>(exact);
  p.scale_lo = static_cast<float>(exact - static_cast<double>(p.scale));
  p.eps = static_cast<float>(o.norm_eps);
  p.gain_bias = o.norm_gain_bias;
  p.rot_dim = o.rot_dim ? o.rot_dim : d;
  p.window = o.sliding_window;
  p.v_norm = o.v_norm;
  p.rows = a.step.rows;
  p.tokens = a.step.tokens;
  p.kv_len = a.step.kv_len;
  p.chunk = o.chunk ? o.chunk : kAttnChunk;
  if (!o.chunk && p.kv_len > p.chunk * 8) p.chunk = ((p.kv_len + 7) / 8 + 15) / 16 * 16;
  p.nsplit = backend::div_up(p.kv_len, p.chunk);
#if defined(TS_ATTN_KV)
  p.pair_scales = kv.pair_scales;
#endif
  p.q = static_cast<uint16_t*>(a.workspace);
  p.part = reinterpret_cast<float*>(static_cast<uint8_t*>(a.workspace) + (static_cast<size_t>(p.tokens) * qdim * 2 + 255) / 256 * 256);
#if defined(TS_PREFILL_FIXED_NS)
  return prefill_detail::launch<prefill_detail::Shape<TS_PREFILL_FIXED_HQ / TS_PREFILL_FIXED_HKV, TS_PREFILL_FIXED_D>>(stream, p);
#else
#if !defined(TS_ATTN_KV)
  if (o.build == AttnBuild::kClass) return unimplemented("prefill attention: no compiled class");
#endif
  return d == 512 ? prefill_detail::launch<prefill_detail::Shape<0, 512>>(stream, p)
       : d == 256 ? prefill_detail::launch<prefill_detail::Shape<0, 256>>(stream, p)
                  : prefill_detail::launch<prefill_detail::Shape<0, 128>>(stream, p);
#endif
}
#if defined(TS_PREFILL_FIXED_NS)
}  // namespace TS_PREFILL_FIXED_NS
#elif defined(TS_ATTN_KV)
}  // namespace TS_ATTN_KV_NS
#endif

}  // namespace blocks
}  // namespace ts
