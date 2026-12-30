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
#include "core/log.h"
#include <atomic>
#include <mutex>
#if defined(TS_DEVICE_HIP)
#include <cstring>
#endif
#if defined(TS_DEVICE_HIP) && defined(TS_ATTN_KV) && !defined(TS_PREFILL_FIXED_NS)
#include <type_traits>
#endif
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
  uint16_t* k_fp16;
  uint16_t* v_fp16;
#endif
  // Optional QSA (Qwen4 Block-4 Sparse Attention) indexer state and selected K-tile list.
  const uint16_t* qsa_qk;
  const uint16_t* qsa_q_gain;
  const uint16_t* qsa_k_gain;
  uint16_t* qsa_k_cache;
  float* qsa_k_ring;
  int qsa_qk_ld, qsa_max_blocks, qsa_n_heads, qsa_head_dim, qsa_compress, qsa_budget, qsa_valid_blocks;
  int qsa_ring_size;
  bool qsa_update_cache;
  int32_t* qsa_tile_scratch;
  int qsa_tile_scratch_ints;
  int32_t* sparse_tiles;
  int32_t* sparse_counts;
  int sparse_max_tiles;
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

template <class S, class Codec, bool KvOnly = false>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kPostThreads) post_kernel(Params p) {
  constexpr int D = S::D, kMaxR = KvOnly ? 0 : S::kMaxR;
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
  const int E = KvOnly ? 2 * D : (S::R(p) + 2) * D, rot_dim = S::rot_dim(p), half = rot_dim >> 1;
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
    if (is_k && p.k_fp16) {
      p.k_fp16[(static_cast<size_t>(t) * S::G(p) + g) * D + ci] = blk_to_f16(x);
    } else if (is_v && p.v_fp16) {
      p.v_fp16[(static_cast<size_t>(t) * S::G(p) + g) * D + ci] = blk_to_f16(x);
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
#if defined(TS_DEVICE_CUDA)
  constexpr bool kQInDynLds = kQInLds && (kW > 3);
#else
  constexpr bool kQInDynLds = false;
#endif
  constexpr bool kSharedKvLds = D > 256;
#if defined(TS_DEVICE_CUDA)
  constexpr bool kSumsInLds = D > 256;
#else
  constexpr bool kSumsInLds = D > 128;
#endif
#if !defined(TS_ATTN_KV)
  static_assert(sizeof(typename Codec::Code) == 2, "codes are read as FP16");
#endif
  TS_SHARED __attribute__((aligned(16))) ts_f16 k_lds[kTile][kKvStride];
  TS_SHARED __attribute__((aligned(16))) ts_f16 v_lds[kSharedKvLds ? 1 : kTile][kSharedKvLds ? 1 : kKvStride];
  TS_SHARED __attribute__((aligned(16))) ts_f16 w_lds[kW][kTile][kWStride];
  TS_SHARED __attribute__((aligned(16))) ts_f16 q_lds[(kQInLds && !kQInDynLds) ? kW : 1][(kQInLds && !kQInDynLds) ? kTile : 1][(kQInLds && !kQInDynLds) ? D : 1];
#if defined(TS_DEVICE_CUDA)
  extern __shared__ float4 o_dyn[];
#else
  TS_SHARED __attribute__((aligned(16))) float4 o_lds[kSumsInLds ? kW : 1][kSumsInLds ? kSteps : 1][32][2];
#endif
#if defined(TS_ATTN_KV)
  TS_SHARED float k_scale_lds[kTile];
  TS_SHARED float v_scale_lds[kTile];
  TS_SHARED float vn_lds;
#endif
  const int tid = static_cast<int>(ts_thread_x());
  const int wave = tid >> 5, lane = tid & 31, idx = lane & 15;

  // The tile: reversed causal tile order with head groups as fastest-varying dimension (grid.x)
  // so all head groups of the longest query tiles launch first and eliminate wave tail stragglers.
  const int blk_g = static_cast<int>(ts_block_x());
  int tile = static_cast<int>(gridDim.y - 1u - ts_block_y());
  const int s = static_cast<int>(ts_block_z());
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
  const ts_f16* q_row_gmem = nullptr;
#if defined(TS_TILE_CUDA_MMA)
  const ts_f16* q_r0_gmem = nullptr;
  const ts_f16* q_r8_gmem = nullptr;
#endif
  if (wave_live) {
    const size_t q_row_off = (static_cast<size_t>(t0 + min(idx, nt - 1)) * G * R + hq) * D;
    const ts_f16* q_row = reinterpret_cast<const ts_f16*>(p.q) + q_row_off;
    q_row_gmem = q_row;
#if defined(TS_TILE_CUDA_MMA)
    q_r0_gmem = reinterpret_cast<const ts_f16*>(p.q) + (static_cast<size_t>(t0 + min(lane >> 2, nt - 1)) * G * R + hq) * D;
    q_r8_gmem = reinterpret_cast<const ts_f16*>(p.q) + (static_cast<size_t>(t0 + min((lane >> 2) + 8, nt - 1)) * G * R + hq) * D;
    if constexpr (kQInRegs) {
      const int t4 = lane & 3;
#pragma unroll
      for (int st = 0; st < kSteps; ++st) {
        q_reg[st].u[0] = *reinterpret_cast<const uint32_t*>(q_r0_gmem + st * 16 + 2 * t4);
        q_reg[st].u[1] = *reinterpret_cast<const uint32_t*>(q_r8_gmem + st * 16 + 2 * t4);
        q_reg[st].u[2] = *reinterpret_cast<const uint32_t*>(q_r0_gmem + st * 16 + 2 * t4 + 8);
        q_reg[st].u[3] = *reinterpret_cast<const uint32_t*>(q_r8_gmem + st * 16 + 2 * t4 + 8);
      }
    } else if constexpr (kQInLds) {
      const int part = (lane >> 4) * (D / 2);
      const half8* src = reinterpret_cast<const half8*>(q_row + part);
      ts_f16* q_dst = kQInDynLds ? (reinterpret_cast<ts_f16*>(o_dyn) + (static_cast<size_t>(wave) * kTile + idx) * D)
                                 : &q_lds[wave][idx][0];
#pragma unroll
      for (int i = 0; i < D / 16; ++i) *reinterpret_cast<half8*>(q_dst + part + i * 8) = src[i];
    }
#else
    if constexpr (kQInRegs) {
#pragma unroll
      for (int st = 0; st < kSteps; ++st) q_reg[st] = wmma16::load(q_row + st * 16, lane);
    } else if constexpr (kQInLds) {
      const int part = (lane >> 4) * (D / 2);
      const half8* src = reinterpret_cast<const half8*>(q_row + part);
#pragma unroll
      for (int i = 0; i < D / 16; ++i) *reinterpret_cast<half8*>(&q_lds[wave][idx][part + i * 8]) = src[i];
    }
#endif
  }

  float m[8], l[8];
  float8 o[kSumsInLds ? 1 : kSteps];
  const auto get_o = [&](int st) -> float8 {
    if constexpr (!kSumsInLds) return o[st];
#if defined(TS_DEVICE_CUDA)
    const size_t base = ((static_cast<size_t>(wave) * kSteps + st) * 32 + lane) * 2;
    const float4 a = o_dyn[base], bv = o_dyn[base + 1];
#else
    const float4 a = o_lds[wave][st][lane][0], bv = o_lds[wave][st][lane][1];
#endif
    return float8{a.x, a.y, a.z, a.w, bv.x, bv.y, bv.z, bv.w};
  };
  const auto set_o = [&](int st, float8 x) {
    if constexpr (!kSumsInLds) {
      o[st] = x;
      return;
    }
#if defined(TS_DEVICE_CUDA)
    const size_t base = ((static_cast<size_t>(wave) * kSteps + st) * 32 + lane) * 2;
    o_dyn[base] = float4{x[0], x[1], x[2], x[3]};
    o_dyn[base + 1] = float4{x[4], x[5], x[6], x[7]};
#else
    o_lds[wave][st][lane][0] = float4{x[0], x[1], x[2], x[3]};
    o_lds[wave][st][lane][1] = float4{x[4], x[5], x[6], x[7]};
#endif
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
#if defined(TS_ATTN_KV)
    const bool use_fp16_kv = (p.k_fp16 != nullptr) && (k0 >= rv.npast);
    const uint8_t* blk = nullptr;
    if (!use_fp16_kv) {
      const int id = block_at(p, rv.seq, k0);
      if (id < 0) {
        if (tid == 0) blk_set_error(p.error, rv.seq, model::kErrKvBlockMissing);
        continue;
      }
      blk = p.pool + static_cast<size_t>(id) * S::block_bytes(p);
    }
#else
    const int id = block_at(p, rv.seq, k0);
    if (id < 0) {
      if (tid == 0) blk_set_error(p.error, rv.seq, model::kErrKvBlockMissing);
      continue;
    }
    const uint8_t* blk = p.pool + static_cast<size_t>(id) * S::block_bytes(p);
#endif

    // Cooperative load of K (and V when not sharing LDS) for the whole GQA group into LDS.
    constexpr int kLoadIters = (kTotalVec8 + kThreads - 1) / kThreads;
#pragma unroll
    for (int it = 0; it < kLoadIters; ++it) {
      const int idx8 = it * kThreads + tid;
      if (idx8 >= kTotalVec8) break;
      const int key = idx8 / (D / 8);
      const int c8 = idx8 % (D / 8);
      const bool live = k0 + key < rv.end;
#if defined(TS_ATTN_KV)
      half8 kv;
      if (!live) {
        kv = half8{0, 0, 0, 0, 0, 0, 0, 0};
      } else if (use_fp16_kv) {
        const int tk = rv.tok0 + (k0 + key - rv.npast);
        kv = reinterpret_cast<const half8*>(p.k_fp16 + (static_cast<size_t>(tk) * G + g) * D)[c8];
      } else {
        kv = Codec::key_eight(blk, G, D, g, key, c8);
      }
#else
      half8 kv = live ? reinterpret_cast<const half8*>(blk + Codec::group_offset(G, D, false, g, key))[c8]
                      : half8{0, 0, 0, 0, 0, 0, 0, 0};
#endif
      *reinterpret_cast<half8*>(&k_lds[key][c8 * 8]) = kv;
      if constexpr (!kSharedKvLds) {
#if defined(TS_ATTN_KV)
        half8 vv;
        if (!live) {
          vv = half8{0, 0, 0, 0, 0, 0, 0, 0};
        } else if (use_fp16_kv) {
          const int tk = rv.tok0 + (k0 + key - rv.npast);
          vv = reinterpret_cast<const half8*>(p.v_fp16 + (static_cast<size_t>(tk) * G + g) * D)[c8];
        } else {
          vv = Codec::value_eight(blk, G, D, g, key, c8);
        }
#else
        half8 vv = live ? reinterpret_cast<const half8*>(blk + Codec::group_offset(G, D, true, g, key))[c8]
                        : half8{0, 0, 0, 0, 0, 0, 0, 0};
#endif
        *reinterpret_cast<half8*>(&v_lds[key][c8 * 8]) = vv;
      }
    }
#if defined(TS_ATTN_KV)
    if (wave == 0) {
      if (use_fp16_kv) {
        if constexpr (Codec::kKeyScale) {
          if (lane < kTile) k_scale_lds[idx] = scale;
        }
        if constexpr (Codec::kValueScale) {
          if (lane == 0) vn_lds = 1.0f;
          if (lane < kTile) v_scale_lds[idx] = 1.0f;
        }
      } else {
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
    }
#endif
    ts_barrier();

    if (wave_live) {
      // Scores: 1 FP16->FP32 WMMA/MMA per 16-channel step.
      float8 sc = wmma16::zero8();
#pragma unroll
      for (int st = 0; st < kSteps; ++st) {
        wmma16::use_before_next();
        const Operand q_op = [&]() {
          if constexpr (kQInRegs) return q_reg[st];
          else if constexpr (kQInLds) {
#if defined(TS_DEVICE_CUDA)
            const ts_f16* q_base = kQInDynLds ? (reinterpret_cast<const ts_f16*>(o_dyn) + static_cast<size_t>(wave) * kTile * D)
                                              : &q_lds[wave][0][0];
            return wmma16::load_a(q_base + st * 16, D, lane);
#else
            return wmma16::load_a(&q_lds[wave][0][st * 16], D, lane);
#endif
          } else {
#if defined(TS_TILE_CUDA_MMA)
            const int t4 = lane & 3;
            Operand o;
            o.u[0] = *reinterpret_cast<const uint32_t*>(q_r0_gmem + st * 16 + 2 * t4);
            o.u[1] = *reinterpret_cast<const uint32_t*>(q_r8_gmem + st * 16 + 2 * t4);
            o.u[2] = *reinterpret_cast<const uint32_t*>(q_r0_gmem + st * 16 + 2 * t4 + 8);
            o.u[3] = *reinterpret_cast<const uint32_t*>(q_r8_gmem + st * 16 + 2 * t4 + 8);
            return o;
#else
            return wmma16::load(q_row_gmem + st * 16, lane);
#endif
          }
        }();
        const Operand k_op = wmma16::load_b(&k_lds[0][st * 16], kKvStride, lane);
        sc = wmma16::mul_add(q_op, k_op, sc);
        wmma16::pin(sc);
      }

      // Online softmax in FP32.
#if defined(TS_ATTN_KV)
      const float vn = Codec::kValueScale ? vn_lds : 1.0f;
#endif
      const bool full_block = (nt == kTile) && (k0 + kTile <= p0 + 1) && (k0 + kTile <= ke) &&
                              (p.window == 0 || (p0 - k0 < p.window));
      float8 alpha;
#if defined(TS_TILE_CUDA_MMA)
      {
        const int g4 = lane >> 2, t4 = lane & 3;
        const int cols[4] = {2 * t4, 2 * t4 + 1, 8 + 2 * t4, 8 + 2 * t4 + 1};
#pragma unroll
        for (int rp = 0; rp < 2; ++rp) {
          const int tok = g4 + 8 * rp;
          const int ei[4] = {2 * rp, 2 * rp + 1, 2 * rp + 4, 2 * rp + 5};
          float xv[4];
          float mn = -INFINITY;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int c = cols[j];
            const int key = k0 + c;
            float sc_s = scale;
#if defined(TS_ATTN_KV)
            if constexpr (Codec::kKeyScale) sc_s = k_scale_lds[c];
#endif
            float x = sc[ei[j]] * sc_s;
            const bool in_win = (p.window == 0) || ((p0 + tok) - key < p.window);
            if (!full_block && !(tok < nt && key < ke && key <= p0 + tok && in_win)) x = -INFINITY;
            xv[j] = x;
            mn = fmaxf(mn, x);
          }
          mn = fmaxf(mn, ts_shfl_xor(mn, 1));
          mn = fmaxf(mn, ts_shfl_xor(mn, 2));
          mn = fmaxf(m[ei[0]], mn);
          const float a = m[ei[0]] == -INFINITY ? 0.0f : __expf(m[ei[0]] - mn);
          float sum = 0.0f;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int c = cols[j];
            const float w = xv[j] == -INFINITY ? 0.0f : __expf(xv[j] - mn);
            sum += w;
#if defined(TS_ATTN_KV)
            const float vs = Codec::kValueScale ? v_scale_lds[c] : 1.0f;
            w_lds[wave][tok][c] = static_cast<ts_f16>(Codec::kValueScale ? w * vs : w);
#else
            w_lds[wave][tok][c] = static_cast<ts_f16>(w);
#endif
          }
          sum += ts_shfl_xor(sum, 1);
          sum += ts_shfl_xor(sum, 2);
          const float ln = l[ei[0]] * a + sum;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            m[ei[j]] = mn;
            l[ei[j]] = ln;
            alpha[ei[j]] = a;
          }
        }
        ts_wave_barrier();
      }
#else
      float sc_scale = scale;
#if defined(TS_ATTN_KV)
      if constexpr (Codec::kKeyScale) sc_scale = k_scale_lds[idx];
      const float vs = Codec::kValueScale ? v_scale_lds[idx] : 1.0f;
#endif
      const int key = k0 + idx;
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
        w_lds[wave][tok][idx] = static_cast<ts_f16>(Codec::kValueScale ? w * vs : w);
#else
        w_lds[wave][tok][idx] = static_cast<ts_f16>(w);
#endif
        wmma16::pin(l[e]);
      }
#if defined(__HIP_DEVICE_COMPILE__)
      __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
#endif

      if constexpr (kSharedKvLds) {
        ts_barrier();
        constexpr int kVLoadIters = (kTotalVec8 + kThreads - 1) / kThreads;
#pragma unroll
        for (int it = 0; it < kVLoadIters; ++it) {
          const int idx8 = it * kThreads + tid;
          if (idx8 >= kTotalVec8) break;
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
      // Values: 1 FP16->FP32 WMMA/MMA per 16-channel step.
      const Operand w_op = wmma16::load_a(&w_lds[wave][0][0], kWStride, lane);
#pragma unroll
      for (int st = 0; st < kSteps; ++st) {
        wmma16::use_before_next();
#if defined(TS_TILE_CUDA_MMA)
        const Operand v_op = kSharedKvLds
                                 ? wmma16::load_b_transposed(&k_lds[0][st * 16], kKvStride, lane)
                                 : wmma16::load_b_transposed(&v_lds[0][st * 16], kKvStride, lane);
#else
        Operand v_op;
        if constexpr (kSharedKvLds) {
#pragma unroll
          for (int i = 0; i < wmma16::kInner; ++i) v_op[i] = k_lds[wmma16::inner0(lane) + i][st * 16 + idx];
        } else {
#pragma unroll
          for (int i = 0; i < wmma16::kInner; ++i) v_op[i] = v_lds[wmma16::inner0(lane) + i][st * 16 + idx];
        }
#endif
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
    const int col = wmma16::result_col(lane, e);
    if (tok >= nt) continue;
    const size_t t = static_cast<size_t>(t0 + tok);
    if (p.nsplit > 1) {
      float* part = p.part + ((t * G * R + hq) * p.nsplit + s) * (D + kPartHead);
      if (col == 0) {
        part[0] = m[e];
        part[1] = 0.0f;
        part[2] = l[e];
      }
#pragma unroll
      for (int st = 0; st < kSteps; ++st) part[kPartHead + st * 16 + col] = get_o(st)[e];
    } else {
#pragma unroll
      for (int st = 0; st < kSteps; ++st) {
        const float ov = get_o(st)[e] / l[e];
        if (!blk_finite(ov)) bad |= model::kErrNonFinite;
        const size_t c = static_cast<size_t>(hq) * D + st * 16 + col;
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

#if defined(TS_DEVICE_CUDA) && defined(TS_ATTN_KV)
// FlashAttention-2 style B_r=128, B_c=32, D=256 prefill kernel (8 warps = 256 threads, 90.6 KB dynamic smem).
// 8 warps/SM (2x higher occupancy than 4-warp), reverse causal tile scheduling (zero tail wave),
// and direct FP16 scratch reads for current-chunk K/V (falling back to Codec for past KV cache blocks).
template <class S, class Codec>
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) attend_fa2_d256_kernel(Params p) {
#if defined(TS_TILE_CUDA_MMA)
  constexpr int D = 256;
  constexpr int kSteps = D / 16;
  constexpr int kBr = 128;
  constexpr int kBc = 32;
  constexpr int kQStride = D;     // 256 (XOR-swizzled c8 ^ (r & 7): zero bank conflicts, 64 KB)
  constexpr int kStride = D + 8;  // 264 (16B aligned, bank-conflict free)

  extern __shared__ uint8_t smem_raw[];
  ts_f16* Q_s = reinterpret_cast<ts_f16*>(smem_raw);                    // [128][256] = 65,536 B
  ts_f16* K_s = Q_s + kBr * kQStride;                                   // [32][264]  = 16,896 B
  ts_f16* V_s = K_s + kBc * kStride;                                    // [32][264]  = 16,896 B
  float* k_sc_s = reinterpret_cast<float*>(V_s + kBc * kStride);        // [32]       = 128 B (total = 97.125 KB)

  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g4 = lane >> 2;
  const int t4 = lane & 3;

  const RowView rv = row_view(p, 0, false);
  if (rv.seq < 0) return;
  // Reverse causal tile order with heads in grid.x (fastest-varying) so all heads of the longest tiles
  // launch first (eliminating tail-wave stragglers) and GQA group heads share K/V in L2 simultaneously.
  const int hq = static_cast<int>(ts_block_x());
  const int tile = static_cast<int>(gridDim.y - 1u - ts_block_y());
  const int R = S::R(p), G = S::G(p);
  const int g = hq / R;

  const int t0 = rv.tok0 + tile * kBr;
  const int p0 = rv.npast + tile * kBr;
  const int nt = min(kBr, rv.end - p0);
  if (nt <= 0) return;
  const int ke = min(rv.end, p0 + nt);

  auto cp_async16_z = [](void* smem_dst, const void* gmem_src, bool pred) {
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const int src_size = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" : : "r"(saddr), "l"(gmem_src), "r"(src_size));
  };
  auto cp_commit = []() { asm volatile("cp.async.commit_group;\n" ::: "memory"); };
  auto cp_wait0 = []() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); };
  auto fast_exp2 = [](float x) -> float {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
  };

  // Cooperative load Q [128, 256] -> Q_s [128, 256] with XOR swizzle (16 coalesced cp.async/thread).
  constexpr int kQVec8 = kBr * (D / 8);
#pragma unroll
  for (int idx8 = tid; idx8 < kQVec8; idx8 += 256) {
    const int r = idx8 >> 5;
    const int c8 = idx8 & 31;
    const int rt = r < nt ? r : (nt - 1);
    const size_t q_off = (static_cast<size_t>(t0 + rt) * G * R + hq) * D + c8 * 8;
    cp_async16_z(Q_s + r * kQStride + (c8 ^ (r & 7)) * 8, p.q + q_off, true);
  }

  const float scale = S::scale(p);
  const float scale_log2 = scale * 1.4426950408889634f;
  constexpr int kKvVec8 = kBc * (D / 8);

  auto issue_k_tile = [&](int k_start) {
    if (k_start >= rv.npast) {
#pragma unroll
      for (int idx8 = tid; idx8 < kKvVec8; idx8 += 256) {
        const int key = idx8 >> 5;
        const int c8 = idx8 & 31;
        const bool live = (k_start + key < rv.end);
        const int tk = live ? (rv.tok0 + (k_start + key - rv.npast)) : rv.tok0;
        const void* src = p.k_fp16 + (static_cast<size_t>(tk) * G + g) * D + c8 * 8;
        cp_async16_z(K_s + key * kStride + c8 * 8, src, live);
      }
      cp_commit();
      if (tid < kBc) k_sc_s[tid] = scale_log2;
    } else {
      const uint8_t* blks[2];
#pragma unroll
      for (int sb = 0; sb < 2; ++sb) {
        const int kp = k_start + sb * 16;
        if (kp < rv.npast && kp < rv.end) {
          const int id = block_at(p, rv.seq, kp);
          blks[sb] = (id >= 0) ? (p.pool + static_cast<size_t>(id) * S::block_bytes(p)) : nullptr;
        } else {
          blks[sb] = nullptr;
        }
      }
#pragma unroll
      for (int idx8 = tid; idx8 < kKvVec8; idx8 += 256) {
        const int key = idx8 >> 5;
        const int c8 = idx8 & 31;
        const int kp = k_start + key;
        half8 kv = half8{0, 0, 0, 0, 0, 0, 0, 0};
        if (kp < rv.end) {
          if (kp >= rv.npast) {
            const int tk = rv.tok0 + (kp - rv.npast);
            kv = reinterpret_cast<const half8*>(p.k_fp16 + (static_cast<size_t>(tk) * G + g) * D)[c8];
          } else if (blks[key >> 4]) {
            kv = Codec::key_eight(blks[key >> 4], G, D, g, key & 15, c8);
          }
        }
        *reinterpret_cast<half8*>(K_s + key * kStride + c8 * 8) = kv;
      }
      if (tid < kBc) {
        const int kp = k_start + tid;
        if (kp < rv.npast && kp < rv.end && blks[tid >> 4]) {
          k_sc_s[tid] = Codec::kKeyScale ? (scale_log2 * Codec::key_scale(blks[tid >> 4], G, D, g, tid & 15)) : scale_log2;
        } else {
          k_sc_s[tid] = scale_log2;
        }
      }
      cp_commit();
    }
  };

  auto issue_v_tile = [&](int k_start) {
    if (k_start >= rv.npast) {
#pragma unroll
      for (int idx8 = tid; idx8 < kKvVec8; idx8 += 256) {
        const int key = idx8 >> 5;
        const int c8 = idx8 & 31;
        const bool live = (k_start + key < rv.end);
        const int tk = live ? (rv.tok0 + (k_start + key - rv.npast)) : rv.tok0;
        const void* src = p.v_fp16 + (static_cast<size_t>(tk) * G + g) * D + c8 * 8;
        cp_async16_z(V_s + key * kStride + c8 * 8, src, live);
      }
      cp_commit();
    } else {
      const uint8_t* blks[2];
#pragma unroll
      for (int sb = 0; sb < 2; ++sb) {
        const int kp = k_start + sb * 16;
        if (kp < rv.npast && kp < rv.end) {
          const int id = block_at(p, rv.seq, kp);
          blks[sb] = (id >= 0) ? (p.pool + static_cast<size_t>(id) * S::block_bytes(p)) : nullptr;
        } else {
          blks[sb] = nullptr;
        }
      }
#pragma unroll
      for (int idx8 = tid; idx8 < kKvVec8; idx8 += 256) {
        const int key = idx8 >> 5;
        const int c8 = idx8 & 31;
        const int kp = k_start + key;
        half8 vv = half8{0, 0, 0, 0, 0, 0, 0, 0};
        if (kp < rv.end) {
          if (kp >= rv.npast) {
            const int tk = rv.tok0 + (kp - rv.npast);
            vv = reinterpret_cast<const half8*>(p.v_fp16 + (static_cast<size_t>(tk) * G + g) * D)[c8];
          } else if (blks[key >> 4]) {
            vv = Codec::value_eight(blks[key >> 4], G, D, g, key & 15, c8);
            if constexpr (Codec::kValueScale) {
              const float vs = Codec::value_scale(blks[key >> 4], G, D, g, key & 15);
              ts_f16* vp = reinterpret_cast<ts_f16*>(&vv);
#pragma unroll
              for (int i = 0; i < 8; ++i) vp[i] = static_cast<ts_f16>(static_cast<float>(vp[i]) * vs);
            }
          }
        }
        *reinterpret_cast<half8*>(V_s + key * kStride + c8 * 8) = vv;
      }
      cp_commit();
    }
  };

  const bool use_sparse = (p.sparse_tiles != nullptr && p.sparse_counts != nullptr && p.sparse_max_tiles > 0);
  const int32_t* sparse_list = use_sparse ? (p.sparse_tiles + static_cast<size_t>(tile) * p.sparse_max_tiles) : nullptr;
  const int n_iter = use_sparse ? p.sparse_counts[tile] : ((ke + kBc - 1) / kBc);

  // Preload first K tile together with Q_s.
  if (n_iter > 0) issue_k_tile(use_sparse ? (sparse_list[0] * kBc) : 0);
  else cp_commit();
  cp_wait0();
  ts_barrier();

  float m0 = -INFINITY, m1 = -INFINITY;
  float l0 = 0.0f, l1 = 0.0f;
  float8 o[kSteps];
#pragma unroll
  for (int st = 0; st < kSteps; ++st) o[st] = wmma16::zero8();

  const int w_tok0 = warp * 16;
  const int tok_r0 = w_tok0 + g4;
  const int tok_r1 = w_tok0 + g4 + 8;
  const bool live_r0 = tok_r0 < nt;
  const bool live_r1 = tok_r1 < nt;
  const int pos_r0 = p0 + tok_r0;
  const int pos_r1 = p0 + tok_r1;
  const int warp_max_k = (w_tok0 < nt) ? min(ke, p0 + min(w_tok0 + 16, nt)) : 0;
  const uint32_t q_row_addr =
      static_cast<uint32_t>(__cvta_generic_to_shared(Q_s + (w_tok0 + (lane & 15)) * kQStride));
  const int lane_hi = lane >> 4;
  const int lane_swz = lane & 7;

  for (int iter = 0; iter < n_iter; ++iter) {
    const int k0 = use_sparse ? (sparse_list[iter] * kBc) : (iter * kBc);
    const int k0_next = (iter + 1 < n_iter) ? (use_sparse ? (sparse_list[iter + 1] * kBc) : ((iter + 1) * kBc)) : -1;
    // 1) Issue V[k0] -> V_s asynchronously while computing Q * K[k0]^T + softmax!
    issue_v_tile(k0);

    const bool warp_active = (k0 < warp_max_k);
    Operand p0_op{}, p1_op{};
    if (warp_active) {
      // 2) Q * K^T -> sc[0..1] (16 rows x 32 keys per warp), reading XOR-swizzled Q_s
      float8 sc[2];
      sc[0] = wmma16::zero8();
      sc[1] = wmma16::zero8();
#pragma unroll
      for (int st = 0; st < kSteps; ++st) {
        Operand q_op;
        const int c8_swz = (st * 2 + lane_hi) ^ lane_swz;
        const uint32_t q_addr = q_row_addr + static_cast<uint32_t>(c8_swz << 4);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(q_op.u[0]), "=r"(q_op.u[1]), "=r"(q_op.u[2]), "=r"(q_op.u[3])
                     : "r"(q_addr));
        const Operand k0_op = wmma16::load_b(K_s + st * 16, kStride, lane);
        const Operand k1_op = wmma16::load_b(K_s + 16 * kStride + st * 16, kStride, lane);
        sc[0] = wmma16::mul_add(q_op, k0_op, sc[0]);
        sc[1] = wmma16::mul_add(q_op, k1_op, sc[1]);
      }

      // 3) Online softmax in base-2 log space directly into MMA A-operand registers p0_op, p1_op
      const bool full_block = (k0 + kBc <= p0 + w_tok0 + 1) && (k0 + kBc <= ke) && (w_tok0 + 16 <= nt);
      const bool all_fp16 = (k0 >= rv.npast);
      float alpha0 = 1.0f, alpha1 = 1.0f;
      float w0[8], w1[8];
      if (full_block && all_fp16) {
        float mn0 = fmaxf(fmaxf(sc[0][0], sc[0][1]), fmaxf(sc[0][4], sc[0][5]));
        mn0 = fmaxf(mn0, fmaxf(fmaxf(sc[1][0], sc[1][1]), fmaxf(sc[1][4], sc[1][5])));
        mn0 = fmaxf(mn0, ts_shfl_xor(mn0, 1));
        mn0 = fmaxf(mn0, ts_shfl_xor(mn0, 2));
        mn0 = fmaxf(m0, mn0 * scale_log2);
        alpha0 = (m0 == -INFINITY) ? 0.0f : fast_exp2(m0 - mn0);
        w0[0] = fast_exp2(fmaf(sc[0][0], scale_log2, -mn0));
        w0[1] = fast_exp2(fmaf(sc[0][1], scale_log2, -mn0));
        w0[2] = fast_exp2(fmaf(sc[0][4], scale_log2, -mn0));
        w0[3] = fast_exp2(fmaf(sc[0][5], scale_log2, -mn0));
        w0[4] = fast_exp2(fmaf(sc[1][0], scale_log2, -mn0));
        w0[5] = fast_exp2(fmaf(sc[1][1], scale_log2, -mn0));
        w0[6] = fast_exp2(fmaf(sc[1][4], scale_log2, -mn0));
        w0[7] = fast_exp2(fmaf(sc[1][5], scale_log2, -mn0));
        float s0 = (w0[0] + w0[1]) + (w0[2] + w0[3]) + (w0[4] + w0[5]) + (w0[6] + w0[7]);
        s0 += ts_shfl_xor(s0, 1);
        s0 += ts_shfl_xor(s0, 2);
        l0 = fmaf(l0, alpha0, s0);
        m0 = mn0;

        float mn1 = fmaxf(fmaxf(sc[0][2], sc[0][3]), fmaxf(sc[0][6], sc[0][7]));
        mn1 = fmaxf(mn1, fmaxf(fmaxf(sc[1][2], sc[1][3]), fmaxf(sc[1][6], sc[1][7])));
        mn1 = fmaxf(mn1, ts_shfl_xor(mn1, 1));
        mn1 = fmaxf(mn1, ts_shfl_xor(mn1, 2));
        mn1 = fmaxf(m1, mn1 * scale_log2);
        alpha1 = (m1 == -INFINITY) ? 0.0f : fast_exp2(m1 - mn1);
        w1[0] = fast_exp2(fmaf(sc[0][2], scale_log2, -mn1));
        w1[1] = fast_exp2(fmaf(sc[0][3], scale_log2, -mn1));
        w1[2] = fast_exp2(fmaf(sc[0][6], scale_log2, -mn1));
        w1[3] = fast_exp2(fmaf(sc[0][7], scale_log2, -mn1));
        w1[4] = fast_exp2(fmaf(sc[1][2], scale_log2, -mn1));
        w1[5] = fast_exp2(fmaf(sc[1][3], scale_log2, -mn1));
        w1[6] = fast_exp2(fmaf(sc[1][6], scale_log2, -mn1));
        w1[7] = fast_exp2(fmaf(sc[1][7], scale_log2, -mn1));
        float s1 = (w1[0] + w1[1]) + (w1[2] + w1[3]) + (w1[4] + w1[5]) + (w1[6] + w1[7]);
        s1 += ts_shfl_xor(s1, 1);
        s1 += ts_shfl_xor(s1, 2);
        l1 = fmaf(l1, alpha1, s1);
        m1 = mn1;
      } else {
        const int cols[4] = {2 * t4, 2 * t4 + 1, 8 + 2 * t4, 8 + 2 * t4 + 1};
        float x0[8];
        float mn0 = -INFINITY;
#pragma unroll
        for (int jt = 0; jt < 2; ++jt) {
          const int cbase = jt * 16;
          const int ei[4] = {0, 1, 4, 5};
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int c = cbase + cols[j];
            const int key = k0 + c;
            float v = sc[jt][ei[j]] * (all_fp16 ? scale_log2 : k_sc_s[c]);
            if (!full_block && !(live_r0 && key < ke && key <= pos_r0)) v = -INFINITY;
            x0[jt * 4 + j] = v;
            mn0 = fmaxf(mn0, v);
          }
        }
        mn0 = fmaxf(mn0, ts_shfl_xor(mn0, 1));
        mn0 = fmaxf(mn0, ts_shfl_xor(mn0, 2));
        mn0 = fmaxf(m0, mn0);
        alpha0 = (m0 == -INFINITY) ? 0.0f : fast_exp2(m0 - mn0);
        float s0 = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          w0[i] = (x0[i] == -INFINITY) ? 0.0f : fast_exp2(x0[i] - mn0);
          s0 += w0[i];
        }
        s0 += ts_shfl_xor(s0, 1);
        s0 += ts_shfl_xor(s0, 2);
        l0 = fmaf(l0, alpha0, s0);
        m0 = mn0;

        float x1[8];
        float mn1 = -INFINITY;
#pragma unroll
        for (int jt = 0; jt < 2; ++jt) {
          const int cbase = jt * 16;
          const int ei[4] = {2, 3, 6, 7};
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int c = cbase + cols[j];
            const int key = k0 + c;
            float v = sc[jt][ei[j]] * (all_fp16 ? scale_log2 : k_sc_s[c]);
            if (!full_block && !(live_r1 && key < ke && key <= pos_r1)) v = -INFINITY;
            x1[jt * 4 + j] = v;
            mn1 = fmaxf(mn1, v);
          }
        }
        mn1 = fmaxf(mn1, ts_shfl_xor(mn1, 1));
        mn1 = fmaxf(mn1, ts_shfl_xor(mn1, 2));
        mn1 = fmaxf(m1, mn1);
        alpha1 = (m1 == -INFINITY) ? 0.0f : fast_exp2(m1 - mn1);
        float s1 = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          w1[i] = (x1[i] == -INFINITY) ? 0.0f : fast_exp2(x1[i] - mn1);
          s1 += w1[i];
        }
        s1 += ts_shfl_xor(s1, 1);
        s1 += ts_shfl_xor(s1, 2);
        l1 = fmaf(l1, alpha1, s1);
        m1 = mn1;
      }

      auto pack_h2 = [](float a, float b) -> uint32_t {
        const __half2 h = __floats2half2_rn(a, b);
        return *reinterpret_cast<const uint32_t*>(&h);
      };
      p0_op.u[0] = pack_h2(w0[0], w0[1]);
      p0_op.u[1] = pack_h2(w1[0], w1[1]);
      p0_op.u[2] = pack_h2(w0[2], w0[3]);
      p0_op.u[3] = pack_h2(w1[2], w1[3]);
      p1_op.u[0] = pack_h2(w0[4], w0[5]);
      p1_op.u[1] = pack_h2(w1[4], w1[5]);
      p1_op.u[2] = pack_h2(w0[6], w0[7]);
      p1_op.u[3] = pack_h2(w1[6], w1[7]);

      if (__any_sync(0xffffffffu, alpha0 != 1.0f)) {
#pragma unroll
        for (int st = 0; st < kSteps; ++st) {
          o[st][0] *= alpha0; o[st][1] *= alpha0; o[st][4] *= alpha0; o[st][5] *= alpha0;
        }
      }
      if (__any_sync(0xffffffffu, alpha1 != 1.0f)) {
#pragma unroll
        for (int st = 0; st < kSteps; ++st) {
          o[st][2] *= alpha1; o[st][3] *= alpha1; o[st][6] *= alpha1; o[st][7] *= alpha1;
        }
      }
    }

    // Wait for V[k0] to land in V_s; K_s is now free for K[k0 + kBc]!
    cp_wait0();
    ts_barrier();

    // 4) Prefetch next K tile -> K_s asynchronously while computing O += P * V[k0]!
    if (k0_next >= 0) issue_k_tile(k0_next);

    // 5) O += P * V (p0_op, p1_op already in registers!)
    if (warp_active) {
#pragma unroll
      for (int st = 0; st < kSteps; ++st) {
        const Operand v0_op = wmma16::load_b_transposed(V_s + st * 16, kStride, lane);
        const Operand v1_op = wmma16::load_b_transposed(V_s + 16 * kStride + st * 16, kStride, lane);
        o[st] = wmma16::mul_add(p0_op, v0_op, o[st]);
        o[st] = wmma16::mul_add(p1_op, v1_op, o[st]);
      }
    }
    if (k0_next >= 0) {
      cp_wait0();
      ts_barrier();
    }
  }

  auto pack_bf16x2 = [](float a, float b) -> uint32_t {
    return static_cast<uint32_t>(blk_to_bf16(a)) | (static_cast<uint32_t>(blk_to_bf16(b)) << 16);
  };
  const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
  const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
  const size_t out_r0 = static_cast<size_t>(t0 + tok_r0) * S::out_ld(p) + static_cast<size_t>(hq) * D;
  const size_t out_r1 = static_cast<size_t>(t0 + tok_r1) * S::out_ld(p) + static_cast<size_t>(hq) * D;
#pragma unroll
  for (int st = 0; st < kSteps; ++st) {
    const int c0 = st * 16 + 2 * t4;
    const int c1 = c0 + 8;
    if (live_r0) {
      *reinterpret_cast<uint32_t*>(&p.out[out_r0 + c0]) = pack_bf16x2(o[st][0] * inv0, o[st][1] * inv0);
      *reinterpret_cast<uint32_t*>(&p.out[out_r0 + c1]) = pack_bf16x2(o[st][4] * inv0, o[st][5] * inv0);
    }
    if (live_r1) {
      *reinterpret_cast<uint32_t*>(&p.out[out_r1 + c0]) = pack_bf16x2(o[st][2] * inv1, o[st][3] * inv1);
      *reinterpret_cast<uint32_t*>(&p.out[out_r1 + c1]) = pack_bf16x2(o[st][6] * inv1, o[st][7] * inv1);
    }
  }
#else
  (void)p;
#endif
}
#endif

#if !defined(TS_DEVICE_CUDA)
// HIP FlashAttention-2 style D=256 prefill kernel for gfx11 (RDNA3/3.5) and gfx12 (RDNA4):
// - kW waves (4 or 8 query heads of the same KV group) share K and V in LDS (4x-8x less KV bandwidth/dequant).
// - All 16 FP32 output accumulators stay in registers (zero o_lds spill traffic, zero VGPR spills).
// - V is transposed once on write into groups of eight rows of 24 halfs, turning 128-256 scalar ds_load_u16 reads into 16 vectorized
//   bank-conflict-free ds_load_b128 WMMA loads per wave.
// - Reverse causal tile order eliminates tail-wave imbalance; nsplit=1 eliminates combine_kernel overhead.
template <class S, class Codec, int kW, bool PadV = false>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kW * 32) attend_fa2_d256_hip_kernel(Params p) {
  constexpr int D = 256;
  constexpr int kSteps = D / 16;
  constexpr int kThreads = kW * 32;
  constexpr int kKvStride = D + 8;   // 264 halfs = 528 B (16B aligned, bank-conflict free)
  constexpr int kVtStride = kTile + 8;  // 24 halfs = 48 B (16B aligned, bank-conflict free for load_b)
  constexpr int kWStride = kTile + 8;   // 24 halfs = 48 B

  TS_SHARED __attribute__((aligned(16))) ts_f16 k_lds[kTile][kKvStride];
  // Each lane writes eight V rows. Padding moves the next lane's
  // first store by 400 instead of 384 bytes, spreading writes across LDS banks.
  constexpr int kVGroup = 8 * kVtStride + (PadV ? 8 : 0);
  TS_SHARED __attribute__((aligned(16))) ts_f16 v_lds_t[D / 8][kVGroup];
  TS_SHARED __attribute__((aligned(16))) ts_f16 w_lds[kW][kTile][kWStride];
#if defined(TS_ATTN_KV)
  TS_SHARED float k_scale_lds[kTile];
  TS_SHARED float v_scale_lds[kTile];
  TS_SHARED float vn_lds;
#endif

  const int tid = static_cast<int>(ts_thread_x());
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int idx = lane & 15;

  const RowView rv = row_view(p, 0, false);
  if (rv.seq < 0) return;

  // Reverse causal tile order with head groups as fastest-varying dimension (grid.x) for balanced wave completion.
  const int blk_g = static_cast<int>(ts_block_x());
  const int tile = static_cast<int>(gridDim.y - 1u - ts_block_y());
  const int R = S::R(p), G = S::G(p);
  const int sub_groups = R / kW;
  const int g = blk_g / sub_groups;
  const int r = (blk_g % sub_groups) * kW + wave;
  const int hq = g * R + r;

  const int t0 = rv.tok0 + tile * kTile;
  const int p0 = rv.npast + tile * kTile;
  const int nt = min(kTile, rv.end - p0);
  if (nt <= 0) return;
  const int ke = min(rv.end, p0 + nt);

  const size_t q_row_off = (static_cast<size_t>(t0 + min(idx, nt - 1)) * G * R + hq) * D;
  const ts_f16* q_row_gmem = reinterpret_cast<const ts_f16*>(p.q) + q_row_off;

  float m[8], l[8];
  float8 o[kSteps];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    m[e] = -INFINITY;
    l[e] = 0.0f;
  }
#pragma unroll
  for (int st = 0; st < kSteps; ++st) o[st] = wmma16::zero8();

  const float scale = S::scale(p);
  constexpr int kTotalVec8 = kTile * (D / 8);
  constexpr int kLoadIters = kTotalVec8 / kThreads;
  static_assert(kTotalVec8 % kThreads == 0, "kTotalVec8 must be divisible by kThreads");

  const bool use_sparse = (p.sparse_tiles != nullptr && p.sparse_counts != nullptr && p.sparse_max_tiles > 0);
  const int32_t* sparse_list = use_sparse ? (p.sparse_tiles + static_cast<size_t>(tile) * p.sparse_max_tiles) : nullptr;
  const int n_iter = use_sparse ? p.sparse_counts[tile] : ((ke + kTile - 1) / kTile);

  for (int iter = 0; iter < n_iter; ++iter) {
    const int k0 = use_sparse ? (sparse_list[iter] * kTile) : (iter * kTile);
#if defined(TS_ATTN_KV)
    const bool use_fp16_kv = (p.k_fp16 != nullptr) && (k0 >= rv.npast);
    const uint8_t* blk = nullptr;
    if (!use_fp16_kv) {
      const int id = block_at(p, rv.seq, k0);
      if (id < 0) {
        if (tid == 0) blk_set_error(p.error, rv.seq, model::kErrKvBlockMissing);
        continue;
      }
      blk = p.pool + static_cast<size_t>(id) * S::block_bytes(p);
    }
#else
    const int id = block_at(p, rv.seq, k0);
    if (id < 0) {
      if (tid == 0) blk_set_error(p.error, rv.seq, model::kErrKvBlockMissing);
      continue;
    }
    const uint8_t* blk = p.pool + static_cast<size_t>(id) * S::block_bytes(p);
#endif

#pragma unroll
    for (int it = 0; it < kLoadIters; ++it) {
      const int idx8 = it * kThreads + tid;
      const int key = idx8 >> 5;
      const int c8 = idx8 & 31;
      const bool live = (k0 + key) < rv.end;
      half8 kv, vv;
#if defined(TS_ATTN_KV)
      if (!live) {
        kv = half8{0, 0, 0, 0, 0, 0, 0, 0};
        vv = half8{0, 0, 0, 0, 0, 0, 0, 0};
      } else if (use_fp16_kv) {
        const int tk = rv.tok0 + (k0 + key - rv.npast);
        const size_t kv_off = (static_cast<size_t>(tk) * G + g) * D;
        kv = reinterpret_cast<const half8*>(p.k_fp16 + kv_off)[c8];
        vv = reinterpret_cast<const half8*>(p.v_fp16 + kv_off)[c8];
      } else {
        kv = Codec::key_eight(blk, G, D, g, key, c8);
        vv = Codec::value_eight(blk, G, D, g, key, c8);
      }
#else
      if (live) {
        kv = reinterpret_cast<const half8*>(blk + Codec::group_offset(G, D, false, g, key))[c8];
        vv = reinterpret_cast<const half8*>(blk + Codec::group_offset(G, D, true, g, key))[c8];
      } else {
        kv = half8{0, 0, 0, 0, 0, 0, 0, 0};
        vv = half8{0, 0, 0, 0, 0, 0, 0, 0};
      }
#endif
      *reinterpret_cast<half8*>(&k_lds[key][c8 * 8]) = kv;
#pragma unroll
      for (int j = 0; j < 8; ++j) v_lds_t[c8][j * kVtStride + key] = vv[j];
    }

#if defined(TS_ATTN_KV)
    if (wave == 0) {
      if (use_fp16_kv) {
        if constexpr (Codec::kKeyScale) {
          if (lane < kTile) k_scale_lds[idx] = scale;
        }
        if constexpr (Codec::kValueScale) {
          if (lane == 0) vn_lds = 1.0f;
          if (lane < kTile) v_scale_lds[idx] = 1.0f;
        }
      } else {
        const bool key_live = (k0 + idx) < rv.end;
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
    }
#endif
    ts_barrier();

    // 1) Scores: Q * K^T (16 FP16->FP32 WMMAs)
    float8 sc = wmma16::zero8();
#pragma unroll
    for (int st = 0; st < kSteps; ++st) {
      wmma16::use_before_next();
      const Operand q_op = wmma16::load(q_row_gmem + st * 16, lane);
      const Operand k_op = wmma16::load_b(&k_lds[0][st * 16], kKvStride, lane);
      sc = wmma16::mul_add(q_op, k_op, sc);
      wmma16::pin(sc);
    }

    // 2) Online softmax in FP32
#if defined(TS_ATTN_KV)
    const float vn = Codec::kValueScale ? vn_lds : 1.0f;
    const float sc_scale = Codec::kKeyScale ? k_scale_lds[idx] : scale;
    const float vs = Codec::kValueScale ? v_scale_lds[idx] : 1.0f;
#else
    const float vn = 1.0f;
    const float sc_scale = scale;
#endif
    const bool full_block = (nt == kTile) && (k0 + kTile <= p0 + 1) && (k0 + kTile <= ke);
    const int key = k0 + idx;
    float8 alpha;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int tok = wmma16::result_row(lane, e);
      float x = sc[e] * sc_scale;
      if (!full_block && !(tok < nt && key < ke && key <= p0 + tok)) x = -INFINITY;
      float mn = x;
#pragma unroll
      for (int q = 1; q < 16; q <<= 1) mn = fmaxf(mn, ts_shfl_xor(mn, q));
      mn = fmaxf(m[e], mn);
      alpha[e] = (m[e] == -INFINITY) ? 0.0f : __expf(m[e] - mn);
      m[e] = mn;
      const float w = (x == -INFINITY) ? 0.0f : __expf(x - mn);
      float sum = w;
#pragma unroll
      for (int q = 1; q < 16; q <<= 1) sum += ts_shfl_xor(sum, q);
      l[e] = l[e] * alpha[e] + sum;
#if defined(TS_ATTN_KV)
      w_lds[wave][tok][idx] = static_cast<ts_f16>(Codec::kValueScale ? w * vs : w);
#else
      w_lds[wave][tok][idx] = static_cast<ts_f16>(w);
#endif
      wmma16::pin(l[e]);
    }
#if defined(__HIP_DEVICE_COMPILE__)
    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif

    // 3) Values: O = O * alpha + P * V (16 vectorized load_b + WMMA steps)
    const Operand w_op = wmma16::load_a(&w_lds[wave][0][0], kWStride, lane);
#if defined(TS_ATTN_KV)
    const bool unit_vn = (!Codec::kValueScale) || use_fp16_kv;
#else
    constexpr bool unit_vn = true;
#endif
    if (unit_vn) {
#pragma unroll
      for (int st = 0; st < kSteps; ++st) {
        wmma16::use_before_next();
        const int d = st * 16 + idx;
        const Operand v_op = wmma16::load(&v_lds_t[d >> 3][(d & 7) * kVtStride], lane);
#pragma unroll
        for (int e = 0; e < 8; ++e) o[st][e] *= alpha[e];
        o[st] = wmma16::mul_add(w_op, v_op, o[st]);
        wmma16::pin(o[st]);
      }
    } else {
#pragma unroll
      for (int st = 0; st < kSteps; ++st) {
        wmma16::use_before_next();
        const int d = st * 16 + idx;
        const Operand v_op = wmma16::load(&v_lds_t[d >> 3][(d & 7) * kVtStride], lane);
        const float8 pv = wmma16::mul_add(w_op, v_op, wmma16::zero8());
#pragma unroll
        for (int e = 0; e < 8; ++e) o[st][e] = fmaf(pv[e], vn, o[st][e] * alpha[e]);
        wmma16::pin(o[st]);
      }
    }
    if (iter + 1 < n_iter) ts_barrier();
  }

  uint32_t bad = 0;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int tok = wmma16::result_row(lane, e);
    const int col = wmma16::result_col(lane, e);
    if (tok >= nt) continue;
    const float inv_l = 1.0f / l[e];
    const size_t t = static_cast<size_t>(t0 + tok);
#pragma unroll
    for (int st = 0; st < kSteps; ++st) {
      const float ov = o[st][e] * inv_l;
      if (!blk_finite(ov)) bad |= model::kErrNonFinite;
      const size_t c = static_cast<size_t>(hq) * D + st * 16 + col;
      p.out[t * S::out_ld(p) + c] = blk_to_bf16(ov);
    }
  }
  if (bad) blk_set_error(p.error, rv.seq, bad);
}

// High-throughput gfx12 (RDNA4) FlashAttention-2 D=256 prefill kernel:
// - kKvTile = 32 (pairs two 16-key KV blocks per iteration): 2x fewer softmax reductions, 2x fewer
//   Q global/L1 loads (each q_op feeds both k0 and k1 WMMAs), and 2x fewer output rescalings.
// - kQBlocks = 2 (when R % 4 == 0, kW = 8): 4 Q heads x 32 Q tokens per CTA (8 waves/CTA -> 16 waves/WGP,
//   4 waves/SIMD32, and 2x fewer K/V global loads and V transposes than 4-wave CTAs).
// - Aliases k_lds and v_lds_t in a union so total LDS stays <= 31.5 KB (<= 32 KB -> 2 CTAs/WGP on gfx1201).
// - Register-prefetches V[iter] before softmax and K[iter+2] before P*V (using non-temporal L1 loads
//   so streaming K/V never evict Q from L1), and software-pipelines Q*K^T and P*V WMMA inner loops.
// - Transposes V into bank-conflict-free 328-half groups using packed 32-bit (2-key) LDS stores.
// - Base-2 exp2f online softmax with branchless interior fast path, per-row immediate O rescaling
//   (eliminating alpha[8]), and compact WMMA loops to stay <= 192 VGPRs (8 waves/SIMD, 0 scratch).
template <class S, class Codec, int kW, int kQBlocks = 1>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kW * 32) attend_fa2_d256_gfx12_kernel(Params p) {
#if defined(TS_TILE_GFX12)
  constexpr int D = 256;
  constexpr int kKvTile = 32;
  constexpr int kSteps = D / 16;
  constexpr int kThreads = kW * 32;
  constexpr int kQHeads = kW / kQBlocks;
  constexpr int kBr = kTile * kQBlocks;
  constexpr bool kPrefetch = (kW == 8);
  static_assert(kW % kQBlocks == 0, "kW must be divisible by kQBlocks");
  constexpr int kKvStride = D + 8;            // 264 halfs = 528 B (16B aligned, bank-conflict free)
  constexpr int kVtStride = kKvTile + 8;      // 40 halfs = 80 B (16B aligned, bank-conflict free)
  constexpr int kVGroup = 8 * kVtStride + 8;  // 328 halfs = 656 B (16B aligned for ds_load_b128)
  constexpr int kWStride = kKvTile + 8;       // 40 halfs = 80 B (16B aligned, bank-conflict free)

  struct alignas(4) HalfPair {
    ts_f16 a;
    ts_f16 b;
  };
  union KvLds {
    ts_f16 k[kKvTile][kKvStride];  // 32 * 264 * 2 = 16,896 B
    ts_f16 v_t[D / 8][kVGroup];    // 32 * 328 * 2 = 20,992 B
  };
  TS_SHARED __attribute__((aligned(16))) KvLds kv_lds;
  TS_SHARED __attribute__((aligned(16))) ts_f16 w_lds[kW][kTile][kWStride];
#if defined(TS_ATTN_KV)
  TS_SHARED float k_scale_lds[kKvTile];
  TS_SHARED float v_scale_lds[kKvTile];
  TS_SHARED float vn_lds;
#endif

  const int tid = static_cast<int>(ts_thread_x());
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int idx = lane & 15;

  const RowView rv = row_view(p, 0, false);
  if (rv.seq < 0) return;

  // Reverse causal tile order with head groups as fastest-varying dimension (grid.x) for balanced wave completion.
  const int blk_g = static_cast<int>(ts_block_x());
  const int tile = static_cast<int>(gridDim.y - 1u - ts_block_y());
  const int R = S::R(p), G = S::G(p);
  const int sub_groups = R / kQHeads;
  const int g = blk_g / sub_groups;
  const int q_sub = (kQBlocks > 1) ? (wave / kQHeads) : 0;
  const int r_in_blk = (kQBlocks > 1) ? (wave % kQHeads) : wave;
  const int r = (blk_g % sub_groups) * kQHeads + r_in_blk;
  const int hq = g * R + r;

  const int cta_t0 = rv.tok0 + tile * kBr;
  const int cta_p0 = rv.npast + tile * kBr;
  const int cta_nt = min(kBr, rv.end - cta_p0);
  if (cta_nt <= 0) return;
  const int cta_ke = min(rv.end, cta_p0 + cta_nt);

  const int t0 = cta_t0 + q_sub * kTile;
  const int p0 = cta_p0 + q_sub * kTile;
  const int nt = min(kTile, max(0, rv.end - p0));
  const bool wave_live = (nt > 0);
  const int ke = wave_live ? min(rv.end, p0 + nt) : 0;

  const int q_tok = wave_live ? (t0 + min(idx, nt - 1)) : rv.tok0;
  const size_t q_row_off = (static_cast<size_t>(q_tok) * G * R + hq) * D;
  const ts_f16* q_row_gmem = reinterpret_cast<const ts_f16*>(p.q) + q_row_off;

  float m[8], l[8];
  float8 o[kSteps];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    m[e] = -INFINITY;
    l[e] = 0.0f;
  }
#pragma unroll
  for (int st = 0; st < kSteps; ++st) o[st] = wmma16::zero8();

  constexpr float kLog2e = 1.4426950408889634f;
  const float scale_log2 = S::scale(p) * kLog2e;
  constexpr int kTotalKVec8 = kKvTile * (D / 8);
  constexpr int kKLoadIters = kTotalKVec8 / kThreads;
  static_assert(kTotalKVec8 % kThreads == 0, "kTotalKVec8 must be divisible by kThreads");
  constexpr int kTotalVPairs = (kKvTile / 2) * (D / 8);
  constexpr int kVLoadIters = kTotalVPairs / kThreads;
  static_assert(kTotalVPairs % kThreads == 0, "kTotalVPairs must be divisible by kThreads");

  const bool use_sparse = (kQBlocks == 1) && (p.sparse_tiles != nullptr && p.sparse_counts != nullptr && p.sparse_max_tiles > 0);
  const int32_t* sparse_list = use_sparse ? (p.sparse_tiles + static_cast<size_t>(tile) * p.sparse_max_tiles) : nullptr;
  const int n_blocks = use_sparse ? p.sparse_counts[tile] : ((cta_ke + kTile - 1) / kTile);
  if (n_blocks <= 0) return;

  struct IterMeta {
    int k0_a;
    int k0_b;
    bool live_a;
    bool live_b;
    const uint8_t* blk0;
    const uint8_t* blk1;
#if defined(TS_ATTN_KV)
    bool use_fp16_kv0;
    bool use_fp16_kv1;
#endif
  };

  auto resolve_iter = [&](int iter) -> IterMeta {
    IterMeta im{};
    im.k0_a = use_sparse ? (sparse_list[iter] * kTile) : (iter * kTile);
    const bool has_b = (iter + 1 < n_blocks);
    im.k0_b = has_b ? (use_sparse ? (sparse_list[iter + 1] * kTile) : ((iter + 1) * kTile)) : rv.end;
    im.live_a = true;
    im.live_b = has_b;
#if defined(TS_ATTN_KV)
    im.use_fp16_kv0 = (p.k_fp16 != nullptr) && (im.k0_a >= rv.npast);
    im.use_fp16_kv1 = has_b && (p.k_fp16 != nullptr) && (im.k0_b >= rv.npast);
    if (!im.use_fp16_kv0) {
      const int id0 = block_at(p, rv.seq, im.k0_a);
      if (id0 < 0) {
        if (tid == 0) blk_set_error(p.error, rv.seq, model::kErrKvBlockMissing);
        im.live_a = false;
      } else {
        im.blk0 = p.pool + static_cast<size_t>(id0) * S::block_bytes(p);
      }
    }
    if (im.live_b && !im.use_fp16_kv1) {
      const int id1 = block_at(p, rv.seq, im.k0_b);
      if (id1 < 0) {
        if (tid == 0) blk_set_error(p.error, rv.seq, model::kErrKvBlockMissing);
        im.live_b = false;
      } else {
        im.blk1 = p.pool + static_cast<size_t>(id1) * S::block_bytes(p);
      }
    }
#else
    {
      const int id0 = block_at(p, rv.seq, im.k0_a);
      if (id0 < 0) {
        if (tid == 0) blk_set_error(p.error, rv.seq, model::kErrKvBlockMissing);
        im.live_a = false;
      } else {
        im.blk0 = p.pool + static_cast<size_t>(id0) * S::block_bytes(p);
      }
    }
    if (im.live_b) {
      const int id1 = block_at(p, rv.seq, im.k0_b);
      if (id1 < 0) {
        if (tid == 0) blk_set_error(p.error, rv.seq, model::kErrKvBlockMissing);
        im.live_b = false;
      } else {
        im.blk1 = p.pool + static_cast<size_t>(id1) * S::block_bytes(p);
      }
    }
#endif
    return im;
  };

  auto load_k_one = [&](const IterMeta& im, int it) -> half8 {
    const int idx8 = it * kThreads + tid;
    const int key32 = idx8 >> 5;
    const int c8 = idx8 & 31;
    const bool is_b = (key32 >= kTile);
    if (is_b ? !im.live_b : !im.live_a) return half8{0, 0, 0, 0, 0, 0, 0, 0};
    const int key = key32 & 15;
    const int h_k0 = is_b ? im.k0_b : im.k0_a;
    const bool live = (h_k0 + key) < rv.end;
#if defined(TS_ATTN_KV)
    const bool h_fp16 = is_b ? im.use_fp16_kv1 : im.use_fp16_kv0;
    const uint8_t* h_blk = is_b ? im.blk1 : im.blk0;
    if (!live) return half8{0, 0, 0, 0, 0, 0, 0, 0};
    if (h_fp16) {
      const int tk = rv.tok0 + (h_k0 + key - rv.npast);
      const size_t kv_off = (static_cast<size_t>(tk) * G + g) * D;
      return ts_nt_load(&reinterpret_cast<const half8*>(p.k_fp16 + kv_off)[c8]);
    }
    return Codec::key_eight(h_blk, G, D, g, key, c8);
#else
    const uint8_t* h_blk = is_b ? im.blk1 : im.blk0;
    if (!live) return half8{0, 0, 0, 0, 0, 0, 0, 0};
    return ts_nt_load(&reinterpret_cast<const half8*>(h_blk + Codec::group_offset(G, D, false, g, key))[c8]);
#endif
  };

  auto store_k_scales = [&](const IterMeta& im) {
#if defined(TS_ATTN_KV)
    if (wave == 0) {
      const bool is_b = (lane >= kTile);
      const bool h_live = is_b ? im.live_b : im.live_a;
      const bool h_fp16 = is_b ? im.use_fp16_kv1 : im.use_fp16_kv0;
      const int h_k0 = is_b ? im.k0_b : im.k0_a;
      const uint8_t* h_blk = is_b ? im.blk1 : im.blk0;
      const bool key_live = h_live && ((h_k0 + idx) < rv.end);
      if constexpr (Codec::kKeyScale) {
        k_scale_lds[lane] = (!key_live || h_fp16) ? scale_log2 : (scale_log2 * Codec::key_scale(h_blk, G, D, g, idx));
      }
      if constexpr (Codec::kValueScale) {
        const float vs = !key_live ? 0.0f : (h_fp16 ? 1.0f : Codec::value_scale(h_blk, G, D, g, idx));
        const float mv = ts_warp_max(vs);
        const float vn = kv_pow2_above(mv);
        if (lane == 0) vn_lds = vn;
        v_scale_lds[lane] = vs * (1.0f / vn);
      }
    }
#else
    (void)im;
#endif
  };

  auto load_v_pair = [&](const IterMeta& im, int it, half8& vv0, half8& vv1) {
    const int idx_pair = it * kThreads + tid;
    const int pair = idx_pair >> 5;
    const int c8 = idx_pair & 31;
    const bool is_b = (pair >= 8);
    if (is_b ? !im.live_b : !im.live_a) {
      vv0 = half8{0, 0, 0, 0, 0, 0, 0, 0};
      vv1 = half8{0, 0, 0, 0, 0, 0, 0, 0};
      return;
    }
    const int key_blk = (pair & 7) * 2;
    const int h_k0 = is_b ? im.k0_b : im.k0_a;
    const bool live0 = (h_k0 + key_blk) < rv.end;
    const bool live1 = (h_k0 + key_blk + 1) < rv.end;
#if defined(TS_ATTN_KV)
    const bool h_fp16 = is_b ? im.use_fp16_kv1 : im.use_fp16_kv0;
    const uint8_t* h_blk = is_b ? im.blk1 : im.blk0;
    if (!live0) {
      vv0 = half8{0, 0, 0, 0, 0, 0, 0, 0};
    } else if (h_fp16) {
      const int tk = rv.tok0 + (h_k0 + key_blk - rv.npast);
      const size_t kv_off = (static_cast<size_t>(tk) * G + g) * D;
      vv0 = ts_nt_load(&reinterpret_cast<const half8*>(p.v_fp16 + kv_off)[c8]);
    } else {
      vv0 = Codec::value_eight(h_blk, G, D, g, key_blk, c8);
    }
    if (!live1) {
      vv1 = half8{0, 0, 0, 0, 0, 0, 0, 0};
    } else if (h_fp16) {
      const int tk = rv.tok0 + (h_k0 + key_blk + 1 - rv.npast);
      const size_t kv_off = (static_cast<size_t>(tk) * G + g) * D;
      vv1 = ts_nt_load(&reinterpret_cast<const half8*>(p.v_fp16 + kv_off)[c8]);
    } else {
      vv1 = Codec::value_eight(h_blk, G, D, g, key_blk + 1, c8);
    }
#else
    const uint8_t* h_blk = is_b ? im.blk1 : im.blk0;
    vv0 = live0 ? ts_nt_load(&reinterpret_cast<const half8*>(h_blk + Codec::group_offset(G, D, true, g, key_blk))[c8])
                : half8{0, 0, 0, 0, 0, 0, 0, 0};
    vv1 = live1 ? ts_nt_load(&reinterpret_cast<const half8*>(h_blk + Codec::group_offset(G, D, true, g, key_blk + 1))[c8])
                : half8{0, 0, 0, 0, 0, 0, 0, 0};
#endif
  };

  IterMeta cur = resolve_iter(0);
  if constexpr (kPrefetch) {
#pragma unroll
    for (int it = 0; it < kKLoadIters; ++it) {
      const int idx8 = it * kThreads + tid;
      const int key32 = idx8 >> 5;
      const int c8 = idx8 & 31;
      const bool is_b = (key32 >= kTile);
      if (is_b ? !cur.live_b : !cur.live_a) continue;
      *reinterpret_cast<half8*>(&kv_lds.k[key32][c8 * 8]) = load_k_one(cur, it);
    }
    store_k_scales(cur);
    ts_barrier();
  }

  for (int iter = 0; iter < n_blocks; iter += 2) {
    if constexpr (!kPrefetch) {
      if (iter > 0) cur = resolve_iter(iter);
      if (!cur.live_a && !cur.live_b) continue;
      // 1) Load 32 K vectors into kv_lds.k (+ K/V scales if quantized KV)
#pragma unroll
      for (int it = 0; it < kKLoadIters; ++it) {
        if ((it & 3) == 0) wmma16::use_before_next();
        const int idx8 = it * kThreads + tid;
        const int key32 = idx8 >> 5;
        const int c8 = idx8 & 31;
        const bool is_b = (key32 >= kTile);
        if (is_b ? !cur.live_b : !cur.live_a) continue;
        *reinterpret_cast<half8*>(&kv_lds.k[key32][c8 * 8]) = load_k_one(cur, it);
      }
      store_k_scales(cur);
      ts_barrier();
    }

    const bool w_live_a = wave_live && cur.live_a && (cur.k0_a < ke);
    const bool w_live_b = wave_live && cur.live_b && (cur.k0_b < ke);

    // 2) Scores: Q * K^T for 32 keys (software-pipelined Q and K loads overlap with WMMAs)
    float8 sc0 = wmma16::zero8();
    float8 sc1 = wmma16::zero8();
    if (w_live_a && w_live_b) {
      Operand q_cur = wmma16::load(q_row_gmem, lane);
      Operand k0_cur = wmma16::load_b(&kv_lds.k[0][0], kKvStride, lane);
#pragma unroll
      for (int st = 0; st < kSteps; ++st) {
        wmma16::use_before_next();
        const Operand k1_op = wmma16::load_b(&kv_lds.k[kTile][st * 16], kKvStride, lane);
        Operand q_nxt;
        if (st + 1 < kSteps) q_nxt = wmma16::load(q_row_gmem + (st + 1) * 16, lane);
        sc0 = wmma16::mul_add(q_cur, k0_cur, sc0);
        if (st + 1 < kSteps) k0_cur = wmma16::load_b(&kv_lds.k[0][(st + 1) * 16], kKvStride, lane);
        sc1 = wmma16::mul_add(q_cur, k1_op, sc1);
        wmma16::pin(sc0);
        wmma16::pin(sc1);
        if (st + 1 < kSteps) q_cur = q_nxt;
      }
    } else if (w_live_a) {
      Operand q_cur = wmma16::load(q_row_gmem, lane);
      Operand k0_cur = wmma16::load_b(&kv_lds.k[0][0], kKvStride, lane);
#pragma unroll
      for (int st = 0; st < kSteps; ++st) {
        wmma16::use_before_next();
        Operand q_nxt, k0_nxt;
        if (st + 1 < kSteps) {
          q_nxt = wmma16::load(q_row_gmem + (st + 1) * 16, lane);
          k0_nxt = wmma16::load_b(&kv_lds.k[0][(st + 1) * 16], kKvStride, lane);
        }
        sc0 = wmma16::mul_add(q_cur, k0_cur, sc0);
        wmma16::pin(sc0);
        if (st + 1 < kSteps) {
          q_cur = q_nxt;
          k0_cur = k0_nxt;
        }
      }
    } else if (w_live_b) {
      Operand q_cur = wmma16::load(q_row_gmem, lane);
      Operand k1_cur = wmma16::load_b(&kv_lds.k[kTile][0], kKvStride, lane);
#pragma unroll
      for (int st = 0; st < kSteps; ++st) {
        wmma16::use_before_next();
        Operand q_nxt, k1_nxt;
        if (st + 1 < kSteps) {
          q_nxt = wmma16::load(q_row_gmem + (st + 1) * 16, lane);
          k1_nxt = wmma16::load_b(&kv_lds.k[kTile][(st + 1) * 16], kKvStride, lane);
        }
        sc1 = wmma16::mul_add(q_cur, k1_cur, sc1);
        wmma16::pin(sc1);
        if (st + 1 < kSteps) {
          q_cur = q_nxt;
          k1_cur = k1_nxt;
        }
      }
    }

    // Prefetch V[iter] from global memory into registers before softmax so global latency overlaps with softmax.
    half8 v0_pf[kPrefetch ? kVLoadIters : 1];
    half8 v1_pf[kPrefetch ? kVLoadIters : 1];
    if constexpr (kPrefetch) {
      wmma16::use_before_next();
#pragma unroll
      for (int it = 0; it < kVLoadIters; ++it) load_v_pair(cur, it, v0_pf[it], v1_pf[it]);
      wmma16::use_before_next();
    }

    // 3) Online base-2 exp2f softmax in FP32 across all 32 keys (immediate per-row O rescaling)
    if (w_live_a || w_live_b) {
#if defined(TS_ATTN_KV)
      const float sc_scale0 = Codec::kKeyScale ? k_scale_lds[idx] : scale_log2;
      const float sc_scale1 = Codec::kKeyScale ? k_scale_lds[kTile + idx] : scale_log2;
      const float vs0 = Codec::kValueScale ? v_scale_lds[idx] : 1.0f;
      const float vs1 = Codec::kValueScale ? v_scale_lds[kTile + idx] : 1.0f;
      const bool all_unit_scale = (!Codec::kKeyScale) || (cur.use_fp16_kv0 && cur.use_fp16_kv1);
#else
      const float sc_scale0 = scale_log2;
      const float sc_scale1 = scale_log2;
      constexpr bool all_unit_scale = true;
#endif
      const bool full_block0 = w_live_a && (nt == kTile) && (cur.k0_a + kTile <= p0 + 1) && (cur.k0_a + kTile <= ke);
      const bool full_block1 = w_live_b && (nt == kTile) && (cur.k0_b + kTile <= p0 + 1) && (cur.k0_b + kTile <= ke);
      const bool full_interior = full_block0 && full_block1 && all_unit_scale;
      if (full_interior) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int tok = wmma16::result_row(lane, e);
          float mn_raw = fmaxf(sc0[e], sc1[e]);
#pragma unroll
          for (int q = 1; q < 16; q <<= 1) mn_raw = fmaxf(mn_raw, ts_shfl_xor(mn_raw, q));
          const float mn = fmaxf(m[e], mn_raw * scale_log2);
          const float a = (m[e] == -INFINITY) ? 0.0f : ((mn == m[e]) ? 1.0f : exp2f(m[e] - mn));
          if (ts_ballot(a != 1.0f) != 0u) {
#pragma unroll
            for (int st = 0; st < kSteps; ++st) o[st][e] *= a;
          }
          m[e] = mn;
          const float w0 = exp2f(fmaf(sc0[e], scale_log2, -mn));
          const float w1 = exp2f(fmaf(sc1[e], scale_log2, -mn));
          float sum = w0 + w1;
#pragma unroll
          for (int q = 1; q < 16; q <<= 1) sum += ts_shfl_xor(sum, q);
          l[e] = fmaf(l[e], a, sum);
#if defined(TS_ATTN_KV)
          w_lds[wave][tok][idx] = static_cast<ts_f16>(Codec::kValueScale ? w0 * vs0 : w0);
          w_lds[wave][tok][kTile + idx] = static_cast<ts_f16>(Codec::kValueScale ? w1 * vs1 : w1);
#else
          w_lds[wave][tok][idx] = static_cast<ts_f16>(w0);
          w_lds[wave][tok][kTile + idx] = static_cast<ts_f16>(w1);
#endif
          wmma16::pin(l[e]);
        }
      } else {
        const int key0 = cur.k0_a + idx;
        const int key1 = cur.k0_b + idx;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int tok = wmma16::result_row(lane, e);
          float x0 = w_live_a ? (sc0[e] * sc_scale0) : -INFINITY;
          float x1 = w_live_b ? (sc1[e] * sc_scale1) : -INFINITY;
          if (!full_block0 && !(w_live_a && tok < nt && key0 < ke && key0 <= p0 + tok)) x0 = -INFINITY;
          if (!full_block1 && !(w_live_b && tok < nt && key1 < ke && key1 <= p0 + tok)) x1 = -INFINITY;
          float mn = fmaxf(x0, x1);
#pragma unroll
          for (int q = 1; q < 16; q <<= 1) mn = fmaxf(mn, ts_shfl_xor(mn, q));
          mn = fmaxf(m[e], mn);
          const float a = (m[e] == -INFINITY) ? 0.0f : ((mn == m[e]) ? 1.0f : exp2f(m[e] - mn));
          if (ts_ballot(a != 1.0f) != 0u) {
#pragma unroll
            for (int st = 0; st < kSteps; ++st) o[st][e] *= a;
          }
          m[e] = mn;
          const float w0 = (x0 == -INFINITY) ? 0.0f : exp2f(x0 - mn);
          const float w1 = (x1 == -INFINITY) ? 0.0f : exp2f(x1 - mn);
          float sum = w0 + w1;
#pragma unroll
          for (int q = 1; q < 16; q <<= 1) sum += ts_shfl_xor(sum, q);
          l[e] = fmaf(l[e], a, sum);
#if defined(TS_ATTN_KV)
          if (w_live_a) w_lds[wave][tok][idx] = static_cast<ts_f16>(Codec::kValueScale ? w0 * vs0 : w0);
          if (w_live_b) w_lds[wave][tok][kTile + idx] = static_cast<ts_f16>(Codec::kValueScale ? w1 * vs1 : w1);
#else
          if (w_live_a) w_lds[wave][tok][idx] = static_cast<ts_f16>(w0);
          if (w_live_b) w_lds[wave][tok][kTile + idx] = static_cast<ts_f16>(w1);
#endif
          wmma16::pin(l[e]);
        }
      }
    }
    // Ensure all waves finished reading kv_lds.k and writing w_lds before overwriting kv_lds with V.
    ts_barrier();

    // 4) Transpose 32 V vectors into kv_lds.v_t using packed 32-bit (2-key) stores
    if constexpr (kPrefetch) {
#pragma unroll
      for (int it = 0; it < kVLoadIters; ++it) {
        const int idx_pair = it * kThreads + tid;
        const int pair = idx_pair >> 5;
        const int c8 = idx_pair & 31;
        const bool is_b = (pair >= 8);
        if (is_b ? !cur.live_b : !cur.live_a) continue;
        const int key32 = pair * 2;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          *reinterpret_cast<HalfPair*>(&kv_lds.v_t[c8][j * kVtStride + key32]) = HalfPair{v0_pf[it][j], v1_pf[it][j]};
        }
      }
    } else {
#pragma unroll
      for (int it = 0; it < kVLoadIters; ++it) {
        if ((it & 1) == 0) wmma16::use_before_next();
        const int idx_pair = it * kThreads + tid;
        const int pair = idx_pair >> 5;
        const int c8 = idx_pair & 31;
        const bool is_b = (pair >= 8);
        if (is_b ? !cur.live_b : !cur.live_a) continue;
        const int key32 = pair * 2;
        half8 vv0, vv1;
        load_v_pair(cur, it, vv0, vv1);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          *reinterpret_cast<HalfPair*>(&kv_lds.v_t[c8][j * kVtStride + key32]) = HalfPair{vv0[j], vv1[j]};
        }
      }
    }
    ts_barrier();

    // Prefetch next K tile into registers before P * V so global latency overlaps with all 32 WMMAs.
    const bool has_next = (iter + 2 < n_blocks);
    IterMeta nxt{};
    half8 k_pf[kPrefetch ? kKLoadIters : 1];
    if constexpr (kPrefetch) {
      if (has_next) {
        nxt = resolve_iter(iter + 2);
        wmma16::use_before_next();
#pragma unroll
        for (int it = 0; it < kKLoadIters; ++it) k_pf[it] = load_k_one(nxt, it);
        wmma16::use_before_next();
      }
    }

    // 5) Values: O = O + P * V (2 WMMAs per D-step; software-pipelined V LDS loads, 0 extra VGPRs)
    if (w_live_a || w_live_b) {
      const Operand w0_op = w_live_a ? wmma16::load_a(&w_lds[wave][0][0], kWStride, lane) : Operand{0, 0, 0, 0, 0, 0, 0, 0};
      const Operand w1_op = w_live_b ? wmma16::load_a(&w_lds[wave][0][kTile], kWStride, lane) : Operand{0, 0, 0, 0, 0, 0, 0, 0};
#if defined(TS_ATTN_KV)
      const float vn = Codec::kValueScale ? vn_lds : 1.0f;
      const bool unit_vn = (!Codec::kValueScale) || ((!w_live_a || cur.use_fp16_kv0) && (!w_live_b || cur.use_fp16_kv1));
#else
      const float vn = 1.0f;
      constexpr bool unit_vn = true;
#endif
      if (unit_vn) {
        if (w_live_a && w_live_b) {
          Operand v0_cur = wmma16::load(&kv_lds.v_t[idx >> 3][(idx & 7) * kVtStride], lane);
#pragma unroll
          for (int st = 0; st < kSteps; ++st) {
            wmma16::use_before_next();
            const int d = st * 16 + idx;
            const Operand v1_op = wmma16::load(&kv_lds.v_t[d >> 3][(d & 7) * kVtStride + kTile], lane);
            o[st] = wmma16::mul_add(w0_op, v0_cur, o[st]);
            if (st + 1 < kSteps) {
              const int dn = (st + 1) * 16 + idx;
              v0_cur = wmma16::load(&kv_lds.v_t[dn >> 3][(dn & 7) * kVtStride], lane);
            }
            o[st] = wmma16::mul_add(w1_op, v1_op, o[st]);
            wmma16::pin(o[st]);
          }
        } else if (w_live_a) {
          Operand v0_cur = wmma16::load(&kv_lds.v_t[idx >> 3][(idx & 7) * kVtStride], lane);
#pragma unroll
          for (int st = 0; st < kSteps; ++st) {
            wmma16::use_before_next();
            Operand v0_nxt;
            if (st + 1 < kSteps) {
              const int dn = (st + 1) * 16 + idx;
              v0_nxt = wmma16::load(&kv_lds.v_t[dn >> 3][(dn & 7) * kVtStride], lane);
            }
            o[st] = wmma16::mul_add(w0_op, v0_cur, o[st]);
            wmma16::pin(o[st]);
            if (st + 1 < kSteps) v0_cur = v0_nxt;
          }
        } else {
          Operand v1_cur = wmma16::load(&kv_lds.v_t[idx >> 3][(idx & 7) * kVtStride + kTile], lane);
#pragma unroll
          for (int st = 0; st < kSteps; ++st) {
            wmma16::use_before_next();
            Operand v1_nxt;
            if (st + 1 < kSteps) {
              const int dn = (st + 1) * 16 + idx;
              v1_nxt = wmma16::load(&kv_lds.v_t[dn >> 3][(dn & 7) * kVtStride + kTile], lane);
            }
            o[st] = wmma16::mul_add(w1_op, v1_cur, o[st]);
            wmma16::pin(o[st]);
            if (st + 1 < kSteps) v1_cur = v1_nxt;
          }
        }
      } else {
#pragma unroll
        for (int st = 0; st < kSteps; ++st) {
          wmma16::use_before_next();
          const int d = st * 16 + idx;
          float8 pv = wmma16::zero8();
          if (w_live_a) {
            const Operand v0_op = wmma16::load(&kv_lds.v_t[d >> 3][(d & 7) * kVtStride], lane);
            pv = wmma16::mul_add(w0_op, v0_op, pv);
          }
          if (w_live_b) {
            const Operand v1_op = wmma16::load(&kv_lds.v_t[d >> 3][(d & 7) * kVtStride + kTile], lane);
            pv = wmma16::mul_add(w1_op, v1_op, pv);
          }
#pragma unroll
          for (int e = 0; e < 8; ++e) o[st][e] = fmaf(pv[e], vn, o[st][e]);
          wmma16::pin(o[st]);
        }
      }
    }

    if (has_next) {
      ts_barrier();
      if constexpr (kPrefetch) {
        cur = nxt;
#pragma unroll
        for (int it = 0; it < kKLoadIters; ++it) {
          const int idx8 = it * kThreads + tid;
          const int key32 = idx8 >> 5;
          const int c8 = idx8 & 31;
          const bool is_b = (key32 >= kTile);
          if (is_b ? !cur.live_b : !cur.live_a) continue;
          *reinterpret_cast<half8*>(&kv_lds.k[key32][c8 * 8]) = k_pf[it];
        }
        store_k_scales(cur);
        ts_barrier();
      }
    }
  }

  if (!wave_live) return;
  uint32_t bad = 0;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int tok = wmma16::result_row(lane, e);
    const int col = wmma16::result_col(lane, e);
    if (tok >= nt) continue;
    const float inv_l = 1.0f / l[e];
    const size_t t = static_cast<size_t>(t0 + tok);
#pragma unroll
    for (int st = 0; st < kSteps; ++st) {
      const float ov = o[st][e] * inv_l;
      if (!blk_finite(ov)) bad |= model::kErrNonFinite;
      const size_t c = static_cast<size_t>(hq) * D + st * 16 + col;
      p.out[t * S::out_ld(p) + c] = blk_to_bf16(ov);
    }
  }
  if (bad) blk_set_error(p.error, rv.seq, bad);
#else
  (void)p;
#endif
}
#endif

#if !defined(TS_PREFILL_FIXED_NS)
// ---- Qwen4 Block-4 Sparse Attention (QSA) prefill indexer kernels ----

// Summarizes every 4 consecutive raw indexer keys [4*b..4*b+3] into one block key in qsa_k_cache:
// average(4 raw keys) -> RMSNorm(1 + k_gain) -> partial 1D NeoX RoPE (rot_dim=64) -> BF16.
// Partial trailing blocks (< 4 tokens) are saved into qsa_k_ring for the next prefill chunk.
TS_GLOBAL void TS_LAUNCH_BOUNDS(32) qsa_update_k_cache_kernel(Params p) {
  const int lane = static_cast<int>(ts_thread_x());
  const RowView rv = row_view(p, static_cast<int>(ts_block_y()), false);
  if (rv.seq < 0 || rv.tok0 < 0 || rv.tok0 > p.tokens - rv.ntok || ((rv.end - 1) >> 2) >= p.qsa_max_blocks) return;
  const int b_first = rv.npast >> 2;
  const int b_last = (rv.end - 1) >> 2;
  const int blk = b_first + static_cast<int>(ts_block_x());
  if (blk > b_last || blk >= p.qsa_max_blocks) return;

  const int k_base = p.qsa_n_heads * 128;
  float* ring_seq = p.qsa_k_ring + static_cast<size_t>(rv.seq) * p.qsa_ring_size * 128;

  if ((blk * 4 + 3) < rv.end) {
    float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int pos = blk * 4 + s;
      if (pos < rv.npast) {
        const float* rsrc = ring_seq + (pos & (p.qsa_ring_size - 1)) * 128;
#pragma unroll
        for (int j = 0; j < 4; ++j) sum[j] += rsrc[lane + j * 32];
      } else {
        const uint16_t* ksrc = p.qsa_qk + static_cast<size_t>(rv.tok0 + (pos - rv.npast)) * p.qsa_qk_ld + k_base;
#pragma unroll
        for (int j = 0; j < 4; ++j) sum[j] += blk_bf16(ksrc[lane + j * 32]);
      }
    }
    float v[4];
    float sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      v[j] = 0.25f * sum[j];
      sq += attn_square(v[j]);
    }
    const float ss = ts_warp_sum(sq);
    const float r = attn_norm_factor(ss, 128, p.eps);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float g = p.qsa_k_gain ? (blk_bf16(p.qsa_k_gain[lane + j * 32]) + p.gain_bias) : 1.0f;
      v[j] = attn_norm_apply(v[j], r, g);
    }
    if (p.rot_dim == 64) {
      const auto cs = rope_cs(p.turns[lane], blk * 4);
      const float r0 = rope_rotate(cs, false, v[0], v[1]);
      const float r1 = rope_rotate(cs, true, v[1], v[0]);
      v[0] = r0;
      v[1] = r1;
    }
    uint16_t* dst = p.qsa_k_cache + (static_cast<size_t>(rv.seq) * p.qsa_max_blocks + blk) * 128;
#pragma unroll
    for (int j = 0; j < 4; ++j) dst[lane + j * 32] = blk_to_bf16(v[j]);
  }
}

// Save after all completed blocks finish reading the previous ring. Verification
// can rewind into a completed block, so retain the full recent window.
TS_GLOBAL void TS_LAUNCH_BOUNDS(32) qsa_save_k_ring_kernel(Params p) {
  const int lane = static_cast<int>(ts_thread_x());
  const RowView rv = row_view(p, static_cast<int>(ts_block_x()), false);
  if (rv.seq < 0 || rv.tok0 < 0 || rv.tok0 > p.tokens - rv.ntok || ((rv.end - 1) >> 2) >= p.qsa_max_blocks) return;
  const int k_base = p.qsa_n_heads * 128;
  float* ring_seq = p.qsa_k_ring + static_cast<size_t>(rv.seq) * p.qsa_ring_size * 128;
  const int first = p.qsa_ring_size == 4 ? (rv.end & ~3) : rv.end - p.qsa_ring_size;
  for (int pos = max(rv.npast, first); pos < rv.end; ++pos) {
    const uint16_t* ksrc = p.qsa_qk + static_cast<size_t>(rv.tok0 + pos - rv.npast) * p.qsa_qk_ld + k_base;
    float* rdst = ring_seq + (pos & (p.qsa_ring_size - 1)) * 128;
#pragma unroll
    for (int j = 0; j < 4; ++j) rdst[lane + j * 32] = blk_bf16(ksrc[lane + j * 32]);
  }
}

Status update_qsa(backend::Stream& stream, const Params& p) {
  const unsigned candidates = (static_cast<unsigned>(p.tokens) + 3u) / 4u + 1u;
  const unsigned rows = static_cast<unsigned>(p.rows);
  TS_RETURN_IF_ERROR(TS_LAUNCH(qsa_update_k_cache_kernel, dim3(candidates, rows, 1), dim3(32), 0, stream, p));
  return TS_LAUNCH(qsa_save_k_ring_kernel, dim3(rows), dim3(32), 0, stream, p);
}

// Per-Q-tile exact top-kSel K-tile selector over the compressed block-4 key cache.
// Always retains sink K-tiles (first 64 tokens), local window K-tiles ([p0 - 256, ke)), and any unindexed tiles.
// Outputs ascending-sorted K-tile indices into p.sparse_tiles[tile * kSel ..] and count into p.sparse_counts[tile].
template <int kBr, int kBc, int kSel, int kMRep>
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) qsa_select_tiles_kernel(Params p) {
  static_assert(kBc % 4 == 0, "K-tile width must be a multiple of block-4");
  static_assert((kSel & (kSel - 1)) == 0 && kSel <= 128, "kSel must be a power of 2 <= 128");
  constexpr int kN = 2 * kSel;
  constexpr int kBlocksPerTile = kBc / 4;
  constexpr int kSinkTiles = 64 / kBc;

  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tile = static_cast<int>(ts_block_x());

  const RowView rv = row_view(p, 0, false);
  if (rv.seq < 0) return;

  const int t0 = rv.tok0 + tile * kBr;
  const int p0 = rv.npast + tile * kBr;
  const int nt = min(kBr, rv.end - p0);
  if (nt <= 0) return;
  const int ke = min(rv.end, p0 + nt);
  const int num_ktiles = (ke + kBc - 1) / kBc;

  int32_t* out_tiles = p.sparse_tiles + static_cast<size_t>(tile) * kSel;
  if (num_ktiles <= kSel) {
    if (tid < num_ktiles) out_tiles[tid] = tid;
    if (tid == 0) p.sparse_counts[tile] = num_ktiles;
    return;
  }

  // Sum of the 4 normalized + rotated indexer Q heads per representative query (linear in inner product).
  TS_SHARED float q_sum[kMRep][128];
  TS_SHARED float top_sc[kN];
  TS_SHARED int32_t top_id[kN];

  // Step 1: Preprocess kMRep representative queries in this Q-tile (one warp per query).
  if (warp < kMRep) {
    const int r_off = min(((warp * 2 + 1) * kBr) / (2 * kMRep), nt - 1);
    const int rpos = p0 + r_off;
    const uint16_t* qrow = p.qsa_qk + static_cast<size_t>(t0 + r_off) * p.qsa_qk_ld;
    float qacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const auto cs = (p.rot_dim == 64) ? rope_cs(p.turns[lane], rpos) : rope_cs(0, 0);
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const uint16_t* qh = qrow + h * 128;
      float v[4];
      float sq = 0.0f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        v[j] = blk_bf16(qh[lane + j * 32]);
        sq += attn_square(v[j]);
      }
      const float ss = ts_warp_sum(sq);
      const float r = attn_norm_factor(ss, 128, p.eps);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float g = p.qsa_q_gain ? (blk_bf16(p.qsa_q_gain[lane + j * 32]) + p.gain_bias) : 1.0f;
        v[j] = attn_norm_apply(v[j], r, g);
      }
      if (p.rot_dim == 64) {
        const float r0 = rope_rotate(cs, false, v[0], v[1]);
        const float r1 = rope_rotate(cs, true, v[1], v[0]);
        v[0] = r0;
        v[1] = r1;
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) qacc[j] += v[j];
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) q_sum[warp][lane + j * 32] = qacc[j];
  }
  if (tid < kSel) {
    top_sc[tid] = -INFINITY;
    top_id[tid] = -1;
  }
  ts_barrier();

  auto bitonic_sort = [&](int n, bool by_score) {
    for (int size = 2; size <= n; size <<= 1) {
      for (int stride = size >> 1; stride > 0; stride >>= 1) {
        if (tid < n) {
          const int ixj = tid ^ stride;
          if (ixj > tid) {
            const bool asc = ((tid & size) == 0);
            bool a_before_b;
            if (by_score) {
              a_before_b = (top_sc[tid] > top_sc[ixj]) ||
                           (top_sc[tid] == top_sc[ixj] && (top_id[ixj] < 0 || (top_id[tid] >= 0 && top_id[tid] < top_id[ixj])));
            } else {
              if (top_id[tid] < 0) a_before_b = false;
              else if (top_id[ixj] < 0) a_before_b = true;
              else a_before_b = (top_id[tid] < top_id[ixj]);
            }
            if (asc ? !a_before_b : a_before_b) {
              const float tsc = top_sc[tid];
              top_sc[tid] = top_sc[ixj];
              top_sc[ixj] = tsc;
              const int32_t tidv = top_id[tid];
              top_id[tid] = top_id[ixj];
              top_id[ixj] = tidv;
            }
          }
        }
        ts_barrier();
      }
    }
  };

  // Step 2: Stream K-tiles in batches of kSel, merging into top_sc[0..kSel-1].
  const int n_completed_blocks = min(rv.end >> 2, p.qsa_max_blocks);
  const int valid_lim = (p.qsa_valid_blocks >= 0) ? min(p.qsa_valid_blocks, n_completed_blocks) : n_completed_blocks;
  const uint16_t* k_cache_seq = p.qsa_k_cache + static_cast<size_t>(rv.seq) * p.qsa_max_blocks * 128;

  for (int base = 0; base < num_ktiles; base += kSel) {
    for (int i = warp; i < kSel; i += 8) {
      const int kt = base + i;
      if (kt >= num_ktiles) {
        if (lane == 0) {
          top_sc[kSel + i] = -INFINITY;
          top_id[kSel + i] = -1;
        }
      } else {
        const bool is_forced = (kt < kSinkTiles) || ((kt + 1) * kBc > p0 - 256) || ((kt + 1) * kBlocksPerTile > valid_lim);
        if (is_forced) {
          if (lane == 0) {
            top_sc[kSel + i] = 1e30f;
            top_id[kSel + i] = kt;
          }
        } else {
          float best = -INFINITY;
          for (int sb = 0; sb < kBlocksPerTile; ++sb) {
            const int blk = kt * kBlocksPerTile + sb;
            if (blk >= valid_lim) break;
            const uint16_t* kb = k_cache_seq + static_cast<size_t>(blk) * 128;
            const float k0 = blk_bf16(kb[lane]);
            const float k1 = blk_bf16(kb[lane + 32]);
            const float k2 = blk_bf16(kb[lane + 64]);
            const float k3 = blk_bf16(kb[lane + 96]);
#pragma unroll
            for (int m = 0; m < kMRep; ++m) {
              const float* qp = q_sum[m];
              const float partial = fmaf(k0, qp[lane], fmaf(k1, qp[lane + 32], fmaf(k2, qp[lane + 64], k3 * qp[lane + 96])));
              const float sc = ts_warp_sum(partial);
              best = fmaxf(best, sc);
            }
          }
          if (lane == 0) {
            top_sc[kSel + i] = best;
            top_id[kSel + i] = kt;
          }
        }
      }
    }
    ts_barrier();
    bitonic_sort(kN, true);
  }

  // Step 3: Sort the selected kSel tile IDs ascending for monotonic KV access.
  bitonic_sort(kSel, false);
  if (tid < kSel && top_id[tid] >= 0) out_tiles[tid] = top_id[tid];
  if (tid == 0) p.sparse_counts[tile] = kSel;
}

inline int32_t* qsa_acquire_tile_scratch(backend::Stream& stream, int need_ints) {
  static constexpr int kMaxScratchInts = 1024 * 1024;  // 4 MiB (up to 8192 Q-tiles x 128 K-tiles)
  if (need_ints > kMaxScratchInts) return nullptr;
  static std::mutex mu;
  static std::atomic<int32_t*> scratch[16];
  int dev = 0;
#if defined(TS_DEVICE_CUDA)
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return nullptr;
#else
  if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) return nullptr;
#endif
  int32_t* cur = scratch[dev].load(std::memory_order_acquire);
  if (cur) return cur;
  std::lock_guard<std::mutex> lock(mu);
  cur = scratch[dev].load(std::memory_order_relaxed);
  if (!cur) {
    void* ptr = nullptr;
    const size_t bytes = static_cast<size_t>(kMaxScratchInts) * sizeof(int32_t);
#if defined(TS_DEVICE_CUDA)
    (void)stream;
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    const cudaError_t ex_err = cudaThreadExchangeStreamCaptureMode(&mode);
    if (ex_err != cudaSuccess) {
      TS_LOG_WARN("qsa_acquire_tile_scratch: cudaThreadExchangeStreamCaptureMode enter failed: %s",
                  cudaGetErrorString(ex_err));
    }
    const cudaError_t alloc_err = cudaMalloc(&ptr, bytes);
    if (alloc_err == cudaSuccess) {
      cur = static_cast<int32_t*>(ptr);
    } else {
      TS_LOG_WARN("qsa_acquire_tile_scratch: cudaMalloc(%zu) failed: %s", bytes, cudaGetErrorString(alloc_err));
    }
    if (ex_err == cudaSuccess) {
      const cudaError_t res_err = cudaThreadExchangeStreamCaptureMode(&mode);
      if (res_err != cudaSuccess) {
        TS_LOG_WARN("qsa_acquire_tile_scratch: cudaThreadExchangeStreamCaptureMode restore failed: %s",
                    cudaGetErrorString(res_err));
      }
    }
#else
    (void)stream.synchronize();
    if (hipMalloc(&ptr, bytes) == hipSuccess) cur = static_cast<int32_t*>(ptr);
#endif
    if (cur) scratch[dev].store(cur, std::memory_order_release);
  }
  return cur;
}
inline int32_t* qsa_resolve_tile_scratch(backend::Stream& stream, const Params& p, int need_ints) {
  if (p.qsa_tile_scratch && need_ints <= p.qsa_tile_scratch_ints) return p.qsa_tile_scratch;
  return qsa_acquire_tile_scratch(stream, need_ints);
}
#endif  // !TS_PREFILL_FIXED_NS

// ---- launch ----------------------------------------------------------------------------------------------------------

template <class S, class Codec>
Status launch_attend(backend::Stream& stream, const Params& p, unsigned tiles) {
  const unsigned G = static_cast<unsigned>(p.G), nsplit = static_cast<unsigned>(p.nsplit);
  const int R = p.R;
  if constexpr (S::D <= 128) {
    if (R % 4 == 0)
      return TS_LAUNCH((attend_kernel<S, Codec, 4>), dim3(G * static_cast<unsigned>(R / 4), tiles, nsplit), dim3(128), 0, stream, p);
    if (R % 3 == 0)
      return TS_LAUNCH((attend_kernel<S, Codec, 3>), dim3(G * static_cast<unsigned>(R / 3), tiles, nsplit), dim3(96), 0, stream, p);
    if (R % 2 == 0)
      return TS_LAUNCH((attend_kernel<S, Codec, 2>), dim3(G * static_cast<unsigned>(R / 2), tiles, nsplit), dim3(64), 0, stream, p);
  }
  size_t dyn_smem = 0;
#if defined(TS_DEVICE_CUDA)
  if constexpr (S::D == 256) {
    if (R % 6 == 0) {
      constexpr size_t kQDyn6 = static_cast<size_t>(6) * kTile * 256 * sizeof(ts_f16);
      static int ok6 = -1;
      if (ok6 < 0) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(static_cast<cudaStream_t>(stream.native_handle()), &cap) == cudaSuccess &&
            cap == cudaStreamCaptureStatusNone) {
          const cudaError_t err = cudaFuncSetAttribute(attend_kernel<S, Codec, 6>,
                                                       cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                       static_cast<int>(kQDyn6));
          if (err == cudaSuccess) {
            ok6 = 1;
          } else {
            TS_LOG_WARN("attn_prefill: cudaFuncSetAttribute(attend_kernel<6>, %zu) failed: %s",
                        kQDyn6, cudaGetErrorString(err));
            ok6 = 0;
          }
        }
      }
      if (ok6 > 0) {
        return TS_LAUNCH((attend_kernel<S, Codec, 6>), dim3(G * static_cast<unsigned>(R / 6), tiles, nsplit), dim3(192),
                         kQDyn6, stream, p);
      }
    }
    if (R % 3 == 0)
      return TS_LAUNCH((attend_kernel<S, Codec, 3>), dim3(G * static_cast<unsigned>(R / 3), tiles, nsplit), dim3(96), 0,
                       stream, p);
    if (R % 2 == 0)
      return TS_LAUNCH((attend_kernel<S, Codec, 2>), dim3(G * static_cast<unsigned>(R / 2), tiles, nsplit), dim3(64), 0,
                       stream, p);
  }
  if constexpr (S::D > 256) {
    dyn_smem = static_cast<size_t>(S::D / 16) * 32 * 2 * sizeof(float4);
    static int ok1 = -1;
    if (ok1 < 0) {
      cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
      if (cudaStreamIsCapturing(static_cast<cudaStream_t>(stream.native_handle()), &cap) == cudaSuccess &&
          cap == cudaStreamCaptureStatusNone) {
        const cudaError_t err = cudaFuncSetAttribute(attend_kernel<S, Codec, 1>,
                                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                     static_cast<int>(dyn_smem));
        if (err != cudaSuccess) {
          return device_error("attn_prefill: cudaFuncSetAttribute(attend_kernel<1>, %zu) failed: %s",
                              dyn_smem, cudaGetErrorString(err));
        }
        ok1 = 1;
      }
    }
  }
#endif
  return TS_LAUNCH((attend_kernel<S, Codec, 1>), dim3(G * static_cast<unsigned>(R), tiles, nsplit), dim3(32), dyn_smem, stream, p);
}

#if defined(TS_DEVICE_HIP)
inline bool is_gfx12_device() {
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) return false;
  static std::atomic<int> cached[16];
  const int v = cached[dev].load(std::memory_order_relaxed);
  if (v != 0) return v > 0;
  hipDeviceProp_t props{};
  const bool ok = (hipGetDeviceProperties(&props, dev) == hipSuccess) &&
                  (std::strncmp(props.gcnArchName, "gfx12", 5) == 0);
  cached[dev].store(ok ? 1 : -1, std::memory_order_relaxed);
  return ok;
}
#endif

#if defined(TS_DEVICE_HIP) && defined(TS_ATTN_KV) && !defined(TS_PREFILL_FIXED_NS)
// post_kernel has already made the stream's device current.
inline bool use_padded_v(backend::Stream& stream) {
  hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
  if (hipStreamIsCapturing(static_cast<hipStream_t>(stream.native_handle()), &capture) != hipSuccess ||
      capture != hipStreamCaptureStatusNone) return false;
  int device = 0;
  hipDeviceProp_t props{};
  return hipGetDevice(&device) == hipSuccess && hipGetDeviceProperties(&props, device) == hipSuccess &&
         std::strncmp(props.gcnArchName, "gfx1151", 7) == 0 &&
         (props.gcnArchName[7] == 0 || props.gcnArchName[7] == ':');
}
#endif

template <class S>
Status launch(backend::Stream& stream, const Params& p, bool kv_write_only) {
  const unsigned T = static_cast<unsigned>(p.tokens), G = static_cast<unsigned>(p.G), H = static_cast<unsigned>(p.G * p.R);
#if !defined(TS_PREFILL_FIXED_NS)
  if (p.qsa_qk && p.qsa_update_cache && p.qsa_k_cache && p.qsa_k_ring && (p.rows == 1 || p.qsa_ring_size == 16) &&
      p.qsa_head_dim == 128 && p.qsa_compress == 4) {
    TS_RETURN_IF_ERROR(update_qsa(stream, p));
  }
#endif
#if defined(TS_ATTN_KV)
  using PostCodec = TS_ATTN_KV;
#else
  using PostCodec = KvFp16;
#endif
  // Cache-only projections may leave the Q columns unwritten. Preserve explicit test captures.
  if (kv_write_only && !p.q_codes)
    return TS_LAUNCH((post_kernel<S, PostCodec, true>), dim3(T, G), dim3(kPostThreads), 0, stream, p);
  TS_RETURN_IF_ERROR(TS_LAUNCH((post_kernel<S, PostCodec>), dim3(T, G), dim3(kPostThreads), 0, stream, p));
  if (kv_write_only) return Status::ok();
#if defined(TS_ATTN_KV)
#if defined(TS_DEVICE_CUDA)
  if constexpr (S::D == 256) {
    if (p.k_fp16 && p.rows == 1 && p.tokens >= 256 && p.window == 0 && !p.out_f32) {
      constexpr size_t kFa2Smem =
          (static_cast<size_t>(128) * 256 + static_cast<size_t>(64) * 264) * sizeof(ts_f16) + 32 * sizeof(float);
      static int ok_fa2 = -1;
      if (ok_fa2 < 0) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(static_cast<cudaStream_t>(stream.native_handle()), &cap) == cudaSuccess &&
            cap == cudaStreamCaptureStatusNone) {
          const cudaError_t err = cudaFuncSetAttribute(attend_fa2_d256_kernel<S, TS_ATTN_KV>,
                                                       cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                       static_cast<int>(kFa2Smem));
          if (err == cudaSuccess) {
            ok_fa2 = 1;
          } else {
            TS_LOG_WARN("attn_prefill: cudaFuncSetAttribute(attend_fa2_d256_kernel, %zu) failed: %s",
                        kFa2Smem, cudaGetErrorString(err));
            ok_fa2 = 0;
          }
        }
      }
      if (ok_fa2 > 0) {
        const unsigned tiles128 = (T + 127u) / 128u;
        Params p_fa2 = p;
#if !defined(TS_PREFILL_FIXED_NS)
        if (p.qsa_qk && p.qsa_k_cache && p.kv_len > p.qsa_budget && p.qsa_head_dim == 128 && p.qsa_compress == 4 &&
            p.qsa_n_heads == 4) {
          constexpr int kSel = 64;
          const int need = static_cast<int>(tiles128) * (kSel + 1);
          if (int32_t* sc = qsa_resolve_tile_scratch(stream, p, need)) {
            p_fa2.sparse_tiles = sc;
            p_fa2.sparse_counts = sc + static_cast<size_t>(tiles128) * kSel;
            p_fa2.sparse_max_tiles = kSel;
            TS_RETURN_IF_ERROR(TS_LAUNCH((qsa_select_tiles_kernel<128, 32, kSel, 8>), dim3(tiles128, 1, 1), dim3(256), 0,
                                         stream, p_fa2));
          }
        }
#endif
        return TS_LAUNCH((attend_fa2_d256_kernel<S, TS_ATTN_KV>), dim3(H, tiles128, 1), dim3(256), kFa2Smem, stream, p_fa2);
      }
    }
  }
#else
  if constexpr (S::D == 256) {
    if (p.rows == 1 && p.tokens >= 256 && p.window == 0 && !p.out_f32) {
      const unsigned tiles16 = (T + kTile - 1u) / kTile;
      Params p_fa2 = p;
#if !defined(TS_PREFILL_FIXED_NS)
      if (p.qsa_qk && p.qsa_k_cache && p.kv_len > p.qsa_budget && p.qsa_head_dim == 128 && p.qsa_compress == 4 &&
          p.qsa_n_heads == 4) {
        constexpr int kSel = 128;
        const int need = static_cast<int>(tiles16) * (kSel + 1);
        if (int32_t* sc = qsa_resolve_tile_scratch(stream, p, need)) {
          p_fa2.sparse_tiles = sc;
          p_fa2.sparse_counts = sc + static_cast<size_t>(tiles16) * kSel;
          p_fa2.sparse_max_tiles = kSel;
          TS_RETURN_IF_ERROR(TS_LAUNCH((qsa_select_tiles_kernel<16, 16, kSel, 4>), dim3(tiles16, 1, 1), dim3(256), 0,
                                       stream, p_fa2));
        }
      }
#endif
      if (p.R % 8 == 0 && tiles16 * G >= 128u) {
#if defined(TS_DEVICE_HIP)
        if (is_gfx12_device()) {
          return TS_LAUNCH((attend_fa2_d256_gfx12_kernel<S, TS_ATTN_KV, 8>),
                           dim3(G * static_cast<unsigned>(p.R / 8), tiles16, 1), dim3(256), 0, stream, p_fa2);
        }
#endif
#if defined(TS_DEVICE_HIP) && !defined(TS_PREFILL_FIXED_NS)
        if constexpr (std::is_same_v<PostCodec, KvDevTurbo4>) {
          if (T == 4096 && G == 2 && p.R == 8 && p.out_ld >= 4096 && p.out && p.out != p.q &&
              p_fa2.sparse_tiles && p_fa2.sparse_counts && p_fa2.sparse_max_tiles == 128 && use_padded_v(stream)) {
            return TS_LAUNCH((attend_fa2_d256_hip_kernel<S, TS_ATTN_KV, 8, true>),
                             dim3(2, tiles16, 1), dim3(256), 0, stream, p_fa2);
          }
        }
#endif
        return TS_LAUNCH((attend_fa2_d256_hip_kernel<S, TS_ATTN_KV, 8>),
                         dim3(G * static_cast<unsigned>(p.R / 8), tiles16, 1), dim3(256), 0, stream, p_fa2);
      }
      if (p.R % 4 == 0) {
#if defined(TS_DEVICE_HIP)
        if (is_gfx12_device()) {
          const unsigned tiles32 = (T + 2u * kTile - 1u) / (2u * kTile);
          if (!p_fa2.sparse_tiles && tiles32 * G * static_cast<unsigned>(p.R / 4) >= 64u) {
            return TS_LAUNCH((attend_fa2_d256_gfx12_kernel<S, TS_ATTN_KV, 8, 2>),
                             dim3(G * static_cast<unsigned>(p.R / 4), tiles32, 1), dim3(256), 0, stream, p_fa2);
          }
          return TS_LAUNCH((attend_fa2_d256_gfx12_kernel<S, TS_ATTN_KV, 4, 1>),
                           dim3(G * static_cast<unsigned>(p.R / 4), tiles16, 1), dim3(128), 0, stream, p_fa2);
        }
#endif
        return TS_LAUNCH((attend_fa2_d256_hip_kernel<S, TS_ATTN_KV, 4>),
                         dim3(G * static_cast<unsigned>(p.R / 4), tiles16, 1), dim3(128), 0, stream, p_fa2);
      }
    }
  }
#endif
#else
#if !defined(TS_DEVICE_CUDA)
  if constexpr (S::D == 256) {
    if (p.rows == 1 && p.tokens >= 256 && p.window == 0 && !p.out_f32) {
      const unsigned tiles16 = (T + kTile - 1u) / kTile;
      Params p_fa2 = p;
#if !defined(TS_PREFILL_FIXED_NS)
      if (p.qsa_qk && p.qsa_k_cache && p.kv_len > p.qsa_budget && p.qsa_head_dim == 128 && p.qsa_compress == 4 &&
          p.qsa_n_heads == 4) {
        constexpr int kSel = 128;
        const int need = static_cast<int>(tiles16) * (kSel + 1);
        if (int32_t* sc = qsa_resolve_tile_scratch(stream, p, need)) {
          p_fa2.sparse_tiles = sc;
          p_fa2.sparse_counts = sc + static_cast<size_t>(tiles16) * kSel;
          p_fa2.sparse_max_tiles = kSel;
          TS_RETURN_IF_ERROR(TS_LAUNCH((qsa_select_tiles_kernel<16, 16, kSel, 4>), dim3(tiles16, 1, 1), dim3(256), 0,
                                       stream, p_fa2));
        }
      }
#endif
      if (p.R % 8 == 0 && tiles16 * G >= 128u) {
#if defined(TS_DEVICE_HIP)
        if (is_gfx12_device()) {
          return TS_LAUNCH((attend_fa2_d256_gfx12_kernel<S, KvFp16, 8>),
                           dim3(G * static_cast<unsigned>(p.R / 8), tiles16, 1), dim3(256), 0, stream, p_fa2);
        }
#endif
        return TS_LAUNCH((attend_fa2_d256_hip_kernel<S, KvFp16, 8>),
                         dim3(G * static_cast<unsigned>(p.R / 8), tiles16, 1), dim3(256), 0, stream, p_fa2);
      }
      if (p.R % 4 == 0) {
#if defined(TS_DEVICE_HIP)
        if (is_gfx12_device()) {
          const unsigned tiles32 = (T + 2u * kTile - 1u) / (2u * kTile);
          if (!p_fa2.sparse_tiles && tiles32 * G * static_cast<unsigned>(p.R / 4) >= 64u) {
            return TS_LAUNCH((attend_fa2_d256_gfx12_kernel<S, KvFp16, 8, 2>),
                             dim3(G * static_cast<unsigned>(p.R / 4), tiles32, 1), dim3(256), 0, stream, p_fa2);
          }
          return TS_LAUNCH((attend_fa2_d256_gfx12_kernel<S, KvFp16, 4, 1>),
                           dim3(G * static_cast<unsigned>(p.R / 4), tiles16, 1), dim3(128), 0, stream, p_fa2);
        }
#endif
        return TS_LAUNCH((attend_fa2_d256_hip_kernel<S, KvFp16, 4>),
                         dim3(G * static_cast<unsigned>(p.R / 4), tiles16, 1), dim3(128), 0, stream, p_fa2);
      }
    }
  }
#endif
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

#if !defined(TS_PREFILL_FIXED_NS) && !defined(TS_ATTN_KV)
Status attn_qsa_update(backend::Stream& stream, const AttnOptions& o, const AttnPrefillArgs& a) {
  if (!a.qsa.update_cache) return Status::ok();
  TS_RETURN_IF_ERROR(attn_qsa_update_check(o, a));
  prefill_detail::Params p{};
  p.row_seq = a.step.row_seq;
  p.row_npast = a.step.row_npast;
  p.row_ntok = a.step.row_ntok;
  p.row_tok0 = a.step.row_tok0;
  p.cap = a.seqs.cap;
  p.max_seqs = a.seqs.max_seqs;
  p.blocks_per_seq = a.kv.blocks_per_seq;
  p.kv_len = a.step.kv_len;
  p.rows = a.step.rows;
  p.tokens = a.step.tokens;
  p.turns = a.rope;
  p.eps = static_cast<float>(o.norm_eps);
  p.gain_bias = o.norm_gain_bias;
  p.rot_dim = o.rot_dim;
  p.qsa_qk = a.qsa.qk;
  p.qsa_qk_ld = a.qsa.qk_ld;
  p.qsa_k_gain = a.qsa.k_gain;
  p.qsa_k_cache = a.qsa.k_cache;
  p.qsa_k_ring = a.qsa.k_ring;
  p.qsa_max_blocks = a.qsa.max_blocks;
  p.qsa_n_heads = a.qsa.n_heads;
  p.qsa_ring_size = a.qsa.ring_size;
  return prefill_detail::update_qsa(stream, p);
}
#endif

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
  if (a.qsa.qk && a.qsa.update_cache) TS_RETURN_IF_ERROR(attn_qsa_update_check(o, a));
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
  p.chunk = attn_prefill_chunk(p.tokens, p.kv_len, o.chunk);
  p.nsplit = backend::div_up(p.kv_len, p.chunk);
#if defined(TS_ATTN_KV)
  p.pair_scales = kv.pair_scales;
  p.k_fp16 = nullptr;
  p.v_fp16 = nullptr;
  if (!a.kv_write_only && p.tokens >= 64 && d <= 256) {
    static std::mutex kv_mu;
    static std::atomic<uint16_t*> kv_scratch[16];
    static constexpr size_t kKvScratchBytes = 128u * 1024u * 1024u;
    const size_t one_bytes = static_cast<size_t>(p.tokens) * static_cast<size_t>(p.G) * static_cast<size_t>(d) * 2u;
    if (one_bytes * 2u <= kKvScratchBytes) {
      int dev = 0;
#if defined(TS_DEVICE_CUDA)
      const bool dev_ok = (cudaGetDevice(&dev) == cudaSuccess);
#else
      const bool dev_ok = (hipGetDevice(&dev) == hipSuccess);
#endif
      if (dev_ok && dev >= 0 && dev < 16) {
        uint16_t* cur = kv_scratch[dev].load(std::memory_order_acquire);
        if (!cur) {
          std::lock_guard<std::mutex> lock(kv_mu);
          cur = kv_scratch[dev].load(std::memory_order_relaxed);
          if (!cur) {
            void* ptr = nullptr;
#if defined(TS_DEVICE_CUDA)
            cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
            const cudaError_t ex_err = cudaThreadExchangeStreamCaptureMode(&mode);
            if (ex_err != cudaSuccess) {
              TS_LOG_WARN("attn_prefill: cudaThreadExchangeStreamCaptureMode enter failed: %s",
                          cudaGetErrorString(ex_err));
            }
            const cudaError_t alloc_err = cudaMalloc(&ptr, kKvScratchBytes);
            if (alloc_err == cudaSuccess) {
              cur = static_cast<uint16_t*>(ptr);
            } else {
              TS_LOG_WARN("attn_prefill: cudaMalloc(%zu) failed: %s", kKvScratchBytes, cudaGetErrorString(alloc_err));
            }
            if (ex_err == cudaSuccess) {
              const cudaError_t res_err = cudaThreadExchangeStreamCaptureMode(&mode);
              if (res_err != cudaSuccess) {
                TS_LOG_WARN("attn_prefill: cudaThreadExchangeStreamCaptureMode restore failed: %s",
                            cudaGetErrorString(res_err));
              }
            }
#else
            (void)stream.synchronize();
            if (hipMalloc(&ptr, kKvScratchBytes) == hipSuccess) cur = static_cast<uint16_t*>(ptr);
#endif
            if (cur) kv_scratch[dev].store(cur, std::memory_order_release);
          }
        }
        if (cur) {
          p.k_fp16 = cur;
          p.v_fp16 = cur + (one_bytes / 2u);
        }
      }
    }
  }
#endif
  p.q = static_cast<uint16_t*>(a.workspace);
  p.part = reinterpret_cast<float*>(static_cast<uint8_t*>(a.workspace) + (static_cast<size_t>(p.tokens) * qdim * 2 + 255) / 256 * 256);
  p.qsa_qk = a.qsa.qk;
  p.qsa_qk_ld = a.qsa.qk_ld;
  p.qsa_q_gain = a.qsa.q_gain;
  p.qsa_k_gain = a.qsa.k_gain;
  p.qsa_k_cache = a.qsa.k_cache;
  p.qsa_k_ring = a.qsa.k_ring;
  p.qsa_max_blocks = a.qsa.max_blocks;
  p.qsa_n_heads = a.qsa.n_heads;
  p.qsa_head_dim = a.qsa.head_dim;
  p.qsa_compress = a.qsa.compress_ratio;
  p.qsa_budget = a.qsa.budget;
  p.qsa_valid_blocks = a.qsa.valid_blocks;
  p.qsa_ring_size = a.qsa.ring_size;
  p.qsa_update_cache = a.qsa.update_cache;
  p.qsa_tile_scratch = a.qsa.tile_scratch;
  p.qsa_tile_scratch_ints = a.qsa.tile_scratch_ints;
#if defined(TS_PREFILL_FIXED_NS)
  return prefill_detail::launch<prefill_detail::Shape<TS_PREFILL_FIXED_HQ / TS_PREFILL_FIXED_HKV, TS_PREFILL_FIXED_D>>(stream, p, a.kv_write_only);
#else
#if !defined(TS_ATTN_KV)
  if (o.build == AttnBuild::kClass) return unimplemented("prefill attention: no compiled class");
#endif
  return d == 512 ? prefill_detail::launch<prefill_detail::Shape<0, 512>>(stream, p, a.kv_write_only)
       : d == 256 ? prefill_detail::launch<prefill_detail::Shape<0, 256>>(stream, p, a.kv_write_only)
                  : prefill_detail::launch<prefill_detail::Shape<0, 128>>(stream, p, a.kv_write_only);
#endif
}
#if defined(TS_PREFILL_FIXED_NS)
}  // namespace TS_PREFILL_FIXED_NS
#elif defined(TS_ATTN_KV)
}  // namespace TS_ATTN_KV_NS
#endif

}  // namespace blocks
}  // namespace ts
