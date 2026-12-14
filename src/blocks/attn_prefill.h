// Prefill attention: the new tokens of a chunk, one batch row or several, each row a run of positions of
// its sequence. The kernels are in attn_prefill.hip.
//
// The same FP32 recipe (attn_decode_math.h), rotary angles and KV format as decode: the q, K and V codes of a token are
// the same bits whichever way it was processed, and attention reads keys and values as stored. So the KV does not depend
// on how a prompt is cut, and the outputs differ only by FP32 sums (5e-6 of a head vector).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "blocks/attn_decode.h"

namespace ts {
namespace blocks {

// Optional Qwen4 Block-4 Sparse Attention (QSA) prefill indexer arguments.
// When qk != nullptr, attn_prefill updates the per-layer compressed block-key cache and,
// when kv_len > budget, selects top-K KV tiles per Q-tile for block-sparse FA2 prefill.
struct AttnQsaArgs {
  const uint16_t* qk = nullptr;      // [T][qk_ld] BF16: [n_heads * head_dim] Q then [head_dim] K
  int qk_ld = 0;
  const uint16_t* q_gain = nullptr;  // [head_dim] BF16 (RMSNorm gain)
  const uint16_t* k_gain = nullptr;  // [head_dim] BF16 (RMSNorm gain)
  uint16_t* k_cache = nullptr;       // [max_seqs][max_blocks][head_dim] BF16 (this layer)
  float* k_ring = nullptr;           // [max_seqs][ring_size][head_dim] FP32 partial block-4 buffer (this layer)
  int max_blocks = 0;
  int n_heads = 4;                   // indexer Q heads (4)
  int head_dim = 128;                // indexer head dim (128)
  int compress_ratio = 4;            // tokens per block key (4)
  int budget = 2048;                 // token budget (2048 -> 512 blocks)
  int valid_blocks = -1;             // >= 0: blocks < valid_blocks are indexed; -1: all completed blocks
  bool update_cache = true;          // true: write newly completed block keys into k_cache
  int32_t* tile_scratch = nullptr;   // pre-allocated device scratch for sparse tile list + counts
  int tile_scratch_ints = 0;         // capacity of tile_scratch in int32_t elements
  int ring_size = 4;                 // 4 for ordinary prefill, 16 for continuous indexing across verification
};

struct AttnPrefillArgs {
  StepView step;                     // decode == false; tok_row, tok_pos, row_npast, row_ntok, row_tok0 are read
  SeqView seqs;
  KvView kv;
  int layer = 0;
  const uint16_t* qkv = nullptr;     // [T][qkv_ld] BF16, as AttnArgs
  int qkv_ld = 0;
  int q_off = 0, k_off = -1, v_off = -1;
  const uint16_t* q_gain = nullptr;  // [d] BF16, null = none
  const uint16_t* k_gain = nullptr;
  const uint64_t* rope = nullptr;    // rope_turns()
  void* workspace = nullptr;         // attn_prefill_workspace_bytes()
  uint16_t* out = nullptr;           // [T][out_ld] BF16
  int out_ld = 0;
  float* out_f32 = nullptr;          // tests only: [T][Hq d], the result before the BF16 rounding
  uint16_t* q_codes = nullptr;       // tests only: [T][Hq d]
  AttnQsaArgs qsa;                   // optional QSA block-sparse prefill indexer
  bool kv_write_only = false;        // Prefill only. Store KV without producing attention output.
};

inline Status attn_qsa_update_check(const AttnOptions& o, const AttnPrefillArgs& a) {
  const auto& q = a.qsa;
  if (q.head_dim != 128 || q.compress_ratio != 4 || q.n_heads != 4 || q.qk_ld < 5 * 128 ||
      (q.ring_size != 4 && q.ring_size != 16) || q.max_blocks <= 0 || (o.rot_dim != 0 && o.rot_dim != 64))
    return invalid_argument("QSA update: unsupported index shape or stride");
  if (a.step.rows <= 0 || a.step.tokens <= 0 || a.step.kv_len <= 0 || a.kv.blocks_per_seq <= 0 ||
      a.seqs.max_seqs <= 0 || !a.seqs.cap || !a.step.row_seq || !a.step.row_npast || !a.step.row_ntok ||
      !a.step.row_tok0 || !q.qk || !q.k_cache || !q.k_ring || !a.rope)
    return invalid_argument("QSA update: missing row metadata or index storage");
  return Status::ok();
}

// Update the index only. Uses the device row arrays, so decode graph replays can change slots and positions.
Status attn_qsa_update(backend::Stream& stream, const AttnOptions& options, const AttnPrefillArgs& args);

// Key-split chunk size: split small-batch verify steps (tokens <= 64) across up to 8 splits
// so short-context speculative verify saturates high-SM GPUs instead of running 1 warp per Q head.
inline int attn_prefill_chunk(int tokens, int kv_len, int opt_chunk) {
  if (opt_chunk > 0) return opt_chunk;
  if (tokens <= 64 && kv_len >= 64) {
    int c = ((kv_len + 7) / 8 + 15) / 16 * 16;
    return c < 16 ? 16 : c;
  }
  int c = kAttnChunk;
  if (kv_len > c * 8) c = ((kv_len + 7) / 8 + 15) / 16 * 16;
  return c;
}

// q of every token as FP16 codes, and the partial results of the key splits.
size_t attn_prefill_workspace_bytes(const AttnShape& shape, const AttnOptions& options, int tokens, int kv_len);
// Queues the prefill attention of one layer: two launches, a combine above one key split. Inactive rows and slots outside the
// table touch nothing; a row that would pass its cap, the block table or kv_len sets kErrPastCap and writes nothing. Sets
// kErrKvBlockMissing and kErrNonFinite as decode does.
Status attn_prefill(backend::Stream& stream, const AttnShape& shape, const AttnOptions& options, const AttnPrefillArgs& args);
// The exact copy a step uses: "32x8x128", "16x8x128", or "" when a size, an offset, a stride or an option differs from what it
// is compiled for (as attn_copy() for decode; token and row counts are values).
std::string attn_prefill_copy(const AttnShape& shape, const AttnOptions& options, const AttnPrefillArgs& args);
Status attn_prefill_check(const AttnShape& shape, const AttnOptions& options, const AttnPrefillArgs& args);

// One weight as two FP16 numbers for the FP16 matrix instructions: w = hi + lo 2^-11. hi is w rounded; what it lost is at
// most 2^-11 of w (2^-25 below 2^-14), and lo holds that with 11 more bits.
struct SplitWeight {
  float hi, lo;
};
constexpr float kSplitScale = 2048.0f;
// to_f16: rounds to FP16 (nearest even) and back; the device has the instruction.
template <class ToF16>
TS_BLK_HD SplitWeight split_weight(float w, ToF16 to_f16) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  SplitWeight s;
  s.hi = to_f16(w);
  s.lo = to_f16((w - s.hi) * kSplitScale);
  return s;
}

// ---- scores ------------------------------------------------------------------------------------------------------------
// A score sum whose error bound holds for any order of the additions inside a matrix step (the hardware does not say).
// With g = 2^(E - 10) for a vector whose largest |x| is at most 2^E, x = hi + lo 2^-10: hi is x rounded to a multiple of g (an
// integer of at most 2^10 times g) and lo holds the rest, times 2^10; both are exact FP16 numbers. Then
//   A  = sum of q.hi k.hi            16 products are multiples of gq gk, at most 2^24 of them: EXACT in FP32, any order
//   B  = sum of q.hi k.lo + q.lo k   each term is about 2^-10 of the score; its rounding is 2^-10 smaller
//   score = scale (A + B 2^-10)
// A step starts from zero. The A of the steps are added error-free (two-sum), the B plainly, and the score is kept as a pair
// (hi, lo), so the softmax subtracts the maximum before anything is rounded. tests/blocks/test_attn_prefill_bound.h has the
// bound.
struct SplitGrid {
  float g = 1.0f, inv = 1.0f;
};
// The grid of a vector whose largest absolute value is `m` (an FP16 number).
TS_BLK_HD SplitGrid split_grid(float m) {
  int e = static_cast<int>((blk_f32_bits(m) >> 23) & 0xff) - 127;                 // floor(log2 m)
  if (m == 0.0f) e = -24;
  if (blk_f32_bits(m) & 0x7fffffu) e += 1;                                        // ceil
  SplitGrid s;
  s.g = blk_bits_f32(static_cast<uint32_t>(e - 10 + 127) << 23);
  s.inv = blk_bits_f32(static_cast<uint32_t>(10 - e + 127) << 23);
  return s;
}
struct SplitElem {
  float hi, lo;
};
TS_BLK_HD SplitElem split_elem(float x, SplitGrid s) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  SplitElem r;
  // 65504 is half way to 65536, which is no FP16 number: it goes down, to 65472. Every other x stays below.
  r.hi = fmaxf(fminf(rintf(x * s.inv) * s.g, 65472.0f), -65472.0f);
  r.lo = (x - r.hi) * 1024.0f;
  return r;
}

// The same on gfx11, whose matrix step is not a sum of FP32 numbers: it cuts and charges for signs in units that follow the operands'
// exponents (the rule, held bit for bit: tests/blocks/gfx11_f16.h), so a sum of small integers is not exact and its errors, all one
// way, add up over the steps of a large score. Here x = g (hi + lo 2^-8) with hi an integer of at most 255 and g = 2^(E - 8), at
// least 2^-24 (the last bit of an FP16 number); hi and lo are exact FP16 numbers. The queries are used in units of their g, the
// hi parts of the keys too:
//   A = sum of q.hi k.hi            a step of 16 products is an integer of less than 2^20, and each of its 8 pairs errs by less than 3 2^-7
//                                   (the cut of the sum and two signs, in units of at most 2^-7) + 2^-5 (the rounding to nearest): less
//                                   than 0.44 together. Rounded to an integer the step sum is EXACT.
//   B = sum of q.hi klo + q.lo k    klo = g_k k.lo, the key as it is
//   score = scale g_q (g_k A + B 2^-8)
// The factors are powers of two, applied once, after the steps.
TS_BLK_HD SplitGrid split_grid8(float m) {
  int e = static_cast<int>((blk_f32_bits(m) >> 23) & 0xff) - 127;
  if (blk_f32_bits(m) & 0x7fffffu) e += 1;
  if (e < -16) e = -16;
  SplitGrid s;
  s.g = blk_bits_f32(static_cast<uint32_t>(e - 8 + 127) << 23);
  s.inv = blk_bits_f32(static_cast<uint32_t>(8 - e + 127) << 23);
  return s;
}
// hi and lo of a query's element.
TS_BLK_HD SplitElem split_q8(float x, SplitGrid s) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const float y = x * s.inv;
  SplitElem r;
  r.hi = fmaxf(fminf(rintf(y), 255.0f), -255.0f);
  r.lo = (y - r.hi) * 256.0f;
  return r;
}
// hi and klo of a key's.
TS_BLK_HD SplitElem split_k8(float x, SplitGrid s) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  SplitElem r;
  r.hi = fmaxf(fminf(rintf(x * s.inv), 255.0f), -255.0f);
  r.lo = (x - r.hi * s.g) * 256.0f;
  return r;
}
constexpr float kSplitLo8 = 1.0f / 256.0f;

// hi + lo is the exact sum of hi and b, up to the rounding of lo.
TS_BLK_HD void attn_two_sum(float& hi, float& lo, float b) {
#if defined(__clang__)
#pragma clang fp contract(off) reassociate(off)
#endif
  const float t = hi + b;
  const float z = t - hi;
  lo = lo + ((hi - (t - z)) + (b - z));
  hi = t;
}

// A score as a pair, and the scale as a pair (1 / sqrt(d) is not an FP32 number).
struct Score2 {
  float hi, lo;
};
TS_BLK_HD Score2 attn_score2(float a_hi, float a_lo, float b, float scale, float scale_lo, float b_unit = 1.0f / 1024.0f) {
#if defined(__clang__)
#pragma clang fp contract(off) reassociate(off)
#endif
  float hi = a_hi, lo = a_lo;
  attn_two_sum(hi, lo, b * b_unit);
  Score2 s;
  s.hi = hi * scale;
  s.lo = fmaf(hi, scale, -s.hi) + (lo * scale + hi * scale_lo);
  return s;
}
// s - m for pairs: exact where the two are close.
TS_BLK_HD float attn_score_diff(Score2 s, Score2 m) {
#if defined(__clang__)
#pragma clang fp contract(off) reassociate(off)
#endif
  float hi = s.hi, lo = s.lo - m.lo;
  attn_two_sum(hi, lo, -m.hi);
  return hi + lo;
}
// The larger of two scores: by hi, then by lo, so every lane picks the same one.
TS_BLK_HD Score2 attn_score_max(Score2 a, Score2 b) {
  return (b.hi > a.hi || (b.hi == a.hi && b.lo > a.lo)) ? b : a;
}

}  // namespace blocks
}  // namespace ts
