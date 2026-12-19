// On-device sampling (definition: sampler.h). Two kernels per step:
//   chunk_kernel  grid (chunks, rows) x 256: steps 1-7 of sampler.h on 4096 ids, chunk reductions.
//   row_kernel    grid rows x 1024: merges the chunks, truncation, draw, logprobs, state update.
// The sizes are run-time values. A build for one exact shape (copies.h; the gate's baselines in tests/blocks) includes
// this file with TS_SAMPLER_FIXED_V, _LD and _NS defined, and the baselines _BAN (the only ban id) too.
#include <climits>

#include "backend/device_compat.h"
#include "blocks/philox.h"
#include "blocks/sampler/sampler.h"
#include "core/device_error.h"

namespace ts {
namespace blocks {
namespace sampler {
#ifdef TS_SAMPLER_FIXED_V
namespace TS_SAMPLER_FIXED_NS {
#endif
namespace {

constexpr int kChunkThreads = 256;
constexpr int kPerThreadIds = kChunk / kChunkThreads;  // 16
constexpr int kRowThreadsS = 1024;
constexpr int kSortN = 4096;  // >= chunks * (kCandidates - 1)
#ifdef TS_SAMPLER_FIXED_V
constexpr int kMaxChunksHere = chunk_count(TS_SAMPLER_FIXED_V);
static_assert(TS_SAMPLER_FIXED_V <= kMaxVocab && TS_SAMPLER_FIXED_LD >= TS_SAMPLER_FIXED_V, "shape of the copy");
#else
constexpr int kMaxChunksHere = kMaxChunks;
#endif
static_assert(kMaxChunks * (kCandidates - 1) <= kSortN, "candidate sort size");
constexpr double kMassScale = 1099511627776.0;  // 2^40 fixed-point probability mass
constexpr size_t kAlign = 256;

enum Mode : int { kGreedy = 0, kPlain = 1, kFiltered = 2 };

struct ChunkPart {
  float best;        // greedy: max v; plain: max l + g
  int32_t best_idx;  // INT_MAX if none
  float lmax;        // filtered: max l (-inf if none)
  float lsum;        // filtered: sum exp(l - lmax)
  float raw_max;
  float raw_sum;     // sum exp(raw - raw_max)
  uint32_t kth_key;  // filtered: ordered key of the 64th largest l (0: fewer than 64 finite)
  int32_t ncand;     // candidates written (key > kth_key)
  uint32_t nonfinite;
  int32_t pad[3];
};
static_assert(sizeof(ChunkPart) == 48, "ChunkPart");

struct Cand {
  float v;
  int32_t idx;
};

struct K {
  const float* logits;
  const int32_t* row_seq;
  const int32_t* row_logit;
  const SampleParams* params;
  uint16_t* counts;
  uint32_t* seen;
  uint64_t* rng_step;
  const int32_t* bias_ids;
  const float* bias_values;
  const uint32_t* allow_mask;
  int32_t* out_token;
  int32_t* next_ids;
  float* out_logprob;
  int32_t* top_ids;
  float* top_logprobs;
  uint32_t* error;
  uint8_t* ws;
  int max_seqs;
  int vocab_, full_vocab_, logits_ld_;
  int32_t ban_ids_[kMaxBans];

  // The sizes of the kernels. Values, or constants in a build for one exact size (the 2 % speed gate).
#ifdef TS_SAMPLER_FIXED_V
  TS_HOST_DEVICE int vocab() const { return TS_SAMPLER_FIXED_V; }
  TS_HOST_DEVICE int full_vocab() const { return TS_SAMPLER_FIXED_V; }
  TS_HOST_DEVICE int logits_ld() const { return TS_SAMPLER_FIXED_LD; }
#else
  TS_HOST_DEVICE int vocab() const { return vocab_; }
  TS_HOST_DEVICE int full_vocab() const { return full_vocab_; }
  TS_HOST_DEVICE int logits_ld() const { return logits_ld_; }
#endif
#ifdef TS_SAMPLER_FIXED_BAN
  TS_HOST_DEVICE int32_t ban_id(int e) const { return e == 0 ? TS_SAMPLER_FIXED_BAN : -1; }
#else
  TS_HOST_DEVICE int32_t ban_id(int e) const { return ban_ids_[e]; }
#endif
  TS_HOST_DEVICE int chunks() const { return chunk_count(vocab()); }

  // Workspace of one row: processed logits [full_V], then (one per full chunk) parts, candidates and top lists.
  TS_HOST_DEVICE size_t parts_off() const { return static_cast<size_t>(counts_ld(full_vocab())) * sizeof(float); }
  TS_HOST_DEVICE size_t cands_off() const {
    return parts_off() + static_cast<size_t>(chunk_count(full_vocab())) * sizeof(ChunkPart);
  }
  TS_HOST_DEVICE size_t tops_off() const {
    return cands_off() + static_cast<size_t>(chunk_count(full_vocab())) * kCandidates * sizeof(Cand);
  }
  TS_HOST_DEVICE size_t row_ws() const {
    return (tops_off() + static_cast<size_t>(chunk_count(full_vocab())) * kMaxTopLogprobs * sizeof(Cand) + kAlign - 1) /
           kAlign * kAlign;
  }
};

TS_DEVICE float mul_rn(float a, float b) { return __fmul_rn(a, b); }
TS_DEVICE float add_rn(float a, float b) { return __fadd_rn(a, b); }
TS_DEVICE float sub_rn(float a, float b) { return __fsub_rn(a, b); }
TS_DEVICE float div_rn(float a, float b) { return __fdiv_rn(a, b); }
TS_DEVICE void set_error(const K& p, int seq, uint32_t bits) {
  if (p.error) atomicOr(p.error + seq, bits);
}

TS_DEVICE int row_mode(const SampleParams& P, int vocab) {
  if (!(P.temperature > 0.0f)) return kGreedy;
  const bool topk = P.top_k > 0 && P.top_k < vocab;
  return (topk || P.top_p < 1.0f || P.min_p > 0.0f) ? kFiltered : kPlain;
}

// Order-preserving map of floats to unsigned keys (larger float -> larger key); -0 is folded to +0
// by the callers. Key 0 marks "no value" (it is below every finite float and -inf).
TS_DEVICE uint32_t to_key(float f) {
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
TS_DEVICE float from_key(uint32_t k) { return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k); }
TS_DEVICE uint32_t value_key(float l) { return l == -INFINITY ? 0u : to_key(l); }

TS_DEVICE float gumbel(uint64_t seed, uint64_t step, int id) {
  const float u = noise_uniform(noise_bits(seed, step, static_cast<uint32_t>(id)));
  return -logf(-logf(u));
}

TS_DEVICE void take_better(float& v, int& i, float v2, int i2) {
  if (v2 > v || (v2 == v && i2 < i)) {
    v = v2;
    i = i2;
  }
}

// Block reductions for N threads (N / 32 warps); red >= 2 * warps words. All threads get the result.
template <int N>
TS_DEVICE void block_argmax(float& v, int& i, float* redv, int* redi) {
  constexpr int W = N / TS_WARP_SIZE;
#pragma unroll
  for (int m = TS_WARP_SIZE / 2; m > 0; m >>= 1) {
    const float v2 = ts_shfl_xor(v, m);
    const int i2 = ts_shfl_xor(i, m);
    take_better(v, i, v2, i2);
  }
  if (ts_lane() == 0) {
    redv[ts_warp()] = v;
    redi[ts_warp()] = i;
  }
  ts_barrier();
  v = redv[0];
  i = redi[0];
  for (int w = 1; w < W; ++w) take_better(v, i, redv[w], redi[w]);
  ts_barrier();
}
template <int N>
TS_DEVICE float block_max(float v, float* red) {
  constexpr int W = N / TS_WARP_SIZE;
  v = ts_warp_max(v);
  if (ts_lane() == 0) red[ts_warp()] = v;
  ts_barrier();
  float r = red[0];
  for (int w = 1; w < W; ++w) r = fmaxf(r, red[w]);
  ts_barrier();
  return r;
}
template <int N>
TS_DEVICE float block_sum(float v, float* red) {
  constexpr int W = N / TS_WARP_SIZE;
  v = ts_warp_sum(v);
  if (ts_lane() == 0) red[ts_warp()] = v;
  ts_barrier();
  float r = red[0];
  for (int w = 1; w < W; ++w) r += red[w];
  ts_barrier();
  return r;
}
template <int N>
TS_DEVICE uint64_t block_sum_u64(uint64_t v, uint64_t* red) {
  constexpr int W = N / TS_WARP_SIZE;
#pragma unroll
  for (int m = TS_WARP_SIZE / 2; m > 0; m >>= 1) v += ts_shfl_xor(v, m);
  if (ts_lane() == 0) red[ts_warp()] = v;
  ts_barrier();
  uint64_t r = 0;
  for (int w = 0; w < W; ++w) r += red[w];
  ts_barrier();
  return r;
}
// Exclusive prefix sum of an int over the block (thread order); total returned in *total.
template <int N>
TS_DEVICE int block_excl_scan(int v, int* red, int* total) {
  constexpr int W = N / TS_WARP_SIZE;
  const int lane = static_cast<int>(ts_lane());
  int x = v;
#pragma unroll
  for (int d = 1; d < TS_WARP_SIZE; d <<= 1) {
    const int y = ts_shfl_up(x, d);
    if (lane >= d) x += y;
  }
  if (lane == TS_WARP_SIZE - 1) red[ts_warp()] = x;
  ts_barrier();
  int base = 0, tot = 0;
  for (int w = 0; w < W; ++w) {
    if (w < static_cast<int>(ts_warp())) base += red[w];
    tot += red[w];
  }
  ts_barrier();
  *total = tot;
  return base + x - v;
}
// Inclusive prefix sum of floats over the block (thread order), deterministic.
template <int N>
TS_DEVICE float block_incl_scan_f(float v, float* red) {
  constexpr int W = N / TS_WARP_SIZE;
  const int lane = static_cast<int>(ts_lane());
  float x = v;
#pragma unroll
  for (int d = 1; d < TS_WARP_SIZE; d <<= 1) {
    const float y = ts_shfl_up(x, d);
    if (lane >= d) x += y;
  }
  if (lane == TS_WARP_SIZE - 1) red[ts_warp()] = x;
  ts_barrier();
  float base = 0.0f;
  for (int w = 0; w < W; ++w)
    if (w < static_cast<int>(ts_warp())) base += red[w];
  ts_barrier();
  return base + x;
}

// Radix step helper: with hist[256] counts (or masses) of the keys matching the current prefix, find the
// digit d (searching from 255 down) at which the running total first reaches `need`; returns d and
// sets need to the rank inside that digit. Run by warp 0; result through LDS.
template <typename T>
TS_DEVICE void radix_pick(const T* hist, T* need_io, int* digit_out) {
  const int lane = static_cast<int>(ts_lane());
  T s = 0;
  const int top = 255 - 8 * lane;
#pragma unroll
  for (int k = 0; k < 8; ++k) s += hist[top - k];
  T incl = s;
#pragma unroll
  for (int d = 1; d < TS_WARP_SIZE; d <<= 1) {
    const T y = ts_shfl_up(incl, d);
    if (lane >= d) incl += y;
  }
  const T excl = incl - s;
  const T need = *need_io;
  // Lanes see need before any lane writes it back (the write is after this wave-wide read).
  const bool mine = excl < need && need <= incl;
  ts_wave_barrier();
  if (mine) {
    T cum = excl;
    for (int k = 0; k < 8; ++k) {
      const T h = hist[top - k];
      if (cum + h >= need) {
        *digit_out = top - k;
        *need_io = need - cum;
        break;
      }
      cum += h;
    }
  }
}

// ---- chunk kernel ---------------------------------------------------------------------------------------
TS_GLOBAL void TS_LAUNCH_BOUNDS(kChunkThreads) chunk_kernel(K p) {
  TS_SHARED float sv[kChunk];  // bias staging
  TS_SHARED float redf[16];
  TS_SHARED int redi[16];
  TS_SHARED uint32_t hist[256];
  TS_SHARED uint32_t s_need;
  TS_SHARED int s_digit;

  const int chunk = static_cast<int>(ts_block_x());
  const int b = static_cast<int>(ts_block_y());
  const int seq = p.row_seq[b];
  if (seq < 0 || seq >= p.max_seqs || p.row_logit[b] < 0) return;
  const int vocab = p.vocab();
  const SampleParams P = p.params[b];
  const int mode = row_mode(P, vocab);
  const int tid = static_cast<int>(ts_thread_x());
  const int c0 = chunk * kChunk;
  const size_t lrow = static_cast<size_t>(b) * p.logits_ld();
  const size_t srow = static_cast<size_t>(seq) * counts_ld(p.full_vocab());
  const size_t mrow = static_cast<size_t>(seq) * mask_words(p.full_vocab());
  const size_t arow = static_cast<size_t>(b) * mask_words(p.full_vocab());
  const bool use_rep = P.repetition_penalty != 1.0f;
  const bool use_cnt = P.presence_penalty != 0.0f || P.frequency_penalty != 0.0f;
  const bool use_mask = (P.flags & kSampleUseMask) && p.allow_mask;

  const bool want_lp = (P.flags & kSampleLogprobs) != 0;

  // Of this thread's 16 ids (tid + 256 * j): the first nvalid are in the vocabulary, and the bits of `banned` are step 5b.
  const int left = vocab - c0 - tid;
  const int nvalid = left <= 0 ? 0 : (left + kChunkThreads - 1) / kChunkThreads;
  uint32_t banned = 0;
  if (P.flags & kSampleBan) {
#pragma unroll
    for (int e = 0; e < kMaxBans; ++e) {
      const int rel = p.ban_id(e) - c0;
      if (rel >= 0 && rel < kChunk && rel % kChunkThreads == tid) banned |= 1u << (rel / kChunkThreads);
    }
  }

  float v[kPerThreadIds], raw[kPerThreadIds];
  uint32_t nonfinite = 0;
#pragma unroll
  for (int j = 0; j < kPerThreadIds; ++j) {
    const int i = c0 + tid + kChunkThreads * j;
    if (j >= nvalid) {
      v[j] = raw[j] = -INFINITY;
      continue;
    }
    const float x = p.logits[lrow + i];
    float r = x;
    if (!isfinite(x)) {
      nonfinite = 1;
      r = -INFINITY;
    }
    raw[j] = r;
    float y = r;
    if (use_rep && ((p.seen[mrow + (i >> 5)] >> (i & 31)) & 1u))
      y = y > 0.0f ? div_rn(y, P.repetition_penalty) : mul_rn(y, P.repetition_penalty);
    if (use_cnt) {
      const float c = static_cast<float>(p.counts[srow + i]);
      y = sub_rn(y, mul_rn(P.frequency_penalty, c));
      if (c > 0.0f) y = sub_rn(y, P.presence_penalty);
    }
    if (use_mask && !((p.allow_mask[arow + (i >> 5)] >> (i & 31)) & 1u)) y = -INFINITY;
    if ((banned >> j) & 1u) y = -INFINITY;
    v[j] = y;
  }
  if (P.n_bias > 0) {
#pragma unroll
    for (int j = 0; j < kPerThreadIds; ++j) sv[tid + kChunkThreads * j] = v[j];
    ts_barrier();
    if (tid == 0) {
      const int nb = min(P.n_bias, kMaxLogitBias);
      for (int e = 0; e < nb; ++e) {
        const int id = p.bias_ids[static_cast<size_t>(b) * kMaxLogitBias + e];
        if (id >= c0 && id < c0 + kChunk && id < vocab)
          sv[id - c0] = add_rn(sv[id - c0], p.bias_values[static_cast<size_t>(b) * kMaxLogitBias + e]);
      }
    }
    ts_barrier();
#pragma unroll
    for (int j = 0; j < kPerThreadIds; ++j) v[j] = sv[tid + kChunkThreads * j];
  }

  ChunkPart part{};
  part.best = -INFINITY;
  part.best_idx = INT_MAX;
  part.lmax = -INFINITY;
  part.lsum = 0.0f;
  part.kth_key = 0;
  part.ncand = 0;

  // Raw (model) distribution statistics, for logprobs.
  part.raw_max = -INFINITY;
  if (want_lp) {
    float m = -INFINITY;
#pragma unroll
    for (int j = 0; j < kPerThreadIds; ++j) m = fmaxf(m, raw[j]);
    m = block_max<kChunkThreads>(m, redf);
    float s = 0.0f;
    if (m > -INFINITY) {
#pragma unroll
      for (int j = 0; j < kPerThreadIds; ++j) s += raw[j] > -INFINITY ? expf(raw[j] - m) : 0.0f;
    }
    part.raw_max = m;
    part.raw_sum = block_sum<kChunkThreads>(s, redf);
  }
  {
    float nf = static_cast<float>(nonfinite);
    nf = block_max<kChunkThreads>(nf, redf);
    part.nonfinite = nf > 0.0f ? 1u : 0u;
  }

  float l[kPerThreadIds];
#pragma unroll
  for (int j = 0; j < kPerThreadIds; ++j) {
    float t = mode == kGreedy ? v[j] : div_rn(v[j], P.temperature);
    if (t == 0.0f) t = 0.0f;  // fold -0 into +0 (keys)
    if (isnan(t)) t = -INFINITY;
    l[j] = t;
  }

  if (mode != kFiltered) {
    const uint64_t step = p.rng_step[seq];
    float bv = -INFINITY;
    int bi = INT_MAX;
#pragma unroll
    for (int j = 0; j < kPerThreadIds; ++j) {
      const int i = c0 + tid + kChunkThreads * j;
      if (l[j] == -INFINITY) continue;
      const float s = mode == kGreedy ? l[j] : add_rn(l[j], gumbel(P.seed, step, i));
      take_better(bv, bi, s, i);
    }
    block_argmax<kChunkThreads>(bv, bi, redf, redi);
    part.best = bv;
    part.best_idx = bi;
  } else {
    float* larr = reinterpret_cast<float*>(p.ws + static_cast<size_t>(b) * p.row_ws());
    float m = -INFINITY;
#pragma unroll
    for (int j = 0; j < kPerThreadIds; ++j) {
      const int i = c0 + tid + kChunkThreads * j;
      if (j < nvalid) larr[i] = l[j];
      m = fmaxf(m, l[j]);
    }
    m = block_max<kChunkThreads>(m, redf);
    float s = 0.0f;
    if (m > -INFINITY) {
#pragma unroll
      for (int j = 0; j < kPerThreadIds; ++j) s += l[j] > -INFINITY ? expf(l[j] - m) : 0.0f;
    }
    part.lmax = m;
    part.lsum = block_sum<kChunkThreads>(s, redf);

    // The 64th largest key of the chunk (radix select, 4 x 8 bits).
    uint32_t keys[kPerThreadIds];
#pragma unroll
    for (int j = 0; j < kPerThreadIds; ++j) keys[j] = value_key(l[j]);
    uint32_t prefix = 0, pmask = 0;
    if (tid == 0) s_need = kCandidates;
    for (int shift = 24; shift >= 0; shift -= 8) {
      hist[tid] = 0;
      ts_barrier();
#pragma unroll
      for (int j = 0; j < kPerThreadIds; ++j)
        if ((keys[j] & pmask) == prefix) atomicAdd(&hist[(keys[j] >> shift) & 255u], 1u);
      ts_barrier();
      if (ts_warp() == 0) radix_pick<uint32_t>(hist, &s_need, &s_digit);
      ts_barrier();
      prefix |= static_cast<uint32_t>(s_digit) << shift;
      pmask |= 255u << shift;
    }
    part.kth_key = prefix;
    int cnt = 0;
#pragma unroll
    for (int j = 0; j < kPerThreadIds; ++j) cnt += keys[j] > prefix ? 1 : 0;
    int total = 0;
    int off = block_excl_scan<kChunkThreads>(cnt, redi, &total);
    Cand* cands = reinterpret_cast<Cand*>(p.ws + static_cast<size_t>(b) * p.row_ws() + p.cands_off()) +
                  static_cast<size_t>(chunk) * kCandidates;
#pragma unroll
    for (int j = 0; j < kPerThreadIds; ++j) {
      if (keys[j] > prefix) {
        cands[off].v = l[j];
        cands[off].idx = c0 + tid + kChunkThreads * j;
        ++off;
      }
    }
    part.ncand = total;
  }

  // Top raw logits of the chunk for top_logprobs.
  const int ntop = (want_lp && p.top_ids && p.top_logprobs) ? min(max(P.top_logprobs, 0), kMaxTopLogprobs) : 0;
  if (ntop > 0) {
    Cand* tops = reinterpret_cast<Cand*>(p.ws + static_cast<size_t>(b) * p.row_ws() + p.tops_off()) +
                 static_cast<size_t>(chunk) * kMaxTopLogprobs;
    uint32_t taken = 0;
    for (int r = 0; r < ntop; ++r) {
      float bv = -INFINITY;
      int bi = INT_MAX;
#pragma unroll
      for (int j = 0; j < kPerThreadIds; ++j) {
        const int i = c0 + tid + kChunkThreads * j;
        if (j < nvalid && !((taken >> j) & 1u)) take_better(bv, bi, raw[j], i);
      }
      block_argmax<kChunkThreads>(bv, bi, redf, redi);
      if (bi != INT_MAX && ((bi - c0) % kChunkThreads) == tid) taken |= 1u << ((bi - c0) / kChunkThreads);
      if (tid == 0) {
        tops[r].v = bv;
        tops[r].idx = bi;
      }
    }
  }

  if (tid == 0) {
    ChunkPart* parts = reinterpret_cast<ChunkPart*>(p.ws + static_cast<size_t>(b) * p.row_ws() + p.parts_off());
    parts[chunk] = part;
  }
}

// ---- row kernel ---------------------------------------------------------------------------------------
struct RowShared {
  uint64_t sortv[kSortN];
  uint64_t hist64[256];
  uint32_t hist[256];
  ChunkPart parts[kMaxChunksHere];
  int cand_off[kMaxChunksHere + 1];
  float redf[32];
  int redi[32];
  uint64_t redu[32];
  float M, Z, raw_logZ;
  uint32_t G, tau, need32;
  uint64_t need64;
  int digit;
  int token;
  int slow_k, slow_p, ncand;
  int nonfinite;
};

// Exact k-th largest key over the row's processed logits (radix select, 4 passes).
TS_DEVICE uint32_t radix_kth(const float* larr, int vocab, int k, RowShared& s) {
  const int tid = static_cast<int>(ts_thread_x());
  uint32_t prefix = 0, pmask = 0;
  if (tid == 0) s.need32 = static_cast<uint32_t>(k);
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int d = tid; d < 256; d += kRowThreadsS) s.hist[d] = 0;
    ts_barrier();
    for (int i = tid; i < vocab; i += kRowThreadsS) {
      const uint32_t key = value_key(larr[i]);
      if ((key & pmask) == prefix) atomicAdd(&s.hist[(key >> shift) & 255u], 1u);
    }
    ts_barrier();
    if (ts_warp() == 0) radix_pick<uint32_t>(s.hist, &s.need32, &s.digit);
    ts_barrier();
    prefix |= static_cast<uint32_t>(s.digit) << shift;
    pmask |= 255u << shift;
  }
  return prefix;
}

// Exact top-p threshold key: over the ids with key >= kmin, the key of the id at which the cumulative
// fixed-point mass (descending order) first reaches top_p of the total.
TS_DEVICE uint32_t radix_top_p(const float* larr, int vocab, uint32_t kmin, float top_p, float M, RowShared& s) {
  const int tid = static_cast<int>(ts_thread_x());
  auto mass = [&](float lv, uint32_t key) -> uint64_t {
    if (key == 0 || key < kmin) return 0;
    return static_cast<uint64_t>(static_cast<double>(expf(lv - M)) * kMassScale);
  };
  uint64_t local = 0;
  for (int i = tid; i < vocab; i += kRowThreadsS) {
    const float lv = larr[i];
    local += mass(lv, value_key(lv));
  }
  const uint64_t total = block_sum_u64<kRowThreadsS>(local, s.redu);
  uint64_t need = static_cast<uint64_t>(ceil(static_cast<double>(top_p) * static_cast<double>(total)));
  if (need < 1) need = 1;
  if (need > total) need = total;
  if (tid == 0) s.need64 = need;
  uint32_t prefix = 0, pmask = 0;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int d = tid; d < 256; d += kRowThreadsS) s.hist64[d] = 0;
    ts_barrier();
    for (int i = tid; i < vocab; i += kRowThreadsS) {
      const float lv = larr[i];
      const uint32_t key = value_key(lv);
      if ((key & pmask) == prefix) {
        const uint64_t mv = mass(lv, key);
        if (mv) atomicAdd(reinterpret_cast<unsigned long long*>(&s.hist64[(key >> shift) & 255u]),
                          static_cast<unsigned long long>(mv));
      }
    }
    ts_barrier();
    if (ts_warp() == 0) radix_pick<uint64_t>(s.hist64, &s.need64, &s.digit);
    ts_barrier();
    prefix |= static_cast<uint32_t>(s.digit) << shift;
    pmask |= 255u << shift;
  }
  return prefix;
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(kRowThreadsS) row_kernel(K p) {
  TS_SHARED RowShared s;
  const int b = static_cast<int>(ts_block_x());
  const int seq = p.row_seq[b];
  if (seq < 0 || seq >= p.max_seqs || p.row_logit[b] < 0) return;
  const int vocab = p.vocab();
  const SampleParams P = p.params[b];
  const int mode = row_mode(P, vocab);
  const int tid = static_cast<int>(ts_thread_x());
  const int chunks = p.chunks();
  uint8_t* rws = p.ws + static_cast<size_t>(b) * p.row_ws();
  const float* larr = reinterpret_cast<const float*>(rws);
  const bool want_lp = (P.flags & kSampleLogprobs) != 0;
  const bool want_z = P.top_p < 1.0f && !(P.top_k > 0 && P.top_k < vocab);  // the whole row's mass is top-p's base
  // Chunks the vocabulary does not have get neutral parts, so the loops below have a constant count (one thread walks
  // them: unrolled, their LDS reads do not wait for each other).
  if (tid < kMaxChunksHere) {
    if (tid < chunks) {
      s.parts[tid] = reinterpret_cast<const ChunkPart*>(rws + p.parts_off())[tid];
    } else {
      ChunkPart none{};
      none.best = none.lmax = none.raw_max = -INFINITY;
      none.best_idx = INT_MAX;
      s.parts[tid] = none;
    }
  }
  ts_barrier();
  if (tid == 0) {
    int nf = 0;
#pragma unroll
    for (int c = 0; c < kMaxChunksHere; ++c) nf |= static_cast<int>(s.parts[c].nonfinite);
    s.nonfinite = nf;
    if (want_lp) {
      float R = -INFINITY;
#pragma unroll
      for (int c = 0; c < kMaxChunksHere; ++c) R = fmaxf(R, s.parts[c].raw_max);
      float zr = 0.0f;
      if (R > -INFINITY)
#pragma unroll
        for (int c = 0; c < kMaxChunksHere; ++c)
          if (s.parts[c].raw_max > -INFINITY) zr += s.parts[c].raw_sum * expf(s.parts[c].raw_max - R);
      s.raw_logZ = R + logf(zr);
    }
    s.token = -1;
    if (mode != kFiltered) {
      float bv = -INFINITY;
      int bi = INT_MAX;
#pragma unroll
      for (int c = 0; c < kMaxChunksHere; ++c) take_better(bv, bi, s.parts[c].best, s.parts[c].best_idx);
      s.token = bi == INT_MAX ? -1 : bi;
    } else {
      float M = -INFINITY;
      uint32_t G = 0;
#pragma unroll
      for (int c = 0; c < kMaxChunksHere; ++c) {
        M = fmaxf(M, s.parts[c].lmax);
        G = max(G, s.parts[c].kth_key);
      }
      float Z = 0.0f;
      if (want_z && M > -INFINITY)
#pragma unroll
        for (int c = 0; c < kMaxChunksHere; ++c)
          if (s.parts[c].lmax > -INFINITY) Z += s.parts[c].lsum * expf(s.parts[c].lmax - M);
      s.M = M;
      s.Z = Z;
      s.G = G;
      int off = 0;
#pragma unroll
      for (int c = 0; c < kMaxChunksHere; ++c) {
        s.cand_off[c] = off;
        off += s.parts[c].ncand;
      }
      s.cand_off[kMaxChunksHere] = off;
      s.ncand = off;
    }
  }
  ts_barrier();

  if (mode == kFiltered && s.M > -INFINITY) {
    // Sorted candidates (descending key, then ascending id).
    const Cand* cands = reinterpret_cast<const Cand*>(rws + p.cands_off());
    for (int e = tid; e < kSortN; e += kRowThreadsS) s.sortv[e] = 0;
    ts_barrier();
    for (int c = 0; c < chunks; ++c) {
      const int n = s.cand_off[c + 1] - s.cand_off[c];
      if (tid < n) {
        const Cand cd = cands[static_cast<size_t>(c) * kCandidates + tid];
        s.sortv[s.cand_off[c] + tid] = (static_cast<uint64_t>(value_key(cd.v)) << 32) | static_cast<uint32_t>(~cd.idx);
      }
    }
    ts_barrier();
    for (int k = 2; k <= kSortN; k <<= 1) {
      for (int j = k >> 1; j > 0; j >>= 1) {
        for (int e = tid; e < kSortN; e += kRowThreadsS) {
          const int x = e ^ j;
          if (x > e) {
            const uint64_t a = s.sortv[e], c = s.sortv[x];
            const bool desc = (e & k) == 0;
            if (desc ? (a < c) : (a > c)) {
              s.sortv[e] = c;
              s.sortv[x] = a;
            }
          }
        }
        ts_barrier();
      }
    }
    // n_g: candidates with key > G are exactly the row's largest values.
    int ng_local = 0;
    for (int e = tid; e < kSortN; e += kRowThreadsS) ng_local += static_cast<uint32_t>(s.sortv[e] >> 32) > s.G ? 1 : 0;
    int ng = 0;
    (void)block_excl_scan<kRowThreadsS>(ng_local, s.redi, &ng);

    uint32_t tau_k = 0, tau_p = 0, tau_m = 0;
    bool slow_k = false, slow_p = false;
    const bool use_k = P.top_k > 0 && P.top_k < vocab;
    const bool use_p = P.top_p < 1.0f;
    int kept = ng;  // ids with key >= tau_k among the sorted candidates (when tau_k is exact)
    if (use_k) {
      if (P.top_k <= ng) {
        tau_k = static_cast<uint32_t>(s.sortv[P.top_k - 1] >> 32);
        int kl = 0;
        for (int e = tid; e < kSortN; e += kRowThreadsS) kl += static_cast<uint32_t>(s.sortv[e] >> 32) >= tau_k ? 1 : 0;
        (void)block_excl_scan<kRowThreadsS>(kl, s.redi, &kept);
      } else {
        slow_k = true;
      }
    }
    if (use_p && !slow_k) {
      // Probabilities of the sorted entries, inclusive scan in sorted order (4 per thread).
      constexpr int kPer = kSortN / kRowThreadsS;
      float pv[kPer];
      float run = 0.0f;
#pragma unroll
      for (int q = 0; q < kPer; ++q) {
        const int e = tid * kPer + q;
        const uint32_t key = static_cast<uint32_t>(s.sortv[e] >> 32);
        const bool in = e < kept && key != 0;
        pv[q] = in ? expf(from_key(key) - s.M) : 0.0f;
        run += pv[q];
        pv[q] = run;
      }
      const float base = block_incl_scan_f<kRowThreadsS>(run, s.redf) - run;
      const float zs = use_k ? block_max<kRowThreadsS>(base + run, s.redf) : s.Z;
      const float target = mul_rn(P.top_p, zs);
      int first = INT_MAX;
#pragma unroll
      for (int q = 0; q < kPer; ++q) {
        const int e = tid * kPer + q;
        if (e < kept && base + pv[q] >= target) first = min(first, e);
      }
      float fv = static_cast<float>(-first);
      int fi = first;
      block_argmax<kRowThreadsS>(fv, fi, s.redf, s.redi);
      first = fi;
      if (first == INT_MAX) {
        slow_p = true;
      } else {
        tau_p = static_cast<uint32_t>(s.sortv[first] >> 32);
      }
    }
    if (P.min_p > 0.0f) tau_m = value_key(add_rn(s.M, logf(P.min_p)));
    if (slow_k) tau_k = radix_kth(larr, vocab, P.top_k, s);
    if (use_p && (slow_k || slow_p)) tau_p = radix_top_p(larr, vocab, tau_k, P.top_p, s.M, s);
    uint32_t tau = max(tau_k, max(tau_p, tau_m));
    if (tau == 0) tau = 1;  // never keep "no value"
    const uint64_t step = p.rng_step[seq];
    float bv = -INFINITY;
    int bi = INT_MAX;
    if (tau > s.G) {
      for (int e = tid; e < kSortN; e += kRowThreadsS) {
        const uint32_t key = static_cast<uint32_t>(s.sortv[e] >> 32);
        if (key >= tau) {
          const int id = static_cast<int>(~static_cast<uint32_t>(s.sortv[e]));
          take_better(bv, bi, add_rn(from_key(key), gumbel(P.seed, step, id)), id);
        }
      }
    } else {
      for (int i = tid; i < vocab; i += kRowThreadsS) {
        const float lv = larr[i];
        if (value_key(lv) >= tau) take_better(bv, bi, add_rn(lv, gumbel(P.seed, step, i)), i);
      }
    }
    block_argmax<kRowThreadsS>(bv, bi, s.redf, s.redi);
    if (tid == 0) {
      s.token = bi == INT_MAX ? -1 : bi;
      s.slow_k = slow_k;
      s.slow_p = slow_p;
    }
    ts_barrier();
  }

  // top_logprobs: merge the chunk lists.
  const int ntop = (want_lp && p.top_ids && p.top_logprobs) ? min(max(P.top_logprobs, 0), kMaxTopLogprobs) : 0;
  if (ntop > 0) {
    const Cand* tops = reinterpret_cast<const Cand*>(rws + p.tops_off());
    const int n = chunks * ntop;
    // 64 chunks x 20 entries are more than the 1024 threads: a thread holds up to two entries.
    static_assert(kMaxChunksHere * kMaxTopLogprobs <= 2 * kRowThreadsS, "top list merge");
    float mv[2] = {-INFINITY, -INFINITY};
    int mi[2] = {INT_MAX, INT_MAX};
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const int e = tid + q * kRowThreadsS;
      if (e < n) {
        const Cand cd = tops[static_cast<size_t>(e / ntop) * kMaxTopLogprobs + e % ntop];
        mv[q] = cd.v;
        mi[q] = cd.idx;
      }
    }
    for (int r = 0; r < ntop; ++r) {
      float bv = mv[0];
      int bi = mi[0];
      take_better(bv, bi, mv[1], mi[1]);
      block_argmax<kRowThreadsS>(bv, bi, s.redf, s.redi);
      if (tid == 0) {
        p.top_ids[static_cast<size_t>(b) * kMaxTopLogprobs + r] = bi == INT_MAX ? -1 : bi;
        p.top_logprobs[static_cast<size_t>(b) * kMaxTopLogprobs + r] = bv - s.raw_logZ;
      }
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        if (bi != INT_MAX && mi[q] == bi) {
          mv[q] = -INFINITY;
          mi[q] = INT_MAX;
        }
      }
    }
  }

  if (tid == 0) {
    int tok = s.token;
    if (tok < 0 || tok >= vocab || s.nonfinite) set_error(p, seq, model::kErrNonFinite);
    if (tok < 0 || tok >= vocab) tok = 0;
    p.out_token[b] = tok;
    if (p.next_ids) p.next_ids[b] = tok;
    if (want_lp && p.out_logprob) {
      const float x = p.logits[static_cast<size_t>(b) * p.logits_ld() + tok];
      p.out_logprob[b] = (isfinite(x) ? x : -INFINITY) - s.raw_logZ;
    }
    uint16_t* cnt = p.counts + static_cast<size_t>(seq) * counts_ld(p.full_vocab()) + tok;
    if (*cnt != 0xffffu) *cnt = static_cast<uint16_t>(*cnt + 1);
    atomicOr(p.seen + static_cast<size_t>(seq) * mask_words(p.full_vocab()) + (tok >> 5), 1u << (tok & 31));
    p.rng_step[seq] += 1;
  }
}

#ifndef TS_SAMPLER_FIXED_V
// ---- history and test kernels ---------------------------------------------------------------------------
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) clear_history_kernel(int vocab, uint16_t* counts, uint32_t* seen, uint64_t* rng) {
  for (int i = static_cast<int>(ts_global_x()); i < counts_ld(vocab); i += static_cast<int>(ts_grid_stride_x())) counts[i] = 0;
  for (int i = static_cast<int>(ts_global_x()); i < mask_words(vocab); i += static_cast<int>(ts_grid_stride_x())) seen[i] = 0;
  if (rng && ts_global_x() == 0) *rng = 0;
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) mark_seen_kernel(int vocab, const int32_t* ids, int n, uint32_t* seen) {
  for (int i = static_cast<int>(ts_global_x()); i < n; i += static_cast<int>(ts_grid_stride_x())) {
    const int id = ids[i];
    if (id >= 0 && id < vocab) atomicOr(seen + (id >> 5), 1u << (id & 31));
  }
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) philox_kernel(uint64_t seed, uint64_t step, int n, uint32_t* out) {
  for (int i = static_cast<int>(ts_global_x()); i < n; i += static_cast<int>(ts_grid_stride_x()))
    out[i] = noise_bits(seed, step, static_cast<uint32_t>(i));
}
#endif

}  // namespace

#ifndef TS_SAMPLER_FIXED_V
size_t workspace_bytes(int vocab, int rows) {
  if (vocab < 1 || vocab > kMaxVocab || rows <= 0) return 0;
  K p{};
  p.vocab_ = vocab;
  p.full_vocab_ = vocab;
  return static_cast<size_t>(rows) * p.row_ws();
}
#endif

Status sample(backend::Stream& stream, const SamplerArgs& a) {
  if (a.vocab < 1 || a.vocab > kMaxVocab) return invalid_argument("sampler: vocabulary %d (1..%d)", a.vocab, kMaxVocab);
  if (a.logits_ld < a.vocab) return invalid_argument("sampler: logits stride %d < vocabulary %d", a.logits_ld, a.vocab);
  if (a.rows <= 0) return invalid_argument("sampler: rows %d", a.rows);
  if (!a.logits || !a.row_seq || !a.row_logit || !a.params || !a.counts || !a.seen || !a.rng_step || !a.out_token)
    return invalid_argument("sampler: logits, row arrays, params, history, rng_step and out_token must be set");
  if (!a.bias_ids || !a.bias_values) return invalid_argument("sampler: bias arrays must be set");
  if (!a.error || a.max_seqs <= 0) return invalid_argument("sampler: error words and max_seqs must be set");
  if (!a.top_ids != !a.top_logprobs) return invalid_argument("sampler: top_ids and top_logprobs go together");
  const size_t need = workspace_bytes(a.vocab, a.rows);
  if (!a.ws || a.ws_bytes < need) return invalid_argument("sampler: workspace %zu < %zu bytes", a.ws_bytes, need);
  if (reinterpret_cast<uintptr_t>(a.ws) % kAlign != 0) return invalid_argument("sampler: workspace misaligned");
#ifdef TS_SAMPLER_FIXED_V
  if (a.vocab_limit > 0 && a.vocab_limit < a.vocab) {
    return ts::blocks::sampler::sample(stream, a);
  }
  if (a.vocab != TS_SAMPLER_FIXED_V || a.logits_ld != TS_SAMPLER_FIXED_LD)
    return invalid_argument("sampler: this build is for another shape");
#endif
#ifdef TS_SAMPLER_FIXED_BAN
  if (a.ban_ids[0] != TS_SAMPLER_FIXED_BAN) return invalid_argument("sampler: this build is for another ban id");
#endif
  const int v_eff = (a.vocab_limit > 0 && a.vocab_limit < a.vocab) ? a.vocab_limit : a.vocab;
  K p{};
  p.logits = a.logits;
  p.row_seq = a.row_seq;
  p.row_logit = a.row_logit;
  p.params = a.params;
  p.counts = a.counts;
  p.seen = a.seen;
  p.rng_step = a.rng_step;
  p.bias_ids = a.bias_ids;
  p.bias_values = a.bias_values;
  p.allow_mask = a.allow_mask;
  p.out_token = a.out_token;
  p.next_ids = a.next_ids;
  p.out_logprob = a.out_logprob;
  p.top_ids = a.top_ids;
  p.top_logprobs = a.top_logprobs;
  p.error = a.error;
  p.ws = static_cast<uint8_t*>(a.ws);
  p.max_seqs = a.max_seqs;
  p.vocab_ = v_eff;
  p.full_vocab_ = a.vocab;
  p.logits_ld_ = a.logits_ld;
  for (int e = 0; e < kMaxBans; ++e)
    p.ban_ids_[e] = a.ban_ids[e] >= 0 && a.ban_ids[e] < v_eff ? a.ban_ids[e] : -1;
  TS_RETURN_IF_ERROR(TS_LAUNCH(chunk_kernel, dim3(p.chunks(), a.rows), dim3(kChunkThreads), 0, stream, p));
  return TS_LAUNCH(row_kernel, dim3(a.rows), dim3(kRowThreadsS), 0, stream, p);
}

#ifdef TS_SAMPLER_FIXED_V
}  // namespace TS_SAMPLER_FIXED_NS
#else
Status seed_history(backend::Stream& stream, int vocab, const int32_t* prompt_ids, int n, int seq, uint16_t* counts,
                    uint32_t* seen, uint64_t* rng_step) {
  if (vocab < 1 || vocab > kMaxVocab || !counts || !seen || seq < 0 || n < 0 || (n > 0 && !prompt_ids))
    return invalid_argument("sampler: seed_history: bad arguments (vocabulary %d, seq %d, n %d)", vocab, seq, n);
  uint16_t* c = counts + static_cast<size_t>(seq) * counts_ld(vocab);
  uint32_t* s = seen + static_cast<size_t>(seq) * mask_words(vocab);
  TS_RETURN_IF_ERROR(TS_LAUNCH(clear_history_kernel, dim3(64), dim3(256), 0, stream, vocab, c, s,
                               rng_step ? rng_step + seq : nullptr));
  return mark_seen(stream, vocab, prompt_ids, n, seq, seen);
}

Status mark_seen(backend::Stream& stream, int vocab, const int32_t* ids, int n, int seq, uint32_t* seen) {
  if (vocab < 1 || vocab > kMaxVocab || !seen || seq < 0 || n < 0 || (n > 0 && !ids))
    return invalid_argument("sampler: mark_seen: bad arguments (vocabulary %d, seq %d, n %d)", vocab, seq, n);
  if (n == 0) return Status::ok();
  uint32_t* s = seen + static_cast<size_t>(seq) * mask_words(vocab);
  const int blocks = static_cast<int>(backend::div_up(n, 256));
  return TS_LAUNCH(mark_seen_kernel, dim3(blocks < 1024 ? blocks : 1024), dim3(256), 0, stream, vocab, ids, n, s);
}

Status philox_fill(backend::Stream& stream, uint64_t seed, uint64_t step, int n, uint32_t* out) {
  if (!out || n < 0) return invalid_argument("sampler: philox_fill: bad arguments");
  if (n == 0) return Status::ok();
  const int blocks = static_cast<int>(backend::div_up(n, 256));
  return TS_LAUNCH(philox_kernel, dim3(blocks < 1024 ? blocks : 1024), dim3(256), 0, stream, seed, step, n, out);
}
#endif

}  // namespace sampler
}  // namespace blocks
}  // namespace ts
