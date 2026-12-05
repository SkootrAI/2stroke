// Apple Metal implementation of ts::kernels::sampling (sampling.h + blocks/inkling2/layout.h).
#include "kernels/sampling/sampling.h"

#include <algorithm>
#include <cstring>

#include "backend/metal/metal_backend.h"

namespace ts {
namespace kernels {
namespace sampling {
namespace {

namespace mtl = ts::backend::metal;
using namespace model;

constexpr const char* kSampleMsl = R"msl(
#include <metal_stdlib>
using namespace metal;

constant int kVocab = 200058;
constant int kLogitsLd = 200064;
constant int kMaskWords = 6252;
constant int kMaxTopLogprobs = 20;
constant int kMaxLogitBias = 300;
constant int kThinkingTokenId = 200008;
constant int kChunk = 4096;
constant int kChunks = 49;
constant uint32_t kFlagLogprobs = 1u;
constant uint32_t kFlagUseMask = 2u;
constant uint32_t kFlagBanThinking = 4u;
constant uint32_t kErrNonFinite = 1u << 1;

struct SampleParamsM {
  float temperature;
  float top_p;
  float min_p;
  float presence_penalty;
  float frequency_penalty;
  float repetition_penalty;
  int32_t top_k;
  int32_t n_bias;
  uint64_t seed;
  uint32_t flags;
  int32_t top_logprobs;
};

struct ChunkOut {
  float greedy_v;
  int32_t greedy_i;
  float gumbel_v;
  int32_t gumbel_i;
  float raw_max;
  float raw_sum;
  float l_max;
  uint32_t non_finite;
};

inline uint32_t philox_noise_bits(uint64_t seed, uint64_t step, uint32_t id) {
  uint32_t c0 = id, c1 = 0u, c2 = uint32_t(step), c3 = uint32_t(step >> 32);
  uint32_t k0 = uint32_t(seed), k1 = uint32_t(seed >> 32);
  for (int r = 0; r < 10; ++r) {
    const uint64_t p0 = uint64_t(0xD2511F53u) * uint64_t(c0);
    const uint64_t p1 = uint64_t(0xCD9E8D57u) * uint64_t(c2);
    const uint32_t n0 = uint32_t(p1 >> 32) ^ c1 ^ k0;
    const uint32_t n1 = uint32_t(p1);
    const uint32_t n2 = uint32_t(p0 >> 32) ^ c3 ^ k1;
    const uint32_t n3 = uint32_t(p0);
    c0 = n0; c1 = n1; c2 = n2; c3 = n3;
    k0 += 0x9E3779B9u;
    k1 += 0xBB67AE85u;
  }
  return c0;
}

inline float gumbel_noise(uint64_t seed, uint64_t step, uint32_t id) {
  const uint32_t bits = philox_noise_bits(seed, step, id);
  const float u = (float(bits >> 9) + 0.5f) * (1.0f / 8388608.0f);
  return -log(-log(u));
}

inline uint32_t float_to_order_u32(float f) {
  const uint32_t u = as_type<uint32_t>(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
inline float order_u32_to_float(uint32_t u) {
  const uint32_t f = (u & 0x80000000u) ? (u & 0x7fffffffu) : ~u;
  return as_type<float>(f);
}

struct SampleMeta {
  int32_t rows;
  int32_t max_seqs;
  int32_t has_row_logit;
  int32_t has_bias;
  int32_t has_mask;
  int32_t has_next;
  int32_t has_logprob;
  int32_t has_top;
  int32_t has_errors;
};

// Pass 1: per (chunk, row) -> processes 4096 vocab ids, writes processed l[row][i] to ws_l, reduces chunk stats.
kernel void sample_chunk_k(device const float* logits [[buffer(0)]],
                           device const int32_t* row_seq [[buffer(1)]],
                           device const int32_t* row_logit [[buffer(2)]],
                           device const SampleParamsM* params [[buffer(3)]],
                           device const uint16_t* counts [[buffer(4)]],
                           device const uint32_t* seen [[buffer(5)]],
                           device const uint64_t* rng_step [[buffer(6)]],
                           device const int32_t* bias_ids [[buffer(7)]],
                           device const float* bias_vals [[buffer(8)]],
                           device const uint32_t* allow_mask [[buffer(9)]],
                           device float* ws_l [[buffer(10)]],
                           device ChunkOut* ws_ch [[buffer(11)]],
                           constant SampleMeta& m [[buffer(12)]],
                           uint2 tid2 [[thread_position_in_threadgroup]],
                           uint2 bid [[threadgroup_position_in_grid]]) {
  const uint tid = tid2.x;
  const int ch = int(bid.x);
  const int b = int(bid.y);
  if (ch >= kChunks || b >= m.rows) return;
  const int seq = row_seq[b];
  if (seq < 0 || seq >= m.max_seqs || (m.has_row_logit && row_logit[b] < 0)) return;

  const SampleParamsM P = params[b];
  const uint64_t step = rng_step[seq];
  const int i0 = ch * kChunk;
  const int i1 = min(kVocab, i0 + kChunk);
  const bool greedy = (P.temperature == 0.0f);
  const bool use_mask = (P.flags & kFlagUseMask) != 0u && m.has_mask != 0;
  const bool ban_think = (P.flags & kFlagBanThinking) != 0u;
  const bool want_lp = (P.flags & kFlagLogprobs) != 0u;

  device const float* row_logits = logits + size_t(b) * kLogitsLd;
  device const uint16_t* row_cnt = counts + size_t(seq) * kLogitsLd;
  device const uint32_t* row_seen = seen + size_t(seq) * kMaskWords;
  device const uint32_t* row_mask = use_mask ? (allow_mask + size_t(b) * kMaskWords) : nullptr;
  device float* dst_l = ws_l + size_t(b) * kLogitsLd;

  float gv = -INFINITY; int gi = 0x7fffffff;
  float uv = -INFINITY; int ui = 0x7fffffff;
  float rmax = -INFINITY;
  float lmax = -INFINITY;
  uint32_t nf = 0u;

  for (int i = i0 + int(tid); i < i1; i += 256) {
    float x = row_logits[i];
    float raw = isfinite(x) ? x : -INFINITY;
    if (!isfinite(x)) nf = 1u;
    rmax = max(rmax, raw);

    float v = raw;
    if (P.repetition_penalty != 1.0f) {
      if ((row_seen[i >> 5] >> (i & 31)) & 1u) {
        v = (v > 0.0f) ? (v / P.repetition_penalty) : (v * P.repetition_penalty);
      }
    }
    if (P.frequency_penalty != 0.0f || P.presence_penalty != 0.0f) {
      const uint16_t c = row_cnt[i];
      if (c > 0u) v = v - P.frequency_penalty * float(c) - P.presence_penalty;
    }
    if (m.has_bias && P.n_bias > 0) {
      const int nb = min(P.n_bias, kMaxLogitBias);
      device const int32_t* bi = bias_ids + size_t(b) * kMaxLogitBias;
      device const float* bv = bias_vals + size_t(b) * kMaxLogitBias;
      for (int k = 0; k < nb; ++k) {
        if (bi[k] == i) v += bv[k];
      }
    }
    if (use_mask && !((row_mask[i >> 5] >> (i & 31)) & 1u)) v = -INFINITY;
    if (ban_think && i == kThinkingTokenId) v = -INFINITY;

    if (v > gv || (v == gv && i < gi)) { gv = v; gi = i; }

    float lv = greedy ? v : (v / P.temperature);
    dst_l[i] = lv;
    lmax = max(lmax, lv);

    if (!greedy && lv > -INFINITY) {
      const float gl = lv + gumbel_noise(P.seed, step, uint32_t(i));
      if (gl > uv || (gl == uv && i < ui)) { uv = gl; ui = i; }
    }
  }

  threadgroup float sm_gv[8], sm_uv[8], sm_rm[8], sm_lm[8], sm_rs[8];
  threadgroup int sm_gi[8], sm_ui[8];
  threadgroup uint32_t sm_nf[8];
  const uint warp = tid >> 5, lane = tid & 31u;

  for (uint o = 16; o > 0; o >>= 1) {
    float og = simd_shuffle_xor(gv, o); int oi = simd_shuffle_xor(gi, o);
    if (og > gv || (og == gv && oi < gi)) { gv = og; gi = oi; }
    float ou = simd_shuffle_xor(uv, o); int oiu = simd_shuffle_xor(ui, o);
    if (ou > uv || (ou == uv && oiu < ui)) { uv = ou; ui = oiu; }
  }
  rmax = simd_max(rmax);
  lmax = simd_max(lmax);
  nf = simd_max(nf);
  if (lane == 0) {
    sm_gv[warp] = gv; sm_gi[warp] = gi;
    sm_uv[warp] = uv; sm_ui[warp] = ui;
    sm_rm[warp] = rmax; sm_lm[warp] = lmax; sm_nf[warp] = nf;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float bg = sm_gv[0], bu = sm_uv[0], brm = sm_rm[0], blm = sm_lm[0];
    int bgi = sm_gi[0], bui = sm_ui[0];
    uint32_t bnf = sm_nf[0];
    for (int w = 1; w < 8; ++w) {
      if (sm_gv[w] > bg || (sm_gv[w] == bg && sm_gi[w] < bgi)) { bg = sm_gv[w]; bgi = sm_gi[w]; }
      if (sm_uv[w] > bu || (sm_uv[w] == bu && sm_ui[w] < bui)) { bu = sm_uv[w]; bui = sm_ui[w]; }
      brm = max(brm, sm_rm[w]);
      blm = max(blm, sm_lm[w]);
      bnf |= sm_nf[w];
    }
    sm_rm[0] = brm;
    ChunkOut co;
    co.greedy_v = bg; co.greedy_i = bgi;
    co.gumbel_v = bu; co.gumbel_i = bui;
    co.raw_max = brm; co.raw_sum = 0.0f;
    co.l_max = blm; co.non_finite = bnf;
    ws_ch[b * kChunks + ch] = co;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (want_lp) {
    const float cm = sm_rm[0];
    float rs = 0.0f;
    if (cm > -INFINITY) {
      for (int i = i0 + int(tid); i < i1; i += 256) {
        const float x = row_logits[i];
        if (isfinite(x)) rs += exp(x - cm);
      }
    }
    rs = simd_sum(rs);
    if (lane == 0) sm_rs[warp] = rs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      float tot = 0.0f;
      for (int w = 0; w < 8; ++w) tot += sm_rs[w];
      ws_ch[b * kChunks + ch].raw_sum = tot;
    }
  }
}

// Pass 2: 1 TG of 256 threads per row -> merges chunks, applies top_k / top_p / min_p if enabled, draws & updates state.
kernel void sample_row_k(device const float* logits [[buffer(0)]],
                         device const int32_t* row_seq [[buffer(1)]],
                         device const int32_t* row_logit [[buffer(2)]],
                         device const SampleParamsM* params [[buffer(3)]],
                         device uint16_t* counts [[buffer(4)]],
                         device uint32_t* seen [[buffer(5)]],
                         device uint64_t* rng_step [[buffer(6)]],
                         device const float* ws_l [[buffer(7)]],
                         device const ChunkOut* ws_ch [[buffer(8)]],
                         device int32_t* out_token [[buffer(9)]],
                         device int32_t* next_ids [[buffer(10)]],
                         device float* out_logprob [[buffer(11)]],
                         device int32_t* top_ids [[buffer(12)]],
                         device float* top_lps [[buffer(13)]],
                         device atomic_uint* errors [[buffer(14)]],
                         constant SampleMeta& m [[buffer(15)]],
                         uint tid [[thread_position_in_threadgroup]],
                         uint bid [[threadgroup_position_in_grid]]) {
  const int b = int(bid);
  if (b >= m.rows) return;
  const int seq = row_seq[b];
  if (seq < 0 || seq >= m.max_seqs || (m.has_row_logit && row_logit[b] < 0)) return;

  const SampleParamsM P = params[b];
  const uint64_t step = rng_step[seq];
  const bool greedy = (P.temperature == 0.0f);
  const bool has_trunc = !greedy && ((P.top_k > 0 && P.top_k < kVocab) || P.top_p < 1.0f || P.min_p > 0.0f);

  threadgroup float sm_v[8];
  threadgroup int sm_i[8];
  threadgroup uint32_t sm_cnt[8];
  threadgroup float sm_tau;
  threadgroup float sm_lmax;
  threadgroup float sm_rmax;
  threadgroup float sm_lse;
  threadgroup int sm_chosen;
  const uint warp = tid >> 5, lane = tid & 31u;

  if (tid == 0) {
    float bg = -INFINITY, bu = -INFINITY, brm = -INFINITY, blm = -INFINITY;
    int bgi = 0x7fffffff, bui = 0x7fffffff;
    uint32_t bnf = 0u;
    for (int ch = 0; ch < kChunks; ++ch) {
      const ChunkOut co = ws_ch[b * kChunks + ch];
      if (co.greedy_v > bg || (co.greedy_v == bg && co.greedy_i < bgi)) { bg = co.greedy_v; bgi = co.greedy_i; }
      if (co.gumbel_v > bu || (co.gumbel_v == bu && co.gumbel_i < bui)) { bu = co.gumbel_v; bui = co.gumbel_i; }
      brm = max(brm, co.raw_max);
      blm = max(blm, co.l_max);
      bnf |= co.non_finite;
    }
    float rsum = 0.0f;
    if ((P.flags & kFlagLogprobs) != 0u && brm > -INFINITY) {
      for (int ch = 0; ch < kChunks; ++ch) {
        const ChunkOut co = ws_ch[b * kChunks + ch];
        if (co.raw_max > -INFINITY) rsum += co.raw_sum * exp(co.raw_max - brm);
      }
    }
    sm_rmax = brm;
    sm_lse = (brm > -INFINITY && rsum > 0.0f) ? (brm + log(rsum)) : 0.0f;
    sm_lmax = blm;
    if (bnf && m.has_errors) atomic_fetch_or_explicit(&errors[seq], kErrNonFinite, memory_order_relaxed);
    if (greedy) {
      sm_chosen = (bgi == 0x7fffffff) ? 0 : bgi;
      if (bgi == 0x7fffffff && m.has_errors) atomic_fetch_or_explicit(&errors[seq], kErrNonFinite, memory_order_relaxed);
    } else if (!has_trunc) {
      sm_chosen = (bui == 0x7fffffff) ? 0 : bui;
      if (bui == 0x7fffffff && m.has_errors) atomic_fetch_or_explicit(&errors[seq], kErrNonFinite, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (has_trunc) {
    device const float* lv = ws_l + size_t(b) * kLogitsLd;
    const float lmax = sm_lmax;
    float tau = -INFINITY;
    if (P.min_p > 0.0f && lmax > -INFINITY) tau = max(tau, lmax + log(P.min_p));

    // Exact top_k threshold via 32-step binary search on order-preserving uint32_t keys
    if (P.top_k > 0 && P.top_k < kVocab && lmax > -INFINITY) {
      uint32_t lo = float_to_order_u32(-INFINITY);
      uint32_t hi = float_to_order_u32(lmax);
      for (int it = 0; it < 32; ++it) {
        const uint32_t mid = lo + ((hi - lo + 1u) >> 1);
        const float tval = order_u32_to_float(mid);
        uint32_t c = 0u;
        for (int i = int(tid); i < kVocab; i += 256) {
          if (lv[i] >= tval) ++c;
        }
        c = simd_sum(c);
        if (lane == 0) sm_cnt[warp] = c;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint32_t tot = 0u;
        for (int w = 0; w < 8; ++w) tot += sm_cnt[w];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(tot) >= P.top_k) lo = mid;
        else hi = mid - 1u;
      }
      tau = max(tau, order_u32_to_float(lo));
    }

    // Exact top_p threshold over ids >= tau (top_k) via binary search on cumulative softmax mass
    if (P.top_p < 1.0f && lmax > -INFINITY) {
      float zsum = 0.0f;
      for (int i = int(tid); i < kVocab; i += 256) {
        const float x = lv[i];
        if (x >= tau && x > -INFINITY) zsum += exp(x - lmax);
      }
      zsum = simd_sum(zsum);
      if (lane == 0) sm_v[warp] = zsum;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float ztot = 0.0f;
      for (int w = 0; w < 8; ++w) ztot += sm_v[w];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (ztot > 0.0f) {
        const float target = P.top_p * ztot;
        uint32_t lo = float_to_order_u32(tau);
        uint32_t hi = float_to_order_u32(lmax);
        for (int it = 0; it < 32; ++it) {
          const uint32_t mid = lo + ((hi - lo + 1u) >> 1);
          const float tval = order_u32_to_float(mid);
          float psum = 0.0f;
          for (int i = int(tid); i < kVocab; i += 256) {
            const float x = lv[i];
            if (x >= tval && x > -INFINITY) psum += exp(x - lmax);
          }
          psum = simd_sum(psum);
          if (lane == 0) sm_v[warp] = psum;
          threadgroup_barrier(mem_flags::mem_threadgroup);
          float ptot = 0.0f;
          for (int w = 0; w < 8; ++w) ptot += sm_v[w];
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (ptot >= target) lo = mid;
          else hi = mid - 1u;
        }
        tau = max(tau, order_u32_to_float(lo));
      }
    }

    if (tid == 0) sm_tau = tau;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float final_tau = sm_tau;

    float best = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = int(tid); i < kVocab; i += 256) {
      const float x = lv[i];
      if (x >= final_tau && x > -INFINITY) {
        const float g = x + gumbel_noise(P.seed, step, uint32_t(i));
        if (g > best || (g == best && i < bi)) { best = g; bi = i; }
      }
    }
    for (uint o = 16; o > 0; o >>= 1) {
      float ob = simd_shuffle_xor(best, o); int oi = simd_shuffle_xor(bi, o);
      if (ob > best || (ob == best && oi < bi)) { best = ob; bi = oi; }
    }
    if (lane == 0) { sm_v[warp] = best; sm_i[warp] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      float bb = sm_v[0]; int bbi = sm_i[0];
      for (int w = 1; w < 8; ++w) {
        if (sm_v[w] > bb || (sm_v[w] == bb && sm_i[w] < bbi)) { bb = sm_v[w]; bbi = sm_i[w]; }
      }
      if (bbi == 0x7fffffff) {
        sm_chosen = 0;
        if (m.has_errors) atomic_fetch_or_explicit(&errors[seq], kErrNonFinite, memory_order_relaxed);
      } else {
        sm_chosen = bbi;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Optional top-k raw logprobs
  if ((P.flags & kFlagLogprobs) != 0u && m.has_top && P.top_logprobs > 0) {
    const int ntop = min(P.top_logprobs, kMaxTopLogprobs);
    device const float* row_logits = logits + size_t(b) * kLogitsLd;
    threadgroup int picked[20];
    for (int k = 0; k < ntop; ++k) {
      float bv = -INFINITY; int bi = 0x7fffffff;
      for (int i = int(tid); i < kVocab; i += 256) {
        bool used = false;
        for (int p = 0; p < k; ++p) if (picked[p] == i) { used = true; break; }
        if (used) continue;
        const float x = row_logits[i];
        const float rv = isfinite(x) ? x : -INFINITY;
        if (rv > bv || (rv == bv && i < bi)) { bv = rv; bi = i; }
      }
      for (uint o = 16; o > 0; o >>= 1) {
        float ob = simd_shuffle_xor(bv, o); int oi = simd_shuffle_xor(bi, o);
        if (ob > bv || (ob == bv && oi < bi)) { bv = ob; bi = oi; }
      }
      if (lane == 0) { sm_v[warp] = bv; sm_i[warp] = bi; }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0) {
        float bb = sm_v[0]; int bbi = sm_i[0];
        for (int w = 1; w < 8; ++w) {
          if (sm_v[w] > bb || (sm_v[w] == bb && sm_i[w] < bbi)) { bb = sm_v[w]; bbi = sm_i[w]; }
        }
        picked[k] = bbi;
        top_ids[b * kMaxTopLogprobs + k] = (bbi == 0x7fffffff) ? 0 : bbi;
        top_lps[b * kMaxTopLogprobs + k] = (bbi == 0x7fffffff) ? -INFINITY : (bb - sm_lse);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (tid == 0) {
    const int tok = sm_chosen;
    out_token[b] = tok;
    if (m.has_next) next_ids[b] = tok;
    if ((P.flags & kFlagLogprobs) != 0u && m.has_logprob) {
      const float rv = logits[size_t(b) * kLogitsLd + size_t(tok)];
      out_logprob[b] = isfinite(rv) ? (rv - sm_lse) : -INFINITY;
    }
    device uint16_t* cnt = counts + size_t(seq) * kLogitsLd + size_t(tok);
    if (*cnt < 65535u) *cnt = *cnt + 1u;
    seen[size_t(seq) * kMaskWords + size_t(tok >> 5)] |= (1u << (tok & 31));
    rng_step[seq] = step + 1ull;
  }
}

struct SeedParams {
  int32_t n;
  int32_t seq;
  int32_t has_rng;
};

kernel void sample_seed_clear_k(device uint16_t* counts [[buffer(0)]],
                                device uint32_t* seen [[buffer(1)]],
                                device uint64_t* rng_step [[buffer(2)]],
                                constant SeedParams& p [[buffer(3)]],
                                uint gid [[thread_position_in_grid]]) {
  if (int(gid) < kLogitsLd) counts[size_t(p.seq) * kLogitsLd + size_t(gid)] = 0u;
  if (int(gid) < kMaskWords) seen[size_t(p.seq) * kMaskWords + size_t(gid)] = 0u;
  if (gid == 0 && p.has_rng) rng_step[p.seq] = 0ull;
}

kernel void sample_seed_mark_k(device const int32_t* prompt_ids [[buffer(0)]],
                               device atomic_uint* seen [[buffer(1)]],
                               constant SeedParams& p [[buffer(2)]],
                               uint gid [[thread_position_in_grid]]) {
  if (int(gid) >= p.n) return;
  const int id = prompt_ids[gid];
  if (id >= 0 && id < kVocab) {
    atomic_fetch_or_explicit(&seen[size_t(p.seq) * kMaskWords + size_t(id >> 5)], 1u << (id & 31),
                             memory_order_relaxed);
  }
}

struct PhiloxParams {
  uint64_t seed;
  uint64_t step;
  int32_t n;
};

kernel void sample_philox_fill_k(device uint32_t* out [[buffer(0)]],
                                 constant PhiloxParams& p [[buffer(1)]],
                                 uint gid [[thread_position_in_grid]]) {
  if (int(gid) < p.n) out[gid] = philox_noise_bits(p.seed, p.step, gid);
}
)msl";

constexpr const char* kLib = "metal_sample";
constexpr size_t kChunkOutBytes = 32;  // sizeof(ChunkOut)

}  // namespace

size_t sample_workspace_bytes(int rows) {
  const size_t l_bytes = static_cast<size_t>(rows) * kLogitsLd * sizeof(float);
  const size_t ch_bytes = static_cast<size_t>(rows) * kChunks * kChunkOutBytes;
  return ((l_bytes + 255) & ~size_t{255}) + ((ch_bytes + 255) & ~size_t{255});
}

Status sample(backend::Stream& s, const SampleArgs& a) {
  if (!a.logits || a.rows <= 0 || !a.batch || !a.batch->row_seq || !a.params || !a.counts || !a.seen || !a.rng_step ||
      !a.out_token || !a.ws.ptr || a.ws.bytes < sample_workspace_bytes(a.rows))
    return invalid_argument("metal sampling::sample: bad arguments");

  const size_t l_bytes = (static_cast<size_t>(a.rows) * kLogitsLd * sizeof(float) + 255) & ~size_t{255};
  void* ws_l = a.ws.ptr;
  void* ws_ch = static_cast<uint8_t*>(a.ws.ptr) + l_bytes;
  const void* dummy = a.out_token;

  struct {
    int32_t rows, max_seqs, has_row_logit, has_bias, has_mask, has_next, has_logprob, has_top, has_errors;
  } m{a.rows,
      a.seqs.max_seqs,
      a.batch->row_logit ? 1 : 0,
      (a.bias_ids && a.bias_values) ? 1 : 0,
      a.allow_mask ? 1 : 0,
      a.next_ids ? 1 : 0,
      a.out_logprob ? 1 : 0,
      (a.top_ids && a.top_logprobs) ? 1 : 0,
      a.seqs.error ? 1 : 0};

  {
    mtl::BufferArg bufs[12] = {
        {0, a.logits},
        {1, a.batch->row_seq},
        {2, a.batch->row_logit ? static_cast<const void*>(a.batch->row_logit) : dummy},
        {3, a.params},
        {4, a.counts},
        {5, a.seen},
        {6, a.rng_step},
        {7, a.bias_ids ? static_cast<const void*>(a.bias_ids) : dummy},
        {8, a.bias_values ? static_cast<const void*>(a.bias_values) : dummy},
        {9, a.allow_mask ? static_cast<const void*>(a.allow_mask) : dummy},
        {10, ws_l},
        {11, ws_ch},
    };
    mtl::BytesArg bytes[1] = {{12, &m, sizeof(m)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kSampleMsl;
    d.kernel_name = "sample_chunk_k";
    d.grid[0] = static_cast<uint32_t>(kChunks);
    d.grid[1] = static_cast<uint32_t>(a.rows);
    d.tg[0] = 256;
    d.bufs = bufs;
    d.num_bufs = 12;
    d.bytes = bytes;
    d.num_bytes = 1;
    TS_RETURN_IF_ERROR(mtl::dispatch(s, d));
  }
  {
    mtl::BufferArg bufs[15] = {
        {0, a.logits},
        {1, a.batch->row_seq},
        {2, a.batch->row_logit ? static_cast<const void*>(a.batch->row_logit) : dummy},
        {3, a.params},
        {4, a.counts},
        {5, a.seen},
        {6, a.rng_step},
        {7, ws_l},
        {8, ws_ch},
        {9, a.out_token},
        {10, a.next_ids ? static_cast<const void*>(a.next_ids) : dummy},
        {11, a.out_logprob ? static_cast<const void*>(a.out_logprob) : dummy},
        {12, a.top_ids ? static_cast<const void*>(a.top_ids) : dummy},
        {13, a.top_logprobs ? static_cast<const void*>(a.top_logprobs) : dummy},
        {14, a.seqs.error ? static_cast<const void*>(a.seqs.error) : dummy},
    };
    mtl::BytesArg bytes[1] = {{15, &m, sizeof(m)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kSampleMsl;
    d.kernel_name = "sample_row_k";
    d.grid[0] = static_cast<uint32_t>(a.rows);
    d.tg[0] = 256;
    d.bufs = bufs;
    d.num_bufs = 15;
    d.bytes = bytes;
    d.num_bytes = 1;
    return mtl::dispatch(s, d);
  }
}

Status seed_history(backend::Stream& s, const int32_t* prompt_ids, int n, int seq, uint16_t* counts, uint32_t* seen,
                    uint64_t* rng_step) {
  if (!counts || !seen || seq < 0 || n < 0) return invalid_argument("metal sampling::seed_history: bad args");
  struct {
    int32_t n, seq, has_rng;
  } p{n, seq, rng_step ? 1 : 0};
  {
    mtl::BufferArg bufs[3] = {{0, counts}, {1, seen}, {2, rng_step ? static_cast<void*>(rng_step) : static_cast<void*>(seen)}};
    mtl::BytesArg bytes[1] = {{3, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kSampleMsl;
    d.kernel_name = "sample_seed_clear_k";
    d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(kLogitsLd), 256);
    d.tg[0] = 256;
    d.bufs = bufs;
    d.num_bufs = 3;
    d.bytes = bytes;
    d.num_bytes = 1;
    TS_RETURN_IF_ERROR(mtl::dispatch(s, d));
  }
  if (n > 0 && prompt_ids) {
    mtl::BufferArg bufs[2] = {{0, prompt_ids}, {1, seen}};
    mtl::BytesArg bytes[1] = {{2, &p, sizeof(p)}};
    mtl::Dispatch d;
    d.library_name = kLib;
    d.msl_source = kSampleMsl;
    d.kernel_name = "sample_seed_mark_k";
    d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(n), 256);
    d.tg[0] = 256;
    d.bufs = bufs;
    d.num_bufs = 2;
    d.bytes = bytes;
    d.num_bytes = 1;
    return mtl::dispatch(s, d);
  }
  return Status::ok();
}

Status seed_history(backend::Stream& s, const int32_t* prompt_ids, int n, int seq, uint16_t* counts, uint32_t* seen) {
  return seed_history(s, prompt_ids, n, seq, counts, seen, nullptr);
}

Status philox_fill(backend::Stream& s, uint64_t seed, uint64_t step, int n, uint32_t* out) {
  if (!out || n <= 0) return Status::ok();
  struct {
    uint64_t seed, step;
    int32_t n;
  } p{seed, step, n};
  mtl::BufferArg bufs[1] = {{0, out}};
  mtl::BytesArg bytes[1] = {{1, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kSampleMsl;
  d.kernel_name = "sample_philox_fill_k";
  d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(n), 256);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 1;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

}  // namespace sampling
}  // namespace kernels
}  // namespace ts
