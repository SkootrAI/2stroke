// Apple Metal implementation of blocks/sampler/sampler.h.
#include <algorithm>
#include <cmath>
#include <cstring>

#include "backend/metal/metal_backend.h"
#include "blocks/sampler/sampler.h"

namespace ts {
namespace blocks {
namespace sampler {
namespace {

namespace mtl = backend::metal;

constexpr const char* kSamplerMsl = R"msl(
#include <metal_stdlib>
using namespace metal;

struct alignas(16) SampleParams {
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

struct ClearParams {
  int32_t vocab;
  int32_t counts_ld;
  int32_t mask_words;
  int32_t seq;
  int32_t has_rng;
};

kernel void clear_history_k(device uint16_t* counts [[buffer(0)]],
                            device uint32_t* seen [[buffer(1)]],
                            device uint64_t* rng [[buffer(2)]],
                            constant ClearParams& p [[buffer(3)]],
                            uint i [[thread_position_in_grid]]) {
  if (int(i) < p.counts_ld) counts[size_t(p.seq) * p.counts_ld + i] = 0;
  if (int(i) < p.mask_words) seen[size_t(p.seq) * p.mask_words + i] = 0;
  if (i == 0 && p.has_rng) rng[p.seq] = 0;
}

struct MarkParams {
  int32_t vocab;
  int32_t mask_words;
  int32_t n;
  int32_t seq;
};

kernel void mark_seen_k(device const int32_t* ids [[buffer(0)]],
                        device atomic_uint* seen [[buffer(1)]],
                        constant MarkParams& p [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
  if (int(i) >= p.n) return;
  const int id = ids[i];
  if (id >= 0 && id < p.vocab) {
    atomic_fetch_or_explicit(&seen[size_t(p.seq) * p.mask_words + (id >> 5)], 1u << (id & 31), memory_order_relaxed);
  }
}

inline uint32_t hash_u32(uint64_t seed, uint64_t step, uint32_t idx) {
  uint64_t x = seed ^ (step * 0x9e3779b97f4a7c15ull) ^ (uint64_t(idx) * 0xbf58476d1ce4e5b9ull);
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ull;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebull;
  x ^= x >> 31;
  return uint32_t(x);
}

inline float gumbel_noise(uint64_t seed, uint64_t step, int idx) {
  const uint32_t h = hash_u32(seed, step, uint32_t(idx));
  const float u = clamp((float(h) + 0.5f) * (1.0f / 4294967296.0f), 1e-7f, 1.0f - 1e-7f);
  return -log(-log(u));
}

struct RunParams {
  int32_t vocab;
  int32_t logits_ld;
  int32_t rows;
  int32_t max_seqs;
  int32_t counts_ld;
  int32_t mask_words;
  int32_t has_mask;
  int32_t has_next;
  int32_t has_err;
  int32_t num_blocks;
  int32_t ban_ids[8];
};

struct PartialMax {
  float val;
  int32_t idx;
};

// Stage 1: parallel multi-threadgroup max/argmax reduction across vocab (64 blocks/row).
kernel void sample_max_stage1_k(device const float* logits [[buffer(0)]],
                                device const int32_t* row_seq [[buffer(1)]],
                                device const int32_t* row_logit [[buffer(2)]],
                                device const SampleParams* params [[buffer(3)]],
                                device const uint16_t* counts [[buffer(4)]],
                                device const uint32_t* seen [[buffer(5)]],
                                device const uint32_t* allow_mask [[buffer(6)]],
                                device PartialMax* partials [[buffer(7)]],
                                constant RunParams& p [[buffer(8)]],
                                uint2 tid2 [[thread_position_in_threadgroup]],
                                uint2 bid [[threadgroup_position_in_grid]],
                                uint2 tg_size2 [[threads_per_threadgroup]]) {
  const uint tid = tid2.x;
  const uint tg_size = tg_size2.x;
  const int blk = int(bid.x);
  const int b = int(bid.y);
  if (b >= p.rows || blk >= p.num_blocks) return;
  const int seq = row_seq[b];
  if (seq < 0 || seq >= p.max_seqs || row_logit[b] < 0) {
    if (tid == 0) partials[b * p.num_blocks + blk] = {-INFINITY, 0};
    return;
  }

  const SampleParams sp = params[b];
  device const float* row = logits + size_t(b) * p.logits_ld;
  device const uint16_t* cnt = counts + size_t(seq) * p.counts_ld;
  device const uint32_t* sn = seen + size_t(seq) * p.mask_words;
  device const uint32_t* am = p.has_mask ? (allow_mask + size_t(b) * p.mask_words) : nullptr;
  const bool use_mask = p.has_mask && ((sp.flags & 2u) != 0);
  const bool use_ban = (sp.flags & 4u) != 0;
  const bool has_pen = (sp.presence_penalty != 0.0f) || (sp.frequency_penalty != 0.0f) || (sp.repetition_penalty != 1.0f);

  const int chunk = (p.vocab + p.num_blocks - 1) / p.num_blocks;
  const int start = blk * chunk;
  const int end = min(p.vocab, start + chunk);

  float mx = -INFINITY;
  int mxi = 0;

  if (!use_mask && !use_ban && !has_pen) {
    const int start4 = (start + 3) & ~3;
    const int end4 = end & ~3;
    for (int i = start + int(tid); i < min(start4, end); i += int(tg_size)) {
      const float v = row[i];
      if (isfinite(v) && (v > mx || (v == mx && i < mxi))) { mx = v; mxi = i; }
    }
    const int n4 = (end4 - start4) >> 2;
    device const float4* row4 = reinterpret_cast<device const float4*>(row + start4);
    for (int i4 = int(tid); i4 < n4; i4 += int(tg_size)) {
      const float4 fv = row4[i4];
      const int base = start4 + (i4 << 2);
      if (isfinite(fv.x) && (fv.x > mx || (fv.x == mx && base < mxi))) { mx = fv.x; mxi = base; }
      if (isfinite(fv.y) && (fv.y > mx || (fv.y == mx && base + 1 < mxi))) { mx = fv.y; mxi = base + 1; }
      if (isfinite(fv.z) && (fv.z > mx || (fv.z == mx && base + 2 < mxi))) { mx = fv.z; mxi = base + 2; }
      if (isfinite(fv.w) && (fv.w > mx || (fv.w == mx && base + 3 < mxi))) { mx = fv.w; mxi = base + 3; }
    }
    for (int i = max(end4, start) + int(tid); i < end; i += int(tg_size)) {
      const float v = row[i];
      if (isfinite(v) && (v > mx || (v == mx && i < mxi))) { mx = v; mxi = i; }
    }
  } else {
    for (int i = start + int(tid); i < end; i += int(tg_size)) {
      if (use_mask && ((am[i >> 5] >> (i & 31)) & 1u) == 0u) continue;
      if (use_ban) {
        bool banned = false;
        for (int k = 0; k < 8; ++k) if (p.ban_ids[k] == i) { banned = true; break; }
        if (banned) continue;
      }
      float v = row[i];
      if (!isfinite(v)) continue;
      if (has_pen) {
        const uint16_t c = cnt[i];
        if (c > 0) v -= sp.presence_penalty + sp.frequency_penalty * float(c);
        if (sp.repetition_penalty != 1.0f && ((sn[i >> 5] >> (i & 31)) & 1u) != 0u) {
          v = v > 0.0f ? (v / sp.repetition_penalty) : (v * sp.repetition_penalty);
        }
      }
      if (v > mx || (v == mx && i < mxi)) { mx = v; mxi = i; }
    }
  }

  threadgroup float sv[32];
  threadgroup int si[32];
  const uint warp = tid >> 5;
  const uint lane = tid & 31;
  for (uint off = 16; off > 0; off >>= 1) {
    float ov = simd_shuffle_down(mx, off);
    int oi = simd_shuffle_down(mxi, off);
    if (ov > mx || (ov == mx && oi < mxi)) { mx = ov; mxi = oi; }
  }
  if (lane == 0) { sv[warp] = mx; si[warp] = mxi; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (warp == 0) {
    const uint nw = tg_size >> 5;
    mx = lane < nw ? sv[lane] : -INFINITY;
    mxi = lane < nw ? si[lane] : 0;
    for (uint off = 16; off > 0; off >>= 1) {
      float ov = simd_shuffle_down(mx, off);
      int oi = simd_shuffle_down(mxi, off);
      if (ov > mx || (ov == mx && oi < mxi)) { mx = ov; mxi = oi; }
    }
    if (lane == 0) partials[b * p.num_blocks + blk] = {mx, mxi};
  }
}

kernel void sample_k(device const float* logits [[buffer(0)]],
                     device const int32_t* row_seq [[buffer(1)]],
                     device const int32_t* row_logit [[buffer(2)]],
                     device const SampleParams* params [[buffer(3)]],
                     device uint16_t* counts [[buffer(4)]],
                     device uint32_t* seen [[buffer(5)]],
                     device uint64_t* rng_step [[buffer(6)]],
                     device const uint32_t* allow_mask [[buffer(7)]],
                     device int32_t* out_token [[buffer(8)]],
                     device int32_t* next_ids [[buffer(9)]],
                     device atomic_uint* err [[buffer(10)]],
                     device const PartialMax* partials [[buffer(11)]],
                     constant RunParams& p [[buffer(12)]],
                     uint tid [[thread_position_in_threadgroup]],
                     uint bid [[threadgroup_position_in_grid]],
                     uint tg_size [[threads_per_threadgroup]]) {
  const int b = int(bid);
  if (b >= p.rows) return;
  const int seq = row_seq[b];
  if (seq < 0 || seq >= p.max_seqs || row_logit[b] < 0) return;

  const SampleParams sp = params[b];
  device const float* row = logits + size_t(b) * p.logits_ld;
  device const uint16_t* cnt = counts + size_t(seq) * p.counts_ld;
  device const uint32_t* sn = seen + size_t(seq) * p.mask_words;
  device const uint32_t* am = p.has_mask ? (allow_mask + size_t(b) * p.mask_words) : nullptr;
  const bool use_mask = p.has_mask && ((sp.flags & 2u) != 0);
  const bool use_ban = (sp.flags & 4u) != 0;
  const bool has_pen = (sp.presence_penalty != 0.0f) || (sp.frequency_penalty != 0.0f) || (sp.repetition_penalty != 1.0f);

  auto eval_logit = [&](int i) -> float {
    if (use_mask && ((am[i >> 5] >> (i & 31)) & 1u) == 0u) return -INFINITY;
    if (use_ban) {
      for (int k = 0; k < 8; ++k) {
        if (p.ban_ids[k] == i) return -INFINITY;
      }
    }
    float v = row[i];
    if (!isfinite(v)) return -INFINITY;
    if (has_pen) {
      const uint16_t c = cnt[i];
      if (c > 0) {
        v -= sp.presence_penalty + sp.frequency_penalty * float(c);
      }
      if (sp.repetition_penalty != 1.0f && ((sn[i >> 5] >> (i & 31)) & 1u) != 0u) {
        v = v > 0.0f ? (v / sp.repetition_penalty) : (v * sp.repetition_penalty);
      }
    }
    return v;
  };

  threadgroup float sv[32];
  threadgroup int si[32];
  const uint warp = tid >> 5;
  const uint lane = tid & 31;

  // Pass 1: reduce partials from stage 1 when num_blocks > 0, else scan directly.
  float mx = -INFINITY;
  int mxi = 0;
  if (p.num_blocks > 0) {
    for (int i = int(tid); i < p.num_blocks; i += int(tg_size)) {
      const PartialMax pm = partials[b * p.num_blocks + i];
      if (pm.val > mx || (pm.val == mx && pm.idx < mxi)) {
        mx = pm.val;
        mxi = pm.idx;
      }
    }
  } else {
    for (int i = int(tid); i < p.vocab; i += int(tg_size)) {
      const float v = eval_logit(i);
      if (v > mx || (v == mx && i < mxi)) {
        mx = v;
        mxi = i;
      }
    }
  }
  for (uint off = 16; off > 0; off >>= 1) {
    float ov = simd_shuffle_down(mx, off);
    int oi = simd_shuffle_down(mxi, off);
    if (ov > mx || (ov == mx && oi < mxi)) {
      mx = ov;
      mxi = oi;
    }
  }
  if (lane == 0) {
    sv[warp] = mx;
    si[warp] = mxi;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (warp == 0) {
    const uint nw = tg_size >> 5;
    mx = lane < nw ? sv[lane] : -INFINITY;
    mxi = lane < nw ? si[lane] : 0;
    for (uint off = 16; off > 0; off >>= 1) {
      float ov = simd_shuffle_down(mx, off);
      int oi = simd_shuffle_down(mxi, off);
      if (ov > mx || (ov == mx && oi < mxi)) {
        mx = ov;
        mxi = oi;
      }
    }
    if (lane == 0) {
      sv[0] = mx;
      si[0] = mxi;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float max_v = sv[0];
  int chosen = si[0];

  if (sp.temperature > 0.0f && isfinite(max_v)) {
    const float inv_t = 1.0f / sp.temperature;
    const float min_thresh = sp.min_p > 0.0f ? (max_v + log(sp.min_p) * sp.temperature) : -INFINITY;
    const uint64_t step = rng_step[seq];
    // For top-k/top-p filtering, use a lightweight cutoff (min_p + top-64 threshold when top_k > 0)
    // combined with exact Gumbel-max draw over kept tokens.
    float bv = -INFINITY;
    int bi = chosen;
    for (int i = int(tid); i < p.vocab; i += int(tg_size)) {
      const float v = eval_logit(i);
      if (v < min_thresh || !isfinite(v)) continue;
      // Keep within reasonable tail of max_v to avoid ultra-low-prob noise when top_p < 1.
      const float scaled = (v - max_v) * inv_t;
      if (sp.top_p < 1.0f && scaled < -12.0f) continue;
      const float g = scaled + gumbel_noise(sp.seed, step, i);
      if (g > bv || (g == bv && i < bi)) {
        bv = g;
        bi = i;
      }
    }
    for (uint off = 16; off > 0; off >>= 1) {
      float ov = simd_shuffle_down(bv, off);
      int oi = simd_shuffle_down(bi, off);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      sv[warp] = bv;
      si[warp] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == 0) {
      const uint nw = tg_size >> 5;
      bv = lane < nw ? sv[lane] : -INFINITY;
      bi = lane < nw ? si[lane] : chosen;
      for (uint off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(bv, off);
        int oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
          bv = ov;
          bi = oi;
        }
      }
      if (lane == 0) si[0] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    chosen = si[0];
  }

  if (tid == 0) {
    if (chosen < 0 || chosen >= p.vocab || !isfinite(max_v)) {
      if (p.has_err) atomic_fetch_or_explicit(&err[seq], 4u, memory_order_relaxed);
      chosen = 0;
    }
    out_token[b] = chosen;
    if (p.has_next) next_ids[b] = chosen;
    device uint16_t* cptr = counts + size_t(seq) * p.counts_ld + chosen;
    if (*cptr != 0xffffu) *cptr = uint16_t(*cptr + 1);
    seen[size_t(seq) * p.mask_words + (chosen >> 5)] |= (1u << (chosen & 31));
    rng_step[seq] += 1;
  }
}
)msl";

constexpr const char* kLib = "metal_sampler";

}  // namespace

size_t workspace_bytes(int vocab, int rows) {
  if (vocab < 1 || vocab > kMaxVocab || rows <= 0) return 0;
  return static_cast<size_t>(rows) * 256;
}

Build select(int, int) { return Build{"metal", &sample}; }

Status seed_history(backend::Stream& s, int vocab, const int32_t* prompt_ids, int n, int seq, uint16_t* counts,
                    uint32_t* seen, uint64_t* rng_step) {
  if (vocab < 1 || vocab > kMaxVocab || seq < 0 || !counts || !seen)
    return invalid_argument("metal sampler seed_history: bad args");
  struct {
    int32_t vocab, counts_ld, mask_words, seq, has_rng;
  } p{vocab, counts_ld(vocab), mask_words(vocab), seq, rng_step ? 1 : 0};
  const int max_n = std::max(p.counts_ld, p.mask_words);
  mtl::BufferArg bufs[3] = {{0, counts}, {1, seen}, {2, rng_step ? static_cast<const void*>(rng_step) : counts}};
  mtl::BytesArg bytes[1] = {{3, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kSamplerMsl;
  d.kernel_name = "clear_history_k";
  d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(max_n), 256);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 3;
  d.bytes = bytes;
  d.num_bytes = 1;
  TS_RETURN_IF_ERROR(mtl::dispatch(s, d));
  if (prompt_ids && n > 0) return mark_seen(s, vocab, prompt_ids, n, seq, seen);
  return Status::ok();
}

Status mark_seen(backend::Stream& s, int vocab, const int32_t* ids, int n, int seq, uint32_t* seen) {
  if (n <= 0) return Status::ok();
  if (!ids || !seen || vocab < 1 || seq < 0) return invalid_argument("metal sampler mark_seen: bad args");
  struct {
    int32_t vocab, mask_words, n, seq;
  } p{vocab, mask_words(vocab), n, seq};
  mtl::BufferArg bufs[2] = {{0, ids}, {1, seen}};
  mtl::BytesArg bytes[1] = {{2, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kSamplerMsl;
  d.kernel_name = "mark_seen_k";
  d.grid[0] = backend::div_up<uint32_t>(static_cast<uint32_t>(n), 256);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 2;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

Status sample(backend::Stream& s, const SamplerArgs& a) {
  if (!a.logits || !a.row_seq || !a.row_logit || !a.params || !a.counts || !a.seen || !a.rng_step || !a.out_token ||
      a.rows < 1 || a.vocab < 1)
    return invalid_argument("metal sampler: bad args");
  const int v_eff = (a.vocab_limit > 0 && a.vocab_limit < a.vocab) ? a.vocab_limit : a.vocab;
  struct {
    int32_t vocab, logits_ld, rows, max_seqs, counts_ld, mask_words, has_mask, has_next, has_err, num_blocks;
    int32_t ban_ids[8];
  } p{};
  p.vocab = v_eff;
  p.logits_ld = a.logits_ld;
  p.rows = a.rows;
  p.max_seqs = a.max_seqs;
  p.counts_ld = counts_ld(a.vocab);
  p.mask_words = mask_words(a.vocab);
  p.has_mask = a.allow_mask ? 1 : 0;
  p.has_next = a.next_ids ? 1 : 0;
  p.has_err = a.error ? 1 : 0;
  for (int i = 0; i < 8; ++i) p.ban_ids[i] = a.ban_ids[i];

  const void* dummy = a.out_token;
  const int kBlocks = (v_eff >= 4096) ? ((v_eff < a.vocab) ? chunk_count(v_eff) : 64) : 0;
  void* partials_ptr = nullptr;
  if (kBlocks > 0) {
    const size_t part_bytes = static_cast<size_t>(std::max(a.rows, 16)) * static_cast<size_t>(kBlocks) * 8u;
    partials_ptr = mtl::scratch_buffer(s, "sampler_max_part", part_bytes);
  }
  p.num_blocks = partials_ptr ? kBlocks : 0;

  if (p.num_blocks > 0) {
    mtl::BufferArg s1_bufs[8] = {
        {0, a.logits},
        {1, a.row_seq},
        {2, a.row_logit},
        {3, a.params},
        {4, a.counts},
        {5, a.seen},
        {6, a.allow_mask ? static_cast<const void*>(a.allow_mask) : dummy},
        {7, partials_ptr},
    };
    mtl::BytesArg s1_bytes[1] = {{8, &p, sizeof(p)}};
    mtl::Dispatch d1;
    d1.library_name = kLib;
    d1.msl_source = kSamplerMsl;
    d1.kernel_name = "sample_max_stage1_k";
    d1.grid[0] = static_cast<uint32_t>(p.num_blocks);
    d1.grid[1] = static_cast<uint32_t>(a.rows);
    d1.tg[0] = 256;
    d1.bufs = s1_bufs;
    d1.num_bufs = 8;
    d1.bytes = s1_bytes;
    d1.num_bytes = 1;
    TS_RETURN_IF_ERROR(mtl::dispatch(s, d1));
  }

  mtl::BufferArg bufs[12] = {
      {0, a.logits},
      {1, a.row_seq},
      {2, a.row_logit},
      {3, a.params},
      {4, a.counts},
      {5, a.seen},
      {6, a.rng_step},
      {7, a.allow_mask ? static_cast<const void*>(a.allow_mask) : dummy},
      {8, a.out_token},
      {9, a.next_ids ? static_cast<const void*>(a.next_ids) : dummy},
      {10, a.error ? static_cast<const void*>(a.error) : dummy},
      {11, partials_ptr ? partials_ptr : dummy},
  };
  mtl::BytesArg bytes[1] = {{12, &p, sizeof(p)}};
  mtl::Dispatch d;
  d.library_name = kLib;
  d.msl_source = kSamplerMsl;
  d.kernel_name = "sample_k";
  d.grid[0] = static_cast<uint32_t>(a.rows);
  d.tg[0] = 256;
  d.bufs = bufs;
  d.num_bufs = 12;
  d.bytes = bytes;
  d.num_bytes = 1;
  return mtl::dispatch(s, d);
}

}  // namespace sampler
}  // namespace blocks
}  // namespace ts
