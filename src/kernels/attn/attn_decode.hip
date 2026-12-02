// Decode attention (every live batch row has one new token): one workgroup per (batch row, kv head,
// key split). Each workgroup first does the token's post-projection work for its kv head (k/v conv,
// key clip, value RMS, the clips of its 3 query heads and their relative states); the workgroup whose
// split holds the new position also writes the new K/V into the cache and the conv frames. Then it
// attends over its keys for the 3 query heads of the GQA group.
//
// Numerics: scores are rounded exactly as the reference does (bf16 dot, bf16 scale, bf16 bias add). The
// softmax is the split form: per split the max M_s, the sum L_s of exp(s - M_s) and O_s = sum exp(s -
// M_s) v in FP32; the sink joins in the final merge. The weights are not rounded to bf16 before the
// value product (the reference does), so the result is slightly more accurate than the reference.
#include "backend/device_compat.h"
#include "kernels/attn/attn_device.h"

namespace ts {
namespace kernels {
namespace attn {
namespace {

using namespace ::ts::model;
using namespace dev;
using detail::Params;

constexpr int kThreads = 512;
constexpr int kWarps = kThreads / 32;
constexpr int kMaxBlocks = kDecodeMaxChunk / 16 + 1;  // cache blocks a split can touch

// Sum over 16 lanes (lanes 0..15 and 16..31 separately); all 32 lanes must call it.
TS_DEVICE float half_warp_sum(float v) {
  v += ts_shfl_xor(v, 8);
  v += ts_shfl_xor(v, 4);
  v += ts_shfl_xor(v, 2);
  v += ts_shfl_xor(v, 1);
  return v;
}

// Load 64 head dims of one key (half hf = 0 or 1) decoded to FP16.
template <KvDType D>
TS_DEVICE void load_key_half(const uint8_t* kslot, int hf, half8_t kh[8]) {
#pragma unroll
  for (int j = 0; j < 8; ++j) kh[j] = decode_8_from_slot<D, false>(kslot, hf * 8 + j);
}
// The 3 raw dots of one key half against the 3 queries (lane-local partial sums).
TS_DEVICE void dot_key_half(const half8_t kh[8], const _Float16 (*q)[kHeadDim], int hf, float acc[3]) {
#pragma unroll
  for (int j = 0; j < 8; ++j) {
#pragma unroll
    for (int h = 0; h < 3; ++h) {
      half8_t qh;
      __builtin_memcpy(&qh, &q[h][hf * 64 + j * 8], 16);
#pragma unroll
      for (int e = 0; e < 4; ++e)
        acc[h] = __builtin_amdgcn_fdot2(half2_t{qh[2 * e], qh[2 * e + 1]}, half2_t{kh[j][2 * e], kh[j][2 * e + 1]},
                                        acc[h], false);
    }
  }
}

template <SlotFmt F>
TS_DEVICE void encode_lane_to_slot(float val, int ci, float gmax, uint8_t* slot) {
  if constexpr (F == SlotFmt::kF16) {
    reinterpret_cast<uint16_t*>(slot)[ci] = to_f16(val);
  } else if constexpr (F == SlotFmt::kFp8) {
    slot[ci] = static_cast<uint8_t>(f32_to_e4m3(val));
  } else if constexpr (F == SlotFmt::kInt8) {
    const float sc = gmax / 127.0f;
    const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
    int q = static_cast<int>(__builtin_rintf(val * inv));
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    slot[ci] = static_cast<uint8_t>(static_cast<int8_t>(q));
    if (ci == 0) *reinterpret_cast<float*>(slot + 128) = sc;
  } else if constexpr (F == SlotFmt::kInt4) {
    const float smx = half_warp_max_f(fabsf(val));
    const uint32_t b = kv_e5m3_encode(smx / 7.0f);
    const float sc = kv_e5m3_decode(b);
    const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
    int q = static_cast<int>(__builtin_rintf(val * inv));
    if (q > 7) q = 7;
    if (q < -7) q = -7;
    const uint32_t nib = static_cast<uint32_t>(q) & 15u;
    const uint32_t other = ts_shfl_xor(nib, 1);
    if ((ci & 1) == 0) slot[ci >> 1] = static_cast<uint8_t>(nib | (other << 4));
    if ((ci & 15) == 0) slot[64 + (ci >> 4)] = static_cast<uint8_t>(b);
  } else {  // kNvfp4
    const float gs = gmax > 0.0f ? (gmax / 2688.0f) : 0.0f;
    const float inv_gs = gs > 0.0f ? (1.0f / gs) : 0.0f;
    const float smx = half_warp_max_f(fabsf(val));
    const uint32_t b = kv_e4m3_scale_encode((smx * inv_gs) / 6.0f);
    const float sc = kv_e4m3_scale_decode(b) * gs;
    const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
    const uint32_t nib = kv_e2m1_encode(val * inv);
    const uint32_t other = ts_shfl_xor(nib, 1);
    if ((ci & 1) == 0) slot[ci >> 1] = static_cast<uint8_t>(nib | (other << 4));
    if ((ci & 15) == 0) slot[64 + (ci >> 4)] = static_cast<uint8_t>(b);
    if (ci == 0) *reinterpret_cast<float*>(slot + 72) = gs;
  }
}

// Score procedure of the reference for one raw dot: bf16 dot, bf16 scale, bf16 bias add.
TS_DEVICE float finish_score(float raw, float bias_sum, bool has_bias) {
  float x = bf(raw);
  x = bf(x * kAttnScale);
  if (has_bias) x = bf(x + bf(bias_sum));
  return x;
}

template <KvDType D>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) decode_kernel(Params p) {
  __shared__ float wo_lds[kWarps][3][kHeadDim];  // per-wave value sums
  __shared__ float wm_lds[kWarps][3], wl_lds[kWarps][3];
  __shared__ __attribute__((aligned(16))) _Float16 q_lds[3][kHeadDim];  // clipped queries
  __shared__ __attribute__((aligned(16))) uint8_t knew_slot[256];       // encoded new key slot
  __shared__ __attribute__((aligned(16))) uint8_t vnew_slot[256];       // encoded new value slot
  __shared__ float rel_lds[3][kRelDim];
  __shared__ float sink_lds[3];
  __shared__ float red_a[kWarps], red_b[kWarps];
  __shared__ int blk_id[kMaxBlocks];

  const int b = static_cast<int>(blockIdx.x), g = static_cast<int>(blockIdx.y), s = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;

  const int seq = p.row_seq[b];
  const int n = p.row_npast[b];
  const int t = p.row_tok0[b];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int pos = n;
  const int lo = p.global ? 0 : max(0, pos - (kWindow - 1));
  const int S = pos - lo + 1;
  const int nsr = (S + p.chunk - 1) / p.chunk;
  if (nsr > p.nsplit) {  // the row is longer than the graph's max_kv_len bucket
    if (g == 0 && s == 0 && tid == 0) set_error(p, seq, kErrPastCap);
    return;
  }
  if (s >= nsr) return;
  // The cap check is resolved at the first barrier, so the loads below need not wait for it.
  const int cap = p.cap[seq];
  const int kb = lo + s * p.chunk;
  const int ke = min(kb + p.chunk, pos + 1);
  const bool last = s == nsr - 1;
  const uint16_t* row = p.proj + static_cast<size_t>(t) * kProjLd;
  const float tau = p.global ? log_tau(pos) : 1.0f;
  const int blk0 = kb >> 4, blk1 = (ke - 1) >> 4;

  // Block ids of the split (looked up once, in parallel with the post-projection loads below).
  for (int i = tid; i <= blk1 - blk0; i += kThreads) {
    const int bp = (blk0 + i) * 16;
    int id = -1;
    if (bp < pos) id = kv_block(p, seq, bp);  // a block holding only the new position needs no lookup
    blk_id[i] = id;
  }

  // ---- post-projection work for kv head g ---------------------------------------------------------
  // tid < 256: k (tid < 128) / v conv channel; tid < 384: query element of head 3g + tid / 128.
  const bool is_v = tid >= kHeadDim;
  const int ci = tid & (kHeadDim - 1);
  const int c = g * kHeadDim + ci;
  const float kvx = tid < 2 * kHeadDim ? conv_output(p, seq, t, pos, n, is_v, c) : 0.0f;
  const int hq = 3 * g + (tid >> 7);
  const float u0 = tid < 3 * kHeadDim ? bf16f(row[kProjQ + hq * kHeadDim + ci]) * p.q_scale[hq * kHeadDim + ci] : 0.0f;
  {
    const float a = ts_warp_sum(kvx * kvx);
    const float bq = ts_warp_sum(u0 * u0);
    if (lane == 0) {
      red_a[warp] = a;
      red_b[warp] = bq;
    }
  }
  // relative states: tid < 48 (warps 0 and 1; lanes 16..31 of warp 1 carry zeros)
  float ru = 0.0f;
  if (tid < 3 * kRelDim) {
    const int hr = 3 * g + (tid >> 4);
    ru = bf16f(row[kProjRel + hr * kRelDim + (tid & 15)]) * p.rel_scale[hr * kRelDim + (tid & 15)];
  }
  if (warp < 2) {
    const float rs = half_warp_sum(ru * ru);
    if (tid < 3 * kRelDim) {
      const float f = fminf(kRelClip / (sqrtf(rs) + kClipEps), 1.0f);
      float r = bf(ru * f);
      if (p.global) r = bf(r * tau);
      rel_lds[tid >> 4][tid & 15] = r;
    }
  }
  if (tid < 3) sink_lds[tid] = bf16f(row[kProjSink + 3 * g + tid]);
  ts_barrier();
  if (pos < 0 || pos >= cap) {  // uniform across the workgroup: nothing is written
    if (g == 0 && s == 0 && tid == 0) set_error(p, seq, kErrPastCap);
    return;
  }
  float val = 0.0f;
  if (tid < 2 * kHeadDim) {
    const int w0 = is_v ? 4 : 0;
    const float ss = (red_a[w0] + red_a[w0 + 1]) + (red_a[w0 + 2] + red_a[w0 + 3]);
    if (!is_v) {
      const float f = fminf(kQkClip / (sqrtf(ss) + kClipEps), 1.0f);
      val = bf(kvx * f);
      if constexpr (D == KvDType::kTurbo4) val = fwht32_lane(val, ci);
    } else {
      const float r = 1.0f / sqrtf(ss / static_cast<float>(kHeadDim) + kRmsEps);
      val = bf(kvx * r);
    }
    if (last) {
      // conv input of this position (frame pos % kConvFrames differs from the frames read above)
      conv_ptr(p, seq, pos & (kConvFrames - 1))[(is_v ? kConvOffV : kConvOffK) + c] = row[(is_v ? kProjV : kProjK) + c];
    }
  }
  constexpr bool kNeedGMax = (slot_fmt<D, false>() == SlotFmt::kInt8 || slot_fmt<D, false>() == SlotFmt::kNvfp4 ||
                              slot_fmt<D, true>() == SlotFmt::kInt8 || slot_fmt<D, true>() == SlotFmt::kNvfp4);
  if constexpr (kNeedGMax) {
    ts_barrier();
    if (tid < 2 * kHeadDim) {
      const float wm = warp_max_f(fabsf(val));
      if (lane == 0) red_a[warp] = wm;
    }
    ts_barrier();
  }
  if (tid < 2 * kHeadDim) {
    float gmax = 0.0f;
    if constexpr (kNeedGMax) {
      const int w0 = is_v ? 4 : 0;
      gmax = fmaxf(fmaxf(red_a[w0], red_a[w0 + 1]), fmaxf(red_a[w0 + 2], red_a[w0 + 3]));
    }
    if (!is_v) encode_lane_to_slot<slot_fmt<D, false>()>(val, ci, gmax, knew_slot);
    else encode_lane_to_slot<slot_fmt<D, true>()>(val, ci, gmax, vnew_slot);
  }
  if (tid < 3 * kHeadDim) {
    const int wq = 4 * (tid >> 7);
    const float qs = (red_b[wq] + red_b[wq + 1]) + (red_b[wq + 2] + red_b[wq + 3]);
    float q = bf(u0 * fminf(kQkClip / (sqrtf(qs) + kClipEps), 1.0f));
    if (p.global) q = bf(q * tau);
    if constexpr (D == KvDType::kTurbo4) q = fwht32_lane(q, ci);
    q_lds[tid >> 7][ci] = static_cast<_Float16>(q);
  }
  ts_barrier();
  if (last) {
    const int id = kv_block(p, seq, pos);
    if (id < 0) {
      if (tid == 0) set_error(p, seq, kErrKvBlockMissing);
    } else {
      uint8_t* blk = kv_block_ptr<D>(p, id);
      constexpr int k_chunks = static_cast<int>(kv_k_slot_bytes(D) >> 4);
      constexpr int v_chunks = static_cast<int>(kv_v_slot_bytes(D) >> 4);
      if (tid < k_chunks) {
        *reinterpret_cast<u32x4_t*>(blk + kv_k_slot_offset(D, g, pos & 15) + static_cast<size_t>(tid) * 16) =
            *reinterpret_cast<const u32x4_t*>(knew_slot + static_cast<size_t>(tid) * 16);
      }
      if (tid < v_chunks) {
        *reinterpret_cast<u32x4_t*>(blk + kv_v_slot_offset(D, g, pos & 15) + static_cast<size_t>(tid) * 16) =
            *reinterpret_cast<const u32x4_t*>(vnew_slot + static_cast<size_t>(tid) * 16);
      }
    }
  }

  // ---- one pass over the split: each warp takes 16-key blocks blk0 + warp, + 16, ... ----------------
  // Keys: lane l holds key l / 2, dims 64 (l & 1) .. +63 (and the matching 8 profile values).
  // Values: lane l holds dims 8 (l % 16) .. +7 of keys 2 i + l / 16.
  // Each warp keeps an online softmax (max m, sum l, o) per head; the warps merge at the end.
  const int kk = lane >> 1, hf = lane & 1;
  const int dc = lane & 15, kp = lane >> 4;
  float relh[3][8];
#pragma unroll
  for (int h = 0; h < 3; ++h)
#pragma unroll
    for (int i = 0; i < 8; ++i) relh[h][i] = rel_lds[h][hf * 8 + i];
  float m[3] = {-INFINITY, -INFINITY, -INFINITY}, l[3] = {0.0f, 0.0f, 0.0f};
  float o[3][8];
#pragma unroll
  for (int h = 0; h < 3; ++h)
#pragma unroll
    for (int e = 0; e < 8; ++e) o[h][e] = 0.0f;

  for (int blk = blk0 + warp; blk <= blk1; blk += kWarps) {
    const int id = blk_id[blk - blk0];
    const uint8_t* base = id >= 0 ? kv_block_ptr<D>(p, id) : nullptr;
    if (!base && blk * 16 < pos && lane == 0) set_error(p, seq, kErrKvBlockMissing);
    // -- issue every load of the block
    const int kpos = blk * 16 + kk;
    const bool kvalid = kpos >= kb && kpos < ke && (kpos == pos || base);
    const int delta = pos - kpos;
    const bool hb = kvalid && delta < kRelExtent;
    half8_t kh[8];
    u32x4_t rr = u32x4_t{0u, 0u, 0u, 0u};
    if (kvalid) {
      const uint8_t* kslot = (kpos == pos) ? knew_slot : (base + kv_k_slot_offset(D, g, kk));
      load_key_half<D>(kslot, hf, kh);
    }
    if (hb) rr = reinterpret_cast<const u32x4_t*>(p.rel_table + delta * kRelDim)[hf];
    half8_t vh[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int vp = blk * 16 + 2 * i + kp;
      vh[i] = __builtin_bit_cast(half8_t, u32x4_t{0u, 0u, 0u, 0u});
      if (vp >= kb && vp < ke) {
        const uint8_t* vslot = (vp == pos) ? vnew_slot : (base ? (base + kv_v_slot_offset(D, g, 2 * i + kp)) : nullptr);
        if (vslot) vh[i] = decode_8_from_slot<D, true>(vslot, dc);
      }
    }
    // -- scores of the block's keys (both lanes of a key end with the same values)
    float dot[3] = {0.0f, 0.0f, 0.0f}, bsum[3] = {0.0f, 0.0f, 0.0f};
    if (kvalid) dot_key_half(kh, q_lds, hf, dot);
    {
      const float rt[8] = {__uint_as_float(rr.x << 16), __uint_as_float(rr.x & 0xffff0000u),
                           __uint_as_float(rr.y << 16), __uint_as_float(rr.y & 0xffff0000u),
                           __uint_as_float(rr.z << 16), __uint_as_float(rr.z & 0xffff0000u),
                           __uint_as_float(rr.w << 16), __uint_as_float(rr.w & 0xffff0000u)};
#pragma unroll
      for (int h = 0; h < 3; ++h)
#pragma unroll
        for (int i = 0; i < 8; ++i) bsum[h] += relh[h][i] * rt[i];
    }
    float x[3];
#pragma unroll
    for (int h = 0; h < 3; ++h) {
      // the profile dot of the reference is one sum over the 16 values: add the two halves first
      // in order (low half + high half), as a 16-term sum split in two
      const float other_dot = ts_shfl_xor(dot[h], 1);
      const float other_b = ts_shfl_xor(bsum[h], 1);
      const float d = hf ? other_dot + dot[h] : dot[h] + other_dot;
      const float bs = hf ? other_b + bsum[h] : bsum[h] + other_b;
      x[h] = kvalid ? finish_score(d, bs, hb) : -INFINITY;
    }
    // -- online softmax update (per warp, per head)
    float pw[3];
#pragma unroll
    for (int h = 0; h < 3; ++h) {
      float bm = x[h];
      bm = fmaxf(bm, ts_shfl_xor(bm, 2));
      bm = fmaxf(bm, ts_shfl_xor(bm, 4));
      bm = fmaxf(bm, ts_shfl_xor(bm, 8));
      bm = fmaxf(bm, ts_shfl_xor(bm, 16));
      const float mn = fmaxf(m[h], bm);
      const float alpha = (m[h] == -INFINITY) ? 0.0f : __expf(m[h] - mn);
      m[h] = mn;
      pw[h] = (x[h] == -INFINITY) ? 0.0f : __expf(x[h] - mn);
      l[h] = l[h] * alpha + (hf == 0 ? pw[h] : 0.0f);
#pragma unroll
      for (int e = 0; e < 8; ++e) o[h][e] *= alpha;
    }
    // -- weights to the value layout, then o += w v
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int src = 2 * (2 * i + kp);
      float w[3];
#pragma unroll
      for (int h = 0; h < 3; ++h) w[h] = ts_shfl(pw[h], src);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float v = static_cast<float>(vh[i][e]);
#pragma unroll
        for (int h = 0; h < 3; ++h) o[h][e] += w[h] * v;
      }
    }
  }
  // ---- merge: lanes (keys 2i and 2i + 1 halves), then warps ------------------------------------------
#pragma unroll
  for (int h = 0; h < 3; ++h) {
#pragma unroll
    for (int e = 0; e < 8; ++e) o[h][e] += ts_shfl_xor(o[h][e], 16);
    l[h] = ts_warp_sum(l[h]);
  }
  if (kp == 0) {
#pragma unroll
    for (int h = 0; h < 3; ++h)
#pragma unroll
      for (int e = 0; e < 8; ++e) wo_lds[warp][h][dc * 8 + e] = o[h][e];
  }
  if (lane == 0) {
#pragma unroll
    for (int h = 0; h < 3; ++h) {
      wm_lds[warp][h] = m[h];
      wl_lds[warp][h] = l[h];
    }
  }
  ts_barrier();

  // ---- output: merged here (one split) or written as a partial ------------------------------------
  if (tid < 3 * kHeadDim) {
    const int hl = tid >> 7, d = tid & 127;
    float ms = -INFINITY;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) ms = fmaxf(ms, wm_lds[w][hl]);
    float acc = 0.0f, ls = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      const float mw = wm_lds[w][hl];
      const float sw = (mw == -INFINITY) ? 0.0f : __expf(mw - ms);
      acc += wo_lds[w][hl][d] * sw;
      ls += wl_lds[w][hl] * sw;
    }
    if (p.nsplit == 1) {
      const float sink = sink_lds[hl];
      const float mf = fmaxf(ms, sink);
      const float es = ms == -INFINITY ? 0.0f : __expf(ms - mf);
      const float lt = ls * es + __expf(sink - mf);
      const float ov = bf((acc * es) / lt);
      const int h = 3 * g + hl;
      const float gate = sigmoidf_(bf16f(row[kProjGate + h * kHeadDim + d]));
      p.attn_out[static_cast<size_t>(t) * kQDim + h * kHeadDim + d] = to_bf16(ov * gate);
    } else {
      float* part = p.part + ((static_cast<size_t>(b * kKvHeads + g) * p.nsplit + s) * 3 + hl) * kPartFloats;
      if (d == 0) {
        part[0] = ms;
        part[1] = ls;
      }
      part[4 + d] = acc;
    }
  }
}

// Merges the splits of one (batch row, query head) in split order, with the sink.
TS_GLOBAL void TS_LAUNCH_BOUNDS(kHeadDim) combine_kernel(Params p) {
  const int b = static_cast<int>(blockIdx.x), h = static_cast<int>(blockIdx.y), d = static_cast<int>(threadIdx.x);
  const int seq = p.row_seq[b];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int pos = p.row_npast[b];
  if (pos < 0 || pos >= p.cap[seq]) return;
  const int lo = p.global ? 0 : max(0, pos - (kWindow - 1));
  const int nsr = (pos - lo + 1 + p.chunk - 1) / p.chunk;
  if (nsr > p.nsplit) return;
  const int t = p.row_tok0[b];
  const uint16_t* row = p.proj + static_cast<size_t>(t) * kProjLd;
  const int g = h / kGqa, hl = h % kGqa;
  const float* part = p.part + (static_cast<size_t>(b * kKvHeads + g) * p.nsplit * 3 + hl) * kPartFloats;
  const size_t stride = 3 * kPartFloats;
  const float sink = bf16f(row[kProjSink + h]);
  float mf = sink;
  for (int s = 0; s < nsr; ++s) mf = fmaxf(mf, part[s * stride]);
  float l = __expf(sink - mf), acc = 0.0f;
  for (int s = 0; s < nsr; ++s) {
    const float ms = part[s * stride];
    const float es = ms == -INFINITY ? 0.0f : __expf(ms - mf);
    l += part[s * stride + 1] * es;
    acc += part[s * stride + 4 + d] * es;
  }
  const float ov = bf(acc / l);
  const float gate = sigmoidf_(bf16f(row[kProjGate + h * kHeadDim + d]));
  p.attn_out[static_cast<size_t>(t) * kQDim + h * kHeadDim + d] = to_bf16(ov * gate);
}

// Split-KV attention for small multi-token chunks (e.g. speculative verify): post_kernel already
// computed kv_new and clipped Q/rel in proj, so each token row t attends to cache (< n) + kv_new (n..pos).
template <KvDType D>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) verify_attend_kernel(Params p) {
  __shared__ float wo_lds[kWarps][3][kHeadDim];
  __shared__ float wm_lds[kWarps][3], wl_lds[kWarps][3];
  __shared__ __attribute__((aligned(16))) _Float16 q_lds[3][kHeadDim];
  __shared__ float rel_lds[3][kRelDim];
  __shared__ float sink_lds[3];
  __shared__ int blk_id[kMaxBlocks];

  const int t = static_cast<int>(blockIdx.x), g = static_cast<int>(blockIdx.y), s = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;

  const int b = p.tok_row[t];
  if (b < 0 || b >= p.rows) return;
  const int seq = p.row_seq[b];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int n = p.row_npast[b];
  const int t0 = p.row_tok0[b];
  const int pos = p.tok_pos[t];
  const int cap = p.cap[seq];
  if (pos < 0 || pos >= cap) {
    if (g == 0 && s == 0 && tid == 0) set_error(p, seq, kErrPastCap);
    return;
  }
  const int lo = p.global ? 0 : max(0, pos - (kWindow - 1));
  const int S = pos - lo + 1;
  const int nsr = (S + p.chunk - 1) / p.chunk;
  if (nsr > p.nsplit) {
    if (g == 0 && s == 0 && tid == 0) set_error(p, seq, kErrPastCap);
    return;
  }
  if (s >= nsr) return;
  const int kb = lo + s * p.chunk;
  const int ke = min(kb + p.chunk, pos + 1);
  const uint16_t* row = p.proj + static_cast<size_t>(t) * kProjLd;
  const int blk0 = kb >> 4, blk1 = (ke - 1) >> 4;

  for (int i = tid; i <= blk1 - blk0; i += kThreads) {
    const int bp = (blk0 + i) * 16;
    blk_id[i] = (bp < n) ? kv_block(p, seq, bp) : -1;
  }
  if (tid < 3 * kHeadDim) {
    const int hl = tid >> 7, ci = tid & 127;
    q_lds[hl][ci] = static_cast<_Float16>(bf16f(row[kProjQ + (3 * g + hl) * kHeadDim + ci]));
  }
  if (tid < 3 * kRelDim) {
    const int hl = tid >> 4, ri = tid & 15;
    rel_lds[hl][ri] = bf16f(row[kProjRel + (3 * g + hl) * kRelDim + ri]);
  }
  if (tid < 3) sink_lds[tid] = bf16f(row[kProjSink + 3 * g + tid]);
  ts_barrier();

  const int kk = lane >> 1, hf = lane & 1;
  const int dc = lane & 15, kp = lane >> 4;
  float relh[3][8];
#pragma unroll
  for (int h = 0; h < 3; ++h)
#pragma unroll
    for (int i = 0; i < 8; ++i) relh[h][i] = rel_lds[h][hf * 8 + i];
  float m[3] = {-INFINITY, -INFINITY, -INFINITY}, l[3] = {0.0f, 0.0f, 0.0f};
  float o[3][8];
#pragma unroll
  for (int h = 0; h < 3; ++h)
#pragma unroll
    for (int e = 0; e < 8; ++e) o[h][e] = 0.0f;

  for (int blk = blk0 + warp; blk <= blk1; blk += kWarps) {
    const int id = blk_id[blk - blk0];
    const uint8_t* base = id >= 0 ? kv_block_ptr<D>(p, id) : nullptr;
    if (!base && blk * 16 < n && lane == 0) set_error(p, seq, kErrKvBlockMissing);
    const int kpos = blk * 16 + kk;
    const bool kvalid = kpos >= kb && kpos < ke && (kpos >= n || base);
    const int delta = pos - kpos;
    const bool hb = kvalid && delta < kRelExtent;
    half8_t kh[8];
    u32x4_t rr = u32x4_t{0u, 0u, 0u, 0u};
    if (kvalid) {
      const uint8_t* kslot = (kpos >= n) ? kv_new_slot_ptr<D>(p, t0 + (kpos - n), 0, g)
                                         : (base + kv_k_slot_offset(D, g, kk));
      load_key_half<D>(kslot, hf, kh);
    }
    if (hb) rr = reinterpret_cast<const u32x4_t*>(p.rel_table + delta * kRelDim)[hf];
    half8_t vh[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int vp = blk * 16 + 2 * i + kp;
      vh[i] = __builtin_bit_cast(half8_t, u32x4_t{0u, 0u, 0u, 0u});
      if (vp >= kb && vp < ke) {
        const uint8_t* vslot = (vp >= n) ? kv_new_slot_ptr<D>(p, t0 + (vp - n), 1, g)
                                         : (base ? (base + kv_v_slot_offset(D, g, 2 * i + kp)) : nullptr);
        if (vslot) vh[i] = decode_8_from_slot<D, true>(vslot, dc);
      }
    }
    float dot[3] = {0.0f, 0.0f, 0.0f}, bsum[3] = {0.0f, 0.0f, 0.0f};
    if (kvalid) dot_key_half(kh, q_lds, hf, dot);
    {
      const float rt[8] = {__uint_as_float(rr.x << 16), __uint_as_float(rr.x & 0xffff0000u),
                           __uint_as_float(rr.y << 16), __uint_as_float(rr.y & 0xffff0000u),
                           __uint_as_float(rr.z << 16), __uint_as_float(rr.z & 0xffff0000u),
                           __uint_as_float(rr.w << 16), __uint_as_float(rr.w & 0xffff0000u)};
#pragma unroll
      for (int h = 0; h < 3; ++h)
#pragma unroll
        for (int i = 0; i < 8; ++i) bsum[h] += relh[h][i] * rt[i];
    }
    float x[3];
#pragma unroll
    for (int h = 0; h < 3; ++h) {
      const float other_dot = ts_shfl_xor(dot[h], 1);
      const float other_b = ts_shfl_xor(bsum[h], 1);
      const float d = hf ? other_dot + dot[h] : dot[h] + other_dot;
      const float bs = hf ? other_b + bsum[h] : bsum[h] + other_b;
      x[h] = kvalid ? finish_score(d, bs, hb) : -INFINITY;
    }
    float pw[3];
#pragma unroll
    for (int h = 0; h < 3; ++h) {
      float bm = x[h];
      bm = fmaxf(bm, ts_shfl_xor(bm, 2));
      bm = fmaxf(bm, ts_shfl_xor(bm, 4));
      bm = fmaxf(bm, ts_shfl_xor(bm, 8));
      bm = fmaxf(bm, ts_shfl_xor(bm, 16));
      const float mn = fmaxf(m[h], bm);
      const float alpha = (m[h] == -INFINITY) ? 0.0f : __expf(m[h] - mn);
      m[h] = mn;
      pw[h] = (x[h] == -INFINITY) ? 0.0f : __expf(x[h] - mn);
      l[h] = l[h] * alpha + (hf == 0 ? pw[h] : 0.0f);
#pragma unroll
      for (int e = 0; e < 8; ++e) o[h][e] *= alpha;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int src = 2 * (2 * i + kp);
      float w[3];
#pragma unroll
      for (int h = 0; h < 3; ++h) w[h] = ts_shfl(pw[h], src);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float v = static_cast<float>(vh[i][e]);
#pragma unroll
        for (int h = 0; h < 3; ++h) o[h][e] += w[h] * v;
      }
    }
  }
#pragma unroll
  for (int h = 0; h < 3; ++h) {
#pragma unroll
    for (int e = 0; e < 8; ++e) o[h][e] += ts_shfl_xor(o[h][e], 16);
    l[h] = ts_warp_sum(l[h]);
  }
  if (kp == 0) {
#pragma unroll
    for (int h = 0; h < 3; ++h)
#pragma unroll
      for (int e = 0; e < 8; ++e) wo_lds[warp][h][dc * 8 + e] = o[h][e];
  }
  if (lane == 0) {
#pragma unroll
    for (int h = 0; h < 3; ++h) {
      wm_lds[warp][h] = m[h];
      wl_lds[warp][h] = l[h];
    }
  }
  ts_barrier();

  if (tid < 3 * kHeadDim) {
    const int hl = tid >> 7, d = tid & 127;
    float ms = -INFINITY;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) ms = fmaxf(ms, wm_lds[w][hl]);
    float acc = 0.0f, ls = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      const float mw = wm_lds[w][hl];
      const float sw = (mw == -INFINITY) ? 0.0f : __expf(mw - ms);
      acc += wo_lds[w][hl][d] * sw;
      ls += wl_lds[w][hl] * sw;
    }
    if (p.nsplit == 1) {
      const float sink = sink_lds[hl];
      const float mf = fmaxf(ms, sink);
      const float es = ms == -INFINITY ? 0.0f : __expf(ms - mf);
      const float lt = ls * es + __expf(sink - mf);
      const float ov = bf((acc * es) / lt);
      const int h = 3 * g + hl;
      const float gate = sigmoidf_(bf16f(row[kProjGate + h * kHeadDim + d]));
      p.attn_out[static_cast<size_t>(t) * kQDim + h * kHeadDim + d] = to_bf16(ov * gate);
    } else {
      float* part = p.part + ((static_cast<size_t>(t * kKvHeads + g) * p.nsplit + s) * 3 + hl) * kPartFloats;
      if (d == 0) {
        part[0] = ms;
        part[1] = ls;
      }
      part[4 + d] = acc;
    }
  }
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(kHeadDim) verify_combine_kernel(Params p) {
  const int t = static_cast<int>(blockIdx.x), h = static_cast<int>(blockIdx.y), d = static_cast<int>(threadIdx.x);
  const int b = p.tok_row[t];
  if (b < 0 || b >= p.rows) return;
  const int seq = p.row_seq[b];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int pos = p.tok_pos[t];
  if (pos < 0 || pos >= p.cap[seq]) return;
  const int lo = p.global ? 0 : max(0, pos - (kWindow - 1));
  const int nsr = (pos - lo + 1 + p.chunk - 1) / p.chunk;
  if (nsr > p.nsplit) return;
  const uint16_t* row = p.proj + static_cast<size_t>(t) * kProjLd;
  const int g = h / kGqa, hl = h % kGqa;
  const float* part = p.part + (static_cast<size_t>(t * kKvHeads + g) * p.nsplit * 3 + hl) * kPartFloats;
  const size_t stride = 3 * kPartFloats;
  const float sink = bf16f(row[kProjSink + h]);
  float mf = sink;
  for (int s = 0; s < nsr; ++s) mf = fmaxf(mf, part[s * stride]);
  float l = __expf(sink - mf), acc = 0.0f;
  for (int s = 0; s < nsr; ++s) {
    const float ms = part[s * stride];
    const float es = ms == -INFINITY ? 0.0f : __expf(ms - mf);
    l += part[s * stride + 1] * es;
    acc += part[s * stride + 4 + d] * es;
  }
  const float ov = bf(acc / l);
  const float gate = sigmoidf_(bf16f(row[kProjGate + h * kHeadDim + d]));
  p.attn_out[static_cast<size_t>(t) * kQDim + h * kHeadDim + d] = to_bf16(ov * gate);
}

}  // namespace

namespace detail {

#define TS_DISPATCH_KV(DTYPE, FN, ...)                                          \
  switch (DTYPE) {                                                              \
    case KvDType::kF16: return TS_LAUNCH(FN<KvDType::kF16>, __VA_ARGS__);       \
    case KvDType::kFp8E4M3: return TS_LAUNCH(FN<KvDType::kFp8E4M3>, __VA_ARGS__); \
    case KvDType::kFp16Int8: return TS_LAUNCH(FN<KvDType::kFp16Int8>, __VA_ARGS__); \
    case KvDType::kInt8Pair: return TS_LAUNCH(FN<KvDType::kInt8Pair>, __VA_ARGS__); \
    case KvDType::kInt4: return TS_LAUNCH(FN<KvDType::kInt4>, __VA_ARGS__);     \
    case KvDType::kNvfp4: return TS_LAUNCH(FN<KvDType::kNvfp4>, __VA_ARGS__);   \
    case KvDType::kTurbo4: return TS_LAUNCH(FN<KvDType::kTurbo4>, __VA_ARGS__); \
  }                                                                             \
  return invalid_argument("attn: unsupported KV dtype")

Status launch_decode(backend::Stream& stream, const Params& p) {
  const dim3 grid(static_cast<unsigned>(p.rows), kKvHeads, static_cast<unsigned>(p.nsplit));
  TS_DISPATCH_KV(p.kv_dtype, decode_kernel, grid, dim3(kThreads), 0, stream, p);
}

Status launch_decode_combine(backend::Stream& stream, const Params& p) {
  return TS_LAUNCH(combine_kernel, dim3(static_cast<unsigned>(p.rows), kHeads), dim3(kHeadDim), 0, stream, p);
}

Status launch_verify_attend(backend::Stream& stream, const Params& p) {
  const dim3 grid(static_cast<unsigned>(p.tokens), kKvHeads, static_cast<unsigned>(p.nsplit));
  TS_DISPATCH_KV(p.kv_dtype, verify_attend_kernel, grid, dim3(kThreads), 0, stream, p);
}

Status launch_verify_combine(backend::Stream& stream, const Params& p) {
  return TS_LAUNCH(verify_combine_kernel, dim3(static_cast<unsigned>(p.tokens), kHeads), dim3(kHeadDim), 0, stream, p);
}

#undef TS_DISPATCH_KV

}  // namespace detail
}  // namespace attn
}  // namespace kernels
}  // namespace ts
