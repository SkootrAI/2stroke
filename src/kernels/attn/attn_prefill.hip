// Prefill attention (any mix of rows with T_b >= 1 new tokens): three kernels per visit.
//  1. post:   per token row, the q / relative-state clips (in place in proj), the k / v convs over
//             [history frames, earlier chunk rows], key clip, value RMS -> kv_new (cache dtype).
//  2. attend: FlashAttention-style, one workgroup per (32 queries of one row, kv head); 6 waves = 3
//             query heads x 2 sub-tiles of 16 queries. Keys in tiles of 64 from the cache (positions
//             < n) and kv_new (the chunk). S^T = K Q^T and O^T = V^T P^T on WMMA (f16 in, f32 out), so a
//             lane owns one query in both and the softmax needs a single cross-lane step.
//  3. commit: kv_new -> cache (local slots: the chunk's last 1024 positions), conv frames of the last
//             4 positions.
// Score rounding follows the reference exactly (bf16 dot, bf16 scale, bf16 bias add); the softmax runs
// online in FP32 with the sink as the initial maximum, and P enters the value product as f16.
#include "backend/device_compat.h"
#include "kernels/attn/attn_device.h"

namespace ts {
namespace kernels {
namespace attn {
namespace {

using namespace ::ts::model;
using namespace dev;
using detail::Params;

constexpr int kPostThreads = 256;

TS_DEVICE float half_warp_sum(float v) {
  v += ts_shfl_xor(v, 8);
  v += ts_shfl_xor(v, 4);
  v += ts_shfl_xor(v, 2);
  v += ts_shfl_xor(v, 1);
  return v;
}

// Resolves token row t; false for unused rows or rows past the sequence cap (flagged).
TS_DEVICE bool token_info(const Params& p, int t, int* seq, int* b, int* pos, int* n) {
  const int bb = p.tok_row[t];
  if (bb < 0 || bb >= p.rows) return false;
  const int sq = p.row_seq[bb];
  if (sq < 0 || sq >= p.max_seqs) return false;
  *b = bb;
  *seq = sq;
  *pos = p.tok_pos[t];
  *n = p.row_npast[bb];
  return *pos >= 0 && *pos < p.cap[sq];
}

template <SlotFmt F>
TS_DEVICE void encode_4_to_slot(float y[4], int lane, uint8_t* slot) {
  if constexpr (F == SlotFmt::kF16) {
    const uint32_t c0 = to_f16(y[0]), c1 = to_f16(y[1]), c2 = to_f16(y[2]), c3 = to_f16(y[3]);
    *reinterpret_cast<u32x2_t*>(slot + lane * 8) = u32x2_t{c0 | (c1 << 16), c2 | (c3 << 16)};
  } else if constexpr (F == SlotFmt::kFp8) {
    const uint32_t c0 = f32_to_e4m3(y[0]), c1 = f32_to_e4m3(y[1]), c2 = f32_to_e4m3(y[2]), c3 = f32_to_e4m3(y[3]);
    *reinterpret_cast<uint32_t*>(slot + lane * 4) = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
  } else if constexpr (F == SlotFmt::kInt8) {
    float mx = fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3])));
    mx = warp_max_f(mx);
    const float sc = mx / 127.0f;
    const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
    uint32_t packed = 0;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      int q = static_cast<int>(__builtin_rintf(y[e] * inv));
      if (q > 127) q = 127;
      if (q < -127) q = -127;
      packed |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)))) << (8 * e);
    }
    *reinterpret_cast<uint32_t*>(slot + lane * 4) = packed;
    if (lane == 0) *reinterpret_cast<float*>(slot + 128) = sc;
  } else if constexpr (F == SlotFmt::kInt4) {
    float mx = fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3])));
    mx = fmaxf(mx, ts_shfl_xor(mx, 1));
    mx = fmaxf(mx, ts_shfl_xor(mx, 2));
    const uint32_t b = kv_e5m3_encode(mx / 7.0f);
    const float sc = kv_e5m3_decode(b);
    const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
    uint32_t packed = 0;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      int q = static_cast<int>(__builtin_rintf(y[e] * inv));
      if (q > 7) q = 7;
      if (q < -7) q = -7;
      packed |= (static_cast<uint32_t>(q) & 15u) << (4 * e);
    }
    *reinterpret_cast<uint16_t*>(slot + lane * 2) = static_cast<uint16_t>(packed);
    if ((lane & 3) == 0) slot[64 + (lane >> 2)] = static_cast<uint8_t>(b);
  } else {  // kNvfp4
    float lmx = fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3])));
    const float gmx = warp_max_f(lmx);
    const float gs = gmx > 0.0f ? (gmx / 2688.0f) : 0.0f;
    const float inv_gs = gs > 0.0f ? (1.0f / gs) : 0.0f;
    float smx = fmaxf(lmx, ts_shfl_xor(lmx, 1));
    smx = fmaxf(smx, ts_shfl_xor(smx, 2));
    const uint32_t b = kv_e4m3_scale_encode((smx * inv_gs) / 6.0f);
    const float sc = kv_e4m3_scale_decode(b) * gs;
    const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
    uint32_t packed = 0;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      packed |= kv_e2m1_encode(y[e] * inv) << (4 * e);
    }
    *reinterpret_cast<uint16_t*>(slot + lane * 2) = static_cast<uint16_t>(packed);
    if ((lane & 3) == 0) slot[64 + (lane >> 2)] = static_cast<uint8_t>(b);
    if (lane == 0) *reinterpret_cast<float*>(slot + 72) = gs;
  }
}

template <KvDType D>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kPostThreads) post_kernel(Params p) {
  const int t = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  int seq, b, pos, n;
  if (!token_info(p, t, &seq, &b, &pos, &n)) {
    const int bb = p.tok_row[t];
    if (tid == 0 && bb >= 0 && bb < p.rows) {
      const int sq = p.row_seq[bb];
      if (sq >= 0 && sq < p.max_seqs) set_error(p, sq, kErrPastCap);
    }
    return;
  }
  uint16_t* row = p.proj + static_cast<size_t>(t) * kProjLd;
  const float tau = p.global ? log_tau(pos) : 1.0f;

  // K and V: warp = kv head, lane = 4 channels.
  const int g = warp;
#pragma unroll
  for (int kv = 0; kv < 2; ++kv) {
    float x[4];
    float ss = 0.0f;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      x[e] = conv_output(p, seq, t, pos, n, kv == 1, g * kHeadDim + lane * 4 + e);
      ss += x[e] * x[e];
    }
    ss = ts_warp_sum(ss);
    const float f = kv == 0 ? fminf(kQkClip / (sqrtf(ss) + kClipEps), 1.0f)
                            : 1.0f / sqrtf(ss / static_cast<float>(kHeadDim) + kRmsEps);
    float y[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) y[e] = bf(x[e] * f);
    if constexpr (D == KvDType::kTurbo4) {
      if (kv == 0) fwht32_4(y, lane);
    }
    uint8_t* dst = kv_new_slot_ptr<D>(p, t, kv, g);
    if (kv == 0) encode_4_to_slot<slot_fmt<D, false>()>(y, lane, dst);
    else encode_4_to_slot<slot_fmt<D, true>()>(y, lane, dst);
  }

  // Queries: warp w takes heads 3w .. 3w + 2, lane = 4 dims. Written back in place (bf16).
#pragma unroll
  for (int hh = 0; hh < 3; ++hh) {
    const int h = 3 * warp + hh;
    float u[4];
    float ss = 0.0f;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int i = h * kHeadDim + lane * 4 + e;
      u[e] = bf16f(row[kProjQ + i]) * p.q_scale[i];
      ss += u[e] * u[e];
    }
    ss = ts_warp_sum(ss);
    const float f = fminf(kQkClip / (sqrtf(ss) + kClipEps), 1.0f);
    float q[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      q[e] = bf(u[e] * f);
      if (p.global) q[e] = bf(q[e] * tau);
    }
    if constexpr (D == KvDType::kTurbo4) {
      fwht32_4(q, lane);
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      row[kProjQ + h * kHeadDim + lane * 4 + e] = to_bf16(q[e]);
    }
  }
  // Relative states: heads 3w, 3w + 1 (lanes 0..15 / 16..31), then 3w + 2 (lanes 0..15).
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int h = 3 * warp + (r == 0 ? (lane >> 4) : 2);
    const bool act = r == 0 || lane < 16;
    const int i = h * kRelDim + (lane & 15);
    const float u = act ? bf16f(row[kProjRel + i]) * p.rel_scale[i] : 0.0f;
    const float ss = half_warp_sum(u * u);
    if (act) {
      const float f = fminf(kRelClip / (sqrtf(ss) + kClipEps), 1.0f);
      float v = bf(u * f);
      if (p.global) v = bf(v * tau);
      row[kProjRel + i] = to_bf16(v);
    }
  }
}

template <KvDType D>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kPostThreads) commit_kernel(Params p) {
  const int t = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  int seq, b, pos, n;
  if (!token_info(p, t, &seq, &b, &pos, &n)) return;
  const int T = p.row_ntok[b];
  if (p.global || pos >= n + T - kLocalRingTokens) {
    const int id = kv_block(p, seq, pos);
    if (id < 0) {
      if (tid == 0) set_error(p, seq, kErrKvBlockMissing);
    } else {
      uint8_t* blk = kv_block_ptr<D>(p, id);
      constexpr int k_chunks = static_cast<int>(kv_k_slot_bytes(D) >> 4);
      constexpr int v_chunks = static_cast<int>(kv_v_slot_bytes(D) >> 4);
      constexpr int total_k = kKvHeads * k_chunks;
      constexpr int total_v = kKvHeads * v_chunks;
      const int tok = pos & 15;
      if (tid < total_k) {
        const int gg = tid / k_chunks, c = tid % k_chunks;
        const uint8_t* src = kv_new_slot_ptr<D>(p, t, 0, gg) + static_cast<size_t>(c) * 16;
        uint8_t* dst = blk + kv_k_slot_offset(D, gg, tok) + static_cast<size_t>(c) * 16;
        *reinterpret_cast<u32x4_t*>(dst) = *reinterpret_cast<const u32x4_t*>(src);
      }
      if (tid < total_v) {
        const int gg = tid / v_chunks, c = tid % v_chunks;
        const uint8_t* src = kv_new_slot_ptr<D>(p, t, 1, gg) + static_cast<size_t>(c) * 16;
        uint8_t* dst = blk + kv_v_slot_offset(D, gg, tok) + static_cast<size_t>(c) * 16;
        *reinterpret_cast<u32x4_t*>(dst) = *reinterpret_cast<const u32x4_t*>(src);
      }
    }
  }
  if (pos >= n + T - kConvFrames) {
    const uint16_t* row = p.proj + static_cast<size_t>(t) * kProjLd;
    uint16_t* fr = conv_ptr(p, seq, pos & (kConvFrames - 1));
    const int c = tid * 4;  // 1024 channels of k, then of v
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      fr[kConvOffK + c + e] = row[kProjK + c + e];
      fr[kConvOffV + c + e] = row[kProjV + c + e];
    }
  }
}

// ---- attention --------------------------------------------------------------------------------------
constexpr int kQB = 32;           // queries per workgroup
constexpr int kKB = 64;           // keys per tile
constexpr int kAttWaves = 6;      // 3 heads x 2 query sub-tiles
constexpr int kAttThreads = kAttWaves * 32;
constexpr int kKsLd = kHeadDim + 8;  // halves per key row in LDS (padding against bank conflicts)
constexpr int kVtLd = kKB + 8;       // halves per transposed value row
// Relative bias per tile: for a wave's 16 queries and a tile's 64 keys, delta = qpos - kpos takes 79
// values (offset q - k + 63). R^T[delta][q] = rel_table[delta] . s_q is 5 WMMA tiles of 16 deltas.
constexpr int kRelRows = kQB + kKB;  // profile rows staged per tile (96: both sub-tiles' deltas)
constexpr int kRelLd = 24;           // halves per staged row (16 + padding, 16-byte aligned)
constexpr int kROff = 80;            // offsets per query in the R tile (5 x 16)

template <KvDType D>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kAttThreads) attend_kernel(Params p) {
  __shared__ __attribute__((aligned(16))) _Float16 Ks[kKB * kKsLd];
  __shared__ __attribute__((aligned(16))) _Float16 Vt[kHeadDim * kVtLd];
  __shared__ __attribute__((aligned(16))) _Float16 relA[kRelRows * kRelLd];
  __shared__ uint16_t Rt[kAttWaves][16][kROff];  // bf16 bias of (query, offset), per wave
  __shared__ int s_info[2];
  __shared__ int s_blk[2][kKB / 16];

  const int g = static_cast<int>(blockIdx.y);
  const int tile = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  if (tid == 0) {
    int acc = 0, found = -1, base = 0;
    for (int b = 0; b < p.rows; ++b) {
      const int sq = p.row_seq[b], nt = p.row_ntok[b];
      if (sq < 0 || sq >= p.max_seqs || nt <= 0) continue;
      const int tiles = (nt + kQB - 1) / kQB;
      if (tile < acc + tiles) {
        found = b;
        base = acc;
        break;
      }
      acc += tiles;
    }
    s_info[0] = found;
    s_info[1] = tile - base;
  }
  ts_barrier();
  const int b = s_info[0];
  if (b < 0) return;
  const int seq = p.row_seq[b];
  const int n = p.row_npast[b], T = p.row_ntok[b], t0 = p.row_tok0[b];
  const int cap = p.cap[seq];
  const int qi0 = s_info[1] * kQB;

  const int hl = warp >> 1, h = 3 * g + hl;
  const int ql = lane & 15;
  const int qi = qi0 + (warp & 1) * 16 + ql;
  const int qpos = n + qi;
  const bool qvalid = qi < T && qpos < cap;
  const uint16_t* qr = p.proj + static_cast<size_t>(t0 + (qvalid ? qi : 0)) * kProjLd;

  // Q as the B operand of S^T = K Q^T: column = this lane's query, K = head dims.
  op_t qb[8];
#pragma unroll
  for (int ks = 0; ks < 8; ++ks)
#pragma unroll
    for (int e = 0; e < kOpHalves; ++e)
      qb[ks][e] = qvalid ? static_cast<_Float16>(bf16f(qr[kProjQ + h * kHeadDim + ks * 16 + op_k0(lane) + e]))
                         : static_cast<_Float16>(0.0f);
  // Relative states as the B operand of R^T = rel_rows . s^T (column = query, K = the 16 profile dims).
  op_t sb;
#pragma unroll
  for (int e = 0; e < kOpHalves; ++e)
    sb[e] = qvalid ? static_cast<_Float16>(bf16f(qr[kProjRel + h * kRelDim + op_k0(lane) + e])) : static_cast<_Float16>(0.0f);
  const int qp0 = n + qi0 + (warp & 1) * 16;  // first query position of this wave
  const float sink = qvalid ? bf16f(qr[kProjSink + h]) : 0.0f;

  float m = sink, l = 0.0f;
  float8_t o[8];
#pragma unroll
  for (int dt = 0; dt < 8; ++dt) o[dt] = float8_t{0, 0, 0, 0, 0, 0, 0, 0};

  const int qlast = min(qi0 + kQB, T) - 1;
  const int kstart = p.global ? 0 : max(0, n + qi0 - (kWindow - 1));
  const int kend = min(n + qlast, cap - 1);
  // Block ids of a tile's 4 cache blocks (-1: none or not needed); looked up one tile ahead.
  auto lookup = [&](int kt2, int slot) {
    if (tid < kKB / 16) {
      const int kp = kt2 + tid * 16;
      int id = -1;
      if (kp < n && kp + 15 >= kstart && kp <= kend) {
        id = kv_block(p, seq, kp);
        if (id < 0) set_error(p, seq, kErrKvBlockMissing);
      }
      s_blk[slot][tid] = id;
    }
  };
  const int kt0 = kstart & ~(kKB - 1);
  lookup(kt0, 0);
  constexpr int kItems = (2 * kKB * 16 + kAttThreads - 1) / kAttThreads;  // 16-byte pieces per thread
  for (int kt = kt0, cur = 0; kt <= kend; kt += kKB, cur ^= 1) {
    ts_barrier();  // the previous tile is consumed; s_blk[cur] is visible
    if (kt + kKB <= kend) lookup(kt + kKB, cur ^ 1);
    {
      // profile rows for deltas wg_base .. wg_base + 95 (zero outside [0, 1024)), bf16 -> f16
      const int wg_base = n + qi0 - kt - (kKB - 1);
      const int r = tid >> 1, hlf = tid & 1;
      const int delta = wg_base + r;
      u32x4_t w = u32x4_t{0u, 0u, 0u, 0u};
      if (delta >= 0 && delta < kRelExtent) w = reinterpret_cast<const u32x4_t*>(p.rel_table + delta * kRelDim)[hlf];
      half8_t hv;
      hv[0] = static_cast<_Float16>(__uint_as_float(w.x << 16));
      hv[1] = static_cast<_Float16>(__uint_as_float(w.x & 0xffff0000u));
      hv[2] = static_cast<_Float16>(__uint_as_float(w.y << 16));
      hv[3] = static_cast<_Float16>(__uint_as_float(w.y & 0xffff0000u));
      hv[4] = static_cast<_Float16>(__uint_as_float(w.z << 16));
      hv[5] = static_cast<_Float16>(__uint_as_float(w.z & 0xffff0000u));
      hv[6] = static_cast<_Float16>(__uint_as_float(w.w << 16));
      hv[7] = static_cast<_Float16>(__uint_as_float(w.w & 0xffff0000u));
      *reinterpret_cast<half8_t*>(&relA[r * kRelLd + hlf * 8]) = hv;
    }
    // K and V of the tile: all loads first, then the LDS stores. K pieces run along the head dims of a
    // key (row-major Ks); V pieces run along the keys of a dim chunk, so the transposed 2-byte stores of
    // a wave hit consecutive addresses (no bank conflicts).
#if defined(TS_ATTN_GFX11)
    constexpr int kPasses = 2;  // gfx11: the Q operand takes 64 VGPRs, so the tile is loaded in halves
#else
    constexpr int kPasses = 1;
#endif
    constexpr int kPer = (kItems + kPasses - 1) / kPasses;
#pragma unroll
    for (int pass = 0; pass < kPasses; ++pass) {
    half8_t vals[kPer];
#pragma unroll
    for (int u = 0; u < kPer; ++u) {
      const int it = tid + (pass * kPer + u) * kAttThreads;
      vals[u] = __builtin_bit_cast(half8_t, u32x4_t{0u, 0u, 0u, 0u});
      if (it >= 2 * kKB * 16) continue;
      const int kv = it >= kKB * 16;
      const int r = it & (kKB * 16 - 1);
      const int kk = kv ? (r & (kKB - 1)) : (r >> 4), ch = kv ? (r >> 6) : (r & 15);
      const int kpos = kt + kk;
      if (kpos < kstart || kpos > kend) continue;
      const uint8_t* slot_ptr = nullptr;
      if (kpos < n) {
        const int id = s_blk[cur][kk >> 4];
        if (id >= 0) {
          const uint8_t* blk = kv_block_ptr<D>(p, id);
          slot_ptr = blk + (kv ? kv_v_slot_offset(D, g, kpos & 15) : kv_k_slot_offset(D, g, kpos & 15));
        }
      } else {
        slot_ptr = kv_new_slot_ptr<D>(p, t0 + kpos - n, kv, g);
      }
      if (slot_ptr) {
        vals[u] = kv ? decode_8_from_slot<D, true>(slot_ptr, ch) : decode_8_from_slot<D, false>(slot_ptr, ch);
      }
    }
#pragma unroll
    for (int u = 0; u < kPer; ++u) {
      const int it = tid + (pass * kPer + u) * kAttThreads;
      if (it >= 2 * kKB * 16) continue;
      const int kv = it >= kKB * 16;
      const int r = it & (kKB * 16 - 1);
      const int kk = kv ? (r & (kKB - 1)) : (r >> 4), ch = kv ? (r >> 6) : (r & 15);
      const half8_t hv = vals[u];
      if (!kv) {
        *reinterpret_cast<half8_t*>(&Ks[kk * kKsLd + ch * 8]) = hv;
      } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) Vt[(ch * 8 + e) * kVtLd + kk] = hv[e];
      }
    }
    }
    ts_barrier();

    // Bias tile of this wave: R^T[offset][q], offset = q - k + 63, delta = qp0 - kt - 63 + offset.
    const int wbase = qp0 - kt - (kKB - 1);
    const bool any_bias = wbase + kROff - 1 >= 0 && wbase < kRelExtent;
    if (any_bias) {
#pragma unroll
      for (int r = 0; r < kROff / 16; ++r) {
        if (wbase + 16 * r + 15 < 0 || wbase + 16 * r >= kRelExtent) continue;  // uniform per wave
        const op_t a = *reinterpret_cast<const op_t*>(&relA[((warp & 1) * 16 + 16 * r + ql) * kRelLd + op_k0(lane)]);
        const float8_t rv = wmma(a, sb, float8_t{0, 0, 0, 0, 0, 0, 0, 0});
#pragma unroll
        for (int i = 0; i < 8; ++i) Rt[warp][ql][16 * r + d_row(i, lane)] = to_bf16(rv[i]);
      }
      __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
      __builtin_amdgcn_wave_barrier();
      __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
    }

    // S^T = K Q^T: 4 sub-tiles of 16 keys; lane holds 8 keys (d_row) of its query.
    // One 16-key sub-tile at a time: S^T = K Q^T (lane holds 8 keys, d_row, of its query), the bf16
    // score procedure, an online-softmax update, then O^T += V^T P^T (P^T as the B operand).
    // (Not unrolled: keeps the live registers to one sub-tile and avoids spills.)
#pragma unroll 1
    for (int st = 0; st < 4; ++st) {
      float8_t sacc = float8_t{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const op_t a = *reinterpret_cast<const op_t*>(&Ks[(st * 16 + ql) * kKsLd + ks * 16 + op_k0(lane)]);
        sacc = wmma(a, qb[ks], sacc);
      }
      float mx = -INFINITY;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int k = st * 16 + d_row(i, lane);
        const int delta = qpos - (kt + k);
        const bool valid = qvalid && delta >= 0 && (p.global || delta < kWindow);
        float x = -INFINITY;
        if (valid) {
          x = bf(sacc[i]);
          x = bf(x * kAttnScale);
          if (delta < kRelExtent) x = bf(x + bf16f(Rt[warp][ql][ql + (kKB - 1) - k]));
        }
        sacc[i] = x;
        mx = fmaxf(mx, x);
      }
      mx = fmaxf(mx, ts_shfl_xor(mx, 16));
      if (mx > m) {  // rescale only when the maximum grows
        const float alpha = __expf(m - mx);
        m = mx;
        l *= alpha;
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) o[dt] *= alpha;
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float x = sacc[i];
        const float e = x == -INFINITY ? 0.0f : __expf(x - m);
        sacc[i] = e;
        l += e;
      }
      op_t pb;
#if defined(TS_ATTN_GFX11)
      const bool low = lane < 16;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float own = sacc[i];
        const float oth = ts_shfl_xor(own, 16);
        pb[2 * i] = static_cast<_Float16>(low ? own : oth);
        pb[2 * i + 1] = static_cast<_Float16>(low ? oth : own);
      }
#else
#pragma unroll
      for (int i = 0; i < 8; ++i) pb[i] = static_cast<_Float16>(sacc[i]);
#endif
#pragma unroll
      for (int dt = 0; dt < 8; ++dt) {
        const op_t a = *reinterpret_cast<const op_t*>(&Vt[(dt * 16 + ql) * kVtLd + st * 16 + op_k0(lane)]);
        o[dt] = wmma(a, pb, o[dt]);
      }
    }
  }

  l += ts_shfl_xor(l, 16);
  const float L = l + __expf(sink - m);
  if (!qvalid) return;
  const size_t orow = static_cast<size_t>(t0 + qi) * kQDim + h * kHeadDim;
#pragma unroll
  for (int dt = 0; dt < 8; ++dt)
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int d = dt * 16 + d_row(i, lane);
      const float ov = bf(o[dt][i] / L);
      const float gate = sigmoidf_(bf16f(qr[kProjGate + h * kHeadDim + d]));
      p.attn_out[orow + d] = to_bf16(ov * gate);
    }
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

Status launch_prefill_post(backend::Stream& stream, const Params& p) {
  TS_DISPATCH_KV(p.kv_dtype, post_kernel, dim3(static_cast<unsigned>(p.tokens)), dim3(kPostThreads), 0, stream, p);
}

Status launch_prefill_attend(backend::Stream& stream, const Params& p) {
  // Upper bound of sum_b ceil(T_b / 32): tokens / 32 + rows.
  const dim3 grid(static_cast<unsigned>(p.tokens / kQB + p.rows), kKvHeads);
  TS_DISPATCH_KV(p.kv_dtype, attend_kernel, grid, dim3(kAttThreads), 0, stream, p);
}

Status launch_prefill_commit(backend::Stream& stream, const Params& p) {
  TS_DISPATCH_KV(p.kv_dtype, commit_kernel, dim3(static_cast<unsigned>(p.tokens)), dim3(kPostThreads), 0, stream, p);
}

#undef TS_DISPATCH_KV

}  // namespace detail
}  // namespace attn
}  // namespace kernels
}  // namespace ts
