// Decode attention: one workgroup of 16 waves per (batch row, KV head, key split). Each workgroup normalizes and rotates
// the new token's q (for the query heads of its group), k and v; the one whose split holds the new position writes K and
// V. Then it walks over its keys with an online softmax per wave and merges the waves.
//
// Every value of the loop has a compile-time place: a lane holds 64 channels of one key, and 8 channels of one or two
// values. Sizes come from a Shape type: constants (a class, or the test-only fixed builds) or the launch arguments (the
// runtime-size build, where loops run to the bound and skip).
#include <atomic>

#include "backend/device_compat.h"
#include "blocks/attn_decode.h"
#include "blocks/attn_decode_math.h"
#include "core/device_error.h"
#if defined(TS_ATTN_KV)
#include "blocks/attn_kv.h"
#include "blocks/kv_kernel.h"
#endif

namespace ts {
namespace blocks {
#if !defined(TS_ATTN_FIXED_NS)
namespace copy_32x8x128 {
Status attn_decode(backend::Stream&, const AttnShape&, const AttnOptions&, const AttnArgs&);
}
namespace copy_16x8x128 {
Status attn_decode(backend::Stream&, const AttnShape&, const AttnOptions&, const AttnArgs&);
}
#endif
#if defined(TS_ATTN_FIXED_NS)
namespace TS_ATTN_FIXED_NS {  // an exact copy (or the baseline of its speed gate): this shape compiled in
#elif defined(TS_ATTN_FOUR_CHAINS)
namespace four_chains {  // test-only: plain dot products
#elif defined(TS_ATTN_KV)
namespace TS_ATTN_KV_NS {  // the kernels of one compressed format (kv_kernel.h)
#endif
namespace {

constexpr int kThreads = 512;
constexpr int kWaves = kThreads / 32;
constexpr int kMaxHeadDim = 256;
constexpr int kMaxRuntimeR = 4;  // decode_kernel (D <= 256); R > kMaxR splits across grid.y sub-groups of <=4 heads
constexpr int kMaxOutFloats = 6 * kMaxHeadDim;  // 1536 -> 8 * 1536 = 12288 floats (48 KiB LDS)
constexpr int kMergeFloats = 8 * kMaxOutFloats;            // LDS of the wave merge (48 KiB)
constexpr int kPartHead = 4;                                      // a partial: max, sum, 2 pad, o[d]

struct Params {
  const int32_t *row_seq, *row_npast, *row_tok0, *tok_pos, *pos3, *cap;
  uint32_t* error;
  uint8_t* pool;
  const int32_t* table;
  const uint16_t *qkv, *q_gain, *k_gain;
  const uint64_t* turns;
  float* part;
  uint16_t *out, *q_codes;
  size_t block_bytes;
  float scale, eps, gain_bias;
  int max_seqs, num_blocks, layers, layer, blocks_per_seq;
  int qkv_ld, q_off, k_off, v_off, out_ld;
  int rows, G, R, D, rot_dim, nsplit, chunk, window;
  bool v_norm;
#if defined(TS_ATTN_KV)
  const float* pair_scales;
#if defined(TS_ATTN_PREFETCH)
  const ts_u32x4* weights;
#endif
#endif
};

#if !defined(TS_ATTN_FOUR_CHAINS)
// Error-free sums: hi + lo is the exact sum of what was added to hi, up to the rounding of lo.
TS_DEVICE void two_sum(float& hi, float& lo, float b) {
#pragma clang fp contract(off) reassociate(off)
  const float t = hi + b;
  const float z = t - hi;
  lo += (hi - (t - z)) + (b - z);
  hi = t;
}
#endif

#if !defined(TS_ATTN_FOUR_CHAINS)
constexpr int kChains = 2;
#else
constexpr int kChains = 4;
#endif

// The sizes a kernel uses. 0 = the launch argument. kSubR > 0 overrides max Q-heads per CTA (splitting R across grid.y).
template <int kR, int kD, int kSubR = 0>
struct Shape {
  static constexpr int kMaxR = kSubR ? kSubR : (kR ? kR : kMaxRuntimeR);
  static constexpr int kMaxD = kD ? kD : kMaxHeadDim;
  TS_DEVICE static int R(const Params& p) { return kR ? kR : p.R; }
  TS_DEVICE static int D(const Params& p) { return kD ? kD : p.D; }
#if defined(TS_ATTN_FIXED_NS)
  TS_DEVICE static int G(const Params&) { return TS_ATTN_FIXED_HKV; }
  TS_DEVICE static int out_ld(const Params&) { return TS_ATTN_FIXED_HKV * kR * kD; }
  TS_DEVICE static size_t row_offset(const Params&, int t) {
    return static_cast<size_t>(t) * (TS_ATTN_FIXED_HKV * (kR + 2) * kD);
  }
  TS_DEVICE static int q_off(const Params&) { return 0; }
  TS_DEVICE static int k_off(const Params&) { return TS_ATTN_FIXED_HKV * kR * kD; }
  TS_DEVICE static int v_off(const Params&) { return TS_ATTN_FIXED_HKV * (kR + 1) * kD; }
#if defined(TS_ATTN_KV)
  TS_DEVICE static size_t block_bytes(const Params&) { return kv_copy_block_bytes<TS_ATTN_KV>(TS_ATTN_FIXED_HKV, kD); }
#else
  TS_DEVICE static size_t block_bytes(const Params&) { return size_t{4} * TS_ATTN_FIXED_HKV * kKvBlockTokens * kD; }
#endif
  TS_DEVICE static float eps(const Params&) { return 1e-6f; }
  TS_DEVICE static float gain_bias(const Params&) { return 0.0f; }
  TS_DEVICE static int rot_dim(const Params&) { return kD; }
  TS_DEVICE static float scale(const Params&) { return kD == 128 ? 0.08838834764831845f : 0.0625f; }
  TS_DEVICE static int chunk(const Params&) { return kAttnChunk; }
  TS_DEVICE static bool q_norm(const Params&) { return true; }
  TS_DEVICE static bool k_norm(const Params&) { return true; }
  TS_DEVICE static uint16_t* q_codes(const Params&) { return nullptr; }
#else
  TS_DEVICE static int G(const Params& p) { return p.G; }
  TS_DEVICE static int out_ld(const Params& p) { return p.out_ld; }
  TS_DEVICE static size_t row_offset(const Params& p, int t) { return static_cast<size_t>(t) * p.qkv_ld; }
  TS_DEVICE static int q_off(const Params& p) { return p.q_off; }
  TS_DEVICE static int k_off(const Params& p) { return p.k_off; }
  TS_DEVICE static int v_off(const Params& p) { return p.v_off; }
  TS_DEVICE static size_t block_bytes(const Params& p) { return p.block_bytes; }
  TS_DEVICE static float eps(const Params& p) { return p.eps; }
  TS_DEVICE static float gain_bias(const Params& p) { return p.gain_bias; }
  TS_DEVICE static int rot_dim(const Params& p) { return p.rot_dim; }
  TS_DEVICE static float scale(const Params& p) { return p.scale; }
  TS_DEVICE static int chunk(const Params& p) { return p.chunk; }
  TS_DEVICE static bool q_norm(const Params& p) { return p.q_gain != nullptr; }
  TS_DEVICE static bool k_norm(const Params& p) { return p.k_gain != nullptr; }
  TS_DEVICE static uint16_t* q_codes(const Params& p) { return p.q_codes; }
#endif
};

template <class S, class Codec, bool Prefetch = false>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) decode_kernel(Params p) {
#if defined(TS_ATTN_PREFETCH)
  if constexpr (Prefetch) {
    // The first 16 groups run attention. Each extra group reads four FP8 rows into cache.
    if (blockIdx.y >= 16) {
      static_assert(kThreads == 512 && kOutputPrefetchRows == 256);
      const auto* src = p.weights + (blockIdx.y - 16) * 1024 + threadIdx.x;
      const ts_u32x4 a = src[0], b = src[512];
#if defined(__HIP_DEVICE_COMPILE__)
      __asm__ volatile("" : : "v"(a), "v"(b) : "memory");
#else
      (void)a;
      (void)b;
#endif
      return;
    }
  }
#endif
  constexpr int kMaxR = S::kMaxR, kMaxD = S::kMaxD;
  constexpr int kMaxRD = kMaxR * kMaxD;
  constexpr int kMergeLds = kWaves * kMaxRD < kMergeFloats ? kWaves * kMaxRD : kMergeFloats;
  constexpr int kMaxPasses = ((kMaxR + 2) * kMaxD + kThreads - 1) / kThreads;
  constexpr int kMaxSegs = kMaxD / 64;
#if !defined(TS_ATTN_KV)
  static_assert(sizeof(typename Codec::Code) == 2 && !Codec::kStats,
                "a KV format with a group scale: reduce max |x| of k and v with the squares below, and store the scale");
#endif
#if defined(TS_DEVICE_CUDA)
  extern __shared__ float wo_lds[];  // [slot][h][d]
#else
  __shared__ __attribute__((aligned(16))) float wo_lds[kMergeLds];  // [slot][h][d]
#endif
  __shared__ float wm_lds[kWaves][kMaxR], wl_lds[kWaves][kMaxR];
  __shared__ __attribute__((aligned(16))) ts_f16 q_lds[kMaxR][kMaxD];
#if defined(TS_ATTN_KV)
  __shared__ __attribute__((aligned(16))) typename Codec::KeyCode knew[kMaxD];  // as stored
  __shared__ __attribute__((aligned(16))) typename Codec::ValueCode vnew[kMaxD];
  constexpr bool kStats = Codec::kKeyStats || Codec::kValueStats;
  __shared__ float new_scale[kStats ? 2 : 1];  // of the new key, of the new value
  __shared__ uint32_t max_bits[kStats ? 2 : 1][kMaxD / 32];
#else
  __shared__ __attribute__((aligned(16))) typename Codec::Code knew[kMaxD], vnew[kMaxD];  // as stored
#endif
  __shared__ float red[kMaxR + 2][kMaxD / 32];
  __shared__ int blk_id[kAttnMaxChunk / kKvBlockTokens];

  const int R_full = S::R(p), D = S::D(p), G = S::G(p), chunk = S::chunk(p);
  const int r_sub_groups = (R_full + kMaxR - 1) / kMaxR;
  const int log2d = D == 256 ? 8 : 7;
  const int b = static_cast<int>(blockIdx.x);
  const int gy = static_cast<int>(blockIdx.y);
  const int g = gy / r_sub_groups;
  const int r_sub = gy % r_sub_groups;
  const int h_off = r_sub * kMaxR;
  const int R = min(kMaxR, R_full - h_off);
  const int s = static_cast<int>(blockIdx.z);
  const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, wave = tid >> 5;

  const int seq = p.row_seq[b];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int pos = p.row_npast[b];
  const int t = p.row_tok0[b];
  const int nsr = pos / chunk + 1;
  if (pos < 0 || nsr > p.nsplit || pos >= p.blocks_per_seq * kKvBlockTokens) {
    if (g == 0 && r_sub == 0 && s == 0 && tid == 0) blk_set_error(p.error, seq, model::kErrPastCap);
    return;
  }
  if (s >= nsr) return;
  const int cap = p.cap[seq];
  const int lo = p.window > 0 ? max(0, pos - p.window + 1) : 0;
  const int kb = max(s * chunk, lo & ~(kKvBlockTokens - 1)), ke = min(s * chunk + chunk, pos + 1);
  const bool last = s == nsr - 1;
  const uint16_t* row = p.qkv + S::row_offset(p, t);
  const int blk0 = kb / kKvBlockTokens, nblk = kb < ke ? ((ke - 1) / kKvBlockTokens - blk0 + 1) : 0;

  for (int i = tid; i < nblk; i += kThreads)
    blk_id[i] = kv_block_id(p.table, p.num_blocks, p.layers, p.layer, p.blocks_per_seq, seq,
                            kb + i * kKvBlockTokens);

  // ---- the new token: vectors k, v, q of the group's heads; a lane takes elements tid, tid + 512, ... ---------------
  const int E = (R + 2) * D;
  const int ci = tid & (D - 1), rot_dim = S::rot_dim(p), half = rot_dim >> 1;
  const bool do_rot = ci < rot_dim;
  const int cp = do_rot ? rope_partner(ci, half) : ci;
  const int pair = ci < half ? ci : ci - half;
  const int axis = (pair % 3 == 1 && pair < 33) ? 1 : (pair % 3 == 2 && pair < 30) ? 2 : 0;
  const int32_t rpos = p.pos3 ? p.pos3[3 * t + axis] : p.tok_pos[t];
  const RopeCs cs = do_rot ? rope_cs(p.turns[pair], rpos) : RopeCs{1.0f, 0.0f};
  const float gbias = S::gain_bias(p);
  const float qg = S::q_norm(p) ? blk_bf16(p.q_gain[ci]) + gbias : 1.0f;
  const float qgp = S::q_norm(p) ? blk_bf16(p.q_gain[cp]) + gbias : 1.0f;
  const float kg = S::k_norm(p) ? blk_bf16(p.k_gain[ci]) + gbias : 1.0f;
  const float kgp = S::k_norm(p) ? blk_bf16(p.k_gain[cp]) + gbias : 1.0f;
  float u[kMaxPasses], w[kMaxPasses];
#pragma unroll
  for (int j = 0; j < kMaxPasses; ++j) {
    const int e = tid + j * kThreads;
    u[j] = w[j] = 0.0f;
    if (e < E) {
      const int vec = e >> log2d;
      const uint16_t* base = vec == 0 ? row + S::k_off(p) + g * D
                             : vec == 1 ? row + S::v_off(p) + g * D
                                        : row + S::q_off(p) + (g * R_full + h_off + vec - 2) * D;
      u[j] = blk_bf16(base[ci]);
      if (vec != 1) w[j] = blk_bf16(base[cp]);
    }
    const float sq = ts_warp_sum(attn_square(u[j]));
    if (lane == 0 && e < E) red[e >> log2d][(tid & (D - 1)) >> 5] = sq;
  }
  ts_barrier();
  if (pos >= cap) {  // the same for the whole workgroup: nothing is written
    if (g == 0 && r_sub == 0 && s == 0 && tid == 0) blk_set_error(p.error, seq, model::kErrPastCap);
    return;
  }
  uint32_t bad = 0;
  uint8_t* wblk = nullptr;
  if (last && r_sub == 0) {
    const int id = blk_id[nblk - 1];
    if (id >= 0) wblk = p.pool + static_cast<size_t>(id) * S::block_bytes(p);
    else if (tid == 0) bad |= model::kErrKvBlockMissing;
  }
#if defined(TS_ATTN_KV)
  static_assert(kThreads >= 2 * kMaxD, "the key and the value are all in the first pass");
  float stored = 0.0f;  // the lane's value of the key or the value
#endif
#pragma unroll
  for (int j = 0; j < kMaxPasses; ++j) {
    const int e = tid + j * kThreads;
    if (e >= E) continue;
    const int vec = e >> log2d;
    const bool is_k = vec == 0, is_v = vec == 1;
    float x = u[j];
    if (!is_v) {
      float own = u[j], partner = w[j];
      if (is_k ? S::k_norm(p) : S::q_norm(p)) {
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < kMaxD / 32; ++i)
          if (i < D / 32) ss += red[vec][i];
        const float r = attn_norm_factor(ss, D, S::eps(p));
        own = attn_norm_apply(own, r, is_k ? kg : qg);
        partner = attn_norm_apply(partner, r, is_k ? kgp : qgp);
      }
      x = do_rot ? rope_rotate(cs, ci >= half, own, partner) : own;
    } else if (p.v_norm) {
      float ss = 0.0f;
#pragma unroll
      for (int i = 0; i < kMaxD / 32; ++i)
        if (i < D / 32) ss += red[vec][i];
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
      q_lds[vec - 2][ci] = ts_bit_cast<ts_f16>(h);
      if (S::q_codes(p) && last) S::q_codes(p)[(static_cast<size_t>(b) * G * R_full + g * R_full + h_off + vec - 2) * D + ci] = h;
    } else {
#if defined(TS_ATTN_KV)
      if constexpr (kStats) {
        stored = x;
        const uint32_t m = kv_wave_max(kv_abs_bits(x));
        if (lane == 0) max_bits[is_v][ci >> 5] = m;
      } else {
        const typename Codec::Code c = Codec::encode(x);
        if (Codec::bad(c)) bad |= model::kErrNonFinite;
        (is_v ? vnew : knew)[ci] = c;
        if (wblk) {
          uint8_t* group = wblk + Codec::group_offset(G, D, is_v, g, pos % kKvBlockTokens);
          reinterpret_cast<typename Codec::Code*>(group)[ci] = c;
        }
      }
#else
      const typename Codec::Code c = Codec::encode(x);
      if (Codec::bad(c)) bad |= model::kErrNonFinite;
      (is_v ? vnew : knew)[ci] = c;
      if (wblk) {
        uint8_t* group = wblk + Codec::group_offset(G, D, is_v, g, pos % kKvBlockTokens);
        reinterpret_cast<typename Codec::Code*>(group)[ci] = c;
      }
#endif
    }
  }
#if defined(TS_ATTN_KV)
  if constexpr (kStats) {
    ts_barrier();
    if (tid < 2 * D) {
      const bool is_v = tid >= D;
      uint32_t m = 0;
#pragma unroll
      for (int i = 0; i < kMaxD / 32; ++i)
        if (i < D / 32) m = kv_umax(m, max_bits[is_v][i]);
      bad |= kv_store_lane<Codec>(stored, ci, is_v, m, wblk, G, D, g, pos % kKvBlockTokens, knew, vnew, new_scale);
    }
  }
#endif
  if (bad) blk_set_error(p.error, seq, bad);
  ts_barrier();

  // ---- the keys of the split, in units of N = 2048 / D; a wave takes units wave, wave + 16, ... ----------------------
  // Keys: lane l holds key l / segs of the unit, channels 64 (l % segs) .. +63.
  // Values: lane l holds channels 8 (l % (D / 8)) .. +7 of keys vr i + l / (D / 8) (512 contiguous bytes a load).
  const int segs = D >> 6, N = 2048 >> log2d, vr = kMaxHeadDim >> log2d;
  const int kk = lane >> (log2d - 6), sg = lane & (segs - 1);
  const int dc = lane & (D / 8 - 1), kp = lane >> (log2d - 3);
  const float scale = S::scale(p);
  float m[kMaxR], l[kMaxR], o[kMaxR][8];
#pragma unroll
  for (int h = 0; h < kMaxR; ++h) {
    m[h] = -INFINITY;
    l[h] = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) o[h][e] = 0.0f;
  }
  const int units = kb < ke ? ((ke - kb + N - 1) >> (11 - log2d)) : 0;
  for (int un = wave; un < units; un += kWaves) {
    const int k0 = kb + un * N;
    const int id = blk_id[(un * N) / kKvBlockTokens];
    const uint8_t* base = id >= 0 ? p.pool + static_cast<size_t>(id) * S::block_bytes(p) : nullptr;
    if (!base && lane == 0 && k0 < pos) blk_set_error(p.error, seq, model::kErrKvBlockMissing);
    const int s0 = k0 % kKvBlockTokens;  // a unit never crosses a block
    // -- issue every load of the unit
    const int kpos = k0 + kk;
    const bool kvalid = kpos >= lo && kpos < ke && (kpos == pos || base);
    typename Codec::Raw64 kd;
    float ks = 1.0f;
    if (kvalid && kpos != pos) {
#if defined(TS_ATTN_KV)
      kd = Codec::key_load(base, G, D, g, s0 + kk, sg);
      ks = Codec::key_scale(base, G, D, g, s0 + kk);
#else
      kd = Codec::load64(base + Codec::group_offset(G, D, false, g, s0 + kk), sg);
      ks = Codec::group_scale(base, G, D, false, g, s0 + kk);
#endif
    }
    typename Codec::Raw8 vd[8];
    float vs[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int ki = vr * i + kp;
      vd[i] = Codec::zero8();
      vs[i] = 1.0f;
      if (k0 + ki < ke) {
        if (k0 + ki == pos) {
#if defined(TS_ATTN_KV)
          vd[i] = Codec::value_own(vnew, dc);
          if constexpr (Codec::kValueScale) vs[i] = new_scale[1];
#else
          vd[i] = Codec::load8(reinterpret_cast<const uint8_t*>(vnew), dc);
#endif
        } else if (base) {
#if defined(TS_ATTN_KV)
          vd[i] = Codec::value_load(base, G, D, g, s0 + ki, dc);
          vs[i] = Codec::value_scale(base, G, D, g, s0 + ki);
#else
          vd[i] = Codec::load8(base + Codec::group_offset(G, D, true, g, s0 + ki), dc);
          vs[i] = Codec::group_scale(base, G, D, true, g, s0 + ki);
#endif
        }
      }
    }
#if defined(TS_ATTN_KV)
    if (kvalid && kpos == pos) {
      kd = Codec::key_own(knew, sg);
      if constexpr (Codec::kKeyScale) ks = new_scale[0];
    }
#else
    if (kvalid && kpos == pos) kd = Codec::load64(reinterpret_cast<const uint8_t*>(knew), sg);
#endif
    // -- scores (every lane of a key ends with the same values)
    // The score's FP32 error goes through the exponential into the output, so the sum is compensated: products of FP16
    // numbers are exact in FP32 and every addition's error is kept beside it. Two chains a head: four need more registers than
    // there are for four heads.
#if !defined(TS_ATTN_FOUR_CHAINS)
    float xl[kMaxR][kChains] = {};
#endif
    float x[kMaxR][kChains];
#pragma unroll
    for (int h = 0; h < kMaxR; ++h)
#pragma unroll
      for (int e = 0; e < kChains; ++e) x[h][e] = 0.0f;
    if (kvalid) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const blk_half8 kh = Codec::eighth(kd, j);
#pragma unroll
        for (int h = 0; h < kMaxR; ++h) {
          if (h >= R) continue;
          // The queries are read from LDS when they are used: without this the compiler loads them all early and spills.
          if constexpr (kMaxR > 1) __asm__ volatile("" ::: "memory");
          const blk_half8 qh = *reinterpret_cast<const blk_half8*>(&q_lds[h][sg * 64 + j * 8]);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
#if !defined(TS_ATTN_FOUR_CHAINS)
            const float a = static_cast<float>(qh[2 * e]) * static_cast<float>(kh[2 * e]);
            const float c = static_cast<float>(qh[2 * e + 1]) * static_cast<float>(kh[2 * e + 1]);
            two_sum(x[h][e % kChains], xl[h][e % kChains], a);
            two_sum(x[h][e % kChains], xl[h][e % kChains], c);
#else
            x[h][e] = blk_dot2(blk_half2{qh[2 * e], qh[2 * e + 1]}, blk_half2{kh[2 * e], kh[2 * e + 1]}, x[h][e]);
#endif
          }
        }
      }
    }
    // -- online softmax
    float pw[kMaxR];
#pragma unroll
    for (int h = 0; h < kMaxR; ++h) {
      pw[h] = 0.0f;
      if (h >= R) continue;
#if !defined(TS_ATTN_FOUR_CHAINS)
      float y = x[h][0], yl = xl[h][0];
#pragma unroll
      for (int e = 1; e < kChains; ++e) {
        yl += xl[h][e];
        two_sum(y, yl, x[h][e]);
      }
#pragma unroll
      for (int q = 1; q < kMaxSegs; q <<= 1)
        if (q < segs) {
          const float other = ts_shfl_xor(y, q), ol = ts_shfl_xor(yl, q);
          // in the same order on both lanes of a pair, so every lane of the key ends with the same bits
          const bool up = (lane & q) != 0;
          float a = up ? other : y;
          float al = up ? ol + yl : yl + ol;
          two_sum(a, al, up ? y : other);
          y = a;
          yl = al;
        }
      y = y + yl;
#else
      float y = (x[h][0] + x[h][1]) + (x[h][2] + x[h][3]);
#pragma unroll
      for (int q = 1; q < kMaxSegs; q <<= 1)
        if (q < segs) y += ts_shfl_xor(y, q);
#endif
      y = kvalid ? (y * ks) * scale : -INFINITY;
      float bm = y;
#pragma unroll
      for (int q = 2; q < 32; q <<= 1)
        if (q >= segs) bm = fmaxf(bm, ts_shfl_xor(bm, q));
      const float mn = fmaxf(m[h], bm);
      const float alpha = m[h] == -INFINITY ? 0.0f : __expf(m[h] - mn);
      m[h] = mn;
      pw[h] = y == -INFINITY ? 0.0f : __expf(y - mn);
      l[h] = l[h] * alpha + (sg == 0 ? pw[h] : 0.0f);
#pragma unroll
      for (int e = 0; e < 8; ++e) o[h][e] *= alpha;
    }
    // -- o += weight * value
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int src = segs * (vr * i + kp);
#if defined(TS_ATTN_KV)
      const blk_half8 vh = Codec::values(vd[i], dc);
#else
      const blk_half8 vh = Codec::values(vd[i]);
#endif
      float wt[kMaxR];
#pragma unroll
      for (int h = 0; h < kMaxR; ++h) wt[h] = h < R ? ts_shfl(pw[h], src) * vs[i] : 0.0f;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float v = static_cast<float>(vh[e]);
#pragma unroll
        for (int h = 0; h < kMaxR; ++h)
          if (h < R) o[h][e] += wt[h] * v;
      }
    }
  }

  // ---- merge the lanes of a wave, then the waves ---------------------------------------------------------------------
  const int RD = R * D;
  const bool pairs = kWaves * RD > kMergeFloats;  // two waves share a slot: the even one adds the odd one's first
  const int slot = pairs ? wave >> 1 : wave;
#pragma unroll
  for (int h = 0; h < kMaxR; ++h) {
    if (h >= R) continue;
    if (D < 256) {
#pragma unroll
      for (int e = 0; e < 8; ++e) o[h][e] += ts_shfl_xor(o[h][e], 16);
    }
    l[h] = ts_warp_sum(l[h]);
  }
  const bool writes = kp == 0;
  if ((kWaves / 2) * RD > kMergeFloats) {
    // R > 6 with D = 256 (e.g. Qwen4 16Q/2KV, R=8, D=256): merge one query head at a time in 16 KiB of wo_lds.
    const int nslots = min(units, kWaves);
    for (int h = 0; h < R; ++h) {
      if (lane == 0) {
        wm_lds[wave][0] = m[h];
        wl_lds[wave][0] = l[h];
      }
#pragma unroll
      for (int e = 0; e < 8; ++e)
        if (writes) wo_lds[wave * D + dc * 8 + e] = o[h][e];
      ts_barrier();
      if (tid < D) {
        const int d = tid;
        float ms = -INFINITY;
        for (int i = 0; i < nslots; ++i) ms = fmaxf(ms, wm_lds[i][0]);
        float acc = 0.0f, ls = 0.0f;
        for (int i = 0; i < nslots; ++i) {
          const float mi = wm_lds[i][0];
          const float f = mi == -INFINITY ? 0.0f : __expf(mi - ms);
          acc += wo_lds[i * D + d] * f;
          ls += wl_lds[i][0] * f;
        }
        const int hq = g * R_full + h_off + h;
        if (p.nsplit == 1) {
          const float ov = acc / ls;
          if (!blk_finite(ov)) blk_set_error(p.error, seq, model::kErrNonFinite);
          p.out[static_cast<size_t>(t) * S::out_ld(p) + hq * D + d] = blk_to_bf16(ov);
        } else {
          float* part = p.part + ((static_cast<size_t>(b) * (G * R_full) + hq) * p.nsplit + s) * (D + kPartHead);
          if (d == 0) {
            part[0] = ms;
            part[1] = ls;
          }
          part[kPartHead + d] = acc;
        }
      }
      ts_barrier();
    }
    return;
  }
  if (pairs) {
    if (wave & 1) {
#pragma unroll
      for (int h = 0; h < kMaxR; ++h) {
        if (h >= R) continue;
        if (lane == 0) {
          wm_lds[wave][h] = m[h];
          wl_lds[wave][h] = l[h];
        }
#pragma unroll
        for (int e = 0; e < 8; ++e)
          if (writes) wo_lds[(slot * R + h) * D + dc * 8 + e] = o[h][e];
      }
    }
    ts_barrier();
    if (!(wave & 1)) {
#pragma unroll
      for (int h = 0; h < kMaxR; ++h) {
        if (h >= R) continue;
        const float m2 = wm_lds[wave + 1][h], l2 = wl_lds[wave + 1][h];
        const float mn = fmaxf(m[h], m2);
        const float f1 = m[h] == -INFINITY ? 0.0f : __expf(m[h] - mn), f2 = m2 == -INFINITY ? 0.0f : __expf(m2 - mn);
        m[h] = mn;
        l[h] = l[h] * f1 + l2 * f2;
#pragma unroll
        for (int e = 0; e < 8; ++e)
          if (writes) o[h][e] = o[h][e] * f1 + wo_lds[(slot * R + h) * D + dc * 8 + e] * f2;
      }
    }
  }
  if ((!pairs && wave < units) || (pairs && !(wave & 1))) {
#pragma unroll
    for (int h = 0; h < kMaxR; ++h) {
      if (h >= R) continue;
      if (lane == 0) {  // by wave, not by slot: in a pair the neighbours still read theirs
        wm_lds[wave][h] = m[h];
        wl_lds[wave][h] = l[h];
      }
#pragma unroll
      for (int e = 0; e < 8; ++e)
        if (writes) wo_lds[(slot * R + h) * D + dc * 8 + e] = o[h][e];
    }
  }
  ts_barrier();

  // ---- the output (one split) or a partial for the combine -----------------------------------------------------------
  constexpr int kMaxOutPasses = (kMaxRD + kThreads - 1) / kThreads;
  const int wstep = pairs ? 2 : 1;
  const int slots = min(units, pairs ? kWaves / 2 : kWaves);
  for (int j = 0; j < kMaxOutPasses; ++j) {
    const int e = tid + j * kThreads;
    if (e >= RD) break;
    const int h = e >> log2d, d = e & (D - 1);
    float ms = -INFINITY;
    for (int i = 0; i < slots; ++i) ms = fmaxf(ms, wm_lds[i * wstep][h]);
    float acc = 0.0f, ls = 0.0f;
    for (int i = 0; i < slots; ++i) {
      const float mi = wm_lds[i * wstep][h];
      const float f = mi == -INFINITY ? 0.0f : __expf(mi - ms);
      acc += wo_lds[i * RD + e] * f;
      ls += wl_lds[i * wstep][h] * f;
    }
    const int hq = g * R_full + h_off + h;
    if (p.nsplit == 1) {
      const float ov = acc / ls;
      if (!blk_finite(ov)) blk_set_error(p.error, seq, model::kErrNonFinite);
      p.out[static_cast<size_t>(t) * S::out_ld(p) + hq * D + d] = blk_to_bf16(ov);
    } else {
      float* part = p.part + ((static_cast<size_t>(b) * (G * R_full) + hq) * p.nsplit + s) * (D + kPartHead);
      if (d == 0) {
        part[0] = ms;
        part[1] = ls;
      }
      part[kPartHead + d] = acc;
    }
  }
}

// Merges the splits of one (batch row, query head) in split order; a lane takes one channel (D <= 512 lanes).
template <class S, int kLaunchThreads = S::kMaxD>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kLaunchThreads) combine_kernel(Params p) {
  const int R = S::R(p), D = S::D(p), G = S::G(p);
  const int b = static_cast<int>(blockIdx.x), hq = static_cast<int>(blockIdx.y), d = static_cast<int>(threadIdx.x);
  const int seq = p.row_seq[b];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int pos = p.row_npast[b];
  const int nsr = pos / S::chunk(p) + 1;
  if (pos < 0 || nsr > p.nsplit || pos >= p.blocks_per_seq * kKvBlockTokens || pos >= p.cap[seq]) return;
  const int t = p.row_tok0[b];
  const size_t stride = D + kPartHead;
  const float* part = p.part + (static_cast<size_t>(b) * (G * R) + hq) * p.nsplit * stride;
  float mf = -INFINITY;
  for (int s = 0; s < nsr; ++s) mf = fmaxf(mf, part[s * stride]);
  float l = 0.0f, acc = 0.0f;
  for (int s = 0; s < nsr; ++s) {
    const float ms = part[s * stride];
    const float f = ms == -INFINITY ? 0.0f : __expf(ms - mf);
    l += part[s * stride + 1] * f;
    acc += part[s * stride + kPartHead + d] * f;
  }
  const float ov = acc / l;
  if (!blk_finite(ov)) blk_set_error(p.error, seq, model::kErrNonFinite);
  p.out[static_cast<size_t>(t) * S::out_ld(p) + hq * D + d] = blk_to_bf16(ov);
}

#if !defined(TS_ATTN_FIXED_NS)
// Dedicated decode kernel for head_dim = 512 (e.g. Gemma 4 global attention: 32 Q / 4 KV, R = 8, D = 512).
// 512 threads = 16 waves; each wave processes 4 keys at a time (8 segments of 64 channels per key) and
// accumulates 16 value channels per lane (32 * 16 = 512). Merges 1 query head at a time through 32 KiB LDS.
template <class Codec>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) decode_d512_kernel(Params p) {
  constexpr int D = 512;
  constexpr int kMaxR = kMaxQueriesPerGroup;
#if defined(TS_ATTN_KV)
  constexpr bool kStats = Codec::kKeyStats || Codec::kValueStats;
  __shared__ __attribute__((aligned(16))) typename Codec::KeyCode knew[D];
  __shared__ __attribute__((aligned(16))) typename Codec::ValueCode vnew[D];
  __shared__ float new_scale[kStats ? 2 : 1];
  __shared__ uint32_t max_bits[kStats ? 2 : 1][D / 32];
#else
  __shared__ __attribute__((aligned(16))) typename Codec::Code knew[D], vnew[D];
#endif
  __shared__ __attribute__((aligned(16))) ts_f16 q_lds[kMaxR][D];
  __shared__ __attribute__((aligned(16))) float wo_lds[kWaves][D];
  __shared__ float wm_lds[kWaves][kMaxR], wl_lds[kWaves][kMaxR];
  __shared__ float red[kMaxR + 2][D / 32];
  __shared__ int blk_id[kAttnMaxChunk / kKvBlockTokens];

  const int b = static_cast<int>(ts_block_x()), g = static_cast<int>(ts_block_y()), s = static_cast<int>(ts_block_z());
  const int tid = static_cast<int>(ts_thread_x()), lane = tid & 31, wave = tid >> 5;
  const int seq = p.row_seq[b];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int R = p.R, G = p.G, chunk = p.chunk;
  const int pos = p.row_npast[b];
  const int t = p.row_tok0[b];
  const int nsr = pos / chunk + 1;
  if (pos < 0 || nsr > p.nsplit || pos >= p.blocks_per_seq * kKvBlockTokens) {
    if (g == 0 && s == 0 && tid == 0) blk_set_error(p.error, seq, model::kErrPastCap);
    return;
  }
  if (s >= nsr) return;
  const int cap = p.cap[seq];
  const int lo = p.window > 0 ? max(0, pos - p.window + 1) : 0;
  const int kb = max(s * chunk, lo & ~(kKvBlockTokens - 1)), ke = min(s * chunk + chunk, pos + 1);
  const bool last = s == nsr - 1;
  const uint16_t* row = p.qkv + static_cast<size_t>(t) * p.qkv_ld;
  const int blk0 = kb / kKvBlockTokens, nblk = kb < ke ? ((ke - 1) / kKvBlockTokens - blk0 + 1) : 0;

  for (int i = tid; i < nblk; i += kThreads)
    blk_id[i] = kv_block_id(p.table, p.num_blocks, p.layers, p.layer, p.blocks_per_seq, seq, kb + i * kKvBlockTokens);

  // Each of the 512 threads owns channel ci = tid for every vector (k, v, q[0..R-1]).
  const int ci = tid;
  const int rot_dim = p.rot_dim, half = rot_dim >> 1;
  const bool do_rot = ci < rot_dim;
  const int cp = do_rot ? rope_partner(ci, half) : ci;
  const int pair = ci < half ? ci : ci - half;
  const int axis = (pair % 3 == 1 && pair < 33) ? 1 : (pair % 3 == 2 && pair < 30) ? 2 : 0;
  const int32_t rpos = p.pos3 ? p.pos3[3 * t + axis] : p.tok_pos[t];
  const RopeCs cs = do_rot ? rope_cs(p.turns[pair], rpos) : RopeCs{1.0f, 0.0f};
  const float gbias = p.gain_bias;
  const float qg = p.q_gain ? blk_bf16(p.q_gain[ci]) + gbias : 1.0f;
  const float qgp = p.q_gain ? blk_bf16(p.q_gain[cp]) + gbias : 1.0f;
  const float kg = p.k_gain ? blk_bf16(p.k_gain[ci]) + gbias : 1.0f;
  const float kgp = p.k_gain ? blk_bf16(p.k_gain[cp]) + gbias : 1.0f;

  // Pass 1: compute norm squares for K, V, and Q[0..R-1].
  float uk = blk_bf16(row[p.k_off + g * D + ci]), wk = do_rot ? blk_bf16(row[p.k_off + g * D + cp]) : 0.0f;
  float uv = blk_bf16(row[p.v_off + g * D + ci]);
  {
    const float sk = ts_warp_sum(attn_square(uk));
    const float sv = ts_warp_sum(attn_square(uv));
    if (lane == 0) {
      red[0][wave] = sk;
      red[1][wave] = sv;
    }
  }
  float uq[kMaxR], wq[kMaxR];
  for (int h = 0; h < R; ++h) {
    const uint16_t* qb = row + p.q_off + (g * R + h) * D;
    uq[h] = blk_bf16(qb[ci]);
    wq[h] = do_rot ? blk_bf16(qb[cp]) : 0.0f;
    const float sq = ts_warp_sum(attn_square(uq[h]));
    if (lane == 0) red[2 + h][wave] = sq;
  }
  ts_barrier();
  if (pos >= cap) {
    if (g == 0 && s == 0 && tid == 0) blk_set_error(p.error, seq, model::kErrPastCap);
    return;
  }
  uint32_t bad = 0;
  uint8_t* wblk = nullptr;
  if (last) {
    const int id = blk_id[nblk - 1];
    if (id >= 0) wblk = p.pool + static_cast<size_t>(id) * p.block_bytes;
    else if (tid == 0) bad |= model::kErrKvBlockMissing;
  }

  // Normalize + rotate K, V, Q.
  float xk = uk;
  {
    float own = uk, partner = wk;
    if (p.k_gain) {
      float ss = 0.0f;
#pragma unroll
      for (int i = 0; i < D / 32; ++i) ss += red[0][i];
      const float r = attn_norm_factor(ss, D, p.eps);
      own = attn_norm_apply(own, r, kg);
      partner = attn_norm_apply(partner, r, kgp);
    }
    xk = do_rot ? rope_rotate(cs, ci >= half, own, partner) : own;
  }
  float xv = uv;
  if (p.v_norm) {
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < D / 32; ++i) ss += red[1][i];
    xv = xv * attn_norm_factor(ss, D, p.eps);
  }
#if defined(TS_ATTN_KV)
  if constexpr (Codec::kPairScales) xk = Codec::scaled_key(xk, p.pair_scales[ci]);
  if constexpr (Codec::kHadamard) xk = kv_fwht32(xk, ci);
#endif
  for (int h = 0; h < R; ++h) {
    float own = uq[h], partner = wq[h];
    if (p.q_gain) {
      float ss = 0.0f;
#pragma unroll
      for (int i = 0; i < D / 32; ++i) ss += red[2 + h][i];
      const float r = attn_norm_factor(ss, D, p.eps);
      own = attn_norm_apply(own, r, qg);
      partner = attn_norm_apply(partner, r, qgp);
    }
    float xq = do_rot ? rope_rotate(cs, ci >= half, own, partner) : own;
#if defined(TS_ATTN_KV)
    if constexpr (Codec::kPairScales) xq = kv_f32_product(xq, p.pair_scales[ci]);
    if constexpr (Codec::kHadamard) xq = kv_fwht32(xq, ci);
#endif
    const uint16_t hb = blk_to_f16(xq);
    if ((hb & 0x7c00u) == 0x7c00u) bad |= model::kErrNonFinite;
    q_lds[h][ci] = ts_bit_cast<ts_f16>(hb);
    if (p.q_codes && last) p.q_codes[(static_cast<size_t>(b) * G * R + g * R + h) * D + ci] = hb;
  }
#if defined(TS_ATTN_KV)
  if constexpr (kStats) {
    const uint32_t mk = kv_wave_max(kv_abs_bits(xk));
    const uint32_t mv = kv_wave_max(kv_abs_bits(xv));
    if (lane == 0) {
      max_bits[0][wave] = mk;
      max_bits[1][wave] = mv;
    }
    ts_barrier();
    uint32_t gmk = 0, gmv = 0;
#pragma unroll
    for (int i = 0; i < D / 32; ++i) {
      gmk = kv_umax(gmk, max_bits[0][i]);
      gmv = kv_umax(gmv, max_bits[1][i]);
    }
    bad |= kv_store_lane<Codec>(xk, ci, false, gmk, wblk, G, D, g, pos % kKvBlockTokens, knew, vnew, new_scale);
    bad |= kv_store_lane<Codec>(xv, ci, true, gmv, wblk, G, D, g, pos % kKvBlockTokens, knew, vnew, new_scale);
  } else {
    const typename Codec::Code ck = Codec::encode(xk), cv = Codec::encode(xv);
    if (Codec::bad(ck) || Codec::bad(cv)) bad |= model::kErrNonFinite;
    knew[ci] = ck;
    vnew[ci] = cv;
    if (wblk) {
      reinterpret_cast<typename Codec::Code*>(wblk + Codec::group_offset(G, D, false, g, pos % kKvBlockTokens))[ci] = ck;
      reinterpret_cast<typename Codec::Code*>(wblk + Codec::group_offset(G, D, true, g, pos % kKvBlockTokens))[ci] = cv;
    }
  }
#else
  {
    const typename Codec::Code ck = Codec::encode(xk), cv = Codec::encode(xv);
    if (Codec::bad(ck) || Codec::bad(cv)) bad |= model::kErrNonFinite;
    knew[ci] = ck;
    vnew[ci] = cv;
    if (wblk) {
      reinterpret_cast<typename Codec::Code*>(wblk + Codec::group_offset(G, D, false, g, pos % kKvBlockTokens))[ci] = ck;
      reinterpret_cast<typename Codec::Code*>(wblk + Codec::group_offset(G, D, true, g, pos % kKvBlockTokens))[ci] = cv;
    }
  }
#endif
  if (bad) blk_set_error(p.error, seq, bad);
  ts_barrier();

  // Attention loop: 4 keys per wave (segs = 8, kk = lane >> 3, sg = lane & 7).
  // Values: lane l owns 16 channels [16*l .. 16*l + 15] (two Raw8 chunks: 2*l and 2*l + 1).
  constexpr int N = 4;
  const int kk = lane >> 3, sg = lane & 7;
  const float scale = p.scale;
  float m[kMaxR], l[kMaxR], o[kMaxR][16];
  for (int h = 0; h < kMaxR; ++h) {
    m[h] = -INFINITY;
    l[h] = 0.0f;
#pragma unroll
    for (int e = 0; e < 16; ++e) o[h][e] = 0.0f;
  }
  const int units = kb < ke ? ((ke - kb + N - 1) / N) : 0;
  for (int un = wave; un < units; un += kWaves) {
    const int k0 = kb + un * N;
    const int id = blk_id[(un * N) / kKvBlockTokens];
    const uint8_t* base = id >= 0 ? p.pool + static_cast<size_t>(id) * p.block_bytes : nullptr;
    if (!base && lane == 0 && k0 < pos) blk_set_error(p.error, seq, model::kErrKvBlockMissing);
    const int s0 = k0 % kKvBlockTokens;
    const int kpos = k0 + kk;
    const bool kvalid = kpos >= lo && kpos < ke && (kpos == pos || base);
    typename Codec::Raw64 kd;
    float ks = 1.0f;
    if (kvalid) {
      if (kpos == pos) {
#if defined(TS_ATTN_KV)
        kd = Codec::key_own(knew, sg);
        if constexpr (Codec::kKeyScale) ks = new_scale[0];
#else
        kd = Codec::load64(reinterpret_cast<const uint8_t*>(knew), sg);
#endif
      } else {
#if defined(TS_ATTN_KV)
        kd = Codec::key_load(base, G, D, g, s0 + kk, sg);
        ks = Codec::key_scale(base, G, D, g, s0 + kk);
#else
        kd = Codec::load64(base + Codec::group_offset(G, D, false, g, s0 + kk), sg);
        ks = Codec::group_scale(base, G, D, false, g, s0 + kk);
#endif
      }
    }
    float dot[kMaxR];
    for (int h = 0; h < R; ++h) dot[h] = 0.0f;
    if (kvalid) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const blk_half8 kh = Codec::eighth(kd, j);
        for (int h = 0; h < R; ++h) {
          __asm__ volatile("" ::: "memory");
          const blk_half8 qh = *reinterpret_cast<const blk_half8*>(&q_lds[h][sg * 64 + j * 8]);
#pragma unroll
          for (int e = 0; e < 4; ++e)
            dot[h] = blk_dot2(blk_half2{qh[2 * e], qh[2 * e + 1]}, blk_half2{kh[2 * e], kh[2 * e + 1]}, dot[h]);
        }
      }
    }
    float pw[kMaxR];
    for (int h = 0; h < R; ++h) {
      float dsum = dot[h];
      dsum += ts_shfl_xor(dsum, 1);
      dsum += ts_shfl_xor(dsum, 2);
      dsum += ts_shfl_xor(dsum, 4);
      const float sc = kvalid ? (dsum * ks * scale) : -INFINITY;
      float bm = sc;
      bm = fmaxf(bm, ts_shfl_xor(bm, 8));
      bm = fmaxf(bm, ts_shfl_xor(bm, 16));
      const float mn = fmaxf(m[h], bm);
      const float alpha = (m[h] == -INFINITY) ? 0.0f : __expf(m[h] - mn);
      m[h] = mn;
      pw[h] = (sc == -INFINITY) ? 0.0f : __expf(sc - mn);
      l[h] = l[h] * alpha + (sg == 0 ? pw[h] : 0.0f);
#pragma unroll
      for (int e = 0; e < 16; ++e) o[h][e] *= alpha;
    }
    // Value accumulation for the N = 4 keys.
#pragma unroll
    for (int ki = 0; ki < N; ++ki) {
      const int vp = k0 + ki;
      if (vp < lo || vp >= ke) continue;
      float vs = 1.0f;
      blk_half8 vh0, vh1;
      if (vp == pos) {
#if defined(TS_ATTN_KV)
        vh0 = Codec::values(Codec::value_own(vnew, 2 * lane), 2 * lane);
        vh1 = Codec::values(Codec::value_own(vnew, 2 * lane + 1), 2 * lane + 1);
        if constexpr (Codec::kValueScale) vs = new_scale[1];
#else
        vh0 = Codec::values(Codec::load8(reinterpret_cast<const uint8_t*>(vnew), 2 * lane));
        vh1 = Codec::values(Codec::load8(reinterpret_cast<const uint8_t*>(vnew), 2 * lane + 1));
#endif
      } else if (base) {
#if defined(TS_ATTN_KV)
        vh0 = Codec::values(Codec::value_load(base, G, D, g, s0 + ki, 2 * lane), 2 * lane);
        vh1 = Codec::values(Codec::value_load(base, G, D, g, s0 + ki, 2 * lane + 1), 2 * lane + 1);
        vs = Codec::value_scale(base, G, D, g, s0 + ki);
#else
        vh0 = Codec::values(Codec::load8(base + Codec::group_offset(G, D, true, g, s0 + ki), 2 * lane));
        vh1 = Codec::values(Codec::load8(base + Codec::group_offset(G, D, true, g, s0 + ki), 2 * lane + 1));
        vs = Codec::group_scale(base, G, D, true, g, s0 + ki);
#endif
      } else {
        continue;
      }
      for (int h = 0; h < R; ++h) {
        const float wt = ts_shfl(pw[h], ki * 8) * vs;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          o[h][e] += wt * static_cast<float>(vh0[e]);
          o[h][8 + e] += wt * static_cast<float>(vh1[e]);
        }
      }
    }
  }

  // Merge waves one head at a time through wo_lds[16][512].
  for (int h = 0; h < R; ++h) {
    l[h] = ts_warp_sum(l[h]);
    if (lane == 0) {
      wm_lds[wave][h] = m[h];
      wl_lds[wave][h] = l[h];
    }
  }
  const int slots = min(units, kWaves);
  for (int h = 0; h < R; ++h) {
    ts_barrier();
#pragma unroll
    for (int e = 0; e < 16; ++e) wo_lds[wave][lane * 16 + e] = o[h][e];
    ts_barrier();
    float ms = -INFINITY;
    for (int i = 0; i < slots; ++i) ms = fmaxf(ms, wm_lds[i][h]);
    float acc = 0.0f, ls = 0.0f;
    for (int i = 0; i < slots; ++i) {
      const float mi = wm_lds[i][h];
      const float f = mi == -INFINITY ? 0.0f : __expf(mi - ms);
      acc += wo_lds[i][ci] * f;
      ls += wl_lds[i][h] * f;
    }
    const int hq = g * R + h;
    if (p.nsplit == 1) {
      const float ov = acc / ls;
      if (!blk_finite(ov)) blk_set_error(p.error, seq, model::kErrNonFinite);
      p.out[static_cast<size_t>(t) * p.out_ld + hq * D + ci] = blk_to_bf16(ov);
    } else {
      float* part = p.part + ((static_cast<size_t>(b) * (G * R) + hq) * p.nsplit + s) * (D + kPartHead);
      if (ci == 0) {
        part[0] = ms;
        part[1] = ls;
      }
      part[kPartHead + ci] = acc;
    }
  }
}

Status launch_d512(backend::Stream& stream, const Params& p) {
  const dim3 grid(static_cast<unsigned>(p.rows), static_cast<unsigned>(p.G), static_cast<unsigned>(p.nsplit));
#if defined(TS_ATTN_KV)
  Status st = TS_LAUNCH((decode_d512_kernel<TS_ATTN_KV>), grid, dim3(kThreads), 0, stream, p);
#else
  Status st = TS_LAUNCH((decode_d512_kernel<KvFp16>), grid, dim3(kThreads), 0, stream, p);
#endif
  if (!st.is_ok() || p.nsplit == 1) return st;
  return TS_LAUNCH((combine_kernel<Shape<0, 0>, 512>), dim3(static_cast<unsigned>(p.rows), static_cast<unsigned>(p.G * p.R)),
                   dim3(static_cast<unsigned>(p.D)), 0, stream, p);
}
#endif

template <class S>
Status launch(backend::Stream& stream, const Params& p) {
  const int r_sub_groups = (p.R + S::kMaxR - 1) / S::kMaxR;
  const dim3 grid(static_cast<unsigned>(p.rows), static_cast<unsigned>(p.G * r_sub_groups), static_cast<unsigned>(p.nsplit));
  size_t dyn_smem = 0;
#if defined(TS_DEVICE_CUDA)
  constexpr int kMaxRD = S::kMaxR * S::kMaxD;
  constexpr int kMergeLds = kWaves * kMaxRD < kMergeFloats ? kWaves * kMaxRD : kMergeFloats;
  dyn_smem = static_cast<size_t>(kMergeLds) * sizeof(float);
  static std::atomic<uint32_t> smem_inited{0};
  int dev_id = 0;
  const cudaError_t dev_err = cudaGetDevice(&dev_id);
  if (dev_err != cudaSuccess) {
    return device_error("attn_decode: cudaGetDevice failed: %s", cudaGetErrorString(dev_err));
  }
  const uint32_t bit = (dev_id >= 0 && dev_id < 32) ? (1u << dev_id) : 0u;
  if (bit == 0u || (smem_inited.load(std::memory_order_acquire) & bit) == 0u) {
#if defined(TS_ATTN_KV)
    const cudaError_t err = cudaFuncSetAttribute(decode_kernel<S, TS_ATTN_KV>,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                 static_cast<int>(dyn_smem));
#else
    const cudaError_t err = cudaFuncSetAttribute(decode_kernel<S, KvFp16>,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                 static_cast<int>(dyn_smem));
#endif
    if (err != cudaSuccess) {
      return device_error("attn_decode: cudaFuncSetAttribute(MaxDynamicSharedMemorySize=%zu) failed: %s",
                          dyn_smem, cudaGetErrorString(err));
    }
    if (bit != 0u) smem_inited.fetch_or(bit, std::memory_order_release);
  }
#endif
#if defined(TS_ATTN_KV)
  Status st = TS_LAUNCH((decode_kernel<S, TS_ATTN_KV>), grid, dim3(kThreads), dyn_smem, stream, p);
#else
  Status st = TS_LAUNCH((decode_kernel<S, KvFp16>), grid, dim3(kThreads), dyn_smem, stream, p);
#endif
  if (!st.is_ok() || p.nsplit == 1) return st;
  return TS_LAUNCH((combine_kernel<S>), dim3(static_cast<unsigned>(p.rows), static_cast<unsigned>(p.G * p.R)),
                   dim3(static_cast<unsigned>(p.D)), 0, stream, p);
}

Params make_params(const AttnShape& shape, const AttnOptions& o, const AttnArgs& a) {
  Params p{};
  p.row_seq = a.step.row_seq;
  p.row_npast = a.step.row_npast;
  p.row_tok0 = a.step.row_tok0;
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
  p.D = shape.head_dim;
  const int qdim = shape.heads * shape.head_dim, kdim = shape.kv_heads * shape.head_dim;
  p.qkv = a.qkv;
  p.qkv_ld = a.qkv_ld ? a.qkv_ld : qdim + 2 * kdim;
  p.q_off = a.q_off;
  p.k_off = a.k_off >= 0 ? a.k_off : qdim;
  p.v_off = a.v_off >= 0 ? a.v_off : qdim + kdim;
  p.q_gain = a.q_gain;
  p.k_gain = a.k_gain;
  p.turns = a.rope;
  p.part = a.workspace;
  p.out = a.out;
  p.q_codes = a.q_codes;
  p.out_ld = a.out_ld ? a.out_ld : qdim;
  p.scale = o.score_scale > 0 ? o.score_scale : static_cast<float>(1.0 / sqrt(static_cast<double>(shape.head_dim)));
  p.eps = static_cast<float>(o.norm_eps);
  p.gain_bias = o.norm_gain_bias;
  p.rot_dim = o.rot_dim ? o.rot_dim : shape.head_dim;
  p.window = o.sliding_window;
  p.v_norm = o.v_norm;
  p.rows = a.step.rows;
  p.chunk = o.chunk ? o.chunk : kAttnChunk;
  p.nsplit = backend::div_up(a.step.kv_len, p.chunk);
  return p;
}

}  // namespace

#if defined(TS_ATTN_FIXED_NS) && defined(TS_ATTN_KV)
Status attn_decode_kv(backend::Stream& stream, const AttnShape& shape, const AttnOptions& options, const AttnArgs& args,
                      const AttnKvArgs& kv) {
  Params p = make_params(shape, options, args);
  p.pair_scales = kv.pair_scales;
  return launch<Shape<TS_ATTN_FIXED_HQ / TS_ATTN_FIXED_HKV, TS_ATTN_FIXED_D>>(stream, p);
}
}  // namespace TS_ATTN_FIXED_NS
#elif defined(TS_ATTN_FIXED_NS)
Status attn_decode(backend::Stream& stream, const AttnShape& shape, const AttnOptions& options, const AttnArgs& args) {
  return launch<Shape<TS_ATTN_FIXED_HQ / TS_ATTN_FIXED_HKV, TS_ATTN_FIXED_D>>(stream, make_params(shape, options, args));
}
}  // namespace TS_ATTN_FIXED_NS
#elif defined(TS_ATTN_KV)
Status attn_decode_kv(backend::Stream& stream, const AttnShape& shape, const AttnOptions& options, const AttnArgs& args,
                      const AttnKvArgs& kv) {
  Params p = make_params(shape, options, args);
  p.pair_scales = kv.pair_scales;
#if defined(TS_ATTN_PREFETCH)
  if (kv.prefetch && kv.prefetch->weights && !(reinterpret_cast<uintptr_t>(kv.prefetch->weights) & 15u) &&
      p.nsplit == 1 && p.rows == 1 && p.D == 256 && p.R == 8 && p.G == 2 &&
      !p.q_codes && p.out && p.out_ld >= 4096 && p.block_bytes >= KvTurbo4::block_bytes(2, 256)) {
    p.weights = static_cast<const ts_u32x4*>(kv.prefetch->weights);
    const dim3 grid(1, 16 + kOutputPrefetchRows / 4);
    TS_RETURN_IF_ERROR(TS_LAUNCH((decode_kernel<Shape<0, 256, 1>, TS_ATTN_KV, true>), grid, dim3(kThreads), 0, stream, p));
    kv.prefetch->launched = true;
    return Status::ok();
  }
#endif
  if (p.D == 512) return launch_d512(stream, p);
  // At low CTA count (short/medium context, small batch), split Q-heads 1-per-CTA for higher SM occupancy,
  // 3x smaller LDS (no wave-pair merge), and zero register spills while KV stays L2-resident.
  if (p.R > 1 && p.rows * p.G * p.nsplit < 32) {
    if (p.D == 256) return launch<Shape<0, 256, 1>>(stream, p);
    if (p.D == 128) return launch<Shape<0, 128, 1>>(stream, p);
  }
  return launch<Shape<0, 0>>(stream, p);
}
}  // namespace TS_ATTN_KV_NS
#else

Status attn_decode(backend::Stream& stream, const AttnShape& shape, const AttnOptions& options, const AttnArgs& args) {
  TS_RETURN_IF_ERROR(attn_check(shape, options, args));
#if !defined(TS_ATTN_FOUR_CHAINS)
  if (options.build == AttnBuild::kAuto || options.build == AttnBuild::kCopy) {
    const std::string copy = attn_copy(shape, options, args);
    if (copy == "32x8x128") return copy_32x8x128::attn_decode(stream, shape, options, args);
    if (copy == "16x8x128") return copy_16x8x128::attn_decode(stream, shape, options, args);
    if (options.build == AttnBuild::kCopy) return unimplemented("attention: no exact copy for this step");
  }
#endif
  const Params p = make_params(shape, options, args);
  if (p.D == 512) return launch_d512(stream, p);
  if (options.build != AttnBuild::kRuntime) {
#define TS_ATTN_CLASS(r, d) \
  if (p.R == r && p.D == d) return launch<Shape<r, d>>(stream, p);
#include "blocks/attn_decode_classes.inc"
#undef TS_ATTN_CLASS
    if (options.build == AttnBuild::kClass) return unimplemented("attention: no compiled class for this shape");
  }
  if (p.R > 1 && p.rows * p.G * p.nsplit < 32) {
    if (p.D == 256) return launch<Shape<0, 256, 1>>(stream, p);
    if (p.D == 128) return launch<Shape<0, 128, 1>>(stream, p);
  }
  return launch<Shape<0, 0>>(stream, p);
}
#if defined(TS_ATTN_FOUR_CHAINS)
}  // namespace four_chains
#endif
#endif

}  // namespace blocks
}  // namespace ts
