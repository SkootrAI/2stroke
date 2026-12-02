// Device building blocks of the misc kernels, for fusion into other kernel families (attn::out_proj
// fuses the attn_sconv step, moe::route the MLP-side depth read + mlp_norm, moe::combine the mlp_sconv
// step). Include from .hip files only.
//
// Row work convention: one workgroup of kRowThreads = 256 threads owns one 2304-wide token row; thread
// `tid` holds channels c = tid + 256 * i for i < kPerThread = 9 (coalesced loads). Every reduction is a
// fixed-order tree (warp butterfly, then the 8 warp partials in warp order), so results are
// deterministic. Where the reference applies separate fp32 operations (gates, norms, convs),
// the helpers use explicitly rounded operations (__fmul_rn / __fadd_rn ...) so the compiler cannot
// contract them into FMAs; only dot products (backend-defined order) use FMA.
#pragma once

#include <cstdint>

#include "backend/device_compat.h"
#include "blocks/inkling2/layout.h"

namespace ts {
namespace kernels {
namespace misc {
namespace dev {

constexpr int kRowThreads = 256;
constexpr int kRowWarps = kRowThreads / TS_WARP_SIZE;
constexpr int kPerThread = model::kHidden / kRowThreads;  // 9
static_assert(kPerThread * kRowThreads == model::kHidden, "row split");

// ---- scalars ---------------------------------------------------------------------------------------
TS_DEVICE float bf16_to_float(uint32_t b) { return __uint_as_float(b << 16); }
// Round to nearest even (the host rule of kernels/dense/dense_format.h and src/ref/numeric.h).
TS_DEVICE uint16_t float_to_bf16(float f) {
  uint32_t x = __float_as_uint(f);
  if ((x & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((x >> 16) | 0x40u);
  x += 0x7fffu + ((x >> 16) & 1u);
  return static_cast<uint16_t>(x >> 16);
}
TS_DEVICE float round_bf16(float f) { return bf16_to_float(float_to_bf16(f)); }

TS_DEVICE float mul_rn(float a, float b) { return __fmul_rn(a, b); }
TS_DEVICE float add_rn(float a, float b) { return __fadd_rn(a, b); }
TS_DEVICE float sub_rn(float a, float b) { return __fsub_rn(a, b); }
TS_DEVICE float div_rn(float a, float b) { return __fdiv_rn(a, b); }

// 1 / sqrt(sumsq / n + eps): the reference's "multiply by the reciprocal square root", as a correctly rounded sqrt and
// a true division.
TS_DEVICE float rms_scale_from_sumsq(float sumsq, float n) {
  return div_rn(1.0f, __fsqrt_rn(add_rn(div_rn(sumsq, n), model::kRmsEps)));
}

// c * tanh(v / c) (true division by the fp32 constant).
TS_DEVICE float softcap(float v, float c) { return mul_rn(c, tanhf(div_rn(v, c))); }

TS_DEVICE float sigmoid(float v) { return div_rn(1.0f, add_rn(1.0f, expf(-v))); }

// ---- block reductions over the 256-thread row workgroup --------------------------------------------
// red: LDS scratch of at least kRowWarps * N floats. Every thread gets the totals. Ends with a barrier,
// so red can be reused at once.
template <int N>
TS_DEVICE void block_sum(float (&v)[N], float* red) {
  const int lane = static_cast<int>(ts_lane());
  const int warp = static_cast<int>(ts_warp());
#pragma unroll
  for (int i = 0; i < N; ++i) v[i] = ts_warp_sum(v[i]);
  if (lane == 0) {
#pragma unroll
    for (int i = 0; i < N; ++i) red[warp * N + i] = v[i];
  }
  ts_barrier();
#pragma unroll
  for (int i = 0; i < N; ++i) {
    float s = red[i];
#pragma unroll
    for (int w = 1; w < kRowWarps; ++w) s += red[w * N + i];
    v[i] = s;
  }
  ts_barrier();
}

// ---- row loads / stores (thread-owned channels) -----------------------------------------------------
TS_DEVICE void load_row_bf16(const uint16_t* row, float (&x)[kPerThread]) {
  const int tid = static_cast<int>(ts_thread_x());
#pragma unroll
  for (int i = 0; i < kPerThread; ++i) x[i] = bf16_to_float(row[tid + kRowThreads * i]);
}
TS_DEVICE void load_row_f32(const float* row, float (&x)[kPerThread]) {
  const int tid = static_cast<int>(ts_thread_x());
#pragma unroll
  for (int i = 0; i < kPerThread; ++i) x[i] = row[tid + kRowThreads * i];
}
TS_DEVICE void store_row_f32(float* row, const float (&x)[kPerThread]) {
  const int tid = static_cast<int>(ts_thread_x());
#pragma unroll
  for (int i = 0; i < kPerThread; ++i) row[tid + kRowThreads * i] = x[i];
}
TS_DEVICE void store_row_bf16(uint16_t* row, const float (&x)[kPerThread]) {
  const int tid = static_cast<int>(ts_thread_x());
#pragma unroll
  for (int i = 0; i < kPerThread; ++i) row[tid + kRowThreads * i] = float_to_bf16(x[i]);
}

// ---- RMS norms --------------------------------------------------------------------------------------
// Unweighted rms scale of a row (eps 1e-6, mean = sum / 2304).
TS_DEVICE float row_rms_scale(const float (&x)[kPerThread], float* red) {
  float s[1] = {0.0f};
#pragma unroll
  for (int i = 0; i < kPerThread; ++i) s[0] = fmaf(x[i], x[i], s[0]);
  block_sum<1>(s, red);
  return rms_scale_from_sumsq(s[0], static_cast<float>(model::kHidden));
}

// RMSNorm_w(x) = w * (x * r) in fp32 (w: the FP32 upcast of the bf16 gain), for the caller to round.
TS_DEVICE void weighted_norm(const float (&x)[kPerThread], const float* w, float r, float (&out)[kPerThread]) {
  const int tid = static_cast<int>(ts_thread_x());
#pragma unroll
  for (int i = 0; i < kPerThread; ++i) out[i] = mul_rn(w[tid + kRowThreads * i], mul_rn(x[i], r));
}

// bf16(RMSNorm_w(x)) -> out row.
TS_DEVICE void norm_store_bf16(const float (&x)[kPerThread], const float* w, uint16_t* out, float* red) {
  const float r = row_rms_scale(x, red);
  float y[kPerThread];
  weighted_norm(x, w, r, y);
  store_row_bf16(out, y);
}

// ---- DepthRead ----------------------------------------------------------------------
// s: ns <= MAXS source rows in source order (blocks first, then the partial value), raw values in, the
// normalised sources s_j * rms(s_j) out. q: NQ query rows [NQ][2304] f32. out: per query row the
// convex combination sum_j alpha_j s^_j, fp32. Entries j >= ns are ignored.
template <int NQ, int MAXS>
TS_DEVICE void depth_read(int ns, float (&s)[MAXS][kPerThread], const float* q, float (&out)[NQ][kPerThread],
                          float* red) {
  const int tid = static_cast<int>(ts_thread_x());
  // Query rows are loaded first so their latency overlaps the source reductions.
  float qv[NQ][kPerThread];
#pragma unroll
  for (int r = 0; r < NQ; ++r)
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) qv[r][i] = q[r * model::kHidden + tid + kRowThreads * i];
  float ss[MAXS];
#pragma unroll
  for (int j = 0; j < MAXS; ++j) {
    ss[j] = 0.0f;
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) ss[j] = fmaf(s[j][i], s[j][i], ss[j]);
  }
  block_sum<MAXS>(ss, red);
#pragma unroll
  for (int j = 0; j < MAXS; ++j) {
    if (j < ns) {
      const float r = rms_scale_from_sumsq(ss[j], static_cast<float>(model::kHidden));
#pragma unroll
      for (int i = 0; i < kPerThread; ++i) s[j][i] = mul_rn(s[j][i], r);
    }
  }
  float d[NQ * MAXS];
#pragma unroll
  for (int r = 0; r < NQ; ++r) {
#pragma unroll
    for (int j = 0; j < MAXS; ++j) {
      float acc = 0.0f;
      if (j < ns) {
#pragma unroll
        for (int i = 0; i < kPerThread; ++i) acc = fmaf(qv[r][i], s[j][i], acc);
      }
      d[r * MAXS + j] = acc;
    }
  }
  block_sum<NQ * MAXS>(d, red);
#pragma unroll
  for (int r = 0; r < NQ; ++r) {
    float e[MAXS];
    float mx = -INFINITY;
#pragma unroll
    for (int j = 0; j < MAXS; ++j) {
      e[j] = mul_rn(d[r * MAXS + j], model::kDepthScale);
      if (j < ns) mx = fmaxf(mx, e[j]);
    }
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < MAXS; ++j) {
      e[j] = j < ns ? expf(sub_rn(e[j], mx)) : 0.0f;
      sum = add_rn(sum, e[j]);
    }
#pragma unroll
    for (int i = 0; i < kPerThread; ++i) out[r][i] = 0.0f;
#pragma unroll
    for (int j = 0; j < MAXS; ++j) {
      if (j < ns) {
        const float a = div_rn(e[j], sum);
#pragma unroll
        for (int i = 0; i < kPerThread; ++i) out[r][i] = add_rn(out[r][i], mul_rn(a, s[j][i]));
      }
    }
  }
}

// Loads the depth-read sources of a token row: `nb` bf16 role rows then the partial value (bf16 row,
// or f32 row when partial_f32 != nullptr). Returns ns = nb + 1.
template <int MAXS>
TS_DEVICE int load_sources(const uint16_t* const* roles, const model::Role* blocks, int nb, size_t row,
                           const uint16_t* partial_bf16, const float* partial_f32, float (&s)[MAXS][kPerThread]) {
#pragma unroll
  for (int j = 0; j < MAXS; ++j) {
    if (j < nb) {
      load_row_bf16(roles[static_cast<int>(blocks[j])] + row * model::kHidden, s[j]);
    } else if (j == nb) {
      if (partial_f32)
        load_row_f32(partial_f32 + row * model::kHidden, s[j]);
      else
        load_row_bf16(partial_bf16 + row * model::kHidden, s[j]);
    } else {
#pragma unroll
      for (int i = 0; i < kPerThread; ++i) s[j][i] = 0.0f;
    }
  }
  return nb + 1;
}

// ---- Gate pieces ----------------------------------------------------------------------
// The apply step of one channel: (1 - f) * h + g * m with f = tanh(F z), g = tanh(G z) already reduced.
TS_DEVICE float gate_apply(float fz, float gz, float h, float m) {
  const float f = tanhf(fz);
  const float g = tanhf(gz);
  return add_rn(mul_rn(sub_rn(1.0f, f), h), mul_rn(g, m));
}

// ---- Static short conv over a branch output ----------------------------------------
// taps in lag order (layout.h 3.3): taps[lag], lag 0 = current. z0 = z_t, z1 = z_{t-1}, ... The sum
// runs oldest tap first like the reference: y = t3 z3 + t2 z2 + t1 z1 + t0 z0, then (y + z0) / sqrt(5),
// rounded to bf16 by the caller.
TS_DEVICE float sconv(const float4& taps, float z0, float z1, float z2, float z3) {
  float y = mul_rn(taps.w, z3);
  y = add_rn(y, mul_rn(taps.z, z2));
  y = add_rn(y, mul_rn(taps.y, z1));
  y = add_rn(y, mul_rn(taps.x, z0));
  return div_rn(add_rn(y, z0), model::kStaticConvDiv);
}

// One (sequence, slot, channel) conv history: frame p % kConvFrames holds the conv input of position p
// (layout.h 4). hist points at frame 0 of that channel; frames are kConvWidth apart.
struct ConvHistory {
  uint16_t* frame0 = nullptr;
  TS_DEVICE float read(int p) const {
    return p < 0 ? 0.0f : bf16_to_float(frame0[static_cast<size_t>(p & (model::kConvFrames - 1)) * model::kConvWidth]);
  }
  TS_DEVICE void write(int p, uint16_t z) const { frame0[static_cast<size_t>(p & (model::kConvFrames - 1)) * model::kConvWidth] = z; }
};
TS_DEVICE ConvHistory conv_history(const model::ConvStateView& cv, int seq, int slot, int channel) {
  ConvHistory h;
  h.frame0 = cv.data + model::conv_index(seq, slot, 0, channel);
  return h;
}

// ---- sticky device errors ---------------------------------------------------------------------------
TS_DEVICE void set_error(const model::SeqTable& seqs, int seq, uint32_t bits) {
  if (seqs.error && seq >= 0 && seq < seqs.max_seqs) atomicOr(seqs.error + seq, bits);
}

// ---- cross-workgroup tickets and flags (agent scope) -----------------------------------------------
TS_DEVICE uint32_t atomic_add_acq_rel(uint32_t* p, uint32_t v) {
  return __hip_atomic_fetch_add(p, v, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
}
TS_DEVICE uint32_t atomic_load_acquire(const uint32_t* p) {
  return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
}
TS_DEVICE void atomic_store_release(uint32_t* p, uint32_t v) {
  __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}
// Spin (one thread) until *p >= target. The poll is a relaxed device-coherent load and one acquire fence
// follows the last poll: an acquire load per poll would invalidate the CU's caches on every iteration and
// slow down the other workgroups on the same CU (measured: the gated readers). The loop gives up
// after ~2^24 polls (far beyond any real wait) so that a broken schedule cannot hang the device.
TS_DEVICE void wait_at_least(const uint32_t* p, uint32_t target) {
  for (uint32_t i = 0; i < (1u << 24); ++i) {
    if (__hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) >= target) break;
    __builtin_amdgcn_s_sleep(2);
  }
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}

}  // namespace dev
}  // namespace misc
}  // namespace kernels
}  // namespace ts
