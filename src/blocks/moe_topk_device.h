// Router reductions shared by standalone top-k and fused shared expert projection.
#pragma once

#include <cfloat>

#include "blocks/block_device.h"

namespace ts::blocks::moe_detail {

// A valid softmax includes exp(max - max) and has a positive finite sum.
// Invalid rows contribute zero and tie by expert ID, never the sentinel num_experts.
TS_DEVICE float router_probability(float ev, float total) {
  const uint32_t bits = ts_bit_cast<uint32_t>(total);
  return bits > 0 && bits < 0x7f800000u ? ev * (1.0f / total) : 0.0f;
}

template <bool Fixed, bool TokenPerWarp = false>
TS_DEVICE void topk_warp(const uint16_t* logits, int ld_logits, int32_t* topk_ids, float* topk_weights,
                         int tokens, int num_experts, int top_k, int norm_topk_prob) {
  if constexpr (Fixed) {
    num_experts = 256;
    top_k = 8;
  }
  const int t = static_cast<int>(TokenPerWarp ? ts_warp() : ts_block_x());
  const int lane = static_cast<int>(TokenPerWarp ? ts_lane() : ts_thread_x());
  if (t >= tokens) return;

  const uint16_t* lp = logits + static_cast<size_t>(t) * ld_logits;
  float v[8];
  float mx = -FLT_MAX;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int e = lane + i * 32;
    const float lv = (e < num_experts) ? dev::from_bf16(lp[e]) : -FLT_MAX;
    v[i] = lv;
    if (lv > mx) mx = lv;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float o = ts_shfl_xor(mx, off);
    if (o > mx) mx = o;
  }

  float esum = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int e = lane + i * 32;
    const float ev = (e < num_experts) ? expf(v[i] - mx) : 0.0f;
    v[i] = ev;
    esum += ev;
  }
  const float total = ts_warp_sum(esum);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int e = lane + i * 32;
    v[i] = (e < num_experts) ? router_probability(v[i], total) : -2.0f;
  }

  int32_t ids[Fixed ? 8 : 16];
  float vals[Fixed ? 8 : 16];
  float w_tot = 0.0f;
#pragma unroll (Fixed ? 8 : 1)
  for (int k = 0; k < top_k; ++k) {
    float bv = -2.0f;
    int32_t be = num_experts;
    int bi = -1;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int e = lane + i * 32;
      if (v[i] > bv || (v[i] == bv && e < be)) {
        bv = v[i];
        be = e;
        bi = i;
      }
    }
    float gv = bv;
    int32_t ge = be;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = ts_shfl_xor(gv, off);
      const int32_t oe = ts_shfl_xor(ge, off);
      if (ov > gv || (ov == gv && oe < ge)) {
        gv = ov;
        ge = oe;
      }
    }
    if constexpr (Fixed) {
      // Keep the eight candidates in registers instead of dynamically indexing v.
#pragma unroll
      for (int i = 0; i < 8; ++i)
        if (ge == lane + i * 32) v[i] = -2.0f;
    } else if (ge == be && bi >= 0) {
      v[bi] = -2.0f;
    }
    if (lane == 0) {
      ids[k] = ge;
      vals[k] = gv;
      w_tot += gv;
    }
  }

  if (lane == 0) {
    const float norm = (norm_topk_prob && w_tot > 0.0f) ? (1.0f / w_tot) : 1.0f;
#pragma unroll (Fixed ? 8 : 1)
    for (int k = 0; k < top_k; ++k) {
      topk_ids[static_cast<size_t>(t) * top_k + k] = ids[k];
      topk_weights[static_cast<size_t>(t) * top_k + k] = dev::from_bf16(static_cast<uint16_t>(dev::to_bf16(vals[k] * norm)));
    }
  }
}

#if defined(TS_DEVICE_CUDA)
template <bool kNative, int kOffset>
TS_DEVICE void topk_winner(float& value, int32_t& expert) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if constexpr (kNative) {
    // Nonnegative softmax probabilities sort by their signed FP32 bits.
    // The -2 sentinel sorts below zero. Break ties by the lowest ID.
    const int bits = __float_as_int(value);
    const int winner = __reduce_max_sync(0xffffffffu, bits);
    expert = __reduce_min_sync(0xffffffffu, bits == winner ? expert : 256);
    value = __int_as_float(winner);
    return;
  }
#endif
#pragma unroll
  for (int off = kOffset; off > 0; off >>= 1) {
    const float other = __shfl_xor_sync(0xffffffffu, value, off);
    const int32_t id = __shfl_xor_sync(0xffffffffu, expert, off);
    if (other > value || (other == value && id < expert)) {
      value = other;
      expert = id;
    }
  }
}

// Fast 8-warp (256-thread, 1 expert/thread) parallel top-k softmax for num_experts <= 256.
// Eliminates probs[512] SMEM, runs all 256 expf in parallel, uses 3-shuffle cross-warp reduction
// with double-buffered 8-slot candidate arrays (1 barrier per round instead of 2).
// Grid: (tokens), Block: 256.
template <bool kNative>
TS_DEVICE void topk_256_cuda(const uint16_t* logits, int ld_logits, int32_t* topk_ids, float* topk_weights,
                             int tokens, int num_experts, int top_k, int norm_topk_prob) {
  const int t = static_cast<int>(ts_block_x());
  const int tid = static_cast<int>(ts_thread_x());
  if (t >= tokens) return;

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const uint16_t* lp = logits + static_cast<size_t>(t) * ld_logits;

  TS_SHARED float s_red[2][8];
  TS_SHARED float s_v[2][8];
  TS_SHARED int32_t s_e[2][8];

  // Step 1: parallel 8-warp global max (5 + 3 shuffles, 1 barrier).
  const float lv = (tid < num_experts) ? dev::from_bf16(lp[tid]) : -FLT_MAX;
  float mx = lv;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
  }
  if (lane == 0) s_red[0][warp] = mx;
  ts_barrier();
  float gmax = s_red[0][lane & 7];
#pragma unroll
  for (int off = 4; off > 0; off >>= 1) {
    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, off));
  }

  // Step 2: parallel 256-way expf + 8-warp sum (5 + 3 shuffles, 1 barrier).
  const float ev = (tid < num_experts) ? expf(lv - gmax) : 0.0f;
  const float wsum = ts_warp_sum(ev);
  if (lane == 0) s_red[1][warp] = wsum;
  ts_barrier();
  float total = s_red[1][lane & 7];
#pragma unroll
  for (int off = 4; off > 0; off >>= 1) {
    total += __shfl_xor_sync(0xffffffffu, total, off);
  }
  float my_p = (tid < num_experts) ? router_probability(ev, total) : -2.0f;

  // Step 3: parallel 8-warp top-k selection with double-buffered candidate buffers (1 barrier/round).
  int32_t ids[kNative ? 8 : 16];
  float vals[kNative ? 8 : 16];
  float w_tot = 0.0f;
  for (int k = 0; k < (kNative ? 8 : top_k); ++k) {
    const int buf = k & 1;
    float bv = my_p;
    int32_t be = tid;
    topk_winner<kNative, 16>(bv, be);
    if (lane == 0) {
      s_v[buf][warp] = bv;
      s_e[buf][warp] = be;
    }
    ts_barrier();

    float gv = s_v[buf][lane & 7];
    int32_t ge = s_e[buf][lane & 7];
    topk_winner<kNative, 4>(gv, ge);
    if (tid == ge) my_p = -2.0f;
    if (tid == 0) {
      ids[k] = ge;
      vals[k] = gv;
      w_tot += gv;
    }
  }

  if (tid == 0) {
    const float norm = (norm_topk_prob && w_tot > 0.0f) ? (1.0f / w_tot) : 1.0f;
    for (int k = 0; k < (kNative ? 8 : top_k); ++k) {
      topk_ids[static_cast<size_t>(t) * top_k + k] = ids[k];
      topk_weights[static_cast<size_t>(t) * top_k + k] = dev::from_bf16(static_cast<uint16_t>(dev::to_bf16(vals[k] * norm)));
    }
  }
}
#endif

}  // namespace ts::blocks::moe_detail
