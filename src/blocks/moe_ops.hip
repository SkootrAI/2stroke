// Generic Sparse MoE GPU kernels (HIP + CUDA): softmax & sigmoid+bias routers, gate_up_silu, down_combine
// across BF16, NVFP4, NF4_g64, and FP8 expert formats.
#include "blocks/moe_ops.h"
#include "blocks/octane_ops.h"

#include <cmath>
#include <cstring>

#include "blocks/block_device.h"
#include "blocks/moe_topk_device.h"
#include "blocks/wmma_f16.h"
#include "core/log.h"
#if defined(TS_DEVICE_CUDA)
#include <atomic>
#include <mutex>
#include <type_traits>
#else
#include "blocks/decode_copies.h"
#include "blocks/fp8.h"
#endif

namespace ts {
namespace blocks {
namespace moe_detail {

TS_DEVICE float load_bf16(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }

TS_DEVICE float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }

#if defined(TS_DEVICE_CUDA)
TS_DEVICE float fast_sigmoid_cuda(float x) { return __fdividef(1.0f, 1.0f + __expf(-x)); }
TS_DEVICE float fast_silu_cuda(float x) { return x * __fdividef(1.0f, 1.0f + __expf(-x)); }

inline bool is_sm120_device() {
  static int cached = -1;
  if (cached < 0) {
    int dev = 0, maj = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
      cached = (maj >= 12) ? 1 : 0;
    } else {
      cached = 0;
    }
  }
  return cached == 1;
}
#endif

TS_DEVICE float e2m1_f(uint32_t code) {
  static constexpr float kE2M1[16] = {
      0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
  };
  return kE2M1[code & 15u];
}

TS_DEVICE ts_half2_v e2m1_pair_h2(uint32_t byte) {
  static constexpr uint16_t kE2M1_F16[16] = {
      0x0000u, 0x3800u, 0x3c00u, 0x3e00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u,
      0x8000u, 0xb800u, 0xbc00u, 0xbe00u, 0xc000u, 0xc200u, 0xc400u, 0xc600u,
  };
  const uint32_t u = static_cast<uint32_t>(kE2M1_F16[byte & 0xfu]) |
                     (static_cast<uint32_t>(kE2M1_F16[(byte >> 4) & 0xfu]) << 16);
  return ts_bit_cast<ts_half2_v>(u);
}

TS_DEVICE ts_half2_v nf4_pair_h2(uint32_t byte) {
  static constexpr uint16_t kNF4_F16[16] = {
      0xbc00u, 0xb992u, 0xb833u, 0xb652u, 0xb48du, 0xb1eau, 0xadd4u, 0x0000u,
      0x2d18u, 0x3126u, 0x33e0u, 0x3568u, 0x370du, 0x3880u, 0x39c9u, 0x3c00u,
  };
  const uint32_t u = static_cast<uint32_t>(kNF4_F16[byte & 0xfu]) |
                     (static_cast<uint32_t>(kNF4_F16[(byte >> 4) & 0xfu]) << 16);
  return ts_bit_cast<ts_half2_v>(u);
}

TS_DEVICE ts_half2_v splat_h2(float f) {
  const uint16_t h = ts_bit_cast<uint16_t>(ts_float_to_half(f));
  const uint32_t u = static_cast<uint32_t>(h) | (static_cast<uint32_t>(h) << 16);
  return ts_bit_cast<ts_half2_v>(u);
}

TS_DEVICE uint32_t pack_bf16x2(float a, float b) {
  return static_cast<uint32_t>(static_cast<uint16_t>(dev::to_bf16(a))) |
         (static_cast<uint32_t>(static_cast<uint16_t>(dev::to_bf16(b))) << 16);
}

TS_DEVICE float e4m3_f(uint8_t b) {
  const uint32_t sign = (static_cast<uint32_t>(b) >> 7) & 1u;
  const uint32_t exp = (static_cast<uint32_t>(b) >> 3) & 0xfu;
  const uint32_t man = static_cast<uint32_t>(b) & 0x7u;
  if (exp == 0) {
    const float v = static_cast<float>(man) * (1.0f / 512.0f);
    return sign ? -v : v;
  }
  const uint32_t bits = (sign << 31) | ((exp + 120u) << 23) | (man << 20);
  return __uint_as_float(bits);
}

// Fast 1-warp (32-lane), zero-barrier, zero-SMEM top-k softmax for num_experts <= 256.
// Grid: (tokens), Block: 32 (1 warp per token; 8 experts per lane in registers).
TS_GLOBAL void TS_LAUNCH_BOUNDS(32) moe_topk_warp_kernel(const uint16_t* logits, int ld_logits, int32_t* topk_ids,
                                                         float* topk_weights, int tokens, int num_experts, int top_k,
                                                         int norm_topk_prob) {
  topk_warp<false>(logits, ld_logits, topk_ids, topk_weights, tokens, num_experts, top_k, norm_topk_prob);
}

#if defined(TS_DEVICE_CUDA)
template <bool kNative>
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) moe_topk_256_cuda_kernel(const uint16_t* logits, int ld_logits, int32_t* topk_ids,
                                                              float* topk_weights, int tokens, int num_experts,
                                                              int top_k, int norm_topk_prob) {
  topk_256_cuda<kNative>(logits, ld_logits, topk_ids, topk_weights, tokens, num_experts, top_k, norm_topk_prob);
}
#endif

// Fast 1-warp (32-lane), zero-barrier, zero-SMEM, zero-atomic expert packer for total_tk <= 64
// (covers tokens <= 8 with top_k == 8, i.e. spec=1..7).
// Writes expert_offsets[0] = n_active, expert_offsets[1 + idx] = (e << 16) | (start << 8) | count,
// and expert_tks[start .. start + count) = tk indices routed to expert e.
template <bool Match>
TS_GLOBAL void TS_LAUNCH_BOUNDS(32) moe_pack_smallb_warp_kernel(const int32_t* topk_ids, int total_tk, int num_experts,
                                                                int32_t* expert_offsets, int32_t* expert_tks) {
  const int lane = static_cast<int>(ts_thread_x());
#if defined(TS_DEVICE_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  if constexpr (Match) {
    // The 24 routes fit in one warp. The first lane for each expert owns its descriptor.
    const int id = lane < total_tk ? topk_ids[lane] : -1;
    const bool valid = static_cast<unsigned>(id) < static_cast<unsigned>(num_experts);
    const unsigned peers = __match_any_sync(0xffffffffu, id);
    const int first = __ffs(static_cast<int>(peers)) - 1;
    const bool leader = valid && first == lane;
    const unsigned leaders = __ballot_sync(0xffffffffu, leader);
    const unsigned lower = (1u << lane) - 1u;
    // Scan just the leaders' counts to preserve first-occurrence order, then rank peers by lane.
    const int count = leader ? __popc(peers) : 0;
    int prefix = count;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
      const int left = __shfl_up_sync(0xffffffffu, prefix, d);
      if (lane >= d) prefix += left;
    }
    const int start = __shfl_sync(0xffffffffu, prefix - count, first);
    if (valid) expert_tks[start + __popc(peers & lower)] = lane;
    if (leader) expert_offsets[1 + __popc(leaders & lower)] = (id << 16) | (start << 8) | count;
    if (lane == 0) expert_offsets[0] = __popc(leaders);
    return;
  }
#endif
  int e0 = (lane < total_tk) ? topk_ids[lane] : -1;
  if (e0 < 0 || e0 >= num_experts) e0 = -1;
  int e1 = (lane + 32 < total_tk) ? topk_ids[lane + 32] : -1;
  if (e1 < 0 || e1 >= num_experts) e1 = -1;

  uint32_t rem0 = ts_ballot(e0 >= 0);
  uint32_t rem1 = ts_ballot(e1 >= 0);
  const uint32_t below_mask = (1u << lane) - 1u;

  int n_active = 0;
  int start = 0;
  while ((rem0 | rem1) != 0u) {
    int e_cur;
    if (rem0 != 0u) {
      const int first_lane = __ffs(static_cast<int>(rem0)) - 1;
      e_cur = ts_shfl(e0, first_lane);
    } else {
      const int first_lane = __ffs(static_cast<int>(rem1)) - 1;
      e_cur = ts_shfl(e1, first_lane);
    }
    const uint32_t m0 = ts_ballot(e0 == e_cur) & rem0;
    const uint32_t m1 = ts_ballot(e1 == e_cur) & rem1;
    const int cnt0 = __popc(m0);
    const int cnt1 = __popc(m1);
    const int cnt = cnt0 + cnt1;

    if ((m0 >> lane) & 1u) {
      const int r0 = __popc(m0 & below_mask);
      expert_tks[start + r0] = lane;
    }
    if ((m1 >> lane) & 1u) {
      const int r1 = __popc(m1 & below_mask);
      expert_tks[start + cnt0 + r1] = lane + 32;
    }
    if (lane == 0) {
      expert_offsets[1 + n_active] = (e_cur << 16) | (start << 8) | cnt;
    }
    rem0 &= ~m0;
    rem1 &= ~m1;
    start += cnt;
    ++n_active;
  }
  if (lane == 0) expert_offsets[0] = n_active;
}

// Grid: (tokens), Block: 256 (one thread per expert for E <= 256, or strided).
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) moe_topk_kernel(const uint16_t* logits, int ld_logits, int32_t* topk_ids,
                                                     float* topk_weights, int tokens, int num_experts, int top_k,
                                                     int norm_topk_prob) {
  const int t = static_cast<int>(ts_block_x());
  const int tid = static_cast<int>(ts_thread_x());
  if (t >= tokens) return;

  TS_SHARED float probs[512];  // supports up to 512 experts
  const uint16_t* lp = logits + static_cast<size_t>(t) * ld_logits;

  // Step 1: max
  float mx = -FLT_MAX;
  for (int e = tid; e < num_experts; e += 256) {
    float v = load_bf16(lp[e]);
    if (v > mx) mx = v;
  }
  // Warp + block max
  for (int off = TS_WARP_SIZE / 2; off > 0; off >>= 1) {
    float o = ts_shfl_xor(mx, off);
    if (o > mx) mx = o;
  }
  TS_SHARED float red[256 / TS_WARP_SIZE];
  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;
  if (lane == 0) red[warp] = mx;
  ts_barrier();
  float gmax = red[0];
  for (int w = 1; w < 256 / TS_WARP_SIZE; ++w)
    if (red[w] > gmax) gmax = red[w];

  ts_barrier();  // Finish reading the maxima before reusing red for sums.

  // Step 2: exp and sum
  float expsum = 0.0f;
  for (int e = tid; e < num_experts; e += 256) {
    float ev = expf(load_bf16(lp[e]) - gmax);
    probs[e] = ev;
    expsum += ev;
  }
  const float wsum = ts_warp_sum(expsum);
  if (lane == 0) red[warp] = wsum;
  ts_barrier();
  float total = 0.0f;
  for (int w = 0; w < 256 / TS_WARP_SIZE; ++w) total += red[w];
  for (int e = tid; e < num_experts; e += 256) probs[e] = router_probability(probs[e], total);
  ts_barrier();

  // Step 3: parallel block-wide top_k selection (deterministic: ties break to lower expert id).
  TS_SHARED float red_v[256 / TS_WARP_SIZE];
  TS_SHARED int32_t red_e[256 / TS_WARP_SIZE];
  int32_t ids[16];
  float vals[16];
  float w_tot = 0.0f;
  float my_p = (tid < num_experts) ? probs[tid] : -2.0f;
  const bool fast_256 = (num_experts <= 256);

  for (int k = 0; k < top_k; ++k) {
    float bv = -2.0f;
    int32_t be = num_experts;
    if (fast_256) {
      bv = my_p;
      be = tid;
    } else {
      for (int e = tid; e < num_experts; e += 256) {
        const float v = probs[e];
        if (v > bv || (v == bv && e < be)) {
          bv = v;
          be = e;
        }
      }
    }
    for (int off = TS_WARP_SIZE / 2; off > 0; off >>= 1) {
      const float ov = ts_shfl_xor(bv, off);
      const int32_t oe = ts_shfl_xor(be, off);
      if (ov > bv || (ov == bv && oe < be)) {
        bv = ov;
        be = oe;
      }
    }
    if (lane == 0) {
      red_v[warp] = bv;
      red_e[warp] = be;
    }
    ts_barrier();
    float gv = red_v[0];
    int32_t ge = red_e[0];
    for (int w = 1; w < 256 / TS_WARP_SIZE; ++w) {
      const float ov = red_v[w];
      const int32_t oe = red_e[w];
      if (ov > gv || (ov == gv && oe < ge)) {
        gv = ov;
        ge = oe;
      }
    }
    if (fast_256) {
      if (tid == ge) my_p = -2.0f;
    } else {
      if (tid == 0) probs[ge] = -2.0f;
    }
    if (tid == 0) {
      ids[k] = ge;
      vals[k] = gv;
      w_tot += gv;
    }
    ts_barrier();
  }

  if (tid == 0) {
    const float norm = (norm_topk_prob && w_tot > 0.0f) ? (1.0f / w_tot) : 1.0f;
    for (int k = 0; k < top_k; ++k) {
      topk_ids[static_cast<size_t>(t) * top_k + k] = ids[k];
      // Round through BF16 to match reference router_top_value.to(router_logits.dtype)
      topk_weights[static_cast<size_t>(t) * top_k + k] = load_bf16(static_cast<uint16_t>(dev::to_bf16(vals[k] * norm)));
    }
  }
}

// Dot product helper for one row of an expert weight matrix (one warp per row).
TS_DEVICE float expert_row_dot_bf16(const uint16_t* w_row, const uint16_t* x, int K, int lane) {
  float acc = 0.0f;
  for (int c = lane * 2; c < K; c += TS_WARP_SIZE * 2) {
    const uint32_t wv = *reinterpret_cast<const uint32_t*>(w_row + c);
    const uint32_t xv = *reinterpret_cast<const uint32_t*>(x + c);
    const float w0 = __uint_as_float(wv << 16);
    const float w1 = __uint_as_float(wv & 0xffff0000u);
    const float x0 = __uint_as_float(xv << 16);
    const float x1 = __uint_as_float(xv & 0xffff0000u);
    acc = fmaf(w0, x0, fmaf(w1, x1, acc));
  }
  return ts_warp_sum(acc);
}

TS_DEVICE float expert_row_dot_nvfp4(const uint8_t* w_codes_row, const uint8_t* w_scales_row, float gscale,
                                     const uint16_t* x, int K, int lane) {
  float acc = 0.0f;
  const int n_blocks = K / 16;
  const uint64_t* wc64 = reinterpret_cast<const uint64_t*>(w_codes_row);
  for (int b = lane; b < n_blocks; b += TS_WARP_SIZE) {
    const float bs = e4m3_f(w_scales_row[b]) * gscale;
    const uint64_t packed = wc64[b];
    const uint32_t* xp32 = reinterpret_cast<const uint32_t*>(x + b * 16);
    float bsum = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint32_t byte = static_cast<uint32_t>((packed >> (j * 8)) & 0xffu);
      const uint32_t xv = xp32[j];
      const float x0 = __uint_as_float(xv << 16);
      const float x1 = __uint_as_float(xv & 0xffff0000u);
      bsum = fmaf(e2m1_f(byte & 0xfu), x0, fmaf(e2m1_f((byte >> 4) & 0xfu), x1, bsum));
    }
    acc = fmaf(bs, bsum, acc);
  }
  return ts_warp_sum(acc);
}

TS_DEVICE float expert_row_dot_nvfp4_bf16smem(const uint8_t* w_codes_row, const uint8_t* w_scales_row, float gscale,
                                              const uint16_t* s_x, int K, int lane) {
  float acc = 0.0f;
  const int n_blocks = K / 16;
  const uint64_t* wc64 = reinterpret_cast<const uint64_t*>(w_codes_row);
  const uint32_t* sx32 = reinterpret_cast<const uint32_t*>(s_x);
  for (int b = lane; b < n_blocks; b += TS_WARP_SIZE) {
    const float bs = e4m3_f(w_scales_row[b]) * gscale;
    const uint64_t packed = wc64[b];
    const uint32_t* xp32 = sx32 + b * 8;
    float bsum = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint32_t byte = static_cast<uint32_t>((packed >> (j * 8)) & 0xffu);
      const uint32_t xv = xp32[j];
      const float x0 = __uint_as_float(xv << 16);
      const float x1 = __uint_as_float(xv & 0xffff0000u);
      bsum = fmaf(e2m1_f(byte & 0xfu), x0, fmaf(e2m1_f((byte >> 4) & 0xfu), x1, bsum));
    }
    acc = fmaf(bs, bsum, acc);
  }
  return ts_warp_sum(acc);
}

#if !defined(__CUDACC__)
// ---- ROCm Wave32 Sub-Wave NVFP4 MoE Decode & Small-B Verify Kernels (gfx1201 / gfx1151) ----

TS_DEVICE ts_half2_v q4_bf16x2_to_h2(uint32_t u) {
#if defined(__HIP_DEVICE_COMPILE__)
  return ts_bit_cast<ts_half2_v>(__builtin_amdgcn_cvt_pkrtz(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u)));
#else
  return ts_half2_v{static_cast<ts_f16>(ts_float_to_half(__uint_as_float(u << 16))),
                    static_cast<ts_f16>(ts_float_to_half(__uint_as_float(u & 0xffff0000u)))};
#endif
}

TS_DEVICE dev::u32x4 q4_bf16x8_to_h2x4(const dev::u32x4& xv) {
  dev::u32x4 out;
#pragma unroll
  for (int i = 0; i < 4; ++i) out[i] = ts_bit_cast<uint32_t>(q4_bf16x2_to_h2(xv[i]));
  return out;
}

// Branchless E2M1 pair -> FP16x2 scaled by 2^-14 (exact for all 16 E2M1 codes).
TS_DEVICE ts_half2_v q4_e2m1_pair_h2(uint32_t word, int j) {
  const uint32_t b = word >> (8 * j);
  const uint32_t u = ((b << 9) & 0x0e00u) | ((b << 12) & 0x8000u) | ((b << 21) & 0x0e000000u) | ((b << 24) & 0x80000000u);
  return ts_bit_cast<ts_half2_v>(u);
}

// Branchless E4M3 byte -> FP32 scaled by 2^-8 (caller folds 2^22 = 4194304.0f into global scale).
TS_DEVICE float q4_e4m3_fast_f(uint32_t b) {
  const uint32_t h = ((b & 0x7fu) << 7) | ((b & 0x80u) << 8);
  return ts_half_to_float(ts_bit_cast<ts_half>(static_cast<uint16_t>(h)));
}

TS_DEVICE void q4_issue_before(dev::u32x4& q) {
#if defined(__HIP_DEVICE_COMPILE__)
  __asm__ volatile("" : "+v"(q) : : "memory");
#else
  (void)q;
#endif
}

TS_DEVICE dev::u32x4 q4_load_w4(const dev::u32x4* p) {
  return ts_nt_load(p);
}

TS_DEVICE int q4_first_step(int id, int nsteps) {
  return static_cast<int>((static_cast<uint32_t>(id) * 2654435761u) >> 16) % nsteps;
}

constexpr bool q4_turned() {
#if defined(__gfx1151__)
  return true;
#else
  return false;
#endif
}

// gfx1151 packed dot can perturb even an exact negative sum. Ordered
// verification needs both signs to cancel before the final BF16 conversion.
template <bool Ordered>
TS_DEVICE float nvfp4_dot2(ts_half2_v x, ts_half2_v w, float acc) {
#if defined(__gfx1151__)
  if constexpr (Ordered) {
    float partial = fmaf(float(x[1]), float(w[1]), acc);
    __asm__("" : "+v"(partial));
    return fmaf(float(x[0]), float(w[0]), partial);
  }
#endif
  return ts_fdot2(x, w, acc);
}

// 16 E2M1 weights (2x u32) dot 16 FP16 activations (2x u32x4) using v_dot2_f32_f16 with dual accumulators.
template <bool Ordered = false>
TS_DEVICE float nvfp4_u32x2_dot_h2x8(uint32_t w0, uint32_t w1, const dev::u32x4& x0, const dev::u32x4& x1) {
  float s0 = 0.0f;
  float s1 = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    s0 = nvfp4_dot2<Ordered>(ts_bit_cast<ts_half2_v>(x0[j]), q4_e2m1_pair_h2(w0, j), s0);
    s1 = nvfp4_dot2<Ordered>(ts_bit_cast<ts_half2_v>(x1[j]), q4_e2m1_pair_h2(w1, j), s1);
  }
  return s0 + s1;
}

TS_DEVICE float subwave16_sum(float v) {
  v += ts_shfl_xor(v, 8);
  v += ts_shfl_xor(v, 4);
  v += ts_shfl_xor(v, 2);
  v += ts_shfl_xor(v, 1);
  return v;
}

TS_DEVICE float subwave8_sum(float v) {
  v += ts_shfl_xor(v, 4);
  v += ts_shfl_xor(v, 2);
  v += ts_shfl_xor(v, 1);
  return v;
}

// Wave32 16-lane sub-wave NVFP4 decode gate_up + SiLU:
// 8 waves (256 threads) = 16 sub-waves of 16 lanes -> 16 output rows per block, 4 KB FP16 LDS for K=2048.
// Branchless E2M1/E4M3 decode + v_dot2_f32_f16 + 2-stage prefetch + gfx1151 K-stagger + NT weight loads.
// Grid: (div_up(moe_ffn, 16), tokens * top_k), Block: 256.
template <bool StageScales, bool Prepared = false>
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) moe_gate_up_silu_nvfp4_subwave_rocm_kernel(
    const uint16_t* x, int ldx, const uint8_t* w_codes, const uint8_t* w_scales, const float* w_gscales, int moe_ffn,
    int K, const int32_t* topk_ids, uint16_t* act, int tokens, int top_k) {
  if constexpr (StageScales) {
    moe_ffn = 512;
    K = 2048;
    top_k = 8;
    tokens = 1;
  }
  TS_SHARED __attribute__((aligned(16))) uint16_t s_x[4096];
  const int tid = static_cast<int>(ts_thread_x());
  const int tk = static_cast<int>(ts_block_y());
  if (tk >= tokens * top_k) return;
  const int t = tk / top_k;
  const int sub = tid >> 4;
  const int slane = tid & 15;
  const int m = static_cast<int>(ts_block_x()) * 16 + sub;
  int e;
  uint64_t gate_scales, up_scales;
  if constexpr (StageScales) {
    e = topk_ids[tk];
    const auto* p = reinterpret_cast<const uint64_t*>(w_scales) + (e * 1024 + m) * 16 + slane;
    gate_scales = p[0];
    up_scales = p[512 * 16];
  }
  const dev::u32x4* xp4 = reinterpret_cast<const dev::u32x4*>(x + static_cast<size_t>(t) * ldx);
  dev::u32x4* sx4 = reinterpret_cast<dev::u32x4*>(s_x);
  const int K8 = K >> 3;
  // The staged gate transposes each 32-element tile into four 64-entry planes.
  // Neighboring lanes read consecutive vectors from each plane.
  auto x_slot = [](int tile, int vec) { return StageScales ? tile + 64 * vec : 4 * tile + vec; };
  if constexpr (Prepared) {
    static_assert(StageScales);
    sx4[tid] = xp4[tid];  // The router already converted and transposed the FP16 planes.
  } else {
    for (int c = tid; c < K8; c += 256) sx4[x_slot(c >> 2, c & 3)] = q4_bf16x8_to_h2x4(xp4[c]);
  }
  auto* staged = reinterpret_cast<uint32_t*>(s_x + 2048);
  if constexpr (StageScales) {
    // Use the remaining 4 KiB for [step][row][lane]. The low and high halves hold
    // the gate and up scale pairs. The step stride preserves banks under K rotation.
    dev::u32x4 pairs;
#if defined(__HIP_DEVICE_COMPILE__)
    const uint32_t g0 = uint32_t(gate_scales), g1 = uint32_t(gate_scales >> 32);
    const uint32_t u0 = uint32_t(up_scales), u1 = uint32_t(up_scales >> 32);
    pairs[0] = __builtin_amdgcn_perm(u0, g0, 0x05040100u);
    pairs[1] = __builtin_amdgcn_perm(u0, g0, 0x07060302u);
    pairs[2] = __builtin_amdgcn_perm(u1, g1, 0x05040100u);
    pairs[3] = __builtin_amdgcn_perm(u1, g1, 0x07060302u);
#else
    for (int i = 0; i < 4; ++i)
      pairs[i] = uint16_t(gate_scales >> (16 * i)) | (uint32_t(up_scales >> (16 * i)) << 16);
#endif
    reinterpret_cast<dev::u32x4*>(staged)[(slane >> 2) * 64 + sub * 4 + (slane & 3)] = pairs;
  }
  ts_barrier();

  if (m >= moe_ffn) return;
  if constexpr (!StageScales) e = topk_ids[tk];
  const int N = 2 * moe_ffn;
  const int n_blocks = K >> 4;
  const int n_pairs = n_blocks >> 1;
  const uint8_t* wc = w_codes + static_cast<size_t>(e) * N * (K >> 1);
  const uint8_t* ws = w_scales + static_cast<size_t>(e) * N * n_blocks;
  const float gs = w_gscales[e] * 4194304.0f;
  const dev::u32x4* wg4 = reinterpret_cast<const dev::u32x4*>(wc + static_cast<size_t>(m) * (K >> 1));
  const dev::u32x4* wu4 = reinterpret_cast<const dev::u32x4*>(wc + static_cast<size_t>(moe_ffn + m) * (K >> 1));
  const uint16_t* wsg2 = reinterpret_cast<const uint16_t*>(ws + static_cast<size_t>(m) * n_blocks);
  const uint16_t* wsu2 = reinterpret_cast<const uint16_t*>(ws + static_cast<size_t>(moe_ffn + m) * n_blocks);

  auto load_scales = [&](int p, uint16_t& sg, uint16_t& su) {
    if constexpr (StageScales) {
      const uint32_t z = staged[(p >> 4) * 256 + tid];
      sg = uint16_t(z);
      su = uint16_t(z >> 16);
    } else {
      sg = wsg2[p];
      su = wsu2[p];
    }
  };
  float acc_g = 0.0f;
  float acc_u = 0.0f;
  const int nfull = n_pairs >> 4;
  constexpr bool kTurned = q4_turned();
  const int turn = (kTurned && nfull > 1) ? q4_first_step(tk * moe_ffn + m, nfull) : 0;
  auto step_p = [&](int it) -> int {
    int st = it;
    if constexpr (kTurned) {
      st += turn;
      if (st >= nfull) st -= nfull;
    }
    return (st << 4) + slane;
  };
  if (nfull > 0) {
    int p_cur = step_p(0);
    dev::u32x4 pg_cur = q4_load_w4(wg4 + p_cur);
    dev::u32x4 pu_cur = q4_load_w4(wu4 + p_cur);
    uint16_t sg_cur, su_cur;
    load_scales(p_cur, sg_cur, su_cur);
    for (int it = 0; it < nfull; ++it) {
      int p_nxt = p_cur;
      dev::u32x4 pg_nxt = {};
      dev::u32x4 pu_nxt = {};
      uint16_t sg_nxt = 0;
      uint16_t su_nxt = 0;
      if (it + 1 < nfull) {
        p_nxt = step_p(it + 1);
        pg_nxt = q4_load_w4(wg4 + p_nxt);
        pu_nxt = q4_load_w4(wu4 + p_nxt);
        load_scales(p_nxt, sg_nxt, su_nxt);
      }
      q4_issue_before(pg_cur);
      q4_issue_before(pu_cur);
      const dev::u32x4 x0 = sx4[x_slot(p_cur, 0)];
      const dev::u32x4 x1 = sx4[x_slot(p_cur, 1)];
      const dev::u32x4 x2 = sx4[x_slot(p_cur, 2)];
      const dev::u32x4 x3 = sx4[x_slot(p_cur, 3)];
      const float sg0 = q4_e4m3_fast_f(sg_cur & 0xffu) * gs;
      const float sg1 = q4_e4m3_fast_f(sg_cur >> 8) * gs;
      const float su0 = q4_e4m3_fast_f(su_cur & 0xffu) * gs;
      const float su1 = q4_e4m3_fast_f(su_cur >> 8) * gs;
      const float dg0 = nvfp4_u32x2_dot_h2x8(pg_cur[0], pg_cur[1], x0, x1);
      const float dg1 = nvfp4_u32x2_dot_h2x8(pg_cur[2], pg_cur[3], x2, x3);
      const float du0 = nvfp4_u32x2_dot_h2x8(pu_cur[0], pu_cur[1], x0, x1);
      const float du1 = nvfp4_u32x2_dot_h2x8(pu_cur[2], pu_cur[3], x2, x3);
      acc_g = fmaf(sg0, dg0, fmaf(sg1, dg1, acc_g));
      acc_u = fmaf(su0, du0, fmaf(su1, du1, acc_u));
      p_cur = p_nxt;
      pg_cur = pg_nxt;
      pu_cur = pu_nxt;
      sg_cur = sg_nxt;
      su_cur = su_nxt;
    }
  }
  const int p_tail = (nfull << 4) + slane;
  if (p_tail < n_pairs) {
    const dev::u32x4 pg = q4_load_w4(wg4 + p_tail);
    const dev::u32x4 pu = q4_load_w4(wu4 + p_tail);
    const uint16_t sg2 = wsg2[p_tail];
    const uint16_t su2 = wsu2[p_tail];
    const dev::u32x4 x0 = sx4[x_slot(p_tail, 0)];
    const dev::u32x4 x1 = sx4[x_slot(p_tail, 1)];
    const dev::u32x4 x2 = sx4[x_slot(p_tail, 2)];
    const dev::u32x4 x3 = sx4[x_slot(p_tail, 3)];
    acc_g = fmaf(q4_e4m3_fast_f(sg2 & 0xffu) * gs, nvfp4_u32x2_dot_h2x8(pg[0], pg[1], x0, x1),
                 fmaf(q4_e4m3_fast_f(sg2 >> 8) * gs, nvfp4_u32x2_dot_h2x8(pg[2], pg[3], x2, x3), acc_g));
    acc_u = fmaf(q4_e4m3_fast_f(su2 & 0xffu) * gs, nvfp4_u32x2_dot_h2x8(pu[0], pu[1], x0, x1),
                 fmaf(q4_e4m3_fast_f(su2 >> 8) * gs, nvfp4_u32x2_dot_h2x8(pu[2], pu[3], x2, x3), acc_u));
  }
  const float g = subwave16_sum(acc_g);
  const float u = subwave16_sum(acc_u);
  if (slane == 0) {
    act[static_cast<size_t>(tk) * moe_ffn + m] = static_cast<uint16_t>(dev::to_bf16(dev::silu(g) * u));
  }
}

#if defined(TS_DEVICE_HIP)
// Single-token gfx1201 path. Fetch weights before staging activations and unroll the four full pairs per lane.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) moe_gate_up_silu_nvfp4_t1_rocm_kernel(
    const uint16_t* x, const uint8_t* w_codes, const uint8_t* w_scales, const float* w_gscales,
    const int32_t* topk_ids, uint16_t* act) {
  static_assert(TS_WARP_SIZE == 32);
  constexpr int K = 2048, moe_ffn = 512;
  TS_SHARED __attribute__((aligned(16))) uint16_t s_x[2048];
  const int tid = static_cast<int>(ts_thread_x());
  const int tk = static_cast<int>(ts_block_y());
  const int e = topk_ids[tk];
  const dev::u32x4 xv = reinterpret_cast<const dev::u32x4*>(x)[tid];
  dev::u32x4* sx4 = reinterpret_cast<dev::u32x4*>(s_x);
  const int slane = tid & 15;
  const int m = static_cast<int>(ts_block_x()) * 16 + (tid >> 4);
  const int N = 2 * moe_ffn;
  const int n_blocks = K >> 4;
  const int n_pairs = n_blocks >> 1;
  const uint8_t* wc = w_codes + static_cast<size_t>(e) * N * (K >> 1);
  const uint8_t* ws = w_scales + static_cast<size_t>(e) * N * n_blocks;
  const float gs = w_gscales[e] * 4194304.0f;
  const dev::u32x4* wg4 = reinterpret_cast<const dev::u32x4*>(wc + static_cast<size_t>(m) * (K >> 1));
  const dev::u32x4* wu4 = reinterpret_cast<const dev::u32x4*>(wc + static_cast<size_t>(moe_ffn + m) * (K >> 1));
  const uint16_t* wsg2 = reinterpret_cast<const uint16_t*>(ws + static_cast<size_t>(m) * n_blocks);
  const uint16_t* wsu2 = reinterpret_cast<const uint16_t*>(ws + static_cast<size_t>(moe_ffn + m) * n_blocks);

  float acc_g = 0.0f;
  float acc_u = 0.0f;
  const int nfull = n_pairs >> 4;
  constexpr bool kTurned = q4_turned();
  const int turn = (kTurned && nfull > 1) ? q4_first_step(tk * moe_ffn + m, nfull) : 0;
  auto step_p = [&](int it) -> int {
    int st = it;
    if constexpr (kTurned) {
      st += turn;
      if (st >= nfull) st -= nfull;
    }
    return (st << 4) + slane;
  };
  {
    int p_cur = step_p(0);
    dev::u32x4 pg_cur = q4_load_w4(wg4 + p_cur);
    dev::u32x4 pu_cur = q4_load_w4(wu4 + p_cur);
    uint16_t sg_cur = wsg2[p_cur];
    uint16_t su_cur = wsu2[p_cur];

    sx4[tid] = q4_bf16x8_to_h2x4(xv);
    ts_barrier();
#pragma unroll 4
    for (int it = 0; it < nfull; ++it) {
      int p_nxt = p_cur;
      dev::u32x4 pg_nxt = {};
      dev::u32x4 pu_nxt = {};
      uint16_t sg_nxt = 0;
      uint16_t su_nxt = 0;
      if (it + 1 < nfull) {
        p_nxt = step_p(it + 1);
        pg_nxt = q4_load_w4(wg4 + p_nxt);
        pu_nxt = q4_load_w4(wu4 + p_nxt);
        sg_nxt = wsg2[p_nxt];
        su_nxt = wsu2[p_nxt];
      }
      q4_issue_before(pg_cur);
      q4_issue_before(pu_cur);
      const dev::u32x4 x0 = sx4[p_cur * 4];
      const dev::u32x4 x1 = sx4[p_cur * 4 + 1];
      const dev::u32x4 x2 = sx4[p_cur * 4 + 2];
      const dev::u32x4 x3 = sx4[p_cur * 4 + 3];
      const float sg0 = q4_e4m3_fast_f(sg_cur & 0xffu) * gs;
      const float sg1 = q4_e4m3_fast_f(sg_cur >> 8) * gs;
      const float su0 = q4_e4m3_fast_f(su_cur & 0xffu) * gs;
      const float su1 = q4_e4m3_fast_f(su_cur >> 8) * gs;
      const float dg0 = nvfp4_u32x2_dot_h2x8(pg_cur[0], pg_cur[1], x0, x1);
      const float dg1 = nvfp4_u32x2_dot_h2x8(pg_cur[2], pg_cur[3], x2, x3);
      const float du0 = nvfp4_u32x2_dot_h2x8(pu_cur[0], pu_cur[1], x0, x1);
      const float du1 = nvfp4_u32x2_dot_h2x8(pu_cur[2], pu_cur[3], x2, x3);
      acc_g = fmaf(sg0, dg0, fmaf(sg1, dg1, acc_g));
      acc_u = fmaf(su0, du0, fmaf(su1, du1, acc_u));
      p_cur = p_nxt;
      pg_cur = pg_nxt;
      pu_cur = pu_nxt;
      sg_cur = sg_nxt;
      su_cur = su_nxt;
    }
  }
  const float g = subwave16_sum(acc_g);
  const float u = subwave16_sum(acc_u);
  if (slane == 0) {
    act[static_cast<size_t>(tk) * moe_ffn + m] = static_cast<uint16_t>(dev::to_bf16(dev::silu(g) * u));
  }
}
#endif

// Wave32 8-lane sub-wave NVFP4 decode down_proj + top_k combine + shared_expert_gate:
// 4 waves (128 threads) = 16 sub-waves of 8 lanes -> 16 output rows per block, 8 KB FP16 LDS for 8*512.
// Avoids 256-block cliff on gfx1201 (gridDim.x = 128 for width = 2048), halves s_act traffic, uses v_dot2_f32_f16.
// Grid: (div_up(width, 16), tokens), Block: 128.
template <bool Fast>
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) moe_down_combine_nvfp4_subwave_rocm_kernel(
    const uint16_t* act, const uint8_t* w_codes, const uint8_t* w_scales, const float* w_gscales, int width,
    int moe_ffn, const int32_t* topk_ids, const float* topk_weights, const uint16_t* shared_out, int ld_shared,
    const uint16_t* shared_gate_logit, int ld_sgate, uint16_t* out, int ld_out, int tokens, int top_k) {
  TS_SHARED __attribute__((aligned(16))) uint16_t s_act[4096];
  const int tid = static_cast<int>(ts_thread_x());
  const int t = Fast ? 0 : static_cast<int>(ts_block_y());
  if (!Fast && t >= tokens) return;
  int local_id = 0;
  float local_weight = 0.0f, route_scale = 0.0f;
  if constexpr (Fast) {
    static_assert(TS_WARP_SIZE == 32);
    width = 2048;
    moe_ffn = 512;
    top_k = 8;
    // Each wave keeps all eight routes in lanes 0..7 for the rotated row lookups.
    const int route = tid & 7;
    local_id = topk_ids[route];
    local_weight = topk_weights[route];
    route_scale = w_gscales[local_id];
  }

  const int sub = tid >> 3;
  const int slane = tid & 7;
  int d = static_cast<int>(ts_block_x()) * 16 + sub;
  if constexpr (Fast) {
    // In each 244-row tile, rows 61 apart usually start on the same expert.
    // Preserve each row's rotation and leave the final 96 rows in order.
    const int wave = 4 * static_cast<int>(ts_block_x()) + (sub >> 2);
    const int group = sub & 3;
    d = wave < 488 ? wave + 183 * (wave / 61) + 61 * group : 4 * wave + group;
  }

  // The tiled T1 launch covers every row exactly. Fetch its first expert before staging activations.
  const int turn_early = Fast && q4_turned() ? q4_first_step(d, 8) : 0;
  struct ExpertTile {
    dev::u32x4 a, b;
    uint16_t sa, sb;
  };
  auto issue = [&](int k) -> ExpertTile {
    const unsigned id = ts_shfl(local_id, k);
    const unsigned row = id * 2048 + d;
    const auto* wc = reinterpret_cast<const dev::u32x4*>(w_codes) + row * 16 + slane;
    const auto* ws = reinterpret_cast<const uint16_t*>(w_scales) + row * 16 + slane;
    return {q4_load_w4(wc), q4_load_w4(wc + 8), ws[0], ws[8]};
  };
  ExpertTile current{};
  if constexpr (Fast) {
    current = issue(turn_early);
#if defined(__HIP_DEVICE_COMPILE__)
    __asm__ volatile("" ::: "memory");
#endif
  }

  const dev::u32x4* ap4 = reinterpret_cast<const dev::u32x4*>(act + static_cast<size_t>(t) * top_k * moe_ffn);
  dev::u32x4* sa4 = reinterpret_cast<dev::u32x4*>(s_act);
  if constexpr (Fast) {
    // Each wave permutes 32 vectors into [route][chunk][lane] order for consecutive LDS reads.
    const int src = (tid & ~31) | ((tid & 7) << 2) | ((tid >> 3) & 3);
#pragma unroll
    for (int off = 0; off < 512; off += 128) sa4[tid + off] = q4_bf16x8_to_h2x4(ap4[src + off]);
  } else {
    const int tot8 = (top_k * moe_ffn) >> 3;
    for (int c = tid; c < tot8; c += 128) sa4[c] = q4_bf16x8_to_h2x4(ap4[c]);
  }
  if constexpr (Fast) local_weight = local_weight * route_scale * 4194304.0f;
  ts_barrier();

  if (d >= width) return;

  const int n_blocks = moe_ffn >> 4;
  const int n_pairs = n_blocks >> 1;
  const size_t row_cbytes = static_cast<size_t>(moe_ffn >> 1);
  const size_t row_sbytes = static_cast<size_t>(n_blocks);
  float lane_acc = 0.0f;

  auto consume = [&](int k_cur, dev::u32x4& p0_cur, dev::u32x4& p1_cur, uint16_t s0_cur,
                     uint16_t s1_cur, float w_cur) {
    q4_issue_before(p0_cur);
    q4_issue_before(p1_cur);
    const dev::u32x4* sa_k = sa4 + k_cur * 64;
    constexpr int stride = Fast ? 8 : 1;
    const int idx0 = Fast ? slane : slane * 4;
    const int idx1 = idx0 + 32;
    const float d00 = nvfp4_u32x2_dot_h2x8(p0_cur[0], p0_cur[1], sa_k[idx0], sa_k[idx0 + stride]);
    const float d01 = nvfp4_u32x2_dot_h2x8(p0_cur[2], p0_cur[3], sa_k[idx0 + 2 * stride], sa_k[idx0 + 3 * stride]);
    const float d10 = nvfp4_u32x2_dot_h2x8(p1_cur[0], p1_cur[1], sa_k[idx1], sa_k[idx1 + stride]);
    const float d11 = nvfp4_u32x2_dot_h2x8(p1_cur[2], p1_cur[3], sa_k[idx1 + 2 * stride], sa_k[idx1 + 3 * stride]);
    float esum = q4_e4m3_fast_f(s0_cur & 0xffu) * d00;
    esum = fmaf(q4_e4m3_fast_f(s0_cur >> 8), d01, esum);
    esum = fmaf(q4_e4m3_fast_f(s1_cur & 0xffu), d10, esum);
    esum = fmaf(q4_e4m3_fast_f(s1_cur >> 8), d11, esum);
    lane_acc = fmaf(w_cur, esum, lane_acc);
  };

  if constexpr (Fast) {
#pragma unroll 1
    for (int it = 0; it < 8; ++it) {
      const int k = (turn_early + it) & 7;
      ExpertTile next{};
      if (it + 1 < 8) next = issue((k + 1) & 7);
      consume(k, current.a, current.b, current.sa, current.sb, ts_shfl(local_weight, k));
      current = next;
    }
  } else if (moe_ffn == 512 && top_k > 0) {
    // Fast path: 16 pairs = 2x 128-bit loads per lane, 2-stage prefetch across top_k experts.
    constexpr bool kTurned = q4_turned();
    const int turn = (kTurned && top_k > 1) ? q4_first_step(d, top_k) : 0;
    auto step_k = [&](int it) -> int {
      int k = it;
      if constexpr (kTurned) {
        k += turn;
        if (k >= top_k) k -= top_k;
      }
      return k;
    };
    int k_cur = step_k(0);
    int e_cur = topk_ids[t * top_k + k_cur];
    float w_cur = topk_weights[t * top_k + k_cur] * w_gscales[e_cur] * 4194304.0f;
    size_t r_cur = static_cast<size_t>(e_cur) * width + d;
    const dev::u32x4* wc4 = reinterpret_cast<const dev::u32x4*>(w_codes + r_cur * row_cbytes);
    const uint16_t* ws2 = reinterpret_cast<const uint16_t*>(w_scales + r_cur * row_sbytes);
    dev::u32x4 p0_cur = q4_load_w4(wc4 + slane);
    dev::u32x4 p1_cur = q4_load_w4(wc4 + slane + 8);
    uint16_t s0_cur = ws2[slane];
    uint16_t s1_cur = ws2[slane + 8];

    for (int it = 0; it < top_k; ++it) {
      int k_nxt = k_cur;
      dev::u32x4 p0_nxt = {};
      dev::u32x4 p1_nxt = {};
      uint16_t s0_nxt = 0;
      uint16_t s1_nxt = 0;
      float w_nxt = 0.0f;
      if (it + 1 < top_k) {
        k_nxt = step_k(it + 1);
        const int e_n = topk_ids[t * top_k + k_nxt];
        w_nxt = topk_weights[t * top_k + k_nxt] * w_gscales[e_n] * 4194304.0f;
        const size_t r_n = static_cast<size_t>(e_n) * width + d;
        const dev::u32x4* wc4_n = reinterpret_cast<const dev::u32x4*>(w_codes + r_n * row_cbytes);
        const uint16_t* ws2_n = reinterpret_cast<const uint16_t*>(w_scales + r_n * row_sbytes);
        p0_nxt = q4_load_w4(wc4_n + slane);
        p1_nxt = q4_load_w4(wc4_n + slane + 8);
        s0_nxt = ws2_n[slane];
        s1_nxt = ws2_n[slane + 8];
      }
      consume(k_cur, p0_cur, p1_cur, s0_cur, s1_cur, w_cur);
      k_cur = k_nxt;
      p0_cur = p0_nxt;
      p1_cur = p1_nxt;
      s0_cur = s0_nxt;
      s1_cur = s1_nxt;
      w_cur = w_nxt;
    }
  } else {
    for (int k = 0; k < top_k; ++k) {
      const int tk = t * top_k + k;
      const int e = topk_ids[tk];
      const float w_tok = topk_weights[tk] * w_gscales[e] * 4194304.0f;
      const size_t row_idx = static_cast<size_t>(e) * width + d;
      const dev::u32x4* wc4 = reinterpret_cast<const dev::u32x4*>(w_codes + row_idx * row_cbytes);
      const uint16_t* ws2 = reinterpret_cast<const uint16_t*>(w_scales + row_idx * row_sbytes);
      const dev::u32x4* sa_k = sa4 + k * (moe_ffn >> 3);
      for (int p = slane; p < n_pairs; p += 8) {
        const dev::u32x4 pd = q4_load_w4(wc4 + p);
        const uint16_t sd = ws2[p];
        const float d0 = nvfp4_u32x2_dot_h2x8(pd[0], pd[1], sa_k[p * 4], sa_k[p * 4 + 1]);
        const float d1 = nvfp4_u32x2_dot_h2x8(pd[2], pd[3], sa_k[p * 4 + 2], sa_k[p * 4 + 3]);
        const float bs0 = q4_e4m3_fast_f(sd & 0xffu) * w_tok;
        const float bs1 = q4_e4m3_fast_f(sd >> 8) * w_tok;
        lane_acc = fmaf(bs0, d0, fmaf(bs1, d1, lane_acc));
      }
    }
  }

  float acc = subwave8_sum(lane_acc);
  if (slane == 0) {
    if (shared_out) {
      const float sg = shared_gate_logit ? sigmoid_f(load_bf16(shared_gate_logit[static_cast<size_t>(t) * ld_sgate])) : 1.0f;
      acc = fmaf(sg, load_bf16(shared_out[static_cast<size_t>(t) * ld_shared + d]), acc);
    }
    out[static_cast<size_t>(t) * ld_out + d] = static_cast<uint16_t>(dev::to_bf16(acc));
  }
}

#if defined(TS_DEVICE_HIP)
// Single-token gfx1201 path. Fetch the first expert before staging activations.
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) moe_down_combine_nvfp4_t1_rocm_kernel(
    const uint16_t* act, const uint8_t* w_codes, const uint8_t* w_scales, const float* w_gscales, int width,
    int moe_ffn, const int32_t* topk_ids, const float* topk_weights, const uint16_t* shared_out, int ld_shared,
    const uint16_t* shared_gate_logit, int ld_sgate, uint16_t* out, int ld_out, int tokens, int top_k) {
  static_assert(TS_WARP_SIZE == 32);
  width = 2048;
  moe_ffn = 512;
  top_k = 8;
  (void)tokens;
  constexpr int t = 0;
  TS_SHARED __attribute__((aligned(16))) uint16_t s_act[4096];
  const int tid = static_cast<int>(ts_thread_x());
  const dev::u32x4* ap4 = reinterpret_cast<const dev::u32x4*>(act);
  dev::u32x4* sa4 = reinterpret_cast<dev::u32x4*>(s_act);
  const int slane = tid & 7;
  const int d = static_cast<int>(ts_block_x()) * 16 + (tid >> 3);
  constexpr size_t row_cbytes = 256, row_sbytes = 32;
  float lane_acc = 0.0f;
  {
    constexpr bool kTurned = q4_turned();
    const int turn = (kTurned && top_k > 1) ? q4_first_step(d, top_k) : 0;
    auto step_k = [&](int it) -> int {
      int k = it;
      if constexpr (kTurned) {
        k += turn;
        if (k >= top_k) k -= top_k;
      }
      return k;
    };
    int k_cur = step_k(0);
    int e_cur = topk_ids[t * top_k + k_cur];
    float w_cur = topk_weights[t * top_k + k_cur] * w_gscales[e_cur] * 4194304.0f;
    size_t r_cur = static_cast<size_t>(e_cur) * width + d;
    const dev::u32x4* wc4 = reinterpret_cast<const dev::u32x4*>(w_codes + r_cur * row_cbytes);
    const uint16_t* ws2 = reinterpret_cast<const uint16_t*>(w_scales + r_cur * row_sbytes);
    dev::u32x4 p0_cur = q4_load_w4(wc4 + slane);
    dev::u32x4 p1_cur = q4_load_w4(wc4 + slane + 8);
    uint16_t s0_cur = ws2[slane];
    uint16_t s1_cur = ws2[slane + 8];

#pragma unroll
    for (int c = tid; c < 512; c += 128) sa4[c] = q4_bf16x8_to_h2x4(ap4[c]);
    ts_barrier();

#pragma unroll 2
    for (int it = 0; it < top_k; ++it) {
      int k_nxt = k_cur;
      dev::u32x4 p0_nxt = {};
      dev::u32x4 p1_nxt = {};
      uint16_t s0_nxt = 0;
      uint16_t s1_nxt = 0;
      float w_nxt = 0.0f;
      if (it + 1 < top_k) {
        k_nxt = step_k(it + 1);
        const int tk_n = t * top_k + k_nxt;
        const int e_n = topk_ids[tk_n];
        w_nxt = topk_weights[tk_n] * w_gscales[e_n] * 4194304.0f;
        const size_t r_n = static_cast<size_t>(e_n) * width + d;
        const dev::u32x4* wc4_n = reinterpret_cast<const dev::u32x4*>(w_codes + r_n * row_cbytes);
        const uint16_t* ws2_n = reinterpret_cast<const uint16_t*>(w_scales + r_n * row_sbytes);
        p0_nxt = q4_load_w4(wc4_n + slane);
        p1_nxt = q4_load_w4(wc4_n + slane + 8);
        s0_nxt = ws2_n[slane];
        s1_nxt = ws2_n[slane + 8];
      }
      q4_issue_before(p0_cur);
      q4_issue_before(p1_cur);
      const dev::u32x4* sa_k = sa4 + k_cur * 64;
      const int idx0 = slane * 4;
      const int idx1 = (slane + 8) * 4;
      const float d00 = nvfp4_u32x2_dot_h2x8(p0_cur[0], p0_cur[1], sa_k[idx0], sa_k[idx0 + 1]);
      const float d01 = nvfp4_u32x2_dot_h2x8(p0_cur[2], p0_cur[3], sa_k[idx0 + 2], sa_k[idx0 + 3]);
      const float d10 = nvfp4_u32x2_dot_h2x8(p1_cur[0], p1_cur[1], sa_k[idx1], sa_k[idx1 + 1]);
      const float d11 = nvfp4_u32x2_dot_h2x8(p1_cur[2], p1_cur[3], sa_k[idx1 + 2], sa_k[idx1 + 3]);
      float esum = q4_e4m3_fast_f(s0_cur & 0xffu) * d00;
      esum = fmaf(q4_e4m3_fast_f(s0_cur >> 8), d01, esum);
      esum = fmaf(q4_e4m3_fast_f(s1_cur & 0xffu), d10, esum);
      esum = fmaf(q4_e4m3_fast_f(s1_cur >> 8), d11, esum);
      lane_acc = fmaf(w_cur, esum, lane_acc);
      k_cur = k_nxt;
      p0_cur = p0_nxt;
      p1_cur = p1_nxt;
      s0_cur = s0_nxt;
      s1_cur = s1_nxt;
      w_cur = w_nxt;
    }
  }

  float acc = subwave8_sum(lane_acc);
  if (slane == 0) {
    if (shared_out) {
      const float sg = shared_gate_logit ? sigmoid_f(load_bf16(shared_gate_logit[static_cast<size_t>(t) * ld_sgate])) : 1.0f;
      acc = fmaf(sg, load_bf16(shared_out[static_cast<size_t>(t) * ld_shared + d]), acc);
    }
    out[static_cast<size_t>(t) * ld_out + d] = static_cast<uint16_t>(dev::to_bf16(acc));
  }
}
#endif

// Compact single-block expert packer for small-B verify (tokens in 2..16, total_tk < 256, total_tk <= num_experts):
// Writes expert_offsets[0] = n_active, expert_offsets[1 + idx] = (e << 16) | (start << 8) | count,
// and expert_tks[start .. start + count) = tk indices routed to expert e.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) moe_pack_smallb_rocm_kernel(const int32_t* topk_ids, int total_tk, int num_experts,
                                                                 int32_t* expert_offsets, int32_t* expert_tks) {
  TS_SHARED int32_t s_counts[512];
  TS_SHARED int32_t s_cursor[512];
  const int tid = static_cast<int>(ts_thread_x());
  for (int e = tid; e < num_experts; e += 256) s_counts[e] = 0;
  ts_barrier();

  for (int tk = tid; tk < total_tk; tk += 256) {
    const int e = topk_ids[tk];
    if (e >= 0 && e < num_experts) atomicAdd(&s_counts[e], 1);
  }
  ts_barrier();

  if (tid == 0) {
    int32_t sum = 0;
    int32_t n_active = 0;
    for (int e = 0; e < num_experts; ++e) {
      const int32_t cnt = s_counts[e];
      s_cursor[e] = sum;
      if (cnt > 0) {
        expert_offsets[1 + n_active] = (e << 16) | (sum << 8) | cnt;
        ++n_active;
      }
      sum += cnt;
    }
    expert_offsets[0] = n_active;
  }
  ts_barrier();

  for (int tk = tid; tk < total_tk; tk += 256) {
    const int e = topk_ids[tk];
    if (e >= 0 && e < num_experts) {
      const int pos = atomicAdd(&s_cursor[e], 1);
      expert_tks[pos] = tk;
    }
  }
}

// Small-B (B = 2..16) expert-grouped NVFP4 gate_up + SiLU:
// Reuses each active expert's weight loads across up to 4 tokens sharing that expert.
// Grid: (div_up(moe_ffn, 8), total_tk), Block: 128 (8 sub-waves of 16 lanes).
// The packed T4 variant distributes the row tiles over x and z, keeping y in expert order.
template <int TilesPerGroup = 0>
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) moe_gate_up_silu_smallb_rocm_kernel(
    const uint16_t* x, int ldx, const uint8_t* w_codes, const uint8_t* w_scales, const float* w_gscales, int moe_ffn,
    int K, int top_k, const int32_t* expert_offsets, const int32_t* expert_tks, uint16_t* act) {
  const int by = static_cast<int>(ts_block_y());
  const int n_active = expert_offsets[0];
  if (by >= n_active) return;

  const int32_t desc = expert_offsets[1 + by];
  const int e = (desc >> 16) & 0xffff;
  const int start = (desc >> 8) & 0xff;
  const int count = desc & 0xff;

  TS_SHARED __attribute__((aligned(16))) uint16_t s_x[4][2048];
  TS_SHARED int32_t s_tk[4];

  const int tid = static_cast<int>(ts_thread_x());
  const int sub = tid >> 4;
  const int slane = tid & 15;
  int tile = static_cast<int>(ts_block_x());
  if constexpr (TilesPerGroup > 0) tile += static_cast<int>(ts_block_z()) * TilesPerGroup;
  const int m = tile * 8 + sub;

  const int N = 2 * moe_ffn;
  const int n_blocks = K >> 4;
  const int n_pairs = n_blocks >> 1;
  const int K8 = K >> 3;
  const uint8_t* wc = w_codes + static_cast<size_t>(e) * N * (K >> 1);
  const uint8_t* ws = w_scales + static_cast<size_t>(e) * N * n_blocks;
  const float gs = w_gscales[e] * 4194304.0f;
  const int mr = (m < moe_ffn) ? m : (moe_ffn - 1);
  const dev::u32x4* wg4 = reinterpret_cast<const dev::u32x4*>(wc + static_cast<size_t>(mr) * (K >> 1));
  const dev::u32x4* wu4 = reinterpret_cast<const dev::u32x4*>(wc + static_cast<size_t>(moe_ffn + mr) * (K >> 1));
  const uint16_t* wsg2 = reinterpret_cast<const uint16_t*>(ws + static_cast<size_t>(mr) * n_blocks);
  const uint16_t* wsu2 = reinterpret_cast<const uint16_t*>(ws + static_cast<size_t>(moe_ffn + mr) * n_blocks);

  for (int c0 = 0; c0 < count; c0 += 4) {
    const int nc = (count - c0 < 4) ? (count - c0) : 4;
    if (tid < nc) s_tk[tid] = expert_tks[start + c0 + tid];
    ts_barrier();

    for (int c = 0; c < nc; ++c) {
      const int tok = s_tk[c] / top_k;
      const dev::u32x4* xp4 = reinterpret_cast<const dev::u32x4*>(x + static_cast<size_t>(tok) * ldx);
      dev::u32x4* sx4 = reinterpret_cast<dev::u32x4*>(s_x[c]);
      for (int i = tid; i < K8; i += 128) sx4[i] = q4_bf16x8_to_h2x4(xp4[i]);
    }
    ts_barrier();

    if (m < moe_ffn) {
      if (nc == 1) {
        const dev::u32x4* sx4 = reinterpret_cast<const dev::u32x4*>(s_x[0]);
        float acc_g = 0.0f;
        float acc_u = 0.0f;
        int p = slane;
        if (p < n_pairs) {
          dev::u32x4 pg_cur = q4_load_w4(wg4 + p);
          dev::u32x4 pu_cur = q4_load_w4(wu4 + p);
          uint16_t sg_cur = wsg2[p];
          uint16_t su_cur = wsu2[p];
          for (; p < n_pairs; p += 16) {
            const int pn = p + 16;
            dev::u32x4 pg_nxt = {};
            dev::u32x4 pu_nxt = {};
            uint16_t sg_nxt = 0;
            uint16_t su_nxt = 0;
            if (pn < n_pairs) {
              pg_nxt = q4_load_w4(wg4 + pn);
              pu_nxt = q4_load_w4(wu4 + pn);
              sg_nxt = wsg2[pn];
              su_nxt = wsu2[pn];
            }
            q4_issue_before(pg_cur);
            q4_issue_before(pu_cur);
            const dev::u32x4 x0 = sx4[p * 4];
            const dev::u32x4 x1 = sx4[p * 4 + 1];
            const dev::u32x4 x2 = sx4[p * 4 + 2];
            const dev::u32x4 x3 = sx4[p * 4 + 3];
            const float sg0 = q4_e4m3_fast_f(sg_cur & 0xffu) * gs;
            const float sg1 = q4_e4m3_fast_f(sg_cur >> 8) * gs;
            const float su0 = q4_e4m3_fast_f(su_cur & 0xffu) * gs;
            const float su1 = q4_e4m3_fast_f(su_cur >> 8) * gs;
            const float dg0 = nvfp4_u32x2_dot_h2x8(pg_cur[0], pg_cur[1], x0, x1);
            const float dg1 = nvfp4_u32x2_dot_h2x8(pg_cur[2], pg_cur[3], x2, x3);
            const float du0 = nvfp4_u32x2_dot_h2x8(pu_cur[0], pu_cur[1], x0, x1);
            const float du1 = nvfp4_u32x2_dot_h2x8(pu_cur[2], pu_cur[3], x2, x3);
            acc_g = fmaf(sg0, dg0, fmaf(sg1, dg1, acc_g));
            acc_u = fmaf(su0, du0, fmaf(su1, du1, acc_u));
            pg_cur = pg_nxt;
            pu_cur = pu_nxt;
            sg_cur = sg_nxt;
            su_cur = su_nxt;
          }
        }
        const float g = subwave16_sum(acc_g);
        const float u = subwave16_sum(acc_u);
        if (slane == 0) {
          act[static_cast<size_t>(s_tk[0]) * moe_ffn + m] = static_cast<uint16_t>(dev::to_bf16(dev::silu(g) * u));
        }
      } else {
        float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int p = slane;
        if (p < n_pairs) {
          dev::u32x4 pg_cur = q4_load_w4(wg4 + p);
          dev::u32x4 pu_cur = q4_load_w4(wu4 + p);
          uint16_t sg_cur = wsg2[p];
          uint16_t su_cur = wsu2[p];
          for (; p < n_pairs; p += 16) {
            const int pn = p + 16;
            dev::u32x4 pg_nxt = {};
            dev::u32x4 pu_nxt = {};
            uint16_t sg_nxt = 0;
            uint16_t su_nxt = 0;
            if (pn < n_pairs) {
              pg_nxt = q4_load_w4(wg4 + pn);
              pu_nxt = q4_load_w4(wu4 + pn);
              sg_nxt = wsg2[pn];
              su_nxt = wsu2[pn];
            }
            q4_issue_before(pg_cur);
            q4_issue_before(pu_cur);
            const float sg0 = q4_e4m3_fast_f(sg_cur & 0xffu) * gs;
            const float sg1 = q4_e4m3_fast_f(sg_cur >> 8) * gs;
            const float su0 = q4_e4m3_fast_f(su_cur & 0xffu) * gs;
            const float su1 = q4_e4m3_fast_f(su_cur >> 8) * gs;
            for (int c = 0; c < nc; ++c) {
              const dev::u32x4* sx4 = reinterpret_cast<const dev::u32x4*>(s_x[c]);
              const dev::u32x4 x0 = sx4[p * 4];
              const dev::u32x4 x1 = sx4[p * 4 + 1];
              const dev::u32x4 x2 = sx4[p * 4 + 2];
              const dev::u32x4 x3 = sx4[p * 4 + 3];
              const float dg0 = nvfp4_u32x2_dot_h2x8(pg_cur[0], pg_cur[1], x0, x1);
              const float dg1 = nvfp4_u32x2_dot_h2x8(pg_cur[2], pg_cur[3], x2, x3);
              const float du0 = nvfp4_u32x2_dot_h2x8(pu_cur[0], pu_cur[1], x0, x1);
              const float du1 = nvfp4_u32x2_dot_h2x8(pu_cur[2], pu_cur[3], x2, x3);
              acc_g[c] = fmaf(sg0, dg0, fmaf(sg1, dg1, acc_g[c]));
              acc_u[c] = fmaf(su0, du0, fmaf(su1, du1, acc_u[c]));
            }
            pg_cur = pg_nxt;
            pu_cur = pu_nxt;
            sg_cur = sg_nxt;
            su_cur = su_nxt;
          }
        }
        for (int c = 0; c < nc; ++c) {
          const float g = subwave16_sum(acc_g[c]);
          const float u = subwave16_sum(acc_u[c]);
          if (slane == 0) {
            act[static_cast<size_t>(s_tk[c]) * moe_ffn + m] = static_cast<uint16_t>(dev::to_bf16(dev::silu(g) * u));
          }
        }
      }
    }
    if (c0 + 4 < count) ts_barrier();
  }
}

// Small-B (B = 2..16) expert-grouped NVFP4 down_proj:
// Reuses each active expert's down weight loads across up to 4 tokens sharing that expert.
// Grid: (div_up(width, 16), total_tk), Block: 128 (16 sub-waves of 8 lanes).
template <bool Ordered>
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) moe_down_smallb_rocm_kernel(
    const uint16_t* act, const uint8_t* w_codes, const uint8_t* w_scales, const float* w_gscales, int width,
    int moe_ffn, int top_k, const float* topk_weights, const int32_t* expert_offsets, const int32_t* expert_tks,
    float* down_accum) {
  const int by = static_cast<int>(ts_block_y());
  const int n_active = expert_offsets[0];
  if (by >= n_active) return;

  const int32_t desc = expert_offsets[1 + by];
  const int e = (desc >> 16) & 0xffff;
  const int start = (desc >> 8) & 0xff;
  const int count = desc & 0xff;

  TS_SHARED __attribute__((aligned(16))) uint16_t s_act[4][1024];
  TS_SHARED int32_t s_tk[4];
  TS_SHARED int32_t s_tok[4];
  TS_SHARED float s_wt[4];

  const int tid = static_cast<int>(ts_thread_x());
  const int sub = tid >> 3;
  const int slane = tid & 7;
  const int d = static_cast<int>(ts_block_x()) * 16 + sub;

  const int n_blocks = moe_ffn >> 4;
  const int n_pairs = n_blocks >> 1;
  const int M8 = moe_ffn >> 3;
  const float gs = w_gscales[e] * 4194304.0f;
  const int dr = (d < width) ? d : (width - 1);
  const size_t row_idx = static_cast<size_t>(e) * width + dr;
  const dev::u32x4* wc4 = reinterpret_cast<const dev::u32x4*>(w_codes + row_idx * static_cast<size_t>(moe_ffn >> 1));
  const uint16_t* ws2 = reinterpret_cast<const uint16_t*>(w_scales + row_idx * static_cast<size_t>(n_blocks));

  for (int c0 = 0; c0 < count; c0 += 4) {
    const int nc = (count - c0 < 4) ? (count - c0) : 4;
    if (tid < nc) {
      const int tk = expert_tks[start + c0 + tid];
      s_tk[tid] = tk;
      if constexpr (!Ordered) s_tok[tid] = tk / top_k;
      s_wt[tid] = topk_weights[tk] * gs;
    }
    ts_barrier();

    for (int c = 0; c < nc; ++c) {
      const dev::u32x4* ap4 = reinterpret_cast<const dev::u32x4*>(act + static_cast<size_t>(s_tk[c]) * moe_ffn);
      dev::u32x4* sa4 = reinterpret_cast<dev::u32x4*>(s_act[c]);
      for (int i = tid; i < M8; i += 128) sa4[i] = q4_bf16x8_to_h2x4(ap4[i]);
    }
    ts_barrier();

    if (d < width) {
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      int p = slane;
      if (p < n_pairs) {
        dev::u32x4 pd_cur = q4_load_w4(wc4 + p);
        uint16_t sd_cur = ws2[p];
        for (; p < n_pairs; p += 8) {
          const int pn = p + 8;
          dev::u32x4 pd_nxt = {};
          uint16_t sd_nxt = 0;
          if (pn < n_pairs) {
            pd_nxt = q4_load_w4(wc4 + pn);
            sd_nxt = ws2[pn];
          }
          q4_issue_before(pd_cur);
          const float s0 = q4_e4m3_fast_f(sd_cur & 0xffu);
          const float s1 = q4_e4m3_fast_f(sd_cur >> 8);
          for (int c = 0; c < nc; ++c) {
            const dev::u32x4* sa4 = reinterpret_cast<const dev::u32x4*>(s_act[c]);
            const float d0 = nvfp4_u32x2_dot_h2x8<Ordered>(pd_cur[0], pd_cur[1], sa4[p * 4], sa4[p * 4 + 1]);
            const float d1 = nvfp4_u32x2_dot_h2x8<Ordered>(pd_cur[2], pd_cur[3], sa4[p * 4 + 2], sa4[p * 4 + 3]);
            acc[c] = fmaf(s0, d0, fmaf(s1, d1, acc[c]));
          }
          pd_cur = pd_nxt;
          sd_cur = sd_nxt;
        }
      }
      for (int c = 0; c < nc; ++c) {
        const float v = subwave8_sum(acc[c]);
        if (slane == 0) {
          if constexpr (Ordered) {
            // Each packed route owns one row, including repeated experts.
            down_accum[static_cast<size_t>(s_tk[c]) * width + d] = s_wt[c] * v;
          } else {
            atomicAdd(&down_accum[static_cast<size_t>(s_tok[c]) * width + d], s_wt[c] * v);
          }
        }
      }
    }
    if (c0 + 4 < count) ts_barrier();
  }
}

#if defined(TS_DEVICE_HIP)
// Scaled E2M1 half values have zero low bytes. Interleave both high bytes
// with zeros, preserving the signs including negative zero.
TS_DEVICE ts_half2_v down_pair_h2(uint32_t word, int j) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1151__)
  const unsigned even = ((word << 1) & 0x0e0e0e0eu) | ((word << 4) & 0x80808080u);
  const unsigned odd = ((word >> 3) & 0x0e0e0e0eu) | (word & 0x80808080u);
  return ts_bit_cast<ts_half2_v>(__builtin_amdgcn_perm(odd, even, 0x040c000cu + j * 0x01000100u));
#else
  return q4_e2m1_pair_h2(word, j);
#endif
}

// Two output rows reuse the activation vectors. Decode each weight pair
// once for all routes, keeping the original two independent dot chains.
template <bool Ordered, int Routes>
TS_DEVICE void down_route_pairs(const dev::u32x4 (*tile)[64], const dev::u32x4 (*w)[2], const uint16_t (*sc)[2],
                                const int32_t* routes, int nc, const float* topk_weights, float gs, int d, float* down) {
  const int slane = ts_thread_x() & 7;
  float acc[2][Routes]{};
#pragma unroll
  for (int step = 0; step < 2; ++step) {
    const int p = slane + 8 * step;
    float dots[2][2][Routes];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      dev::u32x4 x0[Routes], x1[Routes];
#pragma unroll
      for (int c = 0; c < Routes; ++c) {
        x0[c] = tile[c][32 * h + p];
        x1[c] = tile[c][32 * h + 16 + p];
      }
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        float a[Routes]{}, b[Routes]{};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const auto w0 = down_pair_h2(w[r][step][2 * h], j);
          const auto w1 = down_pair_h2(w[r][step][2 * h + 1], j);
#pragma unroll
          for (int c = 0; c < Routes; ++c) {
            a[c] = nvfp4_dot2<Ordered>(ts_bit_cast<ts_half2_v>(x0[c][j]), w0, a[c]);
            b[c] = nvfp4_dot2<Ordered>(ts_bit_cast<ts_half2_v>(x1[c][j]), w1, b[c]);
          }
        }
#pragma unroll
        for (int c = 0; c < Routes; ++c) dots[r][h][c] = a[c] + b[c];
      }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const float s0 = q4_e4m3_fast_f(sc[r][step] & 255u);
      const float s1 = q4_e4m3_fast_f(sc[r][step] >> 8);
#pragma unroll
      for (int c = 0; c < Routes; ++c)
        acc[r][c] = fmaf(s0, dots[r][0][c], fmaf(s1, dots[r][1][c], acc[r][c]));
    }
  }
#pragma unroll
  for (int c = 0; c < Routes; ++c) {
    if (c < nc) {
      const int tk = routes[c];
      const float wt = topk_weights[tk] * gs;
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const float v = subwave8_sum(acc[r][c]);
        if (!slane) {
          const int col = d + 16 * r;
          if constexpr (Ordered) down[tk * 2048 + col] = wt * v;
          else atomicAdd(&down[(tk >> 3) * 2048 + col], wt * v);
        }
      }
    }
  }
}

template <bool Ordered>
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) moe_down_paired_kernel(
    const uint16_t* act, const uint8_t* codes, const uint8_t* scales, const float* global_scales,
    const float* topk_weights, const int32_t* offsets, const int32_t* tks, float* down) {
  static_assert(TS_WARP_SIZE == 32);
  const int by = ts_block_y();
  if (by >= offsets[0]) return;
  const int desc = offsets[1 + by];
  const int expert = (desc >> 16) & 65535, first = (desc >> 8) & 255, count = desc & 255;
  const int tid = ts_thread_x(), d = ts_block_x() * 32 + (tid >> 3);
  dev::u32x4 w[2][2];
  uint16_t sc[2][2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int idx = (expert * 2048 + d + 16 * r) * 16 + (tid & 7) + 8 * j;
      w[r][j] = q4_load_w4(reinterpret_cast<const dev::u32x4*>(codes) + idx);
      sc[r][j] = reinterpret_cast<const uint16_t*>(scales)[idx];
    }
  }
  const float gs = global_scales[expert] * 4194304.0f;
  TS_SHARED dev::u32x4 tile[4][64];
  for (int base = 0; base < count; base += 4) {
    const int nc = count - base < 4 ? count - base : 4;
    const auto* routes = tks + first + base;
    // Pad three routes with the last valid input. Only the first nc write.
    const int slots = nc == 3 ? 4 : nc;
    for (int i = tid; i < 64 * slots; i += 128) {
      const int c = i / 64, j = i % 64;
      const int tk = routes[c < nc ? c : nc - 1];
      const auto x = reinterpret_cast<const dev::u32x4*>(act)[tk * 64 + j];
      tile[c][(j & 3) * 16 + j / 4] = q4_bf16x8_to_h2x4(x);
    }
    ts_barrier();
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      q4_issue_before(w[r][0]);
      q4_issue_before(w[r][1]);
    }
    if (nc == 1) down_route_pairs<Ordered, 1>(tile, w, sc, routes, nc, topk_weights, gs, d, down);
    else if (nc == 2) down_route_pairs<Ordered, 2>(tile, w, sc, routes, nc, topk_weights, gs, d, down);
    else down_route_pairs<Ordered, 4>(tile, w, sc, routes, nc, topk_weights, gs, d, down);
    if (base + 4 < count) ts_barrier();
  }
}
#endif

#endif  // !defined(__CUDACC__)

// Fast NVFP4 decode gate_up + SiLU: 8 warps/block sharing BF16 s_x[K] (4 KB LDS for K=2048 -> max occupancy).
// Fuses gate and up dot products in a single pass over s_x to halve LDS reads + BF16 unpacks and double weight MLP.
// Grid: (div_up(moe_ffn, 8), tokens * top_k), Block: 8 * TS_WARP_SIZE (256).
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) moe_gate_up_silu_nvfp4_decode_kernel(
    const uint16_t* x, int ldx, const uint8_t* w_codes, const uint8_t* w_scales, const float* w_gscales, int moe_ffn,
    int K, const int32_t* topk_ids, uint16_t* act, int tokens, int top_k) {
  TS_SHARED __attribute__((aligned(16))) uint16_t s_x[4096];
  const int tid = static_cast<int>(ts_thread_x());
  const int bdim = 8 * TS_WARP_SIZE;
  const int tk = static_cast<int>(ts_block_y());
  if (tk >= tokens * top_k) return;
  const int t = tk / top_k;
  const uint32_t* xp32 = reinterpret_cast<const uint32_t*>(x + static_cast<size_t>(t) * ldx);
  uint32_t* sx32 = reinterpret_cast<uint32_t*>(s_x);
  const int K2 = K / 2;
  for (int c = tid; c < K2; c += bdim) sx32[c] = xp32[c];
  ts_barrier();

  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;
  const int m = static_cast<int>(ts_block_x()) * 8 + warp;
  if (m >= moe_ffn) return;

  const int e = topk_ids[tk];
  const int N = 2 * moe_ffn;
  const int n_blocks = K / 16;
  const uint8_t* wc = w_codes + static_cast<size_t>(e) * N * (K / 2);
  const uint8_t* ws = w_scales + static_cast<size_t>(e) * N * n_blocks;
  const float gs = w_gscales[e];
  const uint64_t* wg64 = reinterpret_cast<const uint64_t*>(wc + static_cast<size_t>(m) * (K / 2));
  const uint64_t* wu64 = reinterpret_cast<const uint64_t*>(wc + static_cast<size_t>(moe_ffn + m) * (K / 2));
  const uint8_t* wsg = ws + static_cast<size_t>(m) * n_blocks;
  const uint8_t* wsu = ws + static_cast<size_t>(moe_ffn + m) * n_blocks;

  float acc_g = 0.0f;
  float acc_u = 0.0f;
  for (int b = lane; b < n_blocks; b += TS_WARP_SIZE) {
    const float bsg = e4m3_f(wsg[b]) * gs;
    const float bsu = e4m3_f(wsu[b]) * gs;
    const uint64_t pg = wg64[b];
    const uint64_t pu = wu64[b];
    const uint32_t* sx_b = sx32 + b * 8;
    float sum_g = 0.0f;
    float sum_u = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint32_t xv = sx_b[j];
      const float x0 = __uint_as_float(xv << 16);
      const float x1 = __uint_as_float(xv & 0xffff0000u);
      const uint32_t bg = static_cast<uint32_t>((pg >> (j * 8)) & 0xffu);
      const uint32_t bu = static_cast<uint32_t>((pu >> (j * 8)) & 0xffu);
      sum_g = fmaf(e2m1_f(bg & 0xfu), x0, fmaf(e2m1_f((bg >> 4) & 0xfu), x1, sum_g));
      sum_u = fmaf(e2m1_f(bu & 0xfu), x0, fmaf(e2m1_f((bu >> 4) & 0xfu), x1, sum_u));
    }
    acc_g = fmaf(bsg, sum_g, acc_g);
    acc_u = fmaf(bsu, sum_u, acc_u);
  }
  const float g = ts_warp_sum(acc_g);
  const float u = ts_warp_sum(acc_u);
  if (lane == 0) {
    act[static_cast<size_t>(tk) * moe_ffn + m] = static_cast<uint16_t>(dev::to_bf16(dev::silu(g) * u));
  }
}

// Fast NVFP4 decode down_proj + top_k combine + shared_expert_gate: 8 warps/block.
// When top_k * moe_ffn <= 4096 (e.g. Qwen4 8 * 512 = 4096 = 8 KB LDS), loads all top_k activations in a single
// barrier instead of 2*top_k barriers so all experts stream back-to-back without synchronization stalls.
// Grid: (div_up(width, 8), tokens), Block: 8 * TS_WARP_SIZE (256).
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) moe_down_combine_nvfp4_decode_kernel(
    const uint16_t* act, const uint8_t* w_codes, const uint8_t* w_scales, const float* w_gscales, int width,
    int moe_ffn, const int32_t* topk_ids, const float* topk_weights, const uint16_t* shared_out, int ld_shared,
    const uint16_t* shared_gate_logit, int ld_sgate, uint16_t* out, int ld_out, int tokens, int top_k) {
  TS_SHARED __attribute__((aligned(16))) uint16_t s_act[4096];
  const int tid = static_cast<int>(ts_thread_x());
  const int bdim = 8 * TS_WARP_SIZE;
  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;
  const int d = static_cast<int>(ts_block_x()) * 8 + warp;
  const int t = static_cast<int>(ts_block_y());
  if (t >= tokens) return;

  float acc = 0.0f;
  uint32_t* sa32 = reinterpret_cast<uint32_t*>(s_act);
  if (top_k * moe_ffn <= 4096) {
    const uint32_t* ap32 = reinterpret_cast<const uint32_t*>(act + static_cast<size_t>(t) * top_k * moe_ffn);
    const int tot2 = (top_k * moe_ffn) / 2;
    for (int c = tid; c < tot2; c += bdim) sa32[c] = ap32[c];
    ts_barrier();
    if (d < width) {
      const int n_blocks = moe_ffn / 16;
      const size_t row_cbytes = static_cast<size_t>(moe_ffn / 2);
      const size_t row_sbytes = static_cast<size_t>(n_blocks);
      float lane_acc = 0.0f;
      for (int k = 0; k < top_k; ++k) {
        const int tk = t * top_k + k;
        const int e = topk_ids[tk];
        const float w_tok = topk_weights[tk] * w_gscales[e];
        const size_t row_idx = static_cast<size_t>(e) * width + d;
        const uint64_t* wc64 = reinterpret_cast<const uint64_t*>(w_codes + row_idx * row_cbytes);
        const uint8_t* ws = w_scales + row_idx * row_sbytes;
        const uint32_t* sa_k = sa32 + k * (moe_ffn / 2);
        for (int b = lane; b < n_blocks; b += TS_WARP_SIZE) {
          const float bs = e4m3_f(ws[b]) * w_tok;
          const uint64_t packed = wc64[b];
          const uint32_t* xp32 = sa_k + b * 8;
          float bsum = 0.0f;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const uint32_t byte = static_cast<uint32_t>((packed >> (j * 8)) & 0xffu);
            const uint32_t xv = xp32[j];
            const float x0 = __uint_as_float(xv << 16);
            const float x1 = __uint_as_float(xv & 0xffff0000u);
            bsum = fmaf(e2m1_f(byte & 0xfu), x0, fmaf(e2m1_f((byte >> 4) & 0xfu), x1, bsum));
          }
          lane_acc = fmaf(bs, bsum, lane_acc);
        }
      }
      acc = ts_warp_sum(lane_acc);
    }
  } else {
    const int M2 = moe_ffn / 2;
    for (int k = 0; k < top_k; ++k) {
      const int tk = t * top_k + k;
      const uint32_t* ap32 = reinterpret_cast<const uint32_t*>(act + static_cast<size_t>(tk) * moe_ffn);
      for (int c = tid; c < M2; c += bdim) sa32[c] = ap32[c];
      ts_barrier();
      if (d < width) {
        const int e = topk_ids[tk];
        const size_t row_idx = static_cast<size_t>(e) * width + d;
        const float val = expert_row_dot_nvfp4_bf16smem(w_codes + row_idx * (moe_ffn / 2),
                                                        w_scales + row_idx * (moe_ffn / 16), w_gscales[e], s_act,
                                                        moe_ffn, lane);
        if (lane == 0) acc = fmaf(topk_weights[tk], val, acc);
      }
      ts_barrier();
    }
  }
  if (d < width && lane == 0) {
    if (shared_out) {
      const float sg = shared_gate_logit ? sigmoid_f(load_bf16(shared_gate_logit[static_cast<size_t>(t) * ld_sgate])) : 1.0f;
      acc = fmaf(sg, load_bf16(shared_out[static_cast<size_t>(t) * ld_shared + d]), acc);
    }
    out[static_cast<size_t>(t) * ld_out + d] = static_cast<uint16_t>(dev::to_bf16(acc));
  }
}

// ---- Token-Grouped Prefill MoE (NVFP4, TILE_T=16 weight reuse in registers) ----

// Single-block token grouping: fills expert_offsets[0..num_experts] and expert_tks[0..total_tk).
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) moe_group_tokens_kernel(const int32_t* topk_ids, int total_tk, int num_experts,
                                                             int32_t* expert_offsets, int32_t* expert_tks) {
  TS_SHARED int32_t s_counts[512];
  TS_SHARED int32_t s_cursor[512];
  const int tid = static_cast<int>(ts_thread_x());
  for (int e = tid; e < num_experts; e += 256) s_counts[e] = 0;
  ts_barrier();

  for (int tk = tid; tk < total_tk; tk += 256) {
    const int e = topk_ids[tk];
    if (e >= 0 && e < num_experts) atomicAdd(&s_counts[e], 1);
  }
  ts_barrier();

  if (tid == 0) {
    int32_t sum = 0;
    for (int e = 0; e < num_experts; ++e) {
      expert_offsets[e] = sum;
      s_cursor[e] = sum;
      sum += s_counts[e];
    }
    expert_offsets[num_experts] = sum;
  }
  ts_barrier();

  for (int tk = tid; tk < total_tk; tk += 256) {
    const int e = topk_ids[tk];
    if (e >= 0 && e < num_experts) {
      const int pos = atomicAdd(&s_cursor[e], 1);
      expert_tks[pos] = tk;
    }
  }
}

// Each E2M1 magnitude maps to an FP16 value with a zero low byte. Select
// four high bytes per permute, restore signs, then interleave with zeros.
#if defined(__HIP_DEVICE_COMPILE__)
TS_DEVICE void unpack_nvfp4_scaled(uint64_t codes, ts_half2_v scale, ts_half2_v* dst) {
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const uint32_t v = static_cast<uint32_t>(codes >> (32 * j));
    constexpr uint32_t hi = 0x46444240u, lo = 0x3e3c3800u;
    const uint32_t even = __builtin_amdgcn_perm(hi, lo, v & 0x07070707u) | ((v << 4) & 0x80808080u);
    const uint32_t odd = __builtin_amdgcn_perm(hi, lo, (v >> 4) & 0x07070707u) | (v & 0x80808080u);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t bits = __builtin_amdgcn_perm(odd, even, 0x040c000cu + 0x01000100u * k);
      dst[j * 4 + k] = ts_bit_cast<ts_half2_v>(bits) * scale;
    }
  }
}
#endif

#if defined(TS_DEVICE_HIP)
// Four threads load one aligned row of 32 BF16 values. A 128-thread
// workgroup covers two 32-row halves of the routed activation tile.
TS_DEVICE void load_split_activations(ts_f16 (*tile)[40], const uint16_t* const* rows, int tid, int k0, int n_mtiles) {
  const int col = (tid & 3) * 8;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int r = 32 * h + tid / 4;
    if (r < 16 * n_mtiles) {
      dev::u32x4 packed = {};
      if (rows[h]) packed = q4_bf16x8_to_h2x4(*reinterpret_cast<const dev::u32x4*>(rows[h] + k0));
      *reinterpret_cast<dev::u32x4*>(&tile[r][col]) = packed;
    }
  }
}
#endif

#if defined(TS_DEVICE_HIP)
// 32768 routes / 128 rows plus one partial tile per expert fit in 512 slots.
// Adjacent experts share a boundary even when an expert receives no routes.
// Borrow 4 KiB from down_accum before the down projection clears it. All
// packed indices fit in 23 bits, so the FP32 scratch holds them exactly.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) gate_plan_4096(const int32_t* offsets, float* plan) {
  const int e = ts_thread_x();
  const int first = offsets[e], end = offsets[e + 1];
  const int base = (first >> 7) + e;
  const int limit = e == 255 ? 512 : (end >> 7) + e + 1;
  for (int slot = base; slot < limit; ++slot) {
    const int route = first + (slot - base) * 128;
    plan[2 * slot] = route < end ? static_cast<float>(e * 32768 + route) : -1.0f;
    plan[2 * slot + 1] = static_cast<float>(min(128, end - route));
  }
}
#endif

// WMMA tensor-core grouped gate_up + SiLU (NVFP4, BM=64 (4x16), BN=64, BK=32, 2-stage double-buffered LDS).
// Hides global memory latency behind WMMA compute and cuts barriers from 2 -> 1 per K-step.
// Grid: (div_up(moe_ffn, 64), num_experts, route splits), Block: 128 threads per 64 routes, one or two groups.
template <bool kIsNF4 = false, bool kSplit = false, bool kReuse = false, bool kCompact = false>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kReuse ? 256 : 128) moe_gate_up_silu_grouped_wmma_nvfp4_kernel(
    const uint16_t* x, int ldx, const uint8_t* w_codes, const uint8_t* w_scales, const float* w_gscales, int moe_ffn,
    int K, int top_k, const void* schedule, const int32_t* expert_tks, uint16_t* act) {
  static_assert(!kReuse || (kSplit && !kIsNF4));
  static_assert(!kCompact || kReuse);
  constexpr int kBM = kReuse ? 128 : 64;
  int e, start, end;
  if constexpr (kCompact) {
    const float* entry = static_cast<const float*>(schedule) + 2 * ts_block_y();
    const int packed = static_cast<int>(entry[0]);
    if (packed < 0) return;
    e = packed >> 15;
    start = packed & 32767;
    end = start + static_cast<int>(entry[1]);
  } else {
    const auto* expert_offsets = static_cast<const int32_t*>(schedule);
    e = static_cast<int>(ts_block_y());
    start = expert_offsets[e] + (kSplit ? static_cast<int>(ts_block_z()) * kBM : 0);
    end = expert_offsets[e + 1];
    if (start >= end) return;
  }

  constexpr int kMTiles = 4;   // 4 * 16 = 64 tokens per pass
  constexpr int kStride = 40;  // 32 + 8 ts_f16 bank-conflict padding
#if defined(TS_TILE_GFX11)
  constexpr int kStages = kSplit ? 2 : 1;  // Double buffer the opt-in striped gate on Strix.
#else
  constexpr int kStages = 2;   // gfx12 (R9700) / CUDA: 2-stage double-buffered LDS (+9% 8K prefill)
#endif
  TS_SHARED __attribute__((aligned(16))) ts_f16 s_x[kStages][kBM][kStride];
  TS_SHARED __attribute__((aligned(16))) ts_f16 s_wg[kStages][4][16][kStride];
  TS_SHARED __attribute__((aligned(16))) ts_f16 s_wu[kStages][4][16][kStride];
  TS_SHARED int32_t s_tk[kBM];
  TS_SHARED int32_t s_tok[kBM];

  const int tid = static_cast<int>(ts_thread_x());
  const int group = kReuse ? tid >> 7 : 0;
  const int warp = (tid & 127) >> 5;
  const int route0 = group * 64;
  const int lane = tid & 31;
  const int m0 = static_cast<int>(ts_block_x()) * 64 + warp * 16;
  const int N = 2 * moe_ffn;
  const int n_blocks = kIsNF4 ? (K / 64) : (K / 16);
  const int n_steps = kCompact ? 64 : K / 32;
  const uint8_t* wc_base = w_codes + static_cast<size_t>(e) * N * (K / 2);
  const uint8_t* ws_base = w_scales + static_cast<size_t>(e) * N * n_blocks;
  const float gs = w_gscales[e];

  const int r = lane & 15;
  const int blk = lane >> 4;  // 0 or 1 (2 blocks of 16 = 32 K-elements)
  const int row_g = (m0 + r < moe_ffn) ? (m0 + r) : (moe_ffn - 1);
  const int row_u = moe_ffn + row_g;
  const uint64_t* wc_g = reinterpret_cast<const uint64_t*>(wc_base + static_cast<size_t>(row_g) * (K / 2));
  const uint8_t* ws_g = ws_base + static_cast<size_t>(row_g) * n_blocks;
  const uint64_t* wc_u = reinterpret_cast<const uint64_t*>(wc_base + static_cast<size_t>(row_u) * (K / 2));
  const uint8_t* ws_u = ws_base + static_cast<size_t>(row_u) * n_blocks;

  const int x_col = (tid & 7) << 2;  // 0,4,8,...,28
  const int base_row = tid >> 3;     // 0..15

  const uint16_t* rows[2];
#if defined(TS_DEVICE_HIP)
  static_assert(!kCompact || kStages == 2);
  // Keep the compact plan and both 128x32 activation and 64x32 weight stages.
  // Fetch raw inputs into registers before the WMMA loop, then publish into
  // the inactive LDS stage. Both groups load weights even with zero local rows.
  struct Packet {
    dev::u32x4 x[2];
    uint64_t codes;
    uint8_t scale;
  };
  auto fetch = [&](int step) -> Packet {
    const int idx = 2 * step + blk;
    Packet packet{};
    packet.codes = (group ? wc_u : wc_g)[idx];
    packet.scale = (group ? ws_u : ws_g)[idx];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (rows[h]) packet.x[h] = *reinterpret_cast<const dev::u32x4*>(rows[h] + step * 32);
    }
    return packet;
  };
  auto publish = [&](int stage, const Packet& packet, int n_mtiles) {
#if defined(__HIP_DEVICE_COMPILE__)
    ts_f16* out = group ? &s_wu[stage][warp][r][blk * 16] : &s_wg[stage][warp][r][blk * 16];
    unpack_nvfp4_scaled(packet.codes, splat_h2(q4_e4m3_fast_f(packet.scale) * 256.0f),
                       reinterpret_cast<ts_half2_v*>(out));
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int local = 32 * h + (tid & 127) / 4;
      if (local < 16 * n_mtiles) {
        auto* dst = &s_x[stage][route0 + local][(tid & 3) * 8];
        *reinterpret_cast<dev::u32x4*>(dst) = q4_bf16x8_to_h2x4(packet.x[h]);
      }
    }
#endif
  };

#endif
  auto load_stage = [&](int stage, int k0, int n_mtiles) {
#if defined(TS_DEVICE_HIP)
    if constexpr (kSplit) {
      load_split_activations(s_x[stage] + route0, rows, tid & 127, k0, n_mtiles);
    } else
#endif
    {
      for (int mt = 0; mt < n_mtiles; ++mt) {
        const int x_row = mt * 16 + base_row;
        const int tok = s_tok[x_row];
        uint32_t* dx32 = reinterpret_cast<uint32_t*>(&s_x[stage][x_row][x_col]);
        if (tok >= 0) {
          const uint32_t* xp32 = reinterpret_cast<const uint32_t*>(x + static_cast<size_t>(tok) * ldx + k0 + x_col);
          const uint32_t v0 = xp32[0];
          const uint32_t v1 = xp32[1];
#if !defined(__CUDACC__)
          dx32[0] = ts_bit_cast<uint32_t>(q4_bf16x2_to_h2(v0));
          dx32[1] = ts_bit_cast<uint32_t>(q4_bf16x2_to_h2(v1));
#else
          const ts_f16 h0 = ts_float_to_half(__uint_as_float(v0 << 16));
          const ts_f16 h1 = ts_float_to_half(__uint_as_float(v0 & 0xffff0000u));
          const ts_f16 h2 = ts_float_to_half(__uint_as_float(v1 << 16));
          const ts_f16 h3 = ts_float_to_half(__uint_as_float(v1 & 0xffff0000u));
          dx32[0] = static_cast<uint32_t>(ts_bit_cast<uint16_t>(h0)) |
                    (static_cast<uint32_t>(ts_bit_cast<uint16_t>(h1)) << 16);
          dx32[1] = static_cast<uint32_t>(ts_bit_cast<uint16_t>(h2)) |
                    (static_cast<uint32_t>(ts_bit_cast<uint16_t>(h3)) << 16);
#endif
        } else {
          dx32[0] = 0u;
          dx32[1] = 0u;
        }
      }
    }
    const int b_idx = (k0 >> 4) + blk;
    const int s_idx = kIsNF4 ? (k0 >> 6) : b_idx;
#if defined(__HIP_DEVICE_COMPILE__)
    // The first four waves expand gate weights and the other four expand up weights.
    // Both groups consume both operands after the existing workgroup barrier.
    if constexpr (kReuse) {
      const uint64_t codes = (group ? wc_u : wc_g)[b_idx];
      const uint8_t scale = (group ? ws_u : ws_g)[s_idx];
      ts_f16* out = group ? &s_wu[stage][warp][r][blk * 16] : &s_wg[stage][warp][r][blk * 16];
      unpack_nvfp4_scaled(codes, splat_h2(q4_e4m3_fast_f(scale) * 256.0f), reinterpret_cast<ts_half2_v*>(out));
      return;
    }
#endif
#if !defined(__CUDACC__)
    const ts_half2_v h2_sg = splat_h2(q4_e4m3_fast_f(ws_g[s_idx]) * 256.0f);
    const ts_half2_v h2_su = splat_h2(q4_e4m3_fast_f(ws_u[s_idx]) * 256.0f);
#else
    const ts_half2_v h2_sg = splat_h2(e4m3_f(ws_g[s_idx]));
    const ts_half2_v h2_su = splat_h2(e4m3_f(ws_u[s_idx]));
#endif
    const uint64_t pg = wc_g[b_idx];
    const uint64_t pu = wc_u[b_idx];
    ts_half2_v* dg2 = reinterpret_cast<ts_half2_v*>(&s_wg[stage][warp][r][blk * 16]);
    ts_half2_v* du2 = reinterpret_cast<ts_half2_v*>(&s_wu[stage][warp][r][blk * 16]);
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (kSplit && !kIsNF4) {
      unpack_nvfp4_scaled(pg, h2_sg, dg2);
      unpack_nvfp4_scaled(pu, h2_su, du2);
      return;
    }
#endif
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      const uint32_t bg_byte = static_cast<uint32_t>((pg >> (p * 8)) & 0xffu);
      const uint32_t bu_byte = static_cast<uint32_t>((pu >> (p * 8)) & 0xffu);
      dg2[p] = (kIsNF4 ? nf4_pair_h2(bg_byte) : e2m1_pair_h2(bg_byte)) * h2_sg;
      du2[p] = (kIsNF4 ? nf4_pair_h2(bu_byte) : e2m1_pair_h2(bu_byte)) * h2_su;
    }
  };

  const int stride = kSplit ? kBM * static_cast<int>(gridDim.z) : kBM;
  for (int i = start; i < end; i += stride) {
    const int nt = (end - i < kBM) ? (end - i) : kBM;
    // Both groups must stage their weight plane even when the second has no routes.
    const int n_mtiles = nt <= route0 ? 0 : (nt >= route0 + 64 ? 4 : ((nt - route0 + 15) >> 4));
    if (tid < kBM) {
      if (tid < nt) {
        const int tk = expert_tks[i + tid];
        s_tk[tid] = tk;
        if constexpr (!kSplit) s_tok[tid] = tk / top_k;
      } else {
        s_tk[tid] = -1;
        if constexpr (!kSplit) s_tok[tid] = -1;
      }
    }
    ts_barrier();

    // Cache both row addresses across K stages. Padding never forms a pointer.
    if constexpr (kSplit) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = s_tk[route0 + 32 * h + (tid & 127) / 4];
        rows[h] = tk >= 0 ? x + static_cast<size_t>(tk >> 3) * ldx + (tid & 3) * 8 : nullptr;
      }
    }

    wmma16::float8 acc_g[kMTiles];
    wmma16::float8 acc_u[kMTiles];
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
      acc_g[mt] = wmma16::zero8();
      acc_u[mt] = wmma16::zero8();
    }

    // Prologue: fill stage 0.
#if defined(TS_DEVICE_HIP)
    Packet waiting{};
    if constexpr (kCompact) {
      const Packet first = fetch(0);
      waiting = fetch(1);
      publish(0, first, n_mtiles);
    } else
#endif
    {
      load_stage(0, 0, n_mtiles);
    }
    ts_barrier();

    for (int step = 0; step < n_steps; ++step) {
      const int cur = (kStages == 2) ? (step & 1) : 0;
      const int nxt = (kStages == 2) ? (cur ^ 1) : 0;

#if defined(TS_DEVICE_HIP)
      Packet incoming{};
      if constexpr (kCompact) {
        if (step + 2 < n_steps) incoming = fetch(step + 2);
#if defined(__HIP_DEVICE_COMPILE__)
        __asm__ volatile("" ::: "memory");
#endif
      }
#endif
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int off = sub * 16;
        const auto bg = wmma16::load_b(&s_wg[cur][warp][0][off], kStride, lane);
        const auto bu = wmma16::load_b(&s_wu[cur][warp][0][off], kStride, lane);
#pragma unroll
        for (int mt = 0; mt < kMTiles; ++mt) {
          if (mt < n_mtiles) {
            const auto a = wmma16::load_a(&s_x[cur][route0 + mt * 16][off], kStride, lane);
            acc_g[mt] = wmma16::mul_add(a, bg, acc_g[mt]);
            acc_u[mt] = wmma16::mul_add(a, bu, acc_u[mt]);
          }
        }
      }
      if (step + 1 < n_steps) {
#if defined(TS_DEVICE_HIP)
        if constexpr (kCompact) {
          publish(nxt, waiting, n_mtiles);
          waiting = incoming;
        } else
#endif
        {
          if (kStages == 1) ts_barrier();
          load_stage(nxt, (step + 1) * 32, n_mtiles);
        }
        ts_barrier();
      }
    }

#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
      if (mt < n_mtiles) {
#pragma unroll
        for (int el = 0; el < 8; ++el) {
          const int j = route0 + mt * 16 + wmma16::result_row(lane, el);
          const int mr = wmma16::result_col(lane, el);
          if (j < nt && m0 + mr < moe_ffn) {
            const float gv = acc_g[mt][el] * gs;
            const float uv = acc_u[mt][el] * gs;
            act[static_cast<size_t>(s_tk[j]) * moe_ffn + m0 + mr] =
                static_cast<uint16_t>(dev::to_bf16(dev::silu(gv) * uv));
          }
        }
      }
    }
    ts_barrier();
  }
}

#if defined(TS_DEVICE_HIP)
// As with the gate plan, reserve one partial tile per expert plus 32768 / 64
// full tiles. The first output row holds 768 pairs until finalize writes it.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) down_plan_4096(const int32_t* offsets, uint16_t* plan) {
  const int e = ts_thread_x();
  const int first = offsets[e], end = offsets[e + 1];
  const int base = (first >> 6) + e;
  const int limit = e == 255 ? 768 : (end >> 6) + e + 1;
  for (int slot = base; slot < limit; ++slot) {
    const int route = first + (slot - base) * 64;
    const int nt = min(64, end - route);
    plan[2 * slot] = nt > 0 ? (e << 7) | nt : 0;
    plan[2 * slot + 1] = nt > 0 ? route : 0;
  }
}
#endif

// WMMA tensor-core grouped down_proj (NVFP4, BM=64 (4x16), BN=64, BK=32, 2-stage double-buffered LDS).
// Grid: (div_up(width, 64), num_experts, route splits), Block: 4 * 32 = 128 threads.
template <bool kIsNF4 = false, bool kSplit = false, bool kCompact = false>
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) moe_down_grouped_wmma_nvfp4_kernel(
    const uint16_t* act, const uint8_t* w_codes, const uint8_t* w_scales, const float* w_gscales, int width,
    int moe_ffn, int top_k, const float* topk_weights, const void* schedule, const int32_t* expert_tks,
    float* down_accum) {
  static_assert(!kCompact || kSplit);
  constexpr int kBM = 64;
  int e, start, end;
  if constexpr (kCompact) {
    static_assert(kSplit && !kIsNF4);
    const auto* entry = static_cast<const uint16_t*>(schedule) + 2 * ts_block_y();
    const int packed = entry[0];
    if (!packed) return;
    e = packed >> 7;
    start = entry[1];
    end = start + (packed & 127);
    width = 2048;
    moe_ffn = 512;
    top_k = 8;
  } else {
    const auto* expert_offsets = static_cast<const int32_t*>(schedule);
    e = static_cast<int>(ts_block_y());
    start = expert_offsets[e] + (kSplit ? static_cast<int>(ts_block_z()) * kBM : 0);
    end = expert_offsets[e + 1];
    if (start >= end) return;
  }

  constexpr int kMTiles = 4;
  constexpr int kStride = 40;
#if defined(TS_TILE_GFX11)
  constexpr int kStages = 1;
#else
  constexpr int kStages = 2;
#endif
  TS_SHARED __attribute__((aligned(16))) ts_f16 s_a[kStages][kBM][kStride];
  TS_SHARED __attribute__((aligned(16))) ts_f16 s_wd[kStages][4][16][kStride];
  TS_SHARED int32_t s_tk[kBM];
  TS_SHARED int32_t s_tok[kBM];
  TS_SHARED float s_wt[kBM];

  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int d0 = static_cast<int>(ts_block_x()) * 64 + warp * 16;
  const int n_blocks = kIsNF4 ? (moe_ffn / 64) : (moe_ffn / 16);
  const int n_steps = moe_ffn / 32;
  const float gs = w_gscales[e];

  const int r = lane & 15;
  const int blk = lane >> 4;
  const int row_d = (d0 + r < width) ? (d0 + r) : (width - 1);
  const size_t row_idx = static_cast<size_t>(e) * width + row_d;
  const uint64_t* wc = reinterpret_cast<const uint64_t*>(w_codes + row_idx * (moe_ffn / 2));
  const uint8_t* ws = w_scales + row_idx * n_blocks;

  const int a_col = (tid & 7) << 2;
  const int base_row = tid >> 3;

  const uint16_t* rows[2];
#if defined(TS_DEVICE_HIP)
  // Fetch the next raw tile while WMMA still reads this one. Delay conversion
  // and publication until all waves have finished reading the shared tile.
  struct Packet {
    dev::u32x4 x[2];
    uint64_t codes;
    uint8_t scale;
  };
  auto fetch = [&](int step) {
    Packet pkt{};
    const int idx = 2 * step + blk;
    pkt.codes = wc[idx];
    pkt.scale = ws[idx];
#pragma unroll
    for (int h = 0; h < 2; ++h)
      if (rows[h]) pkt.x[h] = *reinterpret_cast<const dev::u32x4*>(rows[h] + step * 32);
    return pkt;
  };
  auto publish = [&](int stage, const Packet& pkt, int n_mtiles) {
#if defined(__HIP_DEVICE_COMPILE__)
    unpack_nvfp4_scaled(pkt.codes, splat_h2(q4_e4m3_fast_f(pkt.scale) * 256.0f),
                        reinterpret_cast<ts_half2_v*>(&s_wd[stage][warp][r][blk * 16]));
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int row = 32 * h + tid / 4;
      if (row < n_mtiles * 16) {
        auto* dst = &s_a[stage][row][(tid & 3) * 8];
        *reinterpret_cast<dev::u32x4*>(dst) = q4_bf16x8_to_h2x4(pkt.x[h]);
      }
    }
#endif
  };
#endif
  auto load_stage = [&](int stage, int k0, int n_mtiles) {
#if defined(TS_DEVICE_HIP)
    if constexpr (kSplit) {
      load_split_activations(s_a[stage], rows, tid, k0, n_mtiles);
    } else
#endif
    {
      for (int mt = 0; mt < n_mtiles; ++mt) {
        const int a_row = mt * 16 + base_row;
        const int tk = s_tk[a_row];
        uint32_t* da32 = reinterpret_cast<uint32_t*>(&s_a[stage][a_row][a_col]);
        if (tk >= 0) {
          const uint32_t* ap32 = reinterpret_cast<const uint32_t*>(act + static_cast<size_t>(tk) * moe_ffn + k0 + a_col);
          const uint32_t v0 = ap32[0];
          const uint32_t v1 = ap32[1];
#if !defined(__CUDACC__)
          da32[0] = ts_bit_cast<uint32_t>(q4_bf16x2_to_h2(v0));
          da32[1] = ts_bit_cast<uint32_t>(q4_bf16x2_to_h2(v1));
#else
          const ts_f16 h0 = ts_float_to_half(__uint_as_float(v0 << 16));
          const ts_f16 h1 = ts_float_to_half(__uint_as_float(v0 & 0xffff0000u));
          const ts_f16 h2 = ts_float_to_half(__uint_as_float(v1 << 16));
          const ts_f16 h3 = ts_float_to_half(__uint_as_float(v1 & 0xffff0000u));
          da32[0] = static_cast<uint32_t>(ts_bit_cast<uint16_t>(h0)) |
                    (static_cast<uint32_t>(ts_bit_cast<uint16_t>(h1)) << 16);
          da32[1] = static_cast<uint32_t>(ts_bit_cast<uint16_t>(h2)) |
                    (static_cast<uint32_t>(ts_bit_cast<uint16_t>(h3)) << 16);
#endif
        } else {
          da32[0] = 0u;
          da32[1] = 0u;
        }
      }
    }
    const int b_idx = (k0 >> 4) + blk;
    const int s_idx = kIsNF4 ? (k0 >> 6) : b_idx;
#if !defined(__CUDACC__)
    const ts_half2_v h2_sd = splat_h2(q4_e4m3_fast_f(ws[s_idx]) * 256.0f);
#else
    const ts_half2_v h2_sd = splat_h2(e4m3_f(ws[s_idx]));
#endif
    const uint64_t pd = wc[b_idx];
    ts_half2_v* dd2 = reinterpret_cast<ts_half2_v*>(&s_wd[stage][warp][r][blk * 16]);
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (kSplit && !kIsNF4) {
      unpack_nvfp4_scaled(pd, h2_sd, dd2);
      return;
    }
#endif
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      const uint32_t bd_byte = static_cast<uint32_t>((pd >> (p * 8)) & 0xffu);
      dd2[p] = (kIsNF4 ? nf4_pair_h2(bd_byte) : e2m1_pair_h2(bd_byte)) * h2_sd;
    }
  };

  const int stride = kSplit ? kBM * static_cast<int>(gridDim.z) : kBM;
  for (int i = start; i < end; i += stride) {
    const int nt = (end - i < kBM) ? (end - i) : kBM;
    const int n_mtiles = (nt + 15) >> 4;
    if (tid < kBM) {
      if (tid < nt) {
        const int tk = expert_tks[i + tid];
        s_tk[tid] = tk;
        s_tok[tid] = tk / top_k;
        s_wt[tid] = topk_weights[tk] * gs;
      } else {
        s_tk[tid] = -1;
        s_tok[tid] = -1;
        s_wt[tid] = 0.0f;
      }
    }
    ts_barrier();

    // Cache both row addresses across K stages. Padding never forms a pointer.
    if constexpr (kSplit) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int tk = s_tk[32 * h + tid / 4];
        rows[h] = tk >= 0 ? act + static_cast<size_t>(tk) * moe_ffn + (tid & 3) * 8 : nullptr;
      }
    }

    wmma16::float8 acc[kMTiles];
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) acc[mt] = wmma16::zero8();

#if defined(TS_DEVICE_HIP)
    if constexpr (kCompact) {
      publish(0, fetch(0), n_mtiles);
    } else
#endif
    {
      load_stage(0, 0, n_mtiles);
    }
    ts_barrier();

    for (int step = 0; step < n_steps; ++step) {
      const int cur = (kStages == 2) ? (step & 1) : 0;
      const int nxt = (kStages == 2) ? (cur ^ 1) : 0;

#if defined(TS_DEVICE_HIP)
      Packet incoming{};
      if constexpr (kCompact) {
        if (step + 1 < n_steps) incoming = fetch(step + 1);
#if defined(__HIP_DEVICE_COMPILE__)
        __asm__ volatile("" ::: "memory");
#endif
      }
#endif

#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int off = sub * 16;
        const auto bd = wmma16::load_b(&s_wd[cur][warp][0][off], kStride, lane);
#pragma unroll
        for (int mt = 0; mt < kMTiles; ++mt) {
          if (mt < n_mtiles) {
            const auto a = wmma16::load_a(&s_a[cur][mt * 16][off], kStride, lane);
            acc[mt] = wmma16::mul_add(a, bd, acc[mt]);
          }
        }
      }
      if (step + 1 < n_steps) {
        if (kStages == 1) ts_barrier();
#if defined(TS_DEVICE_HIP)
        if constexpr (kCompact) {
          publish(nxt, incoming, n_mtiles);
        } else
#endif
        {
          load_stage(nxt, (step + 1) * 32, n_mtiles);
        }
        ts_barrier();
      }
    }

#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
      if (mt < n_mtiles) {
#pragma unroll
        for (int el = 0; el < 8; ++el) {
          const int j = mt * 16 + wmma16::result_row(lane, el);
          const int dr = wmma16::result_col(lane, el);
          if (j < nt && d0 + dr < width) {
            atomicAdd(&down_accum[static_cast<size_t>(s_tok[j]) * width + d0 + dr], s_wt[j] * acc[mt][el]);
          }
        }
      }
    }
    ts_barrier();
  }
}

#if defined(TS_DEVICE_CUDA) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
#define TS_QWEN4_FP4_MMA 1
#else
#define TS_QWEN4_FP4_MMA 0
#endif

#if TS_QWEN4_FP4_MMA
TS_DEVICE uint32_t q4_cvt_f32x8_to_e2m1x8(const float* v, float inv_sc) {
  uint32_t out;
  asm("{ .reg .b8 b0, b1, b2, b3; \n"
      "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1; \n"
      "  cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3; \n"
      "  cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5; \n"
      "  cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7; \n"
      "  mov.b32 %0, {b0, b1, b2, b3}; }\n"
      : "=r"(out)
      : "f"(v[0] * inv_sc), "f"(v[1] * inv_sc), "f"(v[2] * inv_sc), "f"(v[3] * inv_sc),
        "f"(v[4] * inv_sc), "f"(v[5] * inv_sc), "f"(v[6] * inv_sc), "f"(v[7] * inv_sc));
  return out;
}

TS_DEVICE uint8_t q4_cvt_f32_to_ue4m3(float x) {
  uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n"
      : "=h"(out)
      : "f"(x), "f"(0.0f));
  return static_cast<uint8_t>(out & 0x7fu);
}

TS_DEVICE void q4_cp_async_16(void* dst_smem, const void* src_gmem) {
  const uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s_addr), "l"(src_gmem) : "memory");
}

TS_DEVICE void q4_cp_async_16_ca(void* dst_smem, const void* src_gmem) {
  const uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(s_addr), "l"(src_gmem) : "memory");
}

TS_DEVICE void q4_cp_async_8(void* dst_smem, const void* src_gmem) {
  const uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(s_addr), "l"(src_gmem) : "memory");
}

TS_DEVICE void q4_cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

TS_DEVICE void q4_cp_async_wait0() {
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}
#endif

#if defined(TS_DEVICE_CUDA)
struct Q4Fp4ActScratch {
  static constexpr size_t kCapBytes = 32u * 1024u * 1024u;
  std::atomic<uint8_t*> ptr{nullptr};
};

uint8_t* get_q4_fp4_act_scratch() {
  static std::mutex mu;
  static Q4Fp4ActScratch slots[16];
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return nullptr;
  if (uint8_t* cur = slots[dev].ptr.load(std::memory_order_acquire)) return cur;
  std::lock_guard<std::mutex> lock(mu);
  uint8_t* cur = slots[dev].ptr.load(std::memory_order_relaxed);
  if (!cur) {
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    const cudaError_t ex_err = cudaThreadExchangeStreamCaptureMode(&mode);
    if (ex_err != cudaSuccess) {
      TS_LOG_WARN("get_q4_fp4_act_scratch: cudaThreadExchangeStreamCaptureMode enter failed: %s",
                  cudaGetErrorString(ex_err));
    }
    void* p = nullptr;
    const cudaError_t alloc_err = cudaMalloc(&p, Q4Fp4ActScratch::kCapBytes);
    if (alloc_err == cudaSuccess) {
      cur = static_cast<uint8_t*>(p);
      slots[dev].ptr.store(cur, std::memory_order_release);
    } else {
      TS_LOG_WARN("get_q4_fp4_act_scratch: cudaMalloc(%zu) failed: %s",
                  Q4Fp4ActScratch::kCapBytes, cudaGetErrorString(alloc_err));
    }
    if (ex_err == cudaSuccess) {
      const cudaError_t res_err = cudaThreadExchangeStreamCaptureMode(&mode);
      if (res_err != cudaSuccess) {
        TS_LOG_WARN("get_q4_fp4_act_scratch: cudaThreadExchangeStreamCaptureMode restore failed: %s",
                    cudaGetErrorString(res_err));
      }
    }
  }
  return cur;
}

// Pre-quantize BF16 activations [rows, K] -> NVFP4 codes [rows, K/2] + ue4m3 scales [rows, K/16] ONCE per layer.
// Eliminates 32x redundant quantization in gate_up and 16x in down during grouped FP4 MMA prefill!
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) q4_quant_bf16_to_nvfp4_kernel(
    const uint16_t* x, int ldx, int rows, int K, uint8_t* out_fp4, uint8_t* out_sc) {
#if TS_QWEN4_FP4_MMA
  const int n_blocks = K >> 4;
  const size_t idx = static_cast<size_t>(ts_block_x()) * 256u + ts_thread_x();
  const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(n_blocks);
  if (idx >= total) return;
  int r, b;
  if ((n_blocks & (n_blocks - 1)) == 0) {
    const int sh = __ffs(n_blocks) - 1;
    r = static_cast<int>(idx >> sh);
    b = static_cast<int>(idx & static_cast<size_t>(n_blocks - 1));
  } else {
    r = static_cast<int>(idx / static_cast<size_t>(n_blocks));
    b = static_cast<int>(idx - static_cast<size_t>(r) * static_cast<size_t>(n_blocks));
  }

  const uint4* xp4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(r) * ldx + b * 16);
  const uint4 w0 = xp4[0];
  const uint4 w1 = xp4[1];
  float v[16];
  v[0] = __uint_as_float(w0.x << 16);   v[1] = __uint_as_float(w0.x & 0xffff0000u);
  v[2] = __uint_as_float(w0.y << 16);   v[3] = __uint_as_float(w0.y & 0xffff0000u);
  v[4] = __uint_as_float(w0.z << 16);   v[5] = __uint_as_float(w0.z & 0xffff0000u);
  v[6] = __uint_as_float(w0.w << 16);   v[7] = __uint_as_float(w0.w & 0xffff0000u);
  v[8] = __uint_as_float(w1.x << 16);   v[9] = __uint_as_float(w1.x & 0xffff0000u);
  v[10] = __uint_as_float(w1.y << 16);  v[11] = __uint_as_float(w1.y & 0xffff0000u);
  v[12] = __uint_as_float(w1.z << 16);  v[13] = __uint_as_float(w1.z & 0xffff0000u);
  v[14] = __uint_as_float(w1.w << 16);  v[15] = __uint_as_float(w1.w & 0xffff0000u);
  float amax = 0.0f;
#pragma unroll
  for (int p = 0; p < 16; ++p) amax = fmaxf(amax, fabsf(v[p]));
  const uint8_t sc_u8 = q4_cvt_f32_to_ue4m3(amax * (1.0f / 6.0f));
  uint32_t h2_sc;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_sc) : "h"(static_cast<uint16_t>(sc_u8)));
  const float sc_f = __half2float(*reinterpret_cast<const __half*>(&h2_sc));
  const float inv = (sc_u8 != 0u) ? __frcp_rn(sc_f) : 0.0f;
  uint2 q;
  q.x = q4_cvt_f32x8_to_e2m1x8(v, inv);
  q.y = q4_cvt_f32x8_to_e2m1x8(v + 8, inv);
  reinterpret_cast<uint2*>(out_fp4)[idx] = q;
  out_sc[idx] = sc_u8;
#endif
}

// Blackwell sm_120a native FP4 Tensor Core MMA grouped gate_up + SiLU (BM=64 or 128, BN=64, BK=128, 2-stage cp.async).
// 8 warps/block (256 threads: warps 0..3 compute gate, warps 4..7 compute up; 27.5 KB smem for BM=64 -> 3 blocks/SM,
// 37.0 KB smem for BM=128 -> 2 blocks/SM, halving weight reloads for large prefill).
// Supports m_splits parallel token-tile splits per expert (by = e * m_splits + m_split) for L2 weight sharing
// and shorter hot-expert tails.
// Grid: (div_up(moe_ffn, 64), num_experts * m_splits), Block: 8 * 32 = 256 threads.
template <int kBM>
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) moe_gate_up_silu_grouped_fp4mma_kernel(
    const uint8_t* x_fp4, const uint8_t* x_sc, const uint8_t* w_codes, const uint8_t* w_scales, const float* w_gscales,
    int moe_ffn, int K, int top_k, int m_splits, const int32_t* expert_offsets, const int32_t* expert_tks,
    uint16_t* act) {
#if TS_QWEN4_FP4_MMA
  const int by = static_cast<int>(ts_block_y());
  const int e = (m_splits > 1) ? (by / m_splits) : by;
  const int m_split = (m_splits > 1) ? (by - e * m_splits) : 0;
  const int start = expert_offsets[e] + m_split * kBM;
  const int end = expert_offsets[e + 1];
  if (start >= end) return;

  constexpr int kMTiles = kBM / 16;
  constexpr int kRowPasses = kBM / 64;
  union BsOrUp {
    uint32_t fp4[2][8][2][2][16][4];  // 16 KB (stage, warp, sub, half, row, u32x4)
    float up_acc[4][4][8][32];        // 16 KB (w_col, lm, el, lane) - bank-conflict-free epilogue handoff
  };
  TS_SHARED alignas(128) uint32_t xs_fp4[2][2][2][kBM][4];  // 8 KB (BM=64) or 16 KB (BM=128)
  TS_SHARED alignas(128) BsOrUp bs_buf;                     // 16 KB
  TS_SHARED alignas(8) uint32_t xs_sc[2][kBM][2];           // 1 KB or 2 KB (8B per row -> single cp.async.8)
  TS_SHARED alignas(8) uint32_t bs_sc[2][8][16][2];         // 2 KB
  TS_SHARED int32_t s_tk[kBM];
  TS_SHARED int32_t s_tok[kBM];

  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int is_up = warp >> 2;
  const int w_col = warp & 3;
  const int ld_r = lane & 15;
  const int ld_h = lane >> 4;
  const int g_lane = lane >> 2;
  const int t4_lane = lane & 3;
  const int m0 = static_cast<int>(ts_block_x()) * 64 + w_col * 16;
  const int N = 2 * moe_ffn;
  const int n_blocks = K / 16;
  const int n_steps = K / 128;
  const uint8_t* wc_base = w_codes + static_cast<size_t>(e) * N * (K / 2);
  const uint8_t* ws_base = w_scales + static_cast<size_t>(e) * N * n_blocks;
  const float gs = w_gscales[e];

  const int row_off = is_up ? moe_ffn : 0;
  const int w_r = lane >> 2;
  const int w_c = lane & 3;
  const int w_sub = w_c >> 1;
  const int w_half = w_c & 1;
  const int row_0 = (m0 + w_r < moe_ffn) ? (m0 + w_r) : (moe_ffn - 1);
  const int row_1 = (m0 + 8 + w_r < moe_ffn) ? (m0 + 8 + w_r) : (moe_ffn - 1);
  const uint8_t* wc_p0 = wc_base + static_cast<size_t>(row_off + row_0) * (K / 2) + w_c * 16;
  const uint8_t* wc_p1 = wc_base + static_cast<size_t>(row_off + row_1) * (K / 2) + w_c * 16;

  const int sc_row = (m0 + ld_r < moe_ffn) ? (m0 + ld_r) : (moe_ffn - 1);
  const uint8_t* ws_row = ws_base + static_cast<size_t>(row_off + sc_row) * n_blocks;

  // 256 threads: q_row in 0..63, q_c in 0..3 -> each thread copies 16B FP4 per row-pass + (q_c==0) 8B scale.
  const int q_row = tid >> 2;
  const int q_c = tid & 3;
  const int q_sub = q_c >> 1;
  const int q_half = q_c & 1;
  const bool act_vec2_ok = ((moe_ffn & 1) == 0) && ((reinterpret_cast<uintptr_t>(act) & 3u) == 0u);
  const int m_step = kBM * m_splits;
  const int sc_lane_row = g_lane + ((t4_lane & 1) ? 8 : 0);

  for (int i = start; i < end; i += m_step) {
    const int nt = (end - i < kBM) ? (end - i) : kBM;
    const int n_mtiles = (nt + 15) >> 4;
    if (tid < kBM) {
      if (tid < nt) {
        const int tk = expert_tks[i + tid];
        s_tk[tid] = tk;
        s_tok[tid] = tk / top_k;
      } else {
        s_tk[tid] = -1;
        s_tok[tid] = -1;
      }
    }
    ts_barrier();

    const uint8_t* x_fp4_row[kRowPasses];
    const uint8_t* x_sc_row[kRowPasses];
#pragma unroll
    for (int rp = 0; rp < kRowPasses; ++rp) {
      const int row = rp * 64 + q_row;
      const int tok = (row < nt) ? s_tok[row] : -1;
      x_fp4_row[rp] = (tok >= 0) ? (x_fp4 + static_cast<size_t>(tok) * (K >> 1) + q_c * 16) : nullptr;
      x_sc_row[rp] = (tok >= 0) ? (x_sc + static_cast<size_t>(tok) * n_blocks) : nullptr;
    }

    auto issue_stage = [&](int stage, int st128) {
      const int k_byte = st128 * 64;
      q4_cp_async_16(&bs_buf.fp4[stage][warp][w_sub][w_half][w_r][0], wc_p0 + k_byte);
      q4_cp_async_16(&bs_buf.fp4[stage][warp][w_sub][w_half][8 + w_r][0], wc_p1 + k_byte);
      if (ld_h == 0) {
        q4_cp_async_8(&bs_sc[stage][warp][ld_r][0], ws_row + st128 * 8);
      }
      const int active_rows = n_mtiles * 16;
#pragma unroll
      for (int rp = 0; rp < kRowPasses; ++rp) {
        const int row = rp * 64 + q_row;
        if (row < active_rows) {
          if (x_fp4_row[rp]) {
            q4_cp_async_16_ca(&xs_fp4[stage][q_sub][q_half][row][0], x_fp4_row[rp] + k_byte);
            if (q_c == 0) {
              q4_cp_async_8(&xs_sc[stage][row][0], x_sc_row[rp] + st128 * 8);
            }
          } else {
            *reinterpret_cast<uint4*>(&xs_fp4[stage][q_sub][q_half][row][0]) = make_uint4(0u, 0u, 0u, 0u);
            if (q_c == 0) {
              xs_sc[stage][row][0] = 0u;
              xs_sc[stage][row][1] = 0u;
            }
          }
        }
      }
      q4_cp_async_commit();
    };

    float acc[kMTiles][8];
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt)
#pragma unroll
      for (int el = 0; el < 8; ++el) acc[mt][el] = 0.0f;

    if (n_steps > 0) {
      issue_stage(0, 0);
      q4_cp_async_wait0();
      ts_barrier();
    }

#pragma unroll 1
    for (int st = 0; st < n_steps; ++st) {
      const int buf = st & 1;
      const int nbuf = buf ^ 1;
      if (st + 1 < n_steps) {
        issue_stage(nbuf, st + 1);
      }

      if (n_mtiles == kMTiles) {
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          uint32_t b_lo0, b_hi0, b_lo1, b_hi1;
          const uint32_t b_addr =
              static_cast<uint32_t>(__cvta_generic_to_shared(&bs_buf.fp4[buf][warp][sub][ld_h][ld_r][0]));
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(b_lo0), "=r"(b_hi0), "=r"(b_lo1), "=r"(b_hi1)
                       : "r"(b_addr));
          const uint32_t sfb_lo = bs_sc[buf][warp][g_lane][sub];
          const uint32_t sfb_hi = bs_sc[buf][warp][g_lane + 8][sub];

          uint32_t a0, a1, a2, a3;
          const uint32_t a0_addr =
              static_cast<uint32_t>(__cvta_generic_to_shared(&xs_fp4[buf][sub][ld_h][ld_r][0]));
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                       : "r"(a0_addr));
          uint32_t sfa = xs_sc[buf][sc_lane_row][sub];

#pragma unroll
          for (int mt = 0; mt < kMTiles; ++mt) {
            uint32_t na0, na1, na2, na3, nsfa;
            if (mt + 1 < kMTiles) {
              const uint32_t na_addr = static_cast<uint32_t>(
                  __cvta_generic_to_shared(&xs_fp4[buf][sub][ld_h][(mt + 1) * 16 + ld_r][0]));
              asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                           : "=r"(na0), "=r"(na1), "=r"(na2), "=r"(na3)
                           : "r"(na_addr));
              nsfa = xs_sc[buf][(mt + 1) * 16 + sc_lane_row][sub];
            }
            asm volatile(
                "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                : "+f"(acc[mt][0]), "+f"(acc[mt][1]), "+f"(acc[mt][2]), "+f"(acc[mt][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b_lo0), "r"(b_lo1), "r"(sfa), "r"(sfb_lo));
            asm volatile(
                "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                : "+f"(acc[mt][4]), "+f"(acc[mt][5]), "+f"(acc[mt][6]), "+f"(acc[mt][7])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b_hi0), "r"(b_hi1), "r"(sfa), "r"(sfb_hi));
            if (mt + 1 < kMTiles) {
              a0 = na0;
              a1 = na1;
              a2 = na2;
              a3 = na3;
              sfa = nsfa;
            }
          }
        }
      } else {
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          uint32_t b_lo0, b_hi0, b_lo1, b_hi1;
          const uint32_t b_addr =
              static_cast<uint32_t>(__cvta_generic_to_shared(&bs_buf.fp4[buf][warp][sub][ld_h][ld_r][0]));
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(b_lo0), "=r"(b_hi0), "=r"(b_lo1), "=r"(b_hi1)
                       : "r"(b_addr));
          const uint32_t sfb_lo = bs_sc[buf][warp][g_lane][sub];
          const uint32_t sfb_hi = bs_sc[buf][warp][g_lane + 8][sub];

#pragma unroll
          for (int mt = 0; mt < kMTiles; ++mt) {
            if (mt < n_mtiles) {
              uint32_t a0, a1, a2, a3;
              const uint32_t a_addr =
                  static_cast<uint32_t>(__cvta_generic_to_shared(&xs_fp4[buf][sub][ld_h][mt * 16 + ld_r][0]));
              asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                           : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                           : "r"(a_addr));
              const uint32_t sfa = xs_sc[buf][mt * 16 + sc_lane_row][sub];
              asm volatile(
                  "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                  "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                  : "+f"(acc[mt][0]), "+f"(acc[mt][1]), "+f"(acc[mt][2]), "+f"(acc[mt][3])
                  : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b_lo0), "r"(b_lo1), "r"(sfa), "r"(sfb_lo));
              asm volatile(
                  "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                  "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                  : "+f"(acc[mt][4]), "+f"(acc[mt][5]), "+f"(acc[mt][6]), "+f"(acc[mt][7])
                  : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b_hi0), "r"(b_hi1), "r"(sfa), "r"(sfb_hi));
            }
          }
        }
      }

      if (st + 1 < n_steps) {
        q4_cp_async_wait0();
        ts_barrier();
      }
    }

    // Epilogue handoff: reuse bs_buf (16 KB) in static 4-tile chunks so UP warps pass accumulators to GATE warps
    // with zero extra SMEM and strictly static register indexing of acc[mt][el].
#pragma unroll
    for (int chunk = 0; chunk < kMTiles / 4; ++chunk) {
      if (chunk * 4 < n_mtiles) {
        ts_barrier();
        if (is_up) {
#pragma unroll
          for (int lm = 0; lm < 4; ++lm) {
            const int mt = chunk * 4 + lm;
            if (mt < n_mtiles) {
#pragma unroll
              for (int el = 0; el < 8; ++el) {
                bs_buf.up_acc[w_col][lm][el][lane] = acc[mt][el];
              }
            }
          }
        }
        ts_barrier();
        if (!is_up) {
#pragma unroll
          for (int lm = 0; lm < 4; ++lm) {
            const int mt = chunk * 4 + lm;
            if (mt < n_mtiles) {
#pragma unroll
              for (int pair = 0; pair < 4; ++pair) {
                const int el0 = pair * 2;
                const int j = mt * 16 + g_lane + ((el0 & 2) ? 8 : 0);
                const int mr = ((el0 & 4) ? 8 : 0) + 2 * t4_lane;
                if (j < nt && m0 + mr < moe_ffn) {
                  const float gv0 = acc[mt][el0] * gs;
                  const float uv0 = bs_buf.up_acc[w_col][lm][el0][lane] * gs;
                  const float out0 = fast_silu_cuda(gv0) * uv0;
                  uint16_t* dst = act + static_cast<size_t>(s_tk[j]) * moe_ffn + m0 + mr;
                  if (act_vec2_ok && m0 + mr + 1 < moe_ffn) {
                    const float gv1 = acc[mt][el0 + 1] * gs;
                    const float uv1 = bs_buf.up_acc[w_col][lm][el0 + 1][lane] * gs;
                    *reinterpret_cast<uint32_t*>(dst) = pack_bf16x2(out0, fast_silu_cuda(gv1) * uv1);
                  } else {
                    dst[0] = static_cast<uint16_t>(dev::to_bf16(out0));
                    if (m0 + mr + 1 < moe_ffn) {
                      const float gv1 = acc[mt][el0 + 1] * gs;
                      const float uv1 = bs_buf.up_acc[w_col][lm][el0 + 1][lane] * gs;
                      dst[1] = static_cast<uint16_t>(dev::to_bf16(fast_silu_cuda(gv1) * uv1));
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
    if (i + m_step < end) {
      ts_barrier();
    }
  }
#endif
}

// Blackwell sm_120a native FP4 Tensor Core MMA grouped down_proj (BM=64 or 128, BN=128, BK=128, 2-stage cp.async).
// Consumes pre-quantized NVFP4 act_fp4/act_sc via cp.async.ca overlapped with weight cp.async.cg.
// Supports m_splits parallel token-tile splits per expert (by = e * m_splits + m_split).
// Grid: (div_up(width, 128), num_experts * m_splits), Block: 8 * 32 = 256 threads.
template <int kBM>
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) moe_down_grouped_fp4mma_kernel(
    const uint8_t* act_fp4, const uint8_t* act_sc, const uint8_t* w_codes, const uint8_t* w_scales,
    const float* w_gscales, int width, int moe_ffn, int top_k, int m_splits, const float* topk_weights,
    const int32_t* expert_offsets, const int32_t* expert_tks, float* down_accum) {
#if TS_QWEN4_FP4_MMA
  const int by = static_cast<int>(ts_block_y());
  const int e = (m_splits > 1) ? (by / m_splits) : by;
  const int m_split = (m_splits > 1) ? (by - e * m_splits) : 0;
  const int start = expert_offsets[e] + m_split * kBM;
  const int end = expert_offsets[e + 1];
  if (start >= end) return;

  constexpr int kMTiles = kBM / 16;
  constexpr int kRowPasses = kBM / 64;
  TS_SHARED alignas(128) uint32_t as_fp4[2][2][2][kBM][4];    // 8 KB (BM=64) or 16 KB (BM=128)
  TS_SHARED alignas(128) uint32_t bs_fp4[2][8][2][2][16][4];  // 16 KB (stage, warp, sub, half, row, u32x4)
  TS_SHARED alignas(8) uint32_t as_sc[2][kBM][2];             // 1 KB or 2 KB (8B per row -> single cp.async.8)
  TS_SHARED alignas(8) uint32_t bs_sc[2][8][16][2];           // 2 KB
  TS_SHARED int32_t s_tk[kBM];
  TS_SHARED int32_t s_tok[kBM];
  TS_SHARED float s_wt[kBM];

  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int ld_r = lane & 15;
  const int ld_h = lane >> 4;
  const int g_lane = lane >> 2;
  const int t4_lane = lane & 3;
  const int d0 = static_cast<int>(ts_block_x()) * 128 + warp * 16;
  const int n_blocks = moe_ffn / 16;
  const int n_steps = moe_ffn / 128;
  const float gs = w_gscales[e];

  const int w_r = lane >> 2;
  const int w_c = lane & 3;
  const int w_sub = w_c >> 1;
  const int w_half = w_c & 1;
  const int row_d0 = (d0 + w_r < width) ? (d0 + w_r) : (width - 1);
  const int row_d1 = (d0 + 8 + w_r < width) ? (d0 + 8 + w_r) : (width - 1);
  const uint8_t* wc_p0 = w_codes + (static_cast<size_t>(e) * width + row_d0) * (moe_ffn / 2) + w_c * 16;
  const uint8_t* wc_p1 = w_codes + (static_cast<size_t>(e) * width + row_d1) * (moe_ffn / 2) + w_c * 16;

  const int sc_row_d = (d0 + ld_r < width) ? (d0 + ld_r) : (width - 1);
  const uint8_t* ws_row = w_scales + (static_cast<size_t>(e) * width + sc_row_d) * n_blocks;

  const int q_row = tid >> 2;
  const int q_c = tid & 3;
  const int q_sub = q_c >> 1;
  const int q_half = q_c & 1;
  const int m_step = kBM * m_splits;
  const int sc_lane_row = g_lane + ((t4_lane & 1) ? 8 : 0);

  for (int i = start; i < end; i += m_step) {
    const int nt = (end - i < kBM) ? (end - i) : kBM;
    const int n_mtiles = (nt + 15) >> 4;
    if (tid < kBM) {
      if (tid < nt) {
        const int tk = expert_tks[i + tid];
        s_tk[tid] = tk;
        s_tok[tid] = tk / top_k;
        s_wt[tid] = topk_weights[tk] * gs;
      } else {
        s_tk[tid] = -1;
        s_tok[tid] = -1;
        s_wt[tid] = 0.0f;
      }
    }
    ts_barrier();

    const uint8_t* act_fp4_row[kRowPasses];
    const uint8_t* act_sc_row[kRowPasses];
#pragma unroll
    for (int rp = 0; rp < kRowPasses; ++rp) {
      const int row = rp * 64 + q_row;
      const int tk = (row < nt) ? s_tk[row] : -1;
      act_fp4_row[rp] = (tk >= 0) ? (act_fp4 + static_cast<size_t>(tk) * (moe_ffn >> 1) + q_c * 16) : nullptr;
      act_sc_row[rp] = (tk >= 0) ? (act_sc + static_cast<size_t>(tk) * n_blocks) : nullptr;
    }

    auto issue_stage = [&](int stage, int st128) {
      const int k_byte = st128 * 64;
      q4_cp_async_16(&bs_fp4[stage][warp][w_sub][w_half][w_r][0], wc_p0 + k_byte);
      q4_cp_async_16(&bs_fp4[stage][warp][w_sub][w_half][8 + w_r][0], wc_p1 + k_byte);
      if (ld_h == 0) {
        q4_cp_async_8(&bs_sc[stage][warp][ld_r][0], ws_row + st128 * 8);
      }
      const int active_rows = n_mtiles * 16;
#pragma unroll
      for (int rp = 0; rp < kRowPasses; ++rp) {
        const int row = rp * 64 + q_row;
        if (row < active_rows) {
          if (act_fp4_row[rp]) {
            q4_cp_async_16_ca(&as_fp4[stage][q_sub][q_half][row][0], act_fp4_row[rp] + k_byte);
            if (q_c == 0) {
              q4_cp_async_8(&as_sc[stage][row][0], act_sc_row[rp] + st128 * 8);
            }
          } else {
            *reinterpret_cast<uint4*>(&as_fp4[stage][q_sub][q_half][row][0]) = make_uint4(0u, 0u, 0u, 0u);
            if (q_c == 0) {
              as_sc[stage][row][0] = 0u;
              as_sc[stage][row][1] = 0u;
            }
          }
        }
      }
      q4_cp_async_commit();
    };

    float acc[kMTiles][8];
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt)
#pragma unroll
      for (int el = 0; el < 8; ++el) acc[mt][el] = 0.0f;

    if (n_steps > 0) {
      issue_stage(0, 0);
      q4_cp_async_wait0();
      ts_barrier();
    }

#pragma unroll 1
    for (int st = 0; st < n_steps; ++st) {
      const int buf = st & 1;
      const int nbuf = buf ^ 1;
      if (st + 1 < n_steps) {
        issue_stage(nbuf, st + 1);
      }

      if (n_mtiles == kMTiles) {
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          uint32_t b_lo0, b_hi0, b_lo1, b_hi1;
          const uint32_t b_addr =
              static_cast<uint32_t>(__cvta_generic_to_shared(&bs_fp4[buf][warp][sub][ld_h][ld_r][0]));
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(b_lo0), "=r"(b_hi0), "=r"(b_lo1), "=r"(b_hi1)
                       : "r"(b_addr));
          const uint32_t sfb_lo = bs_sc[buf][warp][g_lane][sub];
          const uint32_t sfb_hi = bs_sc[buf][warp][g_lane + 8][sub];

          uint32_t a0, a1, a2, a3;
          const uint32_t a0_addr =
              static_cast<uint32_t>(__cvta_generic_to_shared(&as_fp4[buf][sub][ld_h][ld_r][0]));
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                       : "r"(a0_addr));
          uint32_t sfa = as_sc[buf][sc_lane_row][sub];

#pragma unroll
          for (int mt = 0; mt < kMTiles; ++mt) {
            uint32_t na0, na1, na2, na3, nsfa;
            if (mt + 1 < kMTiles) {
              const uint32_t na_addr = static_cast<uint32_t>(
                  __cvta_generic_to_shared(&as_fp4[buf][sub][ld_h][(mt + 1) * 16 + ld_r][0]));
              asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                           : "=r"(na0), "=r"(na1), "=r"(na2), "=r"(na3)
                           : "r"(na_addr));
              nsfa = as_sc[buf][(mt + 1) * 16 + sc_lane_row][sub];
            }
            asm volatile(
                "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                : "+f"(acc[mt][0]), "+f"(acc[mt][1]), "+f"(acc[mt][2]), "+f"(acc[mt][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b_lo0), "r"(b_lo1), "r"(sfa), "r"(sfb_lo));
            asm volatile(
                "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                : "+f"(acc[mt][4]), "+f"(acc[mt][5]), "+f"(acc[mt][6]), "+f"(acc[mt][7])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b_hi0), "r"(b_hi1), "r"(sfa), "r"(sfb_hi));
            if (mt + 1 < kMTiles) {
              a0 = na0;
              a1 = na1;
              a2 = na2;
              a3 = na3;
              sfa = nsfa;
            }
          }
        }
      } else {
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          uint32_t b_lo0, b_hi0, b_lo1, b_hi1;
          const uint32_t b_addr =
              static_cast<uint32_t>(__cvta_generic_to_shared(&bs_fp4[buf][warp][sub][ld_h][ld_r][0]));
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(b_lo0), "=r"(b_hi0), "=r"(b_lo1), "=r"(b_hi1)
                       : "r"(b_addr));
          const uint32_t sfb_lo = bs_sc[buf][warp][g_lane][sub];
          const uint32_t sfb_hi = bs_sc[buf][warp][g_lane + 8][sub];

#pragma unroll
          for (int mt = 0; mt < kMTiles; ++mt) {
            if (mt < n_mtiles) {
              uint32_t a0, a1, a2, a3;
              const uint32_t a_addr =
                  static_cast<uint32_t>(__cvta_generic_to_shared(&as_fp4[buf][sub][ld_h][mt * 16 + ld_r][0]));
              asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                           : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                           : "r"(a_addr));
              const uint32_t sfa = as_sc[buf][mt * 16 + sc_lane_row][sub];
              asm volatile(
                  "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                  "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                  : "+f"(acc[mt][0]), "+f"(acc[mt][1]), "+f"(acc[mt][2]), "+f"(acc[mt][3])
                  : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b_lo0), "r"(b_lo1), "r"(sfa), "r"(sfb_lo));
              asm volatile(
                  "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                  "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                  : "+f"(acc[mt][4]), "+f"(acc[mt][5]), "+f"(acc[mt][6]), "+f"(acc[mt][7])
                  : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b_hi0), "r"(b_hi1), "r"(sfa), "r"(sfb_hi));
            }
          }
        }
      }

      if (st + 1 < n_steps) {
        q4_cp_async_wait0();
        ts_barrier();
      }
    }

#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
      if (mt < n_mtiles) {
#pragma unroll
        for (int el = 0; el < 8; ++el) {
          const int j = mt * 16 + g_lane + ((el & 2) ? 8 : 0);
          const int dr = ((el & 4) ? 8 : 0) + 2 * t4_lane + (el & 1);
          if (j < nt && d0 + dr < width) {
            atomicAdd(&down_accum[static_cast<size_t>(s_tok[j]) * width + d0 + dr], s_wt[j] * acc[mt][el]);
          }
        }
      }
    }
    if (i + m_step < end) {
      ts_barrier();
    }
  }
#endif
}

// ---- CUDA sm_120a NVFP4 Decode, Small-B Expert Deduplication & Qwen4 Aux Kernels ----

#if TS_QWEN4_FP4_MMA
TS_DEVICE uint4 q4_ld_evict_u4(const uint4* ptr) {
  uint4 v;
  asm("ld.global.L1::evict_first.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr));
  return v;
}

TS_DEVICE uint2 q4_ld_evict_u2(const uint2* ptr) {
  uint2 v;
  asm("ld.global.L1::evict_first.L2::256B.v2.u32 {%0, %1}, [%2];"
      : "=r"(v.x), "=r"(v.y)
      : "l"(ptr));
  return v;
}

TS_DEVICE uint16_t q4_ld_evict_u16(const uint16_t* ptr) {
  uint16_t v;
  asm("ld.global.L1::evict_first.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
  return v;
}

TS_DEVICE uint8_t q4_ld_evict_u8(const uint8_t* ptr) {
  uint32_t v;
  asm("ld.global.L1::evict_first.u8 %0, [%1];" : "=r"(v) : "l"(ptr));
  return static_cast<uint8_t>(v);
}

TS_DEVICE float q4_e4m3_to_f32_ptx(uint8_t b) {
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(static_cast<uint16_t>(b)));
  return __half2float(*reinterpret_cast<const __half*>(&h2));
}

TS_DEVICE float2 q4_e4m3x2_to_f32x2_ptx(uint16_t s2) {
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(s2));
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

TS_DEVICE uint32_t q4_bf16x2_to_h2(uint32_t b2) {
  const __half2 h2 = __floats2half2_rn(__uint_as_float(b2 << 16), __uint_as_float(b2 & 0xffff0000u));
  return *reinterpret_cast<const uint32_t*>(&h2);
}

TS_DEVICE uint4 q4_bf16x8_to_h2x4(const uint4& xv) {
  return make_uint4(q4_bf16x2_to_h2(xv.x), q4_bf16x2_to_h2(xv.y), q4_bf16x2_to_h2(xv.z), q4_bf16x2_to_h2(xv.w));
}

TS_DEVICE void q4_e2m1x8_to_h2x4_ptx(uint32_t w32, __half2& w0, __half2& w1, __half2& w2, __half2& w3) {
  uint32_t h0, h1, h2, h3;
  asm("{ .reg .b8 b0, b1, b2, b3;\n"
      "  mov.b32 {b0, b1, b2, b3}, %4;\n"
      "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
      "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
      "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
      "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
      : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
      : "r"(w32));
  w0 = *reinterpret_cast<const __half2*>(&h0);
  w1 = *reinterpret_cast<const __half2*>(&h1);
  w2 = *reinterpret_cast<const __half2*>(&h2);
  w3 = *reinterpret_cast<const __half2*>(&h3);
}

TS_DEVICE float q4_h2x4_dot(const __half2& w0, const __half2& w1, const __half2& w2, const __half2& w3,
                            const uint4& xh) {
  const __half2 x0 = *reinterpret_cast<const __half2*>(&xh.x);
  const __half2 x1 = *reinterpret_cast<const __half2*>(&xh.y);
  const __half2 x2 = *reinterpret_cast<const __half2*>(&xh.z);
  const __half2 x3 = *reinterpret_cast<const __half2*>(&xh.w);
  __half2 acc = __hmul2(w0, x0);
  acc = __hfma2(w1, x1, acc);
  acc = __hfma2(w2, x2, acc);
  acc = __hfma2(w3, x3, acc);
  const float2 f = __half22float2(acc);
  return f.x + f.y;
}

TS_DEVICE float q4_e2m1x8_dot_h2x4_ptx(uint32_t w32, const uint4& xh) {
  __half2 w0, w1, w2, w3;
  q4_e2m1x8_to_h2x4_ptx(w32, w0, w1, w2, w3);
  return q4_h2x4_dot(w0, w1, w2, w3, xh);
}

TS_DEVICE float q4_subwarp16_sum(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}
#endif

// Compact single-block expert packer for CUDA small-B verify (tokens in 2..16, total_tk < 256, total_tk <= num_experts):
// Writes expert_offsets[0] = n_active, expert_offsets[1 + idx] = (e << 16) | (start << 8) | count,
// and expert_tks[start .. start + count) = tk indices routed to expert e. 0 host syncs, CUDA-graph safe.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) moe_pack_smallb_cuda_kernel(const int32_t* topk_ids, int total_tk, int num_experts,
                                                                 int32_t* expert_offsets, int32_t* expert_tks) {
  TS_SHARED int32_t s_counts[512];
  TS_SHARED int32_t s_cursor[512];
  const int tid = static_cast<int>(ts_thread_x());
  for (int e = tid; e < num_experts; e += 256) s_counts[e] = 0;
  ts_barrier();

  for (int tk = tid; tk < total_tk; tk += 256) {
    const int e = topk_ids[tk];
    if (e >= 0 && e < num_experts) atomicAdd(&s_counts[e], 1);
  }
  ts_barrier();

  if (tid == 0) {
    int32_t sum = 0;
    int32_t n_active = 0;
    for (int e = 0; e < num_experts; ++e) {
      const int32_t cnt = s_counts[e];
      s_cursor[e] = sum;
      if (cnt > 0) {
        expert_offsets[1 + n_active] = (e << 16) | (sum << 8) | cnt;
        ++n_active;
      }
      sum += cnt;
    }
    expert_offsets[0] = n_active;
  }
  ts_barrier();

  for (int tk = tid; tk < total_tk; tk += 256) {
    const int e = topk_ids[tk];
    if (e >= 0 && e < num_experts) {
      const int pos = atomicAdd(&s_cursor[e], 1);
      expert_tks[pos] = tk;
    }
  }
}

// Blackwell sm_120a small-B (B = 2..16) expert-grouped NVFP4 gate_up + SiLU:
// Loads each unique active expert's NVFP4 weights ONCE with L1::evict_first.L2::256B and multiplies
// against up to 4 tokens sharing that expert in registers (dequantized once per chunk).
// Grid: (div_up(moe_ffn, 4), total_tk), Block: 128 (4 warps/block).
template <bool EarlyGate>
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) moe_gate_up_silu_smallb_cuda_kernel(
    const uint16_t* x, int ldx, const uint8_t* w_codes, const uint8_t* w_scales, const float* w_gscales, int moe_ffn,
    int K, int top_k, const int32_t* expert_offsets, const int32_t* expert_tks, uint16_t* act) {
#if TS_QWEN4_FP4_MMA
  const int by = static_cast<int>(ts_block_y());
  const int n_active = expert_offsets[0];
  if (by >= n_active) return;

  const int32_t desc = expert_offsets[1 + by];
  const int e = (desc >> 16) & 0xffff;
  const int start = (desc >> 8) & 0xff;
  const int count = desc & 0xff;

  TS_SHARED alignas(16) uint32_t s_x[4][1024];  // 4 tokens x 2048 FP16 = 16 KiB
  TS_SHARED int32_t s_tk[4];

  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int m = static_cast<int>(ts_block_x()) * 4 + warp;

  const int N = 2 * moe_ffn;
  const int n_blocks = K >> 4;
  const int n_pairs = n_blocks >> 1;
  const int K8 = K >> 3;
  const uint8_t* wc = w_codes + static_cast<size_t>(e) * N * (K >> 1);
  const uint8_t* ws = w_scales + static_cast<size_t>(e) * N * n_blocks;
  const float gs = w_gscales[e];
  const int mr = (m < moe_ffn) ? m : (moe_ffn - 1);
  const uint4* wg4 = reinterpret_cast<const uint4*>(wc + static_cast<size_t>(mr) * (K >> 1));
  const uint4* wu4 = reinterpret_cast<const uint4*>(wc + static_cast<size_t>(moe_ffn + mr) * (K >> 1));
  const uint16_t* wsg2 = reinterpret_cast<const uint16_t*>(ws + static_cast<size_t>(mr) * n_blocks);
  const uint16_t* wsu2 = reinterpret_cast<const uint16_t*>(ws + static_cast<size_t>(moe_ffn + mr) * n_blocks);

  // K = 2048 gives 64 pairs per row. Start the single-token path's first
  // 32 pairs before staging activations, even when the expert is shared.
  uint4 pg_first, pu_first;
  uint16_t sg_first, su_first;
  if constexpr (EarlyGate) {
    pg_first = q4_ld_evict_u4(wg4 + lane);
    pu_first = q4_ld_evict_u4(wu4 + lane);
    sg_first = q4_ld_evict_u16(wsg2 + lane);
    su_first = q4_ld_evict_u16(wsu2 + lane);
  }

  for (int c0 = 0; c0 < count; c0 += 4) {
    const int nc = (count - c0 < 4) ? (count - c0) : 4;
    if (tid < nc) s_tk[tid] = expert_tks[start + c0 + tid];
    ts_barrier();

    for (int c = 0; c < nc; ++c) {
      const int tok = s_tk[c] / top_k;
      const uint4* xp4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(tok) * ldx);
      uint4* sx4 = reinterpret_cast<uint4*>(s_x[c]);
      for (int i = tid; i < K8; i += 128) sx4[i] = q4_bf16x8_to_h2x4(xp4[i]);
    }
    ts_barrier();

    if (m < moe_ffn) {
      if (nc == 1) {
        const uint4* sx4 = reinterpret_cast<const uint4*>(s_x[0]);
        float acc_g = 0.0f;
        float acc_u = 0.0f;
        int p = lane;
        if (p < n_pairs) {
          uint4 pg_cur = EarlyGate ? pg_first : q4_ld_evict_u4(wg4 + p);
          uint4 pu_cur = EarlyGate ? pu_first : q4_ld_evict_u4(wu4 + p);
          uint16_t sg_cur = EarlyGate ? sg_first : q4_ld_evict_u16(wsg2 + p);
          uint16_t su_cur = EarlyGate ? su_first : q4_ld_evict_u16(wsu2 + p);
          for (; p < n_pairs; p += 32) {
            const int pn = p + 32;
            uint4 pg_nxt = make_uint4(0, 0, 0, 0);
            uint4 pu_nxt = make_uint4(0, 0, 0, 0);
            uint16_t sg_nxt = 0;
            uint16_t su_nxt = 0;
            if (pn < n_pairs) {
              pg_nxt = q4_ld_evict_u4(wg4 + pn);
              pu_nxt = q4_ld_evict_u4(wu4 + pn);
              sg_nxt = q4_ld_evict_u16(wsg2 + pn);
              su_nxt = q4_ld_evict_u16(wsu2 + pn);
            }
            const float2 sg = q4_e4m3x2_to_f32x2_ptx(sg_cur);
            const float2 su = q4_e4m3x2_to_f32x2_ptx(su_cur);
            const uint4 x0 = sx4[p * 4];
            const uint4 x1 = sx4[p * 4 + 1];
            const uint4 x2 = sx4[p * 4 + 2];
            const uint4 x3 = sx4[p * 4 + 3];
            const float dg0 = q4_e2m1x8_dot_h2x4_ptx(pg_cur.x, x0) + q4_e2m1x8_dot_h2x4_ptx(pg_cur.y, x1);
            const float dg1 = q4_e2m1x8_dot_h2x4_ptx(pg_cur.z, x2) + q4_e2m1x8_dot_h2x4_ptx(pg_cur.w, x3);
            const float du0 = q4_e2m1x8_dot_h2x4_ptx(pu_cur.x, x0) + q4_e2m1x8_dot_h2x4_ptx(pu_cur.y, x1);
            const float du1 = q4_e2m1x8_dot_h2x4_ptx(pu_cur.z, x2) + q4_e2m1x8_dot_h2x4_ptx(pu_cur.w, x3);
            acc_g = fmaf(sg.x, dg0, fmaf(sg.y, dg1, acc_g));
            acc_u = fmaf(su.x, du0, fmaf(su.y, du1, acc_u));
            pg_cur = pg_nxt;
            pu_cur = pu_nxt;
            sg_cur = sg_nxt;
            su_cur = su_nxt;
          }
        }
        const float g = ts_warp_sum(acc_g) * gs;
        const float u = ts_warp_sum(acc_u) * gs;
        if (lane == 0) {
          act[static_cast<size_t>(s_tk[0]) * moe_ffn + m] = static_cast<uint16_t>(dev::to_bf16(dev::silu(g) * u));
        }
      } else {
        float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        int p = lane;
        if (p < n_pairs) {
          uint4 pg_cur = q4_ld_evict_u4(wg4 + p);
          uint4 pu_cur = q4_ld_evict_u4(wu4 + p);
          uint16_t sg_cur = q4_ld_evict_u16(wsg2 + p);
          uint16_t su_cur = q4_ld_evict_u16(wsu2 + p);
          for (; p < n_pairs; p += 32) {
            const int pn = p + 32;
            uint4 pg_nxt = make_uint4(0, 0, 0, 0);
            uint4 pu_nxt = make_uint4(0, 0, 0, 0);
            uint16_t sg_nxt = 0;
            uint16_t su_nxt = 0;
            if (pn < n_pairs) {
              pg_nxt = q4_ld_evict_u4(wg4 + pn);
              pu_nxt = q4_ld_evict_u4(wu4 + pn);
              sg_nxt = q4_ld_evict_u16(wsg2 + pn);
              su_nxt = q4_ld_evict_u16(wsu2 + pn);
            }
            const float2 sg = q4_e4m3x2_to_f32x2_ptx(sg_cur);
            const float2 su = q4_e4m3x2_to_f32x2_ptx(su_cur);
            // Dequantize each 8-element slice ONCE and reuse across all nc tokens.
            __half2 g0, g1, g2, g3, u0, u1, u2, u3;
            q4_e2m1x8_to_h2x4_ptx(pg_cur.x, g0, g1, g2, g3);
            q4_e2m1x8_to_h2x4_ptx(pu_cur.x, u0, u1, u2, u3);
            float dg0[4], du0[4];
            for (int c = 0; c < nc; ++c) {
              const uint4 x0 = reinterpret_cast<const uint4*>(s_x[c])[p * 4];
              dg0[c] = q4_h2x4_dot(g0, g1, g2, g3, x0);
              du0[c] = q4_h2x4_dot(u0, u1, u2, u3, x0);
            }
            q4_e2m1x8_to_h2x4_ptx(pg_cur.y, g0, g1, g2, g3);
            q4_e2m1x8_to_h2x4_ptx(pu_cur.y, u0, u1, u2, u3);
            for (int c = 0; c < nc; ++c) {
              const uint4 x1 = reinterpret_cast<const uint4*>(s_x[c])[p * 4 + 1];
              acc_g[c] = fmaf(sg.x, dg0[c] + q4_h2x4_dot(g0, g1, g2, g3, x1), acc_g[c]);
              acc_u[c] = fmaf(su.x, du0[c] + q4_h2x4_dot(u0, u1, u2, u3, x1), acc_u[c]);
            }
            q4_e2m1x8_to_h2x4_ptx(pg_cur.z, g0, g1, g2, g3);
            q4_e2m1x8_to_h2x4_ptx(pu_cur.z, u0, u1, u2, u3);
            for (int c = 0; c < nc; ++c) {
              const uint4 x2 = reinterpret_cast<const uint4*>(s_x[c])[p * 4 + 2];
              dg0[c] = q4_h2x4_dot(g0, g1, g2, g3, x2);
              du0[c] = q4_h2x4_dot(u0, u1, u2, u3, x2);
            }
            q4_e2m1x8_to_h2x4_ptx(pg_cur.w, g0, g1, g2, g3);
            q4_e2m1x8_to_h2x4_ptx(pu_cur.w, u0, u1, u2, u3);
            for (int c = 0; c < nc; ++c) {
              const uint4 x3 = reinterpret_cast<const uint4*>(s_x[c])[p * 4 + 3];
              acc_g[c] = fmaf(sg.y, dg0[c] + q4_h2x4_dot(g0, g1, g2, g3, x3), acc_g[c]);
              acc_u[c] = fmaf(su.y, du0[c] + q4_h2x4_dot(u0, u1, u2, u3, x3), acc_u[c]);
            }
            pg_cur = pg_nxt;
            pu_cur = pu_nxt;
            sg_cur = sg_nxt;
            su_cur = su_nxt;
          }
        }
        for (int c = 0; c < nc; ++c) {
          const float g = ts_warp_sum(acc_g[c]) * gs;
          const float u = ts_warp_sum(acc_u[c]) * gs;
          if (lane == 0) {
            act[static_cast<size_t>(s_tk[c]) * moe_ffn + m] = static_cast<uint16_t>(dev::to_bf16(dev::silu(g) * u));
          }
        }
      }
    }
    if (c0 + 4 < count) ts_barrier();
  }
#else
  (void)x; (void)ldx; (void)w_codes; (void)w_scales; (void)w_gscales; (void)moe_ffn;
  (void)K; (void)top_k; (void)expert_offsets; (void)expert_tks; (void)act;
#endif
}

// Blackwell sm_120a small-B (B = 2..16) expert-grouped NVFP4 down_proj:
// 8 sub-warps of 16 lanes per 128-thread block -> 8 output rows per block.
// Loads each unique active expert's down weights ONCE with L1::evict_first.L2::256B and multiplies
// against up to 4 tokens sharing that expert in registers.
// Grid: (div_up(width, 8), total_tk), Block: 128.
template <bool Compact>
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) moe_down_smallb_cuda_kernel(
    const uint16_t* act, const uint8_t* w_codes, const uint8_t* w_scales, const float* w_gscales, int width,
    int moe_ffn, int top_k, const float* topk_weights, const int32_t* expert_offsets, const int32_t* expert_tks,
    float* down_accum) {
#if TS_QWEN4_FP4_MMA
  if constexpr (Compact) {
    width = 2048;
    moe_ffn = 512;
    top_k = 8;
  }
  const int by = static_cast<int>(ts_block_y());
  const int n_active = expert_offsets[0];
  if (by >= n_active) return;

  const int32_t desc = expert_offsets[1 + by];
  const int e = (desc >> 16) & 0xffff;
  const int start = (desc >> 8) & 0xff;
  const int count = desc & 0xff;

  TS_SHARED alignas(16) uint32_t s_act[4][Compact ? 256 : 512];  // Four rows of 512 or 1024 FP16 values.
  TS_SHARED int32_t s_tk[4];
  TS_SHARED int32_t s_tok[4];
  TS_SHARED float s_wt[4];

  const int tid = static_cast<int>(ts_thread_x());
  const int sub = tid >> 4;
  const int slane = tid & 15;
  const int d = static_cast<int>(ts_block_x()) * 8 + sub;

  const int n_blocks = moe_ffn >> 4;
  const int n_pairs = n_blocks >> 1;
  const int M8 = moe_ffn >> 3;
  const float gs = w_gscales[e];
  const int dr = (d < width) ? d : (width - 1);
  const size_t row_idx = static_cast<size_t>(e) * width + dr;
  const uint4* wc4 = reinterpret_cast<const uint4*>(w_codes + row_idx * static_cast<size_t>(moe_ffn >> 1));
  const uint16_t* ws2 = reinterpret_cast<const uint16_t*>(w_scales + row_idx * static_cast<size_t>(n_blocks));

  // K=512 gives exactly 16 pairs, so every sublane can fetch its pair
  // before the block stages activations, even for a single selected token.
  uint4 first_codes{};
  uint16_t first_scales = 0;
  if constexpr (Compact) {
    first_codes = q4_ld_evict_u4(wc4 + slane);
    first_scales = q4_ld_evict_u16(ws2 + slane);
  }

  for (int c0 = 0; c0 < count; c0 += 4) {
    const int nc = (count - c0 < 4) ? (count - c0) : 4;
    if (tid < nc) {
      const int tk = expert_tks[start + c0 + tid];
      if constexpr (!Compact) s_tk[tid] = tk;
      s_tok[tid] = tk / top_k;
      s_wt[tid] = topk_weights[tk] * gs;
    }
    // Compact reads immutable route IDs directly. The barrier after staging also protects s_tok and s_wt.
    if constexpr (!Compact) ts_barrier();

    for (int c = 0; c < nc; ++c) {
      const uint4* ap4 = reinterpret_cast<const uint4*>(
          act + static_cast<size_t>(Compact ? expert_tks[start + c0 + c] : s_tk[c]) * moe_ffn);
      uint4* sa4 = reinterpret_cast<uint4*>(s_act[c]);
      for (int i = tid; i < M8; i += 128) sa4[i] = q4_bf16x8_to_h2x4(ap4[i]);
    }
    ts_barrier();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int p = slane;
    if (p < n_pairs) {
      uint4 pd_cur = Compact ? first_codes : q4_ld_evict_u4(wc4 + p);
      uint16_t sd_cur = Compact ? first_scales : q4_ld_evict_u16(ws2 + p);
      for (; p < n_pairs; p += 16) {
        const int pn = p + 16;
        uint4 pd_nxt = make_uint4(0, 0, 0, 0);
        uint16_t sd_nxt = 0;
        if (pn < n_pairs) {
          pd_nxt = q4_ld_evict_u4(wc4 + pn);
          sd_nxt = q4_ld_evict_u16(ws2 + pn);
        }
        const float2 sd = q4_e4m3x2_to_f32x2_ptx(sd_cur);
        __half2 w0, w1, w2, w3;
        float d0[4];
        q4_e2m1x8_to_h2x4_ptx(pd_cur.x, w0, w1, w2, w3);
        for (int c = 0; c < nc; ++c) {
          d0[c] = q4_h2x4_dot(w0, w1, w2, w3, reinterpret_cast<const uint4*>(s_act[c])[p * 4]);
        }
        q4_e2m1x8_to_h2x4_ptx(pd_cur.y, w0, w1, w2, w3);
        for (int c = 0; c < nc; ++c) {
          acc[c] = fmaf(sd.x, d0[c] + q4_h2x4_dot(w0, w1, w2, w3, reinterpret_cast<const uint4*>(s_act[c])[p * 4 + 1]),
                        acc[c]);
        }
        q4_e2m1x8_to_h2x4_ptx(pd_cur.z, w0, w1, w2, w3);
        for (int c = 0; c < nc; ++c) {
          d0[c] = q4_h2x4_dot(w0, w1, w2, w3, reinterpret_cast<const uint4*>(s_act[c])[p * 4 + 2]);
        }
        q4_e2m1x8_to_h2x4_ptx(pd_cur.w, w0, w1, w2, w3);
        for (int c = 0; c < nc; ++c) {
          acc[c] = fmaf(sd.y, d0[c] + q4_h2x4_dot(w0, w1, w2, w3, reinterpret_cast<const uint4*>(s_act[c])[p * 4 + 3]),
                        acc[c]);
        }
        pd_cur = pd_nxt;
        sd_cur = sd_nxt;
      }
    }
    for (int c = 0; c < nc; ++c) {
      const float v = q4_subwarp16_sum(acc[c]);
      if (d < width && slane == 0) {
        atomicAdd(&down_accum[static_cast<size_t>(s_tok[c]) * width + d], s_wt[c] * v);
      }
    }
    if (c0 + 4 < count) ts_barrier();
  }
#else
  (void)act; (void)w_codes; (void)w_scales; (void)w_gscales; (void)width;
  (void)moe_ffn; (void)top_k; (void)topk_weights; (void)expert_offsets; (void)expert_tks; (void)down_accum;
#endif
}

// Blackwell sm_120a NVFP4 decode gate_up + SiLU: 4 warps/block or 8 for the fixed T1 shape,
// PTX cvt.rn.f16x2.e2m1x2 + cvt.rn.f16x2.e4m3x2, __hfma2, L1::evict_first.L2::256B loads, hoisted gs, 2-stage prefetch.
template <int Warps, bool Early = false>
TS_GLOBAL void TS_LAUNCH_BOUNDS(Warps * 32) moe_gate_up_silu_nvfp4_decode_cuda_kernel(
    const uint16_t* x, int ldx, const uint8_t* w_codes, const uint8_t* w_scales, const float* w_gscales,
    int arg_moe_ffn, int arg_K, const int32_t* topk_ids, uint16_t* act, int arg_tokens, int arg_top_k) {
  static_assert(Warps == 4 || Warps == 8);
  const int moe_ffn = Warps == 8 ? 512 : arg_moe_ffn;
  const int K = Warps == 8 ? 2048 : arg_K;
  const int tokens = Warps == 8 ? 1 : arg_tokens;
  const int top_k = Warps == 8 ? 8 : arg_top_k;
#if TS_QWEN4_FP4_MMA
  TS_SHARED alignas(16) uint32_t s_x[Warps == 8 ? 1024 : 2048];
  const int tid = static_cast<int>(ts_thread_x());
  const int tk = static_cast<int>(ts_block_y());
  if (tk >= tokens * top_k) return;
  const int t = tk / top_k;
  const uint4* xp4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(t) * ldx);
  uint4* sx4 = reinterpret_cast<uint4*>(s_x);
  const int K8 = K >> 3;
  uint4 first_x{};
  if constexpr (Early) {
    static_assert(Warps == 8);
    first_x = xp4[tid];
  } else {
    for (int c = tid; c < K8; c += Warps * 32) sx4[c] = q4_bf16x8_to_h2x4(xp4[c]);
    ts_barrier();
  }

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int m = static_cast<int>(ts_block_x()) * Warps + warp;
  if (m >= moe_ffn) return;

  const int e = topk_ids[tk];
  const int N = 2 * moe_ffn;
  const int n_blocks = K >> 4;
  const uint8_t* wc = w_codes + static_cast<size_t>(e) * N * (K >> 1);
  const uint8_t* ws = w_scales + static_cast<size_t>(e) * N * n_blocks;
  const float gs = w_gscales[e];
  const uint8_t* wg_ptr = wc + static_cast<size_t>(m) * (K >> 1);
  const uint8_t* wu_ptr = wc + static_cast<size_t>(moe_ffn + m) * (K >> 1);
  const uint8_t* wsg = ws + static_cast<size_t>(m) * n_blocks;
  const uint8_t* wsu = ws + static_cast<size_t>(moe_ffn + m) * n_blocks;

  float acc_g = 0.0f;
  float acc_u = 0.0f;
  const bool use_vec16 = ((n_blocks & 1) == 0) &&
                         (((reinterpret_cast<uintptr_t>(wg_ptr) | reinterpret_cast<uintptr_t>(wu_ptr)) & 15u) == 0u) &&
                         (((reinterpret_cast<uintptr_t>(wsg) | reinterpret_cast<uintptr_t>(wsu)) & 1u) == 0u);
  if (use_vec16) {
    const int n_pairs = n_blocks >> 1;
    const uint4* wg4 = reinterpret_cast<const uint4*>(wg_ptr);
    const uint4* wu4 = reinterpret_cast<const uint4*>(wu_ptr);
    const uint16_t* wsg2 = reinterpret_cast<const uint16_t*>(wsg);
    const uint16_t* wsu2 = reinterpret_cast<const uint16_t*>(wsu);
    int p = lane;
    if (p < n_pairs) {
      uint4 pg_cur = q4_ld_evict_u4(wg4 + p);
      uint4 pu_cur = q4_ld_evict_u4(wu4 + p);
      uint16_t sg_cur = q4_ld_evict_u16(wsg2 + p);
      uint16_t su_cur = q4_ld_evict_u16(wsu2 + p);
      if constexpr (Early) {
        // Aligned K=2048 and 512 rows give every lane a pair and every warp a row.
        sx4[tid] = q4_bf16x8_to_h2x4(first_x);
        ts_barrier();
      }
#pragma unroll (Warps == 8 ? 2 : 0)
      for (; p < n_pairs; p += 32) {
        const int pn = p + 32;
        uint4 pg_nxt = make_uint4(0, 0, 0, 0);
        uint4 pu_nxt = make_uint4(0, 0, 0, 0);
        uint16_t sg_nxt = 0;
        uint16_t su_nxt = 0;
        if (pn < n_pairs) {
          pg_nxt = q4_ld_evict_u4(wg4 + pn);
          pu_nxt = q4_ld_evict_u4(wu4 + pn);
          sg_nxt = q4_ld_evict_u16(wsg2 + pn);
          su_nxt = q4_ld_evict_u16(wsu2 + pn);
        }
        const float2 sg = q4_e4m3x2_to_f32x2_ptx(sg_cur);
        const float2 su = q4_e4m3x2_to_f32x2_ptx(su_cur);
        const uint4 x0 = sx4[p * 4];
        const uint4 x1 = sx4[p * 4 + 1];
        const uint4 x2 = sx4[p * 4 + 2];
        const uint4 x3 = sx4[p * 4 + 3];
        const float dg0 = q4_e2m1x8_dot_h2x4_ptx(pg_cur.x, x0) + q4_e2m1x8_dot_h2x4_ptx(pg_cur.y, x1);
        const float dg1 = q4_e2m1x8_dot_h2x4_ptx(pg_cur.z, x2) + q4_e2m1x8_dot_h2x4_ptx(pg_cur.w, x3);
        const float du0 = q4_e2m1x8_dot_h2x4_ptx(pu_cur.x, x0) + q4_e2m1x8_dot_h2x4_ptx(pu_cur.y, x1);
        const float du1 = q4_e2m1x8_dot_h2x4_ptx(pu_cur.z, x2) + q4_e2m1x8_dot_h2x4_ptx(pu_cur.w, x3);
        acc_g = fmaf(sg.x, dg0, fmaf(sg.y, dg1, acc_g));
        acc_u = fmaf(su.x, du0, fmaf(su.y, du1, acc_u));
        pg_cur = pg_nxt;
        pu_cur = pu_nxt;
        sg_cur = sg_nxt;
        su_cur = su_nxt;
      }
    }
  } else {
    const uint2* wg2 = reinterpret_cast<const uint2*>(wg_ptr);
    const uint2* wu2 = reinterpret_cast<const uint2*>(wu_ptr);
    int b = lane;
    if (b < n_blocks) {
      uint2 pg_cur = q4_ld_evict_u2(wg2 + b);
      uint2 pu_cur = q4_ld_evict_u2(wu2 + b);
      uint8_t sg_cur = q4_ld_evict_u8(wsg + b);
      uint8_t su_cur = q4_ld_evict_u8(wsu + b);
      for (; b < n_blocks; b += 32) {
        const int bn = b + 32;
        uint2 pg_nxt = make_uint2(0, 0);
        uint2 pu_nxt = make_uint2(0, 0);
        uint8_t sg_nxt = 0;
        uint8_t su_nxt = 0;
        if (bn < n_blocks) {
          pg_nxt = q4_ld_evict_u2(wg2 + bn);
          pu_nxt = q4_ld_evict_u2(wu2 + bn);
          sg_nxt = q4_ld_evict_u8(wsg + bn);
          su_nxt = q4_ld_evict_u8(wsu + bn);
        }
        const uint4 x0 = sx4[b * 2];
        const uint4 x1 = sx4[b * 2 + 1];
        const float sum_g = q4_e2m1x8_dot_h2x4_ptx(pg_cur.x, x0) + q4_e2m1x8_dot_h2x4_ptx(pg_cur.y, x1);
        const float sum_u = q4_e2m1x8_dot_h2x4_ptx(pu_cur.x, x0) + q4_e2m1x8_dot_h2x4_ptx(pu_cur.y, x1);
        acc_g = fmaf(q4_e4m3_to_f32_ptx(sg_cur), sum_g, acc_g);
        acc_u = fmaf(q4_e4m3_to_f32_ptx(su_cur), sum_u, acc_u);
        pg_cur = pg_nxt;
        pu_cur = pu_nxt;
        sg_cur = sg_nxt;
        su_cur = su_nxt;
      }
    }
  }
  const float g = ts_warp_sum(acc_g) * gs;
  const float u = ts_warp_sum(acc_u) * gs;
  if (lane == 0) {
    act[static_cast<size_t>(tk) * moe_ffn + m] = static_cast<uint16_t>(dev::to_bf16(dev::silu(g) * u));
  }
#else
  (void)x; (void)ldx; (void)w_codes; (void)w_scales; (void)w_gscales; (void)moe_ffn;
  (void)K; (void)topk_ids; (void)act; (void)tokens; (void)top_k;
#endif
}

// Blackwell sm_120a NVFP4 decode down_proj + top_k combine + shared_expert_gate:
// 2 or 4 warps/block, sharing one staged activation tile across the output rows,
// PTX cvt.rn.f16x2.e2m1x2 + cvt.rn.f16x2.e4m3x2, __hfma2, L1::evict_first.L2::256B loads + 2-stage prefetch.
template <int Warps>
TS_GLOBAL void TS_LAUNCH_BOUNDS(Warps * 32) moe_down_combine_nvfp4_decode_cuda_kernel(
    const uint16_t* act, const uint8_t* w_codes, const uint8_t* w_scales, const float* w_gscales, int arg_width,
    int arg_moe_ffn, const int32_t* topk_ids, const float* topk_weights, const uint16_t* shared_out, int ld_shared,
    const uint16_t* shared_gate_logit, int ld_sgate, uint16_t* out, int ld_out, int arg_tokens, int arg_top_k) {
  constexpr bool Unroll = (Warps == 4);
  const int width = Unroll ? 2048 : arg_width;
  const int moe_ffn = Unroll ? 512 : arg_moe_ffn;
  const int tokens = Unroll ? 1 : arg_tokens;
  const int top_k = Unroll ? 8 : arg_top_k;
#if TS_QWEN4_FP4_MMA
  TS_SHARED alignas(16) uint32_t s_act[2048];  // up to 4096 FP16
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int d = static_cast<int>(ts_block_x()) * Warps + warp;
  const int t = static_cast<int>(ts_block_y());
  if (t >= tokens) return;

  const uint4* ap4 = reinterpret_cast<const uint4*>(act + static_cast<size_t>(t) * top_k * moe_ffn);
  uint4* sa4 = reinterpret_cast<uint4*>(s_act);
  const int tot8 = (top_k * moe_ffn) >> 3;
  if constexpr (Unroll) {
#pragma unroll
    for (int c = tid; c < tot8; c += Warps * 32) sa4[c] = q4_bf16x8_to_h2x4(ap4[c]);
  } else {
    for (int c = tid; c < tot8; c += Warps * 32) sa4[c] = q4_bf16x8_to_h2x4(ap4[c]);
  }
  ts_barrier();

  if (d >= width) return;
  const int n_blocks = moe_ffn >> 4;
  const size_t row_cbytes = static_cast<size_t>(moe_ffn >> 1);
  const size_t row_sbytes = static_cast<size_t>(n_blocks);
  float lane_acc = 0.0f;

  if (n_blocks == 32 && top_k > 0) {
    const int32_t* tk_ids = topk_ids + t * top_k;
    const float* tk_weights = topk_weights + t * top_k;
    int e_cur = tk_ids[0];
    float w_cur = tk_weights[0] * w_gscales[e_cur];
    size_t r_cur = static_cast<size_t>(e_cur) * width + d;
    uint2 p_cur = q4_ld_evict_u2(reinterpret_cast<const uint2*>(w_codes + r_cur * row_cbytes) + lane);
    uint8_t s_cur = q4_ld_evict_u8(w_scales + r_cur * row_sbytes + lane);

#pragma unroll (Unroll ? 8 : 1)
    for (int k = 0; k < top_k; ++k) {
      uint2 p_nxt = make_uint2(0, 0);
      uint8_t s_nxt = 0;
      float w_nxt = 0.0f;
      if (k + 1 < top_k) {
        const int e_n = tk_ids[k + 1];
        w_nxt = tk_weights[k + 1] * w_gscales[e_n];
        const size_t r_n = static_cast<size_t>(e_n) * width + d;
        p_nxt = q4_ld_evict_u2(reinterpret_cast<const uint2*>(w_codes + r_n * row_cbytes) + lane);
        s_nxt = q4_ld_evict_u8(w_scales + r_n * row_sbytes + lane);
      }
      const uint4* sa_k = sa4 + k * 64 + lane * 2;
      const float bsum = q4_e2m1x8_dot_h2x4_ptx(p_cur.x, sa_k[0]) + q4_e2m1x8_dot_h2x4_ptx(p_cur.y, sa_k[1]);
      lane_acc = fmaf(q4_e4m3_to_f32_ptx(s_cur) * w_cur, bsum, lane_acc);
      p_cur = p_nxt;
      s_cur = s_nxt;
      w_cur = w_nxt;
    }
  } else {
    for (int k = 0; k < top_k; ++k) {
      const int tk = t * top_k + k;
      const int e = topk_ids[tk];
      const float w_tok = topk_weights[tk] * w_gscales[e];
      const size_t row_idx = static_cast<size_t>(e) * width + d;
      const uint2* wc2 = reinterpret_cast<const uint2*>(w_codes + row_idx * row_cbytes);
      const uint8_t* ws = w_scales + row_idx * row_sbytes;
      const uint4* sa_k = sa4 + k * (moe_ffn >> 3);
      float k_acc = 0.0f;
      for (int b = lane; b < n_blocks; b += 32) {
        const uint2 p = q4_ld_evict_u2(wc2 + b);
        const uint8_t sb = q4_ld_evict_u8(ws + b);
        const float bsum = q4_e2m1x8_dot_h2x4_ptx(p.x, sa_k[b * 2]) + q4_e2m1x8_dot_h2x4_ptx(p.y, sa_k[b * 2 + 1]);
        k_acc = fmaf(q4_e4m3_to_f32_ptx(sb), bsum, k_acc);
      }
      lane_acc = fmaf(w_tok, k_acc, lane_acc);
    }
  }

  float acc = ts_warp_sum(lane_acc);
  if (lane == 0) {
    if (shared_out) {
      const float sg = shared_gate_logit ? sigmoid_f(load_bf16(shared_gate_logit[static_cast<size_t>(t) * ld_sgate])) : 1.0f;
      acc = fmaf(sg, load_bf16(shared_out[static_cast<size_t>(t) * ld_shared + d]), acc);
    }
    out[static_cast<size_t>(t) * ld_out + d] = static_cast<uint16_t>(dev::to_bf16(acc));
  }
#else
  (void)act; (void)w_codes; (void)w_scales; (void)w_gscales; (void)width;
  (void)moe_ffn; (void)topk_ids; (void)topk_weights; (void)shared_out; (void)ld_shared;
  (void)shared_gate_logit; (void)ld_sgate; (void)out; (void)ld_out; (void)tokens; (void)top_k;
#endif
}

#endif  // defined(TS_DEVICE_CUDA)

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) moe_zero_f32_kernel(float* buf, int count) {
  const int i = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  if (i < count) buf[i] = 0.0f;
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) moe_finalize_shared_kernel(const float* down_accum, const uint16_t* shared_out,
                                                                int ld_shared, const uint16_t* shared_gate_logit,
                                                                int ld_sgate, uint16_t* out, int ld_out, int tokens,
                                                                int width) {
  const int d = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  const int t = static_cast<int>(ts_block_y());
  if (d >= width || t >= tokens) return;
  float acc = down_accum[static_cast<size_t>(t) * width + d];
  if (shared_out) {
    const float sg = shared_gate_logit ? sigmoid_f(load_bf16(shared_gate_logit[static_cast<size_t>(t) * ld_sgate])) : 1.0f;
    acc = fmaf(sg, load_bf16(shared_out[static_cast<size_t>(t) * ld_shared + d]), acc);
  }
  out[static_cast<size_t>(t) * ld_out + d] = static_cast<uint16_t>(dev::to_bf16(acc));
}

#if defined(TS_DEVICE_HIP)
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) moe_finalize_ordered8_kernel(
    const float* down_accum, const int32_t* topk_ids, const uint16_t* shared_out, int ld_shared,
    const uint16_t* shared_gate_logit, int ld_sgate, uint16_t* out, int ld_out, int tokens, int width) {
  const int d = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  const int t = static_cast<int>(ts_block_y());
  if (d >= width || t >= tokens) return;
  float acc = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int tk = t * 8 + k;
    // The packer omits invalid IDs. Never consume an unwritten partial from a previous step.
    if (static_cast<unsigned>(topk_ids[tk]) < 256u)
      acc += down_accum[static_cast<size_t>(tk) * width + d];
  }
  if (shared_out) {
    const float sg = shared_gate_logit ? sigmoid_f(load_bf16(shared_gate_logit[static_cast<size_t>(t) * ld_sgate])) : 1.0f;
    acc = fmaf(sg, load_bf16(shared_out[static_cast<size_t>(t) * ld_shared + d]), acc);
  }
  out[static_cast<size_t>(t) * ld_out + d] = static_cast<uint16_t>(dev::to_bf16(acc));
}
#endif

TS_DEVICE float nf4_f(uint32_t code) {
  static constexpr float kNF4[16] = {
      -1.0f, -0.69619280f, -0.52507305f, -0.39491749f, -0.28444138f, -0.18477343f, -0.09105004f, 0.0f,
      0.07958030f, 0.16093020f, 0.24611230f, 0.33791524f, 0.44070983f, 0.56261700f, 0.72295684f, 1.0f};
  return kNF4[code & 15u];
}

TS_DEVICE float expert_row_dot_nf4_g64(const uint8_t* w_codes, const uint8_t* w_scales, float gs, const uint16_t* x,
                                       int K, int lane) {
  float acc = 0.0f;
  const int n_blocks = K / 64;
  for (int b = lane; b < n_blocks; b += TS_WARP_SIZE) {
    const float bs = e4m3_f(w_scales[b]) * gs;
    const uint8_t* cp = w_codes + b * 32;
    const uint16_t* xp = x + b * 64;
    float s = 0.0f;
    for (int j = 0; j < 32; ++j) {
      const uint8_t byte = cp[j];
      s = fmaf(nf4_f(byte & 0xfu), load_bf16(xp[2 * j]),
               fmaf(nf4_f((byte >> 4) & 0xfu), load_bf16(xp[2 * j + 1]), s));
    }
    acc = fmaf(bs, s, acc);
  }
  return ts_warp_sum(acc);
}

TS_DEVICE float expert_row_dot_fp8_b128(const uint8_t* w_row, const float* w_scale_row, const uint16_t* x, int K,
                                        int lane) {
  float acc = 0.0f;
  for (int c = lane; c < K; c += TS_WARP_SIZE) {
    const float w = e4m3_f(w_row[c]) * w_scale_row[c >> 7];
    acc = fmaf(w, load_bf16(x[c]), acc);
  }
  return ts_warp_sum(acc);
}

// Fused gate_up + SiLU: 4 warps/block -> 4 output rows per block.
// Grid: (div_up(moe_ffn, 4), tokens * top_k), Block: 4 * TS_WARP_SIZE.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) moe_gate_up_silu_kernel(
    const uint16_t* x, int ldx, const void* w_data, const void* w_scales, const float* w_gscales, int format,
    int moe_ffn, int K, const int32_t* topk_ids, uint16_t* act, int tokens, int top_k) {
  const int warp = static_cast<int>(ts_thread_x()) / TS_WARP_SIZE;
  const int lane = static_cast<int>(ts_thread_x()) % TS_WARP_SIZE;
  const int m = static_cast<int>(ts_block_x()) * 4 + warp;
  const int tk = static_cast<int>(ts_block_y());
  if (m >= moe_ffn || tk >= tokens * top_k) return;

  const int t = tk / top_k;
  const int e = topk_ids[tk];
  const uint16_t* xp = x + static_cast<size_t>(t) * ldx;
  const int N = 2 * moe_ffn;

  float g = 0.0f, u = 0.0f;
  if (format == static_cast<int>(MoeExpertFormat::kBF16)) {
    const uint16_t* wb = reinterpret_cast<const uint16_t*>(w_data) + (static_cast<size_t>(e) * N) * K;
    g = expert_row_dot_bf16(wb + static_cast<size_t>(m) * K, xp, K, lane);
    u = expert_row_dot_bf16(wb + static_cast<size_t>(moe_ffn + m) * K, xp, K, lane);
  } else if (format == static_cast<int>(MoeExpertFormat::kNVFP4)) {
    const size_t e_code_off = static_cast<size_t>(e) * N * (K / 2);
    const size_t e_scale_off = static_cast<size_t>(e) * N * (K / 16);
    const uint8_t* wc = reinterpret_cast<const uint8_t*>(w_data) + e_code_off;
    const uint8_t* ws = reinterpret_cast<const uint8_t*>(w_scales) + e_scale_off;
    const float gs = w_gscales[e];
    g = expert_row_dot_nvfp4(wc + static_cast<size_t>(m) * (K / 2), ws + static_cast<size_t>(m) * (K / 16), gs, xp, K,
                             lane);
    u = expert_row_dot_nvfp4(wc + static_cast<size_t>(moe_ffn + m) * (K / 2),
                             ws + static_cast<size_t>(moe_ffn + m) * (K / 16), gs, xp, K, lane);
  } else if (format == static_cast<int>(MoeExpertFormat::kNF4_G64)) {
    const size_t e_code_off = static_cast<size_t>(e) * N * (K / 2);
    const size_t e_scale_off = static_cast<size_t>(e) * N * (K / 64);
    const uint8_t* wc = reinterpret_cast<const uint8_t*>(w_data) + e_code_off;
    const uint8_t* ws = reinterpret_cast<const uint8_t*>(w_scales) + e_scale_off;
    const float gs = w_gscales[e];
    g = expert_row_dot_nf4_g64(wc + static_cast<size_t>(m) * (K / 2), ws + static_cast<size_t>(m) * (K / 64), gs, xp,
                               K, lane);
    u = expert_row_dot_nf4_g64(wc + static_cast<size_t>(moe_ffn + m) * (K / 2),
                               ws + static_cast<size_t>(moe_ffn + m) * (K / 64), gs, xp, K, lane);
  } else {
    const int nb = (N + 127) / 128;
    const int kb = (K + 127) / 128;
    const uint8_t* wf = reinterpret_cast<const uint8_t*>(w_data) + (static_cast<size_t>(e) * N) * K;
    const float* ws = reinterpret_cast<const float*>(w_scales) + (static_cast<size_t>(e) * nb) * kb;
    g = expert_row_dot_fp8_b128(wf + static_cast<size_t>(m) * K, ws + static_cast<size_t>(m >> 7) * kb, xp, K, lane);
    u = expert_row_dot_fp8_b128(wf + static_cast<size_t>(moe_ffn + m) * K,
                                ws + static_cast<size_t>((moe_ffn + m) >> 7) * kb, xp, K, lane);
  }
  if (lane == 0) {
    act[static_cast<size_t>(tk) * moe_ffn + m] = static_cast<uint16_t>(dev::to_bf16(dev::silu(g) * u));
  }
}

// Fused MoE down_proj + top_k weighted combine + sigmoid(shared_gate) * shared_out.
// Grid: (div_up(width, 4), tokens), Block: 4 * TS_WARP_SIZE.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) moe_down_combine_kernel(
    const uint16_t* act, const void* w_data, const void* w_scales, const float* w_gscales, int format, int width,
    int moe_ffn, const int32_t* topk_ids, const float* topk_weights, const uint16_t* shared_out, int ld_shared,
    const uint16_t* shared_gate_logit, int ld_sgate, uint16_t* out, int ld_out, int tokens, int top_k) {
  const int warp = static_cast<int>(ts_thread_x()) / TS_WARP_SIZE;
  const int lane = static_cast<int>(ts_thread_x()) % TS_WARP_SIZE;
  const int d = static_cast<int>(ts_block_x()) * 4 + warp;
  const int t = static_cast<int>(ts_block_y());
  if (d >= width || t >= tokens) return;

  float acc = 0.0f;
  for (int k = 0; k < top_k; ++k) {
    const int tk = t * top_k + k;
    const int e = topk_ids[tk];
    const float w_tok = topk_weights[tk];
    const uint16_t* ap = act + static_cast<size_t>(tk) * moe_ffn;
    float val = 0.0f;
    if (format == static_cast<int>(MoeExpertFormat::kBF16)) {
      const uint16_t* wb =
          reinterpret_cast<const uint16_t*>(w_data) + (static_cast<size_t>(e) * width + d) * moe_ffn;
      val = expert_row_dot_bf16(wb, ap, moe_ffn, lane);
    } else if (format == static_cast<int>(MoeExpertFormat::kNVFP4)) {
      const size_t row_idx = static_cast<size_t>(e) * width + d;
      const uint8_t* wc = reinterpret_cast<const uint8_t*>(w_data) + row_idx * (moe_ffn / 2);
      const uint8_t* ws = reinterpret_cast<const uint8_t*>(w_scales) + row_idx * (moe_ffn / 16);
      val = expert_row_dot_nvfp4(wc, ws, w_gscales[e], ap, moe_ffn, lane);
    } else if (format == static_cast<int>(MoeExpertFormat::kNF4_G64)) {
      const size_t row_idx = static_cast<size_t>(e) * width + d;
      const uint8_t* wc = reinterpret_cast<const uint8_t*>(w_data) + row_idx * (moe_ffn / 2);
      const uint8_t* ws = reinterpret_cast<const uint8_t*>(w_scales) + row_idx * (moe_ffn / 64);
      val = expert_row_dot_nf4_g64(wc, ws, w_gscales[e], ap, moe_ffn, lane);
    } else {
      const int nb = (width + 127) / 128;
      const int kb = (moe_ffn + 127) / 128;
      const uint8_t* wf = reinterpret_cast<const uint8_t*>(w_data) + (static_cast<size_t>(e) * width + d) * moe_ffn;
      const float* ws = reinterpret_cast<const float*>(w_scales) + (static_cast<size_t>(e) * nb + (d >> 7)) * kb;
      val = expert_row_dot_fp8_b128(wf, ws, ap, moe_ffn, lane);
    }
    if (lane == 0) acc = fmaf(w_tok, val, acc);
  }
  if (lane == 0) {
    if (shared_out) {
      const float sg = shared_gate_logit ? sigmoid_f(load_bf16(shared_gate_logit[static_cast<size_t>(t) * ld_sgate])) : 1.0f;
      acc = fmaf(sg, load_bf16(shared_out[static_cast<size_t>(t) * ld_shared + d]), acc);
    }
    out[static_cast<size_t>(t) * ld_out + d] = static_cast<uint16_t>(dev::to_bf16(acc));
  }
}


// MiniCPM5 sigmoid + bias MoE top-k router (general up to 512 experts, 256 threads/block).
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) moe_topk_sigmoid_bias_kernel(
    const uint16_t* logits, const float* bias, int tokens, int num_experts, int top_k,
    float routed_scaling_factor, int32_t* out_ids, float* out_weights) {
  const int t = static_cast<int>(ts_block_x());
  if (t >= tokens) return;
  const int tid = static_cast<int>(ts_thread_x());
  const int lane = static_cast<int>(ts_lane());
  const int warp = static_cast<int>(ts_warp());
  constexpr int kWarps = 256 / TS_WARP_SIZE;

  TS_SHARED float scores[512];
  TS_SHARED float sel[512];
  TS_SHARED float red_v[kWarps];
  TS_SHARED int32_t red_e[kWarps];

  const uint16_t* lp = logits + static_cast<size_t>(t) * num_experts;
  for (int e = tid; e < num_experts; e += 256) {
    const float s = sigmoid_f(load_bf16(lp[e]));
    scores[e] = s;
    sel[e] = s + (bias ? bias[e] : 0.0f);
  }
  ts_barrier();

  int32_t ids[16];
  float vals[16];
  float w_tot = 0.0f;
  for (int k = 0; k < top_k; ++k) {
    float bv = -1e38f;
    int32_t be = num_experts;
    for (int e = tid; e < num_experts; e += 256) {
      const float v = sel[e];
      if (v > bv || (v == bv && e < be)) {
        bv = v;
        be = e;
      }
    }
    for (int off = TS_WARP_SIZE / 2; off > 0; off >>= 1) {
      const float ov = ts_shfl_xor(bv, off);
      const int32_t oe = ts_shfl_xor(be, off);
      if (ov > bv || (ov == bv && oe < be)) {
        bv = ov;
        be = oe;
      }
    }
    if (lane == 0) {
      red_v[warp] = bv;
      red_e[warp] = be;
    }
    ts_barrier();
    if (tid == 0) {
      float gv = red_v[0];
      int32_t ge = red_e[0];
      for (int w = 1; w < kWarps; ++w) {
        if (red_v[w] > gv || (red_v[w] == gv && red_e[w] < ge)) {
          gv = red_v[w];
          ge = red_e[w];
        }
      }
      ids[k] = ge;
      vals[k] = (ge < num_experts) ? scores[ge] : 0.0f;
      w_tot += vals[k];
      if (ge < num_experts) sel[ge] = -1e38f;
    }
    ts_barrier();
  }
  if (tid == 0) {
    const float scale = (w_tot > 0.0f) ? (routed_scaling_factor / w_tot) : 0.0f;
    for (int k = 0; k < top_k; ++k) {
      out_ids[static_cast<size_t>(t) * top_k + k] = ids[k];
      out_weights[static_cast<size_t>(t) * top_k + k] = vals[k] * scale;
    }
  }
}

// Fast vectorized NF4_g64 decode gate_up + SiLU (HIP + CUDA): 8 warps/block -> 8 output rows per block.
// Uses shared-memory activation caching, 64-bit coalesced weight loads, and v_dot2_f32_f16 on ROCm.
// Grid: (div_up(moe_ffn, 8), tokens * top_k), Block: 8 * TS_WARP_SIZE (256).
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) moe_gate_up_silu_nf4_g64_decode_kernel(
    const uint16_t* x, int ldx, const uint8_t* w_codes, const uint8_t* w_scales, const float* w_gscales, int moe_ffn,
    int K, const int32_t* topk_ids, uint16_t* act, int tokens, int top_k) {
  TS_SHARED __attribute__((aligned(16))) uint16_t s_x[4096];
  const int tid = static_cast<int>(ts_thread_x());
  const int bdim = 8 * TS_WARP_SIZE;
  const int tk = static_cast<int>(ts_block_y());
  if (tk >= tokens * top_k) return;
  const int t = tk / top_k;
  const uint32_t* xp32 = reinterpret_cast<const uint32_t*>(x + static_cast<size_t>(t) * ldx);
  uint32_t* sx32 = reinterpret_cast<uint32_t*>(s_x);
  const int K2 = K >> 1;
#if !defined(__CUDACC__)
  for (int c = tid; c < K2; c += bdim) sx32[c] = ts_bit_cast<uint32_t>(q4_bf16x2_to_h2(xp32[c]));
#else
  for (int c = tid; c < K2; c += bdim) sx32[c] = xp32[c];
#endif
  ts_barrier();

  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;
  const int m = static_cast<int>(ts_block_x()) * 8 + warp;
  if (m >= moe_ffn) return;

  const int e = topk_ids[tk];
  const int N = 2 * moe_ffn;
  const int n_chunks = K >> 4;   // 16 weights (8 bytes) per chunk
  const int n_blocks = K >> 6;   // 1 E4M3 scale per 64 weights (4 chunks)
  const uint8_t* wc = w_codes + static_cast<size_t>(e) * N * (K >> 1);
  const uint8_t* ws = w_scales + static_cast<size_t>(e) * N * n_blocks;
  const float gs = w_gscales[e];
  const uint64_t* wg64 = reinterpret_cast<const uint64_t*>(wc + static_cast<size_t>(m) * (K >> 1));
  const uint64_t* wu64 = reinterpret_cast<const uint64_t*>(wc + static_cast<size_t>(moe_ffn + m) * (K >> 1));
  const uint8_t* wsg = ws + static_cast<size_t>(m) * n_blocks;
  const uint8_t* wsu = ws + static_cast<size_t>(moe_ffn + m) * n_blocks;

  float acc_g = 0.0f;
  float acc_u = 0.0f;
  for (int c = lane; c < n_chunks; c += TS_WARP_SIZE) {
    const int sb = c >> 2;
#if !defined(__CUDACC__)
    const float bsg = q4_e4m3_fast_f(wsg[sb]) * (gs * 256.0f);
    const float bsu = q4_e4m3_fast_f(wsu[sb]) * (gs * 256.0f);
#else
    const float bsg = e4m3_f(wsg[sb]) * gs;
    const float bsu = e4m3_f(wsu[sb]) * gs;
#endif
    const uint64_t pg = wg64[c];
    const uint64_t pu = wu64[c];
    const uint32_t* sx_c = sx32 + c * 8;
    float sum_g = 0.0f;
    float sum_u = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint32_t xv = sx_c[j];
      const uint32_t bg = static_cast<uint32_t>((pg >> (j * 8)) & 0xffu);
      const uint32_t bu = static_cast<uint32_t>((pu >> (j * 8)) & 0xffu);
#if !defined(__CUDACC__)
      const ts_half2_v xh2 = ts_bit_cast<ts_half2_v>(xv);
      sum_g = ts_fdot2(xh2, nf4_pair_h2(bg), sum_g);
      sum_u = ts_fdot2(xh2, nf4_pair_h2(bu), sum_u);
#else
      const float x0 = __uint_as_float(xv << 16);
      const float x1 = __uint_as_float(xv & 0xffff0000u);
      sum_g = fmaf(nf4_f(bg & 0xfu), x0, fmaf(nf4_f((bg >> 4) & 0xfu), x1, sum_g));
      sum_u = fmaf(nf4_f(bu & 0xfu), x0, fmaf(nf4_f((bu >> 4) & 0xfu), x1, sum_u));
#endif
    }
    acc_g = fmaf(bsg, sum_g, acc_g);
    acc_u = fmaf(bsu, sum_u, acc_u);
  }
  const float g = ts_warp_sum(acc_g);
  const float u = ts_warp_sum(acc_u);
  if (lane == 0) {
    act[static_cast<size_t>(tk) * moe_ffn + m] = static_cast<uint16_t>(dev::to_bf16(dev::silu(g) * u));
  }
}

// Fast vectorized NF4_g64 decode down_proj + top_k combine + shared_expert_gate (HIP + CUDA):
// 8 warps/block -> 8 output rows per block; caches up to 8192 activations (16 KB LDS, covers top_k=6 * moe_ffn=1024).
// Grid: (div_up(width, 8), tokens), Block: 8 * TS_WARP_SIZE (256).
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) moe_down_combine_nf4_g64_decode_kernel(
    const uint16_t* act, const uint8_t* w_codes, const uint8_t* w_scales, const float* w_gscales, int width,
    int moe_ffn, const int32_t* topk_ids, const float* topk_weights, const uint16_t* shared_out, int ld_shared,
    const uint16_t* shared_gate_logit, int ld_sgate, uint16_t* out, int ld_out, int tokens, int top_k) {
  TS_SHARED __attribute__((aligned(16))) uint16_t s_act[8192];
  const int tid = static_cast<int>(ts_thread_x());
  const int bdim = 8 * TS_WARP_SIZE;
  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;
  const int d = static_cast<int>(ts_block_x()) * 8 + warp;
  const int t = static_cast<int>(ts_block_y());
  if (t >= tokens) return;

  float acc = 0.0f;
  uint32_t* sa32 = reinterpret_cast<uint32_t*>(s_act);
  const int n_chunks = moe_ffn >> 4;
  const int n_blocks = moe_ffn >> 6;
  const size_t row_cbytes = static_cast<size_t>(moe_ffn >> 1);
  const size_t row_sbytes = static_cast<size_t>(n_blocks);

  if (top_k * moe_ffn <= 8192) {
    const uint32_t* ap32 = reinterpret_cast<const uint32_t*>(act + static_cast<size_t>(t) * top_k * moe_ffn);
    const int tot2 = (top_k * moe_ffn) >> 1;
#if !defined(__CUDACC__)
    for (int c = tid; c < tot2; c += bdim) sa32[c] = ts_bit_cast<uint32_t>(q4_bf16x2_to_h2(ap32[c]));
#else
    for (int c = tid; c < tot2; c += bdim) sa32[c] = ap32[c];
#endif
    ts_barrier();
    if (d < width) {
      float lane_acc = 0.0f;
      for (int k = 0; k < top_k; ++k) {
        const int tk = t * top_k + k;
        const int e = topk_ids[tk];
#if !defined(__CUDACC__)
        const float w_tok = topk_weights[tk] * w_gscales[e] * 256.0f;
#else
        const float w_tok = topk_weights[tk] * w_gscales[e];
#endif
        const size_t row_idx = static_cast<size_t>(e) * width + d;
        const uint64_t* wc64 = reinterpret_cast<const uint64_t*>(w_codes + row_idx * row_cbytes);
        const uint8_t* ws = w_scales + row_idx * row_sbytes;
        const uint32_t* sa_k = sa32 + k * (moe_ffn >> 1);
        for (int c = lane; c < n_chunks; c += TS_WARP_SIZE) {
#if !defined(__CUDACC__)
          const float bs = q4_e4m3_fast_f(ws[c >> 2]) * w_tok;
#else
          const float bs = e4m3_f(ws[c >> 2]) * w_tok;
#endif
          const uint64_t packed = wc64[c];
          const uint32_t* xp32 = sa_k + c * 8;
          float bsum = 0.0f;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const uint32_t byte = static_cast<uint32_t>((packed >> (j * 8)) & 0xffu);
            const uint32_t xv = xp32[j];
#if !defined(__CUDACC__)
            bsum = ts_fdot2(ts_bit_cast<ts_half2_v>(xv), nf4_pair_h2(byte), bsum);
#else
            const float x0 = __uint_as_float(xv << 16);
            const float x1 = __uint_as_float(xv & 0xffff0000u);
            bsum = fmaf(nf4_f(byte & 0xfu), x0, fmaf(nf4_f((byte >> 4) & 0xfu), x1, bsum));
#endif
          }
          lane_acc = fmaf(bs, bsum, lane_acc);
        }
      }
      acc = ts_warp_sum(lane_acc);
    }
  } else {
    const int M2 = moe_ffn >> 1;
    for (int k = 0; k < top_k; ++k) {
      const int tk = t * top_k + k;
      const uint32_t* ap32 = reinterpret_cast<const uint32_t*>(act + static_cast<size_t>(tk) * moe_ffn);
      for (int c = tid; c < M2; c += bdim) sa32[c] = ap32[c];
      ts_barrier();
      if (d < width) {
        const int e = topk_ids[tk];
        const size_t row_idx = static_cast<size_t>(e) * width + d;
        const float val = expert_row_dot_nf4_g64(w_codes + row_idx * row_cbytes, w_scales + row_idx * row_sbytes,
                                                 w_gscales[e], s_act, moe_ffn, lane);
        if (lane == 0) acc = fmaf(topk_weights[tk], val, acc);
      }
      ts_barrier();
    }
  }

  if (d < width && lane == 0) {
    if (shared_out) {
      const float sg = shared_gate_logit ? sigmoid_f(load_bf16(shared_gate_logit[static_cast<size_t>(t) * ld_sgate])) : 1.0f;
      acc = fmaf(sg, load_bf16(shared_out[static_cast<size_t>(t) * ld_shared + d]), acc);
    }
    out[static_cast<size_t>(t) * ld_out + d] = static_cast<uint16_t>(dev::to_bf16(acc));
  }
}

#if defined(TS_DEVICE_HIP)
// Implemented in fp8.hip alongside the shared down projection.
Status prepare_verify_router_gate(backend::Stream& s, const Fp8Args& a, const uint16_t* logits, int ld,
                                  int32_t* ids, float* weights, bool norm, int32_t* offsets, int32_t* slots);
Status prepare_router_gate(backend::Stream& s, const Fp8Args& a, const uint16_t* logits, int32_t* ids,
                           float* weights, bool norm, const uint16_t* input, uint16_t* planes, bool& launched);
#endif
}  // namespace moe_detail

#if defined(TS_DEVICE_HIP)
Status try_moe_verify_router_gate(backend::Stream& s, const Fp8Args& down, const uint16_t* logits, int ld_logits,
                                  int32_t* ids, float* weights, bool norm, const uint16_t* x, int ldx,
                                  const MoeExpertsDesc& gate, uint16_t* act, MoeScratch& scratch, bool& launched) {
  launched = false;
  if (std::strcmp(device_arch(s), "gfx1151") != 0 || down.tokens != 4 || !fp8_router_down_tokens(4, device_arch(s)) ||
      !scratch.expert_offsets || !scratch.expert_tks || !ids || !weights || !logits || ld_logits < 257 ||
      !x || !act || gate.format != MoeExpertFormat::kNVFP4 || gate.k != 2048 || gate.n != 1024 ||
      gate.num_experts != 256 || !gate.data || !gate.scales || !gate.global_scales || ldx < 2048 || (ldx & 7) ||
      ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(gate.data)) & 15u) ||
      (reinterpret_cast<uintptr_t>(gate.scales) & 1u) || down.w.format != MatrixFormat::kFP8 ||
      down.w.n != 2048 || down.w.k != 512 || down.glu || down.residual || !down.x || !down.y || down.ldy < 2048 ||
      down.y_type != kernels::dense::DType::kBF16)
    return Status::ok();

  scratch.smallb_packed = false;
  TS_RETURN_IF_ERROR(moe_detail::prepare_verify_router_gate(s, down, logits, ld_logits, ids, weights, norm,
                                                            scratch.expert_offsets, scratch.expert_tks));
  constexpr int tiles = 4;
  TS_RETURN_IF_ERROR(TS_LAUNCH((moe_detail::moe_gate_up_silu_smallb_rocm_kernel<tiles>),
                               dim3(tiles, 32, 64 / tiles), dim3(128), 0, s, x, ldx,
                               static_cast<const uint8_t*>(gate.data), static_cast<const uint8_t*>(gate.scales),
                               gate.global_scales, 512, 2048, 8, scratch.expert_offsets, scratch.expert_tks, act));
  scratch.smallb_packed = true;
  launched = true;
  return Status::ok();
}

Status try_moe_router_gate(backend::Stream& s, const Fp8Args& down, const uint16_t* logits, int ld_logits,
                           int32_t* ids, float* weights, bool norm, const uint16_t* x, const MoeExpertsDesc& gate,
                           uint16_t* act, uint16_t* planes, bool& launched) {
  launched = false;
  if (down.tokens != 1 || down.glu || down.residual ||
      down.w.format != MatrixFormat::kFP8 || down.w.n != 2048 || down.w.k != 512 ||
      down.y_type != kernels::dense::DType::kBF16 || !logits || ld_logits < 256 || !ids || !weights ||
      gate.format != MoeExpertFormat::kNVFP4 || gate.num_experts != 256 || gate.n != 1024 || gate.k != 2048 ||
      !down.w.data || !down.x || !down.y || !gate.data || !gate.scales || !gate.global_scales ||
      !x || !act || !planes || (reinterpret_cast<uintptr_t>(down.w.data) & 15u) ||
      ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(planes) |
        reinterpret_cast<uintptr_t>(gate.data)) & 15u) || (reinterpret_cast<uintptr_t>(gate.scales) & 7u) ||
      std::strcmp(device_arch(s), "gfx1151") != 0)
    return Status::ok();

  // Validate both launches before either can write. The shared gate logit may follow the 256 router logits.
  struct Range {
    const void* data;
    size_t bytes;
  };
  const Range inputs[] = {
      {x, 2048 * sizeof(uint16_t)}, {logits, static_cast<size_t>(ld_logits) * sizeof(uint16_t)},
      {down.x, 512 * sizeof(uint16_t)}, {down.w.data, 2048 * 512},
      {down.w.scales, down.w.scales ? 2048 * sizeof(float) : 0},
      {gate.data, 256 * 1024 * (2048 / 2)}, {gate.scales, 256 * 1024 * (2048 / 16)},
      {gate.global_scales, 256 * sizeof(float)}};
  const Range outputs[] = {
      {planes, 2048 * sizeof(uint16_t)}, {act, 8 * 512 * sizeof(uint16_t)}, {down.y, 2048 * sizeof(uint16_t)},
      {ids, 8 * sizeof(int32_t)}, {weights, 8 * sizeof(float)}};
  auto overlap = [](Range a, Range b) {
    const auto x0 = reinterpret_cast<uintptr_t>(a.data), x1 = reinterpret_cast<uintptr_t>(b.data);
    return x0 <= x1 ? x1 - x0 < a.bytes : x0 - x1 < b.bytes;
  };
  for (const auto& dst : outputs) {
    for (const auto& src : inputs)
      if (src.bytes && overlap(dst, src)) return Status::ok();
    for (const auto& other : outputs)
      if (&other != &dst && overlap(dst, other)) return Status::ok();
  }

  TS_RETURN_IF_ERROR(moe_detail::prepare_router_gate(s, down, logits, ids, weights, norm, x, planes, launched));
  if (!launched) return Status::ok();
  return TS_LAUNCH((moe_detail::moe_gate_up_silu_nvfp4_subwave_rocm_kernel<true, true>), dim3(32, 8),
                   dim3(256), 0, s, planes, 2048, static_cast<const uint8_t*>(gate.data),
                   static_cast<const uint8_t*>(gate.scales), gate.global_scales, 512, 2048, ids, act, 1, 8);
}
#endif

Status moe_topk(backend::Stream& stream, const uint16_t* router_logits, int ld_logits, int32_t* topk_ids,
                      float* topk_weights, int tokens, int num_experts, int top_k, bool norm_topk_prob) {
  if (tokens <= 0 || num_experts <= 0 || top_k <= 0) return Status::ok();
  if (num_experts > 512 || top_k > 16)
    return unimplemented("moe_topk: num_experts=%d top_k=%d exceeds limits (512, 16)", num_experts, top_k);
  if (num_experts <= 256) {
#if defined(TS_DEVICE_CUDA)
    if (tokens == 1 && num_experts == 256 && top_k == 8) {
      return TS_LAUNCH((moe_detail::moe_topk_256_cuda_kernel<true>), dim3(static_cast<unsigned>(tokens)),
                       dim3(256), 0, stream,
                       router_logits, ld_logits, topk_ids, topk_weights, tokens, num_experts, top_k,
                       norm_topk_prob ? 1 : 0);
    }
    return TS_LAUNCH((moe_detail::moe_topk_256_cuda_kernel<false>), dim3(static_cast<unsigned>(tokens)),
                     dim3(256), 0, stream,
                     router_logits, ld_logits, topk_ids, topk_weights, tokens, num_experts, top_k,
                     norm_topk_prob ? 1 : 0);
#else
    return TS_LAUNCH(moe_detail::moe_topk_warp_kernel, dim3(static_cast<unsigned>(tokens)), dim3(TS_WARP_SIZE), 0,
                     stream, router_logits, ld_logits, topk_ids, topk_weights, tokens, num_experts, top_k,
                     norm_topk_prob ? 1 : 0);
#endif
  }
  return TS_LAUNCH(moe_detail::moe_topk_kernel, dim3(static_cast<unsigned>(tokens)), dim3(256), 0, stream,
                   router_logits, ld_logits, topk_ids, topk_weights, tokens, num_experts, top_k,
                   norm_topk_prob ? 1 : 0);
}

Status moe_gate_up_silu(backend::Stream& stream, const uint16_t* x, int ldx, const MoeExpertsDesc& w_gate_up,
                              const int32_t* topk_ids, uint16_t* act, int tokens, int top_k,
                              const MoeScratch* scratch) {
  if (tokens <= 0 || top_k <= 0) return Status::ok();
  if (w_gate_up.format == MoeExpertFormat::kOctane) {
    return octane_moe_gate_up_silu(stream, x, ldx, w_gate_up, topk_ids, act, tokens, top_k);
  }
  const int moe_ffn = w_gate_up.n / 2;
  if (w_gate_up.format == MoeExpertFormat::kNVFP4) {
    if (tokens > 16 && scratch && scratch->expert_offsets && scratch->expert_tks && w_gate_up.num_experts <= 512 &&
        (w_gate_up.k % 32) == 0) {
      TS_RETURN_IF_ERROR(TS_LAUNCH(moe_detail::moe_group_tokens_kernel, dim3(1), dim3(256), 0, stream, topk_ids,
                                   tokens * top_k, w_gate_up.num_experts, scratch->expert_offsets,
                                   scratch->expert_tks));
      const unsigned bx = static_cast<unsigned>(backend::div_up(moe_ffn, 64));
#if defined(TS_DEVICE_CUDA) && defined(TS_CUDA_HAVE_SM120A)
      const bool fp4_aligned =
          ((reinterpret_cast<uintptr_t>(x) | (static_cast<uintptr_t>(ldx) * 2u) |
            reinterpret_cast<uintptr_t>(w_gate_up.data)) &
           15u) == 0u &&
          (reinterpret_cast<uintptr_t>(w_gate_up.scales) & 7u) == 0u;
      if ((w_gate_up.k % 128) == 0 && fp4_aligned && moe_detail::is_sm120_device()) {
        const size_t fp4_bytes =
            (static_cast<size_t>(tokens) * static_cast<size_t>(w_gate_up.k >> 1) + 255u) & ~size_t(255);
        const size_t sc_bytes = static_cast<size_t>(tokens) * static_cast<size_t>(w_gate_up.k >> 4);
        uint8_t* act_scratch = moe_detail::get_q4_fp4_act_scratch();
        if (act_scratch && fp4_bytes + sc_bytes <= moe_detail::Q4Fp4ActScratch::kCapBytes) {
          uint8_t* x_fp4 = act_scratch;
          uint8_t* x_sc = act_scratch + fp4_bytes;
          const size_t q_blocks = static_cast<size_t>(tokens) * static_cast<size_t>(w_gate_up.k >> 4);
          TS_RETURN_IF_ERROR(TS_LAUNCH(moe_detail::q4_quant_bf16_to_nvfp4_kernel,
                                       dim3(static_cast<unsigned>(backend::div_up<size_t>(q_blocks, 256u))), dim3(256),
                                       0, stream, x, ldx, tokens, w_gate_up.k, x_fp4, x_sc));
          const unsigned bx_fp4 = static_cast<unsigned>(backend::div_up(moe_ffn, 64));
          const int avg_tok_per_expert = (tokens * top_k) / w_gate_up.num_experts;
          if (avg_tok_per_expert >= 64) {
            const int m_splits = (avg_tok_per_expert >= 96) ? 2 : 1;
            return TS_LAUNCH((moe_detail::moe_gate_up_silu_grouped_fp4mma_kernel<128>),
                             dim3(bx_fp4, static_cast<unsigned>(w_gate_up.num_experts * m_splits)), dim3(256), 0,
                             stream, x_fp4, x_sc, static_cast<const uint8_t*>(w_gate_up.data),
                             static_cast<const uint8_t*>(w_gate_up.scales), w_gate_up.global_scales, moe_ffn,
                             w_gate_up.k, top_k, m_splits, scratch->expert_offsets, scratch->expert_tks, act);
          }
          return TS_LAUNCH((moe_detail::moe_gate_up_silu_grouped_fp4mma_kernel<64>),
                           dim3(bx_fp4, static_cast<unsigned>(w_gate_up.num_experts)), dim3(256), 0, stream, x_fp4,
                           x_sc, static_cast<const uint8_t*>(w_gate_up.data),
                           static_cast<const uint8_t*>(w_gate_up.scales), w_gate_up.global_scales, moe_ffn, w_gate_up.k,
                           top_k, 1, scratch->expert_offsets, scratch->expert_tks, act);
        }
      }
#endif
#if defined(TS_DEVICE_HIP)
      constexpr unsigned gate_split = 16;
      if (tokens >= 2048 && (reinterpret_cast<uintptr_t>(x) & 15u) == 0 &&
          ldx >= w_gate_up.k && (ldx & 7) == 0 && w_gate_up.k == 2048 && moe_ffn == 512 && top_k == 8 &&
          w_gate_up.num_experts == 256 &&
          (std::strcmp(device_arch(stream), "gfx1201") == 0 || std::strcmp(device_arch(stream), "gfx1151") == 0)) {
        if (tokens == 4096 && w_gate_up.n == 1024 && !(reinterpret_cast<uintptr_t>(w_gate_up.data) & 7u) &&
            std::strcmp(device_arch(stream), "gfx1151") == 0) {
          if (scratch->down_accum) {
            auto* plan = scratch->down_accum;
            TS_RETURN_IF_ERROR(TS_LAUNCH(moe_detail::gate_plan_4096, dim3(1), dim3(256), 0, stream,
                                         scratch->expert_offsets, plan));
            return TS_LAUNCH((moe_detail::moe_gate_up_silu_grouped_wmma_nvfp4_kernel<false, true, true, true>),
                             dim3(bx, 512), dim3(256), 0, stream, x, ldx,
                             static_cast<const uint8_t*>(w_gate_up.data),
                             static_cast<const uint8_t*>(w_gate_up.scales), w_gate_up.global_scales,
                             moe_ffn, w_gate_up.k, top_k, plan, scratch->expert_tks, act);
          }
          return TS_LAUNCH((moe_detail::moe_gate_up_silu_grouped_wmma_nvfp4_kernel<false, true, true>),
                           dim3(bx, static_cast<unsigned>(w_gate_up.num_experts), gate_split), dim3(256), 0, stream, x, ldx,
                           static_cast<const uint8_t*>(w_gate_up.data), static_cast<const uint8_t*>(w_gate_up.scales),
                           w_gate_up.global_scales, moe_ffn, w_gate_up.k, top_k, scratch->expert_offsets,
                           scratch->expert_tks, act);
        }
        return TS_LAUNCH((moe_detail::moe_gate_up_silu_grouped_wmma_nvfp4_kernel<false, true>),
                         dim3(bx, static_cast<unsigned>(w_gate_up.num_experts), gate_split), dim3(128), 0, stream, x, ldx,
                         static_cast<const uint8_t*>(w_gate_up.data), static_cast<const uint8_t*>(w_gate_up.scales),
                         w_gate_up.global_scales, moe_ffn, w_gate_up.k, top_k, scratch->expert_offsets,
                         scratch->expert_tks, act);
      }
#endif
      return TS_LAUNCH((moe_detail::moe_gate_up_silu_grouped_wmma_nvfp4_kernel<false>),
                       dim3(bx, static_cast<unsigned>(w_gate_up.num_experts)), dim3(128), 0, stream, x, ldx,
                       static_cast<const uint8_t*>(w_gate_up.data), static_cast<const uint8_t*>(w_gate_up.scales),
                       w_gate_up.global_scales, moe_ffn, w_gate_up.k, top_k, scratch->expert_offsets,
                       scratch->expert_tks, act);
    }
#if !defined(__CUDACC__)
    if (scratch) scratch->smallb_packed = false;
    if (tokens >= 2 && tokens <= 16 && scratch && scratch->expert_offsets && scratch->expert_tks &&
        w_gate_up.num_experts <= 512 && tokens * top_k < 256 && tokens * top_k <= w_gate_up.num_experts &&
        w_gate_up.k <= 2048 && (w_gate_up.k & 31) == 0 && (ldx & 7) == 0 &&
        ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w_gate_up.data)) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(w_gate_up.scales) & 1u) == 0u) {
      if (tokens * top_k <= 64) {
        TS_RETURN_IF_ERROR(TS_LAUNCH((moe_detail::moe_pack_smallb_warp_kernel<false>), dim3(1), dim3(TS_WARP_SIZE), 0,
                                     stream, topk_ids, tokens * top_k, w_gate_up.num_experts, scratch->expert_offsets,
                                     scratch->expert_tks));
      } else {
        TS_RETURN_IF_ERROR(TS_LAUNCH(moe_detail::moe_pack_smallb_rocm_kernel, dim3(1), dim3(256), 0, stream, topk_ids,
                                     tokens * top_k, w_gate_up.num_experts, scratch->expert_offsets,
                                     scratch->expert_tks));
      }
      scratch->smallb_packed = true;
      const unsigned bx = static_cast<unsigned>(backend::div_up(moe_ffn, 8));
      const unsigned by = static_cast<unsigned>(tokens * top_k);
      return TS_LAUNCH((moe_detail::moe_gate_up_silu_smallb_rocm_kernel<>), dim3(bx, by), dim3(128), 0, stream, x, ldx,
                       static_cast<const uint8_t*>(w_gate_up.data), static_cast<const uint8_t*>(w_gate_up.scales),
                       w_gate_up.global_scales, moe_ffn, w_gate_up.k, top_k, scratch->expert_offsets,
                       scratch->expert_tks, act);
    }
    if (w_gate_up.k <= 4096 && (w_gate_up.k & 31) == 0 && (ldx & 7) == 0 &&
        ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w_gate_up.data)) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(w_gate_up.scales) & 1u) == 0u) {
      const unsigned bx = static_cast<unsigned>(backend::div_up(moe_ffn, 16));
      const unsigned by = static_cast<unsigned>(tokens * top_k);
#if defined(TS_DEVICE_HIP)
      if (tokens == 1 && top_k == 8 && moe_ffn == 512 && w_gate_up.k == 2048 && ldx >= 2048 &&
          w_gate_up.num_experts == 256 && std::strcmp(device_arch(stream), "gfx1201") == 0) {
        return TS_LAUNCH(moe_detail::moe_gate_up_silu_nvfp4_t1_rocm_kernel, dim3(bx, by), dim3(256), 0, stream, x,
                         static_cast<const uint8_t*>(w_gate_up.data), static_cast<const uint8_t*>(w_gate_up.scales),
                         w_gate_up.global_scales, topk_ids, act);
      }
      if (tokens == 1 && top_k == 8 && moe_ffn == 512 && w_gate_up.k == 2048 &&
          w_gate_up.n == 1024 && w_gate_up.num_experts == 256 && ldx >= 2048 && act != x &&
          (reinterpret_cast<uintptr_t>(w_gate_up.scales) & 7u) == 0 && std::strcmp(device_arch(stream), "gfx1151") == 0) {
        return TS_LAUNCH((moe_detail::moe_gate_up_silu_nvfp4_subwave_rocm_kernel<true>), dim3(bx, by), dim3(256), 0,
                         stream, x, ldx, static_cast<const uint8_t*>(w_gate_up.data),
                         static_cast<const uint8_t*>(w_gate_up.scales), w_gate_up.global_scales, moe_ffn, w_gate_up.k,
                         topk_ids, act, tokens, top_k);
      }
#endif
      return TS_LAUNCH((moe_detail::moe_gate_up_silu_nvfp4_subwave_rocm_kernel<false>), dim3(bx, by), dim3(256), 0,
                       stream, x, ldx, static_cast<const uint8_t*>(w_gate_up.data),
                       static_cast<const uint8_t*>(w_gate_up.scales), w_gate_up.global_scales, moe_ffn, w_gate_up.k,
                       topk_ids, act, tokens, top_k);
    }
#endif
    if (w_gate_up.k <= 4096) {
#if defined(TS_DEVICE_CUDA) && defined(TS_CUDA_HAVE_SM120A)
      if (scratch) scratch->smallb_packed = false;
      if (tokens >= 2 && tokens <= 16 && scratch && scratch->expert_offsets && scratch->expert_tks &&
          w_gate_up.num_experts <= 512 && tokens * top_k < 256 && tokens * top_k <= w_gate_up.num_experts &&
          w_gate_up.k <= 2048 && (w_gate_up.k & 31) == 0 && (ldx & 7) == 0 &&
          ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w_gate_up.data)) & 15u) == 0u &&
          (reinterpret_cast<uintptr_t>(w_gate_up.scales) & 1u) == 0u && moe_detail::is_sm120_device()) {
        if (tokens == 3 && top_k == 8 && w_gate_up.num_experts == 256) {
          TS_RETURN_IF_ERROR(TS_LAUNCH((moe_detail::moe_pack_smallb_warp_kernel<true>), dim3(1), dim3(TS_WARP_SIZE), 0,
                                       stream, topk_ids, tokens * top_k, w_gate_up.num_experts, scratch->expert_offsets,
                                       scratch->expert_tks));
        } else if (tokens * top_k <= 64) {
          TS_RETURN_IF_ERROR(TS_LAUNCH((moe_detail::moe_pack_smallb_warp_kernel<false>), dim3(1), dim3(TS_WARP_SIZE), 0,
                                       stream, topk_ids, tokens * top_k, w_gate_up.num_experts, scratch->expert_offsets,
                                       scratch->expert_tks));
        } else {
          TS_RETURN_IF_ERROR(TS_LAUNCH(moe_detail::moe_pack_smallb_cuda_kernel, dim3(1), dim3(256), 0, stream,
                                       topk_ids, tokens * top_k, w_gate_up.num_experts, scratch->expert_offsets,
                                       scratch->expert_tks));
        }
        scratch->smallb_packed = true;
        const unsigned bx = static_cast<unsigned>(backend::div_up(moe_ffn, 4));
        const unsigned by = static_cast<unsigned>(tokens * top_k);
        if (tokens == 3 && top_k == 8 && w_gate_up.num_experts == 256 && moe_ffn == 512 &&
            w_gate_up.k == 2048) {
          return TS_LAUNCH((moe_detail::moe_gate_up_silu_smallb_cuda_kernel<true>), dim3(bx, by), dim3(128), 0, stream,
                           x, ldx, static_cast<const uint8_t*>(w_gate_up.data),
                           static_cast<const uint8_t*>(w_gate_up.scales), w_gate_up.global_scales, moe_ffn, w_gate_up.k, top_k,
                           scratch->expert_offsets, scratch->expert_tks, act);
        }
        return TS_LAUNCH((moe_detail::moe_gate_up_silu_smallb_cuda_kernel<false>), dim3(bx, by), dim3(128), 0, stream,
                         x, ldx, static_cast<const uint8_t*>(w_gate_up.data),
                         static_cast<const uint8_t*>(w_gate_up.scales), w_gate_up.global_scales, moe_ffn, w_gate_up.k, top_k,
                         scratch->expert_offsets, scratch->expert_tks, act);
      }
      if ((w_gate_up.k & 15) == 0 && (ldx & 7) == 0 && (reinterpret_cast<uintptr_t>(x) & 15u) == 0u &&
          (reinterpret_cast<uintptr_t>(w_gate_up.data) & 7u) == 0u && moe_detail::is_sm120_device()) {
        const unsigned bx = static_cast<unsigned>(backend::div_up(moe_ffn, 4));
        const unsigned by = static_cast<unsigned>(tokens * top_k);
        if (tokens == 1 && top_k == 8 && w_gate_up.k == 2048 && moe_ffn == 512) {
          if (!(reinterpret_cast<uintptr_t>(w_gate_up.data) & 15u) &&
              !(reinterpret_cast<uintptr_t>(w_gate_up.scales) & 1u)) {
            return TS_LAUNCH((moe_detail::moe_gate_up_silu_nvfp4_decode_cuda_kernel<8, true>), dim3(64, by),
                             dim3(256), 0, stream, x, ldx, static_cast<const uint8_t*>(w_gate_up.data),
                             static_cast<const uint8_t*>(w_gate_up.scales), w_gate_up.global_scales, moe_ffn,
                             w_gate_up.k, topk_ids, act, tokens, top_k);
          }
          return TS_LAUNCH((moe_detail::moe_gate_up_silu_nvfp4_decode_cuda_kernel<8>), dim3(64, by), dim3(256), 0, stream,
                           x, ldx, static_cast<const uint8_t*>(w_gate_up.data),
                           static_cast<const uint8_t*>(w_gate_up.scales), w_gate_up.global_scales, moe_ffn, w_gate_up.k,
                           topk_ids, act, tokens, top_k);
        }
        return TS_LAUNCH((moe_detail::moe_gate_up_silu_nvfp4_decode_cuda_kernel<4>), dim3(bx, by), dim3(128), 0, stream,
                         x, ldx, static_cast<const uint8_t*>(w_gate_up.data),
                         static_cast<const uint8_t*>(w_gate_up.scales), w_gate_up.global_scales, moe_ffn, w_gate_up.k,
                         topk_ids, act, tokens, top_k);
      }
#endif
      const unsigned bx = static_cast<unsigned>(backend::div_up(moe_ffn, 8));
      const unsigned by = static_cast<unsigned>(tokens * top_k);
      const unsigned bdim = static_cast<unsigned>(8 * TS_WARP_SIZE);
      return TS_LAUNCH(moe_detail::moe_gate_up_silu_nvfp4_decode_kernel, dim3(bx, by), dim3(bdim), 0, stream, x, ldx,
                       static_cast<const uint8_t*>(w_gate_up.data), static_cast<const uint8_t*>(w_gate_up.scales),
                       w_gate_up.global_scales, moe_ffn, w_gate_up.k, topk_ids, act, tokens, top_k);
    }
  }
  if (w_gate_up.format == MoeExpertFormat::kNF4_G64) {
    if (tokens > 16 && scratch && scratch->expert_offsets && scratch->expert_tks && w_gate_up.num_experts <= 512 &&
        (w_gate_up.k % 64) == 0) {
      TS_RETURN_IF_ERROR(TS_LAUNCH(moe_detail::moe_group_tokens_kernel, dim3(1), dim3(256), 0, stream, topk_ids,
                                   tokens * top_k, w_gate_up.num_experts, scratch->expert_offsets,
                                   scratch->expert_tks));
      const unsigned bx = static_cast<unsigned>(backend::div_up(moe_ffn, 64));
      return TS_LAUNCH((moe_detail::moe_gate_up_silu_grouped_wmma_nvfp4_kernel<true>),
                       dim3(bx, static_cast<unsigned>(w_gate_up.num_experts)), dim3(128), 0, stream, x, ldx,
                       static_cast<const uint8_t*>(w_gate_up.data), static_cast<const uint8_t*>(w_gate_up.scales),
                       w_gate_up.global_scales, moe_ffn, w_gate_up.k, top_k, scratch->expert_offsets,
                       scratch->expert_tks, act);
    }
    if (w_gate_up.k <= 4096 && (w_gate_up.k % 64) == 0 && (ldx & 1) == 0) {
      const unsigned bx = static_cast<unsigned>(backend::div_up(moe_ffn, 8));
      const unsigned by = static_cast<unsigned>(tokens * top_k);
      const unsigned bdim = static_cast<unsigned>(8 * TS_WARP_SIZE);
      return TS_LAUNCH(moe_detail::moe_gate_up_silu_nf4_g64_decode_kernel, dim3(bx, by), dim3(bdim), 0, stream, x, ldx,
                       static_cast<const uint8_t*>(w_gate_up.data), static_cast<const uint8_t*>(w_gate_up.scales),
                       w_gate_up.global_scales, moe_ffn, w_gate_up.k, topk_ids, act, tokens, top_k);
    }
  }
  const unsigned bx = static_cast<unsigned>(backend::div_up(moe_ffn, 4));
  const unsigned by = static_cast<unsigned>(tokens * top_k);
  const unsigned bdim = static_cast<unsigned>(4 * TS_WARP_SIZE);
  return TS_LAUNCH(moe_detail::moe_gate_up_silu_kernel, dim3(bx, by), dim3(bdim), 0, stream, x, ldx, w_gate_up.data,
                   w_gate_up.scales, w_gate_up.global_scales, static_cast<int>(w_gate_up.format), moe_ffn, w_gate_up.k,
                   topk_ids, act, tokens, top_k);
}

Status moe_down_combine(backend::Stream& stream, const uint16_t* act, const MoeExpertsDesc& w_down,
                              const int32_t* topk_ids, const float* topk_weights, const uint16_t* shared_out,
                              int ld_shared, const uint16_t* shared_gate_logit, int ld_sgate, uint16_t* out,
                              int ld_out, int tokens, int top_k, const MoeScratch* scratch
#if defined(TWOSTROKE_HAVE_CUDA)
                              , bool* deferred_finalize, const float* cleared_accum
#endif
                              ) {
#if defined(TWOSTROKE_HAVE_CUDA)
  if (deferred_finalize) *deferred_finalize = false;
#endif
  if (tokens <= 0 || top_k <= 0) return Status::ok();
  if (w_down.format == MoeExpertFormat::kOctane) {
    return octane_moe_down_combine(stream, act, w_down, topk_ids, topk_weights, shared_out, ld_shared,
                                   shared_gate_logit, ld_sgate, out, ld_out, tokens, top_k);
  }
  if (w_down.format == MoeExpertFormat::kNVFP4) {
    if (tokens > 16 && scratch && scratch->expert_offsets && scratch->expert_tks && scratch->down_accum &&
        w_down.num_experts <= 512 && (w_down.k % 32) == 0) {
      const int total_f = tokens * w_down.n;
      TS_RETURN_IF_ERROR(TS_LAUNCH(moe_detail::moe_zero_f32_kernel,
                                   dim3(static_cast<unsigned>(backend::div_up(total_f, 256))), dim3(256), 0, stream,
                                   scratch->down_accum, total_f));
      const unsigned bx = static_cast<unsigned>(backend::div_up(w_down.n, 64));
      bool ran_fp4mma = false;
#if defined(TS_DEVICE_CUDA) && defined(TS_CUDA_HAVE_SM120A)
      const bool fp4_aligned =
          ((reinterpret_cast<uintptr_t>(act) | reinterpret_cast<uintptr_t>(w_down.data)) & 15u) == 0u &&
          (reinterpret_cast<uintptr_t>(w_down.scales) & 7u) == 0u;
      if ((w_down.k % 128) == 0 && fp4_aligned && moe_detail::is_sm120_device()) {
        const int act_rows = tokens * top_k;
        const size_t fp4_bytes =
            (static_cast<size_t>(act_rows) * static_cast<size_t>(w_down.k >> 1) + 255u) & ~size_t(255);
        const size_t sc_bytes = static_cast<size_t>(act_rows) * static_cast<size_t>(w_down.k >> 4);
        uint8_t* act_scratch = moe_detail::get_q4_fp4_act_scratch();
        if (act_scratch && fp4_bytes + sc_bytes <= moe_detail::Q4Fp4ActScratch::kCapBytes) {
          uint8_t* act_fp4 = act_scratch;
          uint8_t* act_sc = act_scratch + fp4_bytes;
          const size_t q_blocks = static_cast<size_t>(act_rows) * static_cast<size_t>(w_down.k >> 4);
          TS_RETURN_IF_ERROR(TS_LAUNCH(moe_detail::q4_quant_bf16_to_nvfp4_kernel,
                                       dim3(static_cast<unsigned>(backend::div_up<size_t>(q_blocks, 256u))), dim3(256),
                                       0, stream, act, w_down.k, act_rows, w_down.k, act_fp4, act_sc));
          const unsigned bx_fp4 = static_cast<unsigned>(backend::div_up(w_down.n, 128));
          const int avg_tok_per_expert = (tokens * top_k) / w_down.num_experts;
          if (avg_tok_per_expert >= 64) {
            const int m_splits = (avg_tok_per_expert >= 96) ? 2 : 1;
            TS_RETURN_IF_ERROR(TS_LAUNCH((moe_detail::moe_down_grouped_fp4mma_kernel<128>),
                                         dim3(bx_fp4, static_cast<unsigned>(w_down.num_experts * m_splits)), dim3(256),
                                         0, stream, act_fp4, act_sc, static_cast<const uint8_t*>(w_down.data),
                                         static_cast<const uint8_t*>(w_down.scales), w_down.global_scales, w_down.n,
                                         w_down.k, top_k, m_splits, topk_weights, scratch->expert_offsets,
                                         scratch->expert_tks, scratch->down_accum));
          } else {
            TS_RETURN_IF_ERROR(TS_LAUNCH((moe_detail::moe_down_grouped_fp4mma_kernel<64>),
                                         dim3(bx_fp4, static_cast<unsigned>(w_down.num_experts)), dim3(256), 0, stream,
                                         act_fp4, act_sc, static_cast<const uint8_t*>(w_down.data),
                                         static_cast<const uint8_t*>(w_down.scales), w_down.global_scales, w_down.n,
                                         w_down.k, top_k, 1, topk_weights, scratch->expert_offsets, scratch->expert_tks,
                                         scratch->down_accum));
          }
          ran_fp4mma = true;
        }
      }
#endif
      if (!ran_fp4mma) {
#if defined(TS_DEVICE_HIP)
        constexpr unsigned down_split = 16;
        if (tokens >= 2048 && (reinterpret_cast<uintptr_t>(act) & 15u) == 0 &&
            w_down.n == 2048 && w_down.k == 512 && top_k == 8 &&
            w_down.num_experts == 256 &&
            (std::strcmp(device_arch(stream), "gfx1201") == 0 || std::strcmp(device_arch(stream), "gfx1151") == 0)) {
          // An in-place shared residual must survive until finalize. Also allow
          // callers to recycle activation or routing storage for the result.
          const auto separate = [out](const void* src, size_t bytes) {
            const auto a = reinterpret_cast<uintptr_t>(out), b = reinterpret_cast<uintptr_t>(src);
            return !src || (a < b ? b - a >= 1536 * sizeof(uint16_t) : a - b >= bytes);
          };
          if (tokens == 4096 && out && ld_out >= 2048 && std::strcmp(device_arch(stream), "gfx1151") == 0 &&
              separate(act, 32768 * 512 * sizeof(uint16_t)) && separate(topk_weights, 32768 * sizeof(float)) &&
              separate(topk_ids, 32768 * sizeof(int32_t)) && separate(scratch->expert_offsets, 257 * sizeof(int32_t)) &&
              separate(scratch->expert_tks, 32768 * sizeof(int32_t)) &&
              separate(scratch->down_accum, 4096 * 2048 * sizeof(float)) &&
              separate(w_down.data, 256 * 2048 * 256) && separate(w_down.scales, 256 * 2048 * 32) &&
              separate(w_down.global_scales, 256 * sizeof(float)) &&
              (!shared_out || (ld_shared >= 2048 && separate(shared_out, size_t(4096) * ld_shared * sizeof(uint16_t)))) &&
              (!shared_gate_logit || (ld_sgate > 0 && separate(shared_gate_logit, size_t(4096) * ld_sgate * sizeof(uint16_t))))) {
            TS_RETURN_IF_ERROR(TS_LAUNCH(moe_detail::down_plan_4096, dim3(1), dim3(256), 0, stream,
                                         scratch->expert_offsets, out));
            TS_RETURN_IF_ERROR(TS_LAUNCH((moe_detail::moe_down_grouped_wmma_nvfp4_kernel<false, true, true>),
                                         dim3(bx, 768), dim3(128), 0, stream, act,
                                         static_cast<const uint8_t*>(w_down.data),
                                         static_cast<const uint8_t*>(w_down.scales), w_down.global_scales, w_down.n,
                                         w_down.k, top_k, topk_weights, out, scratch->expert_tks,
                                         scratch->down_accum));
          } else {
            TS_RETURN_IF_ERROR(TS_LAUNCH((moe_detail::moe_down_grouped_wmma_nvfp4_kernel<false, true>),
                                         dim3(bx, static_cast<unsigned>(w_down.num_experts), down_split), dim3(128), 0, stream, act,
                                         static_cast<const uint8_t*>(w_down.data),
                                         static_cast<const uint8_t*>(w_down.scales), w_down.global_scales, w_down.n,
                                         w_down.k, top_k, topk_weights, scratch->expert_offsets, scratch->expert_tks,
                                         scratch->down_accum));
          }
        } else
#endif
        {
          TS_RETURN_IF_ERROR(TS_LAUNCH((moe_detail::moe_down_grouped_wmma_nvfp4_kernel<false>),
                                       dim3(bx, static_cast<unsigned>(w_down.num_experts)), dim3(128), 0, stream, act,
                                       static_cast<const uint8_t*>(w_down.data),
                                       static_cast<const uint8_t*>(w_down.scales), w_down.global_scales, w_down.n,
                                       w_down.k, top_k, topk_weights, scratch->expert_offsets, scratch->expert_tks,
                                       scratch->down_accum));
        }
      }
      return TS_LAUNCH(moe_detail::moe_finalize_shared_kernel,
                       dim3(static_cast<unsigned>(backend::div_up(w_down.n, 256)), static_cast<unsigned>(tokens)),
                       dim3(256), 0, stream, scratch->down_accum, shared_out, ld_shared, shared_gate_logit, ld_sgate,
                       out, ld_out, tokens, w_down.n);
    }
#if !defined(__CUDACC__)
    if (tokens >= 2 && tokens <= 16 && scratch && scratch->smallb_packed && scratch->expert_offsets &&
        scratch->expert_tks && scratch->down_accum && w_down.num_experts <= 512 && tokens * top_k < 256 &&
        tokens * top_k <= w_down.num_experts && w_down.n <= 2048 && w_down.k <= 1024 && (w_down.k & 31) == 0 &&
        ((reinterpret_cast<uintptr_t>(act) | reinterpret_cast<uintptr_t>(w_down.data)) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(w_down.scales) & 1u) == 0u) {
      const unsigned bx = static_cast<unsigned>(backend::div_up(w_down.n, 16));
      const unsigned by = static_cast<unsigned>(tokens * top_k);
#if defined(TS_DEVICE_HIP)
      const bool paired = (tokens == 3 || tokens == 4) && top_k == 8 && topk_ids &&
                          w_down.n == 2048 && w_down.k == 512 && w_down.num_experts == 256 &&
                          std::strcmp(device_arch(stream), "gfx1151") == 0;
      if ((tokens == 3 || tokens == 4) && top_k == 8 && scratch->ordered_tokens >= tokens && topk_ids &&
          w_down.n == 2048 && w_down.k == 512 && w_down.num_experts == 256 &&
          (std::strcmp(device_arch(stream), "gfx1151") == 0 ||
           (tokens == 4 && std::strcmp(device_arch(stream), "gfx1201") == 0))) {
        if (paired) {
          TS_RETURN_IF_ERROR(TS_LAUNCH((moe_detail::moe_down_paired_kernel<true>), dim3(64, by), dim3(128), 0, stream, act,
                                       static_cast<const uint8_t*>(w_down.data),
                                       static_cast<const uint8_t*>(w_down.scales), w_down.global_scales,
                                       topk_weights, scratch->expert_offsets, scratch->expert_tks,
                                       scratch->down_accum));
        } else {
          TS_RETURN_IF_ERROR(TS_LAUNCH((moe_detail::moe_down_smallb_rocm_kernel<true>), dim3(bx, by), dim3(128), 0, stream, act,
                                       static_cast<const uint8_t*>(w_down.data),
                                       static_cast<const uint8_t*>(w_down.scales), w_down.global_scales, w_down.n,
                                       w_down.k, top_k, topk_weights, scratch->expert_offsets, scratch->expert_tks,
                                       scratch->down_accum));
        }
        return TS_LAUNCH(moe_detail::moe_finalize_ordered8_kernel,
                         dim3(static_cast<unsigned>(backend::div_up(w_down.n, 256)), static_cast<unsigned>(tokens)),
                         dim3(256), 0, stream, scratch->down_accum, topk_ids, shared_out, ld_shared, shared_gate_logit, ld_sgate,
                         out, ld_out, tokens, w_down.n);
      }
#endif
      const int total_f = tokens * w_down.n;
      TS_RETURN_IF_ERROR(TS_LAUNCH(moe_detail::moe_zero_f32_kernel,
                                   dim3(static_cast<unsigned>(backend::div_up(total_f, 256))), dim3(256), 0, stream,
                                   scratch->down_accum, total_f));
#if defined(TS_DEVICE_HIP)
      if (paired) {
        TS_RETURN_IF_ERROR(TS_LAUNCH((moe_detail::moe_down_paired_kernel<false>), dim3(64, by), dim3(128), 0, stream, act,
                                     static_cast<const uint8_t*>(w_down.data),
                                     static_cast<const uint8_t*>(w_down.scales), w_down.global_scales,
                                     topk_weights, scratch->expert_offsets, scratch->expert_tks,
                                     scratch->down_accum));
      } else
#endif
      {
        TS_RETURN_IF_ERROR(TS_LAUNCH((moe_detail::moe_down_smallb_rocm_kernel<false>), dim3(bx, by), dim3(128), 0, stream, act,
                                     static_cast<const uint8_t*>(w_down.data),
                                     static_cast<const uint8_t*>(w_down.scales), w_down.global_scales, w_down.n,
                                     w_down.k, top_k, topk_weights, scratch->expert_offsets, scratch->expert_tks,
                                     scratch->down_accum));
      }
      return TS_LAUNCH(moe_detail::moe_finalize_shared_kernel,
                       dim3(static_cast<unsigned>(backend::div_up(w_down.n, 256)), static_cast<unsigned>(tokens)),
                       dim3(256), 0, stream, scratch->down_accum, shared_out, ld_shared, shared_gate_logit, ld_sgate,
                       out, ld_out, tokens, w_down.n);
    }
    if (top_k * w_down.k <= 4096 && (w_down.k & 31) == 0 &&
        ((reinterpret_cast<uintptr_t>(act) | reinterpret_cast<uintptr_t>(w_down.data)) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(w_down.scales) & 1u) == 0u) {
      const unsigned bx = static_cast<unsigned>(backend::div_up(w_down.n, 16));
      const unsigned by = static_cast<unsigned>(tokens);
#if defined(TS_DEVICE_HIP)
      if (tokens == 1 && top_k == 8 && w_down.n == 2048 && w_down.k == 512 &&
          w_down.num_experts == 256 && shared_out != out && shared_gate_logit != out && act != out &&
          std::strcmp(device_arch(stream), "gfx1201") == 0) {
        return TS_LAUNCH(moe_detail::moe_down_combine_nvfp4_t1_rocm_kernel, dim3(bx, by), dim3(128), 0, stream, act,
                         static_cast<const uint8_t*>(w_down.data), static_cast<const uint8_t*>(w_down.scales),
                         w_down.global_scales, w_down.n, w_down.k, topk_ids, topk_weights, shared_out, ld_shared,
                         shared_gate_logit, ld_sgate, out, ld_out, tokens, top_k);
      }
      if (tokens == 1 && top_k == 8 && w_down.n == 2048 && w_down.k == 512 &&
          w_down.num_experts == 256 && ld_out >= 2048 && shared_out != out && shared_gate_logit != out &&
          act != out && std::strcmp(device_arch(stream), "gfx1151") == 0) {
        return TS_LAUNCH((moe_detail::moe_down_combine_nvfp4_subwave_rocm_kernel<true>),
                         dim3(bx, by), dim3(128), 0, stream, act, static_cast<const uint8_t*>(w_down.data),
                         static_cast<const uint8_t*>(w_down.scales), w_down.global_scales, w_down.n, w_down.k,
                         topk_ids, topk_weights, shared_out, ld_shared, shared_gate_logit, ld_sgate, out, ld_out,
                         tokens, top_k);
      }
#endif
      return TS_LAUNCH((moe_detail::moe_down_combine_nvfp4_subwave_rocm_kernel<false>), dim3(bx, by), dim3(128), 0,
                       stream, act, static_cast<const uint8_t*>(w_down.data), static_cast<const uint8_t*>(w_down.scales),
                       w_down.global_scales, w_down.n, w_down.k, topk_ids, topk_weights, shared_out, ld_shared,
                       shared_gate_logit, ld_sgate, out, ld_out, tokens, top_k);
    }
#endif
    if (w_down.k <= 1024) {
#if defined(TS_DEVICE_CUDA) && defined(TS_CUDA_HAVE_SM120A)
      if (tokens >= 2 && tokens <= 16 && scratch && scratch->smallb_packed && scratch->expert_offsets &&
          scratch->expert_tks && scratch->down_accum && w_down.num_experts <= 512 && tokens * top_k < 256 &&
          tokens * top_k <= w_down.num_experts && (w_down.k & 31) == 0 &&
          ((reinterpret_cast<uintptr_t>(act) | reinterpret_cast<uintptr_t>(w_down.data)) & 15u) == 0u &&
          (reinterpret_cast<uintptr_t>(w_down.scales) & 1u) == 0u && moe_detail::is_sm120_device()) {
        const bool cleared = cleared_accum == scratch->down_accum && tokens == 3 && top_k == 8 &&
                             w_down.k == 512 && w_down.n == 2048 && w_down.num_experts == 256;
        if (!cleared) {
          const int total_f = tokens * w_down.n;
          TS_RETURN_IF_ERROR(TS_LAUNCH(moe_detail::moe_zero_f32_kernel,
                                       dim3(static_cast<unsigned>(backend::div_up(total_f, 256))), dim3(256), 0, stream,
                                       scratch->down_accum, total_f));
        }
        const unsigned bx = static_cast<unsigned>(backend::div_up(w_down.n, 8));
        const unsigned by = static_cast<unsigned>(tokens * top_k);
        if (tokens == 3 && top_k == 8 && w_down.k == 512 && w_down.n == 2048) {
          TS_RETURN_IF_ERROR(TS_LAUNCH((moe_detail::moe_down_smallb_cuda_kernel<true>), dim3(bx, by),
                                       dim3(128), 0, stream, act, static_cast<const uint8_t*>(w_down.data),
                                       static_cast<const uint8_t*>(w_down.scales), w_down.global_scales, w_down.n,
                                       w_down.k, top_k, topk_weights, scratch->expert_offsets, scratch->expert_tks,
                                       scratch->down_accum));
        } else {
          TS_RETURN_IF_ERROR(TS_LAUNCH((moe_detail::moe_down_smallb_cuda_kernel<false>), dim3(bx, by),
                                       dim3(128), 0, stream, act, static_cast<const uint8_t*>(w_down.data),
                                       static_cast<const uint8_t*>(w_down.scales), w_down.global_scales, w_down.n,
                                       w_down.k, top_k, topk_weights, scratch->expert_offsets, scratch->expert_tks,
                                       scratch->down_accum));
        }

        if (deferred_finalize && tokens == 3 && top_k == 8 && w_down.num_experts == 256 &&
            w_down.k == 512 && w_down.n == 2048 && shared_out && shared_gate_logit && ld_sgate > 0 &&
            ld_shared >= 2048 && !(ld_shared & 7) &&
            !((reinterpret_cast<uintptr_t>(shared_out) | reinterpret_cast<uintptr_t>(scratch->down_accum)) & 15u)) {
          *deferred_finalize = true;
          return Status::ok();
        }
        return TS_LAUNCH(moe_detail::moe_finalize_shared_kernel,
                         dim3(static_cast<unsigned>(backend::div_up(w_down.n, 256)), static_cast<unsigned>(tokens)),
                         dim3(256), 0, stream, scratch->down_accum, shared_out, ld_shared, shared_gate_logit, ld_sgate,
                         out, ld_out, tokens, w_down.n);
      }
      if (top_k * w_down.k <= 4096 && (w_down.k & 15) == 0 && (reinterpret_cast<uintptr_t>(act) & 15u) == 0u &&
          (reinterpret_cast<uintptr_t>(w_down.data) & 7u) == 0u && moe_detail::is_sm120_device()) {
        if (tokens == 1 && top_k == 8 && w_down.k == 512 && w_down.n == 2048) {
          const unsigned bx = static_cast<unsigned>(backend::div_up(w_down.n, 4));
          const unsigned by = static_cast<unsigned>(tokens);
          return TS_LAUNCH((moe_detail::moe_down_combine_nvfp4_decode_cuda_kernel<4>), dim3(bx, by), dim3(128), 0,
                           stream, act, static_cast<const uint8_t*>(w_down.data), static_cast<const uint8_t*>(w_down.scales),
                           w_down.global_scales, w_down.n, w_down.k, topk_ids, topk_weights, shared_out, ld_shared,
                           shared_gate_logit, ld_sgate, out, ld_out, tokens, top_k);
        }
        const unsigned bx = static_cast<unsigned>(backend::div_up(w_down.n, 2));
        const unsigned by = static_cast<unsigned>(tokens);
        return TS_LAUNCH((moe_detail::moe_down_combine_nvfp4_decode_cuda_kernel<2>), dim3(bx, by), dim3(64), 0, stream,
                         act, static_cast<const uint8_t*>(w_down.data), static_cast<const uint8_t*>(w_down.scales),
                         w_down.global_scales, w_down.n, w_down.k, topk_ids, topk_weights, shared_out, ld_shared,
                         shared_gate_logit, ld_sgate, out, ld_out, tokens, top_k);
      }
#endif
      const unsigned bx = static_cast<unsigned>(backend::div_up(w_down.n, 8));
      const unsigned by = static_cast<unsigned>(tokens);
      const unsigned bdim = static_cast<unsigned>(8 * TS_WARP_SIZE);
      return TS_LAUNCH(moe_detail::moe_down_combine_nvfp4_decode_kernel, dim3(bx, by), dim3(bdim), 0, stream, act,
                       static_cast<const uint8_t*>(w_down.data), static_cast<const uint8_t*>(w_down.scales),
                       w_down.global_scales, w_down.n, w_down.k, topk_ids, topk_weights, shared_out, ld_shared,
                       shared_gate_logit, ld_sgate, out, ld_out, tokens, top_k);
    }
  }
  if (w_down.format == MoeExpertFormat::kNF4_G64) {
    if (tokens > 16 && scratch && scratch->expert_offsets && scratch->expert_tks && scratch->down_accum &&
        w_down.num_experts <= 512 && (w_down.k % 64) == 0) {
      const int total_f = tokens * w_down.n;
      TS_RETURN_IF_ERROR(TS_LAUNCH(moe_detail::moe_zero_f32_kernel,
                                   dim3(static_cast<unsigned>(backend::div_up(total_f, 256))), dim3(256), 0, stream,
                                   scratch->down_accum, total_f));
      const unsigned bx = static_cast<unsigned>(backend::div_up(w_down.n, 64));
      TS_RETURN_IF_ERROR(TS_LAUNCH((moe_detail::moe_down_grouped_wmma_nvfp4_kernel<true>),
                                   dim3(bx, static_cast<unsigned>(w_down.num_experts)), dim3(128), 0, stream, act,
                                   static_cast<const uint8_t*>(w_down.data), static_cast<const uint8_t*>(w_down.scales),
                                   w_down.global_scales, w_down.n, w_down.k, top_k, topk_weights,
                                   scratch->expert_offsets, scratch->expert_tks, scratch->down_accum));
      return TS_LAUNCH(moe_detail::moe_finalize_shared_kernel,
                       dim3(static_cast<unsigned>(backend::div_up(w_down.n, 256)), static_cast<unsigned>(tokens)),
                       dim3(256), 0, stream, scratch->down_accum, shared_out, ld_shared, shared_gate_logit, ld_sgate,
                       out, ld_out, tokens, w_down.n);
    }
    if (w_down.k <= 2048 && (w_down.k % 64) == 0) {
      const unsigned bx = static_cast<unsigned>(backend::div_up(w_down.n, 8));
      const unsigned by = static_cast<unsigned>(tokens);
      const unsigned bdim = static_cast<unsigned>(8 * TS_WARP_SIZE);
      return TS_LAUNCH(moe_detail::moe_down_combine_nf4_g64_decode_kernel, dim3(bx, by), dim3(bdim), 0, stream, act,
                       static_cast<const uint8_t*>(w_down.data), static_cast<const uint8_t*>(w_down.scales),
                       w_down.global_scales, w_down.n, w_down.k, topk_ids, topk_weights, shared_out, ld_shared,
                       shared_gate_logit, ld_sgate, out, ld_out, tokens, top_k);
    }
  }
  const unsigned bx = static_cast<unsigned>(backend::div_up(w_down.n, 4));
  const unsigned by = static_cast<unsigned>(tokens);
  const unsigned bdim = static_cast<unsigned>(4 * TS_WARP_SIZE);
  return TS_LAUNCH(moe_detail::moe_down_combine_kernel, dim3(bx, by), dim3(bdim), 0, stream, act, w_down.data,
                   w_down.scales, w_down.global_scales, static_cast<int>(w_down.format), w_down.n, w_down.k, topk_ids,
                   topk_weights, shared_out, ld_shared, shared_gate_logit, ld_sgate, out, ld_out, tokens, top_k);
}


Status moe_topk_sigmoid_bias(backend::Stream& s, const uint16_t* logits, const float* bias, int tokens,
                                   int num_experts, int top_k, float routed_scaling_factor, int32_t* out_ids,
                                   float* out_weights) {
  if (tokens <= 0) return Status::ok();
  if (num_experts <= 0 || num_experts > 512 || top_k <= 0 || top_k > 16)
    return unimplemented("moe_topk_sigmoid_bias: num_experts=%d top_k=%d", num_experts, top_k);
  return TS_LAUNCH(moe_detail::moe_topk_sigmoid_bias_kernel, dim3(static_cast<unsigned>(tokens)), dim3(256), 0, s,
                   logits, bias, tokens, num_experts, top_k, routed_scaling_factor, out_ids, out_weights);
}


}  // namespace blocks
}  // namespace ts
