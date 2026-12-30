// B=1 gfx1201 cooperative super-fusion megakernels for Hyper-Connections (HC) and MoE routing.
// Included directly into fp8.hip inside #if defined(TS_DEVICE_HIP) after shared fp8_detail helpers.
#pragma once

namespace ts {
namespace blocks {
namespace fp8_detail {

template <int Lane>
TS_DEVICE float fp8_hc_quad_scale(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
  constexpr int pattern = 0x55 * Lane;
  return ts_bit_cast<float>(__builtin_amdgcn_mov_dpp(ts_bit_cast<uint32_t>(v), pattern, 15, 15, false));
#else
  return ts_shfl(v, (static_cast<int>(ts_thread_x()) & 28) + Lane);
#endif
}

TS_DEVICE uint32_t fp8_pack_bf16x2(float a, float b) {
  return static_cast<uint32_t>(static_cast<uint16_t>(dev::to_bf16(a))) |
         (static_cast<uint32_t>(static_cast<uint16_t>(dev::to_bf16(b))) << 16);
}

// Wave 39 Fusion #1 (-80 launches/tok): B=1 gfx1201 fused hc_down_inject [260,8192] + hc_mix_packed [8192,256].
template <bool IS_Q8 = false>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) TS_FP8_WAVES(8)
fp8_b1_hc_down_up_mix_fused_kernel(GemvParams down, const uint8_t* __restrict__ up_w,
                                   const void* __restrict__ up_scales, uint16_t* __restrict__ mixed_out,
                                   Fp8GridSync* sync, uint32_t nb) {
  static_assert(kThreads == 256 && kWarps == 8 && TS_WARP_SIZE == 32);
  const int bid = static_cast<int>(ts_block_x());
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid >> 5;
  const int lane = tid & 31;
  TS_SHARED float part[kWarps];

  // Phase 1: hc_down_inject (260 rows, K=8192 -> packed fp16 [0..255] + BF16 logits [256..259] in down.y).
  const auto* x_down = reinterpret_cast<const dev::u32x4*>(down.x);
  const int v0 = warp * 64 + lane;
  const int v1 = v0 + 32;
  for (int row = bid; row < 260; row += static_cast<int>(nb)) {
    const auto* w = reinterpret_cast<const dev::u32x4*>(down.w) + static_cast<size_t>(row) * 512;
    dev::u32x4 w0 = ts_nt_load(w + v0);
    dev::u32x4 w1 = ts_nt_load(w + v1);
    const float scale = IS_Q8 ? 1.0f : (256.0f * down.row_scale[row]);
    const uint16_t* sc_row = IS_Q8 ? (down.q8_scales + static_cast<size_t>(row) * 256u) : nullptr;
    float a = 0.0f, b = 0.0f;
    {
      const dev::u32x4 lo = x_down[2 * v0];
      const dev::u32x4 hi = x_down[2 * v0 + 1];
      fp8_issue_before(w0);
      half2_t wh[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if constexpr (IS_Q8) i8x4_to_h2(w0[i], &wh[2 * i], &wh[2 * i + 1]);
        else e4m3x4_to_h2(w0[i], &wh[2 * i], &wh[2 * i + 1]);
      }
      if constexpr (IS_Q8) {
        float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          d0 = fp8_dot2(bf16x2_to_h2(lo[i]), wh[i], d0);
          d1 = fp8_dot2(bf16x2_to_h2(hi[i]), wh[4 + i], d1);
        }
        a = fmaf(d0 + d1, q8_scale_f32(sc_row, v0), a);
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          a = fp8_dot2(bf16x2_to_h2(lo[i]), wh[i], a);
          b = fp8_dot2(bf16x2_to_h2(hi[i]), wh[4 + i], b);
        }
      }
    }
    {
      const dev::u32x4 lo = x_down[2 * v1];
      const dev::u32x4 hi = x_down[2 * v1 + 1];
      fp8_issue_before(w1);
      half2_t wh[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if constexpr (IS_Q8) i8x4_to_h2(w1[i], &wh[2 * i], &wh[2 * i + 1]);
        else e4m3x4_to_h2(w1[i], &wh[2 * i], &wh[2 * i + 1]);
      }
      if constexpr (IS_Q8) {
        float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          d0 = fp8_dot2(bf16x2_to_h2(lo[i]), wh[i], d0);
          d1 = fp8_dot2(bf16x2_to_h2(hi[i]), wh[4 + i], d1);
        }
        a = fmaf(d0 + d1, q8_scale_f32(sc_row, v1), a);
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          a = fp8_dot2(bf16x2_to_h2(lo[i]), wh[i], a);
          b = fp8_dot2(bf16x2_to_h2(hi[i]), wh[4 + i], b);
        }
      }
    }
    const float sum = ts_warp_sum(IS_Q8 ? a : (a + b));
    if (!lane) part[warp] = sum;
    ts_barrier();
    if (!warp && !lane) {
      float total = 0.0f;
#pragma unroll
      for (int i = 0; i < kWarps; ++i) total += part[i];
      uint16_t value = static_cast<uint16_t>(dev::to_bf16(IS_Q8 ? total : (total * scale)));
      if (row < 256) {
        const float v = dev::from_bf16(value) * 0.25f;
        const float act = dev::from_bf16(dev::to_bf16(dev::silu(v)));
        value = ts_bit_cast<uint16_t>(ts_float_to_half(act));
      }
      static_cast<uint16_t*>(down.y)[row] = value;
    }
    if (row + static_cast<int>(nb) < 260) ts_barrier();
  }

  fp8_grid_sync(sync, nb);

  // Phase 2: hc_mix_packed (256 blocks x 8 outputs/block = 2048 outputs, matches hc_mix_packed_kernel<true, true>).
  // Each 32-lane warp handles 1 output column d = blk * 8 + warp, split into two 16-lane halves
  // (half = lane >> 4) computing 2 streams each with 16B uint4 loads, then combined via ts_shfl_xor(..., 16).
  const int half = lane >> 4;
  const int slane = lane & 15;
  const auto* wp = reinterpret_cast<const dev::u32x4*>(up_w);
  const auto* xp = reinterpret_cast<const dev::u32x4*>(down.y);
  const dev::u32x4 x0 = xp[2 * slane];
  const dev::u32x4 x1 = xp[2 * slane + 1];

  for (int blk = bid; blk < 256; blk += static_cast<int>(nb)) {
    const int d = blk * 8 + warp;
    const int base_c = (half * 2 + blk) & 3;
    float local_scale = 0.0f;
    if constexpr (!IS_Q8) {
      const int c_sc = (base_c + (slane & 1)) & 3;
      local_scale = static_cast<const float*>(up_scales)[c_sc * 2048 + d];
    }
    dev::u32x4 wv[2];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int c = (base_c + p) & 3;
      const int row = c * 2048 + d;
      wv[p] = ts_nt_load(wp + row * 16 + slane);
    }
    float hn[2];
    if (slane == 0) {
      hn[0] = dev::from_bf16(down.x[base_c * 2048 + d]);
      hn[1] = dev::from_bf16(down.x[((base_c + 1) & 3) * 2048 + d]);
    }
#if defined(__HIP_DEVICE_COMPILE__)
    __asm__ volatile("" ::: "memory");
#endif
    float scales[2];
    if constexpr (!IS_Q8) {
      scales[0] = 256.0f * fp8_hc_quad_scale<0>(local_scale);
      scales[1] = 256.0f * fp8_hc_quad_scale<1>(local_scale);
    }

    float gates[2];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      half2_t wh[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if constexpr (IS_Q8) i8x4_to_h2(wv[p][i], &wh[2 * i], &wh[2 * i + 1]);
        else e4m3x4_to_h2(wv[p][i], &wh[2 * i], &wh[2 * i + 1]);
      }
      float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        d0 = ts_fdot2(ts_bit_cast<half2_t>(x0[i]), wh[i], d0);
        d1 = ts_fdot2(ts_bit_cast<half2_t>(x1[i]), wh[4 + i], d1);
      }
      float v = d0 + d1;
      if constexpr (IS_Q8) {
        const int c = (base_c + p) & 3;
        const int row = c * 2048 + d;
        v *= q8_scale_f32(static_cast<const uint16_t*>(up_scales) + static_cast<size_t>(row) * 8u, slane);
      }
      v += ts_shfl_xor(v, 8);
      v += ts_shfl_xor(v, 4);
      v += ts_shfl_xor(v, 2);
      v += ts_shfl_xor(v, 1);
      if (slane == 0) {
        const float up_val = dev::from_bf16(static_cast<uint16_t>(dev::to_bf16(IS_Q8 ? v : (v * scales[p]))));
        gates[p] = 1.0f / (1.0f + exp2f(-up_val * 1.44269504f));
      }
    }
    float partial = 0.0f;
    if (slane == 0) {
      partial = fmaf(gates[1], hn[1], gates[0] * hn[0]);
    }
    const float other = ts_shfl_xor(partial, 16);
    if (lane == 0) {
      mixed_out[d] = static_cast<uint16_t>(dev::to_bf16((partial + other) * 0.25f));
    }
  }
}

// Wave 39 Fusion #2 (-40 launches/tok): B=1 gfx1201 fused shared SwiGLU [512,2048] + router [257,2048]
// -> grid barrier -> top8 router ranking + shared down [2048,512].
template <bool IS_Q8 = false>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) TS_FP8_WAVES(8)
fp8_b1_shared_rtr_down_fused_kernel(GemvParams glu, const uint16_t* __restrict__ router,
                                    uint16_t* __restrict__ logits, int ld_logits,
                                    GemvParams down, int32_t* __restrict__ topk_ids,
                                    float* __restrict__ topk_weights, int norm,
                                    Fp8GridSync* sync, uint32_t nb) {
  static_assert(kThreads == 256 && kWarps == 8 && TS_WARP_SIZE == 32);
  constexpr int vec = 128;  // K = 2048 / 16
  TS_SHARED struct {
    float partial[2][4][2];
    float partial256[4];
  } rtr_smem;

  const int bid = static_cast<int>(ts_block_x());
  const int tid = static_cast<int>(ts_thread_x());

  // Phase 1: exact fp8_shared_gate_router_batch_kernel<1> body across blocks 0..127.
  for (int blk = bid; blk < 128; blk += static_cast<int>(nb)) {
    if (blk < 64) {
      const int lane = tid & 31;
      const int warp = tid >> 5;
      int row = blk * 8 + warp;
#if defined(__HIP_DEVICE_COMPILE__)
      row = __builtin_amdgcn_readfirstlane(row);
#endif
      const float sg =
          IS_Q8 ? 1.0f : (256.0f * (glu.row_scale ? glu.row_scale[row] : nvfp4_detail::segment_scale(glu.seg, row)));
      const float su =
          IS_Q8 ? 1.0f
                : (256.0f * (glu.row_scale_up ? glu.row_scale_up[row] : nvfp4_detail::segment_scale(glu.seg_up, row)));
      const uint16_t* sc_g = IS_Q8 ? (glu.q8_scales + static_cast<size_t>(row) * 64u) : nullptr;
      const uint16_t* sc_u = IS_Q8 ? (glu.q8_scales_up + static_cast<size_t>(row) * 64u) : nullptr;
      const auto* wg = reinterpret_cast<const dev::u32x4*>(glu.w) + static_cast<size_t>(row) * vec;
      const auto* wu = reinterpret_cast<const dev::u32x4*>(glu.w_up) + static_cast<size_t>(row) * vec;
      dev::u32x4 wg0 = ts_nt_load(wg + lane), wu0 = ts_nt_load(wu + lane);
      dev::u32x4 wg1 = ts_nt_load(wg + 32 + lane), wu1 = ts_nt_load(wu + 32 + lane);

      float acc_g = 0.0f, acc_u = 0.0f;
#pragma unroll 1
      for (int it = 0; it < 4; ++it) {
        const int v = (it << 5) + lane;
        fp8_issue_before(wg0);
        fp8_issue_before(wu0);
        half2_t hg[8], hu[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if constexpr (IS_Q8) {
            i8x4_to_h2(wg0[i], &hg[2 * i], &hg[2 * i + 1]);
            i8x4_to_h2(wu0[i], &hu[2 * i], &hu[2 * i + 1]);
          } else {
            e4m3x4_to_h2(wg0[i], &hg[2 * i], &hg[2 * i + 1]);
            e4m3x4_to_h2(wu0[i], &hu[2 * i], &hu[2 * i + 1]);
          }
        }
        if (it + 2 < 4) {
          const int nv = ((it + 2) << 5) + lane;
          wg0 = ts_nt_load(wg + nv);
          wu0 = ts_nt_load(wu + nv);
        }
        const auto* xp = reinterpret_cast<const dev::u32x4*>(glu.x) + 2 * v;
        const dev::u32x4 q0 = xp[0];
        const dev::u32x4 q1 = xp[1];
        if constexpr (IS_Q8) {
          float dg0 = 0.0f, dg1 = 0.0f, du0 = 0.0f, du1 = 0.0f;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const half2_t x0 = bf16x2_to_h2(q0[i]);
            const half2_t x1 = bf16x2_to_h2(q1[i]);
            dg0 = fp8_dot2(x0, hg[i], dg0);
            du0 = fp8_dot2(x0, hu[i], du0);
            dg1 = fp8_dot2(x1, hg[4 + i], dg1);
            du1 = fp8_dot2(x1, hu[4 + i], du1);
          }
          acc_g = fmaf(dg0 + dg1, q8_scale_f32(sc_g, v), acc_g);
          acc_u = fmaf(du0 + du1, q8_scale_f32(sc_u, v), acc_u);
        } else {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const half2_t x0 = bf16x2_to_h2(q0[i]);
            const half2_t x1 = bf16x2_to_h2(q1[i]);
            acc_g = fp8_dot2(x0, hg[i], acc_g);
            acc_u = fp8_dot2(x0, hu[i], acc_u);
            acc_g = fp8_dot2(x1, hg[4 + i], acc_g);
            acc_u = fp8_dot2(x1, hu[4 + i], acc_u);
          }
        }
        const auto tg = wg0; wg0 = wg1; wg1 = tg;
        const auto tu = wu0; wu0 = wu1; wu1 = tu;
      }
      const float g = IS_Q8 ? ts_warp_sum(acc_g) : (ts_warp_sum(acc_g) * sg);
      const float u = IS_Q8 ? ts_warp_sum(acc_u) : (ts_warp_sum(acc_u) * su);
      if (!lane) dev::store_elem(dev::DType::kBF16, glu.y, row, dev::silu(g) * u);
    } else {
      const int half = tid >> 7;
      const int ltid = tid & 127;
      const int lwarp = ltid >> 5;
      const int lane = ltid & 31;
      const int r = 4 * (blk - 64) + 2 * half;
      const auto* wp = reinterpret_cast<const dev::u32x4*>(router) + static_cast<size_t>(r) * 256 + ltid;
      const dev::u32x4 w00 = ts_nt_load(wp);
      const dev::u32x4 w10 = ts_nt_load(wp + 256);
      const dev::u32x4 w01 = ts_nt_load(wp + 128);
      const dev::u32x4 w11 = ts_nt_load(wp + 384);
      const auto* xp = reinterpret_cast<const dev::u32x4*>(glu.x) + ltid;
      const auto x0 = xp[0];
      const auto x1 = xp[128];
      float a0 = router_bf16_dot8(w00, x0, 0.0f);
      float a1 = router_bf16_dot8(w10, x0, 0.0f);
      a0 = router_bf16_dot8(w01, x1, a0);
      a1 = router_bf16_dot8(w11, x1, a1);
      const float s0 = ts_warp_sum(a0);
      const float s1 = ts_warp_sum(a1);
      if (!lane) {
        rtr_smem.partial[half][lwarp][0] = s0;
        rtr_smem.partial[half][lwarp][1] = s1;
      }
      ts_barrier();
      if (ltid < 2) {
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) sum += rtr_smem.partial[half][i][ltid];
        logits[r + ltid] = static_cast<uint16_t>(dev::to_bf16(sum));
      }
      if (blk == 127) {
        if (half == 1) {
          const auto* wp256 = reinterpret_cast<const dev::u32x4*>(router) + static_cast<size_t>(256) * 256 + ltid;
          const dev::u32x4 wa0 = ts_nt_load(wp256);
          const dev::u32x4 wa1 = ts_nt_load(wp256 + 128);
          float a256 = router_bf16_dot8(wa0, x0, 0.0f);
          a256 = router_bf16_dot8(wa1, x1, a256);
          const float s256 = ts_warp_sum(a256);
          if (!lane) rtr_smem.partial256[lwarp] = s256;
        }
        ts_barrier();
        if (half == 1 && ltid == 0) {
          float sum = 0.0f;
#pragma unroll
          for (int i = 0; i < 4; ++i) sum += rtr_smem.partial256[i];
          logits[256] = static_cast<uint16_t>(dev::to_bf16(sum));
        }
      }
      if (blk + static_cast<int>(nb) < 128) ts_barrier();
    }
  }
  (void)ld_logits;

  fp8_grid_sync(sync, nb);

  // Phase 2: block 0 ranks top-8 routed experts; all blocks project shared down [2048,512].
  if (bid == 0) {
    rank_router_top8(logits, topk_ids, topk_weights, norm);
  }
  for (int blk = bid; blk < 128; blk += static_cast<int>(nb)) {
    router_down_k512<IS_Q8>(down, blk);
  }
}

// Wave 39 Fusion #3 (-40 launches/tok): B=1 gfx1201 fused out_proj [2048,4096] -> grid barrier -> 4-stream HC inject + RMSNorm.
template <bool IS_Q8 = false>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) TS_FP8_WAVES(8)
fp8_b1_out_hc_inject_rmsnorm_kernel(GemvParams out, uint16_t* __restrict__ hyper,
                                    const uint16_t* __restrict__ inject_logits,
                                    const uint16_t* __restrict__ next_gain,
                                    uint16_t* __restrict__ hc_norm_out,
                                    float eps, float gain_bias,
                                    Fp8GridSync* sync, uint32_t nb) {
  static_assert(kThreads == 256 && kWarps == 8 && TS_WARP_SIZE == 32);
  constexpr int steps = 4096 / 512;
  constexpr int vec = 4096 / 16;
  const int bid = static_cast<int>(ts_block_x());
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // Phase 1: exact fp8_b1_direct_gemv_kernel<4096> body across 256 blocks (2048 rows).
  const auto* x = reinterpret_cast<const dev::u32x4*>(out.x);
  for (int blk = bid; blk < 256; blk += static_cast<int>(nb)) {
    int row = blk * kWarps + warp;
#if defined(__HIP_DEVICE_COMPILE__)
    row = __builtin_amdgcn_readfirstlane(row);
#endif
    const float sc =
        IS_Q8 ? 1.0f : (256.0f * (out.row_scale ? out.row_scale[row] : nvfp4_detail::segment_scale(out.seg, row)));
    const uint16_t* sc_row = IS_Q8 ? (out.q8_scales + static_cast<size_t>(row) * 128u) : nullptr;
    const auto* w = reinterpret_cast<const dev::u32x4*>(out.w) + static_cast<size_t>(row) * vec;

    dev::u32x4 w0 = ts_nt_load(w + lane);
    dev::u32x4 w1 = ts_nt_load(w + 32 + lane);
    dev::u32x4 w2 = ts_nt_load(w + 64 + lane);

    float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll 1
    for (int it = 0; it < steps; ++it) {
      const int v = it * 32 + lane;
      const dev::u32x4 x0 = x[2 * v];
      const dev::u32x4 x1 = x[2 * v + 1];
      fp8_issue_before(w0);
      half2_t wh[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if constexpr (IS_Q8) i8x4_to_h2(w0[i], &wh[2 * i], &wh[2 * i + 1]);
        else e4m3x4_to_h2(w0[i], &wh[2 * i], &wh[2 * i + 1]);
      }
      if (it + 3 < steps) {
        w0 = ts_nt_load(w + (it + 3) * 32 + lane);
      }
      if constexpr (IS_Q8) {
        float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          d0 = fp8_dot2(bf16x2_to_h2(x0[i]), wh[i], d0);
          d1 = fp8_dot2(bf16x2_to_h2(x1[i]), wh[4 + i], d1);
        }
        acc0 = fmaf(d0 + d1, q8_scale_f32(sc_row, v), acc0);
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          acc0 = fp8_dot2(bf16x2_to_h2(x0[i]), wh[i], acc0);
          acc1 = fp8_dot2(bf16x2_to_h2(x1[i]), wh[4 + i], acc1);
        }
      }
      const auto tmp = w0;
      w0 = w1;
      w1 = w2;
      w2 = tmp;
    }

    const float sum = ts_warp_sum(IS_Q8 ? acc0 : (acc0 + acc1));
    if (!lane) {
      static_cast<uint16_t*>(out.y)[row] = static_cast<uint16_t>(dev::to_bf16(IS_Q8 ? sum : (sum * sc)));
    }
  }

  fp8_grid_sync(sync, nb);

  // Phase 2: 4 blocks in parallel (c = 0..3), exact hc_inject_rmsnorm math matching qwen4_hc_inject_rmsnorm / octane Phase 4b.
  if (bid < 4) {
    const int c = bid;
    const float logit = dev::from_bf16(inject_logits[c]);
    const float w = 2.0f * (1.0f / (1.0f + __expf(-logit * 0.25f)));
    const size_t base = static_cast<size_t>(c) * 2048u;
    uint4* hp4 = reinterpret_cast<uint4*>(hyper + base);
    const uint4* sp4 = reinterpret_cast<const uint4*>(out.y);
    const uint4* gp4 = reinterpret_cast<const uint4*>(next_gain + base);
    uint4* op4 = reinterpret_cast<uint4*>(hc_norm_out + base);

    const uint4 hv = hp4[tid];
    const uint4 sv = sp4[tid];
    const uint4 gv = gp4[tid];
    uint4 r;
    r.x = fp8_pack_bf16x2(fmaf(w, __uint_as_float(sv.x << 16), __uint_as_float(hv.x << 16)),
                          fmaf(w, __uint_as_float(sv.x & 0xffff0000u), __uint_as_float(hv.x & 0xffff0000u)));
    r.y = fp8_pack_bf16x2(fmaf(w, __uint_as_float(sv.y << 16), __uint_as_float(hv.y << 16)),
                          fmaf(w, __uint_as_float(sv.y & 0xffff0000u), __uint_as_float(hv.y & 0xffff0000u)));
    r.z = fp8_pack_bf16x2(fmaf(w, __uint_as_float(sv.z << 16), __uint_as_float(hv.z << 16)),
                          fmaf(w, __uint_as_float(sv.z & 0xffff0000u), __uint_as_float(hv.z & 0xffff0000u)));
    r.w = fp8_pack_bf16x2(fmaf(w, __uint_as_float(sv.w << 16), __uint_as_float(hv.w << 16)),
                          fmaf(w, __uint_as_float(sv.w & 0xffff0000u), __uint_as_float(hv.w & 0xffff0000u)));
    hp4[tid] = r;

    const float v0 = __uint_as_float(r.x << 16), v1 = __uint_as_float(r.x & 0xffff0000u);
    const float v2 = __uint_as_float(r.y << 16), v3 = __uint_as_float(r.y & 0xffff0000u);
    const float v4 = __uint_as_float(r.z << 16), v5 = __uint_as_float(r.z & 0xffff0000u);
    const float v6 = __uint_as_float(r.w << 16), v7 = __uint_as_float(r.w & 0xffff0000u);
    const float ss = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3,
                     fmaf(v4, v4, fmaf(v5, v5, fmaf(v6, v6, v7 * v7)))))));
    TS_SHARED float red[kWarps];
    const float wsum = ts_warp_sum(ss);
    if (!lane) red[warp] = wsum;
    ts_barrier();
    const float total = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
    const float inv = rsqrtf(total * (1.0f / 2048.0f) + eps);

    uint4 ov;
    ov.x = fp8_pack_bf16x2(v0 * inv * (gain_bias + __uint_as_float(gv.x << 16)),
                           v1 * inv * (gain_bias + __uint_as_float(gv.x & 0xffff0000u)));
    ov.y = fp8_pack_bf16x2(v2 * inv * (gain_bias + __uint_as_float(gv.y << 16)),
                           v3 * inv * (gain_bias + __uint_as_float(gv.y & 0xffff0000u)));
    ov.z = fp8_pack_bf16x2(v4 * inv * (gain_bias + __uint_as_float(gv.z << 16)),
                           v5 * inv * (gain_bias + __uint_as_float(gv.z & 0xffff0000u)));
    ov.w = fp8_pack_bf16x2(v6 * inv * (gain_bias + __uint_as_float(gv.w << 16)),
                           v7 * inv * (gain_bias + __uint_as_float(gv.w & 0xffff0000u)));
    op4[tid] = ov;
  }
}

// Wave 43 Fusion C (-40 intra-graph CU drains/tok): B=1 gfx1201 4-phase megakernel.
// Phase 1: out_proj [2048,4096] -> sync #1
// Phase 2: 4-stream HC inject + RMSNorm -> sync #2 (guarantees inject_logits read before Phase 3 overwrites mlp_down.y)
// Phase 3: MLP hc_down_inject [260,8192] -> sync #3
// Phase 4: MLP hc_mix_packed [8192,256]
// Total LDS: 32 B (smem_red[8] shared across Phases 2 and 3 -> nb = 128).
template <bool IS_Q8 = false>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) TS_FP8_WAVES(8)
fp8_b1_out_hc_inj_mlp_hc_mix_fused_kernel(GemvParams out, uint16_t* __restrict__ hyper,
                                          const uint16_t* __restrict__ inject_logits,
                                          const uint16_t* __restrict__ next_gain,
                                          uint16_t* __restrict__ hc_norm_out,
                                          float eps, float gain_bias,
                                          GemvParams mlp_down, const uint8_t* __restrict__ mlp_up_w,
                                          const void* __restrict__ mlp_up_scales,
                                          uint16_t* __restrict__ mixed_out,
                                          Fp8GridSync* sync, uint32_t nb) {
  static_assert(kThreads == 256 && kWarps == 8 && TS_WARP_SIZE == 32);
  TS_SHARED float smem_red[kWarps];  // 32 B shared across Phase 2 RMSNorm and Phase 3 hc_down
  const int bid = static_cast<int>(ts_block_x());
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // Phase 1: exact fp8_b1_direct_gemv_kernel<4096> across 256 blocks (2048 rows).
  {
    constexpr int steps = 4096 / 512;
    constexpr int vec = 4096 / 16;
    const auto* x = reinterpret_cast<const dev::u32x4*>(out.x);
    for (int blk = bid; blk < 256; blk += static_cast<int>(nb)) {
      int row = blk * kWarps + warp;
#if defined(__HIP_DEVICE_COMPILE__)
      row = __builtin_amdgcn_readfirstlane(row);
#endif
      const float sc =
          IS_Q8 ? 1.0f : (256.0f * (out.row_scale ? out.row_scale[row] : nvfp4_detail::segment_scale(out.seg, row)));
      const uint16_t* sc_row = IS_Q8 ? (out.q8_scales + static_cast<size_t>(row) * 128u) : nullptr;
      const auto* w = reinterpret_cast<const dev::u32x4*>(out.w) + static_cast<size_t>(row) * vec;
      dev::u32x4 w0 = ts_nt_load(w + lane);
      dev::u32x4 w1 = ts_nt_load(w + 32 + lane);
      dev::u32x4 w2 = ts_nt_load(w + 64 + lane);
      float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll 1
      for (int it = 0; it < steps; ++it) {
        const int v = it * 32 + lane;
        const dev::u32x4 x0 = x[2 * v];
        const dev::u32x4 x1 = x[2 * v + 1];
        fp8_issue_before(w0);
        half2_t wh[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if constexpr (IS_Q8) i8x4_to_h2(w0[i], &wh[2 * i], &wh[2 * i + 1]);
          else e4m3x4_to_h2(w0[i], &wh[2 * i], &wh[2 * i + 1]);
        }
        if (it + 3 < steps) {
          w0 = ts_nt_load(w + (it + 3) * 32 + lane);
        }
        if constexpr (IS_Q8) {
          float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            d0 = fp8_dot2(bf16x2_to_h2(x0[i]), wh[i], d0);
            d1 = fp8_dot2(bf16x2_to_h2(x1[i]), wh[4 + i], d1);
          }
          acc0 = fmaf(d0 + d1, q8_scale_f32(sc_row, v), acc0);
        } else {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            acc0 = fp8_dot2(bf16x2_to_h2(x0[i]), wh[i], acc0);
            acc1 = fp8_dot2(bf16x2_to_h2(x1[i]), wh[4 + i], acc1);
          }
        }
        const auto tmp = w0;
        w0 = w1;
        w1 = w2;
        w2 = tmp;
      }
      const float sum = ts_warp_sum(IS_Q8 ? acc0 : (acc0 + acc1));
      if (!lane) {
        static_cast<uint16_t*>(out.y)[row] = static_cast<uint16_t>(dev::to_bf16(IS_Q8 ? sum : (sum * sc)));
      }
    }
  }

  fp8_grid_sync(sync, nb);

  // Phase 2: 4 blocks in parallel (c = 0..3), exact 4-stream hc_inject_rmsnorm.
  if (bid < 4) {
    const int c = bid;
    const float logit = dev::from_bf16(inject_logits[c]);
    const float w = 2.0f * (1.0f / (1.0f + __expf(-logit * 0.25f)));
    const size_t base = static_cast<size_t>(c) * 2048u;
    uint4* hp4 = reinterpret_cast<uint4*>(hyper + base);
    const uint4* sp4 = reinterpret_cast<const uint4*>(out.y);
    const uint4* gp4 = reinterpret_cast<const uint4*>(next_gain + base);
    uint4* op4 = reinterpret_cast<uint4*>(hc_norm_out + base);

    const uint4 hv = hp4[tid];
    const uint4 sv = sp4[tid];
    const uint4 gv = gp4[tid];
    uint4 r;
    r.x = fp8_pack_bf16x2(fmaf(w, __uint_as_float(sv.x << 16), __uint_as_float(hv.x << 16)),
                          fmaf(w, __uint_as_float(sv.x & 0xffff0000u), __uint_as_float(hv.x & 0xffff0000u)));
    r.y = fp8_pack_bf16x2(fmaf(w, __uint_as_float(sv.y << 16), __uint_as_float(hv.y << 16)),
                          fmaf(w, __uint_as_float(sv.y & 0xffff0000u), __uint_as_float(hv.y & 0xffff0000u)));
    r.z = fp8_pack_bf16x2(fmaf(w, __uint_as_float(sv.z << 16), __uint_as_float(hv.z << 16)),
                          fmaf(w, __uint_as_float(sv.z & 0xffff0000u), __uint_as_float(hv.z & 0xffff0000u)));
    r.w = fp8_pack_bf16x2(fmaf(w, __uint_as_float(sv.w << 16), __uint_as_float(hv.w << 16)),
                          fmaf(w, __uint_as_float(sv.w & 0xffff0000u), __uint_as_float(hv.w & 0xffff0000u)));
    hp4[tid] = r;

    const float v0 = __uint_as_float(r.x << 16), v1 = __uint_as_float(r.x & 0xffff0000u);
    const float v2 = __uint_as_float(r.y << 16), v3 = __uint_as_float(r.y & 0xffff0000u);
    const float v4 = __uint_as_float(r.z << 16), v5 = __uint_as_float(r.z & 0xffff0000u);
    const float v6 = __uint_as_float(r.w << 16), v7 = __uint_as_float(r.w & 0xffff0000u);
    const float ss = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3,
                     fmaf(v4, v4, fmaf(v5, v5, fmaf(v6, v6, v7 * v7)))))));
    const float wsum = ts_warp_sum(ss);
    if (!lane) smem_red[warp] = wsum;
    ts_barrier();
    const float total = smem_red[0] + smem_red[1] + smem_red[2] + smem_red[3] +
                        smem_red[4] + smem_red[5] + smem_red[6] + smem_red[7];
    const float inv = rsqrtf(total * (1.0f / 2048.0f) + eps);

    uint4 ov;
    ov.x = fp8_pack_bf16x2(v0 * inv * (gain_bias + __uint_as_float(gv.x << 16)),
                           v1 * inv * (gain_bias + __uint_as_float(gv.x & 0xffff0000u)));
    ov.y = fp8_pack_bf16x2(v2 * inv * (gain_bias + __uint_as_float(gv.y << 16)),
                           v3 * inv * (gain_bias + __uint_as_float(gv.y & 0xffff0000u)));
    ov.z = fp8_pack_bf16x2(v4 * inv * (gain_bias + __uint_as_float(gv.z << 16)),
                           v5 * inv * (gain_bias + __uint_as_float(gv.z & 0xffff0000u)));
    ov.w = fp8_pack_bf16x2(v6 * inv * (gain_bias + __uint_as_float(gv.w << 16)),
                           v7 * inv * (gain_bias + __uint_as_float(gv.w & 0xffff0000u)));
    op4[tid] = ov;
  }

  fp8_grid_sync(sync, nb);

  // Phase 3: exact fp8_b1_hc_down_kernel<true> reading hc_norm_out -> packed FP16 [0..255] + BF16 [256..259] in mlp_down.y.
  {
    const auto* x_down = reinterpret_cast<const dev::u32x4*>(hc_norm_out);
    const int v0 = warp * 64 + lane;
    const int v1 = v0 + 32;
    for (int row = bid; row < 260; row += static_cast<int>(nb)) {
      const auto* w = reinterpret_cast<const dev::u32x4*>(mlp_down.w) + static_cast<size_t>(row) * 512;
      dev::u32x4 w0 = ts_nt_load(w + v0);
      dev::u32x4 w1 = ts_nt_load(w + v1);
      const float scale = IS_Q8 ? 1.0f : (256.0f * mlp_down.row_scale[row]);
      const uint16_t* sc_row = IS_Q8 ? (mlp_down.q8_scales + static_cast<size_t>(row) * 256u) : nullptr;
      float a = 0.0f, b = 0.0f;
      {
        const dev::u32x4 lo = x_down[2 * v0];
        const dev::u32x4 hi = x_down[2 * v0 + 1];
        fp8_issue_before(w0);
        half2_t wh[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if constexpr (IS_Q8) i8x4_to_h2(w0[i], &wh[2 * i], &wh[2 * i + 1]);
          else e4m3x4_to_h2(w0[i], &wh[2 * i], &wh[2 * i + 1]);
        }
        if constexpr (IS_Q8) {
          float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            d0 = fp8_dot2(bf16x2_to_h2(lo[i]), wh[i], d0);
            d1 = fp8_dot2(bf16x2_to_h2(hi[i]), wh[4 + i], d1);
          }
          a = fmaf(d0 + d1, q8_scale_f32(sc_row, v0), a);
        } else {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            a = fp8_dot2(bf16x2_to_h2(lo[i]), wh[i], a);
            b = fp8_dot2(bf16x2_to_h2(hi[i]), wh[4 + i], b);
          }
        }
      }
      {
        const dev::u32x4 lo = x_down[2 * v1];
        const dev::u32x4 hi = x_down[2 * v1 + 1];
        fp8_issue_before(w1);
        half2_t wh[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if constexpr (IS_Q8) i8x4_to_h2(w1[i], &wh[2 * i], &wh[2 * i + 1]);
          else e4m3x4_to_h2(w1[i], &wh[2 * i], &wh[2 * i + 1]);
        }
        if constexpr (IS_Q8) {
          float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            d0 = fp8_dot2(bf16x2_to_h2(lo[i]), wh[i], d0);
            d1 = fp8_dot2(bf16x2_to_h2(hi[i]), wh[4 + i], d1);
          }
          a = fmaf(d0 + d1, q8_scale_f32(sc_row, v1), a);
        } else {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            a = fp8_dot2(bf16x2_to_h2(lo[i]), wh[i], a);
            b = fp8_dot2(bf16x2_to_h2(hi[i]), wh[4 + i], b);
          }
        }
      }
      const float sum = ts_warp_sum(IS_Q8 ? a : (a + b));
      if (!lane) smem_red[warp] = sum;
      ts_barrier();
      if (!warp && !lane) {
        float total = 0.0f;
#pragma unroll
        for (int i = 0; i < kWarps; ++i) total += smem_red[i];
        uint16_t value = static_cast<uint16_t>(dev::to_bf16(IS_Q8 ? total : (total * scale)));
        if (row < 256) {
          const float v = dev::from_bf16(value) * 0.25f;
          const float act = dev::from_bf16(dev::to_bf16(dev::silu(v)));
          value = ts_bit_cast<uint16_t>(ts_float_to_half(act));
        }
        static_cast<uint16_t*>(mlp_down.y)[row] = value;
      }
      if (row + static_cast<int>(nb) < 260) ts_barrier();
    }
  }

  fp8_grid_sync(sync, nb);

  // Phase 4: exact 256-block split-stream warp reduction hc_mix_packed reading mlp_down.y, mlp_up, hc_norm_out -> mixed_out.
  {
    const int half = lane >> 4;
    const int slane = lane & 15;
    const auto* wp = reinterpret_cast<const dev::u32x4*>(mlp_up_w);
    const auto* xp = reinterpret_cast<const dev::u32x4*>(mlp_down.y);
    const dev::u32x4 x0 = xp[2 * slane];
    const dev::u32x4 x1 = xp[2 * slane + 1];

    for (int blk = bid; blk < 256; blk += static_cast<int>(nb)) {
      const int d = blk * 8 + warp;
      const int base_c = (half * 2 + blk) & 3;
      float local_scale = 0.0f;
      if constexpr (!IS_Q8) {
        const int c_sc = (base_c + (slane & 1)) & 3;
        local_scale = static_cast<const float*>(mlp_up_scales)[c_sc * 2048 + d];
      }
      dev::u32x4 wv[2];
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int c = (base_c + p) & 3;
        const int row = c * 2048 + d;
        wv[p] = ts_nt_load(wp + row * 16 + slane);
      }
      float hn[2];
      if (slane == 0) {
        hn[0] = dev::from_bf16(hc_norm_out[base_c * 2048 + d]);
        hn[1] = dev::from_bf16(hc_norm_out[((base_c + 1) & 3) * 2048 + d]);
      }
#if defined(__HIP_DEVICE_COMPILE__)
      __asm__ volatile("" ::: "memory");
#endif
      float scales[2];
      if constexpr (!IS_Q8) {
        scales[0] = 256.0f * fp8_hc_quad_scale<0>(local_scale);
        scales[1] = 256.0f * fp8_hc_quad_scale<1>(local_scale);
      }

      float gates[2];
#pragma unroll
      for (int p = 0; p < 2; ++p) {
        half2_t wh[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if constexpr (IS_Q8) i8x4_to_h2(wv[p][i], &wh[2 * i], &wh[2 * i + 1]);
          else e4m3x4_to_h2(wv[p][i], &wh[2 * i], &wh[2 * i + 1]);
        }
        float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          d0 = ts_fdot2(ts_bit_cast<half2_t>(x0[i]), wh[i], d0);
          d1 = ts_fdot2(ts_bit_cast<half2_t>(x1[i]), wh[4 + i], d1);
        }
        float v = d0 + d1;
        if constexpr (IS_Q8) {
          const int c = (base_c + p) & 3;
          const int row = c * 2048 + d;
          v *= q8_scale_f32(static_cast<const uint16_t*>(mlp_up_scales) + static_cast<size_t>(row) * 8u, slane);
        }
        v += ts_shfl_xor(v, 8);
        v += ts_shfl_xor(v, 4);
        v += ts_shfl_xor(v, 2);
        v += ts_shfl_xor(v, 1);
        if (slane == 0) {
          const float up_val = dev::from_bf16(static_cast<uint16_t>(dev::to_bf16(IS_Q8 ? v : (v * scales[p]))));
          gates[p] = 1.0f / (1.0f + exp2f(-up_val * 1.44269504f));
        }
      }
      float partial = 0.0f;
      if (slane == 0) {
        partial = fmaf(gates[1], hn[1], gates[0] * hn[0]);
      }
      const float other = ts_shfl_xor(partial, 16);
      if (lane == 0) {
        mixed_out[d] = static_cast<uint16_t>(dev::to_bf16((partial + other) * 0.25f));
      }
    }
  }
}

// Phase 4 B=4 spec-verify cooperative megakernel on gfx1201:
// out_proj [2048,4096] (B=4) -> grid barrier -> 16-block 4-stream HC inject + RMSNorm (4 tokens x 4 streams).
// Total LDS: 32 B (red[8]).
template <bool IS_Q8 = false>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) TS_FP8_WAVES(6)
fp8_b4_out_hc_inject_rmsnorm_kernel(GemvParams out, uint16_t* __restrict__ hyper,
                                    const uint16_t* __restrict__ inject_logits, int ld_inj,
                                    const uint16_t* __restrict__ next_gain,
                                    uint16_t* __restrict__ hc_norm_out,
                                    float eps, float gain_bias,
                                    Fp8GridSync* sync, uint32_t nb) {
  static_assert(kThreads == 256 && kWarps == 8 && TS_WARP_SIZE == 32);
  const int bid = static_cast<int>(ts_block_x());
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // Phase 1: out_proj [2048, 4096] for B = 4 tokens (8 warps/blk x 2 rows/warp = 16 rows/blk -> 128 blocks).
  for (int blk = bid; blk < 128; blk += static_cast<int>(nb)) {
    fp8_gemv_mr_hip<4, 2, true, false, false, 0, IS_Q8>(out, blk);
  }

  fp8_grid_sync(sync, nb);

  // Phase 2: 16 blocks in parallel (t = bid >> 2 in 0..3, c = bid & 3 in 0..3).
  if (bid < 16) {
    const int t = bid >> 2;
    const int c = bid & 3;
    const float logit = dev::from_bf16(inject_logits[static_cast<size_t>(t) * ld_inj + c]);
    const float w = 2.0f * (1.0f / (1.0f + __expf(-logit * 0.25f)));
    const size_t stream_base = (static_cast<size_t>(t) * 4u + static_cast<size_t>(c)) * 2048u;
    const size_t gain_base = static_cast<size_t>(c) * 2048u;
    uint4* hp4 = reinterpret_cast<uint4*>(hyper + stream_base);
    const uint4* sp4 = reinterpret_cast<const uint4*>(
        static_cast<const uint16_t*>(out.y) + static_cast<size_t>(t) * out.ldy);
    const uint4* gp4 = reinterpret_cast<const uint4*>(next_gain + gain_base);
    uint4* op4 = reinterpret_cast<uint4*>(hc_norm_out + stream_base);

    const uint4 hv = hp4[tid];
    const uint4 sv = sp4[tid];
    const uint4 gv = gp4[tid];
    uint4 r;
    r.x = fp8_pack_bf16x2(fmaf(w, __uint_as_float(sv.x << 16), __uint_as_float(hv.x << 16)),
                          fmaf(w, __uint_as_float(sv.x & 0xffff0000u), __uint_as_float(hv.x & 0xffff0000u)));
    r.y = fp8_pack_bf16x2(fmaf(w, __uint_as_float(sv.y << 16), __uint_as_float(hv.y << 16)),
                          fmaf(w, __uint_as_float(sv.y & 0xffff0000u), __uint_as_float(hv.y & 0xffff0000u)));
    r.z = fp8_pack_bf16x2(fmaf(w, __uint_as_float(sv.z << 16), __uint_as_float(hv.z << 16)),
                          fmaf(w, __uint_as_float(sv.z & 0xffff0000u), __uint_as_float(hv.z & 0xffff0000u)));
    r.w = fp8_pack_bf16x2(fmaf(w, __uint_as_float(sv.w << 16), __uint_as_float(hv.w << 16)),
                          fmaf(w, __uint_as_float(sv.w & 0xffff0000u), __uint_as_float(hv.w & 0xffff0000u)));
    hp4[tid] = r;

    const float v0 = __uint_as_float(r.x << 16), v1 = __uint_as_float(r.x & 0xffff0000u);
    const float v2 = __uint_as_float(r.y << 16), v3 = __uint_as_float(r.y & 0xffff0000u);
    const float v4 = __uint_as_float(r.z << 16), v5 = __uint_as_float(r.z & 0xffff0000u);
    const float v6 = __uint_as_float(r.w << 16), v7 = __uint_as_float(r.w & 0xffff0000u);
    const float ss = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3,
                     fmaf(v4, v4, fmaf(v5, v5, fmaf(v6, v6, v7 * v7)))))));
    TS_SHARED float red[kWarps];
    const float wsum = ts_warp_sum(ss);
    if (!lane) red[warp] = wsum;
    ts_barrier();
    const float total = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
    const float inv = rsqrtf(total * (1.0f / 2048.0f) + eps);

    uint4 ov;
    ov.x = fp8_pack_bf16x2(v0 * inv * (gain_bias + __uint_as_float(gv.x << 16)),
                           v1 * inv * (gain_bias + __uint_as_float(gv.x & 0xffff0000u)));
    ov.y = fp8_pack_bf16x2(v2 * inv * (gain_bias + __uint_as_float(gv.y << 16)),
                           v3 * inv * (gain_bias + __uint_as_float(gv.y & 0xffff0000u)));
    ov.z = fp8_pack_bf16x2(v4 * inv * (gain_bias + __uint_as_float(gv.z << 16)),
                           v5 * inv * (gain_bias + __uint_as_float(gv.z & 0xffff0000u)));
    ov.w = fp8_pack_bf16x2(v6 * inv * (gain_bias + __uint_as_float(gv.w << 16)),
                           v7 * inv * (gain_bias + __uint_as_float(gv.w & 0xffff0000u)));
    op4[tid] = ov;
  }
}

// Phase 4 B=4 spec-verify cooperative megakernel on gfx1201:
// Shared SwiGLU [512,2048] + BF16 router [257,2048] (B=4) -> grid barrier ->
// 4-block top-8 ranking + staged shared_down [2048,512] (B=4).
// Total LDS: 17984 B (16384 B shared union across Phase 1 GLU/router and Phase 2 down + 1600 B rank_router_top8).
template <bool IS_Q8 = false>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kThreads) TS_FP8_WAVES(4)
fp8_b4_shared_rtr_down_fused_kernel(GemvParams glu, const uint16_t* __restrict__ router,
                                    uint16_t* __restrict__ logits, int ld_logits,
                                    GemvParams down, int32_t* __restrict__ topk_ids,
                                    float* __restrict__ topk_weights, int norm,
                                    Fp8GridSync* sync, uint32_t nb) {
  static_assert(kThreads == 256 && kWarps == 8 && TS_WARP_SIZE == 32);
  constexpr int vec = 128;  // K = 2048 / 16
  TS_SHARED union {
    dev::u32x4 planes[2 * 4 * vec];     // 16384 B: Phase 1 GLU X staging (4 x 2048 half2)
    dev::u32x4 down_planes[2 * 4][32];  // 4096 B: Phase 2 shared_down X staging (4 x 512 half2)
    struct {
      float partial[2][4][8];
      float partial256[4][4];
    } rtr;
  } smem;

  const int bid = static_cast<int>(ts_block_x());
  const int tid = static_cast<int>(ts_thread_x());

  // Phase 1: exact fp8_shared_gate_router_batch_kernel<4, IS_Q8> across blocks 0..127.
  bool planes_staged = false;
  for (int blk = bid; blk < 128; blk += static_cast<int>(nb)) {
    if (blk < 64) {
      const int lane = tid & 31;
      const int warp = tid >> 5;
      int row = blk * 8 + warp;
#if defined(__HIP_DEVICE_COMPILE__)
      row = __builtin_amdgcn_readfirstlane(row);
#endif
      if (!planes_staged) {
#pragma unroll
        for (int i = 0; i < 2 * 4 * vec; i += kThreads) {
          const int id = i + tid;
          const int b = id >> 8;
          const int j = id & 255;
          const auto q = reinterpret_cast<const dev::u32x4*>(glu.x + static_cast<size_t>(b) * glu.ldx)[j];
          dev::u32x4 h;
#pragma unroll
          for (int k = 0; k < 4; ++k) h[k] = ts_bit_cast<uint32_t>(bf16x2_to_h2(q[k]));
          smem.planes[(2 * b + (j & 1)) * vec + (j >> 1)] = h;
        }
      }
      const float sg =
          IS_Q8 ? 1.0f : (256.0f * (glu.row_scale ? glu.row_scale[row] : nvfp4_detail::segment_scale(glu.seg, row)));
      const float su =
          IS_Q8 ? 1.0f
                : (256.0f * (glu.row_scale_up ? glu.row_scale_up[row] : nvfp4_detail::segment_scale(glu.seg_up, row)));
      const uint16_t* sc_g = IS_Q8 ? (glu.q8_scales + static_cast<size_t>(row) * 64u) : nullptr;
      const uint16_t* sc_u = IS_Q8 ? (glu.q8_scales_up + static_cast<size_t>(row) * 64u) : nullptr;
      const auto* wg = reinterpret_cast<const dev::u32x4*>(glu.w) + static_cast<size_t>(row) * vec;
      const auto* wu = reinterpret_cast<const dev::u32x4*>(glu.w_up) + static_cast<size_t>(row) * vec;
      dev::u32x4 wg0 = ts_nt_load(wg + lane), wu0 = ts_nt_load(wu + lane);
      dev::u32x4 wg1 = ts_nt_load(wg + 32 + lane), wu1 = ts_nt_load(wu + 32 + lane);
      if (!planes_staged) {
        ts_barrier();
        planes_staged = true;
      }

      float acc_g[4]{}, acc_u[4]{};
#pragma unroll 1
      for (int it = 0; it < 4; ++it) {
        const int v = (it << 5) + lane;
        fp8_issue_before(wg0);
        fp8_issue_before(wu0);
        half2_t hg[8], hu[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if constexpr (IS_Q8) {
            i8x4_to_h2(wg0[i], &hg[2 * i], &hg[2 * i + 1]);
            i8x4_to_h2(wu0[i], &hu[2 * i], &hu[2 * i + 1]);
          } else {
            e4m3x4_to_h2(wg0[i], &hg[2 * i], &hg[2 * i + 1]);
            e4m3x4_to_h2(wu0[i], &hu[2 * i], &hu[2 * i + 1]);
          }
        }
        if (it + 2 < 4) {
          const int nv = ((it + 2) << 5) + lane;
          wg0 = ts_nt_load(wg + nv);
          wu0 = ts_nt_load(wu + nv);
        }
        const float qg = IS_Q8 ? q8_scale_f32(sc_g, v) : 1.0f;
        const float qu = IS_Q8 ? q8_scale_f32(sc_u, v) : 1.0f;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const auto q0 = smem.planes[(2 * b) * vec + v];
          const auto q1 = smem.planes[(2 * b + 1) * vec + v];
          if constexpr (IS_Q8) {
            float dg0 = 0.0f, dg1 = 0.0f, du0 = 0.0f, du1 = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const half2_t x0 = ts_bit_cast<half2_t>(q0[i]);
              const half2_t x1 = ts_bit_cast<half2_t>(q1[i]);
              dg0 = fp8_dot2(x0, hg[i], dg0);
              du0 = fp8_dot2(x0, hu[i], du0);
              dg1 = fp8_dot2(x1, hg[4 + i], dg1);
              du1 = fp8_dot2(x1, hu[4 + i], du1);
            }
            acc_g[b] = fmaf(dg0 + dg1, qg, acc_g[b]);
            acc_u[b] = fmaf(du0 + du1, qu, acc_u[b]);
          } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              const half2_t x0 = ts_bit_cast<half2_t>(q0[i]);
              const half2_t x1 = ts_bit_cast<half2_t>(q1[i]);
              acc_g[b] = fp8_dot2(x0, hg[i], acc_g[b]);
              acc_u[b] = fp8_dot2(x0, hu[i], acc_u[b]);
              acc_g[b] = fp8_dot2(x1, hg[4 + i], acc_g[b]);
              acc_u[b] = fp8_dot2(x1, hu[4 + i], acc_u[b]);
            }
          }
        }
        const auto tg = wg0; wg0 = wg1; wg1 = tg;
        const auto tu = wu0; wu0 = wu1; wu1 = tu;
      }
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const float g = IS_Q8 ? ts_warp_sum(acc_g[b]) : (ts_warp_sum(acc_g[b]) * sg);
        const float u = IS_Q8 ? ts_warp_sum(acc_u[b]) : (ts_warp_sum(acc_u[b]) * su);
        if (!lane) dev::store_elem(dev::DType::kBF16, glu.y, static_cast<size_t>(b) * glu.ldy + row, dev::silu(g) * u);
      }
    } else {
      const int half = tid >> 7;
      const int ltid = tid & 127;
      const int lwarp = ltid >> 5;
      const int lane = ltid & 31;
      const int r = 4 * (blk - 64) + 2 * half;
      const auto* wp = reinterpret_cast<const dev::u32x4*>(router) + static_cast<size_t>(r) * 256 + ltid;
      const dev::u32x4 w00 = ts_nt_load(wp);
      const dev::u32x4 w10 = ts_nt_load(wp + 256);
      const dev::u32x4 w01 = ts_nt_load(wp + 128);
      const dev::u32x4 w11 = ts_nt_load(wp + 384);
      float a[2][4]{};
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        const auto* xp = reinterpret_cast<const dev::u32x4*>(glu.x + static_cast<size_t>(b) * glu.ldx) + ltid;
        const auto x0 = xp[0];
        const auto x1 = xp[128];
        a[0][b] = router_bf16_dot8(w00, x0, a[0][b]);
        a[1][b] = router_bf16_dot8(w10, x0, a[1][b]);
        a[0][b] = router_bf16_dot8(w01, x1, a[0][b]);
        a[1][b] = router_bf16_dot8(w11, x1, a[1][b]);
      }
#pragma unroll
      for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const float sum = ts_warp_sum(a[j][b]);
          if (!lane) smem.rtr.partial[half][lwarp][j * 4 + b] = sum;
        }
      }
      ts_barrier();
      if (ltid < 8) {
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) sum += smem.rtr.partial[half][i][ltid];
        logits[static_cast<size_t>(ltid & 3) * ld_logits + r + (ltid >> 2)] = static_cast<uint16_t>(dev::to_bf16(sum));
      }
      if (blk == 127) {
        if (half == 1) {
          const auto* wp256 = reinterpret_cast<const dev::u32x4*>(router) + static_cast<size_t>(256) * 256 + ltid;
          const dev::u32x4 wa0 = ts_nt_load(wp256);
          const dev::u32x4 wa1 = ts_nt_load(wp256 + 128);
          float a256[4]{};
#pragma unroll
          for (int b = 0; b < 4; ++b) {
            const auto* xp = reinterpret_cast<const dev::u32x4*>(glu.x + static_cast<size_t>(b) * glu.ldx) + ltid;
            a256[b] = router_bf16_dot8(wa0, xp[0], a256[b]);
            a256[b] = router_bf16_dot8(wa1, xp[128], a256[b]);
          }
#pragma unroll
          for (int b = 0; b < 4; ++b) {
            const float sum = ts_warp_sum(a256[b]);
            if (!lane) smem.rtr.partial256[lwarp][b] = sum;
          }
        }
        ts_barrier();
        if (half == 1 && ltid < 4) {
          float sum = 0.0f;
#pragma unroll
          for (int i = 0; i < 4; ++i) sum += smem.rtr.partial256[i][ltid];
          logits[static_cast<size_t>(ltid) * ld_logits + 256] = static_cast<uint16_t>(dev::to_bf16(sum));
        }
      }
    }
    if (blk + static_cast<int>(nb) < 128) ts_barrier();
  }

  fp8_grid_sync(sync, nb);

  // Phase 2a: blocks 0..3 rank top-8 routed experts for tokens 0..3 in parallel.
  if (bid < 4) {
    rank_router_top8(logits + static_cast<size_t>(bid) * ld_logits,
                     topk_ids + bid * 8, topk_weights + bid * 8, norm);
  }

  // Phase 2b: stage down.x (4 x 512 BF16 -> half2) once into smem.down_planes (4 KB),
  // then project all 128 tiles of shared_down [2048, 512] across all nb blocks with zero inner barriers.
  {
    const int b_stage = tid >> 6;
    const int j_stage = tid & 63;
    const auto xq = reinterpret_cast<const dev::u32x4*>(down.x + static_cast<size_t>(b_stage) * down.ldx)[j_stage];
    dev::u32x4 xh;
#pragma unroll
    for (int i = 0; i < 4; ++i) xh[i] = ts_bit_cast<uint32_t>(bf16x2_to_h2(xq[i]));
    smem.down_planes[b_stage * 2 + (j_stage & 1)][j_stage >> 1] = xh;
  }
  ts_barrier();

  const int lane = tid & 31;
  const int warp = tid >> 5;
  for (int blk = bid; blk < 128; blk += static_cast<int>(nb)) {
    int row = 2 * (blk * 8 + warp);
#if defined(__HIP_DEVICE_COMPILE__)
    row = __builtin_amdgcn_readfirstlane(row);
#endif
    const auto* w = reinterpret_cast<const dev::u32x4*>(down.w) + static_cast<size_t>(row) * 32u + lane;
    dev::u32x4 code[2] = {ts_nt_load(w), ts_nt_load(w + 32)};
    float scales[2];
    if constexpr (IS_Q8) {
#pragma unroll
      for (int r = 0; r < 2; ++r)
        scales[r] = q8_scale_f32(down.q8_scales + static_cast<size_t>(row + r) * 16u, lane);
    } else {
#pragma unroll
      for (int r = 0; r < 2; ++r)
        scales[r] = 256.0f * (down.row_scale ? down.row_scale[row + r] : nvfp4_detail::segment_scale(down.seg, row + r));
    }
    half2_t wh[2][8];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      fp8_issue_before(code[r]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if constexpr (IS_Q8) i8x4_to_h2(code[r][i], &wh[r][2 * i], &wh[r][2 * i + 1]);
        else e4m3x4_to_h2(code[r][i], &wh[r][2 * i], &wh[r][2 * i + 1]);
      }
    }
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const dev::u32x4 x0 = smem.down_planes[2 * b][lane];
      const dev::u32x4 x1 = smem.down_planes[2 * b + 1][lane];
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        float lo = 0.0f, hi = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          lo = fp8_dot2(ts_bit_cast<half2_t>(x0[i]), wh[r][i], lo);
          hi = fp8_dot2(ts_bit_cast<half2_t>(x1[i]), wh[r][i + 4], hi);
        }
        if constexpr (IS_Q8) {
          const float sum = ts_warp_sum((lo + hi) * scales[r]);
          if (!lane) dev::store_elem(dev::DType::kBF16, down.y, static_cast<size_t>(b) * down.ldy + row + r, sum);
        } else {
          const float sum = ts_warp_sum(lo + hi);
          if (!lane) dev::store_elem(dev::DType::kBF16, down.y, static_cast<size_t>(b) * down.ldy + row + r, sum * scales[r]);
        }
      }
    }
  }
}

}  // namespace fp8_detail
}  // namespace blocks
}  // namespace ts
