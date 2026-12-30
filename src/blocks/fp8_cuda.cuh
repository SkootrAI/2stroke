// NVIDIA CUDA / Blackwell sm_120a FP8 (E4M3FN) decode GEMV and small-N prefill GEMM kernels.
// Included from src/blocks/fp8.hip inside namespace ts::blocks and #if defined(TS_DEVICE_CUDA).
#pragma once

namespace fp8_cuda_detail {

// Scale activations by 2^-5 when converting BF16 -> FP16x2 so 4-term __hfma2 with E4M3 weights
// in [-448, 448] stays well inside FP16 max (65504) even for large outlier activations (|x| <= 1169),
// while preserving full BF16 precision down to |x| ~ 2e-4. Exact power of 2 -> zero rounding error
// when folded into the output row scale (* 32.0f).
constexpr float kFp8H2InvScale = 0.03125f;
constexpr float kFp8H2Scale = 32.0f;

TS_DEVICE uint4 fp8_ld_evict_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  uint4 v;
  asm("ld.global.L1::evict_first.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr));
  return v;
#else
  return __ldcs(ptr);
#endif
}

TS_DEVICE void e4m3x4_to_h2x2(uint32_t w32, __half2& h0, __half2& h1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t r0, r1;
  asm("{ .reg .b16 lo, hi;\n"
      "  mov.b32 {lo, hi}, %2;\n"
      "  cvt.rn.f16x2.e4m3x2 %0, lo;\n"
      "  cvt.rn.f16x2.e4m3x2 %1, hi; }\n"
      : "=r"(r0), "=r"(r1)
      : "r"(w32));
  h0 = *reinterpret_cast<const __half2*>(&r0);
  h1 = *reinterpret_cast<const __half2*>(&r1);
#else
  const uint16_t u0 = static_cast<uint16_t>(w32 & 0xffffu);
  const uint16_t u1 = static_cast<uint16_t>(w32 >> 16);
  const uint32_t lo0 = ((u0 & 0x7fu) << 7) | ((u0 & 0x80u) << 8) |
                       ((u0 & 0x7f00u) << 15) | ((u0 & 0x8000u) << 16);
  const uint32_t lo1 = ((u1 & 0x7fu) << 7) | ((u1 & 0x80u) << 8) |
                       ((u1 & 0x7f00u) << 15) | ((u1 & 0x8000u) << 16);
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&lo0));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&lo1));
  h0 = __floats2half2_rn(f0.x * 256.0f, f0.y * 256.0f);
  h1 = __floats2half2_rn(f1.x * 256.0f, f1.y * 256.0f);
#endif
}

TS_DEVICE __half2 bf16x2_to_scaled_h2(uint32_t b2) {
  return __floats2half2_rn(__uint_as_float(b2 << 16) * kFp8H2InvScale,
                           __uint_as_float(b2 & 0xffff0000u) * kFp8H2InvScale);
}

TS_DEVICE void load_x_scaled_h2_8(const uint16_t* xp, __half2 xh[8]) {
  const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(xp));
  const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
  xh[0] = bf16x2_to_scaled_h2(x0.x);
  xh[1] = bf16x2_to_scaled_h2(x0.y);
  xh[2] = bf16x2_to_scaled_h2(x0.z);
  xh[3] = bf16x2_to_scaled_h2(x0.w);
  xh[4] = bf16x2_to_scaled_h2(x1.x);
  xh[5] = bf16x2_to_scaled_h2(x1.y);
  xh[6] = bf16x2_to_scaled_h2(x1.z);
  xh[7] = bf16x2_to_scaled_h2(x1.w);
}

TS_DEVICE void decode_e4m3_16_h2(const uint4& wv, __half2 wh[8]) {
  e4m3x4_to_h2x2(wv.x, wh[0], wh[1]);
  e4m3x4_to_h2x2(wv.y, wh[2], wh[3]);
  e4m3x4_to_h2x2(wv.z, wh[4], wh[5]);
  e4m3x4_to_h2x2(wv.w, wh[6], wh[7]);
}

TS_DEVICE void decode_i8_16_h2(const uint4& wv, __half2 wh[8]) {
  ts_half2_v t0, t1;
  unpack::i8x4_to_h2(wv.x, &t0, &t1);
  wh[0] = ts_bit_cast<__half2>(t0);
  wh[1] = ts_bit_cast<__half2>(t1);
  unpack::i8x4_to_h2(wv.y, &t0, &t1);
  wh[2] = ts_bit_cast<__half2>(t0);
  wh[3] = ts_bit_cast<__half2>(t1);
  unpack::i8x4_to_h2(wv.z, &t0, &t1);
  wh[4] = ts_bit_cast<__half2>(t0);
  wh[5] = ts_bit_cast<__half2>(t1);
  unpack::i8x4_to_h2(wv.w, &t0, &t1);
  wh[6] = ts_bit_cast<__half2>(t0);
  wh[7] = ts_bit_cast<__half2>(t1);
}

// Exact FP32 fmaf 16-element dot product for decoded INT8 weights and BF16 activations (no __hfma2).
TS_DEVICE void fma_decoded_i8_16_f32(const __half2 wh[8], const uint16_t* xp, float& acc0, float& acc1) {
  const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(xp));
  const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
  const uint32_t xv0[4] = {x0.x, x0.y, x0.z, x0.w};
  const uint32_t xv1[4] = {x1.x, x1.y, x1.z, x1.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 w0 = __half22float2(wh[i]);
    acc0 = fmaf(__uint_as_float(xv0[i] << 16), w0.x, acc0);
    acc0 = fmaf(__uint_as_float(xv0[i] & 0xffff0000u), w0.y, acc0);
    const float2 w1 = __half22float2(wh[4 + i]);
    acc1 = fmaf(__uint_as_float(xv1[i] << 16), w1.x, acc1);
    acc1 = fmaf(__uint_as_float(xv1[i] & 0xffff0000u), w1.y, acc1);
  }
}

TS_DEVICE void fma_i8_16_f32(const uint4& wv, const uint16_t* xp, float& acc0, float& acc1) {
  __half2 wh[8];
  decode_i8_16_h2(wv, wh);
  fma_decoded_i8_16_f32(wh, xp, acc0, acc1);
}

TS_DEVICE void fma_decoded_16_h2(const __half2 wh[8], const __half2 xh[8], float& acc0, float& acc1) {
  __half2 s0 = __hmul2(wh[0], xh[0]);
  __half2 s1 = __hmul2(wh[4], xh[4]);
  s0 = __hfma2(wh[1], xh[1], s0);
  s1 = __hfma2(wh[5], xh[5], s1);
  s0 = __hfma2(wh[2], xh[2], s0);
  s1 = __hfma2(wh[6], xh[6], s1);
  s0 = __hfma2(wh[3], xh[3], s0);
  s1 = __hfma2(wh[7], xh[7], s1);

  const float2 f0 = __half22float2(s0);
  const float2 f1 = __half22float2(s1);
  acc0 += f0.x + f0.y;
  acc1 += f1.x + f1.y;
}

// 16-weight E4M3 dot product using PTX cvt.rn.f16x2.e4m3x2 + 2-way interleaved 4-term __hfma2
// with FP32 accumulation (cuts inner-loop ALU ~40% and halves x register footprint vs scalar FP32).
TS_DEVICE void fma_e4m3_16_h2(const uint4& wv, const __half2 xh[8], float& acc0, float& acc1) {
  __half2 wh[8];
  decode_e4m3_16_h2(wv, wh);
  fma_decoded_16_h2(wh, xh, acc0, acc1);
}

// Dequantize-once batched __hfma2 dot product for M=2..8: converts each E4M3 weight pair
// once to FP16x2 and reuses across all B tokens (splitting B=5..8 into two unrolled sub-batches).
template <int B>
TS_DEVICE void fma_e4m3_16_h2_batch(const uint4& wv, const __half2 xh[B][8], float acc0[B], float acc1[B]) {
  __half2 wh[8];
  decode_e4m3_16_h2(wv, wh);
  if constexpr (B <= 4) {
#pragma unroll
    for (int b = 0; b < B; ++b) fma_decoded_16_h2(wh, xh[b], acc0[b], acc1[b]);
  } else {
#pragma unroll
    for (int b = 0; b < 4; ++b) fma_decoded_16_h2(wh, xh[b], acc0[b], acc1[b]);
#pragma unroll
    for (int b = 4; b < B; ++b) fma_decoded_16_h2(wh, xh[b], acc0[b], acc1[b]);
  }
}

// Two-sub-batch dequantize-once dot product for B=5..8 across ROWS output rows.
// Decodes each row's uint4 weight vector to half2[8] once and reuses it across sub-batches
// 0..3 and 4..B-1 while keeping xh register footprint capped at B=4.
template <int B, int ROWS, typename LoadX>
TS_DEVICE void fma_e4m3_rows_batch_sub4(const uint4 wv[ROWS], LoadX&& load_x, float acc0[ROWS][B],
                                        float acc1[ROWS][B]) {
  static_assert(B > 4 && B <= 8);
  __half2 wh[ROWS][8];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) decode_e4m3_16_h2(wv[r], wh[r]);
  __half2 xh[4][8];
#pragma unroll
  for (int b = 0; b < 4; ++b) load_x(b, xh[b]);
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
#pragma unroll
    for (int b = 0; b < 4; ++b) fma_decoded_16_h2(wh[r], xh[b], acc0[r][b], acc1[r][b]);
  }
  constexpr int rem = B - 4;
#pragma unroll
  for (int b = 0; b < rem; ++b) load_x(4 + b, xh[b]);
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
#pragma unroll
    for (int b = 0; b < rem; ++b) fma_decoded_16_h2(wh[r], xh[b], acc0[r][4 + b], acc1[r][4 + b]);
  }
}

template <int B, typename LoadX>
TS_DEVICE void fma_e4m3_16_h2_batch_sub4(const uint4& wv, LoadX&& load_x, float acc0[B], float acc1[B]) {
  static_assert(B > 4 && B <= 8);
  __half2 wh[8];
  decode_e4m3_16_h2(wv, wh);
  __half2 xh[4][8];
#pragma unroll
  for (int b = 0; b < 4; ++b) load_x(b, xh[b]);
#pragma unroll
  for (int b = 0; b < 4; ++b) fma_decoded_16_h2(wh, xh[b], acc0[b], acc1[b]);
  constexpr int rem = B - 4;
#pragma unroll
  for (int b = 0; b < rem; ++b) load_x(4 + b, xh[b]);
#pragma unroll
  for (int b = 0; b < rem; ++b) fma_decoded_16_h2(wh, xh[b], acc0[4 + b], acc1[4 + b]);
}

// Small-K FP8 or split Q8_0 GEMV (k == 256, e.g. hc.up [8192, 256] called 80x/token):
// 16-lane half-warp per ROWS output rows -> 100% active lanes (exact 16 vec16), ZERO shared memory,
// 2x x-reuse per half-warp, 16-lane butterfly reduction.
template <int B, int ROWS, int WARPS, bool IS_Q8 = false>
TS_GLOBAL void TS_LAUNCH_BOUNDS(WARPS * 32) fp8_gemv_k256_cuda_kernel(fp8_detail::GemvParams p) {
  const int tid = static_cast<int>(ts_thread_x());
  const int half_warp = tid >> 4;   // 0 .. 2*WARPS-1
  const int slane = tid & 15;       // 0 .. 15 (exact 16 vec16 for k=256)
  const int row0 = (static_cast<int>(ts_block_x()) * (WARPS * 2) + half_warp) * ROWS;
  if (row0 >= p.n) return;

  uint4 wv[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    const int rr = (row0 + r < p.n) ? (row0 + r) : (p.n - 1);
    wv[r] = fp8_ld_evict_u4(reinterpret_cast<const uint4*>(p.w + static_cast<size_t>(rr) * 256) + slane);
  }

  float acc0[ROWS][B];
  float acc1[ROWS][B];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int b = 0; b < B; ++b) acc0[r][b] = acc1[r][b] = 0.0f;

  if constexpr (IS_Q8) {
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      const int rr = (row0 + r < p.n) ? (row0 + r) : (p.n - 1);
      const float qsc = unpack::q8_scale_f32(p.q8_scales + static_cast<size_t>(rr) * 8, slane);
      __half2 wh[8];
      decode_i8_16_h2(wv[r], wh);
#pragma unroll
      for (int b = 0; b < B; ++b) {
        const uint16_t* xp = p.x + static_cast<size_t>(b < p.nb ? b : p.nb - 1) * p.ldx + slane * 16;
        float d0 = 0.0f, d1 = 0.0f;
        fma_decoded_i8_16_f32(wh, xp, d0, d1);
        acc0[r][b] = fmaf(d0 + d1, qsc, acc0[r][b]);
      }
    }
  } else if constexpr (B == 1) {
    __half2 xh[8];
    load_x_scaled_h2_8(p.x + slane * 16, xh);
#pragma unroll
    for (int r = 0; r < ROWS; ++r) fma_e4m3_16_h2(wv[r], xh, acc0[r][0], acc1[r][0]);
  } else if constexpr (B <= 4) {
    __half2 xh[B][8];
#pragma unroll
    for (int b = 0; b < B; ++b) {
      const uint16_t* xp = p.x + static_cast<size_t>(b < p.nb ? b : p.nb - 1) * p.ldx + slane * 16;
      load_x_scaled_h2_8(xp, xh[b]);
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) fma_e4m3_16_h2_batch<B>(wv[r], xh, acc0[r], acc1[r]);
  } else {
    fma_e4m3_rows_batch_sub4<B, ROWS>(
        wv,
        [&](int b, __half2 xh[8]) {
          const uint16_t* xp = p.x + static_cast<size_t>(b < p.nb ? b : p.nb - 1) * p.ldx + slane * 16;
          load_x_scaled_h2_8(xp, xh);
        },
        acc0, acc1);
  }

#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    const int rr = row0 + r;
    if (rr >= p.n) break;
    const float sc =
        IS_Q8 ? 1.0f : ((p.row_scale ? p.row_scale[rr] : nvfp4_detail::segment_scale(p.seg, rr)) * kFp8H2Scale);
#pragma unroll
    for (int b = 0; b < B; ++b) {
      if (b >= p.nb) break;
      float vsum = IS_Q8 ? acc0[r][b] : (acc0[r][b] + acc1[r][b]);
      const unsigned hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
      vsum += __shfl_xor_sync(hmask, vsum, 8);
      vsum += __shfl_xor_sync(hmask, vsum, 4);
      vsum += __shfl_xor_sync(hmask, vsum, 2);
      vsum += __shfl_xor_sync(hmask, vsum, 1);
      if (slane == 0) {
        float val = IS_Q8 ? vsum : (vsum * sc);
        if (p.residual) val += dev::load_elem(p.y_type, p.residual, static_cast<size_t>(b) * p.ld_residual + rr);
        val = fp8_detail::apply_sq_relu_clamp(val, p.sq_relu_clamp);
        dev::store_elem(p.y_type, p.y, static_cast<size_t>(b) * p.ldy + rr, val);
      }
    }
  }
}

// Half-warp (16-lane) FP8 or split Q8_0 GEMV for K divisible by 256 and < 1024 (e.g. K=768 -> exact 3 iters/lane,
// 0% idle lanes, zero shared memory, zero barriers, 2-stage L1::evict_first.L2::256B prefetch).
template <int B, int ROWS, int WARPS, bool IS_Q8 = false>
TS_GLOBAL void TS_LAUNCH_BOUNDS(WARPS * 32) fp8_gemv_halfwarp_cuda_kernel(fp8_detail::GemvParams p) {
  const int tid = static_cast<int>(ts_thread_x());
  const int half_warp = tid >> 4;   // 0 .. 2*WARPS-1
  const int slane = tid & 15;       // 0 .. 15
  const int row0 = (static_cast<int>(ts_block_x()) * (WARPS * 2) + half_warp) * ROWS;
  if (row0 >= p.n) return;

  const size_t k_u4 = static_cast<size_t>(p.k >> 4);
  const size_t k_blk = static_cast<size_t>(p.k >> 5);
  const uint4* wbase = reinterpret_cast<const uint4*>(p.w + static_cast<size_t>(row0) * p.k);
  const uint16_t* scbase = IS_Q8 ? (p.q8_scales + static_cast<size_t>(row0) * k_blk) : nullptr;
  const bool full_rows = (row0 + ROWS <= p.n);
  auto load_w_row = [&](int r, int idx) -> uint4 {
    const int roff = (full_rows || row0 + r < p.n) ? r : (p.n - 1 - row0);
    return fp8_ld_evict_u4(wbase + static_cast<size_t>(roff) * k_u4 + idx);
  };
  auto load_sc_row = [&](int r, int idx) -> float {
    const int roff = (full_rows || row0 + r < p.n) ? r : (p.n - 1 - row0);
    return unpack::q8_scale_f32(scbase + static_cast<size_t>(roff) * k_blk, idx);
  };

  const uint16_t* xrow[B];
#pragma unroll
  for (int b = 0; b < B; ++b) xrow[b] = p.x + static_cast<size_t>(b < p.nb ? b : p.nb - 1) * p.ldx;

  float acc0[ROWS][B];
  float acc1[ROWS][B];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int b = 0; b < B; ++b) acc0[r][b] = acc1[r][b] = 0.0f;

  const int total_vec16 = p.k >> 4;
  int v = slane;
  if (v < total_vec16) {
    uint4 w_cur[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) w_cur[r] = load_w_row(r, v);

#pragma unroll 1
    for (; v < total_vec16; v += 16) {
      const int vn = v + 16;
      uint4 w_nxt[ROWS];
      if (vn < total_vec16) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) w_nxt[r] = load_w_row(r, vn);
      }
      if constexpr (IS_Q8) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
          const float qsc = load_sc_row(r, v);
          __half2 wh[8];
          decode_i8_16_h2(w_cur[r], wh);
#pragma unroll
          for (int b = 0; b < B; ++b) {
            float d0 = 0.0f, d1 = 0.0f;
            fma_decoded_i8_16_f32(wh, xrow[b] + v * 16, d0, d1);
            acc0[r][b] = fmaf(d0 + d1, qsc, acc0[r][b]);
          }
        }
      } else if constexpr (B == 1) {
        __half2 xh[8];
        load_x_scaled_h2_8(xrow[0] + v * 16, xh);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) fma_e4m3_16_h2(w_cur[r], xh, acc0[r][0], acc1[r][0]);
      } else if constexpr (B <= 4) {
        __half2 xh[B][8];
#pragma unroll
        for (int b = 0; b < B; ++b) load_x_scaled_h2_8(xrow[b] + v * 16, xh[b]);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) fma_e4m3_16_h2_batch<B>(w_cur[r], xh, acc0[r], acc1[r]);
      } else {
        fma_e4m3_rows_batch_sub4<B, ROWS>(
            w_cur, [&](int b, __half2 xh[8]) { load_x_scaled_h2_8(xrow[b] + v * 16, xh); }, acc0, acc1);
      }
      if (vn >= total_vec16) break;
#pragma unroll
      for (int r = 0; r < ROWS; ++r) w_cur[r] = w_nxt[r];
    }
  }

  const unsigned hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    const int rr = row0 + r;
    if (rr >= p.n) break;
    const float sc =
        IS_Q8 ? 1.0f : ((p.row_scale ? p.row_scale[rr] : nvfp4_detail::segment_scale(p.seg, rr)) * kFp8H2Scale);
#pragma unroll
    for (int b = 0; b < B; ++b) {
      if (b >= p.nb) break;
      float vsum = IS_Q8 ? acc0[r][b] : (acc0[r][b] + acc1[r][b]);
      vsum += __shfl_xor_sync(hmask, vsum, 8);
      vsum += __shfl_xor_sync(hmask, vsum, 4);
      vsum += __shfl_xor_sync(hmask, vsum, 2);
      vsum += __shfl_xor_sync(hmask, vsum, 1);
      if (slane == 0) {
        float val = IS_Q8 ? vsum : (vsum * sc);
        if (p.residual) val += dev::load_elem(p.y_type, p.residual, static_cast<size_t>(b) * p.ld_residual + rr);
        val = fp8_detail::apply_sq_relu_clamp(val, p.sq_relu_clamp);
        dev::store_elem(p.y_type, p.y, static_cast<size_t>(b) * p.ldy + rr, val);
      }
    }
  }
}

// Single-launch small-N FP8 or split Q8_0 GEMV (n <= 64, no scratch, no atomics, 1 block per row).
// Eliminates 3-kernel zero+splitk+finish launch latency for hyper_connection inject/down.
template <int B, int THREADS, bool IS_Q8 = false>
TS_GLOBAL void TS_LAUNCH_BOUNDS(THREADS) fp8_gemv_small_n_cuda_kernel(fp8_detail::GemvParams p) {
  constexpr int kWarps = THREADS / 32;
  TS_SHARED float part[kWarps][B];
  const int row = static_cast<int>(ts_block_x());
  if (row >= p.n) return;
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const uint4* wrow4 = reinterpret_cast<const uint4*>(p.w + static_cast<size_t>(row) * p.k);
  const uint16_t* scrow = IS_Q8 ? (p.q8_scales + static_cast<size_t>(row) * static_cast<size_t>(p.k >> 5)) : nullptr;
  const int total_vec16 = p.k >> 4;

  const uint16_t* xrow[B];
#pragma unroll
  for (int b = 0; b < B; ++b) xrow[b] = p.x + static_cast<size_t>(b < p.nb ? b : p.nb - 1) * p.ldx;

  float acc0[B], acc1[B];
#pragma unroll
  for (int b = 0; b < B; ++b) acc0[b] = acc1[b] = 0.0f;

  int v = tid;
  if (v < total_vec16) {
    uint4 w_cur = fp8_ld_evict_u4(wrow4 + v);
#pragma unroll 1
    for (; v < total_vec16; v += THREADS) {
      const int vn = v + THREADS;
      uint4 w_nxt = make_uint4(0, 0, 0, 0);
      if (vn < total_vec16) w_nxt = fp8_ld_evict_u4(wrow4 + vn);
      if constexpr (IS_Q8) {
        const float qsc = unpack::q8_scale_f32(scrow, v);
        __half2 wh[8];
        decode_i8_16_h2(w_cur, wh);
#pragma unroll
        for (int b = 0; b < B; ++b) {
          float d0 = 0.0f, d1 = 0.0f;
          fma_decoded_i8_16_f32(wh, xrow[b] + v * 16, d0, d1);
          acc0[b] = fmaf(d0 + d1, qsc, acc0[b]);
        }
      } else if constexpr (B == 1) {
        __half2 xh[8];
        load_x_scaled_h2_8(xrow[0] + v * 16, xh);
        fma_e4m3_16_h2(w_cur, xh, acc0[0], acc1[0]);
      } else if constexpr (B <= 4) {
        __half2 xh[B][8];
#pragma unroll
        for (int b = 0; b < B; ++b) load_x_scaled_h2_8(xrow[b] + v * 16, xh[b]);
        fma_e4m3_16_h2_batch<B>(w_cur, xh, acc0, acc1);
      } else {
        fma_e4m3_16_h2_batch_sub4<B>(
            w_cur, [&](int b, __half2 xh[8]) { load_x_scaled_h2_8(xrow[b] + v * 16, xh); }, acc0, acc1);
      }
      w_cur = w_nxt;
    }
  }

#pragma unroll
  for (int b = 0; b < B; ++b) {
    const float ws = ts_warp_sum(IS_Q8 ? acc0[b] : (acc0[b] + acc1[b]));
    if (lane == 0) part[warp][b] = ws;
  }
  ts_barrier();

  if (warp == 0 && lane < B && lane < p.nb) {
    float vsum = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) vsum += part[w][lane];
    const float sc =
        IS_Q8 ? 1.0f : ((p.row_scale ? p.row_scale[row] : nvfp4_detail::segment_scale(p.seg, row)) * kFp8H2Scale);
    float val = IS_Q8 ? vsum : (vsum * sc);
    if (p.residual) val += dev::load_elem(p.y_type, p.residual, static_cast<size_t>(lane) * p.ld_residual + row);
    val = fp8_detail::apply_sq_relu_clamp(val, p.sq_relu_clamp);
    dev::store_elem(p.y_type, p.y, static_cast<size_t>(lane) * p.ldy + row, val);
  }
}

// Multi-row x-reusing FP8 GEMV for ks_shift == 0, glu == 0 (zero shared memory, zero barriers,
// 2-stage L1::evict_first.L2::256B prefetch + FP16x2 __hfma2).
// Each warp computes ROWS output rows while loading and converting x to half2 ONCE.
template <int B, int ROWS, int WARPS, bool IS_Q8 = false>
TS_DEVICE void fp8_gemv_multirow_rows(fp8_detail::GemvParams p, int block) {
  const int lane = static_cast<int>(ts_lane());
  const int warp = (WARPS == 1) ? 0 : static_cast<int>(ts_warp());
  const int row0 = (block * WARPS + warp) * ROWS;
  if (row0 >= p.n) return;

  const size_t k_u4 = static_cast<size_t>(p.k >> 4);
  const size_t k_blk = static_cast<size_t>(p.k >> 5);
  const uint4* wbase = reinterpret_cast<const uint4*>(p.w + static_cast<size_t>(row0) * p.k);
  const uint16_t* scbase = IS_Q8 ? (p.q8_scales + static_cast<size_t>(row0) * k_blk) : nullptr;
  const bool full_rows = (row0 + ROWS <= p.n);
  auto load_w_row = [&](int r, int idx) -> uint4 {
    const int roff = (full_rows || row0 + r < p.n) ? r : (p.n - 1 - row0);
    return fp8_ld_evict_u4(wbase + static_cast<size_t>(roff) * k_u4 + idx);
  };
  auto load_sc_row = [&](int r, int idx) -> float {
    const int roff = (full_rows || row0 + r < p.n) ? r : (p.n - 1 - row0);
    return unpack::q8_scale_f32(scbase + static_cast<size_t>(roff) * k_blk, idx);
  };

  const uint16_t* xrow[B];
#pragma unroll
  for (int b = 0; b < B; ++b) xrow[b] = p.x + static_cast<size_t>(b < p.nb ? b : p.nb - 1) * p.ldx;

  float acc0[ROWS][B];
  float acc1[ROWS][B];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int b = 0; b < B; ++b) acc0[r][b] = acc1[r][b] = 0.0f;

  const int total_vec16 = p.k >> 4;
  int v = lane;
  if (v < total_vec16) {
    uint4 w_cur[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) w_cur[r] = load_w_row(r, v);

#pragma unroll 1
    for (; v < total_vec16; v += 32) {
      const int vn = v + 32;
      uint4 w_nxt[ROWS];
      if (vn < total_vec16) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) w_nxt[r] = load_w_row(r, vn);
      }
      if constexpr (IS_Q8) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
          const float qsc = load_sc_row(r, v);
          __half2 wh[8];
          decode_i8_16_h2(w_cur[r], wh);
#pragma unroll
          for (int b = 0; b < B; ++b) {
            float d0 = 0.0f, d1 = 0.0f;
            fma_decoded_i8_16_f32(wh, xrow[b] + v * 16, d0, d1);
            acc0[r][b] = fmaf(d0 + d1, qsc, acc0[r][b]);
          }
        }
      } else if constexpr (B == 1) {
        __half2 xh[8];
        load_x_scaled_h2_8(xrow[0] + v * 16, xh);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) fma_e4m3_16_h2(w_cur[r], xh, acc0[r][0], acc1[r][0]);
      } else if constexpr (B <= 4) {
        __half2 xh[B][8];
#pragma unroll
        for (int b = 0; b < B; ++b) load_x_scaled_h2_8(xrow[b] + v * 16, xh[b]);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) fma_e4m3_16_h2_batch<B>(w_cur[r], xh, acc0[r], acc1[r]);
      } else {
        fma_e4m3_rows_batch_sub4<B, ROWS>(
            w_cur, [&](int b, __half2 xh[8]) { load_x_scaled_h2_8(xrow[b] + v * 16, xh); }, acc0, acc1);
      }
      if (vn >= total_vec16) break;
#pragma unroll
      for (int r = 0; r < ROWS; ++r) w_cur[r] = w_nxt[r];
    }
  }

#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    const int rr = row0 + r;
    if (rr >= p.n) break;
    const float sc =
        IS_Q8 ? 1.0f : ((p.row_scale ? p.row_scale[rr] : nvfp4_detail::segment_scale(p.seg, rr)) * kFp8H2Scale);
#pragma unroll
    for (int b = 0; b < B; ++b) {
      if (b >= p.nb) break;
      const float vsum = ts_warp_sum(IS_Q8 ? acc0[r][b] : (acc0[r][b] + acc1[r][b]));
      if (lane == 0) {
        float val = IS_Q8 ? vsum : (vsum * sc);
        if (p.residual) val += dev::load_elem(p.y_type, p.residual, static_cast<size_t>(b) * p.ld_residual + rr);
        val = fp8_detail::apply_sq_relu_clamp(val, p.sq_relu_clamp);
        dev::store_elem(p.y_type, p.y, static_cast<size_t>(b) * p.ldy + rr, val);
      }
    }
  }
}

template <int B, int ROWS, int WARPS, bool IS_Q8 = false>
TS_GLOBAL void TS_LAUNCH_BOUNDS(WARPS * 32) fp8_gemv_multirow_cuda_kernel(fp8_detail::GemvParams p) {
  fp8_gemv_multirow_rows<B, ROWS, WARPS, IS_Q8>(p, static_cast<int>(ts_block_x()));
}

// Single-token FP8 or split Q8_0 rows. Read tile pairs in the original accumulation order.
template <int K, bool Head = false, bool IS_Q8 = false>
TS_DEVICE void fp8_pair_row(fp8_detail::GemvParams p, int row) {
  static_assert(K == 2048 || (K == 4096 && !Head));
  // The LM head reuses each activation pair across two FP32 logits.
  constexpr int rows = Head ? 2 : 1;
  constexpr int stride = K / 16;
  constexpr int sc_stride = K / 32;
  const int lane = static_cast<int>(ts_lane());
  const uint4* w = reinterpret_cast<const uint4*>(p.w) + row * stride;
  const uint16_t* sc_base = IS_Q8 ? (p.q8_scales + static_cast<size_t>(row) * sc_stride) : nullptr;
  float acc0[rows] = {}, acc1[rows] = {}, scale[rows];
  if constexpr (!IS_Q8) {
#pragma unroll
    for (int r = 0; r < rows; ++r)
      scale[r] = (p.row_scale ? p.row_scale[row + r] : nvfp4_detail::segment_scale(p.seg, row + r)) * kFp8H2Scale;
  }
#pragma unroll
  for (int pair = 0; pair < K / 1024; ++pair) {
    const int v = lane + 64 * pair;
    uint4 a[rows], b[rows];
#pragma unroll
    for (int r = 0; r < rows; ++r) {
      a[r] = fp8_ld_evict_u4(w + r * stride + v);
      b[r] = fp8_ld_evict_u4(w + r * stride + v + 32);
    }
    if constexpr (IS_Q8) {
#pragma unroll
      for (int r = 0; r < rows; ++r) {
        const float sca = unpack::q8_scale_f32(sc_base + r * sc_stride, v);
        const float scb = unpack::q8_scale_f32(sc_base + r * sc_stride, v + 32);
        float da0 = 0.0f, da1 = 0.0f, db0 = 0.0f, db1 = 0.0f;
        fma_i8_16_f32(a[r], p.x + v * 16, da0, da1);
        fma_i8_16_f32(b[r], p.x + (v + 32) * 16, db0, db1);
        acc0[r] = fmaf(da0 + da1, sca, acc0[r]);
        acc1[r] = fmaf(db0 + db1, scb, acc1[r]);
      }
    } else {
      __half2 x0[8], x1[8];
      load_x_scaled_h2_8(p.x + v * 16, x0);
      load_x_scaled_h2_8(p.x + (v + 32) * 16, x1);
#pragma unroll
      for (int r = 0; r < rows; ++r) {
        fma_e4m3_16_h2(a[r], x0, acc0[r], acc1[r]);
        fma_e4m3_16_h2(b[r], x1, acc0[r], acc1[r]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < rows; ++r) {
    const float sum = ts_warp_sum(acc0[r] + acc1[r]);
    if (lane == 0) {
      float val = sum;
      if constexpr (!IS_Q8) val *= scale[r];
      dev::store_elem(Head ? dev::DType::kF32 : dev::DType::kBF16, p.y, row + r, val);
    }
  }
}

template <bool Head, bool IS_Q8 = false>
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) fp8_wide_pair_cuda_kernel(fp8_detail::GemvParams p) {
  const int warp = static_cast<int>(ts_block_x()) * 4 + static_cast<int>(ts_warp());
  fp8_pair_row<2048, Head, IS_Q8>(p, warp * (Head ? 2 : 1));
}

template <bool IS_Q8 = false>
TS_GLOBAL void TS_LAUNCH_BOUNDS(32) fp8_out_pair_cuda_kernel(fp8_detail::GemvParams p) {
  fp8_pair_row<4096, false, IS_Q8>(p, static_cast<int>(ts_block_x()));
}

// One block per BF16 A/B row, then four FP8 or split Q8_0 QKVZ rows per block.
// Use the standalone BF16 planner's K slices, even when a warp handles several slices.
template <int B, bool IS_Q8 = false>
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) fp8_gdn_proj_kernel(
    fp8_detail::GemvParams p, const uint16_t* ab, uint16_t* y_ab, int ld_ab) {
  static_assert((B == 1 || B == 3) && TS_WARP_SIZE == 32);
  constexpr bool Pair = (B == 1);
  constexpr int warps = 4;
  constexpr int ks = B == 1 ? 8 : 4;
  constexpr int chunks = 256 / ks;
  const int block = static_cast<int>(ts_block_x());
  if (block >= 64) {
    if constexpr (Pair)
      fp8_pair_row<2048, false, IS_Q8>(p, (block - 64) * 4 + static_cast<int>(ts_warp()));
    else
      fp8_gemv_multirow_rows<B, 1, warps, IS_Q8>(p, block - 64);
    return;
  }

  const int lane = static_cast<int>(ts_lane());
  const int warp = static_cast<int>(ts_warp());
  TS_SHARED float partial[ks][B];
#pragma unroll
  for (int slice = warp; slice < ks; slice += warps) {
    float acc[B] = {};
#pragma unroll
    for (int i = 0; i < chunks; i += TS_WARP_SIZE) {
      const int v = slice * chunks + i + lane;
      const dev::u32x4 w = reinterpret_cast<const dev::u32x4*>(ab)[block * 256 + v];
#pragma unroll
      for (int b = 0; b < B; ++b) {
        const dev::u32x4 x = reinterpret_cast<const dev::u32x4*>(p.x + static_cast<size_t>(b) * p.ldx)[v];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          acc[b] = fmaf(dev::from_bf16(w[j]), dev::from_bf16(x[j]), acc[b]);
          acc[b] = fmaf(dev::from_bf16(w[j] >> 16), dev::from_bf16(x[j] >> 16), acc[b]);
        }
      }
    }
#pragma unroll
    for (int b = 0; b < B; ++b) {
      const float sum = ts_warp_sum(acc[b]);
      if (lane == 0) partial[slice][b] = sum;
    }
  }
  ts_barrier();
  if (warp == 0 && lane < B) {
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < ks; ++j) sum += partial[j][lane];
    y_ab[static_cast<size_t>(lane) * ld_ab + block] = static_cast<uint16_t>(dev::to_bf16(sum));
  }
}

// Zero-barrier, zero-smem fused SwiGLU FP8 or split Q8_0 GEMV for N >= 768 (e.g. shared_mlp gate_up [1024, 2048]):
// Each warp computes BOTH gate and up for 1 output row while loading and converting x ONCE (2x x-reuse,
// 2x weight MLP, 2-stage L1::evict_first.L2::256B prefetch, no __syncthreads()).
template <int B, int WARPS, bool IS_Q8 = false>
TS_GLOBAL void TS_LAUNCH_BOUNDS(WARPS * 32) fp8_gemv_glu_cuda_kernel(fp8_detail::GemvParams p) {
  const int lane = static_cast<int>(ts_lane());
  const int warp = (WARPS == 1) ? 0 : static_cast<int>(ts_warp());
  const int rr = static_cast<int>(ts_block_x()) * WARPS + warp;
  if (rr >= p.n) return;

  const uint4* wg4 = reinterpret_cast<const uint4*>(p.w + static_cast<size_t>(rr) * p.k);
  const uint4* wu4 = reinterpret_cast<const uint4*>(p.w_up + static_cast<size_t>(rr) * p.k);
  const size_t k_blk = static_cast<size_t>(p.k >> 5);
  const uint16_t* scg = IS_Q8 ? (p.q8_scales + static_cast<size_t>(rr) * k_blk) : nullptr;
  const uint16_t* scu = IS_Q8 ? (p.q8_scales_up + static_cast<size_t>(rr) * k_blk) : nullptr;

  const uint16_t* xrow[B];
#pragma unroll
  for (int b = 0; b < B; ++b) xrow[b] = p.x + static_cast<size_t>(b < p.nb ? b : p.nb - 1) * p.ldx;

  float ag0[B], ag1[B], au0[B], au1[B];
#pragma unroll
  for (int b = 0; b < B; ++b) ag0[b] = ag1[b] = au0[b] = au1[b] = 0.0f;

  const int total_vec16 = p.k >> 4;
  int v = lane;
  if (v < total_vec16) {
    uint4 wg_cur = fp8_ld_evict_u4(wg4 + v);
    uint4 wu_cur = fp8_ld_evict_u4(wu4 + v);

#pragma unroll 1
    for (; v < total_vec16; v += 32) {
      const int vn = v + 32;
      uint4 wg_nxt = make_uint4(0, 0, 0, 0);
      uint4 wu_nxt = make_uint4(0, 0, 0, 0);
      if (vn < total_vec16) {
        wg_nxt = fp8_ld_evict_u4(wg4 + vn);
        wu_nxt = fp8_ld_evict_u4(wu4 + vn);
      }
      if constexpr (IS_Q8) {
        const float qscg = unpack::q8_scale_f32(scg, v);
        const float qscu = unpack::q8_scale_f32(scu, v);
        __half2 wgh[8], wuh[8];
        decode_i8_16_h2(wg_cur, wgh);
        decode_i8_16_h2(wu_cur, wuh);
#pragma unroll
        for (int b = 0; b < B; ++b) {
          float dg0 = 0.0f, dg1 = 0.0f, du0 = 0.0f, du1 = 0.0f;
          fma_decoded_i8_16_f32(wgh, xrow[b] + v * 16, dg0, dg1);
          fma_decoded_i8_16_f32(wuh, xrow[b] + v * 16, du0, du1);
          ag0[b] = fmaf(dg0 + dg1, qscg, ag0[b]);
          au0[b] = fmaf(du0 + du1, qscu, au0[b]);
        }
      } else if constexpr (B == 1) {
        __half2 xh[8];
        load_x_scaled_h2_8(xrow[0] + v * 16, xh);
        fma_e4m3_16_h2(wg_cur, xh, ag0[0], ag1[0]);
        fma_e4m3_16_h2(wu_cur, xh, au0[0], au1[0]);
      } else if constexpr (B <= 4) {
        __half2 xh[B][8];
#pragma unroll
        for (int b = 0; b < B; ++b) load_x_scaled_h2_8(xrow[b] + v * 16, xh[b]);
        fma_e4m3_16_h2_batch<B>(wg_cur, xh, ag0, ag1);
        fma_e4m3_16_h2_batch<B>(wu_cur, xh, au0, au1);
      } else {
        __half2 wg_h[8], wu_h[8];
        decode_e4m3_16_h2(wg_cur, wg_h);
        decode_e4m3_16_h2(wu_cur, wu_h);
        __half2 xh[4][8];
#pragma unroll
        for (int b = 0; b < 4; ++b) load_x_scaled_h2_8(xrow[b] + v * 16, xh[b]);
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          fma_decoded_16_h2(wg_h, xh[b], ag0[b], ag1[b]);
          fma_decoded_16_h2(wu_h, xh[b], au0[b], au1[b]);
        }
        constexpr int rem = B - 4;
#pragma unroll
        for (int b = 0; b < rem; ++b) load_x_scaled_h2_8(xrow[4 + b] + v * 16, xh[b]);
#pragma unroll
        for (int b = 0; b < rem; ++b) {
          fma_decoded_16_h2(wg_h, xh[b], ag0[4 + b], ag1[4 + b]);
          fma_decoded_16_h2(wu_h, xh[b], au0[4 + b], au1[4 + b]);
        }
      }
      wg_cur = wg_nxt;
      wu_cur = wu_nxt;
    }
  }

  const float sc =
      IS_Q8 ? 1.0f : ((p.row_scale ? p.row_scale[rr] : nvfp4_detail::segment_scale(p.seg, rr)) * kFp8H2Scale);
  const float su =
      IS_Q8 ? 1.0f : ((p.row_scale_up ? p.row_scale_up[rr] : nvfp4_detail::segment_scale(p.seg_up, rr)) * kFp8H2Scale);
#pragma unroll
  for (int b = 0; b < B; ++b) {
    if (b >= p.nb) break;
    const float vgate = ts_warp_sum(IS_Q8 ? ag0[b] : (ag0[b] + ag1[b]));
    const float vup = ts_warp_sum(IS_Q8 ? au0[b] : (au0[b] + au1[b]));
    if (lane == 0) {
      float val = IS_Q8 ? (dev::silu(vgate) * vup) : (dev::silu(vgate * sc) * (vup * su));
      if (p.residual) val += dev::load_elem(p.y_type, p.residual, static_cast<size_t>(b) * p.ld_residual + rr);
      dev::store_elem(p.y_type, p.y, static_cast<size_t>(b) * p.ldy + rr, val);
    }
  }
}

// CTA 0 routes all 256 experts. Each remaining warp projects one K=512 row.
template <bool IS_Q8 = false>
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) fp8_router_down_kernel(fp8_detail::GemvParams p, const uint16_t* logits,
                                                           int32_t* ids, float* weights, int norm) {
  const int block = static_cast<int>(ts_block_x());
  if (block == 0) {
    moe_detail::topk_256_cuda<true>(logits, 256, ids, weights, 1, 256, 8, norm);
    return;
  }
  const int row = (block - 1) * 8 + static_cast<int>(ts_warp());
  const int lane = static_cast<int>(ts_lane());
  const uint4 w = fp8_ld_evict_u4(reinterpret_cast<const uint4*>(p.w) + row * 32 + lane);
  if constexpr (IS_Q8) {
    float a0 = 0.0f, a1 = 0.0f;
    fma_i8_16_f32(w, p.x + lane * 16, a0, a1);
    const float qsc = unpack::q8_scale_f32(p.q8_scales + static_cast<size_t>(row) * 16, lane);
    const float sum = ts_warp_sum((a0 + a1) * qsc);
    if (lane == 0) dev::store_elem(p.y_type, p.y, row, sum);
  } else {
    __half2 xh[8];
    load_x_scaled_h2_8(p.x + lane * 16, xh);
    float a0 = 0.0f, a1 = 0.0f;
    fma_e4m3_16_h2(w, xh, a0, a1);
    const float sc = (p.row_scale ? p.row_scale[row] : nvfp4_detail::segment_scale(p.seg, row)) * kFp8H2Scale;
    const float sum = ts_warp_sum(a0 + a1);
    if (lane == 0) dev::store_elem(p.y_type, p.y, row, sum * sc);
  }
}

// Three router CTAs use the same shuffle reduction as standalone batched top-k.
// Each remaining warp reuses one K=512 weight row across all three tokens.
template <bool ClearAccum, bool IS_Q8 = false>
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) fp8_router_down_t3_kernel(fp8_detail::GemvParams p, const uint16_t* logits,
                                                              int ld_logits, int32_t* ids, float* weights, int norm,
                                                              float* clear_accum) {
  const int block = static_cast<int>(ts_block_x());
  if constexpr (ClearAccum) {
    // Six extra blocks clear 3 * 2048 floats before the same-stream MoE down projection.
    if (block >= 259) {
      reinterpret_cast<float4*>(clear_accum)[(block - 259) * 256 + ts_thread_x()] =
          make_float4(0.f, 0.f, 0.f, 0.f);
      return;
    }
  }
  if (block < 3) {
    moe_detail::topk_256_cuda<false>(logits, ld_logits, ids, weights, 3, 256, 8, norm);
    return;
  }
  const int row = (block - 3) * 8 + static_cast<int>(ts_warp());
  const int lane = static_cast<int>(ts_lane());
  const uint4 w = fp8_ld_evict_u4(reinterpret_cast<const uint4*>(p.w) + row * 32 + lane);
  if constexpr (IS_Q8) {
    __half2 wh[8];
    decode_i8_16_h2(w, wh);
    const float qsc = unpack::q8_scale_f32(p.q8_scales + static_cast<size_t>(row) * 16, lane);
#pragma unroll
    for (int t = 0; t < 3; ++t) {
      float a0 = 0.0f, a1 = 0.0f;
      fma_decoded_i8_16_f32(wh, p.x + static_cast<size_t>(t) * p.ldx + lane * 16, a0, a1);
      const float sum = ts_warp_sum((a0 + a1) * qsc);
      if (lane == 0) dev::store_elem(p.y_type, p.y, static_cast<size_t>(t) * p.ldy + row, sum);
    }
  } else {
    __half2 xh[3][8];
#pragma unroll
    for (int t = 0; t < 3; ++t) load_x_scaled_h2_8(p.x + static_cast<size_t>(t) * p.ldx + lane * 16, xh[t]);
    float a0[3] = {}, a1[3] = {};
    fma_e4m3_16_h2_batch<3>(w, xh, a0, a1);
    const float sc = (p.row_scale ? p.row_scale[row] : nvfp4_detail::segment_scale(p.seg, row)) * kFp8H2Scale;
#pragma unroll
    for (int t = 0; t < 3; ++t) {
      const float sum = ts_warp_sum(a0[t] + a1[t]);
      if (lane == 0) dev::store_elem(p.y_type, p.y, static_cast<size_t>(t) * p.ldy + row, sum * sc);
    }
  }
}

// Split-K multi-row FP8 or split Q8_0 GEMV for small-medium N (e.g. 256..1024) and narrow SwiGLU projections on 188-SM Blackwell.
template <int B, int ROWS, int KS, int WARPS, bool GLU, bool FixedHC, bool PackHC = false, bool IS_Q8 = false>
TS_DEVICE void fp8_gemv_ksplit_rows(fp8_detail::GemvParams p, int block) {
  static_assert(!GLU || ROWS == 1, "GLU uses ROWS == 1");
  static_assert(!FixedHC || (KS == 8 && WARPS == 8 && ROWS == 1 && !GLU));
  static_assert(WARPS % KS == 0, "WARPS must be a multiple of KS");
  const int k = FixedHC ? 8192 : p.k;
  TS_SHARED float part[WARPS][ROWS][B];
  const int lane = static_cast<int>(ts_lane());
  const int warp = static_cast<int>(ts_warp());
  const int kslice = warp % KS;
  const int unit = warp / KS;
  constexpr int kUnits = WARPS / KS;
  const int mat = GLU ? (unit & 1) : 0;
  constexpr int kOuts = GLU ? (kUnits / 2) : (kUnits * ROWS);
  const int row0 = block * kOuts + (GLU ? (unit >> 1) : (unit * ROWS));

  const uint8_t* base_w = mat ? p.w_up : p.w;
  const uint4* wrow4[ROWS];
  const uint16_t* scrow[ROWS];
  const uint16_t* base_sc = IS_Q8 ? (mat ? p.q8_scales_up : p.q8_scales) : nullptr;
  const size_t k_blk = static_cast<size_t>(k >> 5);
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    const int rr = (row0 + r < p.n) ? (row0 + r) : (p.n - 1);
    wrow4[r] = reinterpret_cast<const uint4*>(base_w + static_cast<size_t>(rr) * k);
    if constexpr (IS_Q8) scrow[r] = base_sc + static_cast<size_t>(rr) * k_blk;
  }

  const int total_vec16 = k >> 4;
  const int per_slice = (total_vec16 + KS - 1) / KS;
  const int beg = kslice * per_slice;
  const int end = FixedHC ? beg + 64 : min(total_vec16, beg + per_slice);

  const uint16_t* xrow[B];
#pragma unroll
  for (int b = 0; b < B; ++b) xrow[b] = p.x + static_cast<size_t>(b < p.nb ? b : p.nb - 1) * p.ldx;

  float acc0[ROWS][B];
  float acc1[ROWS][B];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int b = 0; b < B; ++b) acc0[r][b] = acc1[r][b] = 0.0f;

  int v = beg + lane;
  if (v < end) {
    uint4 w_cur[ROWS];
    if constexpr (!FixedHC) {
#pragma unroll
      for (int r = 0; r < ROWS; ++r) w_cur[r] = fp8_ld_evict_u4(wrow4[r] + v);
    }

    // HC has exactly two 16-byte vectors per lane in each 1024-column slice.
#pragma unroll (FixedHC ? 2 : 1)
    for (; v < end; v += 32) {
      const int vn = v + 32;
      uint4 w_nxt[ROWS];
      if constexpr (FixedHC) {
        w_cur[0] = fp8_ld_evict_u4(wrow4[0] + v);
      } else if (vn < end) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) w_nxt[r] = fp8_ld_evict_u4(wrow4[r] + vn);
      }
      if constexpr (IS_Q8) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
          const float qsc = unpack::q8_scale_f32(scrow[r], v);
          __half2 wh[8];
          decode_i8_16_h2(w_cur[r], wh);
#pragma unroll
          for (int b = 0; b < B; ++b) {
            float d0 = 0.0f, d1 = 0.0f;
            fma_decoded_i8_16_f32(wh, xrow[b] + v * 16, d0, d1);
            acc0[r][b] = fmaf(d0 + d1, qsc, acc0[r][b]);
          }
        }
      } else if constexpr (B == 1) {
        __half2 xh[8];
        load_x_scaled_h2_8(xrow[0] + v * 16, xh);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) fma_e4m3_16_h2(w_cur[r], xh, acc0[r][0], acc1[r][0]);
      } else if constexpr (B <= 4) {
        __half2 xh[B][8];
#pragma unroll
        for (int b = 0; b < B; ++b) load_x_scaled_h2_8(xrow[b] + v * 16, xh[b]);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) fma_e4m3_16_h2_batch<B>(w_cur[r], xh, acc0[r], acc1[r]);
      } else {
        fma_e4m3_rows_batch_sub4<B, ROWS>(
            w_cur, [&](int b, __half2 xh[8]) { load_x_scaled_h2_8(xrow[b] + v * 16, xh); }, acc0, acc1);
      }
      if constexpr (!FixedHC) {
        if (vn >= end) break;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) w_cur[r] = w_nxt[r];
      }
    }
  }

#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
#pragma unroll
    for (int b = 0; b < B; ++b) {
      const float ws = ts_warp_sum(IS_Q8 ? acc0[r][b] : (acc0[r][b] + acc1[r][b]));
      if (lane == 0) part[warp][r][b] = ws;
    }
  }
  ts_barrier();

  if (kslice != 0 || mat != 0 || lane != 0) return;
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    const int rr = row0 + r;
    if (rr >= p.n) break;
    const float sc =
        IS_Q8 ? 1.0f : ((p.row_scale ? p.row_scale[rr] : nvfp4_detail::segment_scale(p.seg, rr)) * kFp8H2Scale);
    const float su =
        (GLU && !IS_Q8)
            ? ((p.row_scale_up ? p.row_scale_up[rr] : nvfp4_detail::segment_scale(p.seg_up, rr)) * kFp8H2Scale)
            : 0.0f;
#pragma unroll
    for (int b = 0; b < B; ++b) {
      if (b >= p.nb) break;
      float vsum = 0.0f;
#pragma unroll
      for (int j = 0; j < KS; ++j) vsum += part[warp + j][r][b];
      float val = IS_Q8 ? vsum : (vsum * sc);
      if constexpr (GLU) {
        float u = 0.0f;
#pragma unroll
        for (int j = 0; j < KS; ++j) u += part[warp + KS + j][0][b];
        val = dev::silu(val) * (IS_Q8 ? u : (u * su));
      }
      if (p.residual) val += dev::load_elem(p.y_type, p.residual, static_cast<size_t>(b) * p.ld_residual + rr);
      if constexpr (PackHC) {
        static_assert(FixedHC && (B == 1 || B == 3));
        // Preserve both BF16 rounding steps. The last four rows are raw injection logits.
        uint16_t bits = static_cast<uint16_t>(dev::to_bf16(val));
        if (rr < 256) {
          const float v = __uint_as_float(static_cast<unsigned>(bits) << 16) * 0.25f;
          const uint16_t act = static_cast<uint16_t>(dev::to_bf16(dev::silu(v)));
          const float x = __uint_as_float(static_cast<unsigned>(act) << 16);
          bits = __half_as_ushort(__float2half_rn(IS_Q8 ? x : (x * kFp8H2InvScale)));
        }
        static_cast<uint16_t*>(p.y)[static_cast<size_t>(b) * p.ldy + rr] = bits;
      } else {
        if constexpr (!GLU) val = fp8_detail::apply_sq_relu_clamp(val, p.sq_relu_clamp);
        dev::store_elem(p.y_type, p.y, static_cast<size_t>(b) * p.ldy + rr, val);
      }
    }
  }
}

template <int B, int ROWS, int KS, int WARPS, bool GLU, bool FixedHC = false, bool PackHC = false, bool IS_Q8 = false>
TS_GLOBAL void TS_LAUNCH_BOUNDS(WARPS * 32) fp8_gemv_ksplit_cuda_kernel(fp8_detail::GemvParams p) {
  fp8_gemv_ksplit_rows<B, ROWS, KS, WARPS, GLU, FixedHC, PackHC, IS_Q8>(p, static_cast<int>(ts_block_x()));
}

// One CTA per SwiGLU row, followed by pairs of 128-thread router groups.
template <int B, bool IS_Q8 = false>
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) fp8_shared_gate_router_kernel(fp8_detail::GemvParams p, const uint16_t* router,
                                                                  uint16_t* logits, int ld_logits) {
  static_assert((B == 1 || B == 3) && TS_WARP_SIZE == 32);
  const int block = static_cast<int>(ts_block_x());
  if (block < 512) {
    fp8_gemv_ksplit_rows<B, 1, 4, 8, true, false, false, IS_Q8>(p, block);
  } else {
    qwen4_detail::router_sgate_rows<B, 2>(router, p.x, p.ldx, logits, ld_logits, B, 257, 2048, 2 * (block - 512));
  }
}

// Dual-format paired GEMV: block < bf16_blocks computes BF16 rows, remaining blocks compute FP8 or split Q8_0 rows.
template <int B, int BF16_KS, int FP8_KS, int FP8_ROWS, bool IS_Q8 = false>
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) fp8_bf16_paired_gemv_cuda_kernel(
    fp8_detail::GemvParams p, const uint16_t* w_bf16, int n_bf16, uint16_t* y_bf16, int ld_bf16, int bf16_blocks) {
  const int block = static_cast<int>(ts_block_x());
  if (block < bf16_blocks) {
    fp8_detail::bf16_paired_rows<B, BF16_KS, 4>(w_bf16, n_bf16, p.k, p.x, p.ldx, p.nb, y_bf16, ld_bf16, block);
    return;
  }
  if constexpr (FP8_KS == 1) {
    fp8_gemv_multirow_rows<B, FP8_ROWS, 4, IS_Q8>(p, block - bf16_blocks);
  } else {
    static_assert(FP8_ROWS == 1);
    fp8_gemv_ksplit_rows<B, 1, FP8_KS, 4, false, false, false, IS_Q8>(p, block - bf16_blocks);
  }
}

template <int B, bool IS_Q8 = false>
Status dispatch_fp8_bf16_paired_cuda_b(backend::Stream& s, const fp8_detail::GemvParams& p, const uint16_t* w_bf16,
                                       int n_bf16, uint16_t* y_bf16, int ld_bf16) {
  constexpr int kWarps = 4;
  constexpr int kLargeRows = (B <= 4) ? 2 : 1;
  if (n_bf16 <= 256) {
    const int bf16_blocks = n_bf16;  // BF16_KS = 4 -> 1 row/CTA
    if (p.n <= 1024) {
      const int fp8_blocks = p.n;    // FP8_KS = 4 -> 1 row/CTA
      return TS_LAUNCH((fp8_bf16_paired_gemv_cuda_kernel<B, 4, 4, 1, IS_Q8>), dim3(bf16_blocks + fp8_blocks),
                       dim3(128), 0, s, p, w_bf16, n_bf16, y_bf16, ld_bf16, bf16_blocks);
    }
    const int fp8_blocks = backend::div_up(p.n, kWarps * kLargeRows);
    return TS_LAUNCH((fp8_bf16_paired_gemv_cuda_kernel<B, 4, 1, kLargeRows, IS_Q8>), dim3(bf16_blocks + fp8_blocks),
                     dim3(128), 0, s, p, w_bf16, n_bf16, y_bf16, ld_bf16, bf16_blocks);
  }
  const int bf16_blocks = backend::div_up(n_bf16, 2);  // BF16_KS = 2 -> 2 rows/CTA
  if (p.n <= 1024) {
    const int fp8_blocks = p.n;  // FP8_KS = 4 -> 1 row/CTA
    return TS_LAUNCH((fp8_bf16_paired_gemv_cuda_kernel<B, 2, 4, 1, IS_Q8>), dim3(bf16_blocks + fp8_blocks), dim3(128),
                     0, s, p, w_bf16, n_bf16, y_bf16, ld_bf16, bf16_blocks);
  }
  const int fp8_blocks = backend::div_up(p.n, kWarps * kLargeRows);
  return TS_LAUNCH((fp8_bf16_paired_gemv_cuda_kernel<B, 2, 1, kLargeRows, IS_Q8>), dim3(bf16_blocks + fp8_blocks),
                   dim3(128), 0, s, p, w_bf16, n_bf16, y_bf16, ld_bf16, bf16_blocks);
}

inline Status launch_fp8_bf16_paired_cuda(backend::Stream& s, const fp8_detail::GemvParams& p, const uint16_t* w_bf16,
                                          int n_bf16, uint16_t* y_bf16, int ld_bf16) {
  if (p.q8_scales != nullptr) {
    if (p.nb == 1) return dispatch_fp8_bf16_paired_cuda_b<1, true>(s, p, w_bf16, n_bf16, y_bf16, ld_bf16);
    if (p.nb == 2) return dispatch_fp8_bf16_paired_cuda_b<2, true>(s, p, w_bf16, n_bf16, y_bf16, ld_bf16);
    if (p.nb == 3) return dispatch_fp8_bf16_paired_cuda_b<3, true>(s, p, w_bf16, n_bf16, y_bf16, ld_bf16);
    if (p.nb <= 4) return dispatch_fp8_bf16_paired_cuda_b<4, true>(s, p, w_bf16, n_bf16, y_bf16, ld_bf16);
    return dispatch_fp8_bf16_paired_cuda_b<8, true>(s, p, w_bf16, n_bf16, y_bf16, ld_bf16);
  }
  if (p.nb == 1) return dispatch_fp8_bf16_paired_cuda_b<1, false>(s, p, w_bf16, n_bf16, y_bf16, ld_bf16);
  if (p.nb == 2) return dispatch_fp8_bf16_paired_cuda_b<2, false>(s, p, w_bf16, n_bf16, y_bf16, ld_bf16);
  if (p.nb == 3) return dispatch_fp8_bf16_paired_cuda_b<3, false>(s, p, w_bf16, n_bf16, y_bf16, ld_bf16);
  if (p.nb <= 4) return dispatch_fp8_bf16_paired_cuda_b<4, false>(s, p, w_bf16, n_bf16, y_bf16, ld_bf16);
  return dispatch_fp8_bf16_paired_cuda_b<8, false>(s, p, w_bf16, n_bf16, y_bf16, ld_bf16);
}

// Small-N prefill GEMM (n <= 8, m >= 16, e.g. hc.inject [4096, 8192] x [4, 8192]):
// 4 warps/block -> 4 tokens/block -> 1024 blocks for M=4096, 2-stage L1::evict_first.L2::256B prefetch on X.
template <int MAX_N>
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) fp8_gemm_small_n_prefill_cuda_kernel(fp8_detail::GemmParams p) {
  const int warp = static_cast<int>(ts_warp());
  const int lane = static_cast<int>(ts_lane());
  const int tok = static_cast<int>(ts_block_x()) * 4 + warp;
  if (tok >= p.m) return;

  const uint4* xp4 = reinterpret_cast<const uint4*>(p.x + static_cast<size_t>(tok) * p.ldx);
  const int total_vec16 = p.k >> 4;

  const uint4* wcol[MAX_N];
#pragma unroll
  for (int c = 0; c < MAX_N; ++c) {
    const int cc = (c < p.n) ? c : (p.n - 1);
    wcol[c] = reinterpret_cast<const uint4*>(p.w + static_cast<size_t>(cc) * p.k);
  }

  float acc0[MAX_N];
  float acc1[MAX_N];
#pragma unroll
  for (int c = 0; c < MAX_N; ++c) acc0[c] = acc1[c] = 0.0f;

  int v = lane;
  if (v < total_vec16) {
    uint4 x0_cur = fp8_ld_evict_u4(xp4 + 2 * v);
    uint4 x1_cur = fp8_ld_evict_u4(xp4 + 2 * v + 1);
#pragma unroll 1
    for (; v < total_vec16; v += 32) {
      const int vn = v + 32;
      uint4 x0_nxt = make_uint4(0, 0, 0, 0);
      uint4 x1_nxt = make_uint4(0, 0, 0, 0);
      if (vn < total_vec16) {
        x0_nxt = fp8_ld_evict_u4(xp4 + 2 * vn);
        x1_nxt = fp8_ld_evict_u4(xp4 + 2 * vn + 1);
      }
      __half2 xh[8];
      xh[0] = bf16x2_to_scaled_h2(x0_cur.x);
      xh[1] = bf16x2_to_scaled_h2(x0_cur.y);
      xh[2] = bf16x2_to_scaled_h2(x0_cur.z);
      xh[3] = bf16x2_to_scaled_h2(x0_cur.w);
      xh[4] = bf16x2_to_scaled_h2(x1_cur.x);
      xh[5] = bf16x2_to_scaled_h2(x1_cur.y);
      xh[6] = bf16x2_to_scaled_h2(x1_cur.z);
      xh[7] = bf16x2_to_scaled_h2(x1_cur.w);

#pragma unroll
      for (int c = 0; c < MAX_N; ++c) {
        if (c < p.n) {
          const uint4 wv = __ldg(wcol[c] + v);
          fma_e4m3_16_h2(wv, xh, acc0[c], acc1[c]);
        }
      }
      x0_cur = x0_nxt;
      x1_cur = x1_nxt;
    }
  }

#pragma unroll
  for (int c = 0; c < MAX_N; ++c) {
    if (c < p.n) {
      const float vsum = ts_warp_sum(acc0[c] + acc1[c]);
      if (lane == 0) {
        const float sc = (p.row_scale ? p.row_scale[c] : nvfp4_detail::segment_scale(p.seg, c)) * kFp8H2Scale;
        float val = vsum * sc;
        if (p.residual) val += dev::load_elem(p.y_type, p.residual, static_cast<size_t>(tok) * p.ld_residual + c);
        val = fp8_detail::apply_sq_relu_clamp(val, p.sq_relu_clamp);
        dev::store_elem(p.y_type, p.y, static_cast<size_t>(tok) * p.ldy + c, val);
      }
    }
  }
}

template <int B, bool IS_Q8 = false>
Status dispatch_fp8_gemv_cuda_b(backend::Stream& s, const fp8_detail::GemvParams& p) {
  if (!p.glu && p.k == 256 && p.n >= 512) {
    // 16-lane half-warp, WARPS=2: ROWS=2 (8 rows/block) for B<=4, ROWS=1 (4 rows/block) for B>4 to avoid spills.
    constexpr int kRows = (B > 4) ? 1 : 2;
    const unsigned blocks = static_cast<unsigned>(backend::div_up(p.n, 4 * kRows));
    return TS_LAUNCH((fp8_gemv_k256_cuda_kernel<B, kRows, 2, IS_Q8>), dim3(blocks), dim3(64), 0, s, p);
  }
  if (!p.glu && p.n <= 64) {
    if (p.k >= 4096) {
      return TS_LAUNCH((fp8_gemv_small_n_cuda_kernel<B, 512, IS_Q8>), dim3(static_cast<unsigned>(p.n)), dim3(512), 0, s,
                       p);
    }
    return TS_LAUNCH((fp8_gemv_small_n_cuda_kernel<B, 256, IS_Q8>), dim3(static_cast<unsigned>(p.n)), dim3(256), 0, s,
                     p);
  }
  if (p.glu) {
    // Shared MLP gate_up (e.g. N=512/1024, K=2048) and larger GLU: zero-barrier, zero-smem, 2x x-reuse per warp.
    if (p.n >= 4096) {
      const unsigned blocks = static_cast<unsigned>(backend::div_up(p.n, 2));
      return TS_LAUNCH((fp8_gemv_glu_cuda_kernel<B, 2, IS_Q8>), dim3(blocks), dim3(64), 0, s, p);
    }
    if (p.n >= 768 && p.k >= 1024) {
      return TS_LAUNCH((fp8_gemv_glu_cuda_kernel<B, 1, IS_Q8>), dim3(static_cast<unsigned>(p.n)), dim3(32), 0, s, p);
    }
    if (p.n <= 1024) {
      return TS_LAUNCH((fp8_gemv_ksplit_cuda_kernel<B, 1, 4, 8, true, false, false, IS_Q8>),
                       dim3(static_cast<unsigned>(p.n)), dim3(256), 0, s, p);
    }
    const unsigned blocks = static_cast<unsigned>(backend::div_up(p.n, 2));
    return TS_LAUNCH((fp8_gemv_ksplit_cuda_kernel<B, 1, 2, 8, true, false, false, IS_Q8>), dim3(blocks), dim3(256), 0, s,
                     p);
  }
  // Small-K (e.g. shared_down [2048, 512]): exact 32 vec16 -> KS=1 (0 barrier, 100% active lanes).
  if (p.k <= 512 && p.n >= 512) {
    if constexpr (B == 1) {
      if (p.n >= 1536 && p.n <= 2560) {
        return TS_LAUNCH((fp8_gemv_multirow_cuda_kernel<1, 1, 1, IS_Q8>), dim3(static_cast<unsigned>(p.n)), dim3(32), 0,
                         s, p);
      }
    }
    const unsigned blocks = static_cast<unsigned>(backend::div_up(p.n, 4));
    return TS_LAUNCH((fp8_gemv_multirow_cuda_kernel<B, 1, 4, IS_Q8>), dim3(blocks), dim3(128), 0, s, p);
  }
  // Half-warp K (e.g. routed_up [3072, 768]): K divisible by 256 and < 1024 -> exact 16-lane iters,
  // 0% idle lanes, 64 threads/block (no 32-thread occupancy cap), 0 barrier, 0 smem.
  if (p.k < 1024 && (p.k % 256) == 0 && p.n >= 512) {
    if constexpr (B <= 4) {
      if (p.n >= 4096) {
        const unsigned blocks = static_cast<unsigned>(backend::div_up(p.n, 8));
        return TS_LAUNCH((fp8_gemv_halfwarp_cuda_kernel<B, 2, 2, IS_Q8>), dim3(blocks), dim3(64), 0, s, p);
      }
    }
    const unsigned blocks = static_cast<unsigned>(backend::div_up(p.n, 4));
    return TS_LAUNCH((fp8_gemv_halfwarp_cuda_kernel<B, 1, 2, IS_Q8>), dim3(blocks), dim3(64), 0, s, p);
  }
  if constexpr (B == 1) {
    if (p.nb == 1 && p.k == 2048 && !p.glu && !p.residual && p.sq_relu_clamp == 0.0f) {
      if (p.n == 9216 && p.y_type == dev::DType::kBF16)
        return TS_LAUNCH((fp8_wide_pair_cuda_kernel<false, IS_Q8>), dim3(9216 / 4), dim3(128), 0, s, p);
      if (p.n == 248080 && p.y_type == dev::DType::kF32)
        return TS_LAUNCH((fp8_wide_pair_cuda_kernel<true, IS_Q8>), dim3(248080 / 8), dim3(128), 0, s, p);
    }
  }
  // Very large N (e.g. lm_head 248K): 4 rows/warp for B=1 (4x x-reuse), 2 rows/warp for B=2..4, 1 row/warp for B>4.
  if (p.n >= 32768) {
    if constexpr (B == 1) {
      const unsigned blocks = static_cast<unsigned>(backend::div_up(p.n, 16));
      return TS_LAUNCH((fp8_gemv_multirow_cuda_kernel<1, 4, 4, IS_Q8>), dim3(blocks), dim3(128), 0, s, p);
    }
    constexpr int kRows = (B > 4) ? 1 : 2;
    const unsigned blocks = static_cast<unsigned>(backend::div_up(p.n, 4 * kRows));
    return TS_LAUNCH((fp8_gemv_multirow_cuda_kernel<B, kRows, 4, IS_Q8>), dim3(blocks), dim3(128), 0, s, p);
  }
  // Large N (e.g. qkvg+ab 18528, dense_w1/in_proj 12288, qkv 9216, PLE 8192):
  // For B=1 with N % 16 == 0 and K % 16 == 0, 4 rows/warp x 4 warps/block (16 rows/block, 128 threads,
  // 4x x-reuse, 4 uint4 weight loads in flight per warp). For B=2..4, keep 2 rows/warp; for B>4, cap at 1 row/warp.
  if (p.n >= 8192) {
    if constexpr (B == 1) {
      if ((p.n & 15) == 0) {
        const unsigned blocks = static_cast<unsigned>(p.n / 16);
        return TS_LAUNCH((fp8_gemv_multirow_cuda_kernel<1, 4, 4, IS_Q8>), dim3(blocks), dim3(128), 0, s, p);
      }
    }
    const unsigned blocks = static_cast<unsigned>(backend::div_up(p.n, 4));
    if constexpr (B > 4) {
      return TS_LAUNCH((fp8_gemv_multirow_cuda_kernel<B, 1, 4, IS_Q8>), dim3(blocks), dim3(128), 0, s, p);
    }
    if constexpr (B == 3) {
      // The same four rows per block, with one row's accumulators per warp.
      if (p.nb == 3 && p.k == 2048 && (p.n == 12288 || p.n == 9216))
        return TS_LAUNCH((fp8_gemv_multirow_cuda_kernel<3, 1, 4, IS_Q8>), dim3(blocks), dim3(128), 0, s, p);
    }
    return TS_LAUNCH((fp8_gemv_multirow_cuda_kernel<B, 2, 2, IS_Q8>), dim3(blocks), dim3(64), 0, s, p);
  }
  // Medium-large N (e.g. shared_w1 4096, 5120): 2 rows/warp, 2 warps/block (64 threads, avoids
  // 32-thread 50% occupancy cap on sm_120a) for B<=4; 1 row/warp x 4 warps/block for B>4.
  if (p.n >= 4096) {
    const unsigned blocks = static_cast<unsigned>(backend::div_up(p.n, 4));
    if constexpr (B > 4) {
      return TS_LAUNCH((fp8_gemv_multirow_cuda_kernel<B, 1, 4, IS_Q8>), dim3(blocks), dim3(128), 0, s, p);
    }
    return TS_LAUNCH((fp8_gemv_multirow_cuda_kernel<B, 2, 2, IS_Q8>), dim3(blocks), dim3(64), 0, s, p);
  }
  // Medium N (e.g. o_proj [2048, 4096], gdp wo [3072, 1536], shared_w2/MQA wo [3072, 4096],
  // dense_w2 [3072, 12288]):
  // For B=1 with N >= 2048: use 2 rows/warp x 2 warps/block (64 threads, 2x x-reuse, 0 barrier) for
  // K <= 4096, and KS=2 with 2 rows/warp (128 threads, 2x x-reuse) for K > 4096.
  // For B=1 with 1024 <= N < 2048: avoid 32-thread 50% occupancy cap via WARPS >= 2.
  if (p.n >= 1024) {
    if constexpr (B == 3) {
      // Preserve two rows per block and give each row an independent warp.
      if (p.nb == 3 && p.n == 2048 && (p.k == 2048 || p.k == 4096))
        return TS_LAUNCH((fp8_gemv_multirow_cuda_kernel<3, 1, 2, IS_Q8>), dim3(1024), dim3(64), 0, s, p);
    }
    if constexpr (B == 1) {
      if (p.n == 2048 && p.k == 4096 && p.nb == 1 && !p.glu && !p.residual && p.sq_relu_clamp == 0.0f &&
          p.y_type == dev::DType::kBF16)
        return TS_LAUNCH((fp8_out_pair_cuda_kernel<IS_Q8>), dim3(2048), dim3(32), 0, s, p);
      if (p.n >= 2048) {
        const unsigned blocks = static_cast<unsigned>(backend::div_up(p.n, 4));
        if (p.k > 4096) {
          return TS_LAUNCH((fp8_gemv_ksplit_cuda_kernel<1, 2, 2, 4, false, false, false, IS_Q8>), dim3(blocks),
                           dim3(128), 0, s, p);
        }
        return TS_LAUNCH((fp8_gemv_multirow_cuda_kernel<1, 2, 2, IS_Q8>), dim3(blocks), dim3(64), 0, s, p);
      }
      if (p.k >= 3072 && (p.k % 1024) == 0) {
        const unsigned blocks = static_cast<unsigned>(backend::div_up(p.n, 2));
        return TS_LAUNCH((fp8_gemv_ksplit_cuda_kernel<1, 1, 2, 4, false, false, false, IS_Q8>), dim3(blocks),
                         dim3(128), 0, s, p);
      }
      if (p.n >= 1536 || p.k <= 2048) {
        const unsigned blocks = static_cast<unsigned>(backend::div_up(p.n, 2));
        return TS_LAUNCH((fp8_gemv_multirow_cuda_kernel<1, 1, 2, IS_Q8>), dim3(blocks), dim3(64), 0, s, p);
      }
      const unsigned blocks = static_cast<unsigned>(backend::div_up(p.n, 2));
      return TS_LAUNCH((fp8_gemv_ksplit_cuda_kernel<1, 1, 2, 4, false, false, false, IS_Q8>), dim3(blocks), dim3(128),
                       0, s, p);
    }
    if constexpr (B > 4) {
      const unsigned blocks = static_cast<unsigned>(backend::div_up(p.n, 2));
      return TS_LAUNCH((fp8_gemv_multirow_cuda_kernel<B, 1, 2, IS_Q8>), dim3(blocks), dim3(64), 0, s, p);
    }
    const unsigned blocks = static_cast<unsigned>(backend::div_up(p.n, 4));
    return TS_LAUNCH((fp8_gemv_multirow_cuda_kernel<B, 2, 2, IS_Q8>), dim3(blocks), dim3(64), 0, s, p);
  }
  // Small-medium N with wide K (e.g. hc.down [256, 8192]): KS=8 (256 threads/block -> 2x warps/SM).
  if (p.k >= 4096) {
    if constexpr (B == 1 || B == 3) {
      // Qwen4 stacks 256 down rows and four injection rows.
      if (p.k == 8192 && p.n == 260 && p.nb == B && !p.residual && p.sq_relu_clamp == 0.0f &&
          p.y_type == dev::DType::kBF16)
        return TS_LAUNCH((fp8_gemv_ksplit_cuda_kernel<B, 1, 8, 8, false, true, false, IS_Q8>), dim3(260), dim3(256), 0,
                         s, p);
    }
    return TS_LAUNCH((fp8_gemv_ksplit_cuda_kernel<B, 1, 8, 8, false, false, false, IS_Q8>),
                     dim3(static_cast<unsigned>(p.n)), dim3(256), 0, s, p);
  }
  if constexpr (B == 1) {
    // Exact 3-way K-split for K divisible by 1536 (e.g. [768, 3072] -> 64 vec16/warp, 0% tail waste).
    if ((p.k % 1536) == 0) {
      return TS_LAUNCH((fp8_gemv_ksplit_cuda_kernel<1, 1, 3, 3, false, false, false, IS_Q8>),
                       dim3(static_cast<unsigned>(p.n)), dim3(96), 0, s, p);
    }
  }
  // Small-medium N (e.g. router [256, 2048], k/v [512, 2048]): 1 row/block with 4 warps (128 threads).
  return TS_LAUNCH((fp8_gemv_ksplit_cuda_kernel<B, 1, 4, 4, false, false, false, IS_Q8>),
                   dim3(static_cast<unsigned>(p.n)), dim3(128), 0, s, p);
}

inline Status launch_fp8_gemv_cuda(backend::Stream& s, const fp8_detail::GemvParams& p) {
  if (p.q8_scales != nullptr) {
    if (p.nb == 1) return dispatch_fp8_gemv_cuda_b<1, true>(s, p);
    if (p.nb == 2) return dispatch_fp8_gemv_cuda_b<2, true>(s, p);
    if (p.nb == 3) return dispatch_fp8_gemv_cuda_b<3, true>(s, p);
    if (p.nb <= 4) return dispatch_fp8_gemv_cuda_b<4, true>(s, p);
    return dispatch_fp8_gemv_cuda_b<8, true>(s, p);
  }
  if (p.nb == 1) return dispatch_fp8_gemv_cuda_b<1, false>(s, p);
  if (p.nb == 2) return dispatch_fp8_gemv_cuda_b<2, false>(s, p);
  if (p.nb == 3) return dispatch_fp8_gemv_cuda_b<3, false>(s, p);
  if (p.nb <= 4) return dispatch_fp8_gemv_cuda_b<4, false>(s, p);
  return dispatch_fp8_gemv_cuda_b<8, false>(s, p);
}

inline fp8_detail::GemvParams gemv_params_from_gemm(const fp8_detail::GemmParams& p) {
  fp8_detail::GemvParams gp{};
  gp.w = p.w;
  gp.n = p.n;
  gp.k = p.k;
  gp.x = p.x;
  gp.ldx = p.ldx;
  gp.nb = p.m;
  gp.y = p.y;
  gp.y_type = p.y_type;
  gp.ldy = p.ldy;
  gp.residual = p.residual;
  gp.ld_residual = p.ld_residual;
  gp.seg = p.seg;
  gp.row_scale = p.row_scale;
  gp.sq_relu_clamp = p.sq_relu_clamp;
  return gp;
}

inline bool try_launch_fp8_small_n_gemm_cuda(backend::Stream& s, const fp8_detail::GemmParams& p, Status* out_status) {
  if (p.glu || (p.k & 15) != 0) return false;
  // Small-M (M = 2..8, e.g. MTP verify / batch decode) narrow-N or K=256 projections: avoid 16x64 MMA tile
  // underutilization and fp8_quant_x_kernel launch overhead by dispatching directly to full-occupancy fp8_gemv_cuda.
  if (p.m <= 8 && (p.n <= 64 || (p.k == 256 && p.n >= 512))) {
    const fp8_detail::GemvParams gp = gemv_params_from_gemm(p);
    *out_status = launch_fp8_gemv_cuda(s, gp);
    return true;
  }
  if (p.m < 16) return false;
  if (p.n <= 4) {
    const unsigned blocks = static_cast<unsigned>(backend::div_up(p.m, 4));
    *out_status = TS_LAUNCH((fp8_gemm_small_n_prefill_cuda_kernel<4>), dim3(blocks), dim3(128), 0, s, p);
    return true;
  }
  if (p.n <= 8) {
    const unsigned blocks = static_cast<unsigned>(backend::div_up(p.m, 4));
    *out_status = TS_LAUNCH((fp8_gemm_small_n_prefill_cuda_kernel<8>), dim3(blocks), dim3(128), 0, s, p);
    return true;
  }
  return false;
}

}  // namespace fp8_cuda_detail
