// NVIDIA CUDA / Blackwell sm_120a FP8 (E4M3FN) decode GEMV and small-N prefill GEMM kernels.
// Included from src/blocks/fp8.hip inside namespace ts::blocks and #if defined(TS_DEVICE_CUDA).
#pragma once

namespace fp8_cuda_detail {

TS_DEVICE __half2 e4m3x2_to_h2(uint16_t u16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t h2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(u16));
  return *reinterpret_cast<const __half2*>(&h2);
#else
  const uint32_t lo = ((u16 & 0x7fu) << 7) | ((u16 & 0x80u) << 8) |
                      ((u16 & 0x7f00u) << 15) | ((u16 & 0x8000u) << 16);
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&lo));
  return __floats2half2_rn(f.x * 256.0f, f.y * 256.0f);
#endif
}

TS_DEVICE float2 e4m3x2_to_f2(uint16_t u16) {
  return __half22float2(e4m3x2_to_h2(u16));
}

TS_DEVICE void load_x_bf16_16(const uint16_t* xp, float xf[16]) {
  const uint4 x0 = *reinterpret_cast<const uint4*>(xp);
  const uint4 x1 = *reinterpret_cast<const uint4*>(xp + 8);
  xf[0] = __uint_as_float(x0.x << 16);
  xf[1] = __uint_as_float(x0.x & 0xffff0000u);
  xf[2] = __uint_as_float(x0.y << 16);
  xf[3] = __uint_as_float(x0.y & 0xffff0000u);
  xf[4] = __uint_as_float(x0.z << 16);
  xf[5] = __uint_as_float(x0.z & 0xffff0000u);
  xf[6] = __uint_as_float(x0.w << 16);
  xf[7] = __uint_as_float(x0.w & 0xffff0000u);
  xf[8] = __uint_as_float(x1.x << 16);
  xf[9] = __uint_as_float(x1.x & 0xffff0000u);
  xf[10] = __uint_as_float(x1.y << 16);
  xf[11] = __uint_as_float(x1.y & 0xffff0000u);
  xf[12] = __uint_as_float(x1.z << 16);
  xf[13] = __uint_as_float(x1.z & 0xffff0000u);
  xf[14] = __uint_as_float(x1.w << 16);
  xf[15] = __uint_as_float(x1.w & 0xffff0000u);
}

TS_DEVICE void fma_e4m3_16(const uint4& wv, const float xf[16], float& acc0, float& acc1) {
  const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f0 = e4m3x2_to_f2(static_cast<uint16_t>(words[i] & 0xffffu));
    const float2 f1 = e4m3x2_to_f2(static_cast<uint16_t>(words[i] >> 16));
    acc0 = fmaf(xf[4 * i + 0], f0.x, fmaf(xf[4 * i + 1], f0.y, acc0));
    acc1 = fmaf(xf[4 * i + 2], f1.x, fmaf(xf[4 * i + 3], f1.y, acc1));
  }
}

// Small-K FP8 GEMV (k == 256, e.g. hc.up [8192, 256] called 80x/token!):
// 16-lane half-warp per ROWS output rows -> 100% active lanes (exact 16 vec16), ZERO shared memory,
// 2x x-reuse per half-warp, 16-lane butterfly reduction.
template <int B, int ROWS, int WARPS>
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
    wv[r] = __ldcs(reinterpret_cast<const uint4*>(p.w + static_cast<size_t>(rr) * 256) + slane);
  }

  float acc0[ROWS][B];
  float acc1[ROWS][B];
#pragma unroll
  for (int r = 0; r < ROWS; ++r)
#pragma unroll
    for (int b = 0; b < B; ++b) acc0[r][b] = acc1[r][b] = 0.0f;

#pragma unroll
  for (int b = 0; b < B; ++b) {
    const uint16_t* xp = p.x + static_cast<size_t>(b < p.nb ? b : p.nb - 1) * p.ldx + slane * 16;
    float xf[16];
    load_x_bf16_16(xp, xf);
#pragma unroll
    for (int r = 0; r < ROWS; ++r) fma_e4m3_16(wv[r], xf, acc0[r][b], acc1[r][b]);
  }

#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    const int rr = row0 + r;
    if (rr >= p.n) break;
    const float sc = p.row_scale ? p.row_scale[rr] : nvfp4_detail::segment_scale(p.seg, rr);
#pragma unroll
    for (int b = 0; b < B; ++b) {
      if (b >= p.nb) break;
      float vsum = acc0[r][b] + acc1[r][b];
      const unsigned hmask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
      vsum += __shfl_xor_sync(hmask, vsum, 8);
      vsum += __shfl_xor_sync(hmask, vsum, 4);
      vsum += __shfl_xor_sync(hmask, vsum, 2);
      vsum += __shfl_xor_sync(hmask, vsum, 1);
      if (slane == 0) {
        float val = vsum * sc;
        if (p.residual) val += dev::load_elem(p.y_type, p.residual, static_cast<size_t>(b) * p.ld_residual + rr);
        dev::store_elem(p.y_type, p.y, static_cast<size_t>(b) * p.ldy + rr, val);
      }
    }
  }
}

// Single-launch small-N FP8 GEMV (n <= 64, no scratch, no atomics, 1 block per row).
// Eliminates 3-kernel zero+splitk+finish launch latency for hyper_connection inject/down.
template <int B, int THREADS>
TS_GLOBAL void TS_LAUNCH_BOUNDS(THREADS) fp8_gemv_small_n_cuda_kernel(fp8_detail::GemvParams p) {
  constexpr int kWarps = THREADS / 32;
  TS_SHARED float part[kWarps][B];
  const int row = static_cast<int>(ts_block_x());
  if (row >= p.n) return;
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const uint8_t* wrow = p.w + static_cast<size_t>(row) * p.k;
  const int total_vec16 = p.k >> 4;

  const uint16_t* xrow[B];
#pragma unroll
  for (int b = 0; b < B; ++b) xrow[b] = p.x + static_cast<size_t>(b < p.nb ? b : p.nb - 1) * p.ldx;

  float acc0[B], acc1[B];
#pragma unroll
  for (int b = 0; b < B; ++b) acc0[b] = acc1[b] = 0.0f;

  for (int v = tid; v < total_vec16; v += THREADS) {
    const uint4 wv = __ldcs(reinterpret_cast<const uint4*>(wrow) + v);
#pragma unroll
    for (int b = 0; b < B; ++b) {
      float xf[16];
      load_x_bf16_16(xrow[b] + v * 16, xf);
      fma_e4m3_16(wv, xf, acc0[b], acc1[b]);
    }
  }

#pragma unroll
  for (int b = 0; b < B; ++b) {
    const float ws = ts_warp_sum(acc0[b] + acc1[b]);
    if (lane == 0) part[warp][b] = ws;
  }
  ts_barrier();

  if (warp == 0 && lane < B && lane < p.nb) {
    float vsum = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) vsum += part[w][lane];
    const float sc = p.row_scale ? p.row_scale[row] : nvfp4_detail::segment_scale(p.seg, row);
    float val = vsum * sc;
    if (p.residual) val += dev::load_elem(p.y_type, p.residual, static_cast<size_t>(lane) * p.ld_residual + row);
    dev::store_elem(p.y_type, p.y, static_cast<size_t>(lane) * p.ldy + row, val);
  }
}

// Multi-row x-reusing FP8 GEMV for ks_shift == 0, glu == 0 (zero shared memory, 2-stage __ldcs prefetch).
// Each warp computes ROWS output rows while loading and converting x to half2 ONCE.
template <int B, int ROWS, int WARPS>
TS_GLOBAL void TS_LAUNCH_BOUNDS(WARPS * 32) fp8_gemv_multirow_cuda_kernel(fp8_detail::GemvParams p) {
  const int lane = static_cast<int>(ts_lane());
  const int warp = static_cast<int>(ts_warp());
  const int row0 = (static_cast<int>(ts_block_x()) * WARPS + warp) * ROWS;
  if (row0 >= p.n) return;

  const uint8_t* wrow[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    const int rr = (row0 + r < p.n) ? (row0 + r) : (p.n - 1);
    wrow[r] = p.w + static_cast<size_t>(rr) * p.k;
  }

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
    for (int r = 0; r < ROWS; ++r) w_cur[r] = __ldcs(reinterpret_cast<const uint4*>(wrow[r]) + v);

    for (; v < total_vec16; v += 32) {
      const int vn = v + 32;
      uint4 w_nxt[ROWS];
      if (vn < total_vec16) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) w_nxt[r] = __ldcs(reinterpret_cast<const uint4*>(wrow[r]) + vn);
      }
#pragma unroll
      for (int b = 0; b < B; ++b) {
        float xf[16];
        load_x_bf16_16(xrow[b] + v * 16, xf);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) fma_e4m3_16(w_cur[r], xf, acc0[r][b], acc1[r][b]);
      }
#pragma unroll
      for (int r = 0; r < ROWS; ++r) w_cur[r] = w_nxt[r];
    }
  }

#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    const int rr = row0 + r;
    if (rr >= p.n) break;
    const float sc = p.row_scale ? p.row_scale[rr] : nvfp4_detail::segment_scale(p.seg, rr);
#pragma unroll
    for (int b = 0; b < B; ++b) {
      if (b >= p.nb) break;
      const float vsum = ts_warp_sum(acc0[r][b] + acc1[r][b]);
      if (lane == 0) {
        float val = vsum * sc;
        if (p.residual) val += dev::load_elem(p.y_type, p.residual, static_cast<size_t>(b) * p.ld_residual + rr);
        dev::store_elem(p.y_type, p.y, static_cast<size_t>(b) * p.ldy + rr, val);
      }
    }
  }
}

// Split-K multi-row FP8 GEMV for medium-N (e.g. 256..4096) and SwiGLU projections on 188-SM Blackwell.
template <int B, int ROWS, int KS, int WARPS, bool GLU>
TS_GLOBAL void TS_LAUNCH_BOUNDS(WARPS * 32) fp8_gemv_ksplit_cuda_kernel(fp8_detail::GemvParams p) {
  static_assert(!GLU || ROWS == 1, "GLU uses ROWS == 1");
  TS_SHARED float part[WARPS][ROWS][B];
  const int lane = static_cast<int>(ts_lane());
  const int warp = static_cast<int>(ts_warp());
  const int kslice = warp & (KS - 1);
  const int unit = warp / KS;
  constexpr int kUnits = WARPS / KS;
  const int mat = GLU ? (unit & 1) : 0;
  constexpr int kOuts = GLU ? (kUnits / 2) : (kUnits * ROWS);
  const int row0 = static_cast<int>(ts_block_x()) * kOuts + (GLU ? (unit >> 1) : (unit * ROWS));

  const uint8_t* base_w = mat ? p.w_up : p.w;
  const uint8_t* wrow[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    const int rr = (row0 + r < p.n) ? (row0 + r) : (p.n - 1);
    wrow[r] = base_w + static_cast<size_t>(rr) * p.k;
  }

  const int total_vec16 = p.k >> 4;
  const int per_slice = (total_vec16 + KS - 1) / KS;
  const int beg = kslice * per_slice;
  const int end = min(total_vec16, beg + per_slice);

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
#pragma unroll
    for (int r = 0; r < ROWS; ++r) w_cur[r] = __ldcs(reinterpret_cast<const uint4*>(wrow[r]) + v);

    for (; v < end; v += 32) {
      const int vn = v + 32;
      uint4 w_nxt[ROWS];
      if (vn < end) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) w_nxt[r] = __ldcs(reinterpret_cast<const uint4*>(wrow[r]) + vn);
      }
#pragma unroll
      for (int b = 0; b < B; ++b) {
        float xf[16];
        load_x_bf16_16(xrow[b] + v * 16, xf);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) fma_e4m3_16(w_cur[r], xf, acc0[r][b], acc1[r][b]);
      }
#pragma unroll
      for (int r = 0; r < ROWS; ++r) w_cur[r] = w_nxt[r];
    }
  }

#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
#pragma unroll
    for (int b = 0; b < B; ++b) {
      const float ws = ts_warp_sum(acc0[r][b] + acc1[r][b]);
      if (lane == 0) part[warp][r][b] = ws;
    }
  }
  ts_barrier();

  if (kslice != 0 || mat != 0 || lane != 0) return;
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    const int rr = row0 + r;
    if (rr >= p.n) break;
    const float sc = p.row_scale ? p.row_scale[rr] : nvfp4_detail::segment_scale(p.seg, rr);
    const float su = GLU ? (p.row_scale_up ? p.row_scale_up[rr] : nvfp4_detail::segment_scale(p.seg_up, rr)) : 0.0f;
#pragma unroll
    for (int b = 0; b < B; ++b) {
      if (b >= p.nb) break;
      float vsum = 0.0f;
#pragma unroll
      for (int j = 0; j < KS; ++j) vsum += part[warp + j][r][b];
      float val = vsum * sc;
      if constexpr (GLU) {
        float u = 0.0f;
#pragma unroll
        for (int j = 0; j < KS; ++j) u += part[warp + KS + j][0][b];
        val = dev::silu(val) * (u * su);
      }
      if (p.residual) val += dev::load_elem(p.y_type, p.residual, static_cast<size_t>(b) * p.ld_residual + rr);
      dev::store_elem(p.y_type, p.y, static_cast<size_t>(b) * p.ldy + rr, val);
    }
  }
}

// Small-N prefill GEMM (n <= 8, m >= 64, e.g. hc.inject [2048, 8192] x [4, 8192]):
// 4 warps/block -> 4 tokens/block -> 512 blocks for M=2048 (saturates all 188 SMs vs 16 blocks before!).
template <int MAX_N>
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) fp8_gemm_small_n_prefill_cuda_kernel(fp8_detail::GemmParams p) {
  const int warp = static_cast<int>(ts_warp());
  const int lane = static_cast<int>(ts_lane());
  const int tok = static_cast<int>(ts_block_x()) * 4 + warp;
  if (tok >= p.m) return;

  const uint16_t* xp = p.x + static_cast<size_t>(tok) * p.ldx;
  const int total_vec16 = p.k >> 4;

  float acc0[MAX_N];
  float acc1[MAX_N];
#pragma unroll
  for (int c = 0; c < MAX_N; ++c) acc0[c] = acc1[c] = 0.0f;

  for (int v = lane; v < total_vec16; v += 32) {
    const uint4 x0 = __ldcs(reinterpret_cast<const uint4*>(xp + v * 16));
    const uint4 x1 = __ldcs(reinterpret_cast<const uint4*>(xp + v * 16 + 8));
    float xf[16];
    xf[0] = __uint_as_float(x0.x << 16);
    xf[1] = __uint_as_float(x0.x & 0xffff0000u);
    xf[2] = __uint_as_float(x0.y << 16);
    xf[3] = __uint_as_float(x0.y & 0xffff0000u);
    xf[4] = __uint_as_float(x0.z << 16);
    xf[5] = __uint_as_float(x0.z & 0xffff0000u);
    xf[6] = __uint_as_float(x0.w << 16);
    xf[7] = __uint_as_float(x0.w & 0xffff0000u);
    xf[8] = __uint_as_float(x1.x << 16);
    xf[9] = __uint_as_float(x1.x & 0xffff0000u);
    xf[10] = __uint_as_float(x1.y << 16);
    xf[11] = __uint_as_float(x1.y & 0xffff0000u);
    xf[12] = __uint_as_float(x1.z << 16);
    xf[13] = __uint_as_float(x1.z & 0xffff0000u);
    xf[14] = __uint_as_float(x1.w << 16);
    xf[15] = __uint_as_float(x1.w & 0xffff0000u);

#pragma unroll
    for (int c = 0; c < MAX_N; ++c) {
      if (c < p.n) {
        const uint4 wv = reinterpret_cast<const uint4*>(p.w + static_cast<size_t>(c) * p.k)[v];
        fma_e4m3_16(wv, xf, acc0[c], acc1[c]);
      }
    }
  }

#pragma unroll
  for (int c = 0; c < MAX_N; ++c) {
    if (c < p.n) {
      const float vsum = ts_warp_sum(acc0[c] + acc1[c]);
      if (lane == 0) {
        const float sc = p.row_scale ? p.row_scale[c] : nvfp4_detail::segment_scale(p.seg, c);
        float val = vsum * sc;
        if (p.residual) val += dev::load_elem(p.y_type, p.residual, static_cast<size_t>(tok) * p.ld_residual + c);
        dev::store_elem(p.y_type, p.y, static_cast<size_t>(tok) * p.ldy + c, val);
      }
    }
  }
}

template <int B>
Status dispatch_fp8_gemv_cuda_b(backend::Stream& s, const fp8_detail::GemvParams& p) {
  if (!p.glu && p.k == 256 && p.n >= 512) {
    // 16-lane half-warp, ROWS=2, WARPS=2 -> 8 rows/block (1024 blocks for n=8192 -> 5.45 waves on 188 SMs!).
    const unsigned blocks = static_cast<unsigned>(backend::div_up(p.n, 8));
    return TS_LAUNCH((fp8_gemv_k256_cuda_kernel<B, 2, 2>), dim3(blocks), dim3(64), 0, s, p);
  }
  if (!p.glu && p.n <= 64) {
    if (p.k >= 4096) {
      return TS_LAUNCH((fp8_gemv_small_n_cuda_kernel<B, 512>), dim3(static_cast<unsigned>(p.n)), dim3(512), 0, s, p);
    }
    return TS_LAUNCH((fp8_gemv_small_n_cuda_kernel<B, 256>), dim3(static_cast<unsigned>(p.n)), dim3(256), 0, s, p);
  }
  if (p.glu) {
    if (p.n <= 1024) {
      return TS_LAUNCH((fp8_gemv_ksplit_cuda_kernel<B, 1, 4, 8, true>), dim3(static_cast<unsigned>(p.n)), dim3(256), 0, s,
                       p);
    }
    const unsigned blocks = static_cast<unsigned>(backend::div_up(p.n, 2));
    return TS_LAUNCH((fp8_gemv_ksplit_cuda_kernel<B, 1, 2, 8, true>), dim3(blocks), dim3(256), 0, s, p);
  }
  // Small-K (e.g. shared_down [2048, 512]): exact 32 vec16 -> KS=1 (0 barrier, 100% active lanes!).
  if (p.k <= 512 && p.n >= 512) {
    const unsigned blocks = static_cast<unsigned>(backend::div_up(p.n, 4));
    return TS_LAUNCH((fp8_gemv_multirow_cuda_kernel<B, 1, 4>), dim3(blocks), dim3(128), 0, s, p);
  }
  // Very large N (e.g. lm_head 248K): 4 rows/warp, 8 warps/block -> 32 rows/block, 4x x-reuse.
  if (p.n >= 32768) {
    const unsigned blocks = static_cast<unsigned>(backend::div_up(p.n, 32));
    return TS_LAUNCH((fp8_gemv_multirow_cuda_kernel<B, 4, 8>), dim3(blocks), dim3(256), 0, s, p);
  }
  // Large N (e.g. 8192): 2 rows/warp, 4 warps/block -> 8 rows/block (1024 blocks for 8192 -> 5.45 waves on 188 SMs!).
  if (p.n >= 8192) {
    const unsigned blocks = static_cast<unsigned>(backend::div_up(p.n, 8));
    return TS_LAUNCH((fp8_gemv_multirow_cuda_kernel<B, 2, 4>), dim3(blocks), dim3(128), 0, s, p);
  }
  // Medium-large N (e.g. 4096): 2 rows/warp, KS=2, 4 warps/block -> 4 rows/block (1024 blocks for 4096!).
  if (p.n >= 4096) {
    const unsigned blocks = static_cast<unsigned>(backend::div_up(p.n, 4));
    return TS_LAUNCH((fp8_gemv_ksplit_cuda_kernel<B, 2, 2, 4, false>), dim3(blocks), dim3(128), 0, s, p);
  }
  // Medium N (e.g. 2048, k >= 1024): 2 rows/warp, KS=4, 4 warps/block -> 2 rows/block (1024 blocks).
  if (p.n >= 1024) {
    const unsigned blocks = static_cast<unsigned>(backend::div_up(p.n, 2));
    return TS_LAUNCH((fp8_gemv_ksplit_cuda_kernel<B, 2, 4, 4, false>), dim3(blocks), dim3(128), 0, s, p);
  }
  // Small-medium N with wide K (e.g. hc.down [256, 8192]): KS=8 (256 threads/block -> 2x warps/SM!).
  if (p.k >= 4096) {
    return TS_LAUNCH((fp8_gemv_ksplit_cuda_kernel<B, 1, 8, 8, false>), dim3(static_cast<unsigned>(p.n)), dim3(256), 0, s,
                     p);
  }
  // Small-medium N (e.g. router [256, 2048], k/v [512, 2048]): 1 row/block with 4 warps (128 threads).
  return TS_LAUNCH((fp8_gemv_ksplit_cuda_kernel<B, 1, 4, 4, false>), dim3(static_cast<unsigned>(p.n)), dim3(128), 0, s, p);
}

inline Status launch_fp8_gemv_cuda(backend::Stream& s, const fp8_detail::GemvParams& p) {
  if (p.nb == 1) return dispatch_fp8_gemv_cuda_b<1>(s, p);
  if (p.nb == 2) return dispatch_fp8_gemv_cuda_b<2>(s, p);
  if (p.nb <= 4) return dispatch_fp8_gemv_cuda_b<4>(s, p);
  return dispatch_fp8_gemv_cuda_b<8>(s, p);
}

inline bool try_launch_fp8_small_n_gemm_cuda(backend::Stream& s, const fp8_detail::GemmParams& p, Status* out_status) {
  if (p.glu || p.m < 64 || (p.k & 15) != 0) return false;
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
