// Clean-room portable HIP/CUDA kernels for NemoChonk-Nano-95B-A7B-Preview.
#include "blocks/nemochonk_ops.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <mutex>

#include "blocks/block_device.h"
#include "blocks/nvfp4.h"
#include "blocks/wmma_tile.h"

namespace ts {
namespace blocks {
namespace nemochonk_detail {

TS_DEVICE float load_bf16(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }

TS_DEVICE float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }

TS_DEVICE float softplus_f(float u) { return (u > 20.0f) ? u : log1pf(expf(u)); }

TS_DEVICE float clamped_sq_relu_f(float x, float clamp) {
  if (x <= 0.0f) return 0.0f;
  const float v = clamp * tanhf(x / clamp);
  return v * v;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
#define TS_HAS_PTX_E2M1 1
#else
#define TS_HAS_PTX_E2M1 0
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
#define TS_NEMOCHONK_FP4_MMA 1
#else
#define TS_NEMOCHONK_FP4_MMA 0
#endif

#if TS_NEMOCHONK_FP4_MMA
TS_DEVICE uint32_t cvt_f32x8_to_e2m1x8(const float v[8], float inv_sc) {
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

TS_DEVICE uint32_t cvt_f32x2_to_e2m1x2_u32(float v0, float v1) {
  uint32_t out;
  asm("{ .reg .b8 b0; \n"
      "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1; \n"
      "  mov.b32 %0, {b0, 0, 0, 0}; }\n"
      : "=r"(out)
      : "f"(v0), "f"(v1));
  return out;
}

TS_DEVICE uint8_t cvt_f32_to_ue4m3(float x) {
  uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n"
      : "=h"(out)
      : "f"(x), "f"(0.0f));
  return static_cast<uint8_t>(out & 0x7fu);
}

TS_DEVICE float ue4m3_to_f32(uint8_t b) {
  const uint16_t h_bits = static_cast<uint16_t>((static_cast<uint32_t>(b) & 0x7fu) << 7);
  return __half2float(ts_bit_cast<ts_half>(h_bits)) * 256.0f;
}

TS_DEVICE uint8_t f32_amax_to_ue8m0(float amax) {
  if (!(amax > 0.0f)) return 0u;
  const float ratio = amax * (1.0f / 6.0f);
  const uint32_t bits = __float_as_uint(ratio);
  uint32_t exp = (bits + 0x007fffffu) >> 23;
  if (exp < 1u) exp = 1u;
  if (exp > 253u) exp = 253u;
  return static_cast<uint8_t>(exp);
}

TS_DEVICE void mxfp4_mma_m16n8k64(float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1, uint32_t a2,
                                  uint32_t a3, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
      "%10, {0, 0}, %11, {0, 0};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}
#endif

// Byte j of an MXFP4 code word (elements 2j, 2j + 1) as two FP16 of value E2M1 * 2^-14.
TS_DEVICE uint32_t e2m1_pair_f16(uint32_t word, int j) {
  const uint32_t b = word >> (8 * j);
  return ((b << 9) & 0x0e00u) | ((b << 12) & 0x8000u) | ((b << 21) & 0x0e000000u) | ((b << 24) & 0x80000000u);
}

TS_DEVICE float half_lo_f(uint32_t pair) {
  return ts_half_to_float(ts_bit_cast<ts_half>(static_cast<uint16_t>(pair & 0xffffu)));
}

TS_DEVICE float half_hi_f(uint32_t pair) {
  return ts_half_to_float(ts_bit_cast<ts_half>(static_cast<uint16_t>(pair >> 16)));
}

// Decode IEEE 754 FP16 bit pattern to FP32 using hardware conversion.
TS_DEVICE float load_f16_bits(uint16_t h) {
  return __half2float(ts_bit_cast<ts_half>(h));
}

// Hardware int8x4 dot-product accumulate (CUDA __dp4a, ROCm sudot4/sdot4).
TS_DEVICE int32_t ts_sdot4(int32_t a, int32_t b, int32_t c) {
#if defined(__CUDA_ARCH__)
  return __dp4a(a, b, c);
#elif defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
                                          defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
                                          defined(__gfx1200__) || defined(__gfx1201__))
  return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif defined(__HIP_DEVICE_COMPILE__)
  return __builtin_amdgcn_sdot4(a, b, c, false);
#else
  const int8_t* pa = reinterpret_cast<const int8_t*>(&a);
  const int8_t* pb = reinterpret_cast<const int8_t*>(&b);
  return c + static_cast<int32_t>(pa[0]) * static_cast<int32_t>(pb[0]) +
         static_cast<int32_t>(pa[1]) * static_cast<int32_t>(pb[1]) +
         static_cast<int32_t>(pa[2]) * static_cast<int32_t>(pb[2]) +
         static_cast<int32_t>(pa[3]) * static_cast<int32_t>(pb[3]);
#endif
}

// Streaming weight load helpers: avoid polluting L1 with single-use weights and hint 256B L2 fetch on CUDA sm_80+.
TS_DEVICE ts_u32x4 ld_global_streaming_u32x4(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  ts_u32x4 v;
  asm("ld.global.L1::evict_first.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
      : "l"(ptr));
  return v;
#else
  return *reinterpret_cast<const ts_u32x4*>(ptr);
#endif
}

TS_DEVICE uint32_t ld_global_streaming_u32(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint32_t v;
  asm("ld.global.L1::evict_first.L2::256B.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
  return v;
#else
  return *reinterpret_cast<const uint32_t*>(ptr);
#endif
}

TS_DEVICE void fast_atomic_add_f32(float* addr, float val) {
#if defined(__HIP_DEVICE_COMPILE__)
  unsafeAtomicAdd(addr, val);
#else
  atomicAdd(addr, val);
#endif
}

// UE8M0 scale: 2^(b - 127). b == 0 is FP32 subnormal 2^-127 (0x00400000); b == 255 is NaN.
TS_DEVICE float ue8m0_scale_f(uint8_t b) {
  if (b == 0u) return __uint_as_float(0x00400000u);
  if (b == 255u) return __uint_as_float(0x7fc00000u);
  return __uint_as_float(static_cast<uint32_t>(b) << 23);
}

// UE8M0 scale * 2^14 for branchless E2M1 (2^-14 scaled) dequantization.
TS_DEVICE float ue8m0_scale14_f(uint8_t b) {
  if (b >= 1u && b <= 240u) return __uint_as_float((static_cast<uint32_t>(b) + 14u) << 23);
  return ue8m0_scale_f(b) * 16384.0f;
}

// Subnormal-safe half2 dot product accumulate:
// - RDNA4 (gfx1200/gfx1201): hardware v_dot2_f32_f16 (__builtin_amdgcn_fdot2).
// - RDNA3/3.5 (gfx11xx, including gfx1151): v_dot2_f32_f16 flushes FP16 subnormals (E2M1 0.5 * 2^-14 = 0x0200),
//   so use exact FP32 FMA with an asm barrier to prevent instruction combining.
// - CUDA / fallback: exact FP32 FMA via ts_half_to_float.
TS_DEVICE float safe_fdot2(ts_half2_v a, ts_half2_v b, float acc) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
  return __builtin_amdgcn_fdot2(a, b, acc, false);
#elif defined(__HIP_DEVICE_COMPILE__)
  float partial = fmaf(static_cast<float>(a[1]), static_cast<float>(b[1]), acc);
  __asm__("" : "+v"(partial));
  return fmaf(static_cast<float>(a[0]), static_cast<float>(b[0]), partial);
#elif defined(__CUDA_ARCH__)
  const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&a));
  const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&b));
  return fmaf(fa.x, fb.x, fmaf(fa.y, fb.y, acc));
#else
  return fmaf(ts_half_to_float(a[0]), ts_half_to_float(b[0]),
              fmaf(ts_half_to_float(a[1]), ts_half_to_float(b[1]), acc));
#endif
}

TS_DEVICE float block_sum_256(float v, int tid, float* red) {
  const float wsum = ts_warp_sum(v);
  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;
  if (lane == 0) red[warp] = wsum;
  ts_barrier();
  float total = 0.0f;
#pragma unroll
  for (int w = 0; w < 256 / TS_WARP_SIZE; ++w) total += red[w];
  ts_barrier();
  return total;
}

TS_DEVICE float block_sum_96(float v, int tid, float* red) {
  const float wsum = ts_warp_sum(v);
  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;
  if (lane == 0) red[warp] = wsum;
  ts_barrier();
  const float total = red[0] + red[1] + red[2];
  ts_barrier();
  return total;
}

// ---- 1. Wide Residual ----

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) wide_init_kernel(const uint16_t* emb, int lde, uint16_t* R, int tokens,
                                                      int num_res, int dim) {
  const int d = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  const int t = static_cast<int>(ts_block_y());
  if (d >= dim || t >= tokens) return;
  const uint16_t v = emb[static_cast<size_t>(t) * static_cast<size_t>(lde) + d];
  uint16_t* dst = R + static_cast<size_t>(t) * static_cast<size_t>(num_res) * static_cast<size_t>(dim);
  for (int s = 0; s < num_res; ++s) {
    dst[static_cast<size_t>(s) * static_cast<size_t>(dim) + d] = v;
  }
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) wide_read_rmsnorm_kernel(const uint16_t* R, const uint16_t* read_logit,
                                                              const uint16_t* norm_w, uint16_t* out, int ldo,
                                                              int tokens, int num_res, int dim, float eps) {
  const int t = static_cast<int>(ts_block_x());
  const int tid = static_cast<int>(ts_thread_x());
  if (t >= tokens) return;

  TS_SHARED float r_w[32];
  TS_SHARED float red[256 / TS_WARP_SIZE];
  if (tid < num_res && tid < 32) {
    r_w[tid] = sigmoid_f(load_bf16(read_logit[tid]));
  }
  ts_barrier();

  const uint16_t* r_tok = R + static_cast<size_t>(t) * static_cast<size_t>(num_res) * static_cast<size_t>(dim);
  uint16_t* o_tok = out + static_cast<size_t>(t) * static_cast<size_t>(ldo);

  const bool vec8 = ((dim & 7) == 0) && ((reinterpret_cast<uintptr_t>(r_tok) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(norm_w) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(o_tok) & 15u) == 0u);
  if (vec8 && dim <= 4096) {
    const int n_chunks = dim >> 3;
    float vals[16];
    int cnt = 0;
    float ss = 0.0f;
    for (int c = tid; c < n_chunks; c += 256) {
      float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      for (int s = 0; s < num_res; ++s) {
        const float rs = (s < 32) ? r_w[s] : sigmoid_f(load_bf16(read_logit[s]));
        const ts_u32x4 rv =
            reinterpret_cast<const ts_u32x4*>(r_tok + static_cast<size_t>(s) * static_cast<size_t>(dim))[c];
        acc[0] = fmaf(rs, __uint_as_float(rv[0] << 16), acc[0]);
        acc[1] = fmaf(rs, __uint_as_float(rv[0] & 0xffff0000u), acc[1]);
        acc[2] = fmaf(rs, __uint_as_float(rv[1] << 16), acc[2]);
        acc[3] = fmaf(rs, __uint_as_float(rv[1] & 0xffff0000u), acc[3]);
        acc[4] = fmaf(rs, __uint_as_float(rv[2] << 16), acc[4]);
        acc[5] = fmaf(rs, __uint_as_float(rv[2] & 0xffff0000u), acc[5]);
        acc[6] = fmaf(rs, __uint_as_float(rv[3] << 16), acc[6]);
        acc[7] = fmaf(rs, __uint_as_float(rv[3] & 0xffff0000u), acc[7]);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float xb = load_bf16(static_cast<uint16_t>(dev::to_bf16(acc[i])));
        vals[cnt * 8 + i] = xb;
        ss = fmaf(xb, xb, ss);
      }
      ++cnt;
    }
    const float total = block_sum_256(ss, tid, red);
    const float inv = rsqrtf(total / static_cast<float>(dim) + eps);
    int idx = 0;
    for (int c = tid; c < n_chunks; c += 256) {
      const ts_u32x4 nw = reinterpret_cast<const ts_u32x4*>(norm_w)[c];
      const float* vp = vals + idx * 8;
      const uint32_t o0 = dev::to_bf16(vp[0] * inv * __uint_as_float(nw[0] << 16)) |
                          (dev::to_bf16(vp[1] * inv * __uint_as_float(nw[0] & 0xffff0000u)) << 16);
      const uint32_t o1 = dev::to_bf16(vp[2] * inv * __uint_as_float(nw[1] << 16)) |
                          (dev::to_bf16(vp[3] * inv * __uint_as_float(nw[1] & 0xffff0000u)) << 16);
      const uint32_t o2 = dev::to_bf16(vp[4] * inv * __uint_as_float(nw[2] << 16)) |
                          (dev::to_bf16(vp[5] * inv * __uint_as_float(nw[2] & 0xffff0000u)) << 16);
      const uint32_t o3 = dev::to_bf16(vp[6] * inv * __uint_as_float(nw[3] << 16)) |
                          (dev::to_bf16(vp[7] * inv * __uint_as_float(nw[3] & 0xffff0000u)) << 16);
      reinterpret_cast<ts_u32x4*>(o_tok)[c] = ts_u32x4{o0, o1, o2, o3};
      ++idx;
    }
    return;
  }

  if (dim <= 4096) {
    float vals[16];
    int cnt = 0;
    float ss = 0.0f;
    for (int d = tid; d < dim; d += 256) {
      float acc = 0.0f;
      for (int s = 0; s < num_res; ++s) {
        const float rs = (s < 32) ? r_w[s] : sigmoid_f(load_bf16(read_logit[s]));
        acc = fmaf(rs, load_bf16(r_tok[static_cast<size_t>(s) * static_cast<size_t>(dim) + d]), acc);
      }
      // Cast mixed FP32 sum to BF16 before RMSNorm per spec.
      const float xb = load_bf16(static_cast<uint16_t>(dev::to_bf16(acc)));
      vals[cnt++] = xb;
      ss = fmaf(xb, xb, ss);
    }
    const float total = block_sum_256(ss, tid, red);
    const float inv = rsqrtf(total / static_cast<float>(dim) + eps);
    int idx = 0;
    for (int d = tid; d < dim; d += 256) {
      const float nw = load_bf16(norm_w[d]);
      o_tok[d] = static_cast<uint16_t>(dev::to_bf16(vals[idx++] * inv * nw));
    }
    return;
  }

  // Fallback for dim > 4096: two-pass.
  float ss = 0.0f;
  for (int d = tid; d < dim; d += 256) {
    float acc = 0.0f;
    for (int s = 0; s < num_res; ++s) {
      const float rs = (s < 32) ? r_w[s] : sigmoid_f(load_bf16(read_logit[s]));
      acc = fmaf(rs, load_bf16(r_tok[static_cast<size_t>(s) * static_cast<size_t>(dim) + d]), acc);
    }
    const float xb = load_bf16(static_cast<uint16_t>(dev::to_bf16(acc)));
    ss = fmaf(xb, xb, ss);
  }
  const float total = block_sum_256(ss, tid, red);
  const float inv = rsqrtf(total / static_cast<float>(dim) + eps);
  for (int d = tid; d < dim; d += 256) {
    float acc = 0.0f;
    for (int s = 0; s < num_res; ++s) {
      const float rs = (s < 32) ? r_w[s] : sigmoid_f(load_bf16(read_logit[s]));
      acc = fmaf(rs, load_bf16(r_tok[static_cast<size_t>(s) * static_cast<size_t>(dim) + d]), acc);
    }
    const float xb = load_bf16(static_cast<uint16_t>(dev::to_bf16(acc)));
    o_tok[d] = static_cast<uint16_t>(dev::to_bf16(xb * inv * load_bf16(norm_w[d])));
  }
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) wide_write_kernel(uint16_t* R, const uint16_t* u1, int ldu1,
                                                       const uint16_t* u2_opt, int ldu2, const uint16_t* write_logit,
                                                       const uint16_t* ret_logit, float max_forget, int tokens,
                                                       int num_res, int dim) {
  const int d = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  const int t = static_cast<int>(ts_block_y());
  const int tid = static_cast<int>(ts_thread_x());

  TS_SHARED float w_s[32];
  TS_SHARED float rho_s[32];
  if (tid < num_res && tid < 32) {
    w_s[tid] = 2.0f * sigmoid_f(load_bf16(write_logit[tid]));
    rho_s[tid] = 1.0f - max_forget * sigmoid_f(-load_bf16(ret_logit[tid]));
  }
  ts_barrier();

  if (d >= dim || t >= tokens) return;
  float u = load_bf16(u1[static_cast<size_t>(t) * static_cast<size_t>(ldu1) + d]);
  if (u2_opt) {
    u += load_bf16(u2_opt[static_cast<size_t>(t) * static_cast<size_t>(ldu2) + d]);
  }
  uint16_t* r_tok = R + static_cast<size_t>(t) * static_cast<size_t>(num_res) * static_cast<size_t>(dim);
  for (int s = 0; s < num_res; ++s) {
    const float ws = (s < 32) ? w_s[s] : (2.0f * sigmoid_f(load_bf16(write_logit[s])));
    const float rhos = (s < 32) ? rho_s[s] : (1.0f - max_forget * sigmoid_f(-load_bf16(ret_logit[s])));
    const size_t idx = static_cast<size_t>(s) * static_cast<size_t>(dim) + d;
    const float prev = load_bf16(r_tok[idx]);
    r_tok[idx] = static_cast<uint16_t>(dev::to_bf16(fmaf(rhos, prev, ws * u)));
  }
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) wide_write_vec8_kernel(uint16_t* R, const uint16_t* u1, int ldu1,
                                                            const uint16_t* u2_opt, int ldu2,
                                                            const uint16_t* write_logit, const uint16_t* ret_logit,
                                                            float max_forget, int tokens, int num_res, int dim) {
  const int c = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  const int t = static_cast<int>(ts_block_y());
  const int tid = static_cast<int>(ts_thread_x());

  TS_SHARED float w_s[32];
  TS_SHARED float rho_s[32];
  if (tid < num_res && tid < 32) {
    w_s[tid] = 2.0f * sigmoid_f(load_bf16(write_logit[tid]));
    rho_s[tid] = 1.0f - max_forget * sigmoid_f(-load_bf16(ret_logit[tid]));
  }
  ts_barrier();

  if (c >= (dim >> 3) || t >= tokens) return;
  const ts_u32x4 u1v =
      reinterpret_cast<const ts_u32x4*>(u1 + static_cast<size_t>(t) * static_cast<size_t>(ldu1))[c];
  float u[8] = {
      __uint_as_float(u1v[0] << 16),         __uint_as_float(u1v[0] & 0xffff0000u),
      __uint_as_float(u1v[1] << 16),         __uint_as_float(u1v[1] & 0xffff0000u),
      __uint_as_float(u1v[2] << 16),         __uint_as_float(u1v[2] & 0xffff0000u),
      __uint_as_float(u1v[3] << 16),         __uint_as_float(u1v[3] & 0xffff0000u),
  };
  if (u2_opt) {
    const ts_u32x4 u2v =
        reinterpret_cast<const ts_u32x4*>(u2_opt + static_cast<size_t>(t) * static_cast<size_t>(ldu2))[c];
    u[0] += __uint_as_float(u2v[0] << 16);
    u[1] += __uint_as_float(u2v[0] & 0xffff0000u);
    u[2] += __uint_as_float(u2v[1] << 16);
    u[3] += __uint_as_float(u2v[1] & 0xffff0000u);
    u[4] += __uint_as_float(u2v[2] << 16);
    u[5] += __uint_as_float(u2v[2] & 0xffff0000u);
    u[6] += __uint_as_float(u2v[3] << 16);
    u[7] += __uint_as_float(u2v[3] & 0xffff0000u);
  }
  uint16_t* r_tok = R + static_cast<size_t>(t) * static_cast<size_t>(num_res) * static_cast<size_t>(dim);
  for (int s = 0; s < num_res; ++s) {
    const float ws = (s < 32) ? w_s[s] : (2.0f * sigmoid_f(load_bf16(write_logit[s])));
    const float rhos = (s < 32) ? rho_s[s] : (1.0f - max_forget * sigmoid_f(-load_bf16(ret_logit[s])));
    ts_u32x4* r_s = reinterpret_cast<ts_u32x4*>(r_tok + static_cast<size_t>(s) * static_cast<size_t>(dim));
    const ts_u32x4 pv = r_s[c];
    const uint32_t o0 = dev::to_bf16(fmaf(rhos, __uint_as_float(pv[0] << 16), ws * u[0])) |
                        (dev::to_bf16(fmaf(rhos, __uint_as_float(pv[0] & 0xffff0000u), ws * u[1])) << 16);
    const uint32_t o1 = dev::to_bf16(fmaf(rhos, __uint_as_float(pv[1] << 16), ws * u[2])) |
                        (dev::to_bf16(fmaf(rhos, __uint_as_float(pv[1] & 0xffff0000u), ws * u[3])) << 16);
    const uint32_t o2 = dev::to_bf16(fmaf(rhos, __uint_as_float(pv[2] << 16), ws * u[4])) |
                        (dev::to_bf16(fmaf(rhos, __uint_as_float(pv[2] & 0xffff0000u), ws * u[5])) << 16);
    const uint32_t o3 = dev::to_bf16(fmaf(rhos, __uint_as_float(pv[3] << 16), ws * u[6])) |
                        (dev::to_bf16(fmaf(rhos, __uint_as_float(pv[3] & 0xffff0000u), ws * u[7])) << 16);
    r_s[c] = ts_u32x4{o0, o1, o2, o3};
  }
}

// Fused wide-residual write + read + RMSNorm in a single CTA per token.
// Updates R[t, s, d] in-place identically to wide_write_kernel, keeps the BF16-rounded updated
// stream values in registers, mixes them with sigmoid(read_logit[s]), and applies RMSNorm.
// When kDualRead is true, simultaneously computes a second read + RMSNorm (read_logit2, norm_w2) into out2.
template <bool kDualRead>
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) wide_write_read_rmsnorm_kernel(
    uint16_t* R, const uint16_t* u1, int ldu1, const uint16_t* u2_opt, int ldu2, const uint16_t* write_logit,
    const uint16_t* ret_logit, float max_forget, const uint16_t* read_logit, const uint16_t* norm_w, uint16_t* out,
    int ldo, int tokens, int m_pad, int num_res, int dim, float eps, const uint16_t* read_logit2,
    const uint16_t* norm_w2, uint16_t* out2, int ldo2, uint32_t* x_fp4_0, uint32_t* x_sc_0, uint32_t* x_fp4_1,
    uint32_t* x_sc_1) {
  const int t = static_cast<int>(ts_block_x());
  const int tid = static_cast<int>(ts_thread_x());
  if (t >= m_pad) return;
  if (t >= tokens) {
#if TS_NEMOCHONK_FP4_MMA
    const int kb_n = dim >> 4;
    if (x_fp4_0 && x_sc_0) {
      for (int kb = tid; kb < kb_n; kb += 256) {
        const int st = kb >> 2;
        const int blk = kb & 3;
        const int h_idx = blk >> 1;
        const int w4 = (blk & 1) * 2;
        uint32_t* dst = x_fp4_0 + ((static_cast<size_t>(st) * 2 + h_idx) * m_pad + t) * 4 + w4;
        dst[0] = 0u;
        dst[1] = 0u;
        if (blk == 0) x_sc_0[static_cast<size_t>(st) * m_pad + t] = 0u;
      }
    }
    if (kDualRead && x_fp4_1 && x_sc_1) {
      for (int kb = tid; kb < kb_n; kb += 256) {
        const int st = kb >> 2;
        const int blk = kb & 3;
        const int h_idx = blk >> 1;
        const int w4 = (blk & 1) * 2;
        uint32_t* dst = x_fp4_1 + ((static_cast<size_t>(st) * 2 + h_idx) * m_pad + t) * 4 + w4;
        dst[0] = 0u;
        dst[1] = 0u;
        if (blk == 0) x_sc_1[static_cast<size_t>(st) * m_pad + t] = 0u;
      }
    }
#else
    (void)x_fp4_0;
    (void)x_sc_0;
    (void)x_fp4_1;
    (void)x_sc_1;
#endif
    return;
  }

  TS_SHARED float w_s[32];
  TS_SHARED float rho_s[32];
  TS_SHARED float r_w[32];
  TS_SHARED float r_w2[32];
  TS_SHARED float red[256 / TS_WARP_SIZE];
  TS_SHARED float red2[256 / TS_WARP_SIZE];
  if (tid < num_res && tid < 32) {
    w_s[tid] = 2.0f * sigmoid_f(load_bf16(write_logit[tid]));
    rho_s[tid] = 1.0f - max_forget * sigmoid_f(-load_bf16(ret_logit[tid]));
    r_w[tid] = sigmoid_f(load_bf16(read_logit[tid]));
    if (kDualRead) {
      r_w2[tid] = sigmoid_f(load_bf16(read_logit2[tid]));
    }
  }
  ts_barrier();

  uint16_t* r_tok = R + static_cast<size_t>(t) * static_cast<size_t>(num_res) * static_cast<size_t>(dim);
  const uint16_t* u1_tok = u1 + static_cast<size_t>(t) * static_cast<size_t>(ldu1);
  const uint16_t* u2_tok = u2_opt ? (u2_opt + static_cast<size_t>(t) * static_cast<size_t>(ldu2)) : nullptr;
  uint16_t* o_tok = out + static_cast<size_t>(t) * static_cast<size_t>(ldo);
  uint16_t* o_tok2 = kDualRead ? (out2 + static_cast<size_t>(t) * static_cast<size_t>(ldo2)) : nullptr;

  const bool vec8 = ((dim & 7) == 0) && ((reinterpret_cast<uintptr_t>(r_tok) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(u1_tok) & 15u) == 0u) &&
                    (!u2_tok || ((reinterpret_cast<uintptr_t>(u2_tok) & 15u) == 0u)) &&
                    ((reinterpret_cast<uintptr_t>(norm_w) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(o_tok) & 15u) == 0u) &&
                    (!kDualRead || (((reinterpret_cast<uintptr_t>(norm_w2) & 15u) == 0u) &&
                                    ((reinterpret_cast<uintptr_t>(o_tok2) & 15u) == 0u)));
  if (vec8 && dim <= 4096) {
    const int n_chunks = dim >> 3;
    float vals[16];
    float vals2[16];
    int cnt = 0;
    float ss = 0.0f;
    float ss2 = 0.0f;
    for (int c = tid; c < n_chunks; c += 256) {
      const ts_u32x4 u1v = reinterpret_cast<const ts_u32x4*>(u1_tok)[c];
      float u[8] = {
          __uint_as_float(u1v[0] << 16),         __uint_as_float(u1v[0] & 0xffff0000u),
          __uint_as_float(u1v[1] << 16),         __uint_as_float(u1v[1] & 0xffff0000u),
          __uint_as_float(u1v[2] << 16),         __uint_as_float(u1v[2] & 0xffff0000u),
          __uint_as_float(u1v[3] << 16),         __uint_as_float(u1v[3] & 0xffff0000u),
      };
      if (u2_tok) {
        const ts_u32x4 u2v = reinterpret_cast<const ts_u32x4*>(u2_tok)[c];
        u[0] += __uint_as_float(u2v[0] << 16);
        u[1] += __uint_as_float(u2v[0] & 0xffff0000u);
        u[2] += __uint_as_float(u2v[1] << 16);
        u[3] += __uint_as_float(u2v[1] & 0xffff0000u);
        u[4] += __uint_as_float(u2v[2] << 16);
        u[5] += __uint_as_float(u2v[2] & 0xffff0000u);
        u[6] += __uint_as_float(u2v[3] << 16);
        u[7] += __uint_as_float(u2v[3] & 0xffff0000u);
      }
      float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      float acc2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      for (int s = 0; s < num_res; ++s) {
        const float ws = (s < 32) ? w_s[s] : (2.0f * sigmoid_f(load_bf16(write_logit[s])));
        const float rhos = (s < 32) ? rho_s[s] : (1.0f - max_forget * sigmoid_f(-load_bf16(ret_logit[s])));
        const float rs = (s < 32) ? r_w[s] : sigmoid_f(load_bf16(read_logit[s]));
        ts_u32x4* r_s = reinterpret_cast<ts_u32x4*>(r_tok + static_cast<size_t>(s) * static_cast<size_t>(dim));
        const ts_u32x4 pv = r_s[c];
        const uint32_t rn0 = dev::to_bf16(fmaf(rhos, __uint_as_float(pv[0] << 16), ws * u[0]));
        const uint32_t rn1 = dev::to_bf16(fmaf(rhos, __uint_as_float(pv[0] & 0xffff0000u), ws * u[1]));
        const uint32_t rn2 = dev::to_bf16(fmaf(rhos, __uint_as_float(pv[1] << 16), ws * u[2]));
        const uint32_t rn3 = dev::to_bf16(fmaf(rhos, __uint_as_float(pv[1] & 0xffff0000u), ws * u[3]));
        const uint32_t rn4 = dev::to_bf16(fmaf(rhos, __uint_as_float(pv[2] << 16), ws * u[4]));
        const uint32_t rn5 = dev::to_bf16(fmaf(rhos, __uint_as_float(pv[2] & 0xffff0000u), ws * u[5]));
        const uint32_t rn6 = dev::to_bf16(fmaf(rhos, __uint_as_float(pv[3] << 16), ws * u[6]));
        const uint32_t rn7 = dev::to_bf16(fmaf(rhos, __uint_as_float(pv[3] & 0xffff0000u), ws * u[7]));
        r_s[c] = ts_u32x4{rn0 | (rn1 << 16), rn2 | (rn3 << 16), rn4 | (rn5 << 16), rn6 | (rn7 << 16)};
        const float f0 = __uint_as_float(rn0 << 16);
        const float f1 = __uint_as_float(rn1 << 16);
        const float f2 = __uint_as_float(rn2 << 16);
        const float f3 = __uint_as_float(rn3 << 16);
        const float f4 = __uint_as_float(rn4 << 16);
        const float f5 = __uint_as_float(rn5 << 16);
        const float f6 = __uint_as_float(rn6 << 16);
        const float f7 = __uint_as_float(rn7 << 16);
        acc[0] = fmaf(rs, f0, acc[0]);
        acc[1] = fmaf(rs, f1, acc[1]);
        acc[2] = fmaf(rs, f2, acc[2]);
        acc[3] = fmaf(rs, f3, acc[3]);
        acc[4] = fmaf(rs, f4, acc[4]);
        acc[5] = fmaf(rs, f5, acc[5]);
        acc[6] = fmaf(rs, f6, acc[6]);
        acc[7] = fmaf(rs, f7, acc[7]);
        if (kDualRead) {
          const float rs2 = (s < 32) ? r_w2[s] : sigmoid_f(load_bf16(read_logit2[s]));
          acc2[0] = fmaf(rs2, f0, acc2[0]);
          acc2[1] = fmaf(rs2, f1, acc2[1]);
          acc2[2] = fmaf(rs2, f2, acc2[2]);
          acc2[3] = fmaf(rs2, f3, acc2[3]);
          acc2[4] = fmaf(rs2, f4, acc2[4]);
          acc2[5] = fmaf(rs2, f5, acc2[5]);
          acc2[6] = fmaf(rs2, f6, acc2[6]);
          acc2[7] = fmaf(rs2, f7, acc2[7]);
        }
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float xb = load_bf16(static_cast<uint16_t>(dev::to_bf16(acc[i])));
        vals[cnt * 8 + i] = xb;
        ss = fmaf(xb, xb, ss);
        if (kDualRead) {
          const float xb2 = load_bf16(static_cast<uint16_t>(dev::to_bf16(acc2[i])));
          vals2[cnt * 8 + i] = xb2;
          ss2 = fmaf(xb2, xb2, ss2);
        }
      }
      ++cnt;
    }
    const int warp = tid / TS_WARP_SIZE;
    const int lane = tid % TS_WARP_SIZE;
    const float ws1 = ts_warp_sum(ss);
    const float ws2 = kDualRead ? ts_warp_sum(ss2) : 0.0f;
    if (lane == 0) {
      red[warp] = ws1;
      if (kDualRead) red2[warp] = ws2;
    }
    ts_barrier();
    float total = 0.0f;
    float total2 = 0.0f;
#pragma unroll
    for (int w = 0; w < 256 / TS_WARP_SIZE; ++w) {
      total += red[w];
      if (kDualRead) total2 += red2[w];
    }
    const float inv = rsqrtf(total / static_cast<float>(dim) + eps);
    const float inv2 = kDualRead ? rsqrtf(total2 / static_cast<float>(dim) + eps) : 0.0f;
    int idx = 0;
    for (int c_base = 0; c_base < n_chunks; c_base += 256) {
      const int c = c_base + tid;
      const bool active = (c < n_chunks);
      float y0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      float y1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      float amax8_0 = 0.0f;
      float amax8_1 = 0.0f;
      if (active) {
        const ts_u32x4 nw = reinterpret_cast<const ts_u32x4*>(norm_w)[c];
        const float* vp = vals + idx * 8;
        y0[0] = vp[0] * inv * __uint_as_float(nw[0] << 16);
        y0[1] = vp[1] * inv * __uint_as_float(nw[0] & 0xffff0000u);
        y0[2] = vp[2] * inv * __uint_as_float(nw[1] << 16);
        y0[3] = vp[3] * inv * __uint_as_float(nw[1] & 0xffff0000u);
        y0[4] = vp[4] * inv * __uint_as_float(nw[2] << 16);
        y0[5] = vp[5] * inv * __uint_as_float(nw[2] & 0xffff0000u);
        y0[6] = vp[6] * inv * __uint_as_float(nw[3] << 16);
        y0[7] = vp[7] * inv * __uint_as_float(nw[3] & 0xffff0000u);
        const uint32_t o0 = dev::to_bf16(y0[0]) | (dev::to_bf16(y0[1]) << 16);
        const uint32_t o1 = dev::to_bf16(y0[2]) | (dev::to_bf16(y0[3]) << 16);
        const uint32_t o2 = dev::to_bf16(y0[4]) | (dev::to_bf16(y0[5]) << 16);
        const uint32_t o3 = dev::to_bf16(y0[6]) | (dev::to_bf16(y0[7]) << 16);
        reinterpret_cast<ts_u32x4*>(o_tok)[c] = ts_u32x4{o0, o1, o2, o3};
#if TS_NEMOCHONK_FP4_MMA
        if (x_fp4_0 && x_sc_0) {
#pragma unroll
          for (int i = 0; i < 8; ++i) amax8_0 = fmaxf(amax8_0, fabsf(y0[i]));
        }
#endif
        if (kDualRead) {
          const ts_u32x4 nw2 = reinterpret_cast<const ts_u32x4*>(norm_w2)[c];
          const float* vp2 = vals2 + idx * 8;
          y1[0] = vp2[0] * inv2 * __uint_as_float(nw2[0] << 16);
          y1[1] = vp2[1] * inv2 * __uint_as_float(nw2[0] & 0xffff0000u);
          y1[2] = vp2[2] * inv2 * __uint_as_float(nw2[1] << 16);
          y1[3] = vp2[3] * inv2 * __uint_as_float(nw2[1] & 0xffff0000u);
          y1[4] = vp2[4] * inv2 * __uint_as_float(nw2[2] << 16);
          y1[5] = vp2[5] * inv2 * __uint_as_float(nw2[2] & 0xffff0000u);
          y1[6] = vp2[6] * inv2 * __uint_as_float(nw2[3] << 16);
          y1[7] = vp2[7] * inv2 * __uint_as_float(nw2[3] & 0xffff0000u);
          const uint32_t p0 = dev::to_bf16(y1[0]) | (dev::to_bf16(y1[1]) << 16);
          const uint32_t p1 = dev::to_bf16(y1[2]) | (dev::to_bf16(y1[3]) << 16);
          const uint32_t p2 = dev::to_bf16(y1[4]) | (dev::to_bf16(y1[5]) << 16);
          const uint32_t p3 = dev::to_bf16(y1[6]) | (dev::to_bf16(y1[7]) << 16);
          reinterpret_cast<ts_u32x4*>(o_tok2)[c] = ts_u32x4{p0, p1, p2, p3};
#if TS_NEMOCHONK_FP4_MMA
          if (x_fp4_1 && x_sc_1) {
#pragma unroll
            for (int i = 0; i < 8; ++i) amax8_1 = fmaxf(amax8_1, fabsf(y1[i]));
          }
#endif
        }
        ++idx;
      }
#if TS_NEMOCHONK_FP4_MMA
      if (x_fp4_0 && x_sc_0) {
        const float amax16 = fmaxf(amax8_0, __shfl_xor_sync(0xffffffffu, amax8_0, 1));
        const uint8_t sc_b = (amax16 > 0.0f) ? cvt_f32_to_ue4m3(amax16 * (1.0f / 6.0f)) : 0u;
        if (active) {
          const float sc_q = ue4m3_to_f32(sc_b);
          const float inv_sc = (sc_q > 0.0f) ? __frcp_rn(sc_q) : 0.0f;
          const uint32_t q = cvt_f32x8_to_e2m1x8(y0, inv_sc);
          const int kb = c >> 1;
          const int st = kb >> 2;
          const int blk = kb & 3;
          const int h_idx = blk >> 1;
          const int w4 = (blk & 1) * 2 + (c & 1);
          x_fp4_0[((static_cast<size_t>(st) * 2 + h_idx) * m_pad + t) * 4 + w4] = q;
        }
        const int base8 = lane & ~7;
        const uint32_t s0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_b), base8 + 0);
        const uint32_t s1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_b), base8 + 2);
        const uint32_t s2 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_b), base8 + 4);
        const uint32_t s3 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_b), base8 + 6);
        if (active && (c & 7) == 0) {
          x_sc_0[static_cast<size_t>(c >> 3) * m_pad + t] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        }
      }
      if (kDualRead && x_fp4_1 && x_sc_1) {
        const float amax16 = fmaxf(amax8_1, __shfl_xor_sync(0xffffffffu, amax8_1, 1));
        const uint8_t sc_b = (amax16 > 0.0f) ? cvt_f32_to_ue4m3(amax16 * (1.0f / 6.0f)) : 0u;
        if (active) {
          const float sc_q = ue4m3_to_f32(sc_b);
          const float inv_sc = (sc_q > 0.0f) ? __frcp_rn(sc_q) : 0.0f;
          const uint32_t q = cvt_f32x8_to_e2m1x8(y1, inv_sc);
          const int kb = c >> 1;
          const int st = kb >> 2;
          const int blk = kb & 3;
          const int h_idx = blk >> 1;
          const int w4 = (blk & 1) * 2 + (c & 1);
          x_fp4_1[((static_cast<size_t>(st) * 2 + h_idx) * m_pad + t) * 4 + w4] = q;
        }
        const int base8 = lane & ~7;
        const uint32_t s0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_b), base8 + 0);
        const uint32_t s1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_b), base8 + 2);
        const uint32_t s2 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_b), base8 + 4);
        const uint32_t s3 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sc_b), base8 + 6);
        if (active && (c & 7) == 0) {
          x_sc_1[static_cast<size_t>(c >> 3) * m_pad + t] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        }
      }
#else
      (void)amax8_0;
      (void)amax8_1;
      (void)y1;
#endif
    }
    return;
  }

  if (dim <= 4096) {
    float vals[16];
    float vals2[16];
    int cnt = 0;
    float ss = 0.0f;
    float ss2 = 0.0f;
    for (int d = tid; d < dim; d += 256) {
      float u = load_bf16(u1_tok[d]);
      if (u2_tok) u += load_bf16(u2_tok[d]);
      float acc = 0.0f;
      float acc2 = 0.0f;
      for (int s = 0; s < num_res; ++s) {
        const float ws = (s < 32) ? w_s[s] : (2.0f * sigmoid_f(load_bf16(write_logit[s])));
        const float rhos = (s < 32) ? rho_s[s] : (1.0f - max_forget * sigmoid_f(-load_bf16(ret_logit[s])));
        const float rs = (s < 32) ? r_w[s] : sigmoid_f(load_bf16(read_logit[s]));
        const size_t idx = static_cast<size_t>(s) * static_cast<size_t>(dim) + d;
        const uint16_t rn = static_cast<uint16_t>(dev::to_bf16(fmaf(rhos, load_bf16(r_tok[idx]), ws * u)));
        r_tok[idx] = rn;
        const float rnf = load_bf16(rn);
        acc = fmaf(rs, rnf, acc);
        if (kDualRead) {
          const float rs2 = (s < 32) ? r_w2[s] : sigmoid_f(load_bf16(read_logit2[s]));
          acc2 = fmaf(rs2, rnf, acc2);
        }
      }
      const float xb = load_bf16(static_cast<uint16_t>(dev::to_bf16(acc)));
      vals[cnt] = xb;
      ss = fmaf(xb, xb, ss);
      if (kDualRead) {
        const float xb2 = load_bf16(static_cast<uint16_t>(dev::to_bf16(acc2)));
        vals2[cnt] = xb2;
        ss2 = fmaf(xb2, xb2, ss2);
      }
      ++cnt;
    }
    const int warp = tid / TS_WARP_SIZE;
    const int lane = tid % TS_WARP_SIZE;
    const float ws1 = ts_warp_sum(ss);
    const float ws2 = kDualRead ? ts_warp_sum(ss2) : 0.0f;
    if (lane == 0) {
      red[warp] = ws1;
      if (kDualRead) red2[warp] = ws2;
    }
    ts_barrier();
    float total = 0.0f;
    float total2 = 0.0f;
#pragma unroll
    for (int w = 0; w < 256 / TS_WARP_SIZE; ++w) {
      total += red[w];
      if (kDualRead) total2 += red2[w];
    }
    const float inv = rsqrtf(total / static_cast<float>(dim) + eps);
    const float inv2 = kDualRead ? rsqrtf(total2 / static_cast<float>(dim) + eps) : 0.0f;
    int idx = 0;
    for (int d = tid; d < dim; d += 256) {
      o_tok[d] = static_cast<uint16_t>(dev::to_bf16(vals[idx] * inv * load_bf16(norm_w[d])));
      if (kDualRead) {
        o_tok2[d] = static_cast<uint16_t>(dev::to_bf16(vals2[idx] * inv2 * load_bf16(norm_w2[d])));
      }
      ++idx;
    }
    return;
  }

  // Fallback for dim > 4096: pass 1 updates R and accumulates ss; pass 2 reads updated R and writes out.
  float ss = 0.0f;
  float ss2 = 0.0f;
  for (int d = tid; d < dim; d += 256) {
    float u = load_bf16(u1_tok[d]);
    if (u2_tok) u += load_bf16(u2_tok[d]);
    float acc = 0.0f;
    float acc2 = 0.0f;
    for (int s = 0; s < num_res; ++s) {
      const float ws = (s < 32) ? w_s[s] : (2.0f * sigmoid_f(load_bf16(write_logit[s])));
      const float rhos = (s < 32) ? rho_s[s] : (1.0f - max_forget * sigmoid_f(-load_bf16(ret_logit[s])));
      const float rs = (s < 32) ? r_w[s] : sigmoid_f(load_bf16(read_logit[s]));
      const size_t idx = static_cast<size_t>(s) * static_cast<size_t>(dim) + d;
      const uint16_t rn = static_cast<uint16_t>(dev::to_bf16(fmaf(rhos, load_bf16(r_tok[idx]), ws * u)));
      r_tok[idx] = rn;
      const float rnf = load_bf16(rn);
      acc = fmaf(rs, rnf, acc);
      if (kDualRead) {
        const float rs2 = (s < 32) ? r_w2[s] : sigmoid_f(load_bf16(read_logit2[s]));
        acc2 = fmaf(rs2, rnf, acc2);
      }
    }
    const float xb = load_bf16(static_cast<uint16_t>(dev::to_bf16(acc)));
    ss = fmaf(xb, xb, ss);
    if (kDualRead) {
      const float xb2 = load_bf16(static_cast<uint16_t>(dev::to_bf16(acc2)));
      ss2 = fmaf(xb2, xb2, ss2);
    }
  }
  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;
  const float ws1 = ts_warp_sum(ss);
  const float ws2 = kDualRead ? ts_warp_sum(ss2) : 0.0f;
  if (lane == 0) {
    red[warp] = ws1;
    if (kDualRead) red2[warp] = ws2;
  }
  ts_barrier();
  float total = 0.0f;
  float total2 = 0.0f;
#pragma unroll
  for (int w = 0; w < 256 / TS_WARP_SIZE; ++w) {
    total += red[w];
    if (kDualRead) total2 += red2[w];
  }
  const float inv = rsqrtf(total / static_cast<float>(dim) + eps);
  const float inv2 = kDualRead ? rsqrtf(total2 / static_cast<float>(dim) + eps) : 0.0f;
  for (int d = tid; d < dim; d += 256) {
    float acc = 0.0f;
    float acc2 = 0.0f;
    for (int s = 0; s < num_res; ++s) {
      const float rs = (s < 32) ? r_w[s] : sigmoid_f(load_bf16(read_logit[s]));
      const float rv = load_bf16(r_tok[static_cast<size_t>(s) * static_cast<size_t>(dim) + d]);
      acc = fmaf(rs, rv, acc);
      if (kDualRead) {
        const float rs2 = (s < 32) ? r_w2[s] : sigmoid_f(load_bf16(read_logit2[s]));
        acc2 = fmaf(rs2, rv, acc2);
      }
    }
    const float xb = load_bf16(static_cast<uint16_t>(dev::to_bf16(acc)));
    o_tok[d] = static_cast<uint16_t>(dev::to_bf16(xb * inv * load_bf16(norm_w[d])));
    if (kDualRead) {
      const float xb2 = load_bf16(static_cast<uint16_t>(dev::to_bf16(acc2)));
      o_tok2[d] = static_cast<uint16_t>(dev::to_bf16(xb2 * inv2 * load_bf16(norm_w2[d])));
    }
  }
}

// ---- 2. Gated Delta Product (GDP) ----

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) gdp_conv1d_silu_k4_kernel(
    const uint16_t* x, int ldx, const uint16_t* weight, uint8_t* fixed_base, size_t fixed_stride, size_t state_off,
    uint16_t* out, int ldo, const int32_t* row_seq, const int32_t* row_ntok, const int32_t* row_tok0, int max_seqs,
    int rows, int channels, uint8_t* save_steps, size_t save_step_stride, int save_max_steps) {
  const int c = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  const int row = static_cast<int>(ts_block_y());
  if (c >= channels || row >= rows) return;

  const int seq = row_seq[row];
  if (seq < 0 || seq >= max_seqs) return;
  const int ntok = row_ntok ? row_ntok[row] : 1;
  if (ntok <= 0) return;
  const int tok0 = row_tok0 ? row_tok0[row] : row;

  uint16_t* state =
      reinterpret_cast<uint16_t*>(fixed_base + static_cast<size_t>(seq) * fixed_stride + state_off);
  const uint16_t* wptr = weight + static_cast<size_t>(c) * 4;
  const float w0 = load_bf16(wptr[0]);
  const float w1 = load_bf16(wptr[1]);
  const float w2 = load_bf16(wptr[2]);
  const float w3 = load_bf16(wptr[3]);

  const size_t ch = static_cast<size_t>(channels);
  uint16_t s0_b = state[0 * ch + c];
  uint16_t s1_b = state[1 * ch + c];
  uint16_t s2_b = state[2 * ch + c];
  float s0 = load_bf16(s0_b);
  float s1 = load_bf16(s1_b);
  float s2 = load_bf16(s2_b);

  for (int t = 0; t < ntok; ++t) {
    const uint16_t x_b = x[static_cast<size_t>(tok0 + t) * static_cast<size_t>(ldx) + c];
    const float xv = load_bf16(x_b);
    const float y = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, w3 * xv)));
    out[static_cast<size_t>(tok0 + t) * static_cast<size_t>(ldo) + c] =
        static_cast<uint16_t>(dev::to_bf16(dev::silu(y)));
    s0 = s1;
    s1 = s2;
    s2 = xv;
    s0_b = s1_b;
    s1_b = s2_b;
    s2_b = x_b;
    if (save_steps && t < save_max_steps) {
      uint16_t* ckpt = reinterpret_cast<uint16_t*>(
          save_steps + static_cast<size_t>(row * save_max_steps + t) * save_step_stride + state_off);
      ckpt[0 * ch + c] = s0_b;
      ckpt[1 * ch + c] = s1_b;
      ckpt[2 * ch + c] = s2_b;
    }
  }

  state[0 * ch + c] = s0_b;
  state[1 * ch + c] = s1_b;
  state[2 * ch + c] = s2_b;
}

// Token-parallel prefill conv1d+SiLU for K_c == 4 (out-of-place, no save_steps).
// Vectorized 64-bit (4 BF16 elements per thread) fast path when channels, ldx, ldo are 4-aligned.
// Grid: (div_up(channels >> 2, 256), div_up(max_ntok, 64), rows), Block: 256.
// Read-only on initial 3-tap state; state is updated by gdp_conv1d_silu_k4_update_state_kernel.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) gdp_conv1d_silu_k4_prefill_vec4_kernel(
    const uint16_t* x, int ldx, const uint16_t* weight, const uint8_t* fixed_base, size_t fixed_stride,
    size_t state_off, uint16_t* out, int ldo, const int32_t* row_seq, const int32_t* row_ntok, const int32_t* row_tok0,
    int max_seqs, int rows, int channels) {
  const int c4 = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  const int tb = static_cast<int>(ts_block_y());
  const int row = static_cast<int>(ts_block_z());
  if (c4 >= (channels >> 2) || row >= rows) return;

  const int seq = row_seq[row];
  if (seq < 0 || seq >= max_seqs) return;
  const int ntok = row_ntok ? row_ntok[row] : 1;
  const int t_start = tb * 64;
  if (t_start >= ntok) return;
  const int t_end = (t_start + 64 < ntok) ? (t_start + 64) : ntok;
  const int tok0 = row_tok0 ? row_tok0[row] : row;

  // Load 4 channels x 4 taps of weight via 2 x 128-bit loads.
  const ts_u32x4* w_vec = reinterpret_cast<const ts_u32x4*>(weight + static_cast<size_t>(c4) * 16u);
  float w0[4], w1[4], w2[4], w3[4];
#pragma unroll
  for (int g = 0; g < 2; ++g) {
    const ts_u32x4 wv = w_vec[g];
    w0[g * 2 + 0] = __uint_as_float(wv[0] << 16);
    w1[g * 2 + 0] = __uint_as_float(wv[0] & 0xffff0000u);
    w2[g * 2 + 0] = __uint_as_float(wv[1] << 16);
    w3[g * 2 + 0] = __uint_as_float(wv[1] & 0xffff0000u);
    w0[g * 2 + 1] = __uint_as_float(wv[2] << 16);
    w1[g * 2 + 1] = __uint_as_float(wv[2] & 0xffff0000u);
    w2[g * 2 + 1] = __uint_as_float(wv[3] << 16);
    w3[g * 2 + 1] = __uint_as_float(wv[3] & 0xffff0000u);
  }

  auto unpack4 = [](const ts_u32x2& v, float dst[4]) {
    dst[0] = __uint_as_float(v[0] << 16);
    dst[1] = __uint_as_float(v[0] & 0xffff0000u);
    dst[2] = __uint_as_float(v[1] << 16);
    dst[3] = __uint_as_float(v[1] & 0xffff0000u);
  };

  float s0[4], s1[4], s2[4];
  const size_t ldx4 = static_cast<size_t>(ldx >> 2);
  const size_t ldo4 = static_cast<size_t>(ldo >> 2);
  const ts_u32x2* x4 = reinterpret_cast<const ts_u32x2*>(x);
  ts_u32x2* o4 = reinterpret_cast<ts_u32x2*>(out);

  if (t_start == 0) {
    const size_t ch4 = static_cast<size_t>(channels >> 2);
    const ts_u32x2* st4 =
        reinterpret_cast<const ts_u32x2*>(fixed_base + static_cast<size_t>(seq) * fixed_stride + state_off);
    unpack4(st4[0 * ch4 + c4], s0);
    unpack4(st4[1 * ch4 + c4], s1);
    unpack4(st4[2 * ch4 + c4], s2);
  } else {
    unpack4(x4[static_cast<size_t>(tok0 + t_start - 3) * ldx4 + c4], s0);
    unpack4(x4[static_cast<size_t>(tok0 + t_start - 2) * ldx4 + c4], s1);
    unpack4(x4[static_cast<size_t>(tok0 + t_start - 1) * ldx4 + c4], s2);
  }

  for (int t = t_start; t < t_end; ++t) {
    float xv[4];
    unpack4(x4[static_cast<size_t>(tok0 + t) * ldx4 + c4], xv);
    uint32_t ob[2];
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      const int i0 = g * 2;
      const int i1 = g * 2 + 1;
      const float y0 = fmaf(w0[i0], s0[i0], fmaf(w1[i0], s1[i0], fmaf(w2[i0], s2[i0], w3[i0] * xv[i0])));
      const float y1 = fmaf(w0[i1], s0[i1], fmaf(w1[i1], s1[i1], fmaf(w2[i1], s2[i1], w3[i1] * xv[i1])));
      ob[g] = static_cast<uint32_t>(dev::to_bf16(dev::silu(y0))) |
              (static_cast<uint32_t>(dev::to_bf16(dev::silu(y1))) << 16);
      s0[i0] = s1[i0];
      s1[i0] = s2[i0];
      s2[i0] = xv[i0];
      s0[i1] = s1[i1];
      s1[i1] = s2[i1];
      s2[i1] = xv[i1];
    }
    o4[static_cast<size_t>(tok0 + t) * ldo4 + c4] = ts_u32x2{ob[0], ob[1]};
  }
}

// Token-parallel prefill conv1d+SiLU for K_c == 4 (out-of-place, no save_steps).
// Grid: (div_up(channels, 256), div_up(max_ntok, 64), rows), Block: 256.
// Read-only on initial 3-tap state; state is updated by gdp_conv1d_silu_k4_update_state_kernel.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) gdp_conv1d_silu_k4_prefill_kernel(
    const uint16_t* x, int ldx, const uint16_t* weight, const uint8_t* fixed_base, size_t fixed_stride,
    size_t state_off, uint16_t* out, int ldo, const int32_t* row_seq, const int32_t* row_ntok, const int32_t* row_tok0,
    int max_seqs, int rows, int channels) {
  const int c = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  const int tb = static_cast<int>(ts_block_y());
  const int row = static_cast<int>(ts_block_z());
  if (c >= channels || row >= rows) return;

  const int seq = row_seq[row];
  if (seq < 0 || seq >= max_seqs) return;
  const int ntok = row_ntok ? row_ntok[row] : 1;
  const int t_start = tb * 64;
  if (t_start >= ntok) return;
  const int t_end = (t_start + 64 < ntok) ? (t_start + 64) : ntok;
  const int tok0 = row_tok0 ? row_tok0[row] : row;

  const uint16_t* wptr = weight + static_cast<size_t>(c) * 4;
  const float w0 = load_bf16(wptr[0]);
  const float w1 = load_bf16(wptr[1]);
  const float w2 = load_bf16(wptr[2]);
  const float w3 = load_bf16(wptr[3]);

  float s0, s1, s2;
  if (t_start == 0) {
    const size_t ch = static_cast<size_t>(channels);
    const uint16_t* state =
        reinterpret_cast<const uint16_t*>(fixed_base + static_cast<size_t>(seq) * fixed_stride + state_off);
    s0 = load_bf16(state[0 * ch + c]);
    s1 = load_bf16(state[1 * ch + c]);
    s2 = load_bf16(state[2 * ch + c]);
  } else {
    s0 = load_bf16(x[static_cast<size_t>(tok0 + t_start - 3) * static_cast<size_t>(ldx) + c]);
    s1 = load_bf16(x[static_cast<size_t>(tok0 + t_start - 2) * static_cast<size_t>(ldx) + c]);
    s2 = load_bf16(x[static_cast<size_t>(tok0 + t_start - 1) * static_cast<size_t>(ldx) + c]);
  }

  for (int t = t_start; t < t_end; ++t) {
    const float xv = load_bf16(x[static_cast<size_t>(tok0 + t) * static_cast<size_t>(ldx) + c]);
    const float y = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, w3 * xv)));
    out[static_cast<size_t>(tok0 + t) * static_cast<size_t>(ldo) + c] =
        static_cast<uint16_t>(dev::to_bf16(dev::silu(y)));
    s0 = s1;
    s1 = s2;
    s2 = xv;
  }
}

// Companion final 3-tap state update for gdp_conv1d_silu_k4_prefill_kernel (zero race with tb == 0).
// Grid: (div_up(channels, 256), rows), Block: 256.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) gdp_conv1d_silu_k4_update_state_kernel(
    const uint16_t* x, int ldx, uint8_t* fixed_base, size_t fixed_stride, size_t state_off, const int32_t* row_seq,
    const int32_t* row_ntok, const int32_t* row_tok0, int max_seqs, int rows, int channels) {
  const int c = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  const int row = static_cast<int>(ts_block_y());
  if (c >= channels || row >= rows) return;

  const int seq = row_seq[row];
  if (seq < 0 || seq >= max_seqs) return;
  const int ntok = row_ntok ? row_ntok[row] : 1;
  if (ntok <= 0) return;
  const int tok0 = row_tok0 ? row_tok0[row] : row;

  const size_t ch = static_cast<size_t>(channels);
  uint16_t* state =
      reinterpret_cast<uint16_t*>(fixed_base + static_cast<size_t>(seq) * fixed_stride + state_off);
  if (ntok >= 3) {
    state[0 * ch + c] = x[static_cast<size_t>(tok0 + ntok - 3) * static_cast<size_t>(ldx) + c];
    state[1 * ch + c] = x[static_cast<size_t>(tok0 + ntok - 2) * static_cast<size_t>(ldx) + c];
    state[2 * ch + c] = x[static_cast<size_t>(tok0 + ntok - 1) * static_cast<size_t>(ldx) + c];
  } else if (ntok == 2) {
    state[0 * ch + c] = state[2 * ch + c];
    state[1 * ch + c] = x[static_cast<size_t>(tok0) * static_cast<size_t>(ldx) + c];
    state[2 * ch + c] = x[static_cast<size_t>(tok0 + 1) * static_cast<size_t>(ldx) + c];
  } else {
    state[0 * ch + c] = state[1 * ch + c];
    state[1 * ch + c] = state[2 * ch + c];
    state[2 * ch + c] = x[static_cast<size_t>(tok0) * static_cast<size_t>(ldx) + c];
  }
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) gdp_conv1d_silu_generic_kernel(
    const uint16_t* x, int ldx, const uint16_t* weight, uint8_t* fixed_base, size_t fixed_stride, size_t state_off,
    uint16_t* out, int ldo, const int32_t* row_seq, const int32_t* row_ntok, const int32_t* row_tok0, int max_seqs,
    int rows, int channels, int kernel_size, uint8_t* save_steps, size_t save_step_stride, int save_max_steps) {
  const int c = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  const int row = static_cast<int>(ts_block_y());
  if (c >= channels || row >= rows) return;

  const int seq = row_seq[row];
  if (seq < 0 || seq >= max_seqs) return;
  const int ntok = row_ntok ? row_ntok[row] : 1;
  if (ntok <= 0) return;
  const int tok0 = row_tok0 ? row_tok0[row] : row;

  const int state_len = kernel_size - 1;
  const size_t ch = static_cast<size_t>(channels);
  uint16_t* state =
      reinterpret_cast<uint16_t*>(fixed_base + static_cast<size_t>(seq) * fixed_stride + state_off);
  const uint16_t* wptr = weight + static_cast<size_t>(c) * static_cast<size_t>(kernel_size);

  float w[8];
  uint16_t sb[8];
  float sf[8];
  for (int m = 0; m < kernel_size; ++m) w[m] = load_bf16(wptr[m]);
  for (int m = 0; m < state_len; ++m) {
    sb[m] = state[static_cast<size_t>(m) * ch + c];
    sf[m] = load_bf16(sb[m]);
  }

  for (int t = 0; t < ntok; ++t) {
    const uint16_t x_b = x[static_cast<size_t>(tok0 + t) * static_cast<size_t>(ldx) + c];
    const float xv = load_bf16(x_b);
    float y = w[state_len] * xv;
    for (int m = 0; m < state_len; ++m) y = fmaf(w[m], sf[m], y);
    out[static_cast<size_t>(tok0 + t) * static_cast<size_t>(ldo) + c] =
        static_cast<uint16_t>(dev::to_bf16(dev::silu(y)));
    if (state_len > 0) {
      for (int m = 0; m < state_len - 1; ++m) {
        sb[m] = sb[m + 1];
        sf[m] = sf[m + 1];
      }
      sb[state_len - 1] = x_b;
      sf[state_len - 1] = xv;
      if (save_steps && t < save_max_steps) {
        uint16_t* ckpt = reinterpret_cast<uint16_t*>(
            save_steps + static_cast<size_t>(row * save_max_steps + t) * save_step_stride + state_off);
        for (int m = 0; m < state_len; ++m) ckpt[static_cast<size_t>(m) * ch + c] = sb[m];
      }
    }
  }

  for (int m = 0; m < state_len; ++m) state[static_cast<size_t>(m) * ch + c] = sb[m];
}

TS_DEVICE float4 load_bf16x4(const uint16_t* p, bool aligned8) {
  if (aligned8) {
    const ts_u32x2 v = *reinterpret_cast<const ts_u32x2*>(p);
    return make_float4(__uint_as_float(v[0] << 16), __uint_as_float(v[0] & 0xffff0000u),
                       __uint_as_float(v[1] << 16), __uint_as_float(v[1] & 0xffff0000u));
  }
  return make_float4(load_bf16(p[0]), load_bf16(p[1]), load_bf16(p[2]), load_bf16(p[3]));
}

// Zero-barrier 8-lane sub-warp register-resident GDP recurrence for d_qk == 128, d_v == 64.
// Grid: (n_heads * 8, rows), Block: 64 (2 warps; 8 dv rows per CTA, 8 contiguous lanes per dv row,
// 4 x float4 = 16 floats of S per lane). 192 blocks for H=24 fills 100% of 188-SM GPUs.
// Zero __syncthreads() and zero shared memory: each 8-lane sub-warp loads its own 16 BF16 elements
// of k/q from L1, reduces norm and dot products with 3 ts_shfl_xor ops (masks 1, 2, 4), and factors
// inv = rsqrt(nsum + eps) out of the Householder rank-1 update and readout.
template <int kDvPerCta>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kDvPerCta * 8) gdp_recurrence_128x64_kernel(
    const uint16_t* q, int ldq, const uint16_t* k, int ldk, const uint16_t* v, int ldv, const uint16_t* a, int lda,
    const uint16_t* b, int ldb, const uint16_t* a_log, const uint16_t* dt_bias, uint8_t* fixed_base,
    size_t fixed_stride, size_t state_off, uint16_t* y_out, int ldy, const int32_t* row_seq, const int32_t* row_ntok,
    const int32_t* row_tok0, int max_seqs, int rows, int n_heads, int num_householder, uint8_t* save_steps,
    size_t save_step_stride, int save_max_steps) {
  constexpr int kDqk = 128;
  constexpr int kDv = 64;
  constexpr int kCtasPerHead = kDv / kDvPerCta;
  constexpr float kL2Eps = 1e-6f;
  const float q_scale = rsqrtf(static_cast<float>(kDqk));

  const int bx = static_cast<int>(ts_block_x());
  const int h = bx / kCtasPerHead;
  const int dv0 = (bx % kCtasPerHead) * kDvPerCta;
  const int row = static_cast<int>(ts_block_y());
  const int tid = static_cast<int>(ts_thread_x());
  if (h >= n_heads || row >= rows) return;

  const int seq = row_seq[row];
  if (seq < 0 || seq >= max_seqs) return;
  const int ntok = row_ntok ? row_ntok[row] : 1;
  if (ntok <= 0) return;
  const int tok0 = row_tok0 ? row_tok0[row] : row;

  const int dv = dv0 + (tid >> 3);  // dv0 .. dv0 + 7
  const int sub = tid & 7;          // 0..7
  const bool k_aligned8 = ((reinterpret_cast<uintptr_t>(k) & 7u) == 0u) && ((ldk & 3) == 0);
  const bool q_aligned8 = ((reinterpret_cast<uintptr_t>(q) & 7u) == 0u) && ((ldq & 3) == 0);

  const size_t head_elems = static_cast<size_t>(kDv) * static_cast<size_t>(kDqk);
  float* s_head = reinterpret_cast<float*>(fixed_base + static_cast<size_t>(seq) * fixed_stride + state_off) +
                  static_cast<size_t>(h) * head_elems;
  float4* s_row_f4 = reinterpret_cast<float4*>(s_head + static_cast<size_t>(dv) * static_cast<size_t>(kDqk));

  // Vectorized 128-bit float4 state load: 4 x float4 = 16 floats per lane, 8 lanes per dv row = 128 floats.
  float4 s_reg[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) s_reg[i] = s_row_f4[i * 8 + sub];

  const float exp_a_log = expf(load_bf16(a_log[h]));
  const float dt_b = load_bf16(dt_bias[h]);

  for (int t = 0; t < ntok; ++t) {
    const size_t tok = static_cast<size_t>(tok0 + t);
    const float a_val = load_bf16(a[tok * static_cast<size_t>(lda) + h]);
    const float g = -exp_a_log * softplus_f(a_val + dt_b);
    const float decay = expf(g);

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      s_reg[i].x *= decay;
      s_reg[i].y *= decay;
      s_reg[i].z *= decay;
      s_reg[i].w *= decay;
    }

    // J Householder rank-1 delta updates (zero barriers, pure 8-lane sub-warp register ops).
    for (int j = 0; j < num_householder; ++j) {
      const uint16_t* k_ptr =
          k + tok * static_cast<size_t>(ldk) + static_cast<size_t>(h * num_householder + j) * kDqk;
      float4 k_reg[4];
      float nsum = 0.0f;
      float dot_sk = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float4 kv = load_bf16x4(k_ptr + ((i * 8 + sub) << 2), k_aligned8);
        k_reg[i] = kv;
        nsum = fmaf(kv.x, kv.x, nsum);
        nsum = fmaf(kv.y, kv.y, nsum);
        nsum = fmaf(kv.z, kv.z, nsum);
        nsum = fmaf(kv.w, kv.w, nsum);
        dot_sk = fmaf(s_reg[i].x, kv.x, dot_sk);
        dot_sk = fmaf(s_reg[i].y, kv.y, dot_sk);
        dot_sk = fmaf(s_reg[i].z, kv.z, dot_sk);
        dot_sk = fmaf(s_reg[i].w, kv.w, dot_sk);
      }
      nsum += ts_shfl_xor(nsum, 1);
      nsum += ts_shfl_xor(nsum, 2);
      nsum += ts_shfl_xor(nsum, 4);
      dot_sk += ts_shfl_xor(dot_sk, 1);
      dot_sk += ts_shfl_xor(dot_sk, 2);
      dot_sk += ts_shfl_xor(dot_sk, 4);

      const float inv = rsqrtf(nsum + kL2Eps);
      const float pred = dot_sk * inv;
      const float beta = sigmoid_f(load_bf16(b[tok * static_cast<size_t>(ldb) + h * num_householder + j]));
      const float v_val =
          load_bf16(v[tok * static_cast<size_t>(ldv) + static_cast<size_t>(h * num_householder + j) * kDv + dv]);
      const float delta_inv = (beta * (v_val - pred)) * inv;

#pragma unroll
      for (int i = 0; i < 4; ++i) {
        s_reg[i].x = fmaf(delta_inv, k_reg[i].x, s_reg[i].x);
        s_reg[i].y = fmaf(delta_inv, k_reg[i].y, s_reg[i].y);
        s_reg[i].z = fmaf(delta_inv, k_reg[i].z, s_reg[i].z);
        s_reg[i].w = fmaf(delta_inv, k_reg[i].w, s_reg[i].w);
      }
    }

    // Single readout after all J Householder steps (zero barriers).
    const uint16_t* q_ptr = q + tok * static_cast<size_t>(ldq) + static_cast<size_t>(h) * kDqk;
    float nsum = 0.0f;
    float y_val = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 qv = load_bf16x4(q_ptr + ((i * 8 + sub) << 2), q_aligned8);
      nsum = fmaf(qv.x, qv.x, nsum);
      nsum = fmaf(qv.y, qv.y, nsum);
      nsum = fmaf(qv.z, qv.z, nsum);
      nsum = fmaf(qv.w, qv.w, nsum);
      y_val = fmaf(s_reg[i].x, qv.x, y_val);
      y_val = fmaf(s_reg[i].y, qv.y, y_val);
      y_val = fmaf(s_reg[i].z, qv.z, y_val);
      y_val = fmaf(s_reg[i].w, qv.w, y_val);
    }
    nsum += ts_shfl_xor(nsum, 1);
    nsum += ts_shfl_xor(nsum, 2);
    nsum += ts_shfl_xor(nsum, 4);
    y_val += ts_shfl_xor(y_val, 1);
    y_val += ts_shfl_xor(y_val, 2);
    y_val += ts_shfl_xor(y_val, 4);

    if (sub == 0) {
      const float inv = rsqrtf(nsum + kL2Eps);
      y_out[tok * static_cast<size_t>(ldy) + static_cast<size_t>(h) * kDv + dv] =
          static_cast<uint16_t>(dev::to_bf16(y_val * (inv * q_scale)));
    }

    if (save_steps && t < save_max_steps) {
      float4* ckpt_row_f4 = reinterpret_cast<float4*>(
          reinterpret_cast<float*>(save_steps + static_cast<size_t>(row * save_max_steps + t) * save_step_stride +
                                   state_off) +
          static_cast<size_t>(h) * head_elems + static_cast<size_t>(dv) * static_cast<size_t>(kDqk));
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_nontemporal_store(ts_bit_cast<ts_u32x4>(s_reg[i]),
                                    reinterpret_cast<ts_u32x4*>(ckpt_row_f4 + i * 8 + sub));
#elif defined(__CUDA_ARCH__)
        __stcs(ckpt_row_f4 + i * 8 + sub, s_reg[i]);
#else
        ckpt_row_f4[i * 8 + sub] = s_reg[i];
#endif
      }
    }
  }

#pragma unroll
  for (int i = 0; i < 4; ++i) s_row_f4[i * 8 + sub] = s_reg[i];
}

// Chunked Parallel WY-Representation GDP Prefill (C = 16, J = 3, M = 48, d_qk = 128, d_v = 64).
#if defined(TS_DEVICE_HIP) || defined(TS_DEVICE_CUDA)
// Kernel 1 (gfx11/gfx12/sm_80+ WMMA/MMA): 8-warp (256-thread) Tensor-Core per-chunk W (48x128), K_end^T (128x48),
// U (48x64), Q_scaled (16x128), P (16x48), g_end. LDS = 21.3 KB -> 3 CTAs/CU.
// Grid: (n_heads, slab_chunks, rows), Block: 256 (8 warps). All expf() arguments are <= 0 (overflow-free).
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) gdp_chunk_wy_prep_128x64_kernel(
    const uint16_t* q, int ldq, const uint16_t* k, int ldk, const uint16_t* v, int ldv, const uint16_t* a, int lda,
    const uint16_t* b, int ldb, const uint16_t* a_log, const uint16_t* dt_bias, const int32_t* row_seq,
    const int32_t* row_ntok, const int32_t* row_tok0, int max_seqs, int rows, int n_heads, int t_off, int slab_chunks,
    uint16_t* W_buf, uint16_t* K_end_buf, uint16_t* U_buf, uint16_t* Q_sc_buf, uint16_t* P_buf, float* g_end_buf) {
  constexpr float kL2Eps = 1e-6f;
  const int h = static_cast<int>(ts_block_x());
  const int c_local = static_cast<int>(ts_block_y());
  const int row = static_cast<int>(ts_block_z());
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid >> 5;  // 0..7
  const int lane = tid & 31;  // 0..31
  if (h >= n_heads || c_local >= slab_chunks || row >= rows) return;

  const int seq = row_seq[row];
  if (seq < 0 || seq >= max_seqs) return;
  const int ntok = row_ntok ? row_ntok[row] : 1;
  const int t_base = t_off + c_local * 16;
  if (t_base >= ntok) return;
  const int c_eff = (ntok - t_base < 16) ? (ntok - t_base) : 16;
  const int tok0 = row_tok0 ? row_tok0[row] : row;

  const size_t slot =
      (static_cast<size_t>(row) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
          static_cast<size_t>(slab_chunks) +
      static_cast<size_t>(c_local);
  uint16_t* W_slot = W_buf + slot * (48u * 128u);
  uint16_t* K_end_slot = K_end_buf + slot * (128u * 48u);
  uint16_t* U_slot = U_buf + slot * (48u * 64u);
  uint16_t* Q_sc_slot = Q_sc_buf + slot * (16u * 128u);
  uint16_t* P_slot = P_buf + slot * (16u * 48u);

  // Total LDS = 13,056 + 7,680 + 640 = 21,376 bytes (<= 21.33 KB -> 3 CTAs/CU).
  TS_SHARED __attribute__((aligned(16))) uint16_t s_k[48][136];
  TS_SHARED union __attribute__((aligned(16))) {
    uint16_t s_q[16][136];  // 4,352 B (live in Steps 1-2a)
    struct {
      uint16_t T[6][16][16];  // 3,072 B: T00(0), T10(1), T11(2), T20(3), T21(4), T22(5)
      union {
        struct {
          float diag[3][16][16];   // 3,072 B: L00, L11, L22 (FP32, dead after Step 3a)
          uint16_t off[3][16][16]; // 1,536 B: L10(0), L20(1), L21(2) (BF16)
        } st3a;                    // 4,608 B
        struct {
          uint16_t tmp_T[3][16][16]; // 1,536 B: M10^T(0), M21^T(1), T10^T(2)
          uint16_t T_T[2][16][16];   // 1,024 B: T00^T(0), T11^T(1)
          uint16_t pad_align[256];   // 512 B so off[3][16][16] is at exact same offset 3072 as st3a.off
          uint16_t off[3][16][16];   // 1,536 B: L10(0), L20(1), L21(2) preserved across Step 3
        } st3b;                      // 4,608 B
        uint16_t B_T[32][56];        // 3,584 B: transposed 32x48 operand strip (Step 4a)
      } sub;
    } wy;                            // 7,680 B
  } u;
  TS_SHARED float s_gamma[16];
  TS_SHARED float s_beta[48];
  TS_SHARED float s_exp_g[48];
  TS_SHARED float s_exp_end[48];

  const int sub = tid & 7;
  const int grp = tid >> 3;  // 0..31 (32 rows in parallel)
  const bool k_aligned8 = ((reinterpret_cast<uintptr_t>(k) & 7u) == 0u) && ((ldk & 3) == 0);
  const bool q_aligned8 = ((reinterpret_cast<uintptr_t>(q) & 7u) == 0u) && ((ldq & 3) == 0);
  const tile::float8 zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
  auto div3_48 = [](int x) { return (x * 43) >> 7; };

  // Step 1a: Pass 0 loads k[0..31] into s_k[0..31][136].
  {
    const int m = grp;
    const int t = div3_48(m);
    const int j = m - t * 3;
    float4 k_reg[4];
    float nsum = 0.0f;
    if (t < c_eff) {
      const size_t tok = static_cast<size_t>(tok0 + t_base + t);
      const uint16_t* k_ptr = k + tok * static_cast<size_t>(ldk) + static_cast<size_t>(h * 3 + j) * 128u;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float4 kv = load_bf16x4(k_ptr + ((i * 8 + sub) << 2), k_aligned8);
        k_reg[i] = kv;
        nsum = fmaf(kv.x, kv.x, nsum);
        nsum = fmaf(kv.y, kv.y, nsum);
        nsum = fmaf(kv.z, kv.z, nsum);
        nsum = fmaf(kv.w, kv.w, nsum);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) k_reg[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    nsum += ts_shfl_xor(nsum, 1);
    nsum += ts_shfl_xor(nsum, 2);
    nsum += ts_shfl_xor(nsum, 4);
    const float inv = (t < c_eff) ? rsqrtf(nsum + kL2Eps) : 0.0f;
    ts_u32x2* dst_k2 = reinterpret_cast<ts_u32x2*>(s_k[m]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t p0 = static_cast<uint32_t>(dev::to_bf16(k_reg[i].x * inv)) |
                          (static_cast<uint32_t>(dev::to_bf16(k_reg[i].y * inv)) << 16);
      const uint32_t p1 = static_cast<uint32_t>(dev::to_bf16(k_reg[i].z * inv)) |
                          (static_cast<uint32_t>(dev::to_bf16(k_reg[i].w * inv)) << 16);
      dst_k2[i * 8 + sub] = ts_u32x2{p0, p1};
    }
  }

  // Step 1b: Pass 1 loads k[32..47] (grp 0..15) AND q[0..15] (grp 16..31) simultaneously.
  if (grp < 16) {
    const int m = 32 + grp;
    const int t = div3_48(m);
    const int j = m - t * 3;
    float4 k_reg[4];
    float nsum = 0.0f;
    if (t < c_eff) {
      const size_t tok = static_cast<size_t>(tok0 + t_base + t);
      const uint16_t* k_ptr = k + tok * static_cast<size_t>(ldk) + static_cast<size_t>(h * 3 + j) * 128u;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float4 kv = load_bf16x4(k_ptr + ((i * 8 + sub) << 2), k_aligned8);
        k_reg[i] = kv;
        nsum = fmaf(kv.x, kv.x, nsum);
        nsum = fmaf(kv.y, kv.y, nsum);
        nsum = fmaf(kv.z, kv.z, nsum);
        nsum = fmaf(kv.w, kv.w, nsum);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) k_reg[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    nsum += ts_shfl_xor(nsum, 1);
    nsum += ts_shfl_xor(nsum, 2);
    nsum += ts_shfl_xor(nsum, 4);
    const float inv = (t < c_eff) ? rsqrtf(nsum + kL2Eps) : 0.0f;
    ts_u32x2* dst_k2 = reinterpret_cast<ts_u32x2*>(s_k[m]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t p0 = static_cast<uint32_t>(dev::to_bf16(k_reg[i].x * inv)) |
                          (static_cast<uint32_t>(dev::to_bf16(k_reg[i].y * inv)) << 16);
      const uint32_t p1 = static_cast<uint32_t>(dev::to_bf16(k_reg[i].z * inv)) |
                          (static_cast<uint32_t>(dev::to_bf16(k_reg[i].w * inv)) << 16);
      dst_k2[i * 8 + sub] = ts_u32x2{p0, p1};
    }
  } else {
    const int t = grp - 16;
    float4 q_reg[4];
    float nsum = 0.0f;
    if (t < c_eff) {
      const size_t tok = static_cast<size_t>(tok0 + t_base + t);
      const uint16_t* q_ptr = q + tok * static_cast<size_t>(ldq) + static_cast<size_t>(h) * 128u;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float4 qv = load_bf16x4(q_ptr + ((i * 8 + sub) << 2), q_aligned8);
        q_reg[i] = qv;
        nsum = fmaf(qv.x, qv.x, nsum);
        nsum = fmaf(qv.y, qv.y, nsum);
        nsum = fmaf(qv.z, qv.z, nsum);
        nsum = fmaf(qv.w, qv.w, nsum);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) q_reg[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    nsum += ts_shfl_xor(nsum, 1);
    nsum += ts_shfl_xor(nsum, 2);
    nsum += ts_shfl_xor(nsum, 4);
    const float inv_q = (t < c_eff) ? (rsqrtf(nsum + kL2Eps) * rsqrtf(128.0f)) : 0.0f;
    ts_u32x2* dst_q2 = reinterpret_cast<ts_u32x2*>(u.s_q[t]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t p0 = static_cast<uint32_t>(dev::to_bf16(q_reg[i].x * inv_q)) |
                          (static_cast<uint32_t>(dev::to_bf16(q_reg[i].y * inv_q)) << 16);
      const uint32_t p1 = static_cast<uint32_t>(dev::to_bf16(q_reg[i].z * inv_q)) |
                          (static_cast<uint32_t>(dev::to_bf16(q_reg[i].w * inv_q)) << 16);
      dst_q2[i * 8 + sub] = ts_u32x2{p0, p1};
    }
  }

  // Step 1c: Compute per-token decay g_t <= 0 and Householder beta[0..47] in parallel.
  if (tid < 16) {
    float g_t = 0.0f;
    if (tid < c_eff) {
      const float exp_a_log = __expf(load_bf16(a_log[h]));
      const float dt_b = load_bf16(dt_bias[h]);
      const size_t tok = static_cast<size_t>(tok0 + t_base + tid);
      const float a_val = load_bf16(a[tok * static_cast<size_t>(lda) + h]);
      g_t = -exp_a_log * softplus_f(a_val + dt_b);
    }
    s_gamma[tid] = g_t;
  } else if (tid < 64) {
    const int m = tid - 16;
    const int t = div3_48(m);
    const int j = m - t * 3;
    float b_val = 0.0f;
    if (t < c_eff) {
      const size_t tok = static_cast<size_t>(tok0 + t_base + t);
      b_val = sigmoid_f(load_bf16(b[tok * static_cast<size_t>(ldb) + h * 3 + j]));
    }
    s_beta[m] = b_val;
  }
  ts_barrier();

  if (tid == 0) {
    float acc = 0.0f;
#pragma unroll
    for (int t = 0; t < 16; ++t) {
      acc += s_gamma[t];
      s_gamma[t] = acc;
    }
    g_end_buf[slot] = acc;
  }
  ts_barrier();

  if (tid < 48) {
    const float gm = s_gamma[div3_48(tid)];
    s_exp_g[tid] = __expf(gm);
    s_exp_end[tid] = __expf(s_gamma[15] - gm);
  }
  ts_barrier();

  // Write Q_scaled (16x128 BF16) via 128-bit vectorized stores (1 per thread across 256 threads).
  {
    const int t = tid >> 4;
    const int d8 = (tid & 15) << 3;
    const float sc = s_exp_g[t * 3];
    const ts_u32x4 qv = *reinterpret_cast<const ts_u32x4*>(&u.s_q[t][d8]);
    const uint32_t o0 = static_cast<uint32_t>(dev::to_bf16(sc * __uint_as_float(qv[0] << 16))) |
                        (static_cast<uint32_t>(dev::to_bf16(sc * __uint_as_float(qv[0] & 0xffff0000u))) << 16);
    const uint32_t o1 = static_cast<uint32_t>(dev::to_bf16(sc * __uint_as_float(qv[1] << 16))) |
                        (static_cast<uint32_t>(dev::to_bf16(sc * __uint_as_float(qv[1] & 0xffff0000u))) << 16);
    const uint32_t o2 = static_cast<uint32_t>(dev::to_bf16(sc * __uint_as_float(qv[2] << 16))) |
                        (static_cast<uint32_t>(dev::to_bf16(sc * __uint_as_float(qv[2] & 0xffff0000u))) << 16);
    const uint32_t o3 = static_cast<uint32_t>(dev::to_bf16(sc * __uint_as_float(qv[3] << 16))) |
                        (static_cast<uint32_t>(dev::to_bf16(sc * __uint_as_float(qv[3] & 0xffff0000u))) << 16);
    reinterpret_cast<ts_u32x4*>(Q_sc_slot)[tid] = ts_u32x4{o0, o1, o2, o3};
  }

  // Step 2a: All 8 warps in parallel. Warps 0..2 compute P = Q@K^T; Warps 3..7 compute 5 of 6 K@K^T tiles into regs.
  tile::float8 acc_k = zero8;
  if (warp < 3) {
    tile::float8 acc_p0 = zero8, acc_p1 = zero8;
#pragma unroll
    for (int kk = 0; kk < 128; kk += 32) {
      acc_p0 = tile::mul_add(tile::load_a_smem(&u.s_q[0][kk], 136, lane),
                             tile::load_b_smem(&s_k[warp * 16][kk], 136, lane), acc_p0);
      acc_p1 = tile::mul_add(tile::load_a_smem(&u.s_q[0][kk + 16], 136, lane),
                             tile::load_b_smem(&s_k[warp * 16][kk + 16], 136, lane), acc_p1);
    }
#pragma unroll
#if defined(TS_TILE_CUDA_MMA)
#pragma unroll
    for (int e = 0; e < 8; e += 2) {
      const int t = tile::result_row(lane, e);
      const int i0 = warp * 16 + tile::result_col(lane, e);
      const int i1 = i0 + 1;
      const uint32_t v0 = (i0 < (t + 1) * 3)
                              ? static_cast<uint32_t>(dev::to_bf16(__expf(s_gamma[t] - s_gamma[div3_48(i0)]) *
                                                                   (acc_p0[e] + acc_p1[e])))
                              : 0u;
      const uint32_t v1 = (i1 < (t + 1) * 3)
                              ? static_cast<uint32_t>(dev::to_bf16(__expf(s_gamma[t] - s_gamma[div3_48(i1)]) *
                                                                   (acc_p0[e + 1] + acc_p1[e + 1])))
                              : 0u;
      *reinterpret_cast<uint32_t*>(P_slot + t * 48 + i0) = v0 | (v1 << 16);
    }
#else
    for (int e = 0; e < 8; ++e) {
      const int t = tile::result_row(lane, e);
      const int i = warp * 16 + tile::result_col(lane, e);
      uint32_t val = 0u;
      if (i < (t + 1) * 3) {
        val = static_cast<uint32_t>(dev::to_bf16(__expf(s_gamma[t] - s_gamma[div3_48(i)]) * (acc_p0[e] + acc_p1[e])));
      }
      const uint32_t val_hi = ts_shfl_xor(val, 1);
      if ((lane & 1) == 0) {
        *reinterpret_cast<uint32_t*>(P_slot + t * 48 + i) = val | (val_hi << 16);
      }
    }
#endif
  } else {
    // Warp 3:(0,0), Warp 4:(1,0), Warp 5:(1,1), Warp 6:(2,0), Warp 7:(2,1)
    const int ra = (warp == 3) ? 0 : (warp <= 5) ? 16 : 32;
    const int rb = (warp == 5 || warp == 7) ? 16 : 0;
    tile::float8 ak0 = zero8, ak1 = zero8;
#pragma unroll
    for (int kk = 0; kk < 128; kk += 32) {
      ak0 = tile::mul_add(tile::load_a_smem(&s_k[ra][kk], 136, lane),
                          tile::load_b_smem(&s_k[rb][kk], 136, lane), ak0);
      ak1 = tile::mul_add(tile::load_a_smem(&s_k[ra][kk + 16], 136, lane),
                          tile::load_b_smem(&s_k[rb][kk + 16], 136, lane), ak1);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) acc_k[e] = ak0[e] + ak1[e];
  }
  ts_barrier();  // u.s_q is now dead; union switches to u.wy.

  // Step 2b: Warps 3..7 write their 5 K@K^T tiles; Warp 0 computes and writes the 6th tile (2,2).
  if (warp >= 3) {
    const int ra = (warp == 3) ? 0 : (warp <= 5) ? 16 : 32;
    const int rb = (warp == 5 || warp == 7) ? 16 : 0;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int r = tile::result_row(lane, e);
      const int c = tile::result_col(lane, e);
      const int m = ra + r;
      const int i = rb + c;
      const float val = s_beta[m] * __expf(s_gamma[div3_48(m)] - s_gamma[div3_48(i)]) * acc_k[e];
      if (warp == 3) u.wy.sub.st3a.diag[0][r][c] = (c < r) ? val : 0.0f;
      else if (warp == 4) u.wy.sub.st3a.off[0][r][c] = static_cast<uint16_t>(dev::to_bf16(val));
      else if (warp == 5) u.wy.sub.st3a.diag[1][r][c] = (c < r) ? val : 0.0f;
      else if (warp == 6) u.wy.sub.st3a.off[1][r][c] = static_cast<uint16_t>(dev::to_bf16(val));
      else u.wy.sub.st3a.off[2][r][c] = static_cast<uint16_t>(dev::to_bf16(val));
    }
  } else if (warp == 0) {
    tile::float8 ak0 = zero8, ak1 = zero8;
#pragma unroll
    for (int kk = 0; kk < 128; kk += 32) {
      const tile::Operand a0 = tile::load_a_smem(&s_k[32][kk], 136, lane);
      const tile::Operand a1 = tile::load_a_smem(&s_k[32][kk + 16], 136, lane);
#if defined(TS_TILE_CUDA_MMA)
      ak0 = tile::mul_add(a0, tile::load_b_smem(&s_k[32][kk], 136, lane), ak0);
      ak1 = tile::mul_add(a1, tile::load_b_smem(&s_k[32][kk + 16], 136, lane), ak1);
#else
      ak0 = tile::mul_add(a0, a0, ak0);
      ak1 = tile::mul_add(a1, a1, ak1);
#endif
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int r = tile::result_row(lane, e);
      const int c = tile::result_col(lane, e);
      const int m = 32 + r;
      const int i = 32 + c;
      u.wy.sub.st3a.diag[2][r][c] =
          (c < r) ? (s_beta[m] * __expf(s_gamma[div3_48(m)] - s_gamma[div3_48(i)]) * (ak0[e] + ak1[e])) : 0.0f;
    }
  }
  ts_barrier();

  // Step 3: WMMA-accelerated block triangular inversion T = (I + A)^{-1}.
  // Invert the three diagonal 16x16 blocks in parallel across Warps 0, 1, 2.
  float t_col[16];
  if (warp < 3 && lane < 16) {
    const int c = lane;
    const float (*Lb)[16] = u.wy.sub.st3a.diag[warp];
#pragma unroll
    for (int r = 0; r < 16; ++r) t_col[r] = (r == c) ? 1.0f : 0.0f;
    for (int r = 1; r < 16; ++r) {
      float sum = 0.0f;
      for (int k = 0; k < r; ++k) {
        sum = fmaf(-Lb[r][k], t_col[k], sum);
      }
      if (r > c) t_col[r] = sum;
    }
  }
  ts_barrier();
  if (warp < 3 && lane < 16) {
    const int c = lane;
    const int dst_t = (warp == 0) ? 0 : (warp == 1) ? 2 : 5;
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      const uint16_t bval = static_cast<uint16_t>(dev::to_bf16(t_col[r]));
      u.wy.T[dst_t][r][c] = bval;
      if (warp < 2) u.wy.sub.st3b.T_T[warp][c][r] = bval;
    }
  }
  ts_barrier();

  // 3b: Parallel WMMA: Warp 0 -> M10 = L10 @ T00, Warp 1 -> M21 = L21 @ T11, Warp 2 -> P20 = L20 @ T00.
  tile::float8 acc_p20 = zero8;
  if (warp == 0) {
    const tile::float8 m10 = tile::mul_add(tile::load_a_smem(&u.wy.sub.st3b.off[0][0][0], 16, lane),
                                           tile::load_b_smem(&u.wy.sub.st3b.T_T[0][0][0], 16, lane), zero8);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      u.wy.sub.st3b.tmp_T[0][tile::result_col(lane, e)][tile::result_row(lane, e)] =
          static_cast<uint16_t>(dev::to_bf16(m10[e]));
    }
  } else if (warp == 1) {
    const tile::float8 m21 = tile::mul_add(tile::load_a_smem(&u.wy.sub.st3b.off[2][0][0], 16, lane),
                                           tile::load_b_smem(&u.wy.sub.st3b.T_T[1][0][0], 16, lane), zero8);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      u.wy.sub.st3b.tmp_T[1][tile::result_col(lane, e)][tile::result_row(lane, e)] =
          static_cast<uint16_t>(dev::to_bf16(m21[e]));
    }
  } else if (warp == 2) {
    acc_p20 = tile::mul_add(tile::load_a_smem(&u.wy.sub.st3b.off[1][0][0], 16, lane),
                            tile::load_b_smem(&u.wy.sub.st3b.T_T[0][0][0], 16, lane), zero8);
  }
  ts_barrier();

  // 3c: Parallel WMMA: Warp 0 -> T10 = -T11 @ M10, Warp 1 -> T21 = -T22 @ M21.
  if (warp == 0) {
    const tile::float8 t10 = tile::mul_add(tile::load_a_smem(&u.wy.T[2][0][0], 16, lane),
                                           tile::load_b_smem(&u.wy.sub.st3b.tmp_T[0][0][0], 16, lane), zero8);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int r = tile::result_row(lane, e);
      const int c = tile::result_col(lane, e);
      const uint16_t bval = static_cast<uint16_t>(dev::to_bf16(-t10[e]));
      u.wy.T[1][r][c] = bval;
      u.wy.sub.st3b.tmp_T[2][c][r] = bval;
    }
  } else if (warp == 1) {
    const tile::float8 t21 = tile::mul_add(tile::load_a_smem(&u.wy.T[5][0][0], 16, lane),
                                           tile::load_b_smem(&u.wy.sub.st3b.tmp_T[1][0][0], 16, lane), zero8);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      u.wy.T[4][tile::result_row(lane, e)][tile::result_col(lane, e)] = static_cast<uint16_t>(dev::to_bf16(-t21[e]));
    }
  }
  ts_barrier();

  // 3d: Warp 2 -> M20 = P20 + L21 @ T10, then T20 = -T22 @ M20.
  if (warp == 2) {
    const tile::float8 m20 = tile::mul_add(tile::load_a_smem(&u.wy.sub.st3b.off[2][0][0], 16, lane),
                                           tile::load_b_smem(&u.wy.sub.st3b.tmp_T[2][0][0], 16, lane), acc_p20);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      u.wy.sub.st3b.tmp_T[0][tile::result_col(lane, e)][tile::result_row(lane, e)] =
          static_cast<uint16_t>(dev::to_bf16(m20[e]));
    }
  }
  ts_barrier();
  if (warp == 2) {
    const tile::float8 t20 = tile::mul_add(tile::load_a_smem(&u.wy.T[5][0][0], 16, lane),
                                           tile::load_b_smem(&u.wy.sub.st3b.tmp_T[0][0][0], 16, lane), zero8);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      u.wy.T[3][tile::result_row(lane, e)][tile::result_col(lane, e)] = static_cast<uint16_t>(dev::to_bf16(-t20[e]));
    }
  }
  ts_barrier();

  // Step 4a: 8-warp W = T @ K_sc (48x128) and transposed K_end^T (128x48) in 4 strips of 32 cols.
  const int d_loc = tid & 31;
  const int m_grp = tid >> 5;  // 0..7 -> 6 rows per thread
  for (int d0 = 0; d0 < 128; d0 += 32) {
    float kv_reg[6];
#pragma unroll
    for (int mi = 0; mi < 6; ++mi) {
      const int m = mi * 8 + m_grp;
      const float kv = load_bf16(s_k[m][d0 + d_loc]);
      kv_reg[mi] = kv;
      u.wy.sub.B_T[d_loc][m] = static_cast<uint16_t>(dev::to_bf16(s_beta[m] * s_exp_g[m] * kv));
    }
    ts_barrier();
    // 6 output tiles across warps 0..5 (max 3 WMMAs/warp, all 6 tiles written in parallel).
    if (warp < 6) {
      const int c_base = (warp & 1) * 16;
      const int r_blk = 2 - (warp >> 1);  // warps 0,1->blk2, 2,3->blk1, 4,5->blk0
      tile::float8 acc = zero8;
      if (r_blk == 2) {
        acc = tile::mul_add(tile::load_a_smem(&u.wy.T[3][0][0], 16, lane),
                            tile::load_b_smem(&u.wy.sub.B_T[c_base][0], 56, lane), acc);
        acc = tile::mul_add(tile::load_a_smem(&u.wy.T[4][0][0], 16, lane),
                            tile::load_b_smem(&u.wy.sub.B_T[c_base][16], 56, lane), acc);
        acc = tile::mul_add(tile::load_a_smem(&u.wy.T[5][0][0], 16, lane),
                            tile::load_b_smem(&u.wy.sub.B_T[c_base][32], 56, lane), acc);
      } else if (r_blk == 1) {
        acc = tile::mul_add(tile::load_a_smem(&u.wy.T[1][0][0], 16, lane),
                            tile::load_b_smem(&u.wy.sub.B_T[c_base][0], 56, lane), acc);
        acc = tile::mul_add(tile::load_a_smem(&u.wy.T[2][0][0], 16, lane),
                            tile::load_b_smem(&u.wy.sub.B_T[c_base][16], 56, lane), acc);
      } else {
        acc = tile::mul_add(tile::load_a_smem(&u.wy.T[0][0][0], 16, lane),
                            tile::load_b_smem(&u.wy.sub.B_T[c_base][0], 56, lane), acc);
      }
      const int r_off = r_blk * 16;
#if defined(TS_TILE_CUDA_MMA)
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const int r = tile::result_row(lane, e);
        const int c = tile::result_col(lane, e);
        const uint32_t v0 = static_cast<uint32_t>(dev::to_bf16(acc[e]));
        const uint32_t v1 = static_cast<uint32_t>(dev::to_bf16(acc[e + 1]));
        *reinterpret_cast<uint32_t*>(W_slot + (r_off + r) * 128 + d0 + c_base + c) = v0 | (v1 << 16);
      }
#else
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int r = tile::result_row(lane, e);
        const int c = tile::result_col(lane, e);
        const uint32_t v0 = static_cast<uint32_t>(dev::to_bf16(acc[e]));
        const uint32_t v1 = ts_shfl_xor(v0, 1);
        if ((lane & 1) == 0) {
          *reinterpret_cast<uint32_t*>(W_slot + (r_off + r) * 128 + d0 + c_base + c) = v0 | (v1 << 16);
        }
      }
#endif
    }
    ts_barrier();
#pragma unroll
    for (int mi = 0; mi < 6; ++mi) {
      const int m = mi * 8 + m_grp;
      u.wy.sub.B_T[d_loc][m] = static_cast<uint16_t>(dev::to_bf16(s_exp_end[m] * kv_reg[mi]));
    }
    ts_barrier();
    if (tid < 192) {
      const int dr = tid / 6;
      const int m8 = (tid - dr * 6) * 8;
      *reinterpret_cast<ts_u32x4*>(K_end_slot + (d0 + dr) * 48 + m8) =
          *reinterpret_cast<const ts_u32x4*>(&u.wy.sub.B_T[dr][m8]);
    }
    if (d0 + 32 < 128) ts_barrier();
  }

  // Step 4b: Single-pass vectorized V load into dead s_k (as uint16_t [64][56]) + 8-warp balanced U = T @ V_sc (48x64).
  uint16_t (*s_Vsc_T)[56] = reinterpret_cast<uint16_t (*)[56]>(s_k);
  const bool v_aligned8 = ((reinterpret_cast<uintptr_t>(v) & 7u) == 0u) && ((ldv & 3) == 0);
  const int dv4 = tid & 15;     // 0..15 -> 4 BF16s each = 64 cols
  const int vm_grp = tid >> 4;  // 0..15 -> 3 rows each = 48 rows
#pragma unroll
  for (int mi = 0; mi < 3; ++mi) {
    const int m = mi * 16 + vm_grp;
    const int t = div3_48(m);
    const int j = m - t * 3;
    float4 vv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (t < c_eff) {
      const size_t tok = static_cast<size_t>(tok0 + t_base + t);
      const uint16_t* vp = v + tok * static_cast<size_t>(ldv) + static_cast<size_t>(h * 3 + j) * 64u + dv4 * 4;
      vv = load_bf16x4(vp, v_aligned8);
    }
    const float bm = s_beta[m];
    s_Vsc_T[dv4 * 4 + 0][m] = static_cast<uint16_t>(dev::to_bf16(bm * vv.x));
    s_Vsc_T[dv4 * 4 + 1][m] = static_cast<uint16_t>(dev::to_bf16(bm * vv.y));
    s_Vsc_T[dv4 * 4 + 2][m] = static_cast<uint16_t>(dev::to_bf16(bm * vv.z));
    s_Vsc_T[dv4 * 4 + 3][m] = static_cast<uint16_t>(dev::to_bf16(bm * vv.w));
  }
  ts_barrier();

  // Perfect 3-WMMA load balance across all 8 warps:
  // Warps 0..3 -> row block 2 (3 WMMAs); Warps 4..7 -> row blocks 0 (1 WMMA) + 1 (2 WMMAs).
  if (warp < 4) {
    const int c_base = warp * 16;
    tile::float8 u2 = tile::mul_add(tile::load_a_smem(&u.wy.T[3][0][0], 16, lane),
                                    tile::load_b_smem(&s_Vsc_T[c_base][0], 56, lane), zero8);
    u2 = tile::mul_add(tile::load_a_smem(&u.wy.T[4][0][0], 16, lane),
                       tile::load_b_smem(&s_Vsc_T[c_base][16], 56, lane), u2);
    u2 = tile::mul_add(tile::load_a_smem(&u.wy.T[5][0][0], 16, lane),
                       tile::load_b_smem(&s_Vsc_T[c_base][32], 56, lane), u2);
#if defined(TS_TILE_CUDA_MMA)
#pragma unroll
    for (int e = 0; e < 8; e += 2) {
      const int r = tile::result_row(lane, e);
      const int c = tile::result_col(lane, e);
      const uint32_t x2 = static_cast<uint32_t>(dev::to_bf16(u2[e]));
      const uint32_t x2_hi = static_cast<uint32_t>(dev::to_bf16(u2[e + 1]));
      *reinterpret_cast<uint32_t*>(U_slot + (32 + r) * 64 + c_base + c) = x2 | (x2_hi << 16);
    }
#else
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int r = tile::result_row(lane, e);
      const int c = tile::result_col(lane, e);
      const uint32_t x2 = static_cast<uint32_t>(dev::to_bf16(u2[e]));
      const uint32_t x2_hi = ts_shfl_xor(x2, 1);
      if ((lane & 1) == 0) {
        *reinterpret_cast<uint32_t*>(U_slot + (32 + r) * 64 + c_base + c) = x2 | (x2_hi << 16);
      }
    }
#endif
  } else {
    const int c_base = (warp - 4) * 16;
    const tile::Operand b0 = tile::load_b_smem(&s_Vsc_T[c_base][0], 56, lane);
    const tile::Operand b1 = tile::load_b_smem(&s_Vsc_T[c_base][16], 56, lane);
    const tile::float8 u0 = tile::mul_add(tile::load_a_smem(&u.wy.T[0][0][0], 16, lane), b0, zero8);
    tile::float8 u1 = tile::mul_add(tile::load_a_smem(&u.wy.T[1][0][0], 16, lane), b0, zero8);
    u1 = tile::mul_add(tile::load_a_smem(&u.wy.T[2][0][0], 16, lane), b1, u1);
#if defined(TS_TILE_CUDA_MMA)
#pragma unroll
    for (int e = 0; e < 8; e += 2) {
      const int r = tile::result_row(lane, e);
      const int c = tile::result_col(lane, e);
      const uint32_t x0 = static_cast<uint32_t>(dev::to_bf16(u0[e]));
      const uint32_t x0_hi = static_cast<uint32_t>(dev::to_bf16(u0[e + 1]));
      const uint32_t x1 = static_cast<uint32_t>(dev::to_bf16(u1[e]));
      const uint32_t x1_hi = static_cast<uint32_t>(dev::to_bf16(u1[e + 1]));
      *reinterpret_cast<uint32_t*>(U_slot + r * 64 + c_base + c) = x0 | (x0_hi << 16);
      *reinterpret_cast<uint32_t*>(U_slot + (16 + r) * 64 + c_base + c) = x1 | (x1_hi << 16);
    }
#else
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int r = tile::result_row(lane, e);
      const int c = tile::result_col(lane, e);
      const uint32_t x0 = static_cast<uint32_t>(dev::to_bf16(u0[e]));
      const uint32_t x0_hi = ts_shfl_xor(x0, 1);
      const uint32_t x1 = static_cast<uint32_t>(dev::to_bf16(u1[e]));
      const uint32_t x1_hi = ts_shfl_xor(x1, 1);
      if ((lane & 1) == 0) {
        *reinterpret_cast<uint32_t*>(U_slot + r * 64 + c_base + c) = x0 | (x0_hi << 16);
        *reinterpret_cast<uint32_t*>(U_slot + (16 + r) * 64 + c_base + c) = x1 | (x1_hi << 16);
      }
    }
#endif
  }
}

// Kernel 2 (gfx11/gfx12): Register-resident S_tile (16x128 FP32) scan across chunks using 16x16x16 BF16->FP32 WMMA.
// Reads pre-transposed K_end^T (128x48) directly from L2/global -> LDS = 6.1 KB.
// Uses 2-accumulator WMMA ILP for W@S^T and Q@S^T + packed 32-bit stores for s_S_bf16 and y_out.
// Grid: (n_heads * 4, rows), Block: 128 (4 warps; dv_tile = 16).
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) gdp_chunk_scan_out_128x64_kernel(
    const uint16_t* W_buf, const uint16_t* K_end_buf, const uint16_t* U_buf, const uint16_t* Q_sc_buf,
    const uint16_t* P_buf, const float* g_end_buf, uint8_t* fixed_base, size_t fixed_stride, size_t state_off,
    uint16_t* y_out, int ldy, const int32_t* row_seq, const int32_t* row_ntok, const int32_t* row_tok0, int max_seqs,
    int rows, int n_heads, int t_off, int slab_chunks) {
  const int bx = static_cast<int>(ts_block_x());
  const int h = bx >> 2;
  const int dv0 = (bx & 3) * 16;
  const int row = static_cast<int>(ts_block_y());
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid >> 5;  // 0..3
  const int lane = tid & 31;  // 0..31
  if (h >= n_heads || row >= rows) return;

  const int seq = row_seq[row];
  if (seq < 0 || seq >= max_seqs) return;
  const int ntok = row_ntok ? row_ntok[row] : 1;
  if (t_off >= ntok) return;
  const int rem_tok = ntok - t_off;
  const int n_chunks = (((rem_tok + 15) >> 4) < slab_chunks) ? ((rem_tok + 15) >> 4) : slab_chunks;
  const int tok0 = row_tok0 ? row_tok0[row] : row;

  const size_t head_elems = 64u * 128u;
  float* s_head = reinterpret_cast<float*>(fixed_base + static_cast<size_t>(seq) * fixed_stride + state_off) +
                  static_cast<size_t>(h) * head_elems;

  TS_SHARED __attribute__((aligned(16))) uint16_t s_S_bf16[16][136];
  TS_SHARED __attribute__((aligned(16))) uint16_t s_Ueff_T[16][56];

  // Load S_tile (16x128 FP32) into registers: warp w owns columns [32*w .. 32*w + 31].
  tile::float8 s0, s1;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int r = tile::result_row(lane, e);
    const int c = tile::result_col(lane, e);
    s0[e] = s_head[static_cast<size_t>(dv0 + r) * 128u + static_cast<size_t>(warp * 32 + c)];
    s1[e] = s_head[static_cast<size_t>(dv0 + r) * 128u + static_cast<size_t>(warp * 32 + 16 + c)];
  }

  const size_t slot_base =
      (static_cast<size_t>(row) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
      static_cast<size_t>(slab_chunks);
  const tile::float8 zero8 = {0, 0, 0, 0, 0, 0, 0, 0};

  for (int c_local = 0; c_local < n_chunks; ++c_local) {
    const size_t slot = slot_base + static_cast<size_t>(c_local);
    const int t_base = t_off + c_local * 16;
    const int c_eff = (ntok - t_base < 16) ? (ntok - t_base) : 16;

    const uint16_t* W_c = W_buf + slot * (48u * 128u);
    const uint16_t* K_end_c = K_end_buf + slot * (128u * 48u);
    const uint16_t* U_c = U_buf + slot * (48u * 64u);
    const uint16_t* Q_sc_c = Q_sc_buf + slot * (16u * 128u);
    const uint16_t* P_c = P_buf + slot * (16u * 48u);

    // Stage current S_tile to BF16 SMEM using packed 32-bit stores.
#if defined(TS_TILE_CUDA_MMA)
#pragma unroll
    for (int e = 0; e < 8; e += 2) {
      const int r = tile::result_row(lane, e);
      const int c = tile::result_col(lane, e);
      const uint32_t v0 = static_cast<uint32_t>(dev::to_bf16(s0[e]));
      const uint32_t v0_hi = static_cast<uint32_t>(dev::to_bf16(s0[e + 1]));
      const uint32_t v1 = static_cast<uint32_t>(dev::to_bf16(s1[e]));
      const uint32_t v1_hi = static_cast<uint32_t>(dev::to_bf16(s1[e + 1]));
      *reinterpret_cast<uint32_t*>(&s_S_bf16[r][warp * 32 + c]) = v0 | (v0_hi << 16);
      *reinterpret_cast<uint32_t*>(&s_S_bf16[r][warp * 32 + 16 + c]) = v1 | (v1_hi << 16);
    }
#else
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int r = tile::result_row(lane, e);
      const int c = tile::result_col(lane, e);
      const uint32_t v0 = static_cast<uint32_t>(dev::to_bf16(s0[e]));
      const uint32_t v1 = static_cast<uint32_t>(dev::to_bf16(s1[e]));
      const uint32_t v0_hi = ts_shfl_xor(v0, 1);
      const uint32_t v1_hi = ts_shfl_xor(v1, 1);
      if ((lane & 1) == 0) {
        *reinterpret_cast<uint32_t*>(&s_S_bf16[r][warp * 32 + c]) = v0 | (v0_hi << 16);
        *reinterpret_cast<uint32_t*>(&s_S_bf16[r][warp * 32 + 16 + c]) = v1 | (v1_hi << 16);
      }
    }
#endif
    ts_barrier();

    // Warps 0..2: U_eff[warp*16..+15] = U - W @ S^T -> s_Ueff_T[dv][m].
    // Warp 3: y_acc = Q_scaled @ S^T. Uses 2 accumulators for WMMA ILP.
    tile::float8 acc0 = zero8;
    tile::float8 acc1 = zero8;
    const uint16_t* A_base = (warp < 3) ? (W_c + static_cast<size_t>(warp * 16) * 128u) : Q_sc_c;
#pragma unroll
    for (int kk = 0; kk < 128; kk += 32) {
      acc0 = tile::mul_add(tile::load_a(A_base + kk, 128, lane),
                           tile::load_b_smem(&s_S_bf16[0][kk], 136, lane), acc0);
      acc1 = tile::mul_add(tile::load_a(A_base + kk + 16, 128, lane),
                           tile::load_b_smem(&s_S_bf16[0][kk + 16], 136, lane), acc1);
    }
    tile::float8 acc;
#pragma unroll
    for (int e = 0; e < 8; ++e) acc[e] = acc0[e] + acc1[e];
    if (warp < 3) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int r = tile::result_row(lane, e);
        const int col = tile::result_col(lane, e);
        const int m = warp * 16 + r;
        const float u_eff = load_bf16(U_c[static_cast<size_t>(m) * 64u + static_cast<size_t>(dv0 + col)]) - acc[e];
        s_Ueff_T[col][m] = static_cast<uint16_t>(dev::to_bf16(u_eff));
      }
    }
    ts_barrier();

    // Warp 3: Y_tile = Q_scaled @ S^T + P @ U_eff -> write y_out with packed 32-bit stores.
    if (warp == 3) {
#pragma unroll
      for (int kk = 0; kk < 48; kk += 16) {
        const tile::Operand a_p = tile::load_a(P_c + kk, 48, lane);
        const tile::Operand b_u = tile::load_b_smem(&s_Ueff_T[0][kk], 56, lane);
        acc = tile::mul_add(a_p, b_u, acc);
      }
#if defined(TS_TILE_CUDA_MMA)
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        const int t = tile::result_row(lane, e);
        const int col = tile::result_col(lane, e);
        if (t < c_eff) {
          const uint32_t y0 = static_cast<uint32_t>(dev::to_bf16(acc[e]));
          const uint32_t y1 = static_cast<uint32_t>(dev::to_bf16(acc[e + 1]));
          const size_t tok = static_cast<size_t>(tok0 + t_base + t);
          *reinterpret_cast<uint32_t*>(
              y_out + tok * static_cast<size_t>(ldy) + static_cast<size_t>(h) * 64u + dv0 + col) = y0 | (y1 << 16);
        }
      }
#else
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int t = tile::result_row(lane, e);
        const int col = tile::result_col(lane, e);
        const uint32_t y0 = static_cast<uint32_t>(dev::to_bf16(acc[e]));
        const uint32_t y1 = ts_shfl_xor(y0, 1);
        if (t < c_eff && (lane & 1) == 0) {
          const size_t tok = static_cast<size_t>(tok0 + t_base + t);
          *reinterpret_cast<uint32_t*>(
              y_out + tok * static_cast<size_t>(ldy) + static_cast<size_t>(h) * 64u + dv0 + col) = y0 | (y1 << 16);
        }
      }
#endif
    }

    // All 4 warps: S_tile = exp(g_end) * S_tile + U_eff^T @ K_end (K_end_c is pre-transposed [128][48]).
    const float decay_end = __expf(g_end_buf[slot]);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      s0[e] *= decay_end;
      s1[e] *= decay_end;
    }
#pragma unroll
    for (int kk = 0; kk < 48; kk += 16) {
      const tile::Operand a_u = tile::load_a_smem(&s_Ueff_T[0][kk], 56, lane);
      const tile::Operand b_k0 = tile::load_b(K_end_c + static_cast<size_t>(warp * 32) * 48u + kk, 48, lane);
      const tile::Operand b_k1 = tile::load_b(K_end_c + static_cast<size_t>(warp * 32 + 16) * 48u + kk, 48, lane);
      s0 = tile::mul_add(a_u, b_k0, s0);
      s1 = tile::mul_add(a_u, b_k1, s1);
    }
  }

  // Store updated S_tile back to fixed_base.
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int r = tile::result_row(lane, e);
    const int c = tile::result_col(lane, e);
    s_head[static_cast<size_t>(dv0 + r) * 128u + static_cast<size_t>(warp * 32 + c)] = s0[e];
    s_head[static_cast<size_t>(dv0 + r) * 128u + static_cast<size_t>(warp * 32 + 16 + c)] = s1[e];
  }
}
#else
// Kernel 1 (CUDA/scalar fallback): Prepares per-chunk W (48x128), K_end (48x128), U (48x64), Q_scaled (16x128), P (16x48), and g_end.
// Grid: (n_heads, slab_chunks, rows), Block: 128 (4 warps). All expf() arguments are <= 0 (overflow-free).
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) gdp_chunk_wy_prep_128x64_kernel(
    const uint16_t* q, int ldq, const uint16_t* k, int ldk, const uint16_t* v, int ldv, const uint16_t* a, int lda,
    const uint16_t* b, int ldb, const uint16_t* a_log, const uint16_t* dt_bias, const int32_t* row_seq,
    const int32_t* row_ntok, const int32_t* row_tok0, int max_seqs, int rows, int n_heads, int t_off, int slab_chunks,
    uint16_t* W_buf, uint16_t* K_end_buf, uint16_t* U_buf, uint16_t* Q_sc_buf, uint16_t* P_buf, float* g_end_buf) {
  constexpr float kL2Eps = 1e-6f;
  const int h = static_cast<int>(ts_block_x());
  const int c_local = static_cast<int>(ts_block_y());
  const int row = static_cast<int>(ts_block_z());
  const int tid = static_cast<int>(ts_thread_x());
  if (h >= n_heads || c_local >= slab_chunks || row >= rows) return;

  const int seq = row_seq[row];
  if (seq < 0 || seq >= max_seqs) return;
  const int ntok = row_ntok ? row_ntok[row] : 1;
  const int t_base = t_off + c_local * 16;
  if (t_base >= ntok) return;
  const int c_eff = (ntok - t_base < 16) ? (ntok - t_base) : 16;
  const int tok0 = row_tok0 ? row_tok0[row] : row;

  const size_t slot =
      (static_cast<size_t>(row) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
          static_cast<size_t>(slab_chunks) +
      static_cast<size_t>(c_local);
  uint16_t* W_slot = W_buf + slot * (48u * 128u);
  uint16_t* K_end_slot = K_end_buf + slot * (48u * 128u);
  uint16_t* U_slot = U_buf + slot * (48u * 64u);
  uint16_t* Q_sc_slot = Q_sc_buf + slot * (16u * 128u);
  uint16_t* P_slot = P_buf + slot * (16u * 48u);

  TS_SHARED __attribute__((aligned(16))) float s_k[48][128];
  TS_SHARED __attribute__((aligned(16))) float s_q[16][128];
  TS_SHARED __attribute__((aligned(16))) float s_A[48][48];
  TS_SHARED float s_gamma[16];
  TS_SHARED float s_beta[48];
  TS_SHARED float s_exp_g[48];
  TS_SHARED float s_exp_end[48];

  const int sub = tid & 7;
  const int grp = tid >> 3;  // 0..15
  const bool k_aligned8 = ((reinterpret_cast<uintptr_t>(k) & 7u) == 0u) && ((ldk & 3) == 0);
  const bool q_aligned8 = ((reinterpret_cast<uintptr_t>(q) & 7u) == 0u) && ((ldq & 3) == 0);

  // Step 1a: Load & L2-normalize 48 rows of k into s_k[48][128].
#pragma unroll
  for (int pass = 0; pass < 3; ++pass) {
    const int m = pass * 16 + grp;
    const int t = m / 3;
    const int j = m - t * 3;
    float4 k_reg[4];
    float nsum = 0.0f;
    if (t < c_eff) {
      const size_t tok = static_cast<size_t>(tok0 + t_base + t);
      const uint16_t* k_ptr = k + tok * static_cast<size_t>(ldk) + static_cast<size_t>(h * 3 + j) * 128u;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float4 kv = load_bf16x4(k_ptr + ((i * 8 + sub) << 2), k_aligned8);
        k_reg[i] = kv;
        nsum = fmaf(kv.x, kv.x, nsum);
        nsum = fmaf(kv.y, kv.y, nsum);
        nsum = fmaf(kv.z, kv.z, nsum);
        nsum = fmaf(kv.w, kv.w, nsum);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) k_reg[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    nsum += ts_shfl_xor(nsum, 1);
    nsum += ts_shfl_xor(nsum, 2);
    nsum += ts_shfl_xor(nsum, 4);
    const float inv = (t < c_eff) ? rsqrtf(nsum + kL2Eps) : 0.0f;
    float4* dst_k4 = reinterpret_cast<float4*>(s_k[m]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      dst_k4[i * 8 + sub] = make_float4(k_reg[i].x * inv, k_reg[i].y * inv, k_reg[i].z * inv, k_reg[i].w * inv);
    }
  }

  // Step 1b: Load & L2-normalize 16 rows of q (scaled by 1/sqrt(128)) into s_q[16][128].
  {
    const int t = grp;
    float4 q_reg[4];
    float nsum = 0.0f;
    if (t < c_eff) {
      const size_t tok = static_cast<size_t>(tok0 + t_base + t);
      const uint16_t* q_ptr = q + tok * static_cast<size_t>(ldq) + static_cast<size_t>(h) * 128u;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float4 qv = load_bf16x4(q_ptr + ((i * 8 + sub) << 2), q_aligned8);
        q_reg[i] = qv;
        nsum = fmaf(qv.x, qv.x, nsum);
        nsum = fmaf(qv.y, qv.y, nsum);
        nsum = fmaf(qv.z, qv.z, nsum);
        nsum = fmaf(qv.w, qv.w, nsum);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) q_reg[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    nsum += ts_shfl_xor(nsum, 1);
    nsum += ts_shfl_xor(nsum, 2);
    nsum += ts_shfl_xor(nsum, 4);
    const float inv_q = (t < c_eff) ? (rsqrtf(nsum + kL2Eps) * rsqrtf(128.0f)) : 0.0f;
    float4* dst_q4 = reinterpret_cast<float4*>(s_q[t]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      dst_q4[i * 8 + sub] = make_float4(q_reg[i].x * inv_q, q_reg[i].y * inv_q, q_reg[i].z * inv_q, q_reg[i].w * inv_q);
    }
  }

  // Step 1c: Compute per-token decay g_t <= 0 and Householder beta[0..47].
  if (tid < 16) {
    float g_t = 0.0f;
    if (tid < c_eff) {
      const float exp_a_log = expf(load_bf16(a_log[h]));
      const float dt_b = load_bf16(dt_bias[h]);
      const size_t tok = static_cast<size_t>(tok0 + t_base + tid);
      const float a_val = load_bf16(a[tok * static_cast<size_t>(lda) + h]);
      g_t = -exp_a_log * softplus_f(a_val + dt_b);
    }
    s_gamma[tid] = g_t;
  }
  if (tid < 48) {
    const int t = tid / 3;
    const int j = tid - t * 3;
    float b_val = 0.0f;
    if (t < c_eff) {
      const size_t tok = static_cast<size_t>(tok0 + t_base + t);
      b_val = sigmoid_f(load_bf16(b[tok * static_cast<size_t>(ldb) + h * 3 + j]));
    }
    s_beta[tid] = b_val;
  }
  ts_barrier();

  if (tid == 0) {
    float acc = 0.0f;
#pragma unroll
    for (int t = 0; t < 16; ++t) {
      acc += s_gamma[t];
      s_gamma[t] = acc;
    }
    g_end_buf[slot] = acc;
  }
  ts_barrier();

  if (tid < 48) {
    const float gm = s_gamma[tid / 3];
    s_exp_g[tid] = expf(gm);
    s_exp_end[tid] = expf(s_gamma[15] - gm);
  }
  ts_barrier();

  // Write K_end (48x128 BF16) and Q_scaled (16x128 BF16) directly to scratch.
  for (int m = 0; m < 48; ++m) {
    K_end_slot[m * 128 + tid] = static_cast<uint16_t>(dev::to_bf16(s_exp_end[m] * s_k[m][tid]));
  }
  for (int t = 0; t < 16; ++t) {
    Q_sc_slot[t * 128 + tid] = static_cast<uint16_t>(dev::to_bf16(s_exp_g[t * 3] * s_q[t][tid]));
  }

  // Step 2a: Compute strictly lower triangular A[m][i] = beta[m] * exp(G[m] - G[i]) * (k_hat[m] . k_hat[i]) for i < m.
  for (int p = tid; p < 1128; p += 128) {
    const int r = p / 47;
    const int c = p - r * 47;
    const int m = (c < r) ? r : (47 - r);
    const int i = (c < r) ? c : (46 - c);
    const float4* km = reinterpret_cast<const float4*>(s_k[m]);
    const float4* ki = reinterpret_cast<const float4*>(s_k[i]);
    float dot = 0.0f;
#pragma unroll 8
    for (int d4 = 0; d4 < 32; ++d4) {
      const float4 a4 = km[d4];
      const float4 b4 = ki[d4];
      dot = fmaf(a4.x, b4.x, dot);
      dot = fmaf(a4.y, b4.y, dot);
      dot = fmaf(a4.z, b4.z, dot);
      dot = fmaf(a4.w, b4.w, dot);
    }
    s_A[m][i] = s_beta[m] * expf(s_gamma[m / 3] - s_gamma[i / 3]) * dot;
  }

  // Step 2b: Compute P[t][i] = exp(Gamma[t] - G[i]) * (q_tilde[t] . k_hat[i]) for i < (t + 1) * 3, else 0.
  for (int p = tid; p < 768; p += 128) {
    const int t = p / 48;
    const int i = p - t * 48;
    uint16_t val = 0u;
    if (i < (t + 1) * 3) {
      const float4* qt = reinterpret_cast<const float4*>(s_q[t]);
      const float4* ki = reinterpret_cast<const float4*>(s_k[i]);
      float dot = 0.0f;
#pragma unroll 8
      for (int d4 = 0; d4 < 32; ++d4) {
        const float4 a4 = qt[d4];
        const float4 b4 = ki[d4];
        dot = fmaf(a4.x, b4.x, dot);
        dot = fmaf(a4.y, b4.y, dot);
        dot = fmaf(a4.z, b4.z, dot);
        dot = fmaf(a4.w, b4.w, dot);
      }
      val = static_cast<uint16_t>(dev::to_bf16(expf(s_gamma[t] - s_gamma[i / 3]) * dot));
    }
    P_slot[p] = val;
  }
  ts_barrier();

  // Step 3: Forward substitution (I + A) W = K_scaled in FP32, parallelized across all 128 columns (d = tid).
  for (int m = 0; m < 48; ++m) {
    float acc = s_beta[m] * s_exp_g[m] * s_k[m][tid];
    for (int i = 0; i < m; ++i) {
      acc = fmaf(-s_A[m][i], s_k[i][tid], acc);
    }
    s_k[m][tid] = acc;
    W_slot[m * 128 + tid] = static_cast<uint16_t>(dev::to_bf16(acc));
  }

  // Step 4: Forward substitution (I + A) U = V_scaled in FP32, parallelized across 64 columns (dv = tid).
  if (tid < 64) {
    const int dv = tid;
    for (int m = 0; m < 48; ++m) {
      const int t = m / 3;
      const int j = m - t * 3;
      float v_val = 0.0f;
      if (t < c_eff) {
        const size_t tok = static_cast<size_t>(tok0 + t_base + t);
        v_val = load_bf16(v[tok * static_cast<size_t>(ldv) + static_cast<size_t>(h * 3 + j) * 64u + dv]);
      }
      float acc = s_beta[m] * v_val;
      for (int i = 0; i < m; ++i) {
        acc = fmaf(-s_A[m][i], s_k[i][dv], acc);
      }
      s_k[m][dv] = acc;
      U_slot[m * 64 + dv] = static_cast<uint16_t>(dev::to_bf16(acc));
    }
  }
}

// Kernel 2: Register-resident S_tile (16x128 FP32) scan across chunks using 16x16x16 BF16->FP32 WMMA/MMA.
// Grid: (n_heads * 4, rows), Block: 128 (4 warps; dv_tile = 16).
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) gdp_chunk_scan_out_128x64_kernel(
    const uint16_t* W_buf, const uint16_t* K_end_buf, const uint16_t* U_buf, const uint16_t* Q_sc_buf,
    const uint16_t* P_buf, const float* g_end_buf, uint8_t* fixed_base, size_t fixed_stride, size_t state_off,
    uint16_t* y_out, int ldy, const int32_t* row_seq, const int32_t* row_ntok, const int32_t* row_tok0, int max_seqs,
    int rows, int n_heads, int t_off, int slab_chunks) {
  const int bx = static_cast<int>(ts_block_x());
  const int h = bx >> 2;
  const int dv0 = (bx & 3) * 16;
  const int row = static_cast<int>(ts_block_y());
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid / TS_WARP_SIZE;  // 0..3
  const int lane = tid % TS_WARP_SIZE;  // 0..31
  if (h >= n_heads || row >= rows) return;

  const int seq = row_seq[row];
  if (seq < 0 || seq >= max_seqs) return;
  const int ntok = row_ntok ? row_ntok[row] : 1;
  if (t_off >= ntok) return;
  const int rem_tok = ntok - t_off;
  const int n_chunks = (((rem_tok + 15) >> 4) < slab_chunks) ? ((rem_tok + 15) >> 4) : slab_chunks;
  const int tok0 = row_tok0 ? row_tok0[row] : row;

  const size_t head_elems = 64u * 128u;
  float* s_head = reinterpret_cast<float*>(fixed_base + static_cast<size_t>(seq) * fixed_stride + state_off) +
                  static_cast<size_t>(h) * head_elems;

  TS_SHARED __attribute__((aligned(16))) uint16_t s_S_bf16[16][136];
  TS_SHARED __attribute__((aligned(16))) uint16_t s_Ueff_T[16][56];
  TS_SHARED __attribute__((aligned(16))) uint16_t s_Kend_T[128][56];

  // Load S_tile (16x128 FP32) into registers: warp w owns columns [32*w .. 32*w + 31].
  tile::float8 s0, s1;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int r = tile::result_row(lane, e);
    const int c = tile::result_col(lane, e);
    s0[e] = s_head[static_cast<size_t>(dv0 + r) * 128u + static_cast<size_t>(warp * 32 + c)];
    s1[e] = s_head[static_cast<size_t>(dv0 + r) * 128u + static_cast<size_t>(warp * 32 + 16 + c)];
  }

  const size_t slot_base =
      (static_cast<size_t>(row) * static_cast<size_t>(n_heads) + static_cast<size_t>(h)) *
      static_cast<size_t>(slab_chunks);
  const tile::float8 zero8 = {0, 0, 0, 0, 0, 0, 0, 0};

  for (int c_local = 0; c_local < n_chunks; ++c_local) {
    const size_t slot = slot_base + static_cast<size_t>(c_local);
    const int t_base = t_off + c_local * 16;
    const int c_eff = (ntok - t_base < 16) ? (ntok - t_base) : 16;

    const uint16_t* W_c = W_buf + slot * (48u * 128u);
    const uint16_t* K_end_c = K_end_buf + slot * (48u * 128u);
    const uint16_t* U_c = U_buf + slot * (48u * 64u);
    const uint16_t* Q_sc_c = Q_sc_buf + slot * (16u * 128u);
    const uint16_t* P_c = P_buf + slot * (16u * 48u);

    // Stage current S_tile to BF16 SMEM for W @ S^T and Q_scaled @ S^T.
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int r = tile::result_row(lane, e);
      const int c = tile::result_col(lane, e);
      s_S_bf16[r][warp * 32 + c] = static_cast<uint16_t>(dev::to_bf16(s0[e]));
      s_S_bf16[r][warp * 32 + 16 + c] = static_cast<uint16_t>(dev::to_bf16(s1[e]));
    }
    ts_barrier();

    // Warps 0..2: U_eff[warp*16..+15] = U - W @ S^T -> s_Ueff_T[dv][m].
    // Warp 3: y_acc = Q_scaled @ S^T.
    tile::float8 acc = zero8;
    const uint16_t* A_base = (warp < 3) ? (W_c + static_cast<size_t>(warp * 16) * 128u) : Q_sc_c;
#pragma unroll
    for (int kk = 0; kk < 128; kk += 16) {
      const tile::Operand a_op = tile::load_a(A_base + kk, 128, lane);
      const tile::Operand b_op = tile::load_b_smem(&s_S_bf16[0][kk], 136, lane);
      acc = tile::mul_add(a_op, b_op, acc);
    }
    if (warp < 3) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int r = tile::result_row(lane, e);
        const int col = tile::result_col(lane, e);
        const int m = warp * 16 + r;
        const float u_eff = load_bf16(U_c[static_cast<size_t>(m) * 64u + static_cast<size_t>(dv0 + col)]) - acc[e];
        s_Ueff_T[col][m] = static_cast<uint16_t>(dev::to_bf16(u_eff));
      }
    }

    // Cooperatively transpose K_end (48x128) -> s_Kend_T (128x56) across all 128 threads.
    for (int m = 0; m < 48; ++m) {
      s_Kend_T[tid][m] = K_end_c[m * 128 + tid];
    }
    ts_barrier();

    // Warp 3: Y_tile = Q_scaled @ S^T + P @ U_eff -> write y_out for t < c_eff.
    if (warp == 3) {
#pragma unroll
      for (int kk = 0; kk < 48; kk += 16) {
        const tile::Operand a_p = tile::load_a(P_c + kk, 48, lane);
        const tile::Operand b_u = tile::load_b_smem(&s_Ueff_T[0][kk], 56, lane);
        acc = tile::mul_add(a_p, b_u, acc);
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int t = tile::result_row(lane, e);
        const int col = tile::result_col(lane, e);
        if (t < c_eff) {
          const size_t tok = static_cast<size_t>(tok0 + t_base + t);
          y_out[tok * static_cast<size_t>(ldy) + static_cast<size_t>(h) * 64u + static_cast<size_t>(dv0 + col)] =
              static_cast<uint16_t>(dev::to_bf16(acc[e]));
        }
      }
    }

    // All 4 warps: S_tile = exp(g_end) * S_tile + U_eff^T @ K_end.
    const float decay_end = expf(g_end_buf[slot]);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      s0[e] *= decay_end;
      s1[e] *= decay_end;
    }
#pragma unroll
    for (int kk = 0; kk < 48; kk += 16) {
      const tile::Operand a_u = tile::load_a_smem(&s_Ueff_T[0][kk], 56, lane);
      const tile::Operand b_k0 = tile::load_b_smem(&s_Kend_T[warp * 32][kk], 56, lane);
      const tile::Operand b_k1 = tile::load_b_smem(&s_Kend_T[warp * 32 + 16][kk], 56, lane);
      s0 = tile::mul_add(a_u, b_k0, s0);
      s1 = tile::mul_add(a_u, b_k1, s1);
    }
  }

  // Store updated S_tile back to fixed_base.
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int r = tile::result_row(lane, e);
    const int c = tile::result_col(lane, e);
    s_head[static_cast<size_t>(dv0 + r) * 128u + static_cast<size_t>(warp * 32 + c)] = s0[e];
    s_head[static_cast<size_t>(dv0 + r) * 128u + static_cast<size_t>(warp * 32 + 16 + c)] = s1[e];
  }
}
#endif

// Generic GDP recurrence fallback for arbitrary (d_qk, d_v) with d_qk <= 1024.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) gdp_recurrence_generic_kernel(
    const uint16_t* q, int ldq, const uint16_t* k, int ldk, const uint16_t* v, int ldv, const uint16_t* a, int lda,
    const uint16_t* b, int ldb, const uint16_t* a_log, const uint16_t* dt_bias, uint8_t* fixed_base,
    size_t fixed_stride, size_t state_off, uint16_t* y_out, int ldy, const int32_t* row_seq, const int32_t* row_ntok,
    const int32_t* row_tok0, int max_seqs, int rows, int n_heads, int d_qk, int d_v, int num_householder,
    uint8_t* save_steps, size_t save_step_stride, int save_max_steps) {
  constexpr float kL2Eps = 1e-6f;
  const float q_scale = rsqrtf(static_cast<float>(d_qk));

  const int h = static_cast<int>(ts_block_x());
  const int row = static_cast<int>(ts_block_y());
  const int tid = static_cast<int>(ts_thread_x());
  if (h >= n_heads || row >= rows) return;

  const int seq = row_seq[row];
  if (seq < 0 || seq >= max_seqs) return;
  const int ntok = row_ntok ? row_ntok[row] : 1;
  if (ntok <= 0) return;
  const int tok0 = row_tok0 ? row_tok0[row] : row;

  TS_SHARED float qk_s[1024];
  TS_SHARED float red[256 / TS_WARP_SIZE];

  const size_t head_elems = static_cast<size_t>(d_v) * static_cast<size_t>(d_qk);
  float* s_head = reinterpret_cast<float*>(fixed_base + static_cast<size_t>(seq) * fixed_stride + state_off) +
                  static_cast<size_t>(h) * head_elems;

  const float exp_a_log = expf(load_bf16(a_log[h]));
  const float dt_b = load_bf16(dt_bias[h]);

  for (int t = 0; t < ntok; ++t) {
    const size_t tok = static_cast<size_t>(tok0 + t);
    const float a_val = load_bf16(a[tok * static_cast<size_t>(lda) + h]);
    const float decay = expf(-exp_a_log * softplus_f(a_val + dt_b));

    for (size_t idx = static_cast<size_t>(tid); idx < head_elems; idx += 256) {
      s_head[idx] *= decay;
    }
    ts_barrier();

    for (int j = 0; j < num_householder; ++j) {
      const uint16_t* k_ptr =
          k + tok * static_cast<size_t>(ldk) + static_cast<size_t>(h * num_householder + j) * static_cast<size_t>(d_qk);
      float ss = 0.0f;
      for (int i = tid; i < d_qk; i += 256) {
        const float kv = load_bf16(k_ptr[i]);
        qk_s[i] = kv;
        ss = fmaf(kv, kv, ss);
      }
      const float total = block_sum_256(ss, tid, red);
      const float inv = rsqrtf(total + kL2Eps);
      for (int i = tid; i < d_qk; i += 256) qk_s[i] *= inv;
      ts_barrier();

      const float beta = sigmoid_f(load_bf16(b[tok * static_cast<size_t>(ldb) + h * num_householder + j]));
      const uint16_t* v_ptr =
          v + tok * static_cast<size_t>(ldv) + static_cast<size_t>(h * num_householder + j) * static_cast<size_t>(d_v);

      for (int dv = tid; dv < d_v; dv += 256) {
        float* sr = s_head + static_cast<size_t>(dv) * static_cast<size_t>(d_qk);
        float pred = 0.0f;
        for (int i = 0; i < d_qk; ++i) pred = fmaf(sr[i], qk_s[i], pred);
        const float delta = beta * (load_bf16(v_ptr[dv]) - pred);
        for (int i = 0; i < d_qk; ++i) sr[i] = fmaf(delta, qk_s[i], sr[i]);
      }
      ts_barrier();
    }

    const uint16_t* q_ptr = q + tok * static_cast<size_t>(ldq) + static_cast<size_t>(h) * static_cast<size_t>(d_qk);
    float ss = 0.0f;
    for (int i = tid; i < d_qk; i += 256) {
      const float qv = load_bf16(q_ptr[i]);
      qk_s[i] = qv;
      ss = fmaf(qv, qv, ss);
    }
    const float total = block_sum_256(ss, tid, red);
    const float inv = rsqrtf(total + kL2Eps);
    for (int i = tid; i < d_qk; i += 256) qk_s[i] *= inv;
    ts_barrier();

    for (int dv = tid; dv < d_v; dv += 256) {
      const float* sr = s_head + static_cast<size_t>(dv) * static_cast<size_t>(d_qk);
      float y_val = 0.0f;
      for (int i = 0; i < d_qk; ++i) y_val = fmaf(sr[i], qk_s[i], y_val);
      y_out[tok * static_cast<size_t>(ldy) + static_cast<size_t>(h) * static_cast<size_t>(d_v) + dv] =
          static_cast<uint16_t>(dev::to_bf16(y_val * q_scale));
    }

    if (save_steps && t < save_max_steps) {
      float* ckpt_head =
          reinterpret_cast<float*>(save_steps + static_cast<size_t>(row * save_max_steps + t) * save_step_stride +
                                   state_off) +
          static_cast<size_t>(h) * head_elems;
      for (size_t idx = static_cast<size_t>(tid); idx < head_elems; idx += 256) {
        ckpt_head[idx] = s_head[idx];
      }
    }
    ts_barrier();
  }
}

// Zero-LDS wave32/warp32 gate-before-norm fast path for d_v == 64 (2 BF16 elements per lane, 32-bit coalesced loads/stores).
// Grid: (div_up(n_heads * tokens, 4)), Block: 128 (4 waves; each wave owns one (t, h) head).
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) gdp_mamba2_gate_norm_64_w32_kernel(
    const uint16_t* y, int ldy, const uint16_t* z, int ldz, const uint16_t* o_norm_w, uint16_t* out, int ldo,
    int tokens, int n_heads, float eps) {
  const int wave_id = static_cast<int>(ts_block_x()) * 4 + (static_cast<int>(ts_thread_x()) >> 5);
  const int total_ht = tokens * n_heads;
  if (wave_id >= total_ht) return;
  const int t = wave_id / n_heads;
  const int h = wave_id - t * n_heads;
  const int lane = static_cast<int>(ts_thread_x()) & 31;
  const int col2 = h * 32 + lane;  // uint32_t index (2 BF16s)

  const uint32_t y_u32 = reinterpret_cast<const uint32_t*>(y + static_cast<size_t>(t) * static_cast<size_t>(ldy))[col2];
  const uint32_t z_u32 = reinterpret_cast<const uint32_t*>(z + static_cast<size_t>(t) * static_cast<size_t>(ldz))[col2];
  const float u0 = __uint_as_float(y_u32 << 16) * dev::silu(__uint_as_float(z_u32 << 16));
  const float u1 = __uint_as_float(y_u32 & 0xffff0000u) * dev::silu(__uint_as_float(z_u32 & 0xffff0000u));

  const float tot = ts_warp_sum(fmaf(u0, u0, u1 * u1));
  const float inv = rsqrtf(tot * (1.0f / 64.0f) + eps);

  const uint32_t nw_u32 = reinterpret_cast<const uint32_t*>(o_norm_w)[col2];
  const uint32_t o0 = static_cast<uint32_t>(dev::to_bf16(u0 * inv * __uint_as_float(nw_u32 << 16)));
  const uint32_t o1 = static_cast<uint32_t>(dev::to_bf16(u1 * inv * __uint_as_float(nw_u32 & 0xffff0000u)));
  reinterpret_cast<uint32_t*>(out + static_cast<size_t>(t) * static_cast<size_t>(ldo))[col2] = o0 | (o1 << 16);
}

// Gate-before-norm fast path for d_v == 64: Grid (n_heads, m_pad), Block 64.
TS_GLOBAL void TS_LAUNCH_BOUNDS(64) gdp_mamba2_gate_norm_64_kernel(
    const uint16_t* y, int ldy, const uint16_t* z, int ldz, const uint16_t* o_norm_w, uint16_t* out, int ldo,
    int tokens, int m_pad, int n_heads, float eps, uint32_t* x_fp4, uint32_t* x_sc) {
  const int h = static_cast<int>(ts_block_x());
  const int t = static_cast<int>(ts_block_y());
  const int d = static_cast<int>(ts_thread_x());
  if (h >= n_heads || t >= m_pad) return;
  if (t >= tokens) {
#if TS_NEMOCHONK_FP4_MMA
    if (x_fp4 && x_sc) {
      if (d < 8) {
        const int h_idx = d >> 2;
        const int w = d & 3;
        x_fp4[((static_cast<size_t>(h) * 2 + h_idx) * m_pad + t) * 4 + w] = 0u;
      }
      if (d == 0) {
        x_sc[static_cast<size_t>(h) * m_pad + t] = 0u;
      }
    }
#else
    (void)x_fp4;
    (void)x_sc;
#endif
    return;
  }

  const int col = h * 64 + d;
  const float yv = load_bf16(y[static_cast<size_t>(t) * static_cast<size_t>(ldy) + col]);
  const float zv = load_bf16(z[static_cast<size_t>(t) * static_cast<size_t>(ldz) + col]);
  const float u = yv * dev::silu(zv);

  TS_SHARED float red[64 / TS_WARP_SIZE];
  const float ws = ts_warp_sum(u * u);
  if ((d % TS_WARP_SIZE) == 0) red[d / TS_WARP_SIZE] = ws;
  ts_barrier();
  float tot = 0.0f;
#pragma unroll
  for (int w = 0; w < 64 / TS_WARP_SIZE; ++w) tot += red[w];
  const float inv = rsqrtf(tot * (1.0f / 64.0f) + eps);
  const float nw = load_bf16(o_norm_w[col]);
  const float out_f = u * inv * nw;
  out[static_cast<size_t>(t) * static_cast<size_t>(ldo) + col] = static_cast<uint16_t>(dev::to_bf16(out_f));

#if TS_NEMOCHONK_FP4_MMA
  if (x_fp4 && x_sc) {
    TS_SHARED uint8_t s_sc[4];
    float amax = fabsf(out_f);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
    const uint8_t sc_b = (amax > 0.0f) ? cvt_f32_to_ue4m3(amax * (1.0f / 6.0f)) : 0u;
    const float sc_q = ue4m3_to_f32(sc_b);
    const float inv_sc = (sc_q > 0.0f) ? __frcp_rn(sc_q) : 0.0f;
    const float v_sc = out_f * inv_sc;
    const float v_hi = __shfl_down_sync(0xffffffffu, v_sc, 1);
    const uint32_t b_lo = ((d & 1) == 0) ? cvt_f32x2_to_e2m1x2_u32(v_sc, v_hi) : 0u;
    const uint32_t b1 = __shfl_down_sync(0xffffffffu, b_lo, 2);
    const uint32_t b2 = __shfl_down_sync(0xffffffffu, b_lo, 4);
    const uint32_t b3 = __shfl_down_sync(0xffffffffu, b_lo, 6);
    if ((d & 7) == 0) {
      const uint32_t q = b_lo | (b1 << 8) | (b2 << 16) | (b3 << 24);
      const int h_idx = d >> 5;
      const int w = (d >> 3) & 3;
      x_fp4[((static_cast<size_t>(h) * 2 + h_idx) * m_pad + t) * 4 + w] = q;
    }
    if ((d & 15) == 0) {
      s_sc[d >> 4] = sc_b;
    }
    ts_barrier();
    if (d == 0) {
      x_sc[static_cast<size_t>(h) * m_pad + t] = static_cast<uint32_t>(s_sc[0]) |
                                                 (static_cast<uint32_t>(s_sc[1]) << 8) |
                                                 (static_cast<uint32_t>(s_sc[2]) << 16) |
                                                 (static_cast<uint32_t>(s_sc[3]) << 24);
    }
  }
#endif
}

// Generic gate-before-norm fallback for arbitrary d_v: Grid (n_heads, tokens), Block 256.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) gdp_mamba2_gate_norm_generic_kernel(
    const uint16_t* y, int ldy, const uint16_t* z, int ldz, const uint16_t* o_norm_w, uint16_t* out, int ldo,
    int tokens, int n_heads, int d_v, float eps) {
  const int h = static_cast<int>(ts_block_x());
  const int t = static_cast<int>(ts_block_y());
  const int tid = static_cast<int>(ts_thread_x());
  if (h >= n_heads || t >= tokens) return;

  const size_t y_base = static_cast<size_t>(t) * static_cast<size_t>(ldy) + static_cast<size_t>(h * d_v);
  const size_t z_base = static_cast<size_t>(t) * static_cast<size_t>(ldz) + static_cast<size_t>(h * d_v);
  const size_t o_base = static_cast<size_t>(t) * static_cast<size_t>(ldo) + static_cast<size_t>(h * d_v);
  const uint16_t* nw_ptr = o_norm_w + static_cast<size_t>(h * d_v);

  TS_SHARED float red[256 / TS_WARP_SIZE];
  float ss = 0.0f;
  for (int d = tid; d < d_v; d += 256) {
    const float u = load_bf16(y[y_base + d]) * dev::silu(load_bf16(z[z_base + d]));
    ss = fmaf(u, u, ss);
  }
  const float total = block_sum_256(ss, tid, red);
  const float inv = rsqrtf(total / static_cast<float>(d_v) + eps);
  for (int d = tid; d < d_v; d += 256) {
    const float u = load_bf16(y[y_base + d]) * dev::silu(load_bf16(z[z_base + d]));
    out[o_base + d] = static_cast<uint16_t>(dev::to_bf16(u * inv * load_bf16(nw_ptr[d])));
  }
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) copy_u32x4_kernel(ts_u32x4* dst, const ts_u32x4* src, size_t count) {
  for (size_t i = static_cast<size_t>(ts_global_x()); i < count; i += static_cast<size_t>(ts_grid_stride_x())) {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_nontemporal_store(__builtin_nontemporal_load(src + i), dst + i);
#elif defined(__CUDA_ARCH__)
    __stcs(reinterpret_cast<uint4*>(dst + i), __ldcs(reinterpret_cast<const uint4*>(src + i)));
#else
    dst[i] = src[i];
#endif
  }
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) copy_u32_kernel(uint32_t* dst, const uint32_t* src, size_t count) {
  for (size_t i = static_cast<size_t>(ts_global_x()); i < count; i += static_cast<size_t>(ts_grid_stride_x())) {
    dst[i] = src[i];
  }
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) copy_u8_kernel(uint8_t* dst, const uint8_t* src, size_t count) {
  for (size_t i = static_cast<size_t>(ts_global_x()); i < count; i += static_cast<size_t>(ts_grid_stride_x())) {
    dst[i] = src[i];
  }
}

// ---- 3. Clamped Squared-ReLU & Residual Add ----

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) clamped_sq_relu_kernel(uint16_t* x, int64_t count, float clamp) {
  for (int64_t i = static_cast<int64_t>(ts_global_x()); i < count; i += static_cast<int64_t>(ts_grid_stride_x())) {
    const float xf = load_bf16(x[i]);
    x[i] = static_cast<uint16_t>(dev::to_bf16(clamped_sq_relu_f(xf, clamp)));
  }
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) add_bf16_kernel(uint16_t* dst, int ldd, const uint16_t* src, int lds, int tokens,
                                                     int dim) {
  const int d = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  const int t = static_cast<int>(ts_block_y());
  if (d >= dim || t >= tokens) return;
  const size_t di = static_cast<size_t>(t) * static_cast<size_t>(ldd) + d;
  const size_t si = static_cast<size_t>(t) * static_cast<size_t>(lds) + d;
  dst[di] = static_cast<uint16_t>(dev::to_bf16(load_bf16(dst[di]) + load_bf16(src[si])));
}

// ---- 4. Latent MoE Top-K Router & MXFP4 Expert Kernels ----

TS_DEVICE bool better_expert(float sel_a, int id_a, float sel_b, int id_b) {
  return (sel_a > sel_b) || (sel_a == sel_b && id_a < id_b);
}

// Grid: (tokens), Block: 256.
// Fast path (num_experts <= 1024 && topk <= 16): 2-stage warp-local selection with 1 block barrier total.
// Fallback otherwise: iterative block-wide selection.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) moe_topk_kernel(const uint16_t* logits, int ldl, const float* router_biases,
                                                     int32_t* top_idx, float* top_w, int tokens, int num_experts,
                                                     int topk, float routed_scale) {
  constexpr int kWarps = 256 / TS_WARP_SIZE;
  const int t = static_cast<int>(ts_block_x());
  const int tid = static_cast<int>(ts_thread_x());
  if (t >= tokens) return;

  const uint16_t* lrow = logits + static_cast<size_t>(t) * static_cast<size_t>(ldl);
  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;

  if (num_experts <= 1024 && topk <= 16) {
    TS_SHARED float cand_sel[kWarps * 16];
    TS_SHARED float cand_s[kWarps * 16];
    TS_SHARED int32_t cand_id[kWarps * 16];

    float reg_s[4];
    float reg_sel[4];
    int reg_cnt = 0;
    for (int e = tid; e < num_experts; e += 256) {
      const float s = sigmoid_f(load_bf16(lrow[e]));
      const float bias = router_biases ? router_biases[e] : 0.0f;
      reg_s[reg_cnt] = s;
      reg_sel[reg_cnt] = s + bias;
      ++reg_cnt;
    }

    // Stage 1: each warp extracts its local top-K via warp shuffles (zero block barriers).
    for (int k = 0; k < topk; ++k) {
      float best_sel = -INFINITY;
      float best_s = 0.0f;
      int32_t best_id = num_experts;
      for (int i = 0; i < reg_cnt; ++i) {
        const int e = tid + i * 256;
        if (better_expert(reg_sel[i], e, best_sel, best_id)) {
          best_sel = reg_sel[i];
          best_s = reg_s[i];
          best_id = e;
        }
      }
#pragma unroll
      for (int offset = TS_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        const float o_sel = ts_shfl_xor(best_sel, offset);
        const float o_s = ts_shfl_xor(best_s, offset);
        const int32_t o_id = ts_shfl_xor(best_id, offset);
        if (better_expert(o_sel, o_id, best_sel, best_id)) {
          best_sel = o_sel;
          best_s = o_s;
          best_id = o_id;
        }
      }
      if (lane == 0) {
        cand_sel[warp * 16 + k] = best_sel;
        cand_s[warp * 16 + k] = best_s;
        cand_id[warp * 16 + k] = best_id;
      }
      if (best_id < num_experts && (best_id & 255) == tid) {
        const int slot = best_id >> 8;
        if (slot < reg_cnt) reg_sel[slot] = -INFINITY;
      }
    }
    ts_barrier();

    // Stage 2: Warp 0 merges the 8 * topk candidates in registers (zero additional barriers).
    if (warp == 0) {
      const int n_cand = kWarps * topk;  // <= 128
      float c_sel[4];
      float c_s[4];
      int32_t c_id[4];
      int c_cnt = 0;
      for (int idx = lane; idx < n_cand; idx += TS_WARP_SIZE) {
        const int w = idx / topk;
        const int j = idx - w * topk;
        c_sel[c_cnt] = cand_sel[w * 16 + j];
        c_s[c_cnt] = cand_s[w * 16 + j];
        c_id[c_cnt] = cand_id[w * 16 + j];
        ++c_cnt;
      }

      int32_t my_id = 0;
      float my_s = 0.0f;
      float sum_s = 0.0f;
      for (int k = 0; k < topk; ++k) {
        float best_sel = -INFINITY;
        float best_s = 0.0f;
        int32_t best_id = num_experts;
        for (int i = 0; i < c_cnt; ++i) {
          if (better_expert(c_sel[i], c_id[i], best_sel, best_id)) {
            best_sel = c_sel[i];
            best_s = c_s[i];
            best_id = c_id[i];
          }
        }
#pragma unroll
        for (int offset = TS_WARP_SIZE / 2; offset > 0; offset >>= 1) {
          const float o_sel = ts_shfl_xor(best_sel, offset);
          const float o_s = ts_shfl_xor(best_s, offset);
          const int32_t o_id = ts_shfl_xor(best_id, offset);
          if (better_expert(o_sel, o_id, best_sel, best_id)) {
            best_sel = o_sel;
            best_s = o_s;
            best_id = o_id;
          }
        }
        sum_s += best_s;
        if (lane == k) {
          my_id = best_id;
          my_s = best_s;
        }
        for (int i = 0; i < c_cnt; ++i) {
          if (c_id[i] == best_id) {
            c_sel[i] = -INFINITY;
            break;
          }
        }
      }
      if (lane < topk) {
        const size_t dst = static_cast<size_t>(t) * static_cast<size_t>(topk) + lane;
        top_idx[dst] = my_id;
        top_w[dst] = (sum_s > 0.0f) ? (routed_scale * my_s / sum_s) : 0.0f;
      }
    }
    return;
  }

  TS_SHARED float warp_sel[kWarps];
  TS_SHARED float warp_s[kWarps];
  TS_SHARED int32_t warp_id[kWarps];
  TS_SHARED int32_t chosen_id[32];
  TS_SHARED float chosen_s[32];

  const bool use_regs = (num_experts <= 1024);
  float reg_s[4];
  float reg_sel[4];
  int reg_cnt = 0;
  if (use_regs) {
    for (int e = tid; e < num_experts; e += 256) {
      const float s = sigmoid_f(load_bf16(lrow[e]));
      const float bias = router_biases ? router_biases[e] : 0.0f;
      reg_s[reg_cnt] = s;
      reg_sel[reg_cnt] = s + bias;
      ++reg_cnt;
    }
  }

  for (int k = 0; k < topk; ++k) {
    float best_sel = -INFINITY;
    float best_s = 0.0f;
    int32_t best_id = num_experts;

    if (use_regs) {
      for (int i = 0; i < reg_cnt; ++i) {
        const int e = tid + i * 256;
        if (better_expert(reg_sel[i], e, best_sel, best_id)) {
          best_sel = reg_sel[i];
          best_s = reg_s[i];
          best_id = e;
        }
      }
    } else {
      for (int e = tid; e < num_experts; e += 256) {
        bool taken = false;
        for (int p = 0; p < k; ++p) {
          if (chosen_id[p] == e) {
            taken = true;
            break;
          }
        }
        if (taken) continue;
        const float s = sigmoid_f(load_bf16(lrow[e]));
        const float sel = s + (router_biases ? router_biases[e] : 0.0f);
        if (better_expert(sel, e, best_sel, best_id)) {
          best_sel = sel;
          best_s = s;
          best_id = e;
        }
      }
    }

    // Warp reduction.
#pragma unroll
    for (int offset = TS_WARP_SIZE / 2; offset > 0; offset >>= 1) {
      const float o_sel = ts_shfl_xor(best_sel, offset);
      const float o_s = ts_shfl_xor(best_s, offset);
      const int32_t o_id = ts_shfl_xor(best_id, offset);
      if (better_expert(o_sel, o_id, best_sel, best_id)) {
        best_sel = o_sel;
        best_s = o_s;
        best_id = o_id;
      }
    }
    if (lane == 0) {
      warp_sel[warp] = best_sel;
      warp_s[warp] = best_s;
      warp_id[warp] = best_id;
    }
    ts_barrier();

    if (tid == 0) {
      float g_sel = warp_sel[0];
      float g_s = warp_s[0];
      int32_t g_id = warp_id[0];
      for (int w = 1; w < kWarps; ++w) {
        if (better_expert(warp_sel[w], warp_id[w], g_sel, g_id)) {
          g_sel = warp_sel[w];
          g_s = warp_s[w];
          g_id = warp_id[w];
        }
      }
      chosen_id[k] = g_id;
      chosen_s[k] = g_s;
    }
    ts_barrier();

    if (use_regs) {
      const int32_t picked = chosen_id[k];
      if ((picked & 255) == tid) {
        const int slot = picked >> 8;
        if (slot < reg_cnt) reg_sel[slot] = -INFINITY;
      }
    }
  }

  if (tid < topk) {
    float sum_s = 0.0f;
    for (int k = 0; k < topk; ++k) sum_s += chosen_s[k];
    const size_t dst = static_cast<size_t>(t) * static_cast<size_t>(topk) + tid;
    top_idx[dst] = chosen_id[tid];
    top_w[dst] = (sum_s > 0.0f) ? (routed_scale * chosen_s[tid] / sum_s) : 0.0f;
  }
}

// Helper: dot product of 8 MXFP4 nibbles packed in one uint32_t against 8 FP32 inputs (float4 x0, x1).
// On Blackwell PTX (TS_HAS_PTX_E2M1), returns exact dot product; on portable branchless fallback,
// returns dot product * 2^-14 (caller scales once by 16384.0f per block).
TS_DEVICE float dot_mxfp4_u32_f32x8_raw(uint32_t packed, float4 x0, float4 x1) {
#if TS_HAS_PTX_E2M1
  uint32_t h0, h1, h2, h3;
  asm("{ .reg .b8 b0, b1, b2, b3;\n"
      "  mov.b32 {b0, b1, b2, b3}, %4;\n"
      "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
      "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
      "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
      "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
      : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
      : "r"(packed));
  const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
  const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
  const float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
  const float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
  float s0 = fmaf(w0.x, x0.x, 0.0f);
  float s1 = fmaf(w0.y, x0.y, 0.0f);
  s0 = fmaf(w1.x, x0.z, s0);
  s1 = fmaf(w1.y, x0.w, s1);
  s0 = fmaf(w2.x, x1.x, s0);
  s1 = fmaf(w2.y, x1.y, s1);
  s0 = fmaf(w3.x, x1.z, s0);
  s1 = fmaf(w3.y, x1.w, s1);
  return s0 + s1;
#else
  const uint32_t p0 = e2m1_pair_f16(packed, 0);
  const uint32_t p1 = e2m1_pair_f16(packed, 1);
  const uint32_t p2 = e2m1_pair_f16(packed, 2);
  const uint32_t p3 = e2m1_pair_f16(packed, 3);
  float s0 = fmaf(half_lo_f(p0), x0.x, 0.0f);
  float s1 = fmaf(half_hi_f(p0), x0.y, 0.0f);
  s0 = fmaf(half_lo_f(p1), x0.z, s0);
  s1 = fmaf(half_hi_f(p1), x0.w, s1);
  s0 = fmaf(half_lo_f(p2), x1.x, s0);
  s1 = fmaf(half_hi_f(p2), x1.y, s1);
  s0 = fmaf(half_lo_f(p3), x1.z, s0);
  s1 = fmaf(half_hi_f(p3), x1.w, s1);
  return s0 + s1;
#endif
}

TS_DEVICE float dot_mxfp4_u32_bf16_aligned16_raw(uint32_t packed, const uint16_t* x_ptr) {
  const ts_u32x4 xv = *reinterpret_cast<const ts_u32x4*>(x_ptr);
  const float4 x0 = {__uint_as_float(xv[0] << 16), __uint_as_float(xv[0] & 0xffff0000u),
                     __uint_as_float(xv[1] << 16), __uint_as_float(xv[1] & 0xffff0000u)};
  const float4 x1 = {__uint_as_float(xv[2] << 16), __uint_as_float(xv[2] & 0xffff0000u),
                     __uint_as_float(xv[3] << 16), __uint_as_float(xv[3] & 0xffff0000u)};
  return dot_mxfp4_u32_f32x8_raw(packed, x0, x1);
}

TS_DEVICE float dot_mxfp4_u32_bf16_raw(uint32_t packed, const uint16_t* x_ptr) {
  const float4 x0 = {load_bf16(x_ptr[0]), load_bf16(x_ptr[1]), load_bf16(x_ptr[2]), load_bf16(x_ptr[3])};
  const float4 x1 = {load_bf16(x_ptr[4]), load_bf16(x_ptr[5]), load_bf16(x_ptr[6]), load_bf16(x_ptr[7])};
  return dot_mxfp4_u32_f32x8_raw(packed, x0, x1);
}

TS_DEVICE float dot_mxfp4_u32_bf16_aligned16(uint32_t packed, const uint16_t* x_ptr) {
  const float raw = dot_mxfp4_u32_bf16_aligned16_raw(packed, x_ptr);
#if TS_HAS_PTX_E2M1
  return raw;
#else
  return raw * 16384.0f;
#endif
}

TS_DEVICE float dot_mxfp4_u32_bf16(uint32_t packed, const uint16_t* x_ptr) {
  const float raw = dot_mxfp4_u32_bf16_raw(packed, x_ptr);
#if TS_HAS_PTX_E2M1
  return raw;
#else
  return raw * 16384.0f;
#endif
}

// Vectorized 128-bit (32 nibbles = 1 full MXFP4 scale group) dot product against 32 BF16 inputs.

TS_DEVICE float dot_mxfp4_u32x4_bf16_aligned16(ts_u32x4 packed, const uint16_t* x_ptr) {
  float acc = dot_mxfp4_u32_bf16_aligned16_raw(packed[0], x_ptr);
  acc += dot_mxfp4_u32_bf16_aligned16_raw(packed[1], x_ptr + 8);
  acc += dot_mxfp4_u32_bf16_aligned16_raw(packed[2], x_ptr + 16);
  acc += dot_mxfp4_u32_bf16_aligned16_raw(packed[3], x_ptr + 24);
#if TS_HAS_PTX_E2M1
  return acc;
#else
  return acc * 16384.0f;
#endif
}

TS_DEVICE float dot_mxfp4_u32x4_bf16(ts_u32x4 packed, const uint16_t* x_ptr) {
  float acc = dot_mxfp4_u32_bf16_raw(packed[0], x_ptr);
  acc += dot_mxfp4_u32_bf16_raw(packed[1], x_ptr + 8);
  acc += dot_mxfp4_u32_bf16_raw(packed[2], x_ptr + 16);
  acc += dot_mxfp4_u32_bf16_raw(packed[3], x_ptr + 24);
#if TS_HAS_PTX_E2M1
  return acc;
#else
  return acc * 16384.0f;
#endif
}

#if defined(__HIP_DEVICE_COMPILE__)
// Decode 8 OCP MXFP4 (E2M1) nibbles in a 32-bit word into 4 normal FP16x2 pairs (0.0, 0.5..6.0, zero subnormals)
// using 6x v_perm_b32 so hardware v_dot2_f32_f16 (ts_fdot2) is 100% bit-exact on gfx11xx and gfx12xx.
TS_DEVICE void e2m1_u32_to_f16x2_4_hip(uint32_t pw, ts_half2_v& w0, ts_half2_v& w1, ts_half2_v& w2, ts_half2_v& w3) {
  constexpr uint32_t kLutLo = 0x3e3c3800u;  // FP16 hi-bytes for E2M1 magnitudes 0.0, 0.5, 1.0, 1.5
  constexpr uint32_t kLutHi = 0x46444240u;  // FP16 hi-bytes for E2M1 magnitudes 2.0, 3.0, 4.0, 6.0
  const uint32_t even = __builtin_amdgcn_perm(kLutHi, kLutLo, pw & 0x07070707u) | ((pw << 4) & 0x80808080u);
  const uint32_t odd = __builtin_amdgcn_perm(kLutHi, kLutLo, (pw >> 4) & 0x07070707u) | (pw & 0x80808080u);
  w0 = ts_bit_cast<ts_half2_v>(__builtin_amdgcn_perm(odd, even, 0x040c000cu));
  w1 = ts_bit_cast<ts_half2_v>(__builtin_amdgcn_perm(odd, even, 0x050c010cu));
  w2 = ts_bit_cast<ts_half2_v>(__builtin_amdgcn_perm(odd, even, 0x060c020cu));
  w3 = ts_bit_cast<ts_half2_v>(__builtin_amdgcn_perm(odd, even, 0x070c030cu));
}
#endif

#if TS_HAS_PTX_E2M1
TS_DEVICE void e2m1_u32_to_f16x2_4_ptx(uint32_t pw, __half2& w0, __half2& w1, __half2& w2, __half2& w3) {
  uint32_t h0, h1, h2, h3;
  asm("{ .reg .b8 b0, b1, b2, b3;\n"
      "  mov.b32 {b0, b1, b2, b3}, %4;\n"
      "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
      "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
      "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
      "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
      : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
      : "r"(pw));
  w0 = ts_bit_cast<__half2>(h0);
  w1 = ts_bit_cast<__half2>(h1);
  w2 = ts_bit_cast<__half2>(h2);
  w3 = ts_bit_cast<__half2>(h3);
}
#endif

// Vectorized 128-bit (32 nibbles = 1 full MXFP4 scale group) dot product against 32 FP16 inputs packed as 16 x uint32_t (half2).
// - CUDA sm_100a+: PTX cvt.rn.f16x2.e2m1x2 (normal FP16) + native __hfma2; caller multiplies by ue8m0_scale_f().
// - ROCm (gfx11xx/gfx12xx): normal-FP16 v_perm_b32 LUT (zero subnormals) + hardware v_dot2_f32_f16 (ts_fdot2); caller multiplies by ue8m0_scale_f().
// - Fallback: E2M1 * 2^-14 pairs + safe_fdot2; caller multiplies by ue8m0_scale14_f().
TS_DEVICE float dot_mxfp4_u32x4_f16smem_raw(ts_u32x4 packed, const uint32_t* x_h2_ptr) {
  const ts_u32x4* x4 = reinterpret_cast<const ts_u32x4*>(x_h2_ptr);
#if TS_HAS_PTX_E2M1
  __half2 acc0 = __float2half2_rn(0.0f);
  __half2 acc1 = __float2half2_rn(0.0f);
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const ts_u32x4 xh = x4[w];
    __half2 w0, w1, w2, w3;
    e2m1_u32_to_f16x2_4_ptx(packed[w], w0, w1, w2, w3);
    acc0 = __hfma2(w0, ts_bit_cast<__half2>(xh[0]), acc0);
    acc1 = __hfma2(w1, ts_bit_cast<__half2>(xh[1]), acc1);
    acc0 = __hfma2(w2, ts_bit_cast<__half2>(xh[2]), acc0);
    acc1 = __hfma2(w3, ts_bit_cast<__half2>(xh[3]), acc1);
  }
  const float2 f0 = __half22float2(acc0);
  const float2 f1 = __half22float2(acc1);
  return (f0.x + f0.y) + (f1.x + f1.y);
#else
  float acc = 0.0f;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const ts_u32x4 xh = x4[w];
    const uint32_t pw = packed[w];
#if defined(__HIP_DEVICE_COMPILE__)
    ts_half2_v w0, w1, w2, w3;
    e2m1_u32_to_f16x2_4_hip(pw, w0, w1, w2, w3);
    acc = ts_fdot2(w0, ts_bit_cast<ts_half2_v>(xh[0]), acc);
    acc = ts_fdot2(w1, ts_bit_cast<ts_half2_v>(xh[1]), acc);
    acc = ts_fdot2(w2, ts_bit_cast<ts_half2_v>(xh[2]), acc);
    acc = ts_fdot2(w3, ts_bit_cast<ts_half2_v>(xh[3]), acc);
#else
    acc = safe_fdot2(ts_bit_cast<ts_half2_v>(e2m1_pair_f16(pw, 0)), ts_bit_cast<ts_half2_v>(xh[0]), acc);
    acc = safe_fdot2(ts_bit_cast<ts_half2_v>(e2m1_pair_f16(pw, 1)), ts_bit_cast<ts_half2_v>(xh[1]), acc);
    acc = safe_fdot2(ts_bit_cast<ts_half2_v>(e2m1_pair_f16(pw, 2)), ts_bit_cast<ts_half2_v>(xh[2]), acc);
    acc = safe_fdot2(ts_bit_cast<ts_half2_v>(e2m1_pair_f16(pw, 3)), ts_bit_cast<ts_half2_v>(xh[3]), acc);
#endif
  }
  return acc;
#endif
}

TS_DEVICE float ue8m0_scale_f16smem_f(uint8_t sc_byte) {
#if TS_HAS_PTX_E2M1 || defined(__HIP_DEVICE_COMPILE__)
  return ue8m0_scale_f(sc_byte);
#else
  return ue8m0_scale14_f(sc_byte);
#endif
}

TS_DEVICE uint32_t bf16x2_to_f16x2(uint32_t bf2) {
  const float f0 = __uint_as_float(bf2 << 16);
  const float f1 = __uint_as_float(bf2 & 0xffff0000u);
  const ts_half2 h2 = __floats2half2_rn(f0, f1);
  return ts_bit_cast<uint32_t>(h2);
}

// Decode-optimized MXFP4 W1 + clamped squared-ReLU GEMV with vectorized 128-bit weight loads and FP16x2 SMEM.
// Grid: (div_up(expert_hidden, 64), tokens * topk), Block: 256 (8 lanes per 2 output rows = 64 rows per CTA).
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) mxfp4_moe_w1_act_kernel(
    const uint16_t* x_lat, int ldx, const uint8_t* w1_u8, const uint8_t* w1_scale_u8, const int32_t* top_idx,
    uint16_t* mid, int tokens, int topk, int expert_hidden, int latent_dim, float clamp) {
  constexpr int kLanesPerRow = 8;
  constexpr int kSubgroups = 256 / kLanesPerRow;  // 32
  constexpr int kRowsPerCta = kSubgroups * 2;     // 64

  const int tk = static_cast<int>(ts_block_y());
  const int tid = static_cast<int>(ts_thread_x());
  const int row_in_cta = tid >> 3;  // 0..31
  const int sub = tid & 7;          // 0..7
  const int n0 = static_cast<int>(ts_block_x()) * kRowsPerCta + row_in_cta;
  const int n1 = n0 + kSubgroups;

  const int t = tk / topk;
  if (t >= tokens) return;

  const int32_t expert = top_idx[tk];
  if (expert < 0) {
    if (sub == 0) {
      uint16_t* dst = mid + static_cast<size_t>(tk) * static_cast<size_t>(expert_hidden);
      if (n0 < expert_hidden) dst[n0] = 0;
      if (n1 < expert_hidden) dst[n1] = 0;
    }
    return;
  }

  const bool use_smem = (latent_dim <= 1024);
  // 16 uint32_t (32 FP16s) per 32-elem group, padded to 20 uint32_t (80 B = 20 banks, 16-byte aligned) to avoid bank conflicts.
  constexpr int kXGrpStrideH2 = 20;
  TS_SHARED __attribute__((aligned(16))) uint32_t s_xh2[32 * kXGrpStrideH2];
  const uint16_t* x_row = x_lat + static_cast<size_t>(t) * static_cast<size_t>(ldx);
  if (use_smem) {
    const int n_pairs = latent_dim >> 1;
    const bool x_aligned4 = ((reinterpret_cast<uintptr_t>(x_row) & 3u) == 0u);
    if (x_aligned4) {
      const uint32_t* x32 = reinterpret_cast<const uint32_t*>(x_row);
      for (int p = tid; p < n_pairs; p += 256) {
        s_xh2[(p >> 4) * kXGrpStrideH2 + (p & 15)] = bf16x2_to_f16x2(x32[p]);
      }
    } else {
      for (int p = tid; p < n_pairs; p += 256) {
        const uint32_t bf2 = static_cast<uint32_t>(x_row[2 * p]) | (static_cast<uint32_t>(x_row[2 * p + 1]) << 16);
        s_xh2[(p >> 4) * kXGrpStrideH2 + (p & 15)] = bf16x2_to_f16x2(bf2);
      }
    }
    ts_barrier();
  }

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  const size_t k_grp = static_cast<size_t>(latent_dim >> 5);
  const size_t row_bytes = static_cast<size_t>(latent_dim >> 1);
  const bool w_aligned16 = ((reinterpret_cast<uintptr_t>(w1_u8) & 15u) == 0u) && ((row_bytes & 15u) == 0u);
  const size_t e_row_base = static_cast<size_t>(expert) * static_cast<size_t>(expert_hidden);

  if (n0 < expert_hidden) {
    const bool has_n1 = (n1 < expert_hidden);
    const uint8_t* w0_u8 = w1_u8 + (e_row_base + static_cast<size_t>(n0)) * row_bytes;
    const uint8_t* sc0_row = w1_scale_u8 + (e_row_base + static_cast<size_t>(n0)) * k_grp;
    const uint8_t* w1r_u8 = has_n1 ? (w1_u8 + (e_row_base + static_cast<size_t>(n1)) * row_bytes) : nullptr;
    const uint8_t* sc1_row = has_n1 ? (w1_scale_u8 + (e_row_base + static_cast<size_t>(n1)) * k_grp) : nullptr;

    if (w_aligned16 && use_smem) {
      const ts_u32x4* w0_vec = reinterpret_cast<const ts_u32x4*>(w0_u8);
      const ts_u32x4* w1_vec = reinterpret_cast<const ts_u32x4*>(w1r_u8);
      for (size_t g = static_cast<size_t>(sub); g < k_grp; g += kLanesPerRow) {
        const ts_u32x4 p0 = ld_global_streaming_u32x4(w0_vec + g);
        const float sc0 = ue8m0_scale_f16smem_f(sc0_row[g]);
        const ts_u32x4 p1 = has_n1 ? ld_global_streaming_u32x4(w1_vec + g) : ts_u32x4{0u, 0u, 0u, 0u};
        const float sc1 = has_n1 ? ue8m0_scale_f16smem_f(sc1_row[g]) : 0.0f;
        const uint32_t* xg = s_xh2 + static_cast<int>(g) * kXGrpStrideH2;
        acc0 = fmaf(dot_mxfp4_u32x4_f16smem_raw(p0, xg), sc0, acc0);
        if (has_n1) acc1 = fmaf(dot_mxfp4_u32x4_f16smem_raw(p1, xg), sc1, acc1);
      }
    } else if (w_aligned16) {
      const ts_u32x4* w0_vec = reinterpret_cast<const ts_u32x4*>(w0_u8);
      const ts_u32x4* w1_vec = reinterpret_cast<const ts_u32x4*>(w1r_u8);
      for (size_t g = static_cast<size_t>(sub); g < k_grp; g += kLanesPerRow) {
        const ts_u32x4 p0 = ld_global_streaming_u32x4(w0_vec + g);
        const float sc0 = ue8m0_scale_f(sc0_row[g]);
        const int k_base = static_cast<int>(g << 5);
        acc0 = fmaf(dot_mxfp4_u32x4_bf16(p0, x_row + k_base), sc0, acc0);
        if (has_n1) {
          const ts_u32x4 p1 = ld_global_streaming_u32x4(w1_vec + g);
          const float sc1 = ue8m0_scale_f(sc1_row[g]);
          acc1 = fmaf(dot_mxfp4_u32x4_bf16(p1, x_row + k_base), sc1, acc1);
        }
      }
    } else {
      const size_t k_u32 = static_cast<size_t>(latent_dim >> 3);
      const uint32_t* w0_row = reinterpret_cast<const uint32_t*>(w0_u8);
      const uint32_t* w1_row = reinterpret_cast<const uint32_t*>(w1r_u8);
      for (size_t u = static_cast<size_t>(sub); u < k_u32; u += kLanesPerRow) {
        const uint32_t p0 = ld_global_streaming_u32(w0_row + u);
        const float sc0 = ue8m0_scale_f(sc0_row[u >> 2]);
        const int k_base = static_cast<int>(u << 3);
        acc0 = fmaf(dot_mxfp4_u32_bf16(p0, x_row + k_base), sc0, acc0);
        if (has_n1) {
          const uint32_t p1 = ld_global_streaming_u32(w1_row + u);
          const float sc1 = ue8m0_scale_f(sc1_row[u >> 2]);
          acc1 = fmaf(dot_mxfp4_u32_bf16(p1, x_row + k_base), sc1, acc1);
        }
      }
    }
  }

  // 8-lane subgroup butterfly reduction (all 32 warp lanes participate unconditionally).
  acc0 += ts_shfl_xor(acc0, 4);
  acc0 += ts_shfl_xor(acc0, 2);
  acc0 += ts_shfl_xor(acc0, 1);
  acc1 += ts_shfl_xor(acc1, 4);
  acc1 += ts_shfl_xor(acc1, 2);
  acc1 += ts_shfl_xor(acc1, 1);

  if (sub == 0) {
    uint16_t* dst = mid + static_cast<size_t>(tk) * static_cast<size_t>(expert_hidden);
    if (n0 < expert_hidden) dst[n0] = static_cast<uint16_t>(dev::to_bf16(clamped_sq_relu_f(acc0, clamp)));
    if (n1 < expert_hidden) dst[n1] = static_cast<uint16_t>(dev::to_bf16(clamped_sq_relu_f(acc1, clamp)));
  }
}

// Parallel single-block small-batch (total_tk <= 1024) expert grouper for decode/MTP-verify (B=2..31).
// Groups valid (tk, expert) pairs into tiles of up to 4 tokens sharing the same expert so W1 weights are read ONCE.
// Uses LDS only (zero private arrays, zero scratch spills) and runs in parallel across all total_tk threads.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) mxfp4_small_group_kernel(
    const int32_t* top_idx, int total_tk, int32_t* sorted_tk, int32_t* tile_expert, int32_t* tile_start,
    int32_t* tile_len, int32_t* d_total_tiles) {
  TS_SHARED int32_t s_exp[1024];
  TS_SHARED int32_t s_n_groups;
  TS_SHARED int32_t s_pos;
  const int tid = static_cast<int>(ts_thread_x());
  if (tid == 0) {
    s_n_groups = 0;
    s_pos = 0;
  }
  for (int i = tid; i < total_tk; i += 256) {
    s_exp[i] = top_idx[i];
  }
  ts_barrier();

  for (int i = tid; i < total_tk; i += 256) {
    const int32_t e = s_exp[i];
    if (e >= 0) {
      int prev_cnt = 0;
      for (int j = 0; j < i; ++j) {
        if (s_exp[j] == e) ++prev_cnt;
      }
      if ((prev_cnt & 3) == 0) {
        int32_t tk0 = i;
        int32_t tk1 = -1;
        int32_t tk2 = -1;
        int32_t tk3 = -1;
        int c = 1;
        for (int j = i + 1; j < total_tk && c < 4; ++j) {
          if (s_exp[j] == e) {
            if (c == 1) tk1 = j;
            else if (c == 2) tk2 = j;
            else tk3 = j;
            ++c;
          }
        }
        const int g = atomicAdd(&s_n_groups, 1);
        const int p = atomicAdd(&s_pos, c);
        tile_expert[g] = e;
        tile_start[g] = p;
        tile_len[g] = c;
        sorted_tk[p] = tk0;
        if (c > 1) sorted_tk[p + 1] = tk1;
        if (c > 2) sorted_tk[p + 2] = tk2;
        if (c > 3) sorted_tk[p + 3] = tk3;
      }
    }
  }
  ts_barrier();

  if (tid == 0) {
    d_total_tiles[0] = s_n_groups;
  }
}

// Unpack 32 MXFP4 weights ONCE and dot against 2, 3, or 4 FP16x2 smem vectors simultaneously.
TS_DEVICE void dot_mxfp4_u32x4_f16smem_raw2(
    ts_u32x4 packed, const uint32_t* x0_ptr, const uint32_t* x1_ptr, float sc, float& acc0, float& acc1) {
  const ts_u32x4* x0 = reinterpret_cast<const ts_u32x4*>(x0_ptr);
  const ts_u32x4* x1 = reinterpret_cast<const ts_u32x4*>(x1_ptr);
#if TS_HAS_PTX_E2M1
  __half2 hacc0 = __float2half2_rn(0.0f);
  __half2 hacc1 = __float2half2_rn(0.0f);
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    __half2 w0, w1, w2, w3;
    e2m1_u32_to_f16x2_4_ptx(packed[w], w0, w1, w2, w3);
    const ts_u32x4 xh0 = x0[w];
    const ts_u32x4 xh1 = x1[w];
    hacc0 = __hfma2(w0, ts_bit_cast<__half2>(xh0[0]), hacc0);
    hacc0 = __hfma2(w1, ts_bit_cast<__half2>(xh0[1]), hacc0);
    hacc0 = __hfma2(w2, ts_bit_cast<__half2>(xh0[2]), hacc0);
    hacc0 = __hfma2(w3, ts_bit_cast<__half2>(xh0[3]), hacc0);
    hacc1 = __hfma2(w0, ts_bit_cast<__half2>(xh1[0]), hacc1);
    hacc1 = __hfma2(w1, ts_bit_cast<__half2>(xh1[1]), hacc1);
    hacc1 = __hfma2(w2, ts_bit_cast<__half2>(xh1[2]), hacc1);
    hacc1 = __hfma2(w3, ts_bit_cast<__half2>(xh1[3]), hacc1);
  }
  const float2 f0 = __half22float2(hacc0);
  const float2 f1 = __half22float2(hacc1);
  acc0 = fmaf(f0.x + f0.y, sc, acc0);
  acc1 = fmaf(f1.x + f1.y, sc, acc1);
#else
  float d0 = 0.0f;
  float d1 = 0.0f;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const uint32_t pw = packed[w];
#if defined(__HIP_DEVICE_COMPILE__)
    ts_half2_v w0, w1, w2, w3;
    e2m1_u32_to_f16x2_4_hip(pw, w0, w1, w2, w3);
#else
    const ts_half2_v w0 = ts_bit_cast<ts_half2_v>(e2m1_pair_f16(pw, 0));
    const ts_half2_v w1 = ts_bit_cast<ts_half2_v>(e2m1_pair_f16(pw, 1));
    const ts_half2_v w2 = ts_bit_cast<ts_half2_v>(e2m1_pair_f16(pw, 2));
    const ts_half2_v w3 = ts_bit_cast<ts_half2_v>(e2m1_pair_f16(pw, 3));
#endif
    const ts_u32x4 xh0 = x0[w];
    const ts_u32x4 xh1 = x1[w];
#if defined(__HIP_DEVICE_COMPILE__)
    d0 = ts_fdot2(w0, ts_bit_cast<ts_half2_v>(xh0[0]), d0);
    d0 = ts_fdot2(w1, ts_bit_cast<ts_half2_v>(xh0[1]), d0);
    d0 = ts_fdot2(w2, ts_bit_cast<ts_half2_v>(xh0[2]), d0);
    d0 = ts_fdot2(w3, ts_bit_cast<ts_half2_v>(xh0[3]), d0);
    d1 = ts_fdot2(w0, ts_bit_cast<ts_half2_v>(xh1[0]), d1);
    d1 = ts_fdot2(w1, ts_bit_cast<ts_half2_v>(xh1[1]), d1);
    d1 = ts_fdot2(w2, ts_bit_cast<ts_half2_v>(xh1[2]), d1);
    d1 = ts_fdot2(w3, ts_bit_cast<ts_half2_v>(xh1[3]), d1);
#else
    d0 = safe_fdot2(w0, ts_bit_cast<ts_half2_v>(xh0[0]), d0);
    d0 = safe_fdot2(w1, ts_bit_cast<ts_half2_v>(xh0[1]), d0);
    d0 = safe_fdot2(w2, ts_bit_cast<ts_half2_v>(xh0[2]), d0);
    d0 = safe_fdot2(w3, ts_bit_cast<ts_half2_v>(xh0[3]), d0);
    d1 = safe_fdot2(w0, ts_bit_cast<ts_half2_v>(xh1[0]), d1);
    d1 = safe_fdot2(w1, ts_bit_cast<ts_half2_v>(xh1[1]), d1);
    d1 = safe_fdot2(w2, ts_bit_cast<ts_half2_v>(xh1[2]), d1);
    d1 = safe_fdot2(w3, ts_bit_cast<ts_half2_v>(xh1[3]), d1);
#endif
  }
  acc0 = fmaf(d0, sc, acc0);
  acc1 = fmaf(d1, sc, acc1);
#endif
}

TS_DEVICE void dot_mxfp4_u32x4_f16smem_raw3(
    ts_u32x4 packed, const uint32_t* x0_ptr, const uint32_t* x1_ptr, const uint32_t* x2_ptr,
    float sc, float& acc0, float& acc1, float& acc2) {
  const ts_u32x4* x0 = reinterpret_cast<const ts_u32x4*>(x0_ptr);
  const ts_u32x4* x1 = reinterpret_cast<const ts_u32x4*>(x1_ptr);
  const ts_u32x4* x2 = reinterpret_cast<const ts_u32x4*>(x2_ptr);
#if TS_HAS_PTX_E2M1
  __half2 hacc0 = __float2half2_rn(0.0f);
  __half2 hacc1 = __float2half2_rn(0.0f);
  __half2 hacc2 = __float2half2_rn(0.0f);
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    __half2 w0, w1, w2, w3;
    e2m1_u32_to_f16x2_4_ptx(packed[w], w0, w1, w2, w3);
    const ts_u32x4 xh0 = x0[w];
    const ts_u32x4 xh1 = x1[w];
    const ts_u32x4 xh2 = x2[w];
    hacc0 = __hfma2(w0, ts_bit_cast<__half2>(xh0[0]), hacc0);
    hacc0 = __hfma2(w1, ts_bit_cast<__half2>(xh0[1]), hacc0);
    hacc0 = __hfma2(w2, ts_bit_cast<__half2>(xh0[2]), hacc0);
    hacc0 = __hfma2(w3, ts_bit_cast<__half2>(xh0[3]), hacc0);
    hacc1 = __hfma2(w0, ts_bit_cast<__half2>(xh1[0]), hacc1);
    hacc1 = __hfma2(w1, ts_bit_cast<__half2>(xh1[1]), hacc1);
    hacc1 = __hfma2(w2, ts_bit_cast<__half2>(xh1[2]), hacc1);
    hacc1 = __hfma2(w3, ts_bit_cast<__half2>(xh1[3]), hacc1);
    hacc2 = __hfma2(w0, ts_bit_cast<__half2>(xh2[0]), hacc2);
    hacc2 = __hfma2(w1, ts_bit_cast<__half2>(xh2[1]), hacc2);
    hacc2 = __hfma2(w2, ts_bit_cast<__half2>(xh2[2]), hacc2);
    hacc2 = __hfma2(w3, ts_bit_cast<__half2>(xh2[3]), hacc2);
  }
  const float2 f0 = __half22float2(hacc0);
  const float2 f1 = __half22float2(hacc1);
  const float2 f2 = __half22float2(hacc2);
  acc0 = fmaf(f0.x + f0.y, sc, acc0);
  acc1 = fmaf(f1.x + f1.y, sc, acc1);
  acc2 = fmaf(f2.x + f2.y, sc, acc2);
#else
  float d0 = 0.0f;
  float d1 = 0.0f;
  float d2 = 0.0f;
#if defined(__HIP_DEVICE_COMPILE__)
#pragma nounroll
#endif
  for (int w = 0; w < 4; ++w) {
    const uint32_t pw = packed[w];
#if defined(__HIP_DEVICE_COMPILE__)
    ts_half2_v w0, w1, w2, w3;
    e2m1_u32_to_f16x2_4_hip(pw, w0, w1, w2, w3);
#else
    const ts_half2_v w0 = ts_bit_cast<ts_half2_v>(e2m1_pair_f16(pw, 0));
    const ts_half2_v w1 = ts_bit_cast<ts_half2_v>(e2m1_pair_f16(pw, 1));
    const ts_half2_v w2 = ts_bit_cast<ts_half2_v>(e2m1_pair_f16(pw, 2));
    const ts_half2_v w3 = ts_bit_cast<ts_half2_v>(e2m1_pair_f16(pw, 3));
#endif
    const ts_u32x4 xh0 = x0[w];
    const ts_u32x4 xh1 = x1[w];
    const ts_u32x4 xh2 = x2[w];
#if defined(__HIP_DEVICE_COMPILE__)
    d0 = ts_fdot2(w0, ts_bit_cast<ts_half2_v>(xh0[0]), d0);
    d0 = ts_fdot2(w1, ts_bit_cast<ts_half2_v>(xh0[1]), d0);
    d0 = ts_fdot2(w2, ts_bit_cast<ts_half2_v>(xh0[2]), d0);
    d0 = ts_fdot2(w3, ts_bit_cast<ts_half2_v>(xh0[3]), d0);
    d1 = ts_fdot2(w0, ts_bit_cast<ts_half2_v>(xh1[0]), d1);
    d1 = ts_fdot2(w1, ts_bit_cast<ts_half2_v>(xh1[1]), d1);
    d1 = ts_fdot2(w2, ts_bit_cast<ts_half2_v>(xh1[2]), d1);
    d1 = ts_fdot2(w3, ts_bit_cast<ts_half2_v>(xh1[3]), d1);
    d2 = ts_fdot2(w0, ts_bit_cast<ts_half2_v>(xh2[0]), d2);
    d2 = ts_fdot2(w1, ts_bit_cast<ts_half2_v>(xh2[1]), d2);
    d2 = ts_fdot2(w2, ts_bit_cast<ts_half2_v>(xh2[2]), d2);
    d2 = ts_fdot2(w3, ts_bit_cast<ts_half2_v>(xh2[3]), d2);
#else
    d0 = safe_fdot2(w0, ts_bit_cast<ts_half2_v>(xh0[0]), d0);
    d0 = safe_fdot2(w1, ts_bit_cast<ts_half2_v>(xh0[1]), d0);
    d0 = safe_fdot2(w2, ts_bit_cast<ts_half2_v>(xh0[2]), d0);
    d0 = safe_fdot2(w3, ts_bit_cast<ts_half2_v>(xh0[3]), d0);
    d1 = safe_fdot2(w0, ts_bit_cast<ts_half2_v>(xh1[0]), d1);
    d1 = safe_fdot2(w1, ts_bit_cast<ts_half2_v>(xh1[1]), d1);
    d1 = safe_fdot2(w2, ts_bit_cast<ts_half2_v>(xh1[2]), d1);
    d1 = safe_fdot2(w3, ts_bit_cast<ts_half2_v>(xh1[3]), d1);
    d2 = safe_fdot2(w0, ts_bit_cast<ts_half2_v>(xh2[0]), d2);
    d2 = safe_fdot2(w1, ts_bit_cast<ts_half2_v>(xh2[1]), d2);
    d2 = safe_fdot2(w2, ts_bit_cast<ts_half2_v>(xh2[2]), d2);
    d2 = safe_fdot2(w3, ts_bit_cast<ts_half2_v>(xh2[3]), d2);
#endif
  }
  acc0 = fmaf(d0, sc, acc0);
  acc1 = fmaf(d1, sc, acc1);
  acc2 = fmaf(d2, sc, acc2);
#endif
}

TS_DEVICE void dot_mxfp4_u32x4_f16smem_raw4(
    ts_u32x4 packed, const uint32_t* x0_ptr, const uint32_t* x1_ptr, const uint32_t* x2_ptr, const uint32_t* x3_ptr,
    float sc, float& acc0, float& acc1, float& acc2, float& acc3) {
  const ts_u32x4* x0 = reinterpret_cast<const ts_u32x4*>(x0_ptr);
  const ts_u32x4* x1 = reinterpret_cast<const ts_u32x4*>(x1_ptr);
  const ts_u32x4* x2 = reinterpret_cast<const ts_u32x4*>(x2_ptr);
  const ts_u32x4* x3 = reinterpret_cast<const ts_u32x4*>(x3_ptr);
#if TS_HAS_PTX_E2M1
  __half2 hacc0 = __float2half2_rn(0.0f);
  __half2 hacc1 = __float2half2_rn(0.0f);
  __half2 hacc2 = __float2half2_rn(0.0f);
  __half2 hacc3 = __float2half2_rn(0.0f);
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    __half2 w0, w1, w2, w3;
    e2m1_u32_to_f16x2_4_ptx(packed[w], w0, w1, w2, w3);
    const ts_u32x4 xh0 = x0[w];
    const ts_u32x4 xh1 = x1[w];
    const ts_u32x4 xh2 = x2[w];
    const ts_u32x4 xh3 = x3[w];
    hacc0 = __hfma2(w0, ts_bit_cast<__half2>(xh0[0]), hacc0);
    hacc0 = __hfma2(w1, ts_bit_cast<__half2>(xh0[1]), hacc0);
    hacc0 = __hfma2(w2, ts_bit_cast<__half2>(xh0[2]), hacc0);
    hacc0 = __hfma2(w3, ts_bit_cast<__half2>(xh0[3]), hacc0);
    hacc1 = __hfma2(w0, ts_bit_cast<__half2>(xh1[0]), hacc1);
    hacc1 = __hfma2(w1, ts_bit_cast<__half2>(xh1[1]), hacc1);
    hacc1 = __hfma2(w2, ts_bit_cast<__half2>(xh1[2]), hacc1);
    hacc1 = __hfma2(w3, ts_bit_cast<__half2>(xh1[3]), hacc1);
    hacc2 = __hfma2(w0, ts_bit_cast<__half2>(xh2[0]), hacc2);
    hacc2 = __hfma2(w1, ts_bit_cast<__half2>(xh2[1]), hacc2);
    hacc2 = __hfma2(w2, ts_bit_cast<__half2>(xh2[2]), hacc2);
    hacc2 = __hfma2(w3, ts_bit_cast<__half2>(xh2[3]), hacc2);
    hacc3 = __hfma2(w0, ts_bit_cast<__half2>(xh3[0]), hacc3);
    hacc3 = __hfma2(w1, ts_bit_cast<__half2>(xh3[1]), hacc3);
    hacc3 = __hfma2(w2, ts_bit_cast<__half2>(xh3[2]), hacc3);
    hacc3 = __hfma2(w3, ts_bit_cast<__half2>(xh3[3]), hacc3);
  }
  const float2 f0 = __half22float2(hacc0);
  const float2 f1 = __half22float2(hacc1);
  const float2 f2 = __half22float2(hacc2);
  const float2 f3 = __half22float2(hacc3);
  acc0 = fmaf(f0.x + f0.y, sc, acc0);
  acc1 = fmaf(f1.x + f1.y, sc, acc1);
  acc2 = fmaf(f2.x + f2.y, sc, acc2);
  acc3 = fmaf(f3.x + f3.y, sc, acc3);
#else
  float d0 = 0.0f;
  float d1 = 0.0f;
  float d2 = 0.0f;
  float d3 = 0.0f;
#if defined(__HIP_DEVICE_COMPILE__)
#pragma nounroll
#endif
  for (int w = 0; w < 4; ++w) {
    const uint32_t pw = packed[w];
#if defined(__HIP_DEVICE_COMPILE__)
    ts_half2_v w0, w1, w2, w3;
    e2m1_u32_to_f16x2_4_hip(pw, w0, w1, w2, w3);
#else
    const ts_half2_v w0 = ts_bit_cast<ts_half2_v>(e2m1_pair_f16(pw, 0));
    const ts_half2_v w1 = ts_bit_cast<ts_half2_v>(e2m1_pair_f16(pw, 1));
    const ts_half2_v w2 = ts_bit_cast<ts_half2_v>(e2m1_pair_f16(pw, 2));
    const ts_half2_v w3 = ts_bit_cast<ts_half2_v>(e2m1_pair_f16(pw, 3));
#endif
    const ts_u32x4 xh0 = x0[w];
    const ts_u32x4 xh1 = x1[w];
    const ts_u32x4 xh2 = x2[w];
    const ts_u32x4 xh3 = x3[w];
#if defined(__HIP_DEVICE_COMPILE__)
    d0 = ts_fdot2(w0, ts_bit_cast<ts_half2_v>(xh0[0]), d0);
    d0 = ts_fdot2(w1, ts_bit_cast<ts_half2_v>(xh0[1]), d0);
    d0 = ts_fdot2(w2, ts_bit_cast<ts_half2_v>(xh0[2]), d0);
    d0 = ts_fdot2(w3, ts_bit_cast<ts_half2_v>(xh0[3]), d0);
    d1 = ts_fdot2(w0, ts_bit_cast<ts_half2_v>(xh1[0]), d1);
    d1 = ts_fdot2(w1, ts_bit_cast<ts_half2_v>(xh1[1]), d1);
    d1 = ts_fdot2(w2, ts_bit_cast<ts_half2_v>(xh1[2]), d1);
    d1 = ts_fdot2(w3, ts_bit_cast<ts_half2_v>(xh1[3]), d1);
    d2 = ts_fdot2(w0, ts_bit_cast<ts_half2_v>(xh2[0]), d2);
    d2 = ts_fdot2(w1, ts_bit_cast<ts_half2_v>(xh2[1]), d2);
    d2 = ts_fdot2(w2, ts_bit_cast<ts_half2_v>(xh2[2]), d2);
    d2 = ts_fdot2(w3, ts_bit_cast<ts_half2_v>(xh2[3]), d2);
    d3 = ts_fdot2(w0, ts_bit_cast<ts_half2_v>(xh3[0]), d3);
    d3 = ts_fdot2(w1, ts_bit_cast<ts_half2_v>(xh3[1]), d3);
    d3 = ts_fdot2(w2, ts_bit_cast<ts_half2_v>(xh3[2]), d3);
    d3 = ts_fdot2(w3, ts_bit_cast<ts_half2_v>(xh3[3]), d3);
#else
    d0 = safe_fdot2(w0, ts_bit_cast<ts_half2_v>(xh0[0]), d0);
    d0 = safe_fdot2(w1, ts_bit_cast<ts_half2_v>(xh0[1]), d0);
    d0 = safe_fdot2(w2, ts_bit_cast<ts_half2_v>(xh0[2]), d0);
    d0 = safe_fdot2(w3, ts_bit_cast<ts_half2_v>(xh0[3]), d0);
    d1 = safe_fdot2(w0, ts_bit_cast<ts_half2_v>(xh1[0]), d1);
    d1 = safe_fdot2(w1, ts_bit_cast<ts_half2_v>(xh1[1]), d1);
    d1 = safe_fdot2(w2, ts_bit_cast<ts_half2_v>(xh1[2]), d1);
    d1 = safe_fdot2(w3, ts_bit_cast<ts_half2_v>(xh1[3]), d1);
    d2 = safe_fdot2(w0, ts_bit_cast<ts_half2_v>(xh2[0]), d2);
    d2 = safe_fdot2(w1, ts_bit_cast<ts_half2_v>(xh2[1]), d2);
    d2 = safe_fdot2(w2, ts_bit_cast<ts_half2_v>(xh2[2]), d2);
    d2 = safe_fdot2(w3, ts_bit_cast<ts_half2_v>(xh2[3]), d2);
    d3 = safe_fdot2(w0, ts_bit_cast<ts_half2_v>(xh3[0]), d3);
    d3 = safe_fdot2(w1, ts_bit_cast<ts_half2_v>(xh3[1]), d3);
    d3 = safe_fdot2(w2, ts_bit_cast<ts_half2_v>(xh3[2]), d3);
    d3 = safe_fdot2(w3, ts_bit_cast<ts_half2_v>(xh3[3]), d3);
#endif
  }
  acc0 = fmaf(d0, sc, acc0);
  acc1 = fmaf(d1, sc, acc1);
  acc2 = fmaf(d2, sc, acc2);
  acc3 = fmaf(d3, sc, acc3);
#endif
}

// Small-batch (B=2..15) expert-grouped MXFP4 W1 + clamped squared-ReLU kernel.
// Loads each unique expert's W1 weights ONCE and dots against 1..4 tokens simultaneously.
// Scalar register accumulators + compile-time t_len dispatch outside K-loop = zero scratch spills.
// Grid: (div_up(expert_hidden, 64), total_tk), Block: 256 (64 rows per CTA, 2 rows per 8-lane subgroup).
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) mxfp4_moe_w1_act_small_grouped_kernel(
    const uint16_t* x_lat, int ldx, const uint8_t* w1_u8, const uint8_t* w1_scale_u8,
    const int32_t* sorted_tk, const int32_t* tile_expert, const int32_t* tile_start, const int32_t* tile_len,
    const int32_t* d_total_tiles, uint16_t* mid, int topk, int expert_hidden, int latent_dim, float clamp) {
  const int tile_id = static_cast<int>(ts_block_y());
  if (tile_id >= d_total_tiles[0]) return;

  constexpr int kLanesPerRow = 8;
  constexpr int kSubgroups = 256 / kLanesPerRow;  // 32
  constexpr int kRowsPerCta = kSubgroups * 2;     // 64
  constexpr int kXGrpStrideH2 = 20;

  const int tid = static_cast<int>(ts_thread_x());
  const int row_in_cta = tid >> 3;  // 0..31
  const int sub = tid & 7;          // 0..7
  const int n0 = static_cast<int>(ts_block_x()) * kRowsPerCta + row_in_cta;
  const int n1 = n0 + kSubgroups;

  const int32_t expert = tile_expert[tile_id];
  const int32_t t_start = tile_start[tile_id];
  const int32_t t_len = tile_len[tile_id];  // 1..4

  TS_SHARED int32_t s_tk[4];
  TS_SHARED __attribute__((aligned(16))) uint32_t s_xh2[4][32 * kXGrpStrideH2];

  if (tid < t_len) {
    s_tk[tid] = sorted_tk[t_start + tid];
  }
  ts_barrier();

  const int n_pairs = latent_dim >> 1;
  const bool x_aligned4 = ((reinterpret_cast<uintptr_t>(x_lat) & 3u) == 0u) && ((ldx & 1) == 0);
  for (int m = 0; m < t_len; ++m) {
    const int tok = s_tk[m] / topk;
    const uint16_t* x_row = x_lat + static_cast<size_t>(tok) * static_cast<size_t>(ldx);
    if (x_aligned4) {
      const uint32_t* x32 = reinterpret_cast<const uint32_t*>(x_row);
      for (int p = tid; p < n_pairs; p += 256) {
        s_xh2[m][(p >> 4) * kXGrpStrideH2 + (p & 15)] = bf16x2_to_f16x2(x32[p]);
      }
    } else {
      for (int p = tid; p < n_pairs; p += 256) {
        const uint32_t bf2 = static_cast<uint32_t>(x_row[2 * p]) | (static_cast<uint32_t>(x_row[2 * p + 1]) << 16);
        s_xh2[m][(p >> 4) * kXGrpStrideH2 + (p & 15)] = bf16x2_to_f16x2(bf2);
      }
    }
  }
  ts_barrier();

  float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
  float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

  if (n0 < expert_hidden) {
    const size_t k_grp = static_cast<size_t>(latent_dim >> 5);
    const size_t row_bytes = static_cast<size_t>(latent_dim >> 1);
    const bool has_n1 = (n1 < expert_hidden);
    const size_t e_row_base = static_cast<size_t>(expert) * static_cast<size_t>(expert_hidden);
    const ts_u32x4* w0_vec = reinterpret_cast<const ts_u32x4*>(w1_u8 + (e_row_base + static_cast<size_t>(n0)) * row_bytes);
    const uint8_t* sc0_row = w1_scale_u8 + (e_row_base + static_cast<size_t>(n0)) * k_grp;
    const ts_u32x4* w1_vec =
        has_n1 ? reinterpret_cast<const ts_u32x4*>(w1_u8 + (e_row_base + static_cast<size_t>(n1)) * row_bytes) : nullptr;
    const uint8_t* sc1_row = has_n1 ? (w1_scale_u8 + (e_row_base + static_cast<size_t>(n1)) * k_grp) : nullptr;

    if (t_len == 1) {
      for (size_t g = static_cast<size_t>(sub); g < k_grp; g += kLanesPerRow) {
        const ts_u32x4 p0 = ld_global_streaming_u32x4(w0_vec + g);
        const float sc0 = ue8m0_scale_f16smem_f(sc0_row[g]);
        const ts_u32x4 p1 = has_n1 ? ld_global_streaming_u32x4(w1_vec + g) : ts_u32x4{0u, 0u, 0u, 0u};
        const float sc1 = has_n1 ? ue8m0_scale_f16smem_f(sc1_row[g]) : 0.0f;
        const uint32_t* xg0 = s_xh2[0] + static_cast<int>(g) * kXGrpStrideH2;
        a00 = fmaf(dot_mxfp4_u32x4_f16smem_raw(p0, xg0), sc0, a00);
        if (has_n1) a10 = fmaf(dot_mxfp4_u32x4_f16smem_raw(p1, xg0), sc1, a10);
      }
    } else if (t_len == 2) {
      for (size_t g = static_cast<size_t>(sub); g < k_grp; g += kLanesPerRow) {
        const ts_u32x4 p0 = ld_global_streaming_u32x4(w0_vec + g);
        const float sc0 = ue8m0_scale_f16smem_f(sc0_row[g]);
        const ts_u32x4 p1 = has_n1 ? ld_global_streaming_u32x4(w1_vec + g) : ts_u32x4{0u, 0u, 0u, 0u};
        const float sc1 = has_n1 ? ue8m0_scale_f16smem_f(sc1_row[g]) : 0.0f;
        const int g_off = static_cast<int>(g) * kXGrpStrideH2;
        dot_mxfp4_u32x4_f16smem_raw2(p0, s_xh2[0] + g_off, s_xh2[1] + g_off, sc0, a00, a01);
        if (has_n1) dot_mxfp4_u32x4_f16smem_raw2(p1, s_xh2[0] + g_off, s_xh2[1] + g_off, sc1, a10, a11);
      }
    } else if (t_len == 3) {
      for (size_t g = static_cast<size_t>(sub); g < k_grp; g += kLanesPerRow) {
        const ts_u32x4 p0 = ld_global_streaming_u32x4(w0_vec + g);
        const float sc0 = ue8m0_scale_f16smem_f(sc0_row[g]);
        const ts_u32x4 p1 = has_n1 ? ld_global_streaming_u32x4(w1_vec + g) : ts_u32x4{0u, 0u, 0u, 0u};
        const float sc1 = has_n1 ? ue8m0_scale_f16smem_f(sc1_row[g]) : 0.0f;
        const int g_off = static_cast<int>(g) * kXGrpStrideH2;
        dot_mxfp4_u32x4_f16smem_raw3(p0, s_xh2[0] + g_off, s_xh2[1] + g_off, s_xh2[2] + g_off, sc0, a00, a01, a02);
        if (has_n1) {
          dot_mxfp4_u32x4_f16smem_raw3(p1, s_xh2[0] + g_off, s_xh2[1] + g_off, s_xh2[2] + g_off, sc1, a10, a11, a12);
        }
      }
    } else {
      for (size_t g = static_cast<size_t>(sub); g < k_grp; g += kLanesPerRow) {
        const ts_u32x4 p0 = ld_global_streaming_u32x4(w0_vec + g);
        const float sc0 = ue8m0_scale_f16smem_f(sc0_row[g]);
        const ts_u32x4 p1 = has_n1 ? ld_global_streaming_u32x4(w1_vec + g) : ts_u32x4{0u, 0u, 0u, 0u};
        const float sc1 = has_n1 ? ue8m0_scale_f16smem_f(sc1_row[g]) : 0.0f;
        const int g_off = static_cast<int>(g) * kXGrpStrideH2;
        dot_mxfp4_u32x4_f16smem_raw4(p0, s_xh2[0] + g_off, s_xh2[1] + g_off, s_xh2[2] + g_off, s_xh2[3] + g_off, sc0,
                                     a00, a01, a02, a03);
        if (has_n1) {
          dot_mxfp4_u32x4_f16smem_raw4(p1, s_xh2[0] + g_off, s_xh2[1] + g_off, s_xh2[2] + g_off, s_xh2[3] + g_off, sc1,
                                       a10, a11, a12, a13);
        }
      }
    }
  }

  auto reduce_and_store = [&](int m_idx, float v0, float v1) {
    v0 += ts_shfl_xor(v0, 4);
    v0 += ts_shfl_xor(v0, 2);
    v0 += ts_shfl_xor(v0, 1);
    v1 += ts_shfl_xor(v1, 4);
    v1 += ts_shfl_xor(v1, 2);
    v1 += ts_shfl_xor(v1, 1);
    if (sub == 0) {
      uint16_t* dst = mid + static_cast<size_t>(s_tk[m_idx]) * static_cast<size_t>(expert_hidden);
      if (n0 < expert_hidden) dst[n0] = static_cast<uint16_t>(dev::to_bf16(clamped_sq_relu_f(v0, clamp)));
      if (n1 < expert_hidden) dst[n1] = static_cast<uint16_t>(dev::to_bf16(clamped_sq_relu_f(v1, clamp)));
    }
  };
  reduce_and_store(0, a00, a10);
  if (t_len > 1) reduce_and_store(1, a01, a11);
  if (t_len > 2) reduce_and_store(2, a02, a12);
  if (t_len > 3) reduce_and_store(3, a03, a13);
}

// Parallel-over-topk decode MXFP4 W2 kernel with FP32 atomic reduction and fused last-CTA-finishes epilogue.
// Grid: (div_up(latent_dim, kRowsPerWarp * kWarps), topk, tokens), Block: 256.
// All gridDim.x * topk CTAs per token unconditionally increment done_cnt[t]; the last CTA reads and self-zeroes
// out_f32[t, :] via atomicExch and applies fused RMSNorm (if rms_norm_w != nullptr) or BF16 cast into out_lat.
template <int kRowsPerWarp>
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) mxfp4_moe_w2_decode_atomic_kernel(
    const uint16_t* mid, const uint8_t* w2_u8, const uint8_t* w2_scale_u8, const int32_t* top_idx, const float* top_w,
    float* out_f32, int32_t* done_cnt, uint16_t* out_lat, int ldo, const uint16_t* rms_norm_w, float rms_eps,
    int tokens, int topk, int latent_dim, int expert_hidden) {
  constexpr int kWarps = 256 / TS_WARP_SIZE;  // 8
  constexpr int kRowsPerCta = kWarps * kRowsPerWarp;

  const int s = static_cast<int>(ts_block_y());
  const int t = static_cast<int>(ts_block_z());
  if (s >= topk || t >= tokens) return;

  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;
  const int d_base = static_cast<int>(ts_block_x()) * kRowsPerCta + warp * kRowsPerWarp;

  const int tk = t * topk + s;
  const int32_t expert = top_idx[tk];
  const float rw = top_w[tk];

  const bool use_smem = (expert_hidden <= 4096);
  // Pad each 32-element BF16 group to 40 BF16 (80 B = 20 banks, 16-byte aligned) to eliminate 16-way bank conflicts.
  constexpr int kMidGrpStride = 40;
  TS_SHARED __attribute__((aligned(16))) uint16_t s_mid[128 * kMidGrpStride];
  TS_SHARED int32_t s_ticket;
  TS_SHARED float s_red[kWarps];

  if (expert >= 0 && rw != 0.0f) {
    const uint16_t* mid_row = mid + static_cast<size_t>(tk) * static_cast<size_t>(expert_hidden);
    if (use_smem) {
      if (((reinterpret_cast<uintptr_t>(mid_row) & 15u) == 0u) && ((expert_hidden & 7) == 0)) {
        const ts_u32x4* m128 = reinterpret_cast<const ts_u32x4*>(mid_row);
        const int n128 = expert_hidden >> 3;
        for (int i = tid; i < n128; i += 256) {
          reinterpret_cast<ts_u32x4*>(s_mid + (i >> 2) * kMidGrpStride)[i & 3] = m128[i];
        }
      } else if (((reinterpret_cast<uintptr_t>(mid_row) & 3u) == 0u) && ((expert_hidden & 1) == 0)) {
        const uint32_t* m32 = reinterpret_cast<const uint32_t*>(mid_row);
        const int half_k = expert_hidden >> 1;
        for (int i = tid; i < half_k; i += 256) {
          reinterpret_cast<uint32_t*>(s_mid + (i >> 4) * kMidGrpStride)[i & 15] = m32[i];
        }
      } else {
        for (int k = tid; k < expert_hidden; k += 256) {
          s_mid[(k >> 5) * kMidGrpStride + (k & 31)] = mid_row[k];
        }
      }
      ts_barrier();
    }

    if (d_base < latent_dim) {
      const int n_rows = ((latent_dim - d_base) < kRowsPerWarp) ? (latent_dim - d_base) : kRowsPerWarp;
      const size_t k_grp = static_cast<size_t>(expert_hidden >> 5);
      const size_t row_bytes = static_cast<size_t>(expert_hidden >> 1);
      const size_t row_idx0 = static_cast<size_t>(expert) * static_cast<size_t>(latent_dim) + static_cast<size_t>(d_base);
      const uint8_t* w_base_u8 = w2_u8 + row_idx0 * row_bytes;
      const uint8_t* sc_base = w2_scale_u8 + row_idx0 * k_grp;

      float acc[kRowsPerWarp];
#pragma unroll
      for (int r = 0; r < kRowsPerWarp; ++r) acc[r] = 0.0f;
      if (((reinterpret_cast<uintptr_t>(w2_u8) & 15u) == 0u) && ((row_bytes & 15u) == 0u)) {
        for (size_t g = static_cast<size_t>(lane); g < k_grp; g += TS_WARP_SIZE) {
          const int k_base = static_cast<int>(g << 5);
          const uint16_t* mg_ptr = use_smem ? (s_mid + static_cast<int>(g) * kMidGrpStride) : (mid_row + k_base);
          // Lossless block-32 all-zero skip on post-activation mid[g].
          uint32_t nz = 0u;
          if (use_smem) {
            const ts_u32x4* mg4 = reinterpret_cast<const ts_u32x4*>(mg_ptr);
            nz = (mg4[0][0] | mg4[0][1] | mg4[0][2] | mg4[0][3] | mg4[1][0] | mg4[1][1] | mg4[1][2] | mg4[1][3] |
                  mg4[2][0] | mg4[2][1] | mg4[2][2] | mg4[2][3] | mg4[3][0] | mg4[3][1] | mg4[3][2] | mg4[3][3]) &
                 0x7fff7fffu;
          } else {
            for (int i = 0; i < 32; ++i) nz |= (mg_ptr[i] & 0x7fffu);
          }
          if (nz == 0u) continue;
#pragma unroll
          for (int r = 0; r < kRowsPerWarp; ++r) {
            if (r < n_rows) {
              const ts_u32x4* w_vec = reinterpret_cast<const ts_u32x4*>(w_base_u8 + static_cast<size_t>(r) * row_bytes);
              const ts_u32x4 packed = ld_global_streaming_u32x4(w_vec + g);
              const float sc = ue8m0_scale_f(sc_base[static_cast<size_t>(r) * k_grp + g]);
              const float d32 = use_smem ? dot_mxfp4_u32x4_bf16_aligned16(packed, mg_ptr)
                                         : dot_mxfp4_u32x4_bf16(packed, mg_ptr);
              acc[r] = fmaf(d32, sc, acc[r]);
            }
          }
        }
      } else {
        const size_t k_u32 = static_cast<size_t>(expert_hidden >> 3);
        for (size_t u = static_cast<size_t>(lane); u < k_u32; u += TS_WARP_SIZE) {
          const int k_base = static_cast<int>(u << 3);
          const size_t g = u >> 2;
          const uint16_t* mg_ptr =
              use_smem ? (s_mid + static_cast<int>(g) * kMidGrpStride + static_cast<int>((u & 3u) << 3))
                       : (mid_row + k_base);
          uint32_t nz = 0u;
          if (use_smem) {
            const ts_u32x4 mv = *reinterpret_cast<const ts_u32x4*>(mg_ptr);
            nz = (mv[0] | mv[1] | mv[2] | mv[3]) & 0x7fff7fffu;
          } else {
            for (int i = 0; i < 8; ++i) nz |= (mg_ptr[i] & 0x7fffu);
          }
          if (nz == 0u) continue;
#pragma unroll
          for (int r = 0; r < kRowsPerWarp; ++r) {
            if (r < n_rows) {
              const uint32_t* w_row = reinterpret_cast<const uint32_t*>(w_base_u8 + static_cast<size_t>(r) * row_bytes);
              const uint32_t packed = ld_global_streaming_u32(w_row + u);
              const float sc = ue8m0_scale_f(sc_base[static_cast<size_t>(r) * k_grp + g]);
              const float d8 = use_smem ? dot_mxfp4_u32_bf16_aligned16(packed, mg_ptr)
                                        : dot_mxfp4_u32_bf16(packed, mg_ptr);
              acc[r] = fmaf(d8, sc, acc[r]);
            }
          }
        }
      }

#pragma unroll
      for (int r = 0; r < kRowsPerWarp; ++r) {
        if (r < n_rows) {
          const float sum = ts_warp_sum(acc[r]);
          if (lane == 0) {
            atomicAdd(&out_f32[static_cast<size_t>(t) * static_cast<size_t>(latent_dim) + d_base + r], sum * rw);
          }
        }
      }
    }
  }

  // Unconditional last-CTA-finishes synchronization across all gridDim.x * topk CTAs for token t.
  ts_fence_device();
  ts_barrier();
  if (tid == 0) {
    s_ticket = atomicAdd(&done_cnt[t], 1);
  }
  ts_barrier();

  const int total_ctas = static_cast<int>(ts_grid_dim_x()) * topk;
  if (s_ticket != total_ctas - 1) return;

  ts_fence_device();
  if (tid == 0) {
    done_cnt[t] = 0;
  }

  float* s_row = out_f32 + static_cast<size_t>(t) * static_cast<size_t>(latent_dim);
  uint16_t* o_row = out_lat + static_cast<size_t>(t) * static_cast<size_t>(ldo);

  if (rms_norm_w) {
    if (latent_dim <= 4096) {
      float vals[16];
      int cnt = 0;
      float ss = 0.0f;
      for (int dd = tid; dd < latent_dim; dd += 256) {
        const float v = atomicExch(&s_row[dd], 0.0f);
        vals[cnt++] = v;
        ss = fmaf(v, v, ss);
      }
      const float total = block_sum_256(ss, tid, s_red);
      const float inv = rsqrtf(total / static_cast<float>(latent_dim) + rms_eps);
      int idx = 0;
      for (int dd = tid; dd < latent_dim; dd += 256) {
        o_row[dd] = static_cast<uint16_t>(dev::to_bf16(vals[idx++] * inv * load_bf16(rms_norm_w[dd])));
      }
      return;
    }

    float ss = 0.0f;
    for (int dd = tid; dd < latent_dim; dd += 256) {
      const float v = atomicAdd(&s_row[dd], 0.0f);
      ss = fmaf(v, v, ss);
    }
    const float total = block_sum_256(ss, tid, s_red);
    const float inv = rsqrtf(total / static_cast<float>(latent_dim) + rms_eps);
    for (int dd = tid; dd < latent_dim; dd += 256) {
      const float v = atomicExch(&s_row[dd], 0.0f);
      o_row[dd] = static_cast<uint16_t>(dev::to_bf16(v * inv * load_bf16(rms_norm_w[dd])));
    }
    return;
  }

  for (int dd = tid; dd < latent_dim; dd += 256) {
    const float v = atomicExch(&s_row[dd], 0.0f);
    o_row[dd] = static_cast<uint16_t>(dev::to_bf16(v));
  }
}

// Decode-optimized MXFP4 W2 + weighted reduction GEMV with vectorized 128-bit weight loads.
// Grid: (div_up(latent_dim, 8), tokens), Block: 256 (8 warps = 8 output dims per CTA).
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) mxfp4_moe_w2_reduce_kernel(
    const uint16_t* mid, const uint8_t* w2_u8, const uint8_t* w2_scale_u8, const int32_t* top_idx, const float* top_w,
    uint16_t* out_lat, int ldo, int tokens, int topk, int latent_dim, int expert_hidden) {
  const int t = static_cast<int>(ts_block_y());
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;
  const int d = static_cast<int>(ts_block_x()) * (256 / TS_WARP_SIZE) + warp;
  if (t >= tokens) return;

  const bool use_smem = (expert_hidden <= 4096);
  constexpr int kMidGrpStride = 40;
  TS_SHARED __attribute__((aligned(16))) uint16_t s_mid[128 * kMidGrpStride];

  const size_t k_grp = static_cast<size_t>(expert_hidden >> 5);
  const size_t row_bytes = static_cast<size_t>(expert_hidden >> 1);
  const bool w_aligned16 = ((reinterpret_cast<uintptr_t>(w2_u8) & 15u) == 0u) && ((row_bytes & 15u) == 0u);

  float total = 0.0f;
  for (int s = 0; s < topk; ++s) {
    const int tk = t * topk + s;
    const uint16_t* mid_row = mid + static_cast<size_t>(tk) * static_cast<size_t>(expert_hidden);
    if (use_smem) {
      if (((reinterpret_cast<uintptr_t>(mid_row) & 15u) == 0u) && ((expert_hidden & 7) == 0)) {
        const ts_u32x4* m128 = reinterpret_cast<const ts_u32x4*>(mid_row);
        const int n128 = expert_hidden >> 3;
        for (int i = tid; i < n128; i += 256) {
          reinterpret_cast<ts_u32x4*>(s_mid + (i >> 2) * kMidGrpStride)[i & 3] = m128[i];
        }
      } else if (((reinterpret_cast<uintptr_t>(mid_row) & 3u) == 0u) && ((expert_hidden & 1) == 0)) {
        const uint32_t* m32 = reinterpret_cast<const uint32_t*>(mid_row);
        const int half_k = expert_hidden >> 1;
        for (int i = tid; i < half_k; i += 256) {
          reinterpret_cast<uint32_t*>(s_mid + (i >> 4) * kMidGrpStride)[i & 15] = m32[i];
        }
      } else {
        for (int k = tid; k < expert_hidden; k += 256) {
          s_mid[(k >> 5) * kMidGrpStride + (k & 31)] = mid_row[k];
        }
      }
      ts_barrier();
    }

    if (d < latent_dim) {
      const int32_t expert = top_idx[tk];
      const float rw = top_w[tk];
      if (expert >= 0 && rw != 0.0f) {
        const size_t row_idx = static_cast<size_t>(expert) * static_cast<size_t>(latent_dim) + static_cast<size_t>(d);
        const uint8_t* w_row_u8 = w2_u8 + row_idx * row_bytes;
        const uint8_t* sc_row = w2_scale_u8 + row_idx * k_grp;

        float acc = 0.0f;
        if (w_aligned16) {
          const ts_u32x4* w_vec = reinterpret_cast<const ts_u32x4*>(w_row_u8);
          for (size_t g = static_cast<size_t>(lane); g < k_grp; g += TS_WARP_SIZE) {
            const ts_u32x4 packed = ld_global_streaming_u32x4(w_vec + g);
            const float sc = ue8m0_scale_f(sc_row[g]);
            const int k_base = static_cast<int>(g << 5);
            const float d32 =
                use_smem ? dot_mxfp4_u32x4_bf16_aligned16(packed, s_mid + static_cast<int>(g) * kMidGrpStride)
                         : dot_mxfp4_u32x4_bf16(packed, mid_row + k_base);
            acc = fmaf(d32, sc, acc);
          }
        } else {
          const size_t k_u32 = static_cast<size_t>(expert_hidden >> 3);
          const uint32_t* w_row = reinterpret_cast<const uint32_t*>(w_row_u8);
          for (size_t u = static_cast<size_t>(lane); u < k_u32; u += TS_WARP_SIZE) {
            const uint32_t packed = ld_global_streaming_u32(w_row + u);
            const float sc = ue8m0_scale_f(sc_row[u >> 2]);
            const int k_base = static_cast<int>(u << 3);
            const float d8 =
                use_smem ? dot_mxfp4_u32_bf16_aligned16(packed, s_mid + static_cast<int>(u >> 2) * kMidGrpStride +
                                                                    static_cast<int>((u & 3u) << 3))
                         : dot_mxfp4_u32_bf16(packed, mid_row + k_base);
            acc = fmaf(d8, sc, acc);
          }
        }
        total = fmaf(rw, acc, total);
      }
    }
    if (use_smem) ts_barrier();
  }

  if (d < latent_dim) {
    total = ts_warp_sum(total);
    if (lane == 0) {
      out_lat[static_cast<size_t>(t) * static_cast<size_t>(ldo) + d] = static_cast<uint16_t>(dev::to_bf16(total));
    }
  }
}

// ---- 4a. Column-Major MXFP4 W2 Repack & Lossless Sparse Decode Reduce ----

// Accumulate g_acc[0..7] += xv * E2M1(nibble 0..7) for 8 contiguous output dims packed in `packed`.
// On Blackwell PTX (TS_HAS_PTX_E2M1), values are exact; on portable fallback, values carry factor 2^-14
// (caller applies group UE8M0 scale * 16384.0f once per 32-k group).
TS_DEVICE void fma_mxfp4_u32_scalar_raw(uint32_t packed, float xv, float g_acc[8]) {
#if TS_HAS_PTX_E2M1
  uint32_t h0, h1, h2, h3;
  asm("{ .reg .b8 b0, b1, b2, b3;\n"
      "  mov.b32 {b0, b1, b2, b3}, %4;\n"
      "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
      "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
      "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
      "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
      : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
      : "r"(packed));
  const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
  const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
  const float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
  const float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
  g_acc[0] = fmaf(xv, w0.x, g_acc[0]);
  g_acc[1] = fmaf(xv, w0.y, g_acc[1]);
  g_acc[2] = fmaf(xv, w1.x, g_acc[2]);
  g_acc[3] = fmaf(xv, w1.y, g_acc[3]);
  g_acc[4] = fmaf(xv, w2.x, g_acc[4]);
  g_acc[5] = fmaf(xv, w2.y, g_acc[5]);
  g_acc[6] = fmaf(xv, w3.x, g_acc[6]);
  g_acc[7] = fmaf(xv, w3.y, g_acc[7]);
#else
  const uint32_t p0 = e2m1_pair_f16(packed, 0);
  const uint32_t p1 = e2m1_pair_f16(packed, 1);
  const uint32_t p2 = e2m1_pair_f16(packed, 2);
  const uint32_t p3 = e2m1_pair_f16(packed, 3);
  g_acc[0] = fmaf(xv, half_lo_f(p0), g_acc[0]);
  g_acc[1] = fmaf(xv, half_hi_f(p0), g_acc[1]);
  g_acc[2] = fmaf(xv, half_lo_f(p1), g_acc[2]);
  g_acc[3] = fmaf(xv, half_hi_f(p1), g_acc[3]);
  g_acc[4] = fmaf(xv, half_lo_f(p2), g_acc[4]);
  g_acc[5] = fmaf(xv, half_hi_f(p2), g_acc[5]);
  g_acc[6] = fmaf(xv, half_lo_f(p3), g_acc[6]);
  g_acc[7] = fmaf(xv, half_hi_f(p3), g_acc[7]);
#endif
}

// Unpack 8 MXFP4 nibbles packed in `packed` into 8 FP32 weights for multi-token reuse.
// On Blackwell PTX (TS_HAS_PTX_E2M1), values are exact; on portable fallback, values carry factor 2^-14.
TS_DEVICE void unpack_mxfp4_u32_f32_raw(uint32_t packed, float w[8]) {
#if TS_HAS_PTX_E2M1
  uint32_t h0, h1, h2, h3;
  asm("{ .reg .b8 b0, b1, b2, b3;\n"
      "  mov.b32 {b0, b1, b2, b3}, %4;\n"
      "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
      "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
      "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
      "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
      : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
      : "r"(packed));
  const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
  const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
  const float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
  const float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
  w[0] = w0.x;
  w[1] = w0.y;
  w[2] = w1.x;
  w[3] = w1.y;
  w[4] = w2.x;
  w[5] = w2.y;
  w[6] = w3.x;
  w[7] = w3.y;
#else
  const uint32_t p0 = e2m1_pair_f16(packed, 0);
  const uint32_t p1 = e2m1_pair_f16(packed, 1);
  const uint32_t p2 = e2m1_pair_f16(packed, 2);
  const uint32_t p3 = e2m1_pair_f16(packed, 3);
  w[0] = half_lo_f(p0);
  w[1] = half_hi_f(p0);
  w[2] = half_lo_f(p1);
  w[3] = half_hi_f(p1);
  w[4] = half_lo_f(p2);
  w[5] = half_hi_f(p2);
  w[6] = half_lo_f(p3);
  w[7] = half_hi_f(p3);
#endif
}

// Fast 128x128 nibble transpose from row-major [E, N, K/2] to col-major [E, K, N/2].
// Requires (N % 128) == 0, (K % 128) == 0, and 4-byte aligned src/dst pointers.
// Grid: (K / 128, N / 128, batch_e), Block: 256.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) repack_w2_codes_128_to_tmp_kernel(
    const uint8_t* src, uint8_t* dst, int e_base, int n_dim, int k_dim) {
  constexpr int kTile = 128;
  constexpr int kStride = 68;  // uint32_t-aligned row stride in bytes
  TS_SHARED __attribute__((aligned(16))) uint8_t s_dst[kTile * kStride];

  const int tid = static_cast<int>(ts_thread_x());
  const int k_base = static_cast<int>(ts_block_x()) * kTile;
  const int n_base = static_cast<int>(ts_block_y()) * kTile;
  const int eb = static_cast<int>(ts_block_z());
  const int e = e_base + eb;

  const size_t k_u32 = static_cast<size_t>(k_dim >> 3);
  const size_t n_u32 = static_cast<size_t>(n_dim >> 3);
  const uint32_t* src32 = reinterpret_cast<const uint32_t*>(src);
  uint32_t* dst32 = reinterpret_cast<uint32_t*>(dst);

  const int np_base = tid >> 4;  // 0..15
  const int kb_grp = tid & 15;   // 0..15 (each reads 4 bytes = 8 k cols)
  const size_t src_e_row = static_cast<size_t>(e) * static_cast<size_t>(n_dim);
  const size_t src_k_col = static_cast<size_t>(k_base >> 3) + static_cast<size_t>(kb_grp);

#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int n_pair = it * 16 + np_base;  // 0..63
    const size_t r0 = src_e_row + static_cast<size_t>(n_base + 2 * n_pair);
    const uint32_t even_w = src32[r0 * k_u32 + src_k_col];
    const uint32_t odd_w = src32[(r0 + 1) * k_u32 + src_k_col];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t be = (even_w >> (8 * j)) & 0xffu;
      const uint32_t bo = (odd_w >> (8 * j)) & 0xffu;
      const int kl0 = 2 * (kb_grp * 4 + j);
      s_dst[kl0 * kStride + n_pair] = static_cast<uint8_t>((be & 0x0fu) | ((bo & 0x0fu) << 4));
      s_dst[(kl0 + 1) * kStride + n_pair] = static_cast<uint8_t>((be >> 4) | (bo & 0xf0u));
    }
  }
  ts_barrier();

  const int kl_grp = tid >> 4;  // 0..15
  const int np_w = tid & 15;    // 0..15 (each writes 4 bytes = 8 n cols)
  const size_t dst_e_row = static_cast<size_t>(eb) * static_cast<size_t>(k_dim);
  const size_t dst_n_col = static_cast<size_t>(n_base >> 3) + static_cast<size_t>(np_w);

#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int kl = it * 16 + kl_grp;
    const uint32_t out_w = *reinterpret_cast<const uint32_t*>(&s_dst[kl * kStride + np_w * 4]);
    dst32[(dst_e_row + static_cast<size_t>(k_base + kl)) * n_u32 + dst_n_col] = out_w;
  }
}

// General nibble transpose fallback for any even N, K (e.g. multiples of 32 not divisible by 128).
// Grid: (div_up(K/2, 32), div_up(N/2, 8), batch_e), Block: 256.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) repack_w2_codes_fallback_kernel(
    const uint8_t* src, uint8_t* dst, int e_base, int n_dim, int k_dim) {
  const int tid = static_cast<int>(ts_thread_x());
  const int kb = static_cast<int>(ts_block_x()) * 32 + (tid & 31);
  const int n_pair = static_cast<int>(ts_block_y()) * 8 + (tid >> 5);
  const int eb = static_cast<int>(ts_block_z());
  const int n_half = n_dim >> 1;
  const int k_half = k_dim >> 1;
  if (kb >= k_half || n_pair >= n_half) return;

  const int e = e_base + eb;
  const size_t r0 = (static_cast<size_t>(e) * static_cast<size_t>(n_dim) + static_cast<size_t>(2 * n_pair)) *
                    static_cast<size_t>(k_half);
  const uint8_t be = src[r0 + kb];
  const uint8_t bo = src[r0 + static_cast<size_t>(k_half) + kb];

  const size_t d0 = (static_cast<size_t>(eb) * static_cast<size_t>(k_dim) + static_cast<size_t>(2 * kb)) *
                    static_cast<size_t>(n_half);
  dst[d0 + n_pair] = static_cast<uint8_t>((be & 0x0fu) | ((bo & 0x0fu) << 4));
  dst[d0 + static_cast<size_t>(n_half) + n_pair] = static_cast<uint8_t>((be >> 4) | (bo & 0xf0u));
}

// 32x32 SMEM transpose for UE8M0 scales: [E, N, K/32] -> [batch_e, K/32, N].
// Grid: (div_up(K/32, 32), div_up(N, 32), batch_e), Block: 256.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) repack_w2_scales_to_tmp_kernel(
    const uint8_t* src, uint8_t* dst, int e_base, int n_dim, int k_grp) {
  TS_SHARED uint8_t s_sc[32][33];
  const int tid = static_cast<int>(ts_thread_x());
  const int tx = tid & 31;
  const int ty = tid >> 5;
  const int g_base = static_cast<int>(ts_block_x()) * 32;
  const int n_base = static_cast<int>(ts_block_y()) * 32;
  const int eb = static_cast<int>(ts_block_z());
  const int e = e_base + eb;

  const int g_in = g_base + tx;
  if (g_in < k_grp) {
    const size_t e_off = static_cast<size_t>(e) * static_cast<size_t>(n_dim);
#pragma unroll
    for (int i = 0; i < 32; i += 8) {
      const int n = n_base + ty + i;
      if (n < n_dim) {
        s_sc[ty + i][tx] = src[(e_off + static_cast<size_t>(n)) * static_cast<size_t>(k_grp) + g_in];
      }
    }
  }
  ts_barrier();

  const int n_out = n_base + tx;
  if (n_out < n_dim) {
    const size_t e_off = static_cast<size_t>(eb) * static_cast<size_t>(k_grp);
#pragma unroll
    for (int i = 0; i < 32; i += 8) {
      const int g = g_base + ty + i;
      if (g < k_grp) {
        dst[(e_off + static_cast<size_t>(g)) * static_cast<size_t>(n_dim) + n_out] = s_sc[tx][ty + i];
      }
    }
  }
}

// Lossless sparse column-major MXFP4 W2 decode/small-batch kernel (tokens < 32).
// Block: 96 threads (3 exact wave32 warps). Each thread owns 8 contiguous output dims (1 uint32_t = 4 B
// of w2_col_u8 per active k -> 96 * 4 B = 384 B = 3 exact 128 B cache lines per active k).
// Grid: (k_splits * div_up(latent_dim, 768), topk, tokens).
TS_GLOBAL void TS_LAUNCH_BOUNDS(96) mxfp4_moe_w2_decode_sparse_colmajor_kernel(
    const uint16_t* mid, const uint8_t* w2_col_u8, const uint8_t* w2_col_scale_u8, const int32_t* top_idx,
    const float* top_w, float* out_f32, int32_t* done_cnt, uint16_t* out_lat, int ldo, const uint16_t* rms_norm_w,
    float rms_eps, int tokens, int topk, int latent_dim, int expert_hidden, int k_splits) {
  constexpr int kWarps = 96 / TS_WARP_SIZE;  // 3
  const int s = static_cast<int>(ts_block_y());
  const int t = static_cast<int>(ts_block_z());
  if (s >= topk || t >= tokens) return;

  const int tid = static_cast<int>(ts_thread_x());
  const int bx = static_cast<int>(ts_block_x());
  const int k_split = bx % k_splits;
  const int n_tile = bx / k_splits;
  const int d0 = n_tile * 768 + tid * 8;
  const bool valid_d = (d0 < latent_dim);

  const int tk = t * topk + s;
  const int32_t expert = top_idx[tk];
  const float rw = top_w[tk];

  TS_SHARED uint8_t s_k[2][32];
  TS_SHARED float s_x[2][32];
  TS_SHARED int s_nz_cnt[2];
  TS_SHARED int32_t s_ticket;
  TS_SHARED float s_red[kWarps];

  if (expert >= 0 && rw != 0.0f) {
    const int k_grp = expert_hidden >> 5;
    const size_t col_row_bytes = static_cast<size_t>(latent_dim >> 1);
    const size_t e_code_base =
        static_cast<size_t>(expert) * static_cast<size_t>(expert_hidden) * col_row_bytes + static_cast<size_t>(d0 >> 1);
    const size_t e_sc_base =
        static_cast<size_t>(expert) * static_cast<size_t>(k_grp) * static_cast<size_t>(latent_dim) +
        static_cast<size_t>(d0);
    const bool w_aligned4 = ((reinterpret_cast<uintptr_t>(w2_col_u8) & 3u) == 0u);
    const bool sc_aligned8 = ((reinterpret_cast<uintptr_t>(w2_col_scale_u8) & 7u) == 0u);
    const uint16_t* mid_row = mid + static_cast<size_t>(tk) * static_cast<size_t>(expert_hidden);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    int step = 0;
    for (int g = k_split; g < k_grp; g += k_splits, ++step) {
      const int buf = step & 1;
      if (tid < 32) {
        const uint16_t raw = mid_row[g * 32 + tid];
        const bool nz = (raw & 0x7fffu) != 0u;
        const uint32_t mask = ts_ballot(nz);
        if (tid == 0) s_nz_cnt[buf] = __popc(mask);
        if (nz) {
          const uint32_t lower = (1u << tid) - 1u;
          const int pos = __popc(mask & lower);
          s_k[buf][pos] = static_cast<uint8_t>(tid);
          s_x[buf][pos] = load_bf16(raw);
        }
      }
      ts_barrier();

      const int nz_cnt = s_nz_cnt[buf];
      if (nz_cnt == 0 || !valid_d) continue;

      const uint8_t* sc_ptr = w2_col_scale_u8 + e_sc_base + static_cast<size_t>(g) * static_cast<size_t>(latent_dim);
      uint32_t sc_lo, sc_hi;
      if (sc_aligned8) {
        const uint2 sc8 = *reinterpret_cast<const uint2*>(sc_ptr);
        sc_lo = sc8.x;
        sc_hi = sc8.y;
      } else {
        sc_lo = static_cast<uint32_t>(sc_ptr[0]) | (static_cast<uint32_t>(sc_ptr[1]) << 8) |
                (static_cast<uint32_t>(sc_ptr[2]) << 16) | (static_cast<uint32_t>(sc_ptr[3]) << 24);
        sc_hi = static_cast<uint32_t>(sc_ptr[4]) | (static_cast<uint32_t>(sc_ptr[5]) << 8) |
                (static_cast<uint32_t>(sc_ptr[6]) << 16) | (static_cast<uint32_t>(sc_ptr[7]) << 24);
      }

      const uint8_t* w_base = w2_col_u8 + e_code_base + static_cast<size_t>(g * 32) * col_row_bytes;
      float g_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      if (w_aligned4) {
        for (int j = 0; j < nz_cnt; ++j) {
          const uint32_t k_off = static_cast<uint32_t>(s_k[buf][j]);
          const float xv = s_x[buf][j];
          const uint32_t pk = ld_global_streaming_u32(w_base + static_cast<size_t>(k_off) * col_row_bytes);
          fma_mxfp4_u32_scalar_raw(pk, xv, g_acc);
        }
      } else {
        for (int j = 0; j < nz_cnt; ++j) {
          const uint32_t k_off = static_cast<uint32_t>(s_k[buf][j]);
          const float xv = s_x[buf][j];
          const uint8_t* wp = w_base + static_cast<size_t>(k_off) * col_row_bytes;
          const uint32_t pk = static_cast<uint32_t>(wp[0]) | (static_cast<uint32_t>(wp[1]) << 8) |
                              (static_cast<uint32_t>(wp[2]) << 16) | (static_cast<uint32_t>(wp[3]) << 24);
          fma_mxfp4_u32_scalar_raw(pk, xv, g_acc);
        }
      }

#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const uint32_t sc_word = (r < 4) ? sc_lo : sc_hi;
        const float sf = ue8m0_scale_f(static_cast<uint8_t>((sc_word >> (8 * (r & 3))) & 0xffu));
#if TS_HAS_PTX_E2M1
        acc[r] = fmaf(g_acc[r], sf, acc[r]);
#else
        acc[r] += (sf <= 1e30f) ? (g_acc[r] * (sf * 16384.0f)) : ((g_acc[r] * 16384.0f) * sf);
#endif
      }
    }

    if (valid_d) {
      float* dst = out_f32 + static_cast<size_t>(t) * static_cast<size_t>(latent_dim) + d0;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        if (acc[r] != 0.0f) {
          atomicAdd(&dst[r], rw * acc[r]);
        }
      }
    }
  }

  // Unconditional last-CTA-finishes synchronization across all gridDim.x * topk CTAs for token t.
  // Every thread fences its own out_f32 atomicAdd writes before thread 0 increments done_cnt[t].
  ts_fence_device();
  ts_barrier();
  if (tid == 0) {
    s_ticket = atomicAdd(&done_cnt[t], 1);
  }
  ts_barrier();

  const int total_ctas = static_cast<int>(ts_grid_dim_x()) * topk;
  if (s_ticket != total_ctas - 1) return;

  ts_fence_device();
  if (tid == 0) {
    done_cnt[t] = 0;
  }

  float* s_row = out_f32 + static_cast<size_t>(t) * static_cast<size_t>(latent_dim);
  uint16_t* o_row = out_lat + static_cast<size_t>(t) * static_cast<size_t>(ldo);

  if (latent_dim == 768) {
    const int d_ep = tid * 8;
    float vals[8];
    float ss = 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const float v = atomicExch(&s_row[d_ep + r], 0.0f);
      vals[r] = v;
      ss = fmaf(v, v, ss);
    }
    if (rms_norm_w) {
      const float total = block_sum_96(ss, tid, s_red);
      const float inv = rsqrtf(total / 768.0f + rms_eps);
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        o_row[d_ep + r] = static_cast<uint16_t>(dev::to_bf16(vals[r] * inv * load_bf16(rms_norm_w[d_ep + r])));
      }
    } else {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        o_row[d_ep + r] = static_cast<uint16_t>(dev::to_bf16(vals[r]));
      }
    }
    return;
  }

  if (rms_norm_w) {
    float ss = 0.0f;
    for (int dd = tid; dd < latent_dim; dd += 96) {
      const float v = atomicAdd(&s_row[dd], 0.0f);
      ss = fmaf(v, v, ss);
    }
    const float total = block_sum_96(ss, tid, s_red);
    const float inv = rsqrtf(total / static_cast<float>(latent_dim) + rms_eps);
    for (int dd = tid; dd < latent_dim; dd += 96) {
      const float v = atomicExch(&s_row[dd], 0.0f);
      o_row[dd] = static_cast<uint16_t>(dev::to_bf16(v * inv * load_bf16(rms_norm_w[dd])));
    }
    return;
  }

  for (int dd = tid; dd < latent_dim; dd += 96) {
    o_row[dd] = static_cast<uint16_t>(dev::to_bf16(atomicExch(&s_row[dd], 0.0f)));
  }
}

// Small-batch (tokens=2..15, sm_count <= 64) expert-grouped sparse column-major MXFP4 W2 kernel.
// Reuses mxfp4_small_group_kernel tiles (1..4 tokens sharing an expert) so each active k's
// colmajor W2 weight column is read from DRAM ONCE and applied to all 1..4 tokens in the group.
// Accumulates weighted results into out_f32 via atomicAdd; caller finishes with
// f32_to_bf16_rmsnorm_rows_kernel or f32_to_bf16_rows_kernel (which self-zeroes out_f32).
// Block: 96 threads (3 wave32 warps, 8 output dims/thread = 768 dims/CTA).
// Grid: (k_splits * div_up(latent_dim, 768), total_tk).
TS_GLOBAL void TS_LAUNCH_BOUNDS(96) mxfp4_moe_w2_small_grouped_colmajor_kernel(
    const uint16_t* mid, const uint8_t* w2_col_u8, const uint8_t* w2_col_scale_u8, const float* top_w,
    const int32_t* sorted_tk, const int32_t* tile_expert, const int32_t* tile_start, const int32_t* tile_len,
    const int32_t* d_total_tiles, float* out_f32, int topk, int latent_dim, int expert_hidden, int k_splits) {
  const int tile_id = static_cast<int>(ts_block_y());
  if (tile_id >= d_total_tiles[0]) return;

  const int32_t expert = tile_expert[tile_id];
  const int32_t t_start = tile_start[tile_id];
  const int32_t t_len = tile_len[tile_id];
  if (expert < 0 || t_len <= 0) return;

  const int tid = static_cast<int>(ts_thread_x());
  const int bx = static_cast<int>(ts_block_x());
  const int k_split = bx % k_splits;
  const int n_tile = bx / k_splits;
  const int d0 = n_tile * 768 + tid * 8;
  const bool valid_d = (d0 < latent_dim);

  TS_SHARED int32_t s_tk[4];
  TS_SHARED int32_t s_tok[4];
  TS_SHARED float s_rw[4];
  TS_SHARED uint8_t s_k[2][32];
  TS_SHARED float s_x[2][4][32];
  TS_SHARED int s_nz_cnt[2];

  const int k_grp = expert_hidden >> 5;
  const size_t col_row_bytes = static_cast<size_t>(latent_dim >> 1);
  const size_t e_code_base =
      static_cast<size_t>(expert) * static_cast<size_t>(expert_hidden) * col_row_bytes + static_cast<size_t>(d0 >> 1);
  const size_t e_sc_base =
      static_cast<size_t>(expert) * static_cast<size_t>(k_grp) * static_cast<size_t>(latent_dim) +
      static_cast<size_t>(d0);
  const bool w_aligned4 = ((reinterpret_cast<uintptr_t>(w2_col_u8) & 3u) == 0u);
  const bool sc_aligned8 = ((reinterpret_cast<uintptr_t>(w2_col_scale_u8) & 7u) == 0u);

  for (int m_off = 0; m_off < t_len; m_off += 4) {
    const int cur_len = (t_len - m_off < 4) ? (t_len - m_off) : 4;
    if (tid < cur_len) {
      const int32_t tk = sorted_tk[t_start + m_off + tid];
      s_tk[tid] = tk;
      s_tok[tid] = tk / topk;
      s_rw[tid] = top_w[tk];
    }
    ts_barrier();

    const bool any_rw = (s_rw[0] != 0.0f) || (cur_len > 1 && s_rw[1] != 0.0f) ||
                        (cur_len > 2 && s_rw[2] != 0.0f) || (cur_len > 3 && s_rw[3] != 0.0f);
    if (!any_rw) {
      if (m_off + 4 < t_len) ts_barrier();
      continue;
    }

    float acc[4][8];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
#pragma unroll
      for (int r = 0; r < 8; ++r) acc[m][r] = 0.0f;
    }

    const uint16_t* mid_r0 = mid + static_cast<size_t>(s_tk[0]) * static_cast<size_t>(expert_hidden);
    const uint16_t* mid_r1 =
        (cur_len > 1) ? (mid + static_cast<size_t>(s_tk[1]) * static_cast<size_t>(expert_hidden)) : nullptr;
    const uint16_t* mid_r2 =
        (cur_len > 2) ? (mid + static_cast<size_t>(s_tk[2]) * static_cast<size_t>(expert_hidden)) : nullptr;
    const uint16_t* mid_r3 =
        (cur_len > 3) ? (mid + static_cast<size_t>(s_tk[3]) * static_cast<size_t>(expert_hidden)) : nullptr;

    int step = 0;
    for (int g = k_split; g < k_grp; g += k_splits, ++step) {
      const int buf = step & 1;
      if (tid < 32) {
        const int k_idx = g * 32 + tid;
        const uint16_t raw0 = mid_r0[k_idx];
        const uint16_t raw1 = (cur_len > 1) ? mid_r1[k_idx] : 0u;
        const uint16_t raw2 = (cur_len > 2) ? mid_r2[k_idx] : 0u;
        const uint16_t raw3 = (cur_len > 3) ? mid_r3[k_idx] : 0u;
        const bool nz = ((raw0 & 0x7fffu) != 0u) || ((raw1 & 0x7fffu) != 0u) || ((raw2 & 0x7fffu) != 0u) ||
                        ((raw3 & 0x7fffu) != 0u);
        const uint32_t mask = ts_ballot(nz);
        if (tid == 0) s_nz_cnt[buf] = __popc(mask);
        if (nz) {
          const uint32_t lower = (1u << tid) - 1u;
          const int pos = __popc(mask & lower);
          s_k[buf][pos] = static_cast<uint8_t>(tid);
          s_x[buf][0][pos] = load_bf16(raw0);
          if (cur_len > 1) s_x[buf][1][pos] = load_bf16(raw1);
          if (cur_len > 2) s_x[buf][2][pos] = load_bf16(raw2);
          if (cur_len > 3) s_x[buf][3][pos] = load_bf16(raw3);
        }
      }
      ts_barrier();

      const int nz_cnt = s_nz_cnt[buf];
      if (nz_cnt == 0 || !valid_d) continue;

      const uint8_t* sc_ptr = w2_col_scale_u8 + e_sc_base + static_cast<size_t>(g) * static_cast<size_t>(latent_dim);
      uint32_t sc_lo, sc_hi;
      if (sc_aligned8) {
        const uint2 sc8 = *reinterpret_cast<const uint2*>(sc_ptr);
        sc_lo = sc8.x;
        sc_hi = sc8.y;
      } else {
        sc_lo = static_cast<uint32_t>(sc_ptr[0]) | (static_cast<uint32_t>(sc_ptr[1]) << 8) |
                (static_cast<uint32_t>(sc_ptr[2]) << 16) | (static_cast<uint32_t>(sc_ptr[3]) << 24);
        sc_hi = static_cast<uint32_t>(sc_ptr[4]) | (static_cast<uint32_t>(sc_ptr[5]) << 8) |
                (static_cast<uint32_t>(sc_ptr[6]) << 16) | (static_cast<uint32_t>(sc_ptr[7]) << 24);
      }

      const uint8_t* w_base = w2_col_u8 + e_code_base + static_cast<size_t>(g * 32) * col_row_bytes;
      float g_acc[4][8];
#pragma unroll
      for (int m = 0; m < 4; ++m) {
#pragma unroll
        for (int r = 0; r < 8; ++r) g_acc[m][r] = 0.0f;
      }

      if (cur_len == 1) {
        for (int j = 0; j < nz_cnt; ++j) {
          const uint32_t k_off = static_cast<uint32_t>(s_k[buf][j]);
          const float x0 = s_x[buf][0][j];
          const uint8_t* wp = w_base + static_cast<size_t>(k_off) * col_row_bytes;
          const uint32_t pk = w_aligned4
                                  ? ld_global_streaming_u32(wp)
                                  : (static_cast<uint32_t>(wp[0]) | (static_cast<uint32_t>(wp[1]) << 8) |
                                     (static_cast<uint32_t>(wp[2]) << 16) | (static_cast<uint32_t>(wp[3]) << 24));
          fma_mxfp4_u32_scalar_raw(pk, x0, g_acc[0]);
        }
      } else if (cur_len == 2) {
        for (int j = 0; j < nz_cnt; ++j) {
          const uint32_t k_off = static_cast<uint32_t>(s_k[buf][j]);
          const float x0 = s_x[buf][0][j];
          const float x1 = s_x[buf][1][j];
          const uint8_t* wp = w_base + static_cast<size_t>(k_off) * col_row_bytes;
          const uint32_t pk = w_aligned4
                                  ? ld_global_streaming_u32(wp)
                                  : (static_cast<uint32_t>(wp[0]) | (static_cast<uint32_t>(wp[1]) << 8) |
                                     (static_cast<uint32_t>(wp[2]) << 16) | (static_cast<uint32_t>(wp[3]) << 24));
          float w[8];
          unpack_mxfp4_u32_f32_raw(pk, w);
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            g_acc[0][r] = fmaf(x0, w[r], g_acc[0][r]);
            g_acc[1][r] = fmaf(x1, w[r], g_acc[1][r]);
          }
        }
      } else if (cur_len == 3) {
        for (int j = 0; j < nz_cnt; ++j) {
          const uint32_t k_off = static_cast<uint32_t>(s_k[buf][j]);
          const float x0 = s_x[buf][0][j];
          const float x1 = s_x[buf][1][j];
          const float x2 = s_x[buf][2][j];
          const uint8_t* wp = w_base + static_cast<size_t>(k_off) * col_row_bytes;
          const uint32_t pk = w_aligned4
                                  ? ld_global_streaming_u32(wp)
                                  : (static_cast<uint32_t>(wp[0]) | (static_cast<uint32_t>(wp[1]) << 8) |
                                     (static_cast<uint32_t>(wp[2]) << 16) | (static_cast<uint32_t>(wp[3]) << 24));
          float w[8];
          unpack_mxfp4_u32_f32_raw(pk, w);
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            g_acc[0][r] = fmaf(x0, w[r], g_acc[0][r]);
            g_acc[1][r] = fmaf(x1, w[r], g_acc[1][r]);
            g_acc[2][r] = fmaf(x2, w[r], g_acc[2][r]);
          }
        }
      } else {
        for (int j = 0; j < nz_cnt; ++j) {
          const uint32_t k_off = static_cast<uint32_t>(s_k[buf][j]);
          const float x0 = s_x[buf][0][j];
          const float x1 = s_x[buf][1][j];
          const float x2 = s_x[buf][2][j];
          const float x3 = s_x[buf][3][j];
          const uint8_t* wp = w_base + static_cast<size_t>(k_off) * col_row_bytes;
          const uint32_t pk = w_aligned4
                                  ? ld_global_streaming_u32(wp)
                                  : (static_cast<uint32_t>(wp[0]) | (static_cast<uint32_t>(wp[1]) << 8) |
                                     (static_cast<uint32_t>(wp[2]) << 16) | (static_cast<uint32_t>(wp[3]) << 24));
          float w[8];
          unpack_mxfp4_u32_f32_raw(pk, w);
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            g_acc[0][r] = fmaf(x0, w[r], g_acc[0][r]);
            g_acc[1][r] = fmaf(x1, w[r], g_acc[1][r]);
            g_acc[2][r] = fmaf(x2, w[r], g_acc[2][r]);
            g_acc[3][r] = fmaf(x3, w[r], g_acc[3][r]);
          }
        }
      }

#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const uint32_t sc_word = (r < 4) ? sc_lo : sc_hi;
        const float sf = ue8m0_scale_f(static_cast<uint8_t>((sc_word >> (8 * (r & 3))) & 0xffu));
#if TS_HAS_PTX_E2M1
        acc[0][r] = fmaf(g_acc[0][r], sf, acc[0][r]);
        if (cur_len > 1) acc[1][r] = fmaf(g_acc[1][r], sf, acc[1][r]);
        if (cur_len > 2) acc[2][r] = fmaf(g_acc[2][r], sf, acc[2][r]);
        if (cur_len > 3) acc[3][r] = fmaf(g_acc[3][r], sf, acc[3][r]);
#else
        if (sf <= 1e30f) {
          const float sf_s = sf * 16384.0f;
          acc[0][r] = fmaf(g_acc[0][r], sf_s, acc[0][r]);
          if (cur_len > 1) acc[1][r] = fmaf(g_acc[1][r], sf_s, acc[1][r]);
          if (cur_len > 2) acc[2][r] = fmaf(g_acc[2][r], sf_s, acc[2][r]);
          if (cur_len > 3) acc[3][r] = fmaf(g_acc[3][r], sf_s, acc[3][r]);
        } else {
          acc[0][r] += (g_acc[0][r] * 16384.0f) * sf;
          if (cur_len > 1) acc[1][r] += (g_acc[1][r] * 16384.0f) * sf;
          if (cur_len > 2) acc[2][r] += (g_acc[2][r] * 16384.0f) * sf;
          if (cur_len > 3) acc[3][r] += (g_acc[3][r] * 16384.0f) * sf;
        }
#endif
      }
    }

    if (valid_d) {
      auto flush_m = [&](int m_idx, const float a[8]) {
        const float rw = s_rw[m_idx];
        if (rw == 0.0f) return;
        float* dst = out_f32 + static_cast<size_t>(s_tok[m_idx]) * static_cast<size_t>(latent_dim) + d0;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          if (a[r] != 0.0f) {
            fast_atomic_add_f32(&dst[r], rw * a[r]);
          }
        }
      };
      flush_m(0, acc[0]);
      if (cur_len > 1) flush_m(1, acc[1]);
      if (cur_len > 2) flush_m(2, acc[2]);
      if (cur_len > 3) flush_m(3, acc[3]);
    }
    if (m_off + 4 < t_len) {
      ts_barrier();
    }
  }
}

// Non-atomic fallback for column-major MXFP4 W2 when scratch allocation is unavailable.
// Grid: (div_up(latent_dim, 768), tokens), Block: 96.
TS_GLOBAL void TS_LAUNCH_BOUNDS(96) mxfp4_moe_w2_reduce_colmajor_noatomic_kernel(
    const uint16_t* mid, const uint8_t* w2_col_u8, const uint8_t* w2_col_scale_u8, const int32_t* top_idx,
    const float* top_w, uint16_t* out_lat, int ldo, int tokens, int topk, int latent_dim, int expert_hidden) {
  const int t = static_cast<int>(ts_block_y());
  if (t >= tokens) return;
  const int tid = static_cast<int>(ts_thread_x());
  const int d0 = static_cast<int>(ts_block_x()) * 768 + tid * 8;
  const bool valid_d = (d0 < latent_dim);

  const int k_grp = expert_hidden >> 5;
  const size_t col_row_bytes = static_cast<size_t>(latent_dim >> 1);
  const bool w_aligned4 = ((reinterpret_cast<uintptr_t>(w2_col_u8) & 3u) == 0u);
  const bool sc_aligned8 = ((reinterpret_cast<uintptr_t>(w2_col_scale_u8) & 7u) == 0u);

  TS_SHARED uint8_t s_k[2][32];
  TS_SHARED float s_x[2][32];
  TS_SHARED int s_nz_cnt[2];

  float total[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  int step = 0;
  for (int s = 0; s < topk; ++s) {
    const int tk = t * topk + s;
    const int32_t expert = top_idx[tk];
    const float rw = top_w[tk];
    if (expert < 0 || rw == 0.0f) continue;

    const size_t e_code_base =
        static_cast<size_t>(expert) * static_cast<size_t>(expert_hidden) * col_row_bytes + static_cast<size_t>(d0 >> 1);
    const size_t e_sc_base =
        static_cast<size_t>(expert) * static_cast<size_t>(k_grp) * static_cast<size_t>(latent_dim) +
        static_cast<size_t>(d0);
    const uint16_t* mid_row = mid + static_cast<size_t>(tk) * static_cast<size_t>(expert_hidden);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int g = 0; g < k_grp; ++g, ++step) {
      const int buf = step & 1;
      if (tid < 32) {
        const uint16_t raw = mid_row[g * 32 + tid];
        const bool nz = (raw & 0x7fffu) != 0u;
        const uint32_t mask = ts_ballot(nz);
        if (tid == 0) s_nz_cnt[buf] = __popc(mask);
        if (nz) {
          const uint32_t lower = (1u << tid) - 1u;
          const int pos = __popc(mask & lower);
          s_k[buf][pos] = static_cast<uint8_t>(tid);
          s_x[buf][pos] = load_bf16(raw);
        }
      }
      ts_barrier();

      const int nz_cnt = s_nz_cnt[buf];
      if (nz_cnt == 0 || !valid_d) continue;

      const uint8_t* sc_ptr = w2_col_scale_u8 + e_sc_base + static_cast<size_t>(g) * static_cast<size_t>(latent_dim);
      uint32_t sc_lo, sc_hi;
      if (sc_aligned8) {
        const uint2 sc8 = *reinterpret_cast<const uint2*>(sc_ptr);
        sc_lo = sc8.x;
        sc_hi = sc8.y;
      } else {
        sc_lo = static_cast<uint32_t>(sc_ptr[0]) | (static_cast<uint32_t>(sc_ptr[1]) << 8) |
                (static_cast<uint32_t>(sc_ptr[2]) << 16) | (static_cast<uint32_t>(sc_ptr[3]) << 24);
        sc_hi = static_cast<uint32_t>(sc_ptr[4]) | (static_cast<uint32_t>(sc_ptr[5]) << 8) |
                (static_cast<uint32_t>(sc_ptr[6]) << 16) | (static_cast<uint32_t>(sc_ptr[7]) << 24);
      }

      const uint8_t* w_base = w2_col_u8 + e_code_base + static_cast<size_t>(g * 32) * col_row_bytes;
      float g_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      for (int j = 0; j < nz_cnt; ++j) {
        const uint32_t k_off = static_cast<uint32_t>(s_k[buf][j]);
        const float xv = s_x[buf][j];
        const uint8_t* wp = w_base + static_cast<size_t>(k_off) * col_row_bytes;
        const uint32_t pk = w_aligned4
                                ? ld_global_streaming_u32(wp)
                                : (static_cast<uint32_t>(wp[0]) | (static_cast<uint32_t>(wp[1]) << 8) |
                                   (static_cast<uint32_t>(wp[2]) << 16) | (static_cast<uint32_t>(wp[3]) << 24));
        fma_mxfp4_u32_scalar_raw(pk, xv, g_acc);
      }

#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const uint32_t sc_word = (r < 4) ? sc_lo : sc_hi;
        const float sf = ue8m0_scale_f(static_cast<uint8_t>((sc_word >> (8 * (r & 3))) & 0xffu));
#if TS_HAS_PTX_E2M1
        acc[r] = fmaf(g_acc[r], sf, acc[r]);
#else
        acc[r] += (sf <= 1e30f) ? (g_acc[r] * (sf * 16384.0f)) : ((g_acc[r] * 16384.0f) * sf);
#endif
      }
    }

#pragma unroll
    for (int r = 0; r < 8; ++r) total[r] = fmaf(rw, acc[r], total[r]);
  }

  if (valid_d) {
    uint16_t* o_row = out_lat + static_cast<size_t>(t) * static_cast<size_t>(ldo) + d0;
#pragma unroll
    for (int r = 0; r < 8; ++r) o_row[r] = static_cast<uint16_t>(dev::to_bf16(total[r]));
  }
}

// ---- 4b. Prefill (tokens >= 32) Expert-Grouped Tiled MXFP4 MoE GEMM ----
// Groups (token, slot) assignments by expert_id on GPU (zero host sync), then runs a
// BM=64, BN=64, BK=64 tiled MXFP4 GEMM so each expert weight tile is loaded once from
// HBM and reused across up to 64 tokens routed to that expert.

constexpr int kGroupedMaxExperts = 4096;
constexpr int kGroupedBM = 64;

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) mxfp4_group_hist_kernel(const int32_t* top_idx, int total_tk, int32_t* counts) {
  for (int tk = static_cast<int>(ts_global_x()); tk < total_tk; tk += static_cast<int>(ts_grid_stride_x())) {
    const int32_t e = top_idx[tk];
    if (static_cast<uint32_t>(e) < static_cast<uint32_t>(kGroupedMaxExperts)) {
      atomicAdd(&counts[e], 1);
    }
  }
}

// Single-block (256 threads) scan over kGroupedMaxExperts = 4096 (16 experts per thread).
// Builds cursors and BM={32,64} tile descriptors, and resets counts to 0 for the next call.
template <int kBM>
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) mxfp4_group_build_tiles_kernel(int32_t* counts, int32_t* cursors,
                                                                    int32_t* tile_expert, int32_t* tile_start,
                                                                    int32_t* tile_len, int32_t* d_total_tiles,
                                                                    int max_tiles) {
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;
  constexpr int kPerThread = kGroupedMaxExperts / 256;  // 16

  int32_t local_cnt[kPerThread];
  int32_t tok_sum = 0;
  int32_t tile_sum = 0;
#pragma unroll
  for (int i = 0; i < kPerThread; ++i) {
    const int e = tid * kPerThread + i;
    const int32_t c = counts[e];
    local_cnt[i] = c;
    counts[e] = 0;  // self-reset for next call
    tok_sum += c;
    tile_sum += (c > 0) ? ((c + kBM - 1) / kBM) : 0;
  }

  // Exclusive warp scan for tok_sum and tile_sum.
  int32_t tok_inc = tok_sum;
  int32_t tile_inc = tile_sum;
#pragma unroll
  for (unsigned d = 1; d < TS_WARP_SIZE; d <<= 1) {
    const int32_t lt = ts_shfl_up(tok_inc, d);
    const int32_t lm = ts_shfl_up(tile_inc, d);
    if (static_cast<unsigned>(lane) >= d) {
      tok_inc += lt;
      tile_inc += lm;
    }
  }

  TS_SHARED int32_t warp_tok[256 / TS_WARP_SIZE];
  TS_SHARED int32_t warp_tile[256 / TS_WARP_SIZE];
  if (lane == TS_WARP_SIZE - 1) {
    warp_tok[warp] = tok_inc;
    warp_tile[warp] = tile_inc;
  }
  ts_barrier();

  if (tid == 0) {
    int32_t rt = 0;
    int32_t rm = 0;
    for (int w = 0; w < 256 / TS_WARP_SIZE; ++w) {
      const int32_t wt = warp_tok[w];
      const int32_t wm = warp_tile[w];
      warp_tok[w] = rt;
      warp_tile[w] = rm;
      rt += wt;
      rm += wm;
    }
    d_total_tiles[0] = (rm < max_tiles) ? rm : max_tiles;
  }
  ts_barrier();

  int32_t tok_base = warp_tok[warp] + (tok_inc - tok_sum);
  int32_t tile_base = warp_tile[warp] + (tile_inc - tile_sum);

#pragma unroll
  for (int i = 0; i < kPerThread; ++i) {
    const int e = tid * kPerThread + i;
    const int32_t c = local_cnt[i];
    cursors[e] = tok_base;
    if (c > 0) {
      const int32_t nt = (c + kBM - 1) / kBM;
      for (int32_t ti = 0; ti < nt; ++ti) {
        const int32_t idx = tile_base + ti;
        if (idx < max_tiles) {
          tile_expert[idx] = e;
          tile_start[idx] = tok_base + ti * kBM;
          const int32_t rem = c - ti * kBM;
          tile_len[idx] = (rem < kBM) ? rem : kBM;
        }
      }
      tile_base += nt;
    }
    tok_base += c;
  }
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) mxfp4_group_scatter_kernel(const int32_t* top_idx, int total_tk, int32_t* cursors,
                                                                int32_t* sorted_tk) {
  for (int tk = static_cast<int>(ts_global_x()); tk < total_tk; tk += static_cast<int>(ts_grid_stride_x())) {
    const int32_t e = top_idx[tk];
    if (static_cast<uint32_t>(e) < static_cast<uint32_t>(kGroupedMaxExperts)) {
      const int32_t pos = atomicAdd(&cursors[e], 1);
      sorted_tk[pos] = tk;
    }
  }
}

// Fast exact packed FP32x2 -> BF16x2 conversion for E2M1 * UE8M0 (0 low mantissa bits).
TS_DEVICE uint32_t pack_f32x2_to_bf16x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return ts_bit_cast<uint32_t>(v);
#elif defined(__HIP_DEVICE_COMPILE__)
  return __builtin_amdgcn_perm(__float_as_uint(b), __float_as_uint(a), 0x07060302u);
#else
  return dev::to_bf16(a) | (dev::to_bf16(b) << 16);
#endif
}

TS_DEVICE ts_u32x4 dequant_mxfp4_u32_to_bf16x8_sc14(uint32_t packed, float sc14) {
  const uint32_t p0 = e2m1_pair_f16(packed, 0);
  const uint32_t p1 = e2m1_pair_f16(packed, 1);
  const uint32_t p2 = e2m1_pair_f16(packed, 2);
  const uint32_t p3 = e2m1_pair_f16(packed, 3);
  return ts_u32x4{
      pack_f32x2_to_bf16x2(half_lo_f(p0) * sc14, half_hi_f(p0) * sc14),
      pack_f32x2_to_bf16x2(half_lo_f(p1) * sc14, half_hi_f(p1) * sc14),
      pack_f32x2_to_bf16x2(half_lo_f(p2) * sc14, half_hi_f(p2) * sc14),
      pack_f32x2_to_bf16x2(half_lo_f(p3) * sc14, half_hi_f(p3) * sc14),
  };
}

// Dequantize 8 MXFP4 nibbles (1 uint32_t) with UE8M0 scale into 8 packed BF16 values (4 uint32_t pairs).
TS_DEVICE ts_u32x4 dequant_mxfp4_u32_to_bf16x8(uint32_t packed, float sc) {
#if TS_HAS_PTX_E2M1
  uint32_t h0, h1, h2, h3;
  asm("{ .reg .b8 b0, b1, b2, b3;\n"
      "  mov.b32 {b0, b1, b2, b3}, %4;\n"
      "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
      "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
      "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
      "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
      : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
      : "r"(packed));
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
  const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
  const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
  return ts_u32x4{
      pack_f32x2_to_bf16x2(f0.x * sc, f0.y * sc),
      pack_f32x2_to_bf16x2(f1.x * sc, f1.y * sc),
      pack_f32x2_to_bf16x2(f2.x * sc, f2.y * sc),
      pack_f32x2_to_bf16x2(f3.x * sc, f3.y * sc),
  };
#else
  const uint32_t p0 = e2m1_pair_f16(packed, 0);
  const uint32_t p1 = e2m1_pair_f16(packed, 1);
  const uint32_t p2 = e2m1_pair_f16(packed, 2);
  const uint32_t p3 = e2m1_pair_f16(packed, 3);
  if (sc <= 1e30f) {
    const float sc14 = sc * 16384.0f;
    return ts_u32x4{
        pack_f32x2_to_bf16x2(half_lo_f(p0) * sc14, half_hi_f(p0) * sc14),
        pack_f32x2_to_bf16x2(half_lo_f(p1) * sc14, half_hi_f(p1) * sc14),
        pack_f32x2_to_bf16x2(half_lo_f(p2) * sc14, half_hi_f(p2) * sc14),
        pack_f32x2_to_bf16x2(half_lo_f(p3) * sc14, half_hi_f(p3) * sc14),
    };
  }
  return ts_u32x4{
      pack_f32x2_to_bf16x2((half_lo_f(p0) * 16384.0f) * sc, (half_hi_f(p0) * 16384.0f) * sc),
      pack_f32x2_to_bf16x2((half_lo_f(p1) * 16384.0f) * sc, (half_hi_f(p1) * 16384.0f) * sc),
      pack_f32x2_to_bf16x2((half_lo_f(p2) * 16384.0f) * sc, (half_hi_f(p2) * 16384.0f) * sc),
      pack_f32x2_to_bf16x2((half_lo_f(p3) * 16384.0f) * sc, (half_hi_f(p3) * 16384.0f) * sc),
  };
#endif
}

TS_DEVICE void load_bf16x8_to_reg(const uint16_t* xp, bool aligned16, bool aligned8, ts_u32x4& out0) {
  if (aligned16) {
    out0 = *reinterpret_cast<const ts_u32x4*>(xp);
  } else if (aligned8) {
    const ts_u32x2* xp2 = reinterpret_cast<const ts_u32x2*>(xp);
    const ts_u32x2 a = xp2[0];
    const ts_u32x2 b = xp2[1];
    out0 = ts_u32x4{a[0], a[1], b[0], b[1]};
  } else {
    uint32_t u[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      u[i] = static_cast<uint32_t>(xp[2 * i]) | (static_cast<uint32_t>(xp[2 * i + 1]) << 16);
    }
    out0 = ts_u32x4{u[0], u[1], u[2], u[3]};
  }
}

TS_DEVICE void load_bf16x16_to_reg(const uint16_t* xp, bool aligned16, bool aligned8, ts_u32x4& out0,
                                   ts_u32x4& out1) {
  if (aligned16) {
    const ts_u32x4* xp4 = reinterpret_cast<const ts_u32x4*>(xp);
    out0 = xp4[0];
    out1 = xp4[1];
  } else if (aligned8) {
    const ts_u32x2* xp2 = reinterpret_cast<const ts_u32x2*>(xp);
    const ts_u32x2 a = xp2[0];
    const ts_u32x2 b = xp2[1];
    const ts_u32x2 c = xp2[2];
    const ts_u32x2 d = xp2[3];
    out0 = ts_u32x4{a[0], a[1], b[0], b[1]};
    out1 = ts_u32x4{c[0], c[1], d[0], d[1]};
  } else {
    uint32_t u[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      u[i] = static_cast<uint32_t>(xp[2 * i]) | (static_cast<uint32_t>(xp[2 * i + 1]) << 16);
    }
    out0 = ts_u32x4{u[0], u[1], u[2], u[3]};
    out1 = ts_u32x4{u[4], u[5], u[6], u[7]};
  }
}

TS_DEVICE void prefetch_mxfp4_w16(const uint8_t* w_row_u8, const uint8_t* sc_row, int k0, int wc, bool valid_g,
                                  bool w_aligned16, ts_u32x4& p4, uint32_t& sc_bits) {
  const ts_u32x4 zero4 = {0u, 0u, 0u, 0u};
  p4 = zero4;
  sc_bits = 0u;
  const size_t g = static_cast<size_t>(k0 >> 5) + ((wc >= 2) ? 1u : 0u);
  if (w_aligned16) {
    if ((wc & 1) == 0 && valid_g) {
      p4 = reinterpret_cast<const ts_u32x4*>(w_row_u8)[g];
      sc_bits = sc_row[g];
    }
  } else if (valid_g) {
    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(w_row_u8);
    const size_t u_base = static_cast<size_t>(k0 >> 3) + static_cast<size_t>(wc << 1);
    p4[0] = w32[u_base];
    p4[1] = w32[u_base + 1];
    sc_bits = sc_row[g];
  }
}

TS_DEVICE void prefetch_mxfp4_w32(const uint8_t* w_row_u8, const uint8_t* sc_row, int k0, int wg, bool valid_g,
                                  bool w_aligned16, ts_u32x4& p4, uint32_t& sc_bits) {
  const ts_u32x4 zero4 = {0u, 0u, 0u, 0u};
  p4 = zero4;
  sc_bits = 0u;
  if (!valid_g) return;
  const size_t g = static_cast<size_t>(k0 >> 5) + static_cast<size_t>(wg);
  if (w_aligned16) {
    p4 = reinterpret_cast<const ts_u32x4*>(w_row_u8)[g];
  } else {
    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(w_row_u8);
    const size_t u_base = g << 2;
    p4[0] = w32[u_base];
    p4[1] = w32[u_base + 1];
    p4[2] = w32[u_base + 2];
    p4[3] = w32[u_base + 3];
  }
  sc_bits = sc_row[g];
}

// Grouped Tiled MXFP4 GEMM for W1 + clamped squared-ReLU using BF16 WMMA/MMA (CUDA sm_80+, AMD gfx11/gfx12).
// Tile: BM={32,64}, BN=64, BK=64 (2 MXFP4 scale groups). Block: 256 threads (8 warps in 2x4 grid).
// Grid: (div_up(expert_hidden, 64), tile_grid_y).
template <int kBM = kGroupedBM>
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) mxfp4_moe_w1_act_grouped_kernel(
    const uint16_t* x_lat, int ldx, const uint8_t* w1_u8, const uint8_t* w1_scale_u8, const int32_t* sorted_tk,
    const int32_t* tile_expert, const int32_t* tile_start, const int32_t* tile_len, const int32_t* d_total_tiles,
    uint16_t* mid, int topk, int expert_hidden, int latent_dim, float clamp) {
  constexpr int kStride = 72;  // 64 + 8 BF16 padding (16-byte aligned, bank-conflict-free)
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;
  const int wm = (warp >> 2) * (kBM / 2);  // 0 or 32 (BM=64), 0 or 16 (BM=32)
  const int wn = (warp & 3) * 16;          // 0, 16, 32, 48
  const int n_base = static_cast<int>(ts_block_x()) * 64;
  const int n_tiles = d_total_tiles[0];

  TS_SHARED int32_t s_tk[kBM];
  TS_SHARED int32_t s_tok[kBM];
  TS_SHARED __attribute__((aligned(16))) uint16_t s_x[kBM * kStride];
  TS_SHARED __attribute__((aligned(16))) uint16_t s_w[64 * kStride];

  const size_t k_grp = static_cast<size_t>(latent_dim >> 5);
  const size_t row_bytes = static_cast<size_t>(latent_dim >> 1);
  const bool w_aligned16 = ((reinterpret_cast<uintptr_t>(w1_u8) & 15u) == 0u) && ((row_bytes & 15u) == 0u);
  const bool x_aligned16 = ((reinterpret_cast<uintptr_t>(x_lat) & 15u) == 0u) && ((ldx & 7) == 0);
  const bool x_aligned8 = ((reinterpret_cast<uintptr_t>(x_lat) & 7u) == 0u) && ((ldx & 3) == 0);

  const int xm = (kBM == 32) ? (tid >> 3) : (tid >> 2);
  const int xc = (kBM == 32) ? (tid & 7) : (tid & 3);
  const int xk = (kBM == 32) ? (xc << 3) : (xc << 4);
  const int wr = tid >> 2;          // 0..63
  const int wc = tid & 3;           // 0..3 (16 MXFP4 elems per thread)
  const int pair_base = lane & ~1;  // even lane of {0,1} or {2,3} within warp

  const tile::float8 zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
  const ts_u32x4 zero4 = {0u, 0u, 0u, 0u};

  for (int tile_id = static_cast<int>(ts_block_y()); tile_id < n_tiles; tile_id += static_cast<int>(ts_grid_dim_y())) {
    const int32_t expert = tile_expert[tile_id];
    const int32_t t_start = tile_start[tile_id];
    const int32_t t_len = tile_len[tile_id];

    if (tid < t_len) {
      const int32_t tk = sorted_tk[t_start + tid];
      s_tk[tid] = tk;
      s_tok[tid] = tk / topk;
    }
    ts_barrier();

    const bool do_m0 = (wm < t_len);
    const bool do_m1 = (kBM == 64) && (wm + 16 < t_len);

    tile::float8 acc0 = zero8;
    tile::float8 acc1 = zero8;
    (void)acc1;
#if defined(TS_TILE_GFX11)
    tile::float8 total0 = zero8;
    tile::float8 total1 = zero8;
    (void)total1;
#endif

    const int n_load = n_base + wr;
    const bool valid_w = (n_load < expert_hidden);
    const size_t w_row_idx =
        static_cast<size_t>(expert) * static_cast<size_t>(expert_hidden) + static_cast<size_t>(n_load);
    const uint8_t* w_row_u8 = valid_w ? (w1_u8 + w_row_idx * row_bytes) : nullptr;
    const uint8_t* sc_row = valid_w ? (w1_scale_u8 + w_row_idx * k_grp) : nullptr;

    const uint16_t* x_row_base =
        (xm < t_len) ? (x_lat + static_cast<size_t>(s_tok[xm]) * static_cast<size_t>(ldx)) : nullptr;
    const bool is_hi = (wc >= 2);
    ts_u32x4 x_r0 = zero4;
    ts_u32x4 x_r1 = zero4;
    (void)x_r1;
    ts_u32x4 w_p4 = zero4;
    uint32_t w_sc_bits = 0u;
    if (latent_dim > 0) {
      if (x_row_base && xk < latent_dim) {
        if constexpr (kBM == 32) {
          load_bf16x8_to_reg(x_row_base + xk, x_aligned16, x_aligned8, x_r0);
        } else {
          load_bf16x16_to_reg(x_row_base + xk, x_aligned16, x_aligned8, x_r0, x_r1);
        }
      }
      const bool valid_g0 = valid_w && (!is_hi || (32 < latent_dim));
      prefetch_mxfp4_w16(w_row_u8, sc_row, 0, wc, valid_g0, w_aligned16, w_p4, w_sc_bits);
    }

    for (int k0 = 0; k0 < latent_dim; k0 += 64) {
      const bool has_hi32 = (k0 + 32 < latent_dim);
      const bool valid_g = valid_w && (!is_hi || has_hi32);

      // Store prefetched X tile [kBM, 64] BF16 -> s_x[xm * kStride + xk].
      ts_u32x4* xd4 = reinterpret_cast<ts_u32x4*>(s_x + xm * kStride + xk);
      xd4[0] = x_r0;
      if constexpr (kBM == 64) {
        xd4[1] = x_r1;
      }

      // Dequantize prefetched W tile [64, 64] MXFP4 -> BF16 in s_w[wr * kStride + (wc << 4)].
      ts_u32x4* wd = reinterpret_cast<ts_u32x4*>(s_w + wr * kStride + (wc << 4));
      if (w_aligned16) {
        const uint32_t s2 = ts_shfl(w_p4[2], pair_base);
        const uint32_t s3 = ts_shfl(w_p4[3], pair_base);
        const uint32_t sc_b = ts_shfl(w_sc_bits, pair_base);
        if (valid_g) {
          const uint32_t w_a = ((wc & 1) == 0) ? w_p4[0] : s2;
          const uint32_t w_b = ((wc & 1) == 0) ? w_p4[1] : s3;
          const float sc = ue8m0_scale_f(static_cast<uint8_t>(sc_b));
          wd[0] = dequant_mxfp4_u32_to_bf16x8(w_a, sc);
          wd[1] = dequant_mxfp4_u32_to_bf16x8(w_b, sc);
        } else {
          wd[0] = zero4;
          wd[1] = zero4;
        }
      } else if (valid_g) {
        const float sc = ue8m0_scale_f(static_cast<uint8_t>(w_sc_bits));
        wd[0] = dequant_mxfp4_u32_to_bf16x8(w_p4[0], sc);
        wd[1] = dequant_mxfp4_u32_to_bf16x8(w_p4[1], sc);
      } else {
        wd[0] = zero4;
        wd[1] = zero4;
      }
      ts_barrier();

      // Software register prefetch of next K-step before WMMA/MMA loop.
      const int k_next = k0 + 64;
      if (k_next < latent_dim) {
        if (x_row_base && (k_next + xk) < latent_dim) {
          if constexpr (kBM == 32) {
            load_bf16x8_to_reg(x_row_base + k_next + xk, x_aligned16, x_aligned8, x_r0);
          } else {
            load_bf16x16_to_reg(x_row_base + k_next + xk, x_aligned16, x_aligned8, x_r0, x_r1);
          }
        } else {
          x_r0 = zero4;
          if constexpr (kBM == 64) x_r1 = zero4;
        }
        const bool valid_gn = valid_w && (!is_hi || (k_next + 32 < latent_dim));
        prefetch_mxfp4_w16(w_row_u8, sc_row, k_next, wc, valid_gn, w_aligned16, w_p4, w_sc_bits);
      }

      if (do_m0) {
        if (has_hi32) {
#pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            const int kk = ks * 16;
            const tile::Operand b = tile::load_b_smem(s_w + wn * kStride + kk, kStride, lane);
            const tile::Operand a0 = tile::load_a_smem(s_x + wm * kStride + kk, kStride, lane);
            acc0 = tile::mul_add(a0, b, acc0);
            if constexpr (kBM == 64) {
              if (do_m1) {
                const tile::Operand a1 = tile::load_a_smem(s_x + (wm + 16) * kStride + kk, kStride, lane);
                acc1 = tile::mul_add(a1, b, acc1);
              }
            }
          }
        } else {
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            const int kk = ks * 16;
            const tile::Operand b = tile::load_b_smem(s_w + wn * kStride + kk, kStride, lane);
            const tile::Operand a0 = tile::load_a_smem(s_x + wm * kStride + kk, kStride, lane);
            acc0 = tile::mul_add(a0, b, acc0);
            if constexpr (kBM == 64) {
              if (do_m1) {
                const tile::Operand a1 = tile::load_a_smem(s_x + (wm + 16) * kStride + kk, kStride, lane);
                acc1 = tile::mul_add(a1, b, acc1);
              }
            }
          }
        }
        tile::pin(acc0);
        if constexpr (kBM == 64) {
          if (do_m1) tile::pin(acc1);
        }
#if defined(TS_TILE_GFX11)
        if (((k0 + 64) & 511) == 0) {
          total0 += acc0;
          acc0 = zero8;
          if constexpr (kBM == 64) {
            if (do_m1) {
              total1 += acc1;
              acc1 = zero8;
            }
          }
        }
#endif
      }
      ts_barrier();
    }

    if (do_m0) {
#if defined(TS_TILE_GFX11)
      total0 += acc0;
      const tile::float8 res0 = total0;
#else
      const tile::float8 res0 = acc0;
#endif
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int m = wm + tile::result_row(lane, e);
        const int n = n_base + wn + tile::result_col(lane, e);
        if (m < t_len && n < expert_hidden) {
          mid[static_cast<size_t>(s_tk[m]) * static_cast<size_t>(expert_hidden) + n] =
              static_cast<uint16_t>(dev::to_bf16(clamped_sq_relu_f(res0[e], clamp)));
        }
      }
      if constexpr (kBM == 64) {
        if (do_m1) {
#if defined(TS_TILE_GFX11)
          total1 += acc1;
          const tile::float8 res1 = total1;
#else
          const tile::float8 res1 = acc1;
#endif
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const int m = wm + 16 + tile::result_row(lane, e);
            const int n = n_base + wn + tile::result_col(lane, e);
            if (m < t_len && n < expert_hidden) {
              mid[static_cast<size_t>(s_tk[m]) * static_cast<size_t>(expert_hidden) + n] =
                  static_cast<uint16_t>(dev::to_bf16(clamped_sq_relu_f(res1[e], clamp)));
            }
          }
        }
      }
    }
    ts_barrier();
  }
}

// Grouped Tiled MXFP4 GEMM for W1 + clamped squared-ReLU with BN=128.
// BM=64: 8 warps in 2x4 grid (32x32 per warp, 2x2 MMA tiles). SMEM: 27.5 KB.
// BM=32: 8 warps in 1x8 grid (32x16 per warp, 2x1 MMA tiles, 100% warp utilization even for t_len <= 16). SMEM: 23 KB.
// Grid: (div_up(expert_hidden, 128), tile_grid_y).
template <int kBM = kGroupedBM>
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) mxfp4_moe_w1_act_grouped_bn128_kernel(
    const uint16_t* x_lat, int ldx, const uint8_t* w1_u8, const uint8_t* w1_scale_u8, const int32_t* sorted_tk,
    const int32_t* tile_expert, const int32_t* tile_start, const int32_t* tile_len, const int32_t* d_total_tiles,
    uint16_t* mid, int topk, int expert_hidden, int latent_dim, float clamp) {
  constexpr int kStride = 72;  // 64 + 8 BF16 padding (16-byte aligned, bank-conflict-free)
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;
  const int wm = (kBM == 32) ? 0 : ((warp >> 2) * 32);
  const int wn = (kBM == 32) ? (warp * 16) : ((warp & 3) * 32);
  const int n_base = static_cast<int>(ts_block_x()) * 128;
  const int n_tiles = d_total_tiles[0];

  TS_SHARED int32_t s_tk[kBM];
  TS_SHARED int32_t s_tok[kBM];
#if TS_NEMOCHONK_FP4_MMA
  TS_SHARED __attribute__((aligned(16))) uint32_t s_x_fp4[kBM][8];
  TS_SHARED uint32_t s_x_sc[kBM];
  TS_SHARED __attribute__((aligned(16))) uint32_t s_w_fp4[128][8];
  TS_SHARED uint32_t s_w_sc[128];
  (void)kStride;
#else
  TS_SHARED __attribute__((aligned(16))) uint16_t s_x[kBM * kStride];
  TS_SHARED __attribute__((aligned(16))) uint16_t s_w[128 * kStride];
#endif

  const size_t k_grp = static_cast<size_t>(latent_dim >> 5);
  const size_t row_bytes = static_cast<size_t>(latent_dim >> 1);
  const bool w_aligned16 = ((reinterpret_cast<uintptr_t>(w1_u8) & 15u) == 0u) && ((row_bytes & 15u) == 0u);
  const bool x_aligned16 = ((reinterpret_cast<uintptr_t>(x_lat) & 15u) == 0u) && ((ldx & 7) == 0);
  const bool x_aligned8 = ((reinterpret_cast<uintptr_t>(x_lat) & 7u) == 0u) && ((ldx & 3) == 0);

  const int xm = (kBM == 32) ? (tid >> 3) : (tid >> 2);
  const int xc = (kBM == 32) ? (tid & 7) : (tid & 3);
  const int xk = (kBM == 32) ? (xc << 3) : (xc << 4);
  const int wr = tid >> 1;  // 0..127
  const int wg = tid & 1;   // 0, 1 (1 exact 32-elem MXFP4 group per thread)

  const tile::float8 zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
  const ts_u32x4 zero4 = {0u, 0u, 0u, 0u};

  for (int tile_id = static_cast<int>(ts_block_y()); tile_id < n_tiles; tile_id += static_cast<int>(ts_grid_dim_y())) {
    const int32_t expert = tile_expert[tile_id];
    const int32_t t_start = tile_start[tile_id];
    const int32_t t_len = tile_len[tile_id];

    if (tid < t_len) {
      const int32_t tk = sorted_tk[t_start + tid];
      s_tk[tid] = tk;
      s_tok[tid] = tk / topk;
    }
    ts_barrier();

    const bool do_m0 = (wm < t_len);
    const bool do_m1 = (wm + 16 < t_len);

    tile::float8 acc00 = zero8;
    tile::float8 acc01 = zero8;
    tile::float8 acc10 = zero8;
    tile::float8 acc11 = zero8;
    (void)acc01;
    (void)acc11;

    const int n_load = n_base + wr;
    const bool valid_w = (n_load < expert_hidden);
    const size_t w_row_idx =
        static_cast<size_t>(expert) * static_cast<size_t>(expert_hidden) + static_cast<size_t>(n_load);
    const uint8_t* w_row_u8 = valid_w ? (w1_u8 + w_row_idx * row_bytes) : nullptr;
    const uint8_t* sc_row = valid_w ? (w1_scale_u8 + w_row_idx * k_grp) : nullptr;

    const uint16_t* x_row_base =
        (xm < t_len) ? (x_lat + static_cast<size_t>(s_tok[xm]) * static_cast<size_t>(ldx)) : nullptr;
    const bool is_hi = (wg == 1);
    ts_u32x4 x_r0 = zero4;
    ts_u32x4 x_r1 = zero4;
    (void)x_r1;
    ts_u32x4 w_p4 = zero4;
    uint32_t w_sc_bits = 0u;
    if (latent_dim > 0) {
      if (x_row_base && xk < latent_dim) {
        if constexpr (kBM == 32) {
          load_bf16x8_to_reg(x_row_base + xk, x_aligned16, x_aligned8, x_r0);
        } else {
          load_bf16x16_to_reg(x_row_base + xk, x_aligned16, x_aligned8, x_r0, x_r1);
        }
      }
      const bool valid_g0 = valid_w && (!is_hi || (32 < latent_dim));
      prefetch_mxfp4_w32(w_row_u8, sc_row, 0, wg, valid_g0, w_aligned16, w_p4, w_sc_bits);
    }

    for (int k0 = 0; k0 < latent_dim; k0 += 64) {
      const bool has_hi32 = (k0 + 32 < latent_dim);
      const bool valid_g = valid_w && (!is_hi || has_hi32);

#if TS_NEMOCHONK_FP4_MMA
      // Dynamically quantize prefetched X tile [kBM, 64] BF16 -> MXFP4 (E2M1 + UE8M0 block-32) in registers.
      if constexpr (kBM == 32) {
        float xf[8] = {
            __uint_as_float(x_r0[0] << 16),         __uint_as_float(x_r0[0] & 0xffff0000u),
            __uint_as_float(x_r0[1] << 16),         __uint_as_float(x_r0[1] & 0xffff0000u),
            __uint_as_float(x_r0[2] << 16),         __uint_as_float(x_r0[2] & 0xffff0000u),
            __uint_as_float(x_r0[3] << 16),         __uint_as_float(x_r0[3] & 0xffff0000u),
        };
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(xf[i]));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        const uint8_t sc_b = f32_amax_to_ue8m0(amax);
        const float inv_sc = (sc_b > 0u) ? __uint_as_float((254u - static_cast<uint32_t>(sc_b)) << 23) : 0.0f;
        s_x_fp4[xm][xc] = cvt_f32x8_to_e2m1x8(xf, inv_sc);
        const uint32_t sc_hi = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(sc_b), 4);
        if (xc == 0) {
          s_x_sc[xm] = static_cast<uint32_t>(sc_b) | (sc_hi << 8);
        }
      } else {
        float xf[16] = {
            __uint_as_float(x_r0[0] << 16),         __uint_as_float(x_r0[0] & 0xffff0000u),
            __uint_as_float(x_r0[1] << 16),         __uint_as_float(x_r0[1] & 0xffff0000u),
            __uint_as_float(x_r0[2] << 16),         __uint_as_float(x_r0[2] & 0xffff0000u),
            __uint_as_float(x_r0[3] << 16),         __uint_as_float(x_r0[3] & 0xffff0000u),
            __uint_as_float(x_r1[0] << 16),         __uint_as_float(x_r1[0] & 0xffff0000u),
            __uint_as_float(x_r1[1] << 16),         __uint_as_float(x_r1[1] & 0xffff0000u),
            __uint_as_float(x_r1[2] << 16),         __uint_as_float(x_r1[2] & 0xffff0000u),
            __uint_as_float(x_r1[3] << 16),         __uint_as_float(x_r1[3] & 0xffff0000u),
        };
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(xf[i]));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        const uint8_t sc_b = f32_amax_to_ue8m0(amax);
        const float inv_sc = (sc_b > 0u) ? __uint_as_float((254u - static_cast<uint32_t>(sc_b)) << 23) : 0.0f;
        s_x_fp4[xm][xc * 2 + 0] = cvt_f32x8_to_e2m1x8(&xf[0], inv_sc);
        s_x_fp4[xm][xc * 2 + 1] = cvt_f32x8_to_e2m1x8(&xf[8], inv_sc);
        const uint32_t sc_hi = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(sc_b), 2);
        if (xc == 0) {
          s_x_sc[xm] = static_cast<uint32_t>(sc_b) | (sc_hi << 8);
        }
      }

      // Store raw prefetched MXFP4 W tile [128, 64] directly into s_w_fp4[128][8] + s_w_sc[128].
      *reinterpret_cast<ts_u32x4*>(&s_w_fp4[wr][wg * 4]) = valid_g ? w_p4 : zero4;
      const uint32_t wsc_u8 = valid_g ? (w_sc_bits & 0xffu) : 0u;
      const uint32_t wsc_hi = __shfl_xor_sync(0xffffffffu, wsc_u8, 1);
      if (wg == 0) {
        s_w_sc[wr] = wsc_u8 | (wsc_hi << 8);
      }
      ts_barrier();
#else
      // Store prefetched X tile [kBM, 64] BF16 -> s_x[xm * kStride + xk].
      ts_u32x4* xd4 = reinterpret_cast<ts_u32x4*>(s_x + xm * kStride + xk);
      xd4[0] = x_r0;
      if constexpr (kBM == 64) {
        xd4[1] = x_r1;
      }

      // Dequantize prefetched W tile [128, 64] MXFP4 -> BF16 in s_w[wr * kStride + (wg << 5)].
      ts_u32x4* wd = reinterpret_cast<ts_u32x4*>(s_w + wr * kStride + (wg << 5));
      if (valid_g) {
        const float sc = ue8m0_scale_f(static_cast<uint8_t>(w_sc_bits));
        wd[0] = dequant_mxfp4_u32_to_bf16x8(w_p4[0], sc);
        wd[1] = dequant_mxfp4_u32_to_bf16x8(w_p4[1], sc);
        wd[2] = dequant_mxfp4_u32_to_bf16x8(w_p4[2], sc);
        wd[3] = dequant_mxfp4_u32_to_bf16x8(w_p4[3], sc);
      } else {
        wd[0] = zero4;
        wd[1] = zero4;
        wd[2] = zero4;
        wd[3] = zero4;
      }
      ts_barrier();
#endif

      // Software register prefetch of next K-step before WMMA/MMA loop.
      const int k_next = k0 + 64;
      if (k_next < latent_dim) {
        if (x_row_base && (k_next + xk) < latent_dim) {
          if constexpr (kBM == 32) {
            load_bf16x8_to_reg(x_row_base + k_next + xk, x_aligned16, x_aligned8, x_r0);
          } else {
            load_bf16x16_to_reg(x_row_base + k_next + xk, x_aligned16, x_aligned8, x_r0, x_r1);
          }
        } else {
          x_r0 = zero4;
          if constexpr (kBM == 64) x_r1 = zero4;
        }
        const bool valid_gn = valid_w && (!is_hi || (k_next + 32 < latent_dim));
        prefetch_mxfp4_w32(w_row_u8, sc_row, k_next, wg, valid_gn, w_aligned16, w_p4, w_sc_bits);
      }

      if (do_m0) {
#if TS_NEMOCHONK_FP4_MMA
        const int ld_r = lane & 15;
        const int ld_c = (lane >> 4) * 4;
        const int g_lane = lane >> 2;
        const int t4_lane = lane & 3;
        const int sfa_row_off = g_lane + ((t4_lane & 1) ? 8 : 0);

        uint32_t b0_lo0, b0_hi0, b0_lo1, b0_hi1;
        {
          const uint32_t b_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_w_fp4[wn + ld_r][ld_c]));
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(b0_lo0), "=r"(b0_hi0), "=r"(b0_lo1), "=r"(b0_hi1)
                       : "r"(b_addr));
        }
        const uint32_t sfb0_lo = s_w_sc[wn + g_lane];
        const uint32_t sfb0_hi = s_w_sc[wn + g_lane + 8];

        uint32_t a0_0, a0_1, a0_2, a0_3;
        {
          const uint32_t a_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_x_fp4[wm + ld_r][ld_c]));
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(a0_0), "=r"(a0_1), "=r"(a0_2), "=r"(a0_3)
                       : "r"(a_addr));
        }
        const uint32_t sfa0 = s_x_sc[wm + sfa_row_off];

        mxfp4_mma_m16n8k64(acc00[0], acc00[1], acc00[2], acc00[3], a0_0, a0_1, a0_2, a0_3, b0_lo0, b0_lo1, sfa0,
                           sfb0_lo);
        mxfp4_mma_m16n8k64(acc00[4], acc00[5], acc00[6], acc00[7], a0_0, a0_1, a0_2, a0_3, b0_hi0, b0_hi1, sfa0,
                           sfb0_hi);

        if constexpr (kBM == 64) {
          uint32_t b1_lo0, b1_hi0, b1_lo1, b1_hi1;
          {
            const uint32_t b_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_w_fp4[wn + 16 + ld_r][ld_c]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(b1_lo0), "=r"(b1_hi0), "=r"(b1_lo1), "=r"(b1_hi1)
                         : "r"(b_addr));
          }
          const uint32_t sfb1_lo = s_w_sc[wn + 16 + g_lane];
          const uint32_t sfb1_hi = s_w_sc[wn + 16 + g_lane + 8];
          mxfp4_mma_m16n8k64(acc01[0], acc01[1], acc01[2], acc01[3], a0_0, a0_1, a0_2, a0_3, b1_lo0, b1_lo1, sfa0,
                             sfb1_lo);
          mxfp4_mma_m16n8k64(acc01[4], acc01[5], acc01[6], acc01[7], a0_0, a0_1, a0_2, a0_3, b1_hi0, b1_hi1, sfa0,
                             sfb1_hi);
          if (do_m1) {
            uint32_t a1_0, a1_1, a1_2, a1_3;
            const uint32_t a_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_x_fp4[wm + 16 + ld_r][ld_c]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(a1_0), "=r"(a1_1), "=r"(a1_2), "=r"(a1_3)
                         : "r"(a_addr));
            const uint32_t sfa1 = s_x_sc[wm + 16 + sfa_row_off];
            mxfp4_mma_m16n8k64(acc10[0], acc10[1], acc10[2], acc10[3], a1_0, a1_1, a1_2, a1_3, b0_lo0, b0_lo1, sfa1,
                               sfb0_lo);
            mxfp4_mma_m16n8k64(acc10[4], acc10[5], acc10[6], acc10[7], a1_0, a1_1, a1_2, a1_3, b0_hi0, b0_hi1, sfa1,
                               sfb0_hi);
            mxfp4_mma_m16n8k64(acc11[0], acc11[1], acc11[2], acc11[3], a1_0, a1_1, a1_2, a1_3, b1_lo0, b1_lo1, sfa1,
                               sfb1_lo);
            mxfp4_mma_m16n8k64(acc11[4], acc11[5], acc11[6], acc11[7], a1_0, a1_1, a1_2, a1_3, b1_hi0, b1_hi1, sfa1,
                               sfb1_hi);
          }
        } else if (do_m1) {
          uint32_t a1_0, a1_1, a1_2, a1_3;
          const uint32_t a_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_x_fp4[wm + 16 + ld_r][ld_c]));
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(a1_0), "=r"(a1_1), "=r"(a1_2), "=r"(a1_3)
                       : "r"(a_addr));
          const uint32_t sfa1 = s_x_sc[wm + 16 + sfa_row_off];
          mxfp4_mma_m16n8k64(acc10[0], acc10[1], acc10[2], acc10[3], a1_0, a1_1, a1_2, a1_3, b0_lo0, b0_lo1, sfa1,
                             sfb0_lo);
          mxfp4_mma_m16n8k64(acc10[4], acc10[5], acc10[6], acc10[7], a1_0, a1_1, a1_2, a1_3, b0_hi0, b0_hi1, sfa1,
                             sfb0_hi);
        }
#else
        if (has_hi32) {
#pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            const int kk = ks * 16;
            const tile::Operand b0 = tile::load_b_smem(s_w + wn * kStride + kk, kStride, lane);
            const tile::Operand a0 = tile::load_a_smem(s_x + wm * kStride + kk, kStride, lane);
            acc00 = tile::mul_add(a0, b0, acc00);
            if constexpr (kBM == 64) {
              const tile::Operand b1 = tile::load_b_smem(s_w + (wn + 16) * kStride + kk, kStride, lane);
              acc01 = tile::mul_add(a0, b1, acc01);
              if (do_m1) {
                const tile::Operand a1 = tile::load_a_smem(s_x + (wm + 16) * kStride + kk, kStride, lane);
                acc10 = tile::mul_add(a1, b0, acc10);
                acc11 = tile::mul_add(a1, b1, acc11);
              }
            } else if (do_m1) {
              const tile::Operand a1 = tile::load_a_smem(s_x + (wm + 16) * kStride + kk, kStride, lane);
              acc10 = tile::mul_add(a1, b0, acc10);
            }
          }
        } else {
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            const int kk = ks * 16;
            const tile::Operand b0 = tile::load_b_smem(s_w + wn * kStride + kk, kStride, lane);
            const tile::Operand a0 = tile::load_a_smem(s_x + wm * kStride + kk, kStride, lane);
            acc00 = tile::mul_add(a0, b0, acc00);
            if constexpr (kBM == 64) {
              const tile::Operand b1 = tile::load_b_smem(s_w + (wn + 16) * kStride + kk, kStride, lane);
              acc01 = tile::mul_add(a0, b1, acc01);
              if (do_m1) {
                const tile::Operand a1 = tile::load_a_smem(s_x + (wm + 16) * kStride + kk, kStride, lane);
                acc10 = tile::mul_add(a1, b0, acc10);
                acc11 = tile::mul_add(a1, b1, acc11);
              }
            } else if (do_m1) {
              const tile::Operand a1 = tile::load_a_smem(s_x + (wm + 16) * kStride + kk, kStride, lane);
              acc10 = tile::mul_add(a1, b0, acc10);
            }
          }
        }
        tile::pin(acc00);
        if constexpr (kBM == 64) tile::pin(acc01);
        if (do_m1) {
          tile::pin(acc10);
          if constexpr (kBM == 64) tile::pin(acc11);
        }
#endif
      }
      ts_barrier();
    }

    if (do_m0) {
      const tile::float8 res00 = acc00;
      const tile::float8 res01 = acc01;
      (void)res01;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int m = wm + tile::result_row(lane, e);
        const int n0 = n_base + wn + tile::result_col(lane, e);
        if (m < t_len) {
          const size_t row_off = static_cast<size_t>(s_tk[m]) * static_cast<size_t>(expert_hidden);
          if (n0 < expert_hidden) {
            mid[row_off + n0] = static_cast<uint16_t>(dev::to_bf16(clamped_sq_relu_f(res00[e], clamp)));
          }
          if constexpr (kBM == 64) {
            const int n1 = n0 + 16;
            if (n1 < expert_hidden) {
              mid[row_off + n1] = static_cast<uint16_t>(dev::to_bf16(clamped_sq_relu_f(res01[e], clamp)));
            }
          }
        }
      }
      if (do_m1) {
        const tile::float8 res10 = acc10;
        const tile::float8 res11 = acc11;
        (void)res11;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int m = wm + 16 + tile::result_row(lane, e);
          const int n0 = n_base + wn + tile::result_col(lane, e);
          if (m < t_len) {
            const size_t row_off = static_cast<size_t>(s_tk[m]) * static_cast<size_t>(expert_hidden);
            if (n0 < expert_hidden) {
              mid[row_off + n0] = static_cast<uint16_t>(dev::to_bf16(clamped_sq_relu_f(res10[e], clamp)));
            }
            if constexpr (kBM == 64) {
              const int n1 = n0 + 16;
              if (n1 < expert_hidden) {
                mid[row_off + n1] = static_cast<uint16_t>(dev::to_bf16(clamped_sq_relu_f(res11[e], clamp)));
              }
            }
          }
        }
      }
    }
    ts_barrier();
  }
}

// Vectorized column-major MXFP4 W2 prefill tile prefetch and SMEM dequant/transpose helpers.
// Reads w2_col_u8[e, k, n/2] and w2_col_scale_u8[e, g, n] with 32-bit coalesced loads across each warp
// (4x u32 codes + 1x u32 scales per lane for BN=128; 2x u32 codes + 1x u16 scales for BN=64), transposes
// in registers via warp shuffles, and writes s_w[n_local * kStride + k_local] as 16B stores.
TS_DEVICE uint32_t load_u32_maybe_aligned(const uint8_t* p, bool aligned4) {
  if (aligned4) return *reinterpret_cast<const uint32_t*>(p);
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

TS_DEVICE void dequant_mxfp4_col_bytes8_to_smem(const uint8_t b[8], uint8_t sc0_u8, uint8_t sc1_u8,
                                                ts_u32x4* dst_even, ts_u32x4* dst_odd) {
  const float sc0 = ue8m0_scale_f(sc0_u8);
  const float sc1 = ue8m0_scale_f(sc1_u8);
#if !TS_HAS_PTX_E2M1
  const bool sc0_hi = (sc0 > 1e30f);
  const bool sc1_hi = (sc1 > 1e30f);
  const float sc0_m = sc0_hi ? sc0 : (sc0 * 16384.0f);
  const float sc1_m = sc1_hi ? sc1 : (sc1 * 16384.0f);
#endif
  float fev[8], fod[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
#if TS_HAS_PTX_E2M1
    uint32_t h;
    const uint32_t b32 = static_cast<uint32_t>(b[i]);
    asm("{ .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %1;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0; }\n"
        : "=r"(h)
        : "r"(b32));
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
    fev[i] = f.x * sc0;
    fod[i] = f.y * sc1;
#else
    const uint32_t p = e2m1_pair_f16(static_cast<uint32_t>(b[i]), 0);
    fev[i] = sc0_hi ? ((half_lo_f(p) * 16384.0f) * sc0) : (half_lo_f(p) * sc0_m);
    fod[i] = sc1_hi ? ((half_hi_f(p) * 16384.0f) * sc1) : (half_hi_f(p) * sc1_m);
#endif
  }
  *dst_even = ts_u32x4{
      pack_f32x2_to_bf16x2(fev[0], fev[1]),
      pack_f32x2_to_bf16x2(fev[2], fev[3]),
      pack_f32x2_to_bf16x2(fev[4], fev[5]),
      pack_f32x2_to_bf16x2(fev[6], fev[7]),
  };
  *dst_odd = ts_u32x4{
      pack_f32x2_to_bf16x2(fod[0], fod[1]),
      pack_f32x2_to_bf16x2(fod[2], fod[3]),
      pack_f32x2_to_bf16x2(fod[4], fod[5]),
      pack_f32x2_to_bf16x2(fod[6], fod[7]),
  };
}

template <int kBN>
TS_DEVICE void prefetch_mxfp4_w2_colmajor(const uint8_t* w2_col_u8, const uint8_t* w2_col_scale_u8,
                                          size_t col_e_code_base, size_t col_e_sc_base, int n_base, int k0,
                                          int w_k_off, int w_g_off, int lane, int latent_dim, int expert_hidden,
                                          bool w_aligned4, bool sc_aligned4, uint32_t w4[kBN / 32], uint32_t& sc_word) {
  const size_t col_row_bytes = static_cast<size_t>(latent_dim >> 1);
  const size_t g = static_cast<size_t>(k0 >> 5) + static_cast<size_t>(w_g_off);
  const bool valid_k = (k0 + w_k_off) < expert_hidden;
#pragma unroll
  for (int i = 0; i < kBN / 32; ++i) w4[i] = 0u;
  sc_word = 0u;
  if constexpr (kBN == 128) {
    const int lw = lane >> 1;  // 0..15 (each is 4 bytes = 8 N-cols)
    const int lk = lane & 1;   // 0..1 (2 k-rows in parallel)
    const int n_word_col = n_base + lw * 8;
    if (valid_k && n_word_col < latent_dim) {
      const uint8_t* wp = w2_col_u8 + col_e_code_base +
                          static_cast<size_t>(k0 + w_k_off + lk) * col_row_bytes +
                          static_cast<size_t>(n_word_col >> 1);
#pragma unroll
      for (int kr = 0; kr < 4; ++kr) {
        w4[kr] = load_u32_maybe_aligned(wp + static_cast<size_t>(kr * 2) * col_row_bytes, w_aligned4);
      }
    }
    const int n_sc = n_base + lane * 4;
    if (valid_k && n_sc < latent_dim) {
      const uint8_t* sp = w2_col_scale_u8 + col_e_sc_base + g * static_cast<size_t>(latent_dim) + n_sc;
      sc_word = load_u32_maybe_aligned(sp, sc_aligned4);
    }
  } else {
    const int lw = lane >> 2;  // 0..7 (each is 4 bytes = 8 N-cols)
    const int lk = lane & 3;   // 0..3 (4 k-rows in parallel)
    const int n_word_col = n_base + lw * 8;
    if (valid_k && n_word_col < latent_dim) {
      const uint8_t* wp = w2_col_u8 + col_e_code_base +
                          static_cast<size_t>(k0 + w_k_off + lk) * col_row_bytes +
                          static_cast<size_t>(n_word_col >> 1);
#pragma unroll
      for (int kr = 0; kr < 2; ++kr) {
        w4[kr] = load_u32_maybe_aligned(wp + static_cast<size_t>(kr * 4) * col_row_bytes, w_aligned4);
      }
    }
    const int n_sc = n_base + lane * 2;
    if (valid_k && n_sc < latent_dim) {
      const uint8_t* sp = w2_col_scale_u8 + col_e_sc_base + g * static_cast<size_t>(latent_dim) + n_sc;
      sc_word = static_cast<uint32_t>(sp[0]) | (static_cast<uint32_t>(sp[1]) << 8);
    }
  }
}

template <int kBN, int kStride>
TS_DEVICE void store_mxfp4_w2_colmajor_smem(uint16_t* s_w, int n_base, int k0, int w_k_off, int lane,
                                            int latent_dim, int expert_hidden, const uint32_t w4[kBN / 32],
                                            uint32_t sc_word) {
  const bool valid_k = (k0 + w_k_off) < expert_hidden;
  const ts_u32x4 zero4 = {0u, 0u, 0u, 0u};
  if constexpr (kBN == 128) {
    const int lk = lane & 1;
    const uint32_t keep0 = (lk == 0) ? ((w4[0] & 0xffffu) | (w4[1] << 16)) : ((w4[0] >> 16) | (w4[1] & 0xffff0000u));
    const uint32_t keep1 = (lk == 0) ? ((w4[2] & 0xffffu) | (w4[3] << 16)) : ((w4[2] >> 16) | (w4[3] & 0xffff0000u));
    const uint32_t send0 = (lk == 0) ? ((w4[0] >> 16) | (w4[1] & 0xffff0000u)) : ((w4[0] & 0xffffu) | (w4[1] << 16));
    const uint32_t send1 = (lk == 0) ? ((w4[2] >> 16) | (w4[3] & 0xffff0000u)) : ((w4[2] & 0xffffu) | (w4[3] << 16));
    const uint32_t recv0 = ts_shfl_xor(send0, 1);
    const uint32_t recv1 = ts_shfl_xor(send1, 1);
    const uint32_t ek0 = (lk == 0) ? keep0 : recv0;
    const uint32_t ek1 = (lk == 0) ? keep1 : recv1;
    const uint32_t ok0 = (lk == 0) ? recv0 : keep0;
    const uint32_t ok1 = (lk == 0) ? recv1 : keep1;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int n_pair_col = lane * 4 + p * 2;
      ts_u32x4* dst_even = reinterpret_cast<ts_u32x4*>(s_w + n_pair_col * kStride + w_k_off);
      ts_u32x4* dst_odd = reinterpret_cast<ts_u32x4*>(s_w + (n_pair_col + 1) * kStride + w_k_off);
      if (valid_k && (n_base + n_pair_col) < latent_dim) {
        const int sh = p * 8;
        const uint8_t b[8] = {
            static_cast<uint8_t>((ek0 >> sh) & 0xffu),
            static_cast<uint8_t>((ok0 >> sh) & 0xffu),
            static_cast<uint8_t>((ek0 >> (16 + sh)) & 0xffu),
            static_cast<uint8_t>((ok0 >> (16 + sh)) & 0xffu),
            static_cast<uint8_t>((ek1 >> sh) & 0xffu),
            static_cast<uint8_t>((ok1 >> sh) & 0xffu),
            static_cast<uint8_t>((ek1 >> (16 + sh)) & 0xffu),
            static_cast<uint8_t>((ok1 >> (16 + sh)) & 0xffu),
        };
        const uint8_t sc0_u8 = static_cast<uint8_t>((sc_word >> (16 * p)) & 0xffu);
        const uint8_t sc1_u8 = static_cast<uint8_t>((sc_word >> (16 * p + 8)) & 0xffu);
        dequant_mxfp4_col_bytes8_to_smem(b, sc0_u8, sc1_u8, dst_even, dst_odd);
      } else {
        *dst_even = zero4;
        *dst_odd = zero4;
      }
    }
  } else {
    const int lk = lane & 3;
    const int base_lane = lane & ~3;
    const int sh = lk * 8;
    uint8_t b[8];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const uint32_t v0 = ts_shfl(w4[0], base_lane + t);
      const uint32_t v1 = ts_shfl(w4[1], base_lane + t);
      b[t] = static_cast<uint8_t>((v0 >> sh) & 0xffu);
      b[4 + t] = static_cast<uint8_t>((v1 >> sh) & 0xffu);
    }
    const int n_pair_col = lane * 2;
    ts_u32x4* dst_even = reinterpret_cast<ts_u32x4*>(s_w + n_pair_col * kStride + w_k_off);
    ts_u32x4* dst_odd = reinterpret_cast<ts_u32x4*>(s_w + (n_pair_col + 1) * kStride + w_k_off);
    if (valid_k && (n_base + n_pair_col) < latent_dim) {
      const uint8_t sc0_u8 = static_cast<uint8_t>(sc_word & 0xffu);
      const uint8_t sc1_u8 = static_cast<uint8_t>((sc_word >> 8) & 0xffu);
      dequant_mxfp4_col_bytes8_to_smem(b, sc0_u8, sc1_u8, dst_even, dst_odd);
    } else {
      *dst_even = zero4;
      *dst_odd = zero4;
    }
  }
}

// Single-argument config codes for W2 grouped kernels (avoids commas inside TS_LAUNCH macro arguments).
constexpr int kW2RowBM32 = 32;
constexpr int kW2RowBM64 = 64;
constexpr int kW2ColBM32 = 33;
constexpr int kW2ColBM64 = 65;

// Grouped Tiled MXFP4 GEMM for W2 + weighted FP32 atomic accumulation using BF16 WMMA/MMA.
// Tile: BM={32,64}, BN=64, BK=64 (2 MXFP4 scale groups). Block: 256 threads (8 warps in 2x4 grid).
// Grid: (div_up(latent_dim, 64), tile_grid_y).
// Coalesced BN=64, BK=128 Grouped MXFP4 GEMM for W2:
// Halves K-loop barriers vs BK=64 and doubles N-grid parallelism for latent_dim=768 (gx=12).
// When partial_f32 != nullptr, writes per-tk rows directly without global atomics (followed by reduce_topk_f32_*).
// Grid: (div_up(latent_dim, 64), tile_grid_y), Block: 256 (8 warps in 2x4 grid).
template <int kBM>
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) mxfp4_moe_w2_grouped_bn64_bk128_kernel(
    const uint16_t* mid, const uint8_t* w2_u8, const uint8_t* w2_scale_u8, const float* top_w,
    const int32_t* sorted_tk, const int32_t* tile_expert, const int32_t* tile_start, const int32_t* tile_len,
    const int32_t* d_total_tiles, float* out_f32, float* partial_f32, int topk, int latent_dim, int expert_hidden) {
  constexpr int kStride = 136;  // 128 + 8 BF16 padding (16-byte aligned, bank-conflict-free)
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;
  const int wm = (warp >> 2) * (kBM / 2);  // 0 or 16 (BM=32), 0 or 32 (BM=64)
  const int wn = (warp & 3) * 16;          // 0, 16, 32, 48
  const int n_base = static_cast<int>(ts_block_x()) * 64;
  const int n_tiles = d_total_tiles[0];

  TS_SHARED int32_t s_tk[kBM];
  TS_SHARED int32_t s_tok[kBM];
  TS_SHARED float s_rw[kBM];
  TS_SHARED __attribute__((aligned(16))) uint16_t s_x[kBM * kStride];
  TS_SHARED __attribute__((aligned(16))) uint16_t s_w[64 * kStride];

  const size_t k_grp = static_cast<size_t>(expert_hidden >> 5);
  const size_t row_bytes = static_cast<size_t>(expert_hidden >> 1);
  const bool w_aligned16 = ((reinterpret_cast<uintptr_t>(w2_u8) & 15u) == 0u) && ((row_bytes & 15u) == 0u);
  const bool m_aligned16 = ((reinterpret_cast<uintptr_t>(mid) & 15u) == 0u) && ((expert_hidden & 7) == 0);
  const bool m_aligned8 = ((reinterpret_cast<uintptr_t>(mid) & 7u) == 0u) && ((expert_hidden & 3) == 0);

  const int xm = (kBM == 32) ? (tid >> 3) : (tid >> 2);
  const int xc = (kBM == 32) ? (tid & 7) : (tid & 3);
  const int xk = (kBM == 32) ? (xc << 4) : (xc << 5);
  const int wr = tid >> 2;  // 0..63 (row within BN=64)
  const int wg = tid & 3;   // 0..3  (4 consecutive 32-elem MXFP4 groups = 64 B contiguous per row)

  const tile::float8 zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
  const ts_u32x4 zero4 = {0u, 0u, 0u, 0u};

  for (int tile_id = static_cast<int>(ts_block_y()); tile_id < n_tiles; tile_id += static_cast<int>(ts_grid_dim_y())) {
    const int32_t expert = tile_expert[tile_id];
    const int32_t t_start = tile_start[tile_id];
    const int32_t t_len = tile_len[tile_id];

    if (tid < t_len) {
      const int32_t tk = sorted_tk[t_start + tid];
      s_tk[tid] = tk;
      s_tok[tid] = tk / topk;
      s_rw[tid] = top_w[tk];
    }
    ts_barrier();

    const bool do_m0 = (wm < t_len);
    const bool do_m1 = (kBM == 64) && (wm + 16 < t_len);

    tile::float8 acc0 = zero8;
    tile::float8 acc1 = zero8;
    (void)acc1;

    const int n_load = n_base + wr;
    const bool valid_w = (n_load < latent_dim);
    const size_t w_row_idx =
        static_cast<size_t>(expert) * static_cast<size_t>(latent_dim) + static_cast<size_t>(n_load);
    const uint8_t* w_row_u8 = valid_w ? (w2_u8 + w_row_idx * row_bytes) : nullptr;
    const uint8_t* sc_row = valid_w ? (w2_scale_u8 + w_row_idx * k_grp) : nullptr;
    const uint16_t* m_row_base =
        (xm < t_len) ? (mid + static_cast<size_t>(s_tk[xm]) * static_cast<size_t>(expert_hidden)) : nullptr;

    ts_u32x4 m_r0 = zero4, m_r1 = zero4, m_r2 = zero4, m_r3 = zero4;
    (void)m_r2;
    (void)m_r3;
    ts_u32x4 w_p4 = zero4;
    uint32_t w_sc_bits = 0u;

    if (expert_hidden > 0) {
      if (m_row_base) {
        load_bf16x16_to_reg(m_row_base + xk, m_aligned16, m_aligned8, m_r0, m_r1);
        if constexpr (kBM == 64) {
          load_bf16x16_to_reg(m_row_base + xk + 16, m_aligned16, m_aligned8, m_r2, m_r3);
        }
      }
      prefetch_mxfp4_w32(w_row_u8, sc_row, 0, wg, valid_w, w_aligned16, w_p4, w_sc_bits);
    }

    for (int k0 = 0; k0 < expert_hidden; k0 += 128) {
      ts_u32x4* xd4 = reinterpret_cast<ts_u32x4*>(s_x + xm * kStride + xk);
      xd4[0] = m_r0;
      xd4[1] = m_r1;
      if constexpr (kBM == 64) {
        xd4[2] = m_r2;
        xd4[3] = m_r3;
      }

      ts_u32x4* wd = reinterpret_cast<ts_u32x4*>(s_w + wr * kStride + (wg << 5));
      if (valid_w) {
        const float sc14 = ue8m0_scale14_f(static_cast<uint8_t>(w_sc_bits));
        wd[0] = dequant_mxfp4_u32_to_bf16x8_sc14(w_p4[0], sc14);
        wd[1] = dequant_mxfp4_u32_to_bf16x8_sc14(w_p4[1], sc14);
        wd[2] = dequant_mxfp4_u32_to_bf16x8_sc14(w_p4[2], sc14);
        wd[3] = dequant_mxfp4_u32_to_bf16x8_sc14(w_p4[3], sc14);
      } else {
        wd[0] = zero4;
        wd[1] = zero4;
        wd[2] = zero4;
        wd[3] = zero4;
      }
      ts_barrier();

      const int k_next = k0 + 128;
      if (k_next < expert_hidden) {
        if (m_row_base) {
          load_bf16x16_to_reg(m_row_base + k_next + xk, m_aligned16, m_aligned8, m_r0, m_r1);
          if constexpr (kBM == 64) {
            load_bf16x16_to_reg(m_row_base + k_next + xk + 16, m_aligned16, m_aligned8, m_r2, m_r3);
          }
        }
        prefetch_mxfp4_w32(w_row_u8, sc_row, k_next, wg, valid_w, w_aligned16, w_p4, w_sc_bits);
      }

      if (do_m0) {
#pragma unroll 2
        for (int ks = 0; ks < 8; ++ks) {
          const int kk = ks * 16;
          const tile::Operand b = tile::load_b_smem(s_w + wn * kStride + kk, kStride, lane);
          const tile::Operand a0 = tile::load_a_smem(s_x + wm * kStride + kk, kStride, lane);
          acc0 = tile::mul_add(a0, b, acc0);
          if constexpr (kBM == 64) {
            if (do_m1) {
              const tile::Operand a1 = tile::load_a_smem(s_x + (wm + 16) * kStride + kk, kStride, lane);
              acc1 = tile::mul_add(a1, b, acc1);
            }
          }
        }
        tile::pin(acc0);
        if constexpr (kBM == 64) {
          if (do_m1) tile::pin(acc1);
        }
      }
      ts_barrier();
    }

    if (do_m0) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int m = wm + tile::result_row(lane, e);
        const int n = n_base + wn + tile::result_col(lane, e);
        if (m < t_len && n < latent_dim) {
          const float rw = s_rw[m];
          if (partial_f32) {
            partial_f32[static_cast<size_t>(s_tk[m]) * static_cast<size_t>(latent_dim) + n] = rw * acc0[e];
          } else if (rw != 0.0f) {
            fast_atomic_add_f32(&out_f32[static_cast<size_t>(s_tok[m]) * static_cast<size_t>(latent_dim) + n],
                                rw * acc0[e]);
          }
        }
      }
      if constexpr (kBM == 64) {
        if (do_m1) {
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const int m = wm + 16 + tile::result_row(lane, e);
            const int n = n_base + wn + tile::result_col(lane, e);
            if (m < t_len && n < latent_dim) {
              const float rw = s_rw[m];
              if (partial_f32) {
                partial_f32[static_cast<size_t>(s_tk[m]) * static_cast<size_t>(latent_dim) + n] = rw * acc1[e];
              } else if (rw != 0.0f) {
                fast_atomic_add_f32(&out_f32[static_cast<size_t>(s_tok[m]) * static_cast<size_t>(latent_dim) + n],
                                    rw * acc1[e]);
              }
            }
          }
        }
      }
    }
    ts_barrier();
  }
}

template <int kCfg>
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) mxfp4_moe_w2_grouped_kernel(
    const uint16_t* mid, const uint8_t* w2_u8, const uint8_t* w2_scale_u8, const float* top_w,
    const int32_t* sorted_tk, const int32_t* tile_expert, const int32_t* tile_start, const int32_t* tile_len,
    const int32_t* d_total_tiles, float* out_f32, float* partial_f32, int topk, int latent_dim, int expert_hidden) {
  constexpr bool kColMajor = (kCfg & 1) != 0;
  constexpr int kBM = kCfg & ~1;
  constexpr int kStride = 72;  // 64 + 8 BF16 padding (16-byte aligned, bank-conflict-free)
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;
  const int wm = (warp >> 2) * (kBM / 2);  // 0 or 32 (BM=64), 0 or 16 (BM=32)
  const int wn = (warp & 3) * 16;          // 0, 16, 32, 48
  const int n_base = static_cast<int>(ts_block_x()) * 64;
  const int n_tiles = d_total_tiles[0];

  TS_SHARED int32_t s_tk[kBM];
  TS_SHARED int32_t s_tok[kBM];
  TS_SHARED float s_rw[kBM];
  TS_SHARED __attribute__((aligned(16))) uint16_t s_x[kBM * kStride];
  TS_SHARED __attribute__((aligned(16))) uint16_t s_w[64 * kStride];

  const size_t k_grp = static_cast<size_t>(expert_hidden >> 5);
  const size_t row_bytes = static_cast<size_t>(expert_hidden >> 1);
  const bool w_aligned16 = ((reinterpret_cast<uintptr_t>(w2_u8) & 15u) == 0u) && ((row_bytes & 15u) == 0u);
  const bool w_aligned4 = ((reinterpret_cast<uintptr_t>(w2_u8) & 3u) == 0u);
  const bool sc_aligned4 = ((reinterpret_cast<uintptr_t>(w2_scale_u8) & 3u) == 0u);
  const bool m_aligned16 = ((reinterpret_cast<uintptr_t>(mid) & 15u) == 0u) && ((expert_hidden & 7) == 0);
  const bool m_aligned8 = ((reinterpret_cast<uintptr_t>(mid) & 7u) == 0u) && ((expert_hidden & 3) == 0);

  const int xm = (kBM == 32) ? (tid >> 3) : (tid >> 2);
  const int xc = (kBM == 32) ? (tid & 7) : (tid & 3);
  const int xk = (kBM == 32) ? (xc << 3) : (xc << 4);
  const int wr = tid >> 2;
  const int wc = tid & 3;
  const int pair_base = lane & ~1;
  const int w_k_off = warp * 8;
  const int w_g_off = warp >> 2;
  (void)row_bytes;
  (void)w_aligned16;
  (void)w_aligned4;
  (void)sc_aligned4;
  (void)wr;
  (void)wc;
  (void)pair_base;
  (void)w_k_off;
  (void)w_g_off;

  const tile::float8 zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
  const ts_u32x4 zero4 = {0u, 0u, 0u, 0u};

  for (int tile_id = static_cast<int>(ts_block_y()); tile_id < n_tiles; tile_id += static_cast<int>(ts_grid_dim_y())) {
    const int32_t expert = tile_expert[tile_id];
    const int32_t t_start = tile_start[tile_id];
    const int32_t t_len = tile_len[tile_id];

    if (tid < t_len) {
      const int32_t tk = sorted_tk[t_start + tid];
      s_tk[tid] = tk;
      s_tok[tid] = tk / topk;
      s_rw[tid] = top_w[tk];
    }
    ts_barrier();

    const bool do_m0 = (wm < t_len);
    const bool do_m1 = (kBM == 64) && (wm + 16 < t_len);

    tile::float8 acc0 = zero8;
    tile::float8 acc1 = zero8;
    (void)acc1;
#if defined(TS_TILE_GFX11)
    tile::float8 total0 = zero8;
    tile::float8 total1 = zero8;
    (void)total1;
#endif

    const int n_load = n_base + wr;
    const bool valid_w = (n_load < latent_dim);
    const size_t w_row_idx =
        static_cast<size_t>(expert) * static_cast<size_t>(latent_dim) + static_cast<size_t>(n_load);
    const uint8_t* w_row_u8 = (!kColMajor && valid_w) ? (w2_u8 + w_row_idx * row_bytes) : nullptr;
    const uint8_t* sc_row = (!kColMajor && valid_w) ? (w2_scale_u8 + w_row_idx * k_grp) : nullptr;
    const size_t col_e_code_base =
        static_cast<size_t>(expert) * static_cast<size_t>(expert_hidden) * static_cast<size_t>(latent_dim >> 1);
    const size_t col_e_sc_base = static_cast<size_t>(expert) * k_grp * static_cast<size_t>(latent_dim);

    const uint16_t* m_row_base =
        (xm < t_len) ? (mid + static_cast<size_t>(s_tk[xm]) * static_cast<size_t>(expert_hidden)) : nullptr;
    const bool is_hi = (wc >= 2);
    ts_u32x4 m_r0 = zero4;
    ts_u32x4 m_r1 = zero4;
    (void)m_r1;
    ts_u32x4 w_p4 = zero4;
    uint32_t w_sc_bits = 0u;
    uint32_t w4_col[2] = {0u, 0u};
    uint32_t sc_col = 0u;
    (void)w_row_u8;
    (void)sc_row;
    (void)col_e_code_base;
    (void)col_e_sc_base;
    (void)is_hi;
    (void)w_p4;
    (void)w_sc_bits;
    (void)w4_col;
    (void)sc_col;
    if (expert_hidden > 0) {
      if (m_row_base && xk < expert_hidden) {
        if constexpr (kBM == 32) {
          load_bf16x8_to_reg(m_row_base + xk, m_aligned16, m_aligned8, m_r0);
        } else {
          load_bf16x16_to_reg(m_row_base + xk, m_aligned16, m_aligned8, m_r0, m_r1);
        }
      }
      if constexpr (kColMajor) {
        prefetch_mxfp4_w2_colmajor<64>(w2_u8, w2_scale_u8, col_e_code_base, col_e_sc_base, n_base, 0, w_k_off, w_g_off,
                                       lane, latent_dim, expert_hidden, w_aligned4, sc_aligned4, w4_col, sc_col);
      } else {
        const bool valid_g0 = valid_w && (!is_hi || (32 < expert_hidden));
        prefetch_mxfp4_w16(w_row_u8, sc_row, 0, wc, valid_g0, w_aligned16, w_p4, w_sc_bits);
      }
    }

    for (int k0 = 0; k0 < expert_hidden; k0 += 64) {
      const bool has_hi32 = (k0 + 32 < expert_hidden);

      ts_u32x4* xd4 = reinterpret_cast<ts_u32x4*>(s_x + xm * kStride + xk);
      xd4[0] = m_r0;
      if constexpr (kBM == 64) {
        xd4[1] = m_r1;
      }

      if constexpr (kColMajor) {
        store_mxfp4_w2_colmajor_smem<64, kStride>(s_w, n_base, k0, w_k_off, lane, latent_dim, expert_hidden, w4_col,
                                                  sc_col);
      } else {
        const bool valid_g = valid_w && (!is_hi || has_hi32);
        ts_u32x4* wd = reinterpret_cast<ts_u32x4*>(s_w + wr * kStride + (wc << 4));
        if (w_aligned16) {
          const uint32_t s2 = ts_shfl(w_p4[2], pair_base);
          const uint32_t s3 = ts_shfl(w_p4[3], pair_base);
          const uint32_t sc_b = ts_shfl(w_sc_bits, pair_base);
          if (valid_g) {
            const uint32_t w_a = ((wc & 1) == 0) ? w_p4[0] : s2;
            const uint32_t w_b = ((wc & 1) == 0) ? w_p4[1] : s3;
            const float sc = ue8m0_scale_f(static_cast<uint8_t>(sc_b));
            wd[0] = dequant_mxfp4_u32_to_bf16x8(w_a, sc);
            wd[1] = dequant_mxfp4_u32_to_bf16x8(w_b, sc);
          } else {
            wd[0] = zero4;
            wd[1] = zero4;
          }
        } else if (valid_g) {
          const float sc = ue8m0_scale_f(static_cast<uint8_t>(w_sc_bits));
          wd[0] = dequant_mxfp4_u32_to_bf16x8(w_p4[0], sc);
          wd[1] = dequant_mxfp4_u32_to_bf16x8(w_p4[1], sc);
        } else {
          wd[0] = zero4;
          wd[1] = zero4;
        }
      }
      ts_barrier();

      // Software register prefetch of next K-step before WMMA/MMA loop.
      const int k_next = k0 + 64;
      if (k_next < expert_hidden) {
        if (m_row_base && (k_next + xk) < expert_hidden) {
          if constexpr (kBM == 32) {
            load_bf16x8_to_reg(m_row_base + k_next + xk, m_aligned16, m_aligned8, m_r0);
          } else {
            load_bf16x16_to_reg(m_row_base + k_next + xk, m_aligned16, m_aligned8, m_r0, m_r1);
          }
        } else {
          m_r0 = zero4;
          if constexpr (kBM == 64) m_r1 = zero4;
        }
        if constexpr (kColMajor) {
          prefetch_mxfp4_w2_colmajor<64>(w2_u8, w2_scale_u8, col_e_code_base, col_e_sc_base, n_base, k_next, w_k_off,
                                         w_g_off, lane, latent_dim, expert_hidden, w_aligned4, sc_aligned4, w4_col,
                                         sc_col);
        } else {
          const bool valid_gn = valid_w && (!is_hi || (k_next + 32 < expert_hidden));
          prefetch_mxfp4_w16(w_row_u8, sc_row, k_next, wc, valid_gn, w_aligned16, w_p4, w_sc_bits);
        }
      }

      if (do_m0) {
        if (has_hi32) {
#pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            const int kk = ks * 16;
            const tile::Operand b = tile::load_b_smem(s_w + wn * kStride + kk, kStride, lane);
            const tile::Operand a0 = tile::load_a_smem(s_x + wm * kStride + kk, kStride, lane);
            acc0 = tile::mul_add(a0, b, acc0);
            if constexpr (kBM == 64) {
              if (do_m1) {
                const tile::Operand a1 = tile::load_a_smem(s_x + (wm + 16) * kStride + kk, kStride, lane);
                acc1 = tile::mul_add(a1, b, acc1);
              }
            }
          }
        } else {
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            const int kk = ks * 16;
            const tile::Operand b = tile::load_b_smem(s_w + wn * kStride + kk, kStride, lane);
            const tile::Operand a0 = tile::load_a_smem(s_x + wm * kStride + kk, kStride, lane);
            acc0 = tile::mul_add(a0, b, acc0);
            if constexpr (kBM == 64) {
              if (do_m1) {
                const tile::Operand a1 = tile::load_a_smem(s_x + (wm + 16) * kStride + kk, kStride, lane);
                acc1 = tile::mul_add(a1, b, acc1);
              }
            }
          }
        }
        tile::pin(acc0);
        if constexpr (kBM == 64) {
          if (do_m1) tile::pin(acc1);
        }
#if defined(TS_TILE_GFX11)
        if (((k0 + 64) & 511) == 0) {
          total0 += acc0;
          acc0 = zero8;
          if constexpr (kBM == 64) {
            if (do_m1) {
              total1 += acc1;
              acc1 = zero8;
            }
          }
        }
#endif
      }
      ts_barrier();
    }

    if (do_m0) {
#if defined(TS_TILE_GFX11)
      total0 += acc0;
      const tile::float8 res0 = total0;
#else
      const tile::float8 res0 = acc0;
#endif
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int m = wm + tile::result_row(lane, e);
        const int n = n_base + wn + tile::result_col(lane, e);
        if (m < t_len && n < latent_dim) {
          const float rw = s_rw[m];
          if (partial_f32) {
            partial_f32[static_cast<size_t>(s_tk[m]) * static_cast<size_t>(latent_dim) + n] = rw * res0[e];
          } else if (rw != 0.0f) {
            fast_atomic_add_f32(&out_f32[static_cast<size_t>(s_tok[m]) * static_cast<size_t>(latent_dim) + n],
                                rw * res0[e]);
          }
        }
      }
      if constexpr (kBM == 64) {
        if (do_m1) {
#if defined(TS_TILE_GFX11)
          total1 += acc1;
          const tile::float8 res1 = total1;
#else
          const tile::float8 res1 = acc1;
#endif
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const int m = wm + 16 + tile::result_row(lane, e);
            const int n = n_base + wn + tile::result_col(lane, e);
            if (m < t_len && n < latent_dim) {
              const float rw = s_rw[m];
              if (partial_f32) {
                partial_f32[static_cast<size_t>(s_tk[m]) * static_cast<size_t>(latent_dim) + n] = rw * res1[e];
              } else if (rw != 0.0f) {
                fast_atomic_add_f32(&out_f32[static_cast<size_t>(s_tok[m]) * static_cast<size_t>(latent_dim) + n],
                                    rw * res1[e]);
              }
            }
          }
        }
      }
    }
    ts_barrier();
  }
}

// Grouped Tiled MXFP4 GEMM for W2 + weighted FP32 accumulation (per-tk partial or atomic) with BN=128.
// BM=64: 8 warps in 2x4 grid (32x32 per warp, 2x2 MMA tiles). SMEM: 27.75 KB.
// BM=32: 8 warps in 1x8 grid (32x16 per warp, 2x1 MMA tiles, 100% warp utilization even for t_len <= 16). SMEM: 23.25 KB.
// Grid: (div_up(latent_dim, 128), tile_grid_y).
template <int kCfg>
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) mxfp4_moe_w2_grouped_bn128_kernel(
    const uint16_t* mid, const uint8_t* w2_u8, const uint8_t* w2_scale_u8, const float* top_w,
    const int32_t* sorted_tk, const int32_t* tile_expert, const int32_t* tile_start, const int32_t* tile_len,
    const int32_t* d_total_tiles, float* out_f32, float* partial_f32, int topk, int latent_dim, int expert_hidden) {
  constexpr bool kColMajor = (kCfg & 1) != 0;
  constexpr int kBM = kCfg & ~1;
  constexpr int kStride = 72;  // 64 + 8 BF16 padding (16-byte aligned, bank-conflict-free)
  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;
  const int wm = (kBM == 32) ? 0 : ((warp >> 2) * 32);
  const int wn = (kBM == 32) ? (warp * 16) : ((warp & 3) * 32);
  const int n_base = static_cast<int>(ts_block_x()) * 128;
  const int n_tiles = d_total_tiles[0];

  TS_SHARED int32_t s_tk[kBM];
  TS_SHARED int32_t s_tok[kBM];
  TS_SHARED float s_rw[kBM];
#if TS_NEMOCHONK_FP4_MMA
  TS_SHARED __attribute__((aligned(16))) uint32_t s_x_fp4[kBM][8];
  TS_SHARED uint32_t s_x_sc[kBM];
  TS_SHARED __attribute__((aligned(16))) uint32_t s_w_fp4[128][8];
  TS_SHARED uint32_t s_w_sc[128];
  TS_SHARED __attribute__((aligned(4))) uint8_t s_w_sc_col[2][128];
  (void)kStride;
#else
  TS_SHARED __attribute__((aligned(16))) uint16_t s_x[kBM * kStride];
  TS_SHARED __attribute__((aligned(16))) uint16_t s_w[128 * kStride];
#endif

  const size_t k_grp = static_cast<size_t>(expert_hidden >> 5);
  const size_t row_bytes = static_cast<size_t>(expert_hidden >> 1);
  const bool w_aligned16 = ((reinterpret_cast<uintptr_t>(w2_u8) & 15u) == 0u) && ((row_bytes & 15u) == 0u);
  const bool w_aligned4 = ((reinterpret_cast<uintptr_t>(w2_u8) & 3u) == 0u);
  const bool sc_aligned4 = ((reinterpret_cast<uintptr_t>(w2_scale_u8) & 3u) == 0u);
  const bool m_aligned16 = ((reinterpret_cast<uintptr_t>(mid) & 15u) == 0u) && ((expert_hidden & 7) == 0);
  const bool m_aligned8 = ((reinterpret_cast<uintptr_t>(mid) & 7u) == 0u) && ((expert_hidden & 3) == 0);

  const int xm = (kBM == 32) ? (tid >> 3) : (tid >> 2);
  const int xc = (kBM == 32) ? (tid & 7) : (tid & 3);
  const int xk = (kBM == 32) ? (xc << 3) : (xc << 4);
  const int wr = tid >> 1;  // 0..127
  const int wg = tid & 1;   // 0, 1 (1 exact 32-elem MXFP4 group per thread)
  const int w_k_off = warp * 8;
  const int w_g_off = warp >> 2;
  (void)row_bytes;
  (void)w_aligned16;
  (void)w_aligned4;
  (void)sc_aligned4;
  (void)wr;
  (void)wg;
  (void)w_k_off;
  (void)w_g_off;

  const tile::float8 zero8 = {0, 0, 0, 0, 0, 0, 0, 0};
  const ts_u32x4 zero4 = {0u, 0u, 0u, 0u};

  for (int tile_id = static_cast<int>(ts_block_y()); tile_id < n_tiles; tile_id += static_cast<int>(ts_grid_dim_y())) {
    const int32_t expert = tile_expert[tile_id];
    const int32_t t_start = tile_start[tile_id];
    const int32_t t_len = tile_len[tile_id];

    if (tid < t_len) {
      const int32_t tk = sorted_tk[t_start + tid];
      s_tk[tid] = tk;
      s_tok[tid] = tk / topk;
      s_rw[tid] = top_w[tk];
    }
    ts_barrier();

    const bool do_m0 = (wm < t_len);
    const bool do_m1 = (wm + 16 < t_len);

    tile::float8 acc00 = zero8;
    tile::float8 acc01 = zero8;
    tile::float8 acc10 = zero8;
    tile::float8 acc11 = zero8;
    (void)acc01;
    (void)acc11;
#if defined(TS_TILE_GFX11)
    tile::float8 total00 = zero8;
    tile::float8 total01 = zero8;
    tile::float8 total10 = zero8;
    tile::float8 total11 = zero8;
    (void)total01;
    (void)total11;
#endif

    const int n_load = n_base + wr;
    const bool valid_w = (n_load < latent_dim);
    const size_t w_row_idx =
        static_cast<size_t>(expert) * static_cast<size_t>(latent_dim) + static_cast<size_t>(n_load);
    const uint8_t* w_row_u8 = (!kColMajor && valid_w) ? (w2_u8 + w_row_idx * row_bytes) : nullptr;
    const uint8_t* sc_row = (!kColMajor && valid_w) ? (w2_scale_u8 + w_row_idx * k_grp) : nullptr;
    const size_t col_e_code_base =
        static_cast<size_t>(expert) * static_cast<size_t>(expert_hidden) * static_cast<size_t>(latent_dim >> 1);
    const size_t col_e_sc_base = static_cast<size_t>(expert) * k_grp * static_cast<size_t>(latent_dim);

    const uint16_t* m_row_base =
        (xm < t_len) ? (mid + static_cast<size_t>(s_tk[xm]) * static_cast<size_t>(expert_hidden)) : nullptr;
    const bool is_hi = (wg == 1);
    ts_u32x4 m_r0 = zero4;
    ts_u32x4 m_r1 = zero4;
    (void)m_r1;
    ts_u32x4 w_p4 = zero4;
    uint32_t w_sc_bits = 0u;
    uint32_t w4_col[4] = {0u, 0u, 0u, 0u};
    uint32_t sc_col = 0u;
    (void)w_row_u8;
    (void)sc_row;
    (void)col_e_code_base;
    (void)col_e_sc_base;
    (void)is_hi;
    (void)w_p4;
    (void)w_sc_bits;
    (void)w4_col;
    (void)sc_col;
    if (expert_hidden > 0) {
      if (m_row_base && xk < expert_hidden) {
        if constexpr (kBM == 32) {
          load_bf16x8_to_reg(m_row_base + xk, m_aligned16, m_aligned8, m_r0);
        } else {
          load_bf16x16_to_reg(m_row_base + xk, m_aligned16, m_aligned8, m_r0, m_r1);
        }
      }
      if constexpr (kColMajor) {
        prefetch_mxfp4_w2_colmajor<128>(w2_u8, w2_scale_u8, col_e_code_base, col_e_sc_base, n_base, 0, w_k_off, w_g_off,
                                        lane, latent_dim, expert_hidden, w_aligned4, sc_aligned4, w4_col, sc_col);
      } else {
        const bool valid_g0 = valid_w && (!is_hi || (32 < expert_hidden));
        prefetch_mxfp4_w32(w_row_u8, sc_row, 0, wg, valid_g0, w_aligned16, w_p4, w_sc_bits);
      }
    }

    for (int k0 = 0; k0 < expert_hidden; k0 += 64) {
      const bool has_hi32 = (k0 + 32 < expert_hidden);

#if TS_NEMOCHONK_FP4_MMA
      // Dynamically quantize prefetched mid tile [kBM, 64] BF16 -> MXFP4 (E2M1 + UE8M0 block-32) in registers.
      if constexpr (kBM == 32) {
        float mf[8] = {
            __uint_as_float(m_r0[0] << 16),         __uint_as_float(m_r0[0] & 0xffff0000u),
            __uint_as_float(m_r0[1] << 16),         __uint_as_float(m_r0[1] & 0xffff0000u),
            __uint_as_float(m_r0[2] << 16),         __uint_as_float(m_r0[2] & 0xffff0000u),
            __uint_as_float(m_r0[3] << 16),         __uint_as_float(m_r0[3] & 0xffff0000u),
        };
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(mf[i]));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        const uint8_t sc_b = f32_amax_to_ue8m0(amax);
        const float inv_sc = (sc_b > 0u) ? __uint_as_float((254u - static_cast<uint32_t>(sc_b)) << 23) : 0.0f;
        s_x_fp4[xm][xc] = cvt_f32x8_to_e2m1x8(mf, inv_sc);
        const uint32_t sc_hi = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(sc_b), 4);
        if (xc == 0) {
          s_x_sc[xm] = static_cast<uint32_t>(sc_b) | (sc_hi << 8);
        }
      } else {
        float mf[16] = {
            __uint_as_float(m_r0[0] << 16),         __uint_as_float(m_r0[0] & 0xffff0000u),
            __uint_as_float(m_r0[1] << 16),         __uint_as_float(m_r0[1] & 0xffff0000u),
            __uint_as_float(m_r0[2] << 16),         __uint_as_float(m_r0[2] & 0xffff0000u),
            __uint_as_float(m_r0[3] << 16),         __uint_as_float(m_r0[3] & 0xffff0000u),
            __uint_as_float(m_r1[0] << 16),         __uint_as_float(m_r1[0] & 0xffff0000u),
            __uint_as_float(m_r1[1] << 16),         __uint_as_float(m_r1[1] & 0xffff0000u),
            __uint_as_float(m_r1[2] << 16),         __uint_as_float(m_r1[2] & 0xffff0000u),
            __uint_as_float(m_r1[3] << 16),         __uint_as_float(m_r1[3] & 0xffff0000u),
        };
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(mf[i]));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        const uint8_t sc_b = f32_amax_to_ue8m0(amax);
        const float inv_sc = (sc_b > 0u) ? __uint_as_float((254u - static_cast<uint32_t>(sc_b)) << 23) : 0.0f;
        s_x_fp4[xm][xc * 2 + 0] = cvt_f32x8_to_e2m1x8(&mf[0], inv_sc);
        s_x_fp4[xm][xc * 2 + 1] = cvt_f32x8_to_e2m1x8(&mf[8], inv_sc);
        const uint32_t sc_hi = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(sc_b), 2);
        if (xc == 0) {
          s_x_sc[xm] = static_cast<uint32_t>(sc_b) | (sc_hi << 8);
        }
      }

      // Stage raw 4-bit MXFP4 W2 nibbles + UE8M0 scales into SMEM without BF16 dequantization.
      if constexpr (kColMajor) {
        const bool valid_k = (k0 + w_k_off) < expert_hidden;
        const int lk = lane & 1;
        const uint32_t keep0 = (lk == 0) ? ((w4_col[0] & 0xffffu) | (w4_col[1] << 16))
                                         : ((w4_col[0] >> 16) | (w4_col[1] & 0xffff0000u));
        const uint32_t keep1 = (lk == 0) ? ((w4_col[2] & 0xffffu) | (w4_col[3] << 16))
                                         : ((w4_col[2] >> 16) | (w4_col[3] & 0xffff0000u));
        const uint32_t send0 = (lk == 0) ? ((w4_col[0] >> 16) | (w4_col[1] & 0xffff0000u))
                                         : ((w4_col[0] & 0xffffu) | (w4_col[1] << 16));
        const uint32_t send1 = (lk == 0) ? ((w4_col[2] >> 16) | (w4_col[3] & 0xffff0000u))
                                         : ((w4_col[2] & 0xffffu) | (w4_col[3] << 16));
        const uint32_t recv0 = __shfl_xor_sync(0xffffffffu, send0, 1);
        const uint32_t recv1 = __shfl_xor_sync(0xffffffffu, send1, 1);
        const uint32_t ek0 = (lk == 0) ? keep0 : recv0;
        const uint32_t ek1 = (lk == 0) ? keep1 : recv1;
        const uint32_t ok0 = (lk == 0) ? recv0 : keep0;
        const uint32_t ok1 = (lk == 0) ? recv1 : keep1;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
          const int n_pair_col = lane * 4 + p * 2;
          if (valid_k && (n_base + n_pair_col) < latent_dim) {
            const int sh = p * 8;
            const uint8_t b0 = static_cast<uint8_t>((ek0 >> sh) & 0xffu);
            const uint8_t b1 = static_cast<uint8_t>((ok0 >> sh) & 0xffu);
            const uint8_t b2 = static_cast<uint8_t>((ek0 >> (16 + sh)) & 0xffu);
            const uint8_t b3 = static_cast<uint8_t>((ok0 >> (16 + sh)) & 0xffu);
            const uint8_t b4 = static_cast<uint8_t>((ek1 >> sh) & 0xffu);
            const uint8_t b5 = static_cast<uint8_t>((ok1 >> sh) & 0xffu);
            const uint8_t b6 = static_cast<uint8_t>((ek1 >> (16 + sh)) & 0xffu);
            const uint8_t b7 = static_cast<uint8_t>((ok1 >> (16 + sh)) & 0xffu);
            const uint32_t ev = (static_cast<uint32_t>(b0 & 0x0fu)) | (static_cast<uint32_t>(b1 & 0x0fu) << 4) |
                                (static_cast<uint32_t>(b2 & 0x0fu) << 8) | (static_cast<uint32_t>(b3 & 0x0fu) << 12) |
                                (static_cast<uint32_t>(b4 & 0x0fu) << 16) | (static_cast<uint32_t>(b5 & 0x0fu) << 20) |
                                (static_cast<uint32_t>(b6 & 0x0fu) << 24) | (static_cast<uint32_t>(b7 & 0x0fu) << 28);
            const uint32_t od = (static_cast<uint32_t>(b0 >> 4)) | (static_cast<uint32_t>(b1 >> 4) << 4) |
                                (static_cast<uint32_t>(b2 >> 4) << 8) | (static_cast<uint32_t>(b3 >> 4) << 12) |
                                (static_cast<uint32_t>(b4 >> 4) << 16) | (static_cast<uint32_t>(b5 >> 4) << 20) |
                                (static_cast<uint32_t>(b6 >> 4) << 24) | (static_cast<uint32_t>(b7 >> 4) << 28);
            s_w_fp4[n_pair_col][warp] = ev;
            s_w_fp4[n_pair_col + 1][warp] = od;
          } else {
            s_w_fp4[n_pair_col][warp] = 0u;
            s_w_fp4[n_pair_col + 1][warp] = 0u;
          }
        }
        if ((warp & 3) == 0) {
          const uint32_t sc_store = (valid_k && (n_base + lane * 4) < latent_dim) ? sc_col : 0u;
          *reinterpret_cast<uint32_t*>(&s_w_sc_col[w_g_off][lane * 4]) = sc_store;
        }
      } else {
        const bool valid_g = valid_w && (!is_hi || has_hi32);
        *reinterpret_cast<ts_u32x4*>(&s_w_fp4[wr][wg * 4]) = valid_g ? w_p4 : zero4;
        const uint32_t wsc_u8 = valid_g ? (w_sc_bits & 0xffu) : 0u;
        const uint32_t wsc_hi = __shfl_xor_sync(0xffffffffu, wsc_u8, 1);
        if (wg == 0) {
          s_w_sc[wr] = wsc_u8 | (wsc_hi << 8);
        }
      }
      ts_barrier();
#else
      ts_u32x4* xd4 = reinterpret_cast<ts_u32x4*>(s_x + xm * kStride + xk);
      xd4[0] = m_r0;
      if constexpr (kBM == 64) {
        xd4[1] = m_r1;
      }

      if constexpr (kColMajor) {
        store_mxfp4_w2_colmajor_smem<128, kStride>(s_w, n_base, k0, w_k_off, lane, latent_dim, expert_hidden, w4_col,
                                                   sc_col);
      } else {
        const bool valid_g = valid_w && (!is_hi || has_hi32);
        ts_u32x4* wd = reinterpret_cast<ts_u32x4*>(s_w + wr * kStride + (wg << 5));
        if (valid_g) {
          const float sc = ue8m0_scale_f(static_cast<uint8_t>(w_sc_bits));
          wd[0] = dequant_mxfp4_u32_to_bf16x8(w_p4[0], sc);
          wd[1] = dequant_mxfp4_u32_to_bf16x8(w_p4[1], sc);
          wd[2] = dequant_mxfp4_u32_to_bf16x8(w_p4[2], sc);
          wd[3] = dequant_mxfp4_u32_to_bf16x8(w_p4[3], sc);
        } else {
          wd[0] = zero4;
          wd[1] = zero4;
          wd[2] = zero4;
          wd[3] = zero4;
        }
      }
      ts_barrier();
#endif

      // Software register prefetch of next K-step before WMMA/MMA loop.
      const int k_next = k0 + 64;
      if (k_next < expert_hidden) {
        if (m_row_base && (k_next + xk) < expert_hidden) {
          if constexpr (kBM == 32) {
            load_bf16x8_to_reg(m_row_base + k_next + xk, m_aligned16, m_aligned8, m_r0);
          } else {
            load_bf16x16_to_reg(m_row_base + k_next + xk, m_aligned16, m_aligned8, m_r0, m_r1);
          }
        } else {
          m_r0 = zero4;
          if constexpr (kBM == 64) m_r1 = zero4;
        }
        if constexpr (kColMajor) {
          prefetch_mxfp4_w2_colmajor<128>(w2_u8, w2_scale_u8, col_e_code_base, col_e_sc_base, n_base, k_next, w_k_off,
                                          w_g_off, lane, latent_dim, expert_hidden, w_aligned4, sc_aligned4, w4_col,
                                          sc_col);
        } else {
          const bool valid_gn = valid_w && (!is_hi || (k_next + 32 < expert_hidden));
          prefetch_mxfp4_w32(w_row_u8, sc_row, k_next, wg, valid_gn, w_aligned16, w_p4, w_sc_bits);
        }
      }

      if (do_m0) {
#if TS_NEMOCHONK_FP4_MMA
        const int ld_r = lane & 15;
        const int ld_c = (lane >> 4) * 4;
        const int g_lane = lane >> 2;
        const int t4_lane = lane & 3;
        const int sfa_row_off = g_lane + ((t4_lane & 1) ? 8 : 0);
        auto load_sfb = [&](int n_idx) -> uint32_t {
          if constexpr (kColMajor) {
            return static_cast<uint32_t>(s_w_sc_col[0][n_idx]) |
                   (static_cast<uint32_t>(s_w_sc_col[1][n_idx]) << 8);
          } else {
            return s_w_sc[n_idx];
          }
        };

        uint32_t b0_lo0, b0_hi0, b0_lo1, b0_hi1;
        {
          const uint32_t b_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_w_fp4[wn + ld_r][ld_c]));
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(b0_lo0), "=r"(b0_hi0), "=r"(b0_lo1), "=r"(b0_hi1)
                       : "r"(b_addr));
        }
        const uint32_t sfb0_lo = load_sfb(wn + g_lane);
        const uint32_t sfb0_hi = load_sfb(wn + g_lane + 8);

        uint32_t a0_0, a0_1, a0_2, a0_3;
        {
          const uint32_t a_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_x_fp4[wm + ld_r][ld_c]));
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(a0_0), "=r"(a0_1), "=r"(a0_2), "=r"(a0_3)
                       : "r"(a_addr));
        }
        const uint32_t sfa0 = s_x_sc[wm + sfa_row_off];

        mxfp4_mma_m16n8k64(acc00[0], acc00[1], acc00[2], acc00[3], a0_0, a0_1, a0_2, a0_3, b0_lo0, b0_lo1, sfa0,
                           sfb0_lo);
        mxfp4_mma_m16n8k64(acc00[4], acc00[5], acc00[6], acc00[7], a0_0, a0_1, a0_2, a0_3, b0_hi0, b0_hi1, sfa0,
                           sfb0_hi);

        if constexpr (kBM == 64) {
          uint32_t b1_lo0, b1_hi0, b1_lo1, b1_hi1;
          {
            const uint32_t b_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_w_fp4[wn + 16 + ld_r][ld_c]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(b1_lo0), "=r"(b1_hi0), "=r"(b1_lo1), "=r"(b1_hi1)
                         : "r"(b_addr));
          }
          const uint32_t sfb1_lo = load_sfb(wn + 16 + g_lane);
          const uint32_t sfb1_hi = load_sfb(wn + 16 + g_lane + 8);
          mxfp4_mma_m16n8k64(acc01[0], acc01[1], acc01[2], acc01[3], a0_0, a0_1, a0_2, a0_3, b1_lo0, b1_lo1, sfa0,
                             sfb1_lo);
          mxfp4_mma_m16n8k64(acc01[4], acc01[5], acc01[6], acc01[7], a0_0, a0_1, a0_2, a0_3, b1_hi0, b1_hi1, sfa0,
                             sfb1_hi);
          if (do_m1) {
            uint32_t a1_0, a1_1, a1_2, a1_3;
            const uint32_t a_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_x_fp4[wm + 16 + ld_r][ld_c]));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(a1_0), "=r"(a1_1), "=r"(a1_2), "=r"(a1_3)
                         : "r"(a_addr));
            const uint32_t sfa1 = s_x_sc[wm + 16 + sfa_row_off];
            mxfp4_mma_m16n8k64(acc10[0], acc10[1], acc10[2], acc10[3], a1_0, a1_1, a1_2, a1_3, b0_lo0, b0_lo1, sfa1,
                               sfb0_lo);
            mxfp4_mma_m16n8k64(acc10[4], acc10[5], acc10[6], acc10[7], a1_0, a1_1, a1_2, a1_3, b0_hi0, b0_hi1, sfa1,
                               sfb0_hi);
            mxfp4_mma_m16n8k64(acc11[0], acc11[1], acc11[2], acc11[3], a1_0, a1_1, a1_2, a1_3, b1_lo0, b1_lo1, sfa1,
                               sfb1_lo);
            mxfp4_mma_m16n8k64(acc11[4], acc11[5], acc11[6], acc11[7], a1_0, a1_1, a1_2, a1_3, b1_hi0, b1_hi1, sfa1,
                               sfb1_hi);
          }
        } else if (do_m1) {
          uint32_t a1_0, a1_1, a1_2, a1_3;
          const uint32_t a_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_x_fp4[wm + 16 + ld_r][ld_c]));
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(a1_0), "=r"(a1_1), "=r"(a1_2), "=r"(a1_3)
                       : "r"(a_addr));
          const uint32_t sfa1 = s_x_sc[wm + 16 + sfa_row_off];
          mxfp4_mma_m16n8k64(acc10[0], acc10[1], acc10[2], acc10[3], a1_0, a1_1, a1_2, a1_3, b0_lo0, b0_lo1, sfa1,
                             sfb0_lo);
          mxfp4_mma_m16n8k64(acc10[4], acc10[5], acc10[6], acc10[7], a1_0, a1_1, a1_2, a1_3, b0_hi0, b0_hi1, sfa1,
                             sfb0_hi);
        }
#else
        if (has_hi32) {
#pragma unroll
          for (int ks = 0; ks < 4; ++ks) {
            const int kk = ks * 16;
            const tile::Operand b0 = tile::load_b_smem(s_w + wn * kStride + kk, kStride, lane);
            const tile::Operand a0 = tile::load_a_smem(s_x + wm * kStride + kk, kStride, lane);
            acc00 = tile::mul_add(a0, b0, acc00);
            if constexpr (kBM == 64) {
              const tile::Operand b1 = tile::load_b_smem(s_w + (wn + 16) * kStride + kk, kStride, lane);
              acc01 = tile::mul_add(a0, b1, acc01);
              if (do_m1) {
                const tile::Operand a1 = tile::load_a_smem(s_x + (wm + 16) * kStride + kk, kStride, lane);
                acc10 = tile::mul_add(a1, b0, acc10);
                acc11 = tile::mul_add(a1, b1, acc11);
              }
            } else if (do_m1) {
              const tile::Operand a1 = tile::load_a_smem(s_x + (wm + 16) * kStride + kk, kStride, lane);
              acc10 = tile::mul_add(a1, b0, acc10);
            }
          }
        } else {
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            const int kk = ks * 16;
            const tile::Operand b0 = tile::load_b_smem(s_w + wn * kStride + kk, kStride, lane);
            const tile::Operand a0 = tile::load_a_smem(s_x + wm * kStride + kk, kStride, lane);
            acc00 = tile::mul_add(a0, b0, acc00);
            if constexpr (kBM == 64) {
              const tile::Operand b1 = tile::load_b_smem(s_w + (wn + 16) * kStride + kk, kStride, lane);
              acc01 = tile::mul_add(a0, b1, acc01);
              if (do_m1) {
                const tile::Operand a1 = tile::load_a_smem(s_x + (wm + 16) * kStride + kk, kStride, lane);
                acc10 = tile::mul_add(a1, b0, acc10);
                acc11 = tile::mul_add(a1, b1, acc11);
              }
            } else if (do_m1) {
              const tile::Operand a1 = tile::load_a_smem(s_x + (wm + 16) * kStride + kk, kStride, lane);
              acc10 = tile::mul_add(a1, b0, acc10);
            }
          }
        }
        tile::pin(acc00);
        if constexpr (kBM == 64) tile::pin(acc01);
        if (do_m1) {
          tile::pin(acc10);
          if constexpr (kBM == 64) tile::pin(acc11);
        }
#if defined(TS_TILE_GFX11)
        if (((k0 + 64) & 511) == 0) {
          total00 += acc00;
          acc00 = zero8;
          if constexpr (kBM == 64) {
            total01 += acc01;
            acc01 = zero8;
          }
          if (do_m1) {
            total10 += acc10;
            acc10 = zero8;
            if constexpr (kBM == 64) {
              total11 += acc11;
              acc11 = zero8;
            }
          }
        }
#endif
#endif
      }
      ts_barrier();
    }

    if (do_m0) {
#if defined(TS_TILE_GFX11)
      total00 += acc00;
      const tile::float8 res00 = total00;
      if constexpr (kBM == 64) total01 += acc01;
      const tile::float8 res01 = total01;
#else
      const tile::float8 res00 = acc00;
      const tile::float8 res01 = acc01;
#endif
      (void)res01;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int m = wm + tile::result_row(lane, e);
        const int n0 = n_base + wn + tile::result_col(lane, e);
        if (m < t_len) {
          const float rw = s_rw[m];
          if (partial_f32) {
            const size_t row_off = static_cast<size_t>(s_tk[m]) * static_cast<size_t>(latent_dim);
            if (n0 < latent_dim) partial_f32[row_off + n0] = rw * res00[e];
            if constexpr (kBM == 64) {
              const int n1 = n0 + 16;
              if (n1 < latent_dim) partial_f32[row_off + n1] = rw * res01[e];
            }
          } else if (rw != 0.0f) {
            const size_t row_off = static_cast<size_t>(s_tok[m]) * static_cast<size_t>(latent_dim);
            if (n0 < latent_dim) {
              fast_atomic_add_f32(&out_f32[row_off + n0], rw * res00[e]);
            }
            if constexpr (kBM == 64) {
              const int n1 = n0 + 16;
              if (n1 < latent_dim) {
                fast_atomic_add_f32(&out_f32[row_off + n1], rw * res01[e]);
              }
            }
          }
        }
      }
      if (do_m1) {
#if defined(TS_TILE_GFX11)
        total10 += acc10;
        const tile::float8 res10 = total10;
        if constexpr (kBM == 64) total11 += acc11;
        const tile::float8 res11 = total11;
#else
        const tile::float8 res10 = acc10;
        const tile::float8 res11 = acc11;
#endif
        (void)res11;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int m = wm + 16 + tile::result_row(lane, e);
          const int n0 = n_base + wn + tile::result_col(lane, e);
          if (m < t_len) {
            const float rw = s_rw[m];
            if (partial_f32) {
              const size_t row_off = static_cast<size_t>(s_tk[m]) * static_cast<size_t>(latent_dim);
              if (n0 < latent_dim) partial_f32[row_off + n0] = rw * res10[e];
              if constexpr (kBM == 64) {
                const int n1 = n0 + 16;
                if (n1 < latent_dim) partial_f32[row_off + n1] = rw * res11[e];
              }
            } else if (rw != 0.0f) {
              const size_t row_off = static_cast<size_t>(s_tok[m]) * static_cast<size_t>(latent_dim);
              if (n0 < latent_dim) {
                fast_atomic_add_f32(&out_f32[row_off + n0], rw * res10[e]);
              }
              if constexpr (kBM == 64) {
                const int n1 = n0 + 16;
                if (n1 < latent_dim) {
                  fast_atomic_add_f32(&out_f32[row_off + n1], rw * res11[e]);
                }
              }
            }
          }
        }
      }
    }
    ts_barrier();
  }
}

// L2-hot zero-atomic top-K reduction: partial_f32[tokens * topk, dim] -> out_lat[tokens, ldo] BF16.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) reduce_topk_f32_to_bf16_rows_kernel(
    const float* partial_f32, const int32_t* top_idx, uint16_t* dst, int ldo, int tokens, int topk, int dim) {
  const int d = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  const int t = static_cast<int>(ts_block_y());
  if (d >= dim || t >= tokens) return;
  float sum = 0.0f;
  const int tk_base = t * topk;
  for (int k = 0; k < topk; ++k) {
    if (top_idx[tk_base + k] >= 0) {
      sum += partial_f32[static_cast<size_t>(tk_base + k) * static_cast<size_t>(dim) + d];
    }
  }
  dst[static_cast<size_t>(t) * static_cast<size_t>(ldo) + d] = static_cast<uint16_t>(dev::to_bf16(sum));
}

// Fused L2-hot zero-atomic top-K reduction + RMSNorm: partial_f32[tokens * topk, dim] -> out_lat[tokens, ldo] BF16.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) reduce_topk_f32_to_bf16_rmsnorm_rows_kernel(
    const float* partial_f32, const int32_t* top_idx, uint16_t* dst, int ldo, const uint16_t* rms_norm_w, int tokens,
    int topk, int dim, float eps) {
  const int t = static_cast<int>(ts_block_x());
  const int tid = static_cast<int>(ts_thread_x());
  if (t >= tokens) return;

  const int tk_base = t * topk;
  TS_SHARED int32_t active_tk[32];
  TS_SHARED int32_t n_active;
  if (tid == 0) {
    int cnt = 0;
    for (int k = 0; k < topk && cnt < 32; ++k) {
      if (top_idx[tk_base + k] >= 0) {
        active_tk[cnt++] = tk_base + k;
      }
    }
    n_active = cnt;
  }
  ts_barrier();
  const int na = n_active;

  uint16_t* o_row = dst + static_cast<size_t>(t) * static_cast<size_t>(ldo);
  TS_SHARED float red[256 / TS_WARP_SIZE];

  float vals[16];
  int cnt = 0;
  float ss = 0.0f;
  for (int d = tid; d < dim; d += 256) {
    float v = 0.0f;
    for (int i = 0; i < na; ++i) {
      v += partial_f32[static_cast<size_t>(active_tk[i]) * static_cast<size_t>(dim) + d];
    }
    if (cnt < 16) vals[cnt++] = v;
    ss = fmaf(v, v, ss);
  }
  const float inv = rsqrtf(block_sum_256(ss, tid, red) / static_cast<float>(dim) + eps);
  int idx = 0;
  for (int d = tid; d < dim; d += 256) {
    float v = 0.0f;
    if (idx < 16) {
      v = vals[idx++];
    } else {
      for (int i = 0; i < na; ++i) {
        v += partial_f32[static_cast<size_t>(active_tk[i]) * static_cast<size_t>(dim) + d];
      }
    }
    o_row[d] = static_cast<uint16_t>(dev::to_bf16(v * inv * load_bf16(rms_norm_w[d])));
  }
}

// Converts FP32 scratch rows to BF16 and self-zeroes src for the next W2 call (eliminates zero_f32_kernel).
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) f32_to_bf16_rows_kernel(float* src, uint16_t* dst, int ldo, int tokens, int dim) {
  const int d = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  const int t = static_cast<int>(ts_block_y());
  if (d >= dim || t >= tokens) return;
  const size_t src_idx = static_cast<size_t>(t) * static_cast<size_t>(dim) + d;
  const float v = src[src_idx];
  src[src_idx] = 0.0f;
  dst[static_cast<size_t>(t) * static_cast<size_t>(ldo) + d] = static_cast<uint16_t>(dev::to_bf16(v));
}

// Fused FP32->BF16 epilogue with RMSNorm + self-zeroing of src (1 CTA per token, 256 threads).
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) f32_to_bf16_rmsnorm_rows_kernel(
    float* src, uint16_t* dst, int ldo, const uint16_t* rms_norm_w, int tokens, int dim, float eps) {
  const int t = static_cast<int>(ts_block_x());
  const int tid = static_cast<int>(ts_thread_x());
  if (t >= tokens) return;

  float* s_row = src + static_cast<size_t>(t) * static_cast<size_t>(dim);
  uint16_t* o_row = dst + static_cast<size_t>(t) * static_cast<size_t>(ldo);
  TS_SHARED float red[256 / TS_WARP_SIZE];

  if (dim <= 4096) {
    float vals[16];
    int cnt = 0;
    float ss = 0.0f;
    for (int d = tid; d < dim; d += 256) {
      const float v = s_row[d];
      s_row[d] = 0.0f;
      vals[cnt++] = v;
      ss = fmaf(v, v, ss);
    }
    const float total = block_sum_256(ss, tid, red);
    const float inv = rsqrtf(total / static_cast<float>(dim) + eps);
    int idx = 0;
    for (int d = tid; d < dim; d += 256) {
      o_row[d] = static_cast<uint16_t>(dev::to_bf16(vals[idx++] * inv * load_bf16(rms_norm_w[d])));
    }
    return;
  }

  float ss = 0.0f;
  for (int d = tid; d < dim; d += 256) {
    const float v = s_row[d];
    ss = fmaf(v, v, ss);
  }
  const float total = block_sum_256(ss, tid, red);
  const float inv = rsqrtf(total / static_cast<float>(dim) + eps);
  for (int d = tid; d < dim; d += 256) {
    const float v = s_row[d];
    s_row[d] = 0.0f;
    o_row[d] = static_cast<uint16_t>(dev::to_bf16(v * inv * load_bf16(rms_norm_w[d])));
  }
}

// In-place BF16 RMSNorm fallback for the non-atomic mxfp4_moe_w2_reduce_kernel path.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) bf16_rmsnorm_inplace_rows_kernel(
    uint16_t* data, int ldo, const uint16_t* rms_norm_w, int tokens, int dim, float eps) {
  const int t = static_cast<int>(ts_block_x());
  const int tid = static_cast<int>(ts_thread_x());
  if (t >= tokens) return;

  uint16_t* row = data + static_cast<size_t>(t) * static_cast<size_t>(ldo);
  TS_SHARED float red[256 / TS_WARP_SIZE];

  if (dim <= 4096) {
    float vals[16];
    int cnt = 0;
    float ss = 0.0f;
    for (int d = tid; d < dim; d += 256) {
      const float v = load_bf16(row[d]);
      vals[cnt++] = v;
      ss = fmaf(v, v, ss);
    }
    const float total = block_sum_256(ss, tid, red);
    const float inv = rsqrtf(total / static_cast<float>(dim) + eps);
    int idx = 0;
    for (int d = tid; d < dim; d += 256) {
      row[d] = static_cast<uint16_t>(dev::to_bf16(vals[idx++] * inv * load_bf16(rms_norm_w[d])));
    }
    return;
  }

  float ss = 0.0f;
  for (int d = tid; d < dim; d += 256) {
    const float v = load_bf16(row[d]);
    ss = fmaf(v, v, ss);
  }
  const float total = block_sum_256(ss, tid, red);
  const float inv = rsqrtf(total / static_cast<float>(dim) + eps);
  for (int d = tid; d < dim; d += 256) {
    row[d] = static_cast<uint16_t>(dev::to_bf16(load_bf16(row[d]) * inv * load_bf16(rms_norm_w[d])));
  }
}

struct Mxfp4GroupedScratch {
  int32_t* counts = nullptr;         // [kGroupedMaxExperts]
  int32_t* cursors = nullptr;        // [kGroupedMaxExperts]
  int32_t* d_total_tiles = nullptr;  // [1]
  int32_t* sorted_tk = nullptr;      // [cap_tk]
  int32_t* tile_expert = nullptr;    // [cap_tiles]
  int32_t* tile_start = nullptr;     // [cap_tiles]
  int32_t* tile_len = nullptr;       // [cap_tiles]
  float* out_f32 = nullptr;          // [cap_out_f32] (shared by decode and prefill W2)
  float* partial_w2_f32 = nullptr;   // [cap_partial_w2_f32] (per-tk W2 output for zero-atomic top-K reduction)
  int32_t* done_cnt = nullptr;       // [cap_done_cnt] (per-token last-CTA counter for decode W2)
  int8_t* q8_xq = nullptr;           // [cap_q8_xq] (L2-hot Q8_1 quantized input for B=2..16 lm_head)
  float* q8_xs = nullptr;            // [cap_q8_xs] (L2-hot Q8_1 per-block scales for B=2..16 lm_head)
  uint8_t* gdp_chunk_buf = nullptr;  // [cap_gdp_chunk] (WY-GDP prefill chunk scratch, <= 55 MB)
  int cap_tk = 0;
  int cap_tiles = 0;
  size_t cap_out_f32 = 0;
  size_t cap_partial_w2_f32 = 0;
  int cap_done_cnt = 0;
  size_t cap_q8_xq = 0;
  size_t cap_q8_xs = 0;
  size_t cap_gdp_chunk = 0;
  // Cached grouping metadata from the most recent w1_act grouped call so w2_reduce skips
  // re-running hist, build_tiles, and scatter.
  const backend::Stream* last_stream = nullptr;
  const int32_t* last_top_idx = nullptr;
  int last_tokens = 0;
  int last_topk = 0;
  int last_grouped_bm = 0;
  bool grouped_valid = false;
  std::mutex mu;

  static bool stream_is_capturing(backend::Stream& stream) {
#if defined(TS_DEVICE_HIP)
    hipStreamCaptureStatus st = hipStreamCaptureStatusNone;
    return hipStreamIsCapturing(backend::native_stream(stream), &st) != hipSuccess ||
           st != hipStreamCaptureStatusNone;
#else
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(backend::native_stream(stream), &st) != cudaSuccess ||
           st != cudaStreamCaptureStatusNone;
#endif
  }

  static bool dev_alloc(void** ptr, size_t bytes) {
#if defined(TS_DEVICE_HIP)
    return hipMalloc(ptr, bytes) == hipSuccess;
#else
    return cudaMalloc(ptr, bytes) == cudaSuccess;
#endif
  }

  static void dev_free(void* ptr) {
    if (!ptr) return;
#if defined(TS_DEVICE_HIP)
    (void)hipFree(ptr);
#else
    (void)cudaFree(ptr);
#endif
  }

  static bool dev_memset_async(void* ptr, int val, size_t bytes, backend::Stream& stream) {
#if defined(TS_DEVICE_HIP)
    return hipMemsetAsync(ptr, val, bytes, backend::native_stream(stream)) == hipSuccess;
#else
    return cudaMemsetAsync(ptr, val, bytes, backend::native_stream(stream)) == cudaSuccess;
#endif
  }

  static bool dev_memcpy_d2d_async(void* dst, const void* src, size_t bytes, backend::Stream& stream) {
#if defined(TS_DEVICE_HIP)
    return hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, backend::native_stream(stream)) == hipSuccess;
#else
    return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, backend::native_stream(stream)) == cudaSuccess;
#endif
  }

  void invalidate_grouped() {
    std::lock_guard<std::mutex> lock(mu);
    grouped_valid = false;
  }

  void mark_grouped(const backend::Stream* stream, const int32_t* top_idx, int tokens, int topk, int grouped_bm) {
    std::lock_guard<std::mutex> lock(mu);
    last_stream = stream;
    last_top_idx = top_idx;
    last_tokens = tokens;
    last_topk = topk;
    last_grouped_bm = grouped_bm;
    grouped_valid = true;
  }

  bool consume_grouped(const backend::Stream* stream, const int32_t* top_idx, int tokens, int topk, int grouped_bm) {
    std::lock_guard<std::mutex> lock(mu);
    const bool hit = grouped_valid && last_stream == stream && last_top_idx == top_idx && last_tokens == tokens &&
                     last_topk == topk && last_grouped_bm == grouped_bm;
    grouped_valid = false;
    return hit;
  }

  bool ensure_out_f32_locked(backend::Stream& stream, size_t need_elems, size_t min_cap) {
    if (out_f32 && cap_out_f32 >= need_elems) return true;
    if (stream_is_capturing(stream)) return false;
    const size_t new_cap = (need_elems > min_cap) ? need_elems : min_cap;
    float* p = nullptr;
    if (!dev_alloc(reinterpret_cast<void**>(&p), new_cap * sizeof(float))) return false;
    if (!dev_memset_async(p, 0, new_cap * sizeof(float), stream)) {
      dev_free(p);
      return false;
    }
    dev_free(out_f32);
    out_f32 = p;
    cap_out_f32 = new_cap;
    return true;
  }

  bool ensure_done_cnt_locked(backend::Stream& stream, int need_tokens, int min_cap) {
    if (done_cnt && cap_done_cnt >= need_tokens) return true;
    if (stream_is_capturing(stream)) return false;
    const int new_cap = (need_tokens > min_cap) ? need_tokens : min_cap;
    int32_t* p = nullptr;
    if (!dev_alloc(reinterpret_cast<void**>(&p), static_cast<size_t>(new_cap) * sizeof(int32_t))) return false;
    if (!dev_memset_async(p, 0, static_cast<size_t>(new_cap) * sizeof(int32_t), stream)) {
      dev_free(p);
      return false;
    }
    dev_free(done_cnt);
    done_cnt = p;
    cap_done_cnt = new_cap;
    return true;
  }

  bool ensure_q8_scratch(backend::Stream& stream, int need_tokens, int need_in_dim) {
    const size_t need_xq = static_cast<size_t>(need_tokens) * static_cast<size_t>(need_in_dim);
    const size_t need_xs = static_cast<size_t>(need_tokens) * static_cast<size_t>(need_in_dim >> 5);
    std::lock_guard<std::mutex> lock(mu);
    if (q8_xq && q8_xs && cap_q8_xq >= need_xq && cap_q8_xs >= need_xs) return true;
    if (stream_is_capturing(stream)) return false;
    const size_t new_xq = (need_xq > size_t{16} * 4096u) ? need_xq : (size_t{16} * 4096u);
    const size_t new_xs = (need_xs > size_t{16} * 128u) ? need_xs : (size_t{16} * 128u);
    int8_t* pxq = nullptr;
    float* pxs = nullptr;
    if (!dev_alloc(reinterpret_cast<void**>(&pxq), new_xq * sizeof(int8_t)) ||
        !dev_alloc(reinterpret_cast<void**>(&pxs), new_xs * sizeof(float))) {
      dev_free(pxq);
      dev_free(pxs);
      return false;
    }
    dev_free(q8_xq);
    dev_free(q8_xs);
    q8_xq = pxq;
    q8_xs = pxs;
    cap_q8_xq = new_xq;
    cap_q8_xs = new_xs;
    return true;
  }

  bool ensure_gdp_chunk(backend::Stream& stream, size_t need_bytes) {
    std::lock_guard<std::mutex> lock(mu);
    if (gdp_chunk_buf && cap_gdp_chunk >= need_bytes) return true;
    if (stream_is_capturing(stream)) return false;
    uint8_t* p = nullptr;
    if (!dev_alloc(reinterpret_cast<void**>(&p), need_bytes)) return false;
    dev_free(gdp_chunk_buf);
    gdp_chunk_buf = p;
    cap_gdp_chunk = need_bytes;
    return true;
  }

  bool ensure_partial_w2(backend::Stream& stream, int total_tk, int latent_dim) {
    const size_t need_elems = static_cast<size_t>(total_tk) * static_cast<size_t>(latent_dim);
    // Cap at 128 MiB (32M floats) so huge batches fall back to out_f32 atomics rather than OOMing.
    if (need_elems == 0 || need_elems > (size_t{32} << 20)) return false;
    std::lock_guard<std::mutex> lock(mu);
    if (partial_w2_f32 && cap_partial_w2_f32 >= need_elems) return true;
    if (stream_is_capturing(stream)) return false;
    const size_t min_cap = size_t{4096} * 768u;  // 12 MiB
    const size_t new_cap = (need_elems > min_cap) ? need_elems : min_cap;
    float* p = nullptr;
    if (!dev_alloc(reinterpret_cast<void**>(&p), new_cap * sizeof(float))) return false;
    dev_free(partial_w2_f32);
    partial_w2_f32 = p;
    cap_partial_w2_f32 = new_cap;
    return true;
  }

  bool ensure_decode_w2(backend::Stream& stream, size_t need_out_f32, int need_tokens) {
    std::lock_guard<std::mutex> lock(mu);
    return ensure_out_f32_locked(stream, need_out_f32, size_t{32} * 4096) &&
           ensure_done_cnt_locked(stream, need_tokens, 64);
  }

  bool ensure_out_f32(backend::Stream& stream, size_t need_elems) {
    std::lock_guard<std::mutex> lock(mu);
    return ensure_out_f32_locked(stream, need_elems, size_t{32} * 4096);
  }

  bool ensure(backend::Stream& stream, int need_tk, size_t need_out_f32) {
    const int need_tiles = need_tk + kGroupedMaxExperts;
    std::lock_guard<std::mutex> lock(mu);
    if (counts && cap_tk >= need_tk && cap_tiles >= need_tiles && cap_out_f32 >= need_out_f32) return true;
    if (stream_is_capturing(stream)) return false;

    if (!counts) {
      int32_t* pc = nullptr;
      int32_t* pcur = nullptr;
      int32_t* ptot = nullptr;
      if (!dev_alloc(reinterpret_cast<void**>(&pc), kGroupedMaxExperts * sizeof(int32_t)) ||
          !dev_alloc(reinterpret_cast<void**>(&pcur), kGroupedMaxExperts * sizeof(int32_t)) ||
          !dev_alloc(reinterpret_cast<void**>(&ptot), sizeof(int32_t)) ||
          !dev_memset_async(pc, 0, kGroupedMaxExperts * sizeof(int32_t), stream)) {
        dev_free(pc);
        dev_free(pcur);
        dev_free(ptot);
        return false;
      }
      counts = pc;
      cursors = pcur;
      d_total_tiles = ptot;
    }
    if (cap_tk < need_tk) {
      const int new_cap = (need_tk > 65536) ? need_tk : 65536;
      int32_t* p = nullptr;
      if (!dev_alloc(reinterpret_cast<void**>(&p), static_cast<size_t>(new_cap) * sizeof(int32_t))) return false;
      dev_free(sorted_tk);
      sorted_tk = p;
      cap_tk = new_cap;
      grouped_valid = false;
    }
    if (cap_tiles < need_tiles) {
      const int new_cap = (need_tiles > 16384) ? need_tiles : 16384;
      int32_t* pe = nullptr;
      int32_t* ps = nullptr;
      int32_t* pl = nullptr;
      if (!dev_alloc(reinterpret_cast<void**>(&pe), static_cast<size_t>(new_cap) * sizeof(int32_t)) ||
          !dev_alloc(reinterpret_cast<void**>(&ps), static_cast<size_t>(new_cap) * sizeof(int32_t)) ||
          !dev_alloc(reinterpret_cast<void**>(&pl), static_cast<size_t>(new_cap) * sizeof(int32_t))) {
        dev_free(pe);
        dev_free(ps);
        dev_free(pl);
        return false;
      }
      dev_free(tile_expert);
      dev_free(tile_start);
      dev_free(tile_len);
      tile_expert = pe;
      tile_start = ps;
      tile_len = pl;
      cap_tiles = new_cap;
      grouped_valid = false;
    }
    if (!ensure_out_f32_locked(stream, need_out_f32, size_t{4096} * 768)) return false;
    return true;
  }
};

constexpr int kMxfp4MaxDevices = 16;

inline int current_device_id() {
  int cur_dev = 0;
#if defined(TS_DEVICE_HIP)
  if (hipGetDevice(&cur_dev) != hipSuccess || cur_dev < 0 || cur_dev >= kMxfp4MaxDevices) return 0;
#else
  if (cudaGetDevice(&cur_dev) != cudaSuccess || cur_dev < 0 || cur_dev >= kMxfp4MaxDevices) return 0;
#endif
  return cur_dev;
}

inline int current_device_sm_count() {
  static std::atomic<int> cached[kMxfp4MaxDevices] = {};
  const int dev = current_device_id();
  int sm = cached[dev].load(std::memory_order_relaxed);
  if (sm > 0) return sm;
#if defined(TS_DEVICE_HIP)
  if (hipDeviceGetAttribute(&sm, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess || sm <= 0) {
    return 64;
  }
#elif defined(TWOSTROKE_HAVE_CUDA)
  if (cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sm <= 0) {
    return 128;
  }
#else
  return 64;
#endif
  cached[dev].store(sm, std::memory_order_relaxed);
  return sm;
}

inline bool current_dev_is_gfx11_or_small_sm() {
#if defined(TS_DEVICE_HIP)
  static std::atomic<int> cached[kMxfp4MaxDevices] = {};
  const int dev = current_device_id();
  int v = cached[dev].load(std::memory_order_relaxed);
  if (v != 0) return v > 0;
  hipDeviceProp_t prop{};
  const bool is_g11 = (hipGetDeviceProperties(&prop, dev) == hipSuccess && prop.gcnArchName[0] == 'g' &&
                       prop.gcnArchName[1] == 'f' && prop.gcnArchName[2] == 'x' && prop.gcnArchName[3] == '1' &&
                       prop.gcnArchName[4] == '1');
  cached[dev].store(is_g11 ? 1 : -1, std::memory_order_relaxed);
  return is_g11;
#elif defined(TWOSTROKE_HAVE_CUDA)
  return current_device_sm_count() <= 64;
#else
  return false;
#endif
}

Mxfp4GroupedScratch& mxfp4_grouped_scratch() {
  static Mxfp4GroupedScratch s[kMxfp4MaxDevices];
  return s[current_device_id()];
}

TS_DEVICE float dot_q8_8_bf16x8(const float q[8], ts_u32x4 xv) {
  float s0 = fmaf(q[0], load_bf16(static_cast<uint16_t>(xv[0] & 0xffffu)), 0.0f);
  float s1 = fmaf(q[1], load_bf16(static_cast<uint16_t>(xv[0] >> 16)), 0.0f);
  s0 = fmaf(q[2], load_bf16(static_cast<uint16_t>(xv[1] & 0xffffu)), s0);
  s1 = fmaf(q[3], load_bf16(static_cast<uint16_t>(xv[1] >> 16)), s1);
  s0 = fmaf(q[4], load_bf16(static_cast<uint16_t>(xv[2] & 0xffffu)), s0);
  s1 = fmaf(q[5], load_bf16(static_cast<uint16_t>(xv[2] >> 16)), s1);
  s0 = fmaf(q[6], load_bf16(static_cast<uint16_t>(xv[3] & 0xffffu)), s0);
  s1 = fmaf(q[7], load_bf16(static_cast<uint16_t>(xv[3] >> 16)), s1);
  return s0 + s1;
}

TS_DEVICE float dot_q8_8_bf16_ptr(const float q[8], const uint16_t* xp) {
  float s0 = fmaf(q[0], load_bf16(xp[0]), 0.0f);
  float s1 = fmaf(q[1], load_bf16(xp[1]), 0.0f);
  s0 = fmaf(q[2], load_bf16(xp[2]), s0);
  s1 = fmaf(q[3], load_bf16(xp[3]), s1);
  s0 = fmaf(q[4], load_bf16(xp[4]), s0);
  s1 = fmaf(q[5], load_bf16(xp[5]), s1);
  s0 = fmaf(q[6], load_bf16(xp[6]), s0);
  s1 = fmaf(q[7], load_bf16(xp[7]), s1);
  return s0 + s1;
}

TS_DEVICE void load_q8_blk_int8x8(const uint8_t* blk, int sub, bool aligned2, float& sc, int32_t& w4_0, int32_t& w4_1) {
  if (aligned2) {
    if ((reinterpret_cast<uintptr_t>(blk) & 3u) == 2u) {
      // blk + 2 + sub * 8 is 4-byte aligned: load 2x uint32_t directly.
      sc = load_f16_bits(*reinterpret_cast<const uint16_t*>(blk));
      const uint32_t* q32 = reinterpret_cast<const uint32_t*>(blk + 2 + (sub << 3));
      w4_0 = static_cast<int32_t>(ld_global_streaming_u32(q32));
      w4_1 = static_cast<int32_t>(ld_global_streaming_u32(q32 + 1));
    } else {
      // blk is 4-byte aligned; blk + 2 + sub * 8 is 2-mod-4. Stay strictly within blk[0..33].
      const uint32_t* b32 = reinterpret_cast<const uint32_t*>(blk + (sub << 3));
      const uint32_t u0 = ld_global_streaming_u32(b32);
      const uint32_t u1 = ld_global_streaming_u32(b32 + 1);
      sc = load_f16_bits((sub == 0) ? static_cast<uint16_t>(u0 & 0xffffu) : *reinterpret_cast<const uint16_t*>(blk));
      const uint32_t u2 = (sub < 3) ? ld_global_streaming_u32(b32 + 2)
                                    : static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(blk + 32));
      w4_0 = static_cast<int32_t>((u0 >> 16) | (u1 << 16));
      w4_1 = static_cast<int32_t>((u1 >> 16) | (u2 << 16));
    }
  } else {
    const uint16_t d16 = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
    sc = load_f16_bits(d16);
    const uint8_t* qs = blk + 2 + (sub << 3);
    w4_0 = static_cast<int32_t>(static_cast<uint32_t>(qs[0]) | (static_cast<uint32_t>(qs[1]) << 8) |
                                (static_cast<uint32_t>(qs[2]) << 16) | (static_cast<uint32_t>(qs[3]) << 24));
    w4_1 = static_cast<int32_t>(static_cast<uint32_t>(qs[4]) | (static_cast<uint32_t>(qs[5]) << 8) |
                                (static_cast<uint32_t>(qs[6]) << 16) | (static_cast<uint32_t>(qs[7]) << 24));
  }
}

// Load 8 contiguous Q8_0 blocks (272 B = 68 uint32_t) across a 32-lane warp with coalesced streaming loads.
// Pair mapping: pair = lane >> 3 (0..3, 68 B = 17 uint32_t per pair), lid = lane & 7 (0..7).
// Each lane loads 2 words (a, b), and lid == 3 also loads the shared boundary word p32[8] (q_even[30..31] | d_odd).
TS_DEVICE void load_q8_blk8_words(const uint8_t* row_blk_base, int lane, uint32_t& a, uint32_t& b,
                                  uint32_t& mid_word) {
  const int pair = lane >> 3;
  const int lid = lane & 7;
  const int a_off = (lid < 4) ? (lid << 1) : ((lid << 1) + 1);
  const uint32_t* p32 = reinterpret_cast<const uint32_t*>(row_blk_base) + pair * 17;
  a = ld_global_streaming_u32(p32 + a_off);
  b = ld_global_streaming_u32(p32 + a_off + 1);
  mid_word = (lid == 3) ? ld_global_streaming_u32(p32 + 8) : 0u;
}

// Unpack (dr, w0, w1) for lane = (grp << 2) | sub from the 68 words loaded by load_q8_blk8_words.
// Uses only 2 warp shuffles, zero shared memory, and zero wave barriers.
TS_DEVICE void unpack_q8_blk8_shfl(uint32_t a, uint32_t b, uint32_t mid_word, int lane, float& dr, int32_t& w0,
                                   int32_t& w1) {
  const int pair = lane >> 3;
  const int lid = lane & 7;
  const bool odd_grp = (lid >= 4);
  const uint32_t next_a = ts_shfl_down(a, 1);
  const uint32_t d_src = (lid == 3) ? mid_word : a;
  const uint32_t d_word = ts_shfl(d_src, (pair << 3) | (odd_grp ? 3 : 0));
  uint16_t d16;
  if (odd_grp) {
    d16 = static_cast<uint16_t>(d_word >> 16);
    w0 = static_cast<int32_t>(a);
    w1 = static_cast<int32_t>(b);
  } else {
    const uint32_t u2 = (lid == 3) ? mid_word : next_a;
    d16 = static_cast<uint16_t>(d_word & 0xffffu);
    w0 = static_cast<int32_t>((a >> 16) | (b << 16));
    w1 = static_cast<int32_t>((b >> 16) | (u2 << 16));
  }
  dr = load_f16_bits(d16);
}

// Fast B=1 Q8_0 GEMV using per-32-elem Q8_1 input quantization in SMEM + DP4A / SUDOT4.
// Each warp computes 4 output rows (4x X reuse) and loads 8 Q8_0 blocks (272 B = 68 uint32_t) directly into
// registers with 2-shuffle unpacking (zero s_w SMEM, zero wave barriers, 4-row load MLP).
// Grid: (div_up(out_rows, 32)), Block: 256 (8 warps = 32 output rows per CTA).
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) q8_0_linear_f32_b1_kernel(
    const uint16_t* x, const uint8_t* w_q8_0, float* out, int out_rows, int in_dim) {
  constexpr int kLanesPerBlk = 4;
  constexpr int kBlksPerWarp = TS_WARP_SIZE / kLanesPerBlk;  // 8
  constexpr int kWarps = 256 / TS_WARP_SIZE;                 // 8
  constexpr int kRowsPerWarp = 4;

  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;
  const int n_blocks = in_dim >> 5;

  // 4096 B + 512 B = 4.5 KB SMEM (high occupancy on both SM120/SM121 and gfx11/gfx12).
  TS_SHARED __attribute__((aligned(16))) int8_t s_xq[4096];
  TS_SHARED float s_xs[128];

  for (int b = warp; b < n_blocks; b += kWarps) {
    const int k = (b << 5) + lane;
    const float xv = load_bf16(x[k]);
    const float amax = ts_warp_max(fabsf(xv));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = static_cast<int>(rintf(xv * inv_d));
    if (q > 127)
      q = 127;
    else if (q < -127)
      q = -127;
    s_xq[k] = static_cast<int8_t>(q);
    if (lane == 0) s_xs[b] = d;
  }
  ts_barrier();

  const int row_base = static_cast<int>(ts_block_x()) * (kRowsPerWarp * kWarps) + warp * kRowsPerWarp;
  if (row_base >= out_rows) return;
  const int n_rows = ((out_rows - row_base) < kRowsPerWarp) ? (out_rows - row_base) : kRowsPerWarp;

  const int grp = lane >> 2;  // 0..7
  const int sub = lane & 3;   // 0..3
  const size_t row_bytes = static_cast<size_t>(n_blocks) * 34u;
  const uint8_t* w_row0 = w_q8_0 + static_cast<size_t>(row_base) * row_bytes;
  const bool aligned2 = ((reinterpret_cast<uintptr_t>(w_q8_0) & 1u) == 0u);
  const bool all4_aligned = (n_rows == kRowsPerWarp) && ((reinterpret_cast<uintptr_t>(w_row0) & 3u) == 0u) &&
                            ((row_bytes & 3u) == 0u);

  float acc[kRowsPerWarp] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int b_base = 0; b_base < n_blocks; b_base += kBlksPerWarp) {
    const int b = b_base + grp;
    int32_t x4_0 = 0;
    int32_t x4_1 = 0;
    float xs = 0.0f;
    if (b < n_blocks) {
      const int k_off = (b << 5) + (sub << 3);
      const ts_u32x2 x8 = *reinterpret_cast<const ts_u32x2*>(s_xq + k_off);
      x4_0 = static_cast<int32_t>(x8[0]);
      x4_1 = static_cast<int32_t>(x8[1]);
      xs = s_xs[b];
    }
    const bool full8 = (b_base + kBlksPerWarp <= n_blocks);
    const uint8_t* blk_row0 = w_row0 + static_cast<size_t>(b_base) * 34u;

    if (full8 && all4_aligned) {
      uint32_t wa[kRowsPerWarp], wb[kRowsPerWarp], wm[kRowsPerWarp];
#pragma unroll
      for (int r = 0; r < kRowsPerWarp; ++r) {
        load_q8_blk8_words(blk_row0 + static_cast<size_t>(r) * row_bytes, lane, wa[r], wb[r], wm[r]);
      }
#pragma unroll
      for (int r = 0; r < kRowsPerWarp; ++r) {
        float dr;
        int32_t w0, w1;
        unpack_q8_blk8_shfl(wa[r], wb[r], wm[r], lane, dr, w0, w1);
        const int32_t idot = ts_sdot4(w1, x4_1, ts_sdot4(w0, x4_0, 0));
        acc[r] = fmaf(static_cast<float>(idot), dr * xs, acc[r]);
      }
    } else {
#pragma unroll
      for (int r = 0; r < kRowsPerWarp; ++r) {
        if (r < n_rows) {
          const uint8_t* row_blk_base = blk_row0 + static_cast<size_t>(r) * row_bytes;
          if (full8 && ((reinterpret_cast<uintptr_t>(row_blk_base) & 3u) == 0u)) {
            uint32_t wa, wb, wm;
            load_q8_blk8_words(row_blk_base, lane, wa, wb, wm);
            float dr;
            int32_t w0, w1;
            unpack_q8_blk8_shfl(wa, wb, wm, lane, dr, w0, w1);
            const int32_t idot = ts_sdot4(w1, x4_1, ts_sdot4(w0, x4_0, 0));
            acc[r] = fmaf(static_cast<float>(idot), dr * xs, acc[r]);
          } else if (b < n_blocks) {
            float dr;
            int32_t w0, w1;
            load_q8_blk_int8x8(row_blk_base + static_cast<size_t>(grp) * 34u, sub, aligned2, dr, w0, w1);
            const int32_t idot = ts_sdot4(w1, x4_1, ts_sdot4(w0, x4_0, 0));
            acc[r] = fmaf(static_cast<float>(idot), dr * xs, acc[r]);
          }
        }
      }
    }
  }

#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
    if (r < n_rows) {
      const float sum = ts_warp_sum(acc[r]);
      if (lane == 0) out[row_base + r] = sum;
    }
  }
}

// Pre-quantize x[tokens, in_dim] BF16 into per-32-element Q8_1 (int8_t xq, float xs) in L2-hot global scratch.
// Grid: (tokens), Block: 256 (8 warps).
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) q8_0_quant_x_kernel(
    const uint16_t* x, int ldx, int8_t* xq, float* xs, int tokens, int in_dim) {
  constexpr int kWarps = 256 / TS_WARP_SIZE;  // 8
  const int t = static_cast<int>(ts_block_x());
  if (t >= tokens) return;

  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;
  const int n_blocks = in_dim >> 5;

  const uint16_t* x_row = x + static_cast<size_t>(t) * static_cast<size_t>(ldx);
  int8_t* xq_row = xq + static_cast<size_t>(t) * static_cast<size_t>(in_dim);
  float* xs_row = xs + static_cast<size_t>(t) * static_cast<size_t>(n_blocks);

  for (int b = warp; b < n_blocks; b += kWarps) {
    const int k = (b << 5) + lane;
    const float xv = load_bf16(x_row[k]);
    const float amax = ts_warp_max(fabsf(xv));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = static_cast<int>(rintf(xv * inv_d));
    if (q > 127)
      q = 127;
    else if (q < -127)
      q = -127;
    xq_row[k] = static_cast<int8_t>(q);
    if (lane == 0) xs_row[b] = d;
  }
}

// Single-pass (by = 1) multi-token (2 <= tokens <= 16) Q8_0 GEMV reading pre-quantized Q8_1 xq/xs from L2 global
// memory into registers once per K-step (zero SMEM, zero wave barriers, 2-shuffle weight unpack) + DP4A / SUDOT4.
// kRowsPerWarp = 4 for kMaxTok <= 4 (4x xq/xs reuse), 2 for kMaxTok > 4 (avoids register spills on sm_121a).
// Grid: (div_up(out_rows, kRowsPerWarp * 8)), Block: 256 (8 warps).
template <int kMaxTok>
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) q8_0_linear_f32_bn_kernel(
    const int8_t* TS_RESTRICT xq, const float* TS_RESTRICT xs, const uint8_t* w_q8_0, float* out, int ldo, int tokens,
    int out_rows, int in_dim) {
  constexpr int kRowsPerWarp = (kMaxTok <= 4) ? 4 : 2;
  constexpr int kLanesPerBlk = 4;
  constexpr int kBlksPerWarp = TS_WARP_SIZE / kLanesPerBlk;  // 8
  constexpr int kWarps = 256 / TS_WARP_SIZE;                 // 8

  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;
  const int n_blocks = in_dim >> 5;

  const int row_base = static_cast<int>(ts_block_x()) * (kRowsPerWarp * kWarps) + warp * kRowsPerWarp;
  if (row_base >= out_rows) return;
  const int n_rows = ((out_rows - row_base) < kRowsPerWarp) ? (out_rows - row_base) : kRowsPerWarp;

  const int grp = lane >> 2;  // 0..7
  const int sub = lane & 3;   // 0..3
  const size_t row_bytes = static_cast<size_t>(n_blocks) * 34u;
  const uint8_t* w_row0 = w_q8_0 + static_cast<size_t>(row_base) * row_bytes;
  const bool aligned2 = ((reinterpret_cast<uintptr_t>(w_q8_0) & 1u) == 0u);

  float acc[kRowsPerWarp][kMaxTok];
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
#pragma unroll
    for (int m = 0; m < kMaxTok; ++m) acc[r][m] = 0.0f;
  }

  for (int b_base = 0; b_base < n_blocks; b_base += kBlksPerWarp) {
    const int b = b_base + grp;
    const int k_off = (b << 5) + (sub << 3);
    const int8_t* xq_b = xq + k_off;
    const float* xs_b = xs + b;
    const bool full8 = (b_base + kBlksPerWarp <= n_blocks);

    // Cache pre-quantized Q8_1 activations for all tokens in registers across all kRowsPerWarp rows.
    int32_t x4_0[kMaxTok];
    int32_t x4_1[kMaxTok];
    float xs_v[kMaxTok];
#pragma unroll
    for (int m = 0; m < kMaxTok; ++m) {
      if (b < n_blocks && m < tokens) {
        const ts_u32x2 x8 =
            *reinterpret_cast<const ts_u32x2*>(xq_b + static_cast<size_t>(m) * static_cast<size_t>(in_dim));
        x4_0[m] = static_cast<int32_t>(x8[0]);
        x4_1[m] = static_cast<int32_t>(x8[1]);
        xs_v[m] = xs_b[static_cast<size_t>(m) * static_cast<size_t>(n_blocks)];
      } else {
        x4_0[m] = 0;
        x4_1[m] = 0;
        xs_v[m] = 0.0f;
      }
    }

    const uint8_t* blk_row0 = w_row0 + static_cast<size_t>(b_base) * 34u;
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
      if (r < n_rows) {
        const uint8_t* row_blk_base = blk_row0 + static_cast<size_t>(r) * row_bytes;
        float dr = 0.0f;
        int32_t w0 = 0;
        int32_t w1 = 0;
        bool valid_w = false;
        if (full8 && ((reinterpret_cast<uintptr_t>(row_blk_base) & 3u) == 0u)) {
          uint32_t wa, wb, wm;
          load_q8_blk8_words(row_blk_base, lane, wa, wb, wm);
          unpack_q8_blk8_shfl(wa, wb, wm, lane, dr, w0, w1);
          valid_w = true;
        } else if (b < n_blocks) {
          load_q8_blk_int8x8(row_blk_base + static_cast<size_t>(grp) * 34u, sub, aligned2, dr, w0, w1);
          valid_w = true;
        }
        if (valid_w) {
#pragma unroll
          for (int m = 0; m < kMaxTok; ++m) {
            if (m < tokens) {
              const int32_t idot = ts_sdot4(w1, x4_1[m], ts_sdot4(w0, x4_0[m], 0));
              acc[r][m] = fmaf(static_cast<float>(idot), dr * xs_v[m], acc[r][m]);
            }
          }
        }
      }
    }
  }

#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
    if (r < n_rows) {
#pragma unroll
      for (int m = 0; m < kMaxTok; ++m) {
        if (m < tokens) {
          const float sum = ts_warp_sum(acc[r][m]);
          if (lane == 0) {
            out[static_cast<size_t>(m) * static_cast<size_t>(ldo) + row_base + r] = sum;
          }
        }
      }
    }
  }
}

// Coalesced 4-lanes-per-Q8_0-block with BM=4 multi-token weight reuse.
// Grid: (div_up(out_rows, 8), div_up(tokens, 4)), Block: 256 (8 warps = 8 output rows per CTA).
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) q8_0_linear_f32_kernel(
    const uint16_t* x, int ldx, const uint8_t* w_q8_0, float* out, int ldo, int tokens, int out_rows, int in_dim) {
  constexpr int kBM = 4;
  constexpr int kLanesPerBlk = 4;
  constexpr int kBlksPerWarp = TS_WARP_SIZE / kLanesPerBlk;  // 8

  const int t0 = static_cast<int>(ts_block_y()) * kBM;
  if (t0 >= tokens) return;
  const int n_tok = ((tokens - t0) < kBM) ? (tokens - t0) : kBM;

  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;
  const int grp = lane >> 2;  // 0..7 (Q8_0 block within iteration)
  const int sub = lane & 3;   // 0..3 (8-byte chunk within the 32-byte block payload)
  const int row = static_cast<int>(ts_block_x()) * (256 / TS_WARP_SIZE) + warp;

  const bool use_smem = (in_dim <= 4096);
  TS_SHARED __attribute__((aligned(16))) uint16_t s_x[kBM][4096];
  if (use_smem) {
    for (int m = 0; m < n_tok; ++m) {
      const uint16_t* x_row = x + static_cast<size_t>(t0 + m) * static_cast<size_t>(ldx);
      if (((reinterpret_cast<uintptr_t>(x_row) & 3u) == 0u) && ((in_dim & 1) == 0)) {
        const uint32_t* x32 = reinterpret_cast<const uint32_t*>(x_row);
        uint32_t* s32 = reinterpret_cast<uint32_t*>(s_x[m]);
        const int half_k = in_dim >> 1;
        for (int i = tid; i < half_k; i += 256) s32[i] = x32[i];
      } else {
        for (int k = tid; k < in_dim; k += 256) s_x[m][k] = x_row[k];
      }
    }
    ts_barrier();
  }

  if (row >= out_rows) return;
  const int n_blocks = in_dim >> 5;
  const uint8_t* w_row = w_q8_0 + static_cast<size_t>(row) * static_cast<size_t>(n_blocks) * 34u;
  const bool aligned2 = ((reinterpret_cast<uintptr_t>(w_q8_0) & 1u) == 0u);

  float acc[kBM] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int b = grp; b < n_blocks; b += kBlksPerWarp) {
    const uint8_t* blk = w_row + static_cast<size_t>(b) * 34u;
    float sc;
    float q[8];
    if (aligned2) {
      const uint16_t d16 = *reinterpret_cast<const uint16_t*>(blk);
      sc = load_f16_bits(d16);
      const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk + 2 + (sub << 3));
      const uint16_t u0 = q16[0];
      const uint16_t u1 = q16[1];
      const uint16_t u2 = q16[2];
      const uint16_t u3 = q16[3];
      q[0] = static_cast<float>(static_cast<int8_t>(u0 & 0xffu));
      q[1] = static_cast<float>(static_cast<int8_t>(u0 >> 8));
      q[2] = static_cast<float>(static_cast<int8_t>(u1 & 0xffu));
      q[3] = static_cast<float>(static_cast<int8_t>(u1 >> 8));
      q[4] = static_cast<float>(static_cast<int8_t>(u2 & 0xffu));
      q[5] = static_cast<float>(static_cast<int8_t>(u2 >> 8));
      q[6] = static_cast<float>(static_cast<int8_t>(u3 & 0xffu));
      q[7] = static_cast<float>(static_cast<int8_t>(u3 >> 8));
    } else {
      const uint16_t d16 = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8);
      sc = load_f16_bits(d16);
      const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2 + (sub << 3));
#pragma unroll
      for (int i = 0; i < 8; ++i) q[i] = static_cast<float>(qs[i]);
    }

    const int k_off = (b << 5) + (sub << 3);
    if (use_smem) {
      if (n_tok == 1) {
        const ts_u32x4 xv0 = *reinterpret_cast<const ts_u32x4*>(s_x[0] + k_off);
        acc[0] = fmaf(dot_q8_8_bf16x8(q, xv0), sc, acc[0]);
      } else if (n_tok == 4) {
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const ts_u32x4 xvm = *reinterpret_cast<const ts_u32x4*>(s_x[m] + k_off);
          acc[m] = fmaf(dot_q8_8_bf16x8(q, xvm), sc, acc[m]);
        }
      } else {
        for (int m = 0; m < n_tok; ++m) {
          const ts_u32x4 xvm = *reinterpret_cast<const ts_u32x4*>(s_x[m] + k_off);
          acc[m] = fmaf(dot_q8_8_bf16x8(q, xvm), sc, acc[m]);
        }
      }
    } else {
      for (int m = 0; m < n_tok; ++m) {
        const uint16_t* xp = x + static_cast<size_t>(t0 + m) * static_cast<size_t>(ldx) + k_off;
        acc[m] = fmaf(dot_q8_8_bf16_ptr(q, xp), sc, acc[m]);
      }
    }
  }

  for (int m = 0; m < n_tok; ++m) {
    const float sum = ts_warp_sum(acc[m]);
    if (lane == 0) {
      out[static_cast<size_t>(t0 + m) * static_cast<size_t>(ldo) + row] = sum;
    }
  }
}

TS_DEVICE ts_u32x4 load_u32x4_maybe_aligned(const void* ptr, bool aligned16) {
  if (aligned16) return ld_global_streaming_u32x4(ptr);
  const uint8_t* p = reinterpret_cast<const uint8_t*>(ptr);
  ts_u32x4 v;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint8_t* q = p + i * 4;
    v[i] = static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 8) | (static_cast<uint32_t>(q[2]) << 16) |
           (static_cast<uint32_t>(q[3]) << 24);
  }
  return v;
}

// Fast B=1 split 16B-aligned Q8_0 GEMV using per-32-elem Q8_1 SMEM input + coalesced 128-bit uint4 loads
// (16 int8s/lane = 512 B/warp, 100% 128B cache-line aligned, zero boundary words, zero warp shuffles) + DP4A / SUDOT4.
// Grid: (div_up(out_rows, 4 * kWarps)), Block: kWarps * 32 (4 * kWarps output rows per CTA).
template <int kWarps = 8>
TS_GLOBAL void TS_LAUNCH_BOUNDS(kWarps * TS_WARP_SIZE) q8_0_split_linear_f32_b1_kernel(
    const uint16_t* x, const int8_t* TS_RESTRICT w_codes, const uint16_t* TS_RESTRICT w_scales, float* out,
    int out_rows, int in_dim) {
  constexpr int kLanesPerBlk = 2;
  constexpr int kBlksPerWarp = TS_WARP_SIZE / kLanesPerBlk;  // 16 blocks = 512 int8s/warp
  constexpr int kRowsPerWarp = 4;

  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;
  const int n_blocks = in_dim >> 5;

  TS_SHARED __attribute__((aligned(16))) int8_t s_xq[4096];
  TS_SHARED float s_xs[128];

  for (int b = warp; b < n_blocks; b += kWarps) {
    const int k = (b << 5) + lane;
    const float xv = load_bf16(x[k]);
    const float amax = ts_warp_max(fabsf(xv));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = static_cast<int>(rintf(xv * inv_d));
    if (q > 127)
      q = 127;
    else if (q < -127)
      q = -127;
    s_xq[k] = static_cast<int8_t>(q);
    if (lane == 0) s_xs[b] = d;
  }
  ts_barrier();

  const int row_base = static_cast<int>(ts_block_x()) * (kRowsPerWarp * kWarps) + warp * kRowsPerWarp;
  if (row_base >= out_rows) return;
  const int n_rows = ((out_rows - row_base) < kRowsPerWarp) ? (out_rows - row_base) : kRowsPerWarp;

  const int grp = lane >> 1;  // 0..15 (Q8_0 block)
  const int sub = lane & 1;   // 0..1 (16-byte half of 32-byte block)
  const int8_t* w_codes_row0 = w_codes + static_cast<size_t>(row_base) * static_cast<size_t>(in_dim);
  const uint16_t* w_scales_row0 = w_scales + static_cast<size_t>(row_base) * static_cast<size_t>(n_blocks);
  const bool w_aligned16 = ((reinterpret_cast<uintptr_t>(w_codes) & 15u) == 0u);

  float acc[kRowsPerWarp] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int b_base = 0; b_base < n_blocks; b_base += kBlksPerWarp) {
    const int b = b_base + grp;
    if (b < n_blocks) {
      const int k_off = (b << 5) + (sub << 4);
      const ts_u32x4 x16 = *reinterpret_cast<const ts_u32x4*>(s_xq + k_off);
      const float xs = s_xs[b];

      // Hoisted multi-row prefetch for memory-level parallelism.
      ts_u32x4 wv[kRowsPerWarp];
      uint16_t ws[kRowsPerWarp];
#pragma unroll
      for (int r = 0; r < kRowsPerWarp; ++r) {
        if (r < n_rows) {
          wv[r] = load_u32x4_maybe_aligned(
              w_codes_row0 + static_cast<size_t>(r) * static_cast<size_t>(in_dim) + k_off, w_aligned16);
          ws[r] = w_scales_row0[static_cast<size_t>(r) * static_cast<size_t>(n_blocks) + b];
        }
      }
#pragma unroll
      for (int r = 0; r < kRowsPerWarp; ++r) {
        if (r < n_rows) {
          int32_t idot = ts_sdot4(static_cast<int32_t>(wv[r][0]), static_cast<int32_t>(x16[0]), 0);
          idot = ts_sdot4(static_cast<int32_t>(wv[r][1]), static_cast<int32_t>(x16[1]), idot);
          idot = ts_sdot4(static_cast<int32_t>(wv[r][2]), static_cast<int32_t>(x16[2]), idot);
          idot = ts_sdot4(static_cast<int32_t>(wv[r][3]), static_cast<int32_t>(x16[3]), idot);
          acc[r] = fmaf(static_cast<float>(idot), load_f16_bits(ws[r]) * xs, acc[r]);
        }
      }
    }
  }

#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
    if (r < n_rows) {
      const float sum = ts_warp_sum(acc[r]);
      if (lane == 0) out[row_base + r] = sum;
    }
  }
}

// Multi-token split 16B-aligned Q8_0 GEMV/tiled-GEMM reading pre-quantized Q8_1 xq/xs (staged in SMEM for
// kMaxTok <= 4 && in_dim <= 4096, or L2 scratch otherwise).
// Uses coalesced 128-bit uint4 loads (16 int8s/lane = 512 B/warp, zero warp shuffles), hoisted multi-row prefetch,
// and direct DP4A / SUDOT4. Supports exact B=2,3,4, single-pass B=5..16 (gridDim.y=1), and tiled B>16.
// Grid: (div_up(out_rows, kRowsPerWarp * 8), div_up(tokens, kMaxTok)), Block: 256 (8 warps).
template <int kMaxTok>
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) q8_0_split_linear_f32_bn_kernel(
    const int8_t* TS_RESTRICT xq, const float* TS_RESTRICT xs, const int8_t* TS_RESTRICT w_codes,
    const uint16_t* TS_RESTRICT w_scales, float* out, int ldo, int tokens, int out_rows, int in_dim) {
  constexpr int kRowsPerWarp = (kMaxTok <= 4) ? 4 : 2;
  constexpr int kLanesPerBlk = 2;
  constexpr int kBlksPerWarp = TS_WARP_SIZE / kLanesPerBlk;  // 16 blocks = 512 int8s/warp
  constexpr int kWarps = 256 / TS_WARP_SIZE;                 // 8
  constexpr bool kStageSmem = (kMaxTok <= 4);
  constexpr bool kExactTok = (kMaxTok <= 4);
  constexpr int kSmemTok = kStageSmem ? kMaxTok : 1;
  constexpr int kSmemXqDim = kStageSmem ? 4096 : 16;
  constexpr int kSmemXsDim = kStageSmem ? 128 : 1;

  const int t0 = static_cast<int>(ts_block_y()) * kMaxTok;
  if (t0 >= tokens) return;
  const int n_tok = ((tokens - t0) < kMaxTok) ? (tokens - t0) : kMaxTok;

  const int tid = static_cast<int>(ts_thread_x());
  const int warp = tid / TS_WARP_SIZE;
  const int lane = tid % TS_WARP_SIZE;
  const int n_blocks = in_dim >> 5;
  const int8_t* xq_base = xq + static_cast<size_t>(t0) * static_cast<size_t>(in_dim);
  const float* xs_base = xs + static_cast<size_t>(t0) * static_cast<size_t>(n_blocks);

  TS_SHARED __attribute__((aligned(16))) int8_t s_xq[kSmemTok][kSmemXqDim];
  TS_SHARED float s_xs[kSmemTok][kSmemXsDim];
  const bool use_smem = kStageSmem && (in_dim <= 4096);
  if constexpr (kStageSmem) {
    if (use_smem) {
      const int n_vec16 = in_dim >> 4;
      const bool xq_aligned16 = ((reinterpret_cast<uintptr_t>(xq) & 15u) == 0u);
      for (int m = 0; m < n_tok; ++m) {
        const int8_t* xq_row = xq_base + static_cast<size_t>(m) * static_cast<size_t>(in_dim);
        if (xq_aligned16) {
          const ts_u32x4* src16 = reinterpret_cast<const ts_u32x4*>(xq_row);
          ts_u32x4* dst16 = reinterpret_cast<ts_u32x4*>(s_xq[m]);
          for (int i = tid; i < n_vec16; i += 256) dst16[i] = src16[i];
        } else {
          for (int i = tid; i < in_dim; i += 256) s_xq[m][i] = xq_row[i];
        }
        const float* xs_row = xs_base + static_cast<size_t>(m) * static_cast<size_t>(n_blocks);
        for (int b = tid; b < n_blocks; b += 256) s_xs[m][b] = xs_row[b];
      }
      ts_barrier();
    }
  }

  const int row_base = static_cast<int>(ts_block_x()) * (kRowsPerWarp * kWarps) + warp * kRowsPerWarp;
  if (row_base >= out_rows) return;
  const int n_rows = ((out_rows - row_base) < kRowsPerWarp) ? (out_rows - row_base) : kRowsPerWarp;

  const int grp = lane >> 1;  // 0..15
  const int sub = lane & 1;   // 0..1
  const int8_t* w_codes_row0 = w_codes + static_cast<size_t>(row_base) * static_cast<size_t>(in_dim);
  const uint16_t* w_scales_row0 = w_scales + static_cast<size_t>(row_base) * static_cast<size_t>(n_blocks);
  const bool w_aligned16 = ((reinterpret_cast<uintptr_t>(w_codes) & 15u) == 0u);

  float acc[kRowsPerWarp][kMaxTok];
#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
#pragma unroll
    for (int m = 0; m < kMaxTok; ++m) acc[r][m] = 0.0f;
  }

  for (int b_base = 0; b_base < n_blocks; b_base += kBlksPerWarp) {
    const int b = b_base + grp;
    if (b < n_blocks) {
      const int k_off = (b << 5) + (sub << 4);

      // Hoisted multi-row weight prefetch across all kRowsPerWarp rows.
      ts_u32x4 wv[kRowsPerWarp];
      float dr[kRowsPerWarp];
#pragma unroll
      for (int r = 0; r < kRowsPerWarp; ++r) {
        if (r < n_rows) {
          wv[r] = load_u32x4_maybe_aligned(
              w_codes_row0 + static_cast<size_t>(r) * static_cast<size_t>(in_dim) + k_off, w_aligned16);
          dr[r] = load_f16_bits(w_scales_row0[static_cast<size_t>(r) * static_cast<size_t>(n_blocks) + b]);
        }
      }

      const int8_t* xq_b = xq_base + k_off;
      const float* xs_b = xs_base + b;
#pragma unroll
      for (int m = 0; m < kMaxTok; ++m) {
        if (kExactTok || m < n_tok) {
          ts_u32x4 x16;
          float xs_v;
          if constexpr (kStageSmem) {
            if (use_smem) {
              x16 = *reinterpret_cast<const ts_u32x4*>(s_xq[m] + k_off);
              xs_v = s_xs[m][b];
            } else {
              x16 = *reinterpret_cast<const ts_u32x4*>(xq_b + static_cast<size_t>(m) * static_cast<size_t>(in_dim));
              xs_v = xs_b[static_cast<size_t>(m) * static_cast<size_t>(n_blocks)];
            }
          } else {
            x16 = *reinterpret_cast<const ts_u32x4*>(xq_b + static_cast<size_t>(m) * static_cast<size_t>(in_dim));
            xs_v = xs_b[static_cast<size_t>(m) * static_cast<size_t>(n_blocks)];
          }
#pragma unroll
          for (int r = 0; r < kRowsPerWarp; ++r) {
            if (r < n_rows) {
              int32_t idot = ts_sdot4(static_cast<int32_t>(wv[r][0]), static_cast<int32_t>(x16[0]), 0);
              idot = ts_sdot4(static_cast<int32_t>(wv[r][1]), static_cast<int32_t>(x16[1]), idot);
              idot = ts_sdot4(static_cast<int32_t>(wv[r][2]), static_cast<int32_t>(x16[2]), idot);
              idot = ts_sdot4(static_cast<int32_t>(wv[r][3]), static_cast<int32_t>(x16[3]), idot);
              acc[r][m] = fmaf(static_cast<float>(idot), dr[r] * xs_v, acc[r][m]);
            }
          }
        }
      }
    }
  }

#pragma unroll
  for (int r = 0; r < kRowsPerWarp; ++r) {
    if (r < n_rows) {
#pragma unroll
      for (int m = 0; m < kMaxTok; ++m) {
        if (kExactTok || m < n_tok) {
          const float sum = ts_warp_sum(acc[r][m]);
          if (lane == 0) {
            out[static_cast<size_t>(t0 + m) * static_cast<size_t>(ldo) + row_base + r] = sum;
          }
        }
      }
    }
  }
}

// ---- 5. MTP Fusion & LayerNorm ----

// Grid: (2, tokens), Block: 256. blockIdx.x == 0 -> e, blockIdx.x == 1 -> h.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) mtp_fuse_norm_concat_kernel(
    const uint16_t* e, int lde, const uint16_t* h, int ldh, const uint16_t* norm_e, const uint16_t* norm_h,
    uint16_t* out_concat, int tokens, int dim, float eps) {
  const int which = static_cast<int>(ts_block_x());
  const int t = static_cast<int>(ts_block_y());
  const int tid = static_cast<int>(ts_thread_x());
  if (t >= tokens) return;

  const uint16_t* src = (which == 0) ? (e + static_cast<size_t>(t) * static_cast<size_t>(lde))
                                     : (h + static_cast<size_t>(t) * static_cast<size_t>(ldh));
  const uint16_t* nw = (which == 0) ? norm_e : norm_h;
  uint16_t* dst =
      out_concat + static_cast<size_t>(t) * static_cast<size_t>(2 * dim) + static_cast<size_t>(which * dim);

  TS_SHARED float red[256 / TS_WARP_SIZE];

  if (dim <= 4096) {
    float vals[16];
    int cnt = 0;
    float ss = 0.0f;
    for (int d = tid; d < dim; d += 256) {
      const float v = load_bf16(src[d]);
      vals[cnt++] = v;
      ss = fmaf(v, v, ss);
    }
    const float total = block_sum_256(ss, tid, red);
    const float inv = rsqrtf(total / static_cast<float>(dim) + eps);
    int idx = 0;
    for (int d = tid; d < dim; d += 256) {
      dst[d] = static_cast<uint16_t>(dev::to_bf16(vals[idx++] * inv * load_bf16(nw[d])));
    }
    return;
  }

  float ss = 0.0f;
  for (int d = tid; d < dim; d += 256) {
    const float v = load_bf16(src[d]);
    ss = fmaf(v, v, ss);
  }
  const float total = block_sum_256(ss, tid, red);
  const float inv = rsqrtf(total / static_cast<float>(dim) + eps);
  for (int d = tid; d < dim; d += 256) {
    dst[d] = static_cast<uint16_t>(dev::to_bf16(load_bf16(src[d]) * inv * load_bf16(nw[d])));
  }
}

// Grid: (tokens), Block: 256. Full mean-centered LayerNorm in FP32.
// Fused dual RMSNorm on M BF16 vectors (1 block per row; reads x once, computes inv_rms once, writes out1 & out2).
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) dual_rmsnorm_bf16_kernel(
    const uint16_t* x, const uint16_t* w1, uint16_t* out1, const uint16_t* w2, uint16_t* out2, int ld, int dim,
    float eps) {
  TS_SHARED float red[256 / TS_WARP_SIZE];
  const size_t row_off = static_cast<size_t>(ts_block_x()) * static_cast<size_t>(ld);
  const uint16_t* xr = x + row_off;
  uint16_t* o1 = out1 + row_off;
  uint16_t* o2 = out2 + row_off;
  const int tid = static_cast<int>(ts_thread_x());
  float sum_sq = 0.0f;
  for (int d = tid; d < dim; d += 256) {
    const float v = load_bf16(xr[d]);
    sum_sq = fmaf(v, v, sum_sq);
  }
  const float total_sq = block_sum_256(sum_sq, tid, red);
  const float inv_rms = rsqrtf(total_sq / static_cast<float>(dim) + eps);
  for (int d = tid; d < dim; d += 256) {
    const float v = load_bf16(xr[d]) * inv_rms;
    o1[d] = static_cast<uint16_t>(dev::to_bf16(v * load_bf16(w1[d])));
    o2[d] = static_cast<uint16_t>(dev::to_bf16(v * load_bf16(w2[d])));
  }
}

// Fused in-place residual add + RMSNorm for M-row MTP draft (1 block per row):
//   inout_h[r, d] = bf16(inout_h[r, d] + u1[r, d] + (u2_opt ? u2_opt[r, d] : 0))
//   out_norm[r, d] = bf16(inout_h[r, d] * inv_rms * norm_w[d])
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) add_rmsnorm_bf16_kernel(
    uint16_t* inout_h, const uint16_t* u1, const uint16_t* u2_opt, const uint16_t* norm_w, uint16_t* out_norm, int ld,
    int dim, float eps) {
  TS_SHARED float red[256 / TS_WARP_SIZE];
  const size_t row_off = static_cast<size_t>(ts_block_x()) * static_cast<size_t>(ld);
  uint16_t* hr = inout_h + row_off;
  const uint16_t* u1r = u1 + row_off;
  const uint16_t* u2r = u2_opt ? (u2_opt + row_off) : nullptr;
  uint16_t* onr = out_norm + row_off;
  const int tid = static_cast<int>(ts_thread_x());
  float sum_sq = 0.0f;
  for (int d = tid; d < dim; d += 256) {
    float add = load_bf16(u1r[d]);
    if (u2r != nullptr) add += load_bf16(u2r[d]);
    const uint16_t h_new_b = static_cast<uint16_t>(dev::to_bf16(load_bf16(hr[d]) + add));
    hr[d] = h_new_b;
    const float v = load_bf16(h_new_b);
    sum_sq = fmaf(v, v, sum_sq);
  }
  const float total_sq = block_sum_256(sum_sq, tid, red);
  const float inv_rms = rsqrtf(total_sq / static_cast<float>(dim) + eps);
  for (int d = tid; d < dim; d += 256) {
    const float v = load_bf16(hr[d]) * inv_rms;
    onr[d] = static_cast<uint16_t>(dev::to_bf16(v * load_bf16(norm_w[d])));
  }
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) layernorm_kernel(const uint16_t* x, int ldx, const uint16_t* weight,
                                                      const uint16_t* bias, uint16_t* out, int ldo, int tokens, int dim,
                                                      float eps) {
  const int t = static_cast<int>(ts_block_x());
  const int tid = static_cast<int>(ts_thread_x());
  if (t >= tokens) return;

  const uint16_t* x_row = x + static_cast<size_t>(t) * static_cast<size_t>(ldx);
  uint16_t* o_row = out + static_cast<size_t>(t) * static_cast<size_t>(ldo);
  const float inv_dim = 1.0f / static_cast<float>(dim);
  TS_SHARED float red[256 / TS_WARP_SIZE];

  if (dim <= 4096) {
    float vals[16];
    int cnt = 0;
    float s1 = 0.0f;
    for (int d = tid; d < dim; d += 256) {
      const float v = load_bf16(x_row[d]);
      vals[cnt++] = v;
      s1 += v;
    }
    const float mean = block_sum_256(s1, tid, red) * inv_dim;
    float s2 = 0.0f;
    for (int i = 0; i < cnt; ++i) {
      const float diff = vals[i] - mean;
      s2 = fmaf(diff, diff, s2);
    }
    const float var = block_sum_256(s2, tid, red) * inv_dim;
    const float inv = rsqrtf(var + eps);
    int idx = 0;
    for (int d = tid; d < dim; d += 256) {
      const float w = weight ? load_bf16(weight[d]) : 1.0f;
      const float b = bias ? load_bf16(bias[d]) : 0.0f;
      o_row[d] = static_cast<uint16_t>(dev::to_bf16(fmaf((vals[idx++] - mean) * inv, w, b)));
    }
    return;
  }

  float s1 = 0.0f;
  for (int d = tid; d < dim; d += 256) s1 += load_bf16(x_row[d]);
  const float mean = block_sum_256(s1, tid, red) * inv_dim;
  float s2 = 0.0f;
  for (int d = tid; d < dim; d += 256) {
    const float diff = load_bf16(x_row[d]) - mean;
    s2 = fmaf(diff, diff, s2);
  }
  const float var = block_sum_256(s2, tid, red) * inv_dim;
  const float inv = rsqrtf(var + eps);
  for (int d = tid; d < dim; d += 256) {
    const float w = weight ? load_bf16(weight[d]) : 1.0f;
    const float b = bias ? load_bf16(bias[d]) : 0.0f;
    o_row[d] = static_cast<uint16_t>(dev::to_bf16(fmaf((load_bf16(x_row[d]) - mean) * inv, w, b)));
  }
}

}  // namespace nemochonk_detail

// ---- Host Launchers ----

Status nemochonk_wide_init(backend::Stream& stream, const uint16_t* emb, int lde, uint16_t* R, int tokens, int num_res,
                           int dim) {
  if (tokens <= 0 || num_res <= 0 || dim <= 0) return Status::ok();
  if (!emb || !R || lde < dim) {
    return invalid_argument("nemochonk_wide_init: invalid pointers or lde=%d < dim=%d", lde, dim);
  }
  const unsigned bx = static_cast<unsigned>(backend::div_up(dim, 256));
  return TS_LAUNCH(nemochonk_detail::wide_init_kernel, dim3(bx, static_cast<unsigned>(tokens)), dim3(256), 0, stream,
                   emb, lde, R, tokens, num_res, dim);
}

Status nemochonk_wide_read_rmsnorm(backend::Stream& stream, const uint16_t* R, const uint16_t* read_logit,
                                   const uint16_t* norm_w, uint16_t* out, int ldo, int tokens, int num_res, int dim,
                                   float eps) {
  if (tokens <= 0 || num_res <= 0 || dim <= 0) return Status::ok();
  if (!R || !read_logit || !norm_w || !out || ldo < dim) {
    return invalid_argument("nemochonk_wide_read_rmsnorm: invalid pointers or ldo=%d < dim=%d", ldo, dim);
  }
  return TS_LAUNCH(nemochonk_detail::wide_read_rmsnorm_kernel, dim3(static_cast<unsigned>(tokens)), dim3(256), 0,
                   stream, R, read_logit, norm_w, out, ldo, tokens, num_res, dim, eps);
}

Status nemochonk_wide_write(backend::Stream& stream, uint16_t* R, const uint16_t* u1, int ldu1, const uint16_t* u2_opt,
                            int ldu2, const uint16_t* write_logit, const uint16_t* ret_logit, float max_forget,
                            int tokens, int num_res, int dim) {
  if (tokens <= 0 || num_res <= 0 || dim <= 0) return Status::ok();
  if (!R || !u1 || !write_logit || !ret_logit || ldu1 < dim || (u2_opt && ldu2 < dim)) {
    return invalid_argument("nemochonk_wide_write: invalid pointers or strides (ldu1=%d ldu2=%d dim=%d)", ldu1, ldu2,
                            dim);
  }
  if (((dim & 7) == 0) && ((reinterpret_cast<uintptr_t>(R) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(u1) & 15u) == 0u) && ((ldu1 & 7) == 0) &&
      (!u2_opt || (((reinterpret_cast<uintptr_t>(u2_opt) & 15u) == 0u) && ((ldu2 & 7) == 0)))) {
    const unsigned bx = static_cast<unsigned>(backend::div_up(dim >> 3, 256));
    return TS_LAUNCH(nemochonk_detail::wide_write_vec8_kernel, dim3(bx, static_cast<unsigned>(tokens)), dim3(256), 0,
                     stream, R, u1, ldu1, u2_opt, ldu2, write_logit, ret_logit, max_forget, tokens, num_res, dim);
  }
  const unsigned bx = static_cast<unsigned>(backend::div_up(dim, 256));
  return TS_LAUNCH(nemochonk_detail::wide_write_kernel, dim3(bx, static_cast<unsigned>(tokens)), dim3(256), 0, stream, R,
                   u1, ldu1, u2_opt, ldu2, write_logit, ret_logit, max_forget, tokens, num_res, dim);
}

Status nemochonk_wide_write_read_rmsnorm(backend::Stream& stream, uint16_t* R, const uint16_t* u1, int ldu1,
                                         const uint16_t* u2_opt, int ldu2, const uint16_t* write_logit,
                                         const uint16_t* ret_logit, float max_forget, const uint16_t* read_logit,
                                         const uint16_t* norm_w, uint16_t* out, int ldo, int tokens, int num_res,
                                         int dim, float eps, const uint16_t* read_logit2, const uint16_t* norm_w2,
                                         uint16_t* out2, int ldo2) {
  if (tokens <= 0 || num_res <= 0 || dim <= 0) return Status::ok();
  if (!R || !u1 || !write_logit || !ret_logit || !read_logit || !norm_w || !out || ldu1 < dim ||
      (u2_opt && ldu2 < dim) || ldo < dim || (out2 && (!read_logit2 || !norm_w2 || ldo2 < dim))) {
    return invalid_argument(
        "nemochonk_wide_write_read_rmsnorm: invalid pointers or strides (ldu1=%d ldu2=%d ldo=%d ldo2=%d dim=%d)", ldu1,
        ldu2, ldo, ldo2, dim);
  }
  int m_pad = tokens;
  uint32_t* x_fp4_0 = nullptr;
  uint32_t* x_sc_0 = nullptr;
  uint32_t* x_fp4_1 = nullptr;
  uint32_t* x_sc_1 = nullptr;
#if defined(TS_DEVICE_CUDA)
  const bool vec8_ok = ((dim & 63) == 0) && (dim <= 4096) && ((reinterpret_cast<uintptr_t>(R) & 15u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(u1) & 15u) == 0u) &&
                       (!u2_opt || ((reinterpret_cast<uintptr_t>(u2_opt) & 15u) == 0u)) &&
                       ((reinterpret_cast<uintptr_t>(norm_w) & 15u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u) && ((ldu1 & 7) == 0) &&
                       (!u2_opt || ((ldu2 & 7) == 0)) && ((ldo & 7) == 0) &&
                       (!out2 || (((reinterpret_cast<uintptr_t>(norm_w2) & 15u) == 0u) &&
                                  ((reinterpret_cast<uintptr_t>(out2) & 15u) == 0u) && ((ldo2 & 7) == 0)));
  if (tokens >= 3 && tokens <= 64 && vec8_ok) {
    Nvfp4QuantSlot q0{};
    if (nvfp4_quant_cache_slot(stream, out, tokens, dim, ldo, &q0, 0) && q0.x_fp4 && q0.x_sc && q0.m_pad >= tokens) {
      m_pad = q0.m_pad;
      x_fp4_0 = q0.x_fp4;
      x_sc_0 = q0.x_sc;
    }
    if (out2) {
      Nvfp4QuantSlot q1{};
      if (nvfp4_quant_cache_slot(stream, out2, tokens, dim, ldo2, &q1, 1) && q1.x_fp4 && q1.x_sc &&
          q1.m_pad >= tokens) {
        if (q1.m_pad > m_pad) m_pad = q1.m_pad;
        x_fp4_1 = q1.x_fp4;
        x_sc_1 = q1.x_sc;
      }
    }
  }
#endif
  if (out2) {
    return TS_LAUNCH(nemochonk_detail::wide_write_read_rmsnorm_kernel<true>, dim3(static_cast<unsigned>(m_pad)),
                     dim3(256), 0, stream, R, u1, ldu1, u2_opt, ldu2, write_logit, ret_logit, max_forget, read_logit,
                     norm_w, out, ldo, tokens, m_pad, num_res, dim, eps, read_logit2, norm_w2, out2, ldo2, x_fp4_0,
                     x_sc_0, x_fp4_1, x_sc_1);
  }
  return TS_LAUNCH(nemochonk_detail::wide_write_read_rmsnorm_kernel<false>, dim3(static_cast<unsigned>(m_pad)),
                   dim3(256), 0, stream, R, u1, ldu1, u2_opt, ldu2, write_logit, ret_logit, max_forget, read_logit,
                   norm_w, out, ldo, tokens, m_pad, num_res, dim, eps, nullptr, nullptr, nullptr, 0, x_fp4_0, x_sc_0,
                   nullptr, nullptr);
}

Status nemochonk_gdp_conv1d_silu(backend::Stream& stream, const uint16_t* x, int ldx, const uint16_t* weight,
                                 void* fixed_data, size_t fixed_stride, size_t state_off, uint16_t* out, int ldo,
                                 const StepView& step, const SeqView& seqs, int channels, int kernel_size,
                                 void* save_steps, size_t save_step_stride, int save_max_steps) {
  if (step.rows <= 0 || channels <= 0) return Status::ok();
  if (!x || !weight || !fixed_data || !out || !step.row_seq || ldx < channels || ldo < channels || kernel_size < 1 ||
      kernel_size > 8) {
    return invalid_argument("nemochonk_gdp_conv1d_silu: invalid arguments (channels=%d kernel_size=%d ldx=%d ldo=%d)",
                            channels, kernel_size, ldx, ldo);
  }
  const unsigned bx = static_cast<unsigned>(backend::div_up(channels, 256));
  const unsigned by = static_cast<unsigned>(step.rows);
  if (kernel_size == 4) {
    if (!step.decode && step.tokens >= 16 && step.tokens <= 4000000 && x != out && !save_steps) {
      const unsigned t_blocks = static_cast<unsigned>(backend::div_up(step.tokens, 64));
      const bool vec4_ok = ((channels & 3) == 0) && ((ldx & 3) == 0) && ((ldo & 3) == 0) &&
                           ((reinterpret_cast<uintptr_t>(x) & 7u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(out) & 7u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(weight) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(fixed_data) & 7u) == 0u) && ((fixed_stride & 7u) == 0u) &&
                           ((state_off & 7u) == 0u);
      if (vec4_ok) {
        const unsigned bx4 = static_cast<unsigned>(backend::div_up(channels >> 2, 256));
        TS_RETURN_IF_ERROR(TS_LAUNCH(nemochonk_detail::gdp_conv1d_silu_k4_prefill_vec4_kernel,
                                     dim3(bx4, t_blocks, by), dim3(256), 0, stream, x, ldx, weight,
                                     static_cast<const uint8_t*>(fixed_data), fixed_stride, state_off, out, ldo,
                                     step.row_seq, step.row_ntok, step.row_tok0, seqs.max_seqs, step.rows, channels));
      } else {
        TS_RETURN_IF_ERROR(TS_LAUNCH(nemochonk_detail::gdp_conv1d_silu_k4_prefill_kernel, dim3(bx, t_blocks, by),
                                     dim3(256), 0, stream, x, ldx, weight, static_cast<const uint8_t*>(fixed_data),
                                     fixed_stride, state_off, out, ldo, step.row_seq, step.row_ntok, step.row_tok0,
                                     seqs.max_seqs, step.rows, channels));
      }
      return TS_LAUNCH(nemochonk_detail::gdp_conv1d_silu_k4_update_state_kernel, dim3(bx, by), dim3(256), 0, stream, x,
                       ldx, static_cast<uint8_t*>(fixed_data), fixed_stride, state_off, step.row_seq, step.row_ntok,
                       step.row_tok0, seqs.max_seqs, step.rows, channels);
    }
    return TS_LAUNCH(nemochonk_detail::gdp_conv1d_silu_k4_kernel, dim3(bx, by), dim3(256), 0, stream, x, ldx, weight,
                     static_cast<uint8_t*>(fixed_data), fixed_stride, state_off, out, ldo, step.row_seq, step.row_ntok,
                     step.row_tok0, seqs.max_seqs, step.rows, channels, static_cast<uint8_t*>(save_steps),
                     save_step_stride, save_max_steps);
  }
  return TS_LAUNCH(nemochonk_detail::gdp_conv1d_silu_generic_kernel, dim3(bx, by), dim3(256), 0, stream, x, ldx, weight,
                   static_cast<uint8_t*>(fixed_data), fixed_stride, state_off, out, ldo, step.row_seq, step.row_ntok,
                   step.row_tok0, seqs.max_seqs, step.rows, channels, kernel_size, static_cast<uint8_t*>(save_steps),
                   save_step_stride, save_max_steps);
}

static int gdp_chunk_slab_cap() {
  static const int cap = []() {
    const char* v = std::getenv("TS_NEMOCHONK_GDP_SLAB");
    if (v && v[0] != '\0') {
      int n = std::atoi(v);
      if (n >= 1 && n <= 128) return n;
    }
    if (nemochonk_detail::current_device_sm_count() <= 64) {
      return 16;  // ~13.6 MiB scratch stays L2/MALL-resident on Spark (24 MB L2) & Strix Halo (32 MB MALL)
    }
#if defined(TS_DEVICE_HIP)
    return 32;
#else
    return 64;
#endif
  }();
  return cap;
}

static size_t gdp_chunk_scratch_bytes(size_t total_slots) {
  auto align256 = [](size_t x) { return (x + 255u) & ~size_t(255u); };
  const size_t off_w = 0u;
  const size_t off_kend = off_w + align256(total_slots * 48u * 128u * sizeof(uint16_t));
  const size_t off_u = off_kend + align256(total_slots * 48u * 128u * sizeof(uint16_t));
  const size_t off_qsc = off_u + align256(total_slots * 48u * 64u * sizeof(uint16_t));
  const size_t off_p = off_qsc + align256(total_slots * 16u * 128u * sizeof(uint16_t));
  const size_t off_gend = off_p + align256(total_slots * 16u * 48u * sizeof(uint16_t));
  return off_gend + align256(total_slots * sizeof(float));
}

Status nemochonk_gdp_recurrence(backend::Stream& stream, const uint16_t* q, int ldq, const uint16_t* k, int ldk,
                                const uint16_t* v, int ldv, const uint16_t* a, int lda, const uint16_t* b, int ldb,
                                const uint16_t* a_log, const uint16_t* dt_bias, void* fixed_data, size_t fixed_stride,
                                size_t state_off, uint16_t* y_out, int ldy, const StepView& step, const SeqView& seqs,
                                int n_heads, int d_qk, int d_v, int num_householder, void* save_steps,
                                size_t save_step_stride, int save_max_steps) {
  if (step.rows <= 0 || n_heads <= 0) return Status::ok();
  if (!q || !k || !v || !a || !b || !a_log || !dt_bias || !fixed_data || !y_out || !step.row_seq || d_qk <= 0 ||
      d_v <= 0 || num_householder <= 0 || ldq < n_heads * d_qk || ldk < n_heads * num_householder * d_qk ||
      ldv < n_heads * num_householder * d_v || lda < n_heads || ldb < n_heads * num_householder ||
      ldy < n_heads * d_v) {
    return invalid_argument("nemochonk_gdp_recurrence: invalid arguments (H=%d d_qk=%d d_v=%d J=%d)", n_heads, d_qk,
                            d_v, num_householder);
  }
  if (d_qk == 128 && d_v == 64) {
    if (step.decode || (step.rows == 1 && step.tokens <= 8)) {
      const dim3 grid96(static_cast<unsigned>(n_heads * 4), static_cast<unsigned>(step.rows));
      return TS_LAUNCH(nemochonk_detail::gdp_recurrence_128x64_kernel<16>, grid96, dim3(128), 0, stream, q, ldq, k, ldk,
                       v, ldv, a, lda, b, ldb, a_log, dt_bias, static_cast<uint8_t*>(fixed_data), fixed_stride,
                       state_off, y_out, ldy, step.row_seq, step.row_ntok, step.row_tok0, seqs.max_seqs, step.rows,
                       n_heads, num_householder, static_cast<uint8_t*>(save_steps), save_step_stride, save_max_steps);
    }
    static const bool gdp_chunked_on = []() {
      const char* v = std::getenv("TS_NEMOCHONK_GDP_CHUNKED");
      return !(v && v[0] == '0' && v[1] == '\0');
    }();
    if (gdp_chunked_on && !save_steps && num_householder == 3 && step.rows > 0 && step.rows <= 64 &&
        step.tokens >= 16) {
      const int total_chunks_upper = backend::div_up(step.tokens, 16);
      const int slab_cap = gdp_chunk_slab_cap();
      const int max_chunks_per_row = std::max(1, slab_cap / step.rows);
      const int slab_chunks = std::min(total_chunks_upper, max_chunks_per_row);
      const size_t total_slots =
          static_cast<size_t>(step.rows) * static_cast<size_t>(n_heads) * static_cast<size_t>(slab_chunks);
      auto align256 = [](size_t x) { return (x + 255u) & ~size_t(255u); };
      const size_t off_w = 0u;
      const size_t off_kend = off_w + align256(total_slots * 48u * 128u * sizeof(uint16_t));
      const size_t off_u = off_kend + align256(total_slots * 48u * 128u * sizeof(uint16_t));
      const size_t off_qsc = off_u + align256(total_slots * 48u * 64u * sizeof(uint16_t));
      const size_t off_p = off_qsc + align256(total_slots * 16u * 128u * sizeof(uint16_t));
      const size_t off_gend = off_p + align256(total_slots * 16u * 48u * sizeof(uint16_t));
      const size_t need_bytes = off_gend + align256(total_slots * sizeof(float));
      auto& sc = nemochonk_detail::mxfp4_grouped_scratch();
      if (sc.ensure_gdp_chunk(stream, need_bytes)) {
        uint8_t* base = sc.gdp_chunk_buf;
        uint16_t* W_buf = reinterpret_cast<uint16_t*>(base + off_w);
        uint16_t* K_end_buf = reinterpret_cast<uint16_t*>(base + off_kend);
        uint16_t* U_buf = reinterpret_cast<uint16_t*>(base + off_u);
        uint16_t* Q_sc_buf = reinterpret_cast<uint16_t*>(base + off_qsc);
        uint16_t* P_buf = reinterpret_cast<uint16_t*>(base + off_p);
        float* g_end_buf = reinterpret_cast<float*>(base + off_gend);
        const int slab_tok = slab_chunks * 16;
#if defined(TS_DEVICE_HIP) || defined(TS_DEVICE_CUDA)
        constexpr unsigned kPrepThreads = 256u;
#else
        constexpr unsigned kPrepThreads = 128u;
#endif
        for (int t_off = 0; t_off < step.tokens; t_off += slab_tok) {
          const int rem_chunks = backend::div_up(step.tokens - t_off, 16);
          const int cur_chunks = (rem_chunks < slab_chunks) ? rem_chunks : slab_chunks;
          const dim3 grid_prep(static_cast<unsigned>(n_heads), static_cast<unsigned>(cur_chunks),
                               static_cast<unsigned>(step.rows));
          TS_RETURN_IF_ERROR(TS_LAUNCH(nemochonk_detail::gdp_chunk_wy_prep_128x64_kernel, grid_prep,
                                       dim3(kPrepThreads), 0, stream, q, ldq, k, ldk, v, ldv, a, lda, b, ldb, a_log,
                                       dt_bias, step.row_seq, step.row_ntok, step.row_tok0, seqs.max_seqs, step.rows,
                                       n_heads, t_off, cur_chunks, W_buf, K_end_buf, U_buf, Q_sc_buf, P_buf,
                                       g_end_buf));
          const dim3 grid_scan(static_cast<unsigned>(n_heads * 4), static_cast<unsigned>(step.rows));
          TS_RETURN_IF_ERROR(TS_LAUNCH(nemochonk_detail::gdp_chunk_scan_out_128x64_kernel, grid_scan, dim3(128), 0,
                                       stream, W_buf, K_end_buf, U_buf, Q_sc_buf, P_buf, g_end_buf,
                                       static_cast<uint8_t*>(fixed_data), fixed_stride, state_off, y_out, ldy,
                                       step.row_seq, step.row_ntok, step.row_tok0, seqs.max_seqs, step.rows, n_heads,
                                       t_off, cur_chunks));
        }
        return Status::ok();
      }
    }
    const dim3 grid192(static_cast<unsigned>(n_heads * 8), static_cast<unsigned>(step.rows));
    return TS_LAUNCH(nemochonk_detail::gdp_recurrence_128x64_kernel<8>, grid192, dim3(64), 0, stream, q, ldq, k, ldk, v,
                     ldv, a, lda, b, ldb, a_log, dt_bias, static_cast<uint8_t*>(fixed_data), fixed_stride, state_off,
                     y_out, ldy, step.row_seq, step.row_ntok, step.row_tok0, seqs.max_seqs, step.rows, n_heads,
                     num_householder, static_cast<uint8_t*>(save_steps), save_step_stride, save_max_steps);
  }
  const dim3 grid(static_cast<unsigned>(n_heads), static_cast<unsigned>(step.rows));
  if (d_qk > 1024) {
    return unimplemented("nemochonk_gdp_recurrence: d_qk=%d > 1024 not supported", d_qk);
  }
  return TS_LAUNCH(nemochonk_detail::gdp_recurrence_generic_kernel, grid, dim3(256), 0, stream, q, ldq, k, ldk, v, ldv,
                   a, lda, b, ldb, a_log, dt_bias, static_cast<uint8_t*>(fixed_data), fixed_stride, state_off, y_out,
                   ldy, step.row_seq, step.row_ntok, step.row_tok0, seqs.max_seqs, step.rows, n_heads, d_qk, d_v,
                   num_householder, static_cast<uint8_t*>(save_steps), save_step_stride, save_max_steps);
}

Status nemochonk_gdp_mamba2_gate_norm(backend::Stream& stream, const uint16_t* y, int ldy, const uint16_t* z, int ldz,
                                      const uint16_t* o_norm_w, uint16_t* out, int ldo, int tokens, int n_heads,
                                      int d_v, float eps) {
  if (tokens <= 0 || n_heads <= 0 || d_v <= 0) return Status::ok();
  const int width = n_heads * d_v;
  if (!y || !z || !o_norm_w || !out || ldy < width || ldz < width || ldo < width) {
    return invalid_argument("nemochonk_gdp_mamba2_gate_norm: invalid pointers or strides (width=%d)", width);
  }
  const dim3 grid(static_cast<unsigned>(n_heads), static_cast<unsigned>(tokens));
  if (d_v == 64) {
    int m_pad = tokens;
    uint32_t* x_fp4 = nullptr;
    uint32_t* x_sc = nullptr;
#if defined(TS_DEVICE_CUDA)
    if (tokens >= 3 && tokens <= 64) {
      Nvfp4QuantSlot q0{};
      if (nvfp4_quant_cache_slot(stream, out, tokens, width, ldo, &q0, 0) && q0.x_fp4 && q0.x_sc &&
          q0.m_pad >= tokens) {
        m_pad = q0.m_pad;
        x_fp4 = q0.x_fp4;
        x_sc = q0.x_sc;
      }
    }
#endif
    const bool aligned4 = ((ldy & 1) == 0) && ((ldz & 1) == 0) && ((ldo & 1) == 0) &&
                          ((reinterpret_cast<uintptr_t>(y) & 3u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(z) & 3u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(o_norm_w) & 3u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(out) & 3u) == 0u);
    if (!x_fp4 && aligned4) {
      const unsigned blocks = static_cast<unsigned>(backend::div_up(tokens * n_heads, 4));
      return TS_LAUNCH(nemochonk_detail::gdp_mamba2_gate_norm_64_w32_kernel, dim3(blocks), dim3(128), 0, stream, y, ldy,
                       z, ldz, o_norm_w, out, ldo, tokens, n_heads, eps);
    }
    const dim3 grid64(static_cast<unsigned>(n_heads), static_cast<unsigned>(m_pad));
    return TS_LAUNCH(nemochonk_detail::gdp_mamba2_gate_norm_64_kernel, grid64, dim3(64), 0, stream, y, ldy, z, ldz,
                     o_norm_w, out, ldo, tokens, m_pad, n_heads, eps, x_fp4, x_sc);
  }
  return TS_LAUNCH(nemochonk_detail::gdp_mamba2_gate_norm_generic_kernel, grid, dim3(256), 0, stream, y, ldy, z, ldz,
                   o_norm_w, out, ldo, tokens, n_heads, d_v, eps);
}

Status nemochonk_restore_gdp_state(backend::Stream& stream, void* fixed_data, size_t fixed_stride,
                                   const void* save_steps, size_t save_step_stride, size_t state_off,
                                   size_t state_bytes, int save_max_steps, int seq, int row_idx, int m_accepted) {
  if (!fixed_data || !save_steps || state_bytes == 0 || m_accepted < 1 || m_accepted - 1 >= save_max_steps) {
    return Status::ok();
  }
  if (seq < 0 || row_idx < 0) {
    return invalid_argument("nemochonk_restore_gdp_state: negative seq=%d or row_idx=%d", seq, row_idx);
  }
  uint8_t* dst = static_cast<uint8_t*>(fixed_data) + static_cast<size_t>(seq) * fixed_stride + state_off;
  const uint8_t* src = static_cast<const uint8_t*>(save_steps) +
                       (static_cast<size_t>(row_idx) * static_cast<size_t>(save_max_steps) +
                        static_cast<size_t>(m_accepted - 1)) *
                           save_step_stride +
                       state_off;
  if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src) | state_bytes) & 15u) == 0u) {
    const size_t count = state_bytes >> 4;
    const size_t blocks = backend::div_up<size_t>(count, 256);
    const unsigned grid_x = static_cast<unsigned>(blocks > 65535u ? 65535u : blocks);
    return TS_LAUNCH(nemochonk_detail::copy_u32x4_kernel, dim3(grid_x), dim3(256), 0, stream,
                     reinterpret_cast<ts_u32x4*>(dst), reinterpret_cast<const ts_u32x4*>(src), count);
  }
  if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src) | state_bytes) & 3u) == 0u) {
    const size_t count = state_bytes >> 2;
    const size_t blocks = backend::div_up<size_t>(count, 256);
    const unsigned grid_x = static_cast<unsigned>(blocks > 65535u ? 65535u : blocks);
    return TS_LAUNCH(nemochonk_detail::copy_u32_kernel, dim3(grid_x), dim3(256), 0, stream,
                     reinterpret_cast<uint32_t*>(dst), reinterpret_cast<const uint32_t*>(src), count);
  }
  const size_t blocks = backend::div_up<size_t>(state_bytes, 256);
  const unsigned grid_x = static_cast<unsigned>(blocks > 65535u ? 65535u : blocks);
  return TS_LAUNCH(nemochonk_detail::copy_u8_kernel, dim3(grid_x), dim3(256), 0, stream, dst, src, state_bytes);
}

Status nemochonk_clamped_sq_relu(backend::Stream& stream, uint16_t* x, int64_t count, float clamp) {
  if (count <= 0) return Status::ok();
  if (!x || clamp <= 0.0f) {
    return invalid_argument("nemochonk_clamped_sq_relu: invalid pointer or clamp=%g", static_cast<double>(clamp));
  }
  const int64_t blocks = (count + 255) / 256;
  const unsigned grid_x = static_cast<unsigned>(blocks > 65535 ? 65535 : blocks);
  return TS_LAUNCH(nemochonk_detail::clamped_sq_relu_kernel, dim3(grid_x), dim3(256), 0, stream, x, count, clamp);
}

Status nemochonk_add_bf16(backend::Stream& stream, uint16_t* dst, int ldd, const uint16_t* src, int lds, int tokens,
                          int dim) {
  if (tokens <= 0 || dim <= 0) return Status::ok();
  if (!dst || !src || ldd < dim || lds < dim) {
    return invalid_argument("nemochonk_add_bf16: invalid pointers or strides (ldd=%d lds=%d dim=%d)", ldd, lds, dim);
  }
  const unsigned bx = static_cast<unsigned>(backend::div_up(dim, 256));
  return TS_LAUNCH(nemochonk_detail::add_bf16_kernel, dim3(bx, static_cast<unsigned>(tokens)), dim3(256), 0, stream, dst,
                   ldd, src, lds, tokens, dim);
}

Status nemochonk_moe_topk(backend::Stream& stream, const uint16_t* logits, int ldl, const float* router_biases,
                          int32_t* top_idx, float* top_w, int tokens, int num_experts, int topk, float routed_scale) {
  if (tokens <= 0 || num_experts <= 0 || topk <= 0) return Status::ok();
  if (!logits || !top_idx || !top_w || ldl < num_experts || topk > num_experts || topk > 32) {
    return invalid_argument("nemochonk_moe_topk: invalid arguments (num_experts=%d topk=%d ldl=%d)", num_experts, topk,
                            ldl);
  }
  nemochonk_detail::mxfp4_grouped_scratch().invalidate_grouped();
  return TS_LAUNCH(nemochonk_detail::moe_topk_kernel, dim3(static_cast<unsigned>(tokens)), dim3(256), 0, stream, logits,
                   ldl, router_biases, top_idx, top_w, tokens, num_experts, topk, routed_scale);
}

namespace {

inline bool mxfp4_use_bm32(int tokens) {
#if defined(TWOSTROKE_HAVE_CUDA)
  return (nemochonk_detail::current_device_sm_count() > 64) ? (tokens < 512) : (tokens <= 1024);
#else
  return tokens <= 1024;
#endif
}

Status run_mxfp4_group_build(backend::Stream& stream, const int32_t* top_idx, int total_tk,
                             nemochonk_detail::Mxfp4GroupedScratch& sc, int grouped_bm) {
  const unsigned hist_blk = static_cast<unsigned>(backend::div_up(total_tk, 256));
  TS_RETURN_IF_ERROR(TS_LAUNCH(nemochonk_detail::mxfp4_group_hist_kernel, dim3(hist_blk), dim3(256), 0, stream,
                               top_idx, total_tk, sc.counts));
  if (grouped_bm == 32) {
    TS_RETURN_IF_ERROR(TS_LAUNCH(nemochonk_detail::mxfp4_group_build_tiles_kernel<32>, dim3(1u), dim3(256), 0, stream,
                                 sc.counts, sc.cursors, sc.tile_expert, sc.tile_start, sc.tile_len, sc.d_total_tiles,
                                 sc.cap_tiles));
  } else {
    TS_RETURN_IF_ERROR(TS_LAUNCH(nemochonk_detail::mxfp4_group_build_tiles_kernel<64>, dim3(1u), dim3(256), 0, stream,
                                 sc.counts, sc.cursors, sc.tile_expert, sc.tile_start, sc.tile_len, sc.d_total_tiles,
                                 sc.cap_tiles));
  }
  return TS_LAUNCH(nemochonk_detail::mxfp4_group_scatter_kernel, dim3(hist_blk), dim3(256), 0, stream,
                   top_idx, total_tk, sc.cursors, sc.sorted_tk);
}

}  // namespace

Status nemochonk_mxfp4_moe_w1_act(backend::Stream& stream, const uint16_t* x_lat, int ldx, const uint8_t* w1_u8,
                                  const uint8_t* w1_scale_u8, const int32_t* top_idx, uint16_t* mid, int tokens,
                                  int topk, int expert_hidden, int latent_dim, float clamp) {
  if (tokens <= 0 || topk <= 0 || expert_hidden <= 0 || latent_dim <= 0) return Status::ok();
  if (!x_lat || !w1_u8 || !w1_scale_u8 || !top_idx || !mid || ldx < latent_dim || (latent_dim & 31) != 0 ||
      clamp <= 0.0f) {
    return invalid_argument("nemochonk_mxfp4_moe_w1_act: invalid arguments (latent_dim=%d ldx=%d clamp=%g)", latent_dim,
                            ldx, static_cast<double>(clamp));
  }
  // Prefill (tokens >= 32): expert-grouped tiled MXFP4 WMMA/MMA GEMM (BM=32 for tokens < 512 on CUDA or <= 1024 on HIP, BM=64 above).
  const int total_tk = tokens * topk;
  if (tokens >= 32 && nemochonk_detail::mxfp4_grouped_scratch().ensure(stream, total_tk, 0)) {
    auto& sc = nemochonk_detail::mxfp4_grouped_scratch();
    const bool use_bm32 = mxfp4_use_bm32(tokens);
    const int grouped_bm = use_bm32 ? 32 : 64;
    sc.invalidate_grouped();
    TS_RETURN_IF_ERROR(run_mxfp4_group_build(stream, top_idx, total_tk, sc, grouped_bm));
    sc.mark_grouped(&stream, top_idx, tokens, topk, grouped_bm);
    const int est_tiles = total_tk / grouped_bm + 512;
    const unsigned gy = static_cast<unsigned>(total_tk < est_tiles ? total_tk : (est_tiles > 4096 ? 4096 : est_tiles));
    if (tokens >= 64 && expert_hidden >= 256) {
      const unsigned gx = static_cast<unsigned>(backend::div_up(expert_hidden, 128));
      if (use_bm32) {
        return TS_LAUNCH(nemochonk_detail::mxfp4_moe_w1_act_grouped_bn128_kernel<32>, dim3(gx, gy), dim3(256), 0,
                         stream, x_lat, ldx, w1_u8, w1_scale_u8, sc.sorted_tk, sc.tile_expert, sc.tile_start,
                         sc.tile_len, sc.d_total_tiles, mid, topk, expert_hidden, latent_dim, clamp);
      }
      return TS_LAUNCH(nemochonk_detail::mxfp4_moe_w1_act_grouped_bn128_kernel<64>, dim3(gx, gy), dim3(256), 0, stream,
                       x_lat, ldx, w1_u8, w1_scale_u8, sc.sorted_tk, sc.tile_expert, sc.tile_start, sc.tile_len,
                       sc.d_total_tiles, mid, topk, expert_hidden, latent_dim, clamp);
    }
    const unsigned gx = static_cast<unsigned>(backend::div_up(expert_hidden, 64));
    if (use_bm32) {
      return TS_LAUNCH(nemochonk_detail::mxfp4_moe_w1_act_grouped_kernel<32>, dim3(gx, gy), dim3(256), 0, stream, x_lat,
                       ldx, w1_u8, w1_scale_u8, sc.sorted_tk, sc.tile_expert, sc.tile_start, sc.tile_len,
                       sc.d_total_tiles, mid, topk, expert_hidden, latent_dim, clamp);
    }
    return TS_LAUNCH(nemochonk_detail::mxfp4_moe_w1_act_grouped_kernel<64>, dim3(gx, gy), dim3(256), 0, stream, x_lat,
                     ldx, w1_u8, w1_scale_u8, sc.sorted_tk, sc.tile_expert, sc.tile_start, sc.tile_len,
                     sc.d_total_tiles, mid, topk, expert_hidden, latent_dim, clamp);
  }
  if (nemochonk_detail::current_device_sm_count() <= 64 &&
      tokens >= 2 && tokens < 32 && total_tk <= 1024 && latent_dim <= 1024 &&
      ((reinterpret_cast<uintptr_t>(w1_u8) & 15u) == 0u) && (((latent_dim >> 1) & 15) == 0) &&
      nemochonk_detail::mxfp4_grouped_scratch().ensure(stream, total_tk, 0)) {
    auto& sc = nemochonk_detail::mxfp4_grouped_scratch();
    sc.invalidate_grouped();
    TS_RETURN_IF_ERROR(TS_LAUNCH(nemochonk_detail::mxfp4_small_group_kernel, dim3(1u), dim3(256), 0, stream, top_idx,
                                 total_tk, sc.sorted_tk, sc.tile_expert, sc.tile_start, sc.tile_len,
                                 sc.d_total_tiles));
    sc.mark_grouped(&stream, top_idx, tokens, topk, 4);
    const unsigned bx = static_cast<unsigned>(backend::div_up(expert_hidden, 64));
    const unsigned by = static_cast<unsigned>(total_tk);
    return TS_LAUNCH(nemochonk_detail::mxfp4_moe_w1_act_small_grouped_kernel, dim3(bx, by), dim3(256), 0, stream, x_lat,
                     ldx, w1_u8, w1_scale_u8, sc.sorted_tk, sc.tile_expert, sc.tile_start, sc.tile_len,
                     sc.d_total_tiles, mid, topk, expert_hidden, latent_dim, clamp);
  }
  const unsigned bx = static_cast<unsigned>(backend::div_up(expert_hidden, 64));
  const unsigned by = static_cast<unsigned>(total_tk);
  return TS_LAUNCH(nemochonk_detail::mxfp4_moe_w1_act_kernel, dim3(bx, by), dim3(256), 0, stream, x_lat, ldx, w1_u8,
                   w1_scale_u8, top_idx, mid, tokens, topk, expert_hidden, latent_dim, clamp);
}

Status nemochonk_mxfp4_prealloc(backend::Stream& stream, int max_tokens, int latent_dim) {
  if (max_tokens <= 0 || latent_dim <= 0) return Status::ok();
  const int capped_tok = std::max(max_tokens, 16);
  const size_t need = static_cast<size_t>(capped_tok) * static_cast<size_t>(latent_dim);
  auto& sc = nemochonk_detail::mxfp4_grouped_scratch();
  if (!sc.ensure(stream, capped_tok * 32, need) || !sc.ensure_decode_w2(stream, need, capped_tok) ||
      !sc.ensure_q8_scratch(stream, 16, std::max(4096, latent_dim))) {
    return resource_exhausted("nemochonk_mxfp4_prealloc: failed to allocate MXFP4/Q8 scratch");
  }
  const int gdp_chunks = std::min(backend::div_up(capped_tok, 16), gdp_chunk_slab_cap());
  const size_t gdp_need_bytes = gdp_chunk_scratch_bytes(static_cast<size_t>(gdp_chunks) * 24u);
  (void)sc.ensure_gdp_chunk(stream, gdp_need_bytes);
  return Status::ok();
}

Status nemochonk_mxfp4_moe_w2_reduce(backend::Stream& stream, const uint16_t* mid, const uint8_t* w2_u8,
                                     const uint8_t* w2_scale_u8, const int32_t* top_idx, const float* top_w,
                                     uint16_t* out_lat, int ldo, int tokens, int topk, int latent_dim,
                                     int expert_hidden, const uint16_t* rms_norm_w, float rms_eps) {
  if (tokens <= 0 || topk <= 0 || latent_dim <= 0 || expert_hidden <= 0) return Status::ok();
  if (!mid || !w2_u8 || !w2_scale_u8 || !top_idx || !top_w || !out_lat || ldo < latent_dim ||
      (expert_hidden & 31) != 0) {
    return invalid_argument("nemochonk_mxfp4_moe_w2_reduce: invalid arguments (expert_hidden=%d ldo=%d latent_dim=%d)",
                            expert_hidden, ldo, latent_dim);
  }
  const int total_tk = tokens * topk;
  const size_t out_elems = static_cast<size_t>(tokens) * static_cast<size_t>(latent_dim);
  if (tokens >= 32 && nemochonk_detail::mxfp4_grouped_scratch().ensure(stream, total_tk, out_elems)) {
    auto& sc = nemochonk_detail::mxfp4_grouped_scratch();
    const bool use_bm32 = mxfp4_use_bm32(tokens);
    const int grouped_bm = use_bm32 ? 32 : 64;
    if (!sc.consume_grouped(&stream, top_idx, tokens, topk, grouped_bm)) {
      TS_RETURN_IF_ERROR(run_mxfp4_group_build(stream, top_idx, total_tk, sc, grouped_bm));
    }
    const int est_tiles = total_tk / grouped_bm + 512;
    const unsigned gy =
        static_cast<unsigned>(total_tk < est_tiles ? total_tk : (est_tiles > 4096 ? 4096 : est_tiles));
#if defined(TS_DEVICE_HIP)
    float* partial_f32 = sc.ensure_partial_w2(stream, total_tk, latent_dim) ? sc.partial_w2_f32 : nullptr;
#else
    float* partial_f32 = nullptr;
#endif
#if defined(TS_DEVICE_HIP)
    if ((use_bm32 || nemochonk_detail::current_dev_is_gfx11_or_small_sm()) && expert_hidden >= 128 &&
        (expert_hidden & 127) == 0 && latent_dim >= 64) {
      const unsigned gx = static_cast<unsigned>(backend::div_up(latent_dim, 64));
      if (use_bm32) {
        TS_RETURN_IF_ERROR(TS_LAUNCH(nemochonk_detail::mxfp4_moe_w2_grouped_bn64_bk128_kernel<32>, dim3(gx, gy),
                                     dim3(256), 0, stream, mid, w2_u8, w2_scale_u8, top_w, sc.sorted_tk, sc.tile_expert,
                                     sc.tile_start, sc.tile_len, sc.d_total_tiles, sc.out_f32, partial_f32, topk,
                                     latent_dim, expert_hidden));
      } else {
        TS_RETURN_IF_ERROR(TS_LAUNCH(nemochonk_detail::mxfp4_moe_w2_grouped_bn64_bk128_kernel<64>, dim3(gx, gy),
                                     dim3(256), 0, stream, mid, w2_u8, w2_scale_u8, top_w, sc.sorted_tk, sc.tile_expert,
                                     sc.tile_start, sc.tile_len, sc.d_total_tiles, sc.out_f32, partial_f32, topk,
                                     latent_dim, expert_hidden));
      }
    } else
#endif
    if (tokens >= 64 && latent_dim >= 256) {
      const unsigned gx = static_cast<unsigned>(backend::div_up(latent_dim, 128));
      if (use_bm32) {
        TS_RETURN_IF_ERROR(TS_LAUNCH(nemochonk_detail::mxfp4_moe_w2_grouped_bn128_kernel<nemochonk_detail::kW2RowBM32>,
                                     dim3(gx, gy), dim3(256), 0, stream, mid, w2_u8, w2_scale_u8, top_w, sc.sorted_tk,
                                     sc.tile_expert, sc.tile_start, sc.tile_len, sc.d_total_tiles, sc.out_f32,
                                     partial_f32, topk, latent_dim, expert_hidden));
      } else {
        TS_RETURN_IF_ERROR(TS_LAUNCH(nemochonk_detail::mxfp4_moe_w2_grouped_bn128_kernel<nemochonk_detail::kW2RowBM64>,
                                     dim3(gx, gy), dim3(256), 0, stream, mid, w2_u8, w2_scale_u8, top_w, sc.sorted_tk,
                                     sc.tile_expert, sc.tile_start, sc.tile_len, sc.d_total_tiles, sc.out_f32,
                                     partial_f32, topk, latent_dim, expert_hidden));
      }
    } else {
      const unsigned gx = static_cast<unsigned>(backend::div_up(latent_dim, 64));
      if (use_bm32) {
        TS_RETURN_IF_ERROR(TS_LAUNCH(nemochonk_detail::mxfp4_moe_w2_grouped_kernel<nemochonk_detail::kW2RowBM32>,
                                     dim3(gx, gy), dim3(256), 0, stream, mid, w2_u8, w2_scale_u8, top_w, sc.sorted_tk,
                                     sc.tile_expert, sc.tile_start, sc.tile_len, sc.d_total_tiles, sc.out_f32,
                                     partial_f32, topk, latent_dim, expert_hidden));
      } else {
        TS_RETURN_IF_ERROR(TS_LAUNCH(nemochonk_detail::mxfp4_moe_w2_grouped_kernel<nemochonk_detail::kW2RowBM64>,
                                     dim3(gx, gy), dim3(256), 0, stream, mid, w2_u8, w2_scale_u8, top_w, sc.sorted_tk,
                                     sc.tile_expert, sc.tile_start, sc.tile_len, sc.d_total_tiles, sc.out_f32,
                                     partial_f32, topk, latent_dim, expert_hidden));
      }
    }
    if (partial_f32) {
      if (rms_norm_w) {
        return TS_LAUNCH(nemochonk_detail::reduce_topk_f32_to_bf16_rmsnorm_rows_kernel,
                         dim3(static_cast<unsigned>(tokens)), dim3(256), 0, stream, partial_f32, top_idx, out_lat, ldo,
                         rms_norm_w, tokens, topk, latent_dim, rms_eps);
      }
      const unsigned ex = static_cast<unsigned>(backend::div_up(latent_dim, 256));
      return TS_LAUNCH(nemochonk_detail::reduce_topk_f32_to_bf16_rows_kernel, dim3(ex, static_cast<unsigned>(tokens)),
                       dim3(256), 0, stream, partial_f32, top_idx, out_lat, ldo, tokens, topk, latent_dim);
    }
    if (rms_norm_w) {
      return TS_LAUNCH(nemochonk_detail::f32_to_bf16_rmsnorm_rows_kernel, dim3(static_cast<unsigned>(tokens)),
                       dim3(256), 0, stream, sc.out_f32, out_lat, ldo, rms_norm_w, tokens, latent_dim, rms_eps);
    }
    const unsigned ex = static_cast<unsigned>(backend::div_up(latent_dim, 256));
    return TS_LAUNCH(nemochonk_detail::f32_to_bf16_rows_kernel, dim3(ex, static_cast<unsigned>(tokens)), dim3(256), 0,
                     stream, sc.out_f32, out_lat, ldo, tokens, latent_dim);
  }
  auto& sc = nemochonk_detail::mxfp4_grouped_scratch();
  if (sc.ensure_decode_w2(stream, out_elems, tokens)) {
#if defined(TWOSTROKE_HAVE_HIP)
    constexpr int kW2RowsPerWarp = 1;
#else
    constexpr int kW2RowsPerWarp = 4;
#endif
    const unsigned bx = static_cast<unsigned>(backend::div_up(latent_dim, kW2RowsPerWarp * (256 / TS_WARP_SIZE)));
    return TS_LAUNCH(nemochonk_detail::mxfp4_moe_w2_decode_atomic_kernel<kW2RowsPerWarp>,
                     dim3(bx, static_cast<unsigned>(topk), static_cast<unsigned>(tokens)), dim3(256), 0, stream, mid,
                     w2_u8, w2_scale_u8, top_idx, top_w, sc.out_f32, sc.done_cnt, out_lat, ldo, rms_norm_w, rms_eps,
                     tokens, topk, latent_dim, expert_hidden);
  }
  const unsigned bx = static_cast<unsigned>(backend::div_up(latent_dim, 256 / TS_WARP_SIZE));
  const unsigned by = static_cast<unsigned>(tokens);
  TS_RETURN_IF_ERROR(TS_LAUNCH(nemochonk_detail::mxfp4_moe_w2_reduce_kernel, dim3(bx, by), dim3(256), 0, stream, mid,
                               w2_u8, w2_scale_u8, top_idx, top_w, out_lat, ldo, tokens, topk, latent_dim,
                               expert_hidden));
  if (rms_norm_w) {
    return TS_LAUNCH(nemochonk_detail::bf16_rmsnorm_inplace_rows_kernel, dim3(static_cast<unsigned>(tokens)),
                     dim3(256), 0, stream, out_lat, ldo, rms_norm_w, tokens, latent_dim, rms_eps);
  }
  return Status::ok();
}

#if defined(TWOSTROKE_HAVE_HIP) || defined(TWOSTROKE_HAVE_CUDA)
Status nemochonk_mxfp4_repack_w2_colmajor(backend::Stream& stream, uint8_t* w2_u8, uint8_t* w2_scale_u8,
                                          int num_experts, int latent_dim, int expert_hidden) {
  if (num_experts <= 0) return Status::ok();
  if (!w2_u8 || !w2_scale_u8 || latent_dim <= 0 || expert_hidden <= 0 || (latent_dim % 32) != 0 ||
      (expert_hidden % 32) != 0) {
    return invalid_argument(
        "nemochonk_mxfp4_repack_w2_colmajor: invalid arguments (num_experts=%d latent_dim=%d expert_hidden=%d)",
        num_experts, latent_dim, expert_hidden);
  }
  if (nemochonk_detail::Mxfp4GroupedScratch::stream_is_capturing(stream)) {
    return invalid_argument("nemochonk_mxfp4_repack_w2_colmajor: cannot run during stream graph capture");
  }

  const size_t code_per_e = static_cast<size_t>(latent_dim) * static_cast<size_t>(expert_hidden >> 1);
  const size_t scale_per_e = static_cast<size_t>(latent_dim) * static_cast<size_t>(expert_hidden >> 5);
  const size_t bytes_per_e = code_per_e + scale_per_e;
  const int max_batch_e = static_cast<int>((size_t{32} << 20) / bytes_per_e);
  const int batch_e = std::min(num_experts, std::max(1, std::min(16, max_batch_e)));
  const size_t tmp_code_bytes = static_cast<size_t>(batch_e) * code_per_e;
  const size_t tmp_scale_bytes = static_cast<size_t>(batch_e) * scale_per_e;
  const size_t tmp_scale_off = (tmp_code_bytes + 255u) & ~size_t{255u};

  void* tmp_raw = nullptr;
  if (!nemochonk_detail::Mxfp4GroupedScratch::dev_alloc(&tmp_raw, tmp_scale_off + tmp_scale_bytes)) {
    return resource_exhausted("nemochonk_mxfp4_repack_w2_colmajor: failed to allocate %zu byte temp buffer",
                              tmp_scale_off + tmp_scale_bytes);
  }
  uint8_t* tmp_code = static_cast<uint8_t*>(tmp_raw);
  uint8_t* tmp_scale = tmp_code + tmp_scale_off;

  const int k_grp = expert_hidden >> 5;
  const bool fast_128 = ((latent_dim & 127) == 0) && ((expert_hidden & 127) == 0) &&
                        ((reinterpret_cast<uintptr_t>(w2_u8) & 3u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(tmp_code) & 3u) == 0u);

  Status st = Status::ok();
  for (int e_base = 0; e_base < num_experts && st.is_ok(); e_base += batch_e) {
    const int cur_e = std::min(batch_e, num_experts - e_base);
    if (fast_128) {
      st = TS_LAUNCH(nemochonk_detail::repack_w2_codes_128_to_tmp_kernel,
                     dim3(static_cast<unsigned>(expert_hidden / 128), static_cast<unsigned>(latent_dim / 128),
                          static_cast<unsigned>(cur_e)),
                     dim3(256), 0, stream, w2_u8, tmp_code, e_base, latent_dim, expert_hidden);
    } else {
      st = TS_LAUNCH(nemochonk_detail::repack_w2_codes_fallback_kernel,
                     dim3(static_cast<unsigned>(backend::div_up(expert_hidden >> 1, 32)),
                          static_cast<unsigned>(backend::div_up(latent_dim >> 1, 8)), static_cast<unsigned>(cur_e)),
                     dim3(256), 0, stream, w2_u8, tmp_code, e_base, latent_dim, expert_hidden);
    }
    if (!st.is_ok()) break;

    st = TS_LAUNCH(nemochonk_detail::repack_w2_scales_to_tmp_kernel,
                   dim3(static_cast<unsigned>(backend::div_up(k_grp, 32)),
                        static_cast<unsigned>(backend::div_up(latent_dim, 32)), static_cast<unsigned>(cur_e)),
                   dim3(256), 0, stream, w2_scale_u8, tmp_scale, e_base, latent_dim, k_grp);
    if (!st.is_ok()) break;

    const size_t cur_code_bytes = static_cast<size_t>(cur_e) * code_per_e;
    const size_t cur_scale_bytes = static_cast<size_t>(cur_e) * scale_per_e;
    if (!nemochonk_detail::Mxfp4GroupedScratch::dev_memcpy_d2d_async(
            w2_u8 + static_cast<size_t>(e_base) * code_per_e, tmp_code, cur_code_bytes, stream) ||
        !nemochonk_detail::Mxfp4GroupedScratch::dev_memcpy_d2d_async(
            w2_scale_u8 + static_cast<size_t>(e_base) * scale_per_e, tmp_scale, cur_scale_bytes, stream)) {
      st = device_error("nemochonk_mxfp4_repack_w2_colmajor: async D2D copy failed");
      break;
    }
  }

  Status sync_st = stream.synchronize();
  nemochonk_detail::Mxfp4GroupedScratch::dev_free(tmp_raw);
  if (!st.is_ok()) return st;
  return sync_st;
}

Status nemochonk_mxfp4_moe_w2_reduce_colmajor(backend::Stream& stream, const uint16_t* mid, const uint8_t* w2_col_u8,
                                              const uint8_t* w2_col_scale_u8, const int32_t* top_idx,
                                              const float* top_w, uint16_t* out_lat, int ldo, int tokens, int topk,
                                              int latent_dim, int expert_hidden, const uint16_t* rms_norm_w,
                                              float rms_eps) {
  if (tokens <= 0 || topk <= 0 || latent_dim <= 0 || expert_hidden <= 0) return Status::ok();
  if (!mid || !w2_col_u8 || !w2_col_scale_u8 || !top_idx || !top_w || !out_lat || ldo < latent_dim ||
      (latent_dim & 31) != 0 || (expert_hidden & 31) != 0) {
    return invalid_argument(
        "nemochonk_mxfp4_moe_w2_reduce_colmajor: invalid arguments (expert_hidden=%d ldo=%d latent_dim=%d)",
        expert_hidden, ldo, latent_dim);
  }
  const int total_tk = tokens * topk;
  const size_t out_elems = static_cast<size_t>(tokens) * static_cast<size_t>(latent_dim);
  if (tokens >= 32 && nemochonk_detail::mxfp4_grouped_scratch().ensure(stream, total_tk, out_elems)) {
    auto& sc = nemochonk_detail::mxfp4_grouped_scratch();
    const bool use_bm32 = mxfp4_use_bm32(tokens);
    const int grouped_bm = use_bm32 ? 32 : 64;
    if (!sc.consume_grouped(&stream, top_idx, tokens, topk, grouped_bm)) {
      TS_RETURN_IF_ERROR(run_mxfp4_group_build(stream, top_idx, total_tk, sc, grouped_bm));
    }
    const int est_tiles = total_tk / grouped_bm + 512;
    const unsigned gy =
        static_cast<unsigned>(total_tk < est_tiles ? total_tk : (est_tiles > 4096 ? 4096 : est_tiles));
#if defined(TS_DEVICE_HIP)
    float* partial_f32 = sc.ensure_partial_w2(stream, total_tk, latent_dim) ? sc.partial_w2_f32 : nullptr;
#else
    float* partial_f32 = nullptr;
#endif
    if (tokens >= 64 && latent_dim >= 256) {
      const unsigned gx = static_cast<unsigned>(backend::div_up(latent_dim, 128));
      if (use_bm32) {
        TS_RETURN_IF_ERROR(TS_LAUNCH(nemochonk_detail::mxfp4_moe_w2_grouped_bn128_kernel<nemochonk_detail::kW2ColBM32>,
                                     dim3(gx, gy), dim3(256), 0, stream, mid, w2_col_u8, w2_col_scale_u8, top_w,
                                     sc.sorted_tk, sc.tile_expert, sc.tile_start, sc.tile_len, sc.d_total_tiles,
                                     sc.out_f32, partial_f32, topk, latent_dim, expert_hidden));
      } else {
        TS_RETURN_IF_ERROR(TS_LAUNCH(nemochonk_detail::mxfp4_moe_w2_grouped_bn128_kernel<nemochonk_detail::kW2ColBM64>,
                                     dim3(gx, gy), dim3(256), 0, stream, mid, w2_col_u8, w2_col_scale_u8, top_w,
                                     sc.sorted_tk, sc.tile_expert, sc.tile_start, sc.tile_len, sc.d_total_tiles,
                                     sc.out_f32, partial_f32, topk, latent_dim, expert_hidden));
      }
    } else {
      const unsigned gx = static_cast<unsigned>(backend::div_up(latent_dim, 64));
      if (use_bm32) {
        TS_RETURN_IF_ERROR(TS_LAUNCH(nemochonk_detail::mxfp4_moe_w2_grouped_kernel<nemochonk_detail::kW2ColBM32>,
                                     dim3(gx, gy), dim3(256), 0, stream, mid, w2_col_u8, w2_col_scale_u8, top_w,
                                     sc.sorted_tk, sc.tile_expert, sc.tile_start, sc.tile_len, sc.d_total_tiles,
                                     sc.out_f32, partial_f32, topk, latent_dim, expert_hidden));
      } else {
        TS_RETURN_IF_ERROR(TS_LAUNCH(nemochonk_detail::mxfp4_moe_w2_grouped_kernel<nemochonk_detail::kW2ColBM64>,
                                     dim3(gx, gy), dim3(256), 0, stream, mid, w2_col_u8, w2_col_scale_u8, top_w,
                                     sc.sorted_tk, sc.tile_expert, sc.tile_start, sc.tile_len, sc.d_total_tiles,
                                     sc.out_f32, partial_f32, topk, latent_dim, expert_hidden));
      }
    }
    if (partial_f32) {
      if (rms_norm_w) {
        return TS_LAUNCH(nemochonk_detail::reduce_topk_f32_to_bf16_rmsnorm_rows_kernel,
                         dim3(static_cast<unsigned>(tokens)), dim3(256), 0, stream, partial_f32, top_idx, out_lat, ldo,
                         rms_norm_w, tokens, topk, latent_dim, rms_eps);
      }
      const unsigned ex = static_cast<unsigned>(backend::div_up(latent_dim, 256));
      return TS_LAUNCH(nemochonk_detail::reduce_topk_f32_to_bf16_rows_kernel, dim3(ex, static_cast<unsigned>(tokens)),
                       dim3(256), 0, stream, partial_f32, top_idx, out_lat, ldo, tokens, topk, latent_dim);
    }
    if (rms_norm_w) {
      return TS_LAUNCH(nemochonk_detail::f32_to_bf16_rmsnorm_rows_kernel, dim3(static_cast<unsigned>(tokens)),
                       dim3(256), 0, stream, sc.out_f32, out_lat, ldo, rms_norm_w, tokens, latent_dim, rms_eps);
    }
    const unsigned ex = static_cast<unsigned>(backend::div_up(latent_dim, 256));
    return TS_LAUNCH(nemochonk_detail::f32_to_bf16_rows_kernel, dim3(ex, static_cast<unsigned>(tokens)), dim3(256), 0,
                     stream, sc.out_f32, out_lat, ldo, tokens, latent_dim);
  }
  auto& sc = nemochonk_detail::mxfp4_grouped_scratch();
#if defined(TS_DEVICE_HIP)
  static const bool disable_w2_small_grouped = []() {
    const char* v = std::getenv("TS_DISABLE_W2_SMALL_GROUPED");
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
  }();
  if (nemochonk_detail::current_device_sm_count() <= 64 && tokens >= 2 && tokens <= 3 && total_tk <= 1024 &&
      !disable_w2_small_grouped && sc.ensure(stream, total_tk, out_elems)) {
    if (!sc.consume_grouped(&stream, top_idx, tokens, topk, 4)) {
      TS_RETURN_IF_ERROR(TS_LAUNCH(nemochonk_detail::mxfp4_small_group_kernel, dim3(1u), dim3(256), 0, stream, top_idx,
                                   total_tk, sc.sorted_tk, sc.tile_expert, sc.tile_start, sc.tile_len,
                                   sc.d_total_tiles));
    }
    const int k_grp = expert_hidden >> 5;
#if defined(TWOSTROKE_HAVE_CUDA)
    const int k_splits = std::min(k_grp, (tokens <= 4) ? 2 : 1);
#else
    const int k_splits = std::min(k_grp, (tokens <= 2) ? 8 : ((tokens <= 4) ? 4 : 2));
#endif
    const int n_tiles = backend::div_up(latent_dim, 768);
    TS_RETURN_IF_ERROR(TS_LAUNCH(nemochonk_detail::mxfp4_moe_w2_small_grouped_colmajor_kernel,
                                 dim3(static_cast<unsigned>(k_splits * n_tiles), static_cast<unsigned>(total_tk)),
                                 dim3(96), 0, stream, mid, w2_col_u8, w2_col_scale_u8, top_w, sc.sorted_tk,
                                 sc.tile_expert, sc.tile_start, sc.tile_len, sc.d_total_tiles, sc.out_f32, topk,
                                 latent_dim, expert_hidden, k_splits));
    if (rms_norm_w) {
      return TS_LAUNCH(nemochonk_detail::f32_to_bf16_rmsnorm_rows_kernel, dim3(static_cast<unsigned>(tokens)),
                       dim3(256), 0, stream, sc.out_f32, out_lat, ldo, rms_norm_w, tokens, latent_dim, rms_eps);
    }
    const unsigned ex = static_cast<unsigned>(backend::div_up(latent_dim, 256));
    return TS_LAUNCH(nemochonk_detail::f32_to_bf16_rows_kernel, dim3(ex, static_cast<unsigned>(tokens)), dim3(256), 0,
                     stream, sc.out_f32, out_lat, ldo, tokens, latent_dim);
  }
#endif
  if (sc.ensure_decode_w2(stream, out_elems, tokens)) {
    const int k_grp = expert_hidden >> 5;
#if defined(TWOSTROKE_HAVE_CUDA)
    const int sm_count = nemochonk_detail::current_device_sm_count();
    const int k_splits =
        std::min(k_grp, (sm_count >= 96) ? ((tokens <= 2) ? 32 : ((tokens <= 4) ? 16 : 8))
                                         : ((tokens == 1) ? 4 : ((tokens <= 4) ? 2 : 1)));
#else
    const int k_splits = std::min(k_grp, (tokens <= 2) ? 8 : ((tokens <= 4) ? 4 : 2));
#endif
    const int n_tiles = backend::div_up(latent_dim, 768);
    return TS_LAUNCH(nemochonk_detail::mxfp4_moe_w2_decode_sparse_colmajor_kernel,
                     dim3(static_cast<unsigned>(k_splits * n_tiles), static_cast<unsigned>(topk),
                          static_cast<unsigned>(tokens)),
                     dim3(96), 0, stream, mid, w2_col_u8, w2_col_scale_u8, top_idx, top_w, sc.out_f32, sc.done_cnt,
                     out_lat, ldo, rms_norm_w, rms_eps, tokens, topk, latent_dim, expert_hidden, k_splits);
  }
  const unsigned bx = static_cast<unsigned>(backend::div_up(latent_dim, 768));
  const unsigned by = static_cast<unsigned>(tokens);
  TS_RETURN_IF_ERROR(TS_LAUNCH(nemochonk_detail::mxfp4_moe_w2_reduce_colmajor_noatomic_kernel, dim3(bx, by), dim3(96),
                               0, stream, mid, w2_col_u8, w2_col_scale_u8, top_idx, top_w, out_lat, ldo, tokens, topk,
                               latent_dim, expert_hidden));
  if (rms_norm_w) {
    return TS_LAUNCH(nemochonk_detail::bf16_rmsnorm_inplace_rows_kernel, dim3(static_cast<unsigned>(tokens)),
                     dim3(256), 0, stream, out_lat, ldo, rms_norm_w, tokens, latent_dim, rms_eps);
  }
  return Status::ok();
}
#endif

Status nemochonk_q8_0_linear_f32(backend::Stream& stream, const uint16_t* x, int ldx, const uint8_t* w_q8_0, float* out,
                                 int ldo, int tokens, int out_rows, int in_dim) {
  if (tokens <= 0 || out_rows <= 0 || in_dim <= 0) return Status::ok();
  if (!x || !w_q8_0 || !out || ldx < in_dim || ldo < out_rows || (in_dim & 31) != 0) {
    return invalid_argument("nemochonk_q8_0_linear_f32: invalid arguments (out_rows=%d in_dim=%d ldx=%d ldo=%d)",
                            out_rows, in_dim, ldx, ldo);
  }
  if (tokens == 1 && in_dim <= 4096) {
    const unsigned bx = static_cast<unsigned>(backend::div_up(out_rows, 4 * (256 / TS_WARP_SIZE)));
    return TS_LAUNCH(nemochonk_detail::q8_0_linear_f32_b1_kernel, dim3(bx), dim3(256), 0, stream, x, w_q8_0, out,
                     out_rows, in_dim);
  }
  if (tokens >= 2 && tokens <= 16) {
    auto& sc = nemochonk_detail::mxfp4_grouped_scratch();
    if (sc.ensure_q8_scratch(stream, tokens, in_dim)) {
      TS_RETURN_IF_ERROR(TS_LAUNCH(nemochonk_detail::q8_0_quant_x_kernel, dim3(static_cast<unsigned>(tokens)),
                                   dim3(256), 0, stream, x, ldx, sc.q8_xq, sc.q8_xs, tokens, in_dim));
      if (tokens <= 4) {
        const unsigned bx = static_cast<unsigned>(backend::div_up(out_rows, 4 * (256 / TS_WARP_SIZE)));
        return TS_LAUNCH(nemochonk_detail::q8_0_linear_f32_bn_kernel<4>, dim3(bx), dim3(256), 0, stream, sc.q8_xq,
                         sc.q8_xs, w_q8_0, out, ldo, tokens, out_rows, in_dim);
      }
      if (tokens <= 8) {
        const unsigned bx = static_cast<unsigned>(backend::div_up(out_rows, 2 * (256 / TS_WARP_SIZE)));
        return TS_LAUNCH(nemochonk_detail::q8_0_linear_f32_bn_kernel<8>, dim3(bx), dim3(256), 0, stream, sc.q8_xq,
                         sc.q8_xs, w_q8_0, out, ldo, tokens, out_rows, in_dim);
      }
      const unsigned bx = static_cast<unsigned>(backend::div_up(out_rows, 2 * (256 / TS_WARP_SIZE)));
      return TS_LAUNCH(nemochonk_detail::q8_0_linear_f32_bn_kernel<16>, dim3(bx), dim3(256), 0, stream, sc.q8_xq,
                       sc.q8_xs, w_q8_0, out, ldo, tokens, out_rows, in_dim);
    }
  }
  const unsigned bx = static_cast<unsigned>(backend::div_up(out_rows, 256 / TS_WARP_SIZE));
  const unsigned by = static_cast<unsigned>(backend::div_up(tokens, 4));
  return TS_LAUNCH(nemochonk_detail::q8_0_linear_f32_kernel, dim3(bx, by), dim3(256), 0, stream, x, ldx, w_q8_0, out,
                   ldo, tokens, out_rows, in_dim);
}

Status nemochonk_q8_0_split_linear_f32(backend::Stream& stream, const uint16_t* x, int ldx, const int8_t* w_codes,
                                       const uint16_t* w_scales, float* out, int ldo, int tokens, int out_rows,
                                       int in_dim) {
  if (tokens <= 0 || out_rows <= 0 || in_dim <= 0) return Status::ok();
  if (!x || !w_codes || !w_scales || !out || ldx < in_dim || ldo < out_rows || (in_dim & 31) != 0) {
    return invalid_argument("nemochonk_q8_0_split_linear_f32: invalid arguments (out_rows=%d in_dim=%d ldx=%d ldo=%d)",
                            out_rows, in_dim, ldx, ldo);
  }
  if (tokens == 1 && in_dim <= 4096) {
    if (out_rows <= 65536 && nemochonk_detail::current_device_sm_count() >= 96) {
      const unsigned bx = static_cast<unsigned>(backend::div_up(out_rows, 4 * 4));
      return TS_LAUNCH(nemochonk_detail::q8_0_split_linear_f32_b1_kernel<4>, dim3(bx), dim3(4 * TS_WARP_SIZE), 0,
                       stream, x, w_codes, w_scales, out, out_rows, in_dim);
    }
    const unsigned bx = static_cast<unsigned>(backend::div_up(out_rows, 4 * 8));
    return TS_LAUNCH(nemochonk_detail::q8_0_split_linear_f32_b1_kernel<8>, dim3(bx), dim3(8 * TS_WARP_SIZE), 0, stream,
                     x, w_codes, w_scales, out, out_rows, in_dim);
  }
  auto& sc = nemochonk_detail::mxfp4_grouped_scratch();
  if (tokens <= 16 && sc.ensure_q8_scratch(stream, tokens, in_dim)) {
    TS_RETURN_IF_ERROR(TS_LAUNCH(nemochonk_detail::q8_0_quant_x_kernel, dim3(static_cast<unsigned>(tokens)), dim3(256),
                                 0, stream, x, ldx, sc.q8_xq, sc.q8_xs, tokens, in_dim));
    if (tokens == 2) {
      const unsigned bx = static_cast<unsigned>(backend::div_up(out_rows, 4 * (256 / TS_WARP_SIZE)));
      return TS_LAUNCH(nemochonk_detail::q8_0_split_linear_f32_bn_kernel<2>, dim3(bx, 1u), dim3(256), 0, stream,
                       sc.q8_xq, sc.q8_xs, w_codes, w_scales, out, ldo, tokens, out_rows, in_dim);
    }
    if (tokens == 3) {
      const unsigned bx = static_cast<unsigned>(backend::div_up(out_rows, 4 * (256 / TS_WARP_SIZE)));
      return TS_LAUNCH(nemochonk_detail::q8_0_split_linear_f32_bn_kernel<3>, dim3(bx, 1u), dim3(256), 0, stream,
                       sc.q8_xq, sc.q8_xs, w_codes, w_scales, out, ldo, tokens, out_rows, in_dim);
    }
    if (tokens == 4) {
      const unsigned bx = static_cast<unsigned>(backend::div_up(out_rows, 4 * (256 / TS_WARP_SIZE)));
      return TS_LAUNCH(nemochonk_detail::q8_0_split_linear_f32_bn_kernel<4>, dim3(bx, 1u), dim3(256), 0, stream,
                       sc.q8_xq, sc.q8_xs, w_codes, w_scales, out, ldo, tokens, out_rows, in_dim);
    }
    if (tokens <= 8) {
      const unsigned bx = static_cast<unsigned>(backend::div_up(out_rows, 2 * (256 / TS_WARP_SIZE)));
      return TS_LAUNCH(nemochonk_detail::q8_0_split_linear_f32_bn_kernel<8>, dim3(bx, 1u), dim3(256), 0, stream,
                       sc.q8_xq, sc.q8_xs, w_codes, w_scales, out, ldo, tokens, out_rows, in_dim);
    }
    const unsigned bx = static_cast<unsigned>(backend::div_up(out_rows, 2 * (256 / TS_WARP_SIZE)));
    return TS_LAUNCH(nemochonk_detail::q8_0_split_linear_f32_bn_kernel<16>, dim3(bx, 1u), dim3(256), 0, stream,
                     sc.q8_xq, sc.q8_xs, w_codes, w_scales, out, ldo, tokens, out_rows, in_dim);
  }
  // Clean tiled token loop for B > 16 (or B == 1 with in_dim > 4096): never falls back to scalar.
  const int max_chunk = sc.ensure_q8_scratch(stream, std::min(tokens, 128), in_dim)
                            ? 128
                            : (sc.ensure_q8_scratch(stream, std::min(tokens, 16), in_dim) ? 16 : 0);
  if (max_chunk > 0) {
    const unsigned bx = static_cast<unsigned>(backend::div_up(out_rows, 2 * (256 / TS_WARP_SIZE)));
    for (int t0 = 0; t0 < tokens; t0 += max_chunk) {
      const int cur_tok = std::min(max_chunk, tokens - t0);
      TS_RETURN_IF_ERROR(TS_LAUNCH(nemochonk_detail::q8_0_quant_x_kernel, dim3(static_cast<unsigned>(cur_tok)),
                                   dim3(256), 0, stream, x + static_cast<size_t>(t0) * static_cast<size_t>(ldx), ldx,
                                   sc.q8_xq, sc.q8_xs, cur_tok, in_dim));
      const unsigned by = static_cast<unsigned>(backend::div_up(cur_tok, 16));
      TS_RETURN_IF_ERROR(TS_LAUNCH(nemochonk_detail::q8_0_split_linear_f32_bn_kernel<16>, dim3(bx, by), dim3(256), 0,
                                   stream, sc.q8_xq, sc.q8_xs, w_codes, w_scales,
                                   out + static_cast<size_t>(t0) * static_cast<size_t>(ldo), ldo, cur_tok, out_rows,
                                   in_dim));
    }
    return Status::ok();
  }
  if (in_dim <= 4096) {
    const unsigned bx = static_cast<unsigned>(backend::div_up(out_rows, 4 * 8));
    for (int t = 0; t < tokens; ++t) {
      TS_RETURN_IF_ERROR(TS_LAUNCH(nemochonk_detail::q8_0_split_linear_f32_b1_kernel<8>, dim3(bx),
                                   dim3(8 * TS_WARP_SIZE), 0, stream,
                                   x + static_cast<size_t>(t) * static_cast<size_t>(ldx), w_codes, w_scales,
                                   out + static_cast<size_t>(t) * static_cast<size_t>(ldo), out_rows, in_dim));
    }
    return Status::ok();
  }
  return resource_exhausted("nemochonk_q8_0_split_linear_f32: failed to allocate Q8_1 scratch for in_dim=%d", in_dim);
}

Status nemochonk_mtp_fuse_norm_concat(backend::Stream& stream, const uint16_t* e, int lde, const uint16_t* h, int ldh,
                                      const uint16_t* norm_e, const uint16_t* norm_h, uint16_t* out_concat, int tokens,
                                      int dim, float eps) {
  if (tokens <= 0 || dim <= 0) return Status::ok();
  if (!e || !h || !norm_e || !norm_h || !out_concat || lde < dim || ldh < dim) {
    return invalid_argument("nemochonk_mtp_fuse_norm_concat: invalid pointers or strides (lde=%d ldh=%d dim=%d)", lde,
                            ldh, dim);
  }
  return TS_LAUNCH(nemochonk_detail::mtp_fuse_norm_concat_kernel, dim3(2u, static_cast<unsigned>(tokens)), dim3(256), 0,
                   stream, e, lde, h, ldh, norm_e, norm_h, out_concat, tokens, dim, eps);
}

#if !defined(TWOSTROKE_HAVE_METAL)
Status nemochonk_dual_rmsnorm_bf16(backend::Stream& stream, const uint16_t* x, const uint16_t* w1, uint16_t* out1,
                                   const uint16_t* w2, uint16_t* out2, int tokens, int ld, int dim, float eps) {
  if (tokens <= 0 || dim <= 0) return Status::ok();
  if (!x || !w1 || !out1 || !w2 || !out2 || ld < dim) {
    return invalid_argument("nemochonk_dual_rmsnorm_bf16: invalid pointers or ld=%d dim=%d", ld, dim);
  }
  return TS_LAUNCH(nemochonk_detail::dual_rmsnorm_bf16_kernel, dim3(static_cast<unsigned>(tokens)), dim3(256), 0,
                   stream, x, w1, out1, w2, out2, ld, dim, eps);
}

Status nemochonk_add_rmsnorm_bf16(backend::Stream& stream, uint16_t* inout_h, const uint16_t* u1,
                                  const uint16_t* u2_opt, const uint16_t* norm_w, uint16_t* out_norm, int tokens,
                                  int ld, int dim, float eps) {
  if (tokens <= 0 || dim <= 0) return Status::ok();
  if (!inout_h || !u1 || !norm_w || !out_norm || ld < dim) {
    return invalid_argument("nemochonk_add_rmsnorm_bf16: invalid pointers or ld=%d dim=%d", ld, dim);
  }
  return TS_LAUNCH(nemochonk_detail::add_rmsnorm_bf16_kernel, dim3(static_cast<unsigned>(tokens)), dim3(256), 0, stream,
                   inout_h, u1, u2_opt, norm_w, out_norm, ld, dim, eps);
}
#endif

Status nemochonk_layernorm(backend::Stream& stream, const uint16_t* x, int ldx, const uint16_t* weight,
                           const uint16_t* bias, uint16_t* out, int ldo, int tokens, int dim, float eps) {
  if (tokens <= 0 || dim <= 0) return Status::ok();
  if (!x || !out || ldx < dim || ldo < dim) {
    return invalid_argument("nemochonk_layernorm: invalid pointers or strides (ldx=%d ldo=%d dim=%d)", ldx, ldo, dim);
  }
  return TS_LAUNCH(nemochonk_detail::layernorm_kernel, dim3(static_cast<unsigned>(tokens)), dim3(256), 0, stream, x,
                   ldx, weight, bias, out, ldo, tokens, dim, eps);
}

}  // namespace blocks
}  // namespace ts
