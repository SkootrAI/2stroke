// Clean-room Apple Metal backend for NemoChonk-Nano-95B-A7B-Preview (blocks/nemochonk_ops.h).
#include "blocks/nemochonk_ops.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <mutex>

#include "backend/metal/metal_backend.h"

namespace ts {
namespace blocks {
namespace {

namespace mtl = backend::metal;

constexpr const char* kNemoChonkLib = "ts_metal_nemochonk";

constexpr const char* kNemoChonkMsl = R"msl(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float bf16_to_f32(uint16_t u) {
  return as_type<float>(uint32_t(u) << 16);
}

inline float4 bf16_p4_to_f4(packed_ushort4 v) {
  return as_type<float4>(
      uint4(uint32_t(v.x) << 16, uint32_t(v.y) << 16, uint32_t(v.z) << 16, uint32_t(v.w) << 16));
}

inline half4 bf16_p4_to_h4(packed_ushort4 v) {
  return half4(bf16_p4_to_f4(v));
}

inline half4 bf16x4_to_h4(uint2 v) {
  return half4(as_type<float4>(uint4(v.x << 16, v.x & 0xffff0000u, v.y << 16, v.y & 0xffff0000u)));
}

inline uint16_t f32_to_bf16(float f) {
  uint32_t u = as_type<uint32_t>(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 0x0040u);
  uint32_t r = 0x7fffu + ((u >> 16) & 1u);
  return uint16_t((u + r) >> 16);
}

inline float sigmoid_f(float x) {
  return 1.0f / (1.0f + exp(-x));
}

inline float silu_f(float x) {
  return x / (1.0f + exp(-x));
}

inline float log1p_f(float x) {
  const float y = 1.0f + x;
  const float z = y - 1.0f;
  return (z == 0.0f) ? x : (x * log(y) / z);
}

inline float softplus_f(float u) {
  return (u > 20.0f) ? u : log1p_f(exp(u));
}

inline float clamped_sq_relu_f(float x, float clamp_val) {
  if (x <= 0.0f) return 0.0f;
  const float v = clamp_val * tanh(x / clamp_val);
  return v * v;
}

// UE8M0 scale: 2^(b - 127). b == 0 is FP32 subnormal 2^-127 (0x00400000); b == 255 is NaN.
inline float ue8m0_scale_f(uint8_t b) {
  if (b == 0u) return as_type<float>(0x00400000u);
  if (b == 255u) return as_type<float>(0x7fc00000u);
  return as_type<float>(uint32_t(b) << 23);
}

inline float block_sum_256(float v, uint lane, uint warp, threadgroup float* red) {
  const float wsum = simd_sum(v);
  if (lane == 0u) red[warp] = wsum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total = (red[0] + red[1]) + (red[2] + red[3]) + (red[4] + red[5]) + (red[6] + red[7]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return total;
}

// ---- 1. Wide Residual ----

struct WideInitP {
  int32_t lde;
  int32_t tokens;
  int32_t num_res;
  int32_t dim;
};

kernel void nemochonk_wide_init_k(device const uint16_t* emb [[buffer(0)]],
                                  device uint16_t* R [[buffer(1)]],
                                  constant WideInitP& p [[buffer(2)]],
                                  uint2 gid [[thread_position_in_grid]]) {
  const int d = int(gid.x);
  const int t = int(gid.y);
  if (d >= p.dim || t >= p.tokens) return;
  const uint16_t v = emb[size_t(t) * size_t(p.lde) + size_t(d)];
  device uint16_t* dst = R + size_t(t) * size_t(p.num_res) * size_t(p.dim);
  for (int s = 0; s < p.num_res; ++s) {
    dst[size_t(s) * size_t(p.dim) + size_t(d)] = v;
  }
}

struct WideReadRmsNormP {
  int32_t ldo;
  int32_t tokens;
  int32_t num_res;
  int32_t dim;
  float eps;
};

kernel void nemochonk_wide_read_rmsnorm_k(device const uint16_t* R [[buffer(0)]],
                                          device const uint16_t* read_logit [[buffer(1)]],
                                          device const uint16_t* norm_w [[buffer(2)]],
                                          device uint16_t* out [[buffer(3)]],
                                          constant WideReadRmsNormP& p [[buffer(4)]],
                                          uint tid [[thread_index_in_threadgroup]],
                                          uint bid [[threadgroup_position_in_grid]]) {
  const int t = int(bid);
  if (t >= p.tokens) return;
  const uint lane = tid & 31u;
  const uint warp = tid >> 5;

  threadgroup float r_w[32];
  threadgroup float red[8];
  if (int(tid) < p.num_res && tid < 32u) {
    r_w[tid] = sigmoid_f(bf16_to_f32(read_logit[tid]));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device const uint16_t* r_tok = R + size_t(t) * size_t(p.num_res) * size_t(p.dim);
  device uint16_t* o_tok = out + size_t(t) * size_t(p.ldo);

  if (p.dim <= 4096 && (p.dim & 3) == 0) {
    const int dim4 = p.dim >> 2;
    device const packed_ushort4* r_tok4 = reinterpret_cast<device const packed_ushort4*>(r_tok);
    device const packed_ushort4* nw4 = reinterpret_cast<device const packed_ushort4*>(norm_w);
    device packed_ushort4* o_tok4 = reinterpret_cast<device packed_ushort4*>(o_tok);
    float4 vals[4];
    int cnt = 0;
    float ss = 0.0f;
    for (int d4 = int(tid); d4 < dim4; d4 += 256) {
      float4 acc = float4(0.0f);
      for (int s = 0; s < p.num_res; ++s) {
        const float rs = (s < 32) ? r_w[s] : sigmoid_f(bf16_to_f32(read_logit[s]));
        acc = fma(float4(rs), bf16_p4_to_f4(r_tok4[size_t(s) * size_t(dim4) + size_t(d4)]), acc);
      }
      // Cast mixed FP32 sum to BF16 before RMSNorm per spec.
      const float4 xb = float4(bf16_to_f32(f32_to_bf16(acc.x)), bf16_to_f32(f32_to_bf16(acc.y)),
                               bf16_to_f32(f32_to_bf16(acc.z)), bf16_to_f32(f32_to_bf16(acc.w)));
      vals[cnt++] = xb;
      ss += dot(xb, xb);
    }
    const float total = block_sum_256(ss, lane, warp, red);
    const float inv = rsqrt(total / float(p.dim) + p.eps);
    int idx = 0;
    for (int d4 = int(tid); d4 < dim4; d4 += 256) {
      const float4 out_f = vals[idx++] * inv * bf16_p4_to_f4(nw4[d4]);
      o_tok4[d4] =
          packed_ushort4(f32_to_bf16(out_f.x), f32_to_bf16(out_f.y), f32_to_bf16(out_f.z), f32_to_bf16(out_f.w));
    }
    return;
  }

  if (p.dim <= 4096) {
    float vals[16];
    int cnt = 0;
    float ss = 0.0f;
    for (int d = int(tid); d < p.dim; d += 256) {
      float acc = 0.0f;
      for (int s = 0; s < p.num_res; ++s) {
        const float rs = (s < 32) ? r_w[s] : sigmoid_f(bf16_to_f32(read_logit[s]));
        acc = fma(rs, bf16_to_f32(r_tok[size_t(s) * size_t(p.dim) + size_t(d)]), acc);
      }
      // Cast mixed FP32 sum to BF16 before RMSNorm per spec.
      const float xb = bf16_to_f32(f32_to_bf16(acc));
      vals[cnt++] = xb;
      ss = fma(xb, xb, ss);
    }
    const float total = block_sum_256(ss, lane, warp, red);
    const float inv = rsqrt(total / float(p.dim) + p.eps);
    int idx = 0;
    for (int d = int(tid); d < p.dim; d += 256) {
      const float nw = bf16_to_f32(norm_w[d]);
      o_tok[d] = f32_to_bf16(vals[idx++] * inv * nw);
    }
    return;
  }

  float ss = 0.0f;
  for (int d = int(tid); d < p.dim; d += 256) {
    float acc = 0.0f;
    for (int s = 0; s < p.num_res; ++s) {
      const float rs = (s < 32) ? r_w[s] : sigmoid_f(bf16_to_f32(read_logit[s]));
      acc = fma(rs, bf16_to_f32(r_tok[size_t(s) * size_t(p.dim) + size_t(d)]), acc);
    }
    const float xb = bf16_to_f32(f32_to_bf16(acc));
    ss = fma(xb, xb, ss);
  }
  const float total = block_sum_256(ss, lane, warp, red);
  const float inv = rsqrt(total / float(p.dim) + p.eps);
  for (int d = int(tid); d < p.dim; d += 256) {
    float acc = 0.0f;
    for (int s = 0; s < p.num_res; ++s) {
      const float rs = (s < 32) ? r_w[s] : sigmoid_f(bf16_to_f32(read_logit[s]));
      acc = fma(rs, bf16_to_f32(r_tok[size_t(s) * size_t(p.dim) + size_t(d)]), acc);
    }
    const float xb = bf16_to_f32(f32_to_bf16(acc));
    o_tok[d] = f32_to_bf16(xb * inv * bf16_to_f32(norm_w[d]));
  }
}

struct WideWriteP {
  int32_t ldu1;
  int32_t ldu2;
  int32_t tokens;
  int32_t num_res;
  int32_t dim;
  int32_t has_u2;
  float max_forget;
};

// Fast wide-residual write for num_res <= 4 and dim % 4 == 0: vectorized ushort4, zero SRAM, zero barriers.
kernel void nemochonk_wide_write_fast4_k(device uint16_t* R [[buffer(0)]],
                                         device const uint16_t* u1 [[buffer(1)]],
                                         device const uint16_t* u2_opt [[buffer(2)]],
                                         device const uint16_t* write_logit [[buffer(3)]],
                                         device const uint16_t* ret_logit [[buffer(4)]],
                                         constant WideWriteP& p [[buffer(5)]],
                                         uint2 gid [[thread_position_in_grid]]) {
  const int dim4 = p.dim >> 2;
  const int d4 = int(gid.x);
  const int t = int(gid.y);
  if (d4 >= dim4 || t >= p.tokens) return;

  device const packed_ushort4* u1_4 = reinterpret_cast<device const packed_ushort4*>(u1 + size_t(t) * size_t(p.ldu1));
  float4 u = bf16_p4_to_f4(u1_4[d4]);
  if (p.has_u2) {
    device const packed_ushort4* u2_4 =
        reinterpret_cast<device const packed_ushort4*>(u2_opt + size_t(t) * size_t(p.ldu2));
    u += bf16_p4_to_f4(u2_4[d4]);
  }
  device packed_ushort4* r_tok4 =
      reinterpret_cast<device packed_ushort4*>(R + size_t(t) * size_t(p.num_res) * size_t(p.dim));
  for (int s = 0; s < p.num_res; ++s) {
    const float ws = 2.0f * sigmoid_f(bf16_to_f32(write_logit[s]));
    const float rhos = 1.0f - p.max_forget * sigmoid_f(-bf16_to_f32(ret_logit[s]));
    const size_t idx = size_t(s) * size_t(dim4) + size_t(d4);
    const float4 prev = bf16_p4_to_f4(r_tok4[idx]);
    const float4 res = fma(float4(rhos), prev, float4(ws) * u);
    r_tok4[idx] = packed_ushort4(f32_to_bf16(res.x), f32_to_bf16(res.y), f32_to_bf16(res.z), f32_to_bf16(res.w));
  }
}

kernel void nemochonk_wide_write_k(device uint16_t* R [[buffer(0)]],
                                   device const uint16_t* u1 [[buffer(1)]],
                                   device const uint16_t* u2_opt [[buffer(2)]],
                                   device const uint16_t* write_logit [[buffer(3)]],
                                   device const uint16_t* ret_logit [[buffer(4)]],
                                   constant WideWriteP& p [[buffer(5)]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint2 gid [[thread_position_in_grid]]) {
  threadgroup float w_s[32];
  threadgroup float rho_s[32];
  if (int(tid) < p.num_res && tid < 32u) {
    w_s[tid] = 2.0f * sigmoid_f(bf16_to_f32(write_logit[tid]));
    rho_s[tid] = 1.0f - p.max_forget * sigmoid_f(-bf16_to_f32(ret_logit[tid]));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int d = int(gid.x);
  const int t = int(gid.y);
  if (d >= p.dim || t >= p.tokens) return;

  float u = bf16_to_f32(u1[size_t(t) * size_t(p.ldu1) + size_t(d)]);
  if (p.has_u2) {
    u += bf16_to_f32(u2_opt[size_t(t) * size_t(p.ldu2) + size_t(d)]);
  }
  device uint16_t* r_tok = R + size_t(t) * size_t(p.num_res) * size_t(p.dim);
  for (int s = 0; s < p.num_res; ++s) {
    const float ws = (s < 32) ? w_s[s] : (2.0f * sigmoid_f(bf16_to_f32(write_logit[s])));
    const float rhos = (s < 32) ? rho_s[s] : (1.0f - p.max_forget * sigmoid_f(-bf16_to_f32(ret_logit[s])));
    const size_t idx = size_t(s) * size_t(p.dim) + size_t(d);
    const float prev = bf16_to_f32(r_tok[idx]);
    r_tok[idx] = f32_to_bf16(fma(rhos, prev, ws * u));
  }
}

struct WideWriteReadRmsNormP {
  int32_t ldu1;
  int32_t ldu2;
  int32_t ldo;
  int32_t ldo2;
  int32_t tokens;
  int32_t num_res;
  int32_t dim;
  int32_t has_u2;
  int32_t has_out2;
  float max_forget;
  float eps;
};

// Fused wide-residual write + read + RMSNorm (optional dual-read when has_out2 != 0) in a single dispatch.
// Grid: (tokens), TG: 256.
kernel void nemochonk_wide_write_read_rmsnorm_k(device uint16_t* R [[buffer(0)]],
                                                device const uint16_t* u1 [[buffer(1)]],
                                                device const uint16_t* u2_opt [[buffer(2)]],
                                                device const uint16_t* write_logit [[buffer(3)]],
                                                device const uint16_t* ret_logit [[buffer(4)]],
                                                device const uint16_t* read_logit [[buffer(5)]],
                                                device const uint16_t* norm_w [[buffer(6)]],
                                                device uint16_t* out [[buffer(7)]],
                                                device const uint16_t* read_logit2 [[buffer(8)]],
                                                device const uint16_t* norm_w2 [[buffer(9)]],
                                                device uint16_t* out2 [[buffer(10)]],
                                                constant WideWriteReadRmsNormP& p [[buffer(11)]],
                                                uint tid [[thread_index_in_threadgroup]],
                                                uint bid [[threadgroup_position_in_grid]]) {
  const int t = int(bid);
  if (t >= p.tokens) return;
  const uint lane = tid & 31u;
  const uint warp = tid >> 5;

  threadgroup float w_s[32];
  threadgroup float rho_s[32];
  threadgroup float r_w[32];
  threadgroup float r_w2[32];
  threadgroup float red[8];
  threadgroup float red2[8];
  if (int(tid) < p.num_res && tid < 32u) {
    w_s[tid] = 2.0f * sigmoid_f(bf16_to_f32(write_logit[tid]));
    rho_s[tid] = 1.0f - p.max_forget * sigmoid_f(-bf16_to_f32(ret_logit[tid]));
    r_w[tid] = sigmoid_f(bf16_to_f32(read_logit[tid]));
    if (p.has_out2) {
      r_w2[tid] = sigmoid_f(bf16_to_f32(read_logit2[tid]));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device uint16_t* r_tok = R + size_t(t) * size_t(p.num_res) * size_t(p.dim);
  device const uint16_t* u1_tok = u1 + size_t(t) * size_t(p.ldu1);
  device uint16_t* o_tok = out + size_t(t) * size_t(p.ldo);
  device uint16_t* o2_tok = p.has_out2 ? (out2 + size_t(t) * size_t(p.ldo2)) : nullptr;

  if (p.dim <= 4096 && (p.dim & 3) == 0) {
    const int dim4 = p.dim >> 2;
    device packed_ushort4* r_tok4 = reinterpret_cast<device packed_ushort4*>(r_tok);
    device const packed_ushort4* u1_4 = reinterpret_cast<device const packed_ushort4*>(u1_tok);
    device const packed_ushort4* u2_4 =
        p.has_u2 ? reinterpret_cast<device const packed_ushort4*>(u2_opt + size_t(t) * size_t(p.ldu2)) : nullptr;
    device const packed_ushort4* nw4 = reinterpret_cast<device const packed_ushort4*>(norm_w);
    device packed_ushort4* o_tok4 = reinterpret_cast<device packed_ushort4*>(o_tok);
    device const packed_ushort4* nw2_4 = p.has_out2 ? reinterpret_cast<device const packed_ushort4*>(norm_w2) : nullptr;
    device packed_ushort4* o2_tok4 = p.has_out2 ? reinterpret_cast<device packed_ushort4*>(o2_tok) : nullptr;

    float4 vals[4];
    float4 vals2[4];
    int cnt = 0;
    float ss = 0.0f;
    float ss2 = 0.0f;
    for (int d4 = int(tid); d4 < dim4; d4 += 256) {
      float4 u = bf16_p4_to_f4(u1_4[d4]);
      if (p.has_u2) {
        u += bf16_p4_to_f4(u2_4[d4]);
      }
      float4 acc = float4(0.0f);
      float4 acc2 = float4(0.0f);
      for (int s = 0; s < p.num_res; ++s) {
        const float ws = (s < 32) ? w_s[s] : (2.0f * sigmoid_f(bf16_to_f32(write_logit[s])));
        const float rhos = (s < 32) ? rho_s[s] : (1.0f - p.max_forget * sigmoid_f(-bf16_to_f32(ret_logit[s])));
        const float rs = (s < 32) ? r_w[s] : sigmoid_f(bf16_to_f32(read_logit[s]));
        const size_t idx = size_t(s) * size_t(dim4) + size_t(d4);
        const float4 prev = bf16_p4_to_f4(r_tok4[idx]);
        const float4 res = fma(float4(rhos), prev, float4(ws) * u);
        const packed_ushort4 res_b =
            packed_ushort4(f32_to_bf16(res.x), f32_to_bf16(res.y), f32_to_bf16(res.z), f32_to_bf16(res.w));
        r_tok4[idx] = res_b;
        const float4 res_f = bf16_p4_to_f4(res_b);
        acc = fma(float4(rs), res_f, acc);
        if (p.has_out2) {
          const float rs2 = (s < 32) ? r_w2[s] : sigmoid_f(bf16_to_f32(read_logit2[s]));
          acc2 = fma(float4(rs2), res_f, acc2);
        }
      }
      const float4 xb = float4(bf16_to_f32(f32_to_bf16(acc.x)), bf16_to_f32(f32_to_bf16(acc.y)),
                               bf16_to_f32(f32_to_bf16(acc.z)), bf16_to_f32(f32_to_bf16(acc.w)));
      vals[cnt] = xb;
      ss += dot(xb, xb);
      if (p.has_out2) {
        const float4 xb2 = float4(bf16_to_f32(f32_to_bf16(acc2.x)), bf16_to_f32(f32_to_bf16(acc2.y)),
                                  bf16_to_f32(f32_to_bf16(acc2.z)), bf16_to_f32(f32_to_bf16(acc2.w)));
        vals2[cnt] = xb2;
        ss2 += dot(xb2, xb2);
      }
      ++cnt;
    }
    const float wsum = simd_sum(ss);
    if (lane == 0u) red[warp] = wsum;
    if (p.has_out2) {
      const float wsum2 = simd_sum(ss2);
      if (lane == 0u) red2[warp] = wsum2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = (red[0] + red[1]) + (red[2] + red[3]) + (red[4] + red[5]) + (red[6] + red[7]);
    const float inv = rsqrt(total / float(p.dim) + p.eps);
    const float total2 =
        p.has_out2 ? ((red2[0] + red2[1]) + (red2[2] + red2[3]) + (red2[4] + red2[5]) + (red2[6] + red2[7])) : 0.0f;
    const float inv2 = p.has_out2 ? rsqrt(total2 / float(p.dim) + p.eps) : 0.0f;
    int idx = 0;
    for (int d4 = int(tid); d4 < dim4; d4 += 256) {
      const float4 out_f = vals[idx] * inv * bf16_p4_to_f4(nw4[d4]);
      o_tok4[d4] =
          packed_ushort4(f32_to_bf16(out_f.x), f32_to_bf16(out_f.y), f32_to_bf16(out_f.z), f32_to_bf16(out_f.w));
      if (p.has_out2) {
        const float4 out_f2 = vals2[idx] * inv2 * bf16_p4_to_f4(nw2_4[d4]);
        o2_tok4[d4] = packed_ushort4(f32_to_bf16(out_f2.x), f32_to_bf16(out_f2.y), f32_to_bf16(out_f2.z),
                                     f32_to_bf16(out_f2.w));
      }
      ++idx;
    }
    return;
  }

  if (p.dim <= 4096) {
    float vals[16];
    float vals2[16];
    int cnt = 0;
    float ss = 0.0f;
    float ss2 = 0.0f;
    for (int d = int(tid); d < p.dim; d += 256) {
      float u = bf16_to_f32(u1_tok[d]);
      if (p.has_u2) {
        u += bf16_to_f32(u2_opt[size_t(t) * size_t(p.ldu2) + size_t(d)]);
      }
      float acc = 0.0f;
      float acc2 = 0.0f;
      for (int s = 0; s < p.num_res; ++s) {
        const float ws = (s < 32) ? w_s[s] : (2.0f * sigmoid_f(bf16_to_f32(write_logit[s])));
        const float rhos = (s < 32) ? rho_s[s] : (1.0f - p.max_forget * sigmoid_f(-bf16_to_f32(ret_logit[s])));
        const float rs = (s < 32) ? r_w[s] : sigmoid_f(bf16_to_f32(read_logit[s]));
        const size_t idx = size_t(s) * size_t(p.dim) + size_t(d);
        const float prev = bf16_to_f32(r_tok[idx]);
        const uint16_t res_b = f32_to_bf16(fma(rhos, prev, ws * u));
        r_tok[idx] = res_b;
        const float res_f = bf16_to_f32(res_b);
        acc = fma(rs, res_f, acc);
        if (p.has_out2) {
          const float rs2 = (s < 32) ? r_w2[s] : sigmoid_f(bf16_to_f32(read_logit2[s]));
          acc2 = fma(rs2, res_f, acc2);
        }
      }
      const float xb = bf16_to_f32(f32_to_bf16(acc));
      vals[cnt] = xb;
      ss = fma(xb, xb, ss);
      if (p.has_out2) {
        const float xb2 = bf16_to_f32(f32_to_bf16(acc2));
        vals2[cnt] = xb2;
        ss2 = fma(xb2, xb2, ss2);
      }
      ++cnt;
    }
    const float wsum = simd_sum(ss);
    if (lane == 0u) red[warp] = wsum;
    if (p.has_out2) {
      const float wsum2 = simd_sum(ss2);
      if (lane == 0u) red2[warp] = wsum2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = (red[0] + red[1]) + (red[2] + red[3]) + (red[4] + red[5]) + (red[6] + red[7]);
    const float inv = rsqrt(total / float(p.dim) + p.eps);
    const float total2 =
        p.has_out2 ? ((red2[0] + red2[1]) + (red2[2] + red2[3]) + (red2[4] + red2[5]) + (red2[6] + red2[7])) : 0.0f;
    const float inv2 = p.has_out2 ? rsqrt(total2 / float(p.dim) + p.eps) : 0.0f;
    int idx = 0;
    for (int d = int(tid); d < p.dim; d += 256) {
      o_tok[d] = f32_to_bf16(vals[idx] * inv * bf16_to_f32(norm_w[d]));
      if (p.has_out2) {
        o2_tok[d] = f32_to_bf16(vals2[idx] * inv2 * bf16_to_f32(norm_w2[d]));
      }
      ++idx;
    }
    return;
  }

  float ss = 0.0f;
  float ss2 = 0.0f;
  for (int d = int(tid); d < p.dim; d += 256) {
    float u = bf16_to_f32(u1_tok[d]);
    if (p.has_u2) {
      u += bf16_to_f32(u2_opt[size_t(t) * size_t(p.ldu2) + size_t(d)]);
    }
    float acc = 0.0f;
    float acc2 = 0.0f;
    for (int s = 0; s < p.num_res; ++s) {
      const float ws = (s < 32) ? w_s[s] : (2.0f * sigmoid_f(bf16_to_f32(write_logit[s])));
      const float rhos = (s < 32) ? rho_s[s] : (1.0f - p.max_forget * sigmoid_f(-bf16_to_f32(ret_logit[s])));
      const float rs = (s < 32) ? r_w[s] : sigmoid_f(bf16_to_f32(read_logit[s]));
      const size_t idx = size_t(s) * size_t(p.dim) + size_t(d);
      const float prev = bf16_to_f32(r_tok[idx]);
      const uint16_t res_b = f32_to_bf16(fma(rhos, prev, ws * u));
      r_tok[idx] = res_b;
      const float res_f = bf16_to_f32(res_b);
      acc = fma(rs, res_f, acc);
      if (p.has_out2) {
        const float rs2 = (s < 32) ? r_w2[s] : sigmoid_f(bf16_to_f32(read_logit2[s]));
        acc2 = fma(rs2, res_f, acc2);
      }
    }
    const float xb = bf16_to_f32(f32_to_bf16(acc));
    ss = fma(xb, xb, ss);
    if (p.has_out2) {
      const float xb2 = bf16_to_f32(f32_to_bf16(acc2));
      ss2 = fma(xb2, xb2, ss2);
    }
  }
  const float wsum = simd_sum(ss);
  if (lane == 0u) red[warp] = wsum;
  if (p.has_out2) {
    const float wsum2 = simd_sum(ss2);
    if (lane == 0u) red2[warp] = wsum2;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total = (red[0] + red[1]) + (red[2] + red[3]) + (red[4] + red[5]) + (red[6] + red[7]);
  const float inv = rsqrt(total / float(p.dim) + p.eps);
  const float total2 =
      p.has_out2 ? ((red2[0] + red2[1]) + (red2[2] + red2[3]) + (red2[4] + red2[5]) + (red2[6] + red2[7])) : 0.0f;
  const float inv2 = p.has_out2 ? rsqrt(total2 / float(p.dim) + p.eps) : 0.0f;
  for (int d = int(tid); d < p.dim; d += 256) {
    float acc = 0.0f;
    float acc2 = 0.0f;
    for (int s = 0; s < p.num_res; ++s) {
      const float rs = (s < 32) ? r_w[s] : sigmoid_f(bf16_to_f32(read_logit[s]));
      const float rv = bf16_to_f32(r_tok[size_t(s) * size_t(p.dim) + size_t(d)]);
      acc = fma(rs, rv, acc);
      if (p.has_out2) {
        const float rs2 = (s < 32) ? r_w2[s] : sigmoid_f(bf16_to_f32(read_logit2[s]));
        acc2 = fma(rs2, rv, acc2);
      }
    }
    const float xb = bf16_to_f32(f32_to_bf16(acc));
    o_tok[d] = f32_to_bf16(xb * inv * bf16_to_f32(norm_w[d]));
    if (p.has_out2) {
      const float xb2 = bf16_to_f32(f32_to_bf16(acc2));
      o2_tok[d] = f32_to_bf16(xb2 * inv2 * bf16_to_f32(norm_w2[d]));
    }
  }
}

// ---- 2. Gated Delta Product (GDP) ----

struct GdpConvP {
  uint64_t fixed_stride;
  uint64_t state_off;
  uint64_t save_step_stride;
  int32_t ldx;
  int32_t ldo;
  int32_t max_seqs;
  int32_t rows;
  int32_t channels;
  int32_t kernel_size;
  int32_t save_max_steps;
  int32_t has_ntok;
  int32_t has_tok0;
  int32_t has_save;
};

kernel void nemochonk_gdp_conv1d_silu_k4_k(device const uint16_t* x [[buffer(0)]],
                                           device const uint16_t* weight [[buffer(1)]],
                                           device uint8_t* fixed_base [[buffer(2)]],
                                           device uint16_t* out [[buffer(3)]],
                                           device const int32_t* row_seq [[buffer(4)]],
                                           device const int32_t* row_ntok [[buffer(5)]],
                                           device const int32_t* row_tok0 [[buffer(6)]],
                                           device uint8_t* save_steps [[buffer(7)]],
                                           constant GdpConvP& p [[buffer(8)]],
                                           uint2 gid [[thread_position_in_grid]]) {
  const int c = int(gid.x);
  const int row = int(gid.y);
  if (c >= p.channels || row >= p.rows) return;

  const int seq = row_seq[row];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int ntok = p.has_ntok ? row_ntok[row] : 1;
  if (ntok <= 0) return;
  const int tok0 = p.has_tok0 ? row_tok0[row] : row;

  device uint16_t* state =
      reinterpret_cast<device uint16_t*>(fixed_base + size_t(seq) * size_t(p.fixed_stride) + size_t(p.state_off));
  device const uint16_t* wptr = weight + size_t(c) * 4u;
  const float w0 = bf16_to_f32(wptr[0]);
  const float w1 = bf16_to_f32(wptr[1]);
  const float w2 = bf16_to_f32(wptr[2]);
  const float w3 = bf16_to_f32(wptr[3]);

  const size_t ch = size_t(p.channels);
  uint16_t s0_b = state[0u * ch + size_t(c)];
  uint16_t s1_b = state[1u * ch + size_t(c)];
  uint16_t s2_b = state[2u * ch + size_t(c)];
  float s0 = bf16_to_f32(s0_b);
  float s1 = bf16_to_f32(s1_b);
  float s2 = bf16_to_f32(s2_b);

  for (int t = 0; t < ntok; ++t) {
    const uint16_t x_b = x[size_t(tok0 + t) * size_t(p.ldx) + size_t(c)];
    const float xv = bf16_to_f32(x_b);
    const float y = fma(w0, s0, fma(w1, s1, fma(w2, s2, w3 * xv)));
    out[size_t(tok0 + t) * size_t(p.ldo) + size_t(c)] = f32_to_bf16(silu_f(y));
    s0 = s1;
    s1 = s2;
    s2 = xv;
    s0_b = s1_b;
    s1_b = s2_b;
    s2_b = x_b;
    if (p.has_save && t < p.save_max_steps) {
      device uint16_t* ckpt = reinterpret_cast<device uint16_t*>(
          save_steps + size_t(row * p.save_max_steps + t) * size_t(p.save_step_stride) + size_t(p.state_off));
      ckpt[0u * ch + size_t(c)] = s0_b;
      ckpt[1u * ch + size_t(c)] = s1_b;
      ckpt[2u * ch + size_t(c)] = s2_b;
    }
  }

  state[0u * ch + size_t(c)] = s0_b;
  state[1u * ch + size_t(c)] = s1_b;
  state[2u * ch + size_t(c)] = s2_b;
}

// Token-parallel prefill kernel for k=4 when ntok >= 16 and save_steps == nullptr.
// Grid: (div_up(channels, 256), div_up(max_ntok, 64), rows), TG: 256.
// Only t_tile == 0 reads initial state[0..2] into registers and writes final state[0..2] (zero race).
kernel void nemochonk_gdp_conv1d_silu_k4_prefill_k(device const uint16_t* x [[buffer(0)]],
                                                   device const uint16_t* weight [[buffer(1)]],
                                                   device uint8_t* fixed_base [[buffer(2)]],
                                                   device uint16_t* out [[buffer(3)]],
                                                   device const int32_t* row_seq [[buffer(4)]],
                                                   device const int32_t* row_ntok [[buffer(5)]],
                                                   device const int32_t* row_tok0 [[buffer(6)]],
                                                   constant GdpConvP& p [[buffer(7)]],
                                                   uint3 gid [[thread_position_in_grid]]) {
  const int c = int(gid.x);
  const int t_tile = int(gid.y);
  const int row = int(gid.z);
  if (c >= p.channels || row >= p.rows) return;

  const int seq = row_seq[row];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int ntok = p.has_ntok ? row_ntok[row] : 1;
  const int t_beg = t_tile * 64;
  if (ntok <= 0 || t_beg >= ntok) return;
  const int t_end = min(ntok, t_beg + 64);
  const int tok0 = p.has_tok0 ? row_tok0[row] : row;

  device const uint16_t* wptr = weight + size_t(c) * 4u;
  const float w0 = bf16_to_f32(wptr[0]);
  const float w1 = bf16_to_f32(wptr[1]);
  const float w2 = bf16_to_f32(wptr[2]);
  const float w3 = bf16_to_f32(wptr[3]);

  const size_t ch = size_t(p.channels);
  device uint16_t* state =
      reinterpret_cast<device uint16_t*>(fixed_base + size_t(seq) * size_t(p.fixed_stride) + size_t(p.state_off));

  uint16_t s0_b, s1_b, s2_b;
  if (t_tile == 0) {
    s0_b = state[0u * ch + size_t(c)];
    s1_b = state[1u * ch + size_t(c)];
    s2_b = state[2u * ch + size_t(c)];
  } else {
    s0_b = x[size_t(tok0 + t_beg - 3) * size_t(p.ldx) + size_t(c)];
    s1_b = x[size_t(tok0 + t_beg - 2) * size_t(p.ldx) + size_t(c)];
    s2_b = x[size_t(tok0 + t_beg - 1) * size_t(p.ldx) + size_t(c)];
  }
  float s0 = bf16_to_f32(s0_b);
  float s1 = bf16_to_f32(s1_b);
  float s2 = bf16_to_f32(s2_b);

  for (int t = t_beg; t < t_end; ++t) {
    const uint16_t x_b = x[size_t(tok0 + t) * size_t(p.ldx) + size_t(c)];
    const float xv = bf16_to_f32(x_b);
    const float y = fma(w0, s0, fma(w1, s1, fma(w2, s2, w3 * xv)));
    out[size_t(tok0 + t) * size_t(p.ldo) + size_t(c)] = f32_to_bf16(silu_f(y));
    s0 = s1;
    s1 = s2;
    s2 = xv;
    s0_b = s1_b;
    s1_b = s2_b;
    s2_b = x_b;
  }

  if (t_tile == 0) {
    if (ntok > 64) {
      state[0u * ch + size_t(c)] = x[size_t(tok0 + ntok - 3) * size_t(p.ldx) + size_t(c)];
      state[1u * ch + size_t(c)] = x[size_t(tok0 + ntok - 2) * size_t(p.ldx) + size_t(c)];
      state[2u * ch + size_t(c)] = x[size_t(tok0 + ntok - 1) * size_t(p.ldx) + size_t(c)];
    } else {
      state[0u * ch + size_t(c)] = s0_b;
      state[1u * ch + size_t(c)] = s1_b;
      state[2u * ch + size_t(c)] = s2_b;
    }
  }
}

kernel void nemochonk_gdp_conv1d_silu_generic_k(device const uint16_t* x [[buffer(0)]],
                                                device const uint16_t* weight [[buffer(1)]],
                                                device uint8_t* fixed_base [[buffer(2)]],
                                                device uint16_t* out [[buffer(3)]],
                                                device const int32_t* row_seq [[buffer(4)]],
                                                device const int32_t* row_ntok [[buffer(5)]],
                                                device const int32_t* row_tok0 [[buffer(6)]],
                                                device uint8_t* save_steps [[buffer(7)]],
                                                constant GdpConvP& p [[buffer(8)]],
                                                uint2 gid [[thread_position_in_grid]]) {
  const int c = int(gid.x);
  const int row = int(gid.y);
  if (c >= p.channels || row >= p.rows) return;

  const int seq = row_seq[row];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int ntok = p.has_ntok ? row_ntok[row] : 1;
  if (ntok <= 0) return;
  const int tok0 = p.has_tok0 ? row_tok0[row] : row;

  const int state_len = p.kernel_size - 1;
  const size_t ch = size_t(p.channels);
  device uint16_t* state =
      reinterpret_cast<device uint16_t*>(fixed_base + size_t(seq) * size_t(p.fixed_stride) + size_t(p.state_off));
  device const uint16_t* wptr = weight + size_t(c) * size_t(p.kernel_size);

  float w[8];
  uint16_t sb[8];
  float sf[8];
  for (int m = 0; m < p.kernel_size; ++m) w[m] = bf16_to_f32(wptr[m]);
  for (int m = 0; m < state_len; ++m) {
    sb[m] = state[size_t(m) * ch + size_t(c)];
    sf[m] = bf16_to_f32(sb[m]);
  }

  for (int t = 0; t < ntok; ++t) {
    const uint16_t x_b = x[size_t(tok0 + t) * size_t(p.ldx) + size_t(c)];
    const float xv = bf16_to_f32(x_b);
    float y = w[state_len] * xv;
    for (int m = 0; m < state_len; ++m) y = fma(w[m], sf[m], y);
    out[size_t(tok0 + t) * size_t(p.ldo) + size_t(c)] = f32_to_bf16(silu_f(y));
    if (state_len > 0) {
      for (int m = 0; m < state_len - 1; ++m) {
        sb[m] = sb[m + 1];
        sf[m] = sf[m + 1];
      }
      sb[state_len - 1] = x_b;
      sf[state_len - 1] = xv;
      if (p.has_save && t < p.save_max_steps) {
        device uint16_t* ckpt = reinterpret_cast<device uint16_t*>(
            save_steps + size_t(row * p.save_max_steps + t) * size_t(p.save_step_stride) + size_t(p.state_off));
        for (int m = 0; m < state_len; ++m) ckpt[size_t(m) * ch + size_t(c)] = sb[m];
      }
    }
  }

  for (int m = 0; m < state_len; ++m) state[size_t(m) * ch + size_t(c)] = sb[m];
}

struct GdpRecurrenceP {
  uint64_t fixed_stride;
  uint64_t state_off;
  uint64_t save_step_stride;
  int32_t ldq;
  int32_t ldk;
  int32_t ldv;
  int32_t lda;
  int32_t ldb;
  int32_t ldy;
  int32_t max_seqs;
  int32_t rows;
  int32_t n_heads;
  int32_t d_qk;
  int32_t d_v;
  int32_t num_householder;
  int32_t save_max_steps;
  int32_t has_ntok;
  int32_t has_tok0;
  int32_t has_save;
  int32_t _pad;
};

// Zero-barrier 8-lane sub-warp register-resident GDP recurrence for d_qk == 128, d_v == 64.
// Split d_v = 64 across 8 TGs per head (dv_tile = 8 -> 192 TGs for 24 heads = 3 TGs/core balanced on 64 GPU cores).
// Grid: (n_heads * 8, rows), TG: 64 (2 SIMD groups; 8 contiguous lanes per dv row, 4 x float4 of S per lane, zero SRAM, zero barriers).
kernel void nemochonk_gdp_recurrence_128x64_k(device const uint16_t* q [[buffer(0)]],
                                              device const uint16_t* k [[buffer(1)]],
                                              device const uint16_t* v [[buffer(2)]],
                                              device const uint16_t* a [[buffer(3)]],
                                              device const uint16_t* b [[buffer(4)]],
                                              device const uint16_t* a_log [[buffer(5)]],
                                              device const uint16_t* dt_bias [[buffer(6)]],
                                              device uint8_t* fixed_base [[buffer(7)]],
                                              device uint16_t* y_out [[buffer(8)]],
                                              device const int32_t* row_seq [[buffer(9)]],
                                              device const int32_t* row_ntok [[buffer(10)]],
                                              device const int32_t* row_tok0 [[buffer(11)]],
                                              device uint8_t* save_steps [[buffer(12)]],
                                              constant GdpRecurrenceP& p [[buffer(13)]],
                                              uint tid [[thread_index_in_threadgroup]],
                                              uint2 bid [[threadgroup_position_in_grid]]) {
  constexpr int kDqk = 128;
  constexpr int kDv = 64;
  constexpr float kL2Eps = 1e-6f;
  const float q_scale = rsqrt(float(kDqk));

  const int h = int(bid.x >> 3);
  const int dv_tile = int(bid.x & 7u);
  const int row = int(bid.y);
  if (h >= p.n_heads || row >= p.rows) return;

  const int seq = row_seq[row];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int ntok = p.has_ntok ? row_ntok[row] : 1;
  if (ntok <= 0) return;
  const int tok0 = p.has_tok0 ? row_tok0[row] : row;

  const int dv = dv_tile * 8 + int(tid >> 3);  // 0..63
  const int sub = int(tid & 7u);               // 0..7 (8 lanes per dv row)

  const size_t head_elems = size_t(kDv) * size_t(kDqk);
  device float* s_head =
      reinterpret_cast<device float*>(fixed_base + size_t(seq) * size_t(p.fixed_stride) + size_t(p.state_off)) +
      size_t(h) * head_elems;
  device packed_float4* s_row4 = reinterpret_cast<device packed_float4*>(s_head + size_t(dv) * size_t(kDqk));

  float4 s_reg[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) s_reg[i] = float4(s_row4[i * 8 + sub]);

  const float exp_a_log = exp(bf16_to_f32(a_log[h]));
  const float dt_b = bf16_to_f32(dt_bias[h]);

  for (int t = 0; t < ntok; ++t) {
    const size_t tok = size_t(tok0 + t);
    const float a_val = bf16_to_f32(a[tok * size_t(p.lda) + size_t(h)]);
    const float g = -exp_a_log * softplus_f(a_val + dt_b);
    const float decay = exp(g);

    #pragma unroll
    for (int i = 0; i < 4; ++i) s_reg[i] *= decay;

    for (int j = 0; j < p.num_householder; ++j) {
      device const packed_ushort4* k_ptr4 = reinterpret_cast<device const packed_ushort4*>(
          k + tok * size_t(p.ldk) + size_t(h * p.num_householder + j) * size_t(kDqk));
      float4 k_reg[4];
      float nsum = 0.0f;
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        k_reg[i] = bf16_p4_to_f4(k_ptr4[i * 8 + sub]);
        nsum += dot(k_reg[i], k_reg[i]);
      }
      nsum += simd_shuffle_xor(nsum, 1);
      nsum += simd_shuffle_xor(nsum, 2);
      nsum += simd_shuffle_xor(nsum, 4);
      const float inv = rsqrt(nsum + kL2Eps);

      float4 p4 = float4(0.0f);
      #pragma unroll
      for (int i = 0; i < 4; ++i) p4 = fma(s_reg[i], k_reg[i], p4);
      float pred = (p4.x + p4.y) + (p4.z + p4.w);
      pred += simd_shuffle_xor(pred, 1);
      pred += simd_shuffle_xor(pred, 2);
      pred += simd_shuffle_xor(pred, 4);
      pred *= inv;

      const float beta = sigmoid_f(bf16_to_f32(b[tok * size_t(p.ldb) + size_t(h * p.num_householder + j)]));
      const float v_val =
          bf16_to_f32(v[tok * size_t(p.ldv) + size_t(h * p.num_householder + j) * size_t(kDv) + size_t(dv)]);
      const float delta_inv = (beta * (v_val - pred)) * inv;

      #pragma unroll
      for (int i = 0; i < 4; ++i) s_reg[i] = fma(float4(delta_inv), k_reg[i], s_reg[i]);
    }

    device const packed_ushort4* q_ptr4 =
        reinterpret_cast<device const packed_ushort4*>(q + tok * size_t(p.ldq) + size_t(h) * size_t(kDqk));
    float4 q_reg[4];
    float q_nsum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      q_reg[i] = bf16_p4_to_f4(q_ptr4[i * 8 + sub]);
      q_nsum += dot(q_reg[i], q_reg[i]);
    }
    q_nsum += simd_shuffle_xor(q_nsum, 1);
    q_nsum += simd_shuffle_xor(q_nsum, 2);
    q_nsum += simd_shuffle_xor(q_nsum, 4);
    const float q_inv = rsqrt(q_nsum + kL2Eps);

    float4 y4 = float4(0.0f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) y4 = fma(s_reg[i], q_reg[i], y4);
    float y_val = (y4.x + y4.y) + (y4.z + y4.w);
    y_val += simd_shuffle_xor(y_val, 1);
    y_val += simd_shuffle_xor(y_val, 2);
    y_val += simd_shuffle_xor(y_val, 4);
    if (sub == 0) {
      y_out[tok * size_t(p.ldy) + size_t(h) * size_t(kDv) + size_t(dv)] = f32_to_bf16(y_val * (q_inv * q_scale));
    }

    if (p.has_save && t < p.save_max_steps) {
      device packed_float4* ckpt_row4 = reinterpret_cast<device packed_float4*>(
          reinterpret_cast<device float*>(save_steps +
                                          size_t(row * p.save_max_steps + t) * size_t(p.save_step_stride) +
                                          size_t(p.state_off)) +
          size_t(h) * head_elems + size_t(dv) * size_t(kDqk));
      #pragma unroll
      for (int i = 0; i < 4; ++i) ckpt_row4[i * 8 + sub] = packed_float4(s_reg[i]);
    }
  }

  #pragma unroll
  for (int i = 0; i < 4; ++i) s_row4[i * 8 + sub] = packed_float4(s_reg[i]);
}

// Chunked Parallel WY-Representation GDP Prefill (C = 16, J = 3, M = 48, d_qk = 128, d_v = 64).
// All exp() arguments are <= 0 (overflow-free).
struct GdpChunkPrepP {
  int32_t ldq;
  int32_t ldk;
  int32_t ldv;
  int32_t lda;
  int32_t ldb;
  int32_t max_seqs;
  int32_t rows;
  int32_t n_heads;
  int32_t t_off;
  int32_t slab_chunks;
  int32_t has_ntok;
  int32_t has_tok0;
};

// Kernel 1: Prepares per-chunk W (48x128), K_end (48x128), U (48x64), Q_scaled (16x128), P (16x48) in FP16, and g_end in FP32.
// Grid: (n_heads, cur_chunks, rows), TG: 128 (4 SIMD groups).
// Uses simdgroup_half8x8 -> FP32 MMA for Q @ K^T and K @ K^T. TG memory: 16,208 bytes (<= 16 KB -> 2 TGs/core).
kernel void nemochonk_gdp_chunk_wy_prep_128x64_k(device const uint16_t* q [[buffer(0)]],
                                                 device const uint16_t* k [[buffer(1)]],
                                                 device const uint16_t* v [[buffer(2)]],
                                                 device const uint16_t* a [[buffer(3)]],
                                                 device const uint16_t* b [[buffer(4)]],
                                                 device const uint16_t* a_log [[buffer(5)]],
                                                 device const uint16_t* dt_bias [[buffer(6)]],
                                                 device const int32_t* row_seq [[buffer(7)]],
                                                 device const int32_t* row_ntok [[buffer(8)]],
                                                 device const int32_t* row_tok0 [[buffer(9)]],
                                                 device half* W_buf [[buffer(10)]],
                                                 device half* K_end_buf [[buffer(11)]],
                                                 device half* U_buf [[buffer(12)]],
                                                 device half* Q_sc_buf [[buffer(13)]],
                                                 device half* P_buf [[buffer(14)]],
                                                 device float* g_end_buf [[buffer(15)]],
                                                 constant GdpChunkPrepP& p [[buffer(16)]],
                                                 uint tid [[thread_index_in_threadgroup]],
                                                 uint3 bid [[threadgroup_position_in_grid]]) {
  constexpr float kL2Eps = 1e-6f;
  const int h = int(bid.x);
  const int c_local = int(bid.y);
  const int row = int(bid.z);
  const uint sg = tid >> 5;
  const uint lane = tid & 31u;
  if (h >= p.n_heads || c_local >= p.slab_chunks || row >= p.rows) return;

  const int seq = row_seq[row];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int ntok = p.has_ntok ? row_ntok[row] : 1;
  const int t_base = p.t_off + c_local * 16;
  if (t_base >= ntok) return;
  const int c_eff = (ntok - t_base < 16) ? (ntok - t_base) : 16;
  const int tok0 = p.has_tok0 ? row_tok0[row] : row;

  const size_t slot = (size_t(row) * size_t(p.n_heads) + size_t(h)) * size_t(p.slab_chunks) + size_t(c_local);
  device half* W_slot = W_buf + slot * (48u * 128u);
  device half* K_end_slot = K_end_buf + slot * (48u * 128u);
  device half* U_slot = U_buf + slot * (48u * 64u);
  device half* Q_sc_slot = Q_sc_buf + slot * (16u * 128u);
  device half* P_slot = P_buf + slot * (16u * 48u);

  union KMem {
    half s_k[48][128];
    float s_u[48][64];
  };
  union QAMem {
    half s_q[8][128];
    half s_A_tri[1128];
  };
  threadgroup KMem u_k;                // 12,288 B
  threadgroup QAMem u_qa;              //  2,256 B
  threadgroup float s_tile[4][8][8];   //  1,024 B
  threadgroup float s_gamma[16];       //     64 B
  threadgroup float s_beta[48];        //    192 B
  threadgroup float s_exp_g[48];       //    192 B
  threadgroup float s_exp_end[48];     //    192 B  (total = 16,208 B <= 16 KB)

  const int sub = int(tid & 7u);
  const int grp = int(tid >> 3);  // 0..15

  // Step 1a: Load and L2-normalize 48 rows of k into u_k.s_k[48][128].
  #pragma unroll
  for (int pass = 0; pass < 3; ++pass) {
    const int m = pass * 16 + grp;
    const int t = m / 3;
    const int j = m - t * 3;
    float4 k_reg[4];
    float nsum = 0.0f;
    if (t < c_eff) {
      const size_t tok = size_t(tok0 + t_base + t);
      device const packed_ushort4* k_ptr4 = reinterpret_cast<device const packed_ushort4*>(
          k + tok * size_t(p.ldk) + size_t(h * 3 + j) * 128u);
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float4 kv = bf16_p4_to_f4(k_ptr4[i * 8 + sub]);
        k_reg[i] = kv;
        nsum += dot(kv, kv);
      }
    } else {
      #pragma unroll
      for (int i = 0; i < 4; ++i) k_reg[i] = float4(0.0f);
    }
    nsum += simd_shuffle_xor(nsum, 1);
    nsum += simd_shuffle_xor(nsum, 2);
    nsum += simd_shuffle_xor(nsum, 4);
    const float inv = (t < c_eff) ? rsqrt(nsum + kL2Eps) : 0.0f;
    threadgroup half4* dst_k4 = reinterpret_cast<threadgroup half4*>(u_k.s_k[m]);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      dst_k4[i * 8 + sub] = half4(k_reg[i] * inv);
    }
  }

  // Step 1b: Compute per-token decay g_t <= 0 and Householder beta[0..47].
  if (tid < 16u) {
    float g_t = 0.0f;
    if (int(tid) < c_eff) {
      const float exp_a_log = exp(bf16_to_f32(a_log[h]));
      const float dt_b = bf16_to_f32(dt_bias[h]);
      const size_t tok = size_t(tok0 + t_base + int(tid));
      const float a_val = bf16_to_f32(a[tok * size_t(p.lda) + size_t(h)]);
      g_t = -exp_a_log * softplus_f(a_val + dt_b);
    }
    s_gamma[tid] = g_t;
  }
  if (tid < 48u) {
    const int t = int(tid) / 3;
    const int j = int(tid) - t * 3;
    float b_val = 0.0f;
    if (t < c_eff) {
      const size_t tok = size_t(tok0 + t_base + t);
      b_val = sigmoid_f(bf16_to_f32(b[tok * size_t(p.ldb) + size_t(h * 3 + j)]));
    }
    s_beta[tid] = b_val;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    float acc = 0.0f;
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
      acc += s_gamma[t];
      s_gamma[t] = acc;
    }
    g_end_buf[slot] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid < 48u) {
    const float gm = s_gamma[int(tid) / 3];
    s_exp_g[tid] = exp(gm);
    s_exp_end[tid] = exp(s_gamma[15] - gm);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Write K_end (48x128 FP16) directly to scratch.
  for (int m = 0; m < 48; ++m) {
    K_end_slot[m * 128 + int(tid)] = half(s_exp_end[m] * float(u_k.s_k[m][tid]));
  }

  // Step 2a: Load Q in 2 halves of 8 rows into u_qa.s_q[8][128], write Q_sc_slot, and compute P = Q @ K^T via MMA.
  #pragma unroll
  for (int qb = 0; qb < 2; ++qb) {
    if (grp < 8) {
      const int t = qb * 8 + grp;
      float4 q_reg[4];
      float nsum = 0.0f;
      if (t < c_eff) {
        const size_t tok = size_t(tok0 + t_base + t);
        device const packed_ushort4* q_ptr4 = reinterpret_cast<device const packed_ushort4*>(
            q + tok * size_t(p.ldq) + size_t(h) * 128u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float4 qv = bf16_p4_to_f4(q_ptr4[i * 8 + sub]);
          q_reg[i] = qv;
          nsum += dot(qv, qv);
        }
      } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) q_reg[i] = float4(0.0f);
      }
      nsum += simd_shuffle_xor(nsum, 1);
      nsum += simd_shuffle_xor(nsum, 2);
      nsum += simd_shuffle_xor(nsum, 4);
      const float inv_q = (t < c_eff) ? (rsqrt(nsum + kL2Eps) * rsqrt(128.0f)) : 0.0f;
      threadgroup half4* dst_q4 = reinterpret_cast<threadgroup half4*>(u_qa.s_q[grp]);
      device half4* qsc4 = reinterpret_cast<device half4*>(Q_sc_slot + size_t(t) * 128u);
      const float eg = s_exp_g[t * 3];
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float4 qn = q_reg[i] * inv_q;
        dst_q4[i * 8 + sub] = half4(qn);
        qsc4[i * 8 + sub] = half4(qn * eg);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 6 column blocks of 8 in K (0..47): distribute across 4 SIMD groups (sg = 0..3, then sg = 0..1).
    for (int cb = int(sg); cb < 6; cb += 4) {
      const int i0 = cb * 8;
      const int max_t = qb * 8 + 7;
      if (i0 < (max_t + 1) * 3) {
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (int kk = 0; kk < 128; kk += 8) {
          simdgroup_half8x8 aq, bk;
          simdgroup_load(aq, &u_qa.s_q[0][kk], 128);
          simdgroup_load(bk, &u_k.s_k[i0][kk], 128, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(acc, aq, bk, acc);
        }
        simdgroup_store(acc, &s_tile[sg][0][0], 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (int e = int(lane); e < 64; e += 32) {
          const int rt = e >> 3;
          const int ci = e & 7;
          const int t = qb * 8 + rt;
          const int i = i0 + ci;
          const float val = (i < (t + 1) * 3) ? (exp(s_gamma[t] - s_gamma[i / 3]) * s_tile[sg][rt][ci]) : 0.0f;
          P_slot[t * 48 + i] = half(val);
        }
      } else {
        for (int e = int(lane); e < 64; e += 32) {
          const int rt = e >> 3;
          const int ci = e & 7;
          P_slot[(qb * 8 + rt) * 48 + i0 + ci] = half(0.0f);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Step 2b: Compute strictly lower triangular A[m][i] via 21 lower-triangular 8x8 MMA tiles of K @ K^T.
  // Tile index tidx in 0..20 maps to (rb, cb) with 0 <= cb <= rb < 6.
  for (int tidx = int(sg); tidx < 21; tidx += 4) {
    // Map linear index 0..20 to (rb, cb) with 0 <= cb <= rb < 6.
    int rb = 0;
    int rem = tidx;
    while (rem > rb) {
      rem -= (rb + 1);
      ++rb;
    }
    const int cb = rem;
    const int m0 = rb * 8;
    const int i0 = cb * 8;
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma unroll
    for (int kk = 0; kk < 128; kk += 8) {
      simdgroup_half8x8 am, bi;
      simdgroup_load(am, &u_k.s_k[m0][kk], 128);
      simdgroup_load(bi, &u_k.s_k[i0][kk], 128, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc, am, bi, acc);
    }
    simdgroup_store(acc, &s_tile[sg][0][0], 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = int(lane); e < 64; e += 32) {
      const int rm = e >> 3;
      const int ci = e & 7;
      const int m = m0 + rm;
      const int i = i0 + ci;
      if (i < m) {
        u_qa.s_A_tri[(m * (m - 1)) / 2 + i] = half(s_beta[m] * exp(s_gamma[m / 3] - s_gamma[i / 3]) * s_tile[sg][rm][ci]);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 3: Forward substitution (I + A) W = K_scaled in FP32, all 128 columns in parallel in-place in u_k.s_k.
  {
    const int d = int(tid);
    for (int m = 0; m < 48; ++m) {
      float acc = s_beta[m] * s_exp_g[m] * float(u_k.s_k[m][d]);
      const int row_off = (m * (m - 1)) / 2;
      for (int i = 0; i < m; ++i) {
        acc = fma(-float(u_qa.s_A_tri[row_off + i]), float(u_k.s_k[i][d]), acc);
      }
      const half wh = half(acc);
      u_k.s_k[m][d] = wh;
      W_slot[m * 128 + d] = wh;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 4: Forward substitution (I + A) U = V_scaled in FP32 using u_k.s_u[48][64].
  if (tid < 64u) {
    const int dv = int(tid);
    for (int m = 0; m < 48; ++m) {
      const int t = m / 3;
      const int j = m - t * 3;
      float v_val = 0.0f;
      if (t < c_eff) {
        const size_t tok = size_t(tok0 + t_base + t);
        v_val = bf16_to_f32(v[tok * size_t(p.ldv) + size_t(h * 3 + j) * 64u + size_t(dv)]);
      }
      float acc = s_beta[m] * v_val;
      const int row_off = (m * (m - 1)) / 2;
      for (int i = 0; i < m; ++i) {
        acc = fma(-float(u_qa.s_A_tri[row_off + i]), u_k.s_u[i][dv], acc);
      }
      u_k.s_u[m][dv] = acc;
      U_slot[m * 64 + dv] = half(acc);
    }
  }
}

struct GdpChunkScanP {
  uint64_t fixed_stride;
  uint64_t state_off;
  int32_t ldy;
  int32_t max_seqs;
  int32_t rows;
  int32_t n_heads;
  int32_t t_off;
  int32_t slab_chunks;
  int32_t has_ntok;
  int32_t has_tok0;
};

// Kernel 2: Register-resident FP32 S_tile (16x128) scan across slab chunks using TG-staged simdgroup_half8x8 -> FP32 MMA.
// Grid: (n_heads * 4, rows) (dv_tile = 16 -> 96 TGs for 24 heads = 2 TGs/core on 48-core M1 Ultra), TG: 128 (4 SIMD groups).
// TG memory: 9,984 bytes (9.75 KB).
kernel void nemochonk_gdp_chunk_scan_out_128x64_k(device const half* W_buf [[buffer(0)]],
                                                  device const half* K_end_buf [[buffer(1)]],
                                                  device const half* U_buf [[buffer(2)]],
                                                  device const half* Q_sc_buf [[buffer(3)]],
                                                  device const half* P_buf [[buffer(4)]],
                                                  device const float* g_end_buf [[buffer(5)]],
                                                  device uint8_t* fixed_base [[buffer(6)]],
                                                  device uint16_t* y_out [[buffer(7)]],
                                                  device const int32_t* row_seq [[buffer(8)]],
                                                  device const int32_t* row_ntok [[buffer(9)]],
                                                  device const int32_t* row_tok0 [[buffer(10)]],
                                                  constant GdpChunkScanP& p [[buffer(11)]],
                                                  uint tid [[thread_index_in_threadgroup]],
                                                  uint2 bid [[threadgroup_position_in_grid]]) {
  const int bx = int(bid.x);
  const int h = bx >> 2;
  const int dv0 = (bx & 3) * 16;
  const int row = int(bid.y);
  const uint sg = tid >> 5;  // 0..3
  if (h >= p.n_heads || row >= p.rows) return;

  const int seq = row_seq[row];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int ntok = p.has_ntok ? row_ntok[row] : 1;
  if (p.t_off >= ntok) return;
  const int rem_tok = ntok - p.t_off;
  const int n_chunks = (((rem_tok + 15) >> 4) < p.slab_chunks) ? ((rem_tok + 15) >> 4) : p.slab_chunks;
  const int tok0 = p.has_tok0 ? row_tok0[row] : row;

  const size_t head_elems = 64u * 128u;
  device float* s_head =
      reinterpret_cast<device float*>(fixed_base + size_t(seq) * size_t(p.fixed_stride) + size_t(p.state_off)) +
      size_t(h) * head_elems;

  union ShMem {
    half s_S_h[16][128];
    struct {
      half s_P[16][48];
      float s_Y[16][16];
    } py;
  };
  union ScratchMem {
    float s_f[8][128];
    half s_wq[64][32];
    float s_ws[48][16];
    half s_k[16][128];
  };
  threadgroup ShMem u_sh;         // 4,096 B
  threadgroup ScratchMem u_sc;    // 4,096 B
  threadgroup half s_Ueff[48][16]; // 1,536 B
  threadgroup float s_diag[8][8];  //   256 B  (total = 9,984 B)

  if (tid < 64u) {
    s_diag[tid >> 3][tid & 7u] = 0.0f;
  }

  // Load initial S_tile (16x128 FP32) into register-resident simdgroup_float8x8 s_mat[2][4].
  simdgroup_float8x8 s_mat[2][4];
  #pragma unroll
  for (int rb = 0; rb < 2; ++rb) {
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
      u_sc.s_f[r][tid] = s_head[size_t(dv0 + rb * 8 + r) * 128u + size_t(tid)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (int jb = 0; jb < 4; ++jb) {
      simdgroup_load(s_mat[rb][jb], &u_sc.s_f[0][sg * 32u + jb * 8u], 128);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const size_t slot_base = (size_t(row) * size_t(p.n_heads) + size_t(h)) * size_t(p.slab_chunks);

  for (int c_local = 0; c_local < n_chunks; ++c_local) {
    const size_t slot = slot_base + size_t(c_local);
    const int t_base = p.t_off + c_local * 16;
    const int c_eff = (ntok - t_base < 16) ? (ntok - t_base) : 16;

    device const half* W_c = W_buf + slot * (48u * 128u);
    device const half* K_end_c = K_end_buf + slot * (48u * 128u);
    device const half* U_c = U_buf + slot * (48u * 64u);
    device const half* Q_sc_c = Q_sc_buf + slot * (16u * 128u);
    device const half* P_c = P_buf + slot * (16u * 48u);

    // Stage current S_tile (FP32 registers) -> u_sh.s_S_h[16][128] (FP16).
    #pragma unroll
    for (int rb = 0; rb < 2; ++rb) {
      #pragma unroll
      for (int jb = 0; jb < 4; ++jb) {
        simdgroup_store(s_mat[rb][jb], &u_sc.s_f[0][sg * 32u + jb * 8u], 128);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      #pragma unroll
      for (int r = 0; r < 8; ++r) {
        u_sh.s_S_h[rb * 8 + r][tid] = half(u_sc.s_f[r][tid]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Phase 1: SIMD groups 0..2 compute W[sg*16..+15] @ S^T; SIMD group 3 computes Q_sc @ S^T.
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const half4* W_c4 = reinterpret_cast<device const half4*>(W_c);
    device const half4* Q_c4 = reinterpret_cast<device const half4*>(Q_sc_c);
    threadgroup half4* wq4 = reinterpret_cast<threadgroup half4*>(&u_sc.s_wq[0][0]);

    #pragma unroll
    for (int kk = 0; kk < 128; kk += 32) {
      const int kk4 = kk >> 2;
      #pragma unroll
      for (int pass = 0; pass < 4; ++pass) {
        const int idx = pass * 128 + int(tid);
        const int r = idx >> 3;
        const int c4 = idx & 7;
        wq4[idx] = (r < 48) ? W_c4[r * 32 + kk4 + c4] : Q_c4[(r - 48) * 32 + kk4 + c4];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      #pragma unroll
      for (int k2 = 0; k2 < 32; k2 += 8) {
        simdgroup_half8x8 a0, a1, bs0, bs1;
        simdgroup_load(a0, &u_sc.s_wq[sg * 16u + 0u][k2], 32);
        simdgroup_load(a1, &u_sc.s_wq[sg * 16u + 8u][k2], 32);
        simdgroup_load(bs0, &u_sh.s_S_h[0][kk + k2], 128, ulong2(0, 0), true);
        simdgroup_load(bs1, &u_sh.s_S_h[8][kk + k2], 128, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc00, a0, bs0, acc00);
        simdgroup_multiply_accumulate(acc01, a0, bs1, acc01);
        simdgroup_multiply_accumulate(acc10, a1, bs0, acc10);
        simdgroup_multiply_accumulate(acc11, a1, bs1, acc11);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store W @ S^T into u_sc.s_ws[48][16] (FP32) for sg < 3.
    if (sg < 3u) {
      simdgroup_store(acc00, &u_sc.s_ws[sg * 16u + 0u][0], 16);
      simdgroup_store(acc01, &u_sc.s_ws[sg * 16u + 0u][8], 16);
      simdgroup_store(acc10, &u_sc.s_ws[sg * 16u + 8u][0], 16);
      simdgroup_store(acc11, &u_sc.s_ws[sg * 16u + 8u][8], 16);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Compute U_eff[48][16] = U - W @ S^T into s_Ueff[48][16] (FP16), stage P_c into u_sh.py.s_P,
    // and set diagonal decay matrix s_diag.
    #pragma unroll
    for (int pass = 0; pass < 6; ++pass) {
      const int idx = pass * 128 + int(tid);
      const int m = idx >> 4;
      const int c = idx & 15;
      s_Ueff[m][c] = half(float(U_c[size_t(m) * 64u + size_t(dv0 + c)]) - u_sc.s_ws[m][c]);
    }
    device const half4* P_c4 = reinterpret_cast<device const half4*>(P_c);
    threadgroup half4* sp4 = reinterpret_cast<threadgroup half4*>(&u_sh.py.s_P[0][0]);
    for (int idx = int(tid); idx < 192; idx += 128) {
      sp4[idx] = P_c4[idx];
    }
    if (tid < 8u) {
      s_diag[tid][tid] = exp(g_end_buf[slot]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: SIMD group 3 finishes Y = Q_sc @ S^T + P @ U_eff -> u_sh.py.s_Y[16][16].
    if (sg == 3u) {
      #pragma unroll
      for (int kk = 0; kk < 48; kk += 8) {
        simdgroup_half8x8 ap0, ap1, bu0, bu1;
        simdgroup_load(ap0, &u_sh.py.s_P[0][kk], 48);
        simdgroup_load(ap1, &u_sh.py.s_P[8][kk], 48);
        simdgroup_load(bu0, &s_Ueff[kk][0], 16);
        simdgroup_load(bu1, &s_Ueff[kk][8], 16);
        simdgroup_multiply_accumulate(acc00, ap0, bu0, acc00);
        simdgroup_multiply_accumulate(acc01, ap0, bu1, acc01);
        simdgroup_multiply_accumulate(acc10, ap1, bu0, acc10);
        simdgroup_multiply_accumulate(acc11, ap1, bu1, acc11);
      }
      simdgroup_store(acc00, &u_sh.py.s_Y[0][0], 16);
      simdgroup_store(acc01, &u_sh.py.s_Y[0][8], 16);
      simdgroup_store(acc10, &u_sh.py.s_Y[8][0], 16);
      simdgroup_store(acc11, &u_sh.py.s_Y[8][8], 16);
    }

    // Phase 3: All 4 SIMD groups scale s_mat by exp(g_end) and accumulate U_eff^T @ K_end.
    simdgroup_float8x8 d_diag;
    simdgroup_load(d_diag, &s_diag[0][0], 8);
    #pragma unroll
    for (int rb = 0; rb < 2; ++rb) {
      #pragma unroll
      for (int jb = 0; jb < 4; ++jb) {
        simdgroup_float8x8 tmp;
        simdgroup_multiply(tmp, d_diag, s_mat[rb][jb]);
        s_mat[rb][jb] = tmp;
      }
    }

    device const half4* K_c4 = reinterpret_cast<device const half4*>(K_end_c);
    threadgroup half4* sk4 = reinterpret_cast<threadgroup half4*>(&u_sc.s_k[0][0]);
    #pragma unroll
    for (int kk = 0; kk < 48; kk += 16) {
      const int base4 = kk * 32;
      #pragma unroll
      for (int pass = 0; pass < 4; ++pass) {
        const int idx = pass * 128 + int(tid);
        sk4[idx] = K_c4[base4 + idx];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      #pragma unroll
      for (int k2 = 0; k2 < 16; k2 += 8) {
        simdgroup_half8x8 au0, au1, bk0, bk1, bk2, bk3;
        simdgroup_load(au0, &s_Ueff[kk + k2][0], 16, ulong2(0, 0), true);
        simdgroup_load(au1, &s_Ueff[kk + k2][8], 16, ulong2(0, 0), true);
        simdgroup_load(bk0, &u_sc.s_k[k2][sg * 32u + 0u], 128);
        simdgroup_load(bk1, &u_sc.s_k[k2][sg * 32u + 8u], 128);
        simdgroup_load(bk2, &u_sc.s_k[k2][sg * 32u + 16u], 128);
        simdgroup_load(bk3, &u_sc.s_k[k2][sg * 32u + 24u], 128);
        simdgroup_multiply_accumulate(s_mat[0][0], au0, bk0, s_mat[0][0]);
        simdgroup_multiply_accumulate(s_mat[0][1], au0, bk1, s_mat[0][1]);
        simdgroup_multiply_accumulate(s_mat[0][2], au0, bk2, s_mat[0][2]);
        simdgroup_multiply_accumulate(s_mat[0][3], au0, bk3, s_mat[0][3]);
        simdgroup_multiply_accumulate(s_mat[1][0], au1, bk0, s_mat[1][0]);
        simdgroup_multiply_accumulate(s_mat[1][1], au1, bk1, s_mat[1][1]);
        simdgroup_multiply_accumulate(s_mat[1][2], au1, bk2, s_mat[1][2]);
        simdgroup_multiply_accumulate(s_mat[1][3], au1, bk3, s_mat[1][3]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Phase 4: Write Y_tile (c_eff x 16) from u_sh.py.s_Y to y_out (256 elements -> 2 per thread).
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int idx = pass * 128 + int(tid);
      const int t = idx >> 4;
      const int c = idx & 15;
      if (t < c_eff) {
        const size_t tok = size_t(tok0 + t_base + t);
        y_out[tok * size_t(p.ldy) + size_t(h) * 64u + size_t(dv0 + c)] = f32_to_bf16(u_sh.py.s_Y[t][c]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Store updated S_tile back to fixed_base.
  #pragma unroll
  for (int rb = 0; rb < 2; ++rb) {
    #pragma unroll
    for (int jb = 0; jb < 4; ++jb) {
      simdgroup_store(s_mat[rb][jb], &u_sc.s_f[0][sg * 32u + jb * 8u], 128);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
      s_head[size_t(dv0 + rb * 8 + r) * 128u + size_t(tid)] = u_sc.s_f[r][tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Generic GDP recurrence fallback for arbitrary (d_qk, d_v) with d_qk <= 1024.
kernel void nemochonk_gdp_recurrence_generic_k(device const uint16_t* q [[buffer(0)]],
                                               device const uint16_t* k [[buffer(1)]],
                                               device const uint16_t* v [[buffer(2)]],
                                               device const uint16_t* a [[buffer(3)]],
                                               device const uint16_t* b [[buffer(4)]],
                                               device const uint16_t* a_log [[buffer(5)]],
                                               device const uint16_t* dt_bias [[buffer(6)]],
                                               device uint8_t* fixed_base [[buffer(7)]],
                                               device uint16_t* y_out [[buffer(8)]],
                                               device const int32_t* row_seq [[buffer(9)]],
                                               device const int32_t* row_ntok [[buffer(10)]],
                                               device const int32_t* row_tok0 [[buffer(11)]],
                                               device uint8_t* save_steps [[buffer(12)]],
                                               constant GdpRecurrenceP& p [[buffer(13)]],
                                               uint tid [[thread_index_in_threadgroup]],
                                               uint2 bid [[threadgroup_position_in_grid]]) {
  constexpr float kL2Eps = 1e-6f;
  const float q_scale = rsqrt(float(p.d_qk));

  const int h = int(bid.x);
  const int row = int(bid.y);
  if (h >= p.n_heads || row >= p.rows) return;

  const int seq = row_seq[row];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int ntok = p.has_ntok ? row_ntok[row] : 1;
  if (ntok <= 0) return;
  const int tok0 = p.has_tok0 ? row_tok0[row] : row;

  const uint lane = tid & 31u;
  const uint warp = tid >> 5;
  threadgroup float qk_s[1024];
  threadgroup float red[8];

  const size_t head_elems = size_t(p.d_v) * size_t(p.d_qk);
  device float* s_head =
      reinterpret_cast<device float*>(fixed_base + size_t(seq) * size_t(p.fixed_stride) + size_t(p.state_off)) +
      size_t(h) * head_elems;

  const float exp_a_log = exp(bf16_to_f32(a_log[h]));
  const float dt_b = bf16_to_f32(dt_bias[h]);

  for (int t = 0; t < ntok; ++t) {
    const size_t tok = size_t(tok0 + t);
    const float a_val = bf16_to_f32(a[tok * size_t(p.lda) + size_t(h)]);
    const float decay = exp(-exp_a_log * softplus_f(a_val + dt_b));

    for (size_t idx = size_t(tid); idx < head_elems; idx += 256u) {
      s_head[idx] *= decay;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int j = 0; j < p.num_householder; ++j) {
      device const uint16_t* k_ptr =
          k + tok * size_t(p.ldk) + size_t(h * p.num_householder + j) * size_t(p.d_qk);
      float ss = 0.0f;
      for (int i = int(tid); i < p.d_qk; i += 256) {
        const float kv = bf16_to_f32(k_ptr[i]);
        qk_s[i] = kv;
        ss = fma(kv, kv, ss);
      }
      const float total = block_sum_256(ss, lane, warp, red);
      const float inv = rsqrt(total + kL2Eps);
      for (int i = int(tid); i < p.d_qk; i += 256) qk_s[i] *= inv;
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const float beta = sigmoid_f(bf16_to_f32(b[tok * size_t(p.ldb) + size_t(h * p.num_householder + j)]));
      device const uint16_t* v_ptr =
          v + tok * size_t(p.ldv) + size_t(h * p.num_householder + j) * size_t(p.d_v);

      for (int dv = int(tid); dv < p.d_v; dv += 256) {
        device float* sr = s_head + size_t(dv) * size_t(p.d_qk);
        float pred = 0.0f;
        for (int i = 0; i < p.d_qk; ++i) pred = fma(sr[i], qk_s[i], pred);
        const float delta = beta * (bf16_to_f32(v_ptr[dv]) - pred);
        for (int i = 0; i < p.d_qk; ++i) sr[i] = fma(delta, qk_s[i], sr[i]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const uint16_t* q_ptr = q + tok * size_t(p.ldq) + size_t(h) * size_t(p.d_qk);
    float ss = 0.0f;
    for (int i = int(tid); i < p.d_qk; i += 256) {
      const float qv = bf16_to_f32(q_ptr[i]);
      qk_s[i] = qv;
      ss = fma(qv, qv, ss);
    }
    const float total = block_sum_256(ss, lane, warp, red);
    const float inv = rsqrt(total + kL2Eps);
    for (int i = int(tid); i < p.d_qk; i += 256) qk_s[i] *= inv;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int dv = int(tid); dv < p.d_v; dv += 256) {
      device const float* sr = s_head + size_t(dv) * size_t(p.d_qk);
      float y_val = 0.0f;
      for (int i = 0; i < p.d_qk; ++i) y_val = fma(sr[i], qk_s[i], y_val);
      y_out[tok * size_t(p.ldy) + size_t(h) * size_t(p.d_v) + size_t(dv)] = f32_to_bf16(y_val * q_scale);
    }

    if (p.has_save && t < p.save_max_steps) {
      device float* ckpt_head =
          reinterpret_cast<device float*>(save_steps +
                                          size_t(row * p.save_max_steps + t) * size_t(p.save_step_stride) +
                                          size_t(p.state_off)) +
          size_t(h) * head_elems;
      for (size_t idx = size_t(tid); idx < head_elems; idx += 256u) {
        ckpt_head[idx] = s_head[idx];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

struct GdpGateNormP {
  int32_t ldy;
  int32_t ldz;
  int32_t ldo;
  int32_t tokens;
  int32_t n_heads;
  int32_t d_v;
  float eps;
};

// Zero-LDS simdgroup-32 gate-before-norm fast path for d_v == 64 (2 BF16 elements per lane).
// Grid: (div_up(n_heads * tokens, 4)), TG: 128 (4 simdgroups; each simdgroup owns one (t, h) head).
kernel void nemochonk_gdp_mamba2_gate_norm_64_w32_k(device const uint16_t* y [[buffer(0)]],
                                                    device const uint16_t* z [[buffer(1)]],
                                                    device const uint16_t* o_norm_w [[buffer(2)]],
                                                    device uint16_t* out [[buffer(3)]],
                                                    constant GdpGateNormP& p [[buffer(4)]],
                                                    uint tid [[thread_index_in_threadgroup]],
                                                    uint bid [[threadgroup_position_in_grid]]) {
  const int sg_id = int(bid) * 4 + int(tid >> 5);
  const int total_ht = p.tokens * p.n_heads;
  if (sg_id >= total_ht) return;
  const int t = sg_id / p.n_heads;
  const int h = sg_id - t * p.n_heads;
  const int lane = int(tid & 31u);
  const int col2 = h * 32 + lane;

  const packed_ushort2 y2 = reinterpret_cast<device const packed_ushort2*>(y + size_t(t) * size_t(p.ldy))[col2];
  const packed_ushort2 z2 = reinterpret_cast<device const packed_ushort2*>(z + size_t(t) * size_t(p.ldz))[col2];
  const float u0 = bf16_to_f32(y2.x) * silu_f(bf16_to_f32(z2.x));
  const float u1 = bf16_to_f32(y2.y) * silu_f(bf16_to_f32(z2.y));

  const float tot = simd_sum(fma(u0, u0, u1 * u1));
  const float inv = rsqrt(tot * (1.0f / 64.0f) + p.eps);

  const packed_ushort2 nw2 = reinterpret_cast<device const packed_ushort2*>(o_norm_w)[col2];
  const uint16_t o0 = f32_to_bf16(u0 * inv * bf16_to_f32(nw2.x));
  const uint16_t o1 = f32_to_bf16(u1 * inv * bf16_to_f32(nw2.y));
  reinterpret_cast<device packed_ushort2*>(out + size_t(t) * size_t(p.ldo))[col2] = packed_ushort2(o0, o1);
}

// Generic gate-before-norm fallback for arbitrary d_v: Grid (n_heads, tokens), TG 256.
kernel void nemochonk_gdp_mamba2_gate_norm_generic_k(device const uint16_t* y [[buffer(0)]],
                                                     device const uint16_t* z [[buffer(1)]],
                                                     device const uint16_t* o_norm_w [[buffer(2)]],
                                                     device uint16_t* out [[buffer(3)]],
                                                     constant GdpGateNormP& p [[buffer(4)]],
                                                     uint tid [[thread_index_in_threadgroup]],
                                                     uint2 bid [[threadgroup_position_in_grid]]) {
  const int h = int(bid.x);
  const int t = int(bid.y);
  if (h >= p.n_heads || t >= p.tokens) return;
  const uint lane = tid & 31u;
  const uint warp = tid >> 5;

  const size_t y_base = size_t(t) * size_t(p.ldy) + size_t(h * p.d_v);
  const size_t z_base = size_t(t) * size_t(p.ldz) + size_t(h * p.d_v);
  const size_t o_base = size_t(t) * size_t(p.ldo) + size_t(h * p.d_v);
  device const uint16_t* nw_ptr = o_norm_w + size_t(h * p.d_v);

  threadgroup float red[8];
  float ss = 0.0f;
  for (int d = int(tid); d < p.d_v; d += 256) {
    const float u = bf16_to_f32(y[y_base + size_t(d)]) * silu_f(bf16_to_f32(z[z_base + size_t(d)]));
    ss = fma(u, u, ss);
  }
  const float total = block_sum_256(ss, lane, warp, red);
  const float inv = rsqrt(total / float(p.d_v) + p.eps);
  for (int d = int(tid); d < p.d_v; d += 256) {
    const float u = bf16_to_f32(y[y_base + size_t(d)]) * silu_f(bf16_to_f32(z[z_base + size_t(d)]));
    out[o_base + size_t(d)] = f32_to_bf16(u * inv * bf16_to_f32(nw_ptr[d]));
  }
}

struct CopyP {
  uint64_t count;
};

kernel void nemochonk_copy_u128_k(device uint4* dst [[buffer(0)]],
                                  device const uint4* src [[buffer(1)]],
                                  constant CopyP& p [[buffer(2)]],
                                  uint gid [[thread_position_in_grid]],
                                  uint grid_size [[threads_per_grid]]) {
  for (uint64_t i = uint64_t(gid); i < p.count; i += uint64_t(grid_size)) {
    dst[i] = src[i];
  }
}

kernel void nemochonk_copy_u32_k(device uint32_t* dst [[buffer(0)]],
                                 device const uint32_t* src [[buffer(1)]],
                                 constant CopyP& p [[buffer(2)]],
                                 uint gid [[thread_position_in_grid]],
                                 uint grid_size [[threads_per_grid]]) {
  for (uint64_t i = uint64_t(gid); i < p.count; i += uint64_t(grid_size)) {
    dst[i] = src[i];
  }
}

kernel void nemochonk_copy_u8_k(device uint8_t* dst [[buffer(0)]],
                                device const uint8_t* src [[buffer(1)]],
                                constant CopyP& p [[buffer(2)]],
                                uint gid [[thread_position_in_grid]],
                                uint grid_size [[threads_per_grid]]) {
  for (uint64_t i = uint64_t(gid); i < p.count; i += uint64_t(grid_size)) {
    dst[i] = src[i];
  }
}

// ---- 3. Clamped Squared-ReLU & Residual Add ----

struct ClampedSqReluP {
  int64_t count;
  float clamp_val;
  float _pad;
};

kernel void nemochonk_clamped_sq_relu_k(device uint16_t* x [[buffer(0)]],
                                        constant ClampedSqReluP& p [[buffer(1)]],
                                        uint gid [[thread_position_in_grid]],
                                        uint grid_size [[threads_per_grid]]) {
  for (int64_t i = int64_t(gid); i < p.count; i += int64_t(grid_size)) {
    const float xf = bf16_to_f32(x[i]);
    x[i] = f32_to_bf16(clamped_sq_relu_f(xf, p.clamp_val));
  }
}

struct AddBf16P {
  int32_t ldd;
  int32_t lds;
  int32_t tokens;
  int32_t dim;
};

kernel void nemochonk_add_bf16_k(device uint16_t* dst [[buffer(0)]],
                                 device const uint16_t* src [[buffer(1)]],
                                 constant AddBf16P& p [[buffer(2)]],
                                 uint2 gid [[thread_position_in_grid]]) {
  const int d = int(gid.x);
  const int t = int(gid.y);
  if (d >= p.dim || t >= p.tokens) return;
  const size_t di = size_t(t) * size_t(p.ldd) + size_t(d);
  const size_t si = size_t(t) * size_t(p.lds) + size_t(d);
  dst[di] = f32_to_bf16(bf16_to_f32(dst[di]) + bf16_to_f32(src[si]));
}

// ---- 4. Latent MoE Top-K Router & MXFP4 Expert Kernels ----

inline bool better_expert(float sel_a, int id_a, float sel_b, int id_b) {
  return (sel_a > sel_b) || (sel_a == sel_b && id_a < id_b);
}

struct MoeTopkP {
  int32_t ldl;
  int32_t tokens;
  int32_t num_experts;
  int32_t topk;
  int32_t has_biases;
  float routed_scale;
};

// Grid: (tokens), TG: 256. 2-stage warp-local top-K (1 TG barrier) for num_experts <= 512 && topk <= 16; fallback otherwise.
kernel void nemochonk_moe_topk_k(device const uint16_t* logits [[buffer(0)]],
                                 device const float* router_biases [[buffer(1)]],
                                 device int32_t* top_idx [[buffer(2)]],
                                 device float* top_w [[buffer(3)]],
                                 constant MoeTopkP& p [[buffer(4)]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint bid [[threadgroup_position_in_grid]]) {
  const int t = int(bid);
  if (t >= p.tokens) return;

  device const uint16_t* lrow = logits + size_t(t) * size_t(p.ldl);
  const uint warp = tid >> 5;
  const uint lane = tid & 31u;

  if (p.num_experts <= 512 && p.topk <= 16) {
    threadgroup float cand_sel[128];
    threadgroup float cand_s[128];
    threadgroup int32_t cand_id[128];

    const int e0 = int(warp) * 64 + int(lane);
    const int e1 = e0 + 32;
    float sel0 = -INFINITY;
    float s0 = 0.0f;
    float sel1 = -INFINITY;
    float s1 = 0.0f;
    if (e0 < p.num_experts) {
      s0 = sigmoid_f(bf16_to_f32(lrow[e0]));
      sel0 = s0 + (p.has_biases ? router_biases[e0] : 0.0f);
    }
    if (e1 < p.num_experts) {
      s1 = sigmoid_f(bf16_to_f32(lrow[e1]));
      sel1 = s1 + (p.has_biases ? router_biases[e1] : 0.0f);
    }

    // Stage 1: Each SIMD group extracts its local top-K in registers (zero TG barriers).
    const int w_base = int(warp) * p.topk;
    for (int k = 0; k < p.topk; ++k) {
      float best_sel = sel0;
      float best_s = s0;
      int32_t best_id = (e0 < p.num_experts) ? e0 : p.num_experts;
      if (e1 < p.num_experts && better_expert(sel1, e1, best_sel, best_id)) {
        best_sel = sel1;
        best_s = s1;
        best_id = e1;
      }
      const float max_sel = simd_max(best_sel);
      const int32_t tie_id = (best_sel == max_sel && best_id < p.num_experts) ? best_id : p.num_experts;
      const int32_t win_id = simd_min(tie_id);
      const float win_s = simd_shuffle(best_s, ushort(win_id & 31));
      if (win_id < p.num_experts) {
        if (win_id == e0) {
          sel0 = -INFINITY;
        } else if (win_id == e1) {
          sel1 = -INFINITY;
        }
      }
      if (lane == 0u) {
        cand_sel[w_base + k] = (win_id < p.num_experts) ? max_sel : -INFINITY;
        cand_s[w_base + k] = (win_id < p.num_experts) ? win_s : 0.0f;
        cand_id[w_base + k] = win_id;
      }
    }

    // Single TG barrier between Stage 1 and Stage 2.
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 2: SIMD 0 merges 8 * topk candidates in registers (exact tie-break: lower expert id wins).
    if (warp == 0u) {
      const int n_cand = 8 * p.topk;
      float c_sel[4];
      float c_s[4];
      int32_t c_id[4];
      int c_cnt = 0;
      for (int idx = int(lane); idx < n_cand; idx += 32) {
        c_sel[c_cnt] = cand_sel[idx];
        c_s[c_cnt] = cand_s[idx];
        c_id[c_cnt] = cand_id[idx];
        ++c_cnt;
      }

      int32_t out_id[16];
      float out_s[16];
      float sum_s = 0.0f;
      for (int k = 0; k < p.topk; ++k) {
        float best_sel = -INFINITY;
        float best_s = 0.0f;
        int32_t best_id = p.num_experts;
        int best_slot = -1;
        for (int i = 0; i < c_cnt; ++i) {
          if (better_expert(c_sel[i], c_id[i], best_sel, best_id)) {
            best_sel = c_sel[i];
            best_s = c_s[i];
            best_id = c_id[i];
            best_slot = i;
          }
        }
        const float max_sel = simd_max(best_sel);
        const int32_t tie_id = (best_sel == max_sel && best_id < p.num_experts) ? best_id : p.num_experts;
        const int32_t win_id = simd_min(tie_id);
        const uint win_lane = simd_min((best_id == win_id && best_sel == max_sel) ? lane : 32u);
        const float win_s = simd_shuffle(best_s, ushort(win_lane & 31u));
        if (lane == win_lane && best_slot >= 0) {
          c_sel[best_slot] = -INFINITY;
        }
        out_id[k] = win_id;
        out_s[k] = win_s;
        sum_s += win_s;
      }

      if (int(lane) < p.topk) {
        const size_t dst = size_t(t) * size_t(p.topk) + size_t(lane);
        top_idx[dst] = out_id[lane];
        top_w[dst] = (sum_s > 0.0f) ? (p.routed_scale * out_s[lane] / sum_s) : 0.0f;
      }
    }
    return;
  }

  threadgroup float warp_sel[8];
  threadgroup float warp_s[8];
  threadgroup int32_t warp_id[8];
  threadgroup int32_t chosen_id[32];
  threadgroup float chosen_s[32];

  const bool use_regs = (p.num_experts <= 1024);
  float reg_s[4];
  float reg_sel[4];
  int reg_cnt = 0;
  if (use_regs) {
    for (int e = int(tid); e < p.num_experts; e += 256) {
      const float s = sigmoid_f(bf16_to_f32(lrow[e]));
      const float bias = p.has_biases ? router_biases[e] : 0.0f;
      reg_s[reg_cnt] = s;
      reg_sel[reg_cnt] = s + bias;
      ++reg_cnt;
    }
  }

  for (int k = 0; k < p.topk; ++k) {
    float best_sel = -INFINITY;
    float best_s = 0.0f;
    int32_t best_id = p.num_experts;

    if (use_regs) {
      for (int i = 0; i < reg_cnt; ++i) {
        const int e = int(tid) + i * 256;
        if (better_expert(reg_sel[i], e, best_sel, best_id)) {
          best_sel = reg_sel[i];
          best_s = reg_s[i];
          best_id = e;
        }
      }
    } else {
      for (int e = int(tid); e < p.num_experts; e += 256) {
        bool taken = false;
        for (int prev = 0; prev < k; ++prev) {
          if (chosen_id[prev] == e) {
            taken = true;
            break;
          }
        }
        if (taken) continue;
        const float s = sigmoid_f(bf16_to_f32(lrow[e]));
        const float sel = s + (p.has_biases ? router_biases[e] : 0.0f);
        if (better_expert(sel, e, best_sel, best_id)) {
          best_sel = sel;
          best_s = s;
          best_id = e;
        }
      }
    }

    // SIMD group reduction.
    for (ushort offset = 16u; offset > 0u; offset >>= 1) {
      const float o_sel = simd_shuffle_xor(best_sel, offset);
      const float o_s = simd_shuffle_xor(best_s, offset);
      const int32_t o_id = simd_shuffle_xor(best_id, offset);
      if (better_expert(o_sel, o_id, best_sel, best_id)) {
        best_sel = o_sel;
        best_s = o_s;
        best_id = o_id;
      }
    }
    if (lane == 0u) {
      warp_sel[warp] = best_sel;
      warp_s[warp] = best_s;
      warp_id[warp] = best_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
      float g_sel = warp_sel[0];
      float g_s = warp_s[0];
      int32_t g_id = warp_id[0];
      for (int w = 1; w < 8; ++w) {
        if (better_expert(warp_sel[w], warp_id[w], g_sel, g_id)) {
          g_sel = warp_sel[w];
          g_s = warp_s[w];
          g_id = warp_id[w];
        }
      }
      chosen_id[k] = g_id;
      chosen_s[k] = g_s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (use_regs) {
      const int32_t picked = chosen_id[k];
      if ((picked & 255) == int(tid)) {
        const int slot = picked >> 8;
        if (slot < reg_cnt) reg_sel[slot] = -INFINITY;
      }
    }
  }

  if (int(tid) < p.topk) {
    float sum_s = 0.0f;
    for (int k = 0; k < p.topk; ++k) sum_s += chosen_s[k];
    const size_t dst = size_t(t) * size_t(p.topk) + size_t(tid);
    top_idx[dst] = chosen_id[tid];
    top_w[dst] = (sum_s > 0.0f) ? (p.routed_scale * chosen_s[tid] / sum_s) : 0.0f;
  }
}

constant half kE2M1_h[16] = {
  0.0h, 0.5h, 1.0h, 1.5h, 2.0h, 3.0h, 4.0h, 6.0h,
  -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h
};

inline half4 decode_e2m1_4(uint16_t b2) {
  return half4(kE2M1_h[b2 & 15u], kE2M1_h[(b2 >> 4) & 15u],
               kE2M1_h[(b2 >> 8) & 15u], kE2M1_h[(b2 >> 12) & 15u]);
}

// Vectorized dot product of 32 MXFP4 nibbles (uint4) against 8 x half4 inputs using constant-cache E2M1 LUT.
inline float dot_mxfp4_u4(uint4 pk, half4 h0, half4 h1, half4 h2, half4 h3, half4 h4, half4 h5, half4 h6, half4 h7) {
  const float s0 = (float(dot(decode_e2m1_4(uint16_t(pk.x & 0xffffu)), h0)) +
                    float(dot(decode_e2m1_4(uint16_t(pk.x >> 16)), h1))) +
                   (float(dot(decode_e2m1_4(uint16_t(pk.y & 0xffffu)), h2)) +
                    float(dot(decode_e2m1_4(uint16_t(pk.y >> 16)), h3)));
  const float s1 = (float(dot(decode_e2m1_4(uint16_t(pk.z & 0xffffu)), h4)) +
                    float(dot(decode_e2m1_4(uint16_t(pk.z >> 16)), h5))) +
                   (float(dot(decode_e2m1_4(uint16_t(pk.w & 0xffffu)), h6)) +
                    float(dot(decode_e2m1_4(uint16_t(pk.w >> 16)), h7)));
  return s0 + s1;
}

struct Mxfp4W1P {
  int32_t ldx;
  int32_t tokens;
  int32_t topk;
  int32_t expert_hidden;
  int32_t latent_dim;
  float clamp_val;
};

// Decode-optimized 8-lane sub-warp MXFP4 W1 + clamped squared-ReLU for k_grp multiples of 8 (e.g. latent_dim=768, k_grp=24 -> 3 exact iters, 100% lane util).
// Zero LUT TG memory; 2 rows per 8-lane sub-warp (2x x reuse), 2 KB SRAM for s_x.
// Grid: (div_up(expert_hidden, 32), tokens * topk), TG: 128 (4 SIMDs x 4 sub-groups of 8 lanes x 2 rows = 32 rows/TG).
kernel void nemochonk_mxfp4_moe_w1_act_8l_k(device const uint16_t* x_lat [[buffer(0)]],
                                            device const uint8_t* w1_u8 [[buffer(1)]],
                                            device const uint8_t* w1_scale_u8 [[buffer(2)]],
                                            device const int32_t* top_idx [[buffer(3)]],
                                            device uint16_t* mid [[buffer(4)]],
                                            constant Mxfp4W1P& p [[buffer(5)]],
                                            uint tid [[thread_index_in_threadgroup]],
                                            uint simd_lane [[thread_index_in_simdgroup]],
                                            uint simd_id [[simdgroup_index_in_threadgroup]],
                                            uint2 bid [[threadgroup_position_in_grid]]) {
  const int tk = int(bid.y);
  const int t = tk / p.topk;
  if (t >= p.tokens) return;

  threadgroup half s_x[1024];
  const bool use_smem = (p.latent_dim <= 1024);
  device const uint16_t* x_row = x_lat + size_t(t) * size_t(p.ldx);
  device const packed_ushort4* xp4 = reinterpret_cast<device const packed_ushort4*>(x_row);
  threadgroup half4* sx4 = reinterpret_cast<threadgroup half4*>(s_x);
  if (use_smem) {
    const int k4_lim = p.latent_dim >> 2;
    for (int k4 = int(tid); k4 < k4_lim; k4 += 128) {
      sx4[k4] = bf16_p4_to_h4(xp4[k4]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const int sub_id = int(simd_id) * 4 + int(simd_lane >> 3);
  const int sub_lane = int(simd_lane & 7u);
  const int n0 = int(bid.x) * 32 + sub_id * 2;
  const int n1 = n0 + 1;
  if (n0 >= p.expert_hidden) return;
  const bool has_n1 = (n1 < p.expert_hidden);

  const int32_t expert = top_idx[tk];
  if (expert < 0) {
    if (sub_lane == 0) {
      mid[size_t(tk) * size_t(p.expert_hidden) + size_t(n0)] = 0u;
      if (has_n1) mid[size_t(tk) * size_t(p.expert_hidden) + size_t(n1)] = 0u;
    }
    return;
  }

  const size_t k_grp = size_t(p.latent_dim >> 5);
  const size_t row_bytes = size_t(p.latent_dim >> 1);
  const size_t row_idx0 = size_t(expert) * size_t(p.expert_hidden) + size_t(n0);
  const size_t row_idx1 = has_n1 ? (row_idx0 + 1u) : row_idx0;
  device const uint4* w_vec0 = reinterpret_cast<device const uint4*>(w1_u8 + row_idx0 * row_bytes);
  device const uint4* w_vec1 = reinterpret_cast<device const uint4*>(w1_u8 + row_idx1 * row_bytes);
  device const uint8_t* sc_row0 = w1_scale_u8 + row_idx0 * k_grp;
  device const uint8_t* sc_row1 = w1_scale_u8 + row_idx1 * k_grp;

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  if (use_smem) {
    for (size_t g = size_t(sub_lane); g < k_grp; g += 8u) {
      const size_t base = g << 3;
      const half4 h0 = sx4[base + 0];
      const half4 h1 = sx4[base + 1];
      const half4 h2 = sx4[base + 2];
      const half4 h3 = sx4[base + 3];
      const half4 h4 = sx4[base + 4];
      const half4 h5 = sx4[base + 5];
      const half4 h6 = sx4[base + 6];
      const half4 h7 = sx4[base + 7];
      acc0 = fma(dot_mxfp4_u4(w_vec0[g], h0, h1, h2, h3, h4, h5, h6, h7), ue8m0_scale_f(sc_row0[g]), acc0);
      if (has_n1) {
        acc1 = fma(dot_mxfp4_u4(w_vec1[g], h0, h1, h2, h3, h4, h5, h6, h7), ue8m0_scale_f(sc_row1[g]), acc1);
      }
    }
  } else {
    for (size_t g = size_t(sub_lane); g < k_grp; g += 8u) {
      const size_t base = g << 3;
      const half4 h0 = bf16_p4_to_h4(xp4[base + 0]);
      const half4 h1 = bf16_p4_to_h4(xp4[base + 1]);
      const half4 h2 = bf16_p4_to_h4(xp4[base + 2]);
      const half4 h3 = bf16_p4_to_h4(xp4[base + 3]);
      const half4 h4 = bf16_p4_to_h4(xp4[base + 4]);
      const half4 h5 = bf16_p4_to_h4(xp4[base + 5]);
      const half4 h6 = bf16_p4_to_h4(xp4[base + 6]);
      const half4 h7 = bf16_p4_to_h4(xp4[base + 7]);
      acc0 = fma(dot_mxfp4_u4(w_vec0[g], h0, h1, h2, h3, h4, h5, h6, h7), ue8m0_scale_f(sc_row0[g]), acc0);
      if (has_n1) {
        acc1 = fma(dot_mxfp4_u4(w_vec1[g], h0, h1, h2, h3, h4, h5, h6, h7), ue8m0_scale_f(sc_row1[g]), acc1);
      }
    }
  }
  acc0 += simd_shuffle_xor(acc0, 4);
  acc0 += simd_shuffle_xor(acc0, 2);
  acc0 += simd_shuffle_xor(acc0, 1);
  if (has_n1) {
    acc1 += simd_shuffle_xor(acc1, 4);
    acc1 += simd_shuffle_xor(acc1, 2);
    acc1 += simd_shuffle_xor(acc1, 1);
  }
  if (sub_lane == 0) {
    mid[size_t(tk) * size_t(p.expert_hidden) + size_t(n0)] = f32_to_bf16(clamped_sq_relu_f(acc0, p.clamp_val));
    if (has_n1) {
      mid[size_t(tk) * size_t(p.expert_hidden) + size_t(n1)] = f32_to_bf16(clamped_sq_relu_f(acc1, p.clamp_val));
    }
  }
}

// Decode-optimized 16-lane sub-warp MXFP4 W1 + clamped squared-ReLU:
// 16-byte uint4 loads (1 UE8M0 scale per 32 weights), 2 rows per 16-lane sub-warp (2x x reuse), 2 KB SRAM (zero LUT TG).
// Grid: (div_up(expert_hidden, 32), tokens * topk), TG: 256 (8 SIMDs x 2 sub-groups of 16 lanes x 2 rows = 32 rows/TG).
kernel void nemochonk_mxfp4_moe_w1_act_k(device const uint16_t* x_lat [[buffer(0)]],
                                         device const uint8_t* w1_u8 [[buffer(1)]],
                                         device const uint8_t* w1_scale_u8 [[buffer(2)]],
                                         device const int32_t* top_idx [[buffer(3)]],
                                         device uint16_t* mid [[buffer(4)]],
                                         constant Mxfp4W1P& p [[buffer(5)]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint simd_lane [[thread_index_in_simdgroup]],
                                         uint simd_id [[simdgroup_index_in_threadgroup]],
                                         uint2 bid [[threadgroup_position_in_grid]]) {
  const int tk = int(bid.y);
  const int t = tk / p.topk;
  if (t >= p.tokens) return;

  threadgroup half s_x[1024];
  const bool use_smem = (p.latent_dim <= 1024);
  device const uint16_t* x_row = x_lat + size_t(t) * size_t(p.ldx);
  device const packed_ushort4* xp4 = reinterpret_cast<device const packed_ushort4*>(x_row);
  threadgroup half4* sx4 = reinterpret_cast<threadgroup half4*>(s_x);
  if (use_smem) {
    const int k4_lim = p.latent_dim >> 2;
    for (int k4 = int(tid); k4 < k4_lim; k4 += 256) {
      sx4[k4] = bf16_p4_to_h4(xp4[k4]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const int sub_id = int(simd_id) * 2 + int(simd_lane >> 4);
  const int sub_lane = int(simd_lane & 15u);
  const int n0 = int(bid.x) * 32 + sub_id * 2;
  const int n1 = n0 + 1;
  if (n0 >= p.expert_hidden) return;
  const bool has_n1 = (n1 < p.expert_hidden);

  const int32_t expert = top_idx[tk];
  if (expert < 0) {
    if (sub_lane == 0) {
      mid[size_t(tk) * size_t(p.expert_hidden) + size_t(n0)] = 0u;
      if (has_n1) mid[size_t(tk) * size_t(p.expert_hidden) + size_t(n1)] = 0u;
    }
    return;
  }

  const size_t k_grp = size_t(p.latent_dim >> 5);
  const size_t row_bytes = size_t(p.latent_dim >> 1);
  const size_t row_idx0 = size_t(expert) * size_t(p.expert_hidden) + size_t(n0);
  const size_t row_idx1 = has_n1 ? (row_idx0 + 1u) : row_idx0;
  device const uint4* w_vec0 = reinterpret_cast<device const uint4*>(w1_u8 + row_idx0 * row_bytes);
  device const uint4* w_vec1 = reinterpret_cast<device const uint4*>(w1_u8 + row_idx1 * row_bytes);
  device const uint8_t* sc_row0 = w1_scale_u8 + row_idx0 * k_grp;
  device const uint8_t* sc_row1 = w1_scale_u8 + row_idx1 * k_grp;

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  if (use_smem) {
    for (size_t g = size_t(sub_lane); g < k_grp; g += 16u) {
      const size_t base = g << 3;
      const half4 h0 = sx4[base + 0];
      const half4 h1 = sx4[base + 1];
      const half4 h2 = sx4[base + 2];
      const half4 h3 = sx4[base + 3];
      const half4 h4 = sx4[base + 4];
      const half4 h5 = sx4[base + 5];
      const half4 h6 = sx4[base + 6];
      const half4 h7 = sx4[base + 7];
      acc0 = fma(dot_mxfp4_u4(w_vec0[g], h0, h1, h2, h3, h4, h5, h6, h7), ue8m0_scale_f(sc_row0[g]), acc0);
      if (has_n1) {
        acc1 = fma(dot_mxfp4_u4(w_vec1[g], h0, h1, h2, h3, h4, h5, h6, h7), ue8m0_scale_f(sc_row1[g]), acc1);
      }
    }
  } else {
    for (size_t g = size_t(sub_lane); g < k_grp; g += 16u) {
      const size_t base = g << 3;
      const half4 h0 = bf16_p4_to_h4(xp4[base + 0]);
      const half4 h1 = bf16_p4_to_h4(xp4[base + 1]);
      const half4 h2 = bf16_p4_to_h4(xp4[base + 2]);
      const half4 h3 = bf16_p4_to_h4(xp4[base + 3]);
      const half4 h4 = bf16_p4_to_h4(xp4[base + 4]);
      const half4 h5 = bf16_p4_to_h4(xp4[base + 5]);
      const half4 h6 = bf16_p4_to_h4(xp4[base + 6]);
      const half4 h7 = bf16_p4_to_h4(xp4[base + 7]);
      acc0 = fma(dot_mxfp4_u4(w_vec0[g], h0, h1, h2, h3, h4, h5, h6, h7), ue8m0_scale_f(sc_row0[g]), acc0);
      if (has_n1) {
        acc1 = fma(dot_mxfp4_u4(w_vec1[g], h0, h1, h2, h3, h4, h5, h6, h7), ue8m0_scale_f(sc_row1[g]), acc1);
      }
    }
  }
  acc0 += simd_shuffle_xor(acc0, 8);
  acc0 += simd_shuffle_xor(acc0, 4);
  acc0 += simd_shuffle_xor(acc0, 2);
  acc0 += simd_shuffle_xor(acc0, 1);
  if (has_n1) {
    acc1 += simd_shuffle_xor(acc1, 8);
    acc1 += simd_shuffle_xor(acc1, 4);
    acc1 += simd_shuffle_xor(acc1, 2);
    acc1 += simd_shuffle_xor(acc1, 1);
  }
  if (sub_lane == 0) {
    mid[size_t(tk) * size_t(p.expert_hidden) + size_t(n0)] = f32_to_bf16(clamped_sq_relu_f(acc0, p.clamp_val));
    if (has_n1) {
      mid[size_t(tk) * size_t(p.expert_hidden) + size_t(n1)] = f32_to_bf16(clamped_sq_relu_f(acc1, p.clamp_val));
    }
  }
}

struct Mxfp4W2P {
  int32_t ldo;
  int32_t tokens;
  int32_t topk;
  int32_t latent_dim;
  int32_t expert_hidden;
};

struct Mxfp4W2PartialP {
  int32_t tokens;
  int32_t topk;
  int32_t latent_dim;
  int32_t expert_hidden;
};

// Decode-optimized MXFP4 W2 Pass 1 writing per-(token, slot) partial sums for the 2-pass finalize reduction.
// 4 rows per 16-lane sub-warp (4x mid reuse), direct L1 uint4 loads, lossless block-32 all-zero mid skip.
// Grid: (div_up(latent_dim, 32), topk, tokens), TG: 128 (4 SIMDs x 2 sub-groups of 16 lanes x 4 rows = 32 rows/TG).
kernel void nemochonk_mxfp4_moe_w2_partial_k(device const uint16_t* mid [[buffer(0)]],
                                             device const uint8_t* w2_u8 [[buffer(1)]],
                                             device const uint8_t* w2_scale_u8 [[buffer(2)]],
                                             device const int32_t* top_idx [[buffer(3)]],
                                             device const float* top_w [[buffer(4)]],
                                             device float* partial [[buffer(5)]],
                                             constant Mxfp4W2PartialP& p [[buffer(6)]],
                                             uint simd_lane [[thread_index_in_simdgroup]],
                                             uint simd_id [[simdgroup_index_in_threadgroup]],
                                             uint3 bid [[threadgroup_position_in_grid]]) {
  const int slot = int(bid.y);
  const int t = int(bid.z);
  if (slot >= p.topk || t >= p.tokens) return;
  const int tk = t * p.topk + slot;

  const int sub_id = int(simd_id) * 2 + int(simd_lane >> 4);
  const int sub_lane = int(simd_lane & 15u);
  const int d0 = int(bid.x) * 32 + sub_id * 4;
  const int d1 = d0 + 1;
  const int d2 = d0 + 2;
  const int d3 = d0 + 3;

  if (d0 < p.latent_dim) {
    const bool has_d1 = (d1 < p.latent_dim);
    const bool has_d2 = (d2 < p.latent_dim);
    const bool has_d3 = (d3 < p.latent_dim);
    const int32_t expert = top_idx[tk];
    const float rw = top_w[tk];
    if (expert < 0 || rw == 0.0f) {
      if (sub_lane == 0) {
        const size_t p_base = size_t(tk) * size_t(p.latent_dim) + size_t(d0);
        partial[p_base] = 0.0f;
        if (has_d1) partial[p_base + 1u] = 0.0f;
        if (has_d2) partial[p_base + 2u] = 0.0f;
        if (has_d3) partial[p_base + 3u] = 0.0f;
      }
    } else {
      device const uint4* mp8 = reinterpret_cast<device const uint4*>(mid + size_t(tk) * size_t(p.expert_hidden));
      const size_t k_grp = size_t(p.expert_hidden >> 5);
      const size_t row_bytes = size_t(p.expert_hidden >> 1);
      const size_t row_idx0 = size_t(expert) * size_t(p.latent_dim) + size_t(d0);
      const size_t row_idx1 = has_d1 ? (row_idx0 + 1u) : row_idx0;
      const size_t row_idx2 = has_d2 ? (row_idx0 + 2u) : row_idx0;
      const size_t row_idx3 = has_d3 ? (row_idx0 + 3u) : row_idx0;
      device const uint4* w_vec0 = reinterpret_cast<device const uint4*>(w2_u8 + row_idx0 * row_bytes);
      device const uint4* w_vec1 = reinterpret_cast<device const uint4*>(w2_u8 + row_idx1 * row_bytes);
      device const uint4* w_vec2 = reinterpret_cast<device const uint4*>(w2_u8 + row_idx2 * row_bytes);
      device const uint4* w_vec3 = reinterpret_cast<device const uint4*>(w2_u8 + row_idx3 * row_bytes);
      device const uint8_t* sc_row0 = w2_scale_u8 + row_idx0 * k_grp;
      device const uint8_t* sc_row1 = w2_scale_u8 + row_idx1 * k_grp;
      device const uint8_t* sc_row2 = w2_scale_u8 + row_idx2 * k_grp;
      device const uint8_t* sc_row3 = w2_scale_u8 + row_idx3 * k_grp;

      float acc0 = 0.0f;
      float acc1 = 0.0f;
      float acc2 = 0.0f;
      float acc3 = 0.0f;
      for (size_t g = size_t(sub_lane); g < k_grp; g += 16u) {
        const size_t b4 = g << 2;
        const uint4 a0 = mp8[b4 + 0];
        const uint4 a1 = mp8[b4 + 1];
        const uint4 a2 = mp8[b4 + 2];
        const uint4 a3 = mp8[b4 + 3];
        const uint32_t nz = ((a0.x | a0.y | a0.z | a0.w) | (a1.x | a1.y | a1.z | a1.w) |
                             (a2.x | a2.y | a2.z | a2.w) | (a3.x | a3.y | a3.z | a3.w)) &
                            0x7fff7fffu;
        if (nz == 0u) continue;
        const half4 h0 = bf16x4_to_h4(uint2(a0.x, a0.y));
        const half4 h1 = bf16x4_to_h4(uint2(a0.z, a0.w));
        const half4 h2 = bf16x4_to_h4(uint2(a1.x, a1.y));
        const half4 h3 = bf16x4_to_h4(uint2(a1.z, a1.w));
        const half4 h4 = bf16x4_to_h4(uint2(a2.x, a2.y));
        const half4 h5 = bf16x4_to_h4(uint2(a2.z, a2.w));
        const half4 h6 = bf16x4_to_h4(uint2(a3.x, a3.y));
        const half4 h7 = bf16x4_to_h4(uint2(a3.z, a3.w));
        acc0 = fma(dot_mxfp4_u4(w_vec0[g], h0, h1, h2, h3, h4, h5, h6, h7), ue8m0_scale_f(sc_row0[g]), acc0);
        if (has_d1) {
          acc1 = fma(dot_mxfp4_u4(w_vec1[g], h0, h1, h2, h3, h4, h5, h6, h7), ue8m0_scale_f(sc_row1[g]), acc1);
        }
        if (has_d2) {
          acc2 = fma(dot_mxfp4_u4(w_vec2[g], h0, h1, h2, h3, h4, h5, h6, h7), ue8m0_scale_f(sc_row2[g]), acc2);
        }
        if (has_d3) {
          acc3 = fma(dot_mxfp4_u4(w_vec3[g], h0, h1, h2, h3, h4, h5, h6, h7), ue8m0_scale_f(sc_row3[g]), acc3);
        }
      }
      acc0 += simd_shuffle_xor(acc0, 8);
      acc0 += simd_shuffle_xor(acc0, 4);
      acc0 += simd_shuffle_xor(acc0, 2);
      acc0 += simd_shuffle_xor(acc0, 1);
      if (has_d1) {
        acc1 += simd_shuffle_xor(acc1, 8);
        acc1 += simd_shuffle_xor(acc1, 4);
        acc1 += simd_shuffle_xor(acc1, 2);
        acc1 += simd_shuffle_xor(acc1, 1);
      }
      if (has_d2) {
        acc2 += simd_shuffle_xor(acc2, 8);
        acc2 += simd_shuffle_xor(acc2, 4);
        acc2 += simd_shuffle_xor(acc2, 2);
        acc2 += simd_shuffle_xor(acc2, 1);
      }
      if (has_d3) {
        acc3 += simd_shuffle_xor(acc3, 8);
        acc3 += simd_shuffle_xor(acc3, 4);
        acc3 += simd_shuffle_xor(acc3, 2);
        acc3 += simd_shuffle_xor(acc3, 1);
      }
      if (sub_lane == 0) {
        const size_t p_base = size_t(tk) * size_t(p.latent_dim) + size_t(d0);
        partial[p_base] = rw * acc0;
        if (has_d1) partial[p_base + 1u] = rw * acc1;
        if (has_d2) partial[p_base + 2u] = rw * acc2;
        if (has_d3) partial[p_base + 3u] = rw * acc3;
      }
    }
  }
}

// Deterministic Pass 2 reduction across topk for both decode and grouped prefill.
// Grid: (div_up(latent_dim, 256), tokens), TG: 256.
kernel void nemochonk_mxfp4_moe_w2_finalize_k(device const float* partial [[buffer(0)]],
                                              device const int32_t* top_idx [[buffer(1)]],
                                              device uint16_t* out_lat [[buffer(2)]],
                                              constant Mxfp4W2P& p [[buffer(3)]],
                                              uint2 gid [[thread_position_in_grid]]) {
  const int d = int(gid.x);
  const int t = int(gid.y);
  if (d >= p.latent_dim || t >= p.tokens) return;
  float sum = 0.0f;
  const int tk_base = t * p.topk;
  for (int s = 0; s < p.topk; ++s) {
    const int tk = tk_base + s;
    if (top_idx[tk] >= 0) {
      sum += partial[size_t(tk) * size_t(p.latent_dim) + size_t(d)];
    }
  }
  out_lat[size_t(t) * size_t(p.ldo) + size_t(d)] = f32_to_bf16(sum);
}

struct Mxfp4W2FinalizeRmsP {
  int32_t ldo;
  int32_t tokens;
  int32_t topk;
  int32_t latent_dim;
  float rms_eps;
};

// Deterministic Pass 2 reduction across topk fused with RMSNorm over latent_dim.
// Grid: (tokens), TG: 256.
kernel void nemochonk_mxfp4_moe_w2_finalize_rmsnorm_k(device const float* partial [[buffer(0)]],
                                                      device const int32_t* top_idx [[buffer(1)]],
                                                      device const uint16_t* rms_norm_w [[buffer(2)]],
                                                      device uint16_t* out_lat [[buffer(3)]],
                                                      constant Mxfp4W2FinalizeRmsP& p [[buffer(4)]],
                                                      uint tid [[thread_index_in_threadgroup]],
                                                      uint bid [[threadgroup_position_in_grid]]) {
  const int t = int(bid);
  if (t >= p.tokens) return;
  const uint lane = tid & 31u;
  const uint warp = tid >> 5;
  const int tk_base = t * p.topk;
  device uint16_t* o_tok = out_lat + size_t(t) * size_t(p.ldo);
  threadgroup float red[8];

  if (p.latent_dim <= 4096) {
    float vals[16];
    int cnt = 0;
    float ss = 0.0f;
    for (int d = int(tid); d < p.latent_dim; d += 256) {
      float sum = 0.0f;
      for (int s = 0; s < p.topk; ++s) {
        const int tk = tk_base + s;
        if (top_idx[tk] >= 0) {
          sum += partial[size_t(tk) * size_t(p.latent_dim) + size_t(d)];
        }
      }
      const float xb = bf16_to_f32(f32_to_bf16(sum));
      vals[cnt++] = xb;
      ss = fma(xb, xb, ss);
    }
    const float total = block_sum_256(ss, lane, warp, red);
    const float inv = rsqrt(total / float(p.latent_dim) + p.rms_eps);
    int idx = 0;
    for (int d = int(tid); d < p.latent_dim; d += 256) {
      o_tok[d] = f32_to_bf16(vals[idx++] * inv * bf16_to_f32(rms_norm_w[d]));
    }
    return;
  }

  float ss = 0.0f;
  for (int d = int(tid); d < p.latent_dim; d += 256) {
    float sum = 0.0f;
    for (int s = 0; s < p.topk; ++s) {
      const int tk = tk_base + s;
      if (top_idx[tk] >= 0) {
        sum += partial[size_t(tk) * size_t(p.latent_dim) + size_t(d)];
      }
    }
    const float xb = bf16_to_f32(f32_to_bf16(sum));
    ss = fma(xb, xb, ss);
  }
  const float total = block_sum_256(ss, lane, warp, red);
  const float inv = rsqrt(total / float(p.latent_dim) + p.rms_eps);
  for (int d = int(tid); d < p.latent_dim; d += 256) {
    float sum = 0.0f;
    for (int s = 0; s < p.topk; ++s) {
      const int tk = tk_base + s;
      if (top_idx[tk] >= 0) {
        sum += partial[size_t(tk) * size_t(p.latent_dim) + size_t(d)];
      }
    }
    const float xb = bf16_to_f32(f32_to_bf16(sum));
    o_tok[d] = f32_to_bf16(xb * inv * bf16_to_f32(rms_norm_w[d]));
  }
}

// In-place BF16 RMSNorm helper used only for the fallback single-pass W2 reduce when scratch is unavailable.
// Grid: (tokens), TG: 256.
kernel void nemochonk_rmsnorm_inplace_k(device uint16_t* x [[buffer(0)]],
                                        device const uint16_t* rms_norm_w [[buffer(1)]],
                                        constant Mxfp4W2FinalizeRmsP& p [[buffer(2)]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint bid [[threadgroup_position_in_grid]]) {
  const int t = int(bid);
  if (t >= p.tokens) return;
  const uint lane = tid & 31u;
  const uint warp = tid >> 5;
  device uint16_t* row = x + size_t(t) * size_t(p.ldo);
  threadgroup float red[8];

  float ss = 0.0f;
  for (int d = int(tid); d < p.latent_dim; d += 256) {
    const float v = bf16_to_f32(row[d]);
    ss = fma(v, v, ss);
  }
  const float total = block_sum_256(ss, lane, warp, red);
  const float inv = rsqrt(total / float(p.latent_dim) + p.rms_eps);
  for (int d = int(tid); d < p.latent_dim; d += 256) {
    row[d] = f32_to_bf16(bf16_to_f32(row[d]) * inv * bf16_to_f32(rms_norm_w[d]));
  }
}

// ---- 4a. Lossless Column-Major Sparse MXFP4 W2 (2-pass, zero atomics, M1 Ultra die-coherent) ----

struct RepackW2P {
  int32_t e_base;
  int32_t n_dim;
  int32_t k_dim;
  int32_t k_grp;
};

// Fast 128x128 nibble transpose from row-major [E, N, K/2] to col-major [batch_e, K, N/2].
// Requires (N % 128) == 0, (K % 128) == 0, and 4-byte aligned src/dst pointers.
// Grid: (K / 128, N / 128, batch_e), TG: 256.
kernel void nemochonk_repack_w2_codes_128_k(device const uint32_t* src32 [[buffer(0)]],
                                            device uint32_t* dst32 [[buffer(1)]],
                                            constant RepackW2P& p [[buffer(2)]],
                                            uint tid [[thread_index_in_threadgroup]],
                                            uint3 bid [[threadgroup_position_in_grid]]) {
  // 128 rows x 68 bytes (17 uint32_t) row stride avoids bank alignment hazards and keeps uint32_t alignment.
  threadgroup uint32_t s_dst32[128 * 17];
  threadgroup uint8_t* s_dst = reinterpret_cast<threadgroup uint8_t*>(s_dst32);

  const int k_base = int(bid.x) * 128;
  const int n_base = int(bid.y) * 128;
  const int eb = int(bid.z);
  const int e = p.e_base + eb;

  const size_t k_u32 = size_t(p.k_dim >> 3);
  const size_t n_u32 = size_t(p.n_dim >> 3);

  const int np_base = int(tid >> 4);  // 0..15
  const int kb_grp = int(tid & 15u);  // 0..15 (each reads 4 bytes = 8 k cols)
  const size_t src_e_row = size_t(e) * size_t(p.n_dim);
  const size_t src_k_col = size_t(k_base >> 3) + size_t(kb_grp);

  #pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int n_pair = it * 16 + np_base;  // 0..63
    const size_t r0 = src_e_row + size_t(n_base + 2 * n_pair);
    const uint32_t even_w = src32[r0 * k_u32 + src_k_col];
    const uint32_t odd_w = src32[(r0 + 1u) * k_u32 + src_k_col];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t be = (even_w >> (8u * uint(j))) & 0xffu;
      const uint32_t bo = (odd_w >> (8u * uint(j))) & 0xffu;
      const int kl0 = 2 * (kb_grp * 4 + j);
      s_dst[kl0 * 68 + n_pair] = uint8_t((be & 0x0fu) | ((bo & 0x0fu) << 4));
      s_dst[(kl0 + 1) * 68 + n_pair] = uint8_t((be >> 4) | (bo & 0xf0u));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int kl_grp = int(tid >> 4);  // 0..15
  const int np_w = int(tid & 15u);   // 0..15 (each writes 4 bytes = 8 n cols)
  const size_t dst_e_row = size_t(eb) * size_t(p.k_dim);
  const size_t dst_n_col = size_t(n_base >> 3) + size_t(np_w);

  #pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int kl = it * 16 + kl_grp;
    dst32[(dst_e_row + size_t(k_base + kl)) * n_u32 + dst_n_col] = s_dst32[kl * 17 + np_w];
  }
}

// General nibble transpose fallback for any even N, K (e.g. multiples of 32 not divisible by 128).
// Grid: (div_up(K/2, 32), div_up(N/2, 8), batch_e), TG: 256.
kernel void nemochonk_repack_w2_codes_fallback_k(device const uint8_t* src [[buffer(0)]],
                                                 device uint8_t* dst [[buffer(1)]],
                                                 constant RepackW2P& p [[buffer(2)]],
                                                 uint tid [[thread_index_in_threadgroup]],
                                                 uint3 bid [[threadgroup_position_in_grid]]) {
  const int kb = int(bid.x) * 32 + int(tid & 31u);
  const int n_pair = int(bid.y) * 8 + int(tid >> 5);
  const int eb = int(bid.z);
  const int n_half = p.n_dim >> 1;
  const int k_half = p.k_dim >> 1;
  if (kb >= k_half || n_pair >= n_half) return;

  const int e = p.e_base + eb;
  const size_t r0 = (size_t(e) * size_t(p.n_dim) + size_t(2 * n_pair)) * size_t(k_half);
  const uint8_t be = src[r0 + size_t(kb)];
  const uint8_t bo = src[r0 + size_t(k_half) + size_t(kb)];

  const size_t d0 = (size_t(eb) * size_t(p.k_dim) + size_t(2 * kb)) * size_t(n_half);
  dst[d0 + size_t(n_pair)] = uint8_t((be & 0x0fu) | ((bo & 0x0fu) << 4));
  dst[d0 + size_t(n_half) + size_t(n_pair)] = uint8_t((be >> 4) | (bo & 0xf0u));
}

// 32x32 TG transpose for UE8M0 scales: [E, N, K/32] -> [batch_e, K/32, N].
// Grid: (div_up(K/32, 32), div_up(N, 32), batch_e), TG: 256.
kernel void nemochonk_repack_w2_scales_k(device const uint8_t* src [[buffer(0)]],
                                         device uint8_t* dst [[buffer(1)]],
                                         constant RepackW2P& p [[buffer(2)]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint3 bid [[threadgroup_position_in_grid]]) {
  threadgroup uint8_t s_sc[32][33];
  const int tx = int(tid & 31u);
  const int ty = int(tid >> 5);
  const int g_base = int(bid.x) * 32;
  const int n_base = int(bid.y) * 32;
  const int eb = int(bid.z);
  const int e = p.e_base + eb;

  const int g_in = g_base + tx;
  if (g_in < p.k_grp) {
    const size_t e_off = size_t(e) * size_t(p.n_dim);
    #pragma unroll
    for (int i = 0; i < 32; i += 8) {
      const int n = n_base + ty + i;
      if (n < p.n_dim) {
        s_sc[ty + i][tx] = src[(e_off + size_t(n)) * size_t(p.k_grp) + size_t(g_in)];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int n_out = n_base + tx;
  if (n_out < p.n_dim) {
    const size_t e_off = size_t(eb) * size_t(p.k_grp);
    #pragma unroll
    for (int i = 0; i < 32; i += 8) {
      const int g = g_base + ty + i;
      if (g < p.k_grp) {
        dst[(e_off + size_t(g)) * size_t(p.n_dim) + size_t(n_out)] = s_sc[tx][ty + i];
      }
    }
  }
}

inline uint32_t load_u32_opt(device const uint8_t* ptr, int32_t aligned4) {
  if (aligned4) return *reinterpret_cast<device const uint32_t*>(ptr);
  return uint32_t(ptr[0]) | (uint32_t(ptr[1]) << 8) | (uint32_t(ptr[2]) << 16) | (uint32_t(ptr[3]) << 24);
}

inline uint2 load_u2_opt(device const uint8_t* ptr, int32_t aligned8) {
  if (aligned8) return *reinterpret_cast<device const uint2*>(ptr);
  const uint32_t lo = uint32_t(ptr[0]) | (uint32_t(ptr[1]) << 8) | (uint32_t(ptr[2]) << 16) | (uint32_t(ptr[3]) << 24);
  const uint32_t hi = uint32_t(ptr[4]) | (uint32_t(ptr[5]) << 8) | (uint32_t(ptr[6]) << 16) | (uint32_t(ptr[7]) << 24);
  return uint2(lo, hi);
}

inline uint4 load_u4_opt(device const uint8_t* ptr, int32_t aligned16) {
  if (aligned16) return *reinterpret_cast<device const uint4*>(ptr);
  const uint32_t w0 = uint32_t(ptr[0]) | (uint32_t(ptr[1]) << 8) | (uint32_t(ptr[2]) << 16) | (uint32_t(ptr[3]) << 24);
  const uint32_t w1 = uint32_t(ptr[4]) | (uint32_t(ptr[5]) << 8) | (uint32_t(ptr[6]) << 16) | (uint32_t(ptr[7]) << 24);
  const uint32_t w2 = uint32_t(ptr[8]) | (uint32_t(ptr[9]) << 8) | (uint32_t(ptr[10]) << 16) | (uint32_t(ptr[11]) << 24);
  const uint32_t w3 = uint32_t(ptr[12]) | (uint32_t(ptr[13]) << 8) | (uint32_t(ptr[14]) << 16) | (uint32_t(ptr[15]) << 24);
  return uint4(w0, w1, w2, w3);
}

inline half4 ue8m0_u32_to_h4(uint32_t w) {
  const uint32_t b0 = w & 0xffu;
  const uint32_t b1 = (w >> 8) & 0xffu;
  const uint32_t b2 = (w >> 16) & 0xffu;
  const uint32_t b3 = w >> 24;
  return half4(half(as_type<float>((b0 == 255u) ? 0x7fc00000u : (b0 << 23))),
               half(as_type<float>((b1 == 255u) ? 0x7fc00000u : (b1 << 23))),
               half(as_type<float>((b2 == 255u) ? 0x7fc00000u : (b2 << 23))),
               half(as_type<float>((b3 == 255u) ? 0x7fc00000u : (b3 << 23))));
}

struct Mxfp4W2ColSparseP {
  int32_t tokens;
  int32_t topk;
  int32_t latent_dim;
  int32_t expert_hidden;
  int32_t k_splits;
  int32_t w_aligned4;
  int32_t sc_aligned8;
};

// Pass 1: Lossless sparse column-major MXFP4 W2 decode/small-batch kernel (tokens < 16).
// TG: 256 (8 simdgroups cooperatively split K across the same 128 output dims, 4 dims/lane -> 64B coalesced/active k).
// Register-only simd_ballot + ctz + simd_shuffle K-skip inside each simdgroup, then 1 single TG reduction at the end.
// Writes non-atomic partial[(k_split * total_tk + tk) * latent_dim + d] (zero cross-die atomics).
// Grid: (k_splits * div_up(latent_dim, 128), topk, tokens).
kernel void nemochonk_mxfp4_w2_colmajor_sparse_k(device const uint16_t* mid [[buffer(0)]],
                                                 device const uint8_t* w2_col_u8 [[buffer(1)]],
                                                 device const uint8_t* w2_col_scale_u8 [[buffer(2)]],
                                                 device const int32_t* top_idx [[buffer(3)]],
                                                 device const float* top_w [[buffer(4)]],
                                                 device float* partial [[buffer(5)]],
                                                 constant Mxfp4W2ColSparseP& p [[buffer(6)]],
                                                 uint tid [[thread_index_in_threadgroup]],
                                                 uint3 bid [[threadgroup_position_in_grid]]) {
  const int slot = int(bid.y);
  const int t = int(bid.z);
  if (slot >= p.topk || t >= p.tokens) return;

  const uint warp = tid >> 5;
  const uint lane = tid & 31u;
  const int k_split = int(bid.x) % p.k_splits;
  const int n_tile = int(bid.x) / p.k_splits;
  const int d0 = n_tile * 128 + int(lane) * 4;
  const bool valid_d = (d0 < p.latent_dim);

  const int total_tk = p.tokens * p.topk;
  const int tk = t * p.topk + slot;
  const int32_t expert = top_idx[tk];
  const float rw = top_w[tk];
  const size_t p_base = (size_t(k_split) * size_t(total_tk) + size_t(tk)) * size_t(p.latent_dim) + size_t(d0);

  if (expert < 0 || rw == 0.0f) {
    if (warp == 0u && valid_d) {
      *reinterpret_cast<device float4*>(partial + p_base) = float4(0.0f);
    }
    return;
  }

  const int k_grp = p.expert_hidden >> 5;
  const size_t col_row_bytes = size_t(p.latent_dim >> 1);
  const size_t e_code_base =
      size_t(expert) * size_t(p.expert_hidden) * col_row_bytes + size_t(d0 >> 1);
  const size_t e_sc_base =
      size_t(expert) * size_t(k_grp) * size_t(p.latent_dim) + size_t(d0);
  device const uint16_t* mid_row = mid + size_t(tk) * size_t(p.expert_hidden);

  float4 acc = float4(0.0f);
  const int g_stride = p.k_splits * 8;
  for (int g = k_split * 8 + int(warp); g < k_grp; g += g_stride) {
    const uint16_t raw = mid_row[size_t(g * 32) + size_t(lane)];
    const bool nz = (raw & 0x7fffu) != 0u;
    uint32_t mask = uint32_t(simd_vote::vote_t(simd_ballot(nz)));
    if (mask == 0u) continue;
    const float my_x = bf16_to_f32(raw);

    device const uint8_t* w_base = w2_col_u8 + e_code_base + size_t(g * 32) * col_row_bytes;
    float4 g_acc = float4(0.0f);
    while (mask != 0u) {
      const uint32_t k_off = ctz(mask);
      mask &= (mask - 1u);
      const float xv = simd_shuffle(my_x, ushort(k_off));
      if (valid_d) {
        const uint16_t pk = *reinterpret_cast<device const uint16_t*>(w_base + size_t(k_off) * col_row_bytes);
        g_acc = fma(float4(decode_e2m1_4(pk)), xv, g_acc);
      }
    }

    if (valid_d) {
      device const uint8_t* sc_ptr = w2_col_scale_u8 + e_sc_base + size_t(g) * size_t(p.latent_dim);
      const uint32_t sc4 = load_u32_opt(sc_ptr, p.sc_aligned8);
      const float4 sf = float4(ue8m0_scale_f(uint8_t(sc4 & 0xffu)),
                               ue8m0_scale_f(uint8_t((sc4 >> 8) & 0xffu)),
                               ue8m0_scale_f(uint8_t((sc4 >> 16) & 0xffu)),
                               ue8m0_scale_f(uint8_t((sc4 >> 24) & 0xffu)));
      acc = fma(g_acc, sf, acc);
    }
  }

  threadgroup float4 s_red[8][32];
  s_red[warp][lane] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (warp == 0u && valid_d) {
    float4 tot = (s_red[0][lane] + s_red[1][lane]) + (s_red[2][lane] + s_red[3][lane]) +
                 (s_red[4][lane] + s_red[5][lane]) + (s_red[6][lane] + s_red[7][lane]);
    *reinterpret_cast<device float4*>(partial + p_base) = rw * tot;
  }
}

struct Mxfp4W2ColFinalizeP {
  int32_t ldo;
  int32_t tokens;
  int32_t topk;
  int32_t latent_dim;
  int32_t k_splits;
  float rms_eps;
};

// Pass 2: Deterministic reduction across k_splits * topk -> BF16 out_lat.
// Grid: (div_up(latent_dim, 256), tokens), TG: 256.
kernel void nemochonk_mxfp4_w2_colmajor_finalize_k(device const float* partial [[buffer(0)]],
                                                   device const int32_t* top_idx [[buffer(1)]],
                                                   device uint16_t* out_lat [[buffer(2)]],
                                                   constant Mxfp4W2ColFinalizeP& p [[buffer(3)]],
                                                   uint2 gid [[thread_position_in_grid]]) {
  const int d = int(gid.x);
  const int t = int(gid.y);
  if (d >= p.latent_dim || t >= p.tokens) return;
  const size_t total_tk = size_t(p.tokens) * size_t(p.topk);
  const size_t dim = size_t(p.latent_dim);
  const int tk_base = t * p.topk;
  float sum = 0.0f;
  for (int s = 0; s < p.topk; ++s) {
    const int tk = tk_base + s;
    if (top_idx[tk] >= 0) {
      const size_t tk_off = size_t(tk) * dim + size_t(d);
      const size_t split_stride = total_tk * dim;
      for (int ks = 0; ks < p.k_splits; ++ks) {
        sum += partial[size_t(ks) * split_stride + tk_off];
      }
    }
  }
  out_lat[size_t(t) * size_t(p.ldo) + size_t(d)] = f32_to_bf16(sum);
}

// Pass 2: Deterministic reduction across k_splits * topk fused with RMSNorm -> BF16 out_lat.
// Grid: (tokens), TG: 256.
kernel void nemochonk_mxfp4_w2_colmajor_finalize_rmsnorm_k(device const float* partial [[buffer(0)]],
                                                           device const int32_t* top_idx [[buffer(1)]],
                                                           device const uint16_t* rms_norm_w [[buffer(2)]],
                                                           device uint16_t* out_lat [[buffer(3)]],
                                                           constant Mxfp4W2ColFinalizeP& p [[buffer(4)]],
                                                           uint tid [[thread_index_in_threadgroup]],
                                                           uint bid [[threadgroup_position_in_grid]]) {
  const int t = int(bid);
  if (t >= p.tokens) return;
  const uint lane = tid & 31u;
  const uint warp = tid >> 5;
  const size_t total_tk = size_t(p.tokens) * size_t(p.topk);
  const size_t dim = size_t(p.latent_dim);
  const size_t split_stride = total_tk * dim;
  const int tk_base = t * p.topk;
  device uint16_t* o_tok = out_lat + size_t(t) * size_t(p.ldo);
  threadgroup float red[8];

  if (p.latent_dim <= 4096) {
    float vals[16];
    int cnt = 0;
    float ss = 0.0f;
    for (int d = int(tid); d < p.latent_dim; d += 256) {
      float sum = 0.0f;
      for (int s = 0; s < p.topk; ++s) {
        const int tk = tk_base + s;
        if (top_idx[tk] >= 0) {
          const size_t tk_off = size_t(tk) * dim + size_t(d);
          for (int ks = 0; ks < p.k_splits; ++ks) {
            sum += partial[size_t(ks) * split_stride + tk_off];
          }
        }
      }
      const float xb = bf16_to_f32(f32_to_bf16(sum));
      vals[cnt++] = xb;
      ss = fma(xb, xb, ss);
    }
    const float total = block_sum_256(ss, lane, warp, red);
    const float inv = rsqrt(total / float(p.latent_dim) + p.rms_eps);
    int idx = 0;
    for (int d = int(tid); d < p.latent_dim; d += 256) {
      o_tok[d] = f32_to_bf16(vals[idx++] * inv * bf16_to_f32(rms_norm_w[d]));
    }
    return;
  }

  float ss = 0.0f;
  for (int d = int(tid); d < p.latent_dim; d += 256) {
    float sum = 0.0f;
    for (int s = 0; s < p.topk; ++s) {
      const int tk = tk_base + s;
      if (top_idx[tk] >= 0) {
        const size_t tk_off = size_t(tk) * dim + size_t(d);
        for (int ks = 0; ks < p.k_splits; ++ks) {
          sum += partial[size_t(ks) * split_stride + tk_off];
        }
      }
    }
    const float xb = bf16_to_f32(f32_to_bf16(sum));
    ss = fma(xb, xb, ss);
  }
  const float total = block_sum_256(ss, lane, warp, red);
  const float inv = rsqrt(total / float(p.latent_dim) + p.rms_eps);
  for (int d = int(tid); d < p.latent_dim; d += 256) {
    float sum = 0.0f;
    for (int s = 0; s < p.topk; ++s) {
      const int tk = tk_base + s;
      if (top_idx[tk] >= 0) {
        const size_t tk_off = size_t(tk) * dim + size_t(d);
        for (int ks = 0; ks < p.k_splits; ++ks) {
          sum += partial[size_t(ks) * split_stride + tk_off];
        }
      }
    }
    const float xb = bf16_to_f32(f32_to_bf16(sum));
    o_tok[d] = f32_to_bf16(xb * inv * bf16_to_f32(rms_norm_w[d]));
  }
}

// Fallback single-pass W2 reduce (used only if scratch allocation fails): zero SRAM, zero barriers, uint4 loads.
// Grid: (div_up(latent_dim, 8), tokens), TG: 256 (8 SIMD groups = 8 output dims per TG).
kernel void nemochonk_mxfp4_moe_w2_reduce_k(device const uint16_t* mid [[buffer(0)]],
                                            device const uint8_t* w2_u8 [[buffer(1)]],
                                            device const uint8_t* w2_scale_u8 [[buffer(2)]],
                                            device const int32_t* top_idx [[buffer(3)]],
                                            device const float* top_w [[buffer(4)]],
                                            device uint16_t* out_lat [[buffer(5)]],
                                            constant Mxfp4W2P& p [[buffer(6)]],
                                            uint tid [[thread_index_in_threadgroup]],
                                            uint2 bid [[threadgroup_position_in_grid]]) {
  const int t = int(bid.y);
  const uint warp = tid >> 5;
  const uint lane = tid & 31u;
  const int d = int(bid.x) * 8 + int(warp);
  if (t >= p.tokens || d >= p.latent_dim) return;

  const size_t k_grp = size_t(p.expert_hidden >> 5);
  const size_t row_bytes = size_t(p.expert_hidden >> 1);

  float total = 0.0f;
  for (int s = 0; s < p.topk; ++s) {
    const int tk = t * p.topk + s;
    const int32_t expert = top_idx[tk];
    const float rw = top_w[tk];
    if (expert >= 0 && rw != 0.0f) {
      device const uint4* mp8 = reinterpret_cast<device const uint4*>(mid + size_t(tk) * size_t(p.expert_hidden));
      const size_t row_idx = size_t(expert) * size_t(p.latent_dim) + size_t(d);
      device const uint4* w_vec = reinterpret_cast<device const uint4*>(w2_u8 + row_idx * row_bytes);
      device const uint8_t* sc_row = w2_scale_u8 + row_idx * k_grp;

      float acc = 0.0f;
      for (size_t g = size_t(lane); g < k_grp; g += 32u) {
        const uint4 pk = w_vec[g];
        const float sc = ue8m0_scale_f(sc_row[g]);
        const size_t b4 = g << 2;
        const uint4 a0 = mp8[b4 + 0];
        const uint4 a1 = mp8[b4 + 1];
        const uint4 a2 = mp8[b4 + 2];
        const uint4 a3 = mp8[b4 + 3];
        const float d32 = dot_mxfp4_u4(pk, bf16x4_to_h4(uint2(a0.x, a0.y)), bf16x4_to_h4(uint2(a0.z, a0.w)),
                                       bf16x4_to_h4(uint2(a1.x, a1.y)), bf16x4_to_h4(uint2(a1.z, a1.w)),
                                       bf16x4_to_h4(uint2(a2.x, a2.y)), bf16x4_to_h4(uint2(a2.z, a2.w)),
                                       bf16x4_to_h4(uint2(a3.x, a3.y)), bf16x4_to_h4(uint2(a3.z, a3.w)));
        acc = fma(d32, sc, acc);
      }
      total = fma(rw, acc, total);
    }
  }

  total = simd_sum(total);
  if (lane == 0u) {
    out_lat[size_t(t) * size_t(p.ldo) + size_t(d)] = f32_to_bf16(total);
  }
}

// ---- 4b. Prefill (tokens >= 16) Expert-Grouped Tiled MXFP4 MoE GEMM ----

struct Mxfp4GroupBuildP {
  int32_t total_tk;
  int32_t max_tiles;
  int32_t num_experts;
  int32_t tile_bm;  // 32 or 64
};

// Multi-TG histogram over top_idx for up to p.num_experts (<= 4096) experts.
// Grid: (div_up(total_tk, 256), 1), TG: 256.
kernel void nemochonk_mxfp4_group_hist_k(device const int32_t* top_idx [[buffer(0)]],
                                         device atomic_int* counts [[buffer(1)]],
                                         constant Mxfp4GroupBuildP& p [[buffer(2)]],
                                         uint gid [[thread_position_in_grid]]) {
  const int tk = int(gid);
  if (tk < p.total_tk) {
    const int32_t e = top_idx[tk];
    if (uint32_t(e) < uint32_t(p.num_experts)) {
      atomic_fetch_add_explicit(&counts[e], 1, memory_order_relaxed);
    }
  }
}

// Single-TG (256 threads) prefix scan over p.num_experts (<= 4096): builds cursors and BM=32/64 tiles, self-resets counts to 0.
// Grid: (1, 1), TG: 256.
kernel void nemochonk_mxfp4_group_build_tiles_k(device int32_t* counts [[buffer(0)]],
                                                device int32_t* cursors [[buffer(1)]],
                                                device int32_t* tile_expert [[buffer(2)]],
                                                device int32_t* tile_start [[buffer(3)]],
                                                device int32_t* tile_len [[buffer(4)]],
                                                device int32_t* d_total_tiles [[buffer(5)]],
                                                constant Mxfp4GroupBuildP& p [[buffer(6)]],
                                                uint tid [[thread_index_in_threadgroup]],
                                                uint lane [[thread_index_in_simdgroup]],
                                                uint warp [[simdgroup_index_in_threadgroup]]) {
  const int num_exp = p.num_experts;
  const int bm = (p.tile_bm == 16) ? 16 : ((p.tile_bm == 32) ? 32 : 64);
  const int bm_shift = (bm == 16) ? 4 : ((bm == 32) ? 5 : 6);
  const int bm_mask = bm - 1;
  const int per_t = (num_exp + 255) >> 8;  // <= 16 for num_exp <= 4096
  const int e0 = int(tid) * per_t;
  threadgroup int32_t warp_tok[8];
  threadgroup int32_t warp_tile[8];

  int32_t local_cnt[16];
  int32_t tok_sum = 0;
  int32_t tile_sum = 0;
  for (int i = 0; i < per_t; ++i) {
    const int e = e0 + i;
    if (e < num_exp) {
      const int32_t c = counts[e];
      local_cnt[i] = c;
      counts[e] = 0;  // self-reset for next call
      tok_sum += c;
      tile_sum += (c > 0) ? ((c + bm_mask) >> bm_shift) : 0;
    } else {
      local_cnt[i] = 0;
    }
  }

  const int32_t tok_exc = simd_prefix_exclusive_sum(tok_sum);
  const int32_t tile_exc = simd_prefix_exclusive_sum(tile_sum);
  const int32_t tok_wsum = simd_sum(tok_sum);
  const int32_t tile_wsum = simd_sum(tile_sum);
  if (lane == 0u) {
    warp_tok[warp] = tok_wsum;
    warp_tile[warp] = tile_wsum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    int32_t rt = 0;
    int32_t rm = 0;
    for (int w = 0; w < 8; ++w) {
      const int32_t wt = warp_tok[w];
      const int32_t wm = warp_tile[w];
      warp_tok[w] = rt;
      warp_tile[w] = rm;
      rt += wt;
      rm += wm;
    }
    d_total_tiles[0] = (rm < p.max_tiles) ? rm : p.max_tiles;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  int32_t tok_base = warp_tok[warp] + tok_exc;
  int32_t tile_base = warp_tile[warp] + tile_exc;
  for (int i = 0; i < per_t; ++i) {
    const int e = e0 + i;
    if (e < num_exp) {
      const int32_t c = local_cnt[i];
      cursors[e] = tok_base;
      if (c > 0) {
        const int32_t nt = (c + bm_mask) >> bm_shift;
        for (int32_t ti = 0; ti < nt; ++ti) {
          const int32_t idx = tile_base + ti;
          if (idx < p.max_tiles) {
            tile_expert[idx] = e;
            tile_start[idx] = tok_base + (ti << bm_shift);
            const int32_t rem = c - (ti << bm_shift);
            tile_len[idx] = (rem < bm) ? rem : bm;
          }
        }
        tile_base += nt;
      }
      tok_base += c;
    }
  }
}

// Multi-TG scatter of tk indices into expert-sorted order.
// Grid: (div_up(total_tk, 256), 1), TG: 256.
kernel void nemochonk_mxfp4_group_scatter_k(device const int32_t* top_idx [[buffer(0)]],
                                            device atomic_int* cursors [[buffer(1)]],
                                            device int32_t* sorted_tk [[buffer(2)]],
                                            constant Mxfp4GroupBuildP& p [[buffer(3)]],
                                            uint gid [[thread_position_in_grid]]) {
  const int tk = int(gid);
  if (tk < p.total_tk) {
    const int32_t e = top_idx[tk];
    if (uint32_t(e) < uint32_t(p.num_experts)) {
      const int32_t pos = atomic_fetch_add_explicit(&cursors[e], 1, memory_order_relaxed);
      sorted_tk[pos] = tk;
    }
  }
}

struct Mxfp4GroupedW1P {
  int32_t ldx;
  int32_t topk;
  int32_t expert_hidden;
  int32_t latent_dim;
  int32_t tile_grid_y;
  float clamp_val;
};

// Simdgroup-matrix grouped MXFP4 W1 + clamped squared-ReLU (BM=64, BN=64, BK=32, 4 simdgroups = 128 threads).
// 8 KB TG union (zero LUT TG conflicts) + software K-step register prefetch overlapping global loads with MMA.
// Grid: (div_up(expert_hidden, 64), tile_grid_y), TG: 128.
kernel void nemochonk_mxfp4_moe_w1_act_grouped_k(device const uint16_t* x_lat [[buffer(0)]],
                                                 device const uint8_t* w1_u8 [[buffer(1)]],
                                                 device const uint8_t* w1_scale_u8 [[buffer(2)]],
                                                 device const int32_t* sorted_tk [[buffer(3)]],
                                                 device const int32_t* tile_expert [[buffer(4)]],
                                                 device const int32_t* tile_start [[buffer(5)]],
                                                 device const int32_t* tile_len [[buffer(6)]],
                                                 device const int32_t* d_total_tiles [[buffer(7)]],
                                                 device uint16_t* mid [[buffer(8)]],
                                                 constant Mxfp4GroupedW1P& p [[buffer(9)]],
                                                 uint tid [[thread_index_in_threadgroup]],
                                                 uint2 bid [[threadgroup_position_in_grid]]) {
  const int n_tiles = d_total_tiles[0];
  if (int(bid.y) >= n_tiles) return;

  threadgroup int32_t s_tk[64];
  threadgroup union {
    struct {
      half xs[64][40];
      half ws[64][40];
    } ld;
    float out_c[32][64];
  } sm;

  const int n_base = int(bid.x) * 64;
  const size_t k_grp = size_t(p.latent_dim >> 5);
  const size_t row_bytes = size_t(p.latent_dim >> 1);
  const int warp = int(tid >> 5);
  const int wm = warp >> 1;  // 0..1 (32 rows each -> 64)
  const int wn = warp & 1;   // 0..1 (32 cols each -> 64)

  const int xr0 = int(tid >> 2);      // 0..31
  const int xc = int(tid & 3u) * 8;   // 0, 8, 16, 24
  const int wr = int(tid >> 1);       // 0..63
  const int wh = int(tid & 1u);       // 0..1 (half of 32-weight MXFP4 block)
  const int wc = wh * 16;             // 0, 16
  const int n_load = n_base + wr;
  const bool valid_w = (n_load < p.expert_hidden);
  threadgroup half4* xdst0 = reinterpret_cast<threadgroup half4*>(&sm.ld.xs[xr0][xc]);
  threadgroup half4* xdst1 = reinterpret_cast<threadgroup half4*>(&sm.ld.xs[xr0 + 32][xc]);
  threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(&sm.ld.ws[wr][wc]);

  for (int tile_id = int(bid.y); tile_id < n_tiles; tile_id += p.tile_grid_y) {
    const int32_t expert = tile_expert[tile_id];
    const int32_t t_start = tile_start[tile_id];
    const int32_t t_len = tile_len[tile_id];

    if (int(tid) < t_len) {
      s_tk[tid] = sorted_tk[t_start + int(tid)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool valid_x0 = (xr0 < t_len);
    const bool valid_x1 = (xr0 + 32 < t_len);
    const int tok0 = valid_x0 ? (s_tk[xr0] / p.topk) : 0;
    const int tok1 = valid_x1 ? (s_tk[xr0 + 32] / p.topk) : 0;
    device const uint16_t* xp0 = x_lat + size_t(tok0) * size_t(p.ldx) + size_t(xc);
    device const uint16_t* xp1 = x_lat + size_t(tok1) * size_t(p.ldx) + size_t(xc);

    const size_t w_row_idx = size_t(expert) * size_t(p.expert_hidden) + size_t(valid_w ? n_load : 0);
    device const uint2* wc2 = reinterpret_cast<device const uint2*>(w1_u8 + w_row_idx * row_bytes);
    device const uint8_t* sc_row = w1_scale_u8 + w_row_idx * k_grp;

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
      #pragma unroll
      for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    packed_ushort4 px0a = packed_ushort4(0u), px0b = packed_ushort4(0u);
    packed_ushort4 px1a = packed_ushort4(0u), px1b = packed_ushort4(0u);
    uint2 ppk = uint2(0u);
    uint8_t psc = 0u;
    if (p.latent_dim > 0) {
      if (valid_x0) {
        device const packed_ushort4* x4 = reinterpret_cast<device const packed_ushort4*>(xp0);
        px0a = x4[0];
        px0b = x4[1];
      }
      if (valid_x1) {
        device const packed_ushort4* x4 = reinterpret_cast<device const packed_ushort4*>(xp1);
        px1a = x4[0];
        px1b = x4[1];
      }
      if (valid_w) {
        psc = sc_row[0];
        ppk = wc2[wh];
      }
    }

    for (int k0 = 0; k0 < p.latent_dim; k0 += 32) {
      if (valid_x0) {
        xdst0[0] = bf16_p4_to_h4(px0a);
        xdst0[1] = bf16_p4_to_h4(px0b);
      } else {
        xdst0[0] = half4(0.0h);
        xdst0[1] = half4(0.0h);
      }
      if (valid_x1) {
        xdst1[0] = bf16_p4_to_h4(px1a);
        xdst1[1] = bf16_p4_to_h4(px1b);
      } else {
        xdst1[0] = half4(0.0h);
        xdst1[1] = half4(0.0h);
      }
      if (valid_w) {
        const half sc = half(ue8m0_scale_f(psc));
        wdst[0] = decode_e2m1_4(uint16_t(ppk.x & 0xffffu)) * sc;
        wdst[1] = decode_e2m1_4(uint16_t(ppk.x >> 16)) * sc;
        wdst[2] = decode_e2m1_4(uint16_t(ppk.y & 0xffffu)) * sc;
        wdst[3] = decode_e2m1_4(uint16_t(ppk.y >> 16)) * sc;
      } else {
        wdst[0] = half4(0.0h);
        wdst[1] = half4(0.0h);
        wdst[2] = half4(0.0h);
        wdst[3] = half4(0.0h);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const int k_next = k0 + 32;
      if (k_next < p.latent_dim) {
        if (valid_x0) {
          device const packed_ushort4* x4 = reinterpret_cast<device const packed_ushort4*>(xp0 + k_next);
          px0a = x4[0];
          px0b = x4[1];
        }
        if (valid_x1) {
          device const packed_ushort4* x4 = reinterpret_cast<device const packed_ushort4*>(xp1 + k_next);
          px1a = x4[0];
          px1b = x4[1];
        }
        if (valid_w) {
          const int g_next = k_next >> 5;
          psc = sc_row[g_next];
          ppk = wc2[g_next * 2 + wh];
        }
      }

      if (wm == 0 || t_len > 32) {
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
          simdgroup_half8x8 a0, a1, a2, a3;
          simdgroup_load(a0, &sm.ld.xs[wm * 32 + 0][kk], 40);
          simdgroup_load(a1, &sm.ld.xs[wm * 32 + 8][kk], 40);
          simdgroup_load(a2, &sm.ld.xs[wm * 32 + 16][kk], 40);
          simdgroup_load(a3, &sm.ld.xs[wm * 32 + 24][kk], 40);
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            simdgroup_half8x8 b;
            simdgroup_load(b, &sm.ld.ws[wn * 32 + j * 8][kk], 40, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][j], a0, b, acc[0][j]);
            simdgroup_multiply_accumulate(acc[1][j], a1, b, acc[1][j]);
            simdgroup_multiply_accumulate(acc[2][j], a2, b, acc[2][j]);
            simdgroup_multiply_accumulate(acc[3][j], a3, b, acc[3][j]);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int n_halves = (t_len > 32) ? 2 : 1;
    for (int half_m = 0; half_m < n_halves; ++half_m) {
      if (wm == half_m) {
        #pragma unroll
        for (int i = 0; i < 4; ++i)
          #pragma unroll
          for (int j = 0; j < 4; ++j) simdgroup_store(acc[i][j], &sm.out_c[i * 8][wn * 32 + j * 8], 64);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const int m_off = half_m * 32;
      const int rows_in_half = min(32, t_len - m_off);
      for (int idx = int(tid); idx < rows_in_half * 64; idx += 128) {
        const int r = idx >> 6;
        const int c = idx & 63;
        const int n = n_base + c;
        if (n < p.expert_hidden) {
          mid[size_t(s_tk[m_off + r]) * size_t(p.expert_hidden) + size_t(n)] =
              f32_to_bf16(clamped_sq_relu_f(sm.out_c[r][c], p.clamp_val));
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// Lean BM=32, BN=64, BK=32 simdgroup-matrix grouped MXFP4 W1 + clamped squared-ReLU (6 KB TG union -> higher occupancy).
// Grid: (div_up(expert_hidden, 64), tile_grid_y), TG: 128 (4 simdgroups, 2x2 warps, 16x32 each).
kernel void nemochonk_mxfp4_moe_w1_act_grouped_bm32_k(device const uint16_t* x_lat [[buffer(0)]],
                                                      device const uint8_t* w1_u8 [[buffer(1)]],
                                                      device const uint8_t* w1_scale_u8 [[buffer(2)]],
                                                      device const int32_t* sorted_tk [[buffer(3)]],
                                                      device const int32_t* tile_expert [[buffer(4)]],
                                                      device const int32_t* tile_start [[buffer(5)]],
                                                      device const int32_t* tile_len [[buffer(6)]],
                                                      device const int32_t* d_total_tiles [[buffer(7)]],
                                                      device uint16_t* mid [[buffer(8)]],
                                                      constant Mxfp4GroupedW1P& p [[buffer(9)]],
                                                      uint tid [[thread_index_in_threadgroup]],
                                                      uint2 bid [[threadgroup_position_in_grid]]) {
  const int n_tiles = d_total_tiles[0];
  if (int(bid.y) >= n_tiles) return;

  threadgroup int32_t s_tk[32];
  threadgroup union {
    struct {
      half xs[32][40];
      half ws[64][40];
    } ld;
    float out_c[16][64];
  } sm;

  const int n_base = int(bid.x) * 64;
  const size_t k_grp = size_t(p.latent_dim >> 5);
  const size_t row_bytes = size_t(p.latent_dim >> 1);
  const int warp = int(tid >> 5);
  const int wm = warp >> 1;  // 0..1 (16 rows each -> 32)
  const int wn = warp & 1;   // 0..1 (32 cols each -> 64)

  const int xr = int(tid >> 2);      // 0..31 (1 row per thread)
  const int xc = int(tid & 3u) * 8;  // 0, 8, 16, 24
  const int wr = int(tid >> 1);      // 0..63
  const int wh = int(tid & 1u);      // 0..1
  const int wc = wh * 16;            // 0, 16
  const int n_load = n_base + wr;
  const bool valid_w = (n_load < p.expert_hidden);
  threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(&sm.ld.xs[xr][xc]);
  threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(&sm.ld.ws[wr][wc]);

  for (int tile_id = int(bid.y); tile_id < n_tiles; tile_id += p.tile_grid_y) {
    const int32_t expert = tile_expert[tile_id];
    const int32_t t_start = tile_start[tile_id];
    const int32_t t_len = tile_len[tile_id];

    if (int(tid) < t_len) {
      s_tk[tid] = sorted_tk[t_start + int(tid)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool valid_x = (xr < t_len);
    const int tok = valid_x ? (s_tk[xr] / p.topk) : 0;
    device const uint16_t* xp = x_lat + size_t(tok) * size_t(p.ldx) + size_t(xc);

    const size_t w_row_idx = size_t(expert) * size_t(p.expert_hidden) + size_t(valid_w ? n_load : 0);
    device const uint2* wc2 = reinterpret_cast<device const uint2*>(w1_u8 + w_row_idx * row_bytes);
    device const uint8_t* sc_row = w1_scale_u8 + w_row_idx * k_grp;

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
      #pragma unroll
      for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    packed_ushort4 pxa = packed_ushort4(0u), pxb = packed_ushort4(0u);
    uint2 ppk = uint2(0u);
    uint8_t psc = 0u;
    if (p.latent_dim > 0) {
      if (valid_x) {
        device const packed_ushort4* x4 = reinterpret_cast<device const packed_ushort4*>(xp);
        pxa = x4[0];
        pxb = x4[1];
      }
      if (valid_w) {
        psc = sc_row[0];
        ppk = wc2[wh];
      }
    }

    for (int k0 = 0; k0 < p.latent_dim; k0 += 32) {
      if (valid_x) {
        xdst[0] = bf16_p4_to_h4(pxa);
        xdst[1] = bf16_p4_to_h4(pxb);
      } else {
        xdst[0] = half4(0.0h);
        xdst[1] = half4(0.0h);
      }
      if (valid_w) {
        const half sc = half(ue8m0_scale_f(psc));
        wdst[0] = decode_e2m1_4(uint16_t(ppk.x & 0xffffu)) * sc;
        wdst[1] = decode_e2m1_4(uint16_t(ppk.x >> 16)) * sc;
        wdst[2] = decode_e2m1_4(uint16_t(ppk.y & 0xffffu)) * sc;
        wdst[3] = decode_e2m1_4(uint16_t(ppk.y >> 16)) * sc;
      } else {
        wdst[0] = half4(0.0h);
        wdst[1] = half4(0.0h);
        wdst[2] = half4(0.0h);
        wdst[3] = half4(0.0h);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const int k_next = k0 + 32;
      if (k_next < p.latent_dim) {
        if (valid_x) {
          device const packed_ushort4* x4 = reinterpret_cast<device const packed_ushort4*>(xp + k_next);
          pxa = x4[0];
          pxb = x4[1];
        }
        if (valid_w) {
          const int g_next = k_next >> 5;
          psc = sc_row[g_next];
          ppk = wc2[g_next * 2 + wh];
        }
      }

      if (wm == 0 || t_len > 16) {
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
          simdgroup_half8x8 a0, a1;
          simdgroup_load(a0, &sm.ld.xs[wm * 16 + 0][kk], 40);
          simdgroup_load(a1, &sm.ld.xs[wm * 16 + 8][kk], 40);
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            simdgroup_half8x8 b;
            simdgroup_load(b, &sm.ld.ws[wn * 32 + j * 8][kk], 40, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][j], a0, b, acc[0][j]);
            simdgroup_multiply_accumulate(acc[1][j], a1, b, acc[1][j]);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int n_halves = (t_len > 16) ? 2 : 1;
    for (int half_m = 0; half_m < n_halves; ++half_m) {
      if (wm == half_m) {
        #pragma unroll
        for (int i = 0; i < 2; ++i)
          #pragma unroll
          for (int j = 0; j < 4; ++j) simdgroup_store(acc[i][j], &sm.out_c[i * 8][wn * 32 + j * 8], 64);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const int m_off = half_m * 16;
      const int rows_in_half = min(16, t_len - m_off);
      for (int idx = int(tid); idx < rows_in_half * 64; idx += 128) {
        const int r = idx >> 6;
        const int c = idx & 63;
        const int n = n_base + c;
        if (n < p.expert_hidden) {
          mid[size_t(s_tk[m_off + r]) * size_t(p.expert_hidden) + size_t(n)] =
              f32_to_bf16(clamped_sq_relu_f(sm.out_c[r][c], p.clamp_val));
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// BM=16, BN=128, BK=32 simdgroup-matrix grouped MXFP4 W1 + clamped squared-ReLU (100% warp utilization for t_len <= 16).
// 11.25 KB padded TG union (xs[16][40] + ws[128][40], or out_c[16][128]) + software K-step prefetch.
// Grid: (div_up(expert_hidden, 128), tile_grid_y), TG: 128 (4 simdgroups, 1x4 warps, 16x32 each).
kernel void nemochonk_mxfp4_moe_w1_act_grouped_bm16_k(device const uint16_t* x_lat [[buffer(0)]],
                                                      device const uint8_t* w1_u8 [[buffer(1)]],
                                                      device const uint8_t* w1_scale_u8 [[buffer(2)]],
                                                      device const int32_t* sorted_tk [[buffer(3)]],
                                                      device const int32_t* tile_expert [[buffer(4)]],
                                                      device const int32_t* tile_start [[buffer(5)]],
                                                      device const int32_t* tile_len [[buffer(6)]],
                                                      device const int32_t* d_total_tiles [[buffer(7)]],
                                                      device uint16_t* mid [[buffer(8)]],
                                                      constant Mxfp4GroupedW1P& p [[buffer(9)]],
                                                      uint tid [[thread_index_in_threadgroup]],
                                                      uint2 bid [[threadgroup_position_in_grid]]) {
  const int n_tiles = d_total_tiles[0];
  if (int(bid.y) >= n_tiles) return;

  threadgroup int32_t s_tk[16];
  threadgroup union {
    struct {
      half xs[16][40];
      half ws[128][40];
    } ld;
    float out_c[16][128];
  } sm;

  const int n_base = int(bid.x) * 128;
  const size_t k_grp = size_t(p.latent_dim >> 5);
  const size_t row_bytes = size_t(p.latent_dim >> 1);
  const int warp = int(tid >> 5);  // 0..3 (1x4 warps, 16x32 each -> 16x128)

  const int xr = int(tid >> 2);      // 0..31; threads 0..63 cover rows 0..15
  const int xc = int(tid & 3u) * 8;  // 0, 8, 16, 24
  const bool in_x = (xr < 16);
  const int wr = int(tid);           // 0..127 (1 full 32-weight row per thread)
  const int n_load = n_base + wr;
  const bool valid_w = (n_load < p.expert_hidden);
  threadgroup half4* xdst = in_x ? reinterpret_cast<threadgroup half4*>(&sm.ld.xs[xr][xc]) : nullptr;
  threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(&sm.ld.ws[wr][0]);

  for (int tile_id = int(bid.y); tile_id < n_tiles; tile_id += p.tile_grid_y) {
    const int32_t expert = tile_expert[tile_id];
    const int32_t t_start = tile_start[tile_id];
    const int32_t t_len = tile_len[tile_id];

    if (int(tid) < t_len) {
      s_tk[tid] = sorted_tk[t_start + int(tid)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool valid_x = (xr < t_len);
    const int tok = valid_x ? (s_tk[xr] / p.topk) : 0;
    device const uint16_t* xp = x_lat + size_t(tok) * size_t(p.ldx) + size_t(xc);

    const size_t w_row_idx = size_t(expert) * size_t(p.expert_hidden) + size_t(valid_w ? n_load : 0);
    device const uint4* wc4 = reinterpret_cast<device const uint4*>(w1_u8 + w_row_idx * row_bytes);
    device const uint8_t* sc_row = w1_scale_u8 + w_row_idx * k_grp;

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
      #pragma unroll
      for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    packed_ushort4 pxa = packed_ushort4(0u), pxb = packed_ushort4(0u);
    uint4 ppk = uint4(0u);
    uint8_t psc = 0u;
    if (p.latent_dim > 0) {
      if (valid_x) {
        device const packed_ushort4* x4 = reinterpret_cast<device const packed_ushort4*>(xp);
        pxa = x4[0];
        pxb = x4[1];
      }
      if (valid_w) {
        psc = sc_row[0];
        ppk = wc4[0];
      }
    }

    for (int k0 = 0; k0 < p.latent_dim; k0 += 32) {
      if (in_x) {
        if (valid_x) {
          xdst[0] = bf16_p4_to_h4(pxa);
          xdst[1] = bf16_p4_to_h4(pxb);
        } else {
          xdst[0] = half4(0.0h);
          xdst[1] = half4(0.0h);
        }
      }
      if (valid_w) {
        const half sc = half(ue8m0_scale_f(psc));
        wdst[0] = decode_e2m1_4(uint16_t(ppk.x & 0xffffu)) * sc;
        wdst[1] = decode_e2m1_4(uint16_t(ppk.x >> 16)) * sc;
        wdst[2] = decode_e2m1_4(uint16_t(ppk.y & 0xffffu)) * sc;
        wdst[3] = decode_e2m1_4(uint16_t(ppk.y >> 16)) * sc;
        wdst[4] = decode_e2m1_4(uint16_t(ppk.z & 0xffffu)) * sc;
        wdst[5] = decode_e2m1_4(uint16_t(ppk.z >> 16)) * sc;
        wdst[6] = decode_e2m1_4(uint16_t(ppk.w & 0xffffu)) * sc;
        wdst[7] = decode_e2m1_4(uint16_t(ppk.w >> 16)) * sc;
      } else {
        #pragma unroll
        for (int u = 0; u < 8; ++u) wdst[u] = half4(0.0h);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const int k_next = k0 + 32;
      if (k_next < p.latent_dim) {
        if (valid_x) {
          device const packed_ushort4* x4 = reinterpret_cast<device const packed_ushort4*>(xp + k_next);
          pxa = x4[0];
          pxb = x4[1];
        }
        if (valid_w) {
          const int g_next = k_next >> 5;
          psc = sc_row[g_next];
          ppk = wc4[g_next];
        }
      }

      #pragma unroll
      for (int kk = 0; kk < 32; kk += 8) {
        simdgroup_half8x8 a0, a1;
        simdgroup_load(a0, &sm.ld.xs[0][kk], 40);
        simdgroup_load(a1, &sm.ld.xs[8][kk], 40);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          simdgroup_half8x8 b;
          simdgroup_load(b, &sm.ld.ws[warp * 32 + j * 8][kk], 40, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(acc[0][j], a0, b, acc[0][j]);
          simdgroup_multiply_accumulate(acc[1][j], a1, b, acc[1][j]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i)
      #pragma unroll
      for (int j = 0; j < 4; ++j) simdgroup_store(acc[i][j], &sm.out_c[i * 8][warp * 32 + j * 8], 128);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = int(tid); idx < t_len * 128; idx += 128) {
      const int r = idx >> 7;
      const int c = idx & 127;
      const int n = n_base + c;
      if (n < p.expert_hidden) {
        mid[size_t(s_tk[r]) * size_t(p.expert_hidden) + size_t(n)] =
            f32_to_bf16(clamped_sq_relu_f(sm.out_c[r][c], p.clamp_val));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

struct Mxfp4GroupedW2P {
  int32_t topk;
  int32_t latent_dim;
  int32_t expert_hidden;
  int32_t tile_grid_y;
};

// Simdgroup-matrix grouped MXFP4 W2 (BM=64, BN=64, BK=32, 4 simdgroups = 128 threads).
// Writes non-atomic weighted partials partial[tk * latent_dim + d] = rw * acc for deterministic finalize pass.
// Grid: (div_up(latent_dim, 64), tile_grid_y), TG: 128.
kernel void nemochonk_mxfp4_moe_w2_grouped_k(device const uint16_t* mid [[buffer(0)]],
                                             device const uint8_t* w2_u8 [[buffer(1)]],
                                             device const uint8_t* w2_scale_u8 [[buffer(2)]],
                                             device const float* top_w [[buffer(3)]],
                                             device const int32_t* sorted_tk [[buffer(4)]],
                                             device const int32_t* tile_expert [[buffer(5)]],
                                             device const int32_t* tile_start [[buffer(6)]],
                                             device const int32_t* tile_len [[buffer(7)]],
                                             device const int32_t* d_total_tiles [[buffer(8)]],
                                             device float* partial [[buffer(9)]],
                                             constant Mxfp4GroupedW2P& p [[buffer(10)]],
                                             uint tid [[thread_index_in_threadgroup]],
                                             uint2 bid [[threadgroup_position_in_grid]]) {
  const int n_tiles = d_total_tiles[0];
  if (int(bid.y) >= n_tiles) return;

  threadgroup int32_t s_tk[64];
  threadgroup float s_rw[64];
  threadgroup union {
    struct {
      half xs[64][40];
      half ws[64][40];
    } ld;
    float out_c[32][64];
  } sm;

  const int n_base = int(bid.x) * 64;
  const size_t k_grp = size_t(p.expert_hidden >> 5);
  const size_t row_bytes = size_t(p.expert_hidden >> 1);
  const int warp = int(tid >> 5);
  const int wm = warp >> 1;  // 0..1 (32 rows each -> 64)
  const int wn = warp & 1;   // 0..1 (32 cols each -> 64)

  const int xr0 = int(tid >> 2);     // 0..31
  const int xc = int(tid & 3u) * 8;  // 0, 8, 16, 24
  const int wr = int(tid >> 1);      // 0..63
  const int wh = int(tid & 1u);      // 0..1
  const int wc = wh * 16;            // 0, 16
  const int d_load = n_base + wr;
  const bool valid_w = (d_load < p.latent_dim);
  threadgroup half4* xdst0 = reinterpret_cast<threadgroup half4*>(&sm.ld.xs[xr0][xc]);
  threadgroup half4* xdst1 = reinterpret_cast<threadgroup half4*>(&sm.ld.xs[xr0 + 32][xc]);
  threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(&sm.ld.ws[wr][wc]);

  for (int tile_id = int(bid.y); tile_id < n_tiles; tile_id += p.tile_grid_y) {
    const int32_t expert = tile_expert[tile_id];
    const int32_t t_start = tile_start[tile_id];
    const int32_t t_len = tile_len[tile_id];

    if (int(tid) < t_len) {
      const int32_t tk = sorted_tk[t_start + int(tid)];
      s_tk[tid] = tk;
      s_rw[tid] = top_w[tk];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool valid_x0 = (xr0 < t_len);
    const bool valid_x1 = (xr0 + 32 < t_len);
    device const uint16_t* mp0 = valid_x0 ? (mid + size_t(s_tk[xr0]) * size_t(p.expert_hidden) + size_t(xc)) : nullptr;
    device const uint16_t* mp1 =
        valid_x1 ? (mid + size_t(s_tk[xr0 + 32]) * size_t(p.expert_hidden) + size_t(xc)) : nullptr;

    const size_t w_row_idx = size_t(expert) * size_t(p.latent_dim) + size_t(valid_w ? d_load : 0);
    device const uint2* wc2 = reinterpret_cast<device const uint2*>(w2_u8 + w_row_idx * row_bytes);
    device const uint8_t* sc_row = w2_scale_u8 + w_row_idx * k_grp;

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
      #pragma unroll
      for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint4 pm0 = uint4(0u), pm1 = uint4(0u);
    uint2 ppk = uint2(0u);
    uint8_t psc = 0u;
    if (p.expert_hidden > 0) {
      if (valid_x0) pm0 = *reinterpret_cast<device const uint4*>(mp0);
      if (valid_x1) pm1 = *reinterpret_cast<device const uint4*>(mp1);
      if (valid_w) {
        psc = sc_row[0];
        ppk = wc2[wh];
      }
    }

    for (int k0 = 0; k0 < p.expert_hidden; k0 += 32) {
      if (valid_x0) {
        xdst0[0] = bf16x4_to_h4(uint2(pm0.x, pm0.y));
        xdst0[1] = bf16x4_to_h4(uint2(pm0.z, pm0.w));
      } else {
        xdst0[0] = half4(0.0h);
        xdst0[1] = half4(0.0h);
      }
      if (valid_x1) {
        xdst1[0] = bf16x4_to_h4(uint2(pm1.x, pm1.y));
        xdst1[1] = bf16x4_to_h4(uint2(pm1.z, pm1.w));
      } else {
        xdst1[0] = half4(0.0h);
        xdst1[1] = half4(0.0h);
      }
      if (valid_w) {
        const half sc = half(ue8m0_scale_f(psc));
        wdst[0] = decode_e2m1_4(uint16_t(ppk.x & 0xffffu)) * sc;
        wdst[1] = decode_e2m1_4(uint16_t(ppk.x >> 16)) * sc;
        wdst[2] = decode_e2m1_4(uint16_t(ppk.y & 0xffffu)) * sc;
        wdst[3] = decode_e2m1_4(uint16_t(ppk.y >> 16)) * sc;
      } else {
        wdst[0] = half4(0.0h);
        wdst[1] = half4(0.0h);
        wdst[2] = half4(0.0h);
        wdst[3] = half4(0.0h);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const int k_next = k0 + 32;
      if (k_next < p.expert_hidden) {
        if (valid_x0) pm0 = *reinterpret_cast<device const uint4*>(mp0 + k_next);
        if (valid_x1) pm1 = *reinterpret_cast<device const uint4*>(mp1 + k_next);
        if (valid_w) {
          const int g_next = k_next >> 5;
          psc = sc_row[g_next];
          ppk = wc2[g_next * 2 + wh];
        }
      }

      if (wm == 0 || t_len > 32) {
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
          simdgroup_half8x8 a0, a1, a2, a3;
          simdgroup_load(a0, &sm.ld.xs[wm * 32 + 0][kk], 40);
          simdgroup_load(a1, &sm.ld.xs[wm * 32 + 8][kk], 40);
          simdgroup_load(a2, &sm.ld.xs[wm * 32 + 16][kk], 40);
          simdgroup_load(a3, &sm.ld.xs[wm * 32 + 24][kk], 40);
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            simdgroup_half8x8 b;
            simdgroup_load(b, &sm.ld.ws[wn * 32 + j * 8][kk], 40, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][j], a0, b, acc[0][j]);
            simdgroup_multiply_accumulate(acc[1][j], a1, b, acc[1][j]);
            simdgroup_multiply_accumulate(acc[2][j], a2, b, acc[2][j]);
            simdgroup_multiply_accumulate(acc[3][j], a3, b, acc[3][j]);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int n_halves = (t_len > 32) ? 2 : 1;
    for (int half_m = 0; half_m < n_halves; ++half_m) {
      if (wm == half_m) {
        #pragma unroll
        for (int i = 0; i < 4; ++i)
          #pragma unroll
          for (int j = 0; j < 4; ++j) simdgroup_store(acc[i][j], &sm.out_c[i * 8][wn * 32 + j * 8], 64);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const int m_off = half_m * 32;
      const int rows_in_half = min(32, t_len - m_off);
      for (int idx = int(tid); idx < rows_in_half * 64; idx += 128) {
        const int r = idx >> 6;
        const int c = idx & 63;
        const int d = n_base + c;
        if (d < p.latent_dim) {
          const int row = m_off + r;
          partial[size_t(s_tk[row]) * size_t(p.latent_dim) + size_t(d)] = s_rw[row] * sm.out_c[r][c];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// Lean BM=32, BN=64, BK=32 simdgroup-matrix grouped MXFP4 W2 (6 KB TG union -> higher occupancy).
// Writes non-atomic weighted partials partial[tk * latent_dim + d] = rw * acc for deterministic finalize pass.
// Grid: (div_up(latent_dim, 64), tile_grid_y), TG: 128 (4 simdgroups, 2x2 warps, 16x32 each).
kernel void nemochonk_mxfp4_moe_w2_grouped_bm32_k(device const uint16_t* mid [[buffer(0)]],
                                                  device const uint8_t* w2_u8 [[buffer(1)]],
                                                  device const uint8_t* w2_scale_u8 [[buffer(2)]],
                                                  device const float* top_w [[buffer(3)]],
                                                  device const int32_t* sorted_tk [[buffer(4)]],
                                                  device const int32_t* tile_expert [[buffer(5)]],
                                                  device const int32_t* tile_start [[buffer(6)]],
                                                  device const int32_t* tile_len [[buffer(7)]],
                                                  device const int32_t* d_total_tiles [[buffer(8)]],
                                                  device float* partial [[buffer(9)]],
                                                  constant Mxfp4GroupedW2P& p [[buffer(10)]],
                                                  uint tid [[thread_index_in_threadgroup]],
                                                  uint2 bid [[threadgroup_position_in_grid]]) {
  const int n_tiles = d_total_tiles[0];
  if (int(bid.y) >= n_tiles) return;

  threadgroup int32_t s_tk[32];
  threadgroup float s_rw[32];
  threadgroup union {
    struct {
      half xs[32][40];
      half ws[64][40];
    } ld;
    float out_c[16][64];
  } sm;

  const int n_base = int(bid.x) * 64;
  const size_t k_grp = size_t(p.expert_hidden >> 5);
  const size_t row_bytes = size_t(p.expert_hidden >> 1);
  const int warp = int(tid >> 5);
  const int wm = warp >> 1;  // 0..1 (16 rows each -> 32)
  const int wn = warp & 1;   // 0..1 (32 cols each -> 64)

  const int xr = int(tid >> 2);      // 0..31
  const int xc = int(tid & 3u) * 8;  // 0, 8, 16, 24
  const int wr = int(tid >> 1);      // 0..63
  const int wh = int(tid & 1u);      // 0..1
  const int wc = wh * 16;            // 0, 16
  const int d_load = n_base + wr;
  const bool valid_w = (d_load < p.latent_dim);
  threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(&sm.ld.xs[xr][xc]);
  threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(&sm.ld.ws[wr][wc]);

  for (int tile_id = int(bid.y); tile_id < n_tiles; tile_id += p.tile_grid_y) {
    const int32_t expert = tile_expert[tile_id];
    const int32_t t_start = tile_start[tile_id];
    const int32_t t_len = tile_len[tile_id];

    if (int(tid) < t_len) {
      const int32_t tk = sorted_tk[t_start + int(tid)];
      s_tk[tid] = tk;
      s_rw[tid] = top_w[tk];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool valid_x = (xr < t_len);
    device const uint16_t* mp = valid_x ? (mid + size_t(s_tk[xr]) * size_t(p.expert_hidden) + size_t(xc)) : nullptr;

    const size_t w_row_idx = size_t(expert) * size_t(p.latent_dim) + size_t(valid_w ? d_load : 0);
    device const uint2* wc2 = reinterpret_cast<device const uint2*>(w2_u8 + w_row_idx * row_bytes);
    device const uint8_t* sc_row = w2_scale_u8 + w_row_idx * k_grp;

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
      #pragma unroll
      for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint4 pm = uint4(0u);
    uint2 ppk = uint2(0u);
    uint8_t psc = 0u;
    if (p.expert_hidden > 0) {
      if (valid_x) pm = *reinterpret_cast<device const uint4*>(mp);
      if (valid_w) {
        psc = sc_row[0];
        ppk = wc2[wh];
      }
    }

    for (int k0 = 0; k0 < p.expert_hidden; k0 += 32) {
      if (valid_x) {
        xdst[0] = bf16x4_to_h4(uint2(pm.x, pm.y));
        xdst[1] = bf16x4_to_h4(uint2(pm.z, pm.w));
      } else {
        xdst[0] = half4(0.0h);
        xdst[1] = half4(0.0h);
      }
      if (valid_w) {
        const half sc = half(ue8m0_scale_f(psc));
        wdst[0] = decode_e2m1_4(uint16_t(ppk.x & 0xffffu)) * sc;
        wdst[1] = decode_e2m1_4(uint16_t(ppk.x >> 16)) * sc;
        wdst[2] = decode_e2m1_4(uint16_t(ppk.y & 0xffffu)) * sc;
        wdst[3] = decode_e2m1_4(uint16_t(ppk.y >> 16)) * sc;
      } else {
        wdst[0] = half4(0.0h);
        wdst[1] = half4(0.0h);
        wdst[2] = half4(0.0h);
        wdst[3] = half4(0.0h);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const int k_next = k0 + 32;
      if (k_next < p.expert_hidden) {
        if (valid_x) pm = *reinterpret_cast<device const uint4*>(mp + k_next);
        if (valid_w) {
          const int g_next = k_next >> 5;
          psc = sc_row[g_next];
          ppk = wc2[g_next * 2 + wh];
        }
      }

      if (wm == 0 || t_len > 16) {
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
          simdgroup_half8x8 a0, a1;
          simdgroup_load(a0, &sm.ld.xs[wm * 16 + 0][kk], 40);
          simdgroup_load(a1, &sm.ld.xs[wm * 16 + 8][kk], 40);
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            simdgroup_half8x8 b;
            simdgroup_load(b, &sm.ld.ws[wn * 32 + j * 8][kk], 40, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][j], a0, b, acc[0][j]);
            simdgroup_multiply_accumulate(acc[1][j], a1, b, acc[1][j]);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int n_halves = (t_len > 16) ? 2 : 1;
    for (int half_m = 0; half_m < n_halves; ++half_m) {
      if (wm == half_m) {
        #pragma unroll
        for (int i = 0; i < 2; ++i)
          #pragma unroll
          for (int j = 0; j < 4; ++j) simdgroup_store(acc[i][j], &sm.out_c[i * 8][wn * 32 + j * 8], 64);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const int m_off = half_m * 16;
      const int rows_in_half = min(16, t_len - m_off);
      for (int idx = int(tid); idx < rows_in_half * 64; idx += 128) {
        const int r = idx >> 6;
        const int c = idx & 63;
        const int d = n_base + c;
        if (d < p.latent_dim) {
          const int row = m_off + r;
          partial[size_t(s_tk[row]) * size_t(p.latent_dim) + size_t(d)] = s_rw[row] * sm.out_c[r][c];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// Atomic fallback BM=64, BN=64, BK=32 grouped MXFP4 W2 (used only when partial > 256 MiB or scratch allocation fails).
// Grid: (div_up(latent_dim, 64), tile_grid_y), TG: 128.
kernel void nemochonk_mxfp4_moe_w2_grouped_atomic_k(device const uint16_t* mid [[buffer(0)]],
                                             device const uint8_t* w2_u8 [[buffer(1)]],
                                             device const uint8_t* w2_scale_u8 [[buffer(2)]],
                                             device const float* top_w [[buffer(3)]],
                                             device const int32_t* sorted_tk [[buffer(4)]],
                                             device const int32_t* tile_expert [[buffer(5)]],
                                             device const int32_t* tile_start [[buffer(6)]],
                                             device const int32_t* tile_len [[buffer(7)]],
                                             device const int32_t* d_total_tiles [[buffer(8)]],
                                             device atomic_float* out_f32 [[buffer(9)]],
                                             constant Mxfp4GroupedW2P& p [[buffer(10)]],
                                             uint tid [[thread_index_in_threadgroup]],
                                             uint2 bid [[threadgroup_position_in_grid]]) {
  const int n_tiles = d_total_tiles[0];
  if (int(bid.y) >= n_tiles) return;

  threadgroup int32_t s_tk[64];
  threadgroup int32_t s_tok[64];
  threadgroup float s_rw[64];
  threadgroup union {
    struct {
      half xs[64][40];
      half ws[64][40];
    } ld;
    float out_c[32][64];
  } sm;

  const int n_base = int(bid.x) * 64;
  const size_t k_grp = size_t(p.expert_hidden >> 5);
  const size_t row_bytes = size_t(p.expert_hidden >> 1);
  const int warp = int(tid >> 5);
  const int wm = warp >> 1;  // 0..1 (32 rows each -> 64)
  const int wn = warp & 1;   // 0..1 (32 cols each -> 64)

  const int xr0 = int(tid >> 2);     // 0..31
  const int xc = int(tid & 3u) * 8;  // 0, 8, 16, 24
  const int wr = int(tid >> 1);      // 0..63
  const int wh = int(tid & 1u);      // 0..1
  const int wc = wh * 16;            // 0, 16
  const int d_load = n_base + wr;
  const bool valid_w = (d_load < p.latent_dim);
  threadgroup half4* xdst0 = reinterpret_cast<threadgroup half4*>(&sm.ld.xs[xr0][xc]);
  threadgroup half4* xdst1 = reinterpret_cast<threadgroup half4*>(&sm.ld.xs[xr0 + 32][xc]);
  threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(&sm.ld.ws[wr][wc]);

  for (int tile_id = int(bid.y); tile_id < n_tiles; tile_id += p.tile_grid_y) {
    const int32_t expert = tile_expert[tile_id];
    const int32_t t_start = tile_start[tile_id];
    const int32_t t_len = tile_len[tile_id];

    if (int(tid) < t_len) {
      const int32_t tk = sorted_tk[t_start + int(tid)];
      s_tk[tid] = tk;
      s_tok[tid] = tk / p.topk;
      s_rw[tid] = top_w[tk];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool valid_x0 = (xr0 < t_len);
    const bool valid_x1 = (xr0 + 32 < t_len);
    device const uint16_t* mp0 = valid_x0 ? (mid + size_t(s_tk[xr0]) * size_t(p.expert_hidden) + size_t(xc)) : nullptr;
    device const uint16_t* mp1 =
        valid_x1 ? (mid + size_t(s_tk[xr0 + 32]) * size_t(p.expert_hidden) + size_t(xc)) : nullptr;

    const size_t w_row_idx = size_t(expert) * size_t(p.latent_dim) + size_t(valid_w ? d_load : 0);
    device const uint2* wc2 = reinterpret_cast<device const uint2*>(w2_u8 + w_row_idx * row_bytes);
    device const uint8_t* sc_row = w2_scale_u8 + w_row_idx * k_grp;

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
      #pragma unroll
      for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint4 pm0 = uint4(0u), pm1 = uint4(0u);
    uint2 ppk = uint2(0u);
    uint8_t psc = 0u;
    if (p.expert_hidden > 0) {
      if (valid_x0) pm0 = *reinterpret_cast<device const uint4*>(mp0);
      if (valid_x1) pm1 = *reinterpret_cast<device const uint4*>(mp1);
      if (valid_w) {
        psc = sc_row[0];
        ppk = wc2[wh];
      }
    }

    for (int k0 = 0; k0 < p.expert_hidden; k0 += 32) {
      if (valid_x0) {
        xdst0[0] = bf16x4_to_h4(uint2(pm0.x, pm0.y));
        xdst0[1] = bf16x4_to_h4(uint2(pm0.z, pm0.w));
      } else {
        xdst0[0] = half4(0.0h);
        xdst0[1] = half4(0.0h);
      }
      if (valid_x1) {
        xdst1[0] = bf16x4_to_h4(uint2(pm1.x, pm1.y));
        xdst1[1] = bf16x4_to_h4(uint2(pm1.z, pm1.w));
      } else {
        xdst1[0] = half4(0.0h);
        xdst1[1] = half4(0.0h);
      }
      if (valid_w) {
        const half sc = half(ue8m0_scale_f(psc));
        wdst[0] = decode_e2m1_4(uint16_t(ppk.x & 0xffffu)) * sc;
        wdst[1] = decode_e2m1_4(uint16_t(ppk.x >> 16)) * sc;
        wdst[2] = decode_e2m1_4(uint16_t(ppk.y & 0xffffu)) * sc;
        wdst[3] = decode_e2m1_4(uint16_t(ppk.y >> 16)) * sc;
      } else {
        wdst[0] = half4(0.0h);
        wdst[1] = half4(0.0h);
        wdst[2] = half4(0.0h);
        wdst[3] = half4(0.0h);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const int k_next = k0 + 32;
      if (k_next < p.expert_hidden) {
        if (valid_x0) pm0 = *reinterpret_cast<device const uint4*>(mp0 + k_next);
        if (valid_x1) pm1 = *reinterpret_cast<device const uint4*>(mp1 + k_next);
        if (valid_w) {
          const int g_next = k_next >> 5;
          psc = sc_row[g_next];
          ppk = wc2[g_next * 2 + wh];
        }
      }

      if (wm == 0 || t_len > 32) {
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
          simdgroup_half8x8 a0, a1, a2, a3;
          simdgroup_load(a0, &sm.ld.xs[wm * 32 + 0][kk], 40);
          simdgroup_load(a1, &sm.ld.xs[wm * 32 + 8][kk], 40);
          simdgroup_load(a2, &sm.ld.xs[wm * 32 + 16][kk], 40);
          simdgroup_load(a3, &sm.ld.xs[wm * 32 + 24][kk], 40);
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            simdgroup_half8x8 b;
            simdgroup_load(b, &sm.ld.ws[wn * 32 + j * 8][kk], 40, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][j], a0, b, acc[0][j]);
            simdgroup_multiply_accumulate(acc[1][j], a1, b, acc[1][j]);
            simdgroup_multiply_accumulate(acc[2][j], a2, b, acc[2][j]);
            simdgroup_multiply_accumulate(acc[3][j], a3, b, acc[3][j]);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int n_halves = (t_len > 32) ? 2 : 1;
    for (int half_m = 0; half_m < n_halves; ++half_m) {
      if (wm == half_m) {
        #pragma unroll
        for (int i = 0; i < 4; ++i)
          #pragma unroll
          for (int j = 0; j < 4; ++j) simdgroup_store(acc[i][j], &sm.out_c[i * 8][wn * 32 + j * 8], 64);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const int m_off = half_m * 32;
      const int rows_in_half = min(32, t_len - m_off);
      for (int idx = int(tid); idx < rows_in_half * 64; idx += 128) {
        const int r = idx >> 6;
        const int c = idx & 63;
        const int d = n_base + c;
        if (d < p.latent_dim) {
          const int row = m_off + r;
          const float v = s_rw[row] * sm.out_c[r][c];
          if (v != 0.0f) {
            atomic_fetch_add_explicit(&out_f32[size_t(s_tok[row]) * size_t(p.latent_dim) + size_t(d)], v,
                                      memory_order_relaxed);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

struct Mxfp4GroupedW2ColP {
  int32_t topk;
  int32_t latent_dim;
  int32_t expert_hidden;
  int32_t tile_grid_y;
};

// Simdgroup-matrix grouped column-major MXFP4 W2 (BM=64, BN=64, BK=32, 4 simdgroups = 128 threads).
// Reads w2_col_u8[e, k, n/2] coalesced along N (32B/k-row) and w2_col_scale_u8[e, g, n] once per simdgroup
// (lanes 0..15) with simd_shuffle broadcast into ws[32][64] (8 KB TG union, no transpose on simdgroup_load).
// Writes non-atomic weighted partials partial[tk * latent_dim + d] = rw * acc for deterministic finalize pass.
// Grid: (div_up(latent_dim, 64), tile_grid_y), TG: 128.
kernel void nemochonk_mxfp4_moe_w2_grouped_colmajor_k(device const uint16_t* mid [[buffer(0)]],
                                                      device const uint8_t* w2_col_u8 [[buffer(1)]],
                                                      device const uint8_t* w2_col_scale_u8 [[buffer(2)]],
                                                      device const float* top_w [[buffer(3)]],
                                                      device const int32_t* sorted_tk [[buffer(4)]],
                                                      device const int32_t* tile_expert [[buffer(5)]],
                                                      device const int32_t* tile_start [[buffer(6)]],
                                                      device const int32_t* tile_len [[buffer(7)]],
                                                      device const int32_t* d_total_tiles [[buffer(8)]],
                                                      device float* partial [[buffer(9)]],
                                                      constant Mxfp4GroupedW2ColP& p [[buffer(10)]],
                                                      uint tid [[thread_index_in_threadgroup]],
                                                      uint2 bid [[threadgroup_position_in_grid]]) {
  const int n_tiles = d_total_tiles[0];
  if (int(bid.y) >= n_tiles) return;

  threadgroup int32_t s_tk[64];
  threadgroup float s_rw[64];
  threadgroup half4 s_sc[16];
  threadgroup union {
    struct {
      half xs[64][40];
      half ws[32][72];
    } ld;
    float out_c[32][64];
  } sm;

  const int n_base = int(bid.x) * 64;
  const size_t k_grp = size_t(p.expert_hidden >> 5);
  const size_t col_row_u2 = size_t(p.latent_dim >> 4);  // col_row_bytes / 8
  const size_t w_step_u2 = size_t(32) * col_row_u2;
  const size_t sc_step_u32 = size_t(p.latent_dim >> 2);
  const int warp = int(tid >> 5);
  const int wm = warp >> 1;  // 0..1 (32 rows each -> 64)
  const int wn = warp & 1;   // 0..1 (32 cols each -> 64)

  const int xr0 = int(tid >> 2);      // 0..31
  const int xc = int(tid & 3u) * 8;   // 0, 8, 16, 24
  const int wk = int(tid >> 2);       // 0..31 (local k row)
  const int wchunk = int(tid & 3u);   // 0..3 (8 bytes = 16 n cols)
  const int wn_col = wchunk * 16;     // 0, 16, 32, 48
  const int d_load = n_base + wn_col;
  const bool valid_w = (d_load < p.latent_dim);
  const int d_sc = n_base + int(tid) * 4;
  const bool valid_sc = (int(tid) < 16) && (d_sc < p.latent_dim);
  const int sc_idx0 = wchunk * 4;
  threadgroup half4* xdst0 = reinterpret_cast<threadgroup half4*>(&sm.ld.xs[xr0][xc]);
  threadgroup half4* xdst1 = reinterpret_cast<threadgroup half4*>(&sm.ld.xs[xr0 + 32][xc]);
  threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(&sm.ld.ws[wk][wn_col]);

  for (int tile_id = int(bid.y); tile_id < n_tiles; tile_id += p.tile_grid_y) {
    const int32_t expert = tile_expert[tile_id];
    const int32_t t_start = tile_start[tile_id];
    const int32_t t_len = tile_len[tile_id];

    if (int(tid) < t_len) {
      const int32_t tk = sorted_tk[t_start + int(tid)];
      s_tk[tid] = tk;
      s_rw[tid] = top_w[tk];
    }
    device const uint32_t* sc_ptr =
        reinterpret_cast<device const uint32_t*>(w2_col_scale_u8) +
        size_t(expert) * k_grp * sc_step_u32 + size_t(valid_sc ? (d_sc >> 2) : 0);
    if (int(tid) < 16) {
      s_sc[tid] = (valid_sc && p.expert_hidden > 0) ? ue8m0_u32_to_h4(*sc_ptr) : half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool valid_x0 = (xr0 < t_len);
    const bool valid_x1 = (xr0 + 32 < t_len);
    device const uint16_t* mp0 = valid_x0 ? (mid + size_t(s_tk[xr0]) * size_t(p.expert_hidden) + size_t(xc)) : nullptr;
    device const uint16_t* mp1 =
        valid_x1 ? (mid + size_t(s_tk[xr0 + 32]) * size_t(p.expert_hidden) + size_t(xc)) : nullptr;

    device const uint2* w_ptr =
        reinterpret_cast<device const uint2*>(w2_col_u8) +
        (size_t(expert) * size_t(p.expert_hidden) + size_t(wk)) * col_row_u2 + size_t(valid_w ? (d_load >> 4) : 0);

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
      #pragma unroll
      for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint4 pm0 = uint4(0u), pm1 = uint4(0u);
    uint2 ppk = uint2(0u);
    if (p.expert_hidden > 0) {
      if (valid_x0) pm0 = *reinterpret_cast<device const uint4*>(mp0);
      if (valid_x1) pm1 = *reinterpret_cast<device const uint4*>(mp1);
      if (valid_w) ppk = *w_ptr;
    }

    for (int k0 = 0; k0 < p.expert_hidden; k0 += 32) {
      if (valid_x0) {
        xdst0[0] = bf16x4_to_h4(uint2(pm0.x, pm0.y));
        xdst0[1] = bf16x4_to_h4(uint2(pm0.z, pm0.w));
      } else {
        xdst0[0] = half4(0.0h);
        xdst0[1] = half4(0.0h);
      }
      if (valid_x1) {
        xdst1[0] = bf16x4_to_h4(uint2(pm1.x, pm1.y));
        xdst1[1] = bf16x4_to_h4(uint2(pm1.z, pm1.w));
      } else {
        xdst1[0] = half4(0.0h);
        xdst1[1] = half4(0.0h);
      }
      if (valid_w) {
        wdst[0] = decode_e2m1_4(uint16_t(ppk.x & 0xffffu)) * s_sc[sc_idx0 + 0];
        wdst[1] = decode_e2m1_4(uint16_t(ppk.x >> 16)) * s_sc[sc_idx0 + 1];
        wdst[2] = decode_e2m1_4(uint16_t(ppk.y & 0xffffu)) * s_sc[sc_idx0 + 2];
        wdst[3] = decode_e2m1_4(uint16_t(ppk.y >> 16)) * s_sc[sc_idx0 + 3];
      } else {
        wdst[0] = half4(0.0h);
        wdst[1] = half4(0.0h);
        wdst[2] = half4(0.0h);
        wdst[3] = half4(0.0h);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const int k_next = k0 + 32;
      if (k_next < p.expert_hidden) {
        if (valid_x0) pm0 = *reinterpret_cast<device const uint4*>(mp0 + k_next);
        if (valid_x1) pm1 = *reinterpret_cast<device const uint4*>(mp1 + k_next);
        if (valid_sc) {
          sc_ptr += sc_step_u32;
          s_sc[tid] = ue8m0_u32_to_h4(*sc_ptr);
        }
        if (valid_w) {
          w_ptr += w_step_u2;
          ppk = *w_ptr;
        }
      }

      if (wm == 0 || t_len > 32) {
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
          simdgroup_half8x8 a0, a1, a2, a3;
          simdgroup_load(a0, &sm.ld.xs[wm * 32 + 0][kk], 40);
          simdgroup_load(a1, &sm.ld.xs[wm * 32 + 8][kk], 40);
          simdgroup_load(a2, &sm.ld.xs[wm * 32 + 16][kk], 40);
          simdgroup_load(a3, &sm.ld.xs[wm * 32 + 24][kk], 40);
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            simdgroup_half8x8 b;
            simdgroup_load(b, &sm.ld.ws[kk][wn * 32 + j * 8], 72);
            simdgroup_multiply_accumulate(acc[0][j], a0, b, acc[0][j]);
            simdgroup_multiply_accumulate(acc[1][j], a1, b, acc[1][j]);
            simdgroup_multiply_accumulate(acc[2][j], a2, b, acc[2][j]);
            simdgroup_multiply_accumulate(acc[3][j], a3, b, acc[3][j]);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int n_halves = (t_len > 32) ? 2 : 1;
    for (int half_m = 0; half_m < n_halves; ++half_m) {
      if (wm == half_m) {
        #pragma unroll
        for (int i = 0; i < 4; ++i)
          #pragma unroll
          for (int j = 0; j < 4; ++j) simdgroup_store(acc[i][j], &sm.out_c[i * 8][wn * 32 + j * 8], 64);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const int m_off = half_m * 32;
      const int rows_in_half = min(32, t_len - m_off);
      for (int idx = int(tid); idx < rows_in_half * 64; idx += 128) {
        const int r = idx >> 6;
        const int c = idx & 63;
        const int d = n_base + c;
        if (d < p.latent_dim) {
          const int row = m_off + r;
          partial[size_t(s_tk[row]) * size_t(p.latent_dim) + size_t(d)] = s_rw[row] * sm.out_c[r][c];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// Lean BM=32, BN=64, BK=32 simdgroup-matrix grouped column-major MXFP4 W2 (6 KB TG union -> higher occupancy).
// Reads w2_col_u8[e, k, n/2] coalesced along N (32B/k-row) and w2_col_scale_u8[e, g, n] once per TG (threads 0..15)
// into s_sc[16] with zero extra barriers, decoding into ws[32][64] (no transpose on simdgroup_load).
// Writes non-atomic weighted partials partial[tk * latent_dim + d] = rw * acc for deterministic finalize pass.
// Grid: (div_up(latent_dim, 64), tile_grid_y), TG: 128 (4 simdgroups, 2x2 warps, 16x32 each).
kernel void nemochonk_mxfp4_moe_w2_grouped_bm32_colmajor_k(device const uint16_t* mid [[buffer(0)]],
                                                           device const uint8_t* w2_col_u8 [[buffer(1)]],
                                                           device const uint8_t* w2_col_scale_u8 [[buffer(2)]],
                                                           device const float* top_w [[buffer(3)]],
                                                           device const int32_t* sorted_tk [[buffer(4)]],
                                                           device const int32_t* tile_expert [[buffer(5)]],
                                                           device const int32_t* tile_start [[buffer(6)]],
                                                           device const int32_t* tile_len [[buffer(7)]],
                                                           device const int32_t* d_total_tiles [[buffer(8)]],
                                                           device float* partial [[buffer(9)]],
                                                           constant Mxfp4GroupedW2ColP& p [[buffer(10)]],
                                                           uint tid [[thread_index_in_threadgroup]],
                                                           uint2 bid [[threadgroup_position_in_grid]]) {
  const int n_tiles = d_total_tiles[0];
  if (int(bid.y) >= n_tiles) return;

  threadgroup int32_t s_tk[32];
  threadgroup float s_rw[32];
  threadgroup half4 s_sc[16];
  threadgroup union {
    struct {
      half xs[32][40];
      half ws[32][72];
    } ld;
    float out_c[16][64];
  } sm;

  const int n_base = int(bid.x) * 64;
  const size_t k_grp = size_t(p.expert_hidden >> 5);
  const size_t col_row_u2 = size_t(p.latent_dim >> 4);
  const size_t w_step_u2 = size_t(32) * col_row_u2;
  const size_t sc_step_u32 = size_t(p.latent_dim >> 2);
  const int warp = int(tid >> 5);
  const int wm = warp >> 1;  // 0..1 (16 rows each -> 32)
  const int wn = warp & 1;   // 0..1 (32 cols each -> 64)

  const int xr = int(tid >> 2);       // 0..31
  const int xc = int(tid & 3u) * 8;   // 0, 8, 16, 24
  const int wk = int(tid >> 2);       // 0..31 (local k row)
  const int wchunk = int(tid & 3u);   // 0..3 (8 bytes = 16 n cols)
  const int wn_col = wchunk * 16;     // 0, 16, 32, 48
  const int d_load = n_base + wn_col;
  const bool valid_w = (d_load < p.latent_dim);
  const int d_sc = n_base + int(tid) * 4;
  const bool valid_sc = (int(tid) < 16) && (d_sc < p.latent_dim);
  const int sc_idx0 = wchunk * 4;
  threadgroup half4* xdst = reinterpret_cast<threadgroup half4*>(&sm.ld.xs[xr][xc]);
  threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(&sm.ld.ws[wk][wn_col]);

  for (int tile_id = int(bid.y); tile_id < n_tiles; tile_id += p.tile_grid_y) {
    const int32_t expert = tile_expert[tile_id];
    const int32_t t_start = tile_start[tile_id];
    const int32_t t_len = tile_len[tile_id];

    if (int(tid) < t_len) {
      const int32_t tk = sorted_tk[t_start + int(tid)];
      s_tk[tid] = tk;
      s_rw[tid] = top_w[tk];
    }
    device const uint32_t* sc_ptr =
        reinterpret_cast<device const uint32_t*>(w2_col_scale_u8) +
        size_t(expert) * k_grp * sc_step_u32 + size_t(valid_sc ? (d_sc >> 2) : 0);
    if (int(tid) < 16) {
      s_sc[tid] = (valid_sc && p.expert_hidden > 0) ? ue8m0_u32_to_h4(*sc_ptr) : half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool valid_x = (xr < t_len);
    device const uint16_t* mp = valid_x ? (mid + size_t(s_tk[xr]) * size_t(p.expert_hidden) + size_t(xc)) : nullptr;

    device const uint2* w_ptr =
        reinterpret_cast<device const uint2*>(w2_col_u8) +
        (size_t(expert) * size_t(p.expert_hidden) + size_t(wk)) * col_row_u2 + size_t(valid_w ? (d_load >> 4) : 0);

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
      #pragma unroll
      for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint4 pm = uint4(0u);
    uint2 ppk = uint2(0u);
    if (p.expert_hidden > 0) {
      if (valid_x) pm = *reinterpret_cast<device const uint4*>(mp);
      if (valid_w) ppk = *w_ptr;
    }

    for (int k0 = 0; k0 < p.expert_hidden; k0 += 32) {
      if (valid_x) {
        xdst[0] = bf16x4_to_h4(uint2(pm.x, pm.y));
        xdst[1] = bf16x4_to_h4(uint2(pm.z, pm.w));
      } else {
        xdst[0] = half4(0.0h);
        xdst[1] = half4(0.0h);
      }
      if (valid_w) {
        wdst[0] = decode_e2m1_4(uint16_t(ppk.x & 0xffffu)) * s_sc[sc_idx0 + 0];
        wdst[1] = decode_e2m1_4(uint16_t(ppk.x >> 16)) * s_sc[sc_idx0 + 1];
        wdst[2] = decode_e2m1_4(uint16_t(ppk.y & 0xffffu)) * s_sc[sc_idx0 + 2];
        wdst[3] = decode_e2m1_4(uint16_t(ppk.y >> 16)) * s_sc[sc_idx0 + 3];
      } else {
        wdst[0] = half4(0.0h);
        wdst[1] = half4(0.0h);
        wdst[2] = half4(0.0h);
        wdst[3] = half4(0.0h);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const int k_next = k0 + 32;
      if (k_next < p.expert_hidden) {
        if (valid_x) pm = *reinterpret_cast<device const uint4*>(mp + k_next);
        if (valid_sc) {
          sc_ptr += sc_step_u32;
          s_sc[tid] = ue8m0_u32_to_h4(*sc_ptr);
        }
        if (valid_w) {
          w_ptr += w_step_u2;
          ppk = *w_ptr;
        }
      }

      if (wm == 0 || t_len > 16) {
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
          simdgroup_half8x8 a0, a1;
          simdgroup_load(a0, &sm.ld.xs[wm * 16 + 0][kk], 40);
          simdgroup_load(a1, &sm.ld.xs[wm * 16 + 8][kk], 40);
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            simdgroup_half8x8 b;
            simdgroup_load(b, &sm.ld.ws[kk][wn * 32 + j * 8], 72);
            simdgroup_multiply_accumulate(acc[0][j], a0, b, acc[0][j]);
            simdgroup_multiply_accumulate(acc[1][j], a1, b, acc[1][j]);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int n_halves = (t_len > 16) ? 2 : 1;
    for (int half_m = 0; half_m < n_halves; ++half_m) {
      if (wm == half_m) {
        #pragma unroll
        for (int i = 0; i < 2; ++i)
          #pragma unroll
          for (int j = 0; j < 4; ++j) simdgroup_store(acc[i][j], &sm.out_c[i * 8][wn * 32 + j * 8], 64);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const int m_off = half_m * 16;
      const int rows_in_half = min(16, t_len - m_off);
      for (int idx = int(tid); idx < rows_in_half * 64; idx += 128) {
        const int r = idx >> 6;
        const int c = idx & 63;
        const int d = n_base + c;
        if (d < p.latent_dim) {
          const int row = m_off + r;
          partial[size_t(s_tk[row]) * size_t(p.latent_dim) + size_t(d)] = s_rw[row] * sm.out_c[r][c];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// BM=16, BN=64, BK=32 simdgroup-matrix grouped column-major MXFP4 W2 (100% warp utilization for t_len <= 16).
// 6 KB padded TG union (xs[16][40] + ws[32][72], or out_c[16][64]) + software K-step prefetch.
// Writes non-atomic weighted partials partial[tk * latent_dim + d] = rw * acc for deterministic finalize pass.
// Grid: (div_up(latent_dim, 64), tile_grid_y), TG: 128 (4 simdgroups, 1x4 warps, 16x16 each).
kernel void nemochonk_mxfp4_moe_w2_grouped_bm16_colmajor_k(device const uint16_t* mid [[buffer(0)]],
                                                           device const uint8_t* w2_col_u8 [[buffer(1)]],
                                                           device const uint8_t* w2_col_scale_u8 [[buffer(2)]],
                                                           device const float* top_w [[buffer(3)]],
                                                           device const int32_t* sorted_tk [[buffer(4)]],
                                                           device const int32_t* tile_expert [[buffer(5)]],
                                                           device const int32_t* tile_start [[buffer(6)]],
                                                           device const int32_t* tile_len [[buffer(7)]],
                                                           device const int32_t* d_total_tiles [[buffer(8)]],
                                                           device float* partial [[buffer(9)]],
                                                           constant Mxfp4GroupedW2ColP& p [[buffer(10)]],
                                                           uint tid [[thread_index_in_threadgroup]],
                                                           uint2 bid [[threadgroup_position_in_grid]]) {
  const int n_tiles = d_total_tiles[0];
  if (int(bid.y) >= n_tiles) return;

  threadgroup int32_t s_tk[16];
  threadgroup float s_rw[16];
  threadgroup half4 s_sc[16];
  threadgroup union {
    struct {
      half xs[16][40];
      half ws[32][72];
    } ld;
    float out_c[16][64];
  } sm;

  const int n_base = int(bid.x) * 64;
  const size_t k_grp = size_t(p.expert_hidden >> 5);
  const size_t col_row_u2 = size_t(p.latent_dim >> 4);
  const size_t w_step_u2 = size_t(32) * col_row_u2;
  const size_t sc_step_u32 = size_t(p.latent_dim >> 2);
  const int warp = int(tid >> 5);  // 0..3 (1x4 warps, 16x16 each -> 16x64)

  const int xr = int(tid >> 2);       // 0..31; threads 0..63 cover rows 0..15
  const int xc = int(tid & 3u) * 8;   // 0, 8, 16, 24
  const bool in_x = (xr < 16);
  const int wk = int(tid >> 2);       // 0..31 (local k row)
  const int wchunk = int(tid & 3u);   // 0..3 (8 bytes = 16 n cols)
  const int wn_col = wchunk * 16;     // 0, 16, 32, 48
  const int d_load = n_base + wn_col;
  const bool valid_w = (d_load < p.latent_dim);
  const int d_sc = n_base + int(tid) * 4;
  const bool valid_sc = (int(tid) < 16) && (d_sc < p.latent_dim);
  const int sc_idx0 = wchunk * 4;
  threadgroup half4* xdst = in_x ? reinterpret_cast<threadgroup half4*>(&sm.ld.xs[xr][xc]) : nullptr;
  threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(&sm.ld.ws[wk][wn_col]);

  for (int tile_id = int(bid.y); tile_id < n_tiles; tile_id += p.tile_grid_y) {
    const int32_t expert = tile_expert[tile_id];
    const int32_t t_start = tile_start[tile_id];
    const int32_t t_len = tile_len[tile_id];

    if (int(tid) < t_len) {
      const int32_t tk = sorted_tk[t_start + int(tid)];
      s_tk[tid] = tk;
      s_rw[tid] = top_w[tk];
    }
    device const uint32_t* sc_ptr =
        reinterpret_cast<device const uint32_t*>(w2_col_scale_u8) +
        size_t(expert) * k_grp * sc_step_u32 + size_t(valid_sc ? (d_sc >> 2) : 0);
    if (int(tid) < 16) {
      s_sc[tid] = (valid_sc && p.expert_hidden > 0) ? ue8m0_u32_to_h4(*sc_ptr) : half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool valid_x = (xr < t_len);
    device const uint16_t* mp = valid_x ? (mid + size_t(s_tk[xr]) * size_t(p.expert_hidden) + size_t(xc)) : nullptr;

    device const uint2* w_ptr =
        reinterpret_cast<device const uint2*>(w2_col_u8) +
        (size_t(expert) * size_t(p.expert_hidden) + size_t(wk)) * col_row_u2 + size_t(valid_w ? (d_load >> 4) : 0);

    simdgroup_float8x8 acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
      #pragma unroll
      for (int j = 0; j < 2; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint4 pm = uint4(0u);
    uint2 ppk = uint2(0u);
    if (p.expert_hidden > 0) {
      if (valid_x) pm = *reinterpret_cast<device const uint4*>(mp);
      if (valid_w) ppk = *w_ptr;
    }

    for (int k0 = 0; k0 < p.expert_hidden; k0 += 32) {
      if (in_x) {
        if (valid_x) {
          xdst[0] = bf16x4_to_h4(uint2(pm.x, pm.y));
          xdst[1] = bf16x4_to_h4(uint2(pm.z, pm.w));
        } else {
          xdst[0] = half4(0.0h);
          xdst[1] = half4(0.0h);
        }
      }
      if (valid_w) {
        wdst[0] = decode_e2m1_4(uint16_t(ppk.x & 0xffffu)) * s_sc[sc_idx0 + 0];
        wdst[1] = decode_e2m1_4(uint16_t(ppk.x >> 16)) * s_sc[sc_idx0 + 1];
        wdst[2] = decode_e2m1_4(uint16_t(ppk.y & 0xffffu)) * s_sc[sc_idx0 + 2];
        wdst[3] = decode_e2m1_4(uint16_t(ppk.y >> 16)) * s_sc[sc_idx0 + 3];
      } else {
        wdst[0] = half4(0.0h);
        wdst[1] = half4(0.0h);
        wdst[2] = half4(0.0h);
        wdst[3] = half4(0.0h);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const int k_next = k0 + 32;
      if (k_next < p.expert_hidden) {
        if (valid_x) pm = *reinterpret_cast<device const uint4*>(mp + k_next);
        if (valid_sc) {
          sc_ptr += sc_step_u32;
          s_sc[tid] = ue8m0_u32_to_h4(*sc_ptr);
        }
        if (valid_w) {
          w_ptr += w_step_u2;
          ppk = *w_ptr;
        }
      }

      #pragma unroll
      for (int kk = 0; kk < 32; kk += 8) {
        simdgroup_half8x8 a0, a1;
        simdgroup_load(a0, &sm.ld.xs[0][kk], 40);
        simdgroup_load(a1, &sm.ld.xs[8][kk], 40);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
          simdgroup_half8x8 b;
          simdgroup_load(b, &sm.ld.ws[kk][warp * 16 + j * 8], 72);
          simdgroup_multiply_accumulate(acc[0][j], a0, b, acc[0][j]);
          simdgroup_multiply_accumulate(acc[1][j], a1, b, acc[1][j]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i)
      #pragma unroll
      for (int j = 0; j < 2; ++j) simdgroup_store(acc[i][j], &sm.out_c[i * 8][warp * 16 + j * 8], 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = int(tid); idx < t_len * 64; idx += 128) {
      const int r = idx >> 6;
      const int c = idx & 63;
      const int d = n_base + c;
      if (d < p.latent_dim) {
        partial[size_t(s_tk[r]) * size_t(p.latent_dim) + size_t(d)] = s_rw[r] * sm.out_c[r][c];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Atomic fallback BM=64, BN=64, BK=32 grouped column-major MXFP4 W2 (when partial > 16 MiB or allocation fails).
// Grid: (div_up(latent_dim, 64), tile_grid_y), TG: 128.
kernel void nemochonk_mxfp4_moe_w2_grouped_atomic_colmajor_k(device const uint16_t* mid [[buffer(0)]],
                                                             device const uint8_t* w2_col_u8 [[buffer(1)]],
                                                             device const uint8_t* w2_col_scale_u8 [[buffer(2)]],
                                                             device const float* top_w [[buffer(3)]],
                                                             device const int32_t* sorted_tk [[buffer(4)]],
                                                             device const int32_t* tile_expert [[buffer(5)]],
                                                             device const int32_t* tile_start [[buffer(6)]],
                                                             device const int32_t* tile_len [[buffer(7)]],
                                                             device const int32_t* d_total_tiles [[buffer(8)]],
                                                             device atomic_float* out_f32 [[buffer(9)]],
                                                             constant Mxfp4GroupedW2ColP& p [[buffer(10)]],
                                                             uint tid [[thread_index_in_threadgroup]],
                                                             uint2 bid [[threadgroup_position_in_grid]]) {
  const int n_tiles = d_total_tiles[0];
  if (int(bid.y) >= n_tiles) return;

  threadgroup int32_t s_tk[64];
  threadgroup int32_t s_tok[64];
  threadgroup float s_rw[64];
  threadgroup half4 s_sc[16];
  threadgroup union {
    struct {
      half xs[64][40];
      half ws[32][72];
    } ld;
    float out_c[32][64];
  } sm;

  const int n_base = int(bid.x) * 64;
  const size_t k_grp = size_t(p.expert_hidden >> 5);
  const size_t col_row_u2 = size_t(p.latent_dim >> 4);
  const size_t w_step_u2 = size_t(32) * col_row_u2;
  const size_t sc_step_u32 = size_t(p.latent_dim >> 2);
  const int warp = int(tid >> 5);
  const int wm = warp >> 1;  // 0..1 (32 rows each -> 64)
  const int wn = warp & 1;   // 0..1 (32 cols each -> 64)

  const int xr0 = int(tid >> 2);      // 0..31
  const int xc = int(tid & 3u) * 8;   // 0, 8, 16, 24
  const int wk = int(tid >> 2);       // 0..31 (local k row)
  const int wchunk = int(tid & 3u);   // 0..3 (8 bytes = 16 n cols)
  const int wn_col = wchunk * 16;     // 0, 16, 32, 48
  const int d_load = n_base + wn_col;
  const bool valid_w = (d_load < p.latent_dim);
  const int d_sc = n_base + int(tid) * 4;
  const bool valid_sc = (int(tid) < 16) && (d_sc < p.latent_dim);
  const int sc_idx0 = wchunk * 4;
  threadgroup half4* xdst0 = reinterpret_cast<threadgroup half4*>(&sm.ld.xs[xr0][xc]);
  threadgroup half4* xdst1 = reinterpret_cast<threadgroup half4*>(&sm.ld.xs[xr0 + 32][xc]);
  threadgroup half4* wdst = reinterpret_cast<threadgroup half4*>(&sm.ld.ws[wk][wn_col]);

  for (int tile_id = int(bid.y); tile_id < n_tiles; tile_id += p.tile_grid_y) {
    const int32_t expert = tile_expert[tile_id];
    const int32_t t_start = tile_start[tile_id];
    const int32_t t_len = tile_len[tile_id];

    if (int(tid) < t_len) {
      const int32_t tk = sorted_tk[t_start + int(tid)];
      s_tk[tid] = tk;
      s_tok[tid] = tk / p.topk;
      s_rw[tid] = top_w[tk];
    }
    device const uint32_t* sc_ptr =
        reinterpret_cast<device const uint32_t*>(w2_col_scale_u8) +
        size_t(expert) * k_grp * sc_step_u32 + size_t(valid_sc ? (d_sc >> 2) : 0);
    if (int(tid) < 16) {
      s_sc[tid] = (valid_sc && p.expert_hidden > 0) ? ue8m0_u32_to_h4(*sc_ptr) : half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool valid_x0 = (xr0 < t_len);
    const bool valid_x1 = (xr0 + 32 < t_len);
    device const uint16_t* mp0 = valid_x0 ? (mid + size_t(s_tk[xr0]) * size_t(p.expert_hidden) + size_t(xc)) : nullptr;
    device const uint16_t* mp1 =
        valid_x1 ? (mid + size_t(s_tk[xr0 + 32]) * size_t(p.expert_hidden) + size_t(xc)) : nullptr;

    device const uint2* w_ptr =
        reinterpret_cast<device const uint2*>(w2_col_u8) +
        (size_t(expert) * size_t(p.expert_hidden) + size_t(wk)) * col_row_u2 + size_t(valid_w ? (d_load >> 4) : 0);

    simdgroup_float8x8 acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
      #pragma unroll
      for (int j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint4 pm0 = uint4(0u), pm1 = uint4(0u);
    uint2 ppk = uint2(0u);
    if (p.expert_hidden > 0) {
      if (valid_x0) pm0 = *reinterpret_cast<device const uint4*>(mp0);
      if (valid_x1) pm1 = *reinterpret_cast<device const uint4*>(mp1);
      if (valid_w) ppk = *w_ptr;
    }

    for (int k0 = 0; k0 < p.expert_hidden; k0 += 32) {
      if (valid_x0) {
        xdst0[0] = bf16x4_to_h4(uint2(pm0.x, pm0.y));
        xdst0[1] = bf16x4_to_h4(uint2(pm0.z, pm0.w));
      } else {
        xdst0[0] = half4(0.0h);
        xdst0[1] = half4(0.0h);
      }
      if (valid_x1) {
        xdst1[0] = bf16x4_to_h4(uint2(pm1.x, pm1.y));
        xdst1[1] = bf16x4_to_h4(uint2(pm1.z, pm1.w));
      } else {
        xdst1[0] = half4(0.0h);
        xdst1[1] = half4(0.0h);
      }
      if (valid_w) {
        wdst[0] = decode_e2m1_4(uint16_t(ppk.x & 0xffffu)) * s_sc[sc_idx0 + 0];
        wdst[1] = decode_e2m1_4(uint16_t(ppk.x >> 16)) * s_sc[sc_idx0 + 1];
        wdst[2] = decode_e2m1_4(uint16_t(ppk.y & 0xffffu)) * s_sc[sc_idx0 + 2];
        wdst[3] = decode_e2m1_4(uint16_t(ppk.y >> 16)) * s_sc[sc_idx0 + 3];
      } else {
        wdst[0] = half4(0.0h);
        wdst[1] = half4(0.0h);
        wdst[2] = half4(0.0h);
        wdst[3] = half4(0.0h);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const int k_next = k0 + 32;
      if (k_next < p.expert_hidden) {
        if (valid_x0) pm0 = *reinterpret_cast<device const uint4*>(mp0 + k_next);
        if (valid_x1) pm1 = *reinterpret_cast<device const uint4*>(mp1 + k_next);
        if (valid_sc) {
          sc_ptr += sc_step_u32;
          s_sc[tid] = ue8m0_u32_to_h4(*sc_ptr);
        }
        if (valid_w) {
          w_ptr += w_step_u2;
          ppk = *w_ptr;
        }
      }

      if (wm == 0 || t_len > 32) {
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
          simdgroup_half8x8 a0, a1, a2, a3;
          simdgroup_load(a0, &sm.ld.xs[wm * 32 + 0][kk], 40);
          simdgroup_load(a1, &sm.ld.xs[wm * 32 + 8][kk], 40);
          simdgroup_load(a2, &sm.ld.xs[wm * 32 + 16][kk], 40);
          simdgroup_load(a3, &sm.ld.xs[wm * 32 + 24][kk], 40);
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            simdgroup_half8x8 b;
            simdgroup_load(b, &sm.ld.ws[kk][wn * 32 + j * 8], 72);
            simdgroup_multiply_accumulate(acc[0][j], a0, b, acc[0][j]);
            simdgroup_multiply_accumulate(acc[1][j], a1, b, acc[1][j]);
            simdgroup_multiply_accumulate(acc[2][j], a2, b, acc[2][j]);
            simdgroup_multiply_accumulate(acc[3][j], a3, b, acc[3][j]);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int n_halves = (t_len > 32) ? 2 : 1;
    for (int half_m = 0; half_m < n_halves; ++half_m) {
      if (wm == half_m) {
        #pragma unroll
        for (int i = 0; i < 4; ++i)
          #pragma unroll
          for (int j = 0; j < 4; ++j) simdgroup_store(acc[i][j], &sm.out_c[i * 8][wn * 32 + j * 8], 64);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const int m_off = half_m * 32;
      const int rows_in_half = min(32, t_len - m_off);
      for (int idx = int(tid); idx < rows_in_half * 64; idx += 128) {
        const int r = idx >> 6;
        const int c = idx & 63;
        const int d = n_base + c;
        if (d < p.latent_dim) {
          const int row = m_off + r;
          const float v = s_rw[row] * sm.out_c[r][c];
          if (v != 0.0f) {
            atomic_fetch_add_explicit(&out_f32[size_t(s_tok[row]) * size_t(p.latent_dim) + size_t(d)], v,
                                      memory_order_relaxed);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

struct F32ToBf16RmsP {
  int32_t ldo;
  int32_t tokens;
  int32_t latent_dim;
  float rms_eps;
};

// FP32 -> BF16 conversion with self-zeroing of src (used when rms_norm_w == nullptr after grouped W2).
// Grid: (div_up(latent_dim, 256), tokens), TG: 256.
kernel void nemochonk_f32_to_bf16_k(device float* src [[buffer(0)]],
                                    device uint16_t* dst [[buffer(1)]],
                                    constant F32ToBf16RmsP& p [[buffer(2)]],
                                    uint2 gid [[thread_position_in_grid]]) {
  const int d = int(gid.x);
  const int t = int(gid.y);
  if (d >= p.latent_dim || t >= p.tokens) return;
  const size_t sidx = size_t(t) * size_t(p.latent_dim) + size_t(d);
  const float v = src[sidx];
  src[sidx] = 0.0f;
  dst[size_t(t) * size_t(p.ldo) + size_t(d)] = f32_to_bf16(v);
}

// Fused FP32 -> BF16 + RMSNorm + self-zeroing of src (1 TG per token, 256 threads).
// Grid: (tokens, 1), TG: 256.
kernel void nemochonk_f32_to_bf16_rmsnorm_k(device float* src [[buffer(0)]],
                                            device const uint16_t* rms_norm_w [[buffer(1)]],
                                            device uint16_t* dst [[buffer(2)]],
                                            constant F32ToBf16RmsP& p [[buffer(3)]],
                                            uint tid [[thread_index_in_threadgroup]],
                                            uint bid [[threadgroup_position_in_grid]]) {
  const int t = int(bid);
  if (t >= p.tokens) return;
  const uint lane = tid & 31u;
  const uint warp = tid >> 5;
  device float* s_row = src + size_t(t) * size_t(p.latent_dim);
  device uint16_t* o_row = dst + size_t(t) * size_t(p.ldo);
  threadgroup float red[8];

  if (p.latent_dim <= 4096) {
    float vals[16];
    int cnt = 0;
    float ss = 0.0f;
    for (int d = int(tid); d < p.latent_dim; d += 256) {
      const float v = s_row[d];
      s_row[d] = 0.0f;
      const float xb = bf16_to_f32(f32_to_bf16(v));
      vals[cnt++] = xb;
      ss = fma(xb, xb, ss);
    }
    const float total = block_sum_256(ss, lane, warp, red);
    const float inv = rsqrt(total / float(p.latent_dim) + p.rms_eps);
    int idx = 0;
    for (int d = int(tid); d < p.latent_dim; d += 256) {
      o_row[d] = f32_to_bf16(vals[idx++] * inv * bf16_to_f32(rms_norm_w[d]));
    }
    return;
  }

  float ss = 0.0f;
  for (int d = int(tid); d < p.latent_dim; d += 256) {
    const float xb = bf16_to_f32(f32_to_bf16(s_row[d]));
    ss = fma(xb, xb, ss);
  }
  const float total = block_sum_256(ss, lane, warp, red);
  const float inv = rsqrt(total / float(p.latent_dim) + p.rms_eps);
  for (int d = int(tid); d < p.latent_dim; d += 256) {
    const float v = s_row[d];
    s_row[d] = 0.0f;
    const float xb = bf16_to_f32(f32_to_bf16(v));
    o_row[d] = f32_to_bf16(xb * inv * bf16_to_f32(rms_norm_w[d]));
  }
}

struct Q8_0LinearP {
  int32_t ldx;
  int32_t ldo;
  int32_t tokens;
  int32_t out_rows;
  int32_t in_dim;
  int32_t x_aligned16;
};

inline uint4 load_bf16x8_u4(device const uint16_t* ptr, bool aligned16) {
  if (aligned16) return *reinterpret_cast<device const uint4*>(ptr);
  const packed_ushort4 a = *reinterpret_cast<device const packed_ushort4*>(ptr);
  const packed_ushort4 b = *reinterpret_cast<device const packed_ushort4*>(ptr + 4);
  return uint4(uint32_t(a.x) | (uint32_t(a.y) << 16), uint32_t(a.z) | (uint32_t(a.w) << 16),
               uint32_t(b.x) | (uint32_t(b.y) << 16), uint32_t(b.z) | (uint32_t(b.w) << 16));
}

// Specialized 1-token Q8_0 linear -> FP32 logits: 2 rows per SIMD group (halved reg/stream pressure), 2-byte-aligned 8-byte loads.
// Grid: (div_up(out_rows, 8), 1), TG: 128 (4 SIMD groups x 2 rows = 8 output rows per TG).
kernel void nemochonk_q8_0_linear_f32_t1_k(device const uint16_t* x [[buffer(0)]],
                                           device const uint8_t* w_q8_0 [[buffer(1)]],
                                           device float* out [[buffer(2)]],
                                           constant Q8_0LinearP& p [[buffer(3)]],
                                           uint tid [[thread_index_in_threadgroup]],
                                           uint bid [[threadgroup_position_in_grid]]) {
  const uint warp = tid >> 5;
  const uint lane = tid & 31u;
  const int row0 = int(bid) * 8 + int(warp) * 2;
  if (row0 >= p.out_rows) return;
  const int row1 = row0 + 1;
  const bool has_r1 = (row1 < p.out_rows);

  const int n_blocks = p.in_dim >> 5;
  const size_t row_bytes = size_t(n_blocks) * 34u;
  const int blk_lane = int(lane >> 2);  // 0..7 (8 blocks in flight per SIMD group)
  const int sub = int(lane & 3u);       // 0..3 (4 lanes share 1 Q8_0 block -> 8 int8s/lane)

  device const uint8_t* w_row0 = w_q8_0 + size_t(row0) * row_bytes;
  device const uint8_t* w_row1 = has_r1 ? (w_row0 + row_bytes) : w_row0;

  const bool x_al16 = (p.x_aligned16 != 0);
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (int b = blk_lane; b < n_blocks; b += 8) {
    const uint4 xv = load_bf16x8_u4(x + (b << 5) + sub * 8, x_al16);
    const half4 x0 = bf16x4_to_h4(uint2(xv.x, xv.y));
    const half4 x1 = bf16x4_to_h4(uint2(xv.z, xv.w));
    const size_t blk_off = size_t(b) * 34u;
    {
      device const uint8_t* blk = w_row0 + blk_off;
      const half sc = *reinterpret_cast<device const half*>(blk);
      const packed_ushort4 u = *reinterpret_cast<device const packed_ushort4*>(blk + 2 + sub * 8);
      const char4 q0 = as_type<char4>(ushort2(u.x, u.y));
      const char4 q1 = as_type<char4>(ushort2(u.z, u.w));
      const float bsum = float(dot(half4(q0), x0)) + float(dot(half4(q1), x1));
      acc0 = fma(bsum, float(sc), acc0);
    }
    if (has_r1) {
      device const uint8_t* blk = w_row1 + blk_off;
      const half sc = *reinterpret_cast<device const half*>(blk);
      const packed_ushort4 u = *reinterpret_cast<device const packed_ushort4*>(blk + 2 + sub * 8);
      const char4 q0 = as_type<char4>(ushort2(u.x, u.y));
      const char4 q1 = as_type<char4>(ushort2(u.z, u.w));
      const float bsum = float(dot(half4(q0), x0)) + float(dot(half4(q1), x1));
      acc1 = fma(bsum, float(sc), acc1);
    }
  }
  acc0 = simd_sum(acc0);
  if (lane == 0u) out[size_t(row0)] = acc0;
  if (has_r1) {
    acc1 = simd_sum(acc1);
    if (lane == 0u) out[size_t(row1)] = acc1;
  }
}

// BM=8 token-tiled, zero-SRAM, coalesced Q8_0 linear -> FP32 logits.
// 2 rows per SIMD group + 16-byte uint4 x loads (4x fewer x loads, 2x x reuse per SIMD).
// Grid: (div_up(out_rows, 8), div_up(tokens, 8)), TG: 128 (4 SIMD groups x 2 rows = 8 output rows per TG).
kernel void nemochonk_q8_0_linear_f32_t8_k(device const uint16_t* x [[buffer(0)]],
                                           device const uint8_t* w_q8_0 [[buffer(1)]],
                                           device float* out [[buffer(2)]],
                                           constant Q8_0LinearP& p [[buffer(3)]],
                                           uint tid [[thread_index_in_threadgroup]],
                                           uint2 bid [[threadgroup_position_in_grid]]) {
  const int t0 = int(bid.y) * 8;
  const uint warp = tid >> 5;
  const uint lane = tid & 31u;
  const int row0 = int(bid.x) * 8 + int(warp) * 2;
  if (t0 >= p.tokens || row0 >= p.out_rows) return;
  const int row1 = row0 + 1;
  const bool has_r1 = (row1 < p.out_rows);

  const int nt = min(8, p.tokens - t0);
  const int n_blocks = p.in_dim >> 5;
  const size_t row_bytes = size_t(n_blocks) * 34u;
  const int blk_lane = int(lane >> 2);  // 0..7 (8 blocks in flight per SIMD group)
  const int sub = int(lane & 3u);       // 0..3 (4 lanes share 1 Q8_0 block -> 8 int8s/lane)
  device const uint8_t* w_row0 = w_q8_0 + size_t(row0) * row_bytes;
  device const uint8_t* w_row1 = has_r1 ? (w_row0 + row_bytes) : w_row0;
  device const uint16_t* x_base = x + size_t(t0) * size_t(p.ldx);
  const bool x_al16 = (p.x_aligned16 != 0);

  float acc0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  if (nt == 8) {
    for (int b = blk_lane; b < n_blocks; b += 8) {
      const size_t blk_off = size_t(b) * 34u;
      device const uint8_t* blk0 = w_row0 + blk_off;
      const float sc0 = float(*reinterpret_cast<device const half*>(blk0));
      const packed_ushort4 u0 = *reinterpret_cast<device const packed_ushort4*>(blk0 + 2 + sub * 8);
      const half4 w0_0 = half4(as_type<char4>(ushort2(u0.x, u0.y)));
      const half4 w0_1 = half4(as_type<char4>(ushort2(u0.z, u0.w)));
      float sc1 = 0.0f;
      half4 w1_0 = half4(0.0h);
      half4 w1_1 = half4(0.0h);
      if (has_r1) {
        device const uint8_t* blk1 = w_row1 + blk_off;
        sc1 = float(*reinterpret_cast<device const half*>(blk1));
        const packed_ushort4 u1 = *reinterpret_cast<device const packed_ushort4*>(blk1 + 2 + sub * 8);
        w1_0 = half4(as_type<char4>(ushort2(u1.x, u1.y)));
        w1_1 = half4(as_type<char4>(ushort2(u1.z, u1.w)));
      }
      device const uint16_t* xp = x_base + size_t((b << 5) + sub * 8);
      #pragma unroll
      for (int c = 0; c < 8; ++c) {
        const uint4 xv = load_bf16x8_u4(xp, x_al16);
        const half4 x0 = bf16x4_to_h4(uint2(xv.x, xv.y));
        const half4 x1 = bf16x4_to_h4(uint2(xv.z, xv.w));
        acc0[c] = fma(float(dot(w0_0, x0)) + float(dot(w0_1, x1)), sc0, acc0[c]);
        if (has_r1) {
          acc1[c] = fma(float(dot(w1_0, x0)) + float(dot(w1_1, x1)), sc1, acc1[c]);
        }
        xp += size_t(p.ldx);
      }
    }
  } else {
    for (int b = blk_lane; b < n_blocks; b += 8) {
      const size_t blk_off = size_t(b) * 34u;
      device const uint8_t* blk0 = w_row0 + blk_off;
      const float sc0 = float(*reinterpret_cast<device const half*>(blk0));
      const packed_ushort4 u0 = *reinterpret_cast<device const packed_ushort4*>(blk0 + 2 + sub * 8);
      const half4 w0_0 = half4(as_type<char4>(ushort2(u0.x, u0.y)));
      const half4 w0_1 = half4(as_type<char4>(ushort2(u0.z, u0.w)));
      float sc1 = 0.0f;
      half4 w1_0 = half4(0.0h);
      half4 w1_1 = half4(0.0h);
      if (has_r1) {
        device const uint8_t* blk1 = w_row1 + blk_off;
        sc1 = float(*reinterpret_cast<device const half*>(blk1));
        const packed_ushort4 u1 = *reinterpret_cast<device const packed_ushort4*>(blk1 + 2 + sub * 8);
        w1_0 = half4(as_type<char4>(ushort2(u1.x, u1.y)));
        w1_1 = half4(as_type<char4>(ushort2(u1.z, u1.w)));
      }
      device const uint16_t* xp = x_base + size_t((b << 5) + sub * 8);
      for (int c = 0; c < nt; ++c) {
        const uint4 xv = load_bf16x8_u4(xp, x_al16);
        const half4 x0 = bf16x4_to_h4(uint2(xv.x, xv.y));
        const half4 x1 = bf16x4_to_h4(uint2(xv.z, xv.w));
        acc0[c] = fma(float(dot(w0_0, x0)) + float(dot(w0_1, x1)), sc0, acc0[c]);
        if (has_r1) {
          acc1[c] = fma(float(dot(w1_0, x0)) + float(dot(w1_1, x1)), sc1, acc1[c]);
        }
        xp += size_t(p.ldx);
      }
    }
  }
  for (int c = 0; c < nt; ++c) {
    const float sum0 = simd_sum(acc0[c]);
    if (lane == 0u) out[size_t(t0 + c) * size_t(p.ldo) + size_t(row0)] = sum0;
    if (has_r1) {
      const float sum1 = simd_sum(acc1[c]);
      if (lane == 0u) out[size_t(t0 + c) * size_t(p.ldo) + size_t(row1)] = sum1;
    }
  }
}

// BM=4 token-tiled, zero-SRAM, coalesced Q8_0 linear -> FP32 logits.
// 2 rows per SIMD group + 16-byte uint4 x loads (4x fewer x loads, 2x x reuse per SIMD).
// Grid: (div_up(out_rows, 8), div_up(tokens, 4)), TG: 128 (4 SIMD groups x 2 rows = 8 output rows per TG).
kernel void nemochonk_q8_0_linear_f32_k(device const uint16_t* x [[buffer(0)]],
                                        device const uint8_t* w_q8_0 [[buffer(1)]],
                                        device float* out [[buffer(2)]],
                                        constant Q8_0LinearP& p [[buffer(3)]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint2 bid [[threadgroup_position_in_grid]]) {
  const int t0 = int(bid.y) * 4;
  const uint warp = tid >> 5;
  const uint lane = tid & 31u;
  const int row0 = int(bid.x) * 8 + int(warp) * 2;
  if (t0 >= p.tokens || row0 >= p.out_rows) return;
  const int row1 = row0 + 1;
  const bool has_r1 = (row1 < p.out_rows);

  const int nt = min(4, p.tokens - t0);
  const int n_blocks = p.in_dim >> 5;
  const size_t row_bytes = size_t(n_blocks) * 34u;
  const int blk_lane = int(lane >> 2);  // 0..7 (8 blocks in flight per SIMD group)
  const int sub = int(lane & 3u);       // 0..3 (4 lanes share 1 Q8_0 block -> 8 int8s/lane)
  device const uint8_t* w_row0 = w_q8_0 + size_t(row0) * row_bytes;
  device const uint8_t* w_row1 = has_r1 ? (w_row0 + row_bytes) : w_row0;
  device const uint16_t* x_base = x + size_t(t0) * size_t(p.ldx);
  const bool x_al16 = (p.x_aligned16 != 0);

  float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  if (nt == 4) {
    for (int b = blk_lane; b < n_blocks; b += 8) {
      const size_t blk_off = size_t(b) * 34u;
      device const uint8_t* blk0 = w_row0 + blk_off;
      const float sc0 = float(*reinterpret_cast<device const half*>(blk0));
      const packed_ushort4 u0 = *reinterpret_cast<device const packed_ushort4*>(blk0 + 2 + sub * 8);
      const half4 w0_0 = half4(as_type<char4>(ushort2(u0.x, u0.y)));
      const half4 w0_1 = half4(as_type<char4>(ushort2(u0.z, u0.w)));
      float sc1 = 0.0f;
      half4 w1_0 = half4(0.0h);
      half4 w1_1 = half4(0.0h);
      if (has_r1) {
        device const uint8_t* blk1 = w_row1 + blk_off;
        sc1 = float(*reinterpret_cast<device const half*>(blk1));
        const packed_ushort4 u1 = *reinterpret_cast<device const packed_ushort4*>(blk1 + 2 + sub * 8);
        w1_0 = half4(as_type<char4>(ushort2(u1.x, u1.y)));
        w1_1 = half4(as_type<char4>(ushort2(u1.z, u1.w)));
      }
      device const uint16_t* xp = x_base + size_t((b << 5) + sub * 8);
      #pragma unroll
      for (int c = 0; c < 4; ++c) {
        const uint4 xv = load_bf16x8_u4(xp, x_al16);
        const half4 x0 = bf16x4_to_h4(uint2(xv.x, xv.y));
        const half4 x1 = bf16x4_to_h4(uint2(xv.z, xv.w));
        acc0[c] = fma(float(dot(w0_0, x0)) + float(dot(w0_1, x1)), sc0, acc0[c]);
        if (has_r1) {
          acc1[c] = fma(float(dot(w1_0, x0)) + float(dot(w1_1, x1)), sc1, acc1[c]);
        }
        xp += size_t(p.ldx);
      }
    }
  } else {
    for (int b = blk_lane; b < n_blocks; b += 8) {
      const size_t blk_off = size_t(b) * 34u;
      device const uint8_t* blk0 = w_row0 + blk_off;
      const float sc0 = float(*reinterpret_cast<device const half*>(blk0));
      const packed_ushort4 u0 = *reinterpret_cast<device const packed_ushort4*>(blk0 + 2 + sub * 8);
      const half4 w0_0 = half4(as_type<char4>(ushort2(u0.x, u0.y)));
      const half4 w0_1 = half4(as_type<char4>(ushort2(u0.z, u0.w)));
      float sc1 = 0.0f;
      half4 w1_0 = half4(0.0h);
      half4 w1_1 = half4(0.0h);
      if (has_r1) {
        device const uint8_t* blk1 = w_row1 + blk_off;
        sc1 = float(*reinterpret_cast<device const half*>(blk1));
        const packed_ushort4 u1 = *reinterpret_cast<device const packed_ushort4*>(blk1 + 2 + sub * 8);
        w1_0 = half4(as_type<char4>(ushort2(u1.x, u1.y)));
        w1_1 = half4(as_type<char4>(ushort2(u1.z, u1.w)));
      }
      device const uint16_t* xp = x_base + size_t((b << 5) + sub * 8);
      for (int c = 0; c < nt; ++c) {
        const uint4 xv = load_bf16x8_u4(xp, x_al16);
        const half4 x0 = bf16x4_to_h4(uint2(xv.x, xv.y));
        const half4 x1 = bf16x4_to_h4(uint2(xv.z, xv.w));
        acc0[c] = fma(float(dot(w0_0, x0)) + float(dot(w0_1, x1)), sc0, acc0[c]);
        if (has_r1) {
          acc1[c] = fma(float(dot(w1_0, x0)) + float(dot(w1_1, x1)), sc1, acc1[c]);
        }
        xp += size_t(p.ldx);
      }
    }
  }
  for (int c = 0; c < nt; ++c) {
    const float sum0 = simd_sum(acc0[c]);
    if (lane == 0u) out[size_t(t0 + c) * size_t(p.ldo) + size_t(row0)] = sum0;
    if (has_r1) {
      const float sum1 = simd_sum(acc1[c]);
      if (lane == 0u) out[size_t(t0 + c) * size_t(p.ldo) + size_t(row1)] = sum1;
    }
  }
}

// 16-byte-aligned split Q8_0 linear -> FP32 logits (1 token):
// w_codes is int8_t[out_rows, in_dim] (16B aligned uint4 loads), w_scales is half[out_rows, in_dim/32].
// 2 lanes per 32-weight Q8_0 block (16 blocks = 512 B contiguous uint4 loads per SIMD), 2 rows per SIMD group.
// Grid: (div_up(out_rows, 8), 1), TG: 128 (4 SIMD groups x 2 rows = 8 output rows per TG).
kernel void nemochonk_q8_0_split_linear_f32_t1_k(device const uint16_t* x [[buffer(0)]],
                                                 device const uint4* w_codes [[buffer(1)]],
                                                 device const half* w_scales [[buffer(2)]],
                                                 device float* out [[buffer(3)]],
                                                 constant Q8_0LinearP& p [[buffer(4)]],
                                                 uint tid [[thread_index_in_threadgroup]],
                                                 uint bid [[threadgroup_position_in_grid]]) {
  const uint warp = tid >> 5;
  const uint lane = tid & 31u;
  const int row0 = int(bid) * 8 + int(warp) * 2;
  if (row0 >= p.out_rows) return;
  const int row1 = row0 + 1;
  const bool has_r1 = (row1 < p.out_rows);

  const int n_blocks = p.in_dim >> 5;
  const size_t row_u4 = size_t(n_blocks) * 2u;
  const int blk_lane = int(lane >> 1);  // 0..15 (16 blocks in flight per SIMD group)
  const int half_blk = int(lane & 1u);  // 0..1 (16 int8s = 1 uint4 per lane)

  device const uint4* w_row0 = w_codes + size_t(row0) * row_u4;
  device const uint4* w_row1 = has_r1 ? (w_row0 + row_u4) : w_row0;
  device const half* sc_row0 = w_scales + size_t(row0) * size_t(n_blocks);
  device const half* sc_row1 = has_r1 ? (sc_row0 + size_t(n_blocks)) : sc_row0;

  const bool x_al16 = (p.x_aligned16 != 0);
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (int b = blk_lane; b < n_blocks; b += 16) {
    device const uint16_t* xp = x + size_t((b << 5) + (half_blk << 4));
    const uint4 xv0 = load_bf16x8_u4(xp, x_al16);
    const uint4 xv1 = load_bf16x8_u4(xp + 8, x_al16);
    const half4 x0 = bf16x4_to_h4(uint2(xv0.x, xv0.y));
    const half4 x1 = bf16x4_to_h4(uint2(xv0.z, xv0.w));
    const half4 x2 = bf16x4_to_h4(uint2(xv1.x, xv1.y));
    const half4 x3 = bf16x4_to_h4(uint2(xv1.z, xv1.w));
    const size_t u4_idx = size_t(b) * 2u + size_t(half_blk);
    {
      const uint4 qv = w_row0[u4_idx];
      const float sc = float(sc_row0[b]);
      const float bsum = (float(dot(half4(as_type<char4>(qv.x)), x0)) +
                          float(dot(half4(as_type<char4>(qv.y)), x1))) +
                         (float(dot(half4(as_type<char4>(qv.z)), x2)) +
                          float(dot(half4(as_type<char4>(qv.w)), x3)));
      acc0 = fma(bsum, sc, acc0);
    }
    if (has_r1) {
      const uint4 qv = w_row1[u4_idx];
      const float sc = float(sc_row1[b]);
      const float bsum = (float(dot(half4(as_type<char4>(qv.x)), x0)) +
                          float(dot(half4(as_type<char4>(qv.y)), x1))) +
                         (float(dot(half4(as_type<char4>(qv.z)), x2)) +
                          float(dot(half4(as_type<char4>(qv.w)), x3)));
      acc1 = fma(bsum, sc, acc1);
    }
  }
  acc0 = simd_sum(acc0);
  if (lane == 0u) out[size_t(row0)] = acc0;
  if (has_r1) {
    acc1 = simd_sum(acc1);
    if (lane == 0u) out[size_t(row1)] = acc1;
  }
}

// BM=4 token-tiled, 4KB s_x TG-cached, coalesced 16B-aligned split Q8_0 linear -> FP32 logits.
// 4 rows per SIMD group (16 rows/TG -> 16x x reuse, low reg pressure by streaming s_x per token).
// Grid: (div_up(out_rows, 16), div_up(tokens, 4)), TG: 128.
kernel void nemochonk_q8_0_split_linear_f32_k(device const uint16_t* x [[buffer(0)]],
                                              device const uint4* w_codes [[buffer(1)]],
                                              device const half* w_scales [[buffer(2)]],
                                              device float* out [[buffer(3)]],
                                              constant Q8_0LinearP& p [[buffer(4)]],
                                              uint tid [[thread_index_in_threadgroup]],
                                              uint2 bid [[threadgroup_position_in_grid]]) {
  const int t0 = int(bid.y) * 4;
  const uint warp = tid >> 5;
  const uint lane = tid & 31u;
  const int row0 = int(bid.x) * 16 + int(warp) * 4;
  if (t0 >= p.tokens) return;

  const int nt = min(4, p.tokens - t0);
  const int n_blocks = p.in_dim >> 5;
  const size_t row_u4 = size_t(n_blocks) * 2u;
  const int blk_lane = int(lane >> 1);
  const int half_blk = int(lane & 1u);
  const int sx_off = blk_lane * 8 + half_blk * 4;

  device const uint16_t* x_base = x + size_t(t0) * size_t(p.ldx);
  threadgroup half4 s_x[4][128];

  float acc[4][4] = {{0.0f, 0.0f, 0.0f, 0.0f},
                     {0.0f, 0.0f, 0.0f, 0.0f},
                     {0.0f, 0.0f, 0.0f, 0.0f},
                     {0.0f, 0.0f, 0.0f, 0.0f}};

  const int k4_total = p.in_dim >> 2;
  for (int b_base = 0; b_base < n_blocks; b_base += 16) {
    const int k4 = (b_base << 3) + int(tid);
    if (k4 < k4_total) {
      device const uint16_t* xp = x_base + size_t(k4 << 2);
      for (int c = 0; c < nt; ++c) {
        s_x[c][tid] = bf16_p4_to_h4(*reinterpret_cast<device const packed_ushort4*>(xp));
        xp += size_t(p.ldx);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int b = b_base + blk_lane;
    if (b < n_blocks && row0 < p.out_rows) {
      const size_t u4_idx = size_t(b) * 2u + size_t(half_blk);
      const int nr = min(4, p.out_rows - row0);
        if (nt == 4) {
          const half4 x0_0 = s_x[0][sx_off + 0], x0_1 = s_x[0][sx_off + 1], x0_2 = s_x[0][sx_off + 2], x0_3 = s_x[0][sx_off + 3];
          const half4 x1_0 = s_x[1][sx_off + 0], x1_1 = s_x[1][sx_off + 1], x1_2 = s_x[1][sx_off + 2], x1_3 = s_x[1][sx_off + 3];
          const half4 x2_0 = s_x[2][sx_off + 0], x2_1 = s_x[2][sx_off + 1], x2_2 = s_x[2][sx_off + 2], x2_3 = s_x[2][sx_off + 3];
          const half4 x3_0 = s_x[3][sx_off + 0], x3_1 = s_x[3][sx_off + 1], x3_2 = s_x[3][sx_off + 2], x3_3 = s_x[3][sx_off + 3];
          for (int r = 0; r < nr; ++r) {
            const int row = row0 + r;
            const uint4 qv = w_codes[size_t(row) * row_u4 + u4_idx];
            const float sc = float(w_scales[size_t(row) * size_t(n_blocks) + size_t(b)]);
            const half4 w0 = half4(as_type<char4>(qv.x));
            const half4 w1 = half4(as_type<char4>(qv.y));
            const half4 w2 = half4(as_type<char4>(qv.z));
            const half4 w3 = half4(as_type<char4>(qv.w));
            acc[r][0] = fma((float(dot(w0, x0_0)) + float(dot(w1, x0_1))) + (float(dot(w2, x0_2)) + float(dot(w3, x0_3))), sc, acc[r][0]);
            acc[r][1] = fma((float(dot(w0, x1_0)) + float(dot(w1, x1_1))) + (float(dot(w2, x1_2)) + float(dot(w3, x1_3))), sc, acc[r][1]);
            acc[r][2] = fma((float(dot(w0, x2_0)) + float(dot(w1, x2_1))) + (float(dot(w2, x2_2)) + float(dot(w3, x2_3))), sc, acc[r][2]);
            acc[r][3] = fma((float(dot(w0, x3_0)) + float(dot(w1, x3_1))) + (float(dot(w2, x3_2)) + float(dot(w3, x3_3))), sc, acc[r][3]);
          }
        } else {
          for (int r = 0; r < nr; ++r) {
            const int row = row0 + r;
            const uint4 qv = w_codes[size_t(row) * row_u4 + u4_idx];
            const float sc = float(w_scales[size_t(row) * size_t(n_blocks) + size_t(b)]);
            const half4 w0 = half4(as_type<char4>(qv.x));
            const half4 w1 = half4(as_type<char4>(qv.y));
            const half4 w2 = half4(as_type<char4>(qv.z));
            const half4 w3 = half4(as_type<char4>(qv.w));
            for (int c = 0; c < nt; ++c) {
              const float bsum = (float(dot(w0, s_x[c][sx_off + 0])) + float(dot(w1, s_x[c][sx_off + 1]))) +
                                 (float(dot(w2, s_x[c][sx_off + 2])) + float(dot(w3, s_x[c][sx_off + 3])));
              acc[r][c] = fma(bsum, sc, acc[r][c]);
            }
          }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (row0 < p.out_rows) {
    const int nr = min(4, p.out_rows - row0);
    for (int r = 0; r < nr; ++r) {
      for (int c = 0; c < nt; ++c) {
        const float sum = simd_sum(acc[r][c]);
        if (lane == 0u) out[size_t(t0 + c) * size_t(p.ldo) + size_t(row0 + r)] = sum;
      }
    }
  }
}

// BM=8 token-tiled, zero-SRAM, coalesced 16B-aligned split Q8_0 linear -> FP32 logits.
// Grid: (div_up(out_rows, 64), div_up(tokens, 8)), TG: 128.
kernel void nemochonk_q8_0_split_linear_f32_t8_k(device const uint16_t* x [[buffer(0)]],
                                                 device const uint4* w_codes [[buffer(1)]],
                                                 device const half* w_scales [[buffer(2)]],
                                                 device float* out [[buffer(3)]],
                                                 constant Q8_0LinearP& p [[buffer(4)]],
                                                 uint tid [[thread_index_in_threadgroup]],
                                                 uint2 bid [[threadgroup_position_in_grid]]) {
  const int t0 = int(bid.y) * 8;
  const int row_base = int(bid.x) * 64;
  if (t0 >= p.tokens || row_base >= p.out_rows) return;

  const uint warp = tid >> 5;
  const int nt = min(8, p.tokens - t0);
  const int n_blocks = p.in_dim >> 5;
  const size_t row_u4 = size_t(n_blocks) * 2u;
  device const uint16_t* x_base = x + size_t(t0) * size_t(p.ldx);

  union Q8T8Smem {
    struct {
      half s_x[8][40];
      half s_w[64][40];
    } ab;
    float s_out[8][64];
  };
  threadgroup Q8T8Smem smem;

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const int w_r = int(tid >> 1);
  const int w_hb = int(tid & 1u);
  const int w_row = row_base + w_r;
  const bool valid_w = (w_row < p.out_rows);
  const size_t w_row_u4_base = valid_w ? (size_t(w_row) * row_u4) : 0u;
  const size_t w_sc_row_base = valid_w ? (size_t(w_row) * size_t(n_blocks)) : 0u;
  threadgroup half4* sw_dst = reinterpret_cast<threadgroup half4*>(&smem.ab.s_w[w_r][w_hb * 16]);

  const int x_c = int(tid >> 3);
  const int x_k4 = int(tid & 7u);
  threadgroup half4* sx_dst = (tid < 64u) ? reinterpret_cast<threadgroup half4*>(&smem.ab.s_x[x_c][x_k4 * 4]) : nullptr;

  for (int b = 0; b < n_blocks; ++b) {
    if (tid < 64u) {
      if (x_c < nt) {
        device const uint16_t* xp = x_base + size_t(x_c) * size_t(p.ldx) + size_t((b << 5) + (x_k4 << 2));
        *sx_dst = bf16_p4_to_h4(*reinterpret_cast<device const packed_ushort4*>(xp));
      } else {
        *sx_dst = half4(0.0h);
      }
    }

    if (valid_w) {
      const uint4 qv = w_codes[w_row_u4_base + size_t(b) * 2u + size_t(w_hb)];
      const half sc = w_scales[w_sc_row_base + size_t(b)];
      sw_dst[0] = half4(as_type<char4>(qv.x)) * sc;
      sw_dst[1] = half4(as_type<char4>(qv.y)) * sc;
      sw_dst[2] = half4(as_type<char4>(qv.z)) * sc;
      sw_dst[3] = half4(as_type<char4>(qv.w)) * sc;
    } else {
      sw_dst[0] = half4(0.0h);
      sw_dst[1] = half4(0.0h);
      sw_dst[2] = half4(0.0h);
      sw_dst[3] = half4(0.0h);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (int kk = 0; kk < 32; kk += 8) {
      simdgroup_half8x8 ax, bw0, bw1;
      simdgroup_load(ax, &smem.ab.s_x[0][kk], 40);
      simdgroup_load(bw0, &smem.ab.s_w[warp * 16u + 0u][kk], 40, ulong2(0, 0), true);
      simdgroup_load(bw1, &smem.ab.s_w[warp * 16u + 8u][kk], 40, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc0, ax, bw0, acc0);
      simdgroup_multiply_accumulate(acc1, ax, bw1, acc1);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_store(acc0, &smem.s_out[0][warp * 16u + 0u], 64);
  simdgroup_store(acc1, &smem.s_out[0][warp * 16u + 8u], 64);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const int r_out = int(tid & 63u);
  const int row_out = row_base + r_out;
  if (row_out < p.out_rows) {
    for (int c = int(tid >> 6); c < nt; c += 2) {
      out[size_t(t0 + c) * size_t(p.ldo) + size_t(row_out)] = smem.s_out[c][r_out];
    }
  }
}

struct MtpFuseP {
  int32_t lde;
  int32_t ldh;
  int32_t tokens;
  int32_t dim;
  float eps;
};

// Grid: (2, tokens), TG: 256. bid.x == 0 -> e, bid.x == 1 -> h.
kernel void nemochonk_mtp_fuse_norm_concat_k(device const uint16_t* e [[buffer(0)]],
                                             device const uint16_t* h [[buffer(1)]],
                                             device const uint16_t* norm_e [[buffer(2)]],
                                             device const uint16_t* norm_h [[buffer(3)]],
                                             device uint16_t* out_concat [[buffer(4)]],
                                             constant MtpFuseP& p [[buffer(5)]],
                                             uint tid [[thread_index_in_threadgroup]],
                                             uint2 bid [[threadgroup_position_in_grid]]) {
  const int which = int(bid.x);
  const int t = int(bid.y);
  if (t >= p.tokens) return;
  const uint lane = tid & 31u;
  const uint warp = tid >> 5;

  device const uint16_t* src = (which == 0) ? (e + size_t(t) * size_t(p.lde)) : (h + size_t(t) * size_t(p.ldh));
  device const uint16_t* nw = (which == 0) ? norm_e : norm_h;
  device uint16_t* dst = out_concat + size_t(t) * size_t(2 * p.dim) + size_t(which * p.dim);

  threadgroup float red[8];

  if (p.dim <= 4096) {
    float vals[16];
    int cnt = 0;
    float ss = 0.0f;
    for (int d = int(tid); d < p.dim; d += 256) {
      const float v = bf16_to_f32(src[d]);
      vals[cnt++] = v;
      ss = fma(v, v, ss);
    }
    const float total = block_sum_256(ss, lane, warp, red);
    const float inv = rsqrt(total / float(p.dim) + p.eps);
    int idx = 0;
    for (int d = int(tid); d < p.dim; d += 256) {
      dst[d] = f32_to_bf16(vals[idx++] * inv * bf16_to_f32(nw[d]));
    }
    return;
  }

  float ss = 0.0f;
  for (int d = int(tid); d < p.dim; d += 256) {
    const float v = bf16_to_f32(src[d]);
    ss = fma(v, v, ss);
  }
  const float total = block_sum_256(ss, lane, warp, red);
  const float inv = rsqrt(total / float(p.dim) + p.eps);
  for (int d = int(tid); d < p.dim; d += 256) {
    dst[d] = f32_to_bf16(bf16_to_f32(src[d]) * inv * bf16_to_f32(nw[d]));
  }
}

struct DualRmsNormP {
  int32_t ld;
  int32_t tokens;
  int32_t dim;
  float eps;
};

// Grid: (tokens), TG: 256. Reads x once, computes inv_rms once, writes out1 (w1) and out2 (w2).
kernel void nemochonk_dual_rmsnorm_bf16_k(device const uint16_t* x [[buffer(0)]],
                                          device const uint16_t* w1 [[buffer(1)]],
                                          device uint16_t* out1 [[buffer(2)]],
                                          device const uint16_t* w2 [[buffer(3)]],
                                          device uint16_t* out2 [[buffer(4)]],
                                          constant DualRmsNormP& p [[buffer(5)]],
                                          uint tid [[thread_index_in_threadgroup]],
                                          uint bid [[threadgroup_position_in_grid]]) {
  const int t = int(bid);
  if (t >= p.tokens) return;
  const uint lane = tid & 31u;
  const uint warp = tid >> 5;
  const size_t row_off = size_t(t) * size_t(p.ld);
  device const uint16_t* xr = x + row_off;
  device uint16_t* o1 = out1 + row_off;
  device uint16_t* o2 = out2 + row_off;
  threadgroup float red[8];

  if (p.dim <= 4096) {
    float vals[16];
    int cnt = 0;
    float ss = 0.0f;
    for (int d = int(tid); d < p.dim; d += 256) {
      const float v = bf16_to_f32(xr[d]);
      vals[cnt++] = v;
      ss = fma(v, v, ss);
    }
    const float inv = rsqrt(block_sum_256(ss, lane, warp, red) / float(p.dim) + p.eps);
    int idx = 0;
    for (int d = int(tid); d < p.dim; d += 256) {
      const float vn = vals[idx++] * inv;
      o1[d] = f32_to_bf16(vn * bf16_to_f32(w1[d]));
      o2[d] = f32_to_bf16(vn * bf16_to_f32(w2[d]));
    }
    return;
  }

  float ss = 0.0f;
  for (int d = int(tid); d < p.dim; d += 256) {
    const float v = bf16_to_f32(xr[d]);
    ss = fma(v, v, ss);
  }
  const float inv = rsqrt(block_sum_256(ss, lane, warp, red) / float(p.dim) + p.eps);
  for (int d = int(tid); d < p.dim; d += 256) {
    const float vn = bf16_to_f32(xr[d]) * inv;
    o1[d] = f32_to_bf16(vn * bf16_to_f32(w1[d]));
    o2[d] = f32_to_bf16(vn * bf16_to_f32(w2[d]));
  }
}

struct AddRmsNormP {
  int32_t ld;
  int32_t tokens;
  int32_t dim;
  int32_t has_u2;
  float eps;
};

// Grid: (tokens), TG: 256. Fused in-place BF16 residual add (1 or 2 terms) + RMSNorm.
kernel void nemochonk_add_rmsnorm_bf16_k(device uint16_t* inout_h [[buffer(0)]],
                                         device const uint16_t* u1 [[buffer(1)]],
                                         device const uint16_t* u2 [[buffer(2)]],
                                         device const uint16_t* norm_w [[buffer(3)]],
                                         device uint16_t* out_norm [[buffer(4)]],
                                         constant AddRmsNormP& p [[buffer(5)]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint bid [[threadgroup_position_in_grid]]) {
  const int t = int(bid);
  if (t >= p.tokens) return;
  const uint lane = tid & 31u;
  const uint warp = tid >> 5;
  const size_t row_off = size_t(t) * size_t(p.ld);
  device uint16_t* hr = inout_h + row_off;
  device const uint16_t* u1r = u1 + row_off;
  device const uint16_t* u2r = p.has_u2 ? (u2 + row_off) : nullptr;
  device uint16_t* on = out_norm + row_off;
  threadgroup float red[8];

  if (p.dim <= 4096) {
    float vals[16];
    int cnt = 0;
    float ss = 0.0f;
    for (int d = int(tid); d < p.dim; d += 256) {
      float v = bf16_to_f32(hr[d]) + bf16_to_f32(u1r[d]);
      if (p.has_u2) v += bf16_to_f32(u2r[d]);
      const uint16_t vb = f32_to_bf16(v);
      hr[d] = vb;
      const float vf = bf16_to_f32(vb);
      vals[cnt++] = vf;
      ss = fma(vf, vf, ss);
    }
    const float inv = rsqrt(block_sum_256(ss, lane, warp, red) / float(p.dim) + p.eps);
    int idx = 0;
    for (int d = int(tid); d < p.dim; d += 256) {
      on[d] = f32_to_bf16(vals[idx++] * inv * bf16_to_f32(norm_w[d]));
    }
    return;
  }

  float ss = 0.0f;
  for (int d = int(tid); d < p.dim; d += 256) {
    float v = bf16_to_f32(hr[d]) + bf16_to_f32(u1r[d]);
    if (p.has_u2) v += bf16_to_f32(u2r[d]);
    const uint16_t vb = f32_to_bf16(v);
    hr[d] = vb;
    const float vf = bf16_to_f32(vb);
    ss = fma(vf, vf, ss);
  }
  const float inv = rsqrt(block_sum_256(ss, lane, warp, red) / float(p.dim) + p.eps);
  for (int d = int(tid); d < p.dim; d += 256) {
    on[d] = f32_to_bf16(bf16_to_f32(hr[d]) * inv * bf16_to_f32(norm_w[d]));
  }
}

struct LayernormP {
  int32_t ldx;
  int32_t ldo;
  int32_t tokens;
  int32_t dim;
  int32_t has_weight;
  int32_t has_bias;
  float eps;
};

// Grid: (tokens), TG: 256. Full mean-centered LayerNorm in FP32.
kernel void nemochonk_layernorm_k(device const uint16_t* x [[buffer(0)]],
                                  device const uint16_t* weight [[buffer(1)]],
                                  device const uint16_t* bias [[buffer(2)]],
                                  device uint16_t* out [[buffer(3)]],
                                  constant LayernormP& p [[buffer(4)]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint bid [[threadgroup_position_in_grid]]) {
  const int t = int(bid);
  if (t >= p.tokens) return;
  const uint lane = tid & 31u;
  const uint warp = tid >> 5;

  device const uint16_t* x_row = x + size_t(t) * size_t(p.ldx);
  device uint16_t* o_row = out + size_t(t) * size_t(p.ldo);
  const float inv_dim = 1.0f / float(p.dim);
  threadgroup float red[8];

  if (p.dim <= 4096) {
    float vals[16];
    int cnt = 0;
    float s1 = 0.0f;
    for (int d = int(tid); d < p.dim; d += 256) {
      const float v = bf16_to_f32(x_row[d]);
      vals[cnt++] = v;
      s1 += v;
    }
    const float mean = block_sum_256(s1, lane, warp, red) * inv_dim;
    float s2 = 0.0f;
    for (int i = 0; i < cnt; ++i) {
      const float diff = vals[i] - mean;
      s2 = fma(diff, diff, s2);
    }
    const float var = block_sum_256(s2, lane, warp, red) * inv_dim;
    const float inv = rsqrt(var + p.eps);
    int idx = 0;
    for (int d = int(tid); d < p.dim; d += 256) {
      const float w = p.has_weight ? bf16_to_f32(weight[d]) : 1.0f;
      const float b = p.has_bias ? bf16_to_f32(bias[d]) : 0.0f;
      o_row[d] = f32_to_bf16(fma((vals[idx++] - mean) * inv, w, b));
    }
    return;
  }

  float s1 = 0.0f;
  for (int d = int(tid); d < p.dim; d += 256) s1 += bf16_to_f32(x_row[d]);
  const float mean = block_sum_256(s1, lane, warp, red) * inv_dim;
  float s2 = 0.0f;
  for (int d = int(tid); d < p.dim; d += 256) {
    const float diff = bf16_to_f32(x_row[d]) - mean;
    s2 = fma(diff, diff, s2);
  }
  const float var = block_sum_256(s2, lane, warp, red) * inv_dim;
  const float inv = rsqrt(var + p.eps);
  for (int d = int(tid); d < p.dim; d += 256) {
    const float w = p.has_weight ? bf16_to_f32(weight[d]) : 1.0f;
    const float b = p.has_bias ? bf16_to_f32(bias[d]) : 0.0f;
    o_row[d] = f32_to_bf16(fma((bf16_to_f32(x_row[d]) - mean) * inv, w, b));
  }
}
)msl";

Status dispatch_nemochonk(backend::Stream& stream, const char* kernel_name, uint32_t gx, uint32_t gy, uint32_t tgx,
                          const mtl::BufferArg* bufs, int num_bufs, const mtl::BytesArg* bytes, int num_bytes,
                          uint32_t gz = 1u) {
  mtl::Dispatch disp;
  disp.library_name = kNemoChonkLib;
  disp.msl_source = kNemoChonkMsl;
  disp.kernel_name = kernel_name;
  disp.grid[0] = gx;
  disp.grid[1] = gy;
  disp.grid[2] = gz;
  disp.tg[0] = tgx;
  disp.tg[1] = 1u;
  disp.tg[2] = 1u;
  disp.bufs = bufs;
  disp.num_bufs = num_bufs;
  disp.bytes = bytes;
  disp.num_bytes = num_bytes;
  return mtl::dispatch(stream, disp);
}

struct GroupedMetaCache {
  std::mutex mu;
  const backend::Stream* stream = nullptr;
  const int32_t* top_idx = nullptr;
  int tokens = 0;
  int topk = 0;
  int num_experts = 4096;
  int tile_bm = 64;
  bool valid = false;
  // Separate num_experts hint recorded by nemochonk_moe_topk so grouped build avoids scanning 4096 experts.
  const backend::Stream* topk_stream = nullptr;
  const int32_t* topk_ptr = nullptr;
  int topk_tokens = 0;
  int topk_k = 0;
  int topk_num_experts = 4096;
  bool topk_valid = false;
};

GroupedMetaCache& grouped_meta_cache() {
  static GroupedMetaCache c;
  return c;
}

struct GroupedScratchPtrs {
  int32_t* counts = nullptr;
  int32_t* cursors = nullptr;
  int32_t* sorted_tk = nullptr;
  int32_t* tile_expert = nullptr;
  int32_t* tile_start = nullptr;
  int32_t* tile_len = nullptr;
  int32_t* d_total_tiles = nullptr;
};

bool get_grouped_scratch(backend::Stream& stream, int total_tk, GroupedScratchPtrs* out) {
  constexpr size_t kExpBytes = 4096u * sizeof(int32_t);
  const size_t tk_bytes = static_cast<size_t>(std::max(total_tk, 1024)) * sizeof(int32_t);
  out->counts = static_cast<int32_t*>(mtl::scratch_buffer(stream, "nemochonk_grp_counts", kExpBytes));
  out->cursors = static_cast<int32_t*>(mtl::scratch_buffer(stream, "nemochonk_grp_cursors", kExpBytes));
  out->sorted_tk = static_cast<int32_t*>(mtl::scratch_buffer(stream, "nemochonk_grp_sorted_tk", tk_bytes));
  out->tile_expert = static_cast<int32_t*>(mtl::scratch_buffer(stream, "nemochonk_grp_tile_expert", tk_bytes));
  out->tile_start = static_cast<int32_t*>(mtl::scratch_buffer(stream, "nemochonk_grp_tile_start", tk_bytes));
  out->tile_len = static_cast<int32_t*>(mtl::scratch_buffer(stream, "nemochonk_grp_tile_len", tk_bytes));
  out->d_total_tiles = static_cast<int32_t*>(mtl::scratch_buffer(stream, "nemochonk_grp_total_tiles", 16));
  return out->counts && out->cursors && out->sorted_tk && out->tile_expert && out->tile_start && out->tile_len &&
         out->d_total_tiles;
}

Status run_mxfp4_group_build(backend::Stream& stream, const int32_t* top_idx, int total_tk, int num_experts,
                             int tile_bm, const GroupedScratchPtrs& sp) {
  const int clamped_exp = std::max(1, std::min(num_experts, 4096));
  struct {
    int32_t total_tk, max_tiles, num_experts, tile_bm;
  } gp{total_tk, total_tk, clamped_exp, tile_bm};
  const uint32_t hist_tgs = static_cast<uint32_t>(backend::div_up(total_tk, 256));
  {
    mtl::BufferArg hbufs[2] = {{0, top_idx}, {1, sp.counts}};
    mtl::BytesArg hbytes[1] = {{2, &gp, sizeof(gp)}};
    TS_RETURN_IF_ERROR(
        dispatch_nemochonk(stream, "nemochonk_mxfp4_group_hist_k", hist_tgs, 1u, 256u, hbufs, 2, hbytes, 1));
  }
  {
    mtl::BufferArg tbufs[6] = {
        {0, sp.counts},     {1, sp.cursors},  {2, sp.tile_expert},
        {3, sp.tile_start}, {4, sp.tile_len}, {5, sp.d_total_tiles},
    };
    mtl::BytesArg tbytes[1] = {{6, &gp, sizeof(gp)}};
    TS_RETURN_IF_ERROR(
        dispatch_nemochonk(stream, "nemochonk_mxfp4_group_build_tiles_k", 1u, 1u, 256u, tbufs, 6, tbytes, 1));
  }
  {
    mtl::BufferArg sbufs[3] = {{0, top_idx}, {1, sp.cursors}, {2, sp.sorted_tk}};
    mtl::BytesArg sbytes[1] = {{3, &gp, sizeof(gp)}};
    return dispatch_nemochonk(stream, "nemochonk_mxfp4_group_scatter_k", hist_tgs, 1u, 256u, sbufs, 3, sbytes, 1);
  }
}

}  // namespace

// ---- Host Launchers ----

Status nemochonk_wide_init(backend::Stream& stream, const uint16_t* emb, int lde, uint16_t* R, int tokens, int num_res,
                           int dim) {
  if (tokens <= 0 || num_res <= 0 || dim <= 0) return Status::ok();
  if (!emb || !R || lde < dim) {
    return invalid_argument("nemochonk_wide_init: invalid pointers or lde=%d < dim=%d", lde, dim);
  }
  struct {
    int32_t lde, tokens, num_res, dim;
  } p{lde, tokens, num_res, dim};
  mtl::BufferArg bufs[2] = {{0, emb}, {1, R}};
  mtl::BytesArg bytes[1] = {{2, &p, sizeof(p)}};
  const uint32_t bx = static_cast<uint32_t>(backend::div_up(dim, 256));
  return dispatch_nemochonk(stream, "nemochonk_wide_init_k", bx, static_cast<uint32_t>(tokens), 256u, bufs, 2, bytes,
                            1);
}

Status nemochonk_wide_read_rmsnorm(backend::Stream& stream, const uint16_t* R, const uint16_t* read_logit,
                                   const uint16_t* norm_w, uint16_t* out, int ldo, int tokens, int num_res, int dim,
                                   float eps) {
  if (tokens <= 0 || num_res <= 0 || dim <= 0) return Status::ok();
  if (!R || !read_logit || !norm_w || !out || ldo < dim) {
    return invalid_argument("nemochonk_wide_read_rmsnorm: invalid pointers or ldo=%d < dim=%d", ldo, dim);
  }
  struct {
    int32_t ldo, tokens, num_res, dim;
    float eps;
  } p{ldo, tokens, num_res, dim, eps};
  mtl::BufferArg bufs[4] = {{0, R}, {1, read_logit}, {2, norm_w}, {3, out}};
  mtl::BytesArg bytes[1] = {{4, &p, sizeof(p)}};
  return dispatch_nemochonk(stream, "nemochonk_wide_read_rmsnorm_k", static_cast<uint32_t>(tokens), 1u, 256u, bufs, 4,
                            bytes, 1);
}

Status nemochonk_wide_write(backend::Stream& stream, uint16_t* R, const uint16_t* u1, int ldu1, const uint16_t* u2_opt,
                            int ldu2, const uint16_t* write_logit, const uint16_t* ret_logit, float max_forget,
                            int tokens, int num_res, int dim) {
  if (tokens <= 0 || num_res <= 0 || dim <= 0) return Status::ok();
  if (!R || !u1 || !write_logit || !ret_logit || ldu1 < dim || (u2_opt && ldu2 < dim)) {
    return invalid_argument("nemochonk_wide_write: invalid pointers or strides (ldu1=%d ldu2=%d dim=%d)", ldu1, ldu2,
                            dim);
  }
  struct {
    int32_t ldu1, ldu2, tokens, num_res, dim, has_u2;
    float max_forget;
  } p{ldu1, ldu2, tokens, num_res, dim, u2_opt ? 1 : 0, max_forget};
  mtl::BufferArg bufs[5] = {{0, R}, {1, u1}, {2, u2_opt}, {3, write_logit}, {4, ret_logit}};
  mtl::BytesArg bytes[1] = {{5, &p, sizeof(p)}};
  if (num_res <= 4 && (dim & 3) == 0) {
    const uint32_t bx = static_cast<uint32_t>(backend::div_up(dim >> 2, 256));
    return dispatch_nemochonk(stream, "nemochonk_wide_write_fast4_k", bx, static_cast<uint32_t>(tokens), 256u, bufs, 5,
                              bytes, 1);
  }
  const uint32_t bx = static_cast<uint32_t>(backend::div_up(dim, 256));
  return dispatch_nemochonk(stream, "nemochonk_wide_write_k", bx, static_cast<uint32_t>(tokens), 256u, bufs, 5, bytes,
                            1);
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
  struct {
    int32_t ldu1, ldu2, ldo, ldo2, tokens, num_res, dim, has_u2, has_out2;
    float max_forget, eps;
  } p{ldu1, ldu2, ldo, ldo2, tokens, num_res, dim, u2_opt ? 1 : 0, out2 ? 1 : 0, max_forget, eps};
  mtl::BufferArg bufs[11] = {
      {0, R},         {1, u1},          {2, u2_opt},  {3, write_logit}, {4, ret_logit}, {5, read_logit},
      {6, norm_w},    {7, out},         {8, read_logit2}, {9, norm_w2}, {10, out2},
  };
  mtl::BytesArg bytes[1] = {{11, &p, sizeof(p)}};
  return dispatch_nemochonk(stream, "nemochonk_wide_write_read_rmsnorm_k", static_cast<uint32_t>(tokens), 1u, 256u,
                            bufs, 11, bytes, 1);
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
  struct {
    uint64_t fixed_stride;
    uint64_t state_off;
    uint64_t save_step_stride;
    int32_t ldx;
    int32_t ldo;
    int32_t max_seqs;
    int32_t rows;
    int32_t channels;
    int32_t kernel_size;
    int32_t save_max_steps;
    int32_t has_ntok;
    int32_t has_tok0;
    int32_t has_save;
  } p{static_cast<uint64_t>(fixed_stride),
      static_cast<uint64_t>(state_off),
      static_cast<uint64_t>(save_step_stride),
      ldx,
      ldo,
      seqs.max_seqs,
      step.rows,
      channels,
      kernel_size,
      save_max_steps,
      step.row_ntok ? 1 : 0,
      step.row_tok0 ? 1 : 0,
      save_steps ? 1 : 0};
  const uint32_t bx = static_cast<uint32_t>(backend::div_up(channels, 256));
  if (kernel_size == 4 && !save_steps && !step.decode && step.row_ntok && step.tokens >= 16 && x != out) {
    mtl::BufferArg pbufs[7] = {
        {0, x},           {1, weight},       {2, fixed_data},    {3, out},
        {4, step.row_seq}, {5, step.row_ntok}, {6, step.row_tok0},
    };
    mtl::BytesArg pbytes[1] = {{7, &p, sizeof(p)}};
    const uint32_t gy = static_cast<uint32_t>(backend::div_up(step.tokens, 64));
    const uint32_t gz = static_cast<uint32_t>(step.rows);
    return dispatch_nemochonk(stream, "nemochonk_gdp_conv1d_silu_k4_prefill_k", bx, gy, 256u, pbufs, 7, pbytes, 1, gz);
  }
  mtl::BufferArg bufs[8] = {
      {0, x},           {1, weight},       {2, fixed_data},    {3, out},
      {4, step.row_seq}, {5, step.row_ntok}, {6, step.row_tok0}, {7, save_steps},
  };
  mtl::BytesArg bytes[1] = {{8, &p, sizeof(p)}};
  const uint32_t by = static_cast<uint32_t>(step.rows);
  const char* kname = (kernel_size == 4) ? "nemochonk_gdp_conv1d_silu_k4_k" : "nemochonk_gdp_conv1d_silu_generic_k";
  return dispatch_nemochonk(stream, kname, bx, by, 256u, bufs, 8, bytes, 1);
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
  if (d_qk > 1024) {
    return unimplemented("nemochonk_gdp_recurrence: d_qk=%d > 1024 not supported", d_qk);
  }
  const bool fast128x64 = (d_qk == 128 && d_v == 64);
  if (fast128x64 && !step.decode && !save_steps && num_householder == 3 && step.rows > 0 && step.rows <= 64 &&
      step.tokens >= 16) {
    const char* env_chunked = std::getenv("TS_NEMOCHONK_GDP_CHUNKED");
    if (env_chunked && env_chunked[0] == '1' && env_chunked[1] == '\0') {
      const int total_chunks_upper = backend::div_up(step.tokens, 16);
      const int max_chunks_per_row = std::max(1, 16 / step.rows);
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
      uint8_t* base = static_cast<uint8_t*>(mtl::scratch_buffer(stream, "nemochonk_gdp_chunk_scratch", need_bytes));
      if (base) {
        uint16_t* W_buf = reinterpret_cast<uint16_t*>(base + off_w);
        uint16_t* K_end_buf = reinterpret_cast<uint16_t*>(base + off_kend);
        uint16_t* U_buf = reinterpret_cast<uint16_t*>(base + off_u);
        uint16_t* Q_sc_buf = reinterpret_cast<uint16_t*>(base + off_qsc);
        uint16_t* P_buf = reinterpret_cast<uint16_t*>(base + off_p);
        float* g_end_buf = reinterpret_cast<float*>(base + off_gend);
        const int slab_tok = slab_chunks * 16;
        for (int t_off = 0; t_off < step.tokens; t_off += slab_tok) {
          const int rem_chunks = backend::div_up(step.tokens - t_off, 16);
          const int cur_chunks = (rem_chunks < slab_chunks) ? rem_chunks : slab_chunks;
          struct {
            int32_t ldq, ldk, ldv, lda, ldb, max_seqs, rows, n_heads, t_off, slab_chunks, has_ntok, has_tok0;
          } pp{ldq,
               ldk,
               ldv,
               lda,
               ldb,
               seqs.max_seqs,
               step.rows,
               n_heads,
               t_off,
               cur_chunks,
               step.row_ntok ? 1 : 0,
               step.row_tok0 ? 1 : 0};
          mtl::BufferArg pbufs[16] = {
              {0, q},        {1, k},            {2, v},            {3, a},        {4, b},         {5, a_log},
              {6, dt_bias},  {7, step.row_seq}, {8, step.row_ntok}, {9, step.row_tok0}, {10, W_buf}, {11, K_end_buf},
              {12, U_buf},   {13, Q_sc_buf},    {14, P_buf},       {15, g_end_buf},
          };
          mtl::BytesArg pbytes[1] = {{16, &pp, sizeof(pp)}};
          TS_RETURN_IF_ERROR(dispatch_nemochonk(stream, "nemochonk_gdp_chunk_wy_prep_128x64_k",
                                                static_cast<uint32_t>(n_heads), static_cast<uint32_t>(cur_chunks),
                                                128u, pbufs, 16, pbytes, 1, static_cast<uint32_t>(step.rows)));

          struct {
            uint64_t fixed_stride;
            uint64_t state_off;
            int32_t ldy, max_seqs, rows, n_heads, t_off, slab_chunks, has_ntok, has_tok0;
          } sp{static_cast<uint64_t>(fixed_stride),
               static_cast<uint64_t>(state_off),
               ldy,
               seqs.max_seqs,
               step.rows,
               n_heads,
               t_off,
               cur_chunks,
               step.row_ntok ? 1 : 0,
               step.row_tok0 ? 1 : 0};
          mtl::BufferArg sbufs[11] = {
              {0, W_buf},        {1, K_end_buf},     {2, U_buf},        {3, Q_sc_buf},
              {4, P_buf},        {5, g_end_buf},     {6, fixed_data},   {7, y_out},
              {8, step.row_seq}, {9, step.row_ntok}, {10, step.row_tok0},
          };
          mtl::BytesArg sbytes[1] = {{11, &sp, sizeof(sp)}};
          TS_RETURN_IF_ERROR(dispatch_nemochonk(stream, "nemochonk_gdp_chunk_scan_out_128x64_k",
                                                static_cast<uint32_t>(n_heads * 4), static_cast<uint32_t>(step.rows),
                                                128u, sbufs, 11, sbytes, 1));
        }
        return Status::ok();
      }
    }
  }
  struct {
    uint64_t fixed_stride;
    uint64_t state_off;
    uint64_t save_step_stride;
    int32_t ldq;
    int32_t ldk;
    int32_t ldv;
    int32_t lda;
    int32_t ldb;
    int32_t ldy;
    int32_t max_seqs;
    int32_t rows;
    int32_t n_heads;
    int32_t d_qk;
    int32_t d_v;
    int32_t num_householder;
    int32_t save_max_steps;
    int32_t has_ntok;
    int32_t has_tok0;
    int32_t has_save;
    int32_t _pad;
  } p{static_cast<uint64_t>(fixed_stride),
      static_cast<uint64_t>(state_off),
      static_cast<uint64_t>(save_step_stride),
      ldq,
      ldk,
      ldv,
      lda,
      ldb,
      ldy,
      seqs.max_seqs,
      step.rows,
      n_heads,
      d_qk,
      d_v,
      num_householder,
      save_max_steps,
      step.row_ntok ? 1 : 0,
      step.row_tok0 ? 1 : 0,
      save_steps ? 1 : 0,
      0};
  mtl::BufferArg bufs[13] = {
      {0, q},        {1, k},            {2, v},            {3, a},        {4, b},
      {5, a_log},    {6, dt_bias},      {7, fixed_data},   {8, y_out},    {9, step.row_seq},
      {10, step.row_ntok}, {11, step.row_tok0}, {12, save_steps},
  };
  mtl::BytesArg bytes[1] = {{13, &p, sizeof(p)}};
  const char* kname = fast128x64 ? "nemochonk_gdp_recurrence_128x64_k" : "nemochonk_gdp_recurrence_generic_k";
  const uint32_t gx = static_cast<uint32_t>(fast128x64 ? (n_heads * 8) : n_heads);
  const uint32_t tgx = fast128x64 ? 64u : 256u;
  return dispatch_nemochonk(stream, kname, gx, static_cast<uint32_t>(step.rows), tgx, bufs, 13, bytes, 1);
}

Status nemochonk_gdp_mamba2_gate_norm(backend::Stream& stream, const uint16_t* y, int ldy, const uint16_t* z, int ldz,
                                      const uint16_t* o_norm_w, uint16_t* out, int ldo, int tokens, int n_heads,
                                      int d_v, float eps) {
  if (tokens <= 0 || n_heads <= 0 || d_v <= 0) return Status::ok();
  const int width = n_heads * d_v;
  if (!y || !z || !o_norm_w || !out || ldy < width || ldz < width || ldo < width) {
    return invalid_argument("nemochonk_gdp_mamba2_gate_norm: invalid pointers or strides (width=%d)", width);
  }
  struct {
    int32_t ldy, ldz, ldo, tokens, n_heads, d_v;
    float eps;
  } p{ldy, ldz, ldo, tokens, n_heads, d_v, eps};
  mtl::BufferArg bufs[4] = {{0, y}, {1, z}, {2, o_norm_w}, {3, out}};
  mtl::BytesArg bytes[1] = {{4, &p, sizeof(p)}};
  if (d_v == 64) {
    const uint32_t gx = static_cast<uint32_t>(backend::div_up(tokens * n_heads, 4));
    return dispatch_nemochonk(stream, "nemochonk_gdp_mamba2_gate_norm_64_w32_k", gx, 1u, 128u, bufs, 4, bytes, 1);
  }
  return dispatch_nemochonk(stream, "nemochonk_gdp_mamba2_gate_norm_generic_k", static_cast<uint32_t>(n_heads),
                            static_cast<uint32_t>(tokens), 256u, bufs, 4, bytes, 1);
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
    const uint64_t count = static_cast<uint64_t>(state_bytes >> 4);
    struct {
      uint64_t count;
    } p{count};
    mtl::BufferArg bufs[2] = {{0, dst}, {1, src}};
    mtl::BytesArg bytes[1] = {{2, &p, sizeof(p)}};
    const uint32_t gx = static_cast<uint32_t>(std::min<uint64_t>((count + 255u) / 256u, 65535u));
    return dispatch_nemochonk(stream, "nemochonk_copy_u128_k", gx, 1u, 256u, bufs, 2, bytes, 1);
  }
  if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src) | state_bytes) & 3u) == 0u) {
    const uint64_t count = static_cast<uint64_t>(state_bytes >> 2);
    struct {
      uint64_t count;
    } p{count};
    mtl::BufferArg bufs[2] = {{0, dst}, {1, src}};
    mtl::BytesArg bytes[1] = {{2, &p, sizeof(p)}};
    const uint32_t gx = static_cast<uint32_t>(std::min<uint64_t>((count + 255u) / 256u, 65535u));
    return dispatch_nemochonk(stream, "nemochonk_copy_u32_k", gx, 1u, 256u, bufs, 2, bytes, 1);
  }
  const uint64_t count = static_cast<uint64_t>(state_bytes);
  struct {
    uint64_t count;
  } p{count};
  mtl::BufferArg bufs[2] = {{0, dst}, {1, src}};
  mtl::BytesArg bytes[1] = {{2, &p, sizeof(p)}};
  const uint32_t gx = static_cast<uint32_t>(std::min<uint64_t>((count + 255u) / 256u, 65535u));
  return dispatch_nemochonk(stream, "nemochonk_copy_u8_k", gx, 1u, 256u, bufs, 2, bytes, 1);
}

Status nemochonk_clamped_sq_relu(backend::Stream& stream, uint16_t* x, int64_t count, float clamp) {
  if (count <= 0) return Status::ok();
  if (!x || clamp <= 0.0f) {
    return invalid_argument("nemochonk_clamped_sq_relu: invalid pointer or clamp=%g", static_cast<double>(clamp));
  }
  struct {
    int64_t count;
    float clamp_val;
    float _pad;
  } p{count, clamp, 0.0f};
  mtl::BufferArg bufs[1] = {{0, x}};
  mtl::BytesArg bytes[1] = {{1, &p, sizeof(p)}};
  const uint32_t gx = static_cast<uint32_t>(std::min<int64_t>((count + 255) / 256, 65535));
  return dispatch_nemochonk(stream, "nemochonk_clamped_sq_relu_k", gx, 1u, 256u, bufs, 1, bytes, 1);
}

Status nemochonk_add_bf16(backend::Stream& stream, uint16_t* dst, int ldd, const uint16_t* src, int lds, int tokens,
                          int dim) {
  if (tokens <= 0 || dim <= 0) return Status::ok();
  if (!dst || !src || ldd < dim || lds < dim) {
    return invalid_argument("nemochonk_add_bf16: invalid pointers or strides (ldd=%d lds=%d dim=%d)", ldd, lds, dim);
  }
  struct {
    int32_t ldd, lds, tokens, dim;
  } p{ldd, lds, tokens, dim};
  mtl::BufferArg bufs[2] = {{0, dst}, {1, src}};
  mtl::BytesArg bytes[1] = {{2, &p, sizeof(p)}};
  const uint32_t bx = static_cast<uint32_t>(backend::div_up(dim, 256));
  return dispatch_nemochonk(stream, "nemochonk_add_bf16_k", bx, static_cast<uint32_t>(tokens), 256u, bufs, 2, bytes, 1);
}

Status nemochonk_moe_topk(backend::Stream& stream, const uint16_t* logits, int ldl, const float* router_biases,
                          int32_t* top_idx, float* top_w, int tokens, int num_experts, int topk, float routed_scale) {
  if (tokens <= 0 || num_experts <= 0 || topk <= 0) return Status::ok();
  if (!logits || !top_idx || !top_w || ldl < num_experts || topk > num_experts || topk > 32) {
    return invalid_argument("nemochonk_moe_topk: invalid arguments (num_experts=%d topk=%d ldl=%d)", num_experts, topk,
                            ldl);
  }
  {
    auto& cache = grouped_meta_cache();
    std::lock_guard<std::mutex> lock(cache.mu);
    cache.valid = false;
    cache.topk_stream = &stream;
    cache.topk_ptr = top_idx;
    cache.topk_tokens = tokens;
    cache.topk_k = topk;
    cache.topk_num_experts = std::max(1, std::min(num_experts, 4096));
    cache.topk_valid = true;
  }
  struct {
    int32_t ldl, tokens, num_experts, topk, has_biases;
    float routed_scale;
  } p{ldl, tokens, num_experts, topk, router_biases ? 1 : 0, routed_scale};
  mtl::BufferArg bufs[4] = {{0, logits}, {1, router_biases}, {2, top_idx}, {3, top_w}};
  mtl::BytesArg bytes[1] = {{4, &p, sizeof(p)}};
  return dispatch_nemochonk(stream, "nemochonk_moe_topk_k", static_cast<uint32_t>(tokens), 1u, 256u, bufs, 4, bytes, 1);
}

Status nemochonk_mxfp4_moe_w1_act(backend::Stream& stream, const uint16_t* x_lat, int ldx, const uint8_t* w1_u8,
                                  const uint8_t* w1_scale_u8, const int32_t* top_idx, uint16_t* mid, int tokens,
                                  int topk, int expert_hidden, int latent_dim, float clamp) {
  if (tokens <= 0 || topk <= 0 || expert_hidden <= 0 || latent_dim <= 0) return Status::ok();
  if (!x_lat || !w1_u8 || !w1_scale_u8 || !top_idx || !mid || ldx < latent_dim || (latent_dim & 31) != 0 ||
      clamp <= 0.0f) {
    return invalid_argument("nemochonk_mxfp4_moe_w1_act: invalid arguments (latent_dim=%d ldx=%d clamp=%g)", latent_dim,
                            ldx, static_cast<double>(clamp));
  }
  if (tokens >= 32) {
    const int total_tk = tokens * topk;
    GroupedScratchPtrs sp{};
    if (get_grouped_scratch(stream, total_tk, &sp)) {
      int num_experts = 4096;
      {
        auto& cache = grouped_meta_cache();
        std::lock_guard<std::mutex> lock(cache.mu);
        if (cache.topk_valid && cache.topk_stream == &stream && cache.topk_ptr == top_idx &&
            cache.topk_tokens == tokens && cache.topk_k == topk) {
          num_experts = cache.topk_num_experts;
        }
      }
      const int avg_per_exp = total_tk / num_experts;
      const int tile_bm = (avg_per_exp >= 40) ? 64 : 32;
      TS_RETURN_IF_ERROR(run_mxfp4_group_build(stream, top_idx, total_tk, num_experts, tile_bm, sp));
      {
        auto& cache = grouped_meta_cache();
        std::lock_guard<std::mutex> lock(cache.mu);
        cache.stream = &stream;
        cache.top_idx = top_idx;
        cache.tokens = tokens;
        cache.topk = topk;
        cache.num_experts = num_experts;
        cache.tile_bm = tile_bm;
        cache.valid = true;
      }
      const int max_possible_tiles = std::min(total_tk, total_tk / tile_bm + num_experts);
      const int tile_grid_y = std::min(std::max(max_possible_tiles, 1), 4096);
      struct {
        int32_t ldx, topk, expert_hidden, latent_dim, tile_grid_y;
        float clamp_val;
      } p{ldx, topk, expert_hidden, latent_dim, tile_grid_y, clamp};
      mtl::BufferArg bufs[9] = {
          {0, x_lat},         {1, w1_u8},        {2, w1_scale_u8}, {3, sp.sorted_tk}, {4, sp.tile_expert},
          {5, sp.tile_start}, {6, sp.tile_len},  {7, sp.d_total_tiles}, {8, mid},
      };
      mtl::BytesArg bytes[1] = {{9, &p, sizeof(p)}};
      const uint32_t bx = static_cast<uint32_t>(backend::div_up(expert_hidden, (tile_bm == 16) ? 128 : 64));
      const char* kname = (tile_bm == 16)
                              ? "nemochonk_mxfp4_moe_w1_act_grouped_bm16_k"
                              : ((tile_bm == 32) ? "nemochonk_mxfp4_moe_w1_act_grouped_bm32_k"
                                                 : "nemochonk_mxfp4_moe_w1_act_grouped_k");
      return dispatch_nemochonk(stream, kname, bx, static_cast<uint32_t>(tile_grid_y), 128u, bufs, 9, bytes, 1);
    }
  }
  {
    auto& cache = grouped_meta_cache();
    std::lock_guard<std::mutex> lock(cache.mu);
    cache.valid = false;
    cache.topk_valid = false;
  }
  struct {
    int32_t ldx, tokens, topk, expert_hidden, latent_dim;
    float clamp_val;
  } p{ldx, tokens, topk, expert_hidden, latent_dim, clamp};
  mtl::BufferArg bufs[5] = {{0, x_lat}, {1, w1_u8}, {2, w1_scale_u8}, {3, top_idx}, {4, mid}};
  mtl::BytesArg bytes[1] = {{5, &p, sizeof(p)}};
  const uint32_t bx = static_cast<uint32_t>(backend::div_up(expert_hidden, 32));
  const uint32_t by = static_cast<uint32_t>(tokens * topk);
  const int k_grp = latent_dim >> 5;
  if ((k_grp & 7) == 0 && ((k_grp & 15) != 0 || k_grp <= 24)) {
    return dispatch_nemochonk(stream, "nemochonk_mxfp4_moe_w1_act_8l_k", bx, by, 128u, bufs, 5, bytes, 1);
  }
  return dispatch_nemochonk(stream, "nemochonk_mxfp4_moe_w1_act_k", bx, by, 256u, bufs, 5, bytes, 1);
}

Status nemochonk_mxfp4_prealloc(backend::Stream& stream, int max_tokens, int latent_dim) {
  (void)stream;
  (void)max_tokens;
  (void)latent_dim;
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
  const size_t partial_bytes = static_cast<size_t>(total_tk) * static_cast<size_t>(latent_dim) * sizeof(float);
  if (tokens >= 32) {
    constexpr size_t kMaxPartialBytes = 256ull * 1024ull * 1024ull;
    GroupedScratchPtrs sp{};
    float* partial = (partial_bytes <= kMaxPartialBytes)
                         ? static_cast<float*>(mtl::scratch_buffer(stream, "nemochonk_w2_partial", partial_bytes))
                         : nullptr;
    if (partial && get_grouped_scratch(stream, total_tk, &sp)) {
      bool reuse_meta = false;
      int num_experts = 4096;
      int tile_bm = 32;
      {
        auto& cache = grouped_meta_cache();
        std::lock_guard<std::mutex> lock(cache.mu);
        if (cache.valid && cache.stream == &stream && cache.top_idx == top_idx && cache.tokens == tokens &&
            cache.topk == topk) {
          num_experts = cache.num_experts;
          tile_bm = (total_tk / num_experts >= 40) ? 64 : 32;
          if (cache.tile_bm == tile_bm) reuse_meta = true;
        } else if (cache.topk_valid && cache.topk_stream == &stream && cache.topk_ptr == top_idx &&
                   cache.topk_tokens == tokens && cache.topk_k == topk) {
          num_experts = cache.topk_num_experts;
          tile_bm = (total_tk / num_experts >= 40) ? 64 : 32;
        } else {
          tile_bm = (total_tk / num_experts >= 40) ? 64 : 32;
        }
        cache.valid = false;
        cache.topk_valid = false;
      }
      if (!reuse_meta) {
        TS_RETURN_IF_ERROR(run_mxfp4_group_build(stream, top_idx, total_tk, num_experts, tile_bm, sp));
      }
      const int max_possible_tiles = std::min(total_tk, total_tk / tile_bm + num_experts);
      const int tile_grid_y = std::min(std::max(max_possible_tiles, 1), 4096);
      struct {
        int32_t topk, latent_dim, expert_hidden, tile_grid_y;
      } gp{topk, latent_dim, expert_hidden, tile_grid_y};
      mtl::BufferArg gbufs[10] = {
          {0, mid},           {1, w2_u8},        {2, w2_scale_u8}, {3, top_w},          {4, sp.sorted_tk},
          {5, sp.tile_expert}, {6, sp.tile_start}, {7, sp.tile_len}, {8, sp.d_total_tiles}, {9, partial},
      };
      mtl::BytesArg gbytes[1] = {{10, &gp, sizeof(gp)}};
      const uint32_t bx = static_cast<uint32_t>(backend::div_up(latent_dim, 64));
      const char* kname =
          (tile_bm == 32) ? "nemochonk_mxfp4_moe_w2_grouped_bm32_k" : "nemochonk_mxfp4_moe_w2_grouped_k";
      TS_RETURN_IF_ERROR(dispatch_nemochonk(stream, kname, bx, static_cast<uint32_t>(tile_grid_y), 128u, gbufs, 10,
                                            gbytes, 1));

      if (rms_norm_w) {
        struct {
          int32_t ldo, tokens, topk, latent_dim;
          float rms_eps;
        } rp{ldo, tokens, topk, latent_dim, rms_eps};
        mtl::BufferArg rbufs[4] = {{0, partial}, {1, top_idx}, {2, rms_norm_w}, {3, out_lat}};
        mtl::BytesArg rbytes[1] = {{4, &rp, sizeof(rp)}};
        return dispatch_nemochonk(stream, "nemochonk_mxfp4_moe_w2_finalize_rmsnorm_k", static_cast<uint32_t>(tokens),
                                  1u, 256u, rbufs, 4, rbytes, 1);
      }
      struct {
        int32_t ldo, tokens, topk, latent_dim, expert_hidden;
      } fp{ldo, tokens, topk, latent_dim, expert_hidden};
      mtl::BufferArg fbufs[3] = {{0, partial}, {1, top_idx}, {2, out_lat}};
      mtl::BytesArg fbytes[1] = {{3, &fp, sizeof(fp)}};
      const uint32_t fbx = static_cast<uint32_t>(backend::div_up(latent_dim, 256));
      return dispatch_nemochonk(stream, "nemochonk_mxfp4_moe_w2_finalize_k", fbx, static_cast<uint32_t>(tokens), 256u,
                                fbufs, 3, fbytes, 1);
    }

    // Atomic fallback only when partial > 256 MiB or partial scratch allocation fails.
    const size_t out_f32_bytes = static_cast<size_t>(tokens) * static_cast<size_t>(latent_dim) * sizeof(float);
    float* out_f32 = static_cast<float*>(mtl::scratch_buffer(stream, "nemochonk_w2_out_f32", out_f32_bytes));
    if (out_f32 && get_grouped_scratch(stream, total_tk, &sp)) {
      bool reuse_meta = false;
      int num_experts = 4096;
      {
        auto& cache = grouped_meta_cache();
        std::lock_guard<std::mutex> lock(cache.mu);
        if (cache.valid && cache.stream == &stream && cache.top_idx == top_idx && cache.tokens == tokens &&
            cache.topk == topk && cache.tile_bm == 64) {
          reuse_meta = true;
          num_experts = cache.num_experts;
        } else if (cache.topk_valid && cache.topk_stream == &stream && cache.topk_ptr == top_idx &&
                   cache.topk_tokens == tokens && cache.topk_k == topk) {
          num_experts = cache.topk_num_experts;
        }
        cache.valid = false;
        cache.topk_valid = false;
      }
      if (!reuse_meta) {
        TS_RETURN_IF_ERROR(run_mxfp4_group_build(stream, top_idx, total_tk, num_experts, 64, sp));
      }
      const int max_possible_tiles = std::min(total_tk, total_tk / 64 + num_experts);
      const int tile_grid_y = std::min(std::max(max_possible_tiles, 1), 4096);
      struct {
        int32_t topk, latent_dim, expert_hidden, tile_grid_y;
      } gp{topk, latent_dim, expert_hidden, tile_grid_y};
      mtl::BufferArg gbufs[10] = {
          {0, mid},           {1, w2_u8},        {2, w2_scale_u8}, {3, top_w},          {4, sp.sorted_tk},
          {5, sp.tile_expert}, {6, sp.tile_start}, {7, sp.tile_len}, {8, sp.d_total_tiles}, {9, out_f32},
      };
      mtl::BytesArg gbytes[1] = {{10, &gp, sizeof(gp)}};
      const uint32_t bx = static_cast<uint32_t>(backend::div_up(latent_dim, 64));
      TS_RETURN_IF_ERROR(dispatch_nemochonk(stream, "nemochonk_mxfp4_moe_w2_grouped_atomic_k", bx,
                                            static_cast<uint32_t>(tile_grid_y), 128u, gbufs, 10, gbytes, 1));

      struct {
        int32_t ldo, tokens, latent_dim;
        float rms_eps;
      } ep{ldo, tokens, latent_dim, rms_eps};
      if (rms_norm_w) {
        mtl::BufferArg rbufs[3] = {{0, out_f32}, {1, rms_norm_w}, {2, out_lat}};
        mtl::BytesArg rbytes[1] = {{3, &ep, sizeof(ep)}};
        return dispatch_nemochonk(stream, "nemochonk_f32_to_bf16_rmsnorm_k", static_cast<uint32_t>(tokens), 1u, 256u,
                                  rbufs, 3, rbytes, 1);
      }
      mtl::BufferArg fbufs[2] = {{0, out_f32}, {1, out_lat}};
      mtl::BytesArg fbytes[1] = {{2, &ep, sizeof(ep)}};
      const uint32_t fbx = static_cast<uint32_t>(backend::div_up(latent_dim, 256));
      return dispatch_nemochonk(stream, "nemochonk_f32_to_bf16_k", fbx, static_cast<uint32_t>(tokens), 256u, fbufs, 2,
                                fbytes, 1);
    }
  } else {
    auto& cache = grouped_meta_cache();
    std::lock_guard<std::mutex> lock(cache.mu);
    cache.valid = false;
    cache.topk_valid = false;
  }

  float* partial = static_cast<float*>(mtl::scratch_buffer(stream, "nemochonk_w2_partial", partial_bytes));
  if (partial) {
    const uint32_t bx = static_cast<uint32_t>(backend::div_up(latent_dim, 32));
    struct {
      int32_t tokens, topk, latent_dim, expert_hidden;
    } pp{tokens, topk, latent_dim, expert_hidden};
    mtl::BufferArg pbufs[6] = {
        {0, mid},
        {1, w2_u8},
        {2, w2_scale_u8},
        {3, top_idx},
        {4, top_w},
        {5, partial},
    };
    mtl::BytesArg pbytes[1] = {{6, &pp, sizeof(pp)}};
    TS_RETURN_IF_ERROR(dispatch_nemochonk(stream, "nemochonk_mxfp4_moe_w2_partial_k", bx, static_cast<uint32_t>(topk),
                                          128u, pbufs, 6, pbytes, 1, static_cast<uint32_t>(tokens)));
    if (rms_norm_w) {
      struct {
        int32_t ldo, tokens, topk, latent_dim;
        float rms_eps;
      } rp{ldo, tokens, topk, latent_dim, rms_eps};
      mtl::BufferArg rbufs[4] = {{0, partial}, {1, top_idx}, {2, rms_norm_w}, {3, out_lat}};
      mtl::BytesArg rbytes[1] = {{4, &rp, sizeof(rp)}};
      return dispatch_nemochonk(stream, "nemochonk_mxfp4_moe_w2_finalize_rmsnorm_k", static_cast<uint32_t>(tokens), 1u,
                                256u, rbufs, 4, rbytes, 1);
    }
    struct {
      int32_t ldo, tokens, topk, latent_dim, expert_hidden;
    } fp{ldo, tokens, topk, latent_dim, expert_hidden};
    mtl::BufferArg fbufs[3] = {{0, partial}, {1, top_idx}, {2, out_lat}};
    mtl::BytesArg fbytes[1] = {{3, &fp, sizeof(fp)}};
    const uint32_t fbx = static_cast<uint32_t>(backend::div_up(latent_dim, 256));
    return dispatch_nemochonk(stream, "nemochonk_mxfp4_moe_w2_finalize_k", fbx, static_cast<uint32_t>(tokens), 256u,
                              fbufs, 3, fbytes, 1);
  }

  struct {
    int32_t ldo, tokens, topk, latent_dim, expert_hidden;
  } p{ldo, tokens, topk, latent_dim, expert_hidden};
  mtl::BufferArg bufs[6] = {{0, mid}, {1, w2_u8}, {2, w2_scale_u8}, {3, top_idx}, {4, top_w}, {5, out_lat}};
  mtl::BytesArg bytes[1] = {{6, &p, sizeof(p)}};
  const uint32_t bx = static_cast<uint32_t>(backend::div_up(latent_dim, 8));
  const uint32_t by = static_cast<uint32_t>(tokens);
  TS_RETURN_IF_ERROR(
      dispatch_nemochonk(stream, "nemochonk_mxfp4_moe_w2_reduce_k", bx, by, 256u, bufs, 6, bytes, 1));
  if (rms_norm_w) {
    struct {
      int32_t ldo, tokens, topk, latent_dim;
      float rms_eps;
    } rp{ldo, tokens, topk, latent_dim, rms_eps};
    mtl::BufferArg rbufs[2] = {{0, out_lat}, {1, rms_norm_w}};
    mtl::BytesArg rbytes[1] = {{2, &rp, sizeof(rp)}};
    return dispatch_nemochonk(stream, "nemochonk_rmsnorm_inplace_k", static_cast<uint32_t>(tokens), 1u, 256u, rbufs, 2,
                              rbytes, 1);
  }
  return Status::ok();
}

static Status copy_dev_bytes_metal(backend::Stream& stream, void* dst, const void* src, size_t nbytes) {
  if (nbytes == 0) return Status::ok();
  if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src) | nbytes) & 15u) == 0u) {
    const uint64_t count = static_cast<uint64_t>(nbytes >> 4);
    struct {
      uint64_t count;
    } p{count};
    mtl::BufferArg bufs[2] = {{0, dst}, {1, src}};
    mtl::BytesArg bytes[1] = {{2, &p, sizeof(p)}};
    const uint32_t gx = static_cast<uint32_t>(std::min<uint64_t>((count + 255u) / 256u, 65535u));
    return dispatch_nemochonk(stream, "nemochonk_copy_u128_k", gx, 1u, 256u, bufs, 2, bytes, 1);
  }
  if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src) | nbytes) & 3u) == 0u) {
    const uint64_t count = static_cast<uint64_t>(nbytes >> 2);
    struct {
      uint64_t count;
    } p{count};
    mtl::BufferArg bufs[2] = {{0, dst}, {1, src}};
    mtl::BytesArg bytes[1] = {{2, &p, sizeof(p)}};
    const uint32_t gx = static_cast<uint32_t>(std::min<uint64_t>((count + 255u) / 256u, 65535u));
    return dispatch_nemochonk(stream, "nemochonk_copy_u32_k", gx, 1u, 256u, bufs, 2, bytes, 1);
  }
  const uint64_t count = static_cast<uint64_t>(nbytes);
  struct {
    uint64_t count;
  } p{count};
  mtl::BufferArg bufs[2] = {{0, dst}, {1, src}};
  mtl::BytesArg bytes[1] = {{2, &p, sizeof(p)}};
  const uint32_t gx = static_cast<uint32_t>(std::min<uint64_t>((count + 255u) / 256u, 65535u));
  return dispatch_nemochonk(stream, "nemochonk_copy_u8_k", gx, 1u, 256u, bufs, 2, bytes, 1);
}

Status nemochonk_mxfp4_repack_w2_colmajor(backend::Stream& stream, uint8_t* w2_u8, uint8_t* w2_scale_u8,
                                          int num_experts, int latent_dim, int expert_hidden) {
  if (num_experts <= 0) return Status::ok();
  if (!w2_u8 || !w2_scale_u8 || latent_dim <= 0 || expert_hidden <= 0 || (latent_dim % 32) != 0 ||
      (expert_hidden % 32) != 0) {
    return invalid_argument(
        "nemochonk_mxfp4_repack_w2_colmajor: invalid arguments (num_experts=%d latent_dim=%d expert_hidden=%d)",
        num_experts, latent_dim, expert_hidden);
  }

  const size_t code_per_e = static_cast<size_t>(latent_dim) * static_cast<size_t>(expert_hidden >> 1);
  const size_t scale_per_e = static_cast<size_t>(latent_dim) * static_cast<size_t>(expert_hidden >> 5);
  const size_t bytes_per_e = code_per_e + scale_per_e;
  const int max_batch_e = static_cast<int>((size_t{16} << 20) / bytes_per_e);
  const int batch_e = std::min(num_experts, std::max(1, std::min(8, max_batch_e)));
  const size_t tmp_code_bytes = static_cast<size_t>(batch_e) * code_per_e;
  const size_t tmp_scale_bytes = static_cast<size_t>(batch_e) * scale_per_e;
  const size_t tmp_scale_off = (tmp_code_bytes + 255u) & ~size_t{255u};

  uint8_t* tmp_code =
      static_cast<uint8_t*>(mtl::scratch_buffer(stream, "nemochonk_w2_repack_tmp", tmp_scale_off + tmp_scale_bytes));
  if (!tmp_code) {
    return resource_exhausted("nemochonk_mxfp4_repack_w2_colmajor: failed to allocate %zu byte scratch buffer",
                              tmp_scale_off + tmp_scale_bytes);
  }
  uint8_t* tmp_scale = tmp_code + tmp_scale_off;

  const int k_grp = expert_hidden >> 5;
  const bool fast_128 = ((latent_dim & 127) == 0) && ((expert_hidden & 127) == 0) &&
                        ((reinterpret_cast<uintptr_t>(w2_u8) & 3u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(tmp_code) & 3u) == 0u);

  for (int e_base = 0; e_base < num_experts; e_base += batch_e) {
    const int cur_e = std::min(batch_e, num_experts - e_base);
    struct {
      int32_t e_base, n_dim, k_dim, k_grp;
    } rp{e_base, latent_dim, expert_hidden, k_grp};
    mtl::BytesArg rbytes[1] = {{2, &rp, sizeof(rp)}};
    {
      mtl::BufferArg cbufs[2] = {{0, w2_u8}, {1, tmp_code}};
      if (fast_128) {
        TS_RETURN_IF_ERROR(dispatch_nemochonk(
            stream, "nemochonk_repack_w2_codes_128_k", static_cast<uint32_t>(expert_hidden / 128),
            static_cast<uint32_t>(latent_dim / 128), 256u, cbufs, 2, rbytes, 1, static_cast<uint32_t>(cur_e)));
      } else {
        TS_RETURN_IF_ERROR(dispatch_nemochonk(
            stream, "nemochonk_repack_w2_codes_fallback_k", static_cast<uint32_t>(backend::div_up(expert_hidden >> 1, 32)),
            static_cast<uint32_t>(backend::div_up(latent_dim >> 1, 8)), 256u, cbufs, 2, rbytes, 1,
            static_cast<uint32_t>(cur_e)));
      }
    }
    {
      mtl::BufferArg sbufs[2] = {{0, w2_scale_u8}, {1, tmp_scale}};
      TS_RETURN_IF_ERROR(dispatch_nemochonk(
          stream, "nemochonk_repack_w2_scales_k", static_cast<uint32_t>(backend::div_up(k_grp, 32)),
          static_cast<uint32_t>(backend::div_up(latent_dim, 32)), 256u, sbufs, 2, rbytes, 1,
          static_cast<uint32_t>(cur_e)));
    }
    const size_t cur_code_bytes = static_cast<size_t>(cur_e) * code_per_e;
    const size_t cur_scale_bytes = static_cast<size_t>(cur_e) * scale_per_e;
    TS_RETURN_IF_ERROR(copy_dev_bytes_metal(stream, w2_u8 + static_cast<size_t>(e_base) * code_per_e, tmp_code,
                                            cur_code_bytes));
    TS_RETURN_IF_ERROR(copy_dev_bytes_metal(stream, w2_scale_u8 + static_cast<size_t>(e_base) * scale_per_e, tmp_scale,
                                            cur_scale_bytes));
  }
  TS_RETURN_IF_ERROR(stream.synchronize());
  mtl::release_scratch(stream, "nemochonk_w2_repack_tmp");
  return Status::ok();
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
  const size_t partial_bytes = static_cast<size_t>(total_tk) * static_cast<size_t>(latent_dim) * sizeof(float);

  if (tokens >= 32) {
    constexpr size_t kMaxPartialBytes = size_t{16} << 20;
    GroupedScratchPtrs sp{};
    float* partial = (partial_bytes <= kMaxPartialBytes)
                         ? static_cast<float*>(mtl::scratch_buffer(stream, "nemochonk_w2_partial", partial_bytes))
                         : nullptr;
    if (partial && get_grouped_scratch(stream, total_tk, &sp)) {
      bool reuse_meta = false;
      int num_experts = 4096;
      int tile_bm = 32;
      {
        auto& cache = grouped_meta_cache();
        std::lock_guard<std::mutex> lock(cache.mu);
        if (cache.valid && cache.stream == &stream && cache.top_idx == top_idx && cache.tokens == tokens &&
            cache.topk == topk) {
          num_experts = cache.num_experts;
          const int avg_per_exp = total_tk / num_experts;
          tile_bm = (avg_per_exp >= 40) ? 64 : 32;
          if (cache.tile_bm == tile_bm) reuse_meta = true;
        } else if (cache.topk_valid && cache.topk_stream == &stream && cache.topk_ptr == top_idx &&
                   cache.topk_tokens == tokens && cache.topk_k == topk) {
          num_experts = cache.topk_num_experts;
          const int avg_per_exp = total_tk / num_experts;
          tile_bm = (avg_per_exp >= 40) ? 64 : 32;
        } else {
          const int avg_per_exp = total_tk / num_experts;
          tile_bm = (avg_per_exp >= 40) ? 64 : 32;
        }
        cache.valid = false;
        cache.topk_valid = false;
      }
      if (!reuse_meta) {
        TS_RETURN_IF_ERROR(run_mxfp4_group_build(stream, top_idx, total_tk, num_experts, tile_bm, sp));
      }
      const int max_possible_tiles = std::min(total_tk, total_tk / tile_bm + num_experts);
      const int tile_grid_y = std::min(std::max(max_possible_tiles, 1), 4096);
      struct {
        int32_t topk, latent_dim, expert_hidden, tile_grid_y;
      } gp{topk, latent_dim, expert_hidden, tile_grid_y};
      mtl::BufferArg gbufs[10] = {
          {0, mid},           {1, w2_col_u8},  {2, w2_col_scale_u8}, {3, top_w},          {4, sp.sorted_tk},
          {5, sp.tile_expert}, {6, sp.tile_start}, {7, sp.tile_len}, {8, sp.d_total_tiles}, {9, partial},
      };
      mtl::BytesArg gbytes[1] = {{10, &gp, sizeof(gp)}};
      const uint32_t bx = static_cast<uint32_t>(backend::div_up(latent_dim, 64));
      const char* kname = (tile_bm == 16)
                              ? "nemochonk_mxfp4_moe_w2_grouped_bm16_colmajor_k"
                              : ((tile_bm == 32) ? "nemochonk_mxfp4_moe_w2_grouped_bm32_colmajor_k"
                                                 : "nemochonk_mxfp4_moe_w2_grouped_colmajor_k");
      TS_RETURN_IF_ERROR(dispatch_nemochonk(stream, kname, bx, static_cast<uint32_t>(tile_grid_y), 128u, gbufs, 10,
                                            gbytes, 1));

      if (rms_norm_w) {
        struct {
          int32_t ldo, tokens, topk, latent_dim;
          float rms_eps;
        } rp{ldo, tokens, topk, latent_dim, rms_eps};
        mtl::BufferArg rbufs[4] = {{0, partial}, {1, top_idx}, {2, rms_norm_w}, {3, out_lat}};
        mtl::BytesArg rbytes[1] = {{4, &rp, sizeof(rp)}};
        return dispatch_nemochonk(stream, "nemochonk_mxfp4_moe_w2_finalize_rmsnorm_k", static_cast<uint32_t>(tokens),
                                  1u, 256u, rbufs, 4, rbytes, 1);
      }
      struct {
        int32_t ldo, tokens, topk, latent_dim, expert_hidden;
      } fp{ldo, tokens, topk, latent_dim, expert_hidden};
      mtl::BufferArg fbufs[3] = {{0, partial}, {1, top_idx}, {2, out_lat}};
      mtl::BytesArg fbytes[1] = {{3, &fp, sizeof(fp)}};
      const uint32_t fbx = static_cast<uint32_t>(backend::div_up(latent_dim, 256));
      return dispatch_nemochonk(stream, "nemochonk_mxfp4_moe_w2_finalize_k", fbx, static_cast<uint32_t>(tokens), 256u,
                                fbufs, 3, fbytes, 1);
    }

    // Atomic fallback only when partial > 256 MiB or partial scratch allocation fails.
    const size_t out_f32_bytes = static_cast<size_t>(tokens) * static_cast<size_t>(latent_dim) * sizeof(float);
    float* out_f32 = static_cast<float*>(mtl::scratch_buffer(stream, "nemochonk_w2_out_f32", out_f32_bytes));
    if (out_f32 && get_grouped_scratch(stream, total_tk, &sp)) {
      bool reuse_meta = false;
      int num_experts = 4096;
      {
        auto& cache = grouped_meta_cache();
        std::lock_guard<std::mutex> lock(cache.mu);
        if (cache.valid && cache.stream == &stream && cache.top_idx == top_idx && cache.tokens == tokens &&
            cache.topk == topk && cache.tile_bm == 64) {
          reuse_meta = true;
          num_experts = cache.num_experts;
        } else if (cache.topk_valid && cache.topk_stream == &stream && cache.topk_ptr == top_idx &&
                   cache.topk_tokens == tokens && cache.topk_k == topk) {
          num_experts = cache.topk_num_experts;
        }
        cache.valid = false;
        cache.topk_valid = false;
      }
      if (!reuse_meta) {
        TS_RETURN_IF_ERROR(run_mxfp4_group_build(stream, top_idx, total_tk, num_experts, 64, sp));
      }
      const int max_possible_tiles = std::min(total_tk, total_tk / 64 + num_experts);
      const int tile_grid_y = std::min(std::max(max_possible_tiles, 1), 4096);
      struct {
        int32_t topk, latent_dim, expert_hidden, tile_grid_y;
      } gp{topk, latent_dim, expert_hidden, tile_grid_y};
      mtl::BufferArg gbufs[10] = {
          {0, mid},           {1, w2_col_u8},  {2, w2_col_scale_u8}, {3, top_w},          {4, sp.sorted_tk},
          {5, sp.tile_expert}, {6, sp.tile_start}, {7, sp.tile_len}, {8, sp.d_total_tiles}, {9, out_f32},
      };
      mtl::BytesArg gbytes[1] = {{10, &gp, sizeof(gp)}};
      const uint32_t bx = static_cast<uint32_t>(backend::div_up(latent_dim, 64));
      TS_RETURN_IF_ERROR(dispatch_nemochonk(stream, "nemochonk_mxfp4_moe_w2_grouped_atomic_colmajor_k", bx,
                                            static_cast<uint32_t>(tile_grid_y), 128u, gbufs, 10, gbytes, 1));

      struct {
        int32_t ldo, tokens, latent_dim;
        float rms_eps;
      } ep{ldo, tokens, latent_dim, rms_eps};
      if (rms_norm_w) {
        mtl::BufferArg rbufs[3] = {{0, out_f32}, {1, rms_norm_w}, {2, out_lat}};
        mtl::BytesArg rbytes[1] = {{3, &ep, sizeof(ep)}};
        return dispatch_nemochonk(stream, "nemochonk_f32_to_bf16_rmsnorm_k", static_cast<uint32_t>(tokens), 1u, 256u,
                                  rbufs, 3, rbytes, 1);
      }
      mtl::BufferArg fbufs[2] = {{0, out_f32}, {1, out_lat}};
      mtl::BytesArg fbytes[1] = {{2, &ep, sizeof(ep)}};
      const uint32_t fbx = static_cast<uint32_t>(backend::div_up(latent_dim, 256));
      return dispatch_nemochonk(stream, "nemochonk_f32_to_bf16_k", fbx, static_cast<uint32_t>(tokens), 256u, fbufs, 2,
                                fbytes, 1);
    }
    return resource_exhausted("nemochonk_mxfp4_moe_w2_reduce_colmajor: failed to allocate grouped scratch buffer");
  }

  {
    auto& cache = grouped_meta_cache();
    std::lock_guard<std::mutex> lock(cache.mu);
    cache.valid = false;
    cache.topk_valid = false;
  }

  const int k_grp = expert_hidden >> 5;
  int raw_splits = (tokens == 1) ? 2 : 1;
  if (const char* env_ks = std::getenv("TS_NEMOCHONK_W2_KSPLITS"); env_ks && *env_ks) {
    const int v = std::atoi(env_ks);
    if (v >= 1 && v <= 16) raw_splits = v;
  }
  int k_splits = std::min(backend::div_up(k_grp, 8), raw_splits);
  float* partial = static_cast<float*>(
      mtl::scratch_buffer(stream, "nemochonk_w2_partial", static_cast<size_t>(k_splits) * partial_bytes));
  if (!partial && k_splits > 1) {
    k_splits = 1;
    partial = static_cast<float*>(mtl::scratch_buffer(stream, "nemochonk_w2_partial", partial_bytes));
  }
  if (!partial) {
    return resource_exhausted("nemochonk_mxfp4_moe_w2_reduce_colmajor: failed to allocate %zu byte partial buffer",
                              partial_bytes);
  }

  const int32_t w_aligned4 = ((reinterpret_cast<uintptr_t>(w2_col_u8) & 3u) == 0u) ? 1 : 0;
  const int32_t sc_aligned8 = ((reinterpret_cast<uintptr_t>(w2_col_scale_u8) & 7u) == 0u) ? 1 : 0;
  const int n_tiles = backend::div_up(latent_dim, 128);
  struct {
    int32_t tokens, topk, latent_dim, expert_hidden, k_splits, w_aligned4, sc_aligned8;
  } sp{tokens, topk, latent_dim, expert_hidden, k_splits, w_aligned4, sc_aligned8};
  mtl::BufferArg pbufs[6] = {
      {0, mid},
      {1, w2_col_u8},
      {2, w2_col_scale_u8},
      {3, top_idx},
      {4, top_w},
      {5, partial},
  };
  mtl::BytesArg pbytes[1] = {{6, &sp, sizeof(sp)}};
  TS_RETURN_IF_ERROR(dispatch_nemochonk(stream, "nemochonk_mxfp4_w2_colmajor_sparse_k",
                                        static_cast<uint32_t>(k_splits * n_tiles), static_cast<uint32_t>(topk), 256u,
                                        pbufs, 6, pbytes, 1, static_cast<uint32_t>(tokens)));

  if (k_splits == 1) {
    if (rms_norm_w) {
      struct {
        int32_t ldo, tokens, topk, latent_dim;
        float rms_eps;
      } rp{ldo, tokens, topk, latent_dim, rms_eps};
      mtl::BufferArg rbufs[4] = {{0, partial}, {1, top_idx}, {2, rms_norm_w}, {3, out_lat}};
      mtl::BytesArg rbytes[1] = {{4, &rp, sizeof(rp)}};
      return dispatch_nemochonk(stream, "nemochonk_mxfp4_moe_w2_finalize_rmsnorm_k", static_cast<uint32_t>(tokens), 1u,
                                256u, rbufs, 4, rbytes, 1);
    }
    struct {
      int32_t ldo, tokens, topk, latent_dim, expert_hidden;
    } fp{ldo, tokens, topk, latent_dim, expert_hidden};
    mtl::BufferArg fbufs[3] = {{0, partial}, {1, top_idx}, {2, out_lat}};
    mtl::BytesArg fbytes[1] = {{3, &fp, sizeof(fp)}};
    const uint32_t fbx = static_cast<uint32_t>(backend::div_up(latent_dim, 256));
    return dispatch_nemochonk(stream, "nemochonk_mxfp4_moe_w2_finalize_k", fbx, static_cast<uint32_t>(tokens), 256u,
                              fbufs, 3, fbytes, 1);
  }

  struct {
    int32_t ldo, tokens, topk, latent_dim, k_splits;
    float rms_eps;
  } fp{ldo, tokens, topk, latent_dim, k_splits, rms_eps};
  if (rms_norm_w) {
    mtl::BufferArg rbufs[4] = {{0, partial}, {1, top_idx}, {2, rms_norm_w}, {3, out_lat}};
    mtl::BytesArg rbytes[1] = {{4, &fp, sizeof(fp)}};
    return dispatch_nemochonk(stream, "nemochonk_mxfp4_w2_colmajor_finalize_rmsnorm_k", static_cast<uint32_t>(tokens),
                              1u, 256u, rbufs, 4, rbytes, 1);
  }
  mtl::BufferArg fbufs[3] = {{0, partial}, {1, top_idx}, {2, out_lat}};
  mtl::BytesArg fbytes[1] = {{3, &fp, sizeof(fp)}};
  const uint32_t fbx = static_cast<uint32_t>(backend::div_up(latent_dim, 256));
  return dispatch_nemochonk(stream, "nemochonk_mxfp4_w2_colmajor_finalize_k", fbx, static_cast<uint32_t>(tokens), 256u,
                            fbufs, 3, fbytes, 1);
}

Status nemochonk_q8_0_linear_f32(backend::Stream& stream, const uint16_t* x, int ldx, const uint8_t* w_q8_0, float* out,
                                 int ldo, int tokens, int out_rows, int in_dim) {
  if (tokens <= 0 || out_rows <= 0 || in_dim <= 0) return Status::ok();
  if (!x || !w_q8_0 || !out || ldx < in_dim || ldo < out_rows || (in_dim & 31) != 0) {
    return invalid_argument("nemochonk_q8_0_linear_f32: invalid arguments (out_rows=%d in_dim=%d ldx=%d ldo=%d)",
                            out_rows, in_dim, ldx, ldo);
  }
  const int32_t x_aligned16 = ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u && (ldx & 7) == 0) ? 1 : 0;
  struct {
    int32_t ldx, ldo, tokens, out_rows, in_dim, x_aligned16;
  } p{ldx, ldo, tokens, out_rows, in_dim, x_aligned16};
  mtl::BufferArg bufs[3] = {{0, x}, {1, w_q8_0}, {2, out}};
  mtl::BytesArg bytes[1] = {{3, &p, sizeof(p)}};
  if (tokens == 1) {
    const uint32_t bx = static_cast<uint32_t>(backend::div_up(out_rows, 8));
    return dispatch_nemochonk(stream, "nemochonk_q8_0_linear_f32_t1_k", bx, 1u, 128u, bufs, 3, bytes, 1);
  }
  if (tokens >= 5) {
    const uint32_t bx = static_cast<uint32_t>(backend::div_up(out_rows, 8));
    const uint32_t by = static_cast<uint32_t>(backend::div_up(tokens, 8));
    return dispatch_nemochonk(stream, "nemochonk_q8_0_linear_f32_t8_k", bx, by, 128u, bufs, 3, bytes, 1);
  }
  const uint32_t bx = static_cast<uint32_t>(backend::div_up(out_rows, 8));
  const uint32_t by = static_cast<uint32_t>(backend::div_up(tokens, 4));
  return dispatch_nemochonk(stream, "nemochonk_q8_0_linear_f32_k", bx, by, 128u, bufs, 3, bytes, 1);
}

Status nemochonk_q8_0_split_linear_f32(backend::Stream& stream, const uint16_t* x, int ldx, const int8_t* w_codes,
                                       const uint16_t* w_scales, float* out, int ldo, int tokens, int out_rows,
                                       int in_dim) {
  if (tokens <= 0 || out_rows <= 0 || in_dim <= 0) return Status::ok();
  if (!x || !w_codes || !w_scales || !out || ldx < in_dim || ldo < out_rows || (in_dim & 31) != 0 ||
      (reinterpret_cast<uintptr_t>(w_codes) & 15u) != 0u) {
    return invalid_argument("nemochonk_q8_0_split_linear_f32: invalid arguments (out_rows=%d in_dim=%d ldx=%d ldo=%d)",
                            out_rows, in_dim, ldx, ldo);
  }
  const int32_t x_aligned16 = ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u && (ldx & 7) == 0) ? 1 : 0;
  struct {
    int32_t ldx, ldo, tokens, out_rows, in_dim, x_aligned16;
  } p{ldx, ldo, tokens, out_rows, in_dim, x_aligned16};
  mtl::BufferArg bufs[4] = {{0, x}, {1, w_codes}, {2, w_scales}, {3, out}};
  mtl::BytesArg bytes[1] = {{4, &p, sizeof(p)}};
  if (tokens == 1) {
    const uint32_t bx = static_cast<uint32_t>(backend::div_up(out_rows, 8));
    return dispatch_nemochonk(stream, "nemochonk_q8_0_split_linear_f32_t1_k", bx, 1u, 128u, bufs, 4, bytes, 1);
  }
  if (tokens >= 2) {
    const uint32_t bx = static_cast<uint32_t>(backend::div_up(out_rows, 64));
    const uint32_t by = static_cast<uint32_t>(backend::div_up(tokens, 8));
    return dispatch_nemochonk(stream, "nemochonk_q8_0_split_linear_f32_t8_k", bx, by, 128u, bufs, 4, bytes, 1);
  }
  const uint32_t bx = static_cast<uint32_t>(backend::div_up(out_rows, 16));
  const uint32_t by = static_cast<uint32_t>(backend::div_up(tokens, 4));
  return dispatch_nemochonk(stream, "nemochonk_q8_0_split_linear_f32_k", bx, by, 128u, bufs, 4, bytes, 1);
}

Status nemochonk_mtp_fuse_norm_concat(backend::Stream& stream, const uint16_t* e, int lde, const uint16_t* h, int ldh,
                                      const uint16_t* norm_e, const uint16_t* norm_h, uint16_t* out_concat, int tokens,
                                      int dim, float eps) {
  if (tokens <= 0 || dim <= 0) return Status::ok();
  if (!e || !h || !norm_e || !norm_h || !out_concat || lde < dim || ldh < dim) {
    return invalid_argument("nemochonk_mtp_fuse_norm_concat: invalid pointers or strides (lde=%d ldh=%d dim=%d)", lde,
                            ldh, dim);
  }
  struct {
    int32_t lde, ldh, tokens, dim;
    float eps;
  } p{lde, ldh, tokens, dim, eps};
  mtl::BufferArg bufs[5] = {{0, e}, {1, h}, {2, norm_e}, {3, norm_h}, {4, out_concat}};
  mtl::BytesArg bytes[1] = {{5, &p, sizeof(p)}};
  return dispatch_nemochonk(stream, "nemochonk_mtp_fuse_norm_concat_k", 2u, static_cast<uint32_t>(tokens), 256u, bufs,
                            5, bytes, 1);
}

Status nemochonk_dual_rmsnorm_bf16(backend::Stream& stream, const uint16_t* x, const uint16_t* w1, uint16_t* out1,
                                   const uint16_t* w2, uint16_t* out2, int tokens, int ld, int dim, float eps) {
  if (tokens <= 0 || dim <= 0) return Status::ok();
  if (!x || !w1 || !out1 || !w2 || !out2 || ld < dim) {
    return invalid_argument("nemochonk_dual_rmsnorm_bf16: invalid pointers or ld=%d dim=%d", ld, dim);
  }
  struct {
    int32_t ld, tokens, dim;
    float eps;
  } p{ld, tokens, dim, eps};
  mtl::BufferArg bufs[5] = {{0, x}, {1, w1}, {2, out1}, {3, w2}, {4, out2}};
  mtl::BytesArg bytes[1] = {{5, &p, sizeof(p)}};
  return dispatch_nemochonk(stream, "nemochonk_dual_rmsnorm_bf16_k", static_cast<uint32_t>(tokens), 1u, 256u, bufs, 5,
                            bytes, 1);
}

Status nemochonk_add_rmsnorm_bf16(backend::Stream& stream, uint16_t* inout_h, const uint16_t* u1,
                                  const uint16_t* u2_opt, const uint16_t* norm_w, uint16_t* out_norm, int tokens,
                                  int ld, int dim, float eps) {
  if (tokens <= 0 || dim <= 0) return Status::ok();
  if (!inout_h || !u1 || !norm_w || !out_norm || ld < dim) {
    return invalid_argument("nemochonk_add_rmsnorm_bf16: invalid pointers or ld=%d dim=%d", ld, dim);
  }
  struct {
    int32_t ld, tokens, dim, has_u2;
    float eps;
  } p{ld, tokens, dim, u2_opt ? 1 : 0, eps};
  mtl::BufferArg bufs[5] = {{0, inout_h}, {1, u1}, {2, u2_opt ? u2_opt : u1}, {3, norm_w}, {4, out_norm}};
  mtl::BytesArg bytes[1] = {{5, &p, sizeof(p)}};
  return dispatch_nemochonk(stream, "nemochonk_add_rmsnorm_bf16_k", static_cast<uint32_t>(tokens), 1u, 256u, bufs, 5,
                            bytes, 1);
}

Status nemochonk_layernorm(backend::Stream& stream, const uint16_t* x, int ldx, const uint16_t* weight,
                           const uint16_t* bias, uint16_t* out, int ldo, int tokens, int dim, float eps) {
  if (tokens <= 0 || dim <= 0) return Status::ok();
  if (!x || !out || ldx < dim || ldo < dim) {
    return invalid_argument("nemochonk_layernorm: invalid pointers or strides (ldx=%d ldo=%d dim=%d)", ldx, ldo, dim);
  }
  struct {
    int32_t ldx, ldo, tokens, dim, has_weight, has_bias;
    float eps;
  } p{ldx, ldo, tokens, dim, weight ? 1 : 0, bias ? 1 : 0, eps};
  mtl::BufferArg bufs[4] = {{0, x}, {1, weight}, {2, bias}, {3, out}};
  mtl::BytesArg bytes[1] = {{4, &p, sizeof(p)}};
  return dispatch_nemochonk(stream, "nemochonk_layernorm_k", static_cast<uint32_t>(tokens), 1u, 256u, bufs, 4, bytes,
                            1);
}

}  // namespace blocks
}  // namespace ts
