// DSpark block-diffusion GPU speculative drafter kernels (HIP + CUDA).
#include "blocks/dspark_ops.h"

#include <cmath>

#include "blocks/block_device.h"

namespace ts {
namespace blocks {
namespace dspark_detail {

TS_DEVICE float load_bf16(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }

struct DsparkInvFreq {
  float v[64];
};

static inline DsparkInvFreq compute_inv_freq(int head_dim, float rope_theta) {
  DsparkInvFreq out{};
  const int half_d = head_dim / 2;
  const double theta = static_cast<double>(rope_theta);
  for (int d = 0; d < half_d && d < 64; ++d) {
    out.v[d] = static_cast<float>(1.0 / std::pow(theta, static_cast<double>(2 * d) / static_cast<double>(head_dim)));
  }
  return out;
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) dspark_rmsnorm_kernel(
    const uint16_t* src, int ld_src, uint16_t* dst, int ld_dst, const float* gain, int width, float eps) {
  const int row_idx = static_cast<int>(ts_block_x());
  const int tid = static_cast<int>(ts_thread_x());
  const int lane = static_cast<int>(ts_lane());
  const int warp = static_cast<int>(ts_warp());
  constexpr int kWarps = 256 / TS_WARP_SIZE;

  const uint16_t* srow = src + static_cast<size_t>(row_idx) * ld_src;
  uint16_t* drow = dst + static_cast<size_t>(row_idx) * ld_dst;
  float ss = 0.0f;
  for (int i = tid; i < width; i += 256) {
    const float v = load_bf16(srow[i]);
    ss = fmaf(v, v, ss);
  }
  for (int off = TS_WARP_SIZE / 2; off > 0; off >>= 1) ss += ts_shfl_xor(ss, off);
  TS_SHARED float red[kWarps];
  if (lane == 0) red[warp] = ss;
  ts_barrier();
  float tot = 0.0f;
  for (int w = 0; w < kWarps; ++w) tot += red[w];
  const float inv = rsqrtf(tot / static_cast<float>(width) + eps);
  for (int i = tid; i < width; i += 256) {
    drow[i] = static_cast<uint16_t>(dev::to_bf16(load_bf16(srow[i]) * inv * gain[i]));
  }
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(128) dspark_scatter_ctx_kv_kernel(
    const uint16_t* k_in, const uint16_t* v_in, int ld_kv, const float* k_norm, uint16_t* k_ctx, uint16_t* v_ctx,
    const int32_t* tok_indices, const int32_t* dst_positions, int n_kv_heads, int head_dim, float eps,
    int max_ctx, DsparkInvFreq inv_freq) {
  const int idx = static_cast<int>(ts_block_x());
  const int kh = static_cast<int>(ts_block_y());
  const int d = static_cast<int>(ts_thread_x());
  const int lane = static_cast<int>(ts_lane());
  const int warp = static_cast<int>(ts_warp());
  const int nwarps = (head_dim + TS_WARP_SIZE - 1) / TS_WARP_SIZE;
  const int t = tok_indices[idx];
  const int pos = dst_positions[idx];
  if (t < 0 || pos < 0 || (max_ctx > 0 && pos >= max_ctx)) return;
  const int kv_dim = n_kv_heads * head_dim;
  const int half_d = head_dim / 2;

  const uint16_t* ksrc = k_in + static_cast<size_t>(t) * ld_kv + static_cast<size_t>(kh * head_dim);
  const uint16_t* vsrc = v_in + static_cast<size_t>(t) * ld_kv + static_cast<size_t>(kh * head_dim);
  uint16_t* kdst = k_ctx + static_cast<size_t>(pos) * kv_dim + static_cast<size_t>(kh * head_dim);
  uint16_t* vdst = v_ctx + static_cast<size_t>(pos) * kv_dim + static_cast<size_t>(kh * head_dim);

  const float kv = (d < head_dim) ? load_bf16(ksrc[d]) : 0.0f;
  float ws = kv * kv;
  for (int off = TS_WARP_SIZE / 2; off > 0; off >>= 1) ws += ts_shfl_xor(ws, off);
  TS_SHARED float red[4];
  TS_SHARED float sk[128];
  if (lane == 0 && warp < 4) red[warp] = ws;
  ts_barrier();
  float tot = 0.0f;
  for (int w = 0; w < nwarps; ++w) tot += red[w];
  const float inv = rsqrtf(tot / static_cast<float>(head_dim) + eps);
  if (d < head_dim) {
    sk[d] = kv * inv * k_norm[d];
    vdst[d] = vsrc[d];
  }
  ts_barrier();

  if (d < half_d) {
    const float angle = static_cast<float>(pos) * inv_freq.v[d];
    const float c = cosf(angle);
    const float sn = sinf(angle);
    const float a = sk[d];
    const float b = sk[d + half_d];
    kdst[d] = static_cast<uint16_t>(dev::to_bf16(a * c - b * sn));
    kdst[d + half_d] = static_cast<uint16_t>(dev::to_bf16(b * c + a * sn));
  }
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(128) dspark_blk_qk_norm_rope_kernel(
    uint16_t* q_blk, int ld_q, uint16_t* k_blk, int ld_kv, const float* q_norm, const float* k_norm, int ctx_len,
    int n_heads, int head_dim, float eps, DsparkInvFreq inv_freq) {
  const int t = static_cast<int>(ts_block_x());
  const int h = static_cast<int>(ts_block_y());
  const int d = static_cast<int>(ts_thread_x());
  const int lane = static_cast<int>(ts_lane());
  const int warp = static_cast<int>(ts_warp());
  const int nwarps = (head_dim + TS_WARP_SIZE - 1) / TS_WARP_SIZE;
  const int half_d = head_dim / 2;
  const int pos = ctx_len + t;
  const bool is_q = (h < n_heads);
  uint16_t* vec = is_q ? (q_blk + static_cast<size_t>(t) * ld_q + static_cast<size_t>(h * head_dim))
                       : (k_blk + static_cast<size_t>(t) * ld_kv + static_cast<size_t>((h - n_heads) * head_dim));
  const float* nw = is_q ? q_norm : k_norm;

  const float v = (d < head_dim) ? load_bf16(vec[d]) : 0.0f;
  float ws = v * v;
  for (int off = TS_WARP_SIZE / 2; off > 0; off >>= 1) ws += ts_shfl_xor(ws, off);
  TS_SHARED float red[4];
  TS_SHARED float sv[128];
  if (lane == 0 && warp < 4) red[warp] = ws;
  ts_barrier();
  float tot = 0.0f;
  for (int w = 0; w < nwarps; ++w) tot += red[w];
  const float inv = rsqrtf(tot / static_cast<float>(head_dim) + eps);
  if (d < head_dim) sv[d] = v * inv * nw[d];
  ts_barrier();

  if (d < half_d) {
    const float angle = static_cast<float>(pos) * inv_freq.v[d];
    const float c = cosf(angle);
    const float sn = sinf(angle);
    const float a = sv[d];
    const float b = sv[d + half_d];
    vec[d] = static_cast<uint16_t>(dev::to_bf16(a * c - b * sn));
    vec[d + half_d] = static_cast<uint16_t>(dev::to_bf16(b * c + a * sn));
  }
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(128) dspark_blk_gqa_sdpa_kernel(
    const uint16_t* q_blk, int ld_q, const uint16_t* k_blk, const uint16_t* v_blk, int ld_kv, const uint16_t* k_ctx,
    const uint16_t* v_ctx, uint16_t* att_out, int ld_out, int block_size, int ctx_len, int n_heads, int n_kv_heads,
    int head_dim, float scale) {
  const int t = static_cast<int>(ts_block_x());
  const int qh = static_cast<int>(ts_block_y());
  const int d = static_cast<int>(ts_thread_x());
  const int lane = static_cast<int>(ts_lane());
  const int warp = static_cast<int>(ts_warp());
  const int nwarps = (head_dim + TS_WARP_SIZE - 1) / TS_WARP_SIZE;
  const int gqa_rep = n_heads / n_kv_heads;
  const int kh = qh / gqa_rep;
  const int kv_dim = n_kv_heads * head_dim;
  const int total_k = ctx_len + block_size;

  const float qv = (d < head_dim) ? load_bf16(q_blk[static_cast<size_t>(t) * ld_q + static_cast<size_t>(qh * head_dim + d)]) : 0.0f;
  float m_i = -1e38f;
  float l_i = 0.0f;
  float acc = 0.0f;
  TS_SHARED float red[2][4];

  for (int kpos = 0; kpos < total_k; ++kpos) {
    float kv = 0.0f, vv = 0.0f;
    if (d < head_dim) {
      if (kpos < ctx_len) {
        const size_t off = static_cast<size_t>(kpos) * kv_dim + static_cast<size_t>(kh * head_dim + d);
        kv = load_bf16(k_ctx[off]);
        vv = load_bf16(v_ctx[off]);
      } else {
        const size_t off = static_cast<size_t>(kpos - ctx_len) * ld_kv + static_cast<size_t>(kh * head_dim + d);
        kv = load_bf16(k_blk[off]);
        vv = load_bf16(v_blk[off]);
      }
    }
    float psum = qv * kv;
    for (int off = TS_WARP_SIZE / 2; off > 0; off >>= 1) psum += ts_shfl_xor(psum, off);
    const int pb = kpos & 1;
    if (lane == 0 && warp < 4) red[pb][warp] = psum;
    ts_barrier();
    float dot = 0.0f;
    for (int w = 0; w < nwarps; ++w) dot += red[pb][w];
    const float score = dot * scale;

    const float new_m = (kpos == 0) ? score : fmaxf(m_i, score);
    const float alpha = (kpos == 0) ? 0.0f : expf(m_i - new_m);
    const float w = expf(score - new_m);
    acc = fmaf(w, vv, acc * alpha);
    l_i = fmaf(l_i, alpha, w);
    m_i = new_m;
  }

  if (d < head_dim) {
    att_out[static_cast<size_t>(t) * ld_out + static_cast<size_t>(qh * head_dim + d)] = dev::to_bf16(acc / l_i);
  }
}

__device__ inline float dspark_e4m3_to_f32(uint8_t b) {
  const int exp = (b >> 3) & 15;
  const int mant = b & 7;
  const float sign = (b & 0x80) ? -1.0f : 1.0f;
  return (exp == 0) ? (sign * ldexpf(static_cast<float>(mant), -9))
                    : (sign * ldexpf(static_cast<float>(8 + mant), exp - 10));
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) dspark_markov_w1_lookup_kernel(
    const uint8_t* __restrict__ data, const uint8_t* __restrict__ scales, float gscale, int table_dtype, int rows,
    int dim, int q8_group_size, const int32_t* __restrict__ tok_id_ptr, uint16_t* __restrict__ out) {
  static constexpr float kE2M1[16] = {
      0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
  };
  const int row = tok_id_ptr[0];
  for (int d = static_cast<int>(threadIdx.x); d < dim; d += 256) {
    if (row < 0 || row >= rows) {
      out[d] = 0;
      continue;
    }
    if (table_dtype == 2) {
      const uint8_t packed = data[static_cast<size_t>(row) * static_cast<size_t>(dim / 2) + static_cast<size_t>(d >> 1)];
      const uint32_t nib = (d & 1) ? ((packed >> 4) & 15u) : (packed & 15u);
      const uint8_t sb = scales[static_cast<size_t>(row) * static_cast<size_t>(dim / 16) + static_cast<size_t>(d >> 4)];
      out[d] = dev::to_bf16(kE2M1[nib] * dspark_e4m3_to_f32(sb) * gscale);
    } else if (table_dtype == 1) {
      const int groups = dim / q8_group_size;
      const int8_t qv = reinterpret_cast<const int8_t*>(data)[static_cast<size_t>(row) * static_cast<size_t>(dim) + static_cast<size_t>(d)];
      const float sc = reinterpret_cast<const float*>(scales)[static_cast<size_t>(row) * static_cast<size_t>(groups) + static_cast<size_t>(d / q8_group_size)];
      out[d] = dev::to_bf16(static_cast<float>(qv) * sc);
    } else {
      out[d] = reinterpret_cast<const uint16_t*>(data)[static_cast<size_t>(row) * static_cast<size_t>(dim) + static_cast<size_t>(d)];
    }
  }
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) dspark_capture_layer_kernel(
    const uint16_t* __restrict__ src, int ld_src, uint16_t* __restrict__ dst, int ld_dst, int capture_idx, int tokens,
    int width) {
  const int t = static_cast<int>(ts_block_y());
  const int c = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  if (t >= tokens || c >= width) return;
  dst[static_cast<size_t>(t) * static_cast<size_t>(ld_dst) +
      static_cast<size_t>(capture_idx) * static_cast<size_t>(width) + static_cast<size_t>(c)] =
      src[static_cast<size_t>(t) * static_cast<size_t>(ld_src) + static_cast<size_t>(c)];
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) dspark_gather_rows_kernel(
    const uint16_t* __restrict__ src, int ld_src, const int32_t* __restrict__ tok_indices, uint16_t* __restrict__ dst,
    int ld_dst, int count, int width) {
  const int i = static_cast<int>(ts_block_y());
  const int c = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  if (i >= count || c >= width) return;
  const int src_row = tok_indices[i];
  dst[static_cast<size_t>(i) * static_cast<size_t>(ld_dst) + static_cast<size_t>(c)] =
      (src_row >= 0) ? src[static_cast<size_t>(src_row) * static_cast<size_t>(ld_src) + static_cast<size_t>(c)]
                     : static_cast<uint16_t>(0);
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) dspark_grouped_conv_kernel(
    const uint16_t* __restrict__ x, int ld_x, const uint16_t* __restrict__ proj, int ld_proj,
    const uint16_t* __restrict__ base_kernel, const uint16_t* __restrict__ residual, int ld_res,
    uint16_t* __restrict__ out, int ld_out, int block_size, int hidden, int group_size, int num_groups, int taps,
    int side, int has_res) {
  const int t = static_cast<int>(ts_block_y());
  const int c = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  if (t >= block_size || c >= hidden) return;
  const int g = c / group_size;
  const int side_off = side * taps;
  const uint16_t* proj_row = proj + static_cast<size_t>(t) * static_cast<size_t>(ld_proj);
  float acc = 0.0f;
  for (int k = 0; k < taps; ++k) {
    if (t >= k) {
      const float bk = load_bf16(base_kernel[static_cast<size_t>(side_off + k) * static_cast<size_t>(hidden) +
                                             static_cast<size_t>(c)]);
      const float dk = load_bf16(proj_row[static_cast<size_t>(side_off + k) * static_cast<size_t>(num_groups) +
                                          static_cast<size_t>(g)]);
      const float xv = load_bf16(x[static_cast<size_t>(t - k) * static_cast<size_t>(ld_x) + static_cast<size_t>(c)]);
      acc = fmaf(bk + dk, xv, acc);
    }
  }
  if (has_res) {
    acc += load_bf16(residual[static_cast<size_t>(t) * static_cast<size_t>(ld_res) + static_cast<size_t>(c)]);
  }
  out[static_cast<size_t>(t) * static_cast<size_t>(ld_out) + static_cast<size_t>(c)] =
      static_cast<uint16_t>(dev::to_bf16(acc));
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) dspark_topk_f32_rows_kernel(
    const float* __restrict__ logits, int ld, int cols, int k, int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals) {
  constexpr int kWarps = 256 / TS_WARP_SIZE;
  const int row = static_cast<int>(ts_block_x());
  const int tid = static_cast<int>(ts_thread_x());
  const int lane = static_cast<int>(ts_lane());
  const int warp = static_cast<int>(ts_warp());

  float lv[32];
  int32_t li[32];
  for (int j = 0; j < k; ++j) {
    lv[j] = -INFINITY;
    li[j] = 0x7fffffff;
  }
  float min_v = -INFINITY;
  int32_t min_i = 0x7fffffff;
  int min_slot = 0;

  const float* rptr = logits + static_cast<size_t>(row) * static_cast<size_t>(ld);
  for (int c = tid; c < cols; c += 256) {
    const float v = rptr[c];
    const bool not_nan = ((__float_as_uint(v) & 0x7fffffffu) <= 0x7f800000u);
    if (not_nan && (v > min_v || (v == min_v && c < min_i))) {
      lv[min_slot] = v;
      li[min_slot] = c;
      float wv = lv[0];
      int32_t wi = li[0];
      int ws = 0;
      for (int j = 1; j < k; ++j) {
        if (lv[j] < wv || (lv[j] == wv && li[j] > wi)) {
          wv = lv[j];
          wi = li[j];
          ws = j;
        }
      }
      min_v = wv;
      min_i = wi;
      min_slot = ws;
    }
  }

  TS_SHARED float red_v[2][kWarps];
  TS_SHARED int32_t red_i[2][kWarps];

  for (int j = 0; j < k; ++j) {
    float bv = lv[0];
    int32_t bi = li[0];
    int bs = 0;
    for (int s = 1; s < k; ++s) {
      if (lv[s] > bv || (lv[s] == bv && li[s] < bi)) {
        bv = lv[s];
        bi = li[s];
        bs = s;
      }
    }
    float sm = bv;
    int32_t si = bi;
    for (int off = TS_WARP_SIZE / 2; off > 0; off >>= 1) {
      const float ov = ts_shfl_xor(sm, off);
      const int32_t oi = ts_shfl_xor(si, off);
      if (ov > sm || (ov == sm && oi < si)) {
        sm = ov;
        si = oi;
      }
    }
    const int pb = j & 1;
    if (lane == 0) {
      red_v[pb][warp] = sm;
      red_i[pb][warp] = si;
    }
    ts_barrier();

    float win_v = red_v[pb][0];
    int32_t win_i = red_i[pb][0];
    for (int w = 1; w < kWarps; ++w) {
      const float wv = red_v[pb][w];
      const int32_t wi = red_i[pb][w];
      if (wv > win_v || (wv == win_v && wi < win_i)) {
        win_v = wv;
        win_i = wi;
      }
    }
    if (tid == 0) {
      out_vals[static_cast<size_t>(row) * static_cast<size_t>(k) + static_cast<size_t>(j)] = win_v;
      out_ids[static_cast<size_t>(row) * static_cast<size_t>(k) + static_cast<size_t>(j)] =
          (win_i < cols) ? win_i : 0;
    }
    if (bi == win_i && win_i != 0x7fffffff) {
      lv[bs] = -INFINITY;
      li[bs] = 0x7fffffff;
    }
  }
}

}  // namespace dspark_detail

Status dspark_rmsnorm(backend::Stream& stream, const uint16_t* src, int ld_src, uint16_t* dst, int ld_dst,
                      const float* gain_f32, int tokens, int width, float eps) {
  if (tokens <= 0 || width <= 0) return Status::ok();
  return TS_LAUNCH(dspark_detail::dspark_rmsnorm_kernel, dim3(static_cast<unsigned>(tokens)), dim3(256), 0, stream,
                   src, ld_src, dst, ld_dst, gain_f32, width, eps);
}

Status dspark_rmsnorm_inplace(backend::Stream& stream, uint16_t* x, int ldx, const float* gain_f32, int tokens,
                              int width, float eps) {
  return dspark_rmsnorm(stream, x, ldx, x, ldx, gain_f32, tokens, width, eps);
}

Status dspark_scatter_ctx_kv(backend::Stream& stream, const uint16_t* k_in, const uint16_t* v_in, int ld_kv,
                             const float* k_norm_f32, uint16_t* k_ctx, uint16_t* v_ctx, const int32_t* tok_indices,
                             const int32_t* dst_positions, int count, int n_kv_heads, int head_dim, float eps,
                             float rope_theta, int max_ctx) {
  if (count <= 0 || n_kv_heads <= 0) return Status::ok();
  if (head_dim <= 0 || head_dim > 128)
    return unimplemented("dspark_scatter_ctx_kv: head_dim %d out of range (1..128)", head_dim);
  const unsigned bdim = static_cast<unsigned>(((head_dim + TS_WARP_SIZE - 1) / TS_WARP_SIZE) * TS_WARP_SIZE);
  const dspark_detail::DsparkInvFreq inv_freq = dspark_detail::compute_inv_freq(head_dim, rope_theta);
  return TS_LAUNCH(dspark_detail::dspark_scatter_ctx_kv_kernel,
                   dim3(static_cast<unsigned>(count), static_cast<unsigned>(n_kv_heads)), dim3(bdim), 0, stream, k_in,
                   v_in, ld_kv, k_norm_f32, k_ctx, v_ctx, tok_indices, dst_positions, n_kv_heads, head_dim, eps,
                   max_ctx, inv_freq);
}

Status dspark_blk_qk_norm_rope(backend::Stream& stream, uint16_t* q_blk, int ld_q, uint16_t* k_blk, int ld_kv,
                               const float* q_norm_f32, const float* k_norm_f32, int block_size, int ctx_len,
                               int n_heads, int n_kv_heads, int head_dim, float eps, float rope_theta) {
  if (block_size <= 0 || n_heads <= 0) return Status::ok();
  if (head_dim <= 0 || head_dim > 128)
    return unimplemented("dspark_blk_qk_norm_rope: head_dim %d out of range (1..128)", head_dim);
  const unsigned bdim = static_cast<unsigned>(((head_dim + TS_WARP_SIZE - 1) / TS_WARP_SIZE) * TS_WARP_SIZE);
  const dspark_detail::DsparkInvFreq inv_freq = dspark_detail::compute_inv_freq(head_dim, rope_theta);
  return TS_LAUNCH(dspark_detail::dspark_blk_qk_norm_rope_kernel,
                   dim3(static_cast<unsigned>(block_size), static_cast<unsigned>(n_heads + n_kv_heads)), dim3(bdim), 0,
                   stream, q_blk, ld_q, k_blk, ld_kv, q_norm_f32, k_norm_f32, ctx_len, n_heads, head_dim, eps,
                   inv_freq);
}

Status dspark_blk_gqa_sdpa(backend::Stream& stream, const uint16_t* q_blk, int ld_q, const uint16_t* k_blk,
                           const uint16_t* v_blk, int ld_kv, const uint16_t* k_ctx, const uint16_t* v_ctx,
                           uint16_t* att_out, int ld_out, int block_size, int ctx_len, int n_heads, int n_kv_heads,
                           int head_dim) {
  if (block_size <= 0 || n_heads <= 0) return Status::ok();
  if (head_dim <= 0 || head_dim > 128)
    return unimplemented("dspark_blk_gqa_sdpa: head_dim %d out of range (1..128)", head_dim);
  const unsigned bdim = static_cast<unsigned>(((head_dim + TS_WARP_SIZE - 1) / TS_WARP_SIZE) * TS_WARP_SIZE);
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  return TS_LAUNCH(dspark_detail::dspark_blk_gqa_sdpa_kernel,
                   dim3(static_cast<unsigned>(block_size), static_cast<unsigned>(n_heads)), dim3(bdim), 0, stream,
                   q_blk, ld_q, k_blk, v_blk, ld_kv, k_ctx, v_ctx, att_out, ld_out, block_size, ctx_len, n_heads,
                   n_kv_heads, head_dim, scale);
}

Status dspark_markov_w1_lookup(backend::Stream& stream, const void* data, const void* scales, float gscale,
                               int table_dtype, int rows, int dim, int q8_group_size, const int32_t* tok_id_ptr,
                               uint16_t* out) {
  if (dim <= 0) return Status::ok();
  const int gs = q8_group_size > 0 ? q8_group_size : 1;
  return TS_LAUNCH(dspark_detail::dspark_markov_w1_lookup_kernel, dim3(1), dim3(256), 0, stream,
                   static_cast<const uint8_t*>(data), static_cast<const uint8_t*>(scales ? scales : data), gscale,
                   table_dtype, rows, dim, gs, tok_id_ptr, out);
}

Status dspark_capture_layer(backend::Stream& stream, const uint16_t* src, int ld_src, uint16_t* dst, int ld_dst,
                            int capture_idx, int tokens, int width) {
  if (tokens <= 0 || width <= 0) return Status::ok();
  const unsigned gx = static_cast<unsigned>((width + 255) / 256);
  return TS_LAUNCH(dspark_detail::dspark_capture_layer_kernel, dim3(gx, static_cast<unsigned>(tokens)), dim3(256), 0,
                   stream, src, ld_src, dst, ld_dst, capture_idx, tokens, width);
}

Status dspark_gather_rows(backend::Stream& stream, const uint16_t* src, int ld_src, const int32_t* tok_indices,
                          uint16_t* dst, int ld_dst, int count, int width) {
  if (count <= 0 || width <= 0) return Status::ok();
  if (!src || !tok_indices || !dst) return invalid_argument("dspark_gather_rows: null pointer");
  const unsigned gx = static_cast<unsigned>((width + 255) / 256);
  return TS_LAUNCH(dspark_detail::dspark_gather_rows_kernel, dim3(gx, static_cast<unsigned>(count)), dim3(256), 0,
                   stream, src, ld_src, tok_indices, dst, ld_dst, count, width);
}

Status dspark_grouped_conv(backend::Stream& stream, const uint16_t* x, int ld_x, const uint16_t* proj, int ld_proj,
                           const uint16_t* base_kernel, const uint16_t* residual, int ld_res, uint16_t* out,
                           int ld_out, int block_size, int hidden, int conv_group_size, int conv_taps, int side) {
  if (block_size <= 0 || hidden <= 0) return Status::ok();
  if (!x || !proj || !base_kernel || !out) return invalid_argument("dspark_grouped_conv: null pointer");
  if (out == x) return invalid_argument("dspark_grouped_conv: out must not alias x");
  if (conv_group_size <= 0 || (hidden % conv_group_size) != 0)
    return invalid_argument("dspark_grouped_conv: hidden %d not divisible by group_size %d", hidden, conv_group_size);
  if (conv_taps <= 0 || (side != 0 && side != 1))
    return invalid_argument("dspark_grouped_conv: invalid taps=%d or side=%d", conv_taps, side);
  const int num_groups = hidden / conv_group_size;
  const unsigned gx = static_cast<unsigned>((hidden + 255) / 256);
  return TS_LAUNCH(dspark_detail::dspark_grouped_conv_kernel, dim3(gx, static_cast<unsigned>(block_size)), dim3(256), 0,
                   stream, x, ld_x, proj, ld_proj, base_kernel, residual ? residual : out, residual ? ld_res : ld_out,
                   out, ld_out, block_size, hidden, conv_group_size, num_groups, conv_taps, side, residual ? 1 : 0);
}

Status dspark_topk_f32_rows(backend::Stream& stream, const float* logits, int rows, int ld, int cols, int k,
                            int32_t* out_ids, float* out_vals) {
  if (rows <= 0) return Status::ok();
  if (!logits || !out_ids || !out_vals) return invalid_argument("dspark_topk_f32_rows: null pointer");
  if (k <= 0 || k > 32) return invalid_argument("dspark_topk_f32_rows: k=%d out of range [1, 32]", k);
  if (cols <= 0 || ld < cols) return invalid_argument("dspark_topk_f32_rows: invalid cols=%d ld=%d", cols, ld);
  return TS_LAUNCH(dspark_detail::dspark_topk_f32_rows_kernel, dim3(static_cast<unsigned>(rows)), dim3(256), 0, stream,
                   logits, ld, cols, k, out_ids, out_vals);
}

}  // namespace blocks
}  // namespace ts
