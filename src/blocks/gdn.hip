// Clean-room Gated DeltaNet (GDN) GPU kernels: causal depthwise conv1d + SiLU, and register-resident
// delta-rule state update + gated RMSNorm.
#include "blocks/gdn.h"

#include "blocks/block_device.h"

namespace ts {
namespace blocks {
namespace gdn_detail {

struct Params {
  const int32_t *row_seq, *row_ntok, *row_tok0;
  uint32_t* error;
  int max_seqs, rows;
  uint8_t* fixed_base;
  size_t fixed_stride;
  size_t conv_offset;
  size_t ssm_offset;
  uint8_t* save_steps;
  size_t save_step_stride;
  int save_max_steps;

  const uint16_t* conv_weight;
  const uint16_t* a_log_bf16;
  const float* a_log;
  const uint16_t* dt_bias;
  const float* dt_bias_f32;
  const uint16_t* norm_weight;
  const float* norm_weight_f32;

  uint16_t* qkv;
  int qkv_ld;
  const uint16_t* z;
  int z_ld;
  const uint16_t* a;
  int a_ld;
  const uint16_t* b;
  int b_ld;
  uint16_t* out;
  int out_ld;

  int k_heads, v_heads, head_dim, conv_kernel, qkv_dim;
  float rms_eps;
};

TS_DEVICE float load_bf16(uint16_t u) { return __uint_as_float(static_cast<uint32_t>(u) << 16); }

// Depthwise causal conv1d (kernel = 4) + SiLU, updating the 3-frame ring state per sequence in-place.
// Grid: (div_up(qkv_dim, 256), rows), Block: 256.
TS_GLOBAL void TS_LAUNCH_BOUNDS(256) gdn_conv1d_silu_kernel(Params p) {
  const int c = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  const int row = static_cast<int>(ts_block_y());
  if (c >= p.qkv_dim || row >= p.rows) return;
  const int seq = p.row_seq[row];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int ntok = p.row_ntok[row];
  if (ntok <= 0) return;
  const int tok0 = p.row_tok0[row];

  uint16_t* state = reinterpret_cast<uint16_t*>(p.fixed_base + static_cast<size_t>(seq) * p.fixed_stride + p.conv_offset);
  const uint16_t* w = p.conv_weight + static_cast<size_t>(c) * 4;
  const float w0 = load_bf16(w[0]);
  const float w1 = load_bf16(w[1]);
  const float w2 = load_bf16(w[2]);
  const float w3 = load_bf16(w[3]);

  // conv_state is stored [3][qkv_dim] (oldest at 0, newest at 2).
  float s0 = load_bf16(state[0 * p.qkv_dim + c]);
  float s1 = load_bf16(state[1 * p.qkv_dim + c]);
  float s2 = load_bf16(state[2 * p.qkv_dim + c]);

  for (int t = 0; t < ntok; ++t) {
    uint16_t* dst = p.qkv + static_cast<size_t>(tok0 + t) * p.qkv_ld + c;
    const float x = load_bf16(*dst);
    const float y = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, w3 * x)));
    *dst = static_cast<uint16_t>(dev::to_bf16(dev::silu(y)));
    s0 = s1;
    s1 = s2;
    s2 = x;
    if (p.save_steps && row == 0 && t < p.save_max_steps) {
      uint16_t* ckpt = reinterpret_cast<uint16_t*>(p.save_steps + static_cast<size_t>(t) * p.save_step_stride + p.conv_offset);
      ckpt[0 * p.qkv_dim + c] = static_cast<uint16_t>(dev::to_bf16(s0));
      ckpt[1 * p.qkv_dim + c] = static_cast<uint16_t>(dev::to_bf16(s1));
      ckpt[2 * p.qkv_dim + c] = static_cast<uint16_t>(dev::to_bf16(s2));
    }
  }

  state[0 * p.qkv_dim + c] = static_cast<uint16_t>(dev::to_bf16(s0));
  state[1 * p.qkv_dim + c] = static_cast<uint16_t>(dev::to_bf16(s1));
  state[2 * p.qkv_dim + c] = static_cast<uint16_t>(dev::to_bf16(s2));
}

// Register-resident delta-rule recurrence + fused gated RMSNorm for head_dim == 128.
// Grid: (v_heads, rows), Block: 128 (4 warps; thread dv owns column dv of S[128][128]).
TS_GLOBAL void TS_LAUNCH_BOUNDS(128) gdn_recurrence_128_kernel(Params p) {
  constexpr int D = 128;
  constexpr int kWarps = D / TS_WARP_SIZE;
  TS_SHARED float q_s[D];
  TS_SHARED float k_s[D];
  TS_SHARED float red[kWarps];

  const int hv = static_cast<int>(ts_block_x());
  const int row = static_cast<int>(ts_block_y());
  const int dv = static_cast<int>(ts_thread_x());
  const int lane = dv & 31, warp = dv >> 5;
  if (hv >= p.v_heads || row >= p.rows) return;
  const int seq = p.row_seq[row];
  if (seq < 0 || seq >= p.max_seqs) return;
  const int ntok = p.row_ntok[row];
  if (ntok <= 0) return;
  const int tok0 = p.row_tok0[row];

  const int gqa = p.v_heads / p.k_heads;
  const int hk = hv / gqa;
  const int q_base = hk * D;
  const int k_base = (p.k_heads + hk) * D;
  const int v_base = (2 * p.k_heads + hv) * D;

  const float a_log_val = p.a_log ? p.a_log[hv] : load_bf16(p.a_log_bf16[hv]);
  const float neg_exp_a = -expf(a_log_val);
  const float dt_b = p.dt_bias_f32 ? p.dt_bias_f32[hv] : load_bf16(p.dt_bias[hv]);
  const float norm_w = p.norm_weight_f32 ? p.norm_weight_f32[dv] : load_bf16(p.norm_weight[dv]);
  const float q_scale = 0.08838834764831845f;  // 1 / sqrt(128)

  float* s_ptr = reinterpret_cast<float*>(p.fixed_base + static_cast<size_t>(seq) * p.fixed_stride + p.ssm_offset) +
                 static_cast<size_t>(hv) * D * D;

  // Load column dv of S[128][128] once into registers.
  float S[D];
#pragma unroll 8
  for (int dk = 0; dk < D; ++dk) S[dk] = s_ptr[dk * D + dv];

  for (int t = 0; t < ntok; ++t) {
    const size_t ti = static_cast<size_t>(tok0 + t);
    const uint16_t* qkv_t = p.qkv + ti * p.qkv_ld;
    const float q_raw = load_bf16(qkv_t[q_base + dv]);
    const float k_raw = load_bf16(qkv_t[k_base + dv]);
    const float v_val = load_bf16(qkv_t[v_base + dv]);

    // L2-normalize q and k across the 128 channels.
    float q_sq = ts_warp_sum(q_raw * q_raw);
    if (lane == 0) red[warp] = q_sq;
    ts_barrier();
    float q_tot = red[0] + red[1] + red[2] + red[3];
    const float q_inv = rsqrtf(q_tot + 1e-6f) * q_scale;
    ts_barrier();

    float k_sq = ts_warp_sum(k_raw * k_raw);
    if (lane == 0) red[warp] = k_sq;
    ts_barrier();
    float k_tot = red[0] + red[1] + red[2] + red[3];
    const float k_inv = rsqrtf(k_tot + 1e-6f);

    q_s[dv] = q_raw * q_inv;
    k_s[dv] = k_raw * k_inv;
    ts_barrier();

    const float a_in = load_bf16(p.a[ti * p.a_ld + hv]) + dt_b;
    const float sp = a_in > 20.0f ? a_in : log1pf(expf(a_in));  // numerically stable softplus
    const float decay = expf(neg_exp_a * sp);
    const float b_in = load_bf16(p.b[ti * p.b_ld + hv]);
    const float beta = 1.0f / (1.0f + expf(-b_in));

    float v_pred = 0.0f;
#pragma unroll 8
    for (int dk = 0; dk < D; ++dk) {
      S[dk] *= decay;
      v_pred = fmaf(S[dk], k_s[dk], v_pred);
    }

    const float delta = beta * (v_val - v_pred);
    float y_val = 0.0f;
#pragma unroll 8
    for (int dk = 0; dk < D; ++dk) {
      S[dk] = fmaf(k_s[dk], delta, S[dk]);
      y_val = fmaf(S[dk], q_s[dk], y_val);
    }

    // Fused Gated RMSNorm: RMSNorm(y) * norm_weight * silu(z).
    float y_sq = ts_warp_sum(y_val * y_val);
    if (lane == 0) red[warp] = y_sq;
    ts_barrier();
    const float y_tot = red[0] + red[1] + red[2] + red[3];
    const float y_inv = rsqrtf(y_tot * (1.0f / static_cast<float>(D)) + p.rms_eps);
    const float z_val = load_bf16(p.z[ti * p.z_ld + hv * D + dv]);
    const float gated = (y_val * y_inv * norm_w) * dev::silu(z_val);
    p.out[ti * p.out_ld + hv * D + dv] = static_cast<uint16_t>(dev::to_bf16(gated));
    if (p.save_steps && row == 0 && t < p.save_max_steps) {
      float* ckpt = reinterpret_cast<float*>(p.save_steps + static_cast<size_t>(t) * p.save_step_stride + p.ssm_offset) +
                    static_cast<size_t>(hv) * D * D;
#pragma unroll 8
      for (int dk = 0; dk < D; ++dk) ckpt[dk * D + dv] = S[dk];
    }
    ts_barrier();
  }

  // Write updated column dv of S[128][128] back once.
#pragma unroll 8
  for (int dk = 0; dk < D; ++dk) s_ptr[dk * D + dv] = S[dk];
}

struct GateParams {
  uint16_t* y;
  int ldy;
  const uint16_t* gate;
  int ldg;
  int tokens;
  int width;
};

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) silu_gate_kernel(GateParams p) {
  const int i = static_cast<int>(ts_block_x()) * 256 + static_cast<int>(ts_thread_x());
  const int t = static_cast<int>(ts_block_y());
  if (i >= p.width || t >= p.tokens) return;
  uint16_t* yp = p.y + static_cast<size_t>(t) * p.ldy + i;
  const float yv = load_bf16(*yp);
  const float gv = load_bf16(p.gate[static_cast<size_t>(t) * p.ldg + i]);
  const float sig = 1.0f / (1.0f + expf(-gv));
  *yp = static_cast<uint16_t>(dev::to_bf16(yv * sig));
}

TS_GLOBAL void TS_LAUNCH_BOUNDS(256) argmax_f32_kernel(const float* logits, int n, int32_t* out_id) {
  TS_SHARED float s_val[8];
  TS_SHARED int32_t s_idx[8];
  const int tid = static_cast<int>(ts_thread_x());
  const int lane = tid & 31, warp = tid >> 5;
  float best_v = -INFINITY;
  int32_t best_i = 0;
  for (int i = tid; i < n; i += 256) {
    const float v = logits[i];
    if (v > best_v || (v == best_v && i < best_i)) {
      best_v = v;
      best_i = i;
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = ts_shfl_xor(best_v, off);
    const int32_t oi = ts_shfl_xor(best_i, off);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    s_val[warp] = best_v;
    s_idx[warp] = best_i;
  }
  ts_barrier();
  if (tid == 0) {
    float fv = s_val[0];
    int32_t fi = s_idx[0];
    for (int w = 1; w < 8; ++w) {
      if (s_val[w] > fv || (s_val[w] == fv && s_idx[w] < fi)) {
        fv = s_val[w];
        fi = s_idx[w];
      }
    }
    *out_id = fi;
  }
}

}  // namespace gdn_detail

Status gdn_forward(backend::Stream& stream, const GdnArgs& a) {
  const GdnShape& s = a.shape;
  if (s.head_dim != 128 || s.conv_kernel != 4 || s.k_heads < 1 || s.v_heads < 1 || s.v_heads % s.k_heads != 0)
    return unimplemented("gdn: supported head_dim=128, conv_kernel=4, v_heads multiple of k_heads");
  if (!a.fixed_data || !a.conv_weight || (!a.a_log && !a.a_log_bf16) || (!a.dt_bias && !a.dt_bias_f32) ||
      (!a.norm_weight && !a.norm_weight_f32) || !a.qkv || !a.z || !a.a || !a.b || !a.out)
    return invalid_argument("gdn: missing required buffer");
  if (a.step.rows < 1 || a.step.tokens < 1) return invalid_argument("gdn: empty step");

  gdn_detail::Params p{};
  p.row_seq = a.step.row_seq;
  p.row_ntok = a.step.row_ntok;
  p.row_tok0 = a.step.row_tok0;
  p.error = a.seqs.error;
  p.max_seqs = a.seqs.max_seqs;
  p.rows = a.step.rows;
  p.fixed_base = static_cast<uint8_t*>(a.fixed_data);
  p.fixed_stride = a.fixed_stride;
  p.conv_offset = a.layer_state_offset;
  p.ssm_offset = a.layer_state_offset + ((s.conv_state_bytes() + 255) / 256 * 256);
  p.save_steps = static_cast<uint8_t*>(a.save_steps);
  p.save_step_stride = a.save_step_stride;
  p.save_max_steps = a.save_max_steps;
  p.conv_weight = a.conv_weight;
  p.a_log_bf16 = a.a_log_bf16;
  p.a_log = a.a_log;
  p.dt_bias = a.dt_bias;
  p.dt_bias_f32 = a.dt_bias_f32;
  p.norm_weight = a.norm_weight;
  p.norm_weight_f32 = a.norm_weight_f32;
  p.qkv = a.qkv;
  p.qkv_ld = a.qkv_ld;
  p.z = a.z;
  p.z_ld = a.z_ld;
  p.a = a.a;
  p.a_ld = a.a_ld;
  p.b = a.b;
  p.b_ld = a.b_ld;
  p.out = a.out;
  p.out_ld = a.out_ld;
  p.k_heads = s.k_heads;
  p.v_heads = s.v_heads;
  p.head_dim = s.head_dim;
  p.conv_kernel = s.conv_kernel;
  p.qkv_dim = s.qkv_dim();
  p.rms_eps = s.rms_eps;

  const unsigned conv_blocks = static_cast<unsigned>(backend::div_up(p.qkv_dim, 256));
  TS_RETURN_IF_ERROR(TS_LAUNCH(gdn_detail::gdn_conv1d_silu_kernel, dim3(conv_blocks, static_cast<unsigned>(p.rows)), dim3(256), 0, stream, p));
  return TS_LAUNCH(gdn_detail::gdn_recurrence_128_kernel, dim3(static_cast<unsigned>(p.v_heads), static_cast<unsigned>(p.rows)), dim3(128), 0, stream, p);
}

Status apply_silu_gate(backend::Stream& stream, uint16_t* y, int ldy, const uint16_t* gate, int ldg, int tokens, int width) {
  if (!y || !gate || tokens < 1 || width < 1 || ldy < width || ldg < width)
    return invalid_argument("apply_silu_gate: bad arguments");
  const gdn_detail::GateParams p{y, ldy, gate, ldg, tokens, width};
  const unsigned bx = static_cast<unsigned>(backend::div_up(width, 256));
  return TS_LAUNCH(gdn_detail::silu_gate_kernel, dim3(bx, static_cast<unsigned>(tokens)), dim3(256), 0, stream, p);
}

Status argmax_f32(backend::Stream& stream, const float* logits, int n, int32_t* out_id) {
  if (!logits || n < 1 || !out_id) return invalid_argument("argmax_f32: bad arguments");
  return TS_LAUNCH(gdn_detail::argmax_f32_kernel, dim3(1), dim3(256), 0, stream, logits, n, out_id);
}

}  // namespace blocks
}  // namespace ts
