#include "lm/hybrid_forward.h"

#include <algorithm>
#include <string>

#include "blocks/embed.h"
#include "blocks/head.h"
#include "blocks/linear.h"
#include "blocks/mhc.h"
#include "blocks/mlp.h"
#include "blocks/norm.h"
#include "blocks/nvfp4.h"

namespace ts {
namespace lm {

namespace {

using kernels::dense::DType;

int up64(int n) { return (n + 63) / 64 * 64; }

Status want(const blocks::MatrixDesc& m, int n, int k, const std::string& what) {
  TS_RETURN_IF_ERROR(blocks::check_matrix(m, what.c_str()));
  if (m.n != n || m.k != k)
    return invalid_argument("%s is [%d, %d], the model needs [%d, %d]", what.c_str(), m.n, m.k, n, k);
  return Status::ok();
}

}  // namespace

HybridForward::HybridForward(HybridModel model, backend::Buffer image, std::unique_ptr<Attention> attention,
                             std::unique_ptr<blocks::QwenVisionEncoder> vision)
    : m_(std::move(model)), image_(std::move(image)), attention_(std::move(attention)), vision_(std::move(vision)) {
  ld_ = up64(m_.width);
  const int q_width = m_.attention.out_width();
  const int kv_width = m_.attention.kv_heads * m_.attention.head_dim;
  ld_qkv_ = up64((m_.attn_output_gate ? 2 * q_width : q_width) + 2 * kv_width);
  ld_att_ = up64(std::max(q_width, m_.gdn.v_dim()));
  ld_mlp_ = up64(m_.ffn);
  ld_logits_ = up64(m_.head_rows);
  ld_gdn_qkv_ = up64(m_.gdn.qkv_dim());
  ld_gdn_v_ = up64(m_.gdn.v_dim());
  ld_gdn_ab_ = up64(m_.gdn.v_heads);
  ld_gdn_qkvz_ = up64(m_.gdn.qkv_dim() + m_.gdn.v_dim());
  ld_gdn_ab2_ = up64(2 * m_.gdn.v_heads);
}

Result<std::unique_ptr<HybridForward>> HybridForward::create(HybridModel m, backend::Buffer image,
                                                             std::unique_ptr<Attention> attention,
                                                             std::unique_ptr<blocks::QwenVisionEncoder> vision) {
  if (!attention) return invalid_argument("hybrid model: no attention");
  if (m.width < 1 || m.ffn < 1 || m.embed_rows < 1 || m.sample_rows < 1 || m.head_rows < m.sample_rows ||
      m.head_rows > m.embed_rows || m.layers.empty())
    return invalid_argument("hybrid model: invalid dimensions");
  if (!m.embedding || !m.final_norm) return invalid_argument("hybrid model: no embedding or final norm");
  TS_RETURN_IF_ERROR(want(m.head, m.embed_rows, m.width, "head"));

  const int Q = m.attention.out_width();
  const int K = m.attention.kv_heads * m.attention.head_dim;
  const int Q_out = m.attn_output_gate ? 2 * Q : Q;
  const int gdn_qkv = m.gdn.qkv_dim();
  const int gdn_v = m.gdn.v_dim();
  int n_gdn = 0, n_kv = 0;

  for (size_t l = 0; l < m.layers.size(); ++l) {
    const HybridLayer& d = m.layers[l];
    const std::string p = "layer " + std::to_string(l) + " ";
    if (!d.input_norm || !d.post_norm) return invalid_argument("%snorm missing", p.c_str());
    if (d.is_linear) {
      TS_RETURN_IF_ERROR(want(d.in_proj_qkv, gdn_qkv, m.width, p + "in_proj_qkv"));
      TS_RETURN_IF_ERROR(want(d.in_proj_z, gdn_v, m.width, p + "in_proj_z"));
      TS_RETURN_IF_ERROR(want(d.in_proj_a, m.gdn.v_heads, m.width, p + "in_proj_a"));
      TS_RETURN_IF_ERROR(want(d.in_proj_b, m.gdn.v_heads, m.width, p + "in_proj_b"));
      TS_RETURN_IF_ERROR(want(d.out_proj, m.width, gdn_v, p + "out_proj"));
      if (!d.conv_weight || (!d.a_log_bf16 && !d.a_log_f32) || (!d.dt_bias_bf16 && !d.dt_bias_f32) ||
          (!d.gdn_norm_bf16 && !d.gdn_norm_f32))
        return invalid_argument("%sgdn weights missing", p.c_str());
      ++n_gdn;
    } else {
      TS_RETURN_IF_ERROR(want(d.q, Q_out, m.width, p + "q"));
      TS_RETURN_IF_ERROR(want(d.k, K, m.width, p + "k"));
      TS_RETURN_IF_ERROR(want(d.v, K, m.width, p + "v"));
      TS_RETURN_IF_ERROR(want(d.o, m.width, Q, p + "o"));
      if (!d.q_norm || !d.k_norm) return invalid_argument("%sq/k norm missing", p.c_str());
      ++n_kv;
    }
    TS_RETURN_IF_ERROR(want(d.gate, m.ffn, m.width, p + "gate"));
    TS_RETURN_IF_ERROR(want(d.up, m.ffn, m.width, p + "up"));
    TS_RETURN_IF_ERROR(want(d.down, m.width, m.ffn, p + "down"));
  }
  if (!m.visits.empty()) {
    n_gdn = 0;
    n_kv = 0;
    for (const HybridVisit& v : m.visits) {
      if (v.layer < 0 || v.layer >= static_cast<int>(m.layers.size()))
        return invalid_argument("hybrid model: visit layer %d out of range", v.layer);
      if (m.layers[static_cast<size_t>(v.layer)].is_linear) ++n_gdn;
      else ++n_kv;
    }
  }
  const int expected_kv = n_kv + (m.mtp.present ? 1 : 0);
  if (m.state.kv.layers != expected_kv)
    return invalid_argument("hybrid model: KV layers %d != %d expected", m.state.kv.layers, expected_kv);
  if (m.state.fixed.bytes_per_seq < static_cast<size_t>(n_gdn) * m.gdn.layer_state_bytes())
    return invalid_argument("hybrid model: fixed state %zu bytes < needed %zu", m.state.fixed.bytes_per_seq,
                            static_cast<size_t>(n_gdn) * m.gdn.layer_state_bytes());
  if (m.mtp.present) {
    if (!m.mtp.pre_fc_norm_embed || !m.mtp.pre_fc_norm_hidden || !m.mtp.norm)
      return invalid_argument("hybrid model: MTP norm missing");
    TS_RETURN_IF_ERROR(want(m.mtp.fc, m.width, 2 * m.width, "mtp.fc"));
    TS_RETURN_IF_ERROR(want(m.mtp.layer.q, Q_out, m.width, "mtp.q"));
    TS_RETURN_IF_ERROR(want(m.mtp.layer.k, K, m.width, "mtp.k"));
    TS_RETURN_IF_ERROR(want(m.mtp.layer.v, K, m.width, "mtp.v"));
    TS_RETURN_IF_ERROR(want(m.mtp.layer.o, m.width, Q, "mtp.o"));
    TS_RETURN_IF_ERROR(want(m.mtp.layer.gate, m.ffn, m.width, "mtp.gate"));
    TS_RETURN_IF_ERROR(want(m.mtp.layer.up, m.ffn, m.width, "mtp.up"));
    TS_RETURN_IF_ERROR(want(m.mtp.layer.down, m.width, m.ffn, "mtp.down"));
  }
  return std::unique_ptr<HybridForward>(
      new HybridForward(std::move(m), std::move(image), std::move(attention), std::move(vision)));
}

ModelShape HybridForward::shape() const { return {m_.embed_rows, m_.sample_rows, ld_logits_}; }

Status HybridForward::allocate(backend::Device& dev, backend::Stream& stream, const Limits& l) {
  if (l.max_tokens < 1 || l.max_rows < 1) return invalid_argument("hybrid model: no tokens or rows");
  dev_ = &dev;
  limits_ = l;
  const size_t T = static_cast<size_t>(l.max_tokens);
  const size_t ld = static_cast<size_t>(ld_);
  TS_ASSIGN_OR_RETURN(x_, dev.alloc(T * ld * (m_.residual_f32 ? 4 : 2)));
  TS_ASSIGN_OR_RETURN(h_, dev.alloc(T * ld * 2));
  TS_ASSIGN_OR_RETURN(qkv_, dev.alloc(T * static_cast<size_t>(ld_qkv_) * 2));
  TS_ASSIGN_OR_RETURN(att_, dev.alloc(T * static_cast<size_t>(ld_att_) * 2));
  TS_ASSIGN_OR_RETURN(mlp_, dev.alloc(T * static_cast<size_t>(ld_mlp_) * 2));
  TS_ASSIGN_OR_RETURN(head_h_, dev.alloc(static_cast<size_t>(l.max_rows) * ld * 2));
  TS_ASSIGN_OR_RETURN(gdn_qkv_, dev.alloc(T * static_cast<size_t>(ld_gdn_qkvz_) * 2));
  TS_ASSIGN_OR_RETURN(gdn_z_, dev.alloc(T * static_cast<size_t>(ld_gdn_v_) * 2));
  TS_ASSIGN_OR_RETURN(gdn_a_, dev.alloc(T * static_cast<size_t>(ld_gdn_ab2_) * 2));
  TS_ASSIGN_OR_RETURN(gdn_b_, dev.alloc(T * static_cast<size_t>(ld_gdn_ab_) * 2));
  const bool has_mhc = std::any_of(m_.layers.begin(), m_.layers.end(),
                                   [](const HybridLayer& ly) { return ly.mhc_attn_w != nullptr; });
  if (has_mhc) {
    TS_ASSIGN_OR_RETURN(mhc_res_, dev.alloc(T * 2 * ld * 2));
    TS_ASSIGN_OR_RETURN(mhc_branch_, dev.alloc(T * ld * 2));
    TS_ASSIGN_OR_RETURN(mhc_out_, dev.alloc(T * ld * 2));
    TS_ASSIGN_OR_RETURN(mhc_state_, dev.alloc(T * 6 * 4));
  }
  if (m_.mtp.present) {
    const size_t elem = m_.residual_f32 ? 4 : 2;
    const size_t max_b = static_cast<size_t>(std::max(1, l.max_rows));
    TS_ASSIGN_OR_RETURN(last_hidden_, dev.alloc(static_cast<size_t>(std::max(1, l.max_seqs)) * ld * elem));
    TS_ASSIGN_OR_RETURN(mtp_x_, dev.alloc(max_b * ld * elem));
    TS_ASSIGN_OR_RETURN(mtp_e_, dev.alloc(max_b * ld * elem));
    TS_ASSIGN_OR_RETURN(mtp_concat_, dev.alloc(max_b * 2 * ld * 2));
  }
  return attention_->allocate(dev, stream, m_.attention, m_.state.kv, l).with_context("attention");
}

Status HybridForward::forward(backend::Stream& s, const ForwardArgs& a) {
  if (!x_.valid()) return internal_error("hybrid model: not allocated");
  if (a.step.tokens < 1 || a.step.tokens > limits_.max_tokens || a.step.rows > limits_.max_rows)
    return invalid_argument("hybrid model: step of %d tokens, %d rows exceeds %d, %d", a.step.tokens, a.step.rows,
                            limits_.max_tokens, limits_.max_rows);
  blocks::EmbedArgs e;
  e.table = m_.embedding;
  e.table_rows = m_.embed_rows;
  e.width = m_.width;
  e.table_q8_0 = m_.embedding_q8_0;
  e.step = a.step;
  e.seqs = a.seqs;
  e.embed_table = a.embed_table;
  e.embed_rows = a.embed_rows;
  e.embed_ld = a.embed_ld;
  e.x = x_.data();
  e.x_type = m_.residual_f32 ? DType::kF32 : DType::kBF16;
  e.ldx = ld_;
  TS_RETURN_IF_ERROR(blocks::embed(s, e).with_context("embedding"));

  if (!m_.visits.empty()) {
    for (size_t vi = 0; vi < m_.visits.size(); ++vi) {
      const HybridVisit& v = m_.visits[vi];
      TS_RETURN_IF_ERROR(run_layer(s, a, m_.layers[static_cast<size_t>(v.layer)], v.sub_index, x_)
                             .with_context("visit " + std::to_string(vi)));
    }
  } else {
    for (size_t l = 0; l < m_.layers.size(); ++l)
      TS_RETURN_IF_ERROR(run_layer(s, a, m_.layers[l], m_.layers[l].sub_index, x_).with_context("layer " + std::to_string(l)));
  }

  return a.logits ? head(s, a) : Status::ok();
}

Status HybridForward::run_layer(backend::Stream& s, const ForwardArgs& a, const HybridLayer& d, int sub_index,
                                backend::Buffer& x_buf) {
  const DType xt = m_.residual_f32 ? DType::kF32 : DType::kBF16;
  const bool use_mhc = d.mhc_attn_w != nullptr && d.mhc_ffn_w != nullptr;
  auto norm_from = [&](const void* src, DType src_t, const uint16_t* gain) {
    blocks::NormArgs n;
    n.x = src;
    n.x_type = src_t;
    n.ldx = ld_;
    n.gain = gain;
    n.width = m_.width;
    n.eps = static_cast<float>(m_.rms_eps);
    n.gain_bias = m_.norm_gain_bias;
    n.step = a.step;
    n.seqs = a.seqs;
    n.h = h_.as<uint16_t>();
    n.ldh = ld_;
    Status nst;
    if (blocks::nvfp4_rmsnorm_quant(s, n, &nst)) return nst;
    return blocks::rmsnorm(s, n);
  };
  auto norm = [&](const uint16_t* gain) { return norm_from(x_buf.data(), xt, gain); };
  auto linear = [&](const blocks::MatrixDesc& w, const uint16_t* in, int ld_in, void* out, DType type, int ld_out,
                    bool residual) {
    blocks::LinearArgs l;
    l.w = w;
    l.x = in;
    l.ldx = ld_in;
    l.tokens = a.step.tokens;
    l.y = out;
    l.y_type = type;
    l.ldy = ld_out;
    if (residual) {
      l.residual = out;
      l.ld_residual = ld_out;
    }
    return blocks::linear(s, l);
  };

  if (use_mhc) {
    if (d.mhc_enter) {
      TS_RETURN_IF_ERROR(blocks::mhc_enter(s, x_buf.as<uint16_t>(), mhc_res_.as<uint16_t>(), a.step.tokens, m_.width, ld_)
                             .with_context("mhc_enter"));
    }
    const uint16_t* prev_ffn_out = d.mhc_enter ? nullptr : mhc_out_.as<uint16_t>();
    TS_RETURN_IF_ERROR(blocks::mhc_route_norm(s, mhc_res_.as<uint16_t>(), prev_ffn_out, d.mhc_attn_w, d.mhc_attn_b,
                                              mhc_state_.as<float>(), d.input_norm, h_.as<uint16_t>(), a.step.tokens,
                                              m_.width, ld_, m_.mhc_iterations, m_.mhc_pre_scale,
                                              static_cast<float>(m_.rms_eps), m_.norm_gain_bias)
                           .with_context("mhc_attn route+norm"));
  } else {
    TS_RETURN_IF_ERROR(norm(d.input_norm).with_context("input norm"));
  }
  const uint16_t* h = h_.as<uint16_t>();
  void* attn_dst = use_mhc ? mhc_out_.data() : x_buf.data();
  const DType attn_dst_t = use_mhc ? DType::kBF16 : xt;
  const bool attn_res = !use_mhc;

  if (d.is_linear) {
    uint16_t* qkv = gdn_qkv_.as<uint16_t>();
    uint16_t* z = gdn_z_.as<uint16_t>();
    uint16_t* ga = gdn_a_.as<uint16_t>();
    uint16_t* gb = gdn_b_.as<uint16_t>();
    int qkv_ld = ld_gdn_qkv_;
    int z_ld = ld_gdn_v_;
    int ab_ld = ld_gdn_ab_;
    if (d.in_proj_qkvz.data) {
      TS_RETURN_IF_ERROR(linear(d.in_proj_qkvz, h, ld_, qkv, DType::kBF16, ld_gdn_qkvz_, false).with_context("in_proj_qkvz"));
      qkv_ld = ld_gdn_qkvz_;
      z = qkv + d.in_proj_qkv.n;
      z_ld = ld_gdn_qkvz_;
    } else {
      TS_RETURN_IF_ERROR(linear(d.in_proj_qkv, h, ld_, qkv, DType::kBF16, ld_gdn_qkv_, false).with_context("in_proj_qkv"));
      TS_RETURN_IF_ERROR(linear(d.in_proj_z, h, ld_, z, DType::kBF16, ld_gdn_v_, false).with_context("in_proj_z"));
    }
    if (d.in_proj_ab.data) {
      TS_RETURN_IF_ERROR(linear(d.in_proj_ab, h, ld_, ga, DType::kBF16, ld_gdn_ab2_, false).with_context("in_proj_ab"));
      gb = ga + d.in_proj_a.n;
      ab_ld = ld_gdn_ab2_;
    } else {
      TS_RETURN_IF_ERROR(linear(d.in_proj_a, h, ld_, ga, DType::kBF16, ld_gdn_ab_, false).with_context("in_proj_a"));
      TS_RETURN_IF_ERROR(linear(d.in_proj_b, h, ld_, gb, DType::kBF16, ld_gdn_ab_, false).with_context("in_proj_b"));
    }

    blocks::GdnArgs g;
    g.shape = m_.gdn;
    g.step = a.step;
    g.seqs = a.seqs;
    g.fixed_data = a.fixed.data;
    g.fixed_stride = a.fixed.stride;
    g.layer_state_offset = static_cast<size_t>(sub_index) * m_.gdn.layer_state_bytes();
    g.save_steps = a.save_steps;
    g.save_step_stride = a.save_step_stride;
    g.save_max_steps = a.save_max_steps;
    g.conv_weight = d.conv_weight;
    g.a_log_bf16 = d.a_log_bf16;
    g.a_log = d.a_log_f32;
    g.dt_bias = d.dt_bias_bf16;
    g.dt_bias_f32 = d.dt_bias_f32;
    g.norm_weight = d.gdn_norm_bf16;
    g.norm_weight_f32 = d.gdn_norm_f32;
    g.qkv = qkv;
    g.qkv_ld = qkv_ld;
    g.z = z;
    g.z_ld = z_ld;
    g.a = ga;
    g.a_ld = ab_ld;
    g.b = gb;
    g.b_ld = ab_ld;
    g.out = att_.as<uint16_t>();
    g.out_ld = ld_att_;
    blocks::nvfp4_prefetch_detile(s, d.out_proj, a.step.tokens);
    TS_RETURN_IF_ERROR(blocks::gdn_forward(s, g).with_context("gdn"));
    TS_RETURN_IF_ERROR(linear(d.out_proj, att_.as<uint16_t>(), ld_att_, attn_dst, attn_dst_t, ld_, attn_res).with_context("out_proj"));
  } else {
    uint16_t* qkv = qkv_.as<uint16_t>();
    const int q_out = d.q.n;
    const int q_dim = m_.attention.out_width();
    if (d.qkv.data) {
      TS_RETURN_IF_ERROR(linear(d.qkv, h, ld_, qkv, DType::kBF16, ld_qkv_, false).with_context("qkv"));
    } else {
      TS_RETURN_IF_ERROR(linear(d.q, h, ld_, qkv, DType::kBF16, ld_qkv_, false).with_context("q"));
      TS_RETURN_IF_ERROR(linear(d.k, h, ld_, qkv + q_out, DType::kBF16, ld_qkv_, false).with_context("k"));
      TS_RETURN_IF_ERROR(linear(d.v, h, ld_, qkv + q_out + d.k.n, DType::kBF16, ld_qkv_, false).with_context("v"));
    }

    AttentionArgs t;
    t.step = a.step;
    t.seqs = a.seqs;
    t.kv = a.kv;
    t.kv_layer = sub_index;
    t.q_gain = d.q_norm;
    t.k_gain = d.k_norm;
    t.qkv = qkv;
    t.qkv_ld = ld_qkv_;
    t.k_off = q_out;
    t.v_off = q_out + d.k.n;
    t.out = att_.as<uint16_t>();
    t.out_ld = ld_att_;
    blocks::nvfp4_prefetch_detile(s, d.o, a.step.tokens);
    TS_RETURN_IF_ERROR(attention_->run(s, t).with_context("attention"));
    if (m_.attn_output_gate) {
      TS_RETURN_IF_ERROR(blocks::apply_silu_gate(s, att_.as<uint16_t>(), ld_att_, qkv + q_dim, ld_qkv_, a.step.tokens, q_dim)
                             .with_context("attn_gate"));
    }
    TS_RETURN_IF_ERROR(linear(d.o, att_.as<uint16_t>(), ld_att_, attn_dst, attn_dst_t, ld_, attn_res).with_context("o"));
  }

  blocks::nvfp4_prefetch_detile(s, d.gate, a.step.tokens);
  if (use_mhc) {
    TS_RETURN_IF_ERROR(blocks::mhc_route_norm(s, mhc_res_.as<uint16_t>(), mhc_out_.as<uint16_t>(), d.mhc_ffn_w,
                                              d.mhc_ffn_b, mhc_state_.as<float>(), d.post_norm, h_.as<uint16_t>(),
                                              a.step.tokens, m_.width, ld_, m_.mhc_iterations, m_.mhc_pre_scale,
                                              static_cast<float>(m_.rms_eps), m_.norm_gain_bias)
                           .with_context("mhc_attn merge + mhc_ffn route+norm"));
  } else {
    TS_RETURN_IF_ERROR(norm(d.post_norm).with_context("post norm"));
  }
  blocks::SwigluArgs sg;
  sg.gate = d.gate;
  sg.up = d.up;
  sg.h = h;
  sg.ldh = ld_;
  sg.tokens = a.step.tokens;
  sg.y = mlp_.as<uint16_t>();
  sg.ldy = ld_mlp_;
  if (d.down.format == blocks::MatrixFormat::kNVFP4) sg.next_down = &d.down;
  TS_RETURN_IF_ERROR(blocks::swiglu(s, sg).with_context("swiglu"));
  TS_RETURN_IF_ERROR(linear(d.down, mlp_.as<uint16_t>(), ld_mlp_, attn_dst, attn_dst_t, ld_, attn_res).with_context("down"));
  if (use_mhc && d.mhc_leave) {
    TS_RETURN_IF_ERROR(blocks::mhc_merge(s, mhc_res_.as<uint16_t>(), mhc_out_.as<uint16_t>(), mhc_state_.as<float>(),
                                         a.step.tokens, m_.width, ld_)
                           .with_context("mhc_ffn merge"));
    TS_RETURN_IF_ERROR(blocks::mhc_leave(s, mhc_res_.as<uint16_t>(), x_buf.as<uint16_t>(), a.step.tokens, m_.width, ld_)
                           .with_context("mhc_leave"));
  }
  return Status::ok();
}

Status HybridForward::commit_verify_hidden(backend::Stream& s, int seq, int tok_idx) {
  if (!m_.mtp.present || !last_hidden_.valid() || !dev_) return Status::ok();
  if (seq < 0 || seq >= limits_.max_seqs || tok_idx < 0 || tok_idx >= limits_.max_tokens)
    return invalid_argument("commit_verify_hidden: seq %d tok_idx %d out of range", seq, tok_idx);
  const size_t row_bytes = static_cast<size_t>(ld_) * (m_.residual_f32 ? 4 : 2);
  return dev_->copy_device_async(last_hidden_, static_cast<size_t>(seq) * row_bytes, x_,
                                 static_cast<size_t>(tok_idx) * row_bytes, row_bytes, s);
}

Status HybridForward::argmax_logits(backend::Stream& s, const float* logits, int rows, int ld, int32_t* out_ids) {
  return blocks::argmax_f32_rows(s, logits, rows, ld, m_.sample_rows, out_ids);
}

Status HybridForward::transpose_ids(backend::Stream& s, const int32_t* src, int32_t* dst, int rows, int cols) {
  return blocks::transpose_i32(s, src, dst, rows, cols);
}

Status HybridForward::mtp_draft(backend::Stream& s, const MtpDraftArgs& a) {
  if (!m_.mtp.present || !mtp_x_.valid()) return unimplemented("hybrid model: no MTP head");
  const int B = a.step.rows;
  if (B < 1 || B > limits_.max_rows || a.step.tokens != B)
    return invalid_argument("mtp_draft: expects 1..%d rows with tokens==rows (got %d, %d)", limits_.max_rows, B, a.step.tokens);
  const DType xt = m_.residual_f32 ? DType::kF32 : DType::kBF16;

  // 1. Embed the candidate/committed token(s).
  blocks::EmbedArgs e;
  e.table = m_.embedding;
  e.table_rows = m_.embed_rows;
  e.width = m_.width;
  e.table_q8_0 = m_.embedding_q8_0;
  e.step = a.step;
  e.seqs = a.seqs;
  e.x = mtp_e_.data();
  e.x_type = xt;
  e.ldx = ld_;
  TS_RETURN_IF_ERROR(blocks::embed(s, e).with_context("mtp embed"));

  // 2. Norm embed -> mtp_concat_[b][0..width) and norm hidden -> mtp_concat_[b][width..2*width).
  const int ld_cat = 2 * ld_;
  blocks::NormArgs ne;
  ne.x = mtp_e_.data();
  ne.x_type = xt;
  ne.ldx = ld_;
  ne.gain = m_.mtp.pre_fc_norm_embed;
  ne.width = m_.width;
  ne.eps = static_cast<float>(m_.rms_eps);
  ne.gain_bias = m_.norm_gain_bias;
  ne.step = a.step;
  ne.seqs = a.seqs;
  ne.h = mtp_concat_.as<uint16_t>();
  ne.ldh = ld_cat;
  TS_RETURN_IF_ERROR(blocks::rmsnorm(s, ne).with_context("mtp pre_fc_norm_embed"));

  blocks::NormArgs nh = ne;
  nh.gain = m_.mtp.pre_fc_norm_hidden;
  nh.h = mtp_concat_.as<uint16_t>() + m_.width;
  if (a.use_last_hidden) {
    // Device-indexed gather from last_hidden_[row_seq[b]] so mtp_draft is 100% CUDA-graphable for any batch B.
    nh.x = last_hidden_.data();
    nh.logit_rows = true;
    nh.step.row_logit = a.step.row_seq;
  } else {
    nh.x = mtp_x_.data();
  }
  TS_RETURN_IF_ERROR(blocks::rmsnorm(s, nh).with_context("mtp pre_fc_norm_hidden"));

  // 3. Fuse via mtp.fc -> mtp_x_.
  blocks::LinearArgs fc;
  fc.w = m_.mtp.fc;
  fc.x = mtp_concat_.as<uint16_t>();
  fc.ldx = ld_cat;
  fc.tokens = B;
  fc.y = mtp_x_.data();
  fc.y_type = xt;
  fc.ldy = ld_;
  TS_RETURN_IF_ERROR(blocks::linear(s, fc).with_context("mtp fc"));

  // 4. Run 1-layer MTP transformer block (full attention on KV layer 16 + SwiGLU).
  ForwardArgs fa;
  fa.step = a.step;
  fa.seqs = a.seqs;
  fa.kv = a.kv;
  TS_RETURN_IF_ERROR(run_layer(s, fa, m_.mtp.layer, m_.mtp.layer.sub_index, mtp_x_).with_context("mtp layer 0"));

  // 5. Project via mtp.norm + shared lm_head -> logits.
  blocks::HeadArgs hd;
  hd.x = mtp_x_.data();
  hd.x_type = xt;
  hd.ldx = ld_;
  hd.gain = m_.mtp.norm;
  hd.eps = static_cast<float>(m_.rms_eps);
  hd.gain_bias = m_.norm_gain_bias;
  hd.w = m_.head;
  hd.w.n = m_.head_rows;
  if (hd.w.num_segments == 1) hd.w.segments[0].row_end = m_.head_rows;
  hd.step = a.step;
  hd.seqs = a.seqs;
  hd.scratch = head_h_.as<uint16_t>();
  hd.ld_scratch = ld_;
  hd.logits = a.logits;
  hd.ld_logits = ld_logits_;
  TS_RETURN_IF_ERROR(blocks::head(s, hd).with_context("mtp head"));
  if (a.out_id) TS_RETURN_IF_ERROR(argmax_logits(s, a.logits, B, ld_logits_, a.out_id));
  return Status::ok();
}

Status HybridForward::encode_images(const std::vector<vision::Image>& images, std::vector<uint16_t>* rows,
                                    std::vector<std::pair<int, int>>* grids) {
  if (!vision_) return unimplemented("hybrid model: vision encoder not loaded");
  rows->clear();
  grids->clear();
  for (const vision::Image& img : images) {
    int mh = 0, mw = 0;
    TS_RETURN_IF_ERROR(vision_->encode(img, rows, &mh, &mw));
    grids->push_back({mh, mw});
  }
  return Status::ok();
}

bool HybridForward::uses_gdn_replay() const {
  if (m_.gdn.head_dim != 128 || !blocks::gdn_supports_commit_replay()) return false;
  for (const auto& l : m_.layers) {
    if (l.is_linear) return true;
  }
  return false;
}

Status HybridForward::commit_fixed_states(backend::Stream& s, void* fixed_data, size_t fixed_stride,
                                          const void* save_steps, size_t save_step_stride, int save_max_steps,
                                          const int* seqs, const int* m_steps, int batch) {
  int num_gdn = 0;
  if (!m_.visits.empty()) {
    for (const auto& v : m_.visits) {
      if (m_.layers[static_cast<size_t>(v.layer)].is_linear) {
        num_gdn = std::max(num_gdn, v.sub_index + 1);
      }
    }
  } else {
    for (const auto& l : m_.layers) {
      if (l.is_linear) ++num_gdn;
    }
  }
  blocks::GdnCommitArgs a;
  a.shape = m_.gdn;
  a.fixed_data = fixed_data;
  a.fixed_stride = fixed_stride;
  a.save_steps = save_steps;
  a.save_step_stride = save_step_stride;
  a.save_max_steps = save_max_steps;
  a.num_gdn_layers = num_gdn;
  a.batch = batch;
  for (int i = 0; i < batch && i < 8; ++i) {
    a.seqs[i] = seqs[i];
    a.m_steps[i] = m_steps[i];
  }
  return blocks::gdn_commit_replay(s, a);
}

Status HybridForward::head(backend::Stream& s, const ForwardArgs& a) {
  if (!x_.valid() || !a.logits || a.step.rows < 1 || a.step.rows > limits_.max_rows)
    return invalid_argument("hybrid model: head of %d rows", a.step.rows);
  blocks::HeadArgs h;
  h.x = x_.data();
  h.x_type = m_.residual_f32 ? DType::kF32 : DType::kBF16;
  h.ldx = ld_;
  h.gain = m_.final_norm;
  h.eps = static_cast<float>(m_.rms_eps);
  h.gain_bias = m_.norm_gain_bias;
  h.w = m_.head;
  h.w.n = m_.head_rows;
  if (h.w.num_segments == 1) h.w.segments[0].row_end = m_.head_rows;
  h.step = a.step;
  h.seqs = a.seqs;
  h.scratch = head_h_.as<uint16_t>();
  h.ld_scratch = ld_;
  h.logits = a.logits;
  h.ld_logits = ld_logits_;
  return blocks::head(s, h).with_context("head");
}

}  // namespace lm
}  // namespace ts
