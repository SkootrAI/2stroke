#include "lm/dense_forward.h"

#include <string>

#include "blocks/embed.h"
#include "blocks/head.h"
#include "blocks/linear.h"
#include "blocks/mlp.h"
#include "blocks/norm.h"

namespace ts {
namespace lm {

namespace {

using kernels::dense::DType;

int up64(int n) { return (n + 63) / 64 * 64; }

Status want(const blocks::MatrixDesc& m, int n, int k, const std::string& what) {
  TS_RETURN_IF_ERROR(blocks::check_matrix(m, what.c_str()));
  if (m.n != n || m.k != k) return invalid_argument("%s is [%d, %d], the model needs [%d, %d]", what.c_str(), m.n, m.k, n, k);
  return Status::ok();
}

}  // namespace

DenseForward::DenseForward(DenseModel model, backend::Buffer image, std::unique_ptr<Attention> attention)
    : m_(std::move(model)), image_(std::move(image)), attention_(std::move(attention)) {
  ld_ = up64(m_.width);
  ld_qkv_ = up64(m_.attention.qkv_width());
  ld_att_ = up64(m_.attention.out_width());
  ld_mlp_ = up64(m_.ffn);
  ld_logits_ = up64(m_.head_rows);
}

Result<std::unique_ptr<DenseForward>> DenseForward::create(DenseModel m, backend::Buffer image, std::unique_ptr<Attention> attention) {
  const AttentionSpec& a = m.attention;
  if (!attention) return invalid_argument("dense model: no attention");
  if (m.width < 1 || m.ffn < 1 || m.embed_rows < 1 || m.sample_rows < 1 || m.head_rows < m.sample_rows || m.head_rows > m.embed_rows ||
      a.heads < 1 || a.kv_heads < 1 || a.head_dim < 1 || a.heads % a.kv_heads != 0)
    return invalid_argument("dense model: width %d, ffn %d, %d of %d rows (%d logits), %d heads of %d (%d KV)", m.width, m.ffn,
                            m.sample_rows, m.embed_rows, m.head_rows, a.heads, a.head_dim, a.kv_heads);
  if (m.layers.empty() || m.state.kv.layers != static_cast<int>(m.layers.size()) || m.state.kv.heads != a.kv_heads ||
      m.state.kv.head_dim != a.head_dim || m.state.fixed.bytes_per_seq != 0)
    return invalid_argument("dense model: %zu layers, KV of %d layers with %d heads of %d", m.layers.size(), m.state.kv.layers,
                            m.state.kv.heads, m.state.kv.head_dim);
  if (!m.embedding || !m.final_norm) return invalid_argument("dense model: no embedding or final norm");
  TS_RETURN_IF_ERROR(want(m.head, m.embed_rows, m.width, "head"));
  const int Q = a.heads * a.head_dim, K = a.kv_heads * a.head_dim;
  for (size_t l = 0; l < m.layers.size(); ++l) {
    const DenseLayer& d = m.layers[l];
    const std::string p = "layer " + std::to_string(l) + " ";
    if (d.qkv.n > 0) {
      TS_RETURN_IF_ERROR(want(d.qkv, Q + 2 * K, m.width, p + "qkv"));
    } else {
      TS_RETURN_IF_ERROR(want(d.q, Q, m.width, p + "q"));
      TS_RETURN_IF_ERROR(want(d.k, K, m.width, p + "k"));
      TS_RETURN_IF_ERROR(want(d.v, K, m.width, p + "v"));
    }
    TS_RETURN_IF_ERROR(want(d.o, m.width, Q, p + "o"));
    TS_RETURN_IF_ERROR(want(d.gate, m.ffn, m.width, p + "gate"));
    TS_RETURN_IF_ERROR(want(d.up, m.ffn, m.width, p + "up"));
    TS_RETURN_IF_ERROR(want(d.down, m.width, m.ffn, p + "down"));
    if (!d.input_norm || !d.post_norm || !d.q_norm || !d.k_norm) return invalid_argument("%sa norm is missing", p.c_str());
  }
  return std::unique_ptr<DenseForward>(new DenseForward(std::move(m), std::move(image), std::move(attention)));
}

ModelShape DenseForward::shape() const { return {m_.embed_rows, m_.sample_rows, ld_logits_}; }

size_t DenseForward::scratch_bytes(const Limits& l) const {
  const size_t T = static_cast<size_t>(l.max_tokens);
  auto a = [](size_t n) { return (n + 255) / 256 * 256; };
  const size_t ld = static_cast<size_t>(ld_);
  return a(T * ld * (m_.residual_f32 ? 4 : 2)) + a(T * ld * 2) + a(T * static_cast<size_t>(ld_qkv_) * 2) +
         a(T * static_cast<size_t>(ld_att_) * 2) + a(T * static_cast<size_t>(ld_mlp_) * 2) + a(static_cast<size_t>(l.max_rows) * ld * 2);
}

Status DenseForward::allocate(backend::Device& dev, backend::Stream& stream, const Limits& l) {
  if (l.max_tokens < 1 || l.max_rows < 1) return invalid_argument("dense model: no tokens or rows");
  limits_ = l;
  const size_t T = static_cast<size_t>(l.max_tokens), ld = static_cast<size_t>(ld_);
  TS_ASSIGN_OR_RETURN(x_, dev.alloc(T * ld * (m_.residual_f32 ? 4 : 2)));
  TS_ASSIGN_OR_RETURN(h_, dev.alloc(T * ld * 2));
  TS_ASSIGN_OR_RETURN(qkv_, dev.alloc(T * static_cast<size_t>(ld_qkv_) * 2));
  TS_ASSIGN_OR_RETURN(att_, dev.alloc(T * static_cast<size_t>(ld_att_) * 2));
  TS_ASSIGN_OR_RETURN(mlp_, dev.alloc(T * static_cast<size_t>(ld_mlp_) * 2));
  TS_ASSIGN_OR_RETURN(head_h_, dev.alloc(static_cast<size_t>(l.max_rows) * ld * 2));
  return attention_->allocate(dev, stream, m_.attention, m_.state.kv, l).with_context("attention");
}

Status DenseForward::forward(backend::Stream& s, const ForwardArgs& a) {
  if (!x_.valid()) return internal_error("dense model: not allocated");
  if (a.step.tokens < 1 || a.step.tokens > limits_.max_tokens || a.step.rows > limits_.max_rows)
    return invalid_argument("dense model: a step of %d tokens and %d rows, made for %d and %d", a.step.tokens, a.step.rows,
                            limits_.max_tokens, limits_.max_rows);
  if (a.step.embed_row || a.step.pos3) return unimplemented("dense model: text only");
  blocks::EmbedArgs e;
  e.table = m_.embedding;
  e.table_rows = m_.embed_rows;
  e.width = m_.width;
  e.step = a.step;
  e.seqs = a.seqs;
  e.x = x_.data();
  e.x_type = m_.residual_f32 ? DType::kF32 : DType::kBF16;
  e.ldx = ld_;
  TS_RETURN_IF_ERROR(blocks::embed(s, e).with_context("embedding"));
  for (size_t l = 0; l < m_.layers.size(); ++l)
    TS_RETURN_IF_ERROR(layer(s, a, l).with_context("layer " + std::to_string(l)));
  return a.logits ? head(s, a) : Status::ok();
}

Status DenseForward::layer(backend::Stream& s, const ForwardArgs& a, size_t index) {
  const DenseLayer& d = m_.layers[index];
  const DType xt = m_.residual_f32 ? DType::kF32 : DType::kBF16;
  auto norm = [&](const uint16_t* gain) {
    blocks::NormArgs n;
    n.x = x_.data();
    n.x_type = xt;
    n.ldx = ld_;
    n.gain = gain;
    n.width = m_.width;
    n.eps = static_cast<float>(m_.rms_eps);
    n.step = a.step;
    n.seqs = a.seqs;
    n.h = h_.as<uint16_t>();
    n.ldh = ld_;
    return blocks::rmsnorm(s, n);
  };
  auto linear = [&](const blocks::MatrixDesc& w, const uint16_t* in, int ld_in, void* out, DType type, int ld_out, bool residual) {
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
  // attention
  TS_RETURN_IF_ERROR(norm(d.input_norm).with_context("input norm"));
  const uint16_t* h = h_.as<uint16_t>();
  uint16_t* qkv = qkv_.as<uint16_t>();
  if (d.qkv.n > 0) {
    TS_RETURN_IF_ERROR(linear(d.qkv, h, ld_, qkv, DType::kBF16, ld_qkv_, false).with_context("qkv"));
  } else {
    TS_RETURN_IF_ERROR(linear(d.q, h, ld_, qkv, DType::kBF16, ld_qkv_, false).with_context("q"));
    TS_RETURN_IF_ERROR(linear(d.k, h, ld_, qkv + d.q.n, DType::kBF16, ld_qkv_, false).with_context("k"));
    TS_RETURN_IF_ERROR(linear(d.v, h, ld_, qkv + d.q.n + d.k.n, DType::kBF16, ld_qkv_, false).with_context("v"));
  }
  AttentionArgs t;
  t.step = a.step;
  t.seqs = a.seqs;
  t.kv = a.kv;
  t.kv_layer = static_cast<int>(index);
  t.q_gain = d.q_norm;
  t.k_gain = d.k_norm;
  t.qkv = qkv;
  t.qkv_ld = ld_qkv_;
  t.out = att_.as<uint16_t>();
  t.out_ld = ld_att_;
  TS_RETURN_IF_ERROR(attention_->run(s, t).with_context("attention"));
  TS_RETURN_IF_ERROR(linear(d.o, att_.as<uint16_t>(), ld_att_, x_.data(), xt, ld_, true).with_context("o"));
  // feed-forward
  TS_RETURN_IF_ERROR(norm(d.post_norm).with_context("post norm"));
  blocks::SwigluArgs g;
  g.gate = d.gate;
  g.up = d.up;
  g.h = h;
  g.ldh = ld_;
  g.tokens = a.step.tokens;
  g.y = mlp_.as<uint16_t>();
  g.ldy = ld_mlp_;
  TS_RETURN_IF_ERROR(blocks::swiglu(s, g).with_context("swiglu"));
  return linear(d.down, mlp_.as<uint16_t>(), ld_mlp_, x_.data(), xt, ld_, true).with_context("down");
}

// Logits of step.row_logit (token rows of the last forward's activations).
Status DenseForward::head(backend::Stream& s, const ForwardArgs& a) {
  if (!x_.valid() || !a.logits || a.step.rows < 1 || a.step.rows > limits_.max_rows) return invalid_argument("dense model: head of %d rows", a.step.rows);
  blocks::HeadArgs h;
  h.x = x_.data();
  h.x_type = m_.residual_f32 ? DType::kF32 : DType::kBF16;
  h.ldx = ld_;
  h.gain = m_.final_norm;
  h.eps = static_cast<float>(m_.rms_eps);
  h.w = m_.head;
  h.w.n = m_.head_rows;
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
