#include "family/gemma4.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "blocks/embed.h"
#include "blocks/gemma4_ops.h"
#include "blocks/gemma4_vision.h"
#include "blocks/head.h"
#include "blocks/kv_codecs_split.h"
#include "blocks/linear.h"
#include "blocks/norm.h"
#include "blocks/nvfp4_format.h"
#include "core/log.h"
#include "engine/reply_format.h"
#include "lm/attention.h"
#include "lm/block_ops.h"
#include "lm/block_sampler.h"
#include "lm/step_blocks.h"
#include "lm/upload.h"

namespace ts {
namespace family {

namespace {

using kernels::dense::DType;
using weights::NumberFormat;
using weights::PlanItem;
using weights::PlanMatrix;
using weights::StDType;
using weights::TensorPart;
using weights::TensorRole;

constexpr const char* kId = "gemma4";
constexpr size_t kKvAutoLimit = size_t{8} << 30;

int up64(int n) { return (n + 63) / 64 * 64; }

const uint16_t* at_u16(const uint8_t* base, const PlanItem* i) {
  return reinterpret_cast<const uint16_t*>(reinterpret_cast<uintptr_t>(base) + i->offset);
}

const float* at_f32(const uint8_t* base, const PlanItem* i) {
  return reinterpret_cast<const float*>(reinterpret_cast<uintptr_t>(base) + i->offset);
}

float read_scalar_f32(const weights::StTensor* t) {
  if (!t || !t->data) return 1.0f;
  if (t->dtype == StDType::kF32) {
    float f = 1.0f;
    std::memcpy(&f, t->data, 4);
    return f;
  }
  if (t->dtype == StDType::kBF16) {
    uint16_t b = 0;
    std::memcpy(&b, t->data, 2);
    return blocks::blk_bf16(b);
  }
  return 1.0f;
}

Result<blocks::MatrixDesc> make_matrix(const weights::TensorPlan& plan, const uint8_t* base, TensorRole role, int layer,
                                       const char* what) {
  const PlanMatrix* m = plan.matrix(role, layer);
  const PlanItem* val = plan.find(role, layer, TensorPart::kValues);
  if (!m || !val) return internal_error("%s (layer %d) is not in the plan", what, layer);
  blocks::MatrixDesc d;
  d.n = static_cast<int>(m->format.out);
  d.k = static_cast<int>(m->format.in);
  if (m->format.kind == NumberFormat::kNVFP4) {
    const PlanItem* scales = plan.find(role, layer, TensorPart::kScales);
    const weights::StTensor* s = m->format.global_scale;
    if (!scales || !s || !s->data) return internal_error("scales of %s (layer %d) missing", what, layer);
    TS_RETURN_IF_ERROR(blocks::nvfp4::check_shape(d.n, d.k, what));
    d.format = blocks::MatrixFormat::kNVFP4;
    d.data = at_u16(base, val);
    d.scales = at_u16(base, scales);
    d.num_segments = 1;
    d.segments[0].row_begin = 0;
    d.segments[0].row_end = d.n;
    d.segments[0].scale = m->format.nvfp4_scale();
    TS_RETURN_IF_ERROR(blocks::nvfp4::check_s(d.segments[0].scale, what));
    return d;
  }
  if (m->format.kind == NumberFormat::kFP8) {
    d.format = blocks::MatrixFormat::kFP8;
    d.data = at_u16(base, val);
    if (m->format.scale_per_row) {
      const PlanItem* scales = plan.find(role, layer, TensorPart::kScales);
      if (!scales) return internal_error("scales of %s (layer %d) missing", what, layer);
      d.scales = at_f32(base, scales);
      d.num_segments = 0;
    } else {
      d.num_segments = 1;
      d.segments[0].row_begin = 0;
      d.segments[0].row_end = d.n;
      d.segments[0].scale = read_scalar_f32(m->format.scales);
    }
    return d;
  }
  if (m->format.kind == NumberFormat::kBF16) {
    d.format = blocks::MatrixFormat::kBF16;
    d.data = at_u16(base, val);
    return d;
  }
  return unimplemented("%s: unsupported matrix format %s", what, m->format.describe().c_str());
}

Result<weights::TensorPlan> gemma4_device_plan(const weights::HfModel& m) {
  const weights::TensorPlan& src = m.plan;
  weights::TensorPlan d;
  d.matrices = src.matrices;
  auto place = [&](TensorRole role, int layer, TensorPart part) -> Status {
    const PlanItem* i = src.find(role, layer, part);
    if (!i)
      return part == TensorPart::kScales ? Status::ok()
                                         : internal_error("gemma4: missing tensor role %d layer %d", (int)role, layer);
    return d.add(i->src, role, layer, part);
  };
  auto place_mat = [&](TensorRole role, int layer) -> Status {
    const PlanMatrix* pm = src.matrix(role, layer);
    if (!pm) return internal_error("gemma4: missing matrix role %d layer %d", (int)role, layer);
    TS_RETURN_IF_ERROR(place(role, layer, TensorPart::kValues));
    if (pm->format.kind == NumberFormat::kNVFP4 ||
        (pm->format.kind == NumberFormat::kFP8 && pm->format.scale_per_row))
      TS_RETURN_IF_ERROR(place(role, layer, TensorPart::kScales));
    return Status::ok();
  };

  TS_RETURN_IF_ERROR(place_mat(TensorRole::kEmbedding, -1));
  if (!m.tied_head) TS_RETURN_IF_ERROR(place_mat(TensorRole::kHead, -1));
  TS_RETURN_IF_ERROR(place(TensorRole::kFinalNorm, -1, TensorPart::kValues));

  const int n_layers = static_cast<int>(m.config.num_hidden_layers);
  for (int l = 0; l < n_layers; ++l) {
    const bool is_global = m.gemma4.layer_is_global[static_cast<size_t>(l)];
    TS_RETURN_IF_ERROR(place(TensorRole::kInputNorm, l, TensorPart::kValues));
    TS_RETURN_IF_ERROR(place_mat(TensorRole::kQProj, l));
    TS_RETURN_IF_ERROR(place_mat(TensorRole::kKProj, l));
    if (!(is_global && m.gemma4.attention_k_eq_v)) {
      TS_RETURN_IF_ERROR(place_mat(TensorRole::kVProj, l));
    }
    TS_RETURN_IF_ERROR(place_mat(TensorRole::kOProj, l));
    TS_RETURN_IF_ERROR(place(TensorRole::kQNorm, l, TensorPart::kValues));
    TS_RETURN_IF_ERROR(place(TensorRole::kKNorm, l, TensorPart::kValues));
    TS_RETURN_IF_ERROR(place(TensorRole::kPostNorm, l, TensorPart::kValues));
    TS_RETURN_IF_ERROR(place(TensorRole::kPreFfnNorm, l, TensorPart::kValues));
    TS_RETURN_IF_ERROR(place_mat(TensorRole::kGateProj, l));
    TS_RETURN_IF_ERROR(place_mat(TensorRole::kUpProj, l));
    TS_RETURN_IF_ERROR(place_mat(TensorRole::kDownProj, l));
    TS_RETURN_IF_ERROR(place(TensorRole::kPostFfnNorm, l, TensorPart::kValues));
    TS_RETURN_IF_ERROR(place(TensorRole::kLayerScalar, l, TensorPart::kValues));
  }
  return d;
}

lm::LayoutFn gemma4_layout(const weights::HfModel& m) {
  std::vector<const weights::StTensor*> nv_codes, nv_scales;
  for (const PlanMatrix& pm : m.plan.matrices) {
    if (pm.format.kind == NumberFormat::kNVFP4) {
      nv_codes.push_back(pm.format.values);
      nv_scales.push_back(pm.format.scales);
    }
  }
  std::sort(nv_codes.begin(), nv_codes.end());
  std::sort(nv_scales.begin(), nv_scales.end());
  return [nv_codes, nv_scales](const PlanItem& i) -> lm::ItemLayout {
    lm::ItemLayout l;
    if (std::binary_search(nv_codes.begin(), nv_codes.end(), i.src)) {
      const int k = static_cast<int>(i.row_bytes * 2);
      l.rows = 16;
      l.place = [k](const uint8_t* src, uint64_t rows, uint8_t* dst) {
        blocks::nvfp4::pack_codes(src, k, 0, static_cast<int>(rows), dst);
      };
    } else if (std::binary_search(nv_scales.begin(), nv_scales.end(), i.src)) {
      const int k = static_cast<int>(i.row_bytes * 16);
      l.rows = 16;
      l.place = [k](const uint8_t* src, uint64_t rows, uint8_t* dst) {
        blocks::nvfp4::pack_scales(src, k, 0, static_cast<int>(rows), dst);
      };
    }
    return l;
  };
}

struct Gemma4Layer {
  bool is_global = false;
  bool k_eq_v = false;
  const uint16_t* input_norm = nullptr;
  const uint16_t* post_attn_norm = nullptr;
  const uint16_t* pre_ffn_norm = nullptr;
  const uint16_t* post_ffn_norm = nullptr;
  const uint16_t* layer_scalar = nullptr;
  const uint16_t* q_norm = nullptr;
  const uint16_t* k_norm = nullptr;
  blocks::MatrixDesc q, k, v, o;
  blocks::MatrixDesc gate, up, down;
};

struct Gemma4Model {
  int width = 0;
  int ffn = 0;
  int embed_rows = 0;
  int sample_rows = 0;
  int head_rows = 0;
  double rms_eps = 1e-6;
  float embed_scale = 1.0f;
  float final_logit_softcap = 30.0f;
  int image_token_id = 258880;
  lm::AttentionSpec local_attn;
  lm::AttentionSpec global_attn;
  blocks::StateLayout state;
  const uint16_t* embedding = nullptr;
  const uint16_t* final_norm = nullptr;
  blocks::MatrixDesc head;
  std::vector<Gemma4Layer> layers;
};

class Gemma4Forward final : public lm::ForwardModel {
 public:
  Gemma4Forward(Gemma4Model model, backend::Buffer image, std::unique_ptr<lm::Attention> local_attn,
                std::unique_ptr<lm::Attention> global_attn, std::unique_ptr<blocks::Gemma4VisionEncoder> vision)
      : m_(std::move(model)),
        image_(std::move(image)),
        local_attn_(std::move(local_attn)),
        global_attn_(std::move(global_attn)),
        vision_(std::move(vision)) {
    ld_ = up64(m_.width);
    const int local_qkv = m_.local_attn.out_width() + 2 * m_.local_attn.kv_heads * m_.local_attn.head_dim;
    const int global_qkv = m_.global_attn.out_width() + 2 * m_.global_attn.kv_heads * m_.global_attn.head_dim;
    ld_qkv_ = up64(std::max(local_qkv, global_qkv));
    ld_att_ = up64(std::max(m_.local_attn.out_width(), m_.global_attn.out_width()));
    ld_mlp_ = up64(m_.ffn);
    ld_logits_ = up64(m_.head_rows);
  }

  lm::ModelShape shape() const override { return {m_.embed_rows, m_.sample_rows, ld_logits_}; }
  blocks::StateLayout state() const override { return m_.state; }
  bool supports_images() const override { return vision_ != nullptr; }
  int image_token_id() const override { return vision_ ? m_.image_token_id : -1; }
  int embed_width() const override { return m_.width; }
  Status encode_images(const std::vector<vision::Image>& images, std::vector<uint16_t>* rows,
                       std::vector<std::pair<int, int>>* grids) override {
    if (!vision_) return unimplemented("gemma4: vision encoder not loaded");
    rows->clear();
    if (grids) grids->clear();
    for (const vision::Image& img : images) {
      int mh = 0, mw = 0;
      TS_RETURN_IF_ERROR(vision_->encode(img, rows, &mh, &mw));
      if (grids) grids->push_back({mh, mw});
    }
    return Status::ok();
  }

  Status allocate(backend::Device& dev, backend::Stream& stream, const lm::Limits& l) override {
    if (l.max_tokens < 1 || l.max_rows < 1) return invalid_argument("gemma4: no tokens or rows");
    const size_t T = static_cast<size_t>(l.max_tokens);
    const size_t ld = static_cast<size_t>(ld_);
    TS_ASSIGN_OR_RETURN(x_, dev.alloc(T * ld * 2));
    TS_ASSIGN_OR_RETURN(h_, dev.alloc(T * ld * 2));
    TS_ASSIGN_OR_RETURN(tmp_, dev.alloc(T * ld * 2));
    TS_ASSIGN_OR_RETURN(qkv_, dev.alloc(T * static_cast<size_t>(ld_qkv_) * 2));
    TS_ASSIGN_OR_RETURN(att_, dev.alloc(T * static_cast<size_t>(ld_att_) * 2));
    TS_ASSIGN_OR_RETURN(gate_, dev.alloc(T * static_cast<size_t>(ld_mlp_) * 2));
    TS_ASSIGN_OR_RETURN(up_, dev.alloc(T * static_cast<size_t>(ld_mlp_) * 2));
    TS_ASSIGN_OR_RETURN(mlp_, dev.alloc(T * static_cast<size_t>(ld_mlp_) * 2));

    TS_RETURN_IF_ERROR(local_attn_->allocate(dev, stream, m_.local_attn, m_.state.kv, l));
    TS_RETURN_IF_ERROR(global_attn_->allocate(dev, stream, m_.global_attn, m_.state.kv, l));
    return Status::ok();
  }

  Status head(backend::Stream& s, const lm::ForwardArgs& a) override {
    if (!a.logits) return Status::ok();
    blocks::HeadArgs ha;
    ha.x = x_.data();
    ha.x_type = DType::kBF16;
    ha.ldx = ld_;
    ha.gain = m_.final_norm;
    ha.eps = static_cast<float>(m_.rms_eps);
    ha.gain_bias = 0.0f;
    ha.w = m_.head;
    ha.w.n = m_.head_rows;
    ha.step = a.step;
    ha.seqs = a.seqs;
    ha.scratch = h_.as<uint16_t>();
    ha.ld_scratch = ld_;
    ha.logits = a.logits;
    ha.ld_logits = ld_logits_;
    TS_RETURN_IF_ERROR(blocks::head(s, ha).with_context("gemma4 head"));
    if (m_.final_logit_softcap > 0.0f) {
      TS_RETURN_IF_ERROR(blocks::logit_softcap(s, a.logits, a.step.rows, m_.head_rows, ld_logits_, m_.final_logit_softcap)
                             .with_context("gemma4 logit_softcap"));
    }
    return Status::ok();
  }

  Status forward(backend::Stream& s, const lm::ForwardArgs& a) override {
    if (a.step.tokens < 1 || a.step.rows < 1)
      return invalid_argument("gemma4 forward: invalid step");

    uint16_t* x = x_.as<uint16_t>();
    uint16_t* h = h_.as<uint16_t>();
    uint16_t* tmp = tmp_.as<uint16_t>();
    uint16_t* qkv = qkv_.as<uint16_t>();
    uint16_t* att = att_.as<uint16_t>();
    uint16_t* gate = gate_.as<uint16_t>();
    uint16_t* up = up_.as<uint16_t>();
    uint16_t* mlp = mlp_.as<uint16_t>();

    // 1. Token embeddings + sqrt(hidden_size) scaling on text rows.
    blocks::EmbedArgs e;
    e.table = m_.embedding;
    e.table_rows = m_.embed_rows;
    e.width = m_.width;
    e.step = a.step;
    e.seqs = a.seqs;
    e.x = x;
    e.x_type = DType::kBF16;
    e.ldx = ld_;
    e.embed_table = a.embed_table;
    e.embed_rows = a.embed_rows;
    e.embed_ld = a.embed_ld;
    TS_RETURN_IF_ERROR(blocks::embed(s, e).with_context("gemma4 embed"));
    TS_RETURN_IF_ERROR(blocks::bf16_scale_text_rows(s, x, a.step.embed_row, a.step.tokens, m_.width, ld_, m_.embed_scale)
                           .with_context("gemma4 embed scale"));

    auto norm = [&](const uint16_t* src, const uint16_t* gain, uint16_t* dst) {
      blocks::NormArgs n;
      n.x = src;
      n.x_type = DType::kBF16;
      n.ldx = ld_;
      n.gain = gain;
      n.width = m_.width;
      n.eps = static_cast<float>(m_.rms_eps);
      n.gain_bias = 0.0f;
      n.step = a.step;
      n.seqs = a.seqs;
      n.h = dst;
      n.ldh = ld_;
      return blocks::rmsnorm(s, n);
    };

    auto lin = [&](const blocks::MatrixDesc& w, const uint16_t* in, int ldin, uint16_t* out, int ldout) {
      blocks::LinearArgs la;
      la.w = w;
      la.x = in;
      la.ldx = ldin;
      la.tokens = a.step.tokens;
      la.y = out;
      la.y_type = DType::kBF16;
      la.ldy = ldout;
      return blocks::linear(s, la);
    };

    // 2. 60 heterogeneous transformer layers (5:1 sliding/global).
    for (size_t l = 0; l < m_.layers.size(); ++l) {
      const Gemma4Layer& d = m_.layers[l];
      const int q_dim = d.q.n;
      const int k_dim = d.k.n;

      // Attention sub-block
      TS_RETURN_IF_ERROR(norm(x, d.input_norm, h).with_context("input_norm"));
      TS_RETURN_IF_ERROR(lin(d.q, h, ld_, qkv, ld_qkv_).with_context("q_proj"));
      TS_RETURN_IF_ERROR(lin(d.k, h, ld_, qkv + q_dim, ld_qkv_).with_context("k_proj"));
      int v_off = q_dim;
      if (!d.k_eq_v) {
        TS_RETURN_IF_ERROR(lin(d.v, h, ld_, qkv + q_dim + k_dim, ld_qkv_).with_context("v_proj"));
        v_off = q_dim + k_dim;
      }

      lm::AttentionArgs t;
      t.step = a.step;
      t.seqs = a.seqs;
      t.kv = a.kv;
      t.kv_layer = static_cast<int>(l);
      t.q_gain = d.q_norm;
      t.k_gain = d.k_norm;
      t.qkv = qkv;
      t.qkv_ld = ld_qkv_;
      t.k_off = q_dim;
      t.v_off = v_off;
      t.out = att;
      t.out_ld = ld_att_;
      lm::Attention& attn = d.is_global ? *global_attn_ : *local_attn_;
      TS_RETURN_IF_ERROR(attn.run(s, t).with_context(d.is_global ? "global_attn" : "local_attn"));
      TS_RETURN_IF_ERROR(lin(d.o, att, ld_att_, tmp, ld_).with_context("o_proj"));
      TS_RETURN_IF_ERROR(norm(tmp, d.post_attn_norm, h).with_context("post_attn_norm"));
      TS_RETURN_IF_ERROR(blocks::bf16_add_scale(s, x, h, nullptr, a.step.tokens, m_.width, ld_).with_context("attn_res"));

      // Feedforward sub-block (GeGLU + post-FFN norm + per-layer scalar)
      TS_RETURN_IF_ERROR(norm(x, d.pre_ffn_norm, h).with_context("pre_ffn_norm"));
      TS_RETURN_IF_ERROR(lin(d.gate, h, ld_, gate, ld_mlp_).with_context("gate_proj"));
      TS_RETURN_IF_ERROR(lin(d.up, h, ld_, up, ld_mlp_).with_context("up_proj"));
      TS_RETURN_IF_ERROR(blocks::geglu_mul(s, gate, up, mlp, a.step.tokens, m_.ffn, ld_mlp_, ld_mlp_).with_context("geglu"));
      TS_RETURN_IF_ERROR(lin(d.down, mlp, ld_mlp_, tmp, ld_).with_context("down_proj"));
      TS_RETURN_IF_ERROR(norm(tmp, d.post_ffn_norm, h).with_context("post_ffn_norm"));
      TS_RETURN_IF_ERROR(blocks::bf16_add_scale(s, x, h, d.layer_scalar, a.step.tokens, m_.width, ld_)
                             .with_context("ffn_res_scale"));
    }

    // 3. Final norm + tied LM head + logit softcapping (only when logits are requested).
    return a.logits ? head(s, a) : Status::ok();
  }

 private:
  Gemma4Model m_;
  backend::Buffer image_;
  std::unique_ptr<lm::Attention> local_attn_;
  std::unique_ptr<lm::Attention> global_attn_;
  std::unique_ptr<blocks::Gemma4VisionEncoder> vision_;
  backend::Buffer x_, h_, tmp_, qkv_, att_, gate_, up_, mlp_;
  int ld_ = 0, ld_qkv_ = 0, ld_att_ = 0, ld_mlp_ = 0, ld_logits_ = 0;
};

Result<Description> describe_gemma4(const weights::HfModel& m, const CreateOptions& options) {
  if (m.family != kId || !m.gemma4.present) return invalid_argument("not a gemma4 model");
  const weights::Qwen3Config& c = m.config;
  const weights::Gemma4Config& g = m.gemma4;

  ModelSpec s;
  s.family = kId;
  s.name = m.profile ? m.profile->name : kId;
  s.tested = m.tested;
  s.width = static_cast<int>(c.hidden_size);
  s.ffn = static_cast<int>(c.intermediate_size);
  s.heads = static_cast<int>(c.num_attention_heads);
  s.kv_heads = static_cast<int>(c.num_key_value_heads);
  s.head_dim = static_cast<int>(c.head_dim);
  s.embed_rows = static_cast<int>(c.vocab_size);
  s.sample_rows = options.tokenizer_ids > 0 ? options.tokenizer_ids : s.embed_rows;
  if (s.sample_rows > s.embed_rows) s.sample_rows = s.embed_rows;
  s.max_context = static_cast<int>(c.max_position_embeddings);
  s.tied_head = m.tied_head;
  s.rms_eps = c.rms_norm_eps;
  s.rope_theta = g.sliding_rope_theta;
  s.rope_dims = s.head_dim;
  s.score_scale = 1.0f;
  s.kv_auto_limit = kKvAutoLimit;

  const int n_layers = static_cast<int>(c.num_hidden_layers);
  s.schedule.assign(static_cast<size_t>(n_layers), LayerKind::kAttnSwiglu);

  // Local layers use (16 kv_heads x 256 head_dim = 4096 elems/tok); global layers use (4 x 512 = 2048 <= 4096).
  // One unified KvPool sized for local layers accommodates both layer types cleanly.
  TS_ASSIGN_OR_RETURN(s.state.kv, lm::kv_layout(options.kv_type, n_layers, s.kv_heads, s.head_dim));

  ServeSpec sv;
  sv.thinking.temperature = m.generation.has_temperature ? static_cast<float>(m.generation.temperature) : 1.0f;
  sv.thinking.top_p = m.generation.has_top_p ? static_cast<float>(m.generation.top_p) : 0.95f;
  sv.thinking.top_k = m.generation.has_top_k ? static_cast<int>(m.generation.top_k) : 64;
  sv.plain = sv.thinking;
  sv.chat_format = "gemma4";
  sv.profile = &engine::kQwen3;
  for (int64_t id : m.generation.eos_token_ids) sv.stop_ids.push_back(static_cast<engine::TokenId>(id));
  if (sv.stop_ids.empty()) sv.stop_ids = {106, 1, 50};
  sv.reply = engine::gemma4_reply_format();
  sv.reply.end_of_turn = sv.stop_ids;
  return Description{std::move(s), std::move(sv)};
}

}  // namespace

Family gemma4_family(Qwen3BlockOptions o) {
  Family f;
  f.id = kId;
  f.describe = describe_gemma4;
  f.create = [o](backend::Device& device, const OpenModel& om, const CreateOptions& options) -> Result<lm::LmModel> {
    if (!o.attention) return unimplemented("gemma4: no attention kernels");
    TS_ASSIGN_OR_RETURN(Description desc, describe_gemma4(om.model, options));
    const ModelSpec& s = desc.spec;
    const weights::Gemma4Config& g = om.model.gemma4;
    TS_ASSIGN_OR_RETURN(const weights::TensorPlan plan, gemma4_device_plan(om.model));
    TS_ASSIGN_OR_RETURN(std::unique_ptr<lm::Attention> local_attn, o.attention());
    TS_ASSIGN_OR_RETURN(std::unique_ptr<lm::Attention> global_attn, o.attention());
    const std::vector<int32_t> ban =
        desc.serve.reply.think_open >= 0 ? std::vector<int32_t>{desc.serve.reply.think_open} : std::vector<int32_t>{};
    TS_ASSIGN_OR_RETURN(std::unique_ptr<lm::BlockSampler> sampler, lm::BlockSampler::create(s.sample_rows, ban));

    size_t free_b = 0, total_b = 0;
    TS_RETURN_IF_ERROR(device.memory_usage(&free_b, &total_b));
    if (plan.total_bytes > free_b)
      return resource_exhausted("%s: weights require %.2f GB, %.2f GB free", s.name.c_str(), plan.total_bytes / 1e9,
                                free_b / 1e9);

    backend::Buffer image;
    lm::UploadOptions upload = o.upload;
    if (upload.piece_bytes < (size_t{64} << 20)) upload.piece_bytes = size_t{64} << 20;
    upload.layout = gemma4_layout(om.model);
    lm::UploadStats st;
    {
      TS_ASSIGN_OR_RETURN(std::unique_ptr<backend::Stream> stream, device.create_stream());
      TS_RETURN_IF_ERROR(lm::upload_plan(plan, device, *stream, &image, upload, &st).with_context(s.name + " weights"));
    }
    TS_LOG_INFO("%s: %.2f GB of weights on device (%.1f MB pinned)", s.name.c_str(), st.bytes / 1e9,
                st.pinned_bytes / 1e6);

    const uint8_t* base = image.as<uint8_t>();
    Gemma4Model gm;
    gm.width = s.width;
    gm.ffn = s.ffn;
    gm.embed_rows = s.embed_rows;
    gm.sample_rows = s.sample_rows;
    gm.head_rows = o.all_logits ? s.embed_rows : ((s.sample_rows + 15) / 16 * 16);
    if (gm.head_rows > s.embed_rows) gm.head_rows = s.embed_rows;
    gm.rms_eps = s.rms_eps;
    gm.embed_scale = std::sqrt(static_cast<float>(s.width));
    gm.final_logit_softcap = static_cast<float>(g.final_logit_softcapping);
    gm.image_token_id = static_cast<int>(g.image_token_id);
    gm.state = s.state;

    // Local sliding-window attention spec
    gm.local_attn.heads = s.heads;
    gm.local_attn.kv_heads = s.kv_heads;
    gm.local_attn.head_dim = s.head_dim;
    gm.local_attn.norm_eps = s.rms_eps;
    gm.local_attn.norm_gain_bias = 0.0f;
    gm.local_attn.score_scale = 1.0f;
    gm.local_attn.rope_theta = g.sliding_rope_theta;
    gm.local_attn.rope_dims = s.head_dim;
    gm.local_attn.rope_half = true;
    gm.local_attn.rope_proportional = false;
    gm.local_attn.v_norm = true;
    gm.local_attn.sliding_window = static_cast<int>(g.sliding_window);

    // Global full-attention spec
    gm.global_attn.heads = s.heads;
    gm.global_attn.kv_heads = static_cast<int>(g.num_global_key_value_heads);
    gm.global_attn.head_dim = static_cast<int>(g.global_head_dim);
    gm.global_attn.norm_eps = s.rms_eps;
    gm.global_attn.norm_gain_bias = 0.0f;
    gm.global_attn.score_scale = 1.0f;
    gm.global_attn.rope_theta = g.global_rope_theta;
    gm.global_attn.rope_dims =
        static_cast<int>(std::llround(static_cast<double>(g.global_head_dim) * g.global_partial_rotary_factor));
    gm.global_attn.rope_half = true;
    gm.global_attn.rope_proportional = g.global_rope_proportional;
    gm.global_attn.v_norm = true;
    gm.global_attn.sliding_window = 0;

    TS_ASSIGN_OR_RETURN(const blocks::MatrixDesc emb, make_matrix(plan, base, TensorRole::kEmbedding, -1, "embed"));
    gm.embedding = static_cast<const uint16_t*>(emb.data);
    if (om.model.tied_head) {
      gm.head = emb;
    } else {
      TS_ASSIGN_OR_RETURN(gm.head, make_matrix(plan, base, TensorRole::kHead, -1, "lm_head"));
    }
    gm.final_norm = at_u16(base, plan.find(TensorRole::kFinalNorm, -1));

    const int n_layers = static_cast<int>(om.model.config.num_hidden_layers);
    gm.layers.reserve(static_cast<size_t>(n_layers));
    gm.local_attn.pair_scales.assign(static_cast<size_t>(n_layers),
                                     std::vector<float>(static_cast<size_t>(gm.local_attn.head_dim), 1.0f));
    gm.global_attn.pair_scales.assign(static_cast<size_t>(n_layers),
                                      std::vector<float>(static_cast<size_t>(gm.global_attn.head_dim), 1.0f));

    for (int l = 0; l < n_layers; ++l) {
      Gemma4Layer gl;
      gl.is_global = g.layer_is_global[static_cast<size_t>(l)];
      gl.k_eq_v = gl.is_global && g.attention_k_eq_v;
      gl.input_norm = at_u16(base, plan.find(TensorRole::kInputNorm, l));
      gl.post_attn_norm = at_u16(base, plan.find(TensorRole::kPostNorm, l));
      gl.pre_ffn_norm = at_u16(base, plan.find(TensorRole::kPreFfnNorm, l));
      gl.post_ffn_norm = at_u16(base, plan.find(TensorRole::kPostFfnNorm, l));
      gl.layer_scalar = at_u16(base, plan.find(TensorRole::kLayerScalar, l));
      TS_ASSIGN_OR_RETURN(gl.q, make_matrix(plan, base, TensorRole::kQProj, l, "q_proj"));
      TS_ASSIGN_OR_RETURN(gl.k, make_matrix(plan, base, TensorRole::kKProj, l, "k_proj"));
      if (!gl.k_eq_v) {
        TS_ASSIGN_OR_RETURN(gl.v, make_matrix(plan, base, TensorRole::kVProj, l, "v_proj"));
      }
      TS_ASSIGN_OR_RETURN(gl.o, make_matrix(plan, base, TensorRole::kOProj, l, "o_proj"));
      TS_ASSIGN_OR_RETURN(gl.gate, make_matrix(plan, base, TensorRole::kGateProj, l, "gate_proj"));
      TS_ASSIGN_OR_RETURN(gl.up, make_matrix(plan, base, TensorRole::kUpProj, l, "up_proj"));
      TS_ASSIGN_OR_RETURN(gl.down, make_matrix(plan, base, TensorRole::kDownProj, l, "down_proj"));

      const PlanItem* qn = plan.find(TensorRole::kQNorm, l);
      const PlanItem* kn = plan.find(TensorRole::kKNorm, l);
      gl.q_norm = at_u16(base, qn);
      gl.k_norm = at_u16(base, kn);

      const int hd = gl.is_global ? gm.global_attn.head_dim : gm.local_attn.head_dim;
      if (kn && kn->src && kn->src->data) {
        std::vector<float> gain(static_cast<size_t>(hd)), scale(static_cast<size_t>(hd));
        for (int j = 0; j < hd; ++j) {
          uint16_t b = 0;
          std::memcpy(&b, kn->src->data + 2 * j, 2);
          gain[static_cast<size_t>(j)] = blocks::blk_bf16(b);
        }
        blocks::kv_pair_scales(gain.data(), hd, scale.data());
        if (gl.is_global) gm.global_attn.pair_scales[static_cast<size_t>(l)] = std::move(scale);
        else gm.local_attn.pair_scales[static_cast<size_t>(l)] = std::move(scale);
      }
      gm.layers.push_back(gl);
    }

    std::unique_ptr<blocks::Gemma4VisionEncoder> vision;
    if (om.folder.tensors().find("model.vision_tower.patch_embedder.input_proj.weight") != nullptr) {
      auto vr = blocks::Gemma4VisionEncoder::create(device, om.folder.tensors(),
                                                    static_cast<int>(g.vision_soft_tokens_per_image));
      if (vr.is_ok()) {
        vision = std::move(*vr);
        TS_LOG_INFO("%s: loaded Gemma 4 vision encoder (27 ViT layers, max %d soft tokens/image)", s.name.c_str(),
                    vision->max_soft_tokens());
      } else {
        TS_LOG_WARN("%s: vision encoder skipped (%s); serving text only", s.name.c_str(), vr.status().message().c_str());
      }
    }

    lm::LmModel m;
    m.id = s.name;
    m.max_context = s.max_context;
    m.prefill_chunk = s.prefill_chunk;
    m.max_prefill_chunk = std::min(local_attn->max_prefill_tokens(), global_attn->max_prefill_tokens());
    m.kv_auto_limit = s.kv_auto_limit;
    m.forward = std::make_unique<Gemma4Forward>(std::move(gm), std::move(image), std::move(local_attn),
                                                std::move(global_attn), std::move(vision));
    m.sampler = std::move(sampler);
    m.ops = std::make_unique<lm::BlockOps>();
    return m;
  };
  return f;
}

}  // namespace family
}  // namespace ts
