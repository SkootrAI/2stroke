#include "family/qwen3_5.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "blocks/kv_codecs_split.h"
#include "blocks/nvfp4_format.h"
#include "core/log.h"
#include "lm/block_ops.h"
#include "lm/block_sampler.h"
#include "lm/hybrid_forward.h"
#include "lm/upload.h"

namespace ts {
namespace family {

namespace {

using weights::NumberFormat;
using weights::PlanItem;
using weights::PlanMatrix;
using weights::StDType;
using weights::TensorPart;
using weights::TensorRole;

constexpr const char* kId = "qwen3_5";
constexpr int kQwen35TokenizerIds = 248077;
constexpr size_t kKvAutoLimit = size_t{8} << 30;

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
  if (m->format.kind == NumberFormat::kBF16 || m->format.kind == NumberFormat::kQ8_0) {
    d.format = blocks::MatrixFormat::kBF16;
    d.data = at_u16(base, val);
    return d;
  }
  return unimplemented("%s: unsupported matrix format %s", what, m->format.describe().c_str());
}

Result<weights::TensorPlan> qwen35_device_plan(const weights::HfModel& m) {
  const weights::TensorPlan& src = m.plan;
  weights::TensorPlan d;
  d.matrices = src.matrices;
  auto place = [&](TensorRole role, int layer, TensorPart part) -> Status {
    const PlanItem* i = src.find(role, layer, part);
    if (!i) return part == TensorPart::kScales ? Status::ok() : internal_error("missing tensor role %d layer %d", (int)role, layer);
    return d.add(i->src, role, layer, part);
  };
  auto place_mat = [&](TensorRole role, int layer) -> Status {
    const PlanMatrix* pm = src.matrix(role, layer);
    if (!pm) return internal_error("missing matrix role %d layer %d", (int)role, layer);
    TS_RETURN_IF_ERROR(place(role, layer, TensorPart::kValues));
    if (pm->format.kind == NumberFormat::kNVFP4 ||
        (pm->format.kind == NumberFormat::kFP8 && pm->format.scale_per_row))
      TS_RETURN_IF_ERROR(place(role, layer, TensorPart::kScales));
    return Status::ok();
  };
  auto place_group = [&](std::initializer_list<TensorRole> roles, int layer) -> Status {
    for (TensorRole role : roles) {
      const PlanMatrix* pm = src.matrix(role, layer);
      if (!pm) return internal_error("missing matrix role %d layer %d", (int)role, layer);
      TS_RETURN_IF_ERROR(place(role, layer, TensorPart::kValues));
    }
    for (TensorRole role : roles) {
      const PlanMatrix* pm = src.matrix(role, layer);
      if (pm->format.kind == NumberFormat::kNVFP4 ||
          (pm->format.kind == NumberFormat::kFP8 && pm->format.scale_per_row))
        TS_RETURN_IF_ERROR(place(role, layer, TensorPart::kScales));
    }
    return Status::ok();
  };

  TS_RETURN_IF_ERROR(place_mat(TensorRole::kEmbedding, -1));
  if (!m.tied_head) TS_RETURN_IF_ERROR(place_mat(TensorRole::kHead, -1));
  TS_RETURN_IF_ERROR(place(TensorRole::kFinalNorm, -1, TensorPart::kValues));

  const int n_layers = static_cast<int>(m.config.num_hidden_layers);
  for (int l = 0; l < n_layers; ++l) {
    TS_RETURN_IF_ERROR(place(TensorRole::kInputNorm, l, TensorPart::kValues));
    if (m.hybrid.layer_is_linear[static_cast<size_t>(l)]) {
      TS_RETURN_IF_ERROR(place_group({TensorRole::kGdnInProjQkv, TensorRole::kGdnInProjZ}, l));
      TS_RETURN_IF_ERROR(place_group({TensorRole::kGdnInProjA, TensorRole::kGdnInProjB}, l));
      TS_RETURN_IF_ERROR(place_mat(TensorRole::kGdnOutProj, l));
      TS_RETURN_IF_ERROR(place(TensorRole::kGdnConv1d, l, TensorPart::kValues));
      TS_RETURN_IF_ERROR(place(TensorRole::kGdnALog, l, TensorPart::kValues));
      TS_RETURN_IF_ERROR(place(TensorRole::kGdnDtBias, l, TensorPart::kValues));
      TS_RETURN_IF_ERROR(place(TensorRole::kGdnNorm, l, TensorPart::kValues));
    } else {
      TS_RETURN_IF_ERROR(place_group({TensorRole::kQProj, TensorRole::kKProj, TensorRole::kVProj}, l));
      TS_RETURN_IF_ERROR(place_mat(TensorRole::kOProj, l));
      TS_RETURN_IF_ERROR(place(TensorRole::kQNorm, l, TensorPart::kValues));
      TS_RETURN_IF_ERROR(place(TensorRole::kKNorm, l, TensorPart::kValues));
    }
    TS_RETURN_IF_ERROR(place(TensorRole::kPostNorm, l, TensorPart::kValues));
    TS_RETURN_IF_ERROR(place_mat(TensorRole::kGateProj, l));
    TS_RETURN_IF_ERROR(place_mat(TensorRole::kUpProj, l));
    TS_RETURN_IF_ERROR(place_mat(TensorRole::kDownProj, l));
  }
  if (m.hybrid.has_mtp) {
    const int ml = n_layers;
    TS_RETURN_IF_ERROR(place(TensorRole::kMtpPreFcNormEmbed, -1, TensorPart::kValues));
    TS_RETURN_IF_ERROR(place(TensorRole::kMtpPreFcNormHidden, -1, TensorPart::kValues));
    TS_RETURN_IF_ERROR(place_mat(TensorRole::kMtpFc, -1));
    TS_RETURN_IF_ERROR(place(TensorRole::kMtpNorm, -1, TensorPart::kValues));
    TS_RETURN_IF_ERROR(place(TensorRole::kInputNorm, ml, TensorPart::kValues));
    TS_RETURN_IF_ERROR(place_group({TensorRole::kQProj, TensorRole::kKProj, TensorRole::kVProj}, ml));
    TS_RETURN_IF_ERROR(place_mat(TensorRole::kOProj, ml));
    TS_RETURN_IF_ERROR(place(TensorRole::kQNorm, ml, TensorPart::kValues));
    TS_RETURN_IF_ERROR(place(TensorRole::kKNorm, ml, TensorPart::kValues));
    TS_RETURN_IF_ERROR(place(TensorRole::kPostNorm, ml, TensorPart::kValues));
    TS_RETURN_IF_ERROR(place_mat(TensorRole::kGateProj, ml));
    TS_RETURN_IF_ERROR(place_mat(TensorRole::kUpProj, ml));
    TS_RETURN_IF_ERROR(place_mat(TensorRole::kDownProj, ml));
  }
  return d;
}

lm::LayoutFn qwen35_layout(const weights::HfModel& m) {
  std::vector<const weights::StTensor*> nv_codes, nv_scales, q_gated, q_gated_scales;
  for (const PlanMatrix& pm : m.plan.matrices) {
    if (pm.format.kind == NumberFormat::kNVFP4) {
      nv_codes.push_back(pm.format.values);
      nv_scales.push_back(pm.format.scales);
    }
    if (m.hybrid.attn_output_gate && pm.role == TensorRole::kQProj) {
      q_gated.push_back(pm.format.values);
      if (pm.format.kind == NumberFormat::kNVFP4 && pm.format.scales) q_gated_scales.push_back(pm.format.scales);
    }
  }
  std::sort(nv_codes.begin(), nv_codes.end());
  std::sort(nv_scales.begin(), nv_scales.end());
  std::sort(q_gated.begin(), q_gated.end());
  std::sort(q_gated_scales.begin(), q_gated_scales.end());
  const int heads = static_cast<int>(m.config.num_attention_heads);
  const int head_dim = static_cast<int>(m.config.head_dim);

  return [nv_codes, nv_scales, q_gated, q_gated_scales, heads, head_dim](const PlanItem& i) -> lm::ItemLayout {
    lm::ItemLayout l;
    const bool is_nv_code = std::binary_search(nv_codes.begin(), nv_codes.end(), i.src);
    const bool is_nv_scale = std::binary_search(nv_scales.begin(), nv_scales.end(), i.src);
    const bool is_q_gated = std::binary_search(q_gated.begin(), q_gated.end(), i.src);
    const bool is_q_gated_scale = std::binary_search(q_gated_scales.begin(), q_gated_scales.end(), i.src);
    if (is_q_gated && is_nv_code) {
      // Deinterleave [Q_h, Gate_h] -> [Q, Gate] first, then pack into T16 NVFP4 codes.
      const int k = static_cast<int>(i.row_bytes * 2);
      const size_t rb = static_cast<size_t>(i.row_bytes);
      const size_t chunk = static_cast<size_t>(head_dim) * rb;
      const size_t half_bytes = static_cast<size_t>(heads) * chunk;
      l.rows = i.rows;
      l.place = [k, heads, chunk, half_bytes](const uint8_t* src, uint64_t rows, uint8_t* dst) {
        std::vector<uint8_t> tmp(2 * half_bytes);
        for (int h = 0; h < heads; ++h) {
          std::memcpy(tmp.data() + static_cast<size_t>(h) * chunk, src + static_cast<size_t>(2 * h) * chunk, chunk);
          std::memcpy(tmp.data() + half_bytes + static_cast<size_t>(h) * chunk,
                      src + static_cast<size_t>(2 * h + 1) * chunk, chunk);
        }
        blocks::nvfp4::pack_codes(tmp.data(), k, 0, static_cast<int>(rows), dst);
      };
    } else if (is_q_gated_scale && is_nv_scale) {
      // Deinterleave [Q_h, Gate_h] -> [Q, Gate] scales first, then pack into T16 NVFP4 scales.
      const int k = static_cast<int>(i.row_bytes * 16);
      const size_t rb = static_cast<size_t>(i.row_bytes);
      const size_t chunk = static_cast<size_t>(head_dim) * rb;
      const size_t half_bytes = static_cast<size_t>(heads) * chunk;
      l.rows = i.rows;
      l.place = [k, heads, chunk, half_bytes](const uint8_t* src, uint64_t rows, uint8_t* dst) {
        std::vector<uint8_t> tmp(2 * half_bytes);
        for (int h = 0; h < heads; ++h) {
          std::memcpy(tmp.data() + static_cast<size_t>(h) * chunk, src + static_cast<size_t>(2 * h) * chunk, chunk);
          std::memcpy(tmp.data() + half_bytes + static_cast<size_t>(h) * chunk,
                      src + static_cast<size_t>(2 * h + 1) * chunk, chunk);
        }
        blocks::nvfp4::pack_scales(tmp.data(), k, 0, static_cast<int>(rows), dst);
      };
    } else if (is_nv_code) {
      const int k = static_cast<int>(i.row_bytes * 2);
      l.rows = 16;
      l.place = [k](const uint8_t* src, uint64_t rows, uint8_t* dst) {
        blocks::nvfp4::pack_codes(src, k, 0, static_cast<int>(rows), dst);
      };
    } else if (is_nv_scale) {
      const int k = static_cast<int>(i.row_bytes * 16);
      l.rows = 16;
      l.place = [k](const uint8_t* src, uint64_t rows, uint8_t* dst) {
        blocks::nvfp4::pack_scales(src, k, 0, static_cast<int>(rows), dst);
      };
    } else if (is_q_gated) {
      // Deinterleave per-head [Q_h (head_dim), Gate_h (head_dim)] -> contiguous [Q (heads*head_dim), Gate (heads*head_dim)].
      const size_t rb = static_cast<size_t>(i.row_bytes);
      const size_t chunk = static_cast<size_t>(head_dim) * rb;
      const size_t half_bytes = static_cast<size_t>(heads) * chunk;
      l.rows = i.rows;
      l.place = [heads, chunk, half_bytes](const uint8_t* src, uint64_t, uint8_t* dst) {
        for (int h = 0; h < heads; ++h) {
          std::memcpy(dst + static_cast<size_t>(h) * chunk, src + static_cast<size_t>(2 * h) * chunk, chunk);
          std::memcpy(dst + half_bytes + static_cast<size_t>(h) * chunk, src + static_cast<size_t>(2 * h + 1) * chunk, chunk);
        }
      };
    }
    return l;
  };
}

Result<Description> describe_qwen35(const weights::HfModel& m, const CreateOptions& options) {
  if (m.family != kId || !m.hybrid.present) return invalid_argument("not a qwen3_5 hybrid model");
  const weights::Qwen3Config& c = m.config;
  const weights::Qwen35Hybrid& h = m.hybrid;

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
  s.sample_rows = options.tokenizer_ids > 0 ? options.tokenizer_ids : kQwen35TokenizerIds;
  if (s.sample_rows > s.embed_rows) s.sample_rows = s.embed_rows;
  s.max_context = static_cast<int>(c.max_position_embeddings);
  s.tied_head = m.tied_head;
  s.rms_eps = c.rms_norm_eps;
  s.rope_theta = c.rope_theta;
  s.rope_dims = static_cast<int>(std::llround(static_cast<double>(s.head_dim) * h.partial_rotary_factor));
  s.score_scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(s.head_dim)));
  s.kv_auto_limit = kKvAutoLimit;

  int n_gdn = 0, n_kv = 0;
  s.schedule.reserve(h.layer_is_linear.size());
  for (bool lin : h.layer_is_linear) {
    s.schedule.push_back(lin ? LayerKind::kGdnSwiglu : LayerKind::kAttnSwiglu);
    if (lin) ++n_gdn;
    else ++n_kv;
  }

  blocks::GdnShape gs;
  gs.k_heads = static_cast<int>(h.linear_num_key_heads);
  gs.v_heads = static_cast<int>(h.linear_num_value_heads);
  gs.head_dim = static_cast<int>(h.linear_key_head_dim);
  gs.conv_kernel = static_cast<int>(h.linear_conv_kernel_dim);
  gs.rms_eps = static_cast<float>(c.rms_norm_eps);

  const int total_kv_layers = n_kv + (h.has_mtp ? 1 : 0);
  TS_ASSIGN_OR_RETURN(s.state.kv, lm::kv_layout(options.kv_type, total_kv_layers, s.kv_heads, s.head_dim));
  s.state.fixed.bytes_per_seq = static_cast<size_t>(n_gdn) * gs.layer_state_bytes();

  ServeSpec sv;
  sv.thinking.temperature = m.generation.has_temperature ? static_cast<float>(m.generation.temperature) : 1.0f;
  sv.thinking.top_p = m.generation.has_top_p ? static_cast<float>(m.generation.top_p) : 0.95f;
  sv.thinking.top_k = m.generation.has_top_k ? static_cast<int>(m.generation.top_k) : 20;
  sv.plain = sv.thinking;
  sv.plain.temperature = 0.7f;
  sv.plain.top_p = 0.8f;
  sv.chat_format = "qwen3";
  sv.profile = &engine::kQwen3;
  for (int64_t id : m.generation.eos_token_ids) sv.stop_ids.push_back(static_cast<engine::TokenId>(id));
  if (sv.stop_ids.empty() && c.eos_token_id >= 0) sv.stop_ids.push_back(static_cast<engine::TokenId>(c.eos_token_id));
  sv.reply.kind = engine::ReplyFormat::Kind::kInlineThink;
  sv.reply.think_open = 248068;
  sv.reply.think_close = 248069;
  sv.reply.tool_open = 248058;
  sv.reply.tool_close = 248059;
  sv.reply.end_of_turn = sv.stop_ids;
  sv.reply.stop_on_all_ends = true;
  return Description{std::move(s), std::move(sv)};
}

}  // namespace

Family qwen3_5_hybrid_family(Qwen3BlockOptions o) {
  Family f;
  f.id = kId;
  f.describe = describe_qwen35;
  f.create = [o](backend::Device& device, const OpenModel& om, const CreateOptions& options) -> Result<lm::LmModel> {
    if (!o.attention) return unimplemented("qwen3_5: no attention kernels");
    TS_ASSIGN_OR_RETURN(Description desc, describe_qwen35(om.model, options));
    const ModelSpec& s = desc.spec;
    TS_ASSIGN_OR_RETURN(const weights::TensorPlan plan, qwen35_device_plan(om.model));
    TS_ASSIGN_OR_RETURN(std::unique_ptr<lm::Attention> attention, o.attention());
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
    const size_t min_piece = om.model.hybrid.has_mtp ? (size_t{128} << 20) : (size_t{64} << 20);
    if (upload.piece_bytes < min_piece) upload.piece_bytes = min_piece;
    upload.layout = qwen35_layout(om.model);
    lm::UploadStats st;
    {
      TS_ASSIGN_OR_RETURN(std::unique_ptr<backend::Stream> stream, device.create_stream());
      TS_RETURN_IF_ERROR(lm::upload_plan(plan, device, *stream, &image, upload, &st).with_context(s.name + " weights"));
    }
    TS_LOG_INFO("%s: %.2f GB of weights on device (%.1f MB pinned, %.1f MB GDN state/seq)", s.name.c_str(),
                st.bytes / 1e9, st.pinned_bytes / 1e6, s.state.fixed.bytes_per_seq / 1e6);

    const uint8_t* base = image.as<uint8_t>();
    lm::HybridModel hm;
    hm.width = s.width;
    hm.ffn = s.ffn;
    hm.embed_rows = s.embed_rows;
    hm.sample_rows = s.sample_rows;
    hm.head_rows = o.all_logits ? s.embed_rows : ((s.sample_rows + 15) / 16 * 16);
    if (hm.head_rows > s.embed_rows) hm.head_rows = s.embed_rows;
    hm.rms_eps = s.rms_eps;
    hm.norm_gain_bias = 1.0f;
    hm.residual_f32 = false;
    hm.attn_output_gate = om.model.hybrid.attn_output_gate;
    hm.attention.heads = s.heads;
    hm.attention.kv_heads = s.kv_heads;
    hm.attention.head_dim = s.head_dim;
    hm.attention.norm_eps = s.rms_eps;
    hm.attention.norm_gain_bias = 1.0f;
    hm.attention.score_scale = s.score_scale;
    hm.attention.rope_theta = s.rope_theta;
    hm.attention.rope_dims = s.rope_dims;
    hm.attention.rope_half = true;
    hm.gdn.k_heads = static_cast<int>(om.model.hybrid.linear_num_key_heads);
    hm.gdn.v_heads = static_cast<int>(om.model.hybrid.linear_num_value_heads);
    hm.gdn.head_dim = static_cast<int>(om.model.hybrid.linear_key_head_dim);
    hm.gdn.conv_kernel = static_cast<int>(om.model.hybrid.linear_conv_kernel_dim);
    hm.gdn.rms_eps = static_cast<float>(s.rms_eps);
    hm.state = s.state;

    TS_ASSIGN_OR_RETURN(const blocks::MatrixDesc emb, make_matrix(plan, base, TensorRole::kEmbedding, -1, "embed"));
    hm.embedding = static_cast<const uint16_t*>(emb.data);
    const PlanMatrix* emb_pm = plan.matrix(TensorRole::kEmbedding, -1);
    hm.embedding_q8_0 = emb_pm && emb_pm->format.kind == NumberFormat::kQ8_0;
    if (om.model.tied_head) {
      hm.head = emb;
    } else {
      TS_ASSIGN_OR_RETURN(hm.head, make_matrix(plan, base, TensorRole::kHead, -1, "lm_head"));
    }
    const PlanItem* fn = plan.find(TensorRole::kFinalNorm, -1);
    if (!fn) return internal_error("qwen3_5: final norm missing");
    hm.final_norm = at_u16(base, fn);

    int gdn_idx = 0, kv_idx = 0;
    const int n_layers = static_cast<int>(om.model.config.num_hidden_layers);
    hm.layers.reserve(static_cast<size_t>(n_layers));
    for (int l = 0; l < n_layers; ++l) {
      lm::HybridLayer hl;
      hl.is_linear = om.model.hybrid.layer_is_linear[static_cast<size_t>(l)];
      hl.sub_index = hl.is_linear ? gdn_idx++ : kv_idx++;
      hl.input_norm = at_u16(base, plan.find(TensorRole::kInputNorm, l));
      hl.post_norm = at_u16(base, plan.find(TensorRole::kPostNorm, l));
      TS_ASSIGN_OR_RETURN(hl.gate, make_matrix(plan, base, TensorRole::kGateProj, l, "gate"));
      TS_ASSIGN_OR_RETURN(hl.up, make_matrix(plan, base, TensorRole::kUpProj, l, "up"));
      TS_ASSIGN_OR_RETURN(hl.down, make_matrix(plan, base, TensorRole::kDownProj, l, "down"));

      auto follow2 = [](const PlanItem* a, const PlanItem* b) {
        return a && b && b->offset == a->offset + a->nbytes;
      };
      auto follow3 = [](const PlanItem* a, const PlanItem* b, const PlanItem* c) {
        return a && b && c && b->offset == a->offset + a->nbytes && c->offset == b->offset + b->nbytes;
      };
      auto try_stack2 = [&](const blocks::MatrixDesc& m0, TensorRole r0, const blocks::MatrixDesc& m1, TensorRole r1,
                            int layer) -> blocks::MatrixDesc {
        if (m0.format != m1.format) return {};
        const bool bf16 = m0.format == blocks::MatrixFormat::kBF16;
        const bool nvfp4 = m0.format == blocks::MatrixFormat::kNVFP4 &&
                           follow2(plan.find(r0, layer, TensorPart::kScales), plan.find(r1, layer, TensorPart::kScales));
        const bool fp8_row = m0.format == blocks::MatrixFormat::kFP8 && m0.scales != nullptr && m1.scales != nullptr &&
                             follow2(plan.find(r0, layer, TensorPart::kScales), plan.find(r1, layer, TensorPart::kScales));
        const bool fp8_seg = m0.format == blocks::MatrixFormat::kFP8 && m0.scales == nullptr && m1.scales == nullptr;
        if (!(bf16 || nvfp4 || fp8_row || fp8_seg) ||
            !follow2(plan.find(r0, layer, TensorPart::kValues), plan.find(r1, layer, TensorPart::kValues)))
          return {};
        blocks::MatrixDesc out = m0;
        out.n = m0.n + m1.n;
        if (nvfp4 || fp8_seg) {
          out.segments[0] = {0, m0.n, 1, m0.segments[0].scale};
          out.segments[1] = {m0.n, m0.n + m1.n, 1, m1.segments[0].scale};
          out.num_segments = 2;
        }
        return out;
      };
      auto try_stack3 = [&](const blocks::MatrixDesc& m0, TensorRole r0, const blocks::MatrixDesc& m1, TensorRole r1,
                            const blocks::MatrixDesc& m2, TensorRole r2, int layer) -> blocks::MatrixDesc {
        if (m0.format != m1.format || m0.format != m2.format) return {};
        const bool bf16 = m0.format == blocks::MatrixFormat::kBF16;
        const bool nvfp4 = m0.format == blocks::MatrixFormat::kNVFP4 &&
                           follow3(plan.find(r0, layer, TensorPart::kScales), plan.find(r1, layer, TensorPart::kScales),
                                   plan.find(r2, layer, TensorPart::kScales));
        const bool fp8_row = m0.format == blocks::MatrixFormat::kFP8 && m0.scales != nullptr && m1.scales != nullptr &&
                             m2.scales != nullptr &&
                             follow3(plan.find(r0, layer, TensorPart::kScales), plan.find(r1, layer, TensorPart::kScales),
                                     plan.find(r2, layer, TensorPart::kScales));
        const bool fp8_seg = m0.format == blocks::MatrixFormat::kFP8 && m0.scales == nullptr && m1.scales == nullptr &&
                             m2.scales == nullptr;
        if (!(bf16 || nvfp4 || fp8_row || fp8_seg) ||
            !follow3(plan.find(r0, layer, TensorPart::kValues), plan.find(r1, layer, TensorPart::kValues),
                     plan.find(r2, layer, TensorPart::kValues)))
          return {};
        blocks::MatrixDesc out = m0;
        out.n = m0.n + m1.n + m2.n;
        if (nvfp4 || fp8_seg) {
          out.segments[0] = {0, m0.n, 1, m0.segments[0].scale};
          out.segments[1] = {m0.n, m0.n + m1.n, 1, m1.segments[0].scale};
          out.segments[2] = {m0.n + m1.n, m0.n + m1.n + m2.n, 1, m2.segments[0].scale};
          out.num_segments = 3;
        }
        return out;
      };

      if (hl.is_linear) {
        TS_ASSIGN_OR_RETURN(hl.in_proj_qkv, make_matrix(plan, base, TensorRole::kGdnInProjQkv, l, "in_proj_qkv"));
        TS_ASSIGN_OR_RETURN(hl.in_proj_z, make_matrix(plan, base, TensorRole::kGdnInProjZ, l, "in_proj_z"));
        TS_ASSIGN_OR_RETURN(hl.in_proj_a, make_matrix(plan, base, TensorRole::kGdnInProjA, l, "in_proj_a"));
        TS_ASSIGN_OR_RETURN(hl.in_proj_b, make_matrix(plan, base, TensorRole::kGdnInProjB, l, "in_proj_b"));
        hl.in_proj_qkvz = try_stack2(hl.in_proj_qkv, TensorRole::kGdnInProjQkv, hl.in_proj_z, TensorRole::kGdnInProjZ, l);
        hl.in_proj_ab = try_stack2(hl.in_proj_a, TensorRole::kGdnInProjA, hl.in_proj_b, TensorRole::kGdnInProjB, l);
        TS_ASSIGN_OR_RETURN(hl.out_proj, make_matrix(plan, base, TensorRole::kGdnOutProj, l, "out_proj"));
        hl.conv_weight = at_u16(base, plan.find(TensorRole::kGdnConv1d, l));
        const PlanItem* al = plan.find(TensorRole::kGdnALog, l);
        if (al->src->dtype == StDType::kF32) hl.a_log_f32 = at_f32(base, al);
        else hl.a_log_bf16 = at_u16(base, al);
        const PlanItem* db = plan.find(TensorRole::kGdnDtBias, l);
        if (db->src->dtype == StDType::kF32) hl.dt_bias_f32 = at_f32(base, db);
        else hl.dt_bias_bf16 = at_u16(base, db);
        const PlanItem* gn = plan.find(TensorRole::kGdnNorm, l);
        if (gn->src->dtype == StDType::kF32) hl.gdn_norm_f32 = at_f32(base, gn);
        else hl.gdn_norm_bf16 = at_u16(base, gn);
      } else {
        TS_ASSIGN_OR_RETURN(hl.q, make_matrix(plan, base, TensorRole::kQProj, l, "q_proj"));
        TS_ASSIGN_OR_RETURN(hl.k, make_matrix(plan, base, TensorRole::kKProj, l, "k_proj"));
        TS_ASSIGN_OR_RETURN(hl.v, make_matrix(plan, base, TensorRole::kVProj, l, "v_proj"));
        hl.qkv = try_stack3(hl.q, TensorRole::kQProj, hl.k, TensorRole::kKProj, hl.v, TensorRole::kVProj, l);
        TS_ASSIGN_OR_RETURN(hl.o, make_matrix(plan, base, TensorRole::kOProj, l, "o_proj"));
        const PlanItem* qn = plan.find(TensorRole::kQNorm, l);
        const PlanItem* kn = plan.find(TensorRole::kKNorm, l);
        hl.q_norm = at_u16(base, qn);
        hl.k_norm = at_u16(base, kn);
        if (kn && kn->src && kn->src->data) {
          std::vector<float> g(static_cast<size_t>(s.head_dim)), scale(static_cast<size_t>(s.head_dim));
          for (int j = 0; j < s.head_dim; ++j) {
            uint16_t b = 0;
            std::memcpy(&b, kn->src->data + 2 * j, 2);
            g[static_cast<size_t>(j)] = blocks::blk_bf16(b) + 1.0f;
          }
          blocks::kv_pair_scales(g.data(), s.head_dim, scale.data());
          hm.attention.pair_scales.push_back(std::move(scale));
        }
      }
      hm.layers.push_back(hl);
    }

    if (om.model.hybrid.has_mtp) {
      const int ml = n_layers;
      hm.mtp.present = true;
      hm.mtp.pre_fc_norm_embed = at_u16(base, plan.find(TensorRole::kMtpPreFcNormEmbed, -1));
      hm.mtp.pre_fc_norm_hidden = at_u16(base, plan.find(TensorRole::kMtpPreFcNormHidden, -1));
      TS_ASSIGN_OR_RETURN(hm.mtp.fc, make_matrix(plan, base, TensorRole::kMtpFc, -1, "mtp.fc"));
      hm.mtp.norm = at_u16(base, plan.find(TensorRole::kMtpNorm, -1));
      lm::HybridLayer& ml_layer = hm.mtp.layer;
      ml_layer.is_linear = false;
      ml_layer.sub_index = kv_idx++;
      ml_layer.input_norm = at_u16(base, plan.find(TensorRole::kInputNorm, ml));
      ml_layer.post_norm = at_u16(base, plan.find(TensorRole::kPostNorm, ml));
      TS_ASSIGN_OR_RETURN(ml_layer.q, make_matrix(plan, base, TensorRole::kQProj, ml, "mtp.q_proj"));
      TS_ASSIGN_OR_RETURN(ml_layer.k, make_matrix(plan, base, TensorRole::kKProj, ml, "mtp.k_proj"));
      TS_ASSIGN_OR_RETURN(ml_layer.v, make_matrix(plan, base, TensorRole::kVProj, ml, "mtp.v_proj"));
      TS_ASSIGN_OR_RETURN(ml_layer.o, make_matrix(plan, base, TensorRole::kOProj, ml, "mtp.o_proj"));
      TS_ASSIGN_OR_RETURN(ml_layer.gate, make_matrix(plan, base, TensorRole::kGateProj, ml, "mtp.gate_proj"));
      TS_ASSIGN_OR_RETURN(ml_layer.up, make_matrix(plan, base, TensorRole::kUpProj, ml, "mtp.up_proj"));
      TS_ASSIGN_OR_RETURN(ml_layer.down, make_matrix(plan, base, TensorRole::kDownProj, ml, "mtp.down_proj"));
      const PlanItem* mqn = plan.find(TensorRole::kQNorm, ml);
      const PlanItem* mkn = plan.find(TensorRole::kKNorm, ml);
      ml_layer.q_norm = at_u16(base, mqn);
      ml_layer.k_norm = at_u16(base, mkn);
      if (mkn && mkn->src && mkn->src->data) {
        std::vector<float> g(static_cast<size_t>(s.head_dim)), scale(static_cast<size_t>(s.head_dim));
        for (int j = 0; j < s.head_dim; ++j) {
          uint16_t b = 0;
          std::memcpy(&b, mkn->src->data + 2 * j, 2);
          g[static_cast<size_t>(j)] = blocks::blk_bf16(b) + 1.0f;
        }
        blocks::kv_pair_scales(g.data(), s.head_dim, scale.data());
        hm.attention.pair_scales.push_back(std::move(scale));
      }
    }

    std::unique_ptr<blocks::QwenVisionEncoder> vision;
    if (om.folder.tensors().find("model.visual.patch_embed.proj.weight") != nullptr) {
      auto vr = blocks::QwenVisionEncoder::create(device, om.folder.tensors(), 1024);
      if (vr.is_ok()) {
        vision = std::move(*vr);
        TS_LOG_INFO("%s: loaded Qwen3.5/3.8 vision encoder (27 ViT blocks, max 1024 image tokens)", s.name.c_str());
      } else {
        TS_LOG_WARN("%s: vision encoder skipped (%s); serving text only", s.name.c_str(), vr.status().message().c_str());
      }
    }

    lm::LmModel m;
    m.id = s.name;
    m.max_context = s.max_context;
    m.prefill_chunk = s.prefill_chunk;
    m.max_prefill_chunk = attention->max_prefill_tokens();
    m.kv_auto_limit = s.kv_auto_limit;
    TS_ASSIGN_OR_RETURN(m.forward, lm::HybridForward::create(std::move(hm), std::move(image), std::move(attention), std::move(vision)));
    m.sampler = std::move(sampler);
    m.ops = std::make_unique<lm::BlockOps>();
    return m;
  };
  return f;
}

}  // namespace family
}  // namespace ts
