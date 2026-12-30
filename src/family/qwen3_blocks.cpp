#include "family/qwen3_blocks.h"

#include <algorithm>
#include <cstring>
#include <initializer_list>

#include "blocks/kv_codecs_split.h"
#include "blocks/nvfp4_format.h"
#include "core/log.h"
#include "lm/block_ops.h"
#include "lm/block_sampler.h"

namespace ts {
namespace family {

namespace {

using weights::PlanItem;
using weights::PlanMatrix;
using weights::TensorPart;
using weights::TensorRole;

const PlanItem* values(const weights::TensorPlan& plan, const PlanMatrix* m) {
  return m ? plan.find(m->role, m->layer, TensorPart::kValues) : nullptr;
}

const uint16_t* at(const uint8_t* base, const PlanItem* i) {
  return reinterpret_cast<const uint16_t*>(reinterpret_cast<uintptr_t>(base) + i->offset);
}

// A vector of the recipe (its places are the folder's plan's) in the plan that is loaded.
Result<const uint16_t*> vector_at(const weights::TensorPlan& plan, const uint8_t* base, const PlanItem* of) {
  const PlanItem* i = plan.find(of->role, of->layer, of->part);
  if (!i) return internal_error("tensor '%s' is not in the plan", weights::shown(of->src->name).c_str());
  return at(base, i);
}

Result<blocks::MatrixDesc> matrix(const weights::TensorPlan& plan, const uint8_t* base, const PlanMatrix* m, const char* what) {
  const PlanItem* i = values(plan, m);
  if (!i) return internal_error("%s is not in the plan", what);
  blocks::MatrixDesc d;
  d.n = static_cast<int>(m->format.out);
  d.k = static_cast<int>(m->format.in);
  if (m->format.kind == weights::NumberFormat::kNVFP4) {
    const PlanItem* scales = plan.find(m->role, m->layer, TensorPart::kScales);
    const weights::StTensor* s = m->format.global_scale;
    if (!scales || !s || !s->data) return internal_error("the scales of %s are not in the plan", what);
    TS_RETURN_IF_ERROR(blocks::nvfp4::check_shape(d.n, d.k, weights::shown(m->format.values->name).c_str()));
    d.format = blocks::MatrixFormat::kNVFP4;
    d.data = at(base, i);
    d.scales = at(base, scales);
    d.num_segments = 1;
    d.segments[0].row_end = d.n;
    d.segments[0].scale = m->format.nvfp4_scale();
    TS_RETURN_IF_ERROR(blocks::nvfp4::check_s(d.segments[0].scale, weights::shown(s->name).c_str()));
    return d;
  }
  if (m->format.kind == weights::NumberFormat::kOctane) {
    const PlanItem* meta = plan.find(m->role, m->layer, TensorPart::kScales);
    if (!meta) return internal_error("the octane metadata of %s is not in the plan", what);
    d.format = blocks::MatrixFormat::kOctane;
    d.data = at(base, i);
    d.scales = at(base, meta);
    return d;
  }
  if (m->format.kind != weights::NumberFormat::kBF16)
    return unimplemented("matrix '%s' is %s; there are kernels for: BF16, NVFP4, Octane", weights::shown(m->format.values->name).c_str(),
                         m->format.describe().c_str());
  d.format = blocks::MatrixFormat::kBF16;
  d.data = at(base, i);
  return d;
}

}  // namespace

Result<weights::TensorPlan> qwen3_device_plan(const Qwen3Dense& r, const weights::TensorPlan& plan) {
  weights::TensorPlan d;
  d.matrices = plan.matrices;
  auto place = [&](TensorRole role, int layer, TensorPart part) -> Status {
    const PlanItem* i = plan.find(role, layer, part);
    if (!i) return part == TensorPart::kScales ? Status::ok() : internal_error("a tensor of layer %d is not in the plan", layer);
    return d.add(i->src, role, layer, part);
  };
  auto pair = [&](std::initializer_list<TensorRole> roles, int l) -> Status {  // all codes, then all scales
    for (TensorPart part : {TensorPart::kValues, TensorPart::kScales})
      for (TensorRole role : roles) TS_RETURN_IF_ERROR(place(role, l, part));
    return Status::ok();
  };
  TS_RETURN_IF_ERROR(place(TensorRole::kEmbedding, -1, TensorPart::kValues));
  if (r.manifest.head != r.manifest.embedding) TS_RETURN_IF_ERROR(place(TensorRole::kHead, -1, TensorPart::kValues));
  TS_RETURN_IF_ERROR(place(TensorRole::kFinalNorm, -1, TensorPart::kValues));
  for (int l = 0; l < static_cast<int>(r.manifest.layers.size()); ++l) {
    TS_RETURN_IF_ERROR(pair({TensorRole::kQProj, TensorRole::kKProj, TensorRole::kVProj}, l));
    TS_RETURN_IF_ERROR(pair({TensorRole::kOProj}, l));
    TS_RETURN_IF_ERROR(pair({TensorRole::kGateProj}, l));
    TS_RETURN_IF_ERROR(pair({TensorRole::kUpProj}, l));
    TS_RETURN_IF_ERROR(pair({TensorRole::kDownProj}, l));
    for (TensorRole n : {TensorRole::kInputNorm, TensorRole::kPostNorm, TensorRole::kQNorm, TensorRole::kKNorm})
      TS_RETURN_IF_ERROR(place(n, l, TensorPart::kValues));
  }
  return d;
}

lm::LayoutFn qwen3_layout(const Qwen3Dense& r) {
  std::vector<const weights::StTensor*> codes, scales;
  for (const DenseLayerTensors& t : r.manifest.layers)
    for (const PlanMatrix* m : {t.q, t.k, t.v, t.o, t.gate, t.up, t.down}) {
      if (m->format.kind != weights::NumberFormat::kNVFP4) continue;
      codes.push_back(m->format.values);
      scales.push_back(m->format.scales);
    }
  std::sort(codes.begin(), codes.end());
  std::sort(scales.begin(), scales.end());
  return [codes, scales](const PlanItem& i) -> lm::ItemLayout {
    lm::ItemLayout l;
    if (std::binary_search(codes.begin(), codes.end(), i.src)) {
      const int k = static_cast<int>(i.row_bytes * 2);
      l.rows = 16;
      l.place = [k](const uint8_t* src, uint64_t rows, uint8_t* dst) { blocks::nvfp4::pack_codes(src, k, 0, static_cast<int>(rows), dst); };
    } else if (std::binary_search(scales.begin(), scales.end(), i.src)) {
      const int k = static_cast<int>(i.row_bytes * 16);
      l.rows = 16;
      l.place = [k](const uint8_t* src, uint64_t rows, uint8_t* dst) { blocks::nvfp4::pack_scales(src, k, 0, static_cast<int>(rows), dst); };
    }
    return l;
  };
}

Result<lm::DenseModel> qwen3_model(const Qwen3Dense& r, const weights::TensorPlan& plan, const uint8_t* base,
                                   const Qwen3BlockOptions& options) {
  const ModelSpec& s = r.spec;
  for (LayerKind k : s.schedule)
    if (k != LayerKind::kAttnSwiglu) return unimplemented("%s: a layer kind that is not built", s.name.c_str());
  if (s.schedule.size() != r.manifest.layers.size()) return internal_error("%s: %zu layers in the schedule, %zu in the manifest", s.name.c_str(), s.schedule.size(), r.manifest.layers.size());
  lm::DenseModel m;
  m.width = s.width;
  m.ffn = s.ffn;
  m.embed_rows = s.embed_rows;
  m.sample_rows = s.sample_rows;
  m.head_rows = options.all_logits ? s.embed_rows : s.sample_rows;
  m.rms_eps = s.rms_eps;
  m.residual_f32 = s.residual == ResidualType::kF32;
  m.attention.heads = s.heads;
  m.attention.kv_heads = s.kv_heads;
  m.attention.head_dim = s.head_dim;
  m.attention.norm_eps = s.rms_eps;
  m.attention.score_scale = s.score_scale;
  m.attention.rope_theta = s.rope_theta;
  m.attention.rope_dims = s.rope_dims;
  m.attention.rope_half = s.rope_layout == RopeLayout::kHalf;
  m.state = s.state;
  TS_ASSIGN_OR_RETURN(const blocks::MatrixDesc embedding, matrix(plan, base, r.manifest.embedding, "the embedding"));
  m.embedding = static_cast<const uint16_t*>(embedding.data);
  TS_ASSIGN_OR_RETURN(m.head, matrix(plan, base, r.manifest.head, "the head"));
  TS_ASSIGN_OR_RETURN(m.final_norm, vector_at(plan, base, r.manifest.final_norm));
  for (const DenseLayerTensors& t : r.manifest.layers) {
    lm::DenseLayer d;
    TS_ASSIGN_OR_RETURN(d.q, matrix(plan, base, t.q, "q"));
    TS_ASSIGN_OR_RETURN(d.k, matrix(plan, base, t.k, "k"));
    TS_ASSIGN_OR_RETURN(d.v, matrix(plan, base, t.v, "v"));
    TS_ASSIGN_OR_RETURN(d.o, matrix(plan, base, t.o, "o"));
    TS_ASSIGN_OR_RETURN(d.gate, matrix(plan, base, t.gate, "gate"));
    TS_ASSIGN_OR_RETURN(d.up, matrix(plan, base, t.up, "up"));
    TS_ASSIGN_OR_RETURN(d.down, matrix(plan, base, t.down, "down"));
    // q, k and v follow each other in the image without a gap (their bytes fill whole alignment units): one matrix and one
    // launch, with no copy.
    const PlanItem *q = values(plan, t.q), *k = values(plan, t.k), *v = values(plan, t.v);
    auto follow = [](const PlanItem* a, const PlanItem* b, const PlanItem* c) {
      return a && b && c && b->offset == a->offset + a->nbytes && c->offset == b->offset + b->nbytes;
    };
    const int l = t.q->layer;
    const bool bf16 = d.q.format == blocks::MatrixFormat::kBF16 && d.k.format == d.q.format && d.v.format == d.q.format;
    const bool nvfp4 = d.q.format == blocks::MatrixFormat::kNVFP4 && d.k.format == d.q.format && d.v.format == d.q.format &&
                       follow(plan.find(TensorRole::kQProj, l, TensorPart::kScales), plan.find(TensorRole::kKProj, l, TensorPart::kScales),
                              plan.find(TensorRole::kVProj, l, TensorPart::kScales));
    if (options.stack_qkv && (bf16 || nvfp4) && follow(q, k, v)) {
      d.qkv = d.q;
      d.qkv.n = d.q.n + d.k.n + d.v.n;
      if (nvfp4) {  // each keeps its scale, as a segment
        int row = 0;
        for (const blocks::MatrixDesc* m1 : {&d.q, &d.k, &d.v}) {
          blocks::ScaleSegment& g = d.qkv.segments[m1 == &d.q ? 0 : m1 == &d.k ? 1 : 2];
          g.row_begin = row;
          g.row_end = row += m1->n;
          g.scale = m1->segments[0].scale;
        }
        d.qkv.num_segments = 3;
      }
    }
    TS_ASSIGN_OR_RETURN(d.input_norm, vector_at(plan, base, t.input_norm));
    TS_ASSIGN_OR_RETURN(d.post_norm, vector_at(plan, base, t.post_norm));
    TS_ASSIGN_OR_RETURN(d.q_norm, vector_at(plan, base, t.q_norm));
    TS_ASSIGN_OR_RETURN(d.k_norm, vector_at(plan, base, t.k_norm));
    m.layers.push_back(d);
    const weights::StTensor* gain = t.k_norm->src;  // BF16 [head_dim], checked by the recipe
    if (!gain || !gain->data) continue;             // headers without data
    std::vector<float> g, scale(static_cast<size_t>(s.head_dim));
    for (int j = 0; j < s.head_dim; ++j) {
      uint16_t b;
      std::memcpy(&b, gain->data + 2 * j, 2);
      g.push_back(blocks::blk_bf16(b));
    }
    blocks::kv_pair_scales(g.data(), s.head_dim, scale.data());
    m.attention.pair_scales.push_back(std::move(scale));
  }
  return m;
}

MakeBlocks qwen3_blocks(Qwen3BlockOptions o) {
  return [o](backend::Device& device, const OpenModel& model, const Qwen3Dense& r) -> Result<lm::LmModel> {
    const ModelSpec& s = r.spec;
    if (!o.attention) return unimplemented("%s: this program has no attention kernels", s.name.c_str());
    TS_ASSIGN_OR_RETURN(const weights::TensorPlan plan, qwen3_device_plan(r, model.model.plan));
    // Every refusal that needs no device memory comes before the weights.
    TS_RETURN_IF_ERROR(qwen3_model(r, plan, nullptr, o).status());
    TS_ASSIGN_OR_RETURN(std::unique_ptr<lm::Attention> attention, o.attention());
    const std::vector<int32_t> ban = r.serve.reply.think_open >= 0 ? std::vector<int32_t>{r.serve.reply.think_open} : std::vector<int32_t>{};
    TS_ASSIGN_OR_RETURN(std::unique_ptr<lm::BlockSampler> sampler, lm::BlockSampler::create(s.sample_rows, ban));
    size_t free_b = 0, total_b = 0;
    TS_RETURN_IF_ERROR(device.memory_usage(&free_b, &total_b));
    if (plan.total_bytes > free_b)
      return resource_exhausted("%s: the weights are %llu bytes, %zu of %zu device bytes are free", s.name.c_str(),
                                static_cast<unsigned long long>(plan.total_bytes), free_b, total_b);
    backend::Buffer image;
    lm::UploadOptions upload = o.upload;
    upload.layout = qwen3_layout(r);
    lm::UploadStats st;
    {
      TS_ASSIGN_OR_RETURN(std::unique_ptr<backend::Stream> stream, device.create_stream());
      TS_RETURN_IF_ERROR(lm::upload_plan(plan, device, *stream, &image, upload, &st).with_context(s.name + " weights"));
    }
    TS_LOG_INFO("%s: %.2f GB of weights on the device through %.1f MB of pinned memory", s.name.c_str(), st.bytes / 1e9, st.pinned_bytes / 1e6);
    TS_ASSIGN_OR_RETURN(lm::DenseModel dm, qwen3_model(r, plan, image.as<uint8_t>(), o));
    lm::LmModel m;
    m.max_prefill_chunk = attention->max_prefill_tokens();
    TS_ASSIGN_OR_RETURN(m.forward, lm::DenseForward::create(std::move(dm), std::move(image), std::move(attention)));
    m.sampler = std::move(sampler);
    m.ops = std::make_unique<lm::BlockOps>();
    return m;
  };
}

}  // namespace family
}  // namespace ts
