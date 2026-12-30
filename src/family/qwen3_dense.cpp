#include "family/qwen3_dense.h"

#include <cmath>

namespace ts {
namespace family {

namespace {

using weights::NumberFormat;
using weights::PlanMatrix;
using weights::TensorRole;

constexpr const char* kId = "qwen3";
// The tokenizer of the known models: 151,669 ids, 151,936 rows.
constexpr int kTokenizerIds = 151669;
const std::pair<const char*, engine::TokenId> kTokenIds[] = {
    {"<|endoftext|>", 151643}, {"<|im_start|>", 151644},  {"<|im_end|>", 151645}, {"<tool_call>", 151657},
    {"</tool_call>", 151658},  {"<think>", 151667},       {"</think>", 151668}};
constexpr size_t kKvAutoLimit = size_t{8} << 30;

Status bf16_vector(const weights::PlanItem* item, const char* name, int layer) {
  if (!item) return internal_error("qwen3: no %s in layer %d", name, layer);
  if (item->src->dtype != weights::StDType::kBF16)
    return unimplemented("tensor '%s' is %s; supported for norms: BF16", weights::shown(item->src->name).c_str(),
                         item->src->describe().c_str());
  return Status::ok();
}

// The matrix contract. Embedding and head: BF16 only.
Status check_matrix(const PlanMatrix* m, const char* name, int layer, bool bf16_only) {
  if (!m) return internal_error("qwen3: no %s in layer %d", name, layer);
  const weights::MatrixFormat& f = m->format;
  const std::string tensor = weights::shown(f.values->name);
  if (f.kind != NumberFormat::kBF16 && (bf16_only || (f.kind != NumberFormat::kNVFP4 && f.kind != NumberFormat::kOctane)))
    return unimplemented("matrix '%s' is %s; supported: BF16%s", tensor.c_str(), f.describe().c_str(), bf16_only ? "" : ", NVFP4, Octane");
  if (f.kind == NumberFormat::kNVFP4 && (f.out % 16 != 0 || f.in % 64 != 0))
    return unimplemented("matrix '%s' is %s; supported for NVFP4: outputs a multiple of 16, inputs a multiple of 64",
                         tensor.c_str(), f.describe().c_str());
  if (f.kind == NumberFormat::kOctane && (f.out % 16 != 0 || f.in % 16 != 0))
    return unimplemented("matrix '%s' is %s; supported for Octane: outputs and inputs a multiple of 16",
                         tensor.c_str(), f.describe().c_str());
  return Status::ok();
}

Status fill_manifest(const weights::HfModel& m, DenseManifest* d) {
  const weights::TensorPlan& p = m.plan;
  d->embedding = p.matrix(TensorRole::kEmbedding, -1);
  d->head = m.tied_head ? d->embedding : p.matrix(TensorRole::kHead, -1);
  d->final_norm = p.find(TensorRole::kFinalNorm, -1);
  d->image_bytes = p.total_bytes;
  TS_RETURN_IF_ERROR(check_matrix(d->embedding, "embedding", -1, true));
  TS_RETURN_IF_ERROR(check_matrix(d->head, "head", -1, true));
  TS_RETURN_IF_ERROR(bf16_vector(d->final_norm, "final norm", -1));
  for (int l = 0; l < static_cast<int>(m.config.num_hidden_layers); ++l) {
    DenseLayerTensors t;
    const struct {
      const PlanMatrix** to;
      TensorRole role;
      const char* name;
    } matrices[] = {{&t.q, TensorRole::kQProj, "q"},          {&t.k, TensorRole::kKProj, "k"},
                    {&t.v, TensorRole::kVProj, "v"},          {&t.o, TensorRole::kOProj, "o"},
                    {&t.gate, TensorRole::kGateProj, "gate"}, {&t.up, TensorRole::kUpProj, "up"},
                    {&t.down, TensorRole::kDownProj, "down"}};
    for (const auto& x : matrices) {
      *x.to = p.matrix(x.role, l);
      TS_RETURN_IF_ERROR(check_matrix(*x.to, x.name, l, false));
    }
    const struct {
      const weights::PlanItem** to;
      TensorRole role;
      const char* name;
    } vectors[] = {{&t.input_norm, TensorRole::kInputNorm, "input norm"}, {&t.post_norm, TensorRole::kPostNorm, "post norm"},
                   {&t.q_norm, TensorRole::kQNorm, "q norm"},             {&t.k_norm, TensorRole::kKNorm, "k norm"}};
    for (const auto& x : vectors) {
      *x.to = p.find(x.role, l);
      TS_RETURN_IF_ERROR(bf16_vector(*x.to, x.name, l));
    }
    if (t.gate->format.kind != t.up->format.kind)
      return unimplemented("layer %d: gate is %s and up is %s; supported: the same number format", l,
                           weights::number_format_name(t.gate->format.kind), weights::number_format_name(t.up->format.kind));
    d->layers.push_back(t);
  }
  return Status::ok();
}

engine::SamplingParams sampling(float temperature, float top_p, int top_k) {
  engine::SamplingParams p;
  p.temperature = temperature;
  p.top_p = top_p;
  p.top_k = top_k;
  return p;
}

// The folder's generation config on top of `p`.
engine::SamplingParams with_generation(const weights::HfGeneration& g, engine::SamplingParams p) {
  if (g.has_temperature) p.temperature = static_cast<float>(g.temperature);
  if (g.has_top_p) p.top_p = static_cast<float>(g.top_p);
  if (g.has_top_k) p.top_k = static_cast<int>(g.top_k);
  if (g.min_p) p.min_p = static_cast<float>(*g.min_p);
  if (g.repetition_penalty) p.repetition_penalty = static_cast<float>(*g.repetition_penalty);
  if (g.presence_penalty) p.presence_penalty = static_cast<float>(*g.presence_penalty);
  if (g.frequency_penalty) p.frequency_penalty = static_cast<float>(*g.frequency_penalty);
  if (g.max_new_tokens) p.max_tokens = static_cast<int>(*g.max_new_tokens);
  if (g.has_do_sample && !g.do_sample) p.temperature = 0.0f;
  return p;
}

Result<ServeSpec> serve_values(const weights::HfModel& m) {
  ServeSpec s;
  const weights::HfGeneration& g = m.generation;
  if (m.profile) {
    // The model card. The generation config holds the thinking set only, so it replaces
    // that; of the plain set the card's three values stay.
    s.thinking = with_generation(g, sampling(0.6f, 0.95f, 20));
    s.plain = with_generation(g, engine::SamplingParams());
    s.plain.temperature = g.has_do_sample && !g.do_sample ? 0.0f : 0.7f;
    s.plain.top_p = 0.8f;
    s.plain.top_k = 20;
    for (const auto& t : kTokenIds) s.token_ids.emplace_back(t.first, t.second);
  } else {
    s.thinking = s.plain = with_generation(g, engine::SamplingParams());
  }
  for (const engine::SamplingParams* p : {&s.thinking, &s.plain})
    TS_RETURN_IF_ERROR(engine::validate_sampling(*p).with_context("generation_config.json"));
  s.max_new_tokens = static_cast<int>(g.max_new_tokens.value_or(0));
  s.chat_format = "qwen3";
  s.profile = &engine::kQwen3;
  // Every end id of the generation config (both of 151645 and 151643 in the known models), else the config's.
  for (int64_t id : g.eos_token_ids) s.stop_ids.push_back(static_cast<engine::TokenId>(id));
  if (s.stop_ids.empty() && m.config.eos_token_id >= 0) s.stop_ids.push_back(static_cast<engine::TokenId>(m.config.eos_token_id));
  if (s.stop_ids.empty()) return invalid_argument("no end-of-turn id in generation_config.json or config.json");
  // Replies. An unknown model has only its end ids.
  if (m.profile) {
    s.reply = engine::qwen3_reply_format();
  } else {
    s.reply.kind = engine::ReplyFormat::Kind::kInlineThink;
    s.reply.stop_on_all_ends = true;
  }
  s.reply.end_of_turn = s.stop_ids;
  return s;
}

}  // namespace

Result<Qwen3Dense> qwen3_dense(const weights::HfModel& m, const CreateOptions& options) {
  if (m.family != kId) return invalid_argument("a '%s' model is not '%s'", m.family.c_str(), kId);
  const weights::Qwen3Config& c = m.config;
  Qwen3Dense r;
  ModelSpec& s = r.spec;
  s.family = kId;
  s.name = m.profile ? m.profile->name : kId;
  s.tested = m.tested;
  s.width = static_cast<int>(c.hidden_size);
  s.ffn = static_cast<int>(c.intermediate_size);
  s.heads = static_cast<int>(c.num_attention_heads);
  s.kv_heads = static_cast<int>(c.num_key_value_heads);
  s.head_dim = static_cast<int>(c.head_dim);
  s.embed_rows = static_cast<int>(c.vocab_size);
  s.max_context = static_cast<int>(c.max_position_embeddings);
  s.schedule.assign(static_cast<size_t>(c.num_hidden_layers), LayerKind::kAttnSwiglu);
  s.tied_head = m.tied_head;
  s.rms_eps = c.rms_norm_eps;
  s.rope_theta = c.rope_theta;
  s.rope_dims = s.head_dim;
  s.score_scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(s.head_dim)));
  s.kv_auto_limit = kKvAutoLimit;

  // The ids that exist: no config says it.
  s.sample_rows = m.profile ? kTokenizerIds : options.tokenizer_ids;
  if (s.sample_rows <= 0)
    return invalid_argument("%s: the config is of no known model, so the tokenizer's id count is needed", s.name.c_str());
  if (options.tokenizer_ids > 0 && options.tokenizer_ids != s.sample_rows)
    return invalid_argument("%s has %d token ids, the tokenizer has %d", s.name.c_str(), s.sample_rows, options.tokenizer_ids);
  if (s.sample_rows > s.embed_rows)
    return invalid_argument("%s: %d token ids, but %d embedding rows", s.name.c_str(), s.sample_rows, s.embed_rows);

  TS_RETURN_IF_ERROR(fill_manifest(m, &r.manifest));
  TS_ASSIGN_OR_RETURN(s.state.kv, lm::kv_layout(options.kv_type, s.layers(), s.kv_heads, s.head_dim));
  TS_ASSIGN_OR_RETURN(r.serve, serve_values(m));
  for (engine::TokenId id : r.serve.stop_ids)
    if (id >= s.sample_rows) return invalid_argument("end-of-turn id %d is not one of the %d token ids", id, s.sample_rows);

  if (options.kv_type != lm::KvType::kFp16) s.notes.push_back("compressed KV can reduce accuracy");
  if (m.formats & weights::format_bit(NumberFormat::kNVFP4))
    s.notes.push_back(std::string("weights-only NVFP4: activation FP4") + (m.quant.kv_fp8 ? " and KV FP8" : "") +
                      " of the producer are not used" + (m.quant.layout == weights::Nvfp4Layout::kCompressedTensors ? " (compressed-tensors layout)" : ""));
  return r;
}

Family qwen3_dense_family(MakeBlocks make_blocks) {
  Family f;
  f.id = kId;
  f.describe = [](const weights::HfModel& model, const CreateOptions& options) -> Result<Description> {
    TS_ASSIGN_OR_RETURN(Qwen3Dense r, qwen3_dense(model, options));
    return Description{std::move(r.spec), std::move(r.serve)};
  };
  f.create = [make_blocks](backend::Device& device, const OpenModel& model, const CreateOptions& options) -> Result<lm::LmModel> {
    TS_ASSIGN_OR_RETURN(Qwen3Dense r, qwen3_dense(model.model, options));
    const ModelSpec& s = r.spec;
    TS_RETURN_IF_ERROR(weights::check_tested_on(model.model, device.info().arch, options.allow_untested));
    TS_RETURN_IF_ERROR(lm::check_kv_device(options.kv_type, device.info().arch));
    if (!make_blocks) return unimplemented("%s: this program has no device code for family '%s'", s.name.c_str(), kId);
    TS_ASSIGN_OR_RETURN(lm::LmModel m, make_blocks(device, model, r));
    if (!m.forward || !m.sampler || !m.ops) return internal_error("%s: incomplete device code", s.name.c_str());
    const lm::ModelShape shape = m.forward->shape();
    const blocks::StateLayout state = m.forward->state();
    if (shape.embed_rows != s.embed_rows || shape.sample_rows != s.sample_rows)
      return internal_error("%s: the device code has %d rows and samples %d ids, the recipe says %d and %d", s.name.c_str(),
                            shape.embed_rows, shape.sample_rows, s.embed_rows, s.sample_rows);
    const blocks::KvLayout &a = state.kv, &b = s.state.kv;
    if (a.format != b.format || a.codec != b.codec || a.layers != b.layers || a.heads != b.heads || a.head_dim != b.head_dim ||
        a.block_tokens != b.block_tokens || a.block_bytes != b.block_bytes ||
        state.fixed.bytes_per_seq != s.state.fixed.bytes_per_seq)
      return internal_error("%s: the state of the device code is not the recipe's", s.name.c_str());
    m.id = s.name;
    m.max_context = s.max_context;
    m.prefill_chunk = s.prefill_chunk;
    m.kv_auto_limit = s.kv_auto_limit;
    return m;
  };
  return f;
}

}  // namespace family
}  // namespace ts
