// Inkling 2 Mini family recipe and runner over model::Inkling2MiniModel.
#include "family/inkling2.h"

#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <numeric>
#include <string>

#include "constrain/constrain.h"
#include "core/log.h"
#include "core/sha256.h"
#include "core/timer.h"
#include "engine/model_profile.h"
#include "engine/reply_format.h"
#include "engine/warm_rows.h"
#include "lm/lm_engine.h"
#include "spec_decode/drafter.h"
#include "vision/encoder.h"
#include "weights/convert.h"
#include "weights/drafter_convert.h"
#include "weights/file.h"
#include "weights/loader.h"

namespace ts {
namespace engine {

namespace {
// A sequence's device error word as the status its request fails with.
Status word_status(uint32_t word) {
  if (word == 0) return Status::ok();
  return internal_error("device error word 0x%x (%s)", word, model::device_error_names(word).c_str());
}
}  // namespace

Inkling2MiniRunner::Inkling2MiniRunner(model::Inkling2MiniModel& model, vision::Encoder* encoder, spec::Drafter* drafter)
    : m_(model), enc_(encoder), drafter_(drafter) {
  // Every prefill chunk and verify step feeds the drafter context (plain decode steps never capture).
  if (drafter_) init_ = m_.set_capture([d = drafter_](const model::CaptureView& v) { return d->consume(v); });
}

int Inkling2MiniRunner::max_draft() const {
  return drafter_ ? std::min(spec::kMaxDraft, model::kMaxVerifyTokens - 1) : 0;
}

Status Inkling2MiniRunner::speculate(const std::vector<int>& seqs, int k, const std::vector<TokenId>& stop_ids,
                                    std::vector<std::vector<sched::SampledToken>>* out) {
  if (!drafter_) return sched::ModelRunner::speculate(seqs, k, stop_ids, out);
  if (k < 1 || k > max_draft()) return invalid_argument("engine: draft length %d not in 1..%d", k, max_draft());
  spec::DraftArgs a;
  a.seq = seqs;
  for (int s : seqs) a.pos.push_back(m_.npast(s));  // the anchor (last sampled token) goes at position npast
  a.last_tok = m_.last_tokens_device();
  a.k = k;
  batch_.clear();  // verify drops the model's decode batch: set it again before the next plain step
  TS_RETURN_IF_ERROR(drafter_->draft(a).with_context("draft"));
  model::VerifyOptions vo;
  vo.seqs = seqs;
  vo.k = k;
  vo.drafts = drafter_->drafts();
  vo.drafts_ld = spec::kMaxDraft;
  vo.stop_ids.assign(stop_ids.begin(), stop_ids.end());
  model::VerifyResult vr;
  TS_RETURN_IF_ERROR(m_.verify(vo, &vr).with_context("verify"));
  out->assign(seqs.size(), {});
  for (size_t i = 0; i < seqs.size() && i < vr.tokens.size(); ++i)
    for (int32_t id : vr.tokens[i]) {
      sched::SampledToken t;
      t.id = id;
      (*out)[i].push_back(t);
    }
  for (size_t i = 0; i < out->size() && i < vr.errors.size(); ++i)
    if (!(*out)[i].empty()) (*out)[i][0].error = word_status(vr.errors[i]);
  return Status::ok();
}

Status Inkling2MiniRunner::warm_spec(int max_k, int max_rows) {
  if (!drafter_ || max_k <= 0) return Status::ok();
  max_k = std::min(max_k, max_draft());
  const int rows_max = std::min({max_rows, m_.options().max_batch, m_.options().max_seqs});
  Timer t;
  for (int rows = 1; rows <= rows_max; ++rows) {
    std::vector<int> seqs;
    Status st;
    for (int i = 0; i < rows && st.is_ok(); ++i) {
      auto s = m_.add_sequence(64);
      if (!s.is_ok()) {
        st = s.status();
        break;
      }
      seqs.push_back(*s);
      const int32_t ids[2] = {1, 2};
      model::PrefillOptions o;
      st = m_.prefill(*s, ids, 2, o, nullptr);
    }
    // Each round commits 1..k+1 tokens: 2 + 8 rounds x 9 tokens stays inside the 64-token cap.
    std::vector<std::vector<sched::SampledToken>> out;
    for (int k = 1; k <= max_k && st.is_ok(); ++k) st = speculate(seqs, k, {}, &out);
    for (int s : seqs) (void)m_.remove_sequence(s);
    batch_.clear();
    TS_RETURN_IF_ERROR(st.with_context("warming speculative rounds"));
  }
  size_t free_b = 0, total_b = 0;
  (void)m_.device().memory_usage(&free_b, &total_b);
  TS_LOG_INFO("engine: speculative rounds warm (k 1..%d, 1..%d rows) in %.1f s; drafter %.2f GB; %.2f GB device memory free",
              max_k, rows_max, t.elapsed_s(), drafter_->device_bytes() / 1e9, free_b / 1e9);
  return Status::ok();
}

Result<std::unique_ptr<spec::Drafter>> create_drafter(model::Inkling2MiniModel& model, const weights::WeightFile& file) {
  const model::Inkling2MiniOptions& mo = model.options();
  spec::DrafterOptions o;
  o.max_seqs = mo.max_seqs;
  // A draft step reads kMaxSlots positions past its anchor; cap drafter KV at 32K so 1M-context models fit VRAM.
  o.max_context = std::min(mo.max_context, 32768) + spec::kMaxSlots;
  o.max_rows = mo.max_batch;
  o.max_tokens = std::max(mo.prefill_chunk, mo.max_batch * model::kMaxVerifyTokens);
  o.keep_all_cm = false;  // serving: the 16-position C_M ring
  TS_ASSIGN_OR_RETURN(std::unique_ptr<spec::Drafter> d,
                      spec::Drafter::create(model.device(), model.stream(), file, model.weights(), o));
  d->set_graphs(true);
  return d;
}

int Inkling2MiniRunner::max_seqs() const { return m_.options().max_seqs; }
int Inkling2MiniRunner::max_batch() const { return m_.options().max_batch; }
int Inkling2MiniRunner::max_context() const { return m_.options().max_context; }
int Inkling2MiniRunner::prefill_chunk() const { return m_.options().prefill_chunk; }
int Inkling2MiniRunner::blocks_total() const { return static_cast<int>(m_.kv_blocks()); }
int Inkling2MiniRunner::blocks_free() const { return static_cast<int>(m_.kv_blocks_free()); }

int Inkling2MiniRunner::kv_blocks_for_cap(int cap) {
  const int nb = (cap + model::kKvBlockTokens - 1) / model::kKvBlockTokens;
  return std::min(nb, model::kLocalRingBlocks) * model::kNumLocalSlots + nb * model::kNumGlobalSlots;
}
int Inkling2MiniRunner::blocks_for_cap(int cap) const { return kv_blocks_for_cap(cap); }

Result<int> Inkling2MiniRunner::add_sequence(int cap) {
  batch_.clear();
  return m_.add_sequence(cap);
}

Status Inkling2MiniRunner::remove_sequence(int seq) {
  batch_.clear();
  params_.erase(seq);
  masked_.erase(seq);
  banned_.erase(seq);
  images_.erase(seq);
  return m_.remove_sequence(seq);
}

Status Inkling2MiniRunner::apply_params(int seq) {
  auto it = params_.find(seq);
  if (it == params_.end()) return internal_error("engine: sequence %d has no sampling params", seq);
  model::SampleParams s = it->second;
  if (masked_[seq]) s.flags |= kernels::sampling::kSampleUseMask;
  if (banned_[seq]) s.flags |= kernels::sampling::kSampleBanThinking;
  // Takes effect at the next decode_set_batch (the decode rows' params are uploaded there) and at the
  // next prefill's sample.
  batch_.clear();
  return m_.set_sample_params(seq, s);
}

int Inkling2MiniRunner::mask_words() const { return kernels::sampling::kMaskWords; }

Status Inkling2MiniRunner::set_masks(const std::vector<int>& seqs, const std::vector<const uint32_t*>& masks) {
  if (seqs.size() != masks.size()) return internal_error("engine: %zu mask rows for %zu sequences", masks.size(), seqs.size());
  for (size_t i = 0; i < seqs.size(); ++i) {
    const bool want = masks[i] != nullptr;
    if (masked_[seqs[i]] != want) {
      masked_[seqs[i]] = want;
      TS_RETURN_IF_ERROR(apply_params(seqs[i]));
    }
  }
  return m_.set_allow_masks(masks);
}

Status Inkling2MiniRunner::set_thinking_ban(int seq, bool ban) {
  if (ban && !can_ban_) return unimplemented("this engine has no thinking ban");
  if (banned_[seq] == ban) return Status::ok();
  banned_[seq] = ban;
  return apply_params(seq);
}

Status Inkling2MiniRunner::set_images(int seq, const std::vector<TokenId>& prompt, const std::vector<vision::Image>& images) {
  images_.erase(seq);
  if (images.empty()) return Status::ok();
  if (!enc_) return unimplemented("this engine has no vision encoder");
  SeqImages si;
  std::vector<vision::EncodeTiming> timings;
  TS_RETURN_IF_ERROR(vision::image_features_for_prompt(*enc_, prompt, images, &si.rows, &timings));
  double ms = 0;
  for (const auto& t : timings) ms += t.total_ms;
  TS_LOG_REQUEST("engine: sequence %d: %zu image(s), %zu rows encoded in %.1f ms", seq, images.size(),
               si.rows.size() / model::kHidden, ms);
  images_[seq] = std::move(si);
  return Status::ok();
}

Status Inkling2MiniRunner::set_sampling(int seq, const SamplingParams& p, uint64_t seed) {
  model::SampleParams s{};
  s.temperature = p.temperature;
  s.top_p = p.top_p;
  s.min_p = p.min_p;
  s.presence_penalty = p.presence_penalty;
  s.frequency_penalty = p.frequency_penalty;
  s.repetition_penalty = p.repetition_penalty;
  s.top_k = p.top_k;
  s.n_bias = 0;
  s.seed = seed;
  s.flags = 0;
  s.top_logprobs = 0;
  params_[seq] = s;
  masked_[seq] = false;  // set_masks turns it on for masked samples
  banned_[seq] = false;  // set_thinking_ban turns it on for hard off and after a forced close
  return apply_params(seq);
}

void host_logprobs(const float* x, int vocab, TokenId id, int top, sched::SampledToken* out) {
  float mx = -INFINITY;
  for (int i = 0; i < vocab; ++i)
    if (std::isfinite(x[i])) mx = std::max(mx, x[i]);
  double sum = 0.0;
  for (int i = 0; i < vocab; ++i)
    if (std::isfinite(x[i])) sum += std::exp(static_cast<double>(x[i]) - mx);
  const double lse = mx + std::log(sum);
  auto lp = [&](int i) { return std::isfinite(x[i]) ? static_cast<float>(x[i] - lse) : -INFINITY; };
  out->logprob = id >= 0 && id < vocab ? lp(id) : -INFINITY;
  out->top.clear();
  if (top <= 0) return;
  top = std::min(top, vocab);
  std::vector<int> idx(vocab);
  std::iota(idx.begin(), idx.end(), 0);
  auto better = [&](int a, int b) {
    const float va = std::isfinite(x[a]) ? x[a] : -INFINITY, vb = std::isfinite(x[b]) ? x[b] : -INFINITY;
    return va > vb || (va == vb && a < b);
  };
  std::partial_sort(idx.begin(), idx.begin() + top, idx.end(), better);
  for (int i = 0; i < top; ++i) out->top.push_back({idx[i], lp(idx[i])});
}

Status Inkling2MiniRunner::prefill(int seq, const TokenId* ids, int n, bool last, int top_lp, sched::SampledToken* out) {
  if (std::find(batch_.begin(), batch_.end(), seq) != batch_.end()) batch_.clear();
  model::PrefillOptions o;
  o.sample = last;
  // Images: this call's placeholders take the next rows (the model maps the placeholders of one call).
  auto img = images_.find(seq);
  if (img != images_.end()) {
    size_t k = 0;
    for (int i = 0; i < n; ++i) k += ids[i] == model::kImageTokenId;
    const size_t total = img->second.rows.size() / model::kHidden;
    if (img->second.next + k > total)
      return internal_error("engine: sequence %d: %zu image placeholders, %zu rows left", seq, k, total - img->second.next);
    if (k > 0) {
      const auto* b = img->second.rows.data() + img->second.next * model::kHidden;
      o.image_features.assign(b, b + k * model::kHidden);
      img->second.next += k;
    }
    if (last) images_.erase(img);
  }
  const bool want_lp = last && top_lp >= 0;
  if (want_lp) o.logit_positions = {m_.npast(seq) + n - 1};
  model::PrefillResult r;
  TS_RETURN_IF_ERROR(m_.prefill(seq, ids, n, o, &r));
  if (!last) return Status::ok();
  // The word is sticky, so it also covers the earlier slices of this prompt.
  std::vector<uint32_t> errors;
  TS_ASSIGN_OR_RETURN(std::vector<int32_t> sampled, m_.last_tokens({seq}, &errors));
  out->id = sampled[0];
  out->error = word_status(errors[0]);
  if (want_lp) host_logprobs(r.logits.data(), model::kVocab, out->id, top_lp, out);
  return Status::ok();
}

Status Inkling2MiniRunner::decode(const std::vector<int>& seqs, const std::vector<int>& top_lp,
                                 std::vector<sched::SampledToken>* out) {
  if (seqs != batch_) {
    TS_RETURN_IF_ERROR(m_.decode_set_batch(seqs));
    batch_ = seqs;
  }
  bool want_lp = false;
  for (int t : top_lp) want_lp = want_lp || t >= 0;
  std::vector<float> logits;
  model::DecodeStepOptions o;
  if (want_lp) o.logits = &logits;
  Status s = m_.decode_step(o);
  if (!s.is_ok()) {
    batch_.clear();
    return s;
  }
  out->assign(seqs.size(), sched::SampledToken{});
  std::vector<uint32_t> errors;
  TS_ASSIGN_OR_RETURN(std::vector<int32_t> ids, m_.last_tokens(seqs, &errors));
  for (size_t i = 0; i < seqs.size(); ++i) {
    (*out)[i].id = ids[i];
    (*out)[i].error = word_status(errors[i]);
    if (top_lp[i] >= 0)
      host_logprobs(logits.data() + i * static_cast<size_t>(model::kVocab), model::kVocab, (*out)[i].id, top_lp[i], &(*out)[i]);
  }
  return Status::ok();
}

Status Inkling2MiniRunner::warm_graphs(int max_len) {
  const int rows_max = std::min(m_.options().max_batch, m_.options().max_seqs);
  Timer t;
  for (int rows : warm_row_counts(rows_max)) {
    std::vector<int> seqs;
    Status st;
    for (int i = 0; i < rows && st.is_ok(); ++i) {
      auto s = m_.add_sequence(16);
      if (!s.is_ok()) {
        st = s.status();
        break;
      }
      seqs.push_back(*s);
      const int32_t id = 1;
      model::PrefillOptions o;
      st = m_.prefill(*s, &id, 1, o, nullptr);
    }
    if (st.is_ok()) st = m_.decode_set_batch(seqs);
    if (st.is_ok()) st = m_.warm_decode_graphs(max_len);
    for (int s : seqs) (void)m_.remove_sequence(s);
    batch_.clear();
    TS_RETURN_IF_ERROR(st.with_context("warming decode graphs"));
  }
  TS_LOG_INFO("engine: decode graphs warm up to %d positions in %.1f s", max_len, t.elapsed_s());
  return Status::ok();
}

namespace {

// A src/constrain Matcher as a scheduler constraint.
class MatcherConstraint final : public sched::TokenConstraint {
 public:
  MatcherConstraint(std::shared_ptr<const constrain::Constraint> c, std::shared_ptr<const constrain::Vocabulary> v)
      : m_(std::move(c), std::move(v)) {}
  Status fill_mask(uint32_t* mask, size_t words) override { return m_.fill_mask(mask, words); }
  Status advance(TokenId id) override { return m_.advance(id); }

 private:
  constrain::Matcher m_;
};

}  // namespace

sched::ConstraintFactory make_constraint_factory(std::shared_ptr<const constrain::Vocabulary> vocab) {
  struct Cache {
    std::mutex mu;
    std::map<std::string, std::shared_ptr<const constrain::Constraint>> map;
  };
  auto cache = std::make_shared<Cache>();
  return [cache, vocab](const ConstraintSpec& spec) -> Result<std::unique_ptr<sched::TokenConstraint>> {
    if (!vocab) return invalid_argument("constrained decoding needs the tokenizer vocabulary");
    const std::string key = constraint_key(spec);
    std::shared_ptr<const constrain::Constraint> c;
    {
      std::lock_guard<std::mutex> lock(cache->mu);
      auto it = cache->map.find(key);
      if (it != cache->map.end()) c = it->second;
    }
    if (!c) {
      constrain::Options opt;
      opt.parallel_tool_calls = spec.parallel_tool_calls;
      opt.allow_thinking = spec.allow_thinking;
      std::vector<constrain::ToolSpec> tools;
      for (const auto& t : spec.tools) tools.push_back({t.name, t.parameters_json});
      auto compiled = constrain::Constraint::from_spec(spec, tools, opt);
      if (!compiled.is_ok()) return compiled.status();
      c = std::move(compiled).value();
      if (!c) return invalid_argument("no constraint to build");
      std::lock_guard<std::mutex> lock(cache->mu);
      if (cache->map.size() >= 256) cache->map.clear();
      cache->map.emplace(key, c);
    }
    return std::unique_ptr<sched::TokenConstraint>(new MatcherConstraint(c, vocab));
  };
}

Result<std::unique_ptr<Engine>> create_inkling2_mini_engine(model::Inkling2MiniModel& model, Inkling2MiniEngineOptions options) {
  auto runner = std::make_unique<Inkling2MiniRunner>(model, options.encoder, options.drafter);
  TS_RETURN_IF_ERROR(runner->init_status().with_context("drafter captures"));
  if (options.warm_graphs_up_to > 0) TS_RETURN_IF_ERROR(runner->warm_graphs(options.warm_graphs_up_to));
  sched::SchedulerOptions so = options.scheduler;
  if (!options.drafter) so.spec_tokens = 0;
  if (options.drafter && options.warm_spec && so.spec_tokens > 0)
    TS_RETURN_IF_ERROR(runner->warm_spec(so.spec_tokens, so.spec_max_batch));
  so.info.vocab_size = model::kVocab;
  runner->enable_thinking_ban(so.info.content_thinking == model::kThinkingTokenId);
  if (so.info.content_thinking >= 0 && !runner->can_ban_thinking())
    TS_LOG_WARN("engine: content_thinking id %d is not the sampler's %d: no thinking ban", so.info.content_thinking,
                model::kThinkingTokenId);
  so.info.supports_images = options.encoder != nullptr;
  // The KV element format is part of the prefix-cache key.
  so.kv_format = model::kv_dtype_name(model.options().kv_dtype);
  if (options.encoder) {
    vision::Encoder* enc = options.encoder;
    auto extra = so.check_request;
    so.check_request = [enc, extra](const Request& r) -> Status {
      if (extra) TS_RETURN_IF_ERROR(extra(r));
      if (r.images.empty()) return Status::ok();
      std::vector<int> tokens;
      for (size_t i = 0; i < r.images.size(); ++i) {
        // An image above the encoder's cap is a bad request (400), not a busy server.
        Status cs = enc->check(r.images[i]);
        if (!cs.is_ok()) return invalid_argument("image %zu: %s", i, cs.message().c_str());
        tokens.push_back(vision::Encoder::image_tokens(r.images[i]));
      }
      return vision::check_placeholder_runs(r.prompt, tokens);
    };
  }
  if (options.vocab && !so.make_constraint) so.make_constraint = make_constraint_factory(options.vocab);
  if (so.info.max_context <= 0 || so.info.max_context > model.options().max_context) so.info.max_context = model.options().max_context;
  return std::unique_ptr<Engine>(new sched::Scheduler(std::move(runner), so));
}

}  // namespace engine

namespace family {
namespace {

constexpr const char* kInklingId = "inkling2";

model::KvDType to_inkling_kv(lm::KvType t) {
  switch (t) {
    case lm::KvType::kFp16: return model::KvDType::kF16;
    case lm::KvType::kFp8: return model::KvDType::kFp8E4M3;
    case lm::KvType::kFp16Int8: return model::KvDType::kFp16Int8;
    case lm::KvType::kInt8Pair: return model::KvDType::kInt8Pair;
    case lm::KvType::kInt4: return model::KvDType::kInt4;
    case lm::KvType::kNvfp4: return model::KvDType::kNvfp4;
    case lm::KvType::kTurboQuant: return model::KvDType::kTurbo4;
    default: return model::KvDType::kF16;
  }
}

class OwnedInklingEngine final : public engine::Engine {
 public:
  std::unique_ptr<weights::WeightFile> vis_meta;  // metadata only (owned_data released after VRAM upload)
  std::unique_ptr<model::Inkling2MiniModel> model;
  std::unique_ptr<vision::Encoder> encoder;
  std::unique_ptr<spec::Drafter> drafter;
  std::unique_ptr<engine::Engine> inner;

  ~OwnedInklingEngine() override {
    if (inner) inner->shutdown();
    inner.reset();
    drafter.reset();
    encoder.reset();
    model.reset();
    vis_meta.reset();
  }

  const engine::ModelInfo& model_info() const override { return inner->model_info(); }
  Result<engine::RequestHandle> submit(engine::Request request) override { return inner->submit(std::move(request)); }
  void cancel(uint64_t id) override { inner->cancel(id); }
  void shutdown() override { if (inner) inner->shutdown(); }
  engine::EngineStats stats() const override { return inner->stats(); }
};

Result<Description> describe_inkling2(const weights::HfModel& m, const CreateOptions& options) {
  if (m.family != kInklingId) return invalid_argument("not an inkling2 model");
  const weights::Qwen3Config& c = m.config;

  ModelSpec s;
  s.family = kInklingId;
  s.name = m.profile ? m.profile->name : "inkling-2-mini";
  s.tested = m.tested;
  s.width = static_cast<int>(c.hidden_size);
  s.ffn = static_cast<int>(c.intermediate_size);
  s.heads = static_cast<int>(c.num_attention_heads);
  s.kv_heads = static_cast<int>(c.num_key_value_heads);
  s.head_dim = static_cast<int>(c.head_dim);
  s.embed_rows = static_cast<int>(c.vocab_size);
  s.sample_rows = model::kVocab;
  s.max_context = static_cast<int>(c.max_position_embeddings);
  s.tied_head = false;
  s.rms_eps = c.rms_norm_eps;
  s.rope_theta = c.rope_theta;
  s.rope_dims = s.head_dim;
  s.schedule.assign(48, LayerKind::kAttnSwiglu);

  // Fill KvLayout metadata for startup report (fp8 uses 1 byte/elem vs fp16's 2).
  if (options.kv_type == lm::KvType::kFp8) {
    s.state.kv.format = "fp8";
    s.state.kv.codec = static_cast<int>(lm::KvType::kFp8);
    s.state.kv.layers = 48;
    s.state.kv.heads = s.kv_heads;
    s.state.kv.head_dim = s.head_dim;
    s.state.kv.block_bytes = lm::kv_align_block(static_cast<size_t>(2) * s.kv_heads * 16 * s.head_dim);
  } else {
    TS_ASSIGN_OR_RETURN(s.state.kv, lm::kv_layout(options.kv_type, 48, s.kv_heads, s.head_dim));
  }

  ServeSpec sv;
  sv.thinking.temperature = m.generation.has_temperature ? static_cast<float>(m.generation.temperature) : 0.7f;
  sv.thinking.top_p = m.generation.has_top_p ? static_cast<float>(m.generation.top_p) : 0.95f;
  sv.thinking.top_k = m.generation.has_top_k ? static_cast<int>(m.generation.top_k) : 0;
  sv.plain = sv.thinking;
  sv.chat_format = "inkling2";
  sv.profile = &engine::kInkling2Mini;
  sv.stop_ids = {200006, 199999};
  sv.reply = engine::inkling_reply_format();
  return Description{std::move(s), std::move(sv)};
}

}  // namespace

Family inkling2_family(Qwen3BlockOptions /*options*/) {
  Family f;
  f.id = kInklingId;
  f.describe = describe_inkling2;
  f.create = [](backend::Device& device, const OpenModel& om, const CreateOptions& options) -> Result<lm::LmModel> {
    TS_ASSIGN_OR_RETURN(Description desc, describe_inkling2(om.model, options));
    const ModelSpec& s = desc.spec;

    // Stream text weights directly from ModelSource -> VRAM (0 B disk cache).
    weights::ConvertOptions co;
    const char* dense_env = std::getenv("TWOSTROKE_INKLING_DENSE");
    co.dense = (dense_env && std::strcmp(dense_env, "nvfp4") == 0) ? weights::DenseMode::kNvfp4 : weights::DenseMode::kQ8;
    co.vision = false;
    co.progress = false;
    auto dm_ptr = std::make_shared<weights::DeviceModel>();
    TS_ASSIGN_OR_RETURN(*dm_ptr, weights::upload_inkling2_mini_source(device, om.folder, co));
    TS_LOG_INFO("inkling2: uploaded %.2f GB text weights directly to device in %.1f s (%.1f GB/s)",
                dm_ptr->stats.bytes / 1e9, dm_ptr->stats.seconds, dm_ptr->stats.gb_per_s());

    // Vision encoder (streamed from memory -> VRAM, 0 B disk cache).
    auto enc_ptr = std::make_shared<std::unique_ptr<vision::Encoder>>();
    auto vis_meta_ptr = std::make_shared<std::unique_ptr<weights::WeightFile>>();
    if (om.folder.tensors().find("model.visual.proj_out.weight") != nullptr) {
      auto vis_mem = std::make_unique<weights::WeightFile>();
      auto vs = weights::build_inkling2_vision_memory(om.folder, vis_mem.get());
      if (vs.is_ok()) {
        auto vr = vision::Encoder::create(device, *vis_mem);
        if (vr.is_ok()) {
          vis_mem->release_memory_data();  // keep ~50 KB TensorInfo metadata for Encoder; free weight bytes
          *vis_meta_ptr = std::move(vis_mem);
          *enc_ptr = std::move(*vr);
          TS_LOG_INFO("inkling2: loaded vision encoder");
        } else {
          TS_LOG_WARN("inkling2: vision encoder skipped (%s)", vr.status().message().c_str());
        }
      } else {
        TS_LOG_WARN("inkling2: vision encoder skipped (%s)", vs.message().c_str());
      }
    }

    // Optional DSpark 3-layer MTP drafter (staged in memory only if present, released right after init).
    auto drafter_mem = std::make_shared<std::unique_ptr<weights::WeightFile>>();
    if (om.folder.tensors().find("mtp.fuse_weight") != nullptr) {
      auto wf = std::make_unique<weights::WeightFile>();
      auto ds = weights::build_inkling2_drafter_memory(om.folder, wf.get());
      if (ds.is_ok()) {
        *drafter_mem = std::move(wf);
      } else {
        TS_LOG_WARN("inkling2: drafter skipped (%s)", ds.message().c_str());
      }
    }

    const model::KvDType kv_dtype = to_inkling_kv(options.kv_type);
    lm::LmModel m;
    m.id = s.name;
    m.max_context = s.max_context;
    m.prefill_chunk = s.prefill_chunk;
    m.create_engine = [dm_ptr, enc_ptr, vis_meta_ptr, drafter_mem, kv_dtype](backend::Device& dev,
                                                                             lm::LmEngineOptions opts)
        -> Result<std::unique_ptr<engine::Engine>> {
      auto owned = std::make_unique<OwnedInklingEngine>();
      owned->vis_meta = std::move(*vis_meta_ptr);
      owned->encoder = std::move(*enc_ptr);
      const bool want_drafter = (*drafter_mem != nullptr && opts.scheduler.spec_tokens > 0);
      if (!want_drafter) drafter_mem->reset();

      model::Inkling2MiniOptions mo;
      mo.max_seqs = opts.core.max_seqs;
      mo.max_batch = opts.core.max_batch;
      mo.max_context = opts.core.max_context > 0 ? opts.core.max_context : 32768;
      mo.prefill_chunk = opts.core.prefill_chunk > 0 ? opts.core.prefill_chunk : 2048;
      mo.kv_dtype = kv_dtype;
      mo.kv_gb = opts.core.kv_gb;
      if (mo.kv_gb <= 0.0) {
        // Backbone + vision are already in VRAM; reserve headroom for drafter + HIP scratch.
        size_t free_b = 0, total_b = 0;
        if (dev.memory_usage(&free_b, &total_b).is_ok()) {
          const double reserve_gb = 3.0 + (want_drafter ? 2.5 : 0.0);
          const double avail_gb = static_cast<double>(free_b) / 1e9 - reserve_gb;
          if (avail_gb > 0.5) mo.kv_gb = std::min(avail_gb, 8.0);
        }
      }
      mo.graphs = opts.core.graphs;
      TS_ASSIGN_OR_RETURN(owned->model, model::Inkling2MiniModel::create(dev, std::move(*dm_ptr), mo));

      if (want_drafter) {
        auto dr = engine::create_drafter(*owned->model, **drafter_mem);
        drafter_mem->reset();  // free temporary host buffer immediately after VRAM upload
        if (dr.is_ok()) {
          owned->drafter = std::move(*dr);
          TS_LOG_INFO("inkling2: loaded DSpark 3-layer MTP drafter (spec_tokens=%d)", opts.scheduler.spec_tokens);
        } else {
          TS_LOG_WARN("inkling2: drafter skipped (%s)", dr.status().message().c_str());
        }
      }

      engine::Inkling2MiniEngineOptions eo;
      eo.scheduler = std::move(opts.scheduler);
      eo.encoder = owned->encoder.get();
      eo.drafter = owned->drafter.get();
      eo.vocab = std::move(opts.vocab);
      eo.warm_graphs_up_to = opts.warm_graphs_up_to;
      eo.warm_spec = (owned->drafter != nullptr && eo.scheduler.spec_tokens > 0 && opts.warm_graphs_up_to > 0);
      TS_ASSIGN_OR_RETURN(owned->inner, engine::create_inkling2_mini_engine(*owned->model, std::move(eo)));
      return std::unique_ptr<engine::Engine>(std::move(owned));
    };
    return m;
  };
  return f;
}

}  // namespace family
}  // namespace ts
