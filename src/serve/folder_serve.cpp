#include "serve/folder_serve.h"

#include <sys/stat.h>

#include <algorithm>
#include <cstdio>
#include <iterator>

#include "core/log.h"
#include "core/timer.h"
#include "core/version.h"
#include "server/debug_log.h"
#include "server/json.h"
#include "text/gemma4_chat.h"
#include "text/minicpm5_chat.h"
#include "text/nanbeige_chat.h"
#include "text/nemochonk_chat.h"
#include "text/qwen3_chat.h"
#include "text/qwen4_chat.h"
#include "weights/sw2.h"

namespace ts {
namespace serve {

namespace {

constexpr const char* kAllowUntestedFlag = "allow-untested-model";
constexpr const char* kAllowTemplateFlag = "allow-unknown-template";
constexpr const char* kDefaultReasoningBudgetMessage =
    "\nI have used my reasoning budget, so I will commit to my best answer and write the final response now.\n";

const char* const kFlags[] = {
    "model", "device", "host", "port", "api-key-file", "max-seqs", "max-context", "served-model-name", "kv-dtype", "kv-gb",
    "ngram-offload", "no-powerband",
    "default-max-tokens", "prefill-budget", "prefill-chunk", "max-queued", "prefix-cache", "prefix-cache-headroom", "prefix-cache-ttl", "warm-graphs",
    "max-connections", "max-body", "constrained", "tenant-header", "tenant-from-user", "single-tenant", "default-reasoning",
    "default-reasoning-effort", "default-reasoning-budget", "max-reasoning-budget", "reasoning-answer-reserve",
    "reasoning-budget-message",
    "reasoning-none", "reasoning-off", "reasoning-conflicts", "debug-log", "debug-log-file", kAllowUntestedFlag,
    kAllowTemplateFlag, "default-temperature", "default-top-p", "default-top-k", "default-min-p", "default-presence-penalty",
    "default-frequency-penalty", "default-repetition-penalty", "spec", "spec-tokens", "spec-max-batch", "spec-default", "spec-truncated",
    "vision", "max-image-tokens", "allow-image-urls", "video-decoder", "ui", "no-ui"};
// Of the .2sw path.
const char* const kNotForFolders[] = {"tokenizer-dir", "drafter"};

Status check_flags(const Config& cfg) {
  if (!cfg.positional().empty()) return invalid_argument("unexpected argument '%s'", weights::shown(cfg.positional()[0]).c_str());
  for (const auto& kv : cfg.values()) {
    auto is = [&](const char* f) { return kv.first == f; };
    if (std::any_of(std::begin(kNotForFolders), std::end(kNotForFolders), is))
      return invalid_argument("--%s has no meaning for a model folder", kv.first.c_str());
    if (!std::any_of(std::begin(kFlags), std::end(kFlags), is))
      return invalid_argument("unknown flag --%s", weights::shown(kv.first).c_str());
  }
  return Status::ok();
}

Result<int> int_flag(const Config& cfg, const char* name, int64_t fallback, int64_t lo, int64_t hi) {
  TS_ASSIGN_OR_RETURN(int64_t v, cfg.get_int(name, fallback));
  if (v < lo || v > hi)
    return invalid_argument("--%s must be in %lld..%lld", name, static_cast<long long>(lo), static_cast<long long>(hi));
  return static_cast<int>(v);
}

// "" if the model has no such file.
Result<std::string> optional_text(const weights::ModelSource& source, const char* name) {
  auto r = source.text(name);
  if (!r.is_ok() && r.status().code() == StatusCode::kNotFound) return std::string();
  return r;
}

const text::ChatFormat* chat_by_name(const std::string& name) {
  if (name == text::qwen3_chat_format().name()) return &text::qwen3_chat_format();
  if (name == text::qwen4_chat_format().name()) return &text::qwen4_chat_format();
  if (name == text::gemma4_chat_format().name()) return &text::gemma4_chat_format();
  if (name == text::inkling_chat_format().name()) return &text::inkling_chat_format();
  if (name == text::minicpm5_chat_format().name()) return &text::minicpm5_chat_format();
  if (name == text::nanbeige_chat_format().name()) return &text::nanbeige_chat_format();
  if (name == text::nemochonk_chat_format().name()) return &text::nemochonk_chat_format();
  return nullptr;
}

// The --default-* flags replace a value of both sets.
Status sampling_flags(const Config& cfg, engine::SamplingParams* p) {
  const struct {
    const char* flag;
    float* to;
  } numbers[] = {{"default-temperature", &p->temperature},
                 {"default-top-p", &p->top_p},
                 {"default-min-p", &p->min_p},
                 {"default-presence-penalty", &p->presence_penalty},
                 {"default-frequency-penalty", &p->frequency_penalty},
                 {"default-repetition-penalty", &p->repetition_penalty}};
  for (const auto& n : numbers) {
    TS_ASSIGN_OR_RETURN(double v, cfg.get_double(n.flag, static_cast<double>(*n.to)));
    *n.to = static_cast<float>(v);
  }
  TS_ASSIGN_OR_RETURN(p->top_k, int_flag(cfg, "default-top-k", p->top_k, 0, 1 << 30));
  return engine::validate_sampling(*p).with_context("sampling default");
}

std::string sampling_text(const engine::SamplingParams& p) {
  char b[200];
  std::snprintf(b, sizeof b, "temperature %g, top-p %g, top-k %d, min-p %g, penalties presence %g frequency %g repetition %g",
                static_cast<double>(p.temperature), static_cast<double>(p.top_p), p.top_k, static_cast<double>(p.min_p),
                static_cast<double>(p.presence_penalty), static_cast<double>(p.frequency_penalty),
                static_cast<double>(p.repetition_penalty));
  return b;
}

std::string formats_text(uint32_t formats) {
  std::string s;
  for (weights::NumberFormat f : {weights::NumberFormat::kBF16, weights::NumberFormat::kF32, weights::NumberFormat::kNVFP4})
    if (formats & weights::format_bit(f)) s += (s.empty() ? "" : " and ") + std::string(weights::number_format_name(f));
  return s;
}

// Model- and hardware-aware defaults for --spec-tokens=auto (never overrides explicit --spec-tokens=K).
void select_spec_auto(const std::string& /*family*/, const backend::DeviceInfo& di, int* single, int* batch,
                      bool* is_apu_out) {
  const bool is_apu = di.integrated || di.arch == "gfx1151" || di.arch.rfind("apple", 0) == 0;
  if (is_apu_out) *is_apu_out = is_apu;
  if (is_apu) {
    *single = 1;
    *batch = 0;
  } else {
    *single = 1;
    *batch = 1;
  }
}

}  // namespace

bool is_model_source(const std::string& path) {
  struct stat st;
  if (::stat(path.c_str(), &st) != 0) return false;
  if (S_ISDIR(st.st_mode)) return true;
  if (!S_ISREG(st.st_mode)) return false;
  auto v = weights::sw2_file_version(path);
  return v.is_ok() && *v == weights::kSw2Version;
}

Result<std::string> folder_template(const weights::ModelSource& source) {
  std::string file, inner;
  TS_ASSIGN_OR_RETURN(file, optional_text(source, "chat_template.jinja"));
  TS_ASSIGN_OR_RETURN(const std::string text, optional_text(source, "tokenizer_config.json"));
  if (!text.empty()) {
    json::ParseOptions po;
    po.max_bytes = 4u << 20;
    po.max_values = 65536;
    auto v = json::parse(text, po);
    if (!v.is_ok()) return v.status().with_context("tokenizer_config.json");
    if (!v->is_object()) return invalid_argument("tokenizer_config.json: not a JSON object");
    if (const json::Value* t = v->find("chat_template"); t && !t->is_null()) {
      if (!t->is_string())
        return unimplemented("tokenizer_config.json: 'chat_template' is a JSON %s; supported: one text", json::type_name(t->type()));
      inner = t->as_string();
    }
  }
  if (!file.empty() && !inner.empty() && file != inner)
    return invalid_argument("chat_template.jinja and tokenizer_config.json hold two different chat templates");
  return file.empty() ? inner : file;
}

Result<std::unique_ptr<FolderPlan>> plan_folder(const Config& cfg, const std::vector<family::Family>& families) {
  TS_RETURN_IF_ERROR(check_flags(cfg));
  auto plan = std::make_unique<FolderPlan>();
  FolderPlan& p = *plan;
  const std::string dir = cfg.get_string("model", "");

  // ---- flags that need no model
  TS_ASSIGN_OR_RETURN(p.create.allow_untested, cfg.get_bool(kAllowUntestedFlag, false));
  TS_ASSIGN_OR_RETURN(const bool allow_template, cfg.get_bool(kAllowTemplateFlag, false));
  p.kv_dtype_explicit = cfg.get("kv-dtype").has_value();
  TS_ASSIGN_OR_RETURN(p.create.kv_type, lm::parse_kv_type(cfg.get_string("kv-dtype", "turbo4")));
  {
    const std::string no = cfg.get_string("ngram-offload", "auto");
    if (no == "auto") p.create.ngram_offload = family::NgramOffload::kAuto;
    else if (no == "gpu") p.create.ngram_offload = family::NgramOffload::kGpu;
    else if (no == "ram") p.create.ngram_offload = family::NgramOffload::kRam;
    else if (no == "disk") p.create.ngram_offload = family::NgramOffload::kDisk;
    else return invalid_argument("--ngram-offload must be auto, gpu, ram, or disk, got '%s'", weights::shown(no).c_str());
  }
  if (const auto np = cfg.get("no-powerband"); np.has_value()) {
    TS_RETURN_IF_ERROR(family::apply_no_powerband(*np, &p.create.powerband));
  }
  lm::CoreOptions& co = p.engine.core;
  sched::SchedulerOptions& so = p.engine.scheduler;
  TS_ASSIGN_OR_RETURN(co.max_seqs, int_flag(cfg, "max-seqs", 16, 1, 64));
  co.max_batch = std::min(16, co.max_seqs);
  TS_ASSIGN_OR_RETURN(co.kv_gb, cfg.get_double("kv-gb", 0.0));
  so.max_seqs = co.max_seqs;
  TS_ASSIGN_OR_RETURN(so.max_queued, int_flag(cfg, "max-queued", 1024, 1, 1 << 20));
  TS_ASSIGN_OR_RETURN(so.prefill_budget, int_flag(cfg, "prefill-budget", 512, 1, 1 << 20));
  TS_ASSIGN_OR_RETURN(so.prefix_cache, cfg.get_bool("prefix-cache", true));
  TS_ASSIGN_OR_RETURN(so.prefix_cache_headroom, int_flag(cfg, "prefix-cache-headroom", so.prefix_cache_headroom, 0, 1 << 24));
  TS_ASSIGN_OR_RETURN(const int ttl, int_flag(cfg, "prefix-cache-ttl", 30, 0, 10080));
  so.prefix_cache_ttl_s = 60.0 * ttl;
  TS_ASSIGN_OR_RETURN(so.single_tenant, cfg.get_bool("single-tenant", false));
  const auto raw_spec_tokens = cfg.get("spec-tokens");
  TS_ASSIGN_OR_RETURN(const bool spec_flag, cfg.get_bool("spec", false));
  int req_spec_single = 2;
  int req_spec_batch = 1;
  bool spec_enabled = spec_flag;
  bool spec_auto = spec_flag && !raw_spec_tokens.has_value();
  if (raw_spec_tokens.has_value()) {
    const std::string& v = *raw_spec_tokens;
    auto parse_k = [](const std::string& s, int lo, int hi) -> Result<int> {
      if (s.empty()) return invalid_argument("empty --spec-tokens value");
      char* end = nullptr;
      const long val = std::strtol(s.c_str(), &end, 10);
      if (!end || *end != '\0' || val < lo || val > hi)
        return invalid_argument("--spec-tokens: expected %d..%d, got '%s'", lo, hi, s.c_str());
      return static_cast<int>(val);
    };
    if (v == "off" || v == "false" || v == "0") {
      spec_enabled = false;
      spec_auto = false;
      req_spec_single = 0;
      req_spec_batch = 0;
    } else if (v == "auto" || v == "on" || v == "true") {
      spec_enabled = true;
      spec_auto = true;
    } else if (const size_t colon = v.find(':'); colon != std::string::npos) {
      TS_ASSIGN_OR_RETURN(req_spec_single, parse_k(v.substr(0, colon), 1, 8));
      TS_ASSIGN_OR_RETURN(req_spec_batch, parse_k(v.substr(colon + 1), 0, 8));
      spec_enabled = true;
      spec_auto = false;
    } else {
      TS_ASSIGN_OR_RETURN(const int k, parse_k(v, 0, 8));
      spec_enabled = (k > 0);
      spec_auto = false;
      req_spec_single = k;
      req_spec_batch = k;
    }
  }
  p.create.spec_enabled = spec_enabled;
  TS_ASSIGN_OR_RETURN(p.create.vision_enabled, cfg.get_bool("vision", true));
  p.spec_auto = spec_auto;
  so.spec_tokens = spec_enabled ? req_spec_single : 0;
  so.spec_batch_tokens = spec_enabled ? req_spec_batch : 0;
  so.spec_auto = spec_auto;
  so.spec_prompt_lookup = spec_auto;
  co.spec_prompt_lookup = spec_auto;
  TS_ASSIGN_OR_RETURN(so.spec_max_batch, int_flag(cfg, "spec-max-batch", 8, 1, 16));
  TS_ASSIGN_OR_RETURN(so.spec_default, cfg.get_bool("spec-default", spec_enabled));
  TS_ASSIGN_OR_RETURN(so.spec_truncated, cfg.get_bool("spec-truncated", true));
  TS_ASSIGN_OR_RETURN(const bool constrained, cfg.get_bool("constrained", true));
  server::ApiServerOptions& api = p.server;
  api.http.host = cfg.get_string("host", "127.0.0.1");
  TS_ASSIGN_OR_RETURN(api.http.port, int_flag(cfg, "port", 8080, 0, 65535));
  TS_ASSIGN_OR_RETURN(api.http.max_connections, int_flag(cfg, "max-connections", 256, 1, 1 << 16));
  api.tenant_header = cfg.get_string("tenant-header", "X-2stroke-Tenant");
  TS_ASSIGN_OR_RETURN(api.tenant_from_user, cfg.get_bool("tenant-from-user", true));
  TS_RETURN_IF_ERROR(server::setup_debug_log(cfg, &api.content_log));
  if (auto body = cfg.get("max-body")) {
    TS_ASSIGN_OR_RETURN(const int64_t size, parse_size(*body));
    api.http.limits.max_body_bytes = static_cast<size_t>(size);
  }
  if (auto key = cfg.get("api-key-file")) {
    TS_ASSIGN_OR_RETURN(api.api_key, server::ApiServer::read_api_key_file(*key));
  }

  // ---- the model, its tokenizer, its chat format
  {
    auto m = family::open_model(dir, p.create);
    if (!m.is_ok() && !p.kv_dtype_explicit && p.create.kv_type == lm::KvType::kTurboQuant &&
        m.status().code() == StatusCode::kUnimplemented &&
        m.status().message().find("turboquant") != std::string::npos) {
      p.create.kv_type = lm::KvType::kFp16;
      m = family::open_model(dir, p.create);
    }
    if (!m.is_ok())
      return m.status().code() == StatusCode::kUnimplemented && !p.create.allow_untested &&
                     m.status().message().find("allow_untested") != std::string::npos
                 ? m.status().with_context(std::string("--") + kAllowUntestedFlag + " serves it")
                 : m.status();
    p.model = std::move(m).value();
  }
  TS_ASSIGN_OR_RETURN(p.family, family::find_family(families, *p.model));
  auto tok_res = p.model->folder.text("tokenizer.json");
  if (!tok_res.is_ok() && tok_res.status().code() == StatusCode::kNotFound) {
    tok_res = p.model->folder.text("tekken.json");
  }
  TS_ASSIGN_OR_RETURN(const std::string tok_text, std::move(tok_res));
  {
    auto t = text::Tokenizer::load_json(tok_text);
    if (!t.is_ok()) return t.status().with_context("loading the tokenizer");
    p.tokenizer = std::shared_ptr<const text::Tokenizer>(std::move(t).value());
  }
  p.create.tokenizer_ids = static_cast<int>(p.tokenizer->vocab_size());
  {
    auto desc = p.family->describe(p.model->model, p.create);
    if (!desc.is_ok() && !p.kv_dtype_explicit && p.create.kv_type == lm::KvType::kTurboQuant &&
        desc.status().code() == StatusCode::kUnimplemented &&
        desc.status().message().find("turboquant") != std::string::npos) {
      p.create.kv_type = lm::KvType::kFp16;
      desc = p.family->describe(p.model->model, p.create);
    }
    TS_ASSIGN_OR_RETURN(p.about, std::move(desc));
  }
  const family::ModelSpec& spec = p.about.spec;
  const family::ServeSpec& serve = p.about.serve;
  const text::ChatFormat* own = chat_by_name(serve.chat_format);
  if (!own) return internal_error("%s: this program has no chat format '%s'", spec.name.c_str(), serve.chat_format.c_str());
  TS_ASSIGN_OR_RETURN(const std::string tmpl, folder_template(p.model->folder));
  const bool known_template = !tmpl.empty() && text::chat_format_for_template(tmpl) != nullptr;
  const bool allow_missing_tmpl = allow_template || (tmpl.empty() && serve.chat_format == "nemochonk");
  TS_ASSIGN_OR_RETURN(p.chat, text::select_chat_format(tmpl, *own, allow_missing_tmpl));
  TS_RETURN_IF_ERROR(p.chat->check_tokenizer(*p.tokenizer));
  for (const auto& t : serve.token_ids) {
    const auto id = p.tokenizer->special_token_id(t.first);
    if (id != std::optional<text::TokenId>(t.second))
      return invalid_argument("the tokenizer's id of %s is %d, %s has %d", t.first.c_str(), id.value_or(-1), spec.name.c_str(), t.second);
  }

  // ---- what the model decides
  if (cfg.get("prefill-chunk").has_value()) {
    TS_ASSIGN_OR_RETURN(co.prefill_chunk, int_flag(cfg, "prefill-chunk", spec.prefill_chunk, 16, 8192));
  } else {
    co.prefill_chunk = 0;  // auto-resolved from device memory in FolderServer::start()
  }
  TS_ASSIGN_OR_RETURN(co.max_context, int_flag(cfg, "max-context", spec.max_context, 64, spec.max_context));
  TS_ASSIGN_OR_RETURN(const int warm, int_flag(cfg, "warm-graphs", co.max_context, 0, 1 << 24));
  p.engine.warm_graphs_up_to = std::min(warm, co.max_context);
  engine::ModelInfo& info = so.info;
  info.id = cfg.get_string("served-model-name", spec.name);
  info.max_context = co.max_context;
  info.vocab_size = spec.sample_rows;
  info.reply = (serve.reply.think_open >= 0 && !serve.reply.forced_close.empty()) ? serve.reply : p.chat->reply_format();
  info.reply.end_of_turn = serve.stop_ids;  // the model's own end ids
  const std::string budget_msg = cfg.get_string("reasoning-budget-message", kDefaultReasoningBudgetMessage);
  if (!budget_msg.empty() && info.reply.think_close >= 0) {
    text::EncodeOptions eopt;
    eopt.allow_special = false;
    eopt.continuation = true;
    std::vector<text::TokenId> ids = p.tokenizer->encode(budget_msg, eopt);
    bool valid = !ids.empty();
    for (text::TokenId id : ids) {
      if (id < 0 || id >= info.vocab_size || id == info.reply.think_open || id == info.reply.think_close ||
          info.reply.is_end_of_turn(id) ||
          (info.reply.kind == engine::ReplyFormat::Kind::kSegments && info.reply.is_control(id))) {
        valid = false;
        break;
      }
    }
    if (valid) info.reply.budget_close_prefix = std::move(ids);
  }
  info.end_of_turn = serve.stop_ids[0];
  info.content_thinking = info.reply.think_open;
  if (constrained) {
    TS_ASSIGN_OR_RETURN(p.vocab, constrain::Vocabulary::from_tokenizer(*p.tokenizer));
    p.engine.vocab = p.vocab;
  }
  api.max_context = co.max_context;
  TS_ASSIGN_OR_RETURN(const bool ui_flag, cfg.get_bool("ui", true));
  TS_ASSIGN_OR_RETURN(const bool no_ui_flag, cfg.get_bool("no-ui", false));
  api.serve_ui = ui_flag && !no_ui_flag;
  const std::string vdec = cfg.get_string("video-decoder", "auto");
  if (vdec == "auto") api.video_decoder = vision::VideoDecoderMode::kAuto;
  else if (vdec == "off") api.video_decoder = vision::VideoDecoderMode::kOff;
  else return invalid_argument("--video-decoder must be auto or off, got '%s'", weights::shown(vdec).c_str());
  TS_ASSIGN_OR_RETURN(api.default_max_tokens,
                      int_flag(cfg, "default-max-tokens", serve.max_new_tokens > 0 ? serve.max_new_tokens : 4096, 0, 1 << 24));
  api.chat_format = p.chat;
  api.reasoning.effort_rules = &p.chat->effort_rules();
  api.reasoning.default_effort = p.chat->effort_rules().default_level;
  const engine::ModelProfile profile = serve.profile ? *serve.profile : engine::ModelProfile();
  TS_RETURN_IF_ERROR(server::reasoning_config_from_flags(cfg, profile, &api.reasoning));
  api.sampling_defaults.set = true;
  api.sampling_defaults.thinking = serve.thinking;
  api.sampling_defaults.plain = serve.plain;
  TS_RETURN_IF_ERROR(sampling_flags(cfg, &api.sampling_defaults.thinking));
  TS_RETURN_IF_ERROR(sampling_flags(cfg, &api.sampling_defaults.plain));

  // ---- report
  auto line = [&](const std::string& s) { p.report.push_back(s); };
  const weights::HfModel& hf = p.model->model;
  std::string devices;
  for (const std::string& a : hf.tested_archs) devices += (devices.empty() ? " on " : " and ") + a;
  line("model " + spec.name + " (family " + spec.family + ", " + (spec.tested ? "weights tested" + devices : "UNTESTED, --" + std::string(kAllowUntestedFlag)) +
       ") from " + p.model->folder.dir());
  line(std::to_string(spec.layers()) + " layers, width " + std::to_string(spec.width) + ", " + std::to_string(spec.heads) + " heads of " +
       std::to_string(spec.head_dim) + " (" + std::to_string(spec.kv_heads) + " KV), " + formats_text(hf.formats) + ", " +
       std::to_string(hf.plan.total_bytes) + " weight bytes");
  line("context " + std::to_string(co.max_context) + " of the model's " + std::to_string(spec.max_context) + ", KV " + spec.state.kv.format +
       ", " + std::to_string(spec.state.kv.block_bytes * static_cast<size_t>(spec.state.kv.layers) /
                             static_cast<size_t>(spec.state.kv.block_tokens)) + " bytes a token");
  line("tokenizer " + std::to_string(p.tokenizer->vocab_size()) + " ids; chat format " + p.chat->name() + ", template " +
       (known_template ? "known" : tmpl.empty() ? "MISSING, " + std::string(text::kAllowUnknownTemplateFlag)
                                                : "UNKNOWN, " + std::string(text::kAllowUnknownTemplateFlag)));
  std::string stops;
  for (engine::TokenId id : serve.stop_ids) stops += (stops.empty() ? "" : ", ") + std::to_string(id);
  line("stop ids " + stops + "; max_tokens default " + std::to_string(api.default_max_tokens));
  line("sampling, thinking: " + sampling_text(api.sampling_defaults.thinking));
  line("sampling, no thinking: " + sampling_text(api.sampling_defaults.plain));
  for (const std::string& n : spec.notes) line(n);
  return plan;
}

Result<std::unique_ptr<FolderServer>> FolderServer::start(std::unique_ptr<FolderPlan> plan, backend::Device& device) {
  std::unique_ptr<FolderServer> s(new FolderServer());
  s->plan_ = std::move(plan);
  FolderPlan& p = *s->plan_;
  TS_LOG_INFO("2stroke-serve: v%s", kVersion);
  for (const std::string& l : p.report) TS_LOG_INFO("2stroke-serve: %s", l.c_str());
  server::log_reasoning_policy(p.server.reasoning, p.about.serve.profile ? *p.about.serve.profile : engine::ModelProfile());
  Timer load;
  if (!p.kv_dtype_explicit && p.create.kv_type == lm::KvType::kTurboQuant && device.info().arch == "host") {
    p.create.kv_type = lm::KvType::kFp16;
  }
  auto m = p.family->create(device, *p.model, p.create);
  if (!m.is_ok())
    return m.status().message().find("allow_untested") != std::string::npos ? m.status().with_context(std::string("--") + kAllowUntestedFlag + " serves it")
                                                                             : m.status().with_context("loading the model");
  p.model.reset();  // the weights are on the device
  const backend::DeviceInfo& di = device.info();
  if (p.engine.core.prefill_chunk == 0) {
    int chunk = m->prefill_chunk > 0 ? m->prefill_chunk : p.about.spec.prefill_chunk;
    size_t live_free = di.free_memory, live_total = di.total_memory;
    const bool have_live = device.memory_usage(&live_free, &live_total).is_ok() && live_total > 0;
    const size_t total_mem = have_live ? live_total : di.total_memory;
    const bool tight_vram =
        have_live ? (live_free < (size_t{2} << 30)) : (di.free_memory > 0 && di.free_memory < (size_t{2} << 30));
    const bool ample_vram =
        have_live ? (live_free >= (size_t{6} << 30)) : (di.free_memory == 0 || di.free_memory >= (size_t{6} << 30));
    if (((total_mem >= (size_t{48} << 30) && ample_vram) ||
         (total_mem >= (size_t{30} << 30) && have_live && live_free >= (size_t{8} << 30))) &&
        chunk < 6144) {
      chunk = 6144;
    } else if (tight_vram) {
      if (have_live && live_free < (size_t{512} << 20)) {
        if (chunk > 1024) chunk = 1024;
      } else if (chunk > 2048) {
        chunk = 2048;
      }
    }
    if (p.create.spec_enabled && di.integrated && di.total_memory <= (size_t{56} << 30) && chunk > 1024) {
      chunk = 1024;
    }
    if (p.engine.core.max_context > 0 && chunk > p.engine.core.max_context) {
      chunk = p.engine.core.max_context;
    }
    if (m->max_prefill_chunk > 0 && chunk > m->max_prefill_chunk) {
      chunk = m->max_prefill_chunk;
    }
    p.engine.core.prefill_chunk = chunk;
    TS_LOG_INFO("2stroke-serve: prefill_chunk=%d (auto, device memory %.1f GiB)", chunk,
                static_cast<double>(di.total_memory) / static_cast<double>(size_t{1} << 30));
  }
  if (p.spec_auto) {
    const std::string family_id = p.family ? p.family->id : p.about.spec.family;
    bool is_apu = false;
    select_spec_auto(family_id, di, &p.engine.scheduler.spec_tokens, &p.engine.scheduler.spec_batch_tokens, &is_apu);
    if (family_id == "nanbeige" && m->forward && m->forward->has_block_draft()) {
      // DFlash2 runs a single parallel block pass (K=7 costs the same as K=1), so keep fixed K=7
      // instead of AdaptSpec's sequential-MTP K=1 warmup probe.
      p.engine.scheduler.spec_auto = false;
      p.engine.scheduler.spec_tokens = 7;
      p.engine.scheduler.spec_batch_tokens = 0;
      p.engine.scheduler.spec_prompt_lookup = true;
      p.engine.core.spec_prompt_lookup = true;
      TS_LOG_INFO("2stroke-serve: speculative decoding auto -> DFlash2 fixed K=7+lookup, batch=0 (family=%s, %s, %s)",
                  family_id.c_str(), is_apu ? "APU/unified" : "discrete GPU", di.name.c_str());
    } else if ((family_id == "inkling2" || family_id == "inkling2_mini") && di.arch.rfind("apple", 0) == 0) {
      // On Apple Metal, Inkling 2's 3-layer drafter + full-vocab LM-head currently loses to plain
      // decode at B=1/4/8; keep auto off on Metal unless the user passes explicit --spec-tokens=K.
      p.engine.scheduler.spec_auto = false;
      p.engine.scheduler.spec_tokens = 0;
      p.engine.scheduler.spec_batch_tokens = 0;
      TS_LOG_INFO("2stroke-serve: speculative decoding auto -> off on Apple Metal for %s (%s)",
                  family_id.c_str(), di.name.c_str());
    } else {
      p.engine.scheduler.spec_auto = true;
      p.engine.scheduler.spec_auto_max_k = (family_id == "minicpm5_moe") ? 6 : 3;
      if (family_id == "minicpm5_moe" || family_id == "nemochonk_moe") p.engine.scheduler.spec_batch_tokens = 0;
      p.engine.scheduler.spec_prompt_lookup = true;
      p.engine.core.spec_prompt_lookup = true;
      TS_LOG_INFO("2stroke-serve: speculative decoding auto -> adaptive(0..%d)+lookup, batch=%d (family=%s, %s, %s)",
                  p.engine.scheduler.spec_auto_max_k, p.engine.scheduler.spec_batch_tokens, family_id.c_str(),
                  is_apu ? "APU/unified" : "discrete GPU", di.name.c_str());
    }
  }
  auto e = lm::create_lm_engine(device, std::move(m).value(), p.engine);
  if (!e.is_ok()) return e.status().with_context("starting the engine");
  s->engine_ = std::move(e).value();
  TS_LOG_INFO("2stroke-serve: model loaded in %.1f s", load.elapsed_s());
  const std::string& h = p.server.http.host;
  const bool loopback = h == "localhost" || h == "::1" || h.compare(0, 4, "127.") == 0;
  if (!loopback && p.server.api_key.empty())
    TS_LOG_WARN("2stroke-serve: listening on %s without --api-key-file: anyone who can reach the port can use the model (and "
                "set the prefix-cache tenant)", h.empty() ? "all addresses" : h.c_str());
  s->server_ = std::make_unique<server::ApiServer>(*s->engine_, *p.tokenizer, p.server);
  TS_RETURN_IF_ERROR(s->server_->start());
  return s;
}

void FolderServer::stop(int drain_ms) {
  if (engine_) engine_->shutdown();
  if (server_) server_->stop(drain_ms);
}

FolderServer::~FolderServer() { stop(0); }

const char* folder_usage() {
  return "  a model folder takes: --model --device --host --port --api-key-file --max-seqs --max-context --served-model-name\n"
         "  --kv-dtype --kv-gb --ngram-offload=auto|gpu|ram|disk --no-powerband[=ngram,...] --default-max-tokens --prefill-budget --prefill-chunk --max-queued --prefix-cache\n"
         "  --prefix-cache-headroom --prefix-cache-ttl --warm-graphs --max-connections --max-body --constrained --tenant-header --tenant-from-user\n"
         "  --single-tenant --debug-log --debug-log-file, the reasoning flags, --allow-untested-model,\n"
         "  --allow-unknown-template, and --default-{temperature,top-p,top-k,min-p,presence-penalty,frequency-penalty,\n"
         "  repetition-penalty}\n";
}

}  // namespace serve
}  // namespace ts
