#include "weights/hf_detect.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace ts {
namespace weights {

namespace {

constexpr const char* kFamilies =
    "qwen3 (Qwen3ForCausalLM, model_type \"qwen3\"), qwen3_5 (Qwen3_5ForConditionalGeneration, model_type \"qwen3_5\"), "
    "qwen4_moe (Qwen4MoeForConditionalGeneration, model_type \"qwen4_moe\"), "
    "minicpm5_moe (MiniCPM5MoEForCausalLM, model_type \"minicpm5_moe\"), "
    "nemochonk_moe (params.json hybrid_layer_pattern + gdp + wide_residual + mxfp4), "
    "nanbeige (NanbeigeForCausalLM, model_type \"nanbeige\"), "
    "gemma4 (Gemma4ForConditionalGeneration, model_type \"gemma4\"), "
    "sensenova_loop (SenseNovaLoopForConditionalGeneration, model_type \"sensenova_loop\"), "
    "inkling2 (Inkling2LoopForConditionalGeneration, model_type \"inkling2_loop\")";
constexpr uint32_t kSupportedFormats = format_bit(NumberFormat::kBF16) | format_bit(NumberFormat::kF32) |
                                       format_bit(NumberFormat::kNVFP4) | format_bit(NumberFormat::kFP8) |
                                       format_bit(NumberFormat::kQ8_0) | format_bit(NumberFormat::kOctane);
constexpr const char* kSupportedFormatNames = "BF16, F32, NVFP4, FP8, Q8_0, Octane";

std::string shown_value(const json::Value& v) { return shown(json::serialize(v), 80); }


// ---- JSON objects with an allow list ---------------------------------------------------------------

enum Kind : unsigned { kInt = 1, kNum = 2, kBool = 4, kStr = 8, kArr = 16, kObj = 32, kNull = 64, kAny = 127 };

std::string kinds_text(unsigned k) {
  std::string s;
  auto add = [&](unsigned bit, const char* n) {
    if (k & bit) s += (s.empty() ? "" : " or ") + std::string(n);
  };
  add(kInt, "integer");
  add(kNum, "number");
  add(kBool, "boolean");
  add(kStr, "string");
  add(kArr, "array");
  add(kObj, "object");
  add(kNull, "null");
  return s;
}

bool is_kind(const json::Value& v, unsigned k) {
  int64_t i;
  return ((k & kInt) && v.get_int64(&i)) || ((k & kNum) && v.is_number() && std::isfinite(v.as_double())) ||
         ((k & kBool) && v.is_bool()) || ((k & kStr) && v.is_string()) || ((k & kArr) && v.is_array()) ||
         ((k & kObj) && v.is_object()) || ((k & kNull) && v.is_null());
}

struct KeyRule {
  const char* key;
  unsigned kinds;
  bool required;
};

template <size_t N>
Status check_keys(const json::Value& obj, const std::string& where, const KeyRule (&rules)[N]) {
  if (!obj.is_object())
    return invalid_argument("%s: is a JSON %s, supported: an object", where.c_str(), json::type_name(obj.type()));
  std::vector<bool> seen(N);
  for (const json::Member& m : obj.as_object()) {
    size_t r = 0;
    while (r < N && m.key != rules[r].key) ++r;
    if (r == N) {
      std::string names;
      for (const KeyRule& k : rules) names += (names.empty() ? "" : ", ") + std::string(k.key);
      return unimplemented("%s: unknown key '%s' = %s; supported keys: %s", where.c_str(), shown(m.key).c_str(),
                           shown_value(m.value).c_str(), names.c_str());
    }
    if (!is_kind(m.value, rules[r].kinds))
      return invalid_argument("%s: '%s' is %s; supported: %s", where.c_str(), rules[r].key,
                              shown_value(m.value).c_str(), kinds_text(rules[r].kinds).c_str());
    seen[r] = true;
  }
  for (size_t r = 0; r < N; ++r)
    if (rules[r].required && !seen[r]) return invalid_argument("%s: no key '%s'", where.c_str(), rules[r].key);
  return Status::ok();
}

// The caller has checked the kind.
int64_t int_or(const json::Value& obj, const char* key, int64_t otherwise) {
  const json::Value* v = obj.find(key);
  int64_t i = otherwise;
  if (v) v->get_int64(&i);
  return i;
}

Status only(const json::Value& obj, const std::string& where, const char* key, const json::Value& want) {
  const json::Value* v = obj.find(key);
  if (!v) return Status::ok();
  if (v->is_number() && want.is_number() ? v->as_double() == want.as_double() : *v == want) return Status::ok();
  return unimplemented("%s: '%s' is %s; supported: %s", where.c_str(), key, shown_value(*v).c_str(),
                       json::serialize(want).c_str());
}

Result<json::Value> parse_config(std::string_view text, const char* name) {
  json::ParseOptions po;
  po.max_bytes = HfLimits().max_config_bytes;
  po.max_values = 65536;
  po.max_depth = 16;
  auto r = json::parse(text, po);
  if (!r.is_ok()) return r.status().with_context(name);
  if (!r->is_object())
    return invalid_argument("%s: is a JSON %s, supported: an object", name, json::type_name(r->type()));
  return r;
}

Status in_range(const char* key, int64_t v, int64_t lo, int64_t hi) {
  if (v >= lo && v <= hi) return Status::ok();
  return out_of_range("config.json: '%s' is %lld; supported: %lld to %lld", key, static_cast<long long>(v),
                      static_cast<long long>(lo), static_cast<long long>(hi));
}

Status token_id(const std::string& where, const char* key, int64_t v, int64_t vocab) {
  if (v >= 0 && v < vocab) return Status::ok();
  return out_of_range("%s: '%s' is %lld; supported: 0 to vocab_size - 1 = %lld", where.c_str(), key,
                      static_cast<long long>(v), static_cast<long long>(vocab - 1));
}

// ---- family and config -------------------------------------------------------------------------------

Result<std::string> detect_family(const json::Value& cfg) {
  const json::Value* type = cfg.find("model_type");
  const json::Value* arch = cfg.find("architectures");
  const std::string type_text = type ? shown_value(*type) : "no key";
  const std::string arch_text = arch ? shown_value(*arch) : "no key";
  const bool q3_type = type && type->is_string() && type->as_string() == "qwen3";
  const bool q3_arch = arch && arch->is_array() && arch->size() == 1 && arch->as_array()[0].is_string() &&
                       arch->as_array()[0].as_string() == "Qwen3ForCausalLM";
  if (q3_type && q3_arch) return std::string("qwen3");
  const bool q35_type = type && type->is_string() && type->as_string() == "qwen3_5";
  const bool q35_arch = arch && arch->is_array() && arch->size() == 1 && arch->as_array()[0].is_string() &&
                        arch->as_array()[0].as_string() == "Qwen3_5ForConditionalGeneration";
  if (q35_type && q35_arch) return std::string("qwen3_5");
  const bool q4m_type = type && type->is_string() &&
                        (type->as_string() == "qwen4_moe" || type->as_string() == "qwen4_moe_text");
  const bool q4m_arch = arch && arch->is_array() && arch->size() == 1 && arch->as_array()[0].is_string() &&
                        (arch->as_array()[0].as_string() == "Qwen4MoeForConditionalGeneration" ||
                         arch->as_array()[0].as_string() == "Qwen4MoeForCausalLM");
  if (q4m_type && q4m_arch) return std::string("qwen4_moe");
  const bool g4_type = type && type->is_string() && type->as_string() == "gemma4";
  const bool g4_arch = arch && arch->is_array() && arch->size() == 1 && arch->as_array()[0].is_string() &&
                       arch->as_array()[0].as_string() == "Gemma4ForConditionalGeneration";
  if (g4_type && g4_arch) return std::string("gemma4");
  const bool sn_type = type && type->is_string() && type->as_string() == "sensenova_loop";
  const bool sn_arch = arch && arch->is_array() && arch->size() == 1 && arch->as_array()[0].is_string() &&
                       arch->as_array()[0].as_string() == "SenseNovaLoopForConditionalGeneration";
  if (sn_type && sn_arch) return std::string("sensenova_loop");
  const bool ink_type = type && type->is_string() && type->as_string() == "inkling2_loop";
  const bool ink_arch = arch && arch->is_array() && arch->size() == 1 && arch->as_array()[0].is_string() &&
                        arch->as_array()[0].as_string() == "Inkling2LoopForConditionalGeneration";
  if (ink_type && ink_arch) return std::string("inkling2");
  const bool mc5_type = type && type->is_string() && type->as_string() == "minicpm5_moe";
  const bool mc5_arch = arch && arch->is_array() && arch->size() == 1 && arch->as_array()[0].is_string() &&
                        arch->as_array()[0].as_string() == "MiniCPM5MoEForCausalLM";
  if (mc5_type && mc5_arch) return std::string("minicpm5_moe");
  const bool nb_type = type && type->is_string() && type->as_string() == "nanbeige";
  const bool nb_arch = arch && arch->is_array() && arch->size() == 1 && arch->as_array()[0].is_string() &&
                       arch->as_array()[0].as_string() == "NanbeigeForCausalLM";
  if (nb_type && nb_arch) return std::string("nanbeige");
  const json::Value* hlp = cfg.find("hybrid_layer_pattern");
  const json::Value* gdp = cfg.find("gdp");
  const json::Value* res = cfg.find("residual");
  const json::Value* wide_res = (res && res->is_object()) ? res->find("wide_residual") : nullptr;
  const json::Value* moe = cfg.find("moe");
  const json::Value* efq = (moe && moe->is_object()) ? moe->find("experts_fake_quant") : nullptr;
  if (hlp && hlp->is_string() && !hlp->as_string().empty() && gdp && gdp->is_object() && wide_res &&
      wide_res->is_object() && efq && efq->is_string() && efq->as_string() == "mxfp4") {
    return std::string("nemochonk_moe");
  }
  if ((q3_type != q3_arch) || (q35_type != q35_arch) || (q4m_type != q4m_arch) || (g4_type != g4_arch) ||
      (sn_type != sn_arch) || (ink_type != ink_arch) || (mc5_type != mc5_arch) || (nb_type != nb_arch))
    return unimplemented("config.json: model_type (%s) and architectures (%s) do not name the same supported family: %s",
                         type_text.c_str(), arch_text.c_str(), kFamilies);
  return unimplemented("config.json: model_type %s with architectures %s is not a supported family; supported: %s",
                       type_text.c_str(), arch_text.c_str(), kFamilies);
}

Status parse_gemma4_config(const json::Value& root, Qwen3Config* out, Gemma4Config* g4) {
  const json::Value* tc_ptr = root.find("text_config");
  if (!tc_ptr || !tc_ptr->is_object())
    return invalid_argument("config.json: gemma4 requires a 'text_config' object");
  const json::Value& tc = *tc_ptr;
  const std::string where = "config.json text_config";
  Qwen3Config c;
  struct {
    const char* key;
    int64_t* to;
    int64_t hi;
  } const sizes[] = {{"hidden_size", &c.hidden_size, 1 << 18},
                     {"num_hidden_layers", &c.num_hidden_layers, 1024},
                     {"num_attention_heads", &c.num_attention_heads, 4096},
                     {"num_key_value_heads", &c.num_key_value_heads, 4096},
                     {"head_dim", &c.head_dim, 1 << 14},
                     {"intermediate_size", &c.intermediate_size, 1 << 20},
                     {"vocab_size", &c.vocab_size, 1 << 24},
                     {"max_position_embeddings", &c.max_position_embeddings, 1 << 24}};
  for (const auto& s : sizes) {
    *s.to = int_or(tc, s.key, 0);
    TS_RETURN_IF_ERROR(in_range(s.key, *s.to, 1, s.hi));
  }
  if (c.num_attention_heads % c.num_key_value_heads != 0)
    return invalid_argument("%s: num_attention_heads not a multiple of num_key_value_heads", where.c_str());
  const json::Value* eps = tc.find("rms_norm_eps");
  if (!eps || !eps->is_number()) return invalid_argument("%s: missing rms_norm_eps", where.c_str());
  c.rms_norm_eps = eps->as_double();
  if (const json::Value* tie = tc.find("tie_word_embeddings"); tie && tie->is_bool())
    c.tie_word_embeddings = tie->as_bool();
  else if (const json::Value* rtie = root.find("tie_word_embeddings"); rtie && rtie->is_bool())
    c.tie_word_embeddings = rtie->as_bool();
  for (const char* key : {"bos_token_id", "eos_token_id"}) {
    const json::Value* v = tc.find(key);
    if (!v || v->is_null()) continue;
    const int64_t id = int_or(tc, key, -1);
    TS_RETURN_IF_ERROR(token_id(where, key, id, c.vocab_size));
    (key[0] == 'b' ? c.bos_token_id : c.eos_token_id) = id;
  }

  Gemma4Config g;
  g.present = true;
  g.global_head_dim = int_or(tc, "global_head_dim", c.head_dim);
  g.num_global_key_value_heads = int_or(tc, "num_global_key_value_heads", c.num_key_value_heads);
  g.sliding_window = int_or(tc, "sliding_window", 1024);
  TS_RETURN_IF_ERROR(in_range("global_head_dim", g.global_head_dim, 1, 1 << 14));
  TS_RETURN_IF_ERROR(in_range("num_global_key_value_heads", g.num_global_key_value_heads, 1, 4096));
  if (c.num_attention_heads % g.num_global_key_value_heads != 0)
    return invalid_argument("%s: num_attention_heads not a multiple of num_global_key_value_heads", where.c_str());
  if (const json::Value* keqv = tc.find("attention_k_eq_v"); keqv && keqv->is_bool())
    g.attention_k_eq_v = keqv->as_bool();
  if (const json::Value* sc = tc.find("final_logit_softcapping"); sc && sc->is_number())
    g.final_logit_softcapping = sc->as_double();
  if (const json::Value* moe = tc.find("enable_moe_block"); moe && moe->is_bool() && moe->as_bool())
    return unimplemented("%s: enable_moe_block=true is not yet supported", where.c_str());

  if (const json::Value* rp = tc.find("rope_parameters"); rp && rp->is_object()) {
    if (const json::Value* sa = rp->find("sliding_attention"); sa && sa->is_object()) {
      if (const json::Value* th = sa->find("rope_theta"); th && th->is_number())
        g.sliding_rope_theta = th->as_double();
    }
    if (const json::Value* fa = rp->find("full_attention"); fa && fa->is_object()) {
      if (const json::Value* th = fa->find("rope_theta"); th && th->is_number())
        g.global_rope_theta = th->as_double();
      if (const json::Value* prf = fa->find("partial_rotary_factor"); prf && prf->is_number())
        g.global_partial_rotary_factor = prf->as_double();
      if (const json::Value* rt = fa->find("rope_type"); rt && rt->is_string())
        g.global_rope_proportional = (rt->as_string() == "proportional");
    }
  }
  c.rope_theta = g.sliding_rope_theta;

  g.image_token_id = int_or(root, "image_token_id", 258880);
  g.video_token_id = int_or(root, "video_token_id", 258884);
  g.boi_token_id = int_or(root, "boi_token_id", 255999);
  g.eoi_token_id = int_or(root, "eoi_token_id", 258882);
  g.vision_soft_tokens_per_image = int_or(root, "vision_soft_tokens_per_image", 280);

  const json::Value* types = tc.find("layer_types");
  if (!types || !types->is_array() || types->size() != static_cast<size_t>(c.num_hidden_layers))
    return invalid_argument("%s: layer_types must have %lld entries", where.c_str(),
                            static_cast<long long>(c.num_hidden_layers));
  g.layer_is_global.reserve(types->size());
  for (const json::Value& t : types->as_array()) {
    if (!t.is_string()) return invalid_argument("%s: layer_types entry is not a string", where.c_str());
    if (t.as_string() == "sliding_attention") g.layer_is_global.push_back(false);
    else if (t.as_string() == "full_attention") g.layer_is_global.push_back(true);
    else return unimplemented("%s: unsupported layer_type '%s'", where.c_str(), shown(t.as_string()).c_str());
  }
  *out = c;
  *g4 = std::move(g);
  return Status::ok();
}

Status parse_qwen35_config(const json::Value& root, Qwen3Config* out, Qwen35Hybrid* hyb) {
  const json::Value* tc_ptr = root.find("text_config");
  if (!tc_ptr || !tc_ptr->is_object())
    return invalid_argument("config.json: qwen3_5 requires a 'text_config' object");
  const json::Value& tc = *tc_ptr;
  const std::string where = "config.json text_config";
  Qwen3Config c;
  struct {
    const char* key;
    int64_t* to;
    int64_t hi;
  } const sizes[] = {{"hidden_size", &c.hidden_size, 1 << 18},
                     {"num_hidden_layers", &c.num_hidden_layers, 1024},
                     {"num_attention_heads", &c.num_attention_heads, 4096},
                     {"num_key_value_heads", &c.num_key_value_heads, 4096},
                     {"head_dim", &c.head_dim, 1 << 14},
                     {"intermediate_size", &c.intermediate_size, 1 << 20},
                     {"vocab_size", &c.vocab_size, 1 << 24},
                     {"max_position_embeddings", &c.max_position_embeddings, 1 << 24}};
  for (const auto& s : sizes) {
    *s.to = int_or(tc, s.key, 0);
    TS_RETURN_IF_ERROR(in_range(s.key, *s.to, 1, s.hi));
  }
  if (c.num_attention_heads % c.num_key_value_heads != 0)
    return invalid_argument("%s: num_attention_heads not a multiple of num_key_value_heads", where.c_str());
  const json::Value* eps = tc.find("rms_norm_eps");
  if (!eps || !eps->is_number()) return invalid_argument("%s: missing rms_norm_eps", where.c_str());
  c.rms_norm_eps = eps->as_double();
  if (const json::Value* tie = tc.find("tie_word_embeddings"); tie && tie->is_bool())
    c.tie_word_embeddings = tie->as_bool();
  for (const char* key : {"bos_token_id", "eos_token_id"}) {
    const json::Value* v = tc.find(key);
    if (!v || v->is_null()) continue;
    const int64_t id = int_or(tc, key, -1);
    TS_RETURN_IF_ERROR(token_id(where, key, id, c.vocab_size));
    (key[0] == 'b' ? c.bos_token_id : c.eos_token_id) = id;
  }

  Qwen35Hybrid h;
  h.present = true;
  h.linear_conv_kernel_dim = int_or(tc, "linear_conv_kernel_dim", 4);
  h.linear_key_head_dim = int_or(tc, "linear_key_head_dim", 128);
  h.linear_num_key_heads = int_or(tc, "linear_num_key_heads", 16);
  h.linear_num_value_heads = int_or(tc, "linear_num_value_heads", 48);
  h.linear_value_head_dim = int_or(tc, "linear_value_head_dim", 128);
  h.mtp_num_hidden_layers = int_or(tc, "mtp_num_hidden_layers", 0);
  if (const json::Value* og = tc.find("attn_output_gate"); og && og->is_bool()) h.attn_output_gate = og->as_bool();
  if (const json::Value* prf = tc.find("partial_rotary_factor"); prf && prf->is_number())
    h.partial_rotary_factor = prf->as_double();
  if (const json::Value* rp = tc.find("rope_parameters"); rp && rp->is_object()) {
    if (const json::Value* th = rp->find("rope_theta"); th && th->is_number()) c.rope_theta = th->as_double();
    if (const json::Value* prf = rp->find("partial_rotary_factor"); prf && prf->is_number())
      h.partial_rotary_factor = prf->as_double();
  }
  if (c.rope_theta <= 0) {
    if (const json::Value* th = tc.find("rope_theta"); th && th->is_number()) c.rope_theta = th->as_double();
  }
  if (!(c.rope_theta > 1 && c.rope_theta <= 1e9))
    return out_of_range("%s: rope_theta is %g", where.c_str(), c.rope_theta);

  const json::Value* types = tc.find("layer_types");
  if (!types || !types->is_array() || types->size() != static_cast<size_t>(c.num_hidden_layers))
    return invalid_argument("%s: layer_types must have %lld entries", where.c_str(), static_cast<long long>(c.num_hidden_layers));
  h.layer_is_linear.reserve(types->size());
  for (const json::Value& t : types->as_array()) {
    if (!t.is_string()) return invalid_argument("%s: layer_types entry is not a string", where.c_str());
    if (t.as_string() == "linear_attention") h.layer_is_linear.push_back(true);
    else if (t.as_string() == "full_attention") h.layer_is_linear.push_back(false);
    else return unimplemented("%s: unsupported layer_type '%s'", where.c_str(), shown(t.as_string()).c_str());
  }
  *out = c;
  *hyb = std::move(h);
  return Status::ok();
}

Result<Qwen3Config> parse_qwen3_config(const json::Value& cfg) {
  static const KeyRule rules[] = {
      // used
      {"architectures", kArr, true}, {"model_type", kStr, true}, {"hidden_size", kInt, true},
      {"num_hidden_layers", kInt, true}, {"num_attention_heads", kInt, true}, {"num_key_value_heads", kInt, true},
      {"head_dim", kInt, true}, {"intermediate_size", kInt, true}, {"vocab_size", kInt, true},
      {"max_position_embeddings", kInt, true}, {"rms_norm_eps", kNum, true}, {"rope_theta", kNum, true},
      {"tie_word_embeddings", kBool, true}, {"bos_token_id", kInt | kNull, false},
      {"eos_token_id", kInt | kNull, false}, {"quantization_config", kObj, false},
      // only one value is supported (checked below)
      {"hidden_act", kStr, true}, {"attention_bias", kBool, true}, {"attention_dropout", kNum, false},
      {"rope_scaling", kNull, false}, {"sliding_window", kNull, false}, {"use_sliding_window", kBool, false},
      {"layer_types", kArr, false},
      // no effect on inference; max_window_layers only with a sliding window
      {"max_window_layers", kInt, false}, {"initializer_range", kNum, false}, {"use_cache", kBool, false},
      {"transformers_version", kStr, false}, {"torch_dtype", kStr, false},
      {"dtype", kStr, false},
  };
  const std::string where = "config.json";
  TS_RETURN_IF_ERROR(check_keys(cfg, where, rules));
  TS_RETURN_IF_ERROR(only(cfg, where, "hidden_act", "silu"));
  TS_RETURN_IF_ERROR(only(cfg, where, "attention_bias", false));
  TS_RETURN_IF_ERROR(only(cfg, where, "attention_dropout", 0));
  TS_RETURN_IF_ERROR(only(cfg, where, "use_sliding_window", false));

  Qwen3Config c;
  struct {
    const char* key;
    int64_t* to;
    int64_t hi;
  } const sizes[] = {{"hidden_size", &c.hidden_size, 1 << 18},
                     {"num_hidden_layers", &c.num_hidden_layers, 1024},
                     {"num_attention_heads", &c.num_attention_heads, 4096},
                     {"num_key_value_heads", &c.num_key_value_heads, 4096},
                     {"head_dim", &c.head_dim, 1 << 14},
                     {"intermediate_size", &c.intermediate_size, 1 << 20},
                     {"vocab_size", &c.vocab_size, 1 << 24},
                     {"max_position_embeddings", &c.max_position_embeddings, 1 << 24}};
  for (const auto& s : sizes) {
    *s.to = int_or(cfg, s.key, 0);
    TS_RETURN_IF_ERROR(in_range(s.key, *s.to, 1, s.hi));
  }
  if (c.num_attention_heads % c.num_key_value_heads != 0)
    return invalid_argument("config.json: num_attention_heads %lld is not a multiple of num_key_value_heads %lld",
                            static_cast<long long>(c.num_attention_heads),
                            static_cast<long long>(c.num_key_value_heads));
  if (c.head_dim % 2 != 0)
    return invalid_argument("config.json: 'head_dim' is %lld; supported: an even number",
                            static_cast<long long>(c.head_dim));
  c.rms_norm_eps = cfg.find("rms_norm_eps")->as_double();
  if (!(c.rms_norm_eps > 0 && c.rms_norm_eps <= 0.01))
    return out_of_range("config.json: 'rms_norm_eps' is %g; supported: above 0, up to 0.01", c.rms_norm_eps);
  c.rope_theta = cfg.find("rope_theta")->as_double();
  if (!(c.rope_theta > 1 && c.rope_theta <= 1e9))
    return out_of_range("config.json: 'rope_theta' is %g; supported: above 1, up to 1e9", c.rope_theta);
  c.tie_word_embeddings = cfg.find("tie_word_embeddings")->as_bool();
  for (const char* key : {"bos_token_id", "eos_token_id"}) {
    const json::Value* v = cfg.find(key);
    if (!v || v->is_null()) continue;
    const int64_t id = int_or(cfg, key, -1);
    TS_RETURN_IF_ERROR(token_id(where, key, id, c.vocab_size));
    (key[0] == 'b' ? c.bos_token_id : c.eos_token_id) = id;
  }
  if (const json::Value* types = cfg.find("layer_types")) {
    if (types->size() != static_cast<size_t>(c.num_hidden_layers))
      return invalid_argument("config.json: 'layer_types' has %zu entries for %lld layers", types->size(),
                              static_cast<long long>(c.num_hidden_layers));
    for (const json::Value& t : types->as_array())
      if (!t.is_string() || t.as_string() != "full_attention")
        return unimplemented("config.json: 'layer_types' has %s; supported: \"full_attention\"", shown_value(t).c_str());
  }
  return c;
}

Result<HfGeneration> parse_generation(std::string_view text, int64_t vocab) {
  HfGeneration g;
  if (text.empty()) return g;
  const std::string where = "generation_config.json";
  TS_ASSIGN_OR_RETURN(json::Value v, parse_config(text, where.c_str()));
  static const KeyRule rules[] = {
      {"bos_token_id", kInt | kNull, false}, {"eos_token_id", kInt | kArr | kNull, false},
      {"pad_token_id", kInt | kNull, false}, {"do_sample", kBool, false},
      {"temperature", kNum, false},          {"top_k", kInt, false},
      {"top_p", kNum, false},                {"transformers_version", kStr, false},
      {"_from_model_config", kBool, false},  {"use_cache", kBool, false},
      {"min_p", kNum | kNull, false},        {"repetition_penalty", kNum | kNull, false},
      {"presence_penalty", kNum | kNull, false}, {"frequency_penalty", kNum | kNull, false},
      {"max_new_tokens", kInt | kNull, false},
      // not supported: only the value that switches it off (checked below)
      {"typical_p", kNum | kNull, false},    {"epsilon_cutoff", kNum | kNull, false},
      {"eta_cutoff", kNum | kNull, false},   {"no_repeat_ngram_size", kInt | kNull, false},
      {"encoder_repetition_penalty", kNum | kNull, false}, {"num_beams", kInt | kNull, false},
      {"num_beam_groups", kInt | kNull, false}, {"diversity_penalty", kNum | kNull, false},
      {"num_return_sequences", kInt | kNull, false}, {"penalty_alpha", kNum | kNull, false},
      // no effect here
      {"use_cache", kBool, false},
  };
  TS_RETURN_IF_ERROR(check_keys(v, where, rules));
  g.present = true;
  for (const char* key : {"bos_token_id", "pad_token_id"}) {
    const json::Value* id = v.find(key);
    if (!id || id->is_null()) continue;
    const int64_t i = int_or(v, key, -1);
    TS_RETURN_IF_ERROR(token_id(where, key, i, vocab));
    (key[0] == 'b' ? g.bos_token_id : g.pad_token_id) = i;
  }
  if (const json::Value* eos = v.find("eos_token_id"); eos && !eos->is_null()) {
    if (eos->is_array() && (eos->size() == 0 || eos->size() > 16))
      return invalid_argument("%s: 'eos_token_id' has %zu entries; supported: 1 to 16", where.c_str(), eos->size());
    const json::Array one{*eos};
    for (const json::Value& e : eos->is_array() ? eos->as_array() : one) {
      int64_t i = -1;
      if (!e.get_int64(&i))
        return invalid_argument("%s: 'eos_token_id' has %s; supported: integers", where.c_str(), shown_value(e).c_str());
      TS_RETURN_IF_ERROR(token_id(where, "eos_token_id", i, vocab));
      if (std::find(g.eos_token_ids.begin(), g.eos_token_ids.end(), i) != g.eos_token_ids.end())
        return invalid_argument("%s: 'eos_token_id' has %lld twice", where.c_str(), static_cast<long long>(i));
      g.eos_token_ids.push_back(i);
    }
  }
  if (const json::Value* x = v.find("do_sample")) {
    g.has_do_sample = true;
    g.do_sample = x->as_bool();
  }
  if (const json::Value* x = v.find("temperature")) {
    g.has_temperature = true;
    g.temperature = x->as_double();
    if (!(g.temperature >= 0 && g.temperature <= 100))
      return out_of_range("%s: 'temperature' is %g; supported: 0 to 100", where.c_str(), g.temperature);
  }
  if (const json::Value* x = v.find("top_p")) {
    g.has_top_p = true;
    g.top_p = x->as_double();
    if (!(g.top_p > 0 && g.top_p <= 1))
      return out_of_range("%s: 'top_p' is %g; supported: above 0, up to 1", where.c_str(), g.top_p);
  }
  if (v.find("top_k")) {
    g.has_top_k = true;
    g.top_k = int_or(v, "top_k", 0);
    if (g.top_k < 0 || g.top_k > vocab)
      return out_of_range("%s: 'top_k' is %lld; supported: 0 to vocab_size", where.c_str(),
                          static_cast<long long>(g.top_k));
  }
  const struct {
    const char* key;
    std::optional<double>* to;
    double lo, hi;
  } numbers[] = {{"min_p", &g.min_p, 0, 1},
                 {"repetition_penalty", &g.repetition_penalty, 1e-6, 10},
                 {"presence_penalty", &g.presence_penalty, -2, 2},
                 {"frequency_penalty", &g.frequency_penalty, -2, 2}};
  for (const auto& n : numbers) {
    const json::Value* x = v.find(n.key);
    if (!x || x->is_null()) continue;
    const double d = x->as_double();
    if (!(d >= n.lo && d <= n.hi))
      return out_of_range("%s: '%s' is %g; supported: %g to %g", where.c_str(), n.key, d, n.lo, n.hi);
    *n.to = d;
  }
  if (const json::Value* x = v.find("max_new_tokens"); x && !x->is_null()) {
    const int64_t n = int_or(v, "max_new_tokens", 0);
    if (n < 1 || n > (1 << 24)) return out_of_range("%s: 'max_new_tokens' is %s; supported: 1 to 16777216", where.c_str(), shown_value(*x).c_str());
    g.max_new_tokens = n;
  }
  const struct {
    const char* key;
    int off;
  } unused[] = {{"typical_p", 1}, {"epsilon_cutoff", 0}, {"eta_cutoff", 0}, {"no_repeat_ngram_size", 0},
                {"encoder_repetition_penalty", 1}, {"num_beams", 1}, {"num_beam_groups", 1}, {"diversity_penalty", 0},
                {"num_return_sequences", 1}, {"penalty_alpha", 0}};
  for (const auto& u : unused) {
    const json::Value* x = v.find(u.key);
    if (x && !x->is_null()) TS_RETURN_IF_ERROR(only(v, where, u.key, u.off));
  }
  return g;
}

// ---- quantization configs ------------------------------------------------------------------------------

Status parse_names(const json::Value& list, const std::string& where, const char* key, std::vector<std::string>* out) {
  for (const json::Value& n : list.as_array()) {
    if (!n.is_string())
      return invalid_argument("%s: '%s' has %s; supported: strings", where.c_str(), key, shown_value(n).c_str());
    out->push_back(n.as_string());
  }
  std::sort(out->begin(), out->end());
  if (std::adjacent_find(out->begin(), out->end()) != out->end())
    return invalid_argument("%s: '%s' has a name twice", where.c_str(), key);
  return Status::ok();
}

Status check_producer(const json::Value& obj, const std::string& where) {
  const json::Value* p = obj.find("producer");
  if (!p) return Status::ok();
  static const KeyRule rules[] = {{"name", kStr, true}, {"version", kStr, false}};
  TS_RETURN_IF_ERROR(check_keys(*p, where + " producer", rules));
  return only(*p, where + " producer", "name", "modelopt");
}

// hf_quant_config.json of a modelopt export: { producer, quantization { ... } }.
Result<HfQuantConfig> parse_hf_quant(std::string_view text) {
  const std::string where = "hf_quant_config.json";
  TS_ASSIGN_OR_RETURN(json::Value root, parse_config(text, where.c_str()));
  static const KeyRule outer[] = {{"producer", kObj, false}, {"quantization", kObj, true}};
  TS_RETURN_IF_ERROR(check_keys(root, where, outer));
  TS_RETURN_IF_ERROR(check_producer(root, where));
  const json::Value* q = root.find("quantization");
  const json::Value* algo = q->find("quant_algo");
  if (algo && algo->is_string() && algo->as_string() == "MIXED_PRECISION") {
    HfQuantConfig c;
    c.present = true;
    c.mixed_precision = true;
    c.layout = Nvfp4Layout::kModelOpt;
    if (const json::Value* kv = q->find("kv_cache_quant_algo"); kv && !kv->is_null()) {
      TS_RETURN_IF_ERROR(only(*q, where, "kv_cache_quant_algo", "FP8"));
      c.kv_fp8 = true;
    }
    return c;
  }
  static const KeyRule rules[] = {{"quant_algo", kStr | kNull, true},
                                  {"kv_cache_quant_algo", kStr | kNull, false},
                                  {"group_size", kInt, false},
                                  {"exclude_modules", kArr, false}};
  TS_RETURN_IF_ERROR(check_keys(*q, where, rules));
  TS_RETURN_IF_ERROR(only(*q, where, "quant_algo", "NVFP4"));
  TS_RETURN_IF_ERROR(only(*q, where, "group_size", 16));
  HfQuantConfig c;
  c.present = true;
  c.layout = Nvfp4Layout::kModelOpt;
  if (const json::Value* kv = q->find("kv_cache_quant_algo"); kv && !kv->is_null()) {
    TS_RETURN_IF_ERROR(only(*q, where, "kv_cache_quant_algo", "FP8"));
    c.kv_fp8 = true;
  }
  if (const json::Value* ex = q->find("exclude_modules"))
    TS_RETURN_IF_ERROR(parse_names(*ex, where, "exclude_modules", &c.excluded));
  return c;
}

Status check_scheme(const json::Value& v, const std::string& where, int bits, bool grouped) {
  static const KeyRule with_group[] = {{"num_bits", kInt, true}, {"type", kStr, true}, {"dynamic", kBool, true},
                                       {"group_size", kInt, true}};
  static const KeyRule without[] = {{"num_bits", kInt, true}, {"type", kStr, true}, {"dynamic", kBool, true}};
  if (grouped) TS_RETURN_IF_ERROR(check_keys(v, where, with_group));
  else TS_RETURN_IF_ERROR(check_keys(v, where, without));
  TS_RETURN_IF_ERROR(only(v, where, "num_bits", bits));
  TS_RETURN_IF_ERROR(only(v, where, "type", "float"));
  TS_RETURN_IF_ERROR(only(v, where, "dynamic", false));
  return only(v, where, "group_size", 16);
}

// "quant_method": "compressed-tensors", from the config of a published checkpoint. Every key and value that could change what the weights
// mean has one accepted value; what only says how they were made (observer, version) is not read.
Status check_ct_scheme(const json::Value& v, const std::string& where, bool activations) {
  static const KeyRule rules[] = {{"num_bits", kInt, true},          {"type", kStr, true},           {"symmetric", kBool, true},
                                  {"group_size", kInt, true},        {"strategy", kStr, true},       {"dynamic", kBool | kStr, true},
                                  {"block_structure", kAny, false},  {"actorder", kAny, false},      {"observer", kStr | kNull, false},
                                  {"observer_kwargs", kObj, false}};
  TS_RETURN_IF_ERROR(check_keys(v, where, rules));
  TS_RETURN_IF_ERROR(only(v, where, "num_bits", 4));
  TS_RETURN_IF_ERROR(only(v, where, "type", "float"));
  TS_RETURN_IF_ERROR(only(v, where, "symmetric", true));
  TS_RETURN_IF_ERROR(only(v, where, "group_size", 16));
  TS_RETURN_IF_ERROR(only(v, where, "strategy", "tensor_group"));
  for (const char* key : {"block_structure", "actorder"}) TS_RETURN_IF_ERROR(only(v, where, key, nullptr));
  return activations ? only(v, where, "dynamic", "local") : only(v, where, "dynamic", false);
}

// Absent, null or an empty object: nothing is done to the model.
Status nothing(const json::Value& q, const std::string& where, const char* key) {
  const json::Value* v = q.find(key);
  if (!v || v->is_null() || (v->is_object() && v->size() == 0)) return Status::ok();
  return unimplemented("%s: '%s' is %s; supported: null or {}", where.c_str(), key, shown_value(*v).c_str());
}

Result<HfQuantConfig> parse_compressed_tensors(const json::Value& q) {
  const std::string where = "config.json quantization_config";
  static const KeyRule rules[] = {{"quant_method", kStr, true},        {"format", kStr, true},
                                  {"config_groups", kObj, true},       {"ignore", kArr, false},
                                  {"kv_cache_scheme", kAny, false},    {"sparsity_config", kAny, false},
                                  {"transform_config", kAny, false},   {"global_compression_ratio", kNum | kNull, false},
                                  {"quantization_status", kStr, true}, {"version", kStr, false}};
  TS_RETURN_IF_ERROR(check_keys(q, where, rules));
  TS_RETURN_IF_ERROR(only(q, where, "format", "nvfp4-pack-quantized"));
  TS_RETURN_IF_ERROR(only(q, where, "quantization_status", "compressed"));
  for (const char* key : {"kv_cache_scheme", "sparsity_config", "transform_config"}) TS_RETURN_IF_ERROR(nothing(q, where, key));
  const json::Value& groups = *q.find("config_groups");
  if (groups.size() != 1) return unimplemented("%s: %zu config_groups; supported: one", where.c_str(), groups.size());
  const json::Value& g = groups.as_object()[0].value;
  static const KeyRule group_rules[] = {{"targets", kArr, true},
                                        {"weights", kObj, true},
                                        {"input_activations", kObj, true},
                                        {"output_activations", kAny, false},
                                        {"format", kStr | kNull, false}};
  TS_RETURN_IF_ERROR(check_keys(g, where + " group", group_rules));
  TS_RETURN_IF_ERROR(only(g, where + " group", "targets", json::Array{"Linear"}));
  TS_RETURN_IF_ERROR(only(g, where + " group", "output_activations", nullptr));
  if (const json::Value* f = g.find("format"); f && !f->is_null()) TS_RETURN_IF_ERROR(only(g, where + " group", "format", "nvfp4-pack-quantized"));
  TS_RETURN_IF_ERROR(check_ct_scheme(*g.find("weights"), where + " weights", false));
  TS_RETURN_IF_ERROR(check_ct_scheme(*g.find("input_activations"), where + " input_activations", true));
  HfQuantConfig c;
  c.present = true;
  c.layout = Nvfp4Layout::kCompressedTensors;
  if (const json::Value* ex = q.find("ignore")) TS_RETURN_IF_ERROR(parse_names(*ex, where, "ignore", &c.excluded));
  return c;
}

// config.json "quantization_config". The test rebuilds the file of the published NVFP4
// export and compares its SHA-256 with the published value, so the spelling of the keys is a fact.
Result<HfQuantConfig> parse_quantization_config(const json::Value& q) {
  const std::string where = "config.json quantization_config";
  const json::Value* method = q.find("quant_method");
  const std::string found = method ? shown_value(*method) : "no key";
  if (method && method->is_string() && method->as_string() == "compressed-tensors") return parse_compressed_tensors(q);
  if (!method || !method->is_string() || method->as_string() != "modelopt")
    return unimplemented("%s: quant_method is %s; supported: \"modelopt\" and \"compressed-tensors\" with NVFP4", where.c_str(), found.c_str());
  if (const json::Value* algo = q.find("quant_algo"); algo && algo->is_string() && algo->as_string() == "MIXED_PRECISION") {
    HfQuantConfig c;
    c.present = true;
    c.mixed_precision = true;
    c.layout = Nvfp4Layout::kModelOpt;
    return c;
  }
  static const KeyRule rules[] = {{"quant_method", kStr, true}, {"quant_algo", kStr, false},
                                  {"producer", kObj, false},    {"config_groups", kObj, false},
                                  {"ignore", kArr, false},      {"kv_cache_scheme", kObj | kNull, false}};
  TS_RETURN_IF_ERROR(check_keys(q, where, rules));
  TS_RETURN_IF_ERROR(only(q, where, "quant_algo", "NVFP4"));
  TS_RETURN_IF_ERROR(check_producer(q, where));
  const json::Value* groups = q.find("config_groups");
  if (!groups && !q.find("quant_algo"))
    return invalid_argument("%s: no 'config_groups' and no 'quant_algo'", where.c_str());
  if (groups) {
    if (groups->size() != 1)
      return unimplemented("%s: %zu config_groups; supported: one", where.c_str(), groups->size());
    const json::Value& g = groups->as_object()[0].value;
    static const KeyRule group_rules[] = {
        {"targets", kArr, true}, {"weights", kObj, true}, {"input_activations", kObj, true}};
    TS_RETURN_IF_ERROR(check_keys(g, where + " group", group_rules));
    TS_RETURN_IF_ERROR(only(g, where + " group", "targets", json::Array{"Linear"}));
    TS_RETURN_IF_ERROR(check_scheme(*g.find("weights"), where + " weights", 4, true));
    TS_RETURN_IF_ERROR(check_scheme(*g.find("input_activations"), where + " input_activations", 4, true));
  }
  HfQuantConfig c;
  c.present = true;
  c.layout = Nvfp4Layout::kModelOpt;
  if (const json::Value* kv = q.find("kv_cache_scheme"); kv && !kv->is_null()) {
    TS_RETURN_IF_ERROR(check_scheme(*kv, where + " kv_cache_scheme", 8, false));
    c.kv_fp8 = true;
  }
  if (const json::Value* ex = q.find("ignore")) TS_RETURN_IF_ERROR(parse_names(*ex, where, "ignore", &c.excluded));
  return c;
}

Result<HfQuantConfig> read_quant_configs(const json::Value& cfg, std::string_view quant_text) {
  HfQuantConfig a, b;
  if (!quant_text.empty()) {
    TS_ASSIGN_OR_RETURN(a, parse_hf_quant(quant_text));
  }
  if (const json::Value* q = cfg.find("quantization_config")) {
    TS_ASSIGN_OR_RETURN(b, parse_quantization_config(*q));
  }
  if (!a.present) return b;
  if (b.present && a.layout != b.layout)
    return invalid_argument("hf_quant_config.json is of the %s layout, config.json quantization_config of %s", nvfp4_layout_name(a.layout),
                            nvfp4_layout_name(b.layout));
  if (b.present && (a.kv_fp8 != b.kv_fp8 || a.excluded != b.excluded))
    return invalid_argument("hf_quant_config.json and config.json quantization_config disagree on %s",
                            a.kv_fp8 != b.kv_fp8 ? "the KV cache format" : "the excluded modules");
  return a;
}

// ---- tensors -------------------------------------------------------------------------------------------


// F32[], or F32[1] where the layout has that.
Status positive_scalar(const StTensor& t, bool one = false) {
  if (t.dtype != StDType::kF32 || t.shape != (one ? std::vector<int64_t>{1} : std::vector<int64_t>{}) || t.nbytes != 4)
    return unimplemented("tensor '%s' is %s; supported: %s", shown(t.name).c_str(), t.describe().c_str(), one ? "F32[1]" : "F32[]");
  float f;
  std::memcpy(&f, t.data, 4);
  if (!std::isfinite(f) || !(f > 0))
    return invalid_argument("tensor '%s' is %g; supported: finite and above 0", shown(t.name).c_str(),
                            static_cast<double>(f));
  return Status::ok();
}

class Qwen3Planner {
 public:
  Qwen3Planner(const TensorList& t, HfModel* m) : t_(t), m_(*m), used_(t.all().size()) {}

  Status run() {
    const Qwen3Config& c = m_.config;
    const int64_t d = c.hidden_size, q = c.num_attention_heads * c.head_dim, kv = c.num_key_value_heads * c.head_dim;
    TS_RETURN_IF_ERROR(embedding_and_head());
    TS_RETURN_IF_ERROR(vec("model.norm", TensorRole::kFinalNorm, -1, d));
    // Stops at the first tensor that is not there, so a huge layer count costs nothing.
    for (int64_t l = 0; l < c.num_hidden_layers; ++l) {
      const int L = static_cast<int>(l);
      const std::string p = "model.layers." + std::to_string(l) + ".";
      TS_RETURN_IF_ERROR(vec(p + "input_layernorm", TensorRole::kInputNorm, L, d));
      TS_RETURN_IF_ERROR(linear(p + "self_attn.q_proj", TensorRole::kQProj, L, q, d));
      TS_RETURN_IF_ERROR(linear(p + "self_attn.k_proj", TensorRole::kKProj, L, kv, d));
      TS_RETURN_IF_ERROR(linear(p + "self_attn.v_proj", TensorRole::kVProj, L, kv, d));
      TS_RETURN_IF_ERROR(linear(p + "self_attn.o_proj", TensorRole::kOProj, L, d, q));
      TS_RETURN_IF_ERROR(vec(p + "self_attn.q_norm", TensorRole::kQNorm, L, c.head_dim));
      TS_RETURN_IF_ERROR(vec(p + "self_attn.k_norm", TensorRole::kKNorm, L, c.head_dim));
      if (m_.quant.kv_fp8) {
        TS_RETURN_IF_ERROR(kv_scale(p + "self_attn.k_proj.k_scale", TensorRole::kKProj, L));
        TS_RETURN_IF_ERROR(kv_scale(p + "self_attn.v_proj.v_scale", TensorRole::kVProj, L));
      }
      TS_RETURN_IF_ERROR(vec(p + "post_attention_layernorm", TensorRole::kPostNorm, L, d));
      TS_RETURN_IF_ERROR(linear(p + "mlp.gate_proj", TensorRole::kGateProj, L, c.intermediate_size, d));
      TS_RETURN_IF_ERROR(linear(p + "mlp.up_proj", TensorRole::kUpProj, L, c.intermediate_size, d));
      TS_RETURN_IF_ERROR(linear(p + "mlp.down_proj", TensorRole::kDownProj, L, d, c.intermediate_size));
    }
    for (size_t i = 0; i < m_.quant.excluded.size(); ++i)
      if (!std::binary_search(matched_.begin(), matched_.end(), i))
        return unimplemented("quantization config excludes '%s', which is not a module of this model",
                             shown(m_.quant.excluded[i]).c_str());
    if (m_.quant.present && !(m_.formats & format_bit(NumberFormat::kNVFP4)))
      return invalid_argument("the quantization config says NVFP4, but no matrix is stored as NVFP4");
    if (const size_t lut_idx = t_.index_of("octane.lut1024"); lut_idx != TensorList::npos) {
      used_[lut_idx] = true;
      m_.plan.skipped.push_back(&t_.all()[lut_idx]);
    }
    return no_leftovers();
  }

 private:
  Result<const StTensor*> need(const std::string& name) {
    const size_t i = t_.index_of(name);
    if (i == TensorList::npos) return not_found("no tensor '%s', which the config calls for", name.c_str());
    used_[i] = true;
    return &t_.all()[i];
  }

  Status vec(const std::string& base, TensorRole role, int layer, int64_t n) {
    TS_ASSIGN_OR_RETURN(const StTensor* t, need(base + ".weight"));
    if ((t->dtype != StDType::kBF16 && t->dtype != StDType::kF32) || t->shape != std::vector<int64_t>{n})
      return unimplemented("tensor '%s' is %s; supported: BF16[%lld] or F32[%lld]", shown(t->name).c_str(),
                           t->describe().c_str(), static_cast<long long>(n), static_cast<long long>(n));
    m_.vector_formats |= format_bit(t->dtype == StDType::kBF16 ? NumberFormat::kBF16 : NumberFormat::kF32);
    return m_.plan.add(t, role, layer, TensorPart::kValues);
  }

  Status kv_scale(const std::string& name, TensorRole role, int layer) {
    TS_ASSIGN_OR_RETURN(const StTensor* t, need(name));
    TS_RETURN_IF_ERROR(positive_scalar(*t));
    return m_.plan.add(t, role, layer, TensorPart::kKvScale);
  }

  Result<MatrixFormat> matrix(const std::string& base, int64_t out, int64_t in) {
    TS_ASSIGN_OR_RETURN(MatrixFormat f, describe_matrix(t_, base, &used_));
    if (!(format_bit(f.kind) & kSupportedFormats))
      return unimplemented("matrix '%s' is %s; supported number formats: %s", base.c_str(), f.describe().c_str(),
                           kSupportedFormatNames);
    if (f.out != out || f.in != in)
      return invalid_argument("matrix '%s' is %s; the config calls for [%lld, %lld]", base.c_str(), f.describe().c_str(),
                              static_cast<long long>(out), static_cast<long long>(in));
    return f;
  }

  Status place(const MatrixFormat& f, TensorRole role, int layer) {
    m_.formats |= format_bit(f.kind);
    m_.plan.matrices.push_back(PlanMatrix{role, layer, f});
    TS_RETURN_IF_ERROR(m_.plan.add(f.values, role, layer, TensorPart::kValues));
    if (f.scales) TS_RETURN_IF_ERROR(m_.plan.add(f.scales, role, layer, TensorPart::kScales));
    if (f.global_scale) TS_RETURN_IF_ERROR(m_.plan.add(f.global_scale, role, layer, TensorPart::kGlobalScale));
    if (f.input_scale) TS_RETURN_IF_ERROR(m_.plan.add(f.input_scale, role, layer, TensorPart::kInputScale));
    return Status::ok();
  }

  // The config must say about each linear matrix what the tensors show.
  Status agree(const std::string& base, const MatrixFormat& f) {
    const bool is_quantized = f.kind == NumberFormat::kNVFP4;
    const auto& ex = m_.quant.excluded;
    auto it = std::lower_bound(ex.begin(), ex.end(), base);
    const bool excluded = it != ex.end() && *it == base;
    if (excluded) {
      const size_t i = static_cast<size_t>(it - ex.begin());
      matched_.insert(std::lower_bound(matched_.begin(), matched_.end(), i), i);
    }
    if (is_quantized && m_.quant.present && f.layout != m_.quant.layout)
      return invalid_argument("matrix '%s' is stored in the %s layout, the quantization config is of %s", base.c_str(), nvfp4_layout_name(f.layout),
                              nvfp4_layout_name(m_.quant.layout));
    if (is_quantized && !m_.quant.present)
      return invalid_argument("matrix '%s' is %s, but there is no quantization config (hf_quant_config.json or "
                              "config.json quantization_config)", base.c_str(), f.describe().c_str());
    if (m_.quant.present && is_quantized == excluded)
      return invalid_argument("matrix '%s' is %s, but the quantization config %s", base.c_str(), f.describe().c_str(),
                              excluded ? "excludes it" : "says NVFP4 for it");
    return Status::ok();
  }

  Status linear(const std::string& base, TensorRole role, int layer, int64_t out, int64_t in) {
    TS_ASSIGN_OR_RETURN(MatrixFormat f, matrix(base, out, in));
    TS_RETURN_IF_ERROR(agree(base, f));
    return place(f, role, layer);
  }

  Status embedding_and_head() {
    const Qwen3Config& c = m_.config;
    TS_ASSIGN_OR_RETURN(MatrixFormat e, matrix("model.embed_tokens", c.vocab_size, c.hidden_size));
    if (e.kind == NumberFormat::kNVFP4)
      return unimplemented("matrix 'model.embed_tokens' is %s; supported for the embedding: BF16, F32",
                           e.describe().c_str());
    TS_RETURN_IF_ERROR(place(e, TensorRole::kEmbedding, -1));
    m_.tied_head = c.tie_word_embeddings;
    const bool stored = t_.find("lm_head.weight") != nullptr;
    if (!m_.tied_head) return linear("lm_head", TensorRole::kHead, -1, c.vocab_size, c.hidden_size);
    if (!stored) {
      // An exclude entry for a head that is the embedding is fine.
      const auto& ex = m_.quant.excluded;
      auto it = std::lower_bound(ex.begin(), ex.end(), std::string("lm_head"));
      if (it != ex.end() && *it == "lm_head") matched_.push_back(static_cast<size_t>(it - ex.begin()));
      return Status::ok();
    }
    TS_ASSIGN_OR_RETURN(MatrixFormat h, matrix("lm_head", c.vocab_size, c.hidden_size));
    TS_RETURN_IF_ERROR(agree("lm_head", h));
    if (h.kind != e.kind || h.values->nbytes != e.values->nbytes ||
        std::memcmp(h.values->data, e.values->data, static_cast<size_t>(e.values->nbytes)) != 0)
      return invalid_argument("config.json says tie_word_embeddings, but lm_head (%s) and model.embed_tokens (%s) are not "
                              "the same bytes", h.describe().c_str(), e.describe().c_str());
    m_.plan.skipped.push_back(h.values);
    return Status::ok();
  }

  Status no_leftovers() const {
    std::string names;
    size_t n = 0;
    for (size_t i = 0; i < used_.size(); ++i) {
      if (used_[i]) continue;
      if (n++ < 8) names += (names.empty() ? "" : ", ") + shown(t_.all()[i].name) + " " + t_.all()[i].describe();
    }
    if (n == 0) return Status::ok();
    if (n > 8) names += ", ...";
    return unimplemented("%zu tensors that a %s model with this config does not have: %s", n, m_.family.c_str(),
                         names.c_str());
  }

  const TensorList& t_;
  HfModel& m_;
  std::vector<bool> used_;
  std::vector<size_t> matched_;  // sorted indices into quant.excluded
};

class Qwen35Planner {
 public:
  Qwen35Planner(const TensorList& t, HfModel* m) : t_(t), m_(*m), used_(t.all().size()) {}

  Status run() {
    const Qwen3Config& c = m_.config;
    const Qwen35Hybrid& h = m_.hybrid;
    const int64_t d = c.hidden_size;
    const int64_t q = c.num_attention_heads * c.head_dim;
    const int64_t kv = c.num_key_value_heads * c.head_dim;
    const int64_t q_out = h.attn_output_gate ? 2 * q : q;
    const int64_t gdn_qkv = (2 * h.linear_num_key_heads + h.linear_num_value_heads) * h.linear_key_head_dim;
    const int64_t gdn_v = h.linear_num_value_heads * h.linear_value_head_dim;

    TS_ASSIGN_OR_RETURN(MatrixFormat emb, matrix("model.language_model.embed_tokens", c.vocab_size, d));
    if (emb.kind != NumberFormat::kBF16 && emb.kind != NumberFormat::kF32 && emb.kind != NumberFormat::kQ8_0)
      return unimplemented("embed_tokens is %s; supported: BF16, F32, Q8_0", emb.describe().c_str());
    TS_RETURN_IF_ERROR(place(emb, TensorRole::kEmbedding, -1));
    m_.tied_head = c.tie_word_embeddings;
    if (!m_.tied_head) {
      TS_ASSIGN_OR_RETURN(MatrixFormat hd, matrix("lm_head", c.vocab_size, d));
      TS_RETURN_IF_ERROR(place(hd, TensorRole::kHead, -1));
    }
    TS_RETURN_IF_ERROR(vec("model.language_model.norm.weight", TensorRole::kFinalNorm, -1, {d}));

    for (int64_t l = 0; l < c.num_hidden_layers; ++l) {
      const int L = static_cast<int>(l);
      const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
      TS_RETURN_IF_ERROR(vec(p + "input_layernorm.weight", TensorRole::kInputNorm, L, {d}));
      if (h.layer_is_linear[static_cast<size_t>(l)]) {
        TS_RETURN_IF_ERROR(linear(p + "linear_attn.in_proj_qkv", TensorRole::kGdnInProjQkv, L, gdn_qkv, d));
        TS_RETURN_IF_ERROR(linear(p + "linear_attn.in_proj_z", TensorRole::kGdnInProjZ, L, gdn_v, d));
        TS_RETURN_IF_ERROR(linear(p + "linear_attn.in_proj_a", TensorRole::kGdnInProjA, L, h.linear_num_value_heads, d));
        TS_RETURN_IF_ERROR(linear(p + "linear_attn.in_proj_b", TensorRole::kGdnInProjB, L, h.linear_num_value_heads, d));
        TS_RETURN_IF_ERROR(linear(p + "linear_attn.out_proj", TensorRole::kGdnOutProj, L, d, gdn_v));
        TS_RETURN_IF_ERROR(vec(p + "linear_attn.conv1d.weight", TensorRole::kGdnConv1d, L, {gdn_qkv, 1, h.linear_conv_kernel_dim}));
        TS_RETURN_IF_ERROR(vec(p + "linear_attn.A_log", TensorRole::kGdnALog, L, {h.linear_num_value_heads}));
        TS_RETURN_IF_ERROR(vec(p + "linear_attn.dt_bias", TensorRole::kGdnDtBias, L, {h.linear_num_value_heads}));
        TS_RETURN_IF_ERROR(vec(p + "linear_attn.norm.weight", TensorRole::kGdnNorm, L, {h.linear_value_head_dim}));
      } else {
        TS_RETURN_IF_ERROR(linear(p + "self_attn.q_proj", TensorRole::kQProj, L, q_out, d));
        TS_RETURN_IF_ERROR(linear(p + "self_attn.k_proj", TensorRole::kKProj, L, kv, d));
        TS_RETURN_IF_ERROR(linear(p + "self_attn.v_proj", TensorRole::kVProj, L, kv, d));
        TS_RETURN_IF_ERROR(linear(p + "self_attn.o_proj", TensorRole::kOProj, L, d, q));
        TS_RETURN_IF_ERROR(vec(p + "self_attn.q_norm.weight", TensorRole::kQNorm, L, {c.head_dim}));
        TS_RETURN_IF_ERROR(vec(p + "self_attn.k_norm.weight", TensorRole::kKNorm, L, {c.head_dim}));
      }
      TS_RETURN_IF_ERROR(vec(p + "post_attention_layernorm.weight", TensorRole::kPostNorm, L, {d}));
      TS_RETURN_IF_ERROR(linear(p + "mlp.gate_proj", TensorRole::kGateProj, L, c.intermediate_size, d));
      TS_RETURN_IF_ERROR(linear(p + "mlp.up_proj", TensorRole::kUpProj, L, c.intermediate_size, d));
      TS_RETURN_IF_ERROR(linear(p + "mlp.down_proj", TensorRole::kDownProj, L, d, c.intermediate_size));
      if (m_.loop.mhc_present && l >= m_.loop.mhc_start && l < m_.loop.mhc_end) {
        const int64_t s = m_.loop.mhc_streams;
        const int64_t out_sz = 2 * s + s * s;
        TS_RETURN_IF_ERROR(vec(p + "mhc_attn.weight", TensorRole::kMhcAttnWeight, L, {out_sz, s * d}));
        TS_RETURN_IF_ERROR(vec(p + "mhc_attn.bias", TensorRole::kMhcAttnBias, L, {out_sz}));
        TS_RETURN_IF_ERROR(vec(p + "mhc_ffn.weight", TensorRole::kMhcFfnWeight, L, {out_sz, s * d}));
        TS_RETURN_IF_ERROR(vec(p + "mhc_ffn.bias", TensorRole::kMhcFfnBias, L, {out_sz}));
      }
    }

    // Plan 1-layer MTP head when present.
    if (h.mtp_num_hidden_layers >= 1 && t_.find("mtp.fc.weight") != nullptr) {
      const int mtp_l = static_cast<int>(c.num_hidden_layers);
      TS_RETURN_IF_ERROR(vec("mtp.pre_fc_norm_embedding.weight", TensorRole::kMtpPreFcNormEmbed, -1, {d}));
      TS_RETURN_IF_ERROR(vec("mtp.pre_fc_norm_hidden.weight", TensorRole::kMtpPreFcNormHidden, -1, {d}));
      TS_RETURN_IF_ERROR(linear("mtp.fc", TensorRole::kMtpFc, -1, d, 2 * d));
      TS_RETURN_IF_ERROR(vec("mtp.norm.weight", TensorRole::kMtpNorm, -1, {d}));
      const std::string mp = "mtp.layers.0.";
      TS_RETURN_IF_ERROR(vec(mp + "input_layernorm.weight", TensorRole::kInputNorm, mtp_l, {d}));
      TS_RETURN_IF_ERROR(linear(mp + "self_attn.q_proj", TensorRole::kQProj, mtp_l, q_out, d));
      TS_RETURN_IF_ERROR(linear(mp + "self_attn.k_proj", TensorRole::kKProj, mtp_l, kv, d));
      TS_RETURN_IF_ERROR(linear(mp + "self_attn.v_proj", TensorRole::kVProj, mtp_l, kv, d));
      TS_RETURN_IF_ERROR(linear(mp + "self_attn.o_proj", TensorRole::kOProj, mtp_l, d, q));
      TS_RETURN_IF_ERROR(vec(mp + "self_attn.q_norm.weight", TensorRole::kQNorm, mtp_l, {c.head_dim}));
      TS_RETURN_IF_ERROR(vec(mp + "self_attn.k_norm.weight", TensorRole::kKNorm, mtp_l, {c.head_dim}));
      TS_RETURN_IF_ERROR(vec(mp + "post_attention_layernorm.weight", TensorRole::kPostNorm, mtp_l, {d}));
      TS_RETURN_IF_ERROR(linear(mp + "mlp.gate_proj", TensorRole::kGateProj, mtp_l, c.intermediate_size, d));
      TS_RETURN_IF_ERROR(linear(mp + "mlp.up_proj", TensorRole::kUpProj, mtp_l, c.intermediate_size, d));
      TS_RETURN_IF_ERROR(linear(mp + "mlp.down_proj", TensorRole::kDownProj, mtp_l, d, c.intermediate_size));
      m_.hybrid.has_mtp = true;
    }

    // Mark vision tensors as recognized (loaded separately by vision encoder).
    for (size_t i = 0; i < t_.all().size(); ++i) {
      if (used_[i]) continue;
      const std::string& n = t_.all()[i].name;
      if (n.compare(0, 13, "model.visual.") == 0 || n.compare(0, 4, "mtp.") == 0 ||
          n == "model.language_model.loop_gate.logits") {
        used_[i] = true;
        m_.plan.skipped.push_back(&t_.all()[i]);
      }
    }
    for (size_t i = 0; i < used_.size(); ++i) {
      if (!used_[i])
        return unimplemented("unexpected tensor '%s' %s in qwen3_5 model", shown(t_.all()[i].name).c_str(),
                             t_.all()[i].describe().c_str());
    }
    return Status::ok();
  }

 private:
  Result<const StTensor*> need(const std::string& name) {
    const size_t i = t_.index_of(name);
    if (i == TensorList::npos) return not_found("no tensor '%s', which the config calls for", name.c_str());
    used_[i] = true;
    return &t_.all()[i];
  }

  Status vec(const std::string& name, TensorRole role, int layer, const std::vector<int64_t>& shape) {
    TS_ASSIGN_OR_RETURN(const StTensor* t, need(name));
    if ((t->dtype != StDType::kBF16 && t->dtype != StDType::kF32) || t->shape != shape)
      return unimplemented("tensor '%s' is %s; unexpected dtype or shape", shown(t->name).c_str(), t->describe().c_str());
    m_.vector_formats |= format_bit(t->dtype == StDType::kBF16 ? NumberFormat::kBF16 : NumberFormat::kF32);
    return m_.plan.add(t, role, layer, TensorPart::kValues);
  }

  Result<MatrixFormat> matrix(const std::string& base, int64_t out, int64_t in) {
    TS_ASSIGN_OR_RETURN(MatrixFormat f, describe_matrix(t_, base, &used_));
    if (!(format_bit(f.kind) & kSupportedFormats))
      return unimplemented("matrix '%s' is %s; supported: %s", base.c_str(), f.describe().c_str(), kSupportedFormatNames);
    if (f.out != out || f.in != in)
      return invalid_argument("matrix '%s' is %s; config calls for [%lld, %lld]", base.c_str(), f.describe().c_str(),
                              static_cast<long long>(out), static_cast<long long>(in));
    return f;
  }

  Status place(const MatrixFormat& f, TensorRole role, int layer) {
    m_.formats |= format_bit(f.kind);
    m_.plan.matrices.push_back(PlanMatrix{role, layer, f});
    TS_RETURN_IF_ERROR(m_.plan.add(f.values, role, layer, TensorPart::kValues));
    if (f.scales) TS_RETURN_IF_ERROR(m_.plan.add(f.scales, role, layer, TensorPart::kScales));
    if (f.global_scale) TS_RETURN_IF_ERROR(m_.plan.add(f.global_scale, role, layer, TensorPart::kGlobalScale));
    if (f.input_scale) TS_RETURN_IF_ERROR(m_.plan.add(f.input_scale, role, layer, TensorPart::kInputScale));
    return Status::ok();
  }

  Status linear(const std::string& base, TensorRole role, int layer, int64_t out, int64_t in) {
    TS_ASSIGN_OR_RETURN(MatrixFormat f, matrix(base, out, in));
    return place(f, role, layer);
  }

  const TensorList& t_;
  HfModel& m_;
  std::vector<bool> used_;
};

class Gemma4Planner {
 public:
  Gemma4Planner(const TensorList& t, HfModel* m) : t_(t), m_(*m), used_(t.all().size()) {}

  Status run() {
    const Qwen3Config& c = m_.config;
    const Gemma4Config& g = m_.gemma4;
    const int64_t d = c.hidden_size;

    TS_ASSIGN_OR_RETURN(MatrixFormat emb, matrix("model.language_model.embed_tokens", c.vocab_size, d));
    if (emb.kind != NumberFormat::kBF16 && emb.kind != NumberFormat::kF32)
      return unimplemented("embed_tokens is %s; supported: BF16, F32", emb.describe().c_str());
    TS_RETURN_IF_ERROR(place(emb, TensorRole::kEmbedding, -1));
    m_.tied_head = c.tie_word_embeddings;
    if (!m_.tied_head) {
      TS_ASSIGN_OR_RETURN(MatrixFormat hd, matrix("lm_head", c.vocab_size, d));
      TS_RETURN_IF_ERROR(place(hd, TensorRole::kHead, -1));
    }
    TS_RETURN_IF_ERROR(vec("model.language_model.norm.weight", TensorRole::kFinalNorm, -1, {d}));

    for (int64_t l = 0; l < c.num_hidden_layers; ++l) {
      const int L = static_cast<int>(l);
      const bool is_global = g.layer_is_global[static_cast<size_t>(l)];
      const int64_t hd = is_global ? g.global_head_dim : c.head_dim;
      const int64_t kvh = is_global ? g.num_global_key_value_heads : c.num_key_value_heads;
      const int64_t q_dim = c.num_attention_heads * hd;
      const int64_t kv_dim = kvh * hd;
      const std::string p = "model.language_model.layers." + std::to_string(l) + ".";

      TS_RETURN_IF_ERROR(vec(p + "input_layernorm.weight", TensorRole::kInputNorm, L, {d}));
      TS_RETURN_IF_ERROR(linear(p + "self_attn.q_proj", TensorRole::kQProj, L, q_dim, d));
      TS_RETURN_IF_ERROR(linear(p + "self_attn.k_proj", TensorRole::kKProj, L, kv_dim, d));
      if (!(is_global && g.attention_k_eq_v)) {
        TS_RETURN_IF_ERROR(linear(p + "self_attn.v_proj", TensorRole::kVProj, L, kv_dim, d));
      }
      TS_RETURN_IF_ERROR(linear(p + "self_attn.o_proj", TensorRole::kOProj, L, d, q_dim));
      TS_RETURN_IF_ERROR(vec(p + "self_attn.q_norm.weight", TensorRole::kQNorm, L, {hd}));
      TS_RETURN_IF_ERROR(vec(p + "self_attn.k_norm.weight", TensorRole::kKNorm, L, {hd}));
      TS_RETURN_IF_ERROR(vec(p + "post_attention_layernorm.weight", TensorRole::kPostNorm, L, {d}));
      TS_RETURN_IF_ERROR(vec(p + "pre_feedforward_layernorm.weight", TensorRole::kPreFfnNorm, L, {d}));
      TS_RETURN_IF_ERROR(linear(p + "mlp.gate_proj", TensorRole::kGateProj, L, c.intermediate_size, d));
      TS_RETURN_IF_ERROR(linear(p + "mlp.up_proj", TensorRole::kUpProj, L, c.intermediate_size, d));
      TS_RETURN_IF_ERROR(linear(p + "mlp.down_proj", TensorRole::kDownProj, L, d, c.intermediate_size));
      TS_RETURN_IF_ERROR(vec(p + "post_feedforward_layernorm.weight", TensorRole::kPostFfnNorm, L, {d}));
      TS_RETURN_IF_ERROR(vec(p + "layer_scalar", TensorRole::kLayerScalar, L, {1}));
    }

    // Mark vision tower and embed_vision tensors as recognized (loaded separately by Gemma 4 vision encoder).
    for (size_t i = 0; i < t_.all().size(); ++i) {
      if (used_[i]) continue;
      const std::string& n = t_.all()[i].name;
      if (n.compare(0, 19, "model.vision_tower.") == 0 || n.compare(0, 19, "model.embed_vision.") == 0) {
        used_[i] = true;
        m_.plan.skipped.push_back(&t_.all()[i]);
      }
    }
    for (size_t i = 0; i < used_.size(); ++i) {
      if (!used_[i])
        return unimplemented("unexpected tensor '%s' %s in gemma4 model", shown(t_.all()[i].name).c_str(),
                             t_.all()[i].describe().c_str());
    }
    return Status::ok();
  }

 private:
  Result<const StTensor*> need(const std::string& name) {
    const size_t i = t_.index_of(name);
    if (i == TensorList::npos) return not_found("no tensor '%s', which the config calls for", name.c_str());
    used_[i] = true;
    return &t_.all()[i];
  }

  Status vec(const std::string& name, TensorRole role, int layer, const std::vector<int64_t>& shape) {
    TS_ASSIGN_OR_RETURN(const StTensor* t, need(name));
    if ((t->dtype != StDType::kBF16 && t->dtype != StDType::kF32) || t->shape != shape)
      return unimplemented("tensor '%s' is %s; unexpected dtype or shape", shown(t->name).c_str(), t->describe().c_str());
    m_.vector_formats |= format_bit(t->dtype == StDType::kBF16 ? NumberFormat::kBF16 : NumberFormat::kF32);
    return m_.plan.add(t, role, layer, TensorPart::kValues);
  }

  Result<MatrixFormat> matrix(const std::string& base, int64_t out, int64_t in) {
    TS_ASSIGN_OR_RETURN(MatrixFormat f, describe_matrix(t_, base, &used_));
    if (!(format_bit(f.kind) & kSupportedFormats))
      return unimplemented("matrix '%s' is %s; supported: %s", base.c_str(), f.describe().c_str(), kSupportedFormatNames);
    if (f.out != out || f.in != in)
      return invalid_argument("matrix '%s' is %s; config calls for [%lld, %lld]", base.c_str(), f.describe().c_str(),
                              static_cast<long long>(out), static_cast<long long>(in));
    return f;
  }

  Status place(const MatrixFormat& f, TensorRole role, int layer) {
    m_.formats |= format_bit(f.kind);
    m_.plan.matrices.push_back(PlanMatrix{role, layer, f});
    TS_RETURN_IF_ERROR(m_.plan.add(f.values, role, layer, TensorPart::kValues));
    if (f.scales) TS_RETURN_IF_ERROR(m_.plan.add(f.scales, role, layer, TensorPart::kScales));
    if (f.global_scale) TS_RETURN_IF_ERROR(m_.plan.add(f.global_scale, role, layer, TensorPart::kGlobalScale));
    if (f.input_scale) TS_RETURN_IF_ERROR(m_.plan.add(f.input_scale, role, layer, TensorPart::kInputScale));
    return Status::ok();
  }

  Status linear(const std::string& base, TensorRole role, int layer, int64_t out, int64_t in) {
    TS_ASSIGN_OR_RETURN(MatrixFormat f, matrix(base, out, in));
    return place(f, role, layer);
  }

  const TensorList& t_;
  HfModel& m_;
  std::vector<bool> used_;
};

Status parse_qwen4_moe_config(const json::Value& root, Qwen3Config* out, Qwen35Hybrid* hyb, Qwen4MoeConfig* q4) {
  const json::Value* tc_ptr = root.find("text_config");
  const json::Value& tc = (tc_ptr && tc_ptr->is_object()) ? *tc_ptr : root;
  const std::string where = (tc_ptr && tc_ptr->is_object()) ? "config.json text_config" : "config.json";

  Qwen3Config c;
  struct {
    const char* key;
    int64_t* to;
    int64_t hi;
  } const sizes[] = {{"hidden_size", &c.hidden_size, 1 << 18},
                     {"num_hidden_layers", &c.num_hidden_layers, 1024},
                     {"num_attention_heads", &c.num_attention_heads, 4096},
                     {"num_key_value_heads", &c.num_key_value_heads, 4096},
                     {"head_dim", &c.head_dim, 1 << 14},
                     {"vocab_size", &c.vocab_size, 1 << 24},
                     {"max_position_embeddings", &c.max_position_embeddings, 1 << 24}};
  for (const auto& s : sizes) {
    *s.to = int_or(tc, s.key, 0);
    TS_RETURN_IF_ERROR(in_range(s.key, *s.to, 1, s.hi));
  }
  if (c.num_attention_heads % c.num_key_value_heads != 0)
    return invalid_argument("%s: num_attention_heads not a multiple of num_key_value_heads", where.c_str());

  const json::Value* eps = tc.find("rms_norm_eps");
  c.rms_norm_eps = (eps && eps->is_number()) ? eps->as_double() : 1e-6;
  if (const json::Value* tie = tc.find("tie_word_embeddings"); tie && tie->is_bool())
    c.tie_word_embeddings = tie->as_bool();
  else if (const json::Value* rtie = root.find("tie_word_embeddings"); rtie && rtie->is_bool())
    c.tie_word_embeddings = rtie->as_bool();
  for (const char* key : {"bos_token_id", "eos_token_id"}) {
    const json::Value* v = tc.find(key);
    if (!v || v->is_null()) continue;
    int64_t id = -1;
    if (v->is_array() && v->size() > 0) v->as_array()[0].get_int64(&id);
    else id = int_or(tc, key, -1);
    if (id >= 0) {
      TS_RETURN_IF_ERROR(token_id(where, key, id, c.vocab_size));
      (key[0] == 'b' ? c.bos_token_id : c.eos_token_id) = id;
    }
  }

  Qwen35Hybrid h;
  h.present = true;
  h.attn_output_gate = true;
  h.linear_conv_kernel_dim = int_or(tc, "linear_conv_kernel_dim", 4);
  h.linear_key_head_dim = int_or(tc, "linear_key_head_dim", 128);
  h.linear_num_key_heads = int_or(tc, "linear_num_key_heads", 16);
  h.linear_num_value_heads = int_or(tc, "linear_num_value_heads", 32);
  h.linear_value_head_dim = int_or(tc, "linear_value_head_dim", 128);
  h.mtp_num_hidden_layers = int_or(tc, "mtp_num_hidden_layers", 0);
  if (const json::Value* prf = tc.find("partial_rotary_factor"); prf && prf->is_number())
    h.partial_rotary_factor = prf->as_double();
  if (const json::Value* rp = tc.find("rope_parameters"); rp && rp->is_object()) {
    if (const json::Value* th = rp->find("rope_theta"); th && th->is_number()) c.rope_theta = th->as_double();
    if (const json::Value* prf = rp->find("partial_rotary_factor"); prf && prf->is_number())
      h.partial_rotary_factor = prf->as_double();
  }
  if (c.rope_theta <= 0) {
    if (const json::Value* th = tc.find("rope_theta"); th && th->is_number()) c.rope_theta = th->as_double();
    else c.rope_theta = 1e7;
  }
  const json::Value* types = tc.find("layer_types");
  if (!types || !types->is_array() || types->size() != static_cast<size_t>(c.num_hidden_layers))
    return invalid_argument("%s: layer_types must have %lld entries", where.c_str(),
                            static_cast<long long>(c.num_hidden_layers));
  h.layer_is_linear.reserve(types->size());
  for (const json::Value& t : types->as_array()) {
    if (!t.is_string()) return invalid_argument("%s: layer_types entry is not a string", where.c_str());
    if (t.as_string() == "linear_attention") h.layer_is_linear.push_back(true);
    else if (t.as_string() == "full_attention") h.layer_is_linear.push_back(false);
    else return unimplemented("%s: unsupported layer_type '%s'", where.c_str(), shown(t.as_string()).c_str());
  }

  Qwen4MoeConfig m;
  m.present = true;
  m.hc_count = int_or(tc, "hc_count", 4);
  m.hc_lowrank = int_or(tc, "hc_lowrank", 256);
  m.num_experts = int_or(tc, "num_experts", 256);
  m.num_experts_per_tok = int_or(tc, "num_experts_per_tok", 8);
  m.moe_intermediate_size = int_or(tc, "moe_intermediate_size", 512);
  m.shared_expert_intermediate_size = int_or(tc, "shared_expert_intermediate_size", m.moe_intermediate_size);
  c.intermediate_size = m.moe_intermediate_size;
  if (const json::Value* ntp = tc.find("norm_topk_prob"); ntp && ntp->is_bool()) m.norm_topk_prob = ntp->as_bool();
  if (const json::Value* og = tc.find("output_gate_type"); og && og->is_string()) {
    m.output_gate_sigmoid = (og->as_string() == "sigmoid");
  } else {
    m.output_gate_sigmoid = false;
  }
  if (const json::Value* ple = tc.find("ple_layer_ids"); ple && ple->is_array()) {
    for (const json::Value& v : ple->as_array()) {
      int64_t id = 0;
      if (v.get_int64(&id)) m.ple_layer_ids.push_back(id);
    }
  }
  m.ple_embed_dim = int_or(tc, "ple_embed_dim", 2048);
  m.ple_conv_kernel_size = int_or(tc, "ple_conv_kernel_size", 4);
  m.ngram_size = int_or(tc, "ngram_size", 3);
  m.heads_per_ngram = int_or(tc, "heads_per_ngram", 8);
  m.ngram_vocab_size_base = int_or(tc, "ngram_vocab_size_base", 10000000);
  m.make_ngram_vocab_size_divisible_by = int_or(tc, "make_ngram_vocab_size_divisible_by", 512);
  m.split_ngram_parts = int_or(tc, "split_ngram_parts", 128);
  m.seed = int_or(tc, "seed", 1234);
  m.indexer_n_heads = int_or(tc, "indexer_n_heads", 4);
  m.indexer_kv_heads = int_or(tc, "indexer_kv_heads", 1);
  m.indexer_head_dim = int_or(tc, "indexer_head_dim", 128);
  m.indexer_budget = int_or(tc, "indexer_budget", 2048);
  m.indexer_compress_ratio = int_or(tc, "indexer_compress_ratio", 4);

  *out = c;
  *hyb = std::move(h);
  *q4 = std::move(m);
  return Status::ok();
}

Status parse_minicpm5_moe_config(const json::Value& root, Qwen3Config* out, MiniCpm5MoeConfig* mc5) {
  const std::string where = "config.json";
  Qwen3Config c;
  struct {
    const char* key;
    int64_t* to;
    int64_t hi;
  } const sizes[] = {{"hidden_size", &c.hidden_size, 1 << 18},
                     {"num_hidden_layers", &c.num_hidden_layers, 1024},
                     {"num_attention_heads", &c.num_attention_heads, 4096},
                     {"num_key_value_heads", &c.num_key_value_heads, 4096},
                     {"head_dim", &c.head_dim, 1 << 14},
                     {"intermediate_size", &c.intermediate_size, 1 << 20},
                     {"vocab_size", &c.vocab_size, 1 << 24},
                     {"max_position_embeddings", &c.max_position_embeddings, 1 << 24}};
  for (const auto& s : sizes) {
    *s.to = int_or(root, s.key, 0);
    TS_RETURN_IF_ERROR(in_range(s.key, *s.to, 1, s.hi));
  }
  if (c.num_attention_heads % c.num_key_value_heads != 0)
    return invalid_argument("%s: num_attention_heads not a multiple of num_key_value_heads", where.c_str());

  const json::Value* eps = root.find("rms_norm_eps");
  c.rms_norm_eps = (eps && eps->is_number()) ? eps->as_double() : 1e-6;
  const json::Value* theta = root.find("rope_theta");
  c.rope_theta = (theta && theta->is_number()) ? theta->as_double() : 5e6;
  if (const json::Value* tie = root.find("tie_word_embeddings"); tie && tie->is_bool())
    c.tie_word_embeddings = tie->as_bool();
  for (const char* key : {"bos_token_id", "eos_token_id"}) {
    const json::Value* v = root.find(key);
    if (!v || v->is_null()) continue;
    int64_t id = -1;
    if (v->is_array() && v->size() > 0) v->as_array()[0].get_int64(&id);
    else id = int_or(root, key, -1);
    if (id >= 0) {
      TS_RETURN_IF_ERROR(token_id(where, key, id, c.vocab_size));
      (key[0] == 'b' ? c.bos_token_id : c.eos_token_id) = id;
    }
  }

  MiniCpm5MoeConfig m;
  m.present = true;
  const int64_t moe_intermediate_size = int_or(root, "moe_intermediate_size", 512);
  const int64_t n_routed_experts = int_or(root, "n_routed_experts", 160);
  const int64_t n_shared_experts = int_or(root, "n_shared_experts", 1);
  const int64_t num_experts_per_tok = int_or(root, "num_experts_per_tok", 16);
  const int64_t first_k_dense_replace = int_or(root, "first_k_dense_replace", 1);
  TS_RETURN_IF_ERROR(in_range("moe_intermediate_size", moe_intermediate_size, 1, 65536));
  TS_RETURN_IF_ERROR(in_range("n_routed_experts", n_routed_experts, 1, 512));
  TS_RETURN_IF_ERROR(in_range("n_shared_experts", n_shared_experts, 0, 16));
  TS_RETURN_IF_ERROR(in_range("num_experts_per_tok", num_experts_per_tok, 1, std::min<int64_t>(16, n_routed_experts)));
  TS_RETURN_IF_ERROR(in_range("first_k_dense_replace", first_k_dense_replace, 0, c.num_hidden_layers));
  m.moe_intermediate_size = static_cast<int>(moe_intermediate_size);
  m.n_routed_experts = static_cast<int>(n_routed_experts);
  m.n_shared_experts = static_cast<int>(n_shared_experts);
  m.num_experts_per_tok = static_cast<int>(num_experts_per_tok);
  m.first_k_dense_replace = static_cast<int>(first_k_dense_replace);
  if (const json::Value* rsf = root.find("routed_scaling_factor"); rsf && rsf->is_number())
    m.routed_scaling_factor = rsf->as_double();
  if (const json::Value* uga = root.find("use_gated_attention"); uga && uga->is_bool())
    m.use_gated_attention = uga->as_bool();

  *out = c;
  *mc5 = m;
  return Status::ok();
}

Status parse_nanbeige_config(const json::Value& root, Qwen3Config* out, LoopMhcConfig* loop) {
  const std::string where = "config.json";
  Qwen3Config c;
  struct {
    const char* key;
    int64_t* to;
    int64_t hi;
  } const sizes[] = {{"hidden_size", &c.hidden_size, 1 << 18},
                     {"num_hidden_layers", &c.num_hidden_layers, 1024},
                     {"num_attention_heads", &c.num_attention_heads, 4096},
                     {"num_key_value_heads", &c.num_key_value_heads, 4096},
                     {"head_dim", &c.head_dim, 1 << 14},
                     {"intermediate_size", &c.intermediate_size, 1 << 20},
                     {"vocab_size", &c.vocab_size, 1 << 24},
                     {"max_position_embeddings", &c.max_position_embeddings, 1 << 24}};
  for (const auto& s : sizes) {
    *s.to = int_or(root, s.key, 0);
    TS_RETURN_IF_ERROR(in_range(s.key, *s.to, 1, s.hi));
  }
  if (c.num_attention_heads % c.num_key_value_heads != 0)
    return invalid_argument("%s: num_attention_heads not a multiple of num_key_value_heads", where.c_str());

  const json::Value* eps = root.find("rms_norm_eps");
  c.rms_norm_eps = (eps && eps->is_number()) ? eps->as_double() : 1e-5;
  const json::Value* theta = root.find("rope_theta");
  c.rope_theta = (theta && theta->is_number()) ? theta->as_double() : 1.2e8;
  if (const json::Value* tie = root.find("tie_word_embeddings"); tie && tie->is_bool())
    c.tie_word_embeddings = tie->as_bool();
  for (const char* key : {"bos_token_id", "eos_token_id"}) {
    const json::Value* v = root.find(key);
    if (!v || v->is_null()) continue;
    int64_t id = -1;
    if (v->is_array() && v->size() > 0) v->as_array()[0].get_int64(&id);
    else id = int_or(root, key, -1);
    if (id >= 0) {
      TS_RETURN_IF_ERROR(token_id(where, key, id, c.vocab_size));
      (key[0] == 'b' ? c.bos_token_id : c.eos_token_id) = id;
    }
  }

  LoopMhcConfig lp;
  const int64_t num_loops = int_or(root, "num_loops", 2);
  TS_RETURN_IF_ERROR(in_range("num_loops", num_loops, 1, 8));
  lp.present = true;
  lp.loop_start = 0;
  lp.loop_end = c.num_hidden_layers;
  lp.loop_count = num_loops;

  *out = c;
  *loop = lp;
  return Status::ok();
}

Status parse_inkling2_config(const json::Value& root, Qwen3Config* out) {
  const json::Value* tc_ptr = root.find("text_config");
  if (!tc_ptr || !tc_ptr->is_object())
    return invalid_argument("config.json: inkling2 requires a 'text_config' object");
  const json::Value& tc = *tc_ptr;
  Qwen3Config c;
  c.hidden_size = int_or(tc, "hidden_size", 0);
  c.num_hidden_layers = int_or(tc, "num_hidden_layers", 0);
  c.num_attention_heads = int_or(tc, "num_attention_heads", 0);
  c.num_key_value_heads = int_or(tc, "num_key_value_heads", 0);
  c.head_dim = int_or(tc, "head_dim", 0);
  c.intermediate_size = int_or(tc, "intermediate_size", 0);
  c.vocab_size = int_or(tc, "vocab_size", 0);
  c.max_position_embeddings = int_or(tc, "model_max_length", 1048576);
  const json::Value* eps = tc.find("rms_norm_eps");
  c.rms_norm_eps = (eps && eps->is_number()) ? eps->as_double() : 1e-6;
  c.rope_theta = 1e6;
  c.tie_word_embeddings = false;
  c.bos_token_id = -1;
  c.eos_token_id = int_or(root, "eos_token_id", 200006);
  TS_RETURN_IF_ERROR(in_range("hidden_size", c.hidden_size, 1, 1 << 18));
  TS_RETURN_IF_ERROR(in_range("num_hidden_layers", c.num_hidden_layers, 1, 1024));
  TS_RETURN_IF_ERROR(in_range("vocab_size", c.vocab_size, 1, 1 << 24));
  *out = c;
  return Status::ok();
}

Status parse_nemochonk_config(const json::Value& root, Qwen3Config* out, NemoChonkConfig* nc) {
  const std::string where = "params.json";
  Qwen3Config c;
  struct {
    const char* key;
    int64_t* to;
    int64_t hi;
  } const sizes[] = {{"dim", &c.hidden_size, 1 << 18},
                     {"n_layers", &c.num_hidden_layers, 1024},
                     {"n_heads", &c.num_attention_heads, 4096},
                     {"n_kv_heads", &c.num_key_value_heads, 4096},
                     {"head_dim", &c.head_dim, 1 << 14},
                     {"hidden_dim", &c.intermediate_size, 1 << 20},
                     {"vocab_size", &c.vocab_size, 1 << 24},
                     {"max_position_embeddings", &c.max_position_embeddings, 1 << 24}};
  for (const auto& s : sizes) {
    *s.to = int_or(root, s.key, 0);
    TS_RETURN_IF_ERROR(in_range(s.key, *s.to, 1, s.hi));
  }
  if (c.num_attention_heads % c.num_key_value_heads != 0)
    return invalid_argument("%s: n_heads not a multiple of n_kv_heads", where.c_str());

  const json::Value* eps = root.find("norm_eps");
  if (!eps || !eps->is_number()) return invalid_argument("%s: missing norm_eps", where.c_str());
  c.rms_norm_eps = eps->as_double();
  if (!(c.rms_norm_eps > 0 && c.rms_norm_eps <= 0.01))
    return out_of_range("%s: norm_eps is %g", where.c_str(), c.rms_norm_eps);

  const json::Value* theta = root.find("rope_theta");
  c.rope_theta = (theta && theta->is_number()) ? theta->as_double() : 10000.0;
  if (!(c.rope_theta > 1 && c.rope_theta <= 1e9))
    return out_of_range("%s: rope_theta is %g", where.c_str(), c.rope_theta);

  if (const json::Value* tie = root.find("tied_embeddings"); tie && tie->is_bool())
    c.tie_word_embeddings = tie->as_bool();
  c.bos_token_id = 1;
  c.eos_token_id = 2;

  NemoChonkConfig n;
  n.present = true;

  const json::Value* hlp = root.find("hybrid_layer_pattern");
  if (!hlp || !hlp->is_string())
    return invalid_argument("%s: missing string 'hybrid_layer_pattern'", where.c_str());
  n.hybrid_layer_pattern = hlp->as_string();
  if (static_cast<int64_t>(n.hybrid_layer_pattern.size()) != c.num_hidden_layers)
    return invalid_argument("%s: hybrid_layer_pattern length %zu != n_layers %lld", where.c_str(),
                            n.hybrid_layer_pattern.size(), static_cast<long long>(c.num_hidden_layers));
  bool has_star = false;
  for (size_t i = 0; i < n.hybrid_layer_pattern.size();) {
    const char ch = n.hybrid_layer_pattern[i];
    if (ch == 'M' || ch == '*') {
      if (ch == '*') has_star = true;
      if (i + 1 < n.hybrid_layer_pattern.size() && n.hybrid_layer_pattern[i + 1] == 'E') i += 2;
      else i += 1;
    } else if (ch == '-') {
      i += 1;
    } else {
      return invalid_argument("%s: invalid hybrid_layer_pattern character '%c' at index %zu", where.c_str(), ch, i);
    }
  }

  if (const json::Value* uf = root.find("unemb_logits_in_fp32"); uf && uf->is_bool())
    n.unemb_logits_in_fp32 = uf->as_bool();
  if (const json::Value* cs = root.find("squared_relu_tanh_clamp_scale"); cs && cs->is_number()) {
    n.squared_relu_tanh_clamp_scale = cs->as_double();
    if (!(n.squared_relu_tanh_clamp_scale > 0))
      return out_of_range("%s: squared_relu_tanh_clamp_scale must be > 0", where.c_str());
  }

  // Wide residual
  const json::Value* res = root.find("residual");
  if (!res || !res->is_object()) return invalid_argument("%s: missing 'residual' object", where.c_str());
  const json::Value* wr = res->find("wide_residual");
  if (!wr || !wr->is_object()) return invalid_argument("%s: missing 'residual.wide_residual' object", where.c_str());
  n.num_residuals = int_or(*wr, "num_residuals", 3);
  TS_RETURN_IF_ERROR(in_range("residual.wide_residual.num_residuals", n.num_residuals, 1, 16));
  if (const json::Value* we = wr->find("wide_embedding"); we && we->is_bool()) n.wide_embedding = we->as_bool();
  if (n.wide_embedding)
    return unimplemented("%s: residual.wide_residual.wide_embedding=true is not supported", where.c_str());
  if (const json::Value* ret = wr->find("retention"); ret && ret->is_object()) {
    if (const json::Value* mf = ret->find("max_forget"); mf && mf->is_number()) n.max_forget = mf->as_double();
  }
  if (!(n.max_forget > 0.0 && n.max_forget <= 1.0))
    return out_of_range("%s: residual.wide_residual.retention.max_forget is %g", where.c_str(), n.max_forget);

  // MoE
  const json::Value* moe = root.find("moe");
  if (!moe || !moe->is_object()) return invalid_argument("%s: missing 'moe' object", where.c_str());
  const json::Value* efq = moe->find("experts_fake_quant");
  if (!efq || !efq->is_string() || efq->as_string() != "mxfp4")
    return unimplemented("%s: moe.experts_fake_quant must be \"mxfp4\"", where.c_str());
  n.num_experts = int_or(*moe, "num_experts", 512);
  n.num_experts_per_tok = int_or(*moe, "num_experts_per_tok", 10);
  n.expert_hidden_dim = int_or(*moe, "expert_hidden_dim", 4096);
  n.expert_latent_dim = int_or(*moe, "expert_latent_dim", 768);
  n.num_shared_experts = int_or(*moe, "num_shared_experts", 1);
  TS_RETURN_IF_ERROR(in_range("moe.num_experts", n.num_experts, 1, 2048));
  TS_RETURN_IF_ERROR(
      in_range("moe.num_experts_per_tok", n.num_experts_per_tok, 1, std::min<int64_t>(64, n.num_experts)));
  TS_RETURN_IF_ERROR(in_range("moe.expert_hidden_dim", n.expert_hidden_dim, 32, 65536));
  TS_RETURN_IF_ERROR(in_range("moe.expert_latent_dim", n.expert_latent_dim, 32, 65536));
  TS_RETURN_IF_ERROR(in_range("moe.num_shared_experts", n.num_shared_experts, 0, 16));
  if (n.expert_hidden_dim % 32 != 0 || n.expert_latent_dim % 32 != 0)
    return invalid_argument("%s: moe expert_hidden_dim and expert_latent_dim must be multiples of 32", where.c_str());
  if (const json::Value* rs = moe->find("routed_scale"); rs && rs->is_number()) n.routed_scale = rs->as_double();
  if (!(n.routed_scale > 0.0)) return out_of_range("%s: moe.routed_scale must be > 0", where.c_str());
  if (const json::Value* lrn = moe->find("expert_latent_rms_norm"); lrn && lrn->is_bool())
    n.expert_latent_rms_norm = lrn->as_bool();
  if (const json::Value* sm = moe->find("shortcut_moe_pos1"); sm && sm->is_bool()) n.shortcut_moe_pos1 = sm->as_bool();

  // GDP
  const json::Value* gdp = root.find("gdp");
  if (!gdp || !gdp->is_object()) return invalid_argument("%s: missing 'gdp' object", where.c_str());
  n.gdp_n_qk_heads = int_or(*gdp, "n_qk_heads", 24);
  n.gdp_n_v_heads = int_or(*gdp, "n_v_heads", 24);
  n.gdp_qk_head_dim = int_or(*gdp, "qk_head_dim", 128);
  n.gdp_v_head_dim = int_or(*gdp, "v_head_dim", 64);
  n.gdp_conv_kernel_size = int_or(*gdp, "conv_kernel_size", 4);
  n.gdp_num_householder = int_or(*gdp, "num_householder", 3);
  TS_RETURN_IF_ERROR(in_range("gdp.n_qk_heads", n.gdp_n_qk_heads, 1, 512));
  TS_RETURN_IF_ERROR(in_range("gdp.n_v_heads", n.gdp_n_v_heads, 1, 512));
  TS_RETURN_IF_ERROR(in_range("gdp.qk_head_dim", n.gdp_qk_head_dim, 1, 1024));
  TS_RETURN_IF_ERROR(in_range("gdp.v_head_dim", n.gdp_v_head_dim, 1, 1024));
  TS_RETURN_IF_ERROR(in_range("gdp.conv_kernel_size", n.gdp_conv_kernel_size, 1, 32));
  TS_RETURN_IF_ERROR(in_range("gdp.num_householder", n.gdp_num_householder, 1, 16));
  if (const json::Value* og = gdp->find("output_gate"); og && og->is_string() && og->as_string() != "mamba2")
    return unimplemented("%s: gdp.output_gate '%s' is not supported; supported: \"mamba2\"", where.c_str(),
                         shown(og->as_string()).c_str());

  // DSA
  const json::Value* dsa = root.find("dsa");
  if (dsa && dsa->is_object()) {
    n.dsa_topk = int_or(*dsa, "topk", 2048);
    n.dsa_n_heads = int_or(*dsa, "n_heads", 4);
    n.dsa_head_dim = int_or(*dsa, "head_dim", 128);
    TS_RETURN_IF_ERROR(in_range("dsa.topk", n.dsa_topk, 1, 1 << 20));
    TS_RETURN_IF_ERROR(in_range("dsa.n_heads", n.dsa_n_heads, 1, 128));
    TS_RETURN_IF_ERROR(in_range("dsa.head_dim", n.dsa_head_dim, 1, 1024));
    if (const json::Value* de = dsa->find("norm_eps"); de && de->is_number()) n.dsa_norm_eps = de->as_double();
    if (!(n.dsa_norm_eps > 0 && n.dsa_norm_eps <= 0.01))
      return out_of_range("%s: dsa.norm_eps is %g", where.c_str(), n.dsa_norm_eps);
    if (const json::Value* fi = dsa->find("fp8_indexer"); fi && fi->is_bool()) n.dsa_fp8_indexer = fi->as_bool();
  } else if (has_star) {
    return invalid_argument("%s: hybrid_layer_pattern contains '*' but 'dsa' object is missing", where.c_str());
  }

  // MTP (optional)
  if (const json::Value* mtp = root.find("mtp"); mtp && mtp->is_object()) {
    n.mtp_n_layers = int_or(*mtp, "n_layers", 1);
    n.mtp_depth = int_or(*mtp, "depth", 3);
    TS_RETURN_IF_ERROR(in_range("mtp.n_layers", n.mtp_n_layers, 0, 16));
    TS_RETURN_IF_ERROR(in_range("mtp.depth", n.mtp_depth, 1, 16));
    if (const json::Value* im = mtp->find("is_moe"); im && im->is_bool()) n.mtp_is_moe = im->as_bool();
    if (const json::Value* sm = mtp->find("shortcut_moe"); sm && sm->is_bool()) n.mtp_shortcut_moe = sm->as_bool();
  } else {
    n.mtp_n_layers = 0;
  }

  // Vision encoder (optional)
  if (const json::Value* ve = root.find("vision_encoder"); ve && ve->is_object()) {
    n.vision_image_token_id = int_or(*ve, "image_token_id", 10);
    n.vision_image_break_token_id = int_or(*ve, "image_break_token_id", 12);
    n.vision_image_end_token_id = int_or(*ve, "image_end_token_id", 13);
    n.vision_hidden_size = int_or(*ve, "hidden_size", 2048);
    n.vision_intermediate_size = int_or(*ve, "intermediate_size", 6144);
    n.vision_num_layers = int_or(*ve, "num_hidden_layers", 30);
    n.vision_num_heads = int_or(*ve, "num_attention_heads", 16);
    n.vision_patch_size = int_or(*ve, "patch_size", 14);
    n.vision_image_size = int_or(*ve, "image_size", 1540);
    n.vision_spatial_merge_size = int_or(*ve, "spatial_merge_size", 2);
    TS_RETURN_IF_ERROR(in_range("vision_encoder.hidden_size", n.vision_hidden_size, 1, 16384));
    TS_RETURN_IF_ERROR(in_range("vision_encoder.intermediate_size", n.vision_intermediate_size, 1, 65536));
    TS_RETURN_IF_ERROR(in_range("vision_encoder.num_hidden_layers", n.vision_num_layers, 1, 256));
    TS_RETURN_IF_ERROR(in_range("vision_encoder.num_attention_heads", n.vision_num_heads, 1, 256));
    TS_RETURN_IF_ERROR(in_range("vision_encoder.patch_size", n.vision_patch_size, 1, 64));
    TS_RETURN_IF_ERROR(in_range("vision_encoder.image_size", n.vision_image_size, 1, 16384));
    TS_RETURN_IF_ERROR(in_range("vision_encoder.spatial_merge_size", n.vision_spatial_merge_size, 1, 16));
    if (const json::Value* vt = ve->find("rope_theta"); vt && vt->is_number()) n.vision_rope_theta = vt->as_double();
    if (!(n.vision_rope_theta > 1 && n.vision_rope_theta <= 1e9))
      return out_of_range("%s: vision_encoder.rope_theta is %g", where.c_str(), n.vision_rope_theta);
  }

  *out = c;
  *nc = std::move(n);
  return Status::ok();
}

class NemoChonkPlanner {
 public:
  NemoChonkPlanner(const TensorList& t, HfModel* m) : t_(t), m_(*m), used_(t.all().size()) {}

  Status run() {
    const Qwen3Config& c = m_.config;
    const NemoChonkConfig& n = m_.nemochonk;
    const int64_t d = c.hidden_size;
    const int64_t q_dim = c.num_attention_heads * c.head_dim;
    const int64_t kv_dim = c.num_key_value_heads * c.head_dim;
    const int64_t ffn_dim = c.intermediate_size;
    const int64_t n_res = n.num_residuals;
    const int64_t gdp_q = n.gdp_n_qk_heads * n.gdp_qk_head_dim;
    const int64_t gdp_k = n.gdp_n_qk_heads * n.gdp_num_householder * n.gdp_qk_head_dim;
    const int64_t gdp_v = n.gdp_n_v_heads * n.gdp_num_householder * n.gdp_v_head_dim;
    const int64_t gdp_o = n.gdp_n_v_heads * n.gdp_v_head_dim;
    const int64_t gdp_beta = n.gdp_n_v_heads * n.gdp_num_householder;
    const int64_t gdp_conv = n.gdp_conv_kernel_size;
    const int64_t dsa_q = n.dsa_n_heads * n.dsa_head_dim;
    const int64_t dsa_k = n.dsa_head_dim;
    const int64_t exp_h = n.expert_hidden_dim;
    const int64_t exp_lat = n.expert_latent_dim;

    // Place embedding, final norm, and output head into TensorPlan.
    TS_ASSIGN_OR_RETURN(MatrixFormat emb, matrix("tok_embeddings", c.vocab_size, d));
    if (emb.kind != NumberFormat::kBF16 && emb.kind != NumberFormat::kF32 && emb.kind != NumberFormat::kQ8_0)
      return unimplemented("tok_embeddings is %s; supported: BF16, F32, Q8_0", emb.describe().c_str());
    TS_RETURN_IF_ERROR(place(emb, TensorRole::kEmbedding, -1));
    TS_RETURN_IF_ERROR(vec("norm.weight", TensorRole::kFinalNorm, -1, {d}));
    m_.tied_head = c.tie_word_embeddings;
    if (!m_.tied_head) {
      TS_ASSIGN_OR_RETURN(MatrixFormat hd, matrix("output", c.vocab_size, d));
      if (hd.kind != NumberFormat::kBF16 && hd.kind != NumberFormat::kF32 && hd.kind != NumberFormat::kFP8 &&
          hd.kind != NumberFormat::kQ8_0)
        return unimplemented("output is %s; supported: BF16, F32, FP8, Q8_0", hd.describe().c_str());
      TS_RETURN_IF_ERROR(place(hd, TensorRole::kHead, -1));
    }

    // Wide residual readout.
    TS_RETURN_IF_ERROR(skip_bf16_or_f32("wide_residual_readout.read_logit", {n_res}));

    auto skip_wide_conn = [&](const std::string& pfx) -> Status {
      TS_RETURN_IF_ERROR(skip_bf16_or_f32(pfx + ".reader.read_logit", {n_res}));
      TS_RETURN_IF_ERROR(skip_bf16_or_f32(pfx + ".writer.write_logit", {n_res}));
      return skip_bf16_or_f32(pfx + ".writer.discount.retention_logit", {n_res});
    };

    auto skip_gdp_attn = [&](const std::string& p) -> Status {
      TS_RETURN_IF_ERROR(skip_bf16_or_f32(p + "attention_norm.weight", {d}));
      TS_RETURN_IF_ERROR(skip_linear(p + "attention.wq", gdp_q, d));
      TS_RETURN_IF_ERROR(skip_linear(p + "attention.wk", gdp_k, d));
      TS_RETURN_IF_ERROR(skip_linear(p + "attention.wv", gdp_v, d));
      TS_RETURN_IF_ERROR(skip_linear(p + "attention.wo_gate", gdp_o, d));
      TS_RETURN_IF_ERROR(skip_linear(p + "attention.wo", d, gdp_o));
      TS_RETURN_IF_ERROR(skip_linear(p + "attention.w_decay", n.gdp_n_v_heads, d));
      TS_RETURN_IF_ERROR(skip_linear(p + "attention.w_beta", gdp_beta, d));
      TS_RETURN_IF_ERROR(skip_bf16_or_f32(p + "attention.q_conv1d.weight", {gdp_q, gdp_conv}));
      TS_RETURN_IF_ERROR(skip_bf16_or_f32(p + "attention.k_conv1d.weight", {gdp_k, gdp_conv}));
      TS_RETURN_IF_ERROR(skip_bf16_or_f32(p + "attention.v_conv1d.weight", {gdp_v, gdp_conv}));
      TS_RETURN_IF_ERROR(skip_bf16_or_f32(p + "attention.decay.A_log", {n.gdp_n_v_heads}));
      TS_RETURN_IF_ERROR(skip_bf16_or_f32(p + "attention.decay.dt_bias", {n.gdp_n_v_heads}));
      return skip_bf16_or_f32(p + "attention.o_norm.weight", {gdp_o});
    };

    auto skip_mqa_dsa_attn = [&](const std::string& p) -> Status {
      TS_RETURN_IF_ERROR(skip_bf16_or_f32(p + "attention_norm.weight", {d}));
      TS_RETURN_IF_ERROR(skip_linear(p + "attention.wq", q_dim, d));
      TS_RETURN_IF_ERROR(skip_linear(p + "attention.wk", kv_dim, d));
      TS_RETURN_IF_ERROR(skip_linear(p + "attention.wv", kv_dim, d));
      TS_RETURN_IF_ERROR(skip_linear(p + "attention.wo", d, q_dim));
      TS_RETURN_IF_ERROR(skip_bf16_or_f32(p + "attention.indexer.q_input_norm.weight", {d}));
      TS_RETURN_IF_ERROR(skip_bf16_or_f32(p + "attention.indexer.q_input_norm.bias", {d}));
      TS_RETURN_IF_ERROR(skip_bf16_or_f32(p + "attention.indexer.k_norm.weight", {dsa_k}));
      TS_RETURN_IF_ERROR(skip_bf16_or_f32(p + "attention.indexer.k_norm.bias", {dsa_k}));
      TS_RETURN_IF_ERROR(skip_linear(p + "attention.indexer.wq_b", dsa_q, d));
      TS_RETURN_IF_ERROR(skip_linear(p + "attention.indexer.wk", dsa_k, d));
      return skip_linear(p + "attention.indexer.weights_proj", n.dsa_n_heads, d);
    };

    auto skip_moe = [&](const std::string& p, bool wide_residual) -> Status {
      TS_RETURN_IF_ERROR(skip_bf16_or_f32(p + "ffn_norm.weight", {d}));
      TS_RETURN_IF_ERROR(skip_bf16_or_f32(p + "shortcut_moe_pre_norm.weight", {d}));
      if (wide_residual) TS_RETURN_IF_ERROR(skip_bf16_or_f32(p + "shortcut_moe_reader.read_logit", {n_res}));
      TS_RETURN_IF_ERROR(skip_linear(p + "gate", n.num_experts, d));
      TS_RETURN_IF_ERROR(skip_bf16_or_f32(p + "router_biases", {n.num_experts}));
      TS_RETURN_IF_ERROR(skip_linear(p + "routed_expert_down_proj", exp_lat, d));
      if (n.expert_latent_rms_norm) TS_RETURN_IF_ERROR(skip_bf16_or_f32(p + "routed_expert_norm.weight", {exp_lat}));
      TS_RETURN_IF_ERROR(skip_linear(p + "routed_expert_up_proj", d, exp_lat));
      if (n.num_shared_experts > 0) {
        const int64_t sh = exp_h * n.num_shared_experts;
        TS_RETURN_IF_ERROR(skip_linear(p + "shared_experts.w1", sh, d));
        TS_RETURN_IF_ERROR(skip_linear(p + "shared_experts.w2", d, sh));
      }
      if (t_.find(p + "experts.w1.weight") != nullptr) {
        TS_RETURN_IF_ERROR(skip_mxfp4_stacked(p + "experts.w1", n.num_experts, exp_h, exp_lat));
        TS_RETURN_IF_ERROR(skip_mxfp4_stacked(p + "experts.w2", n.num_experts, exp_lat, exp_h));
      } else {
        for (int64_t e = 0; e < n.num_experts; ++e) {
          const std::string ep = p + "experts." + std::to_string(e) + ".";
          TS_RETURN_IF_ERROR(skip_mxfp4(ep + "w1", exp_h, exp_lat));
          TS_RETURN_IF_ERROR(skip_mxfp4(ep + "w2", exp_lat, exp_h));
        }
      }
      return Status::ok();
    };

    // Main layers driven by hybrid_layer_pattern.
    const std::string& pat = n.hybrid_layer_pattern;
    for (size_t i = 0; i < pat.size();) {
      const std::string p = "layers." + std::to_string(i) + ".";
      const char ch = pat[i];
      if (ch == 'M') {
        TS_RETURN_IF_ERROR(skip_wide_conn(p + "attention_connection"));
        TS_RETURN_IF_ERROR(skip_gdp_attn(p));
        if (i + 1 < pat.size() && pat[i + 1] == 'E') {
          TS_RETURN_IF_ERROR(skip_wide_conn(p + "ffn_connection"));
          TS_RETURN_IF_ERROR(skip_moe(p, true));
          i += 2;
        } else {
          i += 1;
        }
      } else if (ch == '-') {
        TS_RETURN_IF_ERROR(skip_wide_conn(p + "ffn_connection"));
        TS_RETURN_IF_ERROR(skip_bf16_or_f32(p + "ffn_norm.weight", {d}));
        TS_RETURN_IF_ERROR(skip_linear(p + "ffn.ffn.w1", ffn_dim, d));
        TS_RETURN_IF_ERROR(skip_linear(p + "ffn.ffn.w2", d, ffn_dim));
        i += 1;
      } else if (ch == '*') {
        TS_RETURN_IF_ERROR(skip_wide_conn(p + "attention_connection"));
        TS_RETURN_IF_ERROR(skip_mqa_dsa_attn(p));
        if (i + 1 < pat.size() && pat[i + 1] == 'E') {
          TS_RETURN_IF_ERROR(skip_wide_conn(p + "ffn_connection"));
          TS_RETURN_IF_ERROR(skip_moe(p, true));
          i += 2;
        } else {
          i += 1;
        }
      } else {
        return invalid_argument("invalid hybrid_layer_pattern character '%c' at index %zu", ch, i);
      }
    }

    // Optional MTP layers.
    if (n.mtp_n_layers >= 1 && t_.find("mtp_linear.weight") != nullptr) {
      m_.nemochonk.has_mtp = true;
      TS_RETURN_IF_ERROR(skip_bf16_or_f32("mtp_norm_e.weight", {d}));
      TS_RETURN_IF_ERROR(skip_bf16_or_f32("mtp_norm_h.weight", {d}));
      TS_RETURN_IF_ERROR(skip_linear("mtp_linear", d, 2 * d));
      TS_RETURN_IF_ERROR(skip_bf16_or_f32("mtp_norm.weight", {d}));
      for (int64_t ml = 0; ml < n.mtp_n_layers; ++ml) {
        const std::string mp = "mtp_layers." + std::to_string(ml) + ".";
        TS_RETURN_IF_ERROR(skip_mqa_dsa_attn(mp));
        if (n.mtp_is_moe) TS_RETURN_IF_ERROR(skip_moe(mp, false));
      }
    }

    // Optional vision encoder tensors.
    if (t_.find("vision_encoder.patch_conv.weight") != nullptr) {
      m_.nemochonk.has_vision = true;
      const int64_t vd = n.vision_hidden_size;
      const int64_t vi = n.vision_intermediate_size;
      const int64_t vp = n.vision_patch_size;
      const int64_t vm = n.vision_spatial_merge_size;
      TS_RETURN_IF_ERROR(skip_bf16_or_f32("vision_encoder.patch_conv.weight", {vd, 3, vp, vp}));
      TS_RETURN_IF_ERROR(skip_bf16_or_f32("vision_encoder.ln_pre.weight", {vd}));
      for (int64_t vl = 0; vl < n.vision_num_layers; ++vl) {
        const std::string vpfx = "vision_encoder.transformer.layers." + std::to_string(vl) + ".";
        TS_RETURN_IF_ERROR(skip_bf16_or_f32(vpfx + "attention_norm.weight", {vd}));
        TS_RETURN_IF_ERROR(skip_vision_linear(vpfx + "attention.wq", vd, vd));
        TS_RETURN_IF_ERROR(skip_vision_linear(vpfx + "attention.wk", vd, vd));
        TS_RETURN_IF_ERROR(skip_vision_linear(vpfx + "attention.wv", vd, vd));
        TS_RETURN_IF_ERROR(skip_vision_linear(vpfx + "attention.wo", vd, vd));
        TS_RETURN_IF_ERROR(skip_bf16_or_f32(vpfx + "ffn_norm.weight", {vd}));
        TS_RETURN_IF_ERROR(skip_vision_linear(vpfx + "feed_forward.w1", vi, vd));
        TS_RETURN_IF_ERROR(skip_vision_linear(vpfx + "feed_forward.w2", vd, vi));
        TS_RETURN_IF_ERROR(skip_vision_linear(vpfx + "feed_forward.w3", vi, vd));
      }
      TS_RETURN_IF_ERROR(skip_bf16_or_f32("pre_mm_projector_norm.weight", {vd}));
      TS_RETURN_IF_ERROR(skip_vision_linear("patch_merger.merging_layer", vd, vd * vm * vm));
      TS_RETURN_IF_ERROR(skip_vision_linear("vision_language_adapter.w_in", d, vd));
      TS_RETURN_IF_ERROR(skip_vision_linear("vision_language_adapter.w_out", d, d));
    }

    // Reject any unrecognized leftover tensor.
    for (size_t i = 0; i < used_.size(); ++i) {
      if (!used_[i])
        return unimplemented("unexpected tensor '%s' %s in nemochonk_moe model", shown(t_.all()[i].name).c_str(),
                             t_.all()[i].describe().c_str());
    }
    return Status::ok();
  }

 private:
  Result<const StTensor*> need(const std::string& name) {
    const size_t i = t_.index_of(name);
    if (i == TensorList::npos) return not_found("no tensor '%s', which the config calls for", name.c_str());
    used_[i] = true;
    return &t_.all()[i];
  }

  Status vec(const std::string& name, TensorRole role, int layer, const std::vector<int64_t>& shape) {
    TS_ASSIGN_OR_RETURN(const StTensor* t, need(name));
    if ((t->dtype != StDType::kBF16 && t->dtype != StDType::kF32) || t->shape != shape)
      return unimplemented("tensor '%s' is %s; unexpected dtype or shape", shown(t->name).c_str(), t->describe().c_str());
    m_.vector_formats |= format_bit(t->dtype == StDType::kBF16 ? NumberFormat::kBF16 : NumberFormat::kF32);
    return m_.plan.add(t, role, layer, TensorPart::kValues);
  }

  Result<MatrixFormat> matrix(const std::string& base, int64_t out, int64_t in) {
    TS_ASSIGN_OR_RETURN(MatrixFormat f, describe_matrix(t_, base, &used_));
    if (!(format_bit(f.kind) & kSupportedFormats))
      return unimplemented("matrix '%s' is %s; supported: %s", base.c_str(), f.describe().c_str(), kSupportedFormatNames);
    if (f.out != out || f.in != in)
      return invalid_argument("matrix '%s' is %s; config calls for [%lld, %lld]", base.c_str(), f.describe().c_str(),
                              static_cast<long long>(out), static_cast<long long>(in));
    return f;
  }

  Status place(const MatrixFormat& f, TensorRole role, int layer) {
    m_.formats |= format_bit(f.kind);
    m_.plan.matrices.push_back(PlanMatrix{role, layer, f});
    TS_RETURN_IF_ERROR(m_.plan.add(f.values, role, layer, TensorPart::kValues));
    if (f.scales) TS_RETURN_IF_ERROR(m_.plan.add(f.scales, role, layer, TensorPart::kScales));
    if (f.global_scale) TS_RETURN_IF_ERROR(m_.plan.add(f.global_scale, role, layer, TensorPart::kGlobalScale));
    if (f.input_scale) TS_RETURN_IF_ERROR(m_.plan.add(f.input_scale, role, layer, TensorPart::kInputScale));
    return Status::ok();
  }

  Status skip_bf16_or_f32(const std::string& name, const std::vector<int64_t>& shape) {
    TS_ASSIGN_OR_RETURN(const StTensor* t, need(name));
    if ((t->dtype != StDType::kBF16 && t->dtype != StDType::kF32) || t->shape != shape)
      return invalid_argument("tensor '%s' is %s; unexpected dtype or shape", shown(t->name).c_str(),
                              t->describe().c_str());
    m_.vector_formats |= format_bit(t->dtype == StDType::kBF16 ? NumberFormat::kBF16 : NumberFormat::kF32);
    m_.plan.skipped.push_back(t);
    return Status::ok();
  }

  Status skip_linear(const std::string& base, int64_t out, int64_t in) {
    TS_ASSIGN_OR_RETURN(const StTensor* w, need(base + ".weight"));
    if (w->dtype == StDType::kU8) {
      if ((out % 16) != 0 || (in % 64) != 0)
        return invalid_argument("tensor '%s': NVFP4 shape [%lld, %lld] requires out%%16==0 and in%%64==0",
                                shown(w->name).c_str(), static_cast<long long>(out), static_cast<long long>(in));
      if (w->shape != std::vector<int64_t>{out, in / 2})
        return invalid_argument("tensor '%s' is %s; expected NVFP4 U8[%lld, %lld]", shown(w->name).c_str(),
                                w->describe().c_str(), static_cast<long long>(out), static_cast<long long>(in / 2));
      TS_ASSIGN_OR_RETURN(const StTensor* sc, need(base + ".weight_scale"));
      if (sc->dtype != StDType::kF8E4M3 || sc->shape != std::vector<int64_t>{out, in / 16})
        return invalid_argument("tensor '%s' is %s; expected F8_E4M3[%lld, %lld]", shown(sc->name).c_str(),
                                sc->describe().c_str(), static_cast<long long>(out), static_cast<long long>(in / 16));
      TS_ASSIGN_OR_RETURN(const StTensor* gs, need(base + ".weight_scale_2"));
      const bool gs_scalar = gs->shape.empty() || gs->shape == std::vector<int64_t>{1};
      if (gs->dtype != StDType::kF32 || !gs_scalar)
        return invalid_argument("tensor '%s' is %s; expected F32[] or F32[1]", shown(gs->name).c_str(),
                                gs->describe().c_str());
      m_.formats |= format_bit(NumberFormat::kNVFP4);
      m_.plan.skipped.push_back(w);
      m_.plan.skipped.push_back(sc);
      m_.plan.skipped.push_back(gs);
      if (t_.find(base + ".input_scale") != nullptr) {
        TS_ASSIGN_OR_RETURN(const StTensor* isc, need(base + ".input_scale"));
        const bool isc_scalar = isc->shape.empty() || isc->shape == std::vector<int64_t>{1};
        if (isc->dtype != StDType::kF32 || !isc_scalar)
          return invalid_argument("tensor '%s' is %s; expected F32[] or F32[1]", shown(isc->name).c_str(),
                                  isc->describe().c_str());
        m_.plan.skipped.push_back(isc);
      }
      return Status::ok();
    }
    if (w->dtype == StDType::kF8E4M3) {
      if (w->shape != std::vector<int64_t>{out, in})
        return invalid_argument("tensor '%s' is %s; expected F8_E4M3[%lld, %lld]", shown(w->name).c_str(),
                                w->describe().c_str(), static_cast<long long>(out), static_cast<long long>(in));
      TS_ASSIGN_OR_RETURN(const StTensor* sc, need(base + ".weight_scale"));
      const bool row_sc = sc->shape == std::vector<int64_t>{out} || sc->shape == std::vector<int64_t>{out, 1};
      if ((sc->dtype != StDType::kF32 && sc->dtype != StDType::kBF16) || (!sc->shape.empty() && !row_sc))
        return invalid_argument("tensor '%s' is %s; expected F32/BF16 [%lld] or scalar", shown(sc->name).c_str(),
                                sc->describe().c_str(), static_cast<long long>(out));
      m_.formats |= format_bit(NumberFormat::kFP8);
      m_.plan.skipped.push_back(w);
      m_.plan.skipped.push_back(sc);
      return Status::ok();
    }
    if ((w->dtype != StDType::kBF16 && w->dtype != StDType::kF32) || w->shape != std::vector<int64_t>{out, in})
      return invalid_argument("tensor '%s' is %s; unexpected dtype or shape", shown(w->name).c_str(),
                              w->describe().c_str());
    m_.formats |= format_bit(w->dtype == StDType::kBF16 ? NumberFormat::kBF16 : NumberFormat::kF32);
    m_.plan.skipped.push_back(w);
    const std::string qs = base + ".qscale_weight";
    if (t_.find(qs) != nullptr) {
      if (in % 32 != 0)
        return invalid_argument("tensor '%s': input width %lld is not a multiple of 32", qs.c_str(),
                                static_cast<long long>(in));
      TS_RETURN_IF_ERROR(skip_bf16_or_f32(qs, {out, in / 32}));
    }
    return Status::ok();
  }

  Status skip_vision_linear(const std::string& base, int64_t out, int64_t in) {
    TS_ASSIGN_OR_RETURN(const StTensor* w, need(base + ".weight"));
    if (w->dtype == StDType::kU8 && (in % 32) == 0 && w->shape == std::vector<int64_t>{out, in / 32, 34}) {
      m_.formats |= format_bit(NumberFormat::kQ8_0);
      m_.plan.skipped.push_back(w);
      return Status::ok();
    }
    if ((w->dtype != StDType::kBF16 && w->dtype != StDType::kF32) || w->shape != std::vector<int64_t>{out, in})
      return invalid_argument("tensor '%s' is %s; expected BF16/F32[%lld, %lld] or Q8_0 U8[%lld, %lld, 34]",
                              shown(w->name).c_str(), w->describe().c_str(), static_cast<long long>(out),
                              static_cast<long long>(in), static_cast<long long>(out), static_cast<long long>(in / 32));
    m_.formats |= format_bit(w->dtype == StDType::kBF16 ? NumberFormat::kBF16 : NumberFormat::kF32);
    m_.plan.skipped.push_back(w);
    return Status::ok();
  }

  Status skip_mxfp4_stacked(const std::string& base, int64_t experts, int64_t out, int64_t in) {
    TS_ASSIGN_OR_RETURN(const StTensor* w, need(base + ".weight"));
    if (w->dtype != StDType::kU8 || w->shape != std::vector<int64_t>{experts, out, in / 2})
      return invalid_argument("tensor '%s' is %s; expected U8[%lld, %lld, %lld]", shown(w->name).c_str(),
                              w->describe().c_str(), static_cast<long long>(experts), static_cast<long long>(out),
                              static_cast<long long>(in / 2));
    TS_ASSIGN_OR_RETURN(const StTensor* s, need(base + ".weight_scale"));
    if (s->dtype != StDType::kU8 || s->shape != std::vector<int64_t>{experts, out, in / 32})
      return invalid_argument("tensor '%s' is %s; expected U8[%lld, %lld, %lld]", shown(s->name).c_str(),
                              s->describe().c_str(), static_cast<long long>(experts), static_cast<long long>(out),
                              static_cast<long long>(in / 32));
    m_.formats |= format_bit(NumberFormat::kNVFP4);
    m_.plan.skipped.push_back(w);
    m_.plan.skipped.push_back(s);
    return Status::ok();
  }

  Status skip_mxfp4(const std::string& base, int64_t out, int64_t in) {
    TS_ASSIGN_OR_RETURN(const StTensor* w, need(base + ".weight"));
    if (w->dtype != StDType::kU8 || w->shape != std::vector<int64_t>{out, in / 2})
      return invalid_argument("tensor '%s' is %s; expected U8[%lld, %lld]", shown(w->name).c_str(),
                              w->describe().c_str(), static_cast<long long>(out), static_cast<long long>(in / 2));
    TS_ASSIGN_OR_RETURN(const StTensor* s, need(base + ".weight_scale"));
    if (s->dtype != StDType::kU8 || s->shape != std::vector<int64_t>{out, in / 32})
      return invalid_argument("tensor '%s' is %s; expected U8[%lld, %lld]", shown(s->name).c_str(),
                              s->describe().c_str(), static_cast<long long>(out), static_cast<long long>(in / 32));
    m_.formats |= format_bit(NumberFormat::kNVFP4);
    m_.plan.skipped.push_back(w);
    m_.plan.skipped.push_back(s);
    return Status::ok();
  }

  const TensorList& t_;
  HfModel& m_;
  std::vector<bool> used_;
};

bool same_model(const Qwen3Config& a, const Qwen3Config& b) {
  return a.hidden_size == b.hidden_size && a.num_hidden_layers == b.num_hidden_layers &&
         a.num_attention_heads == b.num_attention_heads && a.num_key_value_heads == b.num_key_value_heads &&
         a.head_dim == b.head_dim && a.intermediate_size == b.intermediate_size && a.vocab_size == b.vocab_size &&
         a.max_position_embeddings == b.max_position_embeddings && a.rms_norm_eps == b.rms_norm_eps &&
         a.rope_theta == b.rope_theta && a.tie_word_embeddings == b.tie_word_embeddings &&
         a.bos_token_id == b.bos_token_id && a.eos_token_id == b.eos_token_id;
}

// Known models. A format is tested when the accuracy runs (prefill and decode against the reference) and the serving runs of the model
// have passed with it on a device; docs/MODELS.md says which.
constexpr uint32_t kBf16Nvfp4 = format_bit(NumberFormat::kBF16) | format_bit(NumberFormat::kNVFP4);
constexpr HfTestedRun k8bRuns[] = {{kBf16Nvfp4, Nvfp4Layout::kModelOpt, "gfx1201"},
                                  {kBf16Nvfp4, Nvfp4Layout::kModelOpt, "gfx1151"},
                                  {kBf16Nvfp4, Nvfp4Layout::kModelOpt, "sm_120"},
                                  {kBf16Nvfp4, Nvfp4Layout::kCompressedTensors, "gfx1201"},
                                  {kBf16Nvfp4, Nvfp4Layout::kCompressedTensors, "gfx1151"}};
constexpr uint32_t kBf16Nvfp4Fp8 = format_bit(NumberFormat::kBF16) | format_bit(NumberFormat::kNVFP4) |
                                   format_bit(NumberFormat::kFP8) | format_bit(NumberFormat::kQ8_0) |
                                   format_bit(NumberFormat::kOctane);
constexpr HfProfile kProfiles[] = {
    {"qwen3-8b", {4096, 36, 32, 8, 128, 12288, 151936, 40960, 1e-6, 1e6, false, 151643, 151645}, format_bit(NumberFormat::kBF16) | format_bit(NumberFormat::kOctane), k8bRuns, sizeof(k8bRuns) / sizeof(k8bRuns[0])},
    {"qwen3-0.6b", {1024, 28, 16, 8, 128, 3072, 151936, 40960, 1e-6, 1e6, true, 151643, 151645}, format_bit(NumberFormat::kBF16) | format_bit(NumberFormat::kOctane)},
    {"qwen3.8-27b", {5120, 64, 24, 4, 256, 17408, 248320, 262144, 1e-6, 1e7, false, 248044, 248044}, kBf16Nvfp4Fp8},
    {"qwen4-35b-a3b", {2048, 40, 16, 2, 256, 512, 248320, 1048576, 1e-6, 1e7, false, 248044, 248044}, kBf16Nvfp4Fp8 | format_bit(NumberFormat::kF32)},
    {"minicpm5-15b-a2.5b", {2048, 28, 32, 2, 128, 8192, 130560, 524288, 1e-6, 5e6, false, 0, 1}, kBf16Nvfp4Fp8 | format_bit(NumberFormat::kF32) | format_bit(NumberFormat::kQ8_0)},
    {"nemochonk-nano-95b", {3072, 72, 16, 1, 256, 12288, 262144, 1048576, 1e-5, 10000.0, false, 1, 2}, kBf16Nvfp4Fp8 | format_bit(NumberFormat::kF32)},
    {"nanbeige4.3-3b", {3072, 22, 48, 8, 128, 10752, 166144, 524288, 1e-5, 1.2e8, false, 166100, 166101}, kBf16Nvfp4Fp8 | format_bit(NumberFormat::kF32)},
    {"gemma-4-31b-it", {5376, 60, 32, 16, 256, 21504, 262144, 262144, 1e-6, 1e4, true, 2, 1}, kBf16Nvfp4},
    {"sensenova-loop-9b", {4096, 32, 16, 4, 256, 12288, 248320, 524288, 1e-6, 1e7, false, -1, 248044}, kBf16Nvfp4Fp8 | format_bit(NumberFormat::kF32)},
    {"inkling-2-mini", {2304, 24, 24, 8, 128, 1152, 201024, 1048576, 1e-6, 1e6, false, -1, 200006}, kBf16Nvfp4Fp8 | format_bit(NumberFormat::kF32)},
};

}  // namespace

HfProfileList builtin_profiles() { return {kProfiles, sizeof(kProfiles) / sizeof(kProfiles[0])}; }

Result<MatrixFormat> describe_matrix(const TensorList& tensors, const std::string& base, std::vector<bool>* used) {
  MatrixFormat f;
  f.values = tensors.find(base + ".weight");
  f.scales = tensors.find(base + ".weight_scale");
  f.global_scale = tensors.find(base + ".weight_scale_2");
  f.input_scale = tensors.find(base + ".input_scale");
  const StTensor* packed = tensors.find(base + ".weight_packed");
  const StTensor* octane = tensors.find(base + ".octane");
  const StTensor* octane_meta = tensors.find(base + ".octane_meta");

  if (octane || octane_meta) {
    if (!octane || !octane_meta || f.values || packed)
      return unimplemented("matrix '%s': incomplete or conflicting Octane tensors", shown(base).c_str());
    if (octane->dtype != StDType::kU8 || octane->shape.size() != 3 ||
        octane->shape[0] <= 0 || octane->shape[1] <= 0 || octane->shape[2] <= 0 || (octane->shape[2] % 8) != 0)
      return unimplemented("matrix '%s': invalid Octane bitstream %s", shown(base).c_str(), octane->describe().c_str());
    if (octane_meta->dtype != StDType::kU8 || octane_meta->shape != std::vector<int64_t>{1, 32})
      return unimplemented("matrix '%s': invalid Octane metadata %s", shown(base).c_str(), octane_meta->describe().c_str());
    f.kind = NumberFormat::kOctane;
    f.out = octane->shape[0] * 16;
    f.in = octane->shape[1] * 16;
    f.values = octane;
    f.scales = octane_meta;
    if (used) {
      (*used)[tensors.index_of(octane->name)] = true;
      (*used)[tensors.index_of(octane_meta->name)] = true;
    }
    return f;
  }

  // Every tensor whose name starts with "base.", for the messages. The KV scales belong to the cache, not the matrix.
  auto found = [&] {
    std::string s;
    size_t n = 0;
    const std::string prefix = base + ".";
    const auto& all = tensors.all();
    auto it = std::lower_bound(all.begin(), all.end(), prefix,
                               [](const StTensor& t, const std::string& p) { return t.name < p; });
    for (; it != all.end() && it->name.compare(0, prefix.size(), prefix) == 0; ++it) {
      if (n++ < 8) s += (s.empty() ? "" : ", ") + shown(it->name.substr(prefix.size())) + " " + it->describe();
    }
    if (n > 8) s += ", ...";
    return s.empty() ? std::string("nothing") : s;
  };
  auto refuse = [&](const char* why) {
    return unimplemented("matrix '%s': %s: found %s; supported: weight BF16 or F32 alone; NVFP4 = weight U8[out, in/2], "
                         "weight_scale F8_E4M3[out, in/16], weight_scale_2 F32[], input_scale F32[]; or weight_packed, weight_scale, "
                         "weight_global_scale F32[1], input_global_scale F32[1]",
                         shown(base).c_str(), why, found().c_str());
  };
  if (packed) {
    if (f.values || f.global_scale || f.input_scale) return refuse("tensors of two layouts");
    f.values = packed;
    f.global_scale = tensors.find(base + ".weight_global_scale");
    f.input_scale = tensors.find(base + ".input_global_scale");
    if (packed->dtype != StDType::kU8) return refuse("a packed weight that is not U8");
  }
  if (!f.values) return not_found("no tensor '%s.weight', which the config calls for (found %s)", shown(base).c_str(),
                                  found().c_str());
  const std::vector<int64_t>& s = f.values->shape;
  if (s.size() == 3 && f.values->dtype == StDType::kU8 && s[0] > 0 && s[1] > 0 && s[2] == 34 && !f.scales &&
      !f.global_scale && !f.input_scale) {
    f.kind = NumberFormat::kQ8_0;
    f.out = s[0];
    f.in = s[1] * 32;
    f.group = 32;
    if (used) (*used)[tensors.index_of(f.values->name)] = true;
    return f;
  }
  if (s.size() != 2 || s[0] <= 0 || s[1] <= 0) return refuse("the weight is not a matrix");
  f.out = s[0];
  f.in = s[1];
  switch (f.values->dtype) {
    case StDType::kBF16:
    case StDType::kF32:
    case StDType::kF16:
      f.kind = f.values->dtype == StDType::kBF16  ? NumberFormat::kBF16
               : f.values->dtype == StDType::kF32 ? NumberFormat::kF32
                                                  : NumberFormat::kF16;
      if (f.scales || f.global_scale || f.input_scale) return refuse("a plain weight with scales");
      break;
    case StDType::kU8: {
      f.kind = NumberFormat::kNVFP4;
      if (!f.scales || !f.global_scale || !f.input_scale) return refuse("a U8 weight without all NVFP4 companions");
      if (f.in > INT64_MAX / 2) return refuse("the weight is too wide");
      f.in *= 2;
      f.group = 16;
      if (f.in % 16 != 0) return refuse("the NVFP4 input width is not a multiple of 16");
      if (f.scales->dtype != StDType::kF8E4M3 || f.scales->shape != std::vector<int64_t>{f.out, f.in / 16})
        return refuse("the NVFP4 scales do not fit the weight");
      f.layout = packed ? Nvfp4Layout::kCompressedTensors : Nvfp4Layout::kModelOpt;
      TS_RETURN_IF_ERROR(positive_scalar(*f.global_scale, packed != nullptr));
      TS_RETURN_IF_ERROR(positive_scalar(*f.input_scale, packed != nullptr));
      if (const float s = f.nvfp4_scale(); packed && (!std::isfinite(s) || s < 0x1p-126f))
        return invalid_argument("tensor '%s': 1 / %g is not a normal FP32 number", shown(f.global_scale->name).c_str(), 1.0 / static_cast<double>(s));
      break;
    }
    case StDType::kF8E4M3: {
      f.kind = NumberFormat::kFP8;
      if (!f.scales || f.global_scale) return refuse("an FP8 weight needs exactly one scale tensor");
      const auto& ss = f.scales->shape;
      const bool row = ss == std::vector<int64_t>{f.out} || ss == std::vector<int64_t>{f.out, 1};
      if ((f.scales->dtype != StDType::kF32 && f.scales->dtype != StDType::kBF16) || (!ss.empty() && !row))
        return refuse("the FP8 scale does not fit the weight");
      f.scale_per_row = row;
      if (f.input_scale) TS_RETURN_IF_ERROR(positive_scalar(*f.input_scale));
      break;
    }
    default: return refuse("an unknown number format");
  }
  if (used)
    for (const StTensor* t : {f.values, f.scales, f.global_scale, f.input_scale})
      if (t) (*used)[tensors.index_of(t->name)] = true;
  return f;
}

Status check_tested_on(const HfModel& m, const std::string& arch, bool allow_untested) {
  if (m.tested_archs.empty() || allow_untested) return Status::ok();
  std::string on;
  for (const std::string& a : m.tested_archs) {
    if (a == arch) return Status::ok();
    on += (on.empty() ? "" : ", ") + a;
  }
  return unimplemented("%s with these number formats is tested on %s, not on %s; allow_untested loads it anyway", m.profile->name, on.c_str(), arch.c_str());
}

Result<HfModel> detect_hf_model(std::string_view config, std::string_view quant, std::string_view generation,
                                const TensorList& tensors, const DetectOptions& options) {
  TS_ASSIGN_OR_RETURN(json::Value cfg, parse_config(config, "config.json"));
  TS_ASSIGN_OR_RETURN(std::string family, detect_family(cfg));
  HfModel m;
  m.family = family;
  if (family == "qwen3_5" || family == "sensenova_loop") {
    TS_RETURN_IF_ERROR(parse_qwen35_config(cfg, &m.config, &m.hybrid));
    if (family == "sensenova_loop") {
      if (const json::Value* ls = cfg.find("loop_settings"); ls && ls->is_object()) {
        m.loop.present = true;
        m.loop.loop_start = int_or(*ls, "start", 0);
        m.loop.loop_end = int_or(*ls, "end", m.config.num_hidden_layers);
        m.loop.loop_count = int_or(*ls, "eval_count", 2);
      }
      if (const json::Value* mc = cfg.find("mhc"); mc && mc->is_object()) {
        m.loop.mhc_present = true;
        m.loop.mhc_start = int_or(*mc, "start", m.loop.loop_start);
        m.loop.mhc_end = int_or(*mc, "end", m.loop.loop_end);
        m.loop.mhc_streams = int_or(*mc, "streams", 2);
        m.loop.mhc_iterations = int_or(*mc, "iterations", 20);
        if (const json::Value* ps = mc->find("pre_scale"); ps && ps->is_number())
          m.loop.mhc_pre_scale = ps->as_double();
      }
    }
    TS_ASSIGN_OR_RETURN(m.quant, read_quant_configs(cfg, quant));
    TS_ASSIGN_OR_RETURN(m.generation, parse_generation(generation, m.config.vocab_size));
    TS_RETURN_IF_ERROR(Qwen35Planner(tensors, &m).run());
  } else if (family == "gemma4") {
    TS_RETURN_IF_ERROR(parse_gemma4_config(cfg, &m.config, &m.gemma4));
    TS_ASSIGN_OR_RETURN(m.quant, read_quant_configs(cfg, quant));
    TS_ASSIGN_OR_RETURN(m.generation, parse_generation(generation, m.config.vocab_size));
    TS_RETURN_IF_ERROR(Gemma4Planner(tensors, &m).run());
  } else if (family == "qwen4_moe") {
    TS_RETURN_IF_ERROR(parse_qwen4_moe_config(cfg, &m.config, &m.hybrid, &m.qwen4_moe));
    TS_ASSIGN_OR_RETURN(m.generation, parse_generation(generation, m.config.vocab_size));
    for (const StTensor& t : tensors.all()) {
      m.plan.skipped.push_back(&t);
      m.plan.total_bytes += t.nbytes;
      if (t.dtype == StDType::kBF16) m.formats |= format_bit(NumberFormat::kBF16);
      else if (t.dtype == StDType::kF32) m.vector_formats |= format_bit(NumberFormat::kF32);
      else if (t.dtype == StDType::kI8) m.formats |= format_bit(NumberFormat::kQ8_0);
      else if (t.dtype == StDType::kU8) {
        const bool is_oct = (t.name.size() >= 7 && t.name.compare(t.name.size() - 7, 7, ".octane") == 0) ||
                            (t.name.size() >= 12 && t.name.compare(t.name.size() - 12, 12, ".octane_meta") == 0);
        m.formats |= format_bit(is_oct ? NumberFormat::kOctane : NumberFormat::kNVFP4);
      } else if (t.dtype == StDType::kF8E4M3) m.formats |= format_bit(NumberFormat::kFP8);
    }
    m.hybrid.has_mtp = (tensors.find("mtp.fc_embedding.weight") != nullptr &&
                        tensors.find("mtp.layers.0.self_attn.q_proj.weight") != nullptr);
  } else if (family == "minicpm5_moe") {
    TS_RETURN_IF_ERROR(parse_minicpm5_moe_config(cfg, &m.config, &m.minicpm5_moe));
    TS_ASSIGN_OR_RETURN(m.generation, parse_generation(generation, m.config.vocab_size));
    for (const StTensor& t : tensors.all()) {
      m.plan.skipped.push_back(&t);
      m.plan.total_bytes += t.nbytes;
      if (t.dtype == StDType::kBF16) m.formats |= format_bit(NumberFormat::kBF16);
      else if (t.dtype == StDType::kF32) m.vector_formats |= format_bit(NumberFormat::kF32);
      else if (t.dtype == StDType::kI8) m.formats |= format_bit(NumberFormat::kQ8_0);
      else if (t.dtype == StDType::kU8) {
        const bool is_oct = (t.name.size() >= 7 && t.name.compare(t.name.size() - 7, 7, ".octane") == 0) ||
                            (t.name.size() >= 12 && t.name.compare(t.name.size() - 12, 12, ".octane_meta") == 0);
        m.formats |= format_bit(is_oct ? NumberFormat::kOctane : NumberFormat::kNVFP4);
      } else if (t.dtype == StDType::kF8E4M3) m.formats |= format_bit(NumberFormat::kFP8);
    }
    m.minicpm5_moe.has_dspark = (tensors.find("dspark.fc.weight") != nullptr ||
                                 tensors.find("dspark.fc.weight_scale") != nullptr);
  } else if (family == "nemochonk_moe") {
    TS_RETURN_IF_ERROR(parse_nemochonk_config(cfg, &m.config, &m.nemochonk));
    TS_ASSIGN_OR_RETURN(m.generation, parse_generation(generation, m.config.vocab_size));
    TS_RETURN_IF_ERROR(NemoChonkPlanner(tensors, &m).run());
  } else if (family == "nanbeige") {
    TS_RETURN_IF_ERROR(parse_nanbeige_config(cfg, &m.config, &m.loop));
    m.tied_head = m.config.tie_word_embeddings;
    TS_ASSIGN_OR_RETURN(m.generation, parse_generation(generation, m.config.vocab_size));
    for (const StTensor& t : tensors.all()) {
      m.plan.skipped.push_back(&t);
      m.plan.total_bytes += t.nbytes;
      if (t.dtype == StDType::kBF16) m.formats |= format_bit(NumberFormat::kBF16);
      else if (t.dtype == StDType::kF32) m.vector_formats |= format_bit(NumberFormat::kF32);
      else if (t.dtype == StDType::kI8) m.formats |= format_bit(NumberFormat::kQ8_0);
      else if (t.dtype == StDType::kU8) {
        const bool is_q6 = t.name.size() >= 10 && t.name.compare(t.name.size() - 10, 10, ".weight_q6") == 0;
        m.formats |= format_bit(is_q6 ? NumberFormat::kQ8_0 : NumberFormat::kNVFP4);
      } else if (t.dtype == StDType::kF8E4M3) m.formats |= format_bit(NumberFormat::kFP8);
    }
  } else if (family == "inkling2") {
    TS_RETURN_IF_ERROR(parse_inkling2_config(cfg, &m.config));
    TS_ASSIGN_OR_RETURN(m.generation, parse_generation(generation, m.config.vocab_size));
    for (const StTensor& t : tensors.all()) {
      m.plan.skipped.push_back(&t);
      m.plan.total_bytes += t.nbytes;
      if (t.dtype == StDType::kBF16) m.formats |= format_bit(NumberFormat::kBF16);
      else if (t.dtype == StDType::kF32) m.vector_formats |= format_bit(NumberFormat::kF32);
      else if (t.dtype == StDType::kI8) m.formats |= format_bit(NumberFormat::kQ8_0);
      else if (t.dtype == StDType::kU8 || t.dtype == StDType::kF8E4M3) m.formats |= format_bit(NumberFormat::kNVFP4);
    }
  } else {
    TS_ASSIGN_OR_RETURN(m.config, parse_qwen3_config(cfg));
    TS_ASSIGN_OR_RETURN(m.quant, read_quant_configs(cfg, quant));
    TS_ASSIGN_OR_RETURN(m.generation, parse_generation(generation, m.config.vocab_size));
    TS_RETURN_IF_ERROR(Qwen3Planner(tensors, &m).run());
  }

  for (size_t i = 0; i < options.profiles.size; ++i)
    if (same_model(options.profiles.data[i].config, m.config)) m.profile = &options.profiles.data[i];
  const uint32_t stored = m.formats | m.vector_formats;
  m.tested = m.profile && (stored & ~m.profile->tested_formats) == 0;
  for (size_t i = 0; m.profile && !m.tested && i < m.profile->num_runs; ++i) {
    const HfTestedRun& r = m.profile->runs[i];
    if ((stored & ~r.formats) != 0 || r.layout != m.quant.layout) continue;
    m.tested_archs.push_back(r.arch);
  }
  if (!m.tested_archs.empty()) m.tested = true;
  if (!m.tested && !options.allow_untested) {
    std::string formats, known;
    for (NumberFormat f : {NumberFormat::kBF16, NumberFormat::kF32, NumberFormat::kNVFP4})
      if (stored & format_bit(f)) formats += (formats.empty() ? "" : ", ") + std::string(number_format_name(f));
    if (m.quant.present) formats += std::string(" (") + nvfp4_layout_name(m.quant.layout) + " layout)";
    for (size_t i = 0; i < options.profiles.size; ++i)
      if (options.profiles.data[i].tested_formats) known += (known.empty() ? "" : ", ") + std::string(options.profiles.data[i].name);
    return unimplemented("a %s model with %lld layers of width %lld in %s: %s%s, and it is not tested with these number "
                         "formats; tested models: %s; allow_untested loads it anyway",
                         m.family.c_str(), static_cast<long long>(m.config.num_hidden_layers),
                         static_cast<long long>(m.config.hidden_size), formats.c_str(),
                         m.profile ? "the config is that of " : "no known model has this config",
                         m.profile ? m.profile->name : "", known.empty() ? "none" : known.c_str());
  }
  return m;
}

Result<HfModel> detect_hf_model(const ModelSource& source, const DetectOptions& options) {
  auto r = detect_hf_model(source.config_text(), source.quant_text(), source.generation_text(), source.tensors(), options);
  if (!r.is_ok()) return r.status().with_context("model folder " + source.dir());
  return r;
}

}  // namespace weights
}  // namespace ts
