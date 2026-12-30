#include "server/openai.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>

#include "core/log.h"

namespace ts {
namespace server {

ApiError bad_request(std::string message, std::string param, std::string code) {
  ApiError e;
  e.http_status = 400;
  e.message = std::move(message);
  e.param = std::move(param);
  e.code = std::move(code);
  return e;
}

json::Value error_json(const ApiError& error) {
  json::Value inner = json::Value::object();
  inner.set("message", error.message);
  inner.set("type", error.type);
  inner.set("param", error.param.empty() ? json::Value() : json::Value(error.param));
  inner.set("code", error.code.empty() ? json::Value() : json::Value(error.code));
  json::Value out = json::Value::object();
  out.set("error", std::move(inner));
  return out;
}

bool valid_function_name(const std::string& name) {
  if (name.empty() || name.size() > 64) return false;
  for (char c : name) {
    const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
    if (!ok) return false;
  }
  return true;
}

namespace {

// Typed access to the members of one JSON object, recording the first error.
class Fields {
 public:
  Fields(const json::Value& obj, std::string prefix, ApiError* error)
      : obj_(obj), prefix_(std::move(prefix)), error_(error) {}

  std::string path(const std::string& key) const { return prefix_.empty() ? key : prefix_ + "." + key; }

  // The member, or nullptr when it is absent or null.
  const json::Value* get(const char* key) const {
    const json::Value* v = obj_.find(key);
    return (v && !v->is_null()) ? v : nullptr;
  }

  bool fail(const std::string& key, const std::string& message) {
    *error_ = bad_request(message, path(key));
    return false;
  }

  bool type_error(const char* key, const char* expected) {
    return fail(key, "'" + path(key) + "' must be " + expected);
  }

  bool string(const char* key, std::string* out, bool required = false) {
    const json::Value* v = get(key);
    if (!v) return required ? fail(key, "'" + path(key) + "' is required") : true;
    if (!v->is_string()) return type_error(key, "a string");
    *out = v->as_string();
    return true;
  }

  bool boolean(const char* key, bool* out) {
    const json::Value* v = get(key);
    if (!v) return true;
    if (!v->is_bool()) return type_error(key, "a boolean");
    *out = v->as_bool();
    return true;
  }

  // A number in [lo, hi] (lo excluded when lo_open). Returns true when absent.
  bool number(const char* key, float* out, double lo, double hi, bool lo_open = false, bool* given = nullptr) {
    const json::Value* v = get(key);
    if (!v) return true;
    if (!v->is_number()) return type_error(key, "a number");
    const double d = v->as_double();
    // The open bound is checked on the float too: a tiny positive double (1e-46) rounds to 0.0f.
    if (!std::isfinite(d) || d > hi || d < lo || (lo_open && (d == lo || static_cast<float>(d) == lo))) {
      char buf[160];
      std::snprintf(buf, sizeof(buf), "'%s' must be in %s%g, %g], got %g", path(key).c_str(), lo_open ? "(" : "[", lo,
                    hi, d);
      return fail(key, buf);
    }
    *out = static_cast<float>(d);
    if (given) *given = true;
    return true;
  }

  bool integer(const char* key, int64_t* out, int64_t lo, int64_t hi, bool* given = nullptr) {
    const json::Value* v = get(key);
    if (!v) return true;
    int64_t i = 0;
    if (!v->get_int64(&i)) {
      // Accept integral doubles such as 5.0 (some clients send them).
      if (v->is_number() && std::isfinite(v->as_double()) && v->as_double() == std::floor(v->as_double()) &&
          std::fabs(v->as_double()) < 9.0e15) {
        i = static_cast<int64_t>(v->as_double());
      } else {
        return type_error(key, "an integer");
      }
    }
    if (i < lo || i > hi) {
      return fail(key, "'" + path(key) + "' must be in [" + std::to_string(lo) + ", " + std::to_string(hi) +
                           "], got " + std::to_string(i));
    }
    *out = i;
    if (given) *given = true;
    return true;
  }

 private:
  const json::Value& obj_;
  std::string prefix_;
  ApiError* error_;
};

std::string index_path(const std::string& base, size_t i) { return base + "[" + std::to_string(i) + "]"; }

// The sampling fields both endpoints share.
bool parse_sampling(const json::Value& body, const MappingLimits& limits, bool chat, SamplingFields* out,
                    ApiError* error) {
  Fields f(body, "", error);
  engine::SamplingParams& p = out->params;
  if (!f.number("temperature", &p.temperature, 0.0, 2.0, /*lo_open=*/false, &out->temperature_given)) return false;
  if (!f.number("top_p", &p.top_p, 0.0, 1.0, /*lo_open=*/true, &out->top_p_given)) return false;
  int64_t top_k = 0;
  if (!f.integer("top_k", &top_k, -1, 1 << 30, &out->top_k_given)) return false;
  if (out->top_k_given) p.top_k = top_k < 0 ? 0 : static_cast<int>(top_k);  // -1 = off (common extension)
  if (!f.number("min_p", &p.min_p, 0.0, 1.0, /*lo_open=*/false, &out->min_p_given)) return false;
  if (!f.number("presence_penalty", &p.presence_penalty, -2.0, 2.0, /*lo_open=*/false, &out->presence_given)) return false;
  if (!f.number("frequency_penalty", &p.frequency_penalty, -2.0, 2.0, /*lo_open=*/false, &out->frequency_given)) return false;
  if (!f.number("repetition_penalty", &p.repetition_penalty, 0.0, 10.0, /*lo_open=*/true, &out->repetition_given)) return false;
  if (!f.boolean("ignore_eos", &p.ignore_eos)) return false;
  if (f.get("speculative")) {  // speculative decoding on / off for this request (absent: the server's default)
    bool on = false;
    if (!f.boolean("speculative", &on)) return false;
    p.speculative = on ? 1 : 0;
  }

  if (const json::Value* seed = f.get("seed")) {
    int64_t s = 0;
    uint64_t u = 0;
    if (seed->get_int64(&s)) {
      p.seed = static_cast<uint64_t>(s);
    } else if (seed->get_uint64(&u)) {
      p.seed = u;
    } else {
      return f.type_error("seed", "an integer");
    }
    p.has_seed = true;
  }

  // max_completion_tokens (current name) wins over max_tokens (deprecated for chat).
  int64_t max_tokens = 0;
  bool given = false;
  if (chat && !f.integer("max_completion_tokens", &max_tokens, 1, 1 << 30, &given)) return false;
  if (!given && !f.integer("max_tokens", &max_tokens, chat ? 1 : 0, 1 << 30, &given)) return false;
  if (given) {
    p.max_tokens = static_cast<int>(max_tokens);
    out->max_tokens_given = true;
  }

  if (const json::Value* stop = f.get("stop")) {
    std::vector<std::string> stops;
    if (stop->is_string()) {
      stops.push_back(stop->as_string());
    } else if (stop->is_array()) {
      for (const json::Value& s : stop->as_array()) {
        if (!s.is_string()) return f.type_error("stop", "a string or an array of strings");
        stops.push_back(s.as_string());
      }
    } else {
      return f.type_error("stop", "a string or an array of strings");
    }
    if (stops.size() > limits.max_stop)
      return f.fail("stop", "at most " + std::to_string(limits.max_stop) + " stop sequences are allowed");
    for (const std::string& s : stops) {
      if (s.empty()) return f.fail("stop", "stop sequences must not be empty");
      if (s.size() > limits.max_stop_bytes)
        return f.fail("stop", "stop sequences must be at most " + std::to_string(limits.max_stop_bytes) + " bytes");
    }
    out->stop = std::move(stops);
  }

  if (const json::Value* bias = f.get("logit_bias")) {
    if (!bias->is_object()) return f.type_error("logit_bias", "an object mapping token ids to numbers");
    for (const json::Member& m : bias->as_object()) {
      int64_t id = -1;
      bool digits = !m.key.empty() && m.key.size() <= 10 && m.key.find_first_not_of("0123456789") == std::string::npos;
      if (digits) id = std::stoll(m.key);
      // Ten digits can exceed TokenId (int32) when the vocabulary size is unknown (vocab_size 0).
      if (!digits || id > INT32_MAX || (limits.vocab_size > 0 && id >= limits.vocab_size))
        return f.fail("logit_bias", "logit_bias key '" + m.key + "' is not a valid token id");
      if (!m.value.is_number() || !std::isfinite(m.value.as_double()) || m.value.as_double() < -100 ||
          m.value.as_double() > 100)
        return f.fail("logit_bias", "logit_bias values must be numbers in [-100, 100]");
      p.logit_bias.emplace_back(static_cast<engine::TokenId>(id), static_cast<float>(m.value.as_double()));
    }
  }

  int64_t n = 1;
  if (!f.integer("n", &n, 1, 1 << 20)) return false;
  if (n != 1) return f.fail("n", "only n=1 is supported");
  return true;
}

bool parse_stream_fields(const json::Value& body, bool* stream, bool* include_usage, ApiError* error) {
  Fields f(body, "", error);
  if (!f.boolean("stream", stream)) return false;
  if (const json::Value* so = f.get("stream_options")) {
    if (!so->is_object()) return f.type_error("stream_options", "an object");
    if (!*stream) return f.fail("stream_options", "stream_options is only allowed when stream is true");
    Fields sf(*so, "stream_options", error);
    if (!sf.boolean("include_usage", include_usage)) return false;
  }
  return true;
}

bool parse_text_parts(const json::Value& content, const std::string& param, std::string* out, ApiError* error) {
  // Text-only content: a string or an array of {"type":"text","text":...} parts (concatenated).
  if (content.is_string()) {
    *out = content.as_string();
    return true;
  }
  if (!content.is_array()) {
    *error = bad_request("'" + param + "' must be a string or an array of content parts", param);
    return false;
  }
  for (size_t i = 0; i < content.size(); ++i) {
    const json::Value& part = content.as_array()[i];
    const std::string pp = index_path(param, i);
    const json::Value* type = part.find("type");
    const json::Value* text = part.find("text");
    if (!part.is_object() || !type || !type->is_string() || type->as_string() != "text" || !text || !text->is_string()) {
      *error = bad_request("'" + pp + "' must be a text part ({\"type\": \"text\", \"text\": ...})", pp);
      return false;
    }
    *out += text->as_string();
  }
  return true;
}

bool parse_message(const json::Value& m, size_t index, const MappingLimits& limits, ChatRequest* req,
                   ApiError* error) {
  const std::string mp = index_path("messages", index);
  if (!m.is_object()) {
    *error = bad_request("'" + mp + "' must be an object", mp);
    return false;
  }
  Fields f(m, mp, error);
  std::string role;
  if (!f.string("role", &role, /*required=*/true)) return false;
  text::Message msg;
  if (role == "system" || role == "developer") {
    msg.role = text::Role::kSystem;
  } else if (role == "user") {
    msg.role = text::Role::kUser;
  } else if (role == "assistant") {
    msg.role = text::Role::kAssistant;
  } else if (role == "tool") {
    msg.role = text::Role::kTool;
  } else {
    return f.fail("role", "unsupported role '" + role + "' (expected system, developer, user, assistant or tool)");
  }
  if (!f.string("name", &msg.name)) return false;

  const json::Value* content = f.get("content");
  const std::string cp = mp + ".content";
  if (!content) {
    if (msg.role != text::Role::kAssistant) return f.fail("content", "'" + cp + "' is required");
    msg.has_content = false;
  } else if (content->is_string()) {
    msg.content = content->as_string();
  } else if (content->is_array()) {
    if (msg.role != text::Role::kUser) {
      // Only user messages may carry images; other roles get their text parts joined.
      if (!parse_text_parts(*content, cp, &msg.content, error)) return false;
    } else {
      msg.content_is_parts = true;
      for (size_t i = 0; i < content->size(); ++i) {
        const json::Value& part = content->as_array()[i];
        const std::string pp = index_path(cp, i);
        if (!part.is_object()) {
          *error = bad_request("'" + pp + "' must be an object", pp);
          return false;
        }
        Fields pf(part, pp, error);
        std::string type;
        if (!pf.string("type", &type, true)) return false;
        text::ContentPart out;
        if (type == "text") {
          out.type = text::ContentPart::Type::kText;
          if (!pf.string("text", &out.text, true)) return false;
        } else if (type == "image_url") {
          const json::Value* iu = pf.get("image_url");
          std::string url;
          if (iu && iu->is_string()) {
            url = iu->as_string();
          } else if (iu && iu->is_object()) {
            Fields uf(*iu, pp + ".image_url", error);
            if (!uf.string("url", &url, true)) return false;
            std::string detail;
            if (!uf.string("detail", &detail)) return false;
            if (!detail.empty() && detail != "auto" && detail != "low" && detail != "high")
              return uf.fail("detail", "'detail' must be auto, low or high");
          } else {
            return pf.fail("image_url", "'" + pp + ".image_url' must be an object with a url");
          }
          if (req->images.size() >= limits.max_images)
            return pf.fail("image_url", "at most " + std::to_string(limits.max_images) + " images per request");
          out.type = text::ContentPart::Type::kImage;
          out.image_index = static_cast<int>(req->images.size());
          req->images.push_back(ImageRef{url, pp + ".image_url", false, 1.0, 16});
        } else if (type == "video_frames") {
          const json::Value* arr = pf.get("frames");
          if (!arr) arr = pf.get("video_frames");
          if (!arr || !arr->is_array() || arr->as_array().empty())
            return pf.fail("frames", "'" + pp + ".frames' must be a non-empty array of frame image URLs");
          for (size_t fi = 0; fi < arr->as_array().size(); ++fi) {
            const json::Value& item = arr->as_array()[fi];
            std::string url;
            if (item.is_string()) {
              url = item.as_string();
            } else if (item.is_object()) {
              Fields uf(item, index_path(pp + ".frames", fi), error);
              if (!uf.string("url", &url, true)) return false;
            } else {
              return pf.fail("frames", "each frame must be a URL string or {\"url\": ...}");
            }
            if (req->images.size() >= limits.max_images)
              return pf.fail("frames", "at most " + std::to_string(limits.max_images) + " images/frames per request");
            text::ContentPart fp;
            fp.type = text::ContentPart::Type::kImage;
            fp.image_index = static_cast<int>(req->images.size());
            req->images.push_back(ImageRef{url, index_path(pp + ".frames", fi), false, 1.0, 16});
            msg.parts.push_back(std::move(fp));
          }
          continue;
        } else if (type == "video_url") {
          const json::Value* vu = pf.get("video_url");
          std::string url;
          double fps = 1.0;
          int max_frames = 16;
          if (vu && vu->is_string()) {
            url = vu->as_string();
          } else if (vu && vu->is_object()) {
            Fields uf(*vu, pp + ".video_url", error);
            if (!uf.string("url", &url, true)) return false;
            if (const json::Value* fv = uf.get("fps"); fv && fv->is_number()) fps = fv->as_double();
            if (const json::Value* mf = uf.get("max_frames"); mf && mf->is_number())
              max_frames = static_cast<int>(mf->as_double());
          } else {
            return pf.fail("video_url", "'" + pp + ".video_url' must be an object with a url");
          }
          if (req->images.size() >= limits.max_images)
            return pf.fail("video_url", "at most " + std::to_string(limits.max_images) + " media items per request");
          out.type = text::ContentPart::Type::kImage;
          out.image_index = static_cast<int>(req->images.size());
          req->images.push_back(ImageRef{url, pp + ".video_url", true, fps, max_frames});
        } else {
          return pf.fail("type", "unsupported content part type '" + type + "' (expected text, image_url, video_frames, or video_url)");
        }
        msg.parts.push_back(std::move(out));
      }
    }
  } else {
    return f.type_error("content", "a string, an array of content parts, or null");
  }

  if (msg.role == text::Role::kAssistant) {
    if (!f.string("reasoning_content", &msg.reasoning_content)) return false;
    // `reasoning` is an alias (OpenRouter's name). reasoning_content wins when both are set. A
    // non-string `reasoning` is ignored: it was ignored before, so it must not start to fail.
    const json::Value* alias = f.get("reasoning");
    if (alias && alias->is_string() && !alias->as_string().empty()) {
      if (msg.reasoning_content.empty()) {
        msg.reasoning_content = alias->as_string();
      } else if (msg.reasoning_content != alias->as_string()) {
        TS_LOG_REQUEST("openai: %s has reasoning_content and a different reasoning; using reasoning_content", mp.c_str());
      }
    }
    if (const json::Value* calls = f.get("tool_calls")) {
      if (!calls->is_array()) return f.type_error("tool_calls", "an array");
      for (size_t i = 0; i < calls->size(); ++i) {
        const json::Value& c = calls->as_array()[i];
        const std::string tp = index_path(mp + ".tool_calls", i);
        if (!c.is_object()) {
          *error = bad_request("'" + tp + "' must be an object", tp);
          return false;
        }
        Fields cf(c, tp, error);
        text::ToolCall call;
        if (!cf.string("id", &call.id)) return false;
        std::string type = "function";
        if (!cf.string("type", &type)) return false;
        if (type != "function") return cf.fail("type", "only function tool calls are supported");
        const json::Value* fn = cf.get("function");
        if (!fn || !fn->is_object()) return cf.fail("function", "'" + tp + ".function' is required");
        Fields ff(*fn, tp + ".function", error);
        if (!ff.string("name", &call.name, true)) return false;
        const json::Value* args = ff.get("arguments");
        if (!args) {
          call.arguments_json = "{}";
        } else if (args->is_object()) {
          call.arguments_json = json::serialize(*args);
          call.arguments_object = true;
        } else if (args->is_string()) {
          // On the wire the arguments are a JSON object encoded as a string.
          auto parsed = json::parse(args->as_string());
          if (!parsed.is_ok() || !parsed->is_object())
            return ff.fail("arguments", "'" + tp + ".function.arguments' must be a JSON object (as a string)");
          call.arguments_json = args->as_string();
        } else {
          return ff.type_error("arguments", "a JSON object encoded as a string");
        }
        msg.tool_calls.push_back(std::move(call));
      }
    }
  }
  if (msg.role == text::Role::kTool) {
    if (!f.string("tool_call_id", &msg.tool_call_id, /*required=*/true)) return false;
  }
  req->messages.push_back(std::move(msg));
  return true;
}

bool parse_tools(const json::Value& body, const MappingLimits& limits, ChatRequest* req, ApiError* error) {
  Fields f(body, "", error);
  if (const json::Value* tools = f.get("tools")) {
    if (!tools->is_array()) return f.type_error("tools", "an array");
    if (tools->size() > limits.max_tools)
      return f.fail("tools", "at most " + std::to_string(limits.max_tools) + " tools are allowed");
    for (size_t i = 0; i < tools->size(); ++i) {
      const json::Value& t = tools->as_array()[i];
      const std::string tp = index_path("tools", i);
      if (!t.is_object()) {
        *error = bad_request("'" + tp + "' must be an object", tp);
        return false;
      }
      Fields tf(t, tp, error);
      std::string type;
      if (!tf.string("type", &type, true)) return false;
      if (type != "function") return tf.fail("type", "only function tools are supported");
      const json::Value* fn = tf.get("function");
      if (!fn || !fn->is_object()) return tf.fail("function", "'" + tp + ".function' is required");
      Fields ff(*fn, tp + ".function", error);
      text::ToolDef def;
      if (!ff.string("name", &def.name, true)) return false;
      if (!valid_function_name(def.name))
        return ff.fail("name", "function names must be 1 to 64 characters of a-z, A-Z, 0-9, '_' or '-'");
      for (const text::ToolDef& other : req->tools)
        if (other.name == def.name) return ff.fail("name", "duplicate function name '" + def.name + "'");
      if (!ff.string("description", &def.description)) return false;
      if (const json::Value* params = ff.get("parameters")) {
        if (!params->is_object()) return ff.type_error("parameters", "a JSON schema object");
        def.parameters_json = json::serialize(*params);
      }
      bool strict = false;
      if (!ff.boolean("strict", &strict)) return false;
      req->tools.push_back(std::move(def));
    }
  }

  if (const json::Value* choice = f.get("tool_choice")) {
    if (choice->is_string()) {
      const std::string& c = choice->as_string();
      if (c == "none") {
        req->tools_disabled = true;
      } else if (c == "auto") {
        // default
      } else if (c == "required") {
        if (req->tools.empty()) return f.fail("tool_choice", "tool_choice 'required' needs tools");
        req->constraint.kind = engine::ConstraintSpec::Kind::kToolCall;
      } else {
        return f.fail("tool_choice", "tool_choice must be none, auto, required or a function object");
      }
    } else if (choice->is_object()) {
      Fields cf(*choice, "tool_choice", error);
      std::string type;
      if (!cf.string("type", &type, true)) return false;
      if (type != "function") return cf.fail("type", "only function tool choices are supported");
      const json::Value* fn = cf.get("function");
      if (!fn || !fn->is_object()) return cf.fail("function", "'tool_choice.function' is required");
      Fields ff(*fn, "tool_choice.function", error);
      std::string name;
      if (!ff.string("name", &name, true)) return false;
      bool found = false;
      for (const text::ToolDef& t : req->tools) found = found || t.name == name;
      if (!found) return ff.fail("name", "tool_choice names a function that is not in tools: '" + name + "'");
      req->constraint.kind = engine::ConstraintSpec::Kind::kToolCall;
      req->constraint.tool_name = name;
    } else {
      return f.type_error("tool_choice", "a string or an object");
    }
  }
  bool parallel = true;
  if (!f.boolean("parallel_tool_calls", &parallel)) return false;
  if (req->constraint.kind == engine::ConstraintSpec::Kind::kToolCall) {
    // The engine constrains a forced call's arguments to the tool's schema. A named function is called
    // once (otherwise the model may repeat the forced call until max_tokens); "required" follows
    // parallel_tool_calls.
    req->constraint.parallel_tool_calls = parallel && req->constraint.tool_name.empty();
    for (const text::ToolDef& t : req->tools) req->constraint.tools.push_back({t.name, t.parameters_json});
  }
  return true;
}

bool parse_response_format(const json::Value& body, ChatRequest* req, ApiError* error) {
  Fields f(body, "", error);
  const json::Value* rf = f.get("response_format");
  if (!rf) return true;
  if (!rf->is_object()) return f.type_error("response_format", "an object");
  Fields rff(*rf, "response_format", error);
  std::string type;
  if (!rff.string("type", &type, true)) return false;
  if (type == "text") return true;
  if (req->constraint.kind == engine::ConstraintSpec::Kind::kToolCall)
    return f.fail("response_format", "response_format cannot be combined with a forced tool_choice");
  if (type == "json_object") {
    req->constraint.kind = engine::ConstraintSpec::Kind::kJsonObject;
    return true;
  }
  if (type == "json_schema") {
    const json::Value* js = rff.get("json_schema");
    if (!js || !js->is_object()) return rff.fail("json_schema", "'response_format.json_schema' is required");
    Fields jf(*js, "response_format.json_schema", error);
    engine::ConstraintSpec& c = req->constraint;
    if (!jf.string("name", &c.schema_name, true)) return false;
    if (!valid_function_name(c.schema_name))
      return jf.fail("name", "schema names must be 1 to 64 characters of a-z, A-Z, 0-9, '_' or '-'");
    if (!jf.boolean("strict", &c.strict)) return false;
    const json::Value* schema = jf.get("schema");
    if (schema && !schema->is_object()) return jf.type_error("schema", "a JSON schema object");
    c.json_schema = schema ? json::serialize(*schema) : "{}";
    c.kind = engine::ConstraintSpec::Kind::kJsonSchema;
    return true;
  }
  return rff.fail("type", "response_format type must be text, json_object or json_schema");
}

// ---- reasoning fields ----------------------------------------------------------------------

std::string trim_lower(const std::string& in) {
  const char* ws = " \t\n\v\f\r";
  const size_t b = in.find_first_not_of(ws);
  if (b == std::string::npos) return std::string();
  std::string s = in.substr(b, in.find_last_not_of(ws) - b + 1);
  for (char& c : s)
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  return s;
}

using EffortLevel = text::EffortRules::Level;

// One effort value: a level name (rendered by name) or a number.
struct Effort {
  std::string level;  // lowercase level name, or "" for a number
  std::optional<double> number;
  double value = 0.9;
};

// The votes of one request, in the order the fields are read in collect_votes (which is also the order
// "later field" means in strict mode).
struct Votes {
  struct Mode {
    std::string field;
    bool on = false;
    int order = 0;
  };
  struct EffortVote {
    std::string field;
    Effort effort;
    int order = 0;
  };
  struct Int {
    std::string field;
    int value = 0;
    int order = 0;
  };
  struct Bool {
    std::string field;
    bool value = false;
    int order = 0;
  };
  std::vector<Mode> mode;
  std::vector<EffortVote> effort;  // in precedence order: reasoning_effort, reasoning.effort, chat_template_kwargs
  std::vector<Int> budget;         // budgets N > 0
  std::vector<Bool> include;
  int next = 0;
};

// Reads an effort field. Absent or "" adds nothing.
bool effort_field(Fields& f, const char* key, const ReasoningConfig& config, Votes* votes) {
  const text::EffortRules& rules = config.efforts();
  const bool none_is_off = config.none_is_off;
  const json::Value* e = f.get(key);
  if (!e) return true;
  const std::string field = f.path(key);
  const int order = votes->next++;
  if (e->is_string()) {
    const std::string key_text = trim_lower(e->as_string());
    if (key_text.empty()) return true;
    const EffortLevel* l = rules.find(key_text);
    if (!l)
      return f.fail(key, "'" + field + "' must be " + rules.allowed());
    Effort eff;
    eff.level = l->name;
    eff.value = l->value;
    votes->effort.push_back({field, eff, order});
    if (key_text != rules.off) {
      votes->mode.push_back({field, true, order});
    } else if (none_is_off) {
      votes->mode.push_back({field, false, order});
    }
    return true;
  }
  if (e->is_number()) {
    const double d = e->as_double();
    if (!std::isfinite(d) || d < 0 || d > rules.max_number)
      return f.fail(key, "a numeric '" + field + "' must be in [0, " + rules.max_number_text + "]");
    Effort eff;
    eff.number = d;
    eff.value = d;
    votes->effort.push_back({field, eff, order});  // a number is no mode vote, except 0 where "none" is off
    if (d == 0.0 && none_is_off) votes->mode.push_back({field, false, order});
    return true;
  }
  return f.type_error(key, "a string or a number");
}

// A budget value in [lo, inf); a negative one counts as absent. Larger than 1 << 30 counts as 1 << 30 (the plan clamps it to the limits).
bool budget_value(Fields& f, const char* key, int64_t lo, int64_t* n, bool* given) {
  constexpr int64_t kMax = 1 << 30;
  const json::Value* v = f.get(key);
  if (v && v->is_number()) {
    const double d = v->as_double();
    if (std::isfinite(d) && d >= static_cast<double>(kMax) && d == std::floor(d)) {
      *n = kMax;
      *given = true;
      return true;
    }
  }
  if (!f.integer(key, n, INT64_MIN, INT64_MAX, given)) return false;
  if (*given && *n < 0) {  // any negative: no budget, as if the field was not sent
    *given = false;
    return true;
  }
  if (*given && *n < lo) return f.fail(key, "'" + f.path(key) + "' must be at least " + std::to_string(lo));
  return true;
}

// A budget field: 0 = off vote, N = budget.
bool budget_field(Fields& f, const char* key, Votes* votes) {
  int64_t n = 0;
  bool given = false;
  if (!budget_value(f, key, 0, &n, &given)) return false;
  if (!given) return true;
  const int order = votes->next++;
  if (n == 0) {
    votes->mode.push_back({f.path(key), false, order});
  } else {
    votes->mode.push_back({f.path(key), true, order});  // a budget N > 0 is an on vote
    votes->budget.push_back({f.path(key), static_cast<int>(n), order});
  }
  return true;
}

bool bool_field(Fields& f, const char* key, bool* given, bool* value) {
  *given = f.get(key) != nullptr;
  return f.boolean(key, value);
}

bool collect_votes(const json::Value& body, const ReasoningConfig& config, Votes* votes, ReasoningResolution* r,
                   ApiError* error) {
  Fields f(body, "", error);
  // reasoning_effort
  if (!effort_field(f, "reasoning_effort", config, votes)) return false;
  // reasoning (an object)
  if (const json::Value* ro = f.get("reasoning")) {
    // A gateway may pass a client's `reasoning` through unchanged, and it was ignored before. So a
    // bad value warns and is ignored, key by key. Strict mode gives the 400.
    ApiError bad;
    auto tolerate = [&](bool ok) {
      if (ok) return true;
      if (config.strict) {
        *error = bad;
        return false;
      }
      r->warnings.push_back(bad.message + "; it is ignored");
      return true;
    };
    if (!ro->is_object()) {
      Fields top(body, "", &bad);
      if (!tolerate(top.type_error("reasoning", "an object"))) return false;
    } else {
      Fields rf(*ro, "reasoning", &bad);
      bool given = false, v = false;
      bool ok = bool_field(rf, "enabled", &given, &v);
      if (!tolerate(ok)) return false;
      if (ok && given) votes->mode.push_back({"reasoning.enabled", v, votes->next++});
      if (!tolerate(effort_field(rf, "effort", config, votes))) return false;
      if (!tolerate(budget_field(rf, "max_tokens", votes))) return false;
      ok = bool_field(rf, "exclude", &given, &v);
      if (!tolerate(ok)) return false;
      if (ok && given) votes->include.push_back({"reasoning.exclude", !v, votes->next++});
    }
  }
  // thinking
  if (const json::Value* t = f.get("thinking")) {
    if (!t->is_object()) return f.type_error("thinking", "an object");
    Fields tf(*t, "thinking", error);
    std::string type;
    if (!tf.string("type", &type)) return false;
    const int order = votes->next++;
    if (type == "disabled") {
      votes->mode.push_back({"thinking.type", false, order});
    } else if (type == "enabled") {
      votes->mode.push_back({"thinking.type", true, order});
      int64_t n = 0;
      bool given = false;
      if (!budget_value(tf, "budget_tokens", 1, &n, &given)) return false;
      if (given) votes->budget.push_back({"thinking.budget_tokens", static_cast<int>(n), votes->next++});
    } else if (type == "adaptive") {
      votes->mode.push_back({"thinking.type", true, order});
    } else {
      // The value is client text: it does not go to the log.
      r->warnings.push_back(type.empty() ? "thinking has no type; the field is ignored"
                                         : "unknown thinking.type; the field is ignored");
    }
  }
  // thinking_budget
  if (!budget_field(f, "thinking_budget", votes)) return false;
  // chat_template_kwargs
  if (const json::Value* k = f.get("chat_template_kwargs")) {
    if (!k->is_object()) return f.type_error("chat_template_kwargs", "an object");
    Fields kf(*k, "chat_template_kwargs", error);
    bool given = false, v = false;
    if (!bool_field(kf, "enable_thinking", &given, &v)) return false;
    if (given) votes->mode.push_back({"chat_template_kwargs.enable_thinking", v, votes->next++});
    if (!effort_field(kf, "reasoning_effort", config, votes)) return false;
    if (!budget_field(kf, "thinking_budget", votes)) return false;
    if (!kf.boolean("preserve_thinking", &r->preserve_thinking)) return false;
    r->preserve_thinking_given = kf.get("preserve_thinking") != nullptr;
  }
  // include_reasoning
  bool given = false, v = false;
  if (!bool_field(f, "include_reasoning", &given, &v)) return false;
  if (given) votes->include.push_back({"include_reasoning", v, votes->next++});
  return true;
}

// Strict mode: the 400 for two votes that disagree. param = the later one in table order.
bool conflict(const std::string& a, int a_order, const std::string& b, int b_order, ApiError* error) {
  const std::string& later = a_order >= b_order ? a : b;
  *error = bad_request("conflicting reasoning fields '" + a + "' and '" + b + "' (the server runs with --reasoning-conflicts=strict)",
                       later, "reasoning_conflict");
  return false;
}

Effort default_effort(const ReasoningConfig& config) {
  Effort e;
  const text::EffortRules& rules = config.efforts();
  const std::string key = trim_lower(config.default_effort);
  if (const EffortLevel* l = rules.find(key.empty() ? std::string(rules.default_level) : key)) {
    e.level = l->name;
    e.value = l->value;
    return e;
  }
  char* end = nullptr;
  const double d = std::strtod(key.c_str(), &end);
  if (end && *end == '\0' && std::isfinite(d) && d >= 0 && d <= rules.max_number) {
    e.number = d;
    e.value = d;
    return e;
  }
  e.level = rules.default_level;  // reasoning_config_from_flags rejects anything else
  return e;
}

bool parse_reasoning(const json::Value& body, const ReasoningConfig& config, ChatRequest* req, ApiError* error) {
  ReasoningResolution& r = req->reasoning;
  Votes votes;
  if (!collect_votes(body, config, &votes, &r, error)) return false;
  r.any_field = has_reasoning_fields(body);
  std::vector<std::pair<int, std::string>> lost;  // (table order, field)
  auto add_lost = [&](const std::string& field, int order) {
    for (const auto& l : lost)
      if (l.second == field) return;
    lost.emplace_back(order, field);
  };

  // 1. Mode. Any off vote wins.
  const Votes::Mode* first_off = nullptr;
  const Votes::Mode* first_on = nullptr;
  for (const Votes::Mode& m : votes.mode) {
    if (!m.on && !first_off) first_off = &m;
    if (m.on && !first_on) first_on = &m;
  }
  bool on = config.default_on;
  if (first_off) {
    on = false;
    r.mode_from = first_off->field;
    r.spec.mode = config.hard_off ? engine::ReasoningSpec::Mode::kHardOff : engine::ReasoningSpec::Mode::kOff;
    // Everything that asked for thinking lost: on votes, a non-zero effort, a budget.
    struct Loser {
      std::string field;
      int order;
    };
    std::vector<Loser> losers;
    for (const Votes::Mode& m : votes.mode)
      if (m.on) losers.push_back({m.field, m.order});
    for (const Votes::EffortVote& e : votes.effort)
      if (e.effort.value != 0.0) losers.push_back({e.field, e.order});
    for (const Votes::Int& b : votes.budget) losers.push_back({b.field, b.order});
    std::sort(losers.begin(), losers.end(), [](const Loser& a, const Loser& b) { return a.order < b.order; });
    if (config.strict && !losers.empty())
      return conflict(first_off->field, first_off->order, losers[0].field, losers[0].order, error);
    for (const Loser& l : losers) add_lost(l.field, l.order);
  } else if (first_on) {
    on = true;
    r.mode_from = first_on->field;
  } else if (!on) {
    r.spec.mode = config.hard_off ? engine::ReasoningSpec::Mode::kHardOff : engine::ReasoningSpec::Mode::kOff;
    for (const Votes::EffortVote& e : votes.effort)  // a default is not a vote, so no strict 400
      if (e.effort.value != 0.0) add_lost(e.field, e.order);
  }

  // 2. Effort: the first vote wins (votes.effort is in precedence order). Off renders as the rules' off level.
  Effort effort = default_effort(config);
  if (!on) {
    effort = Effort();
    effort.level = config.efforts().off;
    effort.value = 0.0;
  } else if (!votes.effort.empty()) {
    const Votes::EffortVote& win = votes.effort[0];
    effort = win.effort;
    for (size_t i = 1; i < votes.effort.size(); ++i) {
      const Votes::EffortVote& e = votes.effort[i];
      if (e.effort.value == win.effort.value) continue;  // max and xhigh count as equal
      if (config.strict) return conflict(win.field, win.order, e.field, e.order, error);
      add_lost(e.field, e.order);
    }
  }
  r.spec.effort = effort.value;
  req->render.reasoning_effort = effort.level;
  req->render.reasoning_effort_number = effort.number;
  req->render.thinking = on;

  // 3. Budget: the smallest N > 0 wins.
  if (on) {
    if (!votes.budget.empty()) {
      const Votes::Int* win = &votes.budget[0];
      for (const Votes::Int& b : votes.budget)
        if (b.value < win->value) win = &b;
      for (const Votes::Int& b : votes.budget) {
        if (b.value == win->value) continue;
        if (config.strict) return conflict(win->field, win->order, b.field, b.order, error);
        add_lost(b.field, b.order);
      }
      r.spec.budget_tokens = win->value;
      r.budget_param = win->field;
    } else {
      r.spec.budget_tokens = config.default_budget;
    }
  }

  // 4. Include: any false wins.
  const Votes::Bool* first_false = nullptr;
  for (const Votes::Bool& b : votes.include)
    if (!b.value && !first_false) first_false = &b;
  if (first_false) {
    r.spec.include = false;
    for (const Votes::Bool& b : votes.include) {
      if (!b.value) continue;
      if (config.strict) return conflict(first_false->field, first_false->order, b.field, b.order, error);
      add_lost(b.field, b.order);
    }
  }
  // `lost` in table order (the rules above add fields of different kinds).
  std::stable_sort(lost.begin(), lost.end(),
                   [](const std::pair<int, std::string>& a, const std::pair<int, std::string>& b) { return a.first < b.first; });
  for (auto& l : lost) r.lost.push_back(std::move(l.second));

  if (r.preserve_thinking_given) req->render.preserve_thinking = r.preserve_thinking;
  // preserve_thinking=false: earlier reasoning is not rendered.
  if (!r.preserve_thinking)
    for (text::Message& m : req->messages) m.reasoning_content.clear();
  return true;
}

}  // namespace

bool parse_chat_request(const json::Value& body, const MappingLimits& limits, ChatRequest* out, ApiError* error) {
  return parse_chat_request(body, limits, ReasoningConfig(), out, error);
}

bool parse_chat_request(const json::Value& body, const MappingLimits& limits, const ReasoningConfig& reasoning,
                        ChatRequest* out, ApiError* error) {
  if (!body.is_object()) {
    *error = bad_request("the request body must be a JSON object");
    return false;
  }
  Fields f(body, "", error);
  if (!f.string("model", &out->model, /*required=*/true)) return false;
  const json::Value* messages = f.get("messages");
  if (!messages) return f.fail("messages", "'messages' is required");
  if (!messages->is_array()) return f.type_error("messages", "an array");
  if (messages->size() == 0) return f.fail("messages", "'messages' must not be empty");
  if (messages->size() > limits.max_messages)
    return f.fail("messages", "at most " + std::to_string(limits.max_messages) + " messages are allowed");
  for (size_t i = 0; i < messages->size(); ++i)
    if (!parse_message(messages->as_array()[i], i, limits, out, error)) return false;
  if (!parse_tools(body, limits, out, error)) return false;
  if (!parse_response_format(body, out, error)) return false;
  if (!parse_reasoning(body, reasoning, out, error)) return false;
  if (!parse_sampling(body, limits, /*chat=*/true, &out->sampling, error)) return false;
  if (!parse_stream_fields(body, &out->stream, &out->include_usage, error)) return false;
  if (!f.boolean("logprobs", &out->sampling.params.logprobs)) return false;
  int64_t top = 0;
  bool top_given = false;
  if (!f.integer("top_logprobs", &top, 0, 20, &top_given)) return false;
  if (top_given) {
    if (!out->sampling.params.logprobs && top > 0) return f.fail("top_logprobs", "top_logprobs requires logprobs: true");
    out->sampling.params.top_logprobs = static_cast<int>(top);
  }
  if (!f.string("user", &out->user)) return false;
  return true;
}

bool parse_completion_request(const json::Value& body, const MappingLimits& limits, CompletionRequest* out,
                              ApiError* error) {
  if (!body.is_object()) {
    *error = bad_request("the request body must be a JSON object");
    return false;
  }
  Fields f(body, "", error);
  if (!f.string("model", &out->model, /*required=*/true)) return false;
  const json::Value* prompt = f.get("prompt");
  if (!prompt) return f.fail("prompt", "'prompt' is required");
  auto token_list = [&](const json::Value& arr, const std::string& param) {
    if (arr.size() == 0) return f.fail("prompt", "'" + param + "' must not be empty");
    for (const json::Value& t : arr.as_array()) {
      int64_t id = 0;
      if (!t.get_int64(&id) || id < 0 || id > INT32_MAX || (limits.vocab_size > 0 && id >= limits.vocab_size))
        return f.fail("prompt", "'" + param + "' must contain valid token ids");
      out->prompt_tokens.push_back(static_cast<engine::TokenId>(id));
    }
    out->prompt_is_tokens = true;
    return true;
  };
  if (prompt->is_string()) {
    out->prompt_text = prompt->as_string();
  } else if (prompt->is_array()) {
    const json::Array& a = prompt->as_array();
    if (a.empty()) return f.fail("prompt", "'prompt' must not be empty");
    if (a[0].is_string()) {
      if (a.size() != 1) return f.fail("prompt", "only one prompt per request is supported");
      out->prompt_text = a[0].as_string();
    } else if (a[0].is_array()) {
      if (a.size() != 1) return f.fail("prompt", "only one prompt per request is supported");
      if (!token_list(a[0], "prompt[0]")) return false;
    } else if (a[0].is_number()) {
      if (!token_list(*prompt, "prompt")) return false;
    } else {
      return f.type_error("prompt", "a string, an array of token ids, or an array with one of those");
    }
  } else {
    return f.type_error("prompt", "a string or an array");
  }
  if (!out->prompt_is_tokens && out->prompt_text.empty()) return f.fail("prompt", "'prompt' must not be empty");

  out->sampling.params.max_tokens = 16;  // the legacy API's default
  if (!parse_sampling(body, limits, /*chat=*/false, &out->sampling, error)) return false;
  if (!parse_stream_fields(body, &out->stream, &out->include_usage, error)) return false;
  if (!f.boolean("echo", &out->echo)) return false;
  bool add_special = false;
  if (!f.boolean("add_special_tokens", &add_special)) return false;
  int64_t lp = -1;
  bool lp_given = false;
  if (!f.integer("logprobs", &lp, 0, 20, &lp_given)) return false;
  if (lp_given) {
    out->logprobs = static_cast<int>(lp);
    out->sampling.params.logprobs = true;
    out->sampling.params.top_logprobs = static_cast<int>(lp);
  }
  if (out->sampling.params.max_tokens == 0 && !(out->echo && out->logprobs >= 0))
    return f.fail("max_tokens", "max_tokens must be >= 1 unless echo and logprobs are requested");
  int64_t best_of = 1;
  if (!f.integer("best_of", &best_of, 1, 1 << 20)) return false;
  if (best_of != 1) return f.fail("best_of", "only best_of=1 is supported");
  if (const json::Value* suffix = f.get("suffix")) {
    if (!suffix->is_string()) return f.type_error("suffix", "a string");
    if (!suffix->as_string().empty()) return f.fail("suffix", "suffix is not supported");
  }
  if (!f.string("user", &out->user)) return false;
  return true;
}

// ---- reasoning: flags, budget plan, log line ----------------------------------------------------

Status reasoning_config_from_flags(const Config& cfg, const engine::ModelProfile& profile, ReasoningConfig* out) {
  auto choice = [&](const char* flag, const char* a, const char* b, bool* is_b) -> Status {
    const auto v = cfg.get(flag);
    if (!v) return Status::ok();
    const std::string x = trim_lower(*v);
    if (x == a) {
      *is_b = false;
    } else if (x == b) {
      *is_b = true;
    } else {
      return invalid_argument("--%s must be %s or %s, got '%s'", flag, a, b, v->c_str());
    }
    return Status::ok();
  };
  bool off = !out->default_on;
  TS_RETURN_IF_ERROR(choice("default-reasoning", "on", "off", &off));
  out->default_on = !off;
  bool force_none = false, force_zero = false;
  TS_RETURN_IF_ERROR(choice("reasoning-none", "auto", "off", &force_none));
  // A bare --reasoning-off reads as "true" and means auto.
  if (trim_lower(cfg.get_string("reasoning-off", "auto")) != "true")
    TS_RETURN_IF_ERROR(choice("reasoning-off", "auto", "true-zero", &force_zero));
  out->none_is_off = profile.none_is_off || force_none || force_zero;  // true-zero: every form of off is zero
  out->hard_off = profile.true_zero || force_zero;
  TS_RETURN_IF_ERROR(choice("reasoning-conflicts", "lenient", "strict", &out->strict));
  if (const auto v = cfg.get("default-reasoning-effort")) {
    const std::string key = trim_lower(*v);
    char* end = nullptr;
    const double d = std::strtod(key.c_str(), &end);
    const bool number = !key.empty() && end && *end == '\0' && std::isfinite(d) && d >= 0 && d <= out->efforts().max_number;
    if (!out->efforts().find(key) && !number)
      return invalid_argument("--default-reasoning-effort must be %s, got '%s'", out->efforts().allowed().c_str(),
                              v->c_str());
    out->default_effort = key;
  }
  auto count = [&](const char* flag, int* value) -> Status {
    auto n = cfg.get_int(flag, *value);
    if (!n.is_ok()) return n.status();
    if (*n < 0 || *n > (1 << 30)) return invalid_argument("--%s must be in 0..%d", flag, 1 << 30);
    *value = static_cast<int>(*n);
    return Status::ok();
  };
  TS_RETURN_IF_ERROR(count("default-reasoning-budget", &out->default_budget));
  TS_RETURN_IF_ERROR(count("max-reasoning-budget", &out->max_budget));
  TS_RETURN_IF_ERROR(count("reasoning-answer-reserve", &out->answer_reserve));
  return Status::ok();
}

void log_reasoning_policy(const ReasoningConfig& config, const engine::ModelProfile& profile) {
  TS_LOG_INFO("reasoning: model %s, off = %s, effort none = %s", profile.name,
              config.hard_off ? "true zero" : "soft (effort 0)", config.none_is_off ? "off" : "lowest effort");
  if (config.hard_off && !profile.true_zero)
    TS_LOG_WARN("reasoning: --reasoning-off=true-zero is forced, but %s does not support a true zero: expect worse "
                "answers and skipped tool calls", profile.name);
}

bool plan_reasoning_budget(const ReasoningResolution& r, const ReasoningConfig& config, int client_max, int room,
                           int default_max, BudgetPlan* out, ApiError* error, int framing_tokens) {
  const int F = framing_tokens;
  *out = BudgetPlan();
  out->max_tokens = client_max > 0 ? client_max : default_max;
  const int b = r.spec.mode == engine::ReasoningSpec::Mode::kOn ? r.spec.budget_tokens : 0;
  if (b <= 0) return true;
  const int64_t b0 = config.max_budget > 0 ? std::min(b, config.max_budget) : b;
  int64_t m = 0;
  if (client_max > 0) {
    m = client_max;
    if (config.strict && !r.budget_param.empty() && b >= m - F) {
      *error = bad_request("'" + r.budget_param + "' (" + std::to_string(b) + ") must be below the output limit " +
                               std::to_string(m) + " minus " + std::to_string(F) + " framing tokens",
                           r.budget_param);
      return false;
    }
  } else {
    // No client limit: room for the budget, the framing and the answer reserve (KV is reserved for it).
    m = std::max<int64_t>(default_max, b0 + F + config.answer_reserve);
    if (room > 0) m = std::min<int64_t>(m, room);
    out->max_tokens = static_cast<int>(std::max<int64_t>(1, m));
  }
  // The reply cannot be longer than the context room, whatever the client asked for.
  if (room > 0) m = std::min<int64_t>(m, room);
  const int64_t reserve = std::min<int64_t>(config.answer_reserve, m / 2);
  int64_t bp = std::min<int64_t>(b0, m - F - reserve);
  // With a soft off nothing is banned from the start, the smallest budget stays.
  if (!config.hard_off) bp = std::max<int64_t>(bp, 1);
  out->clamped = bp < b;
  if (bp < 1) {
    out->ban_only = true;
    out->budget = 0;
  } else {
    out->budget = static_cast<int>(bp);
  }
  return true;
}

std::string reasoning_log_line(const ReasoningResolution& r, const BudgetPlan& plan) {
  const engine::ReasoningSpec::Mode mode = plan.ban_only ? engine::ReasoningSpec::Mode::kHardOff : r.spec.mode;
  char buf[160];
  std::snprintf(buf, sizeof(buf), "reasoning mode=%s effort=%g budget=%d include=%d from=%s",
                engine::reasoning_mode_name(mode), r.spec.effort, plan.budget, r.spec.include ? 1 : 0,
                r.mode_from.c_str());
  std::string line = buf;
  if (plan.clamped) line += " clamped=" + std::to_string(r.spec.budget_tokens);
  if (plan.ban_only) line += " ban_only=1";
  if (!r.lost.empty()) {
    line += " lost=";
    for (size_t i = 0; i < r.lost.size(); ++i) line += (i ? "," : "") + r.lost[i];
  }
  return line;
}

void apply_sampling_defaults(const SamplingFields& f, const engine::SamplingParams& d, engine::SamplingParams* p) {
  if (!f.temperature_given) p->temperature = d.temperature;
  if (!f.top_p_given) p->top_p = d.top_p;
  if (!f.top_k_given) p->top_k = d.top_k;
  if (!f.min_p_given) p->min_p = d.min_p;
  if (!f.presence_given) p->presence_penalty = d.presence_penalty;
  if (!f.frequency_given) p->frequency_penalty = d.frequency_penalty;
  if (!f.repetition_given) p->repetition_penalty = d.repetition_penalty;
}

bool has_reasoning_fields(const json::Value& body) {
  static const char* kKeys[] = {"reasoning_effort", "reasoning", "thinking", "thinking_budget", "chat_template_kwargs",
                                "include_reasoning"};
  if (!body.is_object()) return false;
  for (const char* k : kKeys) {
    const json::Value* v = body.find(k);
    if (v && !v->is_null()) return true;
  }
  return false;
}

}  // namespace server
}  // namespace ts
