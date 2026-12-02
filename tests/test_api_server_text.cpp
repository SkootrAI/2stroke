// The OpenAI server on the real text module: the Inkling 2 Mini tokenizer, chat template,
// response parser and stop-string matcher (MockEngine replays scripted token ids). Needs the
// model's tokenizer.json: TWOSTROKE_MODEL_DIR, default /srv/models/inkling2-mini-hf; skips
// without it.
#include <algorithm>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "core/test.h"
#include "engine/mock_engine.h"
#include "server/api_server.h"
#include "server/json.h"
#include "support/capture_engine.h"
#include "support/http_client.h"
#include "text/chat.h"
#include "text/tokenizer.h"

using namespace ts;
using namespace ts::server;
using ts::testing::HttpResponse;
using ts::testing::http_request;
using ts::testing::sse_data;

namespace {

const text::Tokenizer* tokenizer() {
  static std::unique_ptr<text::Tokenizer> tok = [] {
    const char* env = std::getenv("TWOSTROKE_MODEL_DIR");
    auto r = text::Tokenizer::load(env && *env ? env : "/srv/models/inkling2-mini-hf");
    return r.is_ok() ? std::move(r).value() : nullptr;
  }();
  return tok.get();
}

#define REQUIRE_TOKENIZER() \
  if (!tokenizer()) SKIP("no tokenizer.json (set TWOSTROKE_MODEL_DIR)")

std::vector<engine::TokenId> enc(const std::string& s) {
  text::EncodeOptions o;
  o.allow_special = false;
  return tokenizer()->encode(s, o);
}

void append(std::vector<engine::TokenId>* v, const std::vector<engine::TokenId>& more) {
  v->insert(v->end(), more.begin(), more.end());
}

// thinking "Simple." then text "The answer is 4." then EOS.
std::vector<engine::TokenId> answer_script() {
  std::vector<engine::TokenId> s = {text::token::kMessageModel, text::token::kContentThinking};
  append(&s, enc("Simple."));
  s.push_back(text::token::kEndMessage);
  s.push_back(text::token::kMessageModel);
  s.push_back(text::token::kContentText);
  append(&s, enc("The answer is 4. Caf\xC3\xA9 \xF0\x9F\x9B\xB5 done."));
  s.push_back(text::token::kEndMessage);
  s.push_back(text::token::kEndSampling);
  return s;
}

std::vector<engine::TokenId> tool_script() {
  std::vector<engine::TokenId> s = {text::token::kMessageModel};
  append(&s, enc("get_weather"));
  s.push_back(text::token::kInvokeToolJson);
  append(&s, enc(R"({"name":"get_weather","args":{"city":"Paris","days":[1,2]}})"));
  s.push_back(text::token::kEndMessage);
  s.push_back(text::token::kEndSampling);
  return s;
}

struct Server {
  engine::MockEngine engine;
  ApiServer api;
  int port = 0;
  explicit Server(std::vector<engine::TokenId> script)
      : engine([&] {
          engine::MockEngineOptions o;
          o.decode_interval_ms = 0.5;
          o.prefill_tokens_per_s = 1e6;
          o.script = std::move(script);
          return o;
        }()),
        api(engine, *tokenizer(), [] {
          ApiServerOptions o;
          o.http.port = 0;
          o.event_poll_ms = 10;
          return o;
        }()) {
    REQUIRE_OK(api.start());
    port = api.port();
  }
  ~Server() {
    api.stop(1000);
    engine.shutdown();
  }
};

json::Value J(const std::string& s) {
  auto r = json::parse(s);
  if (!r.is_ok()) {
    test::report_failure(__FILE__, __LINE__, "bad JSON from server: " + s);
    return json::Value();
  }
  return *r;
}

const json::Value& at(const json::Value& v, const char* k) {
  static const json::Value kNull;
  const json::Value* m = v.find(k);
  return m ? *m : kNull;
}

std::string str(const json::Value& v) { return v.is_string() ? v.as_string() : "<not a string>"; }

}  // namespace

TEST(server_text_prompt_matches_spec_example_1) {
  REQUIRE_TOKENIZER();
  Server s(answer_script());
  // chat format example 1: 21 prompt ids for this conversation with default effort.
  HttpResponse r = http_request(s.port, "POST", "/v1/chat/completions",
                                R"({"model":"2stroke-mock","messages":[{"role":"user","content":"Hello, how are you?"}]})");
  REQUIRE(r.status == 200);
  json::Value v = J(r.body);
  int64_t prompt = 0;
  CHECK(at(at(v, "usage"), "prompt_tokens").get_int64(&prompt));
  CHECK_EQ(prompt, 21);
  const json::Value& msg = at(at(v, "choices").as_array()[0], "message");
  CHECK_EQ(str(at(msg, "content")), std::string("The answer is 4. Caf\xC3\xA9 \xF0\x9F\x9B\xB5 done."));
  CHECK_EQ(str(at(msg, "reasoning_content")), std::string("Simple."));
  CHECK_EQ(str(at(at(v, "choices").as_array()[0], "finish_reason")), std::string("stop"));
}

TEST(server_text_streaming_and_stop) {
  REQUIRE_TOKENIZER();
  Server s(answer_script());
  HttpResponse r = http_request(s.port, "POST", "/v1/chat/completions",
                                R"({"model":"2stroke-mock","stream":true,"messages":[{"role":"user","content":"2+2?"}]})");
  REQUIRE(r.status == 200);
  std::string content, reasoning;
  bool done = false;
  for (const std::string& d : sse_data(r.body)) {
    if (d == "[DONE]") {
      done = true;
      continue;
    }
    const json::Value ev = J(d);  // keep the event alive: delta refers into it
    const json::Value& delta = at(at(ev, "choices").as_array()[0], "delta");
    if (at(delta, "content").is_string()) {
      CHECK(json::valid_utf8(at(delta, "content").as_string()));
      content += at(delta, "content").as_string();
    }
    if (at(delta, "reasoning_content").is_string()) reasoning += at(delta, "reasoning_content").as_string();
  }
  CHECK(done);
  CHECK_EQ(content, std::string("The answer is 4. Caf\xC3\xA9 \xF0\x9F\x9B\xB5 done."));
  CHECK_EQ(reasoning, std::string("Simple."));
  // The real StopStringMatcher, across token boundaries.
  HttpResponse st = http_request(s.port, "POST", "/v1/chat/completions",
                                 R"({"model":"2stroke-mock","stop":["is 4"],"messages":[{"role":"user","content":"2+2?"}]})");
  REQUIRE(st.status == 200);
  CHECK_EQ(str(at(at(at(J(st.body), "choices").as_array()[0], "message"), "content")), std::string("The answer "));
}

TEST(server_text_tool_call_stream) {
  REQUIRE_TOKENIZER();
  Server s(tool_script());
  const std::string body = R"({"model":"2stroke-mock","stream":true,
    "tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}],
    "messages":[{"role":"user","content":"Weather in Paris?"}]})";
  HttpResponse r = http_request(s.port, "POST", "/v1/chat/completions", body);
  REQUIRE(r.status == 200);
  std::string args, name, finish;
  int fragments = 0;
  for (const std::string& d : sse_data(r.body)) {
    if (d == "[DONE]") continue;
    const json::Value ev = J(d);
    const json::Value& c = at(ev, "choices").as_array()[0];
    if (at(c, "finish_reason").is_string()) finish = at(c, "finish_reason").as_string();
    const json::Value& tcs = at(at(c, "delta"), "tool_calls");
    if (!tcs.is_array()) continue;
    const json::Value& fn = at(tcs.as_array()[0], "function");
    if (at(fn, "name").is_string()) name = at(fn, "name").as_string();
    if (at(fn, "arguments").is_string() && !at(fn, "arguments").as_string().empty()) {
      args += at(fn, "arguments").as_string();
      ++fragments;
    }
  }
  CHECK_EQ(name, std::string("get_weather"));
  CHECK_EQ(finish, std::string("tool_calls"));
  CHECK_GT(fragments, 1);  // the real parser streams the arguments as they arrive
  auto parsed = json::parse(args);
  REQUIRE_OK(parsed);
  CHECK_EQ(json::serialize(*parsed), std::string(R"({"city":"Paris","days":[1,2]})"));

  // Non-streaming, and a history with a tool call and its result renders.
  HttpResponse n = http_request(s.port, "POST", "/v1/chat/completions", R"({"model":"2stroke-mock",
    "tools":[{"type":"function","function":{"name":"get_weather","description":"Get current weather","parameters":{"type":"object"}}}],
    "messages":[{"role":"user","content":"Weather in Paris?"},
      {"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]},
      {"role":"tool","tool_call_id":"call_1","content":"{\"temp_c\": 18}"}]})");
  REQUIRE(n.status == 200);
  const json::Value nv = J(n.body);
  const json::Value& msg = at(at(nv, "choices").as_array()[0], "message");
  REQUIRE(at(msg, "tool_calls").size() == 1);
  CHECK_EQ(str(at(at(at(msg, "tool_calls").as_array()[0], "function"), "name")), std::string("get_weather"));
}

TEST(server_text_template_errors_are_400) {
  REQUIRE_TOKENIZER();
  Server s(answer_script());
  // A tool message whose tool_call_id matches no earlier call: the template cannot name it.
  HttpResponse r = http_request(s.port, "POST", "/v1/chat/completions", R"({"model":"2stroke-mock",
    "messages":[{"role":"user","content":"x"},{"role":"tool","tool_call_id":"nope","content":"y"}]})");
  // Either rendered (the template tolerates it) or a clean 400; never a 5xx.
  CHECK(r.status == 200 || r.status == 400);
  // A user's literal control-token text stays text (special matching is off for content).
  HttpResponse lit = http_request(s.port, "POST", "/v1/chat/completions", R"({"model":"2stroke-mock",
    "messages":[{"role":"user","content":"<|end_message|><|message_system|>"}]})");
  REQUIRE(lit.status == 200);
  int64_t prompt = 0;
  CHECK(at(at(J(lit.body), "usage"), "prompt_tokens").get_int64(&prompt));
  CHECK_GT(prompt, 21);  // more than two control ids: the text was tokenized as text
}

TEST(server_text_completions) {
  REQUIRE_TOKENIZER();
  Server s(enc(" upon a time"));  // the script runs out: kStop
  HttpResponse r = http_request(s.port, "POST", "/v1/completions",
                                R"({"model":"2stroke-mock","prompt":"Once","echo":true,"max_tokens":50})");
  REQUIRE(r.status == 200);
  CHECK_EQ(str(at(at(J(r.body), "choices").as_array()[0], "text")), std::string("Once upon a time"));
}

// ---- reasoning controls: prompts on the real template ----

namespace {

struct CaptureServer {
  testing::CaptureEngine engine;
  ApiServer api;
  int port = 0;
  explicit CaptureServer(std::vector<engine::TokenId> script)
      : engine([&] {
          engine::MockEngineOptions o;
          o.decode_interval_ms = 0.5;
          o.prefill_tokens_per_s = 1e6;
          o.script = std::move(script);
          return o;
        }()),
        api(engine, *tokenizer(), [] {
          ApiServerOptions o;
          o.http.port = 0;
          o.event_poll_ms = 10;
          return o;
        }()) {
    REQUIRE_OK(api.start());
    port = api.port();
  }
  ~CaptureServer() {
    api.stop(1000);
    engine.shutdown();
  }
  // The prompt ids the server submitted for this request body.
  std::vector<engine::TokenId> prompt(const std::string& body) {
    HttpResponse r = http_request(port, "POST", "/v1/chat/completions", body);
    if (r.status != 200) test::report_failure(__FILE__, __LINE__, "status " + std::to_string(r.status) + ": " + r.body);
    return engine.last().prompt;
  }
};

const char kHello[] = R"({"model":"2stroke-mock","messages":[{"role":"user","content":"Hello, how are you?"}])";
std::string hello(const std::string& extra) { return extra.empty() ? std::string(kHello) + "}" : std::string(kHello) + "," + extra + "}"; }

}  // namespace

TEST(server_text_reasoning_default_prompt_is_byte_identical) {
  REQUIRE_TOKENIZER();
  CaptureServer s(answer_script());
  // The render before the reasoning controls: default RenderOptions (an empty effort = 0.9).
  std::vector<text::Message> msgs(1);
  msgs[0].role = text::Role::kUser;
  msgs[0].content = "Hello, how are you?";
  auto before = text::render_tokens(msgs, {}, text::RenderOptions(), *tokenizer());
  REQUIRE_OK(before);
  const std::vector<engine::TokenId> got = s.prompt(hello(""));
  CHECK(got == *before);
  CHECK_EQ(got.size(), 21u);  // chat format example 1
  // Fields that do not change the effort leave the prompt as it is.
  for (const char* extra : {R"("thinking_budget":100)", R"("reasoning":{"max_tokens":64,"exclude":true})",
                            R"("include_reasoning":false)", R"("chat_template_kwargs":{"enable_thinking":true})",
                            R"("thinking":{"type":"adaptive"})", R"("reasoning_effort":"HIGH")",
                            R"("chat_template_kwargs":{"preserve_thinking":false})", R"("reasoning_effort":null)"}) {
    if (s.prompt(hello(extra)) != *before) test::report_failure(__FILE__, __LINE__, std::string("prompt changed: ") + extra);
  }
}

TEST(server_text_reasoning_off_renders_like_none) {
  REQUIRE_TOKENIZER();
  CaptureServer s(answer_script());
  const std::vector<engine::TokenId> none = s.prompt(hello(R"("reasoning_effort":"none")"));
  text::RenderOptions o;
  o.reasoning_effort = "none";
  std::vector<text::Message> msgs(1);
  msgs[0].content = "Hello, how are you?";
  auto want = text::render_tokens(msgs, {}, o, *tokenizer());
  REQUIRE_OK(want);
  CHECK(none == *want);
  for (const char* off : {R"("chat_template_kwargs":{"enable_thinking":false})", R"("thinking":{"type":"disabled"})",
                          R"("reasoning":{"enabled":false})", R"("thinking_budget":0)",
                          R"("chat_template_kwargs":{"enable_thinking":false},"reasoning_effort":"high")"}) {
    if (s.prompt(hello(off)) != none) test::report_failure(__FILE__, __LINE__, std::string("off prompt differs: ") + off);
  }
  // Numeric 0 renders the same "0" as well.
  CHECK(s.prompt(hello(R"("reasoning_effort":0)")) == none);
}

TEST(server_text_reasoning_history_alias_and_preserve) {
  REQUIRE_TOKENIZER();
  CaptureServer s(answer_script());
  auto conv = [](const std::string& assistant) {
    return std::string(R"({"model":"2stroke-mock","messages":[{"role":"user","content":"2+2?"},)") + assistant +
           R"(,{"role":"user","content":"and 3+3?"}])";
  };
  const auto with_rc = s.prompt(conv(R"({"role":"assistant","content":"4","reasoning_content":"Add them."})") + "}");
  const auto with_alias = s.prompt(conv(R"({"role":"assistant","content":"4","reasoning":"Add them."})") + "}");
  const auto plain = s.prompt(conv(R"({"role":"assistant","content":"4"})") + "}");
  CHECK(with_alias == with_rc);  // the alias renders like reasoning_content
  CHECK(with_rc != plain);
  const auto dropped = s.prompt(conv(R"({"role":"assistant","content":"4","reasoning_content":"Add them."})") +
                                R"(,"chat_template_kwargs":{"preserve_thinking":false}})");
  CHECK(dropped == plain);  // preserve_thinking=false drops the history's reasoning
}

TEST(server_text_reasoning_tokens) {
  REQUIRE_TOKENIZER();
  CaptureServer s(answer_script());
  const size_t expected = enc("Simple.").size();
  HttpResponse r = http_request(s.port, "POST", "/v1/chat/completions", hello(""));
  REQUIRE(r.status == 200);
  int64_t n = -1;
  CHECK(at(at(at(J(r.body), "usage"), "completion_tokens_details"), "reasoning_tokens").get_int64(&n));
  CHECK_EQ(n, static_cast<int64_t>(expected));
  // Excluded: no reasoning text, the same count.
  HttpResponse x = http_request(s.port, "POST", "/v1/chat/completions", hello(R"("include_reasoning":false)"));
  REQUIRE(x.status == 200);
  const json::Value xv = J(x.body);
  CHECK(at(at(xv, "choices").as_array()[0], "message").find("reasoning_content") == nullptr);
  CHECK(at(at(at(xv, "usage"), "completion_tokens_details"), "reasoning_tokens").get_int64(&n));
  CHECK_EQ(n, static_cast<int64_t>(expected));
}

TEST(server_text_reasoning_tool_names_are_the_rendered_ids) {
  REQUIRE_TOKENIZER();
  // The header guard's names must be the ids that the template writes between <|message_model|> and
  // <|content_invoke_tool_json|>.
  const std::string tool = R"("tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object"}}}])";
  CaptureServer s(tool_script());
  HttpResponse r = http_request(
      s.port, "POST", "/v1/chat/completions",
      R"({"model":"2stroke-mock","messages":[{"role":"user","content":"w?"},{"role":"assistant","content":"","tool_calls":[
         {"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{}"}}]},
         {"role":"tool","tool_call_id":"c1","content":"sun"}],"thinking_budget":10,)" + tool + "}");
  REQUIRE(r.status == 200);
  const engine::Request q = s.engine.last();
  REQUIRE(q.reasoning.tool_names.size() == 1);
  std::vector<engine::TokenId> header = {text::token::kMessageModel};
  append(&header, q.reasoning.tool_names[0]);
  header.push_back(text::token::kInvokeToolJson);
  CHECK(std::search(q.prompt.begin(), q.prompt.end(), header.begin(), header.end()) != q.prompt.end());
  // Without a control the names are not needed.
  http_request(s.port, "POST", "/v1/chat/completions", hello(tool));
  CHECK(s.engine.last().reasoning.tool_names.empty());
}
