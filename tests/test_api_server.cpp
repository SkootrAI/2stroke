// End-to-end tests of the OpenAI server over loopback sockets, against MockEngine and the stub
// tokenizer/chat (tests/support/stub_text.h).
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "core/version.h"
#include "core/log.h"
#include "core/test.h"
#include "core/timer.h"
#include "engine/mock_engine.h"
#include "server/api_server.h"
#include "server/json.h"
#include "server/media.h"
#include "support/capture_engine.h"
#include "support/http_client.h"
#include "support/stub_text.h"

using namespace ts;
using namespace ts::server;
using ts::testing::HttpClient;
using ts::testing::HttpResponse;
using ts::testing::http_request;
using ts::testing::sse_data;

namespace {

const char kAnswer[] = "Hello! This is the 2stroke mock engine, streaming one token at a time from a caf\xC3\xA9 on a scooter \xF0\x9F\x9B\xB5.";
const char kReasoning[] = "The user wants a streamed reply.";

engine::MockEngineOptions fast_engine() {
  engine::MockEngineOptions o;
  o.decode_interval_ms = 0.5;
  o.prefill_tokens_per_s = 1e6;
  return o;
}

ApiServerOptions test_options() {
  ApiServerOptions o;
  o.http.host = "127.0.0.1";
  o.http.port = 0;
  o.event_poll_ms = 10;
  return o;
}

struct Server {
  engine::MockEngine engine;
  stub::StubTokenizer tokenizer;
  ApiServer api;
  int port = 0;
  explicit Server(engine::MockEngineOptions eo = fast_engine(), ApiServerOptions so = test_options())
      : engine(eo), api(engine, tokenizer, so) {
    REQUIRE_OK(api.start());
    port = api.port();
  }
  ~Server() {
    api.stop(1000);
    engine.shutdown();
  }
  HttpResponse post(const std::string& path, const std::string& body,
                    const std::vector<std::pair<std::string, std::string>>& headers = {}) {
    return http_request(port, "POST", path, body, headers);
  }
  HttpResponse get(const std::string& path, const std::vector<std::pair<std::string, std::string>>& headers = {}) {
    return http_request(port, "GET", path, "", headers);
  }
};

json::Value parse_or_fail(const std::string& text) {
  auto r = json::parse(text);
  if (!r.is_ok()) {
    test::report_failure(__FILE__, __LINE__, "invalid JSON from server: " + r.status().to_string() + ": " + text);
    return json::Value();
  }
  return *r;
}

const json::Value& at(const json::Value& v, const char* key) {
  static const json::Value kNull;
  const json::Value* m = v.find(key);
  return m ? *m : kNull;
}

std::string str(const json::Value& v) { return v.is_string() ? v.as_string() : std::string("<not a string>"); }

const char kChat[] = R"({"model":"2stroke-mock","messages":[{"role":"user","content":"Say hello"}])";
std::string chat(const std::string& extra = std::string()) {
  return extra.empty() ? std::string(kChat) + "}" : std::string(kChat) + "," + extra + "}";
}

// A streamed chat: the parsed JSON events (without [DONE]) and whether [DONE] came last.
struct Stream {
  int status = 0;
  std::vector<json::Value> events;
  bool done = false;
  std::string content, reasoning;
  std::string finish_reason;
  std::string raw;
};

Stream read_stream(const HttpResponse& r) {
  Stream s;
  s.status = r.status;
  s.raw = r.body;
  const auto data = sse_data(r.body);
  for (size_t i = 0; i < data.size(); ++i) {
    if (data[i] == "[DONE]") {
      s.done = i + 1 == data.size();
      break;
    }
    json::Value v = parse_or_fail(data[i]);
    const json::Value& choices = at(v, "choices");
    if (choices.is_array() && choices.size() == 1) {
      const json::Value& c = choices.as_array()[0];
      const json::Value& delta = at(c, "delta");
      if (at(delta, "content").is_string()) s.content += at(delta, "content").as_string();
      if (at(delta, "reasoning_content").is_string()) s.reasoning += at(delta, "reasoning_content").as_string();
      if (at(c, "text").is_string()) s.content += at(c, "text").as_string();
      if (at(c, "finish_reason").is_string()) s.finish_reason = at(c, "finish_reason").as_string();
    }
    s.events.push_back(std::move(v));
  }
  return s;
}

bool wait_for(const std::function<bool()>& cond, int timeout_ms = 3000) {
  Timer t;
  while (t.elapsed_ms() < timeout_ms) {
    if (cond()) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return cond();
}

}  // namespace

TEST(api_health_models_and_routing) {
  Server s;
  HttpResponse h = s.get("/health");
  CHECK_EQ(h.status, 200);
  CHECK_EQ(h.body, std::string(R"({"status":"ok"})"));
  CHECK_EQ(*h.header("content-type"), std::string("application/json"));

  HttpResponse m = s.get("/v1/models");
  REQUIRE(m.status == 200);
  json::Value mv = parse_or_fail(m.body);
  CHECK_EQ(str(at(mv, "object")), std::string("list"));
  REQUIRE(at(mv, "data").size() == 1);
  CHECK_EQ(str(at(at(mv, "data").as_array()[0], "id")), std::string("2stroke-mock"));
  CHECK_EQ(s.get("/v1/models/2stroke-mock").status, 200);
  HttpResponse missing = s.get("/v1/models/gpt-9");
  CHECK_EQ(missing.status, 404);
  CHECK_EQ(str(at(at(parse_or_fail(missing.body), "error"), "code")), std::string("model_not_found"));

  HttpResponse nf = s.get("/nope");
  CHECK_EQ(nf.status, 404);
  CHECK(at(parse_or_fail(nf.body), "error").is_object());
  HttpResponse wrong = s.get("/v1/chat/completions");
  CHECK_EQ(wrong.status, 405);
  CHECK_EQ(*wrong.header("allow"), std::string("POST"));
  CHECK_EQ(s.post("/v1/models", "{}").status, 405);
  HttpResponse head = http_request(s.port, "HEAD", "/health");
  CHECK_EQ(head.status, 200);
  CHECK(head.body.empty());
  CHECK(s.get("/health").header("x-request-id") != nullptr);
}

TEST(api_authentication) {
  ApiServerOptions o = test_options();
  o.api_key = "sk-test-123";
  Server s(fast_engine(), o);
  CHECK_EQ(s.get("/health").status, 200);  // health is open
  HttpResponse no = s.get("/v1/models");
  CHECK_EQ(no.status, 401);
  CHECK_EQ(str(at(at(parse_or_fail(no.body), "error"), "code")), std::string("invalid_api_key"));
  CHECK(no.header("www-authenticate") != nullptr);
  CHECK_EQ(s.get("/v1/models", {{"Authorization", "Bearer wrong"}}).status, 401);
  CHECK_EQ(s.get("/v1/models", {{"Authorization", "Basic sk-test-123"}}).status, 401);
  CHECK_EQ(s.get("/v1/models", {{"Authorization", "Bearer sk-test-123"}}).status, 200);
  CHECK_EQ(s.get("/v1/models", {{"Authorization", "bearer sk-test-123"}}).status, 200);
  CHECK_EQ(s.post("/v1/chat/completions", chat(), {{"Authorization", "Bearer sk-test-1234"}}).status, 401);
  CHECK_EQ(s.post("/v1/chat/completions", chat(), {{"Authorization", "Bearer sk-test-123"}}).status, 200);
  CHECK_EQ(s.get("/metrics").status, 401);
  CHECK_EQ(s.get("/metrics", {{"Authorization", "Bearer sk-test-123"}}).status, 200);
  CHECK(secure_equals("abc", "abc"));
  CHECK(!secure_equals("abc", "abd"));
  CHECK(!secure_equals("abc", "abcd"));
  CHECK(!secure_equals("", "a"));
}

TEST(api_key_file) {
  const std::string path = "/tmp/2stroke-test-key-" + std::to_string(now_ns());
  FILE* f = std::fopen(path.c_str(), "w");
  REQUIRE(f != nullptr);
  std::fputs("  sk-from-file \n second line\n", f);
  std::fclose(f);
  auto k = ApiServer::read_api_key_file(path);
  REQUIRE_OK(k);
  CHECK_EQ(*k, std::string("sk-from-file"));
  f = std::fopen(path.c_str(), "w");
  std::fputs("\n", f);
  std::fclose(f);
  CHECK(!ApiServer::read_api_key_file(path).is_ok());
  std::remove(path.c_str());
  CHECK(!ApiServer::read_api_key_file(path).is_ok());
}

TEST(api_chat_non_streaming) {
  Server s;
  HttpResponse r = s.post("/v1/chat/completions", chat());
  REQUIRE(r.status == 200);
  json::Value v = parse_or_fail(r.body);
  CHECK_EQ(str(at(v, "object")), std::string("chat.completion"));
  CHECK(str(at(v, "id")).compare(0, 9, "chatcmpl-") == 0);
  CHECK_EQ(str(at(v, "model")), std::string("2stroke-mock"));
  CHECK(at(v, "created").is_integer());
  const json::Value& choice = at(v, "choices").as_array()[0];
  CHECK_EQ(str(at(choice, "finish_reason")), std::string("stop"));
  const json::Value& msg = at(choice, "message");
  CHECK_EQ(str(at(msg, "role")), std::string("assistant"));
  CHECK_EQ(str(at(msg, "content")), std::string(kAnswer));
  CHECK_EQ(str(at(msg, "reasoning_content")), std::string(kReasoning));
  CHECK(at(msg, "tool_calls").is_null());
  CHECK(at(choice, "logprobs").is_null());
  const json::Value& u = at(v, "usage");
  int64_t prompt = 0, completion = 0, total = 0;
  CHECK(at(u, "prompt_tokens").get_int64(&prompt) && prompt > 0);
  CHECK(at(u, "completion_tokens").get_int64(&completion));
  CHECK_EQ(completion, static_cast<int64_t>(engine::MockEngine::default_script().size() - 1));
  CHECK(at(u, "total_tokens").get_int64(&total) && total == prompt + completion);
  CHECK(at(at(u, "prompt_tokens_details"), "cached_tokens").is_integer());
}

TEST(api_chat_streaming_format) {
  Server s;
  Stream st = read_stream(s.post("/v1/chat/completions", chat(R"("stream":true,"stream_options":{"include_usage":true})")));
  REQUIRE(st.status == 200);
  REQUIRE(st.events.size() > 5);
  CHECK(st.done);
  CHECK_EQ(st.content, std::string(kAnswer));
  CHECK_EQ(st.reasoning, std::string(kReasoning));
  CHECK_EQ(st.finish_reason, std::string("stop"));
  // First event: the role delta.
  const json::Value& first = st.events.front();
  const json::Value& d0 = at(at(first, "choices").as_array()[0], "delta");
  CHECK_EQ(str(at(d0, "role")), std::string("assistant"));
  CHECK_EQ(str(at(d0, "content")), std::string(""));
  const std::string id = str(at(first, "id"));
  CHECK(id.compare(0, 9, "chatcmpl-") == 0);
  // Every chunk: same id, object, usage null (include_usage), valid UTF-8 deltas.
  for (size_t i = 0; i + 1 < st.events.size(); ++i) {
    const json::Value& e = st.events[i];
    CHECK_EQ(str(at(e, "id")), id);
    CHECK_EQ(str(at(e, "object")), std::string("chat.completion.chunk"));
    CHECK(e.find("usage") != nullptr && at(e, "usage").is_null());
    const json::Value& c = at(e, "choices").as_array()[0];
    CHECK(at(c, "index").is_integer());
    const json::Value& delta = at(c, "delta");
    if (at(delta, "content").is_string()) CHECK(json::valid_utf8(at(delta, "content").as_string()));
    if (i + 2 < st.events.size()) CHECK(at(c, "finish_reason").is_null());
  }
  // The finish chunk has an empty delta.
  const json::Value& fin = st.events[st.events.size() - 2];
  CHECK_EQ(at(at(fin, "choices").as_array()[0], "delta").size(), 0u);
  // The usage chunk: empty choices, usage set.
  const json::Value& last = st.events.back();
  CHECK(at(last, "choices").is_array() && at(last, "choices").size() == 0);
  int64_t completion = 0;
  CHECK(at(at(last, "usage"), "completion_tokens").get_int64(&completion) && completion > 0);
  // SSE framing: "data: <json>\n\n" only.
  CHECK(st.raw.compare(0, 6, "data: ") == 0);
  CHECK(st.raw.size() >= 14 && st.raw.compare(st.raw.size() - 14, 14, "data: [DONE]\n\n") == 0);

  // Without include_usage: no usage key, no usage chunk.
  Stream plain = read_stream(s.post("/v1/chat/completions", chat(R"("stream":true)")));
  CHECK(plain.done);
  for (const json::Value& e : plain.events) {
    CHECK(e.find("usage") == nullptr);
    CHECK_EQ(at(e, "choices").size(), 1u);
  }
  CHECK_EQ(plain.content, std::string(kAnswer));
}

TEST(api_chat_tool_calls) {
  engine::MockEngineOptions eo = fast_engine();
  eo.script = stub::tool_call_script("get_weather", R"({"city":"Paris","unit":"celsius"})");
  Server s(eo);
  const std::string tools =
      R"("tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object"}}}])";
  // Non-streaming.
  HttpResponse r = s.post("/v1/chat/completions", chat(tools));
  REQUIRE(r.status == 200);
  json::Value v = parse_or_fail(r.body);
  const json::Value& choice = at(v, "choices").as_array()[0];
  CHECK_EQ(str(at(choice, "finish_reason")), std::string("tool_calls"));
  const json::Value& msg = at(choice, "message");
  CHECK(at(msg, "content").is_null());
  CHECK_EQ(str(at(msg, "reasoning_content")), std::string("Calling the tool."));
  REQUIRE(at(msg, "tool_calls").size() == 1);
  const json::Value& call = at(msg, "tool_calls").as_array()[0];
  CHECK(str(at(call, "id")).compare(0, 5, "call_") == 0);
  CHECK_EQ(str(at(call, "type")), std::string("function"));
  CHECK_EQ(str(at(at(call, "function"), "name")), std::string("get_weather"));
  const std::string args = str(at(at(call, "function"), "arguments"));
  CHECK_EQ(args, std::string(R"({"city":"Paris","unit":"celsius"})"));

  // Streaming: first tool delta has index, id, type, name and empty arguments; then fragments.
  Stream st = read_stream(s.post("/v1/chat/completions", chat(tools + R"(,"stream":true)")));
  REQUIRE(st.status == 200);
  CHECK(st.done);
  CHECK_EQ(st.finish_reason, std::string("tool_calls"));
  std::string streamed_args, id, name;
  int tool_events = 0;
  for (const json::Value& e : st.events) {
    const json::Value& delta = at(at(e, "choices").as_array()[0], "delta");
    const json::Value& tcs = at(delta, "tool_calls");
    if (!tcs.is_array()) continue;
    REQUIRE(tcs.size() == 1);
    const json::Value& tc = tcs.as_array()[0];
    int64_t index = -1;
    CHECK(at(tc, "index").get_int64(&index) && index == 0);
    if (tool_events == 0) {
      id = str(at(tc, "id"));
      name = str(at(at(tc, "function"), "name"));
      CHECK_EQ(str(at(tc, "type")), std::string("function"));
      CHECK_EQ(str(at(at(tc, "function"), "arguments")), std::string(""));
    } else {
      CHECK(tc.find("id") == nullptr);
      CHECK(at(tc, "function").find("name") == nullptr);
      streamed_args += str(at(at(tc, "function"), "arguments"));
    }
    ++tool_events;
  }
  CHECK(id.compare(0, 5, "call_") == 0);
  CHECK_EQ(name, std::string("get_weather"));
  CHECK_GT(tool_events, 2);  // name + several argument fragments
  CHECK_EQ(streamed_args, args);
}

// The default reply with a long tail, so that a reply ends early only because the server cancelled it.
engine::MockEngineOptions endless_engine() {
  engine::MockEngineOptions o = fast_engine();
  o.script = engine::MockEngine::default_script();
  o.script.resize(o.script.size() - 2);  // without <|end_message|> and the end of turn
  o.script.resize(200000, o.script.back());
  o.max_context = 400000;
  return o;
}

TEST(api_chat_stop_strings) {
  const engine::MockEngineOptions eo = endless_engine();
  Server s(eo);
  // " mock" is one token; "ke mo" spans two tokens (" 2stroke", " mock").
  for (const char* stop : {"\" mock\"", "\"ke mo\"", "[\"zzz\",\"caf\\u00e9\"]"}) {
    const std::string extra = std::string("\"stop\":") + stop;
    HttpResponse r = s.post("/v1/chat/completions", chat(extra));
    REQUIRE(r.status == 200);
    json::Value v = parse_or_fail(r.body);
    const json::Value& choice = at(v, "choices").as_array()[0];
    CHECK_EQ(str(at(choice, "finish_reason")), std::string("stop"));
    const std::string content = str(at(at(choice, "message"), "content"));
    const std::string expect = std::string(stop) == "\" mock\"" ? "Hello! This is the 2stroke"
                               : std::string(stop) == "\"ke mo\"" ? "Hello! This is the 2stro"
                                                                   : "Hello! This is the 2stroke mock engine, streaming one token at a time from a ";
    CHECK_EQ(content, expect);
    // Generation was cut short (the request was cancelled after the match).
    int64_t completion = 0;
    CHECK(at(at(v, "usage"), "completion_tokens").get_int64(&completion));
    CHECK_LT(completion, static_cast<int64_t>(eo.script.size()));
    // Streaming: same text, and no delta ever contains part of the stop string.
    Stream st = read_stream(s.post("/v1/chat/completions", chat(extra + R"(,"stream":true)")));
    CHECK_EQ(st.content, expect);
    CHECK_EQ(st.finish_reason, std::string("stop"));
    CHECK(st.done);
  }
}

// The whole reply, its end included, is in the queue before the server reads the first token: the stop string is then
// found after generation ended, and the cancel comes too late. The client must see the same text.
class BurstEngine final : public engine::Engine {
 public:
  const engine::ModelInfo& model_info() const override { return inner_.model_info(); }
  Result<engine::RequestHandle> submit(engine::Request) override {
    engine::RequestHandle h;
    h.id = 1;
    h.events = std::make_shared<engine::EventQueue>();
    engine::Event e;
    e.request = h.id;
    for (engine::TokenId t : engine::MockEngine::default_script()) {
      if (t == engine::MockEngine::kEndOfTurn) break;
      e.token = t;
      h.events->push(e);
      ++e.usage.completion_tokens;
    }
    e.type = engine::Event::Type::kFinished;
    e.finish_reason = engine::FinishReason::kStop;
    e.stop_token = engine::MockEngine::kEndOfTurn;
    h.events->push(e);
    return h;
  }
  using engine::Engine::cancel;
  void cancel(engine::RequestId) override { ++cancels; }
  engine::EngineStats stats() const override { return engine::EngineStats(); }
  void shutdown() override {}
  std::atomic<int> cancels{0};

 private:
  engine::MockEngine inner_;
};

TEST(api_chat_stop_string_after_the_reply_ended) {
  BurstEngine engine;
  stub::StubTokenizer tok;
  ApiServer api(engine, tok, test_options());
  REQUIRE_OK(api.start());
  HttpResponse r = http_request(api.port(), "POST", "/v1/chat/completions", chat("\"stop\":\" mock\""));
  REQUIRE(r.status == 200);
  json::Value v = parse_or_fail(r.body);
  const json::Value& choice = at(v, "choices").as_array()[0];
  CHECK_EQ(str(at(choice, "finish_reason")), std::string("stop"));
  CHECK_EQ(str(at(at(choice, "message"), "content")), std::string("Hello! This is the 2stroke"));
  // Usage is what the engine generated.
  int64_t completion = 0;
  CHECK(at(at(v, "usage"), "completion_tokens").get_int64(&completion));
  CHECK_EQ(completion, static_cast<int64_t>(engine::MockEngine::default_script().size() - 1));
  Stream st = read_stream(
      http_request(api.port(), "POST", "/v1/chat/completions", chat("\"stop\":\" mock\",\"stream\":true")));
  CHECK_EQ(st.content, std::string("Hello! This is the 2stroke"));
  CHECK_EQ(st.finish_reason, std::string("stop"));
  CHECK(st.done);
  CHECK_EQ(engine.cancels.load(), 2);
  api.stop(1000);
}

TEST(api_chat_length_and_context) {
  Server s;
  HttpResponse r = s.post("/v1/chat/completions", chat(R"("max_tokens":5)"));
  REQUIRE(r.status == 200);
  json::Value v = parse_or_fail(r.body);
  CHECK_EQ(str(at(at(v, "choices").as_array()[0], "finish_reason")), std::string("length"));
  int64_t completion = 0;
  CHECK(at(at(v, "usage"), "completion_tokens").get_int64(&completion) && completion == 5);

  ApiServerOptions o = test_options();
  o.max_context = 40;
  Server small(fast_engine(), o);
  HttpResponse big = small.post("/v1/chat/completions",
                                R"({"model":"2stroke-mock","messages":[{"role":"user","content":")" +
                                    std::string(100, 'x') + "\"}]}");
  CHECK_EQ(big.status, 400);
  CHECK_EQ(str(at(at(parse_or_fail(big.body), "error"), "code")), std::string("context_length_exceeded"));
  // Without max_tokens the reply may use the rest of the context: it ends at the cap.
  HttpResponse cap = small.post("/v1/chat/completions", R"({"model":"2stroke-mock","messages":[{"role":"user","content":"x"}]})");
  REQUIRE(cap.status == 200);
  CHECK_EQ(str(at(at(parse_or_fail(cap.body), "choices").as_array()[0], "finish_reason")), std::string("length"));
}

TEST(api_chat_logprobs) {
  Server s;
  HttpResponse r = s.post("/v1/chat/completions", chat(R"("logprobs":true,"top_logprobs":2)"));
  REQUIRE(r.status == 200);
  json::Value v = parse_or_fail(r.body);
  const json::Value& lp = at(at(v, "choices").as_array()[0], "logprobs");
  const json::Value& content = at(lp, "content");
  REQUIRE(content.is_array());
  // One entry per content token: the mock's answer pieces (reasoning and control tokens excluded).
  CHECK_EQ(content.size(), 26u);
  std::string joined;
  for (const json::Value& e : content.as_array()) {
    CHECK(at(e, "logprob").is_number());
    CHECK(at(e, "bytes").is_array());
    for (const json::Value& b : at(e, "bytes").as_array()) joined.push_back(static_cast<char>(b.as_number().i));
    CHECK_EQ(at(e, "top_logprobs").size(), 2u);
  }
  CHECK_EQ(joined, std::string(kAnswer));  // bytes reassemble the text exactly

  Stream st = read_stream(s.post("/v1/chat/completions", chat(R"("logprobs":true,"stream":true)")));
  size_t entries = 0;
  for (const json::Value& e : st.events) {
    const json::Value& c = at(e, "choices").as_array()[0];
    if (at(at(c, "delta"), "content").is_string() && !at(at(c, "delta"), "content").as_string().empty()) {
      REQUIRE(at(c, "logprobs").is_object());
      entries += at(at(c, "logprobs"), "content").size();
    }
  }
  CHECK_EQ(entries, 26u);
}

TEST(api_chat_mid_stream_error) {
  engine::MockEngineOptions eo = fast_engine();
  eo.fail_after_tokens = 16;  // after a few answer tokens
  Server s(eo);
  Stream st = read_stream(s.post("/v1/chat/completions", chat(R"("stream":true)")));
  CHECK_EQ(st.status, 200);  // headers were sent before the failure
  REQUIRE(!st.events.empty());
  const json::Value& err = at(st.events.back(), "error");
  REQUIRE(err.is_object());
  CHECK_EQ(str(at(err, "type")), std::string("server_error"));
  CHECK(str(at(err, "message")).find("injected failure") != std::string::npos);
  CHECK(st.done);
  CHECK(!st.content.empty());  // the text before the failure was delivered
  HttpResponse r = s.post("/v1/chat/completions", chat());
  CHECK_EQ(r.status, 500);
  CHECK(at(parse_or_fail(r.body), "error").is_object());
  CHECK_EQ(s.api.metrics().finishes("error"), 2u);
}

TEST(api_client_disconnect_cancels) {
  engine::MockEngineOptions eo;
  eo.decode_interval_ms = 20;  // the full reply would take ~0.8 s
  Server s(eo);
  {
    HttpClient c(s.port);
    const std::string body = chat(R"("stream":true)");
    REQUIRE(c.send_raw("POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\nContent-Length: " +
                       std::to_string(body.size()) + "\r\n\r\n" + body));
    const std::string got = c.read_until("data: ", 4, 3000);
    CHECK(got.find("data: ") != std::string::npos);
    c.close();
  }
  CHECK(wait_for([&] { return s.api.metrics().disconnects() == 1; }));
  CHECK(wait_for([&] { return s.engine.stats().active_requests == 0; }));
  // The handler records the finish after the engine's terminal event: wait for it too.
  CHECK(wait_for([&] { return s.api.metrics().finishes("cancelled") == 1; }));
  // The engine stopped early: far fewer tokens than the full reply.
  CHECK_LT(s.engine.stats().total_generated_tokens, 20u);

  // Non-streaming: the client leaves while waiting.
  {
    HttpClient c(s.port);
    const std::string body = chat();
    REQUIRE(c.send_raw("POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\nContent-Length: " +
                       std::to_string(body.size()) + "\r\n\r\n" + body));
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    c.close();
  }
  CHECK(wait_for([&] { return s.api.metrics().disconnects() == 2; }));
  CHECK(wait_for([&] { return s.engine.stats().active_requests == 0; }));
  // Counted as 499 (client closed), not as a server error.
  std::string m;
  CHECK(wait_for([&] {
    m = s.get("/metrics").body;
    return m.find("route=\"/v1/chat/completions\",code=\"499\"} 1") != std::string::npos;
  }));
  CHECK(m.find("code=\"500\"") == std::string::npos);
}

TEST(api_completions) {
  engine::MockEngineOptions eo = fast_engine();
  eo.echo_prompt = true;  // the reply is the prompt's tokens
  Server s(eo);
  HttpResponse r = s.post("/v1/completions", R"({"model":"2stroke-mock","prompt":"hello world"})");
  REQUIRE(r.status == 200);
  json::Value v = parse_or_fail(r.body);
  CHECK_EQ(str(at(v, "object")), std::string("text_completion"));
  CHECK(str(at(v, "id")).compare(0, 5, "cmpl-") == 0);
  const json::Value& c = at(v, "choices").as_array()[0];
  CHECK_EQ(str(at(c, "text")), std::string("hello world"));
  CHECK_EQ(str(at(c, "finish_reason")), std::string("stop"));
  CHECK(at(c, "logprobs").is_null());
  int64_t pt = 0;
  CHECK(at(at(v, "usage"), "prompt_tokens").get_int64(&pt) && pt == 11);

  // Default max_tokens is 16.
  r = s.post("/v1/completions", R"({"model":"2stroke-mock","prompt":"abcdefghijklmnopqrstuvwxyz"})");
  json::Value lv = parse_or_fail(r.body);
  CHECK_EQ(str(at(at(lv, "choices").as_array()[0], "text")), std::string("abcdefghijklmnop"));
  CHECK_EQ(str(at(at(lv, "choices").as_array()[0], "finish_reason")), std::string("length"));

  // Token-id prompt, echo, stop.
  r = s.post("/v1/completions", R"({"model":"2stroke-mock","prompt":[104,105,33],"echo":true})");
  CHECK_EQ(str(at(at(parse_or_fail(r.body), "choices").as_array()[0], "text")), std::string("hi!hi!"));
  r = s.post("/v1/completions", R"({"model":"2stroke-mock","prompt":"hello world","stop":["wor"]})");
  CHECK_EQ(str(at(at(parse_or_fail(r.body), "choices").as_array()[0], "text")), std::string("hello "));

  // Streaming.
  Stream st = read_stream(s.post("/v1/completions", R"({"model":"2stroke-mock","prompt":"café 🛵","stream":true,"stream_options":{"include_usage":true}})"));
  REQUIRE(st.status == 200);
  CHECK(st.done);
  CHECK_EQ(st.content, std::string("caf\xC3\xA9 \xF0\x9F\x9B\xB5"));
  CHECK_EQ(st.finish_reason, std::string("stop"));
  for (size_t i = 0; i < st.events.size(); ++i) {
    const json::Value& e = st.events[i];
    CHECK_EQ(str(at(e, "object")), std::string("text_completion"));
    if (i + 1 < st.events.size()) {
      CHECK(at(e, "usage").is_null());
      CHECK(json::valid_utf8(str(at(at(e, "choices").as_array()[0], "text"))));
    }
  }
  CHECK(at(st.events.back(), "usage").is_object());

  // Legacy logprobs.
  r = s.post("/v1/completions", R"({"model":"2stroke-mock","prompt":"abc","logprobs":2})");
  json::Value lp = at(at(parse_or_fail(r.body), "choices").as_array()[0], "logprobs");
  REQUIRE(lp.is_object());
  CHECK_EQ(at(lp, "tokens").size(), 3u);
  CHECK_EQ(at(lp, "token_logprobs").size(), 3u);
  CHECK_EQ(at(lp, "top_logprobs").size(), 3u);
  CHECK_EQ(str(at(lp, "tokens").as_array()[1]), std::string("b"));
  int64_t off = -1;
  CHECK(at(lp, "text_offset").as_array()[2].get_int64(&off) && off == 2);
}

TEST(api_request_errors) {
  ApiServerOptions o = test_options();
  o.http.limits.max_body_bytes = 2048;
  Server s(fast_engine(), o);
  auto error_of = [](const HttpResponse& r) { return str(at(at(parse_or_fail(r.body), "error"), "message")); };
  HttpResponse r = s.post("/v1/chat/completions", "{not json");
  CHECK_EQ(r.status, 400);
  CHECK(error_of(r).find("invalid JSON") != std::string::npos);
  CHECK_EQ(str(at(at(parse_or_fail(r.body), "error"), "type")), std::string("invalid_request_error"));
  CHECK_EQ(s.post("/v1/chat/completions", "").status, 400);
  CHECK_EQ(s.post("/v1/chat/completions", "[]").status, 400);
  CHECK_EQ(s.post("/v1/chat/completions", chat(), {{"Content-Type", "text/plain"}}).status, 415);
  CHECK_EQ(s.post("/v1/chat/completions", chat(), {{"Content-Type", "application/json; charset=utf-8"}}).status, 200);
  HttpResponse model = s.post("/v1/chat/completions", R"({"model":"gpt-4o","messages":[{"role":"user","content":"x"}]})");
  CHECK_EQ(model.status, 404);
  HttpResponse param = s.post("/v1/chat/completions", chat(R"("temperature":9)"));
  CHECK_EQ(param.status, 400);
  CHECK_EQ(str(at(at(parse_or_fail(param.body), "error"), "param")), std::string("temperature"));
  HttpResponse big = s.post("/v1/chat/completions", chat("\"pad\":\"" + std::string(4000, 'x') + "\""));
  CHECK_EQ(big.status, 413);
  // Invalid UTF-8 in the body is a JSON error.
  CHECK_EQ(s.post("/v1/chat/completions", R"({"model":"2stroke-mock","messages":[{"role":"user","content":")" +
                                              std::string("\xC3\x28") + "\"}]}")
               .status,
           400);
  // A malformed request line closes the connection after a 400.
  HttpClient c(s.port);
  c.send_raw("GARBAGE\r\n\r\n");
  HttpResponse bad = c.read_response();
  CHECK_EQ(bad.status, 400);
  CHECK(at(parse_or_fail(bad.body), "error").is_object());
  CHECK(c.wait_closed(2000));
}

TEST(api_queue_full_is_429) {
  engine::MockEngineOptions eo = fast_engine();
  eo.max_queued = 0;  // every submit is rejected
  Server s(eo);
  HttpResponse r = s.post("/v1/chat/completions", chat());
  CHECK_EQ(r.status, 429);
  CHECK_EQ(str(at(at(parse_or_fail(r.body), "error"), "type")), std::string("rate_limit_error"));
  CHECK(r.header("retry-after") != nullptr);
}

TEST(api_keep_alive_pipelining_and_chunked_requests) {
  Server s;
  HttpClient c(s.port);
  REQUIRE(c.connected());
  // Pipelined: two requests in one write, answered in order on one connection.
  c.send_raw("GET /health HTTP/1.1\r\nHost: t\r\n\r\nGET /v1/models HTTP/1.1\r\nHost: t\r\n\r\n");
  HttpResponse a = c.read_response();
  HttpResponse b = c.read_response();
  CHECK_EQ(a.status, 200);
  CHECK_EQ(a.body, std::string(R"({"status":"ok"})"));
  CHECK_EQ(b.status, 200);
  CHECK(b.body.find("\"list\"") != std::string::npos);
  // A chat request on the same connection, then a streamed one.
  CHECK_EQ(c.request("POST", "/v1/chat/completions", chat()).status, 200);
  HttpResponse st = c.request("POST", "/v1/chat/completions", chat(R"("stream":true)"));
  CHECK_EQ(st.status, 200);
  CHECK(read_stream(st).done);
  // Chunked request body with Expect: 100-continue.
  const std::string body = chat();
  c.send_raw("POST /v1/chat/completions HTTP/1.1\r\nHost: t\r\nContent-Type: application/json\r\n"
             "Transfer-Encoding: chunked\r\nExpect: 100-continue\r\n\r\n");
  const std::string interim = c.read_until("\r\n\r\n", 1, 2000);
  CHECK(interim.compare(0, 25, "HTTP/1.1 100 Continue\r\n\r\n") == 0);
  char size[16];
  std::snprintf(size, sizeof(size), "%zx\r\n", body.size() - 10);
  c.send_raw(size + body.substr(0, body.size() - 10) + "\r\n");
  std::snprintf(size, sizeof(size), "%x\r\n", 10);
  c.send_raw(size + body.substr(body.size() - 10) + "\r\n0\r\n\r\n");
  HttpResponse chunked = c.read_response();
  CHECK_EQ(chunked.status, 200);
  CHECK_EQ(str(at(at(at(parse_or_fail(chunked.body), "choices").as_array()[0], "message"), "content")),
           std::string(kAnswer));
  // Connection: close is honoured.
  HttpResponse last = c.request("GET", "/health", "", {{"Connection", "close"}});
  CHECK_EQ(*last.header("connection"), std::string("close"));
  CHECK(c.wait_closed(2000));
}

TEST(api_http10_streaming_is_close_delimited) {
  Server s;
  HttpClient c(s.port);
  const std::string body = chat(R"("stream":true)");
  c.send_raw("POST /v1/chat/completions HTTP/1.0\r\nContent-Type: application/json\r\nContent-Length: " +
             std::to_string(body.size()) + "\r\n\r\n" + body);
  HttpResponse r = c.read_response();
  CHECK_EQ(r.status, 200);
  CHECK(r.header("transfer-encoding") == nullptr);
  Stream st = read_stream(r);
  CHECK(st.done);
  CHECK_EQ(st.content, std::string(kAnswer));
}

TEST(api_images) {
  ApiServerOptions o = test_options();
  Server s(fast_engine(), o);
  auto with_image = [](const std::string& url) {
    return R"({"model":"2stroke-mock","messages":[{"role":"user","content":[{"type":"text","text":"what is this"},
        {"type":"image_url","image_url":{"url":")" +
           url + R"("}}]}]})";
  };
  auto prompt_tokens = [](const HttpResponse& r) {
    int64_t n = -1;
    at(at(parse_or_fail(r.body), "usage"), "prompt_tokens").get_int64(&n);
    return n;
  };
  const std::string png = "data:image/png;base64," + base64_encode(stub::fake_png(100, 60));
  HttpResponse ok = s.post("/v1/chat/completions", with_image(png));
  REQUIRE(ok.status == 200);
  HttpResponse text_only = s.post("/v1/chat/completions",
                                  R"({"model":"2stroke-mock","messages":[{"role":"user","content":[{"type":"text","text":"what is this"}]}]})");
  REQUIRE(text_only.status == 200);
  // ceil(60/40) * ceil(100/40) = 6 placeholders, plus the stub's 3 framing tokens.
  CHECK_EQ(prompt_tokens(ok) - prompt_tokens(text_only), 9);

  HttpResponse bad = s.post("/v1/chat/completions", with_image("data:image/png;base64," + base64_encode("not a png")));
  CHECK_EQ(bad.status, 400);
  CHECK_EQ(str(at(at(parse_or_fail(bad.body), "error"), "param")), std::string("messages[0].content[1].image_url"));
  CHECK_EQ(s.post("/v1/chat/completions", with_image("data:text/plain;base64,aGk=")).status, 400);
  CHECK_EQ(s.post("/v1/chat/completions", with_image("data:image/png;base64,@@@@")).status, 400);
  HttpResponse url = s.post("/v1/chat/completions", with_image("http://example.com/cat.png"));
  CHECK_EQ(url.status, 400);
  CHECK(str(at(at(parse_or_fail(url.body), "error"), "message")).find("disabled") != std::string::npos);
  HttpResponse huge = s.post("/v1/chat/completions",
                             with_image("data:image/png;base64," + base64_encode(stub::fake_png(20000, 20000))));
  CHECK_EQ(huge.status, 400);

  // With URL fetching enabled (and an injected fetcher instead of the network).
  ApiServerOptions fo = test_options();
  fo.allow_image_urls = true;
  std::atomic<int> fetches{0};
  fo.fetch_image = [&](const std::string& u, size_t) -> Result<std::string> {
    ++fetches;
    if (u == "http://images.test/cat.png") return stub::fake_png(40, 40);
    return not_found("no such image");
  };
  Server f(fast_engine(), fo);
  CHECK_EQ(f.post("/v1/chat/completions", with_image("http://images.test/cat.png")).status, 200);
  CHECK_EQ(f.post("/v1/chat/completions", with_image("http://images.test/dog.png")).status, 400);
  CHECK_EQ(fetches.load(), 2);
  // The default fetcher refuses https (no TLS).
  ApiServerOptions ho = test_options();
  ho.allow_image_urls = true;
  Server h(fast_engine(), ho);
  HttpResponse https = h.post("/v1/chat/completions", with_image("https://example.com/cat.png"));
  CHECK_EQ(https.status, 400);
  CHECK(str(at(at(parse_or_fail(https.body), "error"), "message")).find("TLS") != std::string::npos);
}

// Images are decoded under the request's token budget: together they must fit the context cap, and
// an image over what is left is rejected from its header (stub decode: before pixel memory).
TEST(api_images_fit_the_context) {
  engine::MockEngineOptions eo = fast_engine();
  eo.max_context = 100;
  Server s(eo, test_options());
  auto with_images = [](const std::vector<std::string>& pngs) {
    std::string parts = R"({"type":"text","text":"what is this"})";
    for (const std::string& p : pngs)
      parts += R"(,{"type":"image_url","image_url":{"url":"data:image/png;base64,)" + base64_encode(p) + R"("}})";
    return R"({"model":"2stroke-mock","messages":[{"role":"user","content":[)" + parts + "]}]}";
  };
  // 40 x 400 px = 10 tokens each: 3 fit in 100 with the text, 11 do not.
  const std::string p = stub::fake_png(400, 40);
  CHECK_EQ(s.post("/v1/chat/completions", with_images({p, p, p})).status, 200);
  HttpResponse many = s.post("/v1/chat/completions", with_images(std::vector<std::string>(11, p)));
  CHECK_EQ(many.status, 400);
  CHECK(str(at(at(parse_or_fail(many.body), "error"), "message")).find("context") != std::string::npos);
  // One image of 440 x 400 px (110 tokens) is over the cap by its header alone.
  HttpResponse big = s.post("/v1/chat/completions", with_images({stub::fake_png(440, 400)}));
  CHECK_EQ(big.status, 400);
  CHECK(str(at(at(parse_or_fail(big.body), "error"), "message")).find("must fit the context") != std::string::npos);
}

// The server names itself in the Server header and in /metrics, unless the operator turns it off.
TEST(api_server_name) {
  for (bool on : {true, false}) {
    ApiServerOptions o = test_options();
    o.http.name_server = on;
    Server s(fast_engine(), o);
    const HttpResponse m = s.get("/metrics");
    REQUIRE(m.status == 200);
    const std::string info = std::string("twostroke_build_info{version=\"") + kVersion + "\"} 1\n";
    CHECK_EQ(m.body.find(info) != std::string::npos, on);
    CHECK_EQ(m.body.find("build_info") != std::string::npos, on);
    for (const HttpResponse& r : {m, s.get("/health"), s.get("/nothing"), s.post("/v1/chat/completions", chat())}) {
      CHECK_EQ(r.header("server") != nullptr, on);
      if (on && r.header("server")) CHECK_EQ(*r.header("server"), std::string("2stroke"));
    }
    const HttpResponse c = s.post("/v1/chat/completions", chat());
    CHECK_EQ(str(at(parse_or_fail(c.body), "system_fingerprint")), std::string("2stroke-") + kVersion);
  }
}

TEST(api_metrics) {
  Server s;
  CHECK_EQ(s.post("/v1/chat/completions", chat()).status, 200);
  CHECK_EQ(read_stream(s.post("/v1/chat/completions", chat(R"("stream":true)"))).done, true);
  // The server counts a request after it sent the response (status, duration), so the client can be faster.
  HttpResponse m;
  CHECK(wait_for([&] {
    m = s.get("/metrics");
    return m.status != 200 ||
           m.body.find("twostroke_http_requests_total{route=\"/v1/chat/completions\",code=\"200\"} 2") != std::string::npos;
  }));
  REQUIRE(m.status == 200);
  CHECK(m.header("content-type")->find("text/plain") == 0);
  const std::string& t = m.body;
  for (const char* needle :
       {"twostroke_http_requests_total{route=\"/v1/chat/completions\",code=\"200\"} 2",
        "# TYPE twostroke_time_to_first_token_seconds histogram", "twostroke_time_to_first_token_seconds_count 2",
        "twostroke_time_to_first_token_seconds_bucket{le=\"+Inf\"} 2", "twostroke_inter_token_latency_seconds_count",
        "twostroke_queue_depth 0", "twostroke_active_requests 0", "twostroke_requests_finished_total{reason=\"stop\"} 2",
        "twostroke_open_connections ", "twostroke_completion_tokens_total "}) {
    if (t.find(needle) == std::string::npos) test::report_failure(__FILE__, __LINE__, std::string("missing: ") + needle);
  }
  CHECK_EQ(s.api.metrics().completion_tokens(), 2 * (engine::MockEngine::default_script().size() - 1));
  CHECK_GT(s.api.metrics().prompt_tokens(), 0u);
  CHECK_EQ(s.api.metrics().inter_token().count(), 2 * (engine::MockEngine::default_script().size() - 2));
  // Every line is a comment or "name[{labels}] value".
  size_t pos = 0;
  while (pos < t.size()) {
    const size_t end = t.find('\n', pos);
    REQUIRE(end != std::string::npos);
    const std::string line = t.substr(pos, end - pos);
    CHECK(line.empty() || line[0] == '#' || line.find(' ') != std::string::npos);
    pos = end + 1;
  }
}

TEST(api_connection_limit_and_timeouts) {
  ApiServerOptions o = test_options();
  o.http.max_connections = 1;
  o.http.header_timeout_ms = 300;
  o.http.idle_timeout_ms = 600;
  Server s(fast_engine(), o);
  HttpClient first(s.port);
  first.send_raw("GET /hea");  // occupies the only slot with a partial request
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  HttpResponse second = http_request(s.port, "GET", "/health");
  CHECK_EQ(second.status, 503);
  // The partial request times out with 408.
  HttpResponse timed_out = first.read_response(3000);
  CHECK_EQ(timed_out.status, 408);
  CHECK(first.wait_closed(2000));
  CHECK(wait_for([&] { return http_request(s.port, "GET", "/health").status == 200; }));
  // An idle keep-alive connection is closed after idle_timeout_ms.
  // (The previous connection's slot frees asynchronously, so retry until one is accepted.)
  std::unique_ptr<HttpClient> idle;
  CHECK(wait_for([&] {
    idle = std::make_unique<HttpClient>(s.port);
    return idle->request("GET", "/health").status == 200;
  }));
  Timer t;
  CHECK(idle->wait_closed(3000));
  CHECK_GT(t.elapsed_ms(), 300.0);
}

TEST(api_silent_new_connection_gets_header_timeout) {
  // A connection that never sends a byte must not hold its slot for the keep-alive idle timeout.
  ApiServerOptions o = test_options();
  o.http.header_timeout_ms = 200;
  o.http.idle_timeout_ms = 30000;
  Server s(fast_engine(), o);
  HttpClient silent(s.port);
  Timer t;
  CHECK(silent.wait_closed(5000));
  CHECK_LT(t.elapsed_ms(), 5000.0);
  // After one request, the keep-alive wait is idle_timeout again (still open after the header timeout).
  HttpClient kept(s.port);
  CHECK_EQ(kept.request("GET", "/health").status, 200);
  CHECK(!kept.wait_closed(600));
}

TEST(api_concurrent_streams) {
  engine::MockEngineOptions eo = fast_engine();
  eo.max_active = 4;  // the rest queue
  Server s(eo);
  constexpr int kClients = 12;
  std::vector<std::thread> threads;
  std::atomic<int> good{0};
  for (int i = 0; i < kClients; ++i) {
    threads.emplace_back([&, i] {
      const std::string extra = i % 2 ? R"("stream":true)" : R"("max_tokens":1000)";
      HttpResponse r = s.post("/v1/chat/completions", chat(extra));
      if (r.status != 200) return;
      if (i % 2) {
        Stream st = read_stream(r);
        if (st.done && st.content == kAnswer) ++good;
      } else {
        json::Value v = parse_or_fail(r.body);
        if (str(at(at(at(v, "choices").as_array()[0], "message"), "content")) == kAnswer) ++good;
      }
    });
  }
  for (auto& t : threads) t.join();
  CHECK_EQ(good.load(), kClients);
}

TEST(api_engine_shutdown_mid_stream) {
  engine::MockEngineOptions eo;
  eo.decode_interval_ms = 20;
  Server s(eo);
  std::thread killer([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    s.engine.shutdown();
  });
  Stream st = read_stream(s.post("/v1/chat/completions", chat(R"("stream":true)")));
  killer.join();
  CHECK_EQ(st.status, 200);
  REQUIRE(!st.events.empty());
  CHECK(at(st.events.back(), "error").is_object());
  CHECK(st.done);
  // New requests are refused with 503.
  CHECK_EQ(s.post("/v1/chat/completions", chat()).status, 503);
}

// ---- reasoning controls ---------------------------------

namespace {

// Thinking-body tokens of the mock's default reply: from <|content_thinking|> to <|end_message|>.
int default_reasoning_tokens() {
  int n = 0;
  bool in = false;
  for (engine::TokenId id : engine::MockEngine::default_script()) {
    if (id == 200008) {
      in = true;
    } else if (id == 200010) {
      in = false;
    } else if (in) {
      ++n;
    }
  }
  return n;
}

int64_t reasoning_tokens(const json::Value& usage) {
  int64_t n = -1;
  if (!at(at(usage, "completion_tokens_details"), "reasoning_tokens").get_int64(&n)) return -1;
  return n;
}

struct CaptureServer {
  testing::CaptureEngine engine;
  stub::StubTokenizer tokenizer;
  ApiServer api;
  int port = 0;
  explicit CaptureServer(ApiServerOptions so = test_options(), engine::MockEngineOptions eo = fast_engine())
      : engine(eo), api(engine, tokenizer, so) {
    REQUIRE_OK(api.start());
    port = api.port();
  }
  ~CaptureServer() {
    api.stop(1000);
    engine.shutdown();
  }
  HttpResponse post(const std::string& body) { return http_request(port, "POST", "/v1/chat/completions", body); }
};

std::vector<std::string> keys(const json::Value& v) {
  std::vector<std::string> out;
  if (v.is_object())
    for (const json::Member& m : v.as_object()) out.push_back(m.key);
  return out;
}

}  // namespace

TEST(api_reasoning_tokens_in_usage) {
  Server s;
  const int expected = default_reasoning_tokens();
  REQUIRE(expected > 0);
  json::Value v = parse_or_fail(s.post("/v1/chat/completions", chat()).body);
  CHECK_EQ(reasoning_tokens(at(v, "usage")), static_cast<int64_t>(expected));
  int64_t completion = 0;
  CHECK(at(at(v, "usage"), "completion_tokens").get_int64(&completion) && completion > expected);
  // The include_usage chunk.
  Stream st = read_stream(s.post("/v1/chat/completions", chat(R"("stream":true,"stream_options":{"include_usage":true})")));
  REQUIRE(st.done);
  CHECK_EQ(reasoning_tokens(at(st.events.back(), "usage")), static_cast<int64_t>(expected));
  // Excluded reasoning is still counted.
  json::Value ex = parse_or_fail(s.post("/v1/chat/completions", chat(R"("reasoning":{"exclude":true})")).body);
  CHECK_EQ(reasoning_tokens(at(ex, "usage")), static_cast<int64_t>(expected));
  // The legacy completions endpoint has no completion_tokens_details.
  json::Value c = parse_or_fail(s.post("/v1/completions", R"({"model":"2stroke-mock","prompt":"hi","max_tokens":5})").body);
  CHECK(at(c, "usage").is_object());
  CHECK(at(c, "usage").find("completion_tokens_details") == nullptr);
  // Reasoning fields on /v1/completions are ignored (logged once), never an error.
  CHECK_EQ(s.post("/v1/completions", R"({"model":"2stroke-mock","prompt":"hi","max_tokens":5,"thinking":{"type":"disabled"}})").status, 200);
}

TEST(api_reasoning_default_traffic_shape) {
  // No reasoning field: the response has today's keys; usage gains only completion_tokens_details.
  Server s;
  json::Value v = parse_or_fail(s.post("/v1/chat/completions", chat()).body);
  const json::Value& choice = at(v, "choices").as_array()[0];
  CHECK_EQ(keys(at(choice, "message")).size(), 3u);  // role, content, reasoning_content
  CHECK_EQ(str(at(at(choice, "message"), "reasoning_content")), std::string(kReasoning));
  const std::vector<std::string> usage = keys(at(v, "usage"));
  const std::vector<std::string> want = {"prompt_tokens", "completion_tokens", "total_tokens", "prompt_tokens_details",
                                         "completion_tokens_details"};
  CHECK(usage == want);
  CHECK_EQ(at(at(v, "usage"), "completion_tokens_details").size(), 1u);
  // Streamed: the content and reasoning deltas are unchanged; no chunk but the usage one changes.
  Stream st = read_stream(s.post("/v1/chat/completions", chat(R"("stream":true)")));
  CHECK_EQ(st.content, std::string(kAnswer));
  CHECK_EQ(st.reasoning, std::string(kReasoning));
  for (const json::Value& e : st.events) CHECK(e.find("usage") == nullptr);
}

TEST(api_reasoning_spec_reaches_the_engine) {
  CaptureServer s;
  // Default traffic: the default spec and today's derived max_tokens (cap - prompt, no default limit).
  json::Value v = parse_or_fail(s.post(chat()).body);
  int64_t prompt = 0;
  REQUIRE(at(at(v, "usage"), "prompt_tokens").get_int64(&prompt));
  engine::Request r = s.engine.last();
  CHECK(r.reasoning.mode == engine::ReasoningSpec::Mode::kOn);
  CHECK_EQ(r.reasoning.budget_tokens, 0);
  CHECK(r.reasoning.include);
  CHECK_EQ(r.sampling.max_tokens, static_cast<int>(8192 - prompt));
  const std::vector<engine::TokenId> default_prompt = r.prompt;
  // Off (hint, the default until the go/no-go): effort 0 in the prompt, the reasoning still shown.
  v = parse_or_fail(s.post(chat(R"("chat_template_kwargs":{"enable_thinking":false})")).body);
  r = s.engine.last();
  CHECK(r.reasoning.mode == engine::ReasoningSpec::Mode::kOff);
  CHECK_EQ(r.reasoning.effort, 0.0);
  CHECK(r.prompt != default_prompt);
  const std::vector<engine::TokenId> off_prompt = r.prompt;
  s.post(chat(R"("reasoning_effort":"none")"));
  CHECK(s.engine.last().prompt == off_prompt);  // off renders exactly like "none"
  CHECK(s.engine.last().reasoning.mode == engine::ReasoningSpec::Mode::kOn);
  // A budget does not change the prompt; it reaches the engine.
  s.post(chat(R"("thinking_budget":100,"max_tokens":4096)"));
  r = s.engine.last();
  CHECK(r.prompt == default_prompt);
  CHECK_EQ(r.reasoning.budget_tokens, 100);
  CHECK_EQ(r.sampling.max_tokens, 4096);
  // B = M - 1 from the client: clamped to M - 5 - R.
  s.post(chat(R"("thinking":{"type":"enabled","budget_tokens":4095},"max_tokens":4096)"));
  CHECK_EQ(s.engine.last().reasoning.budget_tokens, 4096 - 5 - 1024);
  // A budget with no client limit derives max_tokens (here cap - prompt bounds it).
  s.post(chat(R"("reasoning":{"max_tokens":20000})"));
  r = s.engine.last();
  CHECK_EQ(r.sampling.max_tokens, static_cast<int>(8192 - prompt));
  CHECK_EQ(r.reasoning.budget_tokens, static_cast<int>(8192 - prompt) - 5 - 1024);
  // B' < 1 with a soft off: the smallest budget, nothing banned from the start.
  s.post(chat(R"("thinking_budget":3,"max_tokens":8)"));
  r = s.engine.last();
  CHECK(r.reasoning.mode == engine::ReasoningSpec::Mode::kOn);
  CHECK_EQ(r.reasoning.budget_tokens, 1);
  CHECK(r.prompt == default_prompt);
  // With --reasoning-off=true-zero: ban and guard, with the prompt as rendered.
  ApiServerOptions hard = test_options();
  hard.reasoning.hard_off = true;
  CaptureServer sh(hard);
  sh.post(chat(R"("thinking_budget":3,"max_tokens":8)"));
  r = sh.engine.last();
  CHECK(r.reasoning.mode == engine::ReasoningSpec::Mode::kHardOff);
  CHECK_EQ(r.reasoning.budget_tokens, 0);
  CHECK(r.prompt == default_prompt);
  // include = false.
  s.post(chat(R"("include_reasoning":false)"));
  CHECK(!s.engine.last().reasoning.include);
}

TEST(api_reasoning_exclude_hides_text_and_logprobs) {
  Server s;
  json::Value v = parse_or_fail(s.post("/v1/chat/completions", chat(R"("reasoning":{"exclude":true},"logprobs":true)")).body);
  const json::Value& choice = at(v, "choices").as_array()[0];
  CHECK(at(choice, "message").find("reasoning_content") == nullptr);
  CHECK_EQ(str(at(at(choice, "message"), "content")), std::string(kAnswer));
  // Thinking tokens never reach logprobs.content, also with no reasoning delta to clear them.
  CHECK_EQ(at(at(choice, "logprobs"), "content").size(), 26u);
  Stream st = read_stream(s.post("/v1/chat/completions", chat(R"("include_reasoning":false,"stream":true,"logprobs":true)")));
  CHECK_EQ(st.reasoning, std::string());
  CHECK_EQ(st.content, std::string(kAnswer));
  size_t entries = 0;
  for (const json::Value& e : st.events) {
    const json::Value& c = at(e, "choices");
    if (!c.is_array() || c.size() != 1) continue;
    entries += at(at(c.as_array()[0], "logprobs"), "content").size();
  }
  CHECK_EQ(entries, 26u);
}

TEST(api_reasoning_hard_off_hides_reasoning) {
  // --reasoning-off=true-zero: an explicit off vote bans thinking in the engine, and the server drops any
  // reasoning text (defence in depth).
  ApiServerOptions so = test_options();
  so.reasoning.hard_off = true;
  CaptureServer s(so);
  json::Value v = parse_or_fail(s.post(chat(R"("thinking":{"type":"disabled"})")).body);
  CHECK(s.engine.last().reasoning.mode == engine::ReasoningSpec::Mode::kHardOff);
  CHECK(at(at(v, "choices").as_array()[0], "message").find("reasoning_content") == nullptr);
  CHECK_EQ(str(at(at(at(v, "choices").as_array()[0], "message"), "content")), std::string(kAnswer));
  CHECK_EQ(reasoning_tokens(at(v, "usage")), static_cast<int64_t>(0));
  CHECK(s.engine.last().reasoning.chat);
  CHECK(s.engine.last().reasoning.tool_names.empty());
  Stream st = read_stream(s.post(
      chat(R"("chat_template_kwargs":{"enable_thinking":false},"stream":true,"stream_options":{"include_usage":true})")));
  REQUIRE(st.done);
  CHECK_EQ(st.reasoning, std::string());
  CHECK_EQ(st.content, std::string(kAnswer));
  CHECK_EQ(st.finish_reason, std::string("stop"));
  CHECK_EQ(reasoning_tokens(at(st.events.back(), "usage")), static_cast<int64_t>(0));
  // "none" stays soft.
  v = parse_or_fail(s.post(chat(R"("reasoning_effort":"none")")).body);
  CHECK(s.engine.last().reasoning.mode == engine::ReasoningSpec::Mode::kOn);
  CHECK_EQ(str(at(at(at(v, "choices").as_array()[0], "message"), "reasoning_content")), std::string(kReasoning));
}

TEST(api_reasoning_strict_conflicts) {
  ApiServerOptions so = test_options();
  so.reasoning.strict = true;
  CaptureServer s(so);
  HttpResponse r = s.post(chat(R"("reasoning_effort":"high","chat_template_kwargs":{"enable_thinking":false})"));
  CHECK_EQ(r.status, 400);
  const json::Value e = at(parse_or_fail(r.body), "error");
  CHECK_EQ(str(at(e, "type")), std::string("invalid_request_error"));
  CHECK_EQ(str(at(e, "code")), std::string("reasoning_conflict"));
  CHECK_EQ(str(at(e, "param")), std::string("chat_template_kwargs.enable_thinking"));
  // A request budget B >= M - 5 is a 400 in strict mode.
  r = s.post(chat(R"("thinking_budget":100,"max_tokens":105)"));
  CHECK_EQ(r.status, 400);
  CHECK_EQ(str(at(at(parse_or_fail(r.body), "error"), "param")), std::string("thinking_budget"));
  CHECK_EQ(s.engine.submitted(), 0);
  // Agreeing fields are fine.
  CHECK_EQ(s.post(chat(R"("reasoning_effort":"max","reasoning":{"effort":"xhigh","enabled":true})")).status, 200);
  // Lenient (the default): the same conflict resolves, off wins.
  CaptureServer lenient;
  CHECK_EQ(lenient.post(chat(R"("reasoning_effort":"high","chat_template_kwargs":{"enable_thinking":false})")).status, 200);
  CHECK(lenient.engine.last().reasoning.mode == engine::ReasoningSpec::Mode::kOff);
}

TEST(api_reasoning_budget_truncates_thinking) {
  Server s;
  const std::string body = R"("thinking_budget":3,"max_tokens":4096)";
  json::Value v = parse_or_fail(s.post("/v1/chat/completions", chat(body)).body);
  const json::Value& choice = at(v, "choices").as_array()[0];
  CHECK_EQ(str(at(at(choice, "message"), "reasoning_content")), std::string("The user wants"));
  CHECK_EQ(str(at(at(choice, "message"), "content")), std::string(kAnswer));
  CHECK_EQ(str(at(choice, "finish_reason")), std::string("stop"));
  CHECK_EQ(reasoning_tokens(at(v, "usage")), static_cast<int64_t>(3));
  Stream st = read_stream(
      s.post("/v1/chat/completions", chat(body + R"(,"stream":true,"stream_options":{"include_usage":true})")));
  REQUIRE(st.done);
  CHECK_EQ(st.reasoning, std::string("The user wants"));
  CHECK_EQ(st.content, std::string(kAnswer));
  CHECK_EQ(st.finish_reason, std::string("stop"));
  CHECK_EQ(reasoning_tokens(at(st.events.back(), "usage")), static_cast<int64_t>(3));
  // Excluded: no text, the count stays.
  v = parse_or_fail(s.post("/v1/chat/completions", chat(body + R"(,"include_reasoning":false)")).body);
  CHECK(at(at(v, "choices").as_array()[0], "message").find("reasoning_content") == nullptr);
  CHECK_EQ(reasoning_tokens(at(v, "usage")), static_cast<int64_t>(3));
  const std::string m = s.get("/metrics").body;
  CHECK(m.find("twostroke_reasoning_requests_total{mode=\"on\",budget=\"1\"} 3") != std::string::npos);
  CHECK(m.find("twostroke_reasoning_forced_close_total 3") != std::string::npos);
  CHECK(m.find("twostroke_reasoning_tokens_total 9") != std::string::npos);
  CHECK(m.find("twostroke_spec_rounds_skipped_reasoning_total 0") != std::string::npos);
}

TEST(api_reasoning_oversize_budget_still_answers) {
  // B = M - 1 from the client and a model that would think past the limit: the clamp leaves room to answer.
  engine::MockEngineOptions eo = fast_engine();
  eo.script = {200001, 200008};
  for (int i = 0; i < 500; ++i) eo.script.push_back(1000 + i % 7);
  for (int id : {200010, 200001, 200004, 1007, 1008, 200010, 200006}) eo.script.push_back(id);
  Server s(eo);
  json::Value v = parse_or_fail(s.post("/v1/chat/completions", chat(R"("thinking_budget":59,"max_tokens":60)")).body);
  const json::Value& choice = at(v, "choices").as_array()[0];
  CHECK_EQ(str(at(at(choice, "message"), "content")), std::string("Hello!"));
  CHECK_EQ(str(at(choice, "finish_reason")), std::string("stop"));
  CHECK_EQ(reasoning_tokens(at(v, "usage")), static_cast<int64_t>(60 - 5 - 30));
  // No budget: the reply is all thinking and ends at the limit.
  v = parse_or_fail(s.post("/v1/chat/completions", chat(R"("max_tokens":60)")).body);
  CHECK_EQ(str(at(at(v, "choices").as_array()[0], "finish_reason")), std::string("length"));
}

TEST(api_reasoning_hard_off_keeps_tool_calls) {
  engine::MockEngineOptions eo = fast_engine();
  eo.script = stub::tool_call_script("get_weather", R"({"city":"Paris"})");  // thinking, then the call
  ApiServerOptions so = test_options();
  so.reasoning.hard_off = true;
  const std::string tools =
      R"("tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object"}}}])";
  for (const char* extra : {R"("thinking":{"type":"disabled"})", R"("thinking_budget":1,"max_tokens":2000)"}) {
    CaptureServer s(so, eo);
    json::Value v = parse_or_fail(s.post(chat(tools + "," + extra)).body);
    CHECK_EQ(s.engine.last().reasoning.tool_names.size(), static_cast<size_t>(1));
    const json::Value& choice = at(v, "choices").as_array()[0];
    CHECK_EQ(str(at(choice, "finish_reason")), std::string("tool_calls"));
    REQUIRE(at(at(choice, "message"), "tool_calls").size() == 1);
    CHECK_EQ(str(at(at(at(at(choice, "message"), "tool_calls").as_array()[0], "function"), "name")), std::string("get_weather"));
  }
  // tool_choice "none" disables the tools, so the guard does not allow a tool name.
  CaptureServer s(so);
  s.post(chat(tools + R"(,"tool_choice":"none")"));
  CHECK(s.engine.last().reasoning.tool_names.empty());
}

TEST(api_reasoning_chat_flag_is_chat_only) {
  CaptureServer s;
  s.post(chat());
  CHECK(s.engine.last().reasoning.chat);
  CHECK(s.engine.last().sampling.stop_ids.empty());  // the engine adds <|endoftext|> itself
  http_request(s.port, "POST", "/v1/completions", R"({"model":"2stroke-mock","prompt":"hi","max_tokens":5})");
  CHECK(!s.engine.last().reasoning.chat);
}

namespace {
std::string slurp(const std::string& path) {
  std::string out;
  if (std::FILE* f = std::fopen(path.c_str(), "r")) {
    char b[4096];
    for (size_t n; (n = std::fread(b, 1, sizeof b, f)) > 0;) out.append(b, n);
    std::fclose(f);
  }
  return out;
}
struct LogCapture {
  std::mutex mu;
  std::string text;
  LogCapture() {
    set_log_sink([this](LogLevel, const std::string& line) {
      std::lock_guard<std::mutex> lock(mu);
      text += line + "\n";
    });
  }
  ~LogCapture() {
    set_log_sink(nullptr);
    set_log_requests(false);
  }
  std::string get() {
    std::lock_guard<std::mutex> lock(mu);
    return text;
  }
};
}  // namespace

TEST(api_debug_log_is_off_by_default) {
  // Even at the trace level: no line per request, and no request or reply text. The server is stopped before the check,
  // because a line can come after the reply was sent.
  const LogLevel level = log_level();
  set_log_level(LogLevel::kTrace);
  auto traffic = [](bool request_lines) {
    LogCapture cap;
    set_log_requests(request_lines);
    {
      CaptureServer s;
      std::string body = chat(R"("thinking":{"type":"zzz"})");
      const size_t at = body.find("\"content\":\"");
      REQUIRE(at != std::string::npos);
      body.insert(at + 11, "SECRETPROMPT ");
      const HttpResponse ok = s.post(body);
      CHECK_EQ(ok.status, 200);
      CHECK(ok.body.find(kAnswer) != std::string::npos);
      CHECK(!s.engine.last().prompt.empty());
      CHECK_EQ(s.post(R"({"messages":"SECRETPROMPT"})").status, 400);
      CHECK_EQ(s.post("SECRETPROMPT").status, 400);
      CHECK_EQ(http_request(s.port, "POST", "/v1/completions", R"({"model":"nope","prompt":"SECRETPROMPT"})").status / 100, 4);
    }
    return cap.get();
  };
  const std::string off = traffic(false), on = traffic(true);
  set_log_level(level);
  for (const char* line : {"reasoning mode=", "http: POST", "unknown thinking.type"}) {
    CHECK(off.find(line) == std::string::npos);
    CHECK(on.find(line) != std::string::npos);  // the same traffic does reach these lines
  }
  for (const std::string& text : {off, on}) {
    CHECK(text.find("SECRETPROMPT") == std::string::npos);
    CHECK(text.find("streaming one token") == std::string::npos);
  }
}

TEST(api_debug_log_flags_and_content_file) {
  char dir[] = "/tmp/ts-debuglog-XXXXXX";
  REQUIRE(::mkdtemp(dir) != nullptr);
  const std::string path = std::string(dir) + "/content.jsonl", link = std::string(dir) + "/link", open_file = std::string(dir) + "/open";
  LogCapture cap;
  std::shared_ptr<ContentLog> log;
  auto setup = [&](const char* mode, const std::string& file) {
    Config cfg;
    if (mode) cfg.set("debug-log", mode);
    if (!file.empty()) cfg.set("debug-log-file", file);
    return setup_debug_log(cfg, &log);
  };
  CHECK_OK(setup(nullptr, ""));
  CHECK(!log && !log_requests());
  CHECK_OK(setup("true", ""));  // a bare --debug-log
  CHECK(!log && log_requests());
  CHECK_OK(setup("off", ""));
  CHECK(!log_requests());
  CHECK(!setup("content", "").is_ok());
  CHECK(!setup("metadata", path).is_ok());
  CHECK(!setup("everything", "").is_ok());
  CHECK(!setup("content", std::string(dir)).is_ok());  // a directory
  REQUIRE(::symlink(path.c_str(), link.c_str()) == 0);
  CHECK(!setup("content", link).is_ok());
  std::fclose(std::fopen(open_file.c_str(), "w"));
  REQUIRE(::chmod(open_file.c_str(), 0644) == 0);
  CHECK(!setup("content", open_file).is_ok());
  CHECK(!log && !log_requests());
  REQUIRE_OK(setup("content", path));
  REQUIRE(log != nullptr);
  CHECK(cap.get().find("PROMPTS AND REPLIES ARE RECORDED") != std::string::npos);
  struct stat st {};
  REQUIRE(::stat(path.c_str(), &st) == 0);
  CHECK_EQ(static_cast<int>(st.st_mode & 0777), 0600);
  {
    ApiServerOptions so = test_options();
    so.content_log = log;
    so.api_key = "KEYVALUE";
    CaptureServer s(so);
    auto send = [&](const std::string& body, const std::string& key) {
      return http_request(s.port, "POST", "/v1/chat/completions", body, {{"Authorization", "Bearer " + key}});
    };
    CHECK_EQ(send(R"({"model":"mock","messages":[{"role":"user","content":"UNAUTHORIZED"}]})", "bad").status, 401);
    CHECK_EQ(send(chat(), "KEYVALUE").status, 200);
    CHECK_EQ(send(chat(R"("stream":true)"), "KEYVALUE").status, 200);
  }
  log.reset();
  const std::string text = slurp(path);
  CHECK(text.find("UNAUTHORIZED") == std::string::npos);
  CHECK(text.find("KEYVALUE") == std::string::npos);
  CHECK_EQ(std::count(text.begin(), text.end(), '\n'), 2);
  const json::Value first = parse_or_fail(text.substr(0, text.find('\n')));
  CHECK_EQ(str(at(first, "request")), chat());
  CHECK(str(at(first, "reply")).find(kAnswer) != std::string::npos);
  CHECK(text.find("data: [DONE]") != std::string::npos);
  CHECK_EQ(std::system((std::string("rm -r ") + dir).c_str()), 0);
}
