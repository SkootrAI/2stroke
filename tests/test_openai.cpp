// OpenAI request mapping (src/server/openai.h) and image URL helpers (src/server/media.h).
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <string>
#include <thread>
#include <vector>

#include "core/env.h"
#include "core/test.h"
#include "server/json.h"
#include "server/media.h"
#include "server/openai.h"

using namespace ts;
using namespace ts::server;

namespace {

json::Value J(const std::string& text) {
  auto r = json::parse(text);
  if (!r.is_ok()) {
    test::report_failure(__FILE__, __LINE__, "bad test JSON: " + r.status().to_string());
    return json::Value();
  }
  return *r;
}

MappingLimits limits() {
  MappingLimits l;
  l.vocab_size = 201024;
  return l;
}

// Parses a chat request; returns the error ("" on success) and its param through *param.
std::string chat_error(const std::string& body, std::string* param = nullptr, ChatRequest* out = nullptr) {
  ChatRequest req;
  ApiError err;
  const bool ok = parse_chat_request(J(body), limits(), &req, &err);
  if (out) *out = req;
  if (param) *param = err.param;
  return ok ? std::string() : err.message;
}

std::string completion_error(const std::string& body, std::string* param = nullptr, CompletionRequest* out = nullptr) {
  CompletionRequest req;
  ApiError err;
  const bool ok = parse_completion_request(J(body), limits(), &req, &err);
  if (out) *out = req;
  if (param) *param = err.param;
  return ok ? std::string() : err.message;
}

const char kMin[] = R"({"model":"m","messages":[{"role":"user","content":"hi"}])";
std::string with(const std::string& extra) { return std::string(kMin) + "," + extra + "}"; }

}  // namespace

TEST(openai_minimal_chat) {
  ChatRequest r;
  CHECK_EQ(chat_error(std::string(kMin) + "}", nullptr, &r), std::string());
  CHECK_EQ(r.model, std::string("m"));
  REQUIRE(r.messages.size() == 1);
  CHECK(r.messages[0].role == text::Role::kUser);
  CHECK_EQ(r.messages[0].content, std::string("hi"));
  CHECK(!r.stream);
  CHECK(!r.sampling.max_tokens_given);
  CHECK(r.constraint.kind == engine::ConstraintSpec::Kind::kNone);
}

TEST(openai_roles_and_content_forms) {
  ChatRequest r;
  const std::string body = R"({"model":"m","messages":[
    {"role":"developer","content":"be brief"},
    {"role":"system","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]},
    {"role":"user","name":"matt","content":[{"type":"text","text":"look"},
        {"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA","detail":"high"}},
        {"type":"image_url","image_url":"http://example.com/x.png"}]},
    {"role":"assistant","content":null,"reasoning_content":"think",
        "tool_calls":[{"id":"call_1","type":"function","function":{"name":"f","arguments":"{\"a\":1}"}},
                      {"id":"call_2","function":{"name":"g","arguments":{"b":2}}}]},
    {"role":"tool","tool_call_id":"call_1","content":"{\"ok\":true}"},
    {"role":"assistant"}
  ]})";
  REQUIRE(chat_error(body, nullptr, &r).empty());
  REQUIRE(r.messages.size() == 6);
  CHECK(r.messages[0].role == text::Role::kSystem);  // developer -> system
  CHECK_EQ(r.messages[1].content, std::string("ab"));
  CHECK(!r.messages[1].content_is_parts);
  const text::Message& u = r.messages[2];
  CHECK(u.content_is_parts);
  CHECK_EQ(u.name, std::string("matt"));
  REQUIRE(u.parts.size() == 3);
  CHECK(u.parts[1].type == text::ContentPart::Type::kImage);
  CHECK_EQ(u.parts[1].image_index, 0);
  CHECK_EQ(u.parts[2].image_index, 1);
  REQUIRE(r.images.size() == 2);
  CHECK_EQ(r.images[0].url, std::string("data:image/png;base64,AAAA"));
  CHECK_EQ(r.images[1].param, std::string("messages[2].content[2].image_url"));
  const text::Message& a = r.messages[3];
  CHECK(!a.has_content);
  CHECK_EQ(a.reasoning_content, std::string("think"));
  REQUIRE(a.tool_calls.size() == 2);
  CHECK_EQ(a.tool_calls[0].arguments_json, std::string("{\"a\":1}"));
  CHECK_EQ(a.tool_calls[1].arguments_json, std::string("{\"b\":2}"));  // object accepted too
  CHECK_EQ(r.messages[4].tool_call_id, std::string("call_1"));
  CHECK(!r.messages[5].has_content);
}

TEST(openai_message_errors) {
  std::string param;
  CHECK(!chat_error(R"({"messages":[{"role":"user","content":"x"}]})", &param).empty());
  CHECK_EQ(param, std::string("model"));
  CHECK(!chat_error(R"({"model":"m"})", &param).empty());
  CHECK_EQ(param, std::string("messages"));
  CHECK(!chat_error(R"({"model":"m","messages":[]})", &param).empty());
  CHECK(!chat_error(R"({"model":"m","messages":"hi"})", &param).empty());
  CHECK(!chat_error(R"({"model":"m","messages":[{"role":"wizard","content":"x"}]})", &param).empty());
  CHECK_EQ(param, std::string("messages[0].role"));
  CHECK(!chat_error(R"({"model":"m","messages":[{"role":"user"}]})", &param).empty());
  CHECK_EQ(param, std::string("messages[0].content"));
  CHECK(!chat_error(R"({"model":"m","messages":[{"role":"user","content":5}]})", &param).empty());
  CHECK(!chat_error(R"({"model":"m","messages":[{"role":"user","content":[{"type":"audio"}]}]})", &param).empty());
  CHECK_EQ(param, std::string("messages[0].content[0].type"));
  CHECK(!chat_error(R"({"model":"m","messages":[{"role":"user","content":[{"type":"image_url"}]}]})", &param).empty());
  CHECK(!chat_error(R"({"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x","detail":"max"}}]}]})", &param).empty());
  // Images are only accepted in user messages.
  CHECK(!chat_error(R"({"model":"m","messages":[{"role":"system","content":[{"type":"image_url","image_url":"data:,"}]}]})", &param).empty());
  CHECK_EQ(param, std::string("messages[0].content[0]"));
  CHECK(!chat_error(R"({"model":"m","messages":[{"role":"tool","content":"x"}]})", &param).empty());
  CHECK_EQ(param, std::string("messages[0].tool_call_id"));
  CHECK(!chat_error(R"({"model":"m","messages":[{"role":"assistant","tool_calls":[{"function":{"name":"f","arguments":"not json"}}]}]})", &param).empty());
  CHECK_EQ(param, std::string("messages[0].tool_calls[0].function.arguments"));
  CHECK(!chat_error(R"({"model":"m","messages":[{"role":"assistant","tool_calls":[{"function":{"name":"f","arguments":"[1]"}}]}]})", &param).empty());
  CHECK(!chat_error(R"({"model":"m","messages":[{"role":"assistant","tool_calls":[{"type":"code","function":{"name":"f"}}]}]})", &param).empty());
  CHECK(!chat_error("[1,2]").empty());
}

TEST(openai_sampling_fields) {
  ChatRequest r;
  REQUIRE(chat_error(with(R"("temperature":0,"top_p":0.5,"top_k":40,"min_p":0.05,"presence_penalty":-1.5,
      "frequency_penalty":2,"repetition_penalty":1.1,"seed":18446744073709551615,"max_tokens":10,
      "max_completion_tokens":20,"stop":["\n\n","END"],"logit_bias":{"5":-100,"200001":3.5},
      "logprobs":true,"top_logprobs":3,"n":1,"user":"u1","ignore_eos":true,"speculative":false)"),
                     nullptr, &r)
              .empty());
  const engine::SamplingParams& p = r.sampling.params;
  CHECK_EQ(p.temperature, 0.0f);
  CHECK_EQ(p.top_p, 0.5f);
  CHECK_EQ(p.top_k, 40);
  CHECK_NEAR(p.min_p, 0.05, 1e-6);
  CHECK_EQ(p.presence_penalty, -1.5f);
  CHECK_EQ(p.frequency_penalty, 2.0f);
  CHECK_NEAR(p.repetition_penalty, 1.1, 1e-6);
  CHECK(p.has_seed);
  CHECK_EQ(p.seed, static_cast<uint64_t>(18446744073709551615ull));
  CHECK_EQ(p.max_tokens, 20);  // max_completion_tokens wins
  CHECK(r.sampling.max_tokens_given);
  REQUIRE(r.sampling.stop.size() == 2);
  CHECK_EQ(r.sampling.stop[0], std::string("\n\n"));
  REQUIRE(p.logit_bias.size() == 2);
  CHECK_EQ(p.logit_bias[1].first, 200001);
  CHECK(p.logprobs);
  CHECK_EQ(p.top_logprobs, 3);
  CHECK(p.ignore_eos);
  CHECK_EQ(p.speculative, 0);
  CHECK_EQ(r.user, std::string("u1"));
  CHECK(engine::validate_sampling(p).is_ok());

  REQUIRE(chat_error(with(R"("seed":-5,"stop":"x","top_k":-1,"max_tokens":7.0)"), nullptr, &r).empty());
  CHECK_EQ(r.sampling.params.seed, static_cast<uint64_t>(-5));
  CHECK_EQ(r.sampling.stop.size(), 1u);
  CHECK_EQ(r.sampling.params.top_k, 0);
  CHECK_EQ(r.sampling.params.max_tokens, 7);
  // null means "not given".
  REQUIRE(chat_error(with(R"("temperature":null,"stop":null,"max_tokens":null,"tools":null)"), nullptr, &r).empty());
  CHECK_EQ(r.sampling.params.temperature, 1.0f);
  // Unknown fields are ignored.
  CHECK(chat_error(with(R"("frobnicate":{"deep":[1,2]},"metadata":{"a":"b"})")).empty());
}

TEST(openai_sampling_errors) {
  struct Case {
    const char* extra;
    const char* param;
  };
  const Case cases[] = {
      {R"("temperature":2.5)", "temperature"},     {R"("temperature":-0.1)", "temperature"},
      {R"("temperature":"hot")", "temperature"},   {R"("top_p":0)", "top_p"},
      {R"("top_p":1.5)", "top_p"},                 {R"("top_k":-2)", "top_k"},
      {R"("top_k":1.5)", "top_k"},                 {R"("min_p":2)", "min_p"},
      {R"("presence_penalty":3)", "presence_penalty"}, {R"("frequency_penalty":-2.1)", "frequency_penalty"},
      {R"("repetition_penalty":0)", "repetition_penalty"}, {R"("seed":1.5)", "seed"},
      {R"("top_p":1e-46)", "top_p"},               {R"("repetition_penalty":1e-46)", "repetition_penalty"},
      {R"("seed":"42")", "seed"},                  {R"("max_tokens":0)", "max_tokens"},
      {R"("max_tokens":-1)", "max_tokens"},        {R"("max_completion_tokens":"10")", "max_completion_tokens"},
      {R"("stop":5)", "stop"},                     {R"("stop":[1])", "stop"},
      {R"("stop":[""])", "stop"},                  {R"("stop":["a","b","c","d","e","f","g","h","i","j","k","l","m","n","o","p","q"])", "stop"},
      {R"("logit_bias":[1])", "logit_bias"},       {R"("logit_bias":{"abc":1})", "logit_bias"},
      {R"("logit_bias":{"999999":1})", "logit_bias"}, {R"("logit_bias":{"5":101})", "logit_bias"},
      {R"("logit_bias":{"-5":1})", "logit_bias"},  {R"("n":2)", "n"},
      {R"("logprobs":"yes")", "logprobs"},         {R"("top_logprobs":3)", "top_logprobs"},
      {R"("logprobs":true,"top_logprobs":21)", "top_logprobs"}, {R"("stream":"true")", "stream"},
      {R"("stream_options":{"include_usage":true})", "stream_options"},
      {R"("stream":true,"stream_options":{"include_usage":1})", "stream_options.include_usage"},
      {R"("user":5)", "user"},                     {R"("ignore_eos":1)", "ignore_eos"},
      {R"("speculative":1)", "speculative"},
  };
  for (const Case& c : cases) {
    std::string param;
    const std::string err = chat_error(with(c.extra), &param);
    if (err.empty()) {
      test::report_failure(__FILE__, __LINE__, std::string("accepted: ") + c.extra);
    } else if (param != c.param) {
      test::report_failure(__FILE__, __LINE__, std::string("param for ") + c.extra + ": " + param);
    }
  }
}

TEST(openai_logit_bias_ids_fit_token_ids_without_vocab_size) {
  MappingLimits l;  // vocab_size 0: unchecked, but ids must still fit an int32 TokenId
  ChatRequest req;
  ApiError err;
  CHECK(!parse_chat_request(J(with(R"("logit_bias":{"4294967295":1})")), l, &req, &err));
  CHECK_EQ(err.param, std::string("logit_bias"));
  ChatRequest ok;
  REQUIRE(parse_chat_request(J(with(R"("logit_bias":{"2147483647":1})")), l, &ok, &err));
  REQUIRE(ok.sampling.params.logit_bias.size() == 1);
  CHECK_EQ(ok.sampling.params.logit_bias[0].first, 2147483647);
}

TEST(openai_stream_options) {
  ChatRequest r;
  REQUIRE(chat_error(with(R"("stream":true,"stream_options":{"include_usage":true})"), nullptr, &r).empty());
  CHECK(r.stream);
  CHECK(r.include_usage);
  REQUIRE(chat_error(with(R"("stream":true)"), nullptr, &r).empty());
  CHECK(!r.include_usage);
}

TEST(openai_tools_and_tool_choice) {
  const std::string tools =
      R"("tools":[{"type":"function","function":{"name":"get_weather","description":"Weather",
          "parameters":{"type":"object","properties":{"city":{"type":"string"}}},"strict":true}},
          {"type":"function","function":{"name":"noop"}}])";
  ChatRequest r;
  REQUIRE(chat_error(with(tools), nullptr, &r).empty());
  REQUIRE(r.tools.size() == 2);
  CHECK_EQ(r.tools[0].name, std::string("get_weather"));
  CHECK_EQ(r.tools[0].description, std::string("Weather"));
  CHECK_EQ(r.tools[0].parameters_json, std::string(R"({"type":"object","properties":{"city":{"type":"string"}}})"));
  CHECK(r.tools[1].parameters_json.empty());

  REQUIRE(chat_error(with(tools + R"(,"tool_choice":"none")"), nullptr, &r).empty());
  CHECK(r.tools_disabled);
  REQUIRE(chat_error(with(tools + R"(,"tool_choice":"auto","parallel_tool_calls":false)"), nullptr, &r).empty());
  CHECK(r.constraint.kind == engine::ConstraintSpec::Kind::kNone);
  REQUIRE(chat_error(with(tools + R"(,"tool_choice":"required")"), nullptr, &r).empty());
  CHECK(r.constraint.kind == engine::ConstraintSpec::Kind::kToolCall);
  CHECK(r.constraint.tool_name.empty());
  REQUIRE(chat_error(with(tools + R"(,"tool_choice":{"type":"function","function":{"name":"noop"}})"), nullptr, &r).empty());
  CHECK(r.constraint.kind == engine::ConstraintSpec::Kind::kToolCall);
  CHECK_EQ(r.constraint.tool_name, std::string("noop"));

  std::string param;
  CHECK(!chat_error(with(R"("tool_choice":"required")"), &param).empty());
  CHECK(!chat_error(with(tools + R"(,"tool_choice":{"type":"function","function":{"name":"other"}})"), &param).empty());
  CHECK_EQ(param, std::string("tool_choice.function.name"));
  CHECK(!chat_error(with(tools + R"(,"tool_choice":"sometimes")"), &param).empty());
  CHECK(!chat_error(with(R"("tools":{"a":1})"), &param).empty());
  CHECK(!chat_error(with(R"("tools":[{"type":"retrieval"}])"), &param).empty());
  CHECK_EQ(param, std::string("tools[0].type"));
  CHECK(!chat_error(with(R"("tools":[{"type":"function","function":{"name":"bad name"}}])"), &param).empty());
  CHECK_EQ(param, std::string("tools[0].function.name"));
  CHECK(!chat_error(with(R"("tools":[{"type":"function","function":{"name":"a"}},{"type":"function","function":{"name":"a"}}])"), &param).empty());
  CHECK(!chat_error(with(R"("tools":[{"type":"function","function":{"name":"a","parameters":"{}"}}])"), &param).empty());
  CHECK(valid_function_name("get_weather-2"));
  CHECK(!valid_function_name(""));
  CHECK(!valid_function_name(std::string(65, 'a')));
  CHECK(!valid_function_name("a.b"));
}

TEST(openai_response_format) {
  ChatRequest r;
  REQUIRE(chat_error(with(R"("response_format":{"type":"text"})"), nullptr, &r).empty());
  CHECK(r.constraint.kind == engine::ConstraintSpec::Kind::kNone);
  REQUIRE(chat_error(with(R"("response_format":{"type":"json_object"})"), nullptr, &r).empty());
  CHECK(r.constraint.kind == engine::ConstraintSpec::Kind::kJsonObject);
  REQUIRE(chat_error(with(R"("response_format":{"type":"json_schema","json_schema":{"name":"answer","strict":true,
      "schema":{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"]}}})"),
                     nullptr, &r)
              .empty());
  CHECK(r.constraint.kind == engine::ConstraintSpec::Kind::kJsonSchema);
  CHECK_EQ(r.constraint.schema_name, std::string("answer"));
  CHECK(r.constraint.strict);
  CHECK_EQ(r.constraint.json_schema,
           std::string(R"({"type":"object","properties":{"x":{"type":"integer"}},"required":["x"]})"));
  std::string param;
  CHECK(!chat_error(with(R"("response_format":{"type":"yaml"})"), &param).empty());
  CHECK_EQ(param, std::string("response_format.type"));
  CHECK(!chat_error(with(R"("response_format":{"type":"json_schema"})"), &param).empty());
  CHECK(!chat_error(with(R"("response_format":{"type":"json_schema","json_schema":{"schema":{}}})"), &param).empty());
  CHECK_EQ(param, std::string("response_format.json_schema.name"));
  CHECK(!chat_error(with(R"("response_format":{"type":"json_schema","json_schema":{"name":"a","schema":[]}})"), &param).empty());
  CHECK(!chat_error(with(R"("response_format":"json")"), &param).empty());
}

TEST(openai_reasoning_effort) {
  ChatRequest r;
  for (const char* level : {"none", "minimal", "low", "medium", "high", "xhigh", "max", " low "}) {
    const std::string extra = std::string("\"reasoning_effort\":") + json::quote(level);
    if (!chat_error(with(extra), nullptr, &r).empty()) test::report_failure(__FILE__, __LINE__, extra);
  }
  CHECK_EQ(r.render.reasoning_effort, std::string("low"));  // trimmed
  REQUIRE(chat_error(with(R"("reasoning_effort":0.25)"), nullptr, &r).empty());
  REQUIRE(r.render.reasoning_effort_number.has_value());
  CHECK_NEAR(*r.render.reasoning_effort_number, 0.25, 1e-12);
  std::string param;
  // Case-insensitive; the template gets the lowercase key.
  REQUIRE(chat_error(with(R"("reasoning_effort":"High")"), &param, &r).empty());
  CHECK_EQ(r.render.reasoning_effort, std::string("high"));
  REQUIRE(chat_error(with(R"("reasoning_effort":" MAX ")"), &param, &r).empty());
  CHECK_EQ(r.render.reasoning_effort, std::string("max"));
  CHECK(!chat_error(with(R"("reasoning_effort":"bogus")"), &param).empty());
  CHECK_EQ(param, std::string("reasoning_effort"));
  CHECK(!chat_error(with(R"("reasoning_effort":1.0)"), &param).empty());
  CHECK(!chat_error(with(R"("reasoning_effort":-0.1)"), &param).empty());
  CHECK(!chat_error(with(R"("reasoning_effort":true)"), &param).empty());
}

TEST(openai_limits) {
  MappingLimits l = limits();
  l.max_images = 1;
  l.max_messages = 2;
  ChatRequest r;
  ApiError e;
  CHECK(!parse_chat_request(J(R"({"model":"m","messages":[{"role":"user","content":[
      {"type":"image_url","image_url":"data:,"},{"type":"image_url","image_url":"data:,"}]}]})"),
                            l, &r, &e));
  CHECK_EQ(e.http_status, 400);
  ChatRequest r2;
  CHECK(!parse_chat_request(J(R"({"model":"m","messages":[{"role":"user","content":"a"},{"role":"user","content":"b"},
      {"role":"user","content":"c"}]})"),
                            l, &r2, &e));
  CHECK_EQ(e.param, std::string("messages"));
}

TEST(openai_completion_requests) {
  CompletionRequest r;
  REQUIRE(completion_error(R"({"model":"m","prompt":"Once upon"})", nullptr, &r).empty());
  CHECK_EQ(r.prompt_text, std::string("Once upon"));
  CHECK(!r.prompt_is_tokens);
  CHECK_EQ(r.sampling.params.max_tokens, 16);  // legacy default
  CHECK_EQ(r.logprobs, -1);
  REQUIRE(completion_error(R"({"model":"m","prompt":["only one"],"max_tokens":5,"echo":true,"logprobs":2,
      "stream":true,"stream_options":{"include_usage":true},"suffix":""})",
                           nullptr, &r)
              .empty());
  CHECK_EQ(r.prompt_text, std::string("only one"));
  CHECK_EQ(r.sampling.params.max_tokens, 5);
  CHECK(r.echo);
  CHECK_EQ(r.logprobs, 2);
  CHECK(r.sampling.params.logprobs);
  CHECK_EQ(r.sampling.params.top_logprobs, 2);
  CHECK(r.include_usage);
  REQUIRE(completion_error(R"({"model":"m","prompt":[1,2,3]})", nullptr, &r).empty());
  CHECK(r.prompt_is_tokens);
  CHECK_EQ(r.prompt_tokens.size(), 3u);
  REQUIRE(completion_error(R"({"model":"m","prompt":[[7,8]]})", nullptr, &r).empty());
  CHECK_EQ(r.prompt_tokens.size(), 2u);

  std::string param;
  const char* bad[] = {
      R"({"prompt":"x"})",
      R"({"model":"m"})",
      R"({"model":"m","prompt":""})",
      R"({"model":"m","prompt":[]})",
      R"({"model":"m","prompt":["a","b"]})",
      R"({"model":"m","prompt":[[1],[2]]})",
      R"({"model":"m","prompt":[-1]})",
      R"({"model":"m","prompt":[999999999]})",
      R"({"model":"m","prompt":[1.5]})",
      R"({"model":"m","prompt":[true]})",
      R"({"model":"m","prompt":{"a":1}})",
      R"({"model":"m","prompt":"x","logprobs":21})",
      R"({"model":"m","prompt":"x","best_of":2})",
      R"({"model":"m","prompt":"x","suffix":"tail"})",
      R"({"model":"m","prompt":"x","echo":"yes"})",
      R"({"model":"m","prompt":"x","n":3})",
  };
  for (const char* b : bad)
    if (completion_error(b, &param).empty()) test::report_failure(__FILE__, __LINE__, std::string("accepted: ") + b);
}

TEST(openai_error_json_shape) {
  ApiError e = bad_request("bad thing", "messages[0]", "invalid_value");
  CHECK_EQ(json::serialize(error_json(e)),
           std::string(R"({"error":{"message":"bad thing","type":"invalid_request_error","param":"messages[0]","code":"invalid_value"}})"));
  ApiError e2 = bad_request("x");
  CHECK_EQ(json::serialize(error_json(e2)),
           std::string(R"({"error":{"message":"x","type":"invalid_request_error","param":null,"code":null}})"));
}

TEST(media_base64) {
  CHECK_EQ(*base64_decode("", 10), std::string());
  CHECK_EQ(*base64_decode("aGVsbG8=", 10), std::string("hello"));
  CHECK_EQ(*base64_decode("aGVsbG8", 10), std::string("hello"));  // padding optional
  CHECK_EQ(*base64_decode("aGVsbG8h", 10), std::string("hello!"));
  CHECK_EQ(*base64_decode("aGk=", 10), std::string("hi"));
  CHECK_EQ(*base64_decode("+/+/", 10), std::string("\xfb\xff\xbf"));
  CHECK(!base64_decode("aGVsbG8==", 10).is_ok());   // wrong padding
  CHECK(!base64_decode("aGk==", 10).is_ok());
  CHECK(!base64_decode("a", 10).is_ok());           // truncated
  CHECK(!base64_decode("aG k=", 10).is_ok());       // whitespace
  CHECK(!base64_decode("aGk-", 10).is_ok());        // URL-safe alphabet
  CHECK(!base64_decode("aGl=", 10).is_ok());        // non-zero trailing bits
  CHECK(!base64_decode("=", 10).is_ok());
  CHECK_EQ(static_cast<int>(base64_decode("aGVsbG8h", 5).status().code()),
           static_cast<int>(StatusCode::kResourceExhausted));
  std::string all;
  for (int i = 0; i < 256; ++i) all.push_back(static_cast<char>(i));
  for (size_t n = 0; n <= all.size(); n += 17) {
    const std::string part = all.substr(0, n);
    auto back = base64_decode(base64_encode(part), 1000);
    REQUIRE_OK(back);
    CHECK(*back == part);
  }
  CHECK_EQ(base64_encode("hi"), std::string("aGk="));
}

TEST(media_data_urls) {
  auto d = parse_data_url("data:image/PNG;base64,aGVsbG8=", 100);
  REQUIRE_OK(d);
  CHECK_EQ(d->media_type, std::string("image/png"));
  CHECK_EQ(d->data, std::string("hello"));
  d = parse_data_url("DATA:image/jpeg;name=a.jpg;base64,aGk=", 100);
  REQUIRE_OK(d);
  CHECK_EQ(d->media_type, std::string("image/jpeg"));
  d = parse_data_url("data:;base64,aGk=", 100);
  REQUIRE_OK(d);
  CHECK(d->media_type.empty());
  CHECK(!parse_data_url("data:image/png,raw", 100).is_ok());  // not base64
  CHECK(!parse_data_url("data:image/png;base64", 100).is_ok());
  CHECK(!parse_data_url("http://x/y.png", 100).is_ok());
  CHECK(!parse_data_url("data:image/png;base64,!!!!", 100).is_ok());
  CHECK_EQ(static_cast<int>(parse_data_url("data:image/png;base64," + std::string(4000, 'A'), 100).status().code()),
           static_cast<int>(StatusCode::kResourceExhausted));
}

TEST(media_http_fetch_rejects) {
  CHECK_EQ(static_cast<int>(http_fetch("https://example.com/a.png", 100, 100).status().code()),
           static_cast<int>(StatusCode::kUnimplemented));
  CHECK(!http_fetch("ftp://example.com/a.png", 100, 100).is_ok());
  CHECK(!http_fetch("http://", 100, 100).is_ok());
  CHECK(!http_fetch("http://user@host/x", 100, 100).is_ok());
  CHECK(!http_fetch("http://host:99999999/x", 100, 100).is_ok());
  CHECK(!http_fetch("http://ho st/x", 100, 100).is_ok());
}

namespace {

// A one-shot loopback server: accepts one connection, reads the request head, writes `reply`
// (after `delay_ms`), then closes.
class CannedServer {
 public:
  CannedServer(std::string reply, int delay_ms = 0, std::string* request_out = nullptr)
      : reply_(std::move(reply)), delay_ms_(delay_ms), request_out_(request_out) {
    fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    ::bind(fd_, reinterpret_cast<sockaddr*>(&a), sizeof(a));
    ::listen(fd_, 4);
    socklen_t len = sizeof(a);
    getsockname(fd_, reinterpret_cast<sockaddr*>(&a), &len);
    port_ = ntohs(a.sin_port);
    thread_ = std::thread([this] {
      const int c = ::accept(fd_, nullptr, nullptr);
      if (c < 0) return;
      std::string req;
      char buf[4096];
      while (req.find("\r\n\r\n") == std::string::npos) {
        const ssize_t n = ::recv(c, buf, sizeof(buf), 0);
        if (n <= 0) break;
        req.append(buf, static_cast<size_t>(n));
      }
      if (request_out_) *request_out_ = req;  // read by the test after the join
      std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms_));
      if (::send(c, reply_.data(), reply_.size(), MSG_NOSIGNAL) < 0) {
      }
      ::close(c);
    });
  }
  ~CannedServer() {
    ::shutdown(fd_, SHUT_RDWR);
    thread_.join();
    ::close(fd_);
  }
  std::string url(const std::string& path) const { return "http://127.0.0.1:" + std::to_string(port_) + path; }

 private:
  std::string reply_;
  int delay_ms_;
  int fd_ = -1;
  int port_ = 0;
  std::string* request_out_;
  std::thread thread_;
};

}  // namespace

TEST(media_http_fetch_loopback) {
  std::string request;
  {
    CannedServer s("HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: 5\r\n\r\nhello", 0, &request);
    auto r = http_fetch(s.url("/img/cat.png?size=2"), 100, 2000);
    REQUIRE_OK(r);
    CHECK_EQ(*r, std::string("hello"));
  }
  CHECK(request.compare(0, 38, "GET /img/cat.png?size=2 HTTP/1.0\r\nHost") == 0);
  {
    CannedServer s("HTTP/1.0 200 OK\r\n\r\nno length, ends at close");
    auto r = http_fetch(s.url("/"), 100, 2000);
    REQUIRE_OK(r);
    CHECK_EQ(*r, std::string("no length, ends at close"));
  }
  {
    CannedServer s("HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n");
    auto r = http_fetch(s.url("/missing"), 100, 2000);
    CHECK(!r.is_ok());
    CHECK(r.status().message().find("404") != std::string::npos);
  }
  {
    CannedServer s("HTTP/1.1 302 Found\r\nLocation: http://elsewhere/\r\nContent-Length: 0\r\n\r\n");
    CHECK(!http_fetch(s.url("/"), 100, 2000).is_ok());  // redirects are not followed
  }
  {
    CannedServer s("HTTP/1.1 200 OK\r\nContent-Length: 200\r\n\r\n" + std::string(200, 'x'));
    auto r = http_fetch(s.url("/"), 100, 2000);
    CHECK_EQ(static_cast<int>(r.status().code()), static_cast<int>(StatusCode::kResourceExhausted));
  }
  {
    CannedServer s("HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\nshort");
    auto r = http_fetch(s.url("/"), 1000, 2000);
    CHECK(!r.is_ok());
    CHECK(r.status().message().find("truncated") != std::string::npos);
  }
  {
    CannedServer s("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n0\r\n\r\n");
    CHECK(!http_fetch(s.url("/"), 1000, 2000).is_ok());
  }
  {
    CannedServer s("garbage without a status line");
    CHECK(!http_fetch(s.url("/"), 1000, 2000).is_ok());
  }
  {
    CannedServer s("HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok", /*delay_ms=*/800);
    auto t0 = std::chrono::steady_clock::now();
    auto r = http_fetch(s.url("/"), 1000, 200);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CHECK_EQ(static_cast<int>(r.status().code()), static_cast<int>(StatusCode::kDeadlineExceeded));
    CHECK_LT(ms, 700.0);
  }
  // Nothing listening: a connection error, not a hang.
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  ::bind(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a));
  socklen_t len = sizeof(a);
  getsockname(fd, reinterpret_cast<sockaddr*>(&a), &len);
  const int port = ntohs(a.sin_port);
  ::close(fd);
  CHECK(!http_fetch("http://127.0.0.1:" + std::to_string(port) + "/", 10, 1000).is_ok());
}

// ---- reasoning fields -------------

namespace {

using Mode = engine::ReasoningSpec::Mode;

struct Parsed {
  bool ok = false;
  ApiError err;
  ChatRequest req;
};

Parsed parse_with(const json::Value& body, const ReasoningConfig& c = ReasoningConfig()) {
  Parsed p;
  p.ok = parse_chat_request(body, limits(), c, &p.req, &p.err);
  return p;
}

// kMin plus `extra` members ("" for none).
Parsed reason(const std::string& extra, const ReasoningConfig& c = ReasoningConfig()) {
  return parse_with(J(extra.empty() ? std::string(kMin) + "}" : with(extra)), c);
}

ReasoningConfig strict_config() {
  ReasoningConfig c;
  c.strict = true;
  return c;
}

// Sets a dotted path ("chat_template_kwargs.enable_thinking") in an object, making the parents.
void set_path(json::Value* body, const std::string& path, const json::Value& v) {
  json::Value* at = body;
  size_t start = 0;
  for (;;) {
    const size_t dot = path.find('.', start);
    const std::string key = path.substr(start, dot == std::string::npos ? std::string::npos : dot - start);
    if (dot == std::string::npos) {
      at->set(key, v);
      return;
    }
    json::Value* next = at->find(key);
    if (!next) next = &at->set(key, json::Value::object());
    at = next;
    start = dot + 1;
  }
}

// The table order of the reasoning fields ("later field" in strict mode).
int table_order(const std::string& field) {
  static const char* kOrder[] = {"reasoning_effort",
                                 "reasoning.enabled",
                                 "reasoning.effort",
                                 "reasoning.max_tokens",
                                 "reasoning.exclude",
                                 "thinking.type",
                                 "thinking.budget_tokens",
                                 "thinking_budget",
                                 "chat_template_kwargs.enable_thinking",
                                 "chat_template_kwargs.reasoning_effort",
                                 "chat_template_kwargs.thinking_budget",
                                 "include_reasoning"};
  for (size_t i = 0; i < sizeof(kOrder) / sizeof(kOrder[0]); ++i)
    if (field == kOrder[i]) return static_cast<int>(i);
  return 1000;
}
std::string later(const std::string& a, const std::string& b) { return table_order(a) >= table_order(b) ? a : b; }

// One client vote: the JSON members it sets, and the fields that lose when an off vote wins.
struct Vote {
  std::vector<std::pair<std::string, std::string>> members;  // (dotted path, JSON text)
  std::vector<std::string> fields;
};

json::Value body_with(const std::vector<const Vote*>& votes) {
  json::Value body = J(std::string(kMin) + "}");
  for (const Vote* v : votes)
    for (const auto& m : v->members) set_path(&body, m.first, J(m.second));
  return body;
}

bool collide(const Vote& a, const Vote& b) {
  for (const auto& x : a.members)
    for (const auto& y : b.members)
      if (x.first == y.first) return true;
  return false;
}

std::string joined(const std::vector<std::string>& v) {
  std::string out;
  for (size_t i = 0; i < v.size(); ++i) out += (i ? "," : "") + v[i];
  return out;
}

}  // namespace

TEST(openai_reasoning_no_fields_is_default) {
  Parsed p = reason("");
  REQUIRE(p.ok);
  const ReasoningResolution& r = p.req.reasoning;
  CHECK(r.spec.mode == Mode::kOn);
  CHECK_NEAR(r.spec.effort, 0.9, 1e-12);
  CHECK_EQ(r.spec.budget_tokens, 0);
  CHECK(r.spec.include);
  CHECK_EQ(r.mode_from, std::string("default"));
  CHECK(r.lost.empty());
  CHECK(!r.any_field);
  CHECK(r.preserve_thinking);
  // The default effort is passed explicitly: "high" renders "0.9", as an empty effort did before.
  CHECK_EQ(p.req.render.reasoning_effort, std::string("high"));
  CHECK(!p.req.render.reasoning_effort_number.has_value());
}

TEST(openai_reasoning_shapes_table) {
  struct Row {
    const char* extra;
    Mode mode;
    const char* render;  // the effort key given to the template ("" = a number)
    int budget;
    bool include;
    const char* from;
    const char* budget_param;
  };
  const Row rows[] = {
      // S1 reasoning_effort
      {R"("reasoning_effort":"none")", Mode::kOn, "none", 0, true, "default", ""},  // soft effort 0, no mode vote
      {R"("reasoning_effort":"minimal")", Mode::kOn, "minimal", 0, true, "reasoning_effort", ""},
      {R"("reasoning_effort":"XHigh")", Mode::kOn, "xhigh", 0, true, "reasoning_effort", ""},
      {R"("reasoning_effort":0)", Mode::kOn, "", 0, true, "default", ""},  // numeric 0 stays soft
      {R"("reasoning_effort":0.5)", Mode::kOn, "", 0, true, "default", ""},
      {R"("reasoning_effort":"")", Mode::kOn, "high", 0, true, "default", ""},  // "" = absent
      // S2 reasoning {enabled, effort, max_tokens, exclude}
      {R"("reasoning":{"enabled":false})", Mode::kOff, "none", 0, true, "reasoning.enabled", ""},
      {R"("reasoning":{"enabled":true})", Mode::kOn, "high", 0, true, "reasoning.enabled", ""},
      {R"("reasoning":{"effort":"Medium"})", Mode::kOn, "medium", 0, true, "reasoning.effort", ""},
      {R"("reasoning":{"effort":"none"})", Mode::kOn, "none", 0, true, "default", ""},
      {R"("reasoning":{"max_tokens":0})", Mode::kOff, "none", 0, true, "reasoning.max_tokens", ""},
      {R"("reasoning":{"max_tokens":300})", Mode::kOn, "high", 300, true, "reasoning.max_tokens", "reasoning.max_tokens"},
      {R"("reasoning":{"exclude":true})", Mode::kOn, "high", 0, false, "default", ""},
      {R"("reasoning":{"exclude":false})", Mode::kOn, "high", 0, true, "default", ""},
      {R"("reasoning":{"enabled":true,"future_key":{"x":1}})", Mode::kOn, "high", 0, true, "reasoning.enabled", ""},
      // S3 thinking {type, budget_tokens}
      {R"("thinking":{"type":"disabled"})", Mode::kOff, "none", 0, true, "thinking.type", ""},
      {R"("thinking":{"type":"disabled","budget_tokens":0})", Mode::kOff, "none", 0, true, "thinking.type", ""},
      {R"("thinking":{"type":"enabled","budget_tokens":512})", Mode::kOn, "high", 512, true, "thinking.type",
       "thinking.budget_tokens"},
      {R"("thinking":{"type":"enabled"})", Mode::kOn, "high", 0, true, "thinking.type", ""},
      {R"("thinking":{"type":"adaptive"})", Mode::kOn, "high", 0, true, "thinking.type", ""},
      {R"("thinking":{"type":"adaptive","budget_tokens":64})", Mode::kOn, "high", 0, true, "thinking.type", ""},
      {R"("thinking":{"type":"interleaved"})", Mode::kOn, "high", 0, true, "default", ""},  // warning, ignored
      // S4 thinking_budget
      {R"("thinking_budget":0)", Mode::kOff, "none", 0, true, "thinking_budget", ""},
      {R"("thinking_budget":64)", Mode::kOn, "high", 64, true, "thinking_budget", "thinking_budget"},
      // S5 chat_template_kwargs
      {R"("chat_template_kwargs":{"enable_thinking":false})", Mode::kOff, "none", 0, true,
       "chat_template_kwargs.enable_thinking", ""},
      {R"("chat_template_kwargs":{"enable_thinking":true})", Mode::kOn, "high", 0, true,
       "chat_template_kwargs.enable_thinking", ""},
      {R"("chat_template_kwargs":{"reasoning_effort":"LOW"})", Mode::kOn, "low", 0, true,
       "chat_template_kwargs.reasoning_effort", ""},
      {R"("chat_template_kwargs":{"thinking_budget":0})", Mode::kOff, "none", 0, true,
       "chat_template_kwargs.thinking_budget", ""},
      {R"("chat_template_kwargs":{"thinking_budget":99})", Mode::kOn, "high", 99, true,
       "chat_template_kwargs.thinking_budget", "chat_template_kwargs.thinking_budget"},
      {R"("chat_template_kwargs":{"preserve_thinking":true,"other":"ignored"})", Mode::kOn, "high", 0, true, "default",
       ""},
      // S6 include_reasoning
      {R"("include_reasoning":false)", Mode::kOn, "high", 0, false, "default", ""},
      {R"("include_reasoning":true)", Mode::kOn, "high", 0, true, "default", ""},
  };
  for (const Row& row : rows) {
    Parsed p = reason(row.extra);
    if (!p.ok) {
      test::report_failure(__FILE__, __LINE__, std::string(row.extra) + ": " + p.err.message);
      continue;
    }
    const ReasoningResolution& r = p.req.reasoning;
    const std::string what = row.extra;
    if (r.spec.mode != row.mode) test::report_failure(__FILE__, __LINE__, what + ": mode");
    if (p.req.render.reasoning_effort != row.render) test::report_failure(__FILE__, __LINE__, what + ": render " + p.req.render.reasoning_effort);
    if (p.req.render.reasoning_effort.empty() != p.req.render.reasoning_effort_number.has_value())
      test::report_failure(__FILE__, __LINE__, what + ": name or number");
    if (r.spec.budget_tokens != row.budget) test::report_failure(__FILE__, __LINE__, what + ": budget");
    if (r.spec.include != row.include) test::report_failure(__FILE__, __LINE__, what + ": include");
    if (r.mode_from != row.from) test::report_failure(__FILE__, __LINE__, what + ": from " + r.mode_from);
    if (r.budget_param != row.budget_param) test::report_failure(__FILE__, __LINE__, what + ": budget_param");
    if (!r.lost.empty()) test::report_failure(__FILE__, __LINE__, what + ": lost " + joined(r.lost));
    if (!r.any_field) test::report_failure(__FILE__, __LINE__, what + ": any_field");
    if (row.mode == Mode::kOff && r.spec.effort != 0.0) test::report_failure(__FILE__, __LINE__, what + ": off effort");
    // The same rows in strict mode: one field never conflicts with itself.
    if (!reason(row.extra, strict_config()).ok) test::report_failure(__FILE__, __LINE__, what + ": strict");
  }
  // Numeric effort values, and the unknown thinking.type warning.
  Parsed n = reason(R"("reasoning_effort":0.5)");
  REQUIRE(n.ok);
  CHECK_NEAR(*n.req.render.reasoning_effort_number, 0.5, 1e-12);
  CHECK_NEAR(n.req.reasoning.spec.effort, 0.5, 1e-12);
  Parsed w = reason(R"("thinking":{"type":"interleaved"})");
  REQUIRE(w.ok);
  REQUIRE(w.req.reasoning.warnings.size() == 1);
  // The value is client text and stays out of the log line.
  CHECK_EQ(w.req.reasoning.warnings[0], std::string("unknown thinking.type; the field is ignored"));
  CHECK_EQ(reason(R"("thinking":{})").req.reasoning.warnings.size(), static_cast<size_t>(1));
}

TEST(openai_reasoning_off_modes) {
  // A soft off renders effort 0 only; a true zero off bans thinking.
  ReasoningConfig hard;
  hard.hard_off = true;
  for (const char* off : {R"("chat_template_kwargs":{"enable_thinking":false})", R"("thinking":{"type":"disabled"})",
                          R"("reasoning":{"enabled":false})", R"("thinking_budget":0)", R"("reasoning":{"max_tokens":0})",
                          R"("chat_template_kwargs":{"thinking_budget":0})"}) {
    Parsed h = reason(off);
    REQUIRE(h.ok);
    CHECK(h.req.reasoning.spec.mode == Mode::kOff);
    Parsed x = reason(off, hard);
    REQUIRE(x.ok);
    CHECK(x.req.reasoning.spec.mode == Mode::kHardOff);
    CHECK_EQ(x.req.render.reasoning_effort, std::string("none"));  // off renders like "none"
    CHECK(x.req.reasoning.spec.include);  // the client's include; the server also hides reasoning for hard off
  }
  // "none" is an off vote only with none_is_off.
  Parsed none = reason(R"("reasoning_effort":"none")", hard);
  REQUIRE(none.ok);
  CHECK(none.req.reasoning.spec.mode == Mode::kOn);
  // --reasoning-none=off: "none" (from any effort field) is an off vote too.
  ReasoningConfig none_off;
  none_off.none_is_off = true;
  for (const char* e : {R"("reasoning_effort":"none")", R"("reasoning":{"effort":"NONE"})",
                        R"("chat_template_kwargs":{"reasoning_effort":"none"})"}) {
    Parsed p = reason(e, none_off);
    REQUIRE(p.ok);
    CHECK(p.req.reasoning.spec.mode == Mode::kOff);
  }
  none_off.hard_off = true;
  Parsed nh = reason(R"("reasoning_effort":"none","chat_template_kwargs":{"enable_thinking":true})", none_off);
  REQUIRE(nh.ok);
  CHECK(nh.req.reasoning.spec.mode == Mode::kHardOff);
  CHECK_EQ(nh.req.reasoning.mode_from, std::string("reasoning_effort"));
  CHECK_EQ(joined(nh.req.reasoning.lost), std::string("chat_template_kwargs.enable_thinking"));
  // --default-reasoning=off: no votes gives the same off as an explicit vote.
  ReasoningConfig def_off;
  def_off.default_on = false;
  def_off.hard_off = true;
  Parsed d = reason("", def_off);
  REQUIRE(d.ok);
  CHECK(d.req.reasoning.spec.mode == Mode::kHardOff);
  CHECK_EQ(d.req.render.reasoning_effort, std::string("none"));
  // Rule 6 under the default off: the dropped effort is named, also in strict mode (no 400: a default is no vote).
  for (bool strict : {false, true}) {
    ReasoningConfig c = def_off;
    c.strict = strict;
    Parsed num = reason(R"("reasoning_effort":0.5,"reasoning":{"effort":0.2})", c);
    REQUIRE(num.ok);
    CHECK(num.req.reasoning.spec.mode == Mode::kHardOff);
    CHECK_EQ(reasoning_log_line(num.req.reasoning, BudgetPlan()),
             std::string("reasoning mode=hard-off effort=0 budget=0 include=1 from=default lost=reasoning_effort,reasoning.effort"));
  }
  CHECK(reason(R"("reasoning_effort":0)", def_off).req.reasoning.lost.empty());
  Parsed don = reason(R"("reasoning_effort":"low")", def_off);
  REQUIRE(don.ok);
  CHECK(don.req.reasoning.spec.mode == Mode::kOn);
  CHECK_EQ(don.req.render.reasoning_effort, std::string("low"));
}

TEST(openai_reasoning_none_plus_explicit_off_is_not_a_conflict) {
  // The payload the follow-up request sends: soft "none" for the prompt, explicit off for the ban.
  for (const char* off : {R"("thinking":{"type":"disabled"})", R"("chat_template_kwargs":{"enable_thinking":false})"}) {
    const std::string extra = std::string(R"("reasoning_effort":"none",)") + off;
    Parsed p = reason(extra, strict_config());
    REQUIRE(p.ok);
    CHECK(p.req.reasoning.spec.mode == Mode::kOff);
    CHECK(p.req.reasoning.lost.empty());
    CHECK_EQ(p.req.render.reasoning_effort, std::string("none"));
  }
  // Numeric 0 with an off vote: no conflict either.
  Parsed z = reason(R"("reasoning_effort":0,"thinking_budget":0)", strict_config());
  REQUIRE(z.ok);
  CHECK(z.req.reasoning.lost.empty());
}

TEST(openai_reasoning_mode_conflicts_every_pair) {
  const std::vector<Vote> off = {
      {{{"reasoning.enabled", "false"}}, {"reasoning.enabled"}},
      {{{"reasoning.max_tokens", "0"}}, {"reasoning.max_tokens"}},
      {{{"thinking.type", "\"disabled\""}}, {"thinking.type"}},
      {{{"thinking_budget", "0"}}, {"thinking_budget"}},
      {{{"chat_template_kwargs.enable_thinking", "false"}}, {"chat_template_kwargs.enable_thinking"}},
      {{{"chat_template_kwargs.thinking_budget", "0"}}, {"chat_template_kwargs.thinking_budget"}},
  };
  const std::vector<Vote> on = {
      {{{"reasoning_effort", "\"high\""}}, {"reasoning_effort"}},
      {{{"reasoning_effort", "0.5"}}, {"reasoning_effort"}},  // rule 6: off drops a non-zero numeric effort
      {{{"reasoning.enabled", "true"}}, {"reasoning.enabled"}},
      {{{"reasoning.effort", "\"low\""}}, {"reasoning.effort"}},
      {{{"reasoning.max_tokens", "300"}}, {"reasoning.max_tokens"}},
      {{{"thinking.type", "\"enabled\""}}, {"thinking.type"}},
      {{{"thinking.type", "\"adaptive\""}}, {"thinking.type"}},
      {{{"thinking.type", "\"enabled\""}, {"thinking.budget_tokens", "200"}}, {"thinking.type", "thinking.budget_tokens"}},
      {{{"thinking_budget", "300"}}, {"thinking_budget"}},
      {{{"chat_template_kwargs.enable_thinking", "true"}}, {"chat_template_kwargs.enable_thinking"}},
      {{{"chat_template_kwargs.reasoning_effort", "\"max\""}}, {"chat_template_kwargs.reasoning_effort"}},
      {{{"chat_template_kwargs.thinking_budget", "300"}}, {"chat_template_kwargs.thinking_budget"}},
  };
  int pairs = 0;
  for (const Vote& o : off) {
    for (const Vote& n : on) {
      if (collide(o, n)) continue;
      ++pairs;
      const json::Value body = body_with({&o, &n});
      const std::string what = json::serialize(body);
      // Lenient: off wins, the on fields are named as lost.
      Parsed p = parse_with(body);
      if (!p.ok) {
        test::report_failure(__FILE__, __LINE__, what + ": " + p.err.message);
        continue;
      }
      const ReasoningResolution& r = p.req.reasoning;
      if (r.spec.mode != Mode::kOff) test::report_failure(__FILE__, __LINE__, what + ": not off");
      if (r.mode_from != o.fields[0]) test::report_failure(__FILE__, __LINE__, what + ": from " + r.mode_from);
      if (joined(r.lost) != joined(n.fields)) test::report_failure(__FILE__, __LINE__, what + ": lost " + joined(r.lost));
      if (r.spec.budget_tokens != 0 || r.spec.effort != 0.0) test::report_failure(__FILE__, __LINE__, what + ": budget/effort");
      if (p.req.render.reasoning_effort != "none") test::report_failure(__FILE__, __LINE__, what + ": render");
      // Strict: 400 reasoning_conflict, param = the later of the two fields.
      Parsed st = parse_with(body, strict_config());
      if (st.ok) {
        test::report_failure(__FILE__, __LINE__, what + ": strict accepted");
        continue;
      }
      const std::string want = later(o.fields[0], n.fields[0]);
      if (st.err.http_status != 400 || st.err.code != "reasoning_conflict" || st.err.param != want ||
          st.err.type != "invalid_request_error")
        test::report_failure(__FILE__, __LINE__, what + ": strict error " + st.err.code + " " + st.err.param);
      if (st.err.message.find(o.fields[0]) == std::string::npos || st.err.message.find(n.fields[0]) == std::string::npos)
        test::report_failure(__FILE__, __LINE__, what + ": message " + st.err.message);
    }
  }
  CHECK_GE(pairs, 60);
}

TEST(openai_reasoning_effort_budget_include_conflicts) {
  struct Case {
    const char* extra;
    const char* render;      // winner's effort key ("" = number)
    int budget;
    bool include;
    const char* lost;        // lenient
    const char* strict_param;  // "" = no conflict
  };
  const Case cases[] = {
      // Effort: S1 > S2 > S5.
      {R"("reasoning_effort":"low","reasoning":{"effort":"high"})", "low", 0, true, "reasoning.effort", "reasoning.effort"},
      {R"("reasoning_effort":"low","chat_template_kwargs":{"reasoning_effort":"high"})", "low", 0, true,
       "chat_template_kwargs.reasoning_effort", "chat_template_kwargs.reasoning_effort"},
      {R"("reasoning":{"effort":"medium"},"chat_template_kwargs":{"reasoning_effort":"high"})", "medium", 0, true,
       "chat_template_kwargs.reasoning_effort", "chat_template_kwargs.reasoning_effort"},
      {R"("reasoning_effort":0.25,"reasoning":{"effort":"high"})", "", 0, true, "reasoning.effort", "reasoning.effort"},
      {R"("reasoning_effort":"none","reasoning":{"effort":"high"})", "none", 0, true, "reasoning.effort", "reasoning.effort"},
      {R"("reasoning_effort":"xhigh","chat_template_kwargs":{"reasoning_effort":"max"})", "xhigh", 0, true, "", ""},
      {R"("reasoning_effort":"high","reasoning":{"effort":0.9})", "high", 0, true, "", ""},
      // Budget: the smallest N > 0 wins.
      {R"("reasoning":{"max_tokens":100},"thinking":{"type":"enabled","budget_tokens":200})", "high", 100, true,
       "thinking.budget_tokens", "thinking.budget_tokens"},
      {R"("reasoning":{"max_tokens":200},"thinking_budget":100)", "high", 100, true, "reasoning.max_tokens", "thinking_budget"},
      {R"("reasoning":{"max_tokens":200},"chat_template_kwargs":{"thinking_budget":100})", "high", 100, true,
       "reasoning.max_tokens", "chat_template_kwargs.thinking_budget"},
      {R"("thinking":{"type":"enabled","budget_tokens":100},"thinking_budget":200)", "high", 100, true,
       "thinking_budget", "thinking_budget"},
      {R"("thinking":{"type":"enabled","budget_tokens":200},"chat_template_kwargs":{"thinking_budget":100})", "high", 100,
       true, "thinking.budget_tokens", "chat_template_kwargs.thinking_budget"},
      {R"("thinking_budget":200,"chat_template_kwargs":{"thinking_budget":100})", "high", 100, true, "thinking_budget",
       "chat_template_kwargs.thinking_budget"},
      {R"("thinking_budget":100,"chat_template_kwargs":{"thinking_budget":100})", "high", 100, true, "", ""},
      // Include: any false wins.
      {R"("reasoning":{"exclude":true},"include_reasoning":true)", "high", 0, false, "include_reasoning", "include_reasoning"},
      {R"("reasoning":{"exclude":false},"include_reasoning":false)", "high", 0, false, "reasoning.exclude", "include_reasoning"},
      {R"("reasoning":{"exclude":true},"include_reasoning":false)", "high", 0, false, "", ""},
  };
  for (const Case& c : cases) {
    const std::string what = c.extra;
    Parsed p = reason(c.extra);
    if (!p.ok) {
      test::report_failure(__FILE__, __LINE__, what + ": " + p.err.message);
      continue;
    }
    if (p.req.render.reasoning_effort != c.render) test::report_failure(__FILE__, __LINE__, what + ": render");
    if (p.req.reasoning.spec.budget_tokens != c.budget) test::report_failure(__FILE__, __LINE__, what + ": budget");
    if (p.req.reasoning.spec.include != c.include) test::report_failure(__FILE__, __LINE__, what + ": include");
    if (joined(p.req.reasoning.lost) != c.lost) test::report_failure(__FILE__, __LINE__, what + ": lost " + joined(p.req.reasoning.lost));
    Parsed st = reason(c.extra, strict_config());
    if (std::string(c.strict_param).empty()) {
      if (!st.ok) test::report_failure(__FILE__, __LINE__, what + ": strict rejected: " + st.err.message);
    } else if (st.ok || st.err.param != c.strict_param || st.err.code != "reasoning_conflict") {
      test::report_failure(__FILE__, __LINE__, what + ": strict param " + st.err.param);
    }
  }
}

TEST(openai_reasoning_null_is_absent) {
  const Parsed base = reason("");
  for (const char* extra :
       {R"("reasoning_effort":null)", R"("reasoning":null)", R"("thinking":null)", R"("thinking_budget":null)",
        R"("chat_template_kwargs":null)", R"("include_reasoning":null)",
        R"("reasoning":{"enabled":null,"effort":null,"max_tokens":null,"exclude":null})",
        R"("thinking":{"type":"enabled","budget_tokens":null})",
        R"("chat_template_kwargs":{"enable_thinking":null,"reasoning_effort":null,"thinking_budget":null,"preserve_thinking":null})"}) {
    Parsed p = reason(extra, strict_config());
    if (!p.ok) {
      test::report_failure(__FILE__, __LINE__, std::string(extra) + ": " + p.err.message);
      continue;
    }
    const ReasoningResolution& r = p.req.reasoning;
    const bool same = r.spec.mode == Mode::kOn && r.spec.budget_tokens == 0 && r.spec.include && r.lost.empty() &&
                      r.preserve_thinking && p.req.render.reasoning_effort == base.req.render.reasoning_effort;
    if (!same) test::report_failure(__FILE__, __LINE__, std::string(extra) + ": not the default");
  }
  // Top-level nulls are not "a reasoning field" (no info log line).
  CHECK(!reason(R"("reasoning_effort":null,"thinking":null)").req.reasoning.any_field);
}

TEST(openai_reasoning_wrong_types_name_the_param) {
  const std::pair<const char*, const char*> cases[] = {
      {R"("reasoning":"high")", "reasoning"},
      {R"("reasoning":{"enabled":"yes"})", "reasoning.enabled"},
      {R"("reasoning":{"effort":true})", "reasoning.effort"},
      {R"("reasoning":{"effort":"huge"})", "reasoning.effort"},
      {R"("reasoning":{"effort":1.5})", "reasoning.effort"},
      {R"("reasoning":{"max_tokens":"5"})", "reasoning.max_tokens"},
      {R"("reasoning":{"exclude":1})", "reasoning.exclude"},
      {R"("thinking":[])", "thinking"},
      {R"("thinking":{"type":5})", "thinking.type"},
      {R"("thinking":{"type":"enabled","budget_tokens":0})", "thinking.budget_tokens"},
      {R"("thinking":{"type":"enabled","budget_tokens":"10"})", "thinking.budget_tokens"},
      {R"("thinking_budget":1.5)", "thinking_budget"},
      {R"("chat_template_kwargs":"x")", "chat_template_kwargs"},
      {R"("chat_template_kwargs":{"enable_thinking":"false"})", "chat_template_kwargs.enable_thinking"},
      {R"("chat_template_kwargs":{"reasoning_effort":"huge"})", "chat_template_kwargs.reasoning_effort"},
      {R"("chat_template_kwargs":{"thinking_budget":true})", "chat_template_kwargs.thinking_budget"},
      {R"("chat_template_kwargs":{"preserve_thinking":"no"})", "chat_template_kwargs.preserve_thinking"},
      {R"("include_reasoning":"true")", "include_reasoning"},
  };
  for (const auto& c : cases) {
    Parsed p = reason(c.first, strict_config());
    if (p.ok || p.err.http_status != 400 || p.err.param != c.second)
      test::report_failure(__FILE__, __LINE__, std::string(c.first) + ": param '" + p.err.param + "'");
    // Lenient: the same, but a bad value in `reasoning` warns and is ignored.
    Parsed l = reason(c.first);
    if (std::string(c.second).compare(0, 9, "reasoning") == 0) {
      if (!l.ok || l.req.reasoning.warnings.size() != 1 || l.req.reasoning.mode_from != "default")
        test::report_failure(__FILE__, __LINE__, std::string(c.first) + ": lenient");
    } else if (l.ok || l.err.http_status != 400 || l.err.param != c.second) {
      test::report_failure(__FILE__, __LINE__, std::string(c.first) + ": lenient param '" + l.err.param + "'");
    }
  }
  // Key by key: an off vote next to a bad key counts. reasoning_effort keeps its 400.
  Parsed k = reason(R"("reasoning":{"enabled":false,"effort":"auto","max_tokens":"x","exclude":true})");
  REQUIRE(k.ok);
  CHECK(k.req.reasoning.spec.mode == Mode::kOff);
  CHECK(!k.req.reasoning.spec.include);
  CHECK_EQ(k.req.reasoning.warnings.size(), static_cast<size_t>(2));
  CHECK(reason(R"("reasoning":true)").ok);
  CHECK(!reason(R"("reasoning_effort":"auto")").ok);
}

TEST(openai_reasoning_history_alias_and_preserve) {
  ChatRequest r;
  const char* hist = R"({"model":"m","messages":[{"role":"user","content":"q"},
      {"role":"assistant","content":"a1","reasoning":"r1"},
      {"role":"assistant","content":"a2","reasoning_content":"rc","reasoning":"other"},
      {"role":"assistant","content":"a3","reasoning":{"text":"x"}},
      {"role":"assistant","content":"a4","reasoning":""},
      {"role":"user","content":"q2"}]})";
  REQUIRE(chat_error(hist, nullptr, &r).empty());
  CHECK_EQ(r.messages[1].reasoning_content, std::string("r1"));  // alias
  CHECK_EQ(r.messages[2].reasoning_content, std::string("rc"));  // reasoning_content wins
  CHECK_EQ(r.messages[3].reasoning_content, std::string());      // a non-string alias is ignored
  CHECK_EQ(r.messages[4].reasoning_content, std::string());
  // preserve_thinking=false drops the history's reasoning before render.
  json::Value body = J(hist);
  set_path(&body, "chat_template_kwargs.preserve_thinking", false);
  Parsed p = parse_with(body);
  REQUIRE(p.ok);
  CHECK(!p.req.reasoning.preserve_thinking);
  for (const text::Message& m : p.req.messages) CHECK(m.reasoning_content.empty());
  CHECK_EQ(p.req.messages[1].content, std::string("a1"));
}

TEST(openai_reasoning_sidecar_payloads) {
  // Payloads in the template_kwargs style of an external client.
  const char* kOff = R"({"model":"skootr","messages":[{"role":"user","content":"hi"}],"max_tokens":8192,"chat_template_kwargs":{"enable_thinking":false}})";
  const char* kOn = R"({"model":"skootr","messages":[{"role":"user","content":"hi"}],"max_tokens":8192,"chat_template_kwargs":{"enable_thinking":true}})";
  const char* kOnHigh = R"({"model":"skootr","messages":[{"role":"user","content":"hi"}],"max_tokens":8192,"reasoning_effort":"high","chat_template_kwargs":{"enable_thinking":true}})";
  const char* kOnXhighNoPreserve = R"({"model":"skootr","messages":[{"role":"user","content":"hi"}],"max_tokens":8192,"stream":true,"stream_options":{"include_usage":true},"reasoning_effort":"xhigh","chat_template_kwargs":{"enable_thinking":true,"preserve_thinking":false}})";
  const char* kOnLowExtra = R"({"model":"skootr","messages":[{"role":"user","content":"hi"}],"max_tokens":8192,"reasoning_effort":"low","chat_template_kwargs":{"enable_thinking":true},"top_k":20})";
  // A user's extraBody that adds an effort to an off turn (merged after the reasoning fields).
  const char* kOffExtraHigh = R"({"model":"skootr","messages":[{"role":"user","content":"hi"}],"max_tokens":8192,"chat_template_kwargs":{"enable_thinking":false},"reasoning_effort":"high"})";

  for (const ReasoningConfig& c : {ReasoningConfig(), strict_config()}) {
    Parsed on = parse_with(J(kOn), c);
    REQUIRE(on.ok);
    CHECK(on.req.reasoning.spec.mode == Mode::kOn);
    CHECK_NEAR(on.req.reasoning.spec.effort, 0.9, 1e-12);  // on with no level: 0.9
    Parsed high = parse_with(J(kOnHigh), c);
    REQUIRE(high.ok);
    CHECK_EQ(high.req.render.reasoning_effort, std::string("high"));
    CHECK(high.req.reasoning.lost.empty());
    Parsed x = parse_with(J(kOnXhighNoPreserve), c);
    REQUIRE(x.ok);
    CHECK_EQ(x.req.render.reasoning_effort, std::string("xhigh"));
    CHECK(!x.req.reasoning.preserve_thinking);
    Parsed low = parse_with(J(kOnLowExtra), c);
    REQUIRE(low.ok);
    CHECK_EQ(low.req.render.reasoning_effort, std::string("low"));
    Parsed off = parse_with(J(kOff), c);
    REQUIRE(off.ok);
    CHECK(off.req.reasoning.spec.mode == Mode::kOff);  // hint until the go/no-go passes
    CHECK_EQ(off.req.render.reasoning_effort, std::string("none"));
  }
  Parsed oe = parse_with(J(kOffExtraHigh));
  REQUIRE(oe.ok);
  CHECK(oe.req.reasoning.spec.mode == Mode::kOff);
  CHECK_EQ(joined(oe.req.reasoning.lost), std::string("reasoning_effort"));
  // Through today's gateway the off arrives only as "none": soft effort 0.
  Parsed gw = reason(R"("reasoning_effort":"none")");
  REQUIRE(gw.ok);
  CHECK(gw.req.reasoning.spec.mode == Mode::kOn);
  CHECK_EQ(gw.req.render.reasoning_effort, std::string("none"));
}

TEST(openai_reasoning_log_line) {
  Parsed p = parse_with(J(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"reasoning_effort":"high","chat_template_kwargs":{"enable_thinking":false}})"));
  REQUIRE(p.ok);
  BudgetPlan plan;
  ApiError err;
  REQUIRE(plan_reasoning_budget(p.req.reasoning, ReasoningConfig(), 0, 0, 4096, &plan, &err));
  CHECK_EQ(reasoning_log_line(p.req.reasoning, plan),
           std::string("reasoning mode=off effort=0 budget=0 include=1 from=chat_template_kwargs.enable_thinking "
                       "lost=reasoning_effort"));
  Parsed b = reason(R"("thinking_budget":5000,"max_tokens":4096,"include_reasoning":false)");
  REQUIRE(b.ok);
  REQUIRE(plan_reasoning_budget(b.req.reasoning, ReasoningConfig(), 4096, 0, 0, &plan, &err));
  CHECK_EQ(reasoning_log_line(b.req.reasoning, plan),
           std::string("reasoning mode=on effort=0.9 budget=3067 include=0 from=thinking_budget clamped=5000"));
}

TEST(openai_reasoning_budget_plan) {
  const ReasoningConfig lenient;
  auto plan = [&](const char* extra, int client_max, int room, int default_max, const ReasoningConfig& c,
                  BudgetPlan* out, ApiError* err) {
    Parsed p = reason(extra, c);
    if (!p.ok) {
      test::report_failure(__FILE__, __LINE__, std::string(extra) + ": " + p.err.message);
      return false;
    }
    return plan_reasoning_budget(p.req.reasoning, c, client_max, room, default_max, out, err);
  };
  BudgetPlan bp;
  ApiError err;
  // M = 4096 from the client, R = min(1024, M / 2) = 1024, so B' <= 4096 - 5 - 1024 = 3067.
  REQUIRE(plan(R"("thinking_budget":4095)", 4096, 0, 0, lenient, &bp, &err));  // B = M - 1
  CHECK_EQ(bp.budget, 3067);
  CHECK(bp.clamped);
  CHECK_EQ(bp.max_tokens, 4096);
  REQUIRE(plan(R"("thinking_budget":4091)", 4096, 0, 0, lenient, &bp, &err));  // B = M - 5
  CHECK_EQ(bp.budget, 3067);
  REQUIRE(plan(R"("thinking_budget":3067)", 4096, 0, 0, lenient, &bp, &err));  // B = M - 5 - R
  CHECK_EQ(bp.budget, 3067);
  CHECK(!bp.clamped);
  REQUIRE(plan(R"("thinking_budget":3068)", 4096, 0, 0, lenient, &bp, &err));
  CHECK_EQ(bp.budget, 3067);
  CHECK(bp.clamped);
  // cap - prompt < B.
  REQUIRE(plan(R"("thinking_budget":3000)", 4096, 2000, 0, lenient, &bp, &err));
  CHECK_EQ(bp.budget, 2000 - 5 - 1000);  // R = min(1024, room / 2)
  CHECK_EQ(bp.max_tokens, 4096);
  CHECK(bp.clamped);
  // A small room and a large client limit: the same budget as with no client limit.
  for (int client_max : {0, 16000}) {
    REQUIRE(plan(R"("thinking_budget":200)", client_max, 1000, 1000, lenient, &bp, &err));
    CHECK_EQ(bp.budget, 200);
    CHECK(!bp.ban_only);
    CHECK_EQ(bp.max_tokens, client_max > 0 ? client_max : 1000);
  }
  // A small limit: R = M / 2.
  REQUIRE(plan(R"("thinking_budget":50)", 100, 0, 0, lenient, &bp, &err));
  CHECK_EQ(bp.budget, 45);
  // B' < 1 with a soft off: the smallest budget, no ban. The same for a server default budget.
  REQUIRE(plan(R"("thinking_budget":4)", 10, 0, 0, lenient, &bp, &err));
  CHECK(!bp.ban_only);
  CHECK_EQ(bp.budget, 1);
  CHECK(bp.clamped);
  ReasoningConfig small_default;
  small_default.default_budget = 8;
  REQUIRE(plan("", 10, 0, 0, small_default, &bp, &err));
  CHECK(!bp.ban_only);
  CHECK_EQ(bp.budget, 1);
  // With a true zero off: ban and guard only, the prompt as rendered.
  ReasoningConfig hard;
  hard.hard_off = true;
  REQUIRE(plan(R"("thinking_budget":4)", 10, 0, 0, hard, &bp, &err));
  CHECK(bp.ban_only);
  CHECK_EQ(bp.budget, 0);
  CHECK(bp.clamped);
  // A huge budget (INT_MAX, or past 64 bits, for "unlimited") is clamped, not a 400.
  for (const char* n : {R"("thinking_budget":2147483647)", R"("thinking_budget":4000000000)", R"("thinking_budget":1e30)",
                        R"("thinking_budget":99999999999999999999)", R"("reasoning":{"max_tokens":9223372036854775807})",
                        R"("thinking":{"type":"enabled","budget_tokens":4294967296})"}) {
    REQUIRE(plan(n, 4096, 0, 0, lenient, &bp, &err));
    CHECK_EQ(bp.budget, 3067);
    REQUIRE(plan(n, 0, 30000, 4096, lenient, &bp, &err));
    CHECK_EQ(bp.budget, 30000 - 5 - 1024);
  }
  // No client limit: M = min(cap - prompt, max(default, B + F + R)).
  REQUIRE(plan(R"("thinking_budget":8000)", 0, 30000, 4096, lenient, &bp, &err));
  CHECK_EQ(bp.max_tokens, 8000 + 5 + 1024);
  CHECK_EQ(bp.budget, 8000);
  CHECK(!bp.clamped);
  REQUIRE(plan(R"("thinking_budget":100)", 0, 30000, 4096, lenient, &bp, &err));
  CHECK_EQ(bp.max_tokens, 4096);  // the default already has room
  CHECK_EQ(bp.budget, 100);
  REQUIRE(plan(R"("thinking_budget":8000)", 0, 5000, 4096, lenient, &bp, &err));
  CHECK_EQ(bp.max_tokens, 5000);
  CHECK_EQ(bp.budget, 5000 - 5 - 1024);
  // --max-reasoning-budget clamps every budget and the derived limit.
  ReasoningConfig capped;
  capped.max_budget = 1000;
  REQUIRE(plan(R"("thinking_budget":8000)", 0, 30000, 4096, capped, &bp, &err));
  CHECK_EQ(bp.budget, 1000);
  CHECK_EQ(bp.max_tokens, 4096);
  CHECK(bp.clamped);
  // --reasoning-answer-reserve.
  ReasoningConfig reserve;
  reserve.answer_reserve = 100;
  REQUIRE(plan(R"("thinking_budget":4000)", 4096, 0, 0, reserve, &bp, &err));
  CHECK_EQ(bp.budget, 4096 - 5 - 100);
  // No budget, or off: the limit is unchanged.
  REQUIRE(plan("", 0, 30000, 4096, lenient, &bp, &err));
  CHECK_EQ(bp.max_tokens, 4096);
  CHECK_EQ(bp.budget, 0);
  REQUIRE(plan(R"("thinking_budget":0)", 512, 30000, 4096, lenient, &bp, &err));
  CHECK_EQ(bp.max_tokens, 512);
  CHECK(!bp.ban_only);
  // Strict: a request budget B >= M - 5 is a 400 that names the field.
  const ReasoningConfig strict = strict_config();
  for (const auto& c : std::vector<std::pair<std::string, std::string>>{
           {R"("thinking_budget":4091)", "thinking_budget"},
           {R"("reasoning":{"max_tokens":4095})", "reasoning.max_tokens"},
           {R"("thinking":{"type":"enabled","budget_tokens":5000})", "thinking.budget_tokens"},
           {R"("chat_template_kwargs":{"thinking_budget":4091})", "chat_template_kwargs.thinking_budget"}}) {
    ApiError e;
    if (plan(c.first.c_str(), 4096, 0, 0, strict, &bp, &e) || e.param != c.second || e.http_status != 400)
      test::report_failure(__FILE__, __LINE__, c.first + ": param " + e.param);
  }
  REQUIRE(plan(R"("thinking_budget":4090)", 4096, 0, 0, strict, &bp, &err));  // B = M - 6: clamped, no 400
  CHECK_EQ(bp.budget, 3067);
  // A server default budget is always clamped silently, also in strict mode.
  ReasoningConfig strict_default = strict;
  strict_default.default_budget = 5000;
  REQUIRE(plan("", 4096, 0, 0, strict_default, &bp, &err));
  CHECK_EQ(bp.budget, 3067);
  ReasoningConfig def_budget;
  def_budget.default_budget = 256;
  Parsed d = reason("", def_budget);
  REQUIRE(d.ok);
  CHECK_EQ(d.req.reasoning.spec.budget_tokens, 256);
  CHECK_EQ(d.req.reasoning.budget_param, std::string());
}

TEST(openai_reasoning_default_effort_flag) {
  ReasoningConfig c;
  c.default_effort = "low";
  Parsed p = reason("", c);
  REQUIRE(p.ok);
  CHECK_EQ(p.req.render.reasoning_effort, std::string("low"));
  CHECK_NEAR(p.req.reasoning.spec.effort, 0.2, 1e-12);
  c.default_effort = "0.3";
  p = reason("", c);
  REQUIRE(p.ok);
  REQUIRE(p.req.render.reasoning_effort_number.has_value());
  CHECK_NEAR(*p.req.render.reasoning_effort_number, 0.3, 1e-12);
  // A request effort beats the default.
  p = reason(R"("reasoning_effort":"medium")", c);
  REQUIRE(p.ok);
  CHECK_EQ(p.req.render.reasoning_effort, std::string("medium"));
}

TEST(openai_reasoning_flags) {
  ReasoningConfig c;
  CHECK_OK(reasoning_config_from_flags(Config(), engine::kInkling2Mini, &c));
  CHECK(c.default_on && !c.none_is_off && !c.hard_off && !c.strict);
  CHECK_EQ(c.default_effort, std::string("high"));
  CHECK_EQ(c.answer_reserve, 1024);
  Config cfg;
  cfg.set("default-reasoning", "off");
  cfg.set("default-reasoning-effort", "Medium");
  cfg.set("default-reasoning-budget", "256");
  cfg.set("max-reasoning-budget", "8192");
  cfg.set("reasoning-answer-reserve", "512");
  cfg.set("reasoning-none", "off");
  cfg.set("reasoning-off", "True-Zero");
  cfg.set("reasoning-conflicts", "strict");
  REQUIRE_OK(reasoning_config_from_flags(cfg, engine::kInkling2Mini, &c));
  CHECK(!c.default_on && c.none_is_off && c.hard_off && c.strict);
  CHECK_EQ(c.default_effort, std::string("medium"));
  CHECK_EQ(c.default_budget, 256);
  CHECK_EQ(c.max_budget, 8192);
  CHECK_EQ(c.answer_reserve, 512);
  for (const auto& bad : std::vector<std::pair<std::string, std::string>>{{"default-reasoning", "yes"},
                                                                          {"default-reasoning-effort", "huge"},
                                                                          {"default-reasoning-effort", "1.5"},
                                                                          {"default-reasoning-budget", "-1"},
                                                                          {"max-reasoning-budget", "x"},
                                                                          {"reasoning-none", "hint"},
                                                                          {"reasoning-off", "on"},
                                                                          {"reasoning-off", "hint"},
                                                                          {"reasoning-off", "hard"},
                                                                          {"reasoning-conflicts", "loose"}}) {
    Config b;
    b.set(bad.first, bad.second);
    ReasoningConfig out;
    const Status s = reasoning_config_from_flags(b, engine::kInkling2Mini, &out);
    if (s.is_ok() || s.message().find(bad.first) == std::string::npos)
      test::report_failure(__FILE__, __LINE__, bad.first + "=" + bad.second + ": " + s.to_string());
  }
}

TEST(openai_negative_budget_is_no_budget) {
  ReasoningConfig zero;
  zero.hard_off = zero.none_is_off = true;
  for (const ReasoningConfig& c : {ReasoningConfig(), strict_config(), zero}) {
    for (const char* e : {R"("thinking_budget":-1)", R"("thinking_budget":-500)", R"("reasoning":{"max_tokens":-1})",
                          R"("chat_template_kwargs":{"thinking_budget":-1})", R"("thinking":{"type":"enabled","budget_tokens":-1})"}) {
      Parsed p = reason(e, c);
      REQUIRE(p.ok);
      CHECK(p.req.reasoning.spec.mode == Mode::kOn);  // not 0, which is off
      CHECK_EQ(p.req.reasoning.spec.budget_tokens, 0);
      CHECK(p.req.reasoning.warnings.empty());
    }
    CHECK(reason(R"("thinking_budget":-1,"thinking":{"type":"disabled"})", c).req.reasoning.spec.mode != Mode::kOn);
  }
  // Next to a real budget the real one counts.
  CHECK_EQ(reason(R"("thinking_budget":-1,"reasoning":{"max_tokens":64})").req.reasoning.spec.budget_tokens, 64);
}

TEST(openai_reasoning_model_profile) {
  auto read = [](const engine::ModelProfile& profile, const char* off) {
    Config cfg;
    if (off) cfg.set("reasoning-off", off);
    ReasoningConfig c;
    CHECK_OK(reasoning_config_from_flags(cfg, profile, &c));
    return c;
  };
  const engine::ModelProfile plain{};  // a model with no exception: off means off
  const char* kOffVote = R"("thinking":{"type":"disabled"})";
  // No flag, a bare --reasoning-off ("true") and auto are the same.
  for (const char* off : {static_cast<const char*>(nullptr), "true", "auto"}) {
    const ReasoningConfig soft = read(engine::kInkling2Mini, off), zero = read(plain, off);
    CHECK(reason(kOffVote, soft).req.reasoning.spec.mode == Mode::kOff);
    CHECK(reason(kOffVote, zero).req.reasoning.spec.mode == Mode::kHardOff);
    CHECK(reason(R"("reasoning_effort":"none")", soft).req.reasoning.spec.mode == Mode::kOn);
    CHECK(reason(R"("reasoning_effort":"none")", zero).req.reasoning.spec.mode == Mode::kHardOff);
  }
  // true-zero forces it on a model that has no true zero: every form of off, and only off.
  ReasoningConfig forced = read(engine::kInkling2Mini, "true-zero");
  CHECK(reason(kOffVote, forced).req.reasoning.spec.mode == Mode::kHardOff);
  for (const char* e : {R"("reasoning_effort":"none")", R"("reasoning_effort":0)", R"("reasoning":{"effort":"none"})",
                        R"("chat_template_kwargs":{"reasoning_effort":"none"})",
                        R"("reasoning_effort":"none","thinking_budget":96)"})
    CHECK(reason(e, forced).req.reasoning.spec.mode == Mode::kHardOff);
  for (const char* e : {"", R"("reasoning_effort":"minimal")", R"("reasoning_effort":0.1)", R"("thinking_budget":96)"})
    CHECK(reason(e, forced).req.reasoning.spec.mode == Mode::kOn);
  CHECK(reason(R"("reasoning_effort":0)", read(engine::kInkling2Mini, nullptr)).req.reasoning.spec.mode == Mode::kOn);
  forced.default_on = false;
  CHECK(reason("", forced).req.reasoning.spec.mode == Mode::kHardOff);
  for (const char* e : {R"("reasoning_effort":"high")", R"("thinking_budget":96)"})
    CHECK(reason(e, forced).req.reasoning.spec.mode == Mode::kOn);
  // A server default of off is a true zero when the model supports it.
  ReasoningConfig zero = read(plain, nullptr);
  zero.default_on = false;
  CHECK(reason("", zero).req.reasoning.spec.mode == Mode::kHardOff);
  // The real command line: the bare flag parses and means auto.
  const char* argv[] = {"serve", "--reasoning-off", "--port=1"};
  auto cfg = Config::from_args(3, argv);
  REQUIRE_OK(cfg.status());
  ReasoningConfig bare;
  CHECK_OK(reasoning_config_from_flags(*cfg, engine::kInkling2Mini, &bare));
  CHECK(!bare.hard_off);
}

TEST(openai_has_reasoning_fields) {
  CHECK(!has_reasoning_fields(J(std::string(kMin) + "}")));
  CHECK(!has_reasoning_fields(J(with(R"("reasoning_effort":null,"thinking":null)"))));
  CHECK(has_reasoning_fields(J(with(R"("thinking_budget":0)"))));
  CHECK(has_reasoning_fields(J(with(R"("chat_template_kwargs":{})"))));
  CHECK(has_reasoning_fields(J(R"({"prompt":"x","include_reasoning":false})")));
}
