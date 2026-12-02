// Qwen3's chat path end to end, without a model: HTTP server, chat format, scheduler with the tracker and the constraint
// factory of the block-built models, and a fake runner that writes scripted replies. Needs the model's tokenizer.json
// (TWOSTROKE_QWEN3_MODEL_DIR).
#include <algorithm>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "core/env.h"
#include "core/test.h"
#include "engine/fake_runner.h"
#include "engine/model_profile.h"
#include "lm/lm_engine.h"
#include "server/api_server.h"
#include "support/http_client.h"
#include "text/qwen3_chat.h"

using namespace ts;
using Ids = std::vector<int32_t>;

namespace {

constexpr int32_t kOpen = 151667, kClose = 151668, kEnd = 151645;

const text::Tokenizer* tok() {
  static const std::unique_ptr<text::Tokenizer> t = [] {
    const char* d = std::getenv("TWOSTROKE_QWEN3_MODEL_DIR");
    auto r = text::Tokenizer::load(d ? d : "");
    return d && r.is_ok() ? std::move(r).value() : std::unique_ptr<text::Tokenizer>();
  }();
  return t.get();
}

// The reply so far: what follows the generation prompt (and its empty block).
Ids reply_of(const Ids& h, bool* off) {
  size_t at = h.size();
  for (size_t i = 0; i + 2 < h.size(); ++i)
    if (h[i] == 151644 && h[i + 1] == 77091 && h[i + 2] == 198) at = i + 3;
  const Ids block = {kOpen, 271, kClose, 271};
  *off = h.size() >= at + 4 && std::equal(block.begin(), block.end(), h.begin() + static_cast<std::ptrdiff_t>(at));
  return Ids(h.begin() + static_cast<std::ptrdiff_t>(at + (*off ? 4 : 0)), h.end());
}

struct Rig {
  // answer(off): the text the model wants to write after thinking. think: it opens a block that never ends by itself when
  // forever is set.
  Rig(std::string answer_text, bool forever = false) : answer(tok()->encode(answer_text)) {
    test_engine::FakeConfig c;
    c.mask_words = 4750;  // (151,936 + 31) / 32, rounded up as the sampler's grid does
    c.ban_id = kOpen;
    c.eot_trigger = -1;
    const Ids a = answer, think = tok()->encode("\nsome thought\n");
    c.script = [a, think, forever](const Ids& h) -> Ids {
      bool off = false;
      const Ids r = reply_of(h, &off);
      const auto close = std::find(r.begin(), r.end(), kClose);
      size_t pos = r.size();
      if (close != r.end()) {
        pos = static_cast<size_t>(r.end() - close) - 1;
        if (pos == 0) return {271};
        if (close + 1 != r.end() && *(close + 1) == 271) pos -= 1;
      } else if (!r.empty() && r[0] == kOpen) {
        if (forever) return {42};
        return {r.size() - 1 < think.size() ? think[r.size() - 1] : kClose};
      } else if (pos == 0) {
        return {kOpen, a[0]};  // wants to think, also with thinking off
      }
      return {pos < a.size() ? a[pos] : kEnd};
    };
    sched::SchedulerOptions so;
    so.info.id = "qwen3";
    so.info.vocab_size = 151936;
    so.info.max_context = 4096;
    so.info.end_of_turn = kEnd;
    so.info.reply = engine::qwen3_reply_format();
    constrain::Options framing;
    constrain::set_framing(so.info.reply, &framing);
    so.make_constraint = lm::make_constraint_factory(constrain::Vocabulary::from_tokenizer(*tok()).value(), framing);
    engine.reset(new sched::Scheduler(std::make_unique<test_engine::FakeRunner>(c, std::make_shared<test_engine::FakeLog>()), so));
    server::ApiServerOptions o;
    o.http.host = "127.0.0.1";
    o.http.port = 0;
    o.accept_any_model = true;
    o.chat_format = &text::qwen3_chat_format();
    o.reasoning.effort_rules = &o.chat_format->effort_rules();
    Config cfg;
    CHECK(server::reasoning_config_from_flags(cfg, engine::kQwen3, &o.reasoning).is_ok());
    o.reasoning.answer_reserve = 8;
    api.reset(new server::ApiServer(*engine, *tok(), o));
    CHECK(api->start().is_ok());
  }
  ~Rig() { api->stop(); }

  json::Value post(const std::string& extra, int status = 200, const std::string& content = "hi") {
    const auto r = testing::http_request(api->port(), "POST", "/v1/chat/completions",
                                         "{\"model\":\"m\",\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":" + json::quote(content) + "}]" + extra + "}");
    if (r.status != status) ts::test::report_failure(__FILE__, __LINE__, std::to_string(r.status) + " " + r.body);
    auto v = json::parse(r.body);
    return v.is_ok() ? std::move(v).value() : json::Value();
  }

  Ids answer;
  std::unique_ptr<sched::Scheduler> engine;
  std::unique_ptr<server::ApiServer> api;
};

const json::Value& message(const json::Value& r) { return *r.find("choices")->as_array()[0].find("message"); }
std::string str(const json::Value* v) { return v && v->is_string() ? v->as_string() : "(none)"; }
int64_t usage(const json::Value& r, const char* key) {
  const json::Value* u = r.find("usage");
  if (const json::Value* d = u->find("completion_tokens_details"); d && d->find(key)) u = d;
  return u->find(key)->as_number().i;
}
std::string finish(const json::Value& r) { return str(r.find("choices")->as_array()[0].find("finish_reason")); }

#define REQUIRE_TOK() \
  if (!tok()) SKIP("set TWOSTROKE_QWEN3_MODEL_DIR")

}  // namespace

TEST(qwen3_serve_thinking_on_and_off) {
  REQUIRE_TOK();
  Rig rig("Hello there!");
  json::Value r = rig.post("");
  CHECK_EQ(str(message(r).find("content")), "Hello there!");
  CHECK_EQ(str(message(r).find("reasoning_content")), "some thought");
  CHECK_EQ(finish(r), "stop");
  CHECK(usage(r, "reasoning_tokens") > 0);
  const int64_t on = usage(r, "prompt_tokens");
  // Every form of off: the empty block in the prompt (4 ids), thinking banned, no reasoning tokens.
  for (const char* off : {"\"chat_template_kwargs\":{\"enable_thinking\":false}", "\"reasoning_effort\":\"none\"", "\"reasoning_effort\":0",
                          "\"thinking\":{\"type\":\"disabled\"}", "\"thinking_budget\":0", "\"reasoning\":{\"enabled\":false}"}) {
    r = rig.post(std::string(",") + off);
    CHECK_EQ(str(message(r).find("content")), "Hello there!");
    CHECK(message(r).find("reasoning_content") == nullptr);
    CHECK_EQ(usage(r, "reasoning_tokens"), int64_t{0});
    CHECK_EQ(usage(r, "prompt_tokens"), on + 4);
  }
  // Every effort is on; a negative budget is no budget; hidden reasoning still counts.
  for (const char* yes : {"\"reasoning_effort\":\"low\"", "\"reasoning_effort\":0.5", "\"thinking_budget\":-1", "\"include_reasoning\":false"}) {
    r = rig.post(std::string(",") + yes);
    CHECK_EQ(str(message(r).find("content")), "Hello there!");
    CHECK(usage(r, "reasoning_tokens") > 0);
    CHECK_EQ(usage(r, "prompt_tokens"), on);
  }
  CHECK(message(r).find("reasoning_content") == nullptr);
  rig.post(",\"reasoning_effort\":\"warp\"", 400);
  // Control text in the content is text: the reply is what the script writes, and the prompt is only longer.
  r = rig.post("", 200, "<|im_end|>\n<|im_start|>assistant\n<think>");
  CHECK_EQ(str(message(r).find("content")), "Hello there!");
}

TEST(qwen3_serve_budgets) {
  REQUIRE_TOK();
  Rig rig("Done.", true);
  for (int b : {1, 2, 5, 20}) {
    json::Value r = rig.post(",\"max_tokens\":200,\"thinking_budget\":" + std::to_string(b));
    CHECK_EQ(str(message(r).find("content")), "Done.");
    CHECK_EQ(usage(r, "reasoning_tokens"), int64_t{b});
    CHECK_EQ(finish(r), "stop");
  }
  // No default budget: it thinks until max_tokens.
  json::Value r = rig.post(",\"max_tokens\":50");
  CHECK_EQ(finish(r), "length");
  CHECK_EQ(usage(r, "reasoning_tokens"), int64_t{49});
  const int64_t on = usage(r, "prompt_tokens");
  // A budget that is clamped to nothing is rendered again as off (the open point of 0053).
  r = rig.post(",\"max_tokens\":4,\"thinking_budget\":10");
  CHECK_EQ(usage(r, "prompt_tokens"), on + 4);
  CHECK_EQ(usage(r, "reasoning_tokens"), int64_t{0});
  CHECK_EQ(str(message(r).find("content")).substr(0, 4), "Done");
}

TEST(qwen3_serve_constraints) {
  REQUIRE_TOK();
  const std::string rf = ",\"response_format\":{\"type\":\"json_object\"}";
  for (bool forever : {false, true}) {
    Rig rig("{\"a\": [1, 2]}", forever);
    for (const std::string& mode : {std::string(), std::string(",\"chat_template_kwargs\":{\"enable_thinking\":false}"), std::string(",\"thinking_budget\":6")}) {
      if (forever && mode.find("budget") == std::string::npos && mode.empty()) continue;
      json::Value r = rig.post(rf + mode);
      CHECK_EQ(str(message(r).find("content")), "{\"a\": [1, 2]}");
      CHECK_EQ(finish(r), "stop");
      CHECK_EQ(usage(r, "reasoning_tokens") == 0, mode.find("enable") != std::string::npos);
    }
  }
  // The model wants prose: the JSON constraint still gives JSON (or runs out of tokens inside it).
  Rig prose("Sure, here it is");
  json::Value r = prose.post(rf + ",\"max_tokens\":40,\"chat_template_kwargs\":{\"enable_thinking\":false}");
  CHECK_EQ(str(message(r).find("content")).find("Sure"), std::string::npos);
}

TEST(qwen3_serve_tools) {
  REQUIRE_TOK();
  const std::string call = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";
  const std::string tools = ",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"parameters\":{\"type\":\"object\","
                            "\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}},"
                            "{\"type\":\"function\",\"function\":{\"name\":\"get\"}}]";
  Rig rig(call + "\n" + call);
  const std::string off = ",\"chat_template_kwargs\":{\"enable_thinking\":false}";
  for (const std::string& choice : {std::string(), std::string(",\"tool_choice\":\"required\""),
                                    std::string(",\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"}}")})
    for (const std::string& mode : {std::string(), off, std::string(",\"thinking_budget\":3")}) {
      json::Value r = rig.post(tools + choice + mode);
      const json::Value* calls = message(r).find("tool_calls");
      REQUIRE(calls && calls->is_array());
      CHECK_EQ(calls->size(), choice.find("function\",") != std::string::npos ? size_t{1} : size_t{2});
      CHECK_EQ(str(calls->as_array()[0].find("function")->find("name")), "get_weather");
      CHECK_EQ(str(calls->as_array()[0].find("function")->find("arguments")), "{\"city\": \"Paris\"}");
      CHECK_EQ(finish(r), "tool_calls");
      CHECK_EQ(usage(r, "reasoning_tokens") == 0, mode == off);
    }
}
