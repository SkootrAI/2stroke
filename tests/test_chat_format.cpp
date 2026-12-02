// The Inkling ChatFormat gives what render_tokens() and ResponseParser give (the calls the server made before).
#include <random>

#include "core/test.h"
#include "text/chat_format.h"
#include "text_test_util.h"

using namespace ts::text;
using namespace ts::text::testing;

namespace {
Message msg(Role role, std::string content) {
  Message m;
  m.role = role;
  m.content = std::move(content);
  return m;
}

struct Case {
  std::vector<Message> messages;
  std::vector<ToolDef> tools;
  RenderOptions options;
};

// The chat examples of the tokenizer vector file.
bool spec_case(const std::string& id, Case* c) {
  if (id == "c1") {
    c->messages = {msg(Role::kUser, "Hello, how are you?")};
  } else if (id == "c2") {
    Message a = msg(Role::kAssistant, "2+2 = 4.");
    a.reasoning_content = "Simple arithmetic.";
    c->messages = {msg(Role::kSystem, "You are a helpful assistant."), msg(Role::kUser, "What is 2+2?"), a,
                   msg(Role::kUser, "And 12345 times 2?")};
    c->options.reasoning_effort = "low";
  } else if (id == "c3") {
    Message a = msg(Role::kAssistant, "");
    a.reasoning_content = "I should call the weather tool.";
    a.tool_calls.push_back({"call_1", "get_weather", R"({"city":"Paris"})"});
    Message tool = msg(Role::kTool, R"({"temp_c": 18, "sky": "cloudy"})");
    tool.tool_call_id = "call_1";
    c->messages = {msg(Role::kUser, "What's the weather in Paris?"), a, tool};
    ToolDef t;
    t.name = "get_weather";
    t.description = "Get current weather";
    t.parameters_json = R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})";
    c->tools = {t};
  } else if (id == "c4" || id == "c4x") {
    Message m = msg(Role::kUser, "");
    m.content_is_parts = true;
    ContentPart img, txt;
    img.type = ContentPart::Type::kImage;
    img.image_index = 0;
    txt.text = "Describe this image.";
    m.parts = {img, txt};
    c->messages = {m};
    c->options.image_token_counts = {id == "c4" ? 1 : 6};
  } else {
    return false;
  }
  return true;
}

std::string dump(const std::vector<ChatDelta>& deltas) {
  std::string s;
  for (const ChatDelta& d : deltas)
    s += std::to_string(static_cast<int>(d.kind)) + "|" + d.text + "|" + std::to_string(d.tool_index) + "|" + d.tool_id +
         "|" + d.tool_name + (d.incomplete ? "!" : "") + "\n";
  return s;
}
}  // namespace

TEST(chat_format_spec_vectors) {
  REQUIRE_MODEL_TOKENIZER(t);
  const tjson::Value* v = vectors();
  if (!v) SKIP("tests/data/tokenizer-vectors.json is missing");
  const ChatFormat& f = inkling_chat_format();
  int checked = 0;
  for (const tjson::Value& ex : v->find("chat_examples")->array) {
    Case c;
    REQUIRE(spec_case(ex.find("id")->str, &c));
    for (bool thinking : {true, false}) {  // the effort alone decides an Inkling prompt
      c.options.thinking = thinking;
      auto r = f.render(c.messages, c.tools, c.options, *t);
      auto direct = render_tokens(c.messages, c.tools, c.options, *t);
      REQUIRE_OK(r);
      REQUIRE_OK(direct);
      CHECK(r->ids == direct.value());
      CHECK(r->ids == int_array(*ex.find("ids")));
      CHECK_EQ(r->stable_prefix, r->ids.size());
    }
    // stable_prefix: more messages keep those ids (a single-system-block rule would not).
    auto shorter = f.render(c.messages, c.tools, c.options, *t);
    c.messages.push_back(msg(Role::kUser, "And then?"));
    auto longer = f.render(c.messages, c.tools, c.options, *t);
    REQUIRE_OK(longer);
    REQUIRE(longer->ids.size() > shorter->stable_prefix);
    CHECK(std::equal(shorter->ids.begin(), shorter->ids.begin() + static_cast<long>(shorter->stable_prefix), longer->ids.begin()));
    ++checked;
  }
  CHECK_EQ(checked, 5);
  EncodeOptions plain;
  plain.allow_special = false;
  for (const char* name : {"get_weather", "f", "<|end_message|>", ""})
    CHECK(f.tool_name_ids(*t, name) == t->encode(name, plain));
}

TEST(chat_format_render_errors_pass_through) {
  ByteTokenizer t;
  Case c;
  c.messages = {msg(Role::kUser, "x")};
  c.options.reasoning_effort = "nope";
  const auto a = inkling_chat_format().render(c.messages, {}, c.options, t);
  const auto b = render_tokens(c.messages, {}, c.options, t);
  REQUIRE(!a.is_ok() && !b.is_ok());
  CHECK_EQ(a.status().to_string(), b.status().to_string());
}

TEST(chat_format_parser_is_the_response_parser) {
  ByteTokenizer t;
  std::mt19937 rng(3);
  const std::vector<TokenId> ids = {'{', '"', 'n', 0xC3, 0xA9, 200001, 200001, 200004, 200006, 200008, 200010, 200010, 200049, 200022, 199999};
  for (int run = 0; run < 2000; ++run) {
    ParseOptions o;
    o.tool_id_seed = 11 + static_cast<uint64_t>(run);
    o.include_reasoning = run % 2 == 0;
    ResponseParser a(t, o);
    const std::unique_ptr<ReplyParser> b = inkling_chat_format().make_parser(t, o);
    for (int k = 0; k < 40; ++k) {
      const TokenId id = ids[rng() % (run % 4 ? ids.size() - 1 : ids.size())];
      CHECK_EQ(dump(a.feed(id)), dump(b->feed(id)));
    }
    CHECK_EQ(dump(a.finish()), dump(b->finish()));
    CHECK_EQ(a.result().content, b->result().content);
    CHECK_EQ(a.result().reasoning_content, b->result().reasoning_content);
  }
  for (TokenId id = 199990; id < 200070; ++id) CHECK_EQ(inkling_chat_format().is_markup(t, id), t.is_special(id));
}
