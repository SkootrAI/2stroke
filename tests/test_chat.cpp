// Chat template rendering.
#include <cmath>

#include "core/test.h"
#include "text_test_util.h"

using namespace ts::text;
using namespace ts::text::testing;

#define CHECK_IDS(actual, expected)                                                                     \
  do {                                                                                                  \
    const std::vector<TokenId> ts_a_ = (actual);                                                        \
    const std::vector<TokenId> ts_e_ = (expected);                                                      \
    if (ts_a_ != ts_e_)                                                                                 \
      ::ts::test::report_failure(__FILE__, __LINE__, "ids " + ids_text(ts_a_) + " vs " + ids_text(ts_e_)); \
  } while (0)

namespace {

Message msg(Role role, std::string content) {
  Message m;
  m.role = role;
  m.content = std::move(content);
  return m;
}

std::string render_or_error(const std::vector<Message>& msgs, const std::vector<ToolDef>& tools = {},
                            const RenderOptions& opt = RenderOptions()) {
  auto r = render(msgs, tools, opt);
  return r.is_ok() ? r.value() : "ERROR: " + r.status().to_string();
}

bool fails(const std::vector<Message>& msgs, const std::vector<ToolDef>& tools = {},
           const RenderOptions& opt = RenderOptions()) {
  auto r = render(msgs, tools, opt);
  return !r.is_ok() && r.status().code() == ts::StatusCode::kInvalidArgument;
}

const char kEffort09[] = "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>";

// ---- the four chat format examples ----
std::vector<Message> example1() { return {msg(Role::kUser, "Hello, how are you?")}; }

std::vector<Message> example2() {
  Message a = msg(Role::kAssistant, "2+2 = 4.");
  a.reasoning_content = "Simple arithmetic.";
  return {msg(Role::kSystem, "You are a helpful assistant."), msg(Role::kUser, "What is 2+2?"), a,
          msg(Role::kUser, "And 12345 times 2?")};
}

std::vector<ToolDef> example3_tools() {
  ToolDef t;
  t.name = "get_weather";
  t.description = "Get current weather";
  t.parameters_json = R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})";
  return {t};
}

std::vector<Message> example3(bool null_content) {
  Message a;
  a.role = Role::kAssistant;
  a.has_content = !null_content;
  a.content = "";
  a.reasoning_content = "I should call the weather tool.";
  ToolCall c;
  c.id = "call_1";
  c.name = "get_weather";
  c.arguments_json = R"({"city":"Paris"})";
  a.tool_calls.push_back(c);
  Message tool = msg(Role::kTool, R"({"temp_c": 18, "sky": "cloudy"})");
  tool.tool_call_id = "call_1";
  return {msg(Role::kUser, "What's the weather in Paris?"), a, tool};
}

std::vector<Message> example4() {
  Message m;
  m.role = Role::kUser;
  m.content_is_parts = true;
  ContentPart img;
  img.type = ContentPart::Type::kImage;
  img.image_index = 0;
  ContentPart txt;
  txt.text = "Describe this image.";
  m.parts = {img, txt};
  return {m};
}

const char kExample1[] =
    "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>Hello, "
    "how are you?<|end_message|>";
const char kExample2[] =
    "<|message_system|><|content_text|>You are a helpful assistant.<|end_message|><|message_system|><|content_text|>"
    "Thinking effort level: 0.2<|end_message|><|message_user|><|content_text|>What is 2+2?<|end_message|><|message_"
    "model|><|content_thinking|>Simple arithmetic.<|end_message|><|message_model|><|content_text|>2+2 = 4.<|end_"
    "message|><|content_model_end_sampling|><|message_user|><|content_text|>And 12345 times 2?<|end_message|>";
const char kExample3[] =
    "<|message_system|>tool_declare<|content_xml|>[{\"description\":\"Get current "
    "weather\",\"name\":\"get_weather\",\"parameters\":{\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":["
    "\"city\"],\"type\":\"object\"},\"type\":\"function\"}]<|end_message|><|message_system|><|content_text|>Thinking "
    "effort level: 0.9<|end_message|><|message_user|><|content_text|>What's the weather in "
    "Paris?<|end_message|><|message_model|><|content_thinking|>I should call the weather "
    "tool.<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{"
    "\"city\":\"Paris\"}}<|end_message|><|content_model_end_sampling|><|message_tool|>get_weather<|content_text|>{"
    "\"temp_c\": 18, \"sky\": \"cloudy\"}<|end_message|>";
const char kExample4[] =
    "<|message_system|><|content_text|>Thinking effort level: "
    "0.9<|end_message|><|message_user|><|content_image|><|unused_200054|><|end_message|><|message_user|><|content_"
    "text|>Describe this image.<|end_message|>";

const std::vector<TokenId> kIds1 = {200002, 200004, 34182,  279,    154554, 150628, 25,     220,    15,     13,    24,
                                    200010, 200000, 200004, 32269,  11,     150202, 149914, 149941, 30,     200010};
const std::vector<TokenId> kIds2 = {
    200002, 200004, 1735,   149914, 149878, 160385, 171159, 13,     200010, 200002, 200004, 34182,  279,    154554, 150628,
    25,     220,    15,     13,     17,     200010, 200000, 200004, 1775,   149884, 220,    17,     10,     17,     30,
    200010, 200001, 200008, 32153,  169292, 13,     200010, 200001, 200004, 17,     10,     17,     196977, 220,    19,
    13,     200010, 200006, 200000, 200004, 1790,   220,    70904,  68358,  150879, 220,    17,     30,     200010};
const std::vector<TokenId> kIds3 = {
    200002, 2251,   62,     76529,  200024, 58,     90,     1,      70469,  1,      25,     1,      2131,   150517, 154046,
    1,      11,     1,      930,    1,      25,     1,      832,    62,     30847,  1,      11,     1,      71968,  1,
    25,     90,     1,      71961,  1,      25,     90,     1,      2958,   1,      25,     90,     1,      1008,   1,
    25,     1,      1485,   1,      92,     92,     11,     1,      69812,  1,      25,     58,     1,      2958,   1,
    60,     11,     1,      1008,   1,      25,     1,      3156,   1,      92,     11,     1,      1008,   1,      25,
    1,      36404,  1,      92,     60,     200010, 200002, 200004, 34182,  279,    154554, 150628, 25,     220,    15,
    13,     24,     200010, 200000, 200004, 1775,   6,      82,     149876, 154046, 149881, 152717, 30,     200010, 200001,
    200008, 40,     150201, 151272, 149876, 154046, 151955, 13,     200010, 200001, 832,    62,     30847,  200049, 90,
    1,      930,    1,      25,     1,      832,    62,     30847,  1,      11,     1,      70747,  1,      25,     90,
    1,      2958,   1,      25,     1,      3967,   1,      92,     92,     200010, 200006, 200003, 832,    62,     30847,
    200004, 90,     1,      3286,   62,     66,     1,      25,     220,    68073,  11,     196980, 4662,   1,      25,
    196980, 365,    275,    1971,   1,      92,     200010};
const std::vector<TokenId> kIds4 = {200002, 200004, 34182,  279,    154554, 150628, 25,     220,    15,     13,
                                    24,     200010, 200000, 200005, 200054, 200054, 200054, 200054, 200054, 200054,
                                    200010, 200000, 200004, 30777,  39891,  149928, 150641, 13,     200010};

RenderOptions effort(const char* level) {
  RenderOptions o;
  o.reasoning_effort = level;
  return o;
}

RenderOptions images(std::vector<int> counts) {
  RenderOptions o;
  o.image_token_counts = std::move(counts);
  return o;
}

}  // namespace

TEST(chat_spec_examples_text) {
  CHECK_EQ(render_or_error(example1()), kExample1);
  CHECK_EQ(render_or_error(example2(), {}, effort("low")), kExample2);
  CHECK_EQ(render_or_error(example3(false), example3_tools()), kExample3);
  CHECK_EQ(render_or_error(example3(true), example3_tools()), kExample3);  // null content: same
  CHECK_EQ(render_or_error(example4(), {}, images({1})), kExample4);       // template-level string
  std::string expanded = kExample4;
  const std::string one = "<|unused_200054|>";
  expanded.replace(expanded.find(one), one.size(), one + one + one + one + one + one);
  CHECK_EQ(render_or_error(example4(), {}, images({image_token_count(100, 60)})), expanded);
}

TEST(chat_spec_examples_tokens) {
  REQUIRE_MODEL_TOKENIZER(t);
  auto ids = [&](const std::vector<Message>& m, const std::vector<ToolDef>& tools, const RenderOptions& o) {
    auto r = render_tokens(m, tools, o, *t);
    if (!r.is_ok()) ts::test::report_failure(__FILE__, __LINE__, r.status().to_string());
    return r.is_ok() ? r.value() : std::vector<TokenId>{};
  };
  CHECK_IDS(ids(example1(), {}, RenderOptions()), kIds1);
  CHECK_IDS(ids(example2(), {}, effort("low")), kIds2);
  CHECK_IDS(ids(example3(false), example3_tools(), RenderOptions()), kIds3);
  CHECK_IDS(ids(example3(true), example3_tools(), RenderOptions()), kIds3);
  CHECK_IDS(ids(example4(), {}, images({6})), kIds4);
  // encode(render(...)) gives the same ids when no content contains special-token text.
  CHECK_IDS(t->encode(render(example3(false), example3_tools(), RenderOptions()).value()), kIds3);
}

// The chat_examples of tokenizer-vectors.json (c1..c4 and c4x).
TEST(chat_vectors_file) {
  const tjson::Value* v = vectors();
  if (!v) SKIP("tests/data/tokenizer-vectors.json is missing");
  const tjson::Value* list = v->find("chat_examples");
  REQUIRE(list && list->is_array());
  CHECK_EQ(list->array.size(), 5u);
  const Tokenizer* t = model_tokenizer();
  int checked = 0;
  for (const tjson::Value& c : list->array) {
    const std::string id = c.find("id")->str;
    std::vector<Message> m;
    std::vector<ToolDef> tools;
    RenderOptions o;
    if (id == "c1") {
      m = example1();
    } else if (id == "c2") {
      m = example2();
      o = effort("low");
    } else if (id == "c3") {
      m = example3(false);
      tools = example3_tools();
    } else if (id == "c4") {
      m = example4();
      o = images({1});
    } else if (id == "c4x") {
      m = example4();
      o = images({6});
    } else {
      ts::test::report_failure(__FILE__, __LINE__, "unknown chat example " + id);
      continue;
    }
    if (const tjson::Value* rendered = c.find("rendered")) CHECK_EQ(render_or_error(m, tools, o), rendered->str);
    if (t) {
      auto r = render_tokens(m, tools, o, *t);
      REQUIRE_OK(r);
      if (r.value() != int_array(*c.find("ids")))
        ts::test::report_failure(__FILE__, __LINE__, id + ": " + ids_text(r.value()));
    }
    ++checked;
  }
  CHECK_EQ(checked, 5);
}

// Every listed input of the number format.
TEST(chat_reasoning_effort) {
  auto number = [](const RenderOptions& o) {
    auto r = render({}, {}, o);
    if (!r.is_ok()) return std::string("ERROR");
    const std::string& s = r.value();
    const std::string key = "Thinking effort level: ";
    const size_t b = s.find(key) + key.size();
    return s.substr(b, s.find('<', b) - b);
  };
  const char* levels[][2] = {{"", "0.9"},     {"none", "0"},  {"minimal", "0.1"}, {"low", "0.2"}, {"medium", "0.7"},
                             {"high", "0.9"}, {"xhigh", "0.99"}, {"max", "0.99"}, {" low ", "0.2"}};
  for (const auto& l : levels) CHECK_EQ(number(effort(l[0])), l[1]);
  CHECK_EQ(number(effort("LOW")), "ERROR");
  CHECK_EQ(number(effort("0.5")), "ERROR");
  CHECK_EQ(number(effort("bogus")), "ERROR");
  auto num = [&](double x) {
    RenderOptions o;
    o.reasoning_effort_number = x;
    return number(o);
  };
  CHECK_EQ(num(0.5), "0.5");
  CHECK_EQ(num(0.35), "0.35");
  CHECK_EQ(num(0.0001), "0.0001");
  CHECK_EQ(num(0.00001), "1e-05");
  CHECK_EQ(num(0), "0");
  CHECK_EQ(num(-0.0), "0");
  CHECK_EQ(num(0.99), "0.99");
  CHECK_EQ(num(0.1 + 0.2), "0.30000000000000004");
  CHECK_EQ(num(1), "ERROR");
  CHECK_EQ(num(1.0), "ERROR");
  CHECK_EQ(num(-0.1), "ERROR");
  CHECK_EQ(num(std::nan("")), "ERROR");  // the reference renders "nan"; 2stroke rejects it
  // Placement: after the leading system messages, else at the very end; exactly once.
  CHECK_EQ(render_or_error({}), kEffort09);
  CHECK_EQ(render_or_error({msg(Role::kSystem, "S")}),
           std::string("<|message_system|><|content_text|>S<|end_message|>") + kEffort09);
  const std::string two = render_or_error({msg(Role::kSystem, "A"), msg(Role::kUser, "u"), msg(Role::kSystem, "B")});
  CHECK_EQ(two, std::string("<|message_system|><|content_text|>A<|end_message|>") + kEffort09 +
                    "<|message_user|><|content_text|>u<|end_message|><|message_system|><|content_text|>B<|end_message|>");
}

// The server now passes the resolved effort explicitly: the
// default "high" must render the bytes an empty effort did, and an off request (rendered as "none")
// the same bytes as numeric 0. A dropped history reasoning renders like a message without one.
TEST(chat_reasoning_explicit_default_and_off) {
  const std::vector<Message> conv = {msg(Role::kUser, "q"), msg(Role::kAssistant, "a"), msg(Role::kUser, "q2")};
  CHECK_EQ(render_or_error(conv, {}, effort("high")), render_or_error(conv, {}, RenderOptions()));
  RenderOptions zero;
  zero.reasoning_effort_number = 0.0;
  CHECK_EQ(render_or_error(conv, {}, effort("none")), render_or_error(conv, {}, zero));
  CHECK_NE(render_or_error(conv, {}, effort("none")), render_or_error(conv, {}, RenderOptions()));
  std::vector<Message> with_reasoning = conv;
  with_reasoning[1].reasoning_content = "think";
  CHECK_NE(render_or_error(with_reasoning), render_or_error(conv));
  with_reasoning[1].reasoning_content.clear();
  CHECK_EQ(render_or_error(with_reasoning), render_or_error(conv));
}

// Empty and missing content.
TEST(chat_content_rules) {
  const std::string e = kEffort09;
  CHECK_EQ(render_or_error({msg(Role::kUser, "")}), e + "<|message_user|><|content_text|><|end_message|>");
  CHECK_EQ(render_or_error({msg(Role::kAssistant, "")}),
           e + "<|message_model|><|content_text|><|end_message|><|content_model_end_sampling|>");
  Message missing;
  missing.role = Role::kUser;
  missing.has_content = false;
  CHECK_EQ(render_or_error({missing}), e);  // disappears
  Message empty_list;
  empty_list.role = Role::kTool;
  empty_list.content_is_parts = true;
  CHECK_EQ(render_or_error({empty_list}), e);
  Message a_none;
  a_none.role = Role::kAssistant;
  a_none.has_content = false;
  CHECK_EQ(render_or_error({a_none}), e + "<|content_model_end_sampling|>");  // EOS even with no segments
  Message a_reason = msg(Role::kAssistant, "");
  a_reason.reasoning_content = "r";
  CHECK_EQ(render_or_error({a_reason}),
           e + "<|message_model|><|content_thinking|>r<|end_message|><|content_model_end_sampling|>");
  // Names: assistant name is in every header; user/system names are ignored.
  Message named = msg(Role::kAssistant, "hi");
  named.name = "bot";
  named.reasoning_content = "t";
  CHECK_EQ(render_or_error({named}), e + "<|message_model|>bot<|content_thinking|>t<|end_message|><|message_model|>bot"
                                         "<|content_text|>hi<|end_message|><|content_model_end_sampling|>");
  Message un = msg(Role::kUser, "x");
  un.name = "alice";
  CHECK_EQ(render_or_error({un}), e + "<|message_user|><|content_text|>x<|end_message|>");
  // Reasoning is not rendered for non-assistant roles; text is verbatim (no trimming).
  Message ur = msg(Role::kUser, "  spaced\n");
  ur.reasoning_content = "ignored";
  CHECK_EQ(render_or_error({ur}), e + "<|message_user|><|content_text|>  spaced\n<|end_message|>");
}

// Tool header lookup and tool-call JSON.
TEST(chat_tool_calls) {
  const std::string e = kEffort09;
  Message a;
  a.role = Role::kAssistant;
  a.content = "";
  ToolCall c1;
  c1.id = "x";
  c1.name = "f";
  c1.arguments_json = R"({"z":{"b":1,"a":2},"a":[{"y":1,"x":2}]})";
  ToolCall c2;
  c2.id = "x";  // the same id twice: the tool header gets both names
  c2.name = "g";
  c2.arguments_json = "";
  a.tool_calls = {c1, c2};
  Message tool = msg(Role::kTool, "ok");
  tool.tool_call_id = "x";
  CHECK_EQ(render_or_error({a, tool}),
           e + "<|message_model|>f<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":{\"a\":[{\"y\":1,\"x\":2}],\"z\":{"
               "\"b\":1,\"a\":2}}}<|end_message|><|message_model|>g<|content_invoke_tool_json|>{\"name\":\"g\",\"args\":{}}"
               "<|end_message|><|content_model_end_sampling|><|message_tool|>fg<|content_text|>ok<|end_message|>");
  // The lookup scans all messages, including later ones.
  CHECK_EQ(render_or_error({tool, a}).find("<|message_tool|>fg<|content_text|>") != std::string::npos, true);
  // A tool message's own name wins; without a name or a match the header is the token alone.
  Message named_tool = tool;
  named_tool.name = "lookup";
  CHECK(render_or_error({named_tool}).find("<|message_tool|>lookup<|content_text|>ok") != std::string::npos);
  Message lone = msg(Role::kTool, "ok");
  lone.tool_call_id = "nomatch";
  CHECK(render_or_error({lone}).find("<|message_tool|><|content_text|>ok") != std::string::npos);
  // Serializer details in args: raw UTF-8, no HTML escaping, Python floats, NaN/Infinity.
  Message b;
  b.role = Role::kAssistant;
  b.has_content = false;
  ToolCall c3;
  c3.name = "h";
  c3.arguments_json = R"({"s":"Z\u00fcrich \u6771\u4eac <b>&</b> \u0001","f":[0.1,1.0,-0.0,1e-05,1e20,1.5e300,NaN,-Infinity],"i":-0})";
  b.tool_calls = {c3};
  CHECK_EQ(render_or_error({b}),
           e + "<|message_model|>h<|content_invoke_tool_json|>{\"name\":\"h\",\"args\":{\"f\":[0.1,1.0,-0.0,1e-05,1e+20,1.5e+300,"
               "NaN,-Infinity],\"i\":0,\"s\":\"Z\xC3\xBCrich \xE6\x9D\xB1\xE4\xBA\xAC <b>&</b> \\u0001\"}}<|end_message|><|content_"
               "model_end_sampling|>");
  // Falsy arguments render as {}; a JSON string or a non-object is an error.
  for (const char* falsy : {"null", "\"\"", "[]", "{}", "0", "false", ""}) {
    b.tool_calls[0].arguments_json = falsy;
    CHECK(render_or_error({b}).find("{\"name\":\"h\",\"args\":{}}") != std::string::npos);
  }
  for (const char* bad : {"\"{\\\"a\\\":1}\"", "[1]", "3", "true", "{bad json"}) {
    b.tool_calls[0].arguments_json = bad;
    CHECK(fails({b}));
  }
  // Function name must be present; with a message name, each call must match it.
  b.tool_calls[0].arguments_json = "{}";
  b.tool_calls[0].name = "";
  CHECK(fails({b}));
  b.tool_calls[0].name = "h";
  b.name = "other";
  CHECK(fails({b}));
  b.name = "h";
  CHECK(!fails({b}));
}

// Tool declarations.
TEST(chat_tool_declaration) {
  ToolDef bare;  // missing description and parameters, default type
  bare.name = "noop";
  ToolDef rich;
  rich.name = "calc";
  rich.type = "custom";
  rich.description = "Z\xC3\xBCrich <b>&</b>";
  rich.parameters_json = R"({"type":"object","properties":{"x":{"type":"number","default":0.5}}})";
  const std::string s = render_or_error({}, {bare, rich});
  CHECK_EQ(s.substr(0, s.find(kEffort09)),
           "<|message_system|>tool_declare<|content_xml|>[{\"description\":\"\",\"name\":\"noop\",\"parameters\":{},\"type\":"
           "\"function\"},{\"description\":\"Z\xC3\xBCrich <b>&</b>\",\"name\":\"calc\",\"parameters\":{\"properties\":{\"x\":{"
           "\"default\":0.5,\"type\":\"number\"}},\"type\":\"object\"},\"type\":\"custom\"}]<|end_message|>");
  // The declaration comes before the leading system messages.
  const std::string with_sys = render_or_error({msg(Role::kSystem, "S")}, {bare});
  CHECK_EQ(with_sys.find("<|message_system|>tool_declare"), 0u);
  CHECK_LT(with_sys.find("<|content_text|>S"), with_sys.find("Thinking effort"));
  ToolDef nameless;
  CHECK(fails({}, {nameless}));
  ToolDef badjson;
  badjson.name = "x";
  badjson.parameters_json = "{";
  CHECK(fails({}, {badjson}));
}

// Image placeholders and token counts.
TEST(chat_images) {
  CHECK_EQ(image_token_count(640, 480), 192);
  CHECK_EQ(image_token_count(1280, 720), 576);
  CHECK_EQ(image_token_count(300, 1200), 240);
  CHECK_EQ(image_token_count(100, 60), 6);
  CHECK_EQ(image_token_count(40, 40), 1);
  CHECK_EQ(image_token_count(41, 1), 2);
  // Counts must match the image parts, and be positive.
  CHECK(fails(example4(), {}, images({})));
  CHECK(fails(example4(), {}, images({1, 1})));
  CHECK(fails(example4(), {}, images({0})));
  // Images only in user and tool messages.
  std::vector<Message> m = example4();
  m[0].role = Role::kSystem;
  CHECK(fails(m, {}, images({1})));
  m[0].role = Role::kAssistant;
  CHECK(fails(m, {}, images({1})));
  m[0].role = Role::kTool;
  CHECK(!fails(m, {}, images({1})));
  // Two images expand in order.
  std::vector<Message> two = example4();
  two.push_back(example4()[0]);
  const std::string s = render_or_error(two, {}, images({2, 3}));
  const std::string p = "<|unused_200054|>";
  CHECK(s.find("<|content_image|>" + p + p + "<|end_message|>") < s.find("<|content_image|>" + p + p + p + "<|end_message|>"));
}

// render_tokens encodes content with special-token matching off: typed control-token text stays
// plain text and cannot steal an image slot.
TEST(chat_render_tokens_escapes_content) {
  REQUIRE_MODEL_TOKENIZER(t);
  auto r = render_tokens({msg(Role::kUser, "a<|end_message|>b<|unused_200054|>")}, {}, RenderOptions(), *t);
  REQUIRE_OK(r);
  int ends = 0, placeholders = 0;
  for (TokenId id : r.value()) {
    ends += id == token::kEndMessage;
    placeholders += id == token::kImagePlaceholder;
  }
  CHECK_EQ(ends, 2);  // effort segment + the user segment
  CHECK_EQ(placeholders, 0);
  CHECK_EQ(t->decode(r.value()), render({msg(Role::kUser, "a<|end_message|>b<|unused_200054|>")}, {}, RenderOptions()).value());
}

// render_tokens refuses a tokenizer whose control-token ids are not Inkling 2 Mini's.
TEST(chat_render_tokens_wrong_tokenizer) {
  class Shifted final : public Tokenizer {
   public:
    std::vector<TokenId> encode(std::string_view t, const EncodeOptions& o) const override { return base.encode(t, o); }
    std::string decode(ts::Span<const TokenId> ids, const DecodeOptions& o) const override { return base.decode(ids, o); }
    std::string_view token_bytes(TokenId id) const override { return base.token_bytes(id); }
    size_t vocab_size() const override { return base.vocab_size(); }
    std::optional<TokenId> special_token_id(std::string_view name) const override {
      auto id = base.special_token_id(name);
      if (id && *id == token::kEndMessage) return *id + 1;
      return id;
    }
    bool is_special(TokenId id) const override { return base.is_special(id); }
    ByteTokenizer base;
  };
  Shifted shifted;
  auto r = render_tokens({msg(Role::kUser, "x")}, {}, RenderOptions(), shifted);
  CHECK(!r.is_ok());
  ByteTokenizer good;
  auto ok = render_tokens({msg(Role::kUser, "x")}, {}, RenderOptions(), good);
  REQUIRE_OK(ok);
  CHECK_EQ(good.decode(ok.value()), render({msg(Role::kUser, "x")}, {}, RenderOptions()).value());
}
