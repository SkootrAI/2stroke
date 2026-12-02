// Qwen3's chat format: the renders of both reference sets by id, the published rows,
// what history keeps, injection, the reply parser, and the choice of a format by template hash.
#include <algorithm>
#include <cstring>
#include <random>

#include "core/test.h"
#include "engine/reasoning_tracker.h"
#include "text/qwen3_chat.h"
#include "text_test_util.h"

using namespace ts::text;
using namespace ts::text::testing;
namespace tj = ts::text::tjson;
using Ids = std::vector<TokenId>;

namespace {

std::string dir(const char* name) {
  const char* e = std::getenv(name);
  return e ? e : "";
}

const Tokenizer* qwen() {
  static const std::unique_ptr<Tokenizer> t = [] {
    std::unique_ptr<Tokenizer> none;
    const std::string d = dir("TWOSTROKE_QWEN3_MODEL_DIR");
    if (d.empty()) return none;
    auto r = Tokenizer::load(d);
    if (!r.is_ok()) {
      ts::test::report_failure(__FILE__, __LINE__, r.status().to_string());
      return none;
    }
    return std::move(r).value();
  }();
  return t.get();
}
#define REQUIRE_QWEN(var)        \
  const Tokenizer* var = qwen(); \
  if (!var) SKIP("set TWOSTROKE_QWEN3_MODEL_DIR to a directory with Qwen3's tokenizer.json")

std::string npy_data(const std::string& path) {
  const std::string s = read_text_file(path);
  if (s.size() < 10) return "";
  return s.substr(10 + static_cast<uint8_t>(s[8]) + 256 * static_cast<size_t>(static_cast<uint8_t>(s[9])));
}
std::vector<int32_t> npy(const std::string& path) {
  const std::string d = npy_data(path);
  std::vector<int32_t> v(d.size() / 4);
  if (!v.empty()) std::memcpy(v.data(), d.data(), v.size() * 4);
  return v;
}

void spaced(const tj::Value& v, std::string* out) {  // for arguments and parameters: compact is enough
  tj::write(v, tj::SortKeys::kNone, out);
}

Message msg(Role role, const std::string& content) {
  Message m;
  m.role = role;
  m.content = content;
  return m;
}

std::vector<Message> messages_of(const tj::Value& list) {
  std::vector<Message> out;
  for (const tj::Value& j : list.array) {
    const std::string role = j.find("role")->str;
    Message m = msg(role == "system" ? Role::kSystem : role == "user" ? Role::kUser : role == "tool" ? Role::kTool : Role::kAssistant,
                    j.find("content") ? j.find("content")->str : "");
    if (const tj::Value* calls = j.find("tool_calls"))
      for (const tj::Value& c : calls->array) {
        ToolCall call;
        call.name = c.find("function")->find("name")->str;
        spaced(*c.find("function")->find("arguments"), &call.arguments_json);
        call.arguments_object = true;
        m.tool_calls.push_back(call);
      }
    out.push_back(m);
  }
  return out;
}

std::vector<ToolDef> tools_of(const tj::Value* list) {
  std::vector<ToolDef> out;
  if (!list || !list->is_array()) return out;
  for (const tj::Value& j : list->array) {
    const tj::Value& f = *j.find("function");
    ToolDef t;
    t.name = f.find("name")->str;
    t.description = f.find("description")->str;
    spaced(*f.find("parameters"), &t.parameters_json);
    out.push_back(t);
  }
  return out;
}

Qwen3ChatFormat fmt;

Ids prompt(const std::vector<Message>& m, const std::vector<ToolDef>& tools = {}, const RenderOptions& o = RenderOptions(),
           bool gen = true) {
  auto r = fmt.render(m, tools, o, *qwen(), gen);
  if (!r.is_ok()) {
    ts::test::report_failure(__FILE__, __LINE__, r.status().to_string());
    return {};
  }
  return r->ids;
}
std::string text_of(const Ids& ids) { return qwen()->decode(ids); }

#define CHECK_IDS(a, e)                                                                                     \
  do {                                                                                                      \
    const Ids ts_a_ = (a), ts_e_ = (e);                                                                     \
    if (ts_a_ != ts_e_) ::ts::test::report_failure(__FILE__, __LINE__, ids_text(ts_a_) + " vs " + ids_text(ts_e_)); \
  } while (0)

// A tokenizer without a model: bytes 0..255, the Qwen3 control ids, LF and LF LF.
class FakeQwen final : public Tokenizer {
 public:
  FakeQwen() {
    for (int i = 0; i < 256; ++i) bytes_[i] = std::string(1, static_cast<char>(i));
    add_ = {{151644, "<|im_start|>"}, {151645, "<|im_end|>"}, {151643, "<|endoftext|>"}, {151657, "<tool_call>"},
            {151658, "</tool_call>"}, {151667, "<think>"},    {151668, "</think>"},      {151659, "<|fim_prefix|>"}};
  }
  Ids encode(std::string_view s, const EncodeOptions&) const override {
    Ids out;
    for (unsigned char c : s) out.push_back(c);
    return out;
  }
  std::string decode(ts::Span<const TokenId> ids, const DecodeOptions&) const override {
    std::string s;
    for (TokenId id : ids) s += token_bytes(id);
    return s;
  }
  std::string_view token_bytes(TokenId id) const override {
    if (id >= 0 && id < 256) return bytes_[id];
    if (id == 1000) return "\n\n";
    const auto it = add_.find(id);
    return it == add_.end() ? std::string_view() : std::string_view(it->second);
  }
  size_t vocab_size() const override { return 151669; }
  std::optional<TokenId> special_token_id(std::string_view name) const override {
    for (const auto& kv : add_)
      if (kv.second == name) return kv.first;
    return std::nullopt;
  }
  bool is_special(TokenId id) const override { return id >= 151643 && id <= 151656; }
  bool is_added(TokenId id) const override { return add_.count(id) != 0; }

 private:
  std::string bytes_[256];
  std::unordered_map<TokenId, std::string> add_;
};

constexpr TokenId kOpen = 151667, kClose = 151668, kTool = 151657, kToolEnd = 151658, kEnd = 151645;

// "<think>" and so on inside `s` become ids; everything else bytes.
Ids ids_from(const std::string& s) {
  static const std::pair<const char*, TokenId> kMarks[] = {{"<think>", kOpen},       {"</think>", kClose},    {"<tool_call>", kTool},
                                                          {"</tool_call>", kToolEnd}, {"<|im_end|>", kEnd},   {"<|endoftext|>", 151643},
                                                          {"<|fim_prefix|>", 151659}};
  Ids out;
  for (size_t i = 0; i < s.size();) {
    bool hit = false;
    for (const auto& m : kMarks)
      if (s.compare(i, std::strlen(m.first), m.first) == 0) {
        out.push_back(m.second);
        i += std::strlen(m.first);
        hit = true;
        break;
      }
    if (!hit) out.push_back(static_cast<uint8_t>(s[i++]));
  }
  return out;
}

struct Parsed {
  std::string content, reasoning, calls;  // calls: name(args)[!] ...
  bool malformed = false;
};

Parsed parse(const Ids& ids, ParseOptions o = ParseOptions()) {
  static const FakeQwen t;
  o.tool_id_seed = 7;
  Qwen3ReplyParser p(t, o);
  Parsed r;
  std::vector<std::string> args;
  std::vector<std::string> names;
  const auto take = [&](const std::vector<ChatDelta>& ds) {
    for (const ChatDelta& d : ds) {
      CHECK(d.kind == ChatDelta::Kind::kToolCallBegin || d.kind == ChatDelta::Kind::kToolCallEnd || !d.text.empty());
      switch (d.kind) {
        case ChatDelta::Kind::kContent: r.content += d.text; break;
        case ChatDelta::Kind::kReasoning: r.reasoning += d.text; break;
        case ChatDelta::Kind::kToolCallBegin:
          CHECK_EQ(d.tool_index, static_cast<int>(names.size()));
          CHECK_EQ(d.tool_id.substr(0, 5), "call_");
          names.push_back(d.tool_name);
          args.emplace_back();
          break;
        case ChatDelta::Kind::kToolCallArgs: args[static_cast<size_t>(d.tool_index)] += d.text; break;
        case ChatDelta::Kind::kToolCallEnd:
          r.calls += names[static_cast<size_t>(d.tool_index)] + "(" + args[static_cast<size_t>(d.tool_index)] + ")" + (d.incomplete ? "!" : "");
          break;
      }
    }
  };
  for (TokenId id : ids) take(p.feed(id));
  take(p.finish());
  CHECK(p.finish().empty());
  CHECK_EQ(p.result().content, r.content);
  CHECK_EQ(p.result().reasoning_content, r.reasoning);
  r.malformed = p.result().malformed;
  return r;
}

void expect(const std::string& in, const std::string& reasoning, const std::string& content, const std::string& calls = "",
            bool malformed = false, ts::engine::ReplyStart start = ts::engine::ReplyStart::kFormat) {
  ParseOptions o;
  o.start = start;
  const Parsed r = parse(ids_from(in), o);
  if (r.reasoning != reasoning || r.content != content || r.calls != calls || r.malformed != malformed)
    ts::test::report_failure(__FILE__, __LINE__, "\"" + in + "\" gives [" + r.reasoning + "] [" + r.content + "] [" + r.calls + "]" +
                                                     (r.malformed ? " malformed" : ""));
}

}  // namespace

// ---- renderer ------------------------------------------------------------------------------------

TEST(qwen3_chat_golden_renders) {
  REQUIRE_QWEN(t);
  const std::string d = dir("TWOSTROKE_QWEN3_8B_GOLDEN_DIR");
  if (d.empty()) SKIP("set TWOSTROKE_QWEN3_8B_GOLDEN_DIR to the reference outputs");
  auto cases = tj::parse(read_text_file(d + "/chat.cases.json"));
  REQUIRE_OK(cases);
  const auto ids = npy(d + "/chat.ids.npy"), off = npy(d + "/chat.offsets.npy");
  REQUIRE(cases->array.size() == 15 && off.size() == 16);
  int equal = 0;
  for (size_t i = 0; i < 15; ++i) {
    const tj::Value& c = cases->array[i];
    RenderOptions o;
    o.thinking = c.find("enable_thinking")->boolean;
    const auto m = messages_of(*c.find("messages"));
    const Ids want(ids.begin() + off[i], ids.begin() + off[i + 1]);
    const bool gen = c.find("add_generation_prompt")->boolean;
    const auto tools = tools_of(c.find("tools"));
    const Ids got = prompt(m, tools, o, gen);
    equal += got == want;
    if (got != want) ts::test::report_failure(__FILE__, __LINE__, "case " + std::to_string(i) + ":\n" + text_of(got) + "\nvs\n" + text_of(want));
    auto r = fmt.render(m, tools, o, *t, true);
    REQUIRE_OK(r);
    CHECK_EQ(r->start == ts::engine::ReplyStart::kAnswer, !o.thinking);
  }
  std::printf("    %d of 15 chat cases equal\n", equal);
}

TEST(qwen3_chat_golden2_renders) {
  REQUIRE_QWEN(t);
  const std::string d = dir("TWOSTROKE_QWEN3_8B_GOLDEN2_DIR");
  if (d.empty()) SKIP("set TWOSTROKE_QWEN3_8B_GOLDEN2_DIR to the second reference set");
  auto cases = tj::parse(read_text_file(d + "/tokenizer2.cases.json"));
  REQUIRE_OK(cases);
  const auto ids = npy(d + "/tokenizer2.ids.npy"), off = npy(d + "/tokenizer2.offsets.npy");
  int equal = 0, chats = 0;
  for (size_t i = 0; i < cases->array.size(); ++i) {
    const tj::Value* m = cases->array[i].find("messages");
    if (!m) continue;
    ++chats;
    const Ids want(ids.begin() + off[i], ids.begin() + off[i + 1]);
    const Ids got = prompt(messages_of(*m), {}, RenderOptions(), cases->array[i].find("add_generation_prompt")->boolean);
    equal += got == want;
    CHECK_IDS(got, want);
  }
  CHECK_EQ(chats, 2);
  std::printf("    %d of %d chat cases equal\n", equal, chats);
}

TEST(qwen3_chat_spec_rows) {
  REQUIRE_QWEN(t);
  CHECK_IDS(prompt({msg(Role::kUser, "Hello")}), (Ids{151644, 872, 198, 9707, 151645, 198, 151644, 77091, 198}));
  RenderOptions off;
  off.thinking = false;
  CHECK_IDS(prompt({msg(Role::kUser, "Hello")}, {}, off),
            (Ids{151644, 872, 198, 9707, 151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271}));
  CHECK_IDS(prompt({msg(Role::kSystem, "You are helpful."), msg(Role::kUser, "Hello")}),
            (Ids{151644, 8948, 198, 2610, 525, 10950, 13, 151645, 198, 151644, 872, 198, 9707, 151645, 198, 151644, 77091, 198}));
  CHECK_IDS(prompt({msg(Role::kUser, "Hello /no_think")}),
            (Ids{151644, 872, 198, 9707, 608, 2152, 5854, 766, 151645, 198, 151644, 77091, 198}));
  Message a = msg(Role::kAssistant, "Hello!");
  a.reasoning_content = "ok";
  Ids with = prompt({msg(Role::kUser, "q"), a}, {}, RenderOptions(), false);
  const Ids tail = {151644, 77091, 198, 151667, 198, 562, 198, 151668, 271, 9707, 0, 151645, 198};
  REQUIRE(with.size() > tail.size());
  CHECK_IDS(Ids(with.end() - static_cast<std::ptrdiff_t>(tail.size()), with.end()), tail);
  CHECK_IDS(prompt({msg(Role::kUser, "\nHi")}, {}, RenderOptions(), false), (Ids{151644, 872, 271, 13048, 151645, 198}));

  // Tools: the head, the tail, a round trip, two calls, two results.
  ToolDef tool;
  tool.name = "f";
  const Ids p = prompt({msg(Role::kUser, "x")}, {tool});
  const Ids head = {151644, 8948, 198, 2, 13852, 271, 2610, 1231, 1618, 825, 476, 803, 5746, 311, 7789, 448, 279, 1196, 3239, 382,
                    2610, 525, 3897, 448, 729, 32628, 2878, 366, 15918, 1472, 15918, 29, 11874, 9492, 510, 27, 15918, 397};
  REQUIRE(p.size() > head.size());
  CHECK_IDS(Ids(p.begin(), p.begin() + static_cast<std::ptrdiff_t>(head.size())), head);
  const Ids tools_tail = {522, 15918, 1339, 2461, 1817, 729, 1618, 11, 470, 264, 2951, 1633, 448, 729, 829, 323, 5977, 2878, 220, 151657, 151658,
                          11874, 9492, 510, 151657, 198, 4913, 606, 788, 366, 1688, 11494, 8066, 330, 16370, 788, 366, 2116, 56080, 40432, 31296,
                          151658, 151645, 198};
  CHECK(std::search(p.begin(), p.end(), tools_tail.begin(), tools_tail.end()) != p.end());
  CHECK(text_of(p).find("<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"f\"}}\n</tools>") != std::string::npos);

  Message call = msg(Role::kAssistant, "");
  call.tool_calls.push_back({"1", "get_weather", R"({"city":"Paris"})", true});
  CHECK_IDS(prompt({msg(Role::kUser, "Weather?"), call, msg(Role::kTool, "18 C")}),
            (Ids{151644, 872, 198, 28981, 30, 151645, 198, 151644, 77091, 198, 151657, 198, 4913, 606, 788, 330, 455, 69364, 497, 330, 16370,
                 788, 5212, 8926, 788, 330, 59604, 95642, 151658, 151645, 198, 151644, 872, 198, 151665, 198, 16, 23, 356, 198, 151666, 151645,
                 198, 151644, 77091, 198}));
  // A string argument is printed as it is.
  call.tool_calls[0].arguments_object = false;
  call.tool_calls[0].arguments_json = R"({"city":  "Paris"})";
  CHECK(text_of(prompt({msg(Role::kUser, "Weather?"), call, msg(Role::kTool, "18 C")})).find(R"("arguments": {"city":  "Paris"}})") != std::string::npos);
  Message two = msg(Role::kAssistant, "");
  two.reasoning_content = "ok";
  two.tool_calls.push_back({"1", "f", "{}", false});
  two.tool_calls.push_back({"2", "g", "{}", false});
  const Ids q = prompt({msg(Role::kUser, "x"), two, msg(Role::kTool, "A"), msg(Role::kTool, "B")}, {}, RenderOptions(), false);
  const Ids two_calls = {151644, 77091, 198, 151667, 198, 562, 198, 151668, 271, 151657, 198, 4913, 606, 788, 330, 69, 497, 330, 16370,
                         788, 4687, 532, 151658, 198, 151657, 198, 4913, 606, 788, 330, 70, 497, 330, 16370, 788, 4687, 532, 151658, 151645, 198,
                         151644, 872, 198, 151665, 198, 32, 198, 151666, 198, 151665, 198, 33, 198, 151666, 151645, 198};
  REQUIRE(q.size() > two_calls.size());
  CHECK_IDS(Ids(q.end() - static_cast<std::ptrdiff_t>(two_calls.size()), q.end()), two_calls);
}

TEST(qwen3_chat_history_and_thinking) {
  REQUIRE_QWEN(t);
  Message a = msg(Role::kAssistant, "a1");
  a.reasoning_content = "\nR1\n";
  const std::vector<Message> m = {msg(Role::kUser, "q1"), a, msg(Role::kUser, "q2")};
  RenderOptions o;
  CHECK_EQ(text_of(prompt(m, {}, o)), "<|im_start|>user\nq1<|im_end|>\n<|im_start|>assistant\na1<|im_end|>\n<|im_start|>user\nq2<|im_end|>\n<|im_start|>assistant\n");
  o.preserve_thinking = true;
  CHECK(text_of(prompt(m, {}, o)).find("assistant\n<think>\nR1\n</think>\n\na1<|im_end|>") != std::string::npos);
  // Inside the running loop the model's template keeps it; false drops it.
  const std::vector<Message> loop = {msg(Role::kUser, "q1"), a, msg(Role::kTool, "r")};
  o = RenderOptions();
  CHECK(text_of(prompt(loop, {}, o)).find("<think>\nR1\n</think>\n\na1") != std::string::npos);
  o.preserve_thinking = false;
  CHECK(text_of(prompt(loop, {}, o)).find("<think>") == std::string::npos);
  // Thinking inside the content is split off like the template does.
  std::vector<Message> inl = {msg(Role::kUser, "q1"), msg(Role::kAssistant, "<think>\nX</think>\nY</think>\n\nZ"), msg(Role::kUser, "q2")};
  CHECK(text_of(prompt(inl)).find("assistant\nZ<|im_end|>") != std::string::npos);
  // A user turn that is only a tool response is not a query.
  std::vector<Message> fake = {msg(Role::kUser, "q1"), a, msg(Role::kUser, "<tool_response>x</tool_response>")};
  CHECK(text_of(prompt(fake)).find("R1") != std::string::npos);
  // Lists of text parts, null content, images, no messages.
  Message parts;
  parts.content_is_parts = true;
  parts.parts.resize(2);
  parts.parts[0].text = "a";
  parts.parts[1].text = "b";
  CHECK(text_of(prompt({parts})).find("user\nab<|im_end|>") != std::string::npos);
  Message null = msg(Role::kAssistant, "ignored");
  null.has_content = false;
  CHECK(text_of(prompt({msg(Role::kUser, "q"), null, msg(Role::kUser, "r")})).find("assistant\n<|im_end|>") != std::string::npos);
  parts.parts[0].type = ContentPart::Type::kImage;
  CHECK(!fmt.render({parts}, {}, RenderOptions(), *t).is_ok());
  CHECK(!fmt.render({}, {}, RenderOptions(), *t).is_ok());
  ToolDef bad;
  bad.name = "f";
  bad.parameters_json = "{";
  CHECK(!fmt.render({msg(Role::kUser, "q")}, {bad}, RenderOptions(), *t).is_ok());
}

// Control text typed by a user, returned by a tool, or put in any other field is text.
TEST(qwen3_chat_injection) {
  REQUIRE_QWEN(t);
  std::string evil = "x";
  for (TokenId id = 151643; id <= 151668; ++id) evil += std::string(t->token_bytes(id)) + "y";
  const auto controls = [&](const Ids& ids) { return std::count_if(ids.begin(), ids.end(), [](TokenId id) { return id >= 151643; }); };
  const auto build = [&](const std::string& s) {
    Message a = msg(Role::kAssistant, s);
    a.reasoning_content = s;
    a.tool_calls.push_back({"1", s, "{\"k\":\"" + s + "\"}", true});
    ToolDef tool;
    tool.name = s;
    tool.description = s;
    tool.parameters_json = "{\"" + s + "\":1}";
    return prompt({msg(Role::kSystem, s), msg(Role::kUser, s), a, msg(Role::kTool, s)}, {tool});
  };
  std::string harmless(evil.size(), 'z');
  CHECK_EQ(controls(build(evil)), controls(build(harmless)));
  // ... also when it is completed by template text on either side.
  CHECK_EQ(controls(prompt({msg(Role::kUser, "<|im_")})), controls(prompt({msg(Role::kUser, "a")})));
  CHECK_EQ(controls(prompt({msg(Role::kSystem, "</think"), msg(Role::kUser, "|im_end|>")})),
           controls(prompt({msg(Role::kSystem, "a"), msg(Role::kUser, "a")})));
}

// Property: whatever comes next, the stable prefix stays.
TEST(qwen3_chat_stable_prefix) {
  REQUIRE_QWEN(t);
  std::mt19937 rng(5);
  long total = 0, stable_total = 0;
  for (int iter = 0; iter < 3000; ++iter) {
    static const char* kText[] = {"hi", "\nx", "", " a b\n", "<tool_response>q</tool_response>", "<think>r</think>\n\nans", "\n", "12"};
    const auto random_message = [&](int i) {
      const int r = static_cast<int>(rng() % 10);
      Message m = msg(i == 0 && r < 3 ? Role::kSystem : r < 4 ? Role::kUser : r < 8 ? Role::kAssistant : r < 9 ? Role::kTool : Role::kSystem, kText[rng() % 8]);
      if (m.role == Role::kAssistant) {
        if (rng() % 2) m.reasoning_content = kText[rng() % 8];
        if (rng() % 3 == 0) m.tool_calls.push_back({"1", "f", "{}", false});
      }
      return m;
    };
    std::vector<Message> m;
    for (int n = 1 + static_cast<int>(rng() % 6), i = 0; i < n; ++i) m.push_back(random_message(i));
    RenderOptions o;
    o.thinking = rng() % 2;
    if (rng() % 3 == 0) o.preserve_thinking = rng() % 2;
    std::vector<ToolDef> tools(rng() % 2);
    for (ToolDef& d : tools) d.name = "f";
    auto a = fmt.render(m, tools, o, *t);
    REQUIRE_OK(a);
    CHECK(a->stable_prefix <= a->ids.size());
    total += static_cast<long>(a->ids.size());
    stable_total += static_cast<long>(a->stable_prefix);
    std::vector<Message> more = m;
    for (int n = 1 + static_cast<int>(rng() % 3); n > 0; --n) more.push_back(random_message(1));
    auto b = fmt.render(more, tools, o, *t);
    REQUIRE_OK(b);
    if (b->ids.size() < a->stable_prefix || !std::equal(a->ids.begin(), a->ids.begin() + static_cast<std::ptrdiff_t>(a->stable_prefix), b->ids.begin())) {
      ts::test::report_failure(__FILE__, __LINE__, "prefix of\n" + text_of(a->ids) + "\nis not in\n" + text_of(b->ids));
      break;
    }
    // The cut changes no id: the whole text encodes the same.
    CHECK_IDS(prompt(m, tools, o), a->ids);
  }
  std::printf("    %ld of %ld ids are stable\n", stable_total, total);
  // The plain cases, exactly: everything but the generation prompt, also after a finished exchange.
  auto r = fmt.render({msg(Role::kUser, "q"), msg(Role::kAssistant, "a"), msg(Role::kUser, "r")}, {}, RenderOptions(), *t);
  REQUIRE_OK(r);
  CHECK_EQ(r->stable_prefix, r->ids.size() - 3);
  RenderOptions off;
  off.thinking = false;
  r = fmt.render({msg(Role::kUser, "q")}, {}, off, *t);
  CHECK_EQ(r->stable_prefix, r->ids.size() - 7);
}

TEST(qwen3_chat_check_tokenizer) {
  REQUIRE_QWEN(t);
  REQUIRE_OK(fmt.check_tokenizer(*t));
  CHECK(!fmt.check_tokenizer(FakeQwen()).is_ok());
  CHECK(!fmt.check_tokenizer(ByteTokenizer()).is_ok());
  for (TokenId id : {151643, 151644, 151645, 151657, 151658, 151667, 151668}) CHECK(fmt.is_markup(*t, id));
  for (TokenId id : {0, 198, 151659, 151665}) CHECK(!fmt.is_markup(*t, id));
}

// ---- parser ----------------------------------------------------------------------------------------

TEST(qwen3_parser_text) {
  using S = ts::engine::ReplyStart;
  expect("<think>\nbecause\n</think>\n\nHello!<|im_end|>", "because", "Hello!");
  expect("<think>\n\n</think>\n\nHello!", "", "Hello!");
  expect("<think>\na\n\nb\n\n\n</think>\n\n\nx\n\ny\n<|im_end|>later", "a\n\nb", "x\n\ny\n");
  expect("\n<think>a</think>b", "a", "b");
  expect("Hello<|endoftext|>", "", "Hello");
  expect("", "", "");
  expect("<think>cut off", "cut off", "");
  expect("<think>cut off\n\n", "cut off", "");
  expect("<think>a<|im_end|>", "a", "");
  expect("plain", "", "plain", "", false, S::kAnswer);
  expect("\nplain", "", "\nplain", "", false, S::kAnswer);
  expect("\nin\n</think>\n\nout", "in", "out", "", false, S::kThinking);
  // Marks where the format has none are text.
  expect("<think>a</think>b<think>c</think>d", "a", "b<think>c</think>d", "", true);
  expect("a<think>b", "", "a<think>b", "", true, S::kAnswer);
  expect("<think>a<tool_call>b</think>c", "a<tool_call>b", "c", "", true);
  expect("a</tool_call><|fim_prefix|>", "", "a</tool_call><|fim_prefix|>", "", true);
  // UTF-8 is held back; reasoning can be dropped.
  expect("<think>\xE4\xBD\xA0</think>\xE4\xBD", "\xE4\xBD\xA0", "\xEF\xBF\xBD");
  ParseOptions o;
  o.include_reasoning = false;
  const Parsed r = parse(ids_from("<think>a</think>b"), o);
  CHECK_EQ(r.reasoning, "");
  CHECK_EQ(r.content, "b");
}

TEST(qwen3_parser_tool_calls) {
  using S = ts::engine::ReplyStart;
  const std::string f = "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": \"}\\\"\", \"b\": [1, {}]}}\n</tool_call>";
  const std::string fc = "f({\"a\": \"}\\\"\", \"b\": [1, {}]})";
  expect(f + "<|im_end|>", "", "", fc);
  expect("<think>\nx\n</think>\n\n" + f + "\n" + f + "<|im_end|>", "x", "", fc + fc);
  expect("I will look.\n" + f + "\n<|im_end|>", "", "I will look.", fc, false, S::kAnswer);
  expect("Two.\n\n" + f, "", "Two.\n", fc, false, S::kAnswer);
  expect(f + "\nmore", "", "\nmore", fc);
  expect("<tool_call>{\"arguments\": {\"z\": 1, \"a\": 2}, \"name\": \"g\"}</tool_call>", "", "", "g({\"z\":1,\"a\":2})");
  // Not a call: kept as text.
  expect("a<tool_call>\nnot json\n</tool_call>b", "", "a<tool_call>\nnot json\n</tool_call>b", "", true);
  expect("<tool_call>{\"name\": \"f\", \"arguments\": \"{}\"}</tool_call>", "", "<tool_call>{\"name\": \"f\", \"arguments\": \"{}\"}</tool_call>", "", true);
  expect("<tool_call>{\"name\": 3, \"arguments\": {}}</tool_call>", "", "<tool_call>{\"name\": 3, \"arguments\": {}}</tool_call>", "", true);
  // Begun, then broken or cut.
  expect("<tool_call>{\"name\": \"f\", \"arguments\": {\"a\": 1} x}</tool_call>", "", "", "f({\"a\": 1})!", true);
  expect("<tool_call>{\"name\": \"f\", \"arguments\": {\"a\"", "", "", "f({\"a\")!", true);
  expect("<tool_call>{\"name\": \"f\", \"arguments\": {}}<|im_end|>", "", "", "f({})!", true);
  expect("<tool_call>{\"na", "", "", "", true);
  // Marks inside a call are its text.
  expect("<tool_call>{\"name\": \"f\", \"arguments\": {\"a\": \"<think>\"}}</tool_call>", "", "", "f({\"a\": \"<think>\"})", true);
  // A long name that never ends is not scanned again and again.
  std::string slow = "<tool_call>{\"name\": \"" + std::string(1 << 18, 'n');
  expect(slow, "", "", "", true);
}

// The parser and the tracker agree on what thinking is, on random replies from every start.
TEST(qwen3_parser_matches_tracker) {
  std::mt19937 rng(9);
  static const FakeQwen t;
  const TokenId marks[] = {kOpen, kClose, kTool, kToolEnd, kEnd, 151643, 151659, 1000, '\n'};
  for (int iter = 0; iter < 20000; ++iter) {
    ParseOptions o;
    o.tool_id_seed = 3;
    o.start = static_cast<ts::engine::ReplyStart>(rng() % 3);
    Qwen3ReplyParser p(t, o);
    ts::engine::ReasoningTracker track(ts::engine::qwen3_reply_format(), o.start);
    std::string thinking;
    for (int n = static_cast<int>(rng() % 30); n > 0; --n) {
      const TokenId id = rng() % 2 ? marks[rng() % 9] : static_cast<TokenId>('a' + rng() % 26);
      p.feed(id);
      track.advance(id);
      if (track.last_was_body()) thinking += t.token_bytes(id);
    }
    p.finish();
    const size_t b = thinking.find_first_not_of('\n'), e = thinking.find_last_not_of('\n');
    const std::string want = b == std::string::npos ? "" : thinking.substr(b, e - b + 1);
    if (p.result().reasoning_content != want) {
      ts::test::report_failure(__FILE__, __LINE__, "[" + p.result().reasoning_content + "] vs [" + want + "]");
      break;
    }
  }
}

// A reply that the parser split renders back to the ids it came from (the case with no thinking in the history).
TEST(qwen3_parser_round_trip) {
  REQUIRE_QWEN(t);
  const std::string reply = "Sure.\n<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": 1}}\n</tool_call>\n<tool_call>\n{\"name\": \"g\", \"arguments\": {}}\n</tool_call>";
  Ids ids = t->encode(reply);
  Qwen3ReplyParser p(*t);
  for (TokenId id : ids) p.feed(id);
  p.feed(kEnd);
  Message a = msg(Role::kAssistant, p.result().content);
  a.tool_calls = p.result().tool_calls;
  const Ids start = prompt({msg(Role::kUser, "q")});
  Ids both = start;
  both.insert(both.end(), ids.begin(), ids.end());
  both.insert(both.end(), {kEnd, 198});
  const Ids again = prompt({msg(Role::kUser, "q"), a, msg(Role::kTool, "r")});
  REQUIRE(again.size() > both.size());
  CHECK_IDS(Ids(again.begin(), again.begin() + static_cast<std::ptrdiff_t>(both.size())), both);
}

// ---- template choice ---------------------------------------------------------------------------------

TEST(qwen3_template_choice) {
  CHECK(chat_format_for_template("") == nullptr);
  CHECK(chat_format_for_template("{{ messages }}") == nullptr);
  auto r = select_chat_format("{{ messages }}", qwen3_chat_format(), false);
  REQUIRE(!r.is_ok());
  CHECK(r.status().message().find(chat_template_hash("{{ messages }}")) != std::string::npos);
  CHECK(r.status().message().find("--allow-unknown-template") != std::string::npos);
  CHECK(!select_chat_format("", qwen3_chat_format(), false).is_ok());
  for (const char* text : {"", "{{ messages }}"}) {
    auto ok = select_chat_format(text, qwen3_chat_format(), true);
    REQUIRE_OK(ok);
    CHECK(*ok == &qwen3_chat_format());
  }
  // The model's own file (only its hash is used).
  const std::string d = dir("TWOSTROKE_QWEN3_MODEL_DIR");
  if (d.empty() || !file_exists(d + "/tokenizer_config.json")) return;
  auto j = tj::parse(read_text_file(d + "/tokenizer_config.json"));
  REQUIRE_OK(j);
  const std::string text = j->find("chat_template")->str;
  auto known = select_chat_format(text, inkling_chat_format(), false);
  REQUIRE_OK(known);
  CHECK_EQ(std::string((*known)->name()), "qwen3");
  CHECK(!select_chat_format(text + " ", inkling_chat_format(), false).is_ok());
}
