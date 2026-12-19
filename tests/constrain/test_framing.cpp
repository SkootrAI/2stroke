// constrain::set_framing: an engine::ReplyFormat as constraint options.
#include <algorithm>
#include <random>
#include <vector>

#include "constrain/constrain.h"
#include "core/test.h"
#include "engine/reply_format.h"
#include "server/json.h"
#ifdef TWOSTROKE_CONSTRAIN_REAL_VOCAB
#include "text/nemochonk_chat.h"
#include "text/pretokenizer.h"
#include "text/template_json.h"
#include "text/tokenizer.h"
#endif

using namespace ts;
using namespace ts::constrain;

TEST(framing_from_the_inkling_format_is_the_default) {
  Options o;
  o.ids = ControlIds{1, 2, 3, 4, 5, 6};
  set_framing(engine::inkling_reply_format(), &o);
  const Options d;
  CHECK(o.framing == d.framing);
  CHECK_EQ(o.ids.message_model, d.ids.message_model);
  CHECK_EQ(o.ids.content_text, d.ids.content_text);
  CHECK_EQ(o.ids.end_sampling, d.ids.end_sampling);
  CHECK_EQ(o.ids.content_thinking, d.ids.content_thinking);
  CHECK_EQ(o.ids.end_message, d.ids.end_message);
  CHECK_EQ(o.ids.invoke_tool_json, d.ids.invoke_tool_json);
  CHECK(o.end_ids.empty());
}

namespace {
// 0..255 single bytes; then joined tokens; then the control ids.
enum : TokenId { kLf2 = 256, kBraceLf, kQuoteColon, kSpaceBrace, kOpen, kClose, kTool, kToolEnd, kToolArgs, kEnd, kEnd2, kCount };

std::shared_ptr<const Vocabulary> vocab() {
  std::vector<std::string> b(kCount);
  std::vector<uint8_t> sp(kCount, 0);
  for (int i = 0; i < 256; ++i) b[static_cast<size_t>(i)] = std::string(1, static_cast<char>(i));
  b[kLf2] = "\n\n";
  b[kBraceLf] = "}\n";
  b[kQuoteColon] = "\":";
  b[kSpaceBrace] = " {";
  for (TokenId i = kOpen; i < kCount; ++i) {
    b[static_cast<size_t>(i)] = "<" + std::to_string(i) + ">";
    sp[static_cast<size_t>(i)] = 1;
  }
  return Vocabulary::build(b, sp).value();
}

Options inline_options() {
  engine::ReplyFormat f;
  f.kind = engine::ReplyFormat::Kind::kInlineThink;
  f.end_of_turn = {kEnd, kEnd2};
  f.think_open = kOpen;
  f.think_close = kClose;
  f.tool_open = kTool;
  f.tool_close = kToolEnd;
  Options o;
  set_framing(f, &o);
  return o;
}

Options tekken_options() {
  engine::ReplyFormat f;
  f.kind = engine::ReplyFormat::Kind::kInlineThink;
  f.end_of_turn = {kEnd};
  f.think_open = kOpen;
  f.think_close = kClose;
  f.tool_open = kTool;
  f.tool_args = kToolArgs;
  f.tool_close = -1;
  Options o;
  set_framing(f, &o);
  return o;
}

// Feeds ids and text ("bytes"); checks mask() against allowed() for every id at every step.
struct Run {
  explicit Run(std::shared_ptr<const Constraint> c) : v(vocab()), m(c, v), plain(c, v) {}
  std::vector<TokenId> allow() {
    const uint32_t* mask = m.mask();
    std::vector<TokenId> out;
    for (TokenId id = 0; mask && id < kCount; ++id) {
      const bool bit = (mask[id >> 5] >> (id & 31)) & 1;
      if (bit) out.push_back(id);
      if (bit != plain.allowed(id))
        ts::test::report_failure(__FILE__, __LINE__, "mask and allowed() differ on id " + std::to_string(id));
    }
    return out;
  }
  bool can(TokenId id) {
    const auto a = allow();
    return std::find(a.begin(), a.end(), id) != a.end();
  }
  bool ids(const std::vector<TokenId>& list) {
    for (TokenId id : list) {
      if (!can(id)) return false;
      if (!m.advance(id).is_ok() || !plain.advance(id).is_ok()) return false;
    }
    return true;
  }
  bool text(const std::string& s) {
    for (unsigned char ch : s)
      if (!ids({static_cast<TokenId>(ch)})) return false;
    return true;
  }
  std::shared_ptr<const Vocabulary> v;
  Matcher m, plain;
};
const std::vector<ToolSpec> kTools = {{"f", R"({"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"string"}},"required":["a"]})"},
                                      {"fo", ""}};
}  // namespace

TEST(framing_inline_json) {
  auto c = Constraint::json_object(inline_options());
  REQUIRE_OK(c);
  for (int lf = 0; lf < 4; ++lf) {
    Run r(*c);
    CHECK(r.can(kOpen) && r.can('{') && !r.can(kTool) && !r.can(kEnd) && !r.can('x'));
    CHECK(r.ids({kOpen, 'h', kLf2}));
    CHECK(!r.can(kEnd) && !r.can(kOpen) && !r.can(kTool) && r.can(kClose));
    CHECK(r.ids({kClose}));
    CHECK(!r.can(kOpen) && !r.can(kEnd) && !r.can('x'));
    if (lf == 1) CHECK(r.ids({'\n'}));
    if (lf == 2) CHECK(r.ids({kLf2}));
    if (lf == 3) CHECK(r.ids({'\n', '\n'}));
    CHECK(r.text("{\"a\": [1, true]"));
    CHECK(!r.can(kEnd));
    CHECK(r.text("}"));
    CHECK(r.can(kEnd) && r.can(kEnd2) && !r.can(kOpen) && !r.can(kTool));
    CHECK(r.ids({kEnd2}));
    CHECK(r.m.done());
  }
  // Without thinking, and from the other starts.
  Options o = inline_options();
  o.allow_thinking = false;
  Run off(Constraint::json_object(o).value());
  CHECK(!off.can(kOpen) && off.text("{}") && off.ids({kEnd}));
  o = inline_options();
  o.start = engine::ReplyStart::kAnswer;
  Run answer(Constraint::json_object(o).value());
  CHECK(!answer.can(kOpen) && answer.text("{}") && answer.ids({kEnd}));
  o.start = engine::ReplyStart::kThinking;
  Run inside(Constraint::json_schema("{\"type\":\"integer\"}", o).value());
  CHECK(!inside.can(kOpen) && inside.can(kClose));
  CHECK(inside.ids({'t', kClose, kLf2, '1', '2', kEnd}));
}

TEST(framing_inline_tool_calls) {
  Options o = inline_options();
  auto one = Constraint::tool_call(kTools, "", o);
  REQUIRE_OK(one);
  Run r(*one);
  CHECK(r.allow() == (std::vector<TokenId>{kOpen, kTool}));
  CHECK(r.ids({kOpen, 'x', kClose, kLf2}));
  CHECK(r.allow() == (std::vector<TokenId>{kTool}));
  CHECK(r.ids({kTool}));
  CHECK(r.allow() == (std::vector<TokenId>{'\n'}));
  CHECK(r.text("\n{\"name\": \"f"));
  CHECK(r.allow() == (std::vector<TokenId>{'"', 'o'}));  // f or fo
  CHECK(r.text("\", \"arguments"));
  CHECK(r.ids({kQuoteColon}));
  CHECK(r.allow() == (std::vector<TokenId>{' ', kSpaceBrace}));
  CHECK(r.ids({kSpaceBrace}));
  CHECK(r.text("\"a\": 12"));
  CHECK(r.can('}') && !r.can(kToolEnd));
  CHECK(r.text("}"));
  CHECK(!r.can(kToolEnd) && r.can(kBraceLf));
  CHECK(r.ids({kBraceLf}));
  CHECK(r.allow() == (std::vector<TokenId>{kToolEnd}));
  CHECK(r.ids({kToolEnd}));
  CHECK(r.allow() == (std::vector<TokenId>{kEnd, kEnd2}));
  CHECK(r.ids({kEnd}));
  CHECK(r.m.done());
  // The other tool has no parameters; calls repeat only when allowed.
  o.parallel_tool_calls = true;
  Run p(Constraint::tool_call(kTools, "", o).value());
  for (int k = 0; k < 3; ++k) {
    CHECK(p.ids({kTool}));
    CHECK(p.text("\n{\"name\": \"fo\", \"arguments\": {}}\n"));
    CHECK(p.ids({kToolEnd}));
    CHECK(p.allow() == (std::vector<TokenId>{'\n', kEnd, kEnd2}));
    CHECK(p.ids({'\n'}));
    CHECK(p.allow() == (std::vector<TokenId>{kTool, kEnd, kEnd2}));
  }
  // A trailing newline after a completed call may also end the turn cleanly.
  CHECK(p.ids({kEnd}));
  CHECK(p.m.done());
  // A forced name, and a missing id.
  Run forced(Constraint::tool_call(kTools, "fo", inline_options()).value());
  CHECK(forced.ids({kTool}) && forced.text("\n{\"name\": \"fo"));
  CHECK(forced.allow() == (std::vector<TokenId>{'"'}));
  o.inline_ids.tool_open = -1;
  CHECK(!Constraint::tool_call(kTools, "", o).is_ok());
  o = inline_options();
  o.end_ids.clear();
  CHECK(!Constraint::json_object(o).is_ok());
}

TEST(framing_inline_random_walks_parse) {
  std::mt19937 rng(3);
  Options o = inline_options();
  o.parallel_tool_calls = true;
  const auto calls = Constraint::tool_call(kTools, "", o).value();
  const auto json = Constraint::json_schema(kTools[0].parameters_json, o).value();
  for (int iter = 0; iter < 300; ++iter) {
    const bool tool = iter % 2;
    Run r(tool ? calls : json);
    std::string body;
    for (int steps = 0; !r.m.done() && steps < 4000; ++steps) {
      const auto a = r.allow();
      REQUIRE(!a.empty());
      TokenId id = a[rng() % a.size()];
      // Steer to the end: a control id or a closing byte when there is one.
      if (steps > 60) {
        std::vector<TokenId> best;
        for (TokenId x : a) if (x >= kClose || x == '}' || x == '"') best.push_back(x);
        if (!best.empty()) id = best.back() >= kClose ? best.back() : best[rng() % best.size()];
      }
      CHECK(r.ids({id}));
      if (id < kOpen) body += id < 256 ? std::string(1, static_cast<char>(id)) : std::string(id == kLf2 ? "\n\n" : id == kBraceLf ? "}\n" : id == kQuoteColon ? "\":" : " {");
      else if (id == kClose || id == kTool) body.clear();
      else if (id == kToolEnd || id == kEnd || id == kEnd2) {
        if (!body.empty() && body != "\n") {
          const auto v = ts::json::parse(body);
          CHECK(v.is_ok());
          if (v.is_ok() && tool) CHECK(v->find("name") && v->find("arguments") && v->find("arguments")->is_object());
        }
        body.clear();
      }
    }
    CHECK(r.m.done());
  }
}

TEST(framing_from_nemochonk_format) {
  Options o;
  set_framing(engine::nemochonk_reply_format(), &o);
  CHECK(o.framing == Options::Framing::kInlineThink);
  CHECK_EQ(o.inline_ids.think_open, 34);
  CHECK_EQ(o.inline_ids.think_close, 35);
  CHECK_EQ(o.inline_ids.tool_open, 9);
  CHECK_EQ(o.inline_ids.tool_args, 32);
  CHECK_EQ(o.inline_ids.tool_close, -1);
  CHECK(o.end_ids == (std::vector<TokenId>{2}));
}

TEST(framing_tekken_v15_tool_calls) {
  // tool_choice="required" with prefix tool names ("f" and "fo").
  Options o = tekken_options();
  auto req = Constraint::tool_call(kTools, "", o);
  REQUIRE_OK(req);
  {
    Run r(*req);
    CHECK(r.allow() == (std::vector<TokenId>{kOpen, kTool}));
    // Thinking block followed immediately by [TOOL_CALLS] (no LF required).
    CHECK(r.ids({kOpen, 'o', 'k', kClose, kTool}));
    CHECK(r.allow() == (std::vector<TokenId>{'f'}));
    CHECK(r.text("f"));
    // Both 'o' (continuing to "fo") and [ARGS] (selecting "f") are allowed.
    CHECK(r.allow() == (std::vector<TokenId>{'o', kToolArgs}));
    CHECK(r.ids({kToolArgs}));
    // Tight JSON object: no leading space before '{'.
    CHECK(r.allow() == (std::vector<TokenId>{'{'}));
    CHECK(r.text("{\"a\": 42, \"b\": \"hi\""));
    CHECK(r.can('}') && !r.can(kEnd) && !r.can(kTool));
    CHECK(r.text("}"));
    // No closing tag: ends directly on </s>; parallel calls are off so [TOOL_CALLS] is not allowed.
    CHECK(r.allow() == (std::vector<TokenId>{kEnd}));
    CHECK(r.ids({kEnd}));
    CHECK(r.m.done());
  }

  // Selecting the longer prefix tool ("fo", empty parameters -> "{}").
  {
    Run r(*req);
    CHECK(r.ids({kTool}));
    CHECK(r.text("fo"));
    CHECK(r.allow() == (std::vector<TokenId>{kToolArgs}));
    CHECK(r.ids({kToolArgs}));
    CHECK(r.text("{}"));
    CHECK(r.allow() == (std::vector<TokenId>{kEnd}));
    CHECK(r.ids({kEnd}));
    CHECK(r.m.done());
  }

  // Forced function name with ReplyStart::kAnswer (reasoning off: prompt ended with [THINK][/THINK]).
  {
    Options fo = tekken_options();
    fo.start = engine::ReplyStart::kAnswer;
    auto forced = Constraint::tool_call(kTools, "fo", fo);
    REQUIRE_OK(forced);
    Run r(*forced);
    CHECK(r.allow() == (std::vector<TokenId>{kTool}));
    CHECK(r.ids({kTool}));
    CHECK(r.text("f"));
    CHECK(r.allow() == (std::vector<TokenId>{'o'}));
    CHECK(r.text("o"));
    CHECK(r.allow() == (std::vector<TokenId>{kToolArgs}));
    CHECK(r.ids({kToolArgs}));
    CHECK(r.text("{}"));
    CHECK(r.ids({kEnd}));
    CHECK(r.m.done());
  }

  // Parallel tool calls: [TOOL_CALLS]name1[ARGS]json1[TOOL_CALLS]name2[ARGS]json2</s>.
  {
    Options po = tekken_options();
    po.parallel_tool_calls = true;
    auto par = Constraint::tool_call(kTools, "", po);
    REQUIRE_OK(par);
    Run r(*par);
    CHECK(r.ids({kTool}));
    CHECK(r.text("f"));
    CHECK(r.ids({kToolArgs}));
    CHECK(r.text("{\"a\":1}"));
    CHECK(r.allow() == (std::vector<TokenId>{kTool, kEnd}));
    CHECK(r.ids({kTool}));
    CHECK(r.text("fo"));
    CHECK(r.ids({kToolArgs}));
    CHECK(r.text("{}"));
    CHECK(r.allow() == (std::vector<TokenId>{kTool, kEnd}));
    CHECK(r.ids({kEnd}));
    CHECK(r.m.done());
  }

  // Multiline JSON string argument (escaped newline and quotes, HTML & ampersand).
  {
    const std::vector<ToolSpec> write_tools = {
        {"write_file",
         R"({"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]})"}};
    Options wo = tekken_options();
    wo.start = engine::ReplyStart::kAnswer;
    auto c = Constraint::tool_call(write_tools, "", wo);
    REQUIRE_OK(c);
    Run r(*c);
    CHECK(r.ids({kTool}));
    CHECK(r.text("write_file"));
    CHECK(r.ids({kToolArgs}));
    const std::string args =
        R"({"path": "index.html", "content": "<div class=\"hero\">\n  <h1>Hello & Welcome</h1>\n</div>"})";
    CHECK(r.text(args));
    CHECK(r.ids({kEnd}));
    CHECK(r.m.done());
    auto parsed = ts::json::parse(args);
    REQUIRE_OK(parsed);
    CHECK_EQ(parsed->find("path")->as_string(), "index.html");
    CHECK_EQ(parsed->find("content")->as_string(), "<div class=\"hero\">\n  <h1>Hello & Welcome</h1>\n</div>");
  }

  // Missing tool ids are still rejected.
  {
    Options bad = tekken_options();
    bad.inline_ids.tool_open = -1;
    CHECK(!Constraint::tool_call(kTools, "", bad).is_ok());
    bad = tekken_options();
    bad.inline_ids.tool_args = -1;
    CHECK(!Constraint::tool_call(kTools, "", bad).is_ok());
  }
}

TEST(framing_tekken_v15_random_walks_parse) {
  std::mt19937 rng(7);
  Options o = tekken_options();
  o.parallel_tool_calls = true;
  const auto calls = Constraint::tool_call(kTools, "", o).value();
  for (int iter = 0; iter < 300; ++iter) {
    Run r(calls);
    std::string cur_name, cur_args;
    bool in_name = false, in_args = false;
    int completed = 0;
    for (int steps = 0; !r.m.done() && steps < 4000; ++steps) {
      const auto a = r.allow();
      REQUIRE(!a.empty());
      TokenId id = a[rng() % a.size()];
      if (steps > 60) {
        std::vector<TokenId> best;
        for (TokenId x : a)
          if (x == kEnd || x == kClose || x == kToolArgs || x == '}' || x == '"') best.push_back(x);
        if (!best.empty()) id = best.back() >= kClose ? best.back() : best[rng() % best.size()];
      }
      CHECK(r.ids({id}));
      if (id == kTool) {
        if (in_args) {
          const auto v = ts::json::parse(cur_args);
          CHECK(v.is_ok());
          if (v.is_ok()) CHECK(v->is_object());
          CHECK(cur_name == "f" || cur_name == "fo");
          ++completed;
        }
        cur_name.clear();
        cur_args.clear();
        in_name = true;
        in_args = false;
      } else if (id == kToolArgs) {
        CHECK(in_name);
        in_name = false;
        in_args = true;
      } else if (id == kEnd) {
        CHECK(in_args);
        const auto v = ts::json::parse(cur_args);
        CHECK(v.is_ok());
        if (v.is_ok()) CHECK(v->is_object());
        CHECK(cur_name == "f" || cur_name == "fo");
        ++completed;
      } else if (id < kOpen) {
        const std::string s = id < 256 ? std::string(1, static_cast<char>(id))
                                       : std::string(id == kLf2 ? "\n\n"
                                                                : id == kBraceLf ? "}\n"
                                                                                 : id == kQuoteColon ? "\":" : " {");
        if (in_name) cur_name += s;
        else if (in_args) cur_args += s;
      }
    }
    CHECK(r.m.done());
    CHECK(completed >= 1);
  }
}

#ifdef TWOSTROKE_CONSTRAIN_REAL_VOCAB
namespace {
std::string b64_encode(std::string_view in) {
  static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  for (size_t i = 0; i < in.size(); i += 3) {
    const uint32_t b0 = static_cast<uint8_t>(in[i]);
    const uint32_t b1 = (i + 1 < in.size()) ? static_cast<uint8_t>(in[i + 1]) : 0;
    const uint32_t b2 = (i + 2 < in.size()) ? static_cast<uint8_t>(in[i + 2]) : 0;
    const uint32_t v = (b0 << 16) | (b1 << 8) | b2;
    out.push_back(kTab[(v >> 18) & 63]);
    out.push_back(kTab[(v >> 12) & 63]);
    out.push_back((i + 1 < in.size()) ? kTab[(v >> 6) & 63] : '=');
    out.push_back((i + 2 < in.size()) ? kTab[v & 63] : '=');
  }
  return out;
}

std::unique_ptr<ts::text::Tokenizer> make_nemochonk_test_tokenizer() {
  std::string j = "{\"config\":{\"pattern\":";
  ts::text::tjson::write_string(ts::text::kTekkenSplitPattern, &j);
  j += ",\"default_num_special_tokens\":100},\"special_tokens\":[";
  struct Sp {
    int rank;
    const char* str;
    bool is_control;
  };
  const Sp specials[] = {
      {0, "<unk>", true},         {1, "<s>", true},           {2, "</s>", true},
      {3, "[INST]", true},        {4, "[/INST]", true},       {5, "[AVAILABLE_TOOLS]", true},
      {6, "[/AVAILABLE_TOOLS]", true}, {7, "[TOOL_RESULTS]", true}, {8, "[/TOOL_RESULTS]", true},
      {9, "[TOOL_CALLS]", true},  {17, "[SYSTEM_PROMPT]", true}, {18, "[/SYSTEM_PROMPT]", true},
      {32, "[ARGS]", true},       {34, "[THINK]", false},     {35, "[/THINK]", false},
      {36, "[MODEL_SETTINGS]", true}, {37, "[/MODEL_SETTINGS]", true},
  };
  for (size_t i = 0; i < sizeof(specials) / sizeof(specials[0]); ++i) {
    if (i) j += ",";
    j += "{\"rank\":" + std::to_string(specials[i].rank) + ",\"token_str\":";
    ts::text::tjson::write_string(specials[i].str, &j);
    j += ",\"is_control\":";
    j += specials[i].is_control ? "true}" : "false}";
  }
  j += "],\"vocab\":[";
  for (int b = 0; b < 256; ++b) {
    if (b) j += ",";
    const char c = static_cast<char>(b);
    j += "{\"rank\":" + std::to_string(b) + ",\"token_bytes\":\"" + b64_encode(std::string_view(&c, 1)) + "\"}";
  }
  j += "]}";
  return ts::text::Tokenizer::load_json(j).value();
}
}  // namespace

TEST(framing_nemochonk_parser_roundtrip) {
  auto tok = make_nemochonk_test_tokenizer();
  auto v = Vocabulary::from_tokenizer(*tok).value();
  const std::vector<ToolSpec> tools = {
      {"write_file",
       R"({"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]})"},
      {"get_time", R"({"type":"object","properties":{"tz":{"type":"string"}},"required":["tz"]})"}};

  Options o;
  set_framing(engine::nemochonk_reply_format(), &o);
  o.start = engine::ReplyStart::kAnswer;
  o.parallel_tool_calls = true;
  auto c = Constraint::tool_call(tools, "", o);
  REQUIRE_OK(c);

  Matcher m(*c, v);
  const std::string reply =
      "[TOOL_CALLS]write_file[ARGS]"
      R"({"path": "index.html", "content": "<div class=\"hero\">\n  <h1>Hello & Welcome</h1>\n</div>"})"
      "[TOOL_CALLS]get_time[ARGS]"
      R"({"tz":"UTC"})"
      "</s>";
  const std::vector<TokenId> ids = tok->encode(reply);
  ts::text::ParseOptions po;
  po.start = engine::ReplyStart::kAnswer;
  ts::text::NemoChonkReplyParser parser(*tok, po);
  for (TokenId id : ids) {
    CHECK(m.allowed(id));
    REQUIRE_OK(m.advance(id));
    parser.feed(id);
  }
  CHECK(m.done());
  parser.finish();
  const auto& res = parser.result();
  CHECK(!res.malformed);
  CHECK(res.warnings.empty());
  REQUIRE(res.tool_calls.size() == size_t{2});
  CHECK_EQ(res.tool_calls[0].name, "write_file");
  auto a0 = ts::json::parse(res.tool_calls[0].arguments_json);
  REQUIRE_OK(a0);
  CHECK_EQ(a0->find("path")->as_string(), "index.html");
  CHECK_EQ(a0->find("content")->as_string(), "<div class=\"hero\">\n  <h1>Hello & Welcome</h1>\n</div>");
  CHECK_EQ(res.tool_calls[1].name, "get_time");
  auto a1 = ts::json::parse(res.tool_calls[1].arguments_json);
  REQUIRE_OK(a1);
  CHECK_EQ(a1->find("tz")->as_string(), "UTC");
}
#endif
