// constrain::set_framing: an engine::ReplyFormat as constraint options.
#include <algorithm>
#include <random>
#include <vector>

#include "constrain/constrain.h"
#include "core/test.h"
#include "engine/reply_format.h"
#include "server/json.h"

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
enum : TokenId { kLf2 = 256, kBraceLf, kQuoteColon, kSpaceBrace, kOpen, kClose, kTool, kToolEnd, kEnd, kEnd2, kCount };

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
