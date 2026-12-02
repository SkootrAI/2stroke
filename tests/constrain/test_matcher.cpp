// Matcher: framing, masks against allowed(), random constrained walks whose output must parse
// and validate, and acceptance of arbitrary tokenizations of valid documents (synthetic vocab).
#include <algorithm>
#include <random>
#include <string>
#include <vector>

#include "constrain/constrain.h"
#include "constrain/internal.h"
#include "constrain/test_util.h"
#include "core/test.h"
#include "engine/engine.h"

using namespace ts::constrain;
using testutil::synth;

namespace {

const std::vector<std::string>& walk_schemas() {
  static const std::vector<std::string> s = {
      R"({"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer","minimum":0,"maximum":150}},"required":["name","age"],"additionalProperties":false})",
      R"({"type":"object","properties":{"tags":{"type":"array","items":{"type":"string","maxLength":5},"maxItems":4},"kind":{"enum":["red","green","blue"]}},"required":["kind"]})",
      R"({"type":"object","properties":{"id":{"type":"string","format":"uuid"},"when":{"type":"string","format":"date-time"},"day":{"type":"string","format":"date"}},"required":["id","when","day"]})",
      R"({"type":"object","properties":{"mail":{"type":"string","format":"email"},"ip":{"type":"string","format":"ipv4"},"host":{"type":"string","format":"hostname"},"url":{"type":"string","format":"uri"}},"required":["mail","ip","host","url"]})",
      R"({"$defs":{"node":{"type":"object","properties":{"value":{"type":"number"},"items":{"type":"array","items":{"$ref":"#/$defs/node"},"maxItems":2}},"required":["value"]}},"$ref":"#/$defs/node"})",
      R"({"type":"array","prefixItems":[{"type":"string","pattern":"^[a-c]{2,4}$"},{"type":"integer","exclusiveMinimum":-5,"exclusiveMaximum":5},{"type":"boolean"}],"minItems":3})",
      R"({"type":"object","properties":{"v":{"anyOf":[{"type":"string","minLength":1,"maxLength":3},{"type":"null"},{"type":"number","minimum":-1.5,"maximum":2.25},{"type":"array","items":{"type":"integer"},"minItems":1,"maxItems":3}]}},"required":["v"]})",
      R"({"type":"object","additionalProperties":{"type":"integer"},"minProperties":1,"maxProperties":3})",
      R"({"type":"object","properties":{"a":{},"b":{},"c":{}},"required":["a","b"],"maxProperties":2})",
      R"({"type":"object","properties":{"q":{"type":"string","pattern":"^(get|set)_[a-z]+$"},"n":{"type":"integer","format":"int32"}},"required":["q","n"]})",
      R"({"type":"object","properties":{"s":{"const":"x\"y"},"e":{"enum":[1,12,123,null,true]},"o":{"enum":[{"a":1},[1,2]]}},"required":["s","e","o"]})",
      R"({"type":"object","properties":{"next":{"anyOf":[{"$ref":"#"},{"type":"null"}]},"v":{"type":"string","minLength":2}},"required":["next","v"]})",
      R"({"type":"string","minLength":3,"maxLength":6})",
      R"({"type":"object","properties":{"t":{"type":"string","pattern":"^[a-z ]+$","minLength":3,"maxLength":90}},"required":["t"]})",
      R"({"type":"number","exclusiveMinimum":0,"maximum":0.001})",
      R"({"type":"object","properties":{"":{"type":"boolean"},"name":{"type":"boolean"},"nam":{"type":"null"}},"required":["","name","nam"]})",
      R"({})",
      R"({"type":"array","items":{"type":"array","items":{"type":"array"}}})",
      R"({"type":"object","properties":{"a":{"type":"number","minimum":1},"b":{"type":"number","minimum":10,"maximum":20},"c":{"type":"number","maximum":-1},"d":{"type":"number","minimum":0.25,"exclusiveMaximum":0.5}},"required":["a","b","c","d"]})",
  };
  return s;
}

void check_walk(const std::shared_ptr<const Constraint>& c, const std::string& schema, uint64_t seed, bool cross,
                int soft = 40, bool tool = false, const std::vector<std::pair<std::string, std::string>>& tools = {}) {
  testutil::WalkOptions o;
  o.seed = seed;
  o.cross_check = cross;
  o.soft_budget = soft;
  auto r = testutil::random_walk(c, synth().vocab, synth().bytes, o);
  if (!r.finished) {
    ts::test::report_failure(__FILE__, __LINE__, "seed " + std::to_string(seed) + " schema " + schema + ": " + r.error);
    return;
  }
  if (r.bodies.empty()) {
    ts::test::report_failure(__FILE__, __LINE__, "no body captured for " + schema);
    return;
  }
  for (const std::string& b : r.bodies) {
    if (!tool) {
      const std::string e = testutil::validate_text(b, schema);
      if (!e.empty()) ts::test::report_failure(__FILE__, __LINE__, "seed " + std::to_string(seed) + ": " + e);
      continue;
    }
    auto v = ts::json::parse(b);
    if (!v.is_ok()) {
      ts::test::report_failure(__FILE__, __LINE__, "tool body does not parse: " + b);
      continue;
    }
    const ts::json::Value* name = v.value().find("name");
    const ts::json::Value* args = v.value().find("args");
    if (!name || !args || !name->is_string() || !args->is_object() || v.value().size() != 2) {
      ts::test::report_failure(__FILE__, __LINE__, "bad tool body shape: " + b);
      continue;
    }
    bool found = false;
    for (const auto& t : tools) {
      if (t.first != name->as_string()) continue;
      found = true;
      const std::string e = t.second.empty() ? (args->size() == 0 ? "" : "args not empty")
                                             : testutil::validate_text(ts::json::serialize(*args), t.second);
      if (!e.empty()) ts::test::report_failure(__FILE__, __LINE__, "tool " + t.first + ": " + e);
    }
    if (!found) ts::test::report_failure(__FILE__, __LINE__, "unknown tool name in " + b);
  }
}

}  // namespace

TEST(constrain_walks_raw_cross_checked) {
  for (const std::string& s : walk_schemas()) {
    auto c = Constraint::json_schema(s, testutil::raw_options(synth()));
    if (!c.is_ok()) {
      ts::test::report_failure(__FILE__, __LINE__, "schema rejected: " + s + ": " + c.status().message());
      continue;
    }
    for (uint64_t seed = 1; seed <= 6; ++seed) check_walk(c.value(), s, seed, true);
  }
}

TEST(constrain_walks_many_seeds) {
  for (const std::string& s : walk_schemas()) {
    Options o = testutil::chat_options(synth());
    auto c = Constraint::json_schema(s, o).value();
    for (uint64_t seed = 100; seed < 160; ++seed) check_walk(c, s, seed, false, 20 + static_cast<int>(seed % 60));
  }
  // Compact output, small depth.
  Options o = testutil::raw_options(synth());
  o.max_whitespace = 0;
  o.max_depth = 4;
  auto c = Constraint::json_object(o).value();
  for (uint64_t seed = 0; seed < 60; ++seed) check_walk(c, R"({"type":"object"})", seed, seed < 5, 30);
}

TEST(constrain_walks_tool_calls) {
  const std::vector<std::pair<std::string, std::string>> tools = {
      {"get_weather",
       R"({"type":"object","properties":{"location":{"type":"string"},"unit":{"enum":["celsius","fahrenheit"]}},"required":["location"],"additionalProperties":false})"},
      {"get", R"({"type":"object","properties":{"id":{"type":"integer"}},"required":["id"]})"},
      {"search", R"({"type":"object","properties":{"query":{"type":"string","maxLength":8},"n":{"type":"integer","minimum":1,"maximum":10}},"required":["query"]})"},
      {"noargs", ""},
  };
  std::vector<ToolSpec> specs;
  for (const auto& t : tools) specs.push_back({t.first, t.second});
  for (const char* forced : {"", "get_weather", "get", "noargs"}) {
    for (bool parallel : {false, true}) {
      Options o = testutil::chat_options(synth());
      o.parallel_tool_calls = parallel;
      auto c = Constraint::tool_call(specs, forced, o);
      REQUIRE(c.is_ok());
      for (uint64_t seed = 0; seed < 12; ++seed) check_walk(c.value(), "", seed, seed < 3, 30, true, tools);
    }
  }
}

// Always prefer the bytes that come closest to violating the bound: the mask must never empty.
TEST(constrain_number_bound_edges) {
  const auto& v = synth();
  const std::vector<std::string> schemas = {
      R"({"type":"number","minimum":1})", R"({"type":"number","minimum":10,"maximum":20})",
      R"({"type":"number","maximum":-1})", R"({"type":"number","exclusiveMinimum":0,"maximum":1e-9})",
      R"({"type":"number","minimum":0.1,"maximum":0.1})", R"({"type":"number","minimum":-0.3,"maximum":-0.2})",
  };
  for (const std::string& s : schemas) {
    for (const char* pref : {"9", "0", "-", "1", "."}) {
      auto c = Constraint::json_schema(s, testutil::raw_options(v)).value();
      Matcher m(c, v.vocab);
      int steps = 0;
      while (!m.done() && steps < 200) {
        const uint32_t* mask = m.mask();
        REQUIRE(mask != nullptr);
        std::vector<TokenId> ok;
        for (size_t id = 0; id < v.bytes.size(); ++id)
          if (ts::constrain::detail::get_bit(mask, static_cast<TokenId>(id))) ok.push_back(static_cast<TokenId>(id));
        if (ok.empty()) {
          ts::test::report_failure(__FILE__, __LINE__, "empty mask for " + s + " after '" + m.body() + "'");
          break;
        }
        TokenId pick = ok[0];
        bool found = false;
        for (const char* want : {pref, "9", "0", "."})
          for (TokenId id : ok)
            if (!found && v.bytes[static_cast<size_t>(id)] == want) pick = id, found = true;
        if (!found && steps > 40)
          for (TokenId id : ok)
            if (id == v.ids.end_sampling) pick = id;
        REQUIRE_OK(m.advance(pick));
        ++steps;
      }
      CHECK(m.done());
    }
  }
}

TEST(constrain_framing_json_chat) {
  const auto& v = synth();
  auto c = Constraint::json_schema(R"({"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]})",
                                   testutil::chat_options(v))
               .value();
  Matcher m(c, v.vocab);
  auto id_of = [&](const std::string& s) {
    return static_cast<TokenId>(std::find(v.bytes.begin(), v.bytes.end(), s) - v.bytes.begin());
  };
  CHECK(m.allowed(v.ids.message_model));
  CHECK(!m.allowed(v.ids.content_text));
  CHECK(!m.allowed(id_of("{")));
  CHECK(!m.advance(id_of("{")).is_ok());
  REQUIRE_OK(m.advance(v.ids.message_model));
  CHECK(m.allowed(v.ids.content_text));
  CHECK(m.allowed(v.ids.content_thinking));
  REQUIRE_OK(m.advance(v.ids.content_thinking));
  CHECK(m.allowed(id_of("hello")));
  CHECK(m.allowed(id_of("{")));
  CHECK(!m.allowed(v.ids.content_text));
  REQUIRE_OK(m.advance(id_of("hello")));
  REQUIRE_OK(m.advance(v.ids.end_message));
  REQUIRE_OK(m.advance(v.ids.message_model));
  CHECK(!m.allowed(v.ids.content_thinking));  // one thinking segment
  REQUIRE_OK(m.advance(v.ids.content_text));
  CHECK(!m.allowed(v.ids.end_message));
  for (const char* t : {"{\"", "a", "\":", "42"}) REQUIRE_OK(m.advance(id_of(t)));
  CHECK(!m.allowed(v.ids.end_message));
  CHECK(!m.can_end());
  REQUIRE_OK(m.advance(id_of("}")));
  CHECK(m.can_end());
  CHECK_EQ(m.body(), std::string("{\"a\":42}"));
  const uint32_t* mask = m.mask();
  REQUIRE(mask != nullptr);
  CHECK(ts::constrain::detail::get_bit(mask, v.ids.end_message));
  CHECK(ts::constrain::detail::get_bit(mask, id_of(" ")));
  CHECK(!ts::constrain::detail::get_bit(mask, id_of("}")));
  REQUIRE_OK(m.advance(v.ids.end_message));
  CHECK(m.allowed(v.ids.end_sampling));
  CHECK(!m.allowed(v.ids.message_model));
  REQUIRE_OK(m.advance(v.ids.end_sampling));
  CHECK(m.done());
  CHECK(m.mask() == nullptr);
  std::vector<uint32_t> out(v.vocab->mask_words() + 3, 7);
  CHECK(!m.fill_mask(out.data(), out.size()).is_ok());
  m.reset();
  CHECK(!m.done());
  REQUIRE_OK(m.fill_mask(out.data(), out.size()));
  CHECK_EQ(out[v.vocab->mask_words()], 0u);
  CHECK_EQ(out[v.vocab->mask_words() + 2], 0u);
  CHECK(!m.fill_mask(out.data(), v.vocab->mask_words() - 1).is_ok());
  // No thinking when disabled.
  Options nt = testutil::chat_options(v);
  nt.allow_thinking = false;
  Matcher m2(Constraint::json_object(nt).value(), v.vocab);
  REQUIRE_OK(m2.advance(v.ids.message_model));
  CHECK(!m2.allowed(v.ids.content_thinking));
}

TEST(constrain_framing_tool_chat) {
  const auto& v = synth();
  auto id_of = [&](const std::string& s) {
    return static_cast<TokenId>(std::find(v.bytes.begin(), v.bytes.end(), s) - v.bytes.begin());
  };
  const std::string w = R"({"type":"object","properties":{"location":{"type":"string"}},"required":["location"]})";
  Options o = testutil::chat_options(v);
  o.parallel_tool_calls = true;
  auto c = Constraint::tool_call({{"get_weather", w}, {"get", ""}}, "", o).value();
  Matcher m(c, v.vocab);
  REQUIRE_OK(m.advance(v.ids.message_model));
  CHECK(m.allowed(v.ids.content_thinking));
  CHECK(m.allowed(id_of("get_weather")));
  CHECK(m.allowed(id_of("get")));
  CHECK(!m.allowed(id_of("search")));
  CHECK(!m.allowed(v.ids.invoke_tool_json));
  REQUIRE_OK(m.advance(id_of("get")));
  CHECK(m.allowed(v.ids.invoke_tool_json));  // "get" is complete
  CHECK(m.allowed(id_of("_weather")));
  CHECK(!m.allowed(v.ids.content_thinking));
  REQUIRE_OK(m.advance(id_of("_weather")));
  REQUIRE_OK(m.advance(v.ids.invoke_tool_json));
  for (const char* t : {"{\"name\":\"", "get_weather", "\",\"args\":{", "\"location\":\"", "hello", "\"}}"})
    REQUIRE_OK(m.advance(id_of(t)));
  CHECK(m.can_end());
  REQUIRE_OK(m.advance(v.ids.end_message));
  CHECK(m.allowed(v.ids.end_sampling));
  CHECK(m.allowed(v.ids.message_model));  // parallel calls
  REQUIRE_OK(m.advance(v.ids.message_model));
  CHECK(!m.allowed(v.ids.content_thinking));  // thinking only before the first call
  REQUIRE_OK(m.advance(id_of("get")));
  REQUIRE_OK(m.advance(v.ids.invoke_tool_json));
  for (const char* t : {"{\"name\":\"", "get", "\",\"args\":", "{}", "}"}) REQUIRE_OK(m.advance(id_of(t)));
  REQUIRE_OK(m.advance(v.ids.end_message));
  REQUIRE_OK(m.advance(v.ids.end_sampling));
  CHECK(m.done());
  // Forced name: only that tool's name.
  auto f = Constraint::tool_call({{"get_weather", w}, {"get", ""}}, "get", testutil::chat_options(v)).value();
  Matcher mf(f, v.vocab);
  REQUIRE_OK(mf.advance(v.ids.message_model));
  CHECK(!mf.allowed(id_of("get_weather")));
  REQUIRE_OK(mf.advance(id_of("get")));
  CHECK(!mf.allowed(id_of("_weather")));
  CHECK(mf.allowed(v.ids.invoke_tool_json));
}

TEST(constrain_from_spec) {
  const auto& v = synth();
  ts::engine::ConstraintSpec s;
  auto none = Constraint::from_spec(s, {}, testutil::chat_options(v));
  REQUIRE(none.is_ok());
  CHECK(none.value() == nullptr);
  s.kind = ts::engine::ConstraintSpec::Kind::kJsonObject;
  CHECK(Constraint::from_spec(s, {}, testutil::chat_options(v)).value() != nullptr);
  s.kind = ts::engine::ConstraintSpec::Kind::kJsonSchema;
  s.json_schema = R"({"type":"object","properties":{"x":{"type":"integer"}}})";
  CHECK(Constraint::from_spec(s, {}, testutil::chat_options(v)).is_ok());
  s.json_schema = R"({"not":{}})";
  CHECK(!Constraint::from_spec(s, {}, testutil::chat_options(v)).is_ok());
  s.kind = ts::engine::ConstraintSpec::Kind::kToolCall;
  s.tool_name = "f";
  CHECK(!Constraint::from_spec(s, {}, testutil::chat_options(v)).is_ok());
  auto t = Constraint::from_spec(s, {{"f", "{}"}}, testutil::chat_options(v));
  REQUIRE(t.is_ok());
  CHECK(t.value()->is_tool_call());
}

// Every tokenization of a document in the generated language is accepted token by token.
TEST(constrain_random_tokenizations_accepted) {
  const auto& v = synth();
  struct Doc {
    const char* schema;
    std::vector<std::string> docs;
  };
  const std::vector<Doc> docs = {
      {R"({"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},"required":["name"]})",
       {R"({"name":"hello world","age":42})", R"({"age": -1, "name":"é\n\"x\""})", "{\n  \"name\": \"日本\"\n}"}},
      {R"({"type":"array","items":{"type":"number"}})", {"[1.25,3.14159,-0,1e5,0.5]", "[ ]", "[1000, -5]"}},
      {R"({"type":"string","format":"date-time"})", {R"("1999-12-31T12:34:56Z")", R"("2024-01-01T00:00:00+02:00")"}},
      {"{}", {R"({"a":[true,false,null,{"b":"😀"}]})", "\"ß中文\"", "null"}},
  };
  std::mt19937_64 rng(7);
  for (const Doc& d : docs) {
    auto c = Constraint::json_schema(d.schema, testutil::raw_options(v)).value();
    for (const std::string& doc : d.docs) {
      for (int trial = 0; trial < 40; ++trial) {
        Matcher m(c, v.vocab);
        size_t i = 0;
        bool ok = true;
        while (i < doc.size() && ok) {
          std::vector<TokenId> cands;
          for (size_t id = 0; id < v.bytes.size(); ++id) {
            const std::string& b = v.bytes[id];
            if (v.special[id] || b.empty() || doc.compare(i, b.size(), b) != 0) continue;
            cands.push_back(static_cast<TokenId>(id));
          }
          const TokenId pick = cands[rng() % cands.size()];
          if (trial % 2 == 0) (void)m.mask();  // alternate the mask path and the direct path
          if (!m.allowed(pick) || !m.advance(pick).is_ok()) {
            ts::test::report_failure(__FILE__, __LINE__,
                                     "rejected '" + v.bytes[static_cast<size_t>(pick)] + "' at byte " + std::to_string(i) + " of " + doc);
            ok = false;
          }
          i += v.bytes[static_cast<size_t>(pick)].size();
        }
        if (ok) {
          CHECK(m.can_end());
          REQUIRE_OK(m.advance(v.ids.end_sampling));
          CHECK(m.done());
          CHECK(testutil::validate_text(doc, d.schema).empty());
        }
      }
    }
  }
}

TEST(constrain_mask_cache_consistent) {
  const auto& v = synth();
  const std::string s = walk_schemas()[0];
  Options on = testutil::raw_options(v), off = on;
  off.max_mask_cache = 0;
  on.max_mask_cache = 8;
  auto con = Constraint::json_schema(s, on).value();
  auto coff = Constraint::json_schema(s, off).value();
  testutil::WalkOptions o;
  o.seed = 3;
  auto r = testutil::random_walk(con, v.vocab, v.bytes, o);
  REQUIRE(r.finished);
  Matcher a(con, v.vocab), b(coff, v.vocab);
  for (TokenId id : r.tokens) {
    const uint32_t* ma = a.mask();
    const uint32_t* mb = b.mask();
    REQUIRE(ma && mb);
    CHECK(std::equal(ma, ma + v.vocab->mask_words(), mb));
    REQUIRE_OK(a.advance(id));
    REQUIRE_OK(b.advance(id));
  }
  CHECK(a.stats().cache_hits > 0);
  CHECK_EQ(b.stats().cache_hits, 0u);
}

// Reasoning controls: after a forced close of the thinking segment
// the grammar and the reasoning guard always have an id in common.
TEST(constrain_forced_close_of_thinking) {
  const auto& v = synth();
  auto id_of = [&](const std::string& s) {
    return static_cast<TokenId>(std::find(v.bytes.begin(), v.bytes.end(), s) - v.bytes.begin());
  };
  const std::string schema = R"({"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]})";
  const Options o = testutil::chat_options(v);
  // JSON kinds: 200010, then 200001, then only <|content_text|>.
  for (const auto& c : {Constraint::json_object(o).value(), Constraint::json_schema(schema, o).value()}) {
    Matcher m(c, v.vocab);
    for (TokenId id : {v.ids.message_model, v.ids.content_thinking, id_of("hello")}) REQUIRE_OK(m.advance(id));
    CHECK(m.allowed(v.ids.end_message));
    REQUIRE_OK(m.advance(v.ids.end_message));
    CHECK(m.allowed(v.ids.message_model));
    REQUIRE_OK(m.advance(v.ids.message_model));
    const uint32_t* mask = m.mask();
    REQUIRE(mask != nullptr);
    int n = 0;
    for (size_t w = 0; w < v.vocab->mask_words(); ++w) n += __builtin_popcount(mask[w]);
    CHECK_EQ(n, 1);
    CHECK(ts::constrain::detail::get_bit(mask, v.ids.content_text));
  }
  // Forced tool: the header goes straight to a tool name, and thinking is not offered again.
  auto t = Constraint::tool_call({{"get_weather", schema}, {"get", ""}}, "", o).value();
  Matcher m(t, v.vocab);
  for (TokenId id : {v.ids.message_model, v.ids.content_thinking, id_of("hello")}) REQUIRE_OK(m.advance(id));
  CHECK(m.allowed(v.ids.end_message));
  REQUIRE_OK(m.advance(v.ids.end_message));
  CHECK(m.allowed(v.ids.message_model));
  REQUIRE_OK(m.advance(v.ids.message_model));
  CHECK(m.allowed(id_of("get")));  // a non-control id: the guard allows it when tools are declared
  CHECK(!m.allowed(v.ids.content_thinking));
  CHECK(!m.allowed(v.ids.content_text));
  REQUIRE_OK(m.advance(id_of("get")));
  CHECK(m.allowed(v.ids.invoke_tool_json));
}

TEST(constrain_allow_thinking_off) {
  const auto& v = synth();
  auto id_of = [&](const std::string& s) {
    return static_cast<TokenId>(std::find(v.bytes.begin(), v.bytes.end(), s) - v.bytes.begin());
  };
  Options o = testutil::chat_options(v);
  o.allow_thinking = false;
  const std::string schema = R"({"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]})";
  for (const auto& c : {Constraint::json_object(o).value(), Constraint::json_schema(schema, o).value()}) {
    Matcher m(c, v.vocab);
    REQUIRE_OK(m.advance(v.ids.message_model));
    CHECK(!ts::constrain::detail::get_bit(m.mask(), v.ids.content_thinking));
    CHECK(ts::constrain::detail::get_bit(m.mask(), v.ids.content_text));
  }
  auto t = Constraint::tool_call({{"get", ""}}, "", o).value();
  Matcher m(t, v.vocab);
  REQUIRE_OK(m.advance(v.ids.message_model));
  CHECK(!ts::constrain::detail::get_bit(m.mask(), v.ids.content_thinking));
  CHECK(ts::constrain::detail::get_bit(m.mask(), id_of("get")));
}
