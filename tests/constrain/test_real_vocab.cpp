// The constrain module on the real 200,058-token vocabulary: control ids, canonical
// tokenizations of valid documents are accepted, random walks parse and validate, mask cost.
#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

#include "constrain/real_vocab.h"
#include "constrain/internal.h"
#include "constrain/test_util.h"
#include "core/test.h"
#include "server/json.h"
#include "text/chat.h"

using namespace ts::constrain;
using testutil::real_vocab;

#define REQUIRE_REAL() \
  if (!real_vocab()) SKIP("no tokenizer.json (set TWOSTROKE_MODEL_DIR)")

TEST(constrain_real_vocab_ids) {
  REQUIRE_REAL();
  const auto* rv = real_vocab();
  CHECK_EQ(rv->vocab->size(), static_cast<size_t>(200058));
  CHECK_EQ(rv->vocab->mask_words(), static_cast<size_t>(6252));  // model/layout.h kMaskWords
  const ControlIds ids;
  CHECK_EQ(ids.message_model, ts::text::token::kMessageModel);
  CHECK_EQ(ids.content_text, ts::text::token::kContentText);
  CHECK_EQ(ids.end_sampling, ts::text::token::kEndSampling);
  CHECK_EQ(ids.content_thinking, ts::text::token::kContentThinking);
  CHECK_EQ(ids.end_message, ts::text::token::kEndMessage);
  CHECK_EQ(ids.invoke_tool_json, ts::text::token::kInvokeToolJson);
  CHECK(rv->tok->special_token_id("<|end_message|>").value_or(-1) == ids.end_message);
  CHECK(rv->tok->special_token_id("<|message_model|>").value_or(-1) == ids.message_model);
  CHECK(rv->tok->special_token_id("<|content_invoke_tool_json|>").value_or(-1) == ids.invoke_tool_json);
  // 199999 (pad) ends a turn in the response parser: it must never be a normal (allowed) token.
  CHECK(rv->tok->is_special(ts::text::token::kEndOfText));
  for (TokenId id : {ids.message_model, ids.content_text, ids.end_sampling, ids.content_thinking, ids.end_message,
                     ids.invoke_tool_json})
    CHECK(rv->tok->is_special(id));
  const auto& ix = rv->vocab->index();
  const size_t trie_bytes = (ix.full.edge_begin.size() + ix.full.edge_child.size() + ix.full.tok_begin.size() +
                             ix.full.toks.size()) * 4 + ix.full.edge_byte.size() +
                            (ix.str_special.edge_begin.size() + ix.str_special.edge_child.size() +
                             ix.str_special.tok_begin.size() + ix.str_special.toks.size()) * 4;
  const size_t mask_bytes = (ix.plain_le.size() + ts::constrain::detail::kU8States + 1) * ix.words * 4;
  std::printf("  vocabulary index built in %.0f ms: trie %zu nodes, string-special trie %zu nodes, "
              "longest plain token %d code points, ~%.1f MB (tries %.1f, masks %.1f)\n",
              rv->build_ms, ix.full.nodes(), ix.str_special.nodes(), ix.max_plain_cp,
              static_cast<double>(trie_bytes + mask_bytes) / 1e6, static_cast<double>(trie_bytes) / 1e6,
              static_cast<double>(mask_bytes) / 1e6);
}

namespace {

struct Doc {
  const char* schema;
  std::vector<std::string> docs;
};

const std::vector<Doc>& docs() {
  static const std::vector<Doc> d = {
      {R"({"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer","minimum":0}},"required":["name","age"],"additionalProperties":false})",
       {R"({"name":"Alice Smith","age":31})", "{\n  \"name\": \"Bob\",\n  \"age\": 7\n}", R"({"age":0,"name":"Ünïcødé 日本語 😀"})"}},
      {R"({"type":"object","properties":{"city":{"type":"string"},"temps":{"type":"array","items":{"type":"number"}},"unit":{"enum":["celsius","fahrenheit"]}},"required":["city","temps","unit"]})",
       {R"({"city":"Paris","temps":[12.5,13,-2.25],"unit":"celsius"})", R"({"unit":"fahrenheit","city":"New York","temps":[]})"}},
      {R"({"type":"object","properties":{"id":{"type":"string","format":"uuid"},"created":{"type":"string","format":"date-time"},"email":{"type":"string","format":"email"}},"required":["id","created","email"]})",
       {R"({"id":"550e8400-e29b-41d4-a716-446655440000","created":"2024-05-01T12:30:00Z","email":"jane.doe@example.com"})"}},
      {"{}", {R"({"a":[1,2,{"b":null}],"c":"text with \"quotes\" and \\ slashes"})", "[true,false]", "\"just a string\""}},
  };
  return d;
}

}  // namespace

TEST(constrain_real_canonical_tokenizations_accepted) {
  REQUIRE_REAL();
  const auto* rv = real_vocab();
  for (const Doc& d : docs()) {
    Options o;
    o.framing = Options::Framing::kRaw;
    o.end_ids = {ControlIds().end_sampling};
    auto c = Constraint::json_schema(d.schema, o).value();
    for (const std::string& doc : d.docs) {
      CHECK(testutil::validate_text(doc, d.schema).empty());
      Matcher m(c, rv->vocab);
      const auto ids = testutil::encode_plain(*rv, doc);
      bool ok = true;
      for (size_t i = 0; i < ids.size() && ok; ++i) {
        const uint32_t* mask = m.mask();
        REQUIRE(mask != nullptr);
        if (!ts::constrain::detail::get_bit(mask, ids[i]) || !m.advance(ids[i]).is_ok()) {
          ts::test::report_failure(__FILE__, __LINE__,
                                   "canonical token " + std::to_string(i) + " ('" + rv->bytes[static_cast<size_t>(ids[i])] +
                                       "') rejected in " + doc);
          ok = false;
        }
      }
      if (ok) {
        CHECK(m.can_end());
        CHECK_EQ(m.body(), doc);
      }
    }
  }
}

TEST(constrain_real_tool_call_script) {
  REQUIRE_REAL();
  const auto* rv = real_vocab();
  const std::string params =
      R"({"type":"object","properties":{"location":{"type":"string"},"unit":{"enum":["celsius","fahrenheit"]}},"required":["location"]})";
  auto c = Constraint::tool_call({{"get_weather", params}, {"get_time", ""}}, "get_weather").value();
  Matcher m(c, rv->vocab);
  namespace tk = ts::text::token;
  std::vector<TokenId> script = {tk::kMessageModel, tk::kContentThinking};
  for (TokenId t : testutil::encode_plain(*rv, "The user wants the weather.")) script.push_back(t);
  script.push_back(tk::kEndMessage);
  script.push_back(tk::kMessageModel);
  for (TokenId t : testutil::encode_plain(*rv, "get_weather")) script.push_back(t);
  script.push_back(tk::kInvokeToolJson);
  for (TokenId t : testutil::encode_plain(*rv, R"({"name":"get_weather","args":{"location":"Paris, France","unit":"celsius"}})"))
    script.push_back(t);
  script.push_back(tk::kEndMessage);
  script.push_back(tk::kEndSampling);
  for (size_t i = 0; i < script.size(); ++i) {
    const uint32_t* mask = m.mask();
    REQUIRE(mask != nullptr);
    if (!ts::constrain::detail::get_bit(mask, script[i])) {
      ts::test::report_failure(__FILE__, __LINE__, "script token " + std::to_string(i) + " not in the mask");
      break;
    }
    REQUIRE_OK(m.advance(script[i]));
  }
  CHECK(m.done());
  // The response parser turns the constrained output into an OpenAI tool call.
  auto parsed = ts::text::parse_response(*rv->tok, ts::Span<const ts::text::TokenId>(script.data(), script.size()));
  REQUIRE(parsed.is_ok());
  CHECK(!parsed.value().malformed);
  CHECK_EQ(parsed.value().reasoning_content, std::string("The user wants the weather."));
  REQUIRE(parsed.value().tool_calls.size() == 1);
  CHECK_EQ(parsed.value().tool_calls[0].name, std::string("get_weather"));
  auto args = ts::json::parse(parsed.value().tool_calls[0].arguments_json);
  REQUIRE(args.is_ok());
  CHECK(testutil::validate(args.value(), ts::json::parse(params).value(), ts::json::parse(params).value()).empty());
}

// Random tool-call walks on the real vocabulary, parsed by the response parser.
TEST(constrain_real_tool_walks_parse) {
  REQUIRE_REAL();
  const auto* rv = real_vocab();
  const std::string params =
      R"({"type":"object","properties":{"query":{"type":"string","maxLength":30},"limit":{"type":"integer","minimum":1,"maximum":50}},"required":["query","limit"],"additionalProperties":false})";
  auto c = Constraint::tool_call({{"web_search", params}, {"get_time", ""}}, "").value();
  for (uint64_t seed = 1; seed <= 6; ++seed) {
    testutil::WalkOptions o;
    o.seed = seed;
    o.soft_budget = 25;
    auto r = testutil::random_walk(c, rv->vocab, rv->bytes, o);
    REQUIRE(r.finished);
    std::vector<ts::text::TokenId> ids(r.tokens.begin(), r.tokens.end());
    auto parsed = ts::text::parse_response(*rv->tok, ts::Span<const ts::text::TokenId>(ids.data(), ids.size()));
    REQUIRE(parsed.is_ok());
    CHECK(!parsed.value().malformed);
    REQUIRE(parsed.value().tool_calls.size() == 1);
    const auto& call = parsed.value().tool_calls[0];
    auto args = ts::json::parse(call.arguments_json);
    REQUIRE(args.is_ok());
    if (call.name == "web_search") {
      const auto schema = ts::json::parse(params).value();
      const std::string e = testutil::validate(args.value(), schema, schema);
      if (!e.empty()) ts::test::report_failure(__FILE__, __LINE__, e);
    } else {
      CHECK_EQ(call.name, std::string("get_time"));
      CHECK_EQ(args.value().size(), static_cast<size_t>(0));
    }
  }
}

TEST(constrain_real_random_walks) {
  REQUIRE_REAL();
  const auto* rv = real_vocab();
  const std::vector<std::string> schemas = {
      docs()[0].schema, docs()[1].schema, docs()[2].schema,
      R"({"type":"object","properties":{"items":{"type":"array","items":{"type":"object","properties":{"sku":{"type":"string","pattern":"^[A-Z]{3}-[0-9]{4}$"},"qty":{"type":"integer","minimum":1,"maximum":99}},"required":["sku","qty"]},"minItems":1,"maxItems":3},"note":{"type":["string","null"],"maxLength":20}},"required":["items","note"]})",
  };
  double worst = 0, total = 0;
  uint64_t masks = 0;
  for (const std::string& s : schemas) {
    auto c = Constraint::json_schema(s).value();
    for (uint64_t seed = 1; seed <= 4; ++seed) {
      testutil::WalkOptions o;
      o.seed = seed;
      o.soft_budget = 30;
      o.hard_cap = 4000;
      o.cross_check = false;
      auto r = testutil::random_walk(c, rv->vocab, rv->bytes, o);
      if (!r.finished) {
        ts::test::report_failure(__FILE__, __LINE__, "walk failed for " + s + ": " + r.error);
        continue;
      }
      for (const std::string& b : r.bodies) {
        const std::string e = testutil::validate_text(b, s);
        if (!e.empty()) ts::test::report_failure(__FILE__, __LINE__, e);
      }
      // Re-run to read the stats: one more matcher over the same tokens.
      Matcher m(c, rv->vocab);
      for (TokenId id : r.tokens) {
        (void)m.mask();
        REQUIRE_OK(m.advance(id));
      }
      worst = std::max(worst, m.stats().max_mask_us);
      total += m.stats().mask_us;
      masks += m.stats().masks;
    }
  }
  std::printf("  real-vocab random walks: %llu masks, mean %.1f us, max %.1f us\n",
              static_cast<unsigned long long>(masks), masks ? total / static_cast<double>(masks) : 0.0, worst);
}

TEST(constrain_real_cross_check_sample) {
  REQUIRE_REAL();
  const auto* rv = real_vocab();
  // The mask against allowed() over all 200,058 ids at the states of canonical documents: plain
  // structure, formats (the DFA masks), a length-bounded string and a bounded pattern string.
  const std::vector<std::pair<std::string, std::string>> cases = {
      {docs()[1].schema, docs()[1].docs[0]},
      {docs()[2].schema, docs()[2].docs[0]},
      {R"({"type":"object","properties":{"s":{"type":"string","maxLength":12},"p":{"type":"string","pattern":"^[a-z ]+$","maxLength":20}},"required":["s","p"]})",
       R"({"s":"short café","p":"lower case words"})"},
      {R"({"type":"object","properties":{"p":{"type":"string","pattern":"^[^@]+$","minLength":2,"maxLength":200}},"required":["p"]})",
       R"({"p":"a long sentence in a bounded pattern string, long enough to reach the shared base masks"})"},
  };
  Options o;
  o.framing = Options::Framing::kRaw;
  o.end_ids = {ControlIds().end_sampling};
  for (const auto& k : cases) {
    CHECK(testutil::validate_text(k.second, k.first).empty());
    auto c = Constraint::json_schema(k.first, o).value();
    const auto ids = testutil::encode_plain(*rv, k.second);
    Matcher m(c, rv->vocab), shadow(c, rv->vocab);
    for (size_t i = 0; i < ids.size(); ++i) {
      const uint32_t* mask = m.mask();
      size_t bad = 0, n = 0;
      for (size_t id = 0; id < rv->vocab->size(); ++id) {
        const bool bit = ts::constrain::detail::get_bit(mask, static_cast<TokenId>(id));
        n += bit;
        if (shadow.allowed(static_cast<TokenId>(id)) != bit) ++bad;
      }
      CHECK_EQ(bad, static_cast<size_t>(0));
      CHECK(n > 0);
      REQUIRE_OK(m.advance(ids[i]));
      REQUIRE_OK(shadow.advance(ids[i]));
    }
  }
}
