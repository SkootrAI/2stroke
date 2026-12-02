// Schema compilation: what is accepted (byte-level, through ByteAcceptor), and what is rejected
// with which message.
#include <string>
#include <vector>

#include "constrain/constrain.h"
#include "constrain/test_util.h"
#include "core/test.h"

using namespace ts::constrain;

namespace {

struct Accept {
  const char* schema;
  std::vector<std::string> yes, no;
};

// A prefix the acceptor takes must still be completable (no dead ends): checked by feeding the
// bytes of `doc` one at a time elsewhere; here only acceptance.
bool accepts(const std::shared_ptr<const Constraint>& c, const std::string& doc, int tool = 0) {
  ByteAcceptor a(c, tool);
  return a.feed(doc) && a.can_end();
}

void check_accept(const std::vector<Accept>& cases, const Options& o = Options()) {
  for (const Accept& k : cases) {
    auto c = Constraint::json_schema(k.schema, o);
    if (!c.is_ok()) {
      ts::test::report_failure(__FILE__, __LINE__, std::string("schema rejected: ") + k.schema + ": " + c.status().message());
      continue;
    }
    for (const std::string& y : k.yes) {
      if (!accepts(c.value(), y))
        ts::test::report_failure(__FILE__, __LINE__, std::string(k.schema) + " should accept " + y);
      // The validator agrees (the grammar never accepts what the schema forbids).
      const std::string e = testutil::validate_text(y, k.schema);
      if (!e.empty()) ts::test::report_failure(__FILE__, __LINE__, "test case is not valid: " + e);
    }
    for (const std::string& n : k.no)
      if (accepts(c.value(), n)) ts::test::report_failure(__FILE__, __LINE__, std::string(k.schema) + " should reject " + n);
  }
}

}  // namespace

TEST(constrain_schema_objects) {
  check_accept({
      {R"({"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"string"}},"required":["a"]})",
       {R"({"a":1})", R"({"a":-5,"b":"x"})", R"({"b":"x","a":0})", R"({ "a" : 1 })", "{\n  \"a\": 1\n}"},
       {"{}", R"({"b":"x"})", R"({"a":1,"a":2})", R"({"a":1.5})", R"({"c":1,"a":1})", R"({"a":01})", R"({"a":1,})",
        R"({"a":1} x)"}},
      {R"({"type":"object","additionalProperties":{"type":"integer"}})",
       {"{}", R"({"x":1,"y":2})", R"({"éx":3})"},
       {R"({"x":"s"})", R"({"x":1,"x":2})"}},
      {R"({"type":"object","properties":{"a":{},"b":{},"c":{}},"required":["a","b"],"maxProperties":2})",
       {R"({"b":1,"a":2})", R"({"a":[],"b":{}})"},
       {R"({"c":1,"a":1,"b":1})", R"({"c":1})", R"({"a":1})"}},
      {R"({"type":"object","properties":{"a":{"type":"boolean"}},"minProperties":1})",
       {R"({"a":true})"},
       {"{}"}},
      {R"({"type":"object","properties":{"":{"type":"null"}},"required":[""]})", {R"({"":null})"}, {"{}"}},
      {R"({"type":"object","required":["x"]})", {R"({"x":[1]})"}, {"{}", R"({"y":1})"}},
      {R"({"type":"object","required":["k"],"additionalProperties":{"type":"string"}})",
       {R"({"k":"v"})", R"({"z":"1","k":"v"})"},
       {R"({"z":"1"})", R"({"k":1})"}},
  });
}

TEST(constrain_schema_scalars) {
  check_accept({
      {R"({"enum":["red","green",1,null,{"k":[1]}]})",
       {R"("red")", "1", "null", R"({"k":[1]})"},
       {R"("blue")", "2", R"({"k":[1,2]})", R"("re")", "10"}},
      {R"({"enum":[1,12,123]})", {"1", "12", "123"}, {"2", "1234", "-1"}},
      {R"({"const":"a\"b"})", {R"("a\"b")"}, {R"("a")"}},
      {R"({"type":"string","minLength":2,"maxLength":3})",
       {R"("ab")", R"("abc")", "\"\xE6\x97\xA5\xE6\x9C\xAC\"", R"("a\n")"},
       {R"("a")", R"("abcd")"}},
      {R"({"type":"number","minimum":0,"exclusiveMaximum":1})",
       {"0", "0.5", "0.999", "0.0001"},
       {"1", "-0.1", "1.0", "1e-3", "2"}},
      {R"({"type":"number","minimum":1})", {"1", "1.0", "1.5", "10", "123.25"}, {"0", "0.9999", "0.5", "-1"}},
      {R"({"type":"number","minimum":10,"maximum":20})", {"10", "19.99", "20", "20.0", "15"}, {"9.", "9", "21", "20.01", "1"}},
      {R"({"type":"number","maximum":-1})", {"-1", "-1.5", "-100"}, {"-0", "-0.5", "0", "-0.99"}},
      {R"({"type":"number","exclusiveMinimum":0,"exclusiveMaximum":1})", {"0.5", "0.0001"}, {"0", "1", "1.0", "0.0"}},
      {R"({"type":"integer","minimum":-3,"maximum":12})",
       {"-3", "12", "0", "7"},
       {"13", "-4", "120", "1.0", "-0.5"}},
      {R"({"type":"integer","exclusiveMinimum":0.5,"exclusiveMaximum":3})", {"1", "2"}, {"0", "3"}},
      {R"({"type":"integer","minimum":5,"exclusiveMinimum":true,"maximum":7})", {"6", "7"}, {"5", "8"}},  // draft 4
      {R"({"type":"integer","format":"int32"})", {"2147483647", "-2147483648"}, {"2147483648"}},
      {R"({"type":"number"})",
       {"0", "-0", "1e5", "1.5E-3", "123.456", "-1e+10"},
       {"01", "1.", ".5", "+1", "1e999", "NaN", "--1", "1e"}},
      {R"({"type":["integer","string"]})", {"5", R"("s")"}, {"5.5", "null"}},
      {R"({"type":["number","integer"]})", {"5", "5.5"}, {"null"}},
      {R"({"type":"boolean"})", {"true", "false"}, {"tru", "null", "1"}},
      {R"({"type":"null"})", {"null"}, {"nul", "false"}},
      {R"({"type":"string","format":"date"})", {R"("2024-02-29")"}, {R"("2024-13-01")", R"("x")"}},
      {R"({"type":"string","format":"uuid"})", {R"("550e8400-e29b-41d4-a716-446655440000")"}, {R"("550e8400")"}},
      {R"({"type":"string","pattern":"^[a-z]+$","maxLength":3})", {R"("abc")", R"("a")"}, {R"("abcd")", R"("aB")", R"("")"}},
      {R"({"type":"string","pattern":"^[a-z]*$","minLength":2})", {R"("ab")", R"("abcdef")"}, {R"("a")", R"("")"}},
      {R"({"type":"string","pattern":"x"})", {R"("x")", R"("axb")"}, {R"("ab")"}},
      {R"({"type":"string"})",
       {R"("a\né\"\\\/")", R"("")", "\"\xF0\x9F\x98\x80\""},
       {R"("\ud800")", R"("\x")", "\"a\nb\"", "\"\xC0\xAF\""}},
      {R"({"anyOf":[{"type":"string"},{"type":"null"}]})", {R"("x")", "null"}, {"1"}},
      {R"({"type":"string","nullable":true})", {R"("x")", "null"}, {"1"}},
      {R"({"anyOf":[{"enum":["a","b"]},{"const":"c"},{"type":"integer"}]})", {R"("a")", R"("c")", "3"}, {R"("d")"}},
      {R"({"oneOf":[{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"]},{"type":"array","items":{"type":"integer"}}]})",
       {R"({"x":1})", "[1,2]"},
       {R"("s")"}},
      {"{}", {"1", R"("s")", "[1,{}]", R"({"a":[null]})", "true"}, {"", "nul"}},
      {"true", {"[]"}, {""}},
  });
}

// Prefixes that cannot be completed must be rejected at once (else the mask would empty later).
TEST(constrain_schema_dead_prefixes_rejected) {
  const std::vector<std::pair<const char*, std::vector<std::string>>> cases = {
      {R"({"type":"number","minimum":1})", {"0", "-"}},
      {R"({"type":"number","minimum":10,"maximum":20})", {"9.", "0", "3", "20.1", "-"}},
      {R"({"type":"number","minimum":20})", {"19.", "1.", "19.9"}},
      {R"({"type":"number","maximum":-1})", {"-0", "0", "1"}},
      {R"({"type":"number","exclusiveMaximum":1,"minimum":0})", {"1", "-1", "-0.1"}},  // "-0" and "-0.0" are 0: allowed
      {R"({"type":"integer","minimum":5,"maximum":7})", {"0", "1", "-", "8"}},
  };
  for (const auto& k : cases) {
    auto c = Constraint::json_schema(k.first).value();
    for (const std::string& p : k.second) {
      ByteAcceptor a(c);
      if (a.feed(p)) ts::test::report_failure(__FILE__, __LINE__, std::string(k.first) + " should reject the prefix " + p);
    }
  }
}

TEST(constrain_schema_arrays_refs) {
  check_accept({
      {R"({"type":"array","items":{"type":"boolean"},"minItems":1,"maxItems":2})",
       {"[true]", "[true,false]", "[ true , false ]"},
       {"[]", "[true,true,true]", "[1]"}},
      {R"({"type":"array","prefixItems":[{"type":"string"},{"type":"integer"}]})",
       {R"(["a",1])", R"(["a"])", "[]"},
       {R"(["a",1,2])", "[1]"}},
      {R"({"type":"array","items":[{"type":"string"}],"additionalItems":{"type":"integer"}})",
       {R"(["a",1,2])"},
       {R"(["a","b"])"}},
      {R"({"type":"array"})", {"[]", R"([1,"a",[{}]])"}, {"{}"}},
      {R"({"$defs":{"node":{"type":"object","properties":{"v":{"type":"integer"},"kids":{"type":"array","items":{"$ref":"#/$defs/node"}}},"required":["v"]}},"$ref":"#/$defs/node"})",
       {R"({"v":1,"kids":[{"v":2},{"v":3,"kids":[]}]})", R"({"v":0})"},
       {R"({"kids":[]})", R"({"v":1,"kids":[{}]})"}},
      {R"({"definitions":{"a b":{"type":"integer"}},"type":"object","properties":{"x":{"$ref":"#/definitions/a%20b"}}})",
       {R"({"x":3})"},
       {R"({"x":"3"})"}},
      {R"({"type":"object","properties":{"next":{"anyOf":[{"$ref":"#"},{"type":"null"}]}},"required":["next"]})",
       {R"({"next":null})", R"({"next":{"next":null}})"},
       {"{}"}},
      {R"({"allOf":[{"$ref":"#/$defs/p"}],"description":"x","$defs":{"p":{"type":"integer"}}})", {"1"}, {"\"1\""}},
  });
}

TEST(constrain_schema_depth_and_whitespace) {
  Options o;
  o.max_depth = 3;
  auto c = Constraint::json_object(o).value();
  CHECK(accepts(c, R"({"a":{"b":{}}})"));
  CHECK(accepts(c, R"({"a":[1,[]]})"));
  CHECK(!accepts(c, R"({"a":{"b":{"c":{}}}})"));
  CHECK(!accepts(c, R"({"a":[[[]]]})"));
  CHECK(!accepts(c, "[1]"));
  Options compact;
  compact.max_whitespace = 0;
  auto d = Constraint::json_object(compact).value();
  CHECK(accepts(d, R"({"a":1})"));
  CHECK(!accepts(d, R"({ "a":1})"));
  Options two;
  two.max_whitespace = 2;
  auto e = Constraint::json_object(two).value();
  CHECK(accepts(e, "{  \"a\":1}"));
  CHECK(!accepts(e, "{   \"a\":1}"));
  // A depth-limited recursive schema: the required child must fit.
  auto r = Constraint::json_schema(
      R"({"type":"object","properties":{"c":{"$ref":"#"}}})", o);
  REQUIRE(r.is_ok());
  CHECK(accepts(r.value(), R"({"c":{"c":{}}})"));
  CHECK(!accepts(r.value(), R"({"c":{"c":{"c":{}}}})"));
}

TEST(constrain_schema_rejects) {
  std::string many = R"({"type":"object","properties":{)";
  for (int i = 0; i < 65; ++i) many += (i ? "," : "") + std::string("\"p") + std::to_string(i) + "\":{}";
  many += "}}";
  const std::vector<std::pair<std::string, std::string>> bad = {
      {R"({"not":{}})", "'not'"},
      {R"({"type":"string","if":{"type":"string"}})", "'if'"},
      {R"({"type":"array","uniqueItems":true})", "uniqueItems"},
      {R"({"type":"object","patternProperties":{"a":{}}})", "patternProperties"},
      {R"({"type":"array","contains":{}})", "'contains'"},
      {R"({"type":"object","propertyNames":{}})", "propertyNames"},
      {R"({"dependentRequired":{}})", "dependentRequired"},
      {R"({"anyOf":[{"type":"object","properties":{"a":{}}},{"type":"object","properties":{"b":{}}}]})", "can both start with '{'"},
      {R"({"anyOf":[{"type":"string"},{"enum":["a"]}]})", "can both start with '\"'"},
      {R"({"oneOf":[{"type":"integer"},{"type":"number"}]})", "can both start with"},
      {R"({"anyOf":[{"type":"integer","minimum":0},{"type":"number","maximum":5}]})", "can both start with"},
      {R"({"type":"string","format":"ipv6"})", "unsupported string format 'ipv6'"},
      {R"({"type":"integer","format":"int128"})", "unsupported number format"},
      {R"x({"type":"string","pattern":"(?=a)"})x", "lookaround"},
      {R"({"type":"string","pattern":"^a$","format":"date"})", "together with 'format'"},
      {R"({"type":"object","required":["x"],"additionalProperties":false})", "required property 'x' is not in properties"},
      {R"({"type":"integer","minimum":5,"maximum":4})", "no integer satisfies"},
      {R"({"type":"number","exclusiveMinimum":1,"maximum":1})", "no number satisfies"},
      {R"({"type":"integer","minimum":1e30})", "integer bounds"},
      {R"({"type":"string","minLength":5,"maxLength":4})", "minLength > maxLength"},
      {R"({"type":"array","minItems":3,"maxItems":2})", "minItems > maxItems"},
      {R"({"type":"array","prefixItems":[{}],"items":false,"minItems":2})", "minItems exceeds"},
      {R"({"type":"object","properties":{"a":{}},"minProperties":2})", "minProperties exceeds"},
      {R"({"type":"object","properties":{"a":{},"b":{}},"required":["a","b"],"maxProperties":1})", "more required properties"},
      {R"({"$ref":"#/nope"})", "unresolved reference"},
      {R"({"$ref":"http://example.com/s.json"})", "only local references"},
      {R"({"$ref":"#anchor"})", "anchors"},
      {R"({"$defs":{"n":{"type":"object","properties":{"n":{"$ref":"#/$defs/n"}},"required":["n"]}},"$ref":"#/$defs/n"})", "no instance within"},
      {R"({"$defs":{"a":{"$ref":"#/$defs/a"}},"$ref":"#/$defs/a"})", "refers to itself"},
      {many, "more than 64 properties"},
      {"false", "matches nothing"},
      {"{\"type\":", "not valid JSON"},
      {"[1]", "must be an object or a boolean"},
      {R"({"type":"wat"})", "unknown type 'wat'"},
      {R"({"type":[]})", "empty type list"},
      {R"({"enum":[]})", "no enum value"},
      {R"({"type":"string","enum":[1,2]})", "no enum value"},
      {R"({"type":"number","multipleOf":0.5})", "multipleOf"},
      {R"({"type":"string","pattern":"^a$","minLength":3})", "no string matches"},
      {R"({"allOf":[{},{}]})", "exactly one member"},
      {R"({"properties":{"a\"b":{}}})", "need escaping"},
      {R"({"type":"object","properties":{"a":{"type":"integer"}},"oneOf":[{"required":["a"]}]})", "next to $ref / anyOf"},
      {R"({"$ref":"#/$defs/a","type":"string","$defs":{"a":{}}})", "next to $ref"},
      {R"({"anyOf":[]})", "non-empty array"},
      {R"({"type":"string","minLength":-1})", "non-negative integer"},
      {R"({"type":"string","pattern":"^[a-z]{3}$","maxLength":2})", "no string matches"},
  };
  for (const auto& b : bad) {
    auto r = Constraint::json_schema(b.first);
    if (r.is_ok()) {
      ts::test::report_failure(__FILE__, __LINE__, "schema should be rejected: " + b.first);
      continue;
    }
    CHECK(r.status().code() == ts::StatusCode::kInvalidArgument);
    if (r.status().message().find(b.second) == std::string::npos)
      ts::test::report_failure(__FILE__, __LINE__,
                               "schema " + b.first + ": message lacks '" + b.second + "': " + r.status().message());
  }
}

TEST(constrain_schema_messages_name_the_place) {
  auto r = Constraint::json_schema(R"({"type":"object","properties":{"a":{"type":"array","items":{"not":{}}}}})");
  REQUIRE(!r.is_ok());
  CHECK(r.status().message().find("#/properties/a/items") != std::string::npos);
  auto t = Constraint::tool_call({{"f", R"({"type":"object","properties":{"x":{"uniqueItems":true,"type":"array"}}})"}}, "f");
  REQUIRE(!t.is_ok());
  CHECK(t.status().message().find("tools[f].parameters#/properties/x") != std::string::npos);
}

TEST(constrain_tool_rejects) {
  const std::string obj = R"({"type":"object","properties":{"q":{"type":"string"}},"required":["q"]})";
  CHECK(!Constraint::tool_call({}, "").is_ok());
  auto r1 = Constraint::tool_call({{"search", obj}}, "lookup");
  REQUIRE(!r1.is_ok());
  CHECK(r1.status().message().find("not in tools") != std::string::npos);
  auto r2 = Constraint::tool_call({{"a", obj}, {"a", obj}}, "");
  REQUIRE(!r2.is_ok());
  CHECK(r2.status().message().find("duplicate") != std::string::npos);
  auto r3 = Constraint::tool_call({{"a", R"({"type":"string"})"}}, "a");
  REQUIRE(!r3.is_ok());
  CHECK(r3.status().message().find("does not describe a JSON object") != std::string::npos);
  auto r4 = Constraint::tool_call({{"a\"b", obj}}, "");
  REQUIRE(!r4.is_ok());
  CHECK(r4.status().message().find("escaping") != std::string::npos);
  CHECK(!Constraint::tool_call({{"", obj}}, "").is_ok());
  // A union root uses its object alternative; any-object parameters are fine.
  CHECK(Constraint::tool_call({{"a", R"({"type":["object","null"]})"}}, "a").is_ok());
  CHECK(Constraint::tool_call({{"a", "{}"}}, "a").is_ok());
  CHECK(Constraint::tool_call({{"a", ""}}, "a").is_ok());
}

TEST(constrain_tool_bodies) {
  const std::string w = R"({"type":"object","properties":{"location":{"type":"string"},"unit":{"enum":["celsius","fahrenheit"]}},"required":["location"],"additionalProperties":false})";
  auto c = Constraint::tool_call({{"get_weather", w}, {"noargs", ""}}, "").value();
  CHECK(accepts(c, R"({"name":"get_weather","args":{"location":"Paris"}})", 0));
  CHECK(accepts(c, R"({"name":"get_weather","args":{"unit":"celsius","location":"P"}})", 0));
  CHECK(!accepts(c, R"({"name":"get_weather","args":{}})", 0));
  CHECK(!accepts(c, R"({"name":"get_weather", "args":{"location":"P"}})", 0));  // compact only
  CHECK(!accepts(c, R"({"name":"noargs","args":{}})", 0));
  CHECK(accepts(c, R"({"name":"noargs","args":{}})", 1));
  CHECK(!accepts(c, R"({"name":"noargs","args":{"a":1}})", 1));
}

TEST(constrain_options_rejected) {
  Options o;
  o.max_depth = 0;
  CHECK(!Constraint::json_object(o).is_ok());
  Options r;
  r.framing = Options::Framing::kRaw;
  CHECK(!Constraint::json_object(r).is_ok());  // no end ids
  r.end_ids = {5};
  CHECK(Constraint::json_object(r).is_ok());
  Options w;
  w.max_whitespace = 100;
  CHECK(!Constraint::json_object(w).is_ok());
}

// Unions that share sub-unions (a DAG through $ref, here also through %-encoded aliases of one
// pointer) are resolved in linear time; the walk used to be exponential in the chain length.
TEST(constrain_schema_union_dag_linear) {
  const int depth = 48;
  std::string s = "{\"$ref\":\"#/$defs/d0\",\"$defs\":{";
  for (int i = 0; i < depth; ++i) {
    const std::string next = std::to_string(i + 1);
    if (i) s += ",";
    s += "\"d" + std::to_string(i) + "\":{\"anyOf\":[{\"$ref\":\"#/$defs/d" + next + "\"},{\"$ref\":\"#/$defs/%64" +
         next + "\"},{\"$ref\":\"#/$defs/d" + next + "\"}]}";
  }
  s += ",\"d" + std::to_string(depth) + "\":{\"type\":\"integer\"}}}";
  auto c = Constraint::json_schema(s);  // the two spellings are two nodes: rejected as overlapping
  CHECK(!c.is_ok());
  // The same chain with one spelling resolves to the integer.
  std::string t = "{\"$ref\":\"#/$defs/d0\",\"$defs\":{";
  for (int i = 0; i < depth; ++i) {
    const std::string next = std::to_string(i + 1);
    if (i) t += ",";
    t += "\"d" + std::to_string(i) + "\":{\"anyOf\":[{\"$ref\":\"#/$defs/d" + next + "\"},{\"$ref\":\"#/$defs/d" + next +
         "\"}]}";
  }
  t += ",\"d" + std::to_string(depth) + "\":{\"type\":\"integer\"}}}";
  auto d = Constraint::json_schema(t);
  CHECK(d.is_ok());
  if (d.is_ok()) {
    CHECK(accepts(d.value(), "42"));
    CHECK(!accepts(d.value(), "\"x\""));
  }
}

// The patterns of one schema share one automaton budget: 64 heavy patterns (each fine alone) are
// rejected instead of compiling for many seconds; a repeated pattern is compiled once.
TEST(constrain_schema_pattern_budget) {
  auto props = [](int n, bool distinct) {
    std::string s = "{\"type\":\"object\",\"properties\":{";
    for (int i = 0; i < n; ++i) {
      const std::string tail = distinct ? std::to_string(i) : "";
      s += std::string(i ? "," : "") + "\"p" + std::to_string(i) + "\":{\"type\":\"string\",\"pattern\":\"^(a?){1000}b" +
           tail + "$\"}";
    }
    return s + "}}";
  };
  auto one = Constraint::json_schema(props(1, false));
  CHECK(one.is_ok());
  auto many = Constraint::json_schema(props(64, true));
  CHECK(!many.is_ok());
  if (!many.is_ok()) CHECK(many.status().message().find("together") != std::string::npos);
  auto same = Constraint::json_schema(props(64, false));  // one distinct pattern
  CHECK(same.is_ok());
  // Ordinary schemas stay well inside the budget: 32 formats and 32 distinct small patterns.
  std::string fmt = "{\"type\":\"object\",\"properties\":{";
  for (int i = 0; i < 32; ++i)
    fmt += std::string(i ? "," : "") + "\"d" + std::to_string(i) + "\":{\"type\":\"string\",\"format\":\"" +
           (i % 2 ? "date-time" : "email") + "\"},\"q" + std::to_string(i) +
           "\":{\"type\":\"string\",\"pattern\":\"^[A-Z][a-z0-9_-]{0," + std::to_string(i + 8) + "}$\"}";
  fmt += "}}";
  auto f = Constraint::json_schema(fmt);
  if (!f.is_ok()) ts::test::report_failure(__FILE__, __LINE__, f.status().message());
}
