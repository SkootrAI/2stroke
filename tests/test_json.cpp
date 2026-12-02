// JSON parser and serializer (src/server/json.h).
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "core/test.h"
#include "server/json.h"

using ts::StatusCode;
using namespace ts::json;

namespace {

bool parses(const std::string& text) { return parse(text).is_ok(); }

// Status codes as ints (the test framework prints ints).
const int kInvalid = static_cast<int>(StatusCode::kInvalidArgument);
const int kExhausted = static_cast<int>(StatusCode::kResourceExhausted);

int code_of(const std::string& text, const ParseOptions& o = ParseOptions()) {
  auto r = parse(text, o);
  return static_cast<int>(r.is_ok() ? StatusCode::kOk : r.status().code());
}

std::string roundtrip(const std::string& text) {
  auto r = parse(text);
  if (!r.is_ok()) return "<error: " + r.status().to_string() + ">";
  return serialize(*r);
}

}  // namespace

TEST(json_literals_and_whitespace) {
  CHECK(parse("null")->is_null());
  CHECK(parse("true")->as_bool());
  CHECK(!parse("false")->as_bool());
  CHECK(parse(" \t\r\n null \n")->is_null());
  CHECK(!parses(""));
  CHECK(!parses("   "));
  CHECK(!parses("nul"));
  CHECK(!parses("nulll"));
  CHECK(!parses("True"));
  CHECK(!parses("NULL"));
  CHECK(!parses("\v null"));       // vertical tab is not JSON whitespace
  CHECK(!parses("\xC2\xA0null"));  // nor is NBSP
  CHECK(!parses("\xEF\xBB\xBFnull"));  // BOM rejected
  CHECK(!parses("null null"));
  CHECK(!parses("null,"));
  CHECK(!parses(std::string("null\0", 5)));
}

TEST(json_integers_exact) {
  int64_t i = 0;
  CHECK(parse("0")->get_int64(&i) && i == 0);
  CHECK(parse("-0")->get_int64(&i) && i == 0);
  CHECK(parse("42")->get_int64(&i) && i == 42);
  CHECK(parse("-17")->get_int64(&i) && i == -17);
  CHECK(parse("9223372036854775807")->get_int64(&i) && i == std::numeric_limits<int64_t>::max());
  CHECK(parse("-9223372036854775808")->get_int64(&i) && i == std::numeric_limits<int64_t>::min());
  // Above int64: uint64, exact.
  auto u = parse("18446744073709551615");
  REQUIRE_OK(u);
  uint64_t uv = 0;
  CHECK(u->is_integer());
  CHECK(!u->get_int64(&i));
  CHECK(u->get_uint64(&uv) && uv == std::numeric_limits<uint64_t>::max());
  CHECK_EQ(serialize(*u), std::string("18446744073709551615"));
  // Above uint64 / below int64: a double.
  auto big = parse("18446744073709551616");
  REQUIRE_OK(big);
  CHECK(!big->is_integer());
  CHECK_NEAR(big->as_double(), 18446744073709551616.0, 1.0);
  auto neg = parse("-9223372036854775809");
  REQUIRE_OK(neg);
  CHECK(!neg->is_integer());
  // A negative integer is not a uint64.
  CHECK(!parse("-1")->get_uint64(&uv));
  // Fractions and exponents are doubles even when integral.
  CHECK(!parse("1.0")->is_integer());
  CHECK(!parse("1e2")->is_integer());
  CHECK_EQ(parse("1e2")->as_double(), 100.0);
}

TEST(json_number_grammar) {
  const char* good[] = {"0", "-0", "1", "-1", "0.5", "-0.5", "1e5", "1E5", "1e+5", "1e-5", "1.25e-3", "123456789",
                        "0e0", "-0.0e-0", "1.7976931348623157e308"};
  for (const char* g : good) {
    if (!parses(g)) ts::test::report_failure(__FILE__, __LINE__, std::string("should parse: ") + g);
  }
  const char* bad[] = {"01", "-01", "00", "+1", ".5", "1.", "1.e5", "-", "--1", "1e", "1e+", "1e-", "0x10",
                       "1_000", "Infinity", "-Infinity", "NaN", "1 2", "- 1", "1.5.5", "1ee5", "01.5", "\xD9\xA1"};
  for (const char* b : bad) {
    if (parses(b)) ts::test::report_failure(__FILE__, __LINE__, std::string("should not parse: ") + b);
  }
}

TEST(json_number_range) {
  CHECK_EQ(code_of("1e309"), kInvalid);
  CHECK_EQ(code_of("-1e400"), kInvalid);
  CHECK_EQ(code_of("123456789e301"), kInvalid);
  // Underflow becomes zero (it is a finite, representable approximation).
  auto tiny = parse("1e-400");
  REQUIRE_OK(tiny);
  CHECK_EQ(tiny->as_double(), 0.0);
  auto ntiny = parse("-0.000001e-400");
  REQUIRE_OK(ntiny);
  CHECK_EQ(ntiny->as_double(), 0.0);
  CHECK(std::signbit(ntiny->as_double()));
  // Denormals survive.
  auto den = parse("5e-324");
  REQUIRE_OK(den);
  CHECK_GT(den->as_double(), 0.0);
  // Huge digit strings that are still in range.
  std::string many(400, '1');
  auto m = parse(many + "e-300");
  REQUIRE_OK(m);
  CHECK_NEAR(m->as_double() / 1.111111111111111e99, 1.0, 1e-12);
}

TEST(json_double_format_roundtrip) {
  CHECK_EQ(format_double(0.1), std::string("0.1"));
  CHECK_EQ(format_double(1.0), std::string("1"));
  CHECK_EQ(format_double(-2.5), std::string("-2.5"));
  CHECK_EQ(format_double(1e100), std::string("1e+100"));
  CHECK_EQ(format_double(-0.0), std::string("-0.0"));  // "-0" would come back as integer 0
  CHECK_EQ(serialize(*parse("-0.0")), std::string("-0.0"));
  CHECK_EQ(serialize(*parse("-0")), std::string("0"));  // integer zero has no sign
  CHECK_EQ(format_double(std::nan("")), std::string("null"));
  CHECK_EQ(format_double(std::numeric_limits<double>::infinity()), std::string("null"));
  const double samples[] = {0.1, 1.0 / 3.0, 2.718281828459045, 1e-310, 1.7976931348623157e308, -123.456, 5e-324};
  for (double d : samples) {
    auto r = parse(format_double(d));
    REQUIRE_OK(r);
    CHECK_EQ(r->as_double(), d);
  }
  CHECK_EQ(serialize(Value(0.5)), std::string("0.5"));
  CHECK_EQ(serialize(Value(std::nan(""))), std::string("null"));
}

TEST(json_strings_and_escapes) {
  CHECK_EQ(parse("\"\"")->as_string(), std::string());
  CHECK_EQ(parse("\"abc\"")->as_string(), std::string("abc"));
  CHECK_EQ(parse(R"("a\"b\\c\/d\be\ff\ng\rh\ti")")->as_string(), std::string("a\"b\\c/d\be\ff\ng\rh\ti"));
  CHECK_EQ(parse(R"("\u0041\u00e9\u20AC")")->as_string(), std::string("A\xC3\xA9\xE2\x82\xAC"));
  CHECK_EQ(parse(R"("\ud83d\udef5")")->as_string(), std::string("\xF0\x9F\x9B\xB5"));  // surrogate pair
  CHECK_EQ(parse(R"("\uDBFF\uDFFF")")->as_string(), std::string("\xF4\x8F\xBF\xBF"));  // U+10FFFF
  CHECK_EQ(parse(R"("\u0000")")->as_string(), std::string("\0", 1));
  CHECK_EQ(parse("\"caf\xC3\xA9 \xF0\x9F\x9B\xB5\"")->as_string(), std::string("caf\xC3\xA9 \xF0\x9F\x9B\xB5"));

  const char* bad[] = {
      "\"abc",             // unterminated
      "\"\\\"",            // escaped quote then end
      "\"\\x41\"",         // invalid escape
      "\"\\u12\"",         // short \u
      "\"\\u12G4\"",       // non-hex
      "\"\\ud83d\"",       // lone high surrogate
      "\"\\ud83dx\"",      // high surrogate followed by text
      "\"\\ud83d\\u0041\"",  // high surrogate + non-low
      "\"\\udef5\"",       // lone low surrogate
      "\"a\tb\"",          // raw control character
      "\"a\nb\"",
      "'single'",
      "\"\\U0041\"",
  };
  for (const char* b : bad) {
    if (parses(b)) ts::test::report_failure(__FILE__, __LINE__, std::string("should not parse: ") + b);
  }
  CHECK(!parses(std::string("\"a\0b\"", 5)));  // raw NUL
}

TEST(json_utf8_validation) {
  CHECK(valid_utf8(""));
  CHECK(valid_utf8("plain ascii"));
  CHECK(valid_utf8("\xC3\xA9\xE2\x82\xAC\xF0\x9F\x9B\xB5"));
  CHECK(valid_utf8("\x7F"));
  CHECK(valid_utf8("\xF4\x8F\xBF\xBF"));       // U+10FFFF
  CHECK(valid_utf8("\xED\x9F\xBF"));           // U+D7FF
  CHECK(valid_utf8("\xEE\x80\x80"));           // U+E000
  CHECK(!valid_utf8("\x80"));                  // lone continuation
  CHECK(!valid_utf8("\xC0\xAF"));              // overlong '/'
  CHECK(!valid_utf8("\xC1\xBF"));              // overlong
  CHECK(!valid_utf8("\xE0\x80\xAF"));          // overlong 3-byte
  CHECK(!valid_utf8("\xF0\x80\x80\xAF"));      // overlong 4-byte
  CHECK(!valid_utf8("\xED\xA0\x80"));          // surrogate U+D800
  CHECK(!valid_utf8("\xED\xBF\xBF"));          // surrogate U+DFFF
  CHECK(!valid_utf8("\xF4\x90\x80\x80"));      // U+110000
  CHECK(!valid_utf8("\xF5\x80\x80\x80"));
  CHECK(!valid_utf8("\xFF"));
  CHECK(!valid_utf8("\xC3"));                  // truncated
  CHECK(!valid_utf8("\xE2\x82"));
  CHECK(!valid_utf8("\xF0\x9F\x9B"));
  CHECK(!valid_utf8("\xC3\x28"));
  // In JSON strings: invalid UTF-8 is a syntax error.
  CHECK_EQ(code_of("\"\xC3\""), kInvalid);
  CHECK_EQ(code_of("\"\xED\xA0\x80\""), kInvalid);
  CHECK_EQ(code_of("\"\xC0\xAF\""), kInvalid);
  // Outside strings any non-ASCII byte is a syntax error.
  CHECK_EQ(code_of("[1,\xC3\xA9]"), kInvalid);
}

TEST(json_sanitize_utf8) {
  CHECK_EQ(sanitize_utf8("ok \xC3\xA9"), std::string("ok \xC3\xA9"));
  CHECK_EQ(sanitize_utf8("a\xFF" "b"), std::string("a\xEF\xBF\xBD" "b"));
  // A truncated 3-byte sequence is one maximal invalid subsequence: one U+FFFD.
  CHECK_EQ(sanitize_utf8("a\xE2\x82" "b"), std::string("a\xEF\xBF\xBD" "b"));
  // Surrogate encoding: byte 0xED then 0xA0 is not valid UTF-8: 0xED 0xA0 0x80 -> three U+FFFD.
  CHECK_EQ(sanitize_utf8("\xED\xA0\x80"), std::string("\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD"));
  CHECK_EQ(sanitize_utf8("\xC3"), std::string("\xEF\xBF\xBD"));
  CHECK(valid_utf8(sanitize_utf8("\x80\x81\xC0\xF5\xF0\x9F\xE0\x80")));
}

TEST(json_serialize_escapes) {
  CHECK_EQ(quote("a\"b\\c"), std::string("\"a\\\"b\\\\c\""));
  CHECK_EQ(quote("\n\r\t\b\f"), std::string("\"\\n\\r\\t\\b\\f\""));
  CHECK_EQ(quote(std::string("\x01\x1f\x7f\0", 4)), std::string("\"\\u0001\\u001f\\u007f\\u0000\""));
  CHECK_EQ(quote("/"), std::string("\"/\""));  // no need to escape '/'
  CHECK_EQ(quote("\xC3\xA9"), std::string("\"\xC3\xA9\""));  // UTF-8 written as is
  CHECK_EQ(quote("bad\xFF"), std::string("\"bad\xEF\xBF\xBD\""));  // invalid -> U+FFFD
  // Every byte value 0..127 round-trips through quote + parse.
  std::string all;
  for (int c = 0; c < 128; ++c) all.push_back(static_cast<char>(c));
  auto r = parse(quote(all));
  REQUIRE_OK(r);
  CHECK(r->as_string() == all);
  // Output never contains a raw newline (SSE data lines rely on this).
  CHECK(quote("line1\nline2\r\n").find('\n') == std::string::npos);
}

TEST(json_arrays_and_objects) {
  auto a = parse("[1, \"two\", [3], {\"four\": 4}, null, true]");
  REQUIRE_OK(a);
  REQUIRE(a->is_array());
  CHECK_EQ(a->size(), 6u);
  CHECK_EQ(a->as_array()[1].as_string(), std::string("two"));
  CHECK(a->as_array()[3].find("four") != nullptr);

  auto o = parse(R"({"b": 1, "a": {"c": [ ]}, "": "empty key"})");
  REQUIRE_OK(o);
  CHECK_EQ(o->size(), 3u);
  CHECK(o->find("a")->find("c")->is_array());
  CHECK_EQ(o->find("")->as_string(), std::string("empty key"));
  CHECK(o->find("missing") == nullptr);
  CHECK(a->find("x") == nullptr);  // not an object
  // Insertion order is kept by the serializer.
  CHECK_EQ(serialize(*o), std::string(R"({"b":1,"a":{"c":[]},"":"empty key"})"));

  CHECK(parses("[]"));
  CHECK(parses("{}"));
  CHECK(parses("[[],[[]],{}]"));
  const char* bad[] = {"[", "]", "[1,]", "[,1]", "[1 2]", "{", "}", "{\"a\"}", "{\"a\":}", "{\"a\":1,}", "{,}",
                       "{a:1}", "{'a':1}", "{\"a\" 1}", "{1:2}", "[1;2]", "{\"a\":1 \"b\":2}", "[\"a\":1]"};
  for (const char* b : bad) {
    if (parses(b)) ts::test::report_failure(__FILE__, __LINE__, std::string("should not parse: ") + b);
  }
}

TEST(json_duplicate_keys) {
  CHECK_EQ(code_of(R"({"a":1,"a":2})"), kInvalid);
  CHECK_EQ(code_of(R"({"x":{"a":1,"b":2,"a":3}})"), kInvalid);
  // Escaped spellings of the same key are the same key.
  CHECK_EQ(code_of(R"({"a":1,"\u0061":2})"), kInvalid);
  // Large objects use the sorted check.
  std::string big = "{";
  for (int i = 0; i < 100; ++i) big += "\"k" + std::to_string(i) + "\":" + std::to_string(i) + ",";
  CHECK(parses(big + "\"end\":0}"));
  CHECK_EQ(code_of(big + "\"k57\":0}"), kInvalid);
  ParseOptions lax;
  lax.reject_duplicate_keys = false;
  auto r = parse(R"({"a":1,"a":2})", lax);
  REQUIRE_OK(r);
  CHECK_EQ(r->size(), 2u);
}

TEST(json_limits) {
  ParseOptions o;
  o.max_depth = 4;
  CHECK(parse("[[[[1]]]]", o).is_ok());
  CHECK_EQ(code_of("[[[[[1]]]]]", o), kExhausted);
  CHECK_EQ(code_of(R"({"a":{"b":{"c":{"d":{"e":1}}}}})", o), kExhausted);
  // Default depth limit protects the stack from deep nesting.
  std::string deep(100000, '[');
  CHECK_EQ(code_of(deep), kExhausted);
  std::string deep_obj;
  for (int i = 0; i < 100000; ++i) deep_obj += "{\"a\":";
  CHECK_EQ(code_of(deep_obj), kExhausted);

  ParseOptions few;
  few.max_values = 3;
  CHECK(parse("[1,2]", few).is_ok());
  CHECK_EQ(code_of("[1,2,3]", few), kExhausted);

  ParseOptions small;
  small.max_bytes = 8;
  CHECK(parse("[1,2,3]", small).is_ok());
  CHECK_EQ(code_of("[1,2,3,4]", small), kExhausted);
}

TEST(json_error_messages_have_offsets) {
  auto r = parse("[1, 2, x]");
  REQUIRE(!r.is_ok());
  CHECK(r.status().message().find("byte 7") != std::string::npos);
}

TEST(json_build_and_serialize) {
  Value v = Value::object();
  v.set("id", "chatcmpl-1");
  v.set("n", 3);
  v.set("big", static_cast<uint64_t>(18446744073709551615ull));
  v.set("neg", static_cast<int64_t>(-5));
  v.set("f", 0.25);
  v.set("t", true);
  v.set("nil", nullptr);
  Value& arr = v.set("list", Value::array());
  arr.push_back(1);
  arr.push_back("x");
  v.set("n", 4);  // replaces in place
  CHECK_EQ(serialize(v),
           std::string(R"({"id":"chatcmpl-1","n":4,"big":18446744073709551615,"neg":-5,"f":0.25,"t":true,"nil":null,"list":[1,"x"]})"));
  Value nul;
  nul.push_back(1);  // null turns into an array
  CHECK(nul.is_array());
  Value nul2;
  nul2.set("k", 1);  // null turns into an object
  CHECK(nul2.is_object());
}

TEST(json_roundtrip_and_equality) {
  const char* docs[] = {
      R"({"model":"m","messages":[{"role":"user","content":"hi \u00e9 \ud83d\udef5"}],"stream":true,"temperature":0.7})",
      R"([0,-1,1.5,1e-7,"",{},[],null,false,{"nested":{"deep":[1,[2,[3]]]}}])",
      R"("just a string")",
      R"(12345678901234567890)",
  };
  for (const char* d : docs) {
    auto a = parse(d);
    REQUIRE_OK(a);
    const std::string once = serialize(*a);
    auto b = parse(once);
    REQUIRE_OK(b);
    CHECK(*a == *b);
    CHECK_EQ(serialize(*b), once);
  }
  CHECK(*parse("[1,2]") != *parse("[2,1]"));
  CHECK(*parse("{\"a\":1}") != *parse("{\"a\":1.0}"));  // integer vs double are different values
  CHECK_EQ(roundtrip(" { \"a\" : [ 1 , 2 ] } "), std::string("{\"a\":[1,2]}"));
}

TEST(json_type_names) {
  CHECK_EQ(std::string(type_name(parse("{}")->type())), std::string("object"));
  CHECK_EQ(std::string(type_name(parse("[]")->type())), std::string("array"));
  CHECK_EQ(std::string(type_name(parse("1")->type())), std::string("number"));
  CHECK_EQ(std::string(type_name(parse("\"\"")->type())), std::string("string"));
  CHECK_EQ(std::string(type_name(parse("true")->type())), std::string("boolean"));
  CHECK_EQ(std::string(type_name(parse("null")->type())), std::string("null"));
}

TEST(json_every_single_byte_input) {
  // No single byte is a crash; only digits are valid documents.
  for (int c = 0; c < 256; ++c) {
    const std::string s(1, static_cast<char>(c));
    const bool ok = parses(s);
    CHECK_EQ(ok, c >= '0' && c <= '9');
  }
}

TEST(json_truncations_never_crash) {
  const std::string doc =
      R"({"a":[1,2.5e3,-0.0,"x\u00e9\ud83d\udef5\n",{"b":null,"c":true,"d":false}],"e":"caf)" "\xC3\xA9" R"("})";
  REQUIRE(parses(doc));
  for (size_t n = 0; n < doc.size(); ++n) {
    // Every proper prefix is invalid (the document only closes at its last byte).
    if (parses(doc.substr(0, n)) && n != 0) {
      // Prefixes that are complete values are allowed only if they are numbers; none here.
      ts::test::report_failure(__FILE__, __LINE__, "prefix parsed: " + doc.substr(0, n));
    }
  }
}
