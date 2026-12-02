// The template JSON writer.
#include <cmath>
#include <limits>

#include "core/test.h"
#include "text/template_json.h"

namespace tj = ts::text::tjson;

namespace {

std::string roundtrip(const std::string& in, tj::SortKeys sort = tj::SortKeys::kNone) {
  auto v = tj::parse(in);
  if (!v.is_ok()) return "ERROR: " + v.status().to_string();
  return tj::write(*v, sort);
}

}  // namespace

TEST(tjson_python_float_repr) {
  CHECK_EQ(tj::python_float_repr(0.1), "0.1");
  CHECK_EQ(tj::python_float_repr(1.0), "1.0");
  CHECK_EQ(tj::python_float_repr(-0.0), "-0.0");
  CHECK_EQ(tj::python_float_repr(1e-05), "1e-05");
  CHECK_EQ(tj::python_float_repr(1e20), "1e+20");
  CHECK_EQ(tj::python_float_repr(1.5e300), "1.5e+300");
  CHECK_EQ(tj::python_float_repr(0.0001), "0.0001");
  CHECK_EQ(tj::python_float_repr(0.35), "0.35");
  CHECK_EQ(tj::python_float_repr(0.1 + 0.2), "0.30000000000000004");
  CHECK_EQ(tj::python_float_repr(1e16), "1e+16");
  CHECK_EQ(tj::python_float_repr(1e15), "1000000000000000.0");
  CHECK_EQ(tj::python_float_repr(123456.789), "123456.789");
  CHECK_EQ(tj::python_float_repr(-2.5e-7), "-2.5e-07");
  CHECK_EQ(tj::python_float_repr(1.7976931348623157e308), "1.7976931348623157e+308");
  CHECK_EQ(tj::python_float_repr(5e-324), "5e-324");
  CHECK_EQ(tj::python_float_repr(std::nan("")), "NaN");
  CHECK_EQ(tj::python_float_repr(HUGE_VAL), "Infinity");
  CHECK_EQ(tj::python_float_repr(-HUGE_VAL), "-Infinity");
}

TEST(tjson_numbers_keep_kind) {
  CHECK_EQ(roundtrip("[1, -0, 12345678901234567890123, 1.0, 1e5, 2.50, -0.0, 1E400, -1e400]"),
           "[1,0,12345678901234567890123,1.0,100000.0,2.5,-0.0,Infinity,-Infinity]");
  CHECK_EQ(roundtrip("[NaN, Infinity, -Infinity]"), "[NaN,Infinity,-Infinity]");
}

TEST(tjson_string_escapes) {
  // Raw non-ASCII (incl. U+2028/2029), no HTML escaping, '/' and U+007F raw, \u00xx lowercase.
  std::string s;
  tj::write_string("Z\xC3\xBCrich \xE6\x9D\xB1\xE4\xBA\xAC \xF0\x9F\x98\x80 <b>&</b> ' / \x7F \xE2\x80\xA8", &s);
  CHECK_EQ(s, "\"Z\xC3\xBCrich \xE6\x9D\xB1\xE4\xBA\xAC \xF0\x9F\x98\x80 <b>&</b> ' / \x7F \xE2\x80\xA8\"");
  s.clear();
  tj::write_string(std::string("\"\\\n\r\t\b\f\x01\x1f\0", 10), &s);
  CHECK_EQ(s, "\"\\\"\\\\\\n\\r\\t\\b\\f\\u0001\\u001f\\u0000\"");
  // \u escapes in the input decode to UTF-8 and are written raw.
  CHECK_EQ(roundtrip("\"\\u00e9\\ud83d\\ude00\\u2028\""), "\"\xC3\xA9\xF0\x9F\x98\x80\xE2\x80\xA8\"");
  CHECK_EQ(roundtrip("\"\\ud800x\""), "\"\xEF\xBF\xBDx\"");  // lone surrogate -> U+FFFD
}

TEST(tjson_sorting) {
  const std::string in = "{\"z\":{\"b\":1,\"a\":2},\"a\":[{\"y\":1,\"x\":2}]}";
  CHECK_EQ(roundtrip(in, tj::SortKeys::kNone), "{\"z\":{\"b\":1,\"a\":2},\"a\":[{\"y\":1,\"x\":2}]}");
  // Only top-level keys sorted for tool-call args.
  CHECK_EQ(roundtrip(in, tj::SortKeys::kTopLevel), "{\"a\":[{\"y\":1,\"x\":2}],\"z\":{\"b\":1,\"a\":2}}");
  CHECK_EQ(roundtrip(in, tj::SortKeys::kRecursive), "{\"a\":[{\"x\":2,\"y\":1}],\"z\":{\"a\":2,\"b\":1}}");
  // Code-point order: uppercase before lowercase, ASCII before non-ASCII.
  CHECK_EQ(roundtrip("{\"\xC3\xA9\":1,\"b\":2,\"B\":3,\"a\":4}", tj::SortKeys::kTopLevel),
           "{\"B\":3,\"a\":4,\"b\":2,\"\xC3\xA9\":1}");
  CHECK_EQ(roundtrip("{\"type\":\"number\",\"default\":0.5}", tj::SortKeys::kRecursive),
           "{\"default\":0.5,\"type\":\"number\"}");
}

TEST(tjson_duplicate_keys_keep_first_position_last_value) {
  CHECK_EQ(roundtrip("{\"a\":1,\"b\":2,\"a\":3}"), "{\"a\":3,\"b\":2}");
  // Also in a large object (indexed path).
  std::string in = "{";
  for (int i = 0; i < 100; ++i) in += "\"k" + std::to_string(i) + "\":" + std::to_string(i) + ",";
  in += "\"k5\":\"x\"}";
  auto v = tj::parse(in);
  REQUIRE(v.is_ok());
  CHECK_EQ(v->object.size(), 100u);
  CHECK_EQ(v->object[5].second.str, "x");
}

TEST(tjson_truthiness_and_errors) {
  for (const char* falsy : {"null", "false", "0", "0.0", "\"\"", "[]", "{}", "-0"}) {
    auto v = tj::parse(falsy);
    REQUIRE(v.is_ok());
    CHECK(!v->truthy());
  }
  for (const char* truthy : {"true", "1", "0.5", "\"x\"", "[0]", "{\"a\":0}", "NaN"}) {
    auto v = tj::parse(truthy);
    REQUIRE(v.is_ok());
    CHECK(v->truthy());
  }
  for (const char* bad : {"", "{", "[1,]", "{\"a\" 1}", "01", "1.", "\"a\nb\"", "tru", "[1] x", "\"\\x\""}) {
    CHECK(!tj::parse(bad).is_ok());
  }
  std::string deep(1000, '[');
  CHECK(!tj::parse(deep).is_ok());
}
