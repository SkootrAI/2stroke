// Pattern -> DFA compilation (src/constrain/regex.cpp), checked by running the DFA on strings.
#include <string>
#include <vector>

#include "constrain/internal.h"
#include "core/test.h"

using namespace ts::constrain::detail;

namespace {

// Full match of the DFA (anchoring is part of the compiled pattern).
bool run(const Dfa& d, const std::string& s) {
  int32_t st = d.start;
  for (char c : s) {
    st = d.next[static_cast<size_t>(st) * 256 + static_cast<uint8_t>(c)];
    if (st < 0) return false;
  }
  return d.accept[static_cast<size_t>(st)] != 0;
}

struct Case {
  const char* pattern;
  std::vector<std::string> yes, no;
};

void check_cases(const std::vector<Case>& cases) {
  for (const Case& c : cases) {
    Grammar g;
    auto r = compile_regex(c.pattern, &g, "#/pattern");
    if (!r.is_ok()) {
      ts::test::report_failure(__FILE__, __LINE__, std::string("pattern ") + c.pattern + ": " + r.status().message());
      continue;
    }
    const Dfa& d = g.dfas[static_cast<size_t>(r.value())];
    for (const std::string& s : c.yes)
      if (!run(d, s)) ts::test::report_failure(__FILE__, __LINE__, std::string(c.pattern) + " should match '" + s + "'");
    for (const std::string& s : c.no)
      if (run(d, s)) ts::test::report_failure(__FILE__, __LINE__, std::string(c.pattern) + " should not match '" + s + "'");
    // Every live state can reach acceptance (pruning), and dist is consistent.
    for (int s = 0; s < d.states(); ++s) CHECK(d.dist[static_cast<size_t>(s)] < kInf);
  }
}

}  // namespace

TEST(constrain_regex_basics) {
  check_cases({
      {"^abc$", {"abc"}, {"", "ab", "abcd", "xabc"}},
      {"abc", {"abc", "xxabcyy", "abcabc"}, {"ab", "acb"}},
      {"^ab", {"ab", "abzzz"}, {"xab"}},
      {"c$", {"c", "abc"}, {"ca"}},
      {"^[a-z]+\\d{2,3}$", {"ab12", "z999"}, {"ab1", "ab1234", "12", "AB12"}},
      {"^(foo|bar)?baz$", {"baz", "foobaz", "barbaz"}, {"fobaz", "foobarbaz"}},
      {"^.{2}$", {"ab", "\xC3\xA9" "1", "\xE6\x97\xA5\xE6\x9C\xAC"}, {"a", "abc", "\xC3\xA9"}},
      {"^[^@]+@x$", {"a@x", "\xC3\xA9@x"}, {"@x", "\"@x", "a\\@x", "a@@x"}},
      {"^\\u00e9\\x41$", {"\xC3\xA9" "A"}, {"eA"}},
      {"^a*?b+?$", {"b", "aab", "abbb"}, {"", "a", "ba"}},
      {"^[\\w-]+$", {"a_b-9"}, {"a b", ""}},
      {"^[\\s\\S]$", {" ", "x", "\xE2\x80\xA8"}, {"\t", ""}},  // \t cannot be written raw in a JSON string
      {"^(?:ab){2}(?<n>c)$", {"ababc"}, {"abc"}},
      {"^[a\\-z]$", {"a", "-", "z"}, {"b"}},
      {"^\\.\\*\\+$", {".*+"}, {"a*+"}},
      {"^[0-9]{3}-[0-9]{4}$", {"555-1234"}, {"5551234"}},
      {"^\\d{1,3}(,\\d{3})*$", {"1", "1,000", "12,345,678"}, {"1,00", ",000"}},
      {"^\\D\\W\\S$", {"a!b"}, {"1!b", "a_b", "a! "}},
      {"^[\xF0\x9F\x98\x80-\xF0\x9F\x98\x8F]$", {"\xF0\x9F\x98\x80", "\xF0\x9F\x98\x85"}, {"\xF0\x9F\x98\x90"}},
  });
}

TEST(constrain_regex_formats) {
  struct F {
    const char* name;
    std::vector<std::string> yes, no;
  };
  const std::vector<F> fs = {
      {"date", {"2024-02-29", "1999-12-31"}, {"2024-13-01", "2024-1-01", "24-01-01", "2024-01-32"}},
      {"time", {"12:34:56Z", "23:59:59.123+02:00", "00:00:00-11:30"}, {"24:00:00Z", "12:34:56", "12:60:00Z"}},
      {"date-time", {"2024-01-01T00:00:00Z", "2024-01-01T12:00:00.5+01:00"}, {"2024-01-01 00:00:00Z"}},
      {"uuid", {"550e8400-e29b-41d4-a716-446655440000"}, {"550e8400e29b41d4a716446655440000", "zzze8400-e29b-41d4-a716-446655440000"}},
      {"email", {"a.b+c@example.com", "x@y.io"}, {"@example.com", "a@b", "a@b.c"}},
      {"ipv4", {"10.0.0.1", "255.255.255.255", "0.0.0.0"}, {"256.1.1.1", "1.2.3", "01.2.3.4"}},
      {"hostname", {"example.com", "a-b.c", "localhost"}, {"-a.com", "a..b", "a-.b"}},
      {"uri", {"https://example.com/x?y=1", "mailto:a@b"}, {"example.com", "http:// x"}},
  };
  for (const F& f : fs) {
    const char* p = format_pattern(f.name);
    REQUIRE(p != nullptr);
    check_cases({{p, f.yes, f.no}});
  }
  CHECK(format_pattern("ipv6") == nullptr);
  CHECK(format_pattern("") == nullptr);
}

TEST(constrain_regex_rejects) {
  const std::vector<std::pair<const char*, const char*>> bad = {
      {"(?=a)", "lookaround"}, {"(?!a)", "lookaround"}, {"(?<=a)b", "lookaround"}, {"(a)\\1", "backreference"},
      {"\\bx", "word boundary"}, {"\\p{L}", "Unicode properties"}, {"a^b", "anchor"}, {"^a|b$", "top-level"},
      {"a{2,1}", "m < n"}, {"[z-a]", "out of order"}, {"(", "unterminated"}, {"a)", "unbalanced"},
      {"*a", "nothing to repeat"}, {"a**", "quantifier on a quantifier"}, {"[abc", "unterminated"},
      {"a{1001}", "repeat count"}, {"\\q", "escape"}, {"^\"$", "no string"}, {"^\\n$", "no string"},
      {"^(a|b)*a(a|b){16}$", "too complex"},
  };
  for (const auto& b : bad) {
    Grammar g;
    auto r = compile_regex(b.first, &g, "#/pattern");
    if (r.is_ok()) {
      ts::test::report_failure(__FILE__, __LINE__, std::string("pattern should be rejected: ") + b.first);
      continue;
    }
    if (r.status().message().find(b.second) == std::string::npos)
      ts::test::report_failure(__FILE__, __LINE__,
                               std::string("pattern ") + b.first + ": message lacks '" + b.second + "': " + r.status().message());
  }
}

// Deeply nested groups are rejected, not parsed recursively until the stack overflows (a pattern
// is a JSON string, so the JSON nesting limit does not bound it).
TEST(constrain_regex_group_depth_limit) {
  std::string ok = std::string(64, '(') + "a" + std::string(64, ')');
  Grammar g1;
  CHECK(compile_regex(ok, &g1, "#/pattern").is_ok());
  for (size_t n : {65u, 100000u}) {
    const std::string deep = std::string(n, '(') + "a" + std::string(n, ')');
    Grammar g;
    auto r = compile_regex(deep, &g, "#/pattern");
    CHECK(!r.is_ok());
    if (!r.is_ok()) CHECK(r.status().message().find("nested deeper") != std::string::npos);
  }
}
