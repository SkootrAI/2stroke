// The regex pre-split, checked against measured probes.
#include <unicode/uchar.h>

#include "core/test.h"
#include "core/timer.h"
#include "text/pretokenizer.h"
#include "text/utf8.h"

using ts::text::PieceRange;
using ts::text::Pretokenizer;

namespace {

const Pretokenizer& pretok() {
  static std::unique_ptr<Pretokenizer> p = [] {
    auto r = Pretokenizer::create();
    return r.is_ok() ? std::move(r).value() : nullptr;
  }();
  return *p;
}

std::vector<std::string> split(const std::string& text) {
  std::vector<PieceRange> ranges;
  const ts::Status st = pretok().split(text, &ranges);
  std::vector<std::string> out;
  if (!st.is_ok()) {
    out.push_back("ERROR " + st.to_string());
    return out;
  }
  for (const auto& r : ranges) out.push_back(text.substr(r.begin, r.end - r.begin));
  return out;
}

std::string joined(const std::vector<std::string>& pieces) {
  std::string s;
  for (size_t i = 0; i < pieces.size(); ++i) s += (i ? "|" : "") + pieces[i];
  return s;
}

std::string cp(uint32_t c) {
  std::string s;
  ts::text::append_utf8(c, &s);
  return s;
}

}  // namespace

TEST(pretok_compiles) { REQUIRE(Pretokenizer::create().is_ok()); }

TEST(pretok_spec_examples) {
  CHECK_EQ(joined(split(" 12345")), " |123|45");
  CHECK_EQ(joined(split("Hello world")), "Hello| world");
  CHECK_EQ(joined(split("What's")), "What's");  // one piece; BPE gives What + ' + s
  CHECK_EQ(joined(split("it\xE2\x80\x99s")), "it|\xE2\x80\x99s");  // typographic apostrophe: no suffix
  CHECK_EQ(joined(split("I'm fine")), "I'm| fine");
  CHECK_EQ(joined(split("DON'T stop")), "DON'T| stop");
  CHECK_EQ(joined(split("a  b")), "a| | b");
  CHECK_EQ(joined(split("x\n\n  y")), "x|\n\n| | y");  // alternative 5, then 6 leaves the last space
}

// The doubled probe x+c+c+y separates whitespace from the rest.
TEST(pretok_white_space_definition) {
  const uint32_t ws[] = {0x09, 0x0B, 0x0C, 0x20, 0x85, 0xA0, 0x1680, 0x2000, 0x2001, 0x2002, 0x2003, 0x2004,
                         0x2005, 0x2006, 0x2007, 0x2008, 0x2009, 0x200A, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000};
  for (uint32_t c : ws) {
    const auto p = split("x" + cp(c) + cp(c) + "y");
    CHECK_EQ(joined(p), "x|" + cp(c) + "|" + cp(c) + "y");
  }
  const uint32_t not_ws[] = {0x1C, 0x1D, 0x1E, 0x1F, 0x180E, 0x200B, 0xFEFF};
  for (uint32_t c : not_ws) {
    const auto p = split("x" + cp(c) + cp(c) + "y");
    CHECK_EQ(joined(p), "x|" + cp(c) + cp(c) + "|y");
  }
  // NBSP example from the spec.
  CHECK_EQ(joined(split("x\xC2\xA0\xC2\xA0y")), "x|\xC2\xA0|\xC2\xA0y");
}

// Letter, mark and number classes are Unicode 16.0 exactly. Scans every code point
// with three probes and compares with ICU's general category restricted to age <= 16.0.
TEST(pretok_unicode16_full_scan) {
  ts::Timer t;
  long letters = 0, marks = 0, numbers = 0, bad = 0;
  for (uint32_t c = 0; c <= 0x10FFFF; ++c) {
    if (c >= 0xD800 && c <= 0xDFFF) continue;
    const std::string s = cp(c);
    const bool letter_probe = split(" " + s + "a").size() == 1;
    const bool mark_probe = split("a" + s + "b").size() == 1;
    const auto n = split(s + s + s + s);
    const bool number_probe = n.size() == 2 && n[1] == s;
    UVersionInfo age;
    u_charAge(static_cast<UChar32>(c), age);
    const bool assigned16 = age[0] != 0 && (age[0] < 16 || (age[0] == 16 && age[1] == 0));
    const int gc = u_charType(static_cast<UChar32>(c));
    const bool is_l = assigned16 && gc >= U_UPPERCASE_LETTER && gc <= U_OTHER_LETTER;
    const bool is_m = assigned16 && (gc == U_NON_SPACING_MARK || gc == U_ENCLOSING_MARK || gc == U_COMBINING_SPACING_MARK);
    const bool is_n = assigned16 && (gc == U_DECIMAL_DIGIT_NUMBER || gc == U_LETTER_NUMBER || gc == U_OTHER_NUMBER);
    letters += is_l && letter_probe;
    marks += is_m && mark_probe;
    numbers += is_n && number_probe;
    // Nothing else may pass a probe (a letter passes the mark probe too, as it should).
    if ((letter_probe && !is_l && !is_m) || (mark_probe && !is_l && !is_m) || (number_probe && !is_n)) {
      if (++bad <= 5) ts::test::report_failure(__FILE__, __LINE__, "unexpected probe result for U+" + std::to_string(c));
    }
  }
  CHECK_EQ(letters, 141028L);
  CHECK_EQ(marks, 2501L);
  CHECK_EQ(numbers, 1911L);
  CHECK_EQ(bad, 0L);
  std::printf("    full scan: %.1f s\n", t.elapsed_s());
}

// Long runs of one class split without errors and cover every byte.
TEST(pretok_long_runs) {
  const std::string runs[] = {std::string(1 << 20, 'a'), std::string(1 << 20, ' '), std::string(1 << 20, '!'),
                              std::string(1 << 20, '\n'), std::string(1 << 20, '7')};
  for (const std::string& r : runs) {
    std::vector<PieceRange> ranges;
    ts::Timer t;
    REQUIRE_OK(pretok().split(r, &ranges));
    uint32_t pos = 0;
    for (const auto& p : ranges) {
      CHECK_EQ(p.begin, pos);
      pos = p.end;
    }
    CHECK_EQ(pos, static_cast<uint32_t>(r.size()));
    CHECK_LT(t.elapsed_s(), 5.0);
  }
  std::string cjk;
  for (int i = 0; i < (1 << 18); ++i) cjk += "\xE4\xBD\xA0";
  std::vector<PieceRange> ranges;
  REQUIRE_OK(pretok().split(cjk, &ranges));
  CHECK_EQ(ranges.size(), 1u);
  // Invalid UTF-8 input: no crash, every byte covered.
  const std::string junk = "ab\xFF\xC3 cd\xE4\xBD";
  ranges.clear();
  REQUIRE_OK(pretok().split(junk, &ranges));
  REQUIRE(!ranges.empty());
  CHECK_EQ(ranges.front().begin, 0u);
  CHECK_EQ(ranges.back().end, static_cast<uint32_t>(junk.size()));
}
