// A slow encoder for Qwen3 written from the tokenizer rules only,
// for differential tests: a hand-written split matcher and a naive merge loop, with nothing shared
// with src/text but the token bytes. The Rules switches are the candidates of an open question, so
// a test can ask whether a text tells two of them apart.
#pragma once

#include <unicode/uchar.h>
#include <unicode/unorm2.h>
#include <unicode/uset.h>
#include <unicode/ustring.h>

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "text/template_json.h"
#include "text/tokenizer.h"
#include "text/utf8.h"

namespace ts {
namespace text {
namespace testing {

struct Rules {
  int age_major = 16, age_minor = 0;  // letters and numbers up to this Unicode version
  const char* nfc_age = "15.1";   // NFC knows characters up to this Unicode version
  // \s: the White_Space property (default), or one of the other usual definitions
  enum Space { kWhiteSpace, kAscii, kNoNel, kWithSeparators } space = kWhiteSpace;
  uint32_t space_flip = 0;       // this one code point has the other \s value
  bool fold_long_s = true;       // U+017F matches s after an apostrophe
  enum Norm { kNfc, kNone, kNfd, kNfkc } norm = kNfc;
  bool added_after_norm = false; // match added tokens in the normalized text
  bool match_added = true;
  bool whole_piece_first = false;
  bool nd_only = false;          // \p{N} read as Nd
  bool marks_are_letters = false;
  bool last_on_ties = false;     // equal ranks: rightmost pair first
};

class RefEncoder {
 public:
  RefEncoder(const Tokenizer& t, const tjson::Value& json) : t_(t) {
    const auto base = static_cast<TokenId>(json.find("model")->find("vocab")->object.size());
    for (TokenId id = 0; id < base; ++id) by_bytes_.emplace(std::string(t.token_bytes(id)), id);
    std::unordered_map<std::string, TokenId> by_symbol;
    for (const auto& kv : json.find("model")->find("vocab")->object)
      by_symbol.emplace(kv.first, static_cast<TokenId>(std::stol(kv.second.str)));
    const auto& merges = json.find("model")->find("merges")->array;
    for (size_t r = 0; r < merges.size(); ++r)
      rank_.emplace(key(by_symbol.at(merges[r].array[0].str), by_symbol.at(merges[r].array[1].str)), r);
    for (const auto& a : json.find("added_tokens")->array)
      added_.emplace_back(a.find("content")->str, static_cast<TokenId>(std::stol(a.find("id")->str)));
  }

  std::vector<TokenId> encode(const std::string& text, const Rules& r) const {
    std::vector<TokenId> out;
    const std::string whole = r.added_after_norm ? normalize(text, r) : text;
    size_t start = 0;
    for (size_t i = 0; i <= whole.size(); ++i) {
      const std::pair<std::string, TokenId>* hit = nullptr;
      if (r.match_added)
        for (const auto& a : added_)
          if (whole.compare(i, a.first.size(), a.first) == 0) hit = &a;
      if (!hit && i < whole.size()) continue;
      const std::string run = whole.substr(start, i - start);
      for (const std::string& p : split(r.added_after_norm ? run : normalize(run, r), r)) merge(p, r, &out);
      if (!hit) break;
      out.push_back(hit->second);
      start = i + hit->first.size();
      i = start - 1;
    }
    return out;
  }

  static std::vector<std::string> split(const std::string& s, const Rules& r) {
    std::vector<uint32_t> c;
    std::vector<size_t> at;
    for (size_t i = 0; i < s.size();) {
      const auto b = static_cast<uint8_t>(s[i]);
      const size_t n = b < 0x80 ? 1 : b < 0xE0 ? 2 : b < 0xF0 ? 3 : 4;
      uint32_t x = n == 1 ? b : b & (0xFFu >> (n + 1));
      for (size_t k = 1; k < n; ++k) x = x << 6 | (static_cast<uint8_t>(s[i + k]) & 0x3F);
      at.push_back(i);
      c.push_back(x);
      i += n;
    }
    at.push_back(s.size());
    const size_t n = c.size();
    const auto L = [&](size_t i) { return i < n && letter(c[i], r); };
    const auto N = [&](size_t i) { return i < n && number(c[i], r); };
    const auto W = [&](size_t i) { return i < n && space(c[i], r); };
    const auto nl = [&](size_t i) { return i < n && (c[i] == '\r' || c[i] == '\n'); };
    const auto is = [&](size_t i, char x) {
      if (i >= n) return false;
      return c[i] == static_cast<uint32_t>(x) || c[i] == static_cast<uint32_t>(x - 32) ||
             (x == 's' && r.fold_long_s && c[i] == 0x17F);
    };
    std::vector<std::string> out;
    for (size_t i = 0; i < n;) {
      size_t e = 0;
      if (c[i] == '\'') {  // alternative 1
        if (is(i + 1, 's') || is(i + 1, 't')) e = i + 2;
        else if ((is(i + 1, 'r') || is(i + 1, 'v')) && is(i + 2, 'e')) e = i + 3;
        else if (is(i + 1, 'm')) e = i + 2;
        else if (is(i + 1, 'l') && is(i + 2, 'l')) e = i + 3;
        else if (is(i + 1, 'd')) e = i + 2;
      }
      if (!e) {  // alternative 2
        size_t k = !nl(i) && !L(i) && !N(i) ? i + 1 : i;
        if (L(k)) {
          while (L(k)) ++k;
          e = k;
        }
      }
      if (!e && N(i)) e = i + 1;  // alternative 3
      const auto other = [&](size_t k) { return k < n && !W(k) && !L(k) && !N(k); };
      if (!e) {  // alternative 4
        size_t k = c[i] == ' ' ? i + 1 : i;
        if (!other(k)) k = i;
        if (other(k)) {
          while (other(k)) ++k;
          while (nl(k)) ++k;
          e = k;
        }
      }
      if (!e) {
        size_t k = i, last = 0;
        for (; W(k) || nl(k); ++k)
          if (nl(k)) last = k + 1;
        if (last) e = last;                  // alternative 5
        else if (k == n) e = k;              // alternative 6, run at the end
        else e = k - 1 > i ? k - 1 : k;      // alternative 6, else 7
      }
      out.push_back(s.substr(at[i], at[e] - at[i]));
      i = e;
    }
    return out;
  }

  static bool assigned(uint32_t x, int major, int minor) {
    UVersionInfo age;
    u_charAge(static_cast<UChar32>(x), age);
    return age[0] != 0 && (age[0] < major || (age[0] == major && age[1] <= minor));
  }

  static std::string normalize(const std::string& s, const Rules& r) {
    if (r.norm == Rules::kNone) return s;
    UErrorCode st = U_ZERO_ERROR;
    const UNormalizer2* n = r.norm == Rules::kNfc   ? unorm2_getNFCInstance(&st)
                            : r.norm == Rules::kNfd ? unorm2_getNFDInstance(&st)
                                                    : unorm2_getNFKCInstance(&st);
    if (r.norm == Rules::kNfc) n = filtered(n, r.nfc_age);
    std::vector<UChar> u(s.size() + 1), v(s.size() * 18 + 8);
    int32_t un = 0, vn = 0;
    u_strFromUTF8(u.data(), static_cast<int32_t>(u.size()), &un, s.data(), static_cast<int32_t>(s.size()), &st);
    vn = unorm2_normalize(n, u.data(), un, v.data(), static_cast<int32_t>(v.size()), &st);
    std::string out(static_cast<size_t>(vn) * 3 + 1, '\0');
    int32_t on = 0;
    u_strToUTF8(&out[0], static_cast<int32_t>(out.size()), &on, v.data(), vn, &st);
    out.resize(static_cast<size_t>(on));
    return U_FAILURE(st) ? std::string("normalization failed") : out;
  }

  static bool letter(uint32_t x, const Rules& r) {
    if (!assigned(x, r.age_major, r.age_minor)) return false;
    const int g = u_charType(static_cast<UChar32>(x));
    return (g >= U_UPPERCASE_LETTER && g <= U_OTHER_LETTER) ||
           (r.marks_are_letters && g >= U_NON_SPACING_MARK && g <= U_COMBINING_SPACING_MARK);
  }
  static bool number(uint32_t x, const Rules& r) {
    if (!assigned(x, r.age_major, r.age_minor)) return false;
    const int g = u_charType(static_cast<UChar32>(x));
    return g == U_DECIMAL_DIGIT_NUMBER || (!r.nd_only && (g == U_LETTER_NUMBER || g == U_OTHER_NUMBER));
  }
  static bool space(uint32_t x, const Rules& r) {
    bool w = false;
    switch (r.space) {
      case Rules::kWhiteSpace: w = u_isUWhiteSpace(static_cast<UChar32>(x)); break;
      case Rules::kAscii: w = x == ' ' || (x >= 9 && x <= 13); break;
      case Rules::kNoNel: w = u_isUWhiteSpace(static_cast<UChar32>(x)) && x != 0x85; break;
      case Rules::kWithSeparators: w = u_isUWhiteSpace(static_cast<UChar32>(x)) || (x >= 0x1C && x <= 0x1F); break;
    }
    return w != (r.space_flip != 0 && x == r.space_flip);
  }

 private:
  // ICU's own version filter: characters outside the set are copied and nothing crosses them.
  static const UNormalizer2* filtered(const UNormalizer2* nfc, const char* age) {
    // Never freed, and reachable to the end; tests use it from one thread.
    static auto& made = *new std::unordered_map<std::string, const UNormalizer2*>;
    const UNormalizer2*& n = made[age];
    if (!n) {
      UErrorCode st = U_ZERO_ERROR;
      const std::string text = std::string("[\\p{Age=") + age + "}]";
      std::vector<UChar> pattern(text.begin(), text.end());
      USet* set = uset_openPattern(pattern.data(), static_cast<int32_t>(pattern.size()), &st);
      uset_freeze(set);
      n = unorm2_openFiltered(nfc, set, &st);  // both live as long as the process
    }
    return n;
  }
  static uint64_t key(TokenId l, TokenId r) { return static_cast<uint64_t>(l) << 32 | static_cast<uint32_t>(r); }

  void merge(const std::string& piece, const Rules& r, std::vector<TokenId>* out) const {
    if (r.whole_piece_first) {
      const auto it = by_bytes_.find(piece);
      if (it != by_bytes_.end()) {
        out->push_back(it->second);
        return;
      }
    }
    std::vector<TokenId> ids;
    for (char ch : piece) ids.push_back(by_bytes_.at(std::string(1, ch)));
    while (true) {
      size_t best = SIZE_MAX, best_rank = SIZE_MAX;
      for (size_t i = 0; i + 1 < ids.size(); ++i) {
        const auto it = rank_.find(key(ids[i], ids[i + 1]));
        if (it == rank_.end()) continue;
        if (it->second < best_rank || (r.last_on_ties && it->second == best_rank)) {
          best_rank = it->second;
          best = i;
        }
      }
      if (best == SIZE_MAX) break;
      ids[best] = by_bytes_.at(std::string(t_.token_bytes(ids[best])) + std::string(t_.token_bytes(ids[best + 1])));
      ids.erase(ids.begin() + static_cast<std::ptrdiff_t>(best) + 1);
    }
    out->insert(out->end(), ids.begin(), ids.end());
  }

  const Tokenizer& t_;
  std::unordered_map<std::string, TokenId> by_bytes_;
  std::unordered_map<uint64_t, size_t> rank_;
  std::vector<std::pair<std::string, TokenId>> added_;
};

}  // namespace testing
}  // namespace text
}  // namespace ts
