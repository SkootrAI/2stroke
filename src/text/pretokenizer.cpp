#include "text/pretokenizer.h"

#include <unicode/uregex.h>
#include <unicode/utext.h>

namespace ts {
namespace text {

const char kSpecSplitPattern[] =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    "|\\p{N}{1,3}"
    "| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*"
    "|\\s*[\\r\\n]+"
    "|\\s+(?!\\S)"
    "|\\s+";

// Building blocks. "&&" is ICU's set intersection; \p{Age=16.0} is every code point assigned in
// Unicode 16.0 or earlier.
#define TS_AGE "[\\p{Age=16.0}]"
#define TS_LN "[[\\p{L}\\p{N}]&&" TS_AGE "]"
#define TS_UPPERISH "[[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]&&" TS_AGE "]"
#define TS_LOWERISH "[[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]&&" TS_AGE "]"
#define TS_NUM "[\\p{N}&&" TS_AGE "]"
#define TS_WS "\\p{White_Space}"
#define TS_NOT_WS "\\P{White_Space}"
#define TS_SUFFIX "(?i:'s|'t|'re|'ve|'m|'ll|'d)?"

const char kIcuSplitPattern[] =
    "[^\\r\\n" TS_LN "]?" TS_UPPERISH "*" TS_LOWERISH "+" TS_SUFFIX
    "|[^\\r\\n" TS_LN "]?" TS_UPPERISH "+" TS_LOWERISH "*" TS_SUFFIX
    "|" TS_NUM "{1,3}"
    "| ?[^" TS_WS TS_LN "]+[\\r\\n/]*"
    "|" TS_WS "*[\\r\\n]+"
    "|" TS_WS "+(?!" TS_NOT_WS ")"
    "|" TS_WS "+";

const char kQwen3SplitPattern[] =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    "|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+"
    "|\\p{N}"
    "| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*"
    "|\\s*[\\r\\n]+"
    "|\\s+(?!\\S)"
    "|\\s+";

const char kQwen35SplitPattern[] =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+"
    "|\\p{N}"
    "| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*"
    "|\\s*[\\r\\n]+"
    "|\\s+(?!\\S)"
    "|\\s+";

#define TS_LETTER "[\\p{L}&&" TS_AGE "]"
#define TS_LETTER_M "[[\\p{L}\\p{M}]&&" TS_AGE "]"
#define TS_LMN "[[\\p{L}\\p{M}\\p{N}]&&" TS_AGE "]"

// The first alternative has its apostrophe in front, so that it fails on the first character.
// A run of ASCII digits is matched in one step and cut into single digits by split().
const char kIcuQwen3SplitPattern[] =
    "'(?i:s|t|re|ve|m|ll|d)"
    "|[^\\r\\n" TS_LN "]?" TS_LETTER "+"
    "|[0-9]+|" TS_NUM
    "| ?[^" TS_WS TS_LN "]+[\\r\\n]*"
    "|" TS_WS "*[\\r\\n]+"
    "|" TS_WS "+(?!" TS_NOT_WS ")"
    "|" TS_WS "+";

const char kIcuQwen35SplitPattern[] =
    "'(?i:s|t|re|ve|m|ll|d)"
    "|[^\\r\\n" TS_LN "]?" TS_LETTER_M "+"
    "|[0-9]+|" TS_NUM
    "| ?[^" TS_WS TS_LMN "]+[\\r\\n]*"
    "|" TS_WS "*[\\r\\n]+"
    "|" TS_WS "+(?!" TS_NOT_WS ")"
    "|" TS_WS "+";

#undef TS_LMN
#undef TS_LETTER_M
#undef TS_LETTER
#undef TS_AGE
#undef TS_LN
#undef TS_UPPERISH
#undef TS_LOWERISH
#undef TS_NUM
#undef TS_WS
#undef TS_NOT_WS
#undef TS_SUFFIX

Result<std::unique_ptr<Pretokenizer>> Pretokenizer::create(SplitKind kind) {
  std::unique_ptr<Pretokenizer> p(new Pretokenizer());
  p->split_digits_ = kind == SplitKind::kQwen3 || kind == SplitKind::kQwen35;
  UErrorCode status = U_ZERO_ERROR;
  UParseError perr{};
  const char* pat = kind == SplitKind::kQwen3    ? kIcuQwen3SplitPattern
                    : kind == SplitKind::kQwen35 ? kIcuQwen35SplitPattern
                                                 : kIcuSplitPattern;
  p->prototype_ = uregex_openC(pat, 0, &perr, &status);
  if (U_FAILURE(status))
    return internal_error("pre-tokenizer regex does not compile (%s at offset %d)", u_errorName(status), perr.offset);
  // Heap-backed backtracking stack without a limit: a long run of one character class (a
  // megabyte of spaces) must not fail half way.
  uregex_setStackLimit(p->prototype_, 0, &status);
  if (U_FAILURE(status)) return internal_error("uregex_setStackLimit: %s", u_errorName(status));
  return p;
}

Pretokenizer::~Pretokenizer() {
  for (URegularExpression* re : free_) uregex_close(re);
  if (prototype_) uregex_close(prototype_);
}

URegularExpression* Pretokenizer::acquire() const {
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (!free_.empty()) {
      URegularExpression* re = free_.back();
      free_.pop_back();
      return re;
    }
  }
  UErrorCode status = U_ZERO_ERROR;
  URegularExpression* re = uregex_clone(prototype_, &status);  // clones are independent matchers
  if (U_FAILURE(status)) return nullptr;
  uregex_setStackLimit(re, 0, &status);
  return re;
}

void Pretokenizer::release(URegularExpression* re) const {
  std::lock_guard<std::mutex> lock(mu_);
  free_.push_back(re);
}

Status Pretokenizer::split(std::string_view text, std::vector<PieceRange>* pieces) const {
  if (text.empty()) return Status::ok();
  if (text.size() > UINT32_MAX) return invalid_argument("text too long for the pre-tokenizer (%zu bytes)", text.size());
  URegularExpression* re = acquire();
  if (!re) return internal_error("cannot clone the pre-tokenizer regex");
  UErrorCode status = U_ZERO_ERROR;
  // A UTF-8 UText: native indexes are byte offsets into `text`, so no conversion or offset map.
  UText* ut = utext_openUTF8(nullptr, text.data(), static_cast<int64_t>(text.size()), &status);
  uregex_setUText(re, ut, &status);
  uint32_t last = 0;
  while (U_SUCCESS(status) && uregex_findNext(re, &status)) {
    const auto b = static_cast<uint32_t>(uregex_start64(re, 0, &status));
    const auto e = static_cast<uint32_t>(uregex_end64(re, 0, &status));
    if (U_FAILURE(status)) break;
    if (b > last) pieces->push_back({last, b});  // unmatched gap ("Isolated" keeps it)
    if (split_digits_ && text[b] >= '0' && text[b] <= '9') {
      for (uint32_t d = b; d < e; ++d) pieces->push_back({d, d + 1});  // no other alternative starts with a digit
    } else if (e > b) {
      pieces->push_back({b, e});
    }
    last = e;
  }
  // Detach the text before the UText is closed, so the pooled matcher holds no dangling pointer.
  UErrorCode ignore = U_ZERO_ERROR;
  uregex_setText(re, u"", 0, &ignore);
  utext_close(ut);
  release(re);
  if (U_FAILURE(status)) return internal_error("pre-tokenizer regex failed: %s", u_errorName(status));
  if (last < text.size()) pieces->push_back({last, static_cast<uint32_t>(text.size())});
  return Status::ok();
}

}  // namespace text
}  // namespace ts
