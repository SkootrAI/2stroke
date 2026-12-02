#include "text/utf8.h"

namespace ts {
namespace text {
namespace {

constexpr char kReplacement[] = "\xEF\xBF\xBD";  // U+FFFD

// For a lead byte: the number of continuation bytes, and the allowed range of the first one.
// Returns false for bytes that cannot start a sequence (0x80-0xC1, 0xF5-0xFF).
bool lead_info(uint8_t b, int* need, uint8_t* lo, uint8_t* hi) {
  *lo = 0x80;
  *hi = 0xBF;
  if (b >= 0xC2 && b <= 0xDF) {
    *need = 1;
  } else if (b >= 0xE0 && b <= 0xEF) {
    *need = 2;
    if (b == 0xE0) *lo = 0xA0;  // no overlongs
    if (b == 0xED) *hi = 0x9F;  // no surrogates
  } else if (b >= 0xF0 && b <= 0xF4) {
    *need = 3;
    if (b == 0xF0) *lo = 0x90;  // no overlongs
    if (b == 0xF4) *hi = 0x8F;  // nothing above U+10FFFF
  } else {
    return false;
  }
  return true;
}

}  // namespace

size_t decode_utf8_lossy(std::string_view in, bool final, std::string* out) {
  const auto* p = reinterpret_cast<const uint8_t*>(in.data());
  const size_t n = in.size();
  size_t i = 0;
  while (i < n) {
    // ASCII run.
    size_t j = i;
    while (j < n && p[j] < 0x80) ++j;
    if (j > i) {
      out->append(in.data() + i, j - i);
      i = j;
      if (i == n) break;
    }
    int need = 0;
    uint8_t lo = 0, hi = 0;
    if (!lead_info(p[i], &need, &lo, &hi)) {
      out->append(kReplacement);
      ++i;
      continue;
    }
    size_t k = i + 1;
    bool bad = false;
    for (int c = 0; c < need; ++c, ++k) {
      if (k >= n) {
        // A valid prefix that the input ends in the middle of.
        if (!final) return i;
        out->append(kReplacement);
        return n;
      }
      const uint8_t lo_c = c == 0 ? lo : 0x80;
      const uint8_t hi_c = c == 0 ? hi : 0xBF;
      if (p[k] < lo_c || p[k] > hi_c) {
        bad = true;
        break;
      }
    }
    if (bad) {
      // Bytes i..k-1 are one maximal ill-formed subsequence; byte k starts over.
      out->append(kReplacement);
      i = k;
    } else {
      out->append(in.data() + i, k - i);
      i = k;
    }
  }
  return n;
}

bool is_valid_utf8(std::string_view in) {
  const auto* p = reinterpret_cast<const uint8_t*>(in.data());
  const size_t n = in.size();
  size_t i = 0;
  while (i < n) {
    if (p[i] < 0x80) {
      ++i;
      continue;
    }
    int need = 0;
    uint8_t lo = 0, hi = 0;
    if (!lead_info(p[i], &need, &lo, &hi)) return false;
    if (n - i - 1 < static_cast<size_t>(need)) return false;
    for (int c = 0; c < need; ++c) {
      const uint8_t b = p[i + 1 + c];
      if (b < (c == 0 ? lo : 0x80) || b > (c == 0 ? hi : 0xBF)) return false;
    }
    i += 1 + need;
  }
  return true;
}

void append_utf8(uint32_t cp, std::string* out) {
  if ((cp >= 0xD800 && cp <= 0xDFFF) || cp > 0x10FFFF) {
    out->append(kReplacement);
  } else if (cp < 0x80) {
    out->push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    out->push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    out->push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out->push_back(static_cast<char>(0xF0 | (cp >> 18)));
    out->push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out->push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
}

}  // namespace text
}  // namespace ts
