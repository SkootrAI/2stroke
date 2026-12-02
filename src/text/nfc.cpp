#include "text/nfc.h"

#include <unicode/uchar.h>
#include <unicode/unorm2.h>
#include <unicode/utf16.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include "text/utf8.h"

namespace ts {
namespace text {
namespace {

// Per code point: bits 0-7 the canonical combining class, bit 8 set if the NFC quick check is not
// "yes". An entry of 0 is a boundary: nothing before the character interacts with it.
constexpr uint16_t kNotYes = 0x100;

constexpr int kPinMajor = 15, kPinMinor = 1;

bool in_pinned_version(UChar32 c) {
  UVersionInfo age;
  u_charAge(c, age);
  return age[0] != 0 && (age[0] < kPinMajor || (age[0] == kPinMajor && age[1] <= kPinMinor));
}

class Table {
 public:
  Table() {
    UErrorCode status = U_ZERO_ERROR;
    nfc_ = unorm2_getNFCInstance(&status);
    blocks_.assign(256, 0);  // block 0: all boundary
    if (U_FAILURE(status)) {
      nfc_ = nullptr;  // not expected; the data are part of the ICU library
      return;
    }
    uint16_t block[256];
    for (uint32_t hi = 0; hi < 0x1100; ++hi) {
      // Surrogates and the CJK and Hangul syllable blocks have no entries; skip them quickly.
      bool any = false;
      for (uint32_t lo = 0; lo < 256; ++lo) {
        const auto c = static_cast<UChar32>(hi << 8 | lo);
        uint16_t e = static_cast<uint16_t>(u_getCombiningClass(c));
        if (u_getIntPropertyValue(c, UCHAR_NFC_QUICK_CHECK) != UNORM_YES) e |= kNotYes;
        if (e != 0 && !in_pinned_version(c)) e = 0;
        block[lo] = e;
        any |= e != 0;
      }
      if (!any) continue;
      index_[hi] = static_cast<uint16_t>(blocks_.size() >> 8);
      blocks_.insert(blocks_.end(), block, block + 256);
    }
  }

  uint16_t entry(uint32_t c) const { return blocks_[(static_cast<size_t>(index_[c >> 8]) << 8) | (c & 0xFF)]; }
  const UNormalizer2* nfc() const { return nfc_; }

 private:
  const UNormalizer2* nfc_ = nullptr;
  uint16_t index_[0x1100] = {};
  std::vector<uint16_t> blocks_;
};

const Table& table() {
  static const Table t;
  return t;
}

// Decodes one well-formed character at p[0..n), n >= 1. Returns its length, or 0 if ill-formed.
size_t decode_one(const uint8_t* p, size_t n, uint32_t* c) {
  const uint8_t b = p[0];
  if (b < 0x80) {
    *c = b;
    return 1;
  }
  auto cont = [&](size_t i) { return (p[i] & 0xC0) == 0x80; };
  if (b >= 0xC2 && b <= 0xDF) {
    if (n < 2 || !cont(1)) return 0;
    *c = (b & 0x1Fu) << 6 | (p[1] & 0x3Fu);
    return 2;
  }
  if (b >= 0xE0 && b <= 0xEF) {
    if (n < 3 || !cont(1) || !cont(2)) return 0;
    *c = (b & 0x0Fu) << 12 | (p[1] & 0x3Fu) << 6 | (p[2] & 0x3Fu);
    return *c < 0x800 || (*c >= 0xD800 && *c <= 0xDFFF) ? 0 : 3;
  }
  if (b >= 0xF0 && b <= 0xF4) {
    if (n < 4 || !cont(1) || !cont(2) || !cont(3)) return 0;
    *c = (b & 0x07u) << 18 | (p[1] & 0x3Fu) << 12 | (p[2] & 0x3Fu) << 6 | (p[3] & 0x3Fu);
    return *c < 0x10000 || *c > 0x10FFFF ? 0 : 4;
  }
  return 0;
}

struct Mark {
  uint32_t c;
  uint8_t ccc;
};

// UAX #15 on one segment of well-formed UTF-8: decompose, order the marks, compose.
void normalize_segment(const Table& t, std::string_view seg, std::vector<Mark>* buf, std::string* out) {
  buf->clear();
  const auto* p = reinterpret_cast<const uint8_t*>(seg.data());
  for (size_t i = 0; i < seg.size();) {
    uint32_t c = 0;
    const size_t len = decode_one(p + i, seg.size() - i, &c);
    i += len;
    UChar d[32];
    int32_t dn = -1;
    if (c >= 0xC0 && in_pinned_version(static_cast<UChar32>(c))) {
      UErrorCode status = U_ZERO_ERROR;
      dn = unorm2_getDecomposition(t.nfc(), static_cast<UChar32>(c), d, 32, &status);
      if (U_FAILURE(status)) dn = -1;  // a canonical decomposition has at most 4 characters
    }
    if (dn < 0) {
      buf->push_back({c, static_cast<uint8_t>(t.entry(c))});
      continue;
    }
    for (int32_t k = 0; k < dn;) {
      UChar32 x;
      U16_NEXT(d, k, dn, x);
      buf->push_back({static_cast<uint32_t>(x), static_cast<uint8_t>(t.entry(static_cast<uint32_t>(x)))});
    }
  }
  // Canonical ordering: a stable sort of every run of non-starters.
  for (size_t i = 0; i < buf->size();) {
    if ((*buf)[i].ccc == 0) {
      ++i;
      continue;
    }
    size_t j = i;
    bool sorted = true;
    for (; j < buf->size() && (*buf)[j].ccc != 0; ++j)
      if (j > i && (*buf)[j].ccc < (*buf)[j - 1].ccc) sorted = false;
    if (!sorted)
      std::stable_sort(buf->begin() + static_cast<std::ptrdiff_t>(i), buf->begin() + static_cast<std::ptrdiff_t>(j),
                       [](const Mark& a, const Mark& b) { return a.ccc < b.ccc; });
    i = j;
  }
  // Canonical composition. A character is blocked from the last starter by anything kept between
  // them that is a starter or has the same or a higher combining class.
  size_t w = 0;
  size_t starter = SIZE_MAX;
  for (size_t i = 0; i < buf->size(); ++i) {
    const Mark m = (*buf)[i];
    if (starter != SIZE_MAX) {
      const bool adjacent = w == starter + 1;
      if (adjacent || ((*buf)[w - 1].ccc != 0 && (*buf)[w - 1].ccc < m.ccc)) {
        const UChar32 x = unorm2_composePair(t.nfc(), static_cast<UChar32>((*buf)[starter].c), static_cast<UChar32>(m.c));
        if (x >= 0 && in_pinned_version(x)) {
          (*buf)[starter].c = static_cast<uint32_t>(x);
          continue;
        }
      }
    }
    if (m.ccc == 0) starter = w;
    (*buf)[w++] = m;
  }
  for (size_t i = 0; i < w; ++i) append_utf8((*buf)[i].c, out);
}

// Walks `in`. Calls rewrite(begin, end) for each segment that the quick check does not accept;
// stops when it returns false.
template <typename F>
void scan(std::string_view in, F rewrite) {
  const auto* p = reinterpret_cast<const uint8_t*>(in.data());
  const size_t n = in.size();
  const Table* t = nullptr;
  size_t seg = 0;        // start of the current segment
  bool dirty = false;    // the current segment needs work
  uint8_t last_ccc = 0;
  size_t i = 0;
  while (i < n) {
    if (p[i] < 0xCC) {
      // Below U+0300 (or an ill-formed byte): every character is a boundary. The last well-formed
      // one starts the segment.
      if (dirty) {
        if (!rewrite(seg, i)) return;
        dirty = false;
      }
      size_t start = i;
      while (i < n) {
        uint64_t word;
        if (n - i >= 8 && (std::memcpy(&word, p + i, 8), (word & 0x8080808080808080ull) == 0)) {
          start = i + 7;
          i += 8;
        } else if (p[i] < 0x80) {
          start = i++;
        } else if (p[i] < 0xCC) {
          uint32_t c;
          const size_t len = decode_one(p + i, n - i, &c);
          start = len ? i : i + 1;  // nothing interacts across an ill-formed byte
          i += len ? len : 1;
        } else {
          break;
        }
      }
      seg = start;
      last_ccc = 0;
      continue;
    }
    uint32_t c = 0;
    const size_t len = decode_one(p + i, n - i, &c);
    if (len == 0) {
      if (dirty && !rewrite(seg, i)) return;
      dirty = false;
      last_ccc = 0;
      seg = ++i;
      continue;
    }
    if (!t) t = &table();
    const uint16_t e = t->entry(c);
    if (e == 0) {
      if (dirty && !rewrite(seg, i)) return;
      dirty = false;
      last_ccc = 0;
      seg = i;
    } else {
      const auto ccc = static_cast<uint8_t>(e);
      if ((e & kNotYes) || (ccc != 0 && ccc < last_ccc)) dirty = true;
      last_ccc = ccc;
    }
    i += len;
  }
  if (dirty) rewrite(seg, n);
}

}  // namespace

bool nfc_quick_check(std::string_view in) {
  bool yes = true;
  scan(in, [&](size_t, size_t) { return yes = false; });
  return yes;
}

std::string_view normalize_nfc(std::string_view in, std::string* storage) {
  bool changed = false;
  size_t copied = 0;
  std::vector<Mark> buf;
  storage->clear();
  scan(in, [&](size_t b, size_t e) {
    const Table& t = table();
    if (!t.nfc()) return false;
    if (!changed) storage->reserve(in.size() + in.size() / 8);
    changed = true;
    storage->append(in.data() + copied, b - copied);
    normalize_segment(t, in.substr(b, e - b), &buf, storage);
    copied = e;
    return true;
  });
  if (!changed) return in;
  storage->append(in.data() + copied, in.size() - copied);
  return *storage;
}

}  // namespace text
}  // namespace ts
