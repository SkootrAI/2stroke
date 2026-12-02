// UTF-8 helpers for the text module: lossy decoding with the "maximal subpart" rule
// and incremental use for streaming.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace ts {
namespace text {

// Appends the decoding of `in` to `out`. Well-formed code points are copied; each maximal
// ill-formed subsequence becomes one U+FFFD.
//
// If `final` is false, a trailing valid *prefix* of a well-formed sequence (at most 3 bytes) is
// not consumed: it may still become a character when more bytes arrive. If `final` is true,
// such a prefix becomes one U+FFFD. Returns the number of bytes consumed.
//
// Full decoding and streaming decoding both use this one routine, so the concatenation of the
// streamed deltas always equals the full decode.
size_t decode_utf8_lossy(std::string_view in, bool final, std::string* out);

// The full, final decoding of `in`.
inline std::string utf8_lossy(std::string_view in) {
  std::string out;
  decode_utf8_lossy(in, true, &out);
  return out;
}

// True if `in` is well-formed UTF-8 (no overlongs, surrogates or values above U+10FFFF).
bool is_valid_utf8(std::string_view in);

// Appends the UTF-8 form of a code point (U+FFFD for surrogates and values above U+10FFFF).
void append_utf8(uint32_t cp, std::string* out);

}  // namespace text
}  // namespace ts
