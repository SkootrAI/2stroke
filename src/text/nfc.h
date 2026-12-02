// Unicode normalization form C (UAX #15), pinned to the character repertoire of Unicode 15.1
// (internal header).
//
// The character data (combining classes, canonical decompositions, primary composites) come from
// the system ICU; the algorithm is ours, for two reasons:
//  - time: an in-place reorder or compose buffer can take quadratic time on one long run of marks
//    in adverse order or of characters that compose with each other. Here a run of n characters
//    costs at most O(n log n);
//  - version: a code point that is unassigned in Unicode 15.1 is an inert starter (it does not
//    decompose, compose or reorder), whatever the system ICU knows about it. Normalization of
//    assigned characters is stable by Unicode policy, so the result does not depend on the ICU
//    version. The reference does not compose U+105D2 U+0307 (a pair of 16.0), so its table is
//    15.1 or older, although its split classes are 16.0; which of the older ones is open.
//
// Ill-formed UTF-8 bytes are copied unchanged; nothing composes or reorders across them.
#pragma once

#include <string>
#include <string_view>

namespace ts {
namespace text {

// True if normalize_nfc(in) would return `in` unchanged without any rewriting work. A false
// answer can still mean that the text is already in form C.
bool nfc_quick_check(std::string_view in);

// If `in` is already in form C, returns `in` itself. Otherwise writes the result to *storage and
// returns a view of it. Thread-safe. The result is at most 3 times as long as `in`.
std::string_view normalize_nfc(std::string_view in, std::string* storage);

}  // namespace text
}  // namespace ts
