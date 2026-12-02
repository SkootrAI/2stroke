// The sticky per-sequence device error word. Kernels OR bits into it with an atomic; the engine reads
// it with the tokens of every step and fails the request. Device code has no assert/printf (hostcall).
// No model or device types here: host code that only names the bits can include it.
#pragma once

#include <cstdint>
#include <string>

namespace ts {
namespace model {

enum DeviceError : uint32_t {
  kErrKvBlockMissing = 1u << 0,  // a needed block-table entry was -1 (the access was skipped)
  kErrPastCap = 1u << 1,         // a position >= the sequence's cap (the token was not processed)
  kErrNonFinite = 1u << 2,       // NaN/inf in logits (sampler) or in a norm
  kErrBadToken = 1u << 3,        // input id outside [0, kVocab)
  kErrBadSeq = 1u << 4,          // sequence slot outside [0, max_seqs)
};

// The names of the set bits, e.g. "KV block missing, non-finite value"; bits without a name as "unknown bit N".
inline std::string device_error_names(uint32_t word) {
  static const char* const names[] = {"KV block missing", "position past the context cap", "non-finite value",
                                      "token id outside the vocabulary", "bad sequence slot"};
  std::string out;
  for (int b = 0; b < 32; ++b) {
    if (!((word >> b) & 1u)) continue;
    if (!out.empty()) out += ", ";
    out += b < 5 ? std::string(names[b]) : "unknown bit " + std::to_string(b);
  }
  return out;
}

}  // namespace model
}  // namespace ts
