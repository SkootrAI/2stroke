// Shared by the .2sw tests and the fuzz target: recomputing the hashes of a changed file, and a small model folder.
#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "core/sha256.h"
#include "weights/sw2.h"

namespace ts {
namespace weights {
namespace sw2_test {

inline void put_hash(std::string* f, size_t at, size_t from, size_t n) {
  const Sha256::Digest d = Sha256::of(f->data() + from, n);
  std::memcpy(&(*f)[at], d.data(), d.size());
}

// Makes every hash of the file right again, as far as the places it names are inside it.
inline void reseal(std::string* f) {
  if (f->size() < kHeaderRegion) return;
  Sw2Header h;
  std::memcpy(&h, f->data(), sizeof h);
  const size_t n = h.section_count < 64 ? h.section_count : 64;
  const size_t table = n * sizeof(Sw2Section);
  auto inside = [&](uint64_t at, uint64_t bytes) { return at <= f->size() && bytes <= f->size() - at; };
  if (inside(kHeaderRegion, table)) {
    Sw2Section index{}, data{};
    for (size_t i = 0; i < n; ++i) {
      Sw2Section s;
      std::memcpy(&s, f->data() + kHeaderRegion + i * sizeof s, sizeof s);
      if (s.kind == static_cast<uint32_t>(Sw2Kind::kIndex)) index = s;
      if (s.kind == static_cast<uint32_t>(Sw2Kind::kData)) data = s;
    }
    if (inside(index.offset, index.bytes) && data.offset <= f->size())
      for (uint64_t i = 0; i + sizeof(Sw2Tensor) <= index.bytes; i += sizeof(Sw2Tensor)) {
        Sw2Tensor t;
        std::memcpy(&t, f->data() + index.offset + i, sizeof t);
        if (t.offset <= f->size() - data.offset && inside(data.offset + t.offset, t.nbytes))
          put_hash(f, index.offset + i + offsetof(Sw2Tensor, sha256), data.offset + t.offset, t.nbytes);
      }
    for (size_t i = 0; i < n; ++i) {
      Sw2Section s;
      const size_t at = kHeaderRegion + i * sizeof s;
      std::memcpy(&s, f->data() + at, sizeof s);
      if (s.kind != static_cast<uint32_t>(Sw2Kind::kData) && inside(s.offset, s.bytes))
        put_hash(f, at + offsetof(Sw2Section, sha256), s.offset, s.bytes);
    }
    put_hash(f, offsetof(Sw2Header, table_sha256), kHeaderRegion, table);
  }
  std::memset(&(*f)[offsetof(Sw2Header, header_sha256)], 0, 32);
  put_hash(f, offsetof(Sw2Header, header_sha256), 0, kHeaderRegion);
}

}  // namespace sw2_test
}  // namespace weights
}  // namespace ts
