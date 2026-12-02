// The held-out text of the KV formats (tests/data/held-out): enough positions, and the stored ids are the tokenizer's.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "core/test.h"
#include "text/tokenizer.h"

using namespace ts;

namespace {

const std::string kDir = TWOSTROKE_HELD_OUT_DIR;
const char* const kNames[] = {"narrative", "technical", "dialogue", "code"};

std::string read(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  REQUIRE(f.good());
  return std::string(std::istreambuf_iterator<char>(f), {});
}

// A version 1.0 .npy file of i4 [n].
std::string npy(const std::vector<int32_t>& ids) {
  std::string h = "{'descr': '<i4', 'fortran_order': False, 'shape': (" + std::to_string(ids.size()) + ",), }";
  while ((10 + h.size() + 1) % 64 != 0) h += ' ';
  h += '\n';
  std::string s("\x93NUMPY\x01\x00", 8);
  s += static_cast<char>(h.size() & 255);
  s += static_cast<char>(h.size() >> 8);
  s += h;
  s.append(reinterpret_cast<const char*>(ids.data()), ids.size() * 4);
  return s;
}

}  // namespace

TEST(held_out_has_enough_positions) {
  const char* write = std::getenv("TWOSTROKE_HELD_OUT_WRITE");
  if (write) SKIP("writing");
  size_t total = 0;
  for (const char* n : kNames) {
    const std::string f = read(kDir + "/" + n + ".ids.npy");
    REQUIRE(f.size() > 128);
    const size_t ids = (f.size() - 10 - static_cast<unsigned char>(f[8]) - 256 * static_cast<unsigned char>(f[9])) / 4;
    std::printf("%s: %zu ids\n", n, ids);
    CHECK(ids >= 200);
    total += ids;
  }
  std::printf("%zu positions\n", total);
  CHECK(total >= 1000);
}

TEST(held_out_ids_are_the_tokenizers) {
  const char* model = std::getenv("TWOSTROKE_QWEN3_MODEL_DIR");
  if (!model) SKIP("TWOSTROKE_QWEN3_MODEL_DIR is not set");
  const char* write = std::getenv("TWOSTROKE_HELD_OUT_WRITE");
  auto tok = text::Tokenizer::load(model);
  REQUIRE_OK(tok);
  for (const char* n : kNames) {
    std::vector<int32_t> ids;
    for (auto id : (*tok)->encode(read(kDir + "/" + n + ".txt"))) ids.push_back(static_cast<int32_t>(id));
    if (write) {
      std::ofstream f(std::string(write) + "/" + n + ".ids.npy", std::ios::binary);
      const std::string s = npy(ids);
      f.write(s.data(), static_cast<std::streamsize>(s.size()));
      REQUIRE(f.good());
    } else {
      CHECK(read(kDir + "/" + n + ".ids.npy") == npy(ids));
    }
  }
}
