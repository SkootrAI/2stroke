// Runs a fuzz target without libFuzzer, for compilers that lack it:
//   <target> ITERATIONS [SEED] [FILE_OR_DIR...]
// replays the files, then runs ITERATIONS deterministic random mutations of them.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size);

namespace {

void run(const std::string& s) { LLVMFuzzerTestOneInput(reinterpret_cast<const uint8_t*>(s.data()), s.size()); }

}  // namespace

int main(int argc, char** argv) {
  const long iterations = argc > 1 ? std::atol(argv[1]) : 100000;
  std::mt19937 rng(argc > 2 ? static_cast<unsigned>(std::atol(argv[2])) : 1u);
  std::vector<std::string> seeds;
  const auto add = [&](const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary);
    seeds.emplace_back(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
  };
  for (int i = 3; i < argc; ++i) {
    if (std::filesystem::is_directory(argv[i])) {
      for (const auto& e : std::filesystem::directory_iterator(argv[i])) add(e.path());
    } else {
      add(argv[i]);
    }
  }
  std::sort(seeds.begin(), seeds.end());
  for (const std::string& s : seeds) run(s);
  if (seeds.empty()) seeds.emplace_back();
  for (long k = 0; k < iterations; ++k) {
    std::string s = seeds[rng() % seeds.size()];
    for (int edits = 1 + static_cast<int>(rng() % 8); edits > 0; --edits) {
      const size_t at = s.empty() ? 0 : rng() % s.size();
      switch (rng() % 6) {
        case 0: s.insert(at, 1, static_cast<char>(rng())); break;
        case 1:
          if (!s.empty()) s[at] = static_cast<char>(rng());
          break;
        case 2:
          if (!s.empty()) s.erase(at, 1 + rng() % 8);
          break;
        case 3: {  // a piece of another seed
          const std::string& o = seeds[rng() % seeds.size()];
          if (!o.empty()) s.insert(at, o, rng() % o.size(), rng() % 24);
          break;
        }
        case 4:  // a piece of itself, repeated
          if (!s.empty() && s.size() < 4096) s.insert(at, s.substr(rng() % s.size(), rng() % 16));
          break;
        default:
          if (!s.empty()) s[at] = static_cast<char>(s[at] ^ (1 << (rng() % 8)));
      }
    }
    run(s);
  }
  std::printf("%zu seeds, %ld mutations\n", seeds.size(), iterations);
  return 0;
}
