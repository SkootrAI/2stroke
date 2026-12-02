// A small fuzzing driver for compilers without libFuzzer: replays a corpus, then mutates it for some time. Code built with
// -fsanitize-coverage=trace-pc calls the hook below; an input that reaches a new edge joins the corpus in memory.
// Not libFuzzer: no comparison tracing, no minimizing. A crash leaves the input in ./crash-input.
//   fuzz_x CORPUS_DIR [seconds] [seed]
#include <dirent.h>
#include <signal.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size);

namespace {
constexpr size_t kMap = 1 << 16;
uint8_t g_hits[kMap];
uint8_t g_seen[kMap];
uintptr_t g_prev;
std::string g_input;

// Runs on SIGABRT, which is also how the sanitizers stop (the options below).
void save_input() {
  if (FILE* f = std::fopen("crash-input", "wb")) {
    std::fwrite(g_input.data(), 1, g_input.size(), f);
    std::fclose(f);
  }
}
void on_signal(int sig) {
  save_input();
  ::signal(sig, SIG_DFL);
  ::raise(sig);
}

bool run(const std::string& in) {
  g_input = in;
  std::memset(g_hits, 0, sizeof g_hits);
  g_prev = 0;
  LLVMFuzzerTestOneInput(reinterpret_cast<const uint8_t*>(in.data()), in.size());
  bool fresh = false;
  for (size_t i = 0; i < kMap; ++i) {
    // Hit counts in powers of two.
    uint8_t h = g_hits[i], b = 0;
    while (h) {
      b = static_cast<uint8_t>(b ? b << 1 : 1);
      h >>= 1;
    }
    if (b & ~g_seen[i]) {
      g_seen[i] |= b;
      fresh = true;
    }
  }
  return fresh;
}
}  // namespace

extern "C" const char* __asan_default_options() { return "abort_on_error=1"; }
extern "C" const char* __ubsan_default_options() { return "abort_on_error=1:print_stacktrace=1"; }

extern "C" void __sanitizer_cov_trace_pc() {
  const uintptr_t pc = reinterpret_cast<uintptr_t>(__builtin_return_address(0));
  const uintptr_t h = (pc >> 1) * 0x9E3779B1u;
  uint8_t& c = g_hits[((h >> 8) ^ g_prev) % kMap];
  if (c != 255) ++c;
  g_prev = (h >> 8) >> 1;
}

int main(int argc, char** argv) {
  if (argc < 2) return std::fprintf(stderr, "usage: %s CORPUS_DIR [seconds] [seed]\n", argv[0]), 2;
  const double seconds = argc > 2 ? std::atof(argv[2]) : 0;
  std::mt19937_64 rng(argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 1);
  ::signal(SIGABRT, on_signal);
  std::vector<std::string> corpus, tokens;
  std::vector<std::string> names;
  if (DIR* d = ::opendir(argv[1])) {
    while (const dirent* e = ::readdir(d))
      if (e->d_name[0] != '.') names.push_back(e->d_name);
    ::closedir(d);
  }
  std::sort(names.begin(), names.end());
  for (const auto& n : names) {
    std::ifstream in(std::string(argv[1]) + "/" + n, std::ios::binary);
    corpus.emplace_back((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    // Words of the corpus are the dictionary.
    std::string w;
    for (char c : corpus.back()) {
      if (std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '.' || c == '-') w += c;
      else {
        if (w.size() > 1) tokens.push_back(w);
        w.clear();
      }
    }
  }
  if (corpus.empty()) return std::fprintf(stderr, "empty corpus\n"), 2;
  for (const char* t : {"0", "-1", "1e999", "9223372036854775807", "18446744073709551615", "4611686018427387904", "null",
                        "true", "false", "[]", "{}", "\"\"", "..", "/", "\\u0000", "\xff", ",", ":", "1.5", "[0,0]"})
    tokens.push_back(t);
  std::sort(tokens.begin(), tokens.end());
  tokens.erase(std::unique(tokens.begin(), tokens.end()), tokens.end());
  for (const auto& c : corpus) run(c);
  const size_t replayed = corpus.size();
  auto pick = [&](size_t n) { return n ? static_cast<size_t>(rng() % n) : 0; };
  const auto start = std::chrono::steady_clock::now();
  uint64_t runs = 0;
  while (seconds > 0 && std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() < seconds) {
    std::string s = corpus[pick(corpus.size())];
    for (size_t k = 1 + pick(4); k > 0; --k) {
      const size_t at = pick(s.size());
      switch (pick(7)) {
        case 0: if (!s.empty()) s[at] = static_cast<char>(rng()); break;
        case 1: if (!s.empty()) s[at] = static_cast<char>(s[at] ^ (1 << pick(8))); break;
        case 2: s.erase(at, 1 + pick(16)); break;
        case 3: s.insert(at, tokens[pick(tokens.size())]); break;
        case 4: {  // replace a word or a number
          size_t b = at, e = at;
          auto word = [&](size_t i) { return std::isalnum(static_cast<unsigned char>(s[i])) || s[i] == '_' || s[i] == '.'; };
          while (b > 0 && word(b - 1)) --b;
          while (e < s.size() && word(e)) ++e;
          s.replace(b, e - b, tokens[pick(tokens.size())]);
          break;
        }
        case 5: {  // a piece of another input
          const std::string& o = corpus[pick(corpus.size())];
          const size_t from = pick(o.size());
          s.insert(at, o.substr(from, 1 + pick(64)));
          break;
        }
        default: {  // one section of another input
          const std::string& o = corpus[pick(corpus.size())];
          const size_t a = s.find('\xff', at), b = o.find('\xff', pick(o.size()));
          if (a != std::string::npos && b != std::string::npos) {
            s.replace(a, s.find('\xff', a + 1) - a, o.substr(b, o.find('\xff', b + 1) - b));
          }
        }
      }
    }
    if (s.size() > 65536) s.resize(65536);
    ++runs;
    if (run(s)) corpus.push_back(s);
  }
  size_t edges = 0;
  for (uint8_t b : g_seen) edges += b != 0;
  std::printf("%zu corpus inputs replayed, %llu mutated inputs, %zu kept, %zu edge slots\n", replayed,
              static_cast<unsigned long long>(runs), corpus.size() - replayed, edges);
  return 0;
}
