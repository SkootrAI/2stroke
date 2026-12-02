// Test runner for the framework in src/core/test.h. Every test binary links this file.
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

#include "core/test.h"
#include "core/timer.h"

namespace ts {
namespace test {
namespace {

struct RunState {
  int failures = 0;
  bool verbose = false;
};
RunState g_state;

}  // namespace

std::vector<TestCase>& registry() {
  static std::vector<TestCase> tests;
  return tests;
}

void report_failure(const char* file, int line, const std::string& message) {
  ++g_state.failures;
  std::fprintf(stderr, "    %s:%d: %s\n", file, line, message.c_str());
}

int current_failures() { return g_state.failures; }

bool glob_match(const char* p, const char* t) {
  // Iterative glob with backtracking on the last '*'.
  const char* star = nullptr;
  const char* resume = nullptr;
  while (*t) {
    if (*p == '?' || *p == *t) {
      ++p;
      ++t;
    } else if (*p == '*') {
      star = p++;
      resume = t;
    } else if (star) {
      p = star + 1;
      t = ++resume;
    } else {
      return false;
    }
  }
  while (*p == '*') ++p;
  return *p == '\0';
}

int run_all(int argc, char** argv) {
  std::vector<std::string> include, exclude;
  bool list = false;
  for (int i = 1; i < argc; ++i) {
    const char* a = argv[i];
    if (std::strcmp(a, "--list") == 0) {
      list = true;
    } else if (std::strcmp(a, "--verbose") == 0 || std::strcmp(a, "-v") == 0) {
      g_state.verbose = true;
    } else if (std::strcmp(a, "--help") == 0 || std::strcmp(a, "-h") == 0) {
      std::printf("usage: %s [--list] [--verbose] [glob ...] [-glob ...]\n", argv[0]);
      return 0;
    } else if (a[0] == '-' && a[1] != '\0') {
      exclude.emplace_back(a + 1);
    } else {
      include.emplace_back(a);
    }
  }

  auto selected = [&](const char* name) {
    for (const auto& e : exclude)
      if (glob_match(e.c_str(), name)) return false;
    if (include.empty()) return true;
    for (const auto& p : include)
      if (glob_match(p.c_str(), name)) return true;
    return false;
  };

  int passed = 0, failed = 0, skipped = 0;
  std::vector<std::string> failed_names;
  Timer total;
  for (const TestCase& tc : registry()) {
    if (!selected(tc.name)) continue;
    if (list) {
      std::printf("%s\n", tc.name);
      continue;
    }
    if (g_state.verbose) std::printf("[ RUN  ] %s\n", tc.name);
    std::fflush(stdout);
    g_state.failures = 0;
    bool skip = false;
    std::string skip_reason;
    Timer t;
    try {
      tc.fn();
    } catch (const AbortTest&) {
      // failure already recorded
    } catch (const SkipTest& s) {
      skip = true;
      skip_reason = s.reason;
    } catch (const std::exception& e) {
      report_failure(tc.file, tc.line, std::string("uncaught exception: ") + e.what());
    } catch (...) {
      report_failure(tc.file, tc.line, "uncaught non-standard exception");
    }
    const double ms = t.elapsed_ms();
    if (skip && g_state.failures == 0) {
      ++skipped;
      std::printf("[ SKIP ] %s (%s)\n", tc.name, skip_reason.c_str());
    } else if (g_state.failures == 0) {
      ++passed;
      std::printf("[  OK  ] %s (%.1f ms)\n", tc.name, ms);
    } else {
      ++failed;
      failed_names.emplace_back(tc.name);
      std::printf("[ FAIL ] %s (%d failed check%s, %.1f ms)\n", tc.name, g_state.failures,
                  g_state.failures == 1 ? "" : "s", ms);
    }
    std::fflush(stdout);
  }
  if (list) return 0;
  std::printf("\n%d passed, %d failed, %d skipped (%.1f ms)\n", passed, failed, skipped, total.elapsed_ms());
  for (const auto& n : failed_names) std::printf("  FAILED: %s\n", n.c_str());
  if (passed + failed + skipped == 0) {
    std::printf("error: no tests matched\n");
    return 1;
  }
  if (passed + failed == 0) std::printf("NOT RUN: every selected test was skipped\n");
  return failed == 0 ? 0 : 1;
}

}  // namespace test
}  // namespace ts

int main(int argc, char** argv) { return ts::test::run_all(argc, argv); }
