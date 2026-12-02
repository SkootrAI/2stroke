// 2stroke's own unit-test framework (we do not use third-party test frameworks).
//
//   TEST(arena_basic) {
//     ts::Arena a;
//     CHECK(a.alloc(16) != nullptr);
//     CHECK_EQ(a.bytes_used(), 16u);
//     CHECK_NEAR(1.0, 1.0 + 1e-9, 1e-6);
//     REQUIRE(ptr != nullptr);     // stops this test on failure
//     if (no_gpu) SKIP("no device");
//   }
//
// Link a test binary with tests/test_main.cpp, which provides main():
//   tests [--list] [--verbose] [filter ...]
// A filter is a glob ('*' and '?') on the test name; a leading '-' excludes. With no positive
// filter, all tests run. Exit code: 0 if no test failed, 1 otherwise.
#pragma once

#include <cmath>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

#include "core/status.h"

namespace ts {
namespace test {

using TestFn = void (*)();

struct TestCase {
  const char* name;
  const char* file;
  int line;
  TestFn fn;
};

std::vector<TestCase>& registry();

struct Registrar {
  Registrar(const char* name, const char* file, int line, TestFn fn) {
    registry().push_back(TestCase{name, file, line, fn});
  }
};

// Thrown by REQUIRE / SKIP to leave the current test; caught by the runner.
struct AbortTest {};
struct SkipTest {
  std::string reason;
};

// Records a failed check for the running test.
void report_failure(const char* file, int line, const std::string& message);
// Number of failed checks in the running test so far.
int current_failures();

// Matches '*' (any run) and '?' (one char).
bool glob_match(const char* pattern, const char* text);

// Runs the registered tests; argv as described above. Returns the process exit code.
int run_all(int argc, char** argv);

template <typename T>
std::string to_display(const T& v) {
  std::ostringstream os;
  os << v;
  return os.str();
}
inline std::string to_display(const std::string& v) { return "\"" + v + "\""; }
inline std::string to_display(const char* v) { return v ? "\"" + std::string(v) + "\"" : "null"; }
inline std::string to_display(std::nullptr_t) { return "nullptr"; }
inline std::string to_display(bool v) { return v ? "true" : "false"; }
inline std::string to_display(uint8_t v) { return std::to_string(static_cast<int>(v)); }
inline std::string to_display(int8_t v) { return std::to_string(static_cast<int>(v)); }

}  // namespace test
}  // namespace ts

#define TS_TEST_CONCAT_INNER_(a, b) a##b
#define TS_TEST_CONCAT_(a, b) TS_TEST_CONCAT_INNER_(a, b)

#define TEST(name)                                                                          \
  static void TS_TEST_CONCAT_(ts_test_fn_, name)();                                         \
  static ::ts::test::Registrar TS_TEST_CONCAT_(ts_test_reg_, name)(#name, __FILE__, __LINE__, \
                                                                   &TS_TEST_CONCAT_(ts_test_fn_, name)); \
  static void TS_TEST_CONCAT_(ts_test_fn_, name)()

#define CHECK(cond)                                                          \
  do {                                                                       \
    if (!(cond)) ::ts::test::report_failure(__FILE__, __LINE__, "CHECK(" #cond ")"); \
  } while (0)

#define TS_CHECK_OP_(a, b, op)                                                                     \
  do {                                                                                             \
    /* by value: (a) may be a reference into a temporary, e.g. f().name() */                      \
    const auto ts_a_ = (a);                                                                        \
    const auto ts_b_ = (b);                                                                        \
    if (!(ts_a_ op ts_b_))                                                                         \
      ::ts::test::report_failure(__FILE__, __LINE__,                                               \
                                 "CHECK(" #a " " #op " " #b "): " + ::ts::test::to_display(ts_a_) + \
                                     " vs " + ::ts::test::to_display(ts_b_));                      \
  } while (0)

#define CHECK_EQ(a, b) TS_CHECK_OP_(a, b, ==)
#define CHECK_NE(a, b) TS_CHECK_OP_(a, b, !=)
#define CHECK_LT(a, b) TS_CHECK_OP_(a, b, <)
#define CHECK_LE(a, b) TS_CHECK_OP_(a, b, <=)
#define CHECK_GT(a, b) TS_CHECK_OP_(a, b, >)
#define CHECK_GE(a, b) TS_CHECK_OP_(a, b, >=)

// |a - b| <= tol (also fails on NaN).
#define CHECK_NEAR(a, b, tol)                                                                        \
  do {                                                                                               \
    const double ts_a_ = static_cast<double>(a);                                                     \
    const double ts_b_ = static_cast<double>(b);                                                     \
    const double ts_t_ = static_cast<double>(tol);                                                   \
    if (!(std::fabs(ts_a_ - ts_b_) <= ts_t_))                                                        \
      ::ts::test::report_failure(__FILE__, __LINE__,                                                 \
                                 "CHECK_NEAR(" #a ", " #b ", " #tol "): " + std::to_string(ts_a_) +  \
                                     " vs " + std::to_string(ts_b_) + " (diff " +                    \
                                     std::to_string(std::fabs(ts_a_ - ts_b_)) + ")");                \
  } while (0)

// Like CHECK, but stops the test on failure.
#define REQUIRE(cond)                                                                \
  do {                                                                               \
    if (!(cond)) {                                                                   \
      ::ts::test::report_failure(__FILE__, __LINE__, "REQUIRE(" #cond ")");          \
      throw ::ts::test::AbortTest{};                                                 \
    }                                                                                \
  } while (0)

// CHECK that a Status / Result is OK, printing its message otherwise.
#define CHECK_OK(expr)                                                                         \
  do {                                                                                         \
    const auto& ts_s_ = (expr);                                                                \
    if (!ts_s_.is_ok())                                                                        \
      ::ts::test::report_failure(__FILE__, __LINE__, "CHECK_OK(" #expr "): " + ::ts::test::status_text(ts_s_)); \
  } while (0)
#define REQUIRE_OK(expr)                                                                       \
  do {                                                                                         \
    const auto& ts_s_ = (expr);                                                                \
    if (!ts_s_.is_ok()) {                                                                      \
      ::ts::test::report_failure(__FILE__, __LINE__, "REQUIRE_OK(" #expr "): " + ::ts::test::status_text(ts_s_)); \
      throw ::ts::test::AbortTest{};                                                           \
    }                                                                                          \
  } while (0)

#define SKIP(reason) throw ::ts::test::SkipTest{reason}

namespace ts {
namespace test {
// Message for CHECK_OK: works for ts::Status and for anything with .status() (ts::Result<T>).
inline std::string status_text(const ::ts::Status& s) { return s.to_string(); }
template <typename R>
std::string status_text(const R& r) {
  return r.status().to_string();
}
}  // namespace test
}  // namespace ts
