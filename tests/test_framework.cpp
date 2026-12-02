// Tests of the test framework itself (the parts that can be checked without failing on purpose).
#include "core/test.h"

using ts::test::glob_match;

TEST(framework_glob_match) {
  CHECK(glob_match("*", ""));
  CHECK(glob_match("*", "anything"));
  CHECK(glob_match("arena_*", "arena_basic"));
  CHECK(!glob_match("arena_*", "pool_basic"));
  CHECK(glob_match("*pool*", "thread_pool_submit"));
  CHECK(glob_match("a?c", "abc"));
  CHECK(!glob_match("a?c", "ac"));
  CHECK(glob_match("a*b*c", "aXXbYYc"));
  CHECK(!glob_match("a*b*c", "aXXbYY"));
  CHECK(glob_match("exact", "exact"));
  CHECK(!glob_match("exact", "exactly"));
}

TEST(framework_checks_pass) {
  CHECK_EQ(2 + 2, 4);
  CHECK_NE(1, 2);
  CHECK_LT(1, 2);
  CHECK_LE(2, 2);
  CHECK_GT(3, 2);
  CHECK_GE(3, 3);
  CHECK_NEAR(0.1 + 0.2, 0.3, 1e-12);
  CHECK_EQ(std::string("a"), std::string("a"));
  CHECK_EQ(ts::test::current_failures(), 0);
}

TEST(framework_require_and_registry) {
  REQUIRE(!ts::test::registry().empty());
  bool found = false;
  for (const auto& t : ts::test::registry())
    if (std::string(t.name) == "framework_require_and_registry") found = true;
  CHECK(found);
}

TEST(framework_skip) { SKIP("demonstrates SKIP"); }
