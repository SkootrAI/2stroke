#include <cstdlib>

#include "core/env.h"
#include "core/test.h"

TEST(env_parse_numbers) {
  CHECK_EQ(*ts::parse_int64("42"), 42);
  CHECK_EQ(*ts::parse_int64(" -7 "), -7);
  CHECK(!ts::parse_int64("12x").is_ok());
  CHECK(!ts::parse_int64("").is_ok());
  CHECK(ts::parse_int64("99999999999999999999").status().code() == ts::StatusCode::kOutOfRange);
  CHECK_NEAR(*ts::parse_double("2.5e3"), 2500.0, 0);
  CHECK(!ts::parse_double("1.2.3").is_ok());
}

TEST(env_parse_bool_and_size) {
  CHECK(*ts::parse_bool("yes"));
  CHECK(*ts::parse_bool("TRUE"));
  CHECK(!*ts::parse_bool("off"));
  CHECK(!ts::parse_bool("maybe").is_ok());
  CHECK_EQ(*ts::parse_size("4096"), 4096);
  CHECK_EQ(*ts::parse_size("64k"), 65536);
  CHECK_EQ(*ts::parse_size("512MiB"), 512LL << 20);
  CHECK_EQ(*ts::parse_size("2G"), 2LL << 30);
  CHECK(!ts::parse_size("5 parsecs").is_ok());
  CHECK(!ts::parse_size("k").is_ok());
  CHECK(!ts::parse_size("99999999999T").is_ok());
}

TEST(env_variables) {
  ::setenv("TWOSTROKE_TEST_INT", "123", 1);
  ::setenv("TWOSTROKE_TEST_BAD", "abc", 1);
  ::setenv("TWOSTROKE_TEST_BOOL", "on", 1);
  ::unsetenv("TWOSTROKE_TEST_UNSET");
  CHECK_EQ(ts::env_int("TWOSTROKE_TEST_INT", 0), 123);
  CHECK_EQ(ts::env_int("TWOSTROKE_TEST_BAD", 9), 9);
  CHECK_EQ(ts::env_int("TWOSTROKE_TEST_UNSET", 5), 5);
  CHECK(ts::env_bool("TWOSTROKE_TEST_BOOL", false));
  CHECK_EQ(ts::env_string("TWOSTROKE_TEST_UNSET", "dflt"), std::string("dflt"));
  CHECK(!ts::env_get("TWOSTROKE_TEST_UNSET").has_value());
}

TEST(env_config_from_args) {
  // "--verbose" is followed by another option, so it is a flag; "input.txt" comes first so no
  // option takes it as a value.
  const char* argv[] = {"prog", "input.txt", "--port=8080", "--model", "/srv/m", "--verbose", "--ctx", "4096",
                        "--bad=x1"};
  auto cfg = ts::Config::from_args(9, argv);
  REQUIRE_OK(cfg);
  CHECK_EQ(*cfg->get_int("port", 0), 8080);
  CHECK_EQ(cfg->get_string("model", ""), std::string("/srv/m"));
  CHECK(*cfg->get_bool("verbose", false));
  CHECK_EQ(*cfg->get_int("ctx", 0), 4096);
  CHECK_EQ(*cfg->get_int("missing", 17), 17);
  CHECK(!cfg->get_int("bad", 0).is_ok());
  REQUIRE(cfg->positional().size() == 1);
  CHECK_EQ(cfg->positional()[0], std::string("input.txt"));
  const char* bad[] = {"prog", "--=3"};
  CHECK(!ts::Config::from_args(2, bad).is_ok());
}
