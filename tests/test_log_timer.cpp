#include <string>
#include <thread>
#include <vector>

#include "core/log.h"
#include "core/test.h"
#include "core/timer.h"

TEST(log_levels_and_sink) {
  std::vector<std::string> lines;
  const ts::LogLevel saved = ts::log_level();
  ts::set_log_sink([&](ts::LogLevel, const std::string& line) { lines.push_back(line); });
  ts::set_log_level(ts::LogLevel::kWarn);
  int evaluated = 0;
  auto side_effect = [&] { return ++evaluated; };
  TS_LOG_INFO("hidden %d", side_effect());
  TS_LOG_WARN("shown %d", 7);
  TS_LOG_ERROR("also shown");
  ts::set_log_sink(nullptr);
  ts::set_log_level(saved);
  CHECK_EQ(evaluated, 0);  // disabled levels do not evaluate arguments
  REQUIRE(lines.size() == 2);
  CHECK(lines[0].find("WARN") != std::string::npos);
  CHECK(lines[0].find("shown 7") != std::string::npos);
  CHECK(lines[0].find("test_log_timer.cpp") != std::string::npos);
  CHECK(lines[1].find("ERROR") != std::string::npos);
}

TEST(log_parse_level) {
  ts::LogLevel l;
  CHECK(ts::parse_log_level("DEBUG", &l));
  CHECK(l == ts::LogLevel::kDebug);
  CHECK(ts::parse_log_level("warning", &l));
  CHECK(l == ts::LogLevel::kWarn);
  CHECK(!ts::parse_log_level("loud", &l));
}

TEST(timer_monotonic) {
  ts::Timer t;
  const int64_t a = ts::now_ns();
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  const int64_t b = ts::now_ns();
  CHECK_GT(b, a);
  CHECK_GE(t.elapsed_ms(), 4.5);
  CHECK_LT(t.elapsed_ms(), 1000.0);
  t.reset();
  CHECK_LT(t.elapsed_ms(), 5.0);
}
