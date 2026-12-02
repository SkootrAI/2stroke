#include "core/log.h"

#include <atomic>
#include <cctype>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

#include "core/timer.h"

namespace ts {
namespace {

LogLevel initial_level() {
  LogLevel level = LogLevel::kInfo;
  if (const char* env = std::getenv("TWOSTROKE_LOG")) {
    if (!parse_log_level(env, &level)) {
      std::fprintf(stderr, "[2stroke] unknown TWOSTROKE_LOG='%s', using info\n", env);
      level = LogLevel::kInfo;
    }
  }
  return level;
}

std::atomic<int>& level_storage() {
  static std::atomic<int> level{static_cast<int>(initial_level())};
  return level;
}

std::mutex& sink_mutex() {
  static std::mutex m;
  return m;
}

LogSink& sink_storage() {
  static LogSink sink;
  return sink;
}

const char* basename_of(const char* path) {
  const char* slash = std::strrchr(path, '/');
  return slash ? slash + 1 : path;
}

}  // namespace

const char* log_level_name(LogLevel level) {
  switch (level) {
    case LogLevel::kTrace: return "TRACE";
    case LogLevel::kDebug: return "DEBUG";
    case LogLevel::kInfo: return "INFO";
    case LogLevel::kWarn: return "WARN";
    case LogLevel::kError: return "ERROR";
    case LogLevel::kOff: return "OFF";
  }
  return "?";
}

bool parse_log_level(const std::string& text, LogLevel* out) {
  std::string t;
  for (char c : text) t += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if (t == "trace") *out = LogLevel::kTrace;
  else if (t == "debug") *out = LogLevel::kDebug;
  else if (t == "info") *out = LogLevel::kInfo;
  else if (t == "warn" || t == "warning") *out = LogLevel::kWarn;
  else if (t == "error") *out = LogLevel::kError;
  else if (t == "off" || t == "none") *out = LogLevel::kOff;
  else return false;
  return true;
}

LogLevel log_level() { return static_cast<LogLevel>(level_storage().load(std::memory_order_relaxed)); }

void set_log_level(LogLevel level) { level_storage().store(static_cast<int>(level), std::memory_order_relaxed); }

namespace {
std::atomic<bool> request_lines{false};
}  // namespace
bool log_requests() { return request_lines.load(std::memory_order_relaxed); }
void set_log_requests(bool on) { request_lines.store(on, std::memory_order_relaxed); }

void set_log_sink(LogSink sink) {
  std::lock_guard<std::mutex> lock(sink_mutex());
  sink_storage() = std::move(sink);
}

void log_message(LogLevel level, const char* file, int line, const char* fmt, ...) {
  char body[2048];
  va_list args;
  va_start(args, fmt);
  const int n = std::vsnprintf(body, sizeof(body), fmt, args);
  va_end(args);
  if (n < 0) return;

  // Time since process start keeps lines short and is monotonic.
  static const int64_t t0 = now_ns();
  const double secs = static_cast<double>(now_ns() - t0) * 1e-9;

  char head[160];
  std::snprintf(head, sizeof(head), "[%10.4f %-5s %s:%d] ", secs, log_level_name(level), basename_of(file), line);
  std::string out = head;
  out += body;
  if (static_cast<size_t>(n) >= sizeof(body)) out += "...";

  std::lock_guard<std::mutex> lock(sink_mutex());
  if (sink_storage()) {
    sink_storage()(level, out);
  } else {
    std::fprintf(stderr, "%s\n", out.c_str());
  }
}

}  // namespace ts
