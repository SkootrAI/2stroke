// Leveled, thread-safe logging to stderr (or a custom sink).
//   TS_LOG_INFO("loaded %zu tensors in %.1f ms", n, ms);
// The level comes from TWOSTROKE_LOG (trace|debug|info|warn|error|off), default info.
// Arguments of a disabled level are not evaluated.
#pragma once

#include <functional>
#include <string>

namespace ts {

enum class LogLevel : int { kTrace = 0, kDebug, kInfo, kWarn, kError, kOff };

const char* log_level_name(LogLevel level);
// Accepts "trace", "debug", "info", "warn"/"warning", "error", "off" (case-insensitive). False if unknown.
bool parse_log_level(const std::string& text, LogLevel* out);

LogLevel log_level();
void set_log_level(LogLevel level);
inline bool log_enabled(LogLevel level) { return level >= log_level(); }

// See TS_LOG_REQUEST.
bool log_requests();
void set_log_requests(bool on);

// Replace the output (default: one line to stderr). Pass nullptr to restore the default.
// The sink receives the formatted line without a trailing newline, and is called under a lock.
using LogSink = std::function<void(LogLevel, const std::string& line)>;
void set_log_sink(LogSink sink);

void log_message(LogLevel level, const char* file, int line, const char* fmt, ...)
    __attribute__((format(printf, 4, 5)));

}  // namespace ts

#define TS_LOG_(level, ...)                                                   \
  do {                                                                        \
    if (::ts::log_enabled(level)) ::ts::log_message(level, __FILE__, __LINE__, __VA_ARGS__); \
  } while (0)

// Per-request lines (ids, timings, token counts; never request or reply text): off unless the operator asks
// (--debug-log), whatever the level.
#define TS_LOG_REQUEST(...)                                                   \
  do {                                                                        \
    if (::ts::log_requests()) TS_LOG_(::ts::LogLevel::kInfo, __VA_ARGS__);    \
  } while (0)
#define TS_LOG_TRACE(...) TS_LOG_(::ts::LogLevel::kTrace, __VA_ARGS__)
#define TS_LOG_DEBUG(...) TS_LOG_(::ts::LogLevel::kDebug, __VA_ARGS__)
#define TS_LOG_INFO(...) TS_LOG_(::ts::LogLevel::kInfo, __VA_ARGS__)
#define TS_LOG_WARN(...) TS_LOG_(::ts::LogLevel::kWarn, __VA_ARGS__)
#define TS_LOG_ERROR(...) TS_LOG_(::ts::LogLevel::kError, __VA_ARGS__)
