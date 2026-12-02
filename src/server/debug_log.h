// --debug-log. Off by default: no per-request lines and no request or reply text anywhere.
//   metadata  per-request log lines (TS_LOG_REQUEST): ids, timings, token counts, reasoning mode
//   content   metadata, and every chat / completion request and reply body, one JSON line each, in a file
#pragma once

#include <cstdio>
#include <memory>
#include <mutex>
#include <string>

#include "core/env.h"
#include "core/status.h"

namespace ts {
namespace server {

// Appends request and reply bodies to one file. Thread-safe.
class ContentLog {
 public:
  // Creates `path` with mode 0600, or appends to it. Refused: a symbolic link, anything but a regular file, another
  // owner's file, and a file that the group or others can access.
  static Result<std::shared_ptr<ContentLog>> open(const std::string& path);
  ~ContentLog();
  ContentLog(const ContentLog&) = delete;
  ContentLog& operator=(const ContentLog&) = delete;

  void write(const std::string& id, const std::string& path, int status, const std::string& request,
             const std::string& reply);

 private:
  explicit ContentLog(std::FILE* f) : f_(f) {}
  std::FILE* f_;
  std::mutex mu_;
  bool failed_ = false;
};

// Reads --debug-log=off|metadata|content (bare: metadata) and --debug-log-file, which content needs. Turns the
// per-request lines on or off; *content is set for content only. Logs a warning when content is on.
Status setup_debug_log(const Config& cfg, std::shared_ptr<ContentLog>* content);

}  // namespace server
}  // namespace ts
