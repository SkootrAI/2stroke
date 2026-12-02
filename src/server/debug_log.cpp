#include "server/debug_log.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <ctime>

#include "core/log.h"
#include "server/json.h"

namespace ts {
namespace server {

Result<std::shared_ptr<ContentLog>> ContentLog::open(const std::string& path) {
  // O_NONBLOCK: opening a FIFO must fail or return, not hang.
  const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK, 0600);
  if (fd < 0) return io_error("--debug-log-file %s: %s", path.c_str(), std::strerror(errno));
  struct stat st {};
  const char* bad = nullptr;
  if (::fstat(fd, &st) != 0) bad = "cannot be read";
  else if (!S_ISREG(st.st_mode)) bad = "is not a regular file";
  else if (st.st_uid != ::geteuid()) bad = "belongs to another user";
  else if (st.st_mode & 077) bad = "is accessible to other users (it needs mode 0600)";
  if (bad) {
    ::close(fd);
    return invalid_argument("--debug-log-file %s %s", path.c_str(), bad);
  }
  std::FILE* f = ::fdopen(fd, "a");
  if (!f) {
    ::close(fd);
    return io_error("--debug-log-file %s: %s", path.c_str(), std::strerror(errno));
  }
  return std::shared_ptr<ContentLog>(new ContentLog(f));
}

ContentLog::~ContentLog() { std::fclose(f_); }

void ContentLog::write(const std::string& id, const std::string& path, int status, const std::string& request,
                       const std::string& reply) {
  json::Value v = json::Value::object();
  v.set("time", static_cast<int64_t>(std::time(nullptr)));
  v.set("id", id);
  v.set("path", path);
  v.set("status", status);
  v.set("request", request);
  v.set("reply", reply);
  const std::string line = json::serialize(v) + "\n";
  std::lock_guard<std::mutex> lock(mu_);
  if (failed_) return;
  if (std::fwrite(line.data(), 1, line.size(), f_) != line.size() || std::fflush(f_) != 0) {
    failed_ = true;
    TS_LOG_ERROR("debug log: write failed (%s); no more content is recorded", std::strerror(errno));
  }
}

Status setup_debug_log(const Config& cfg, std::shared_ptr<ContentLog>* content) {
  content->reset();
  set_log_requests(false);
  std::string mode = cfg.get_string("debug-log", "off");
  if (mode == "true") mode = "metadata";  // a bare --debug-log
  const std::string file = cfg.get_string("debug-log-file", "");
  if (mode != "off" && mode != "metadata" && mode != "content")
    return invalid_argument("--debug-log must be off, metadata or content, got '%s'", mode.c_str());
  if ((mode == "content") != !file.empty())
    return invalid_argument("--debug-log=content and --debug-log-file=FILE go together");
  if (mode == "off") return Status::ok();
  if (mode == "content") {
    TS_ASSIGN_OR_RETURN(*content, ContentLog::open(file));
    TS_LOG_WARN("debug log: PROMPTS AND REPLIES ARE RECORDED in %s", file.c_str());
  }
  set_log_requests(true);
  return Status::ok();
}

}  // namespace server
}  // namespace ts
