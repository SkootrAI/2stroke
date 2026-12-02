#include "core/status.h"

#include <cstdarg>
#include <cstdio>

namespace ts {

const char* status_code_name(StatusCode code) {
  switch (code) {
    case StatusCode::kOk: return "OK";
    case StatusCode::kInvalidArgument: return "InvalidArgument";
    case StatusCode::kNotFound: return "NotFound";
    case StatusCode::kOutOfRange: return "OutOfRange";
    case StatusCode::kResourceExhausted: return "ResourceExhausted";
    case StatusCode::kUnavailable: return "Unavailable";
    case StatusCode::kCancelled: return "Cancelled";
    case StatusCode::kDeadlineExceeded: return "DeadlineExceeded";
    case StatusCode::kUnimplemented: return "Unimplemented";
    case StatusCode::kIoError: return "IoError";
    case StatusCode::kDeviceError: return "DeviceError";
    case StatusCode::kInternal: return "Internal";
  }
  return "Unknown";
}

std::string Status::to_string() const {
  if (is_ok()) return "OK";
  std::string out = status_code_name(code_);
  if (!message_.empty()) {
    out += ": ";
    out += message_;
  }
  return out;
}

Status Status::with_context(const std::string& context) const {
  if (is_ok()) return *this;
  return Status(code_, context + ": " + message_);
}

namespace {

std::string vformat(const char* fmt, va_list args) {
  va_list copy;
  va_copy(copy, args);
  const int n = std::vsnprintf(nullptr, 0, fmt, copy);
  va_end(copy);
  if (n <= 0) return std::string();
  std::string out(static_cast<size_t>(n), '\0');
  std::vsnprintf(&out[0], out.size() + 1, fmt, args);
  return out;
}

}  // namespace

Status make_status(StatusCode code, const char* fmt, ...) {
  va_list args;
  va_start(args, fmt);
  std::string msg = vformat(fmt, args);
  va_end(args);
  return Status(code, std::move(msg));
}

#define TS_DEFINE_STATUS_CTOR_(fn, code)        \
  Status fn(const char* fmt, ...) {             \
    va_list args;                               \
    va_start(args, fmt);                        \
    std::string msg = vformat(fmt, args);       \
    va_end(args);                               \
    return Status(code, std::move(msg));        \
  }

TS_DEFINE_STATUS_CTOR_(invalid_argument, StatusCode::kInvalidArgument)
TS_DEFINE_STATUS_CTOR_(not_found, StatusCode::kNotFound)
TS_DEFINE_STATUS_CTOR_(out_of_range, StatusCode::kOutOfRange)
TS_DEFINE_STATUS_CTOR_(resource_exhausted, StatusCode::kResourceExhausted)
TS_DEFINE_STATUS_CTOR_(unavailable, StatusCode::kUnavailable)
TS_DEFINE_STATUS_CTOR_(cancelled, StatusCode::kCancelled)
TS_DEFINE_STATUS_CTOR_(unimplemented, StatusCode::kUnimplemented)
TS_DEFINE_STATUS_CTOR_(io_error, StatusCode::kIoError)
TS_DEFINE_STATUS_CTOR_(device_error, StatusCode::kDeviceError)
TS_DEFINE_STATUS_CTOR_(internal_error, StatusCode::kInternal)

#undef TS_DEFINE_STATUS_CTOR_

}  // namespace ts
