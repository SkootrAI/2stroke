// Error handling: Status (a code plus a message) and Result<T> (a value or a Status).
// 2stroke does not throw across module boundaries; functions that can fail return one of these.
#pragma once

#include <cassert>
#include <new>
#include <string>
#include <type_traits>
#include <utility>

namespace ts {

enum class StatusCode : int {
  kOk = 0,
  kInvalidArgument,    // caller passed something malformed
  kNotFound,           // file, token, request id, ... does not exist
  kOutOfRange,         // index or size outside the allowed range
  kResourceExhausted,  // out of memory, KV blocks, queue slots, size limits
  kUnavailable,        // no device, engine shutting down, try again later
  kCancelled,          // the operation was cancelled
  kDeadlineExceeded,   // a timeout expired
  kUnimplemented,      // not supported (yet)
  kIoError,            // file system / network failure
  kDeviceError,        // GPU runtime reported an error
  kInternal,           // a bug: an invariant was broken
};

const char* status_code_name(StatusCode code);

class [[nodiscard]] Status {
 public:
  Status() = default;  // OK
  Status(StatusCode code, std::string message) : code_(code), message_(std::move(message)) {}

  static Status ok() { return Status(); }

  bool is_ok() const { return code_ == StatusCode::kOk; }
  explicit operator bool() const { return is_ok(); }
  StatusCode code() const { return code_; }
  const std::string& message() const { return message_; }

  // "InvalidArgument: max_tokens must be > 0", or "OK".
  std::string to_string() const;

  // Prefix the message with context: "loading weights: <original message>". No-op on OK.
  Status with_context(const std::string& context) const;

 private:
  StatusCode code_ = StatusCode::kOk;
  std::string message_;
};

// printf-style constructors, e.g. return invalid_argument("bad dim %d", d);
Status make_status(StatusCode code, const char* fmt, ...) __attribute__((format(printf, 2, 3)));
Status invalid_argument(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
Status not_found(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
Status out_of_range(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
Status resource_exhausted(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
Status unavailable(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
Status cancelled(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
Status unimplemented(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
Status io_error(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
Status device_error(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
Status internal_error(const char* fmt, ...) __attribute__((format(printf, 1, 2)));

// A value of type T, or a non-OK Status. Accessing value() on an error is a bug (asserts in debug).
template <typename T>
class [[nodiscard]] Result {
  static_assert(!std::is_same<T, Status>::value, "Result<Status> makes no sense");

 public:
  Result(T value) : has_value_(true) { new (&storage_) T(std::move(value)); }  // NOLINT: implicit by design
  Result(Status status) : status_(std::move(status)) {                       // NOLINT: implicit by design
    assert(!status_.is_ok() && "Result constructed from an OK status without a value");
    if (status_.is_ok()) status_ = Status(StatusCode::kInternal, "Result built from OK status");
  }
  Result(const Result& o) : status_(o.status_), has_value_(o.has_value_) {
    if (has_value_) new (&storage_) T(o.ref());
  }
  Result(Result&& o) noexcept(std::is_nothrow_move_constructible<T>::value)
      : status_(std::move(o.status_)), has_value_(o.has_value_) {
    if (has_value_) new (&storage_) T(std::move(o.ref()));
  }
  Result& operator=(Result o) {
    destroy();
    status_ = std::move(o.status_);
    has_value_ = o.has_value_;
    if (has_value_) new (&storage_) T(std::move(o.ref()));
    return *this;
  }
  ~Result() { destroy(); }

  bool is_ok() const { return has_value_; }
  explicit operator bool() const { return has_value_; }
  const Status& status() const { return status_; }

  T& value() & {
    assert(has_value_);
    return ref();
  }
  const T& value() const& {
    assert(has_value_);
    return ref();
  }
  T&& value() && {
    assert(has_value_);
    return std::move(ref());
  }
  T* operator->() { return &value(); }
  const T* operator->() const { return &value(); }
  T& operator*() & { return value(); }
  const T& operator*() const& { return value(); }

  T value_or(T fallback) const& { return has_value_ ? ref() : std::move(fallback); }

 private:
  T& ref() { return *std::launder(reinterpret_cast<T*>(&storage_)); }
  const T& ref() const { return *std::launder(reinterpret_cast<const T*>(&storage_)); }
  void destroy() {
    if (has_value_) ref().~T();
    has_value_ = false;
  }

  Status status_;
  bool has_value_ = false;
  typename std::aligned_storage<sizeof(T), alignof(T)>::type storage_;
};

}  // namespace ts

#define TS_CONCAT_INNER_(a, b) a##b
#define TS_CONCAT_(a, b) TS_CONCAT_INNER_(a, b)

// Return the Status from the enclosing function if `expr` (a Status) is not OK.
#define TS_RETURN_IF_ERROR(expr)              \
  do {                                        \
    ::ts::Status ts_status_tmp_ = (expr);     \
    if (!ts_status_tmp_.is_ok()) return ts_status_tmp_; \
  } while (0)

// TS_ASSIGN_OR_RETURN(auto x, make_x()); declares/assigns x, or returns the error.
#define TS_ASSIGN_OR_RETURN(lhs, expr) TS_ASSIGN_OR_RETURN_IMPL_(TS_CONCAT_(ts_result_, __LINE__), lhs, expr)
#define TS_ASSIGN_OR_RETURN_IMPL_(tmp, lhs, expr) \
  auto tmp = (expr);                              \
  if (!tmp.is_ok()) return tmp.status();          \
  lhs = std::move(tmp).value()
