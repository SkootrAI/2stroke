// Monotonic host time. For device time use backend Events.
#pragma once

#include <chrono>
#include <cstdint>

namespace ts {

// Nanoseconds on the monotonic (steady) clock. Only differences are meaningful.
inline int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

class Timer {
 public:
  Timer() : start_(now_ns()) {}
  void reset() { start_ = now_ns(); }
  int64_t elapsed_ns() const { return now_ns() - start_; }
  double elapsed_us() const { return static_cast<double>(elapsed_ns()) * 1e-3; }
  double elapsed_ms() const { return static_cast<double>(elapsed_ns()) * 1e-6; }
  double elapsed_s() const { return static_cast<double>(elapsed_ns()) * 1e-9; }

 private:
  int64_t start_;
};

}  // namespace ts
