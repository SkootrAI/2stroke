// A minimal fork-join pool for the CPU reference: parallel_for over an index range with dynamic
// scheduling. Results never depend on the thread count: every index does its own fixed-order work.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace ts {
namespace ref {

class Pool {
 public:
  // threads == 0: hardware_concurrency.
  explicit Pool(int threads = 0);
  ~Pool();
  Pool(const Pool&) = delete;
  Pool& operator=(const Pool&) = delete;

  int size() const { return static_cast<int>(workers_.size()) + 1; }

  // Calls fn(i) for every i in [0, n). The calling thread takes part. Not reentrant.
  void parallel_for(int64_t n, const std::function<void(int64_t)>& fn);

  // Process-wide pool (size from TWOSTROKE_REF_THREADS, default hardware_concurrency).
  static Pool& global();

 private:
  void worker();
  void run_items();

  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable cv_start_, cv_done_;
  uint64_t generation_ = 0;
  int active_ = 0;
  bool stop_ = false;
  const std::function<void(int64_t)>* fn_ = nullptr;
  int64_t n_ = 0;
  std::atomic<int64_t> next_{0};
};

}  // namespace ref
}  // namespace ts
