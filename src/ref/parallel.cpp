#include "ref/parallel.h"

#include <cstdlib>
#include <exception>

#include "core/log.h"

namespace ts {
namespace ref {

Pool::Pool(int threads) {
  if (threads <= 0) threads = static_cast<int>(std::thread::hardware_concurrency());
  if (threads <= 0) threads = 1;
  for (int i = 1; i < threads; ++i) workers_.emplace_back([this] { worker(); });
}

Pool::~Pool() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    stop_ = true;
  }
  cv_start_.notify_all();
  for (auto& t : workers_) t.join();
}

void Pool::run_items() {
  for (;;) {
    const int64_t i = next_.fetch_add(1, std::memory_order_relaxed);
    if (i >= n_) break;
    (*fn_)(i);
  }
}

void Pool::worker() {
  try {
    uint64_t seen = 0;
    for (;;) {
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_start_.wait(lk, [&] { return stop_ || generation_ != seen; });
        if (stop_) return;
        seen = generation_;
      }
      try {
        run_items();
      } catch (const std::exception& e) {
        TS_LOG_ERROR("ref::Pool: uncaught exception in worker: %s", e.what());
      } catch (...) {
        TS_LOG_ERROR("ref::Pool: unknown uncaught exception in worker");
      }
      {
        std::lock_guard<std::mutex> lk(mu_);
        if (--active_ == 0) cv_done_.notify_one();
      }
    }
  } catch (const std::exception& e) {
    TS_LOG_ERROR("ref::Pool: fatal uncaught exception in worker loop: %s", e.what());
  } catch (...) {
    TS_LOG_ERROR("ref::Pool: fatal unknown uncaught exception in worker loop");
  }
}

void Pool::parallel_for(int64_t n, const std::function<void(int64_t)>& fn) {
  if (n <= 0) return;
  if (n == 1 || workers_.empty()) {
    for (int64_t i = 0; i < n; ++i) fn(i);
    return;
  }
  {
    std::lock_guard<std::mutex> lk(mu_);
    fn_ = &fn;
    n_ = n;
    next_.store(0);
    active_ = static_cast<int>(workers_.size());
    ++generation_;
  }
  cv_start_.notify_all();
  run_items();
  std::unique_lock<std::mutex> lk(mu_);
  cv_done_.wait(lk, [&] { return active_ == 0; });
  fn_ = nullptr;
}

Pool& Pool::global() {
  static Pool pool([] {
    const char* s = std::getenv("TWOSTROKE_REF_THREADS");
    return s ? std::atoi(s) : 0;
  }());
  return pool;
}

}  // namespace ref
}  // namespace ts
