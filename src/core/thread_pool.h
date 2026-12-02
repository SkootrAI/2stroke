// A small fixed-size thread pool for host-side work (weight loading, tokenizing, image decode).
// Not for the per-token hot path: the device does that work.
#pragma once

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <functional>
#include <future>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

namespace ts {

class ThreadPool {
 public:
  // num_threads == 0 means std::thread::hardware_concurrency() (at least 1).
  explicit ThreadPool(size_t num_threads = 0);
  // Runs all queued tasks, then joins.
  ~ThreadPool();
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  size_t size() const { return workers_.size(); }

  // Queue fn; the future carries its return value or exception.
  template <typename F>
  auto submit(F&& fn) -> std::future<typename std::invoke_result<F>::type> {
    using R = typename std::invoke_result<F>::type;
    auto task = std::make_shared<std::packaged_task<R()>>(std::forward<F>(fn));
    std::future<R> fut = task->get_future();
    enqueue([task]() { (*task)(); });
    return fut;
  }

  // Calls fn(i) for i in [begin, end), split into chunks of about `grain` indices across the
  // pool, and the calling thread helps. Returns when all calls are done. fn must not throw.
  // Must not be called from inside a pool task (it could deadlock waiting on itself).
  void parallel_for(size_t begin, size_t end, const std::function<void(size_t)>& fn, size_t grain = 1);

  // Block until the queue is empty and no task is running.
  void wait_idle();

 private:
  void enqueue(std::function<void()> task);
  void worker_loop();

  std::vector<std::thread> workers_;
  std::deque<std::function<void()>> queue_;
  std::mutex mutex_;
  std::condition_variable work_cv_;
  std::condition_variable idle_cv_;
  size_t running_ = 0;
  bool stopping_ = false;
};

}  // namespace ts
