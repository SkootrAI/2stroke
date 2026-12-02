#include "core/thread_pool.h"

#include <atomic>

namespace ts {

ThreadPool::ThreadPool(size_t num_threads) {
  if (num_threads == 0) num_threads = std::thread::hardware_concurrency();
  if (num_threads == 0) num_threads = 1;
  workers_.reserve(num_threads);
  for (size_t i = 0; i < num_threads; ++i) workers_.emplace_back([this] { worker_loop(); });
}

ThreadPool::~ThreadPool() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stopping_ = true;
  }
  work_cv_.notify_all();
  for (std::thread& t : workers_) t.join();
}

void ThreadPool::enqueue(std::function<void()> task) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    queue_.push_back(std::move(task));
  }
  work_cv_.notify_one();
}

void ThreadPool::worker_loop() {
  for (;;) {
    std::function<void()> task;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      work_cv_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
      if (queue_.empty()) return;  // stopping and drained
      task = std::move(queue_.front());
      queue_.pop_front();
      ++running_;
    }
    task();
    {
      std::lock_guard<std::mutex> lock(mutex_);
      --running_;
      if (running_ == 0 && queue_.empty()) idle_cv_.notify_all();
    }
  }
}

void ThreadPool::wait_idle() {
  std::unique_lock<std::mutex> lock(mutex_);
  idle_cv_.wait(lock, [this] { return running_ == 0 && queue_.empty(); });
}

void ThreadPool::parallel_for(size_t begin, size_t end, const std::function<void(size_t)>& fn, size_t grain) {
  if (end <= begin) return;
  if (grain == 0) grain = 1;
  const size_t chunks = (end - begin + grain - 1) / grain;

  // Shared counters live on this stack frame; we do not return until every helper is done.
  std::atomic<size_t> next{0};
  std::atomic<size_t> done{0};
  std::mutex m;
  std::condition_variable cv;

  auto run_chunks = [&]() {
    for (;;) {
      const size_t c = next.fetch_add(1);
      if (c >= chunks) return;
      const size_t lo = begin + c * grain;
      const size_t hi = lo + grain < end ? lo + grain : end;
      for (size_t i = lo; i < hi; ++i) fn(i);
      if (done.fetch_add(1) + 1 == chunks) {
        std::lock_guard<std::mutex> lock(m);
        cv.notify_all();
      }
    }
  };

  const size_t helpers = chunks - 1 < workers_.size() ? chunks - 1 : workers_.size();
  std::atomic<size_t> helpers_exited{0};
  for (size_t h = 0; h < helpers; ++h) {
    enqueue([&]() {
      run_chunks();
      std::lock_guard<std::mutex> lock(m);
      helpers_exited.fetch_add(1);
      cv.notify_all();
    });
  }
  run_chunks();
  std::unique_lock<std::mutex> lock(m);
  cv.wait(lock, [&] { return done.load() == chunks && helpers_exited.load() == helpers; });
}

}  // namespace ts
