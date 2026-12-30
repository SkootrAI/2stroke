#include <atomic>
#include <stdexcept>
#include <vector>

#include "core/test.h"
#include "core/thread_pool.h"

TEST(thread_pool_submit_futures) {
  ts::ThreadPool pool(4);
  CHECK_EQ(pool.size(), 4u);
  std::vector<std::future<int>> futs;
  for (int i = 0; i < 100; ++i) futs.push_back(pool.submit([i] { return i * i; }));
  long sum = 0;
  for (auto& f : futs) sum += f.get();
  CHECK_EQ(sum, 328350L);
}

TEST(thread_pool_exception_in_future) {
  ts::ThreadPool pool(2);
  auto f = pool.submit([]() -> int { throw std::runtime_error("bad"); });
  bool threw = false;
  try {
    (void)f.get();
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHECK(threw);
  CHECK_EQ(pool.submit([] { return 5; }).get(), 5);  // pool still works
}

TEST(thread_pool_parallel_for_covers_range) {
  ts::ThreadPool pool(8);
  for (size_t grain : {1u, 7u, 64u, 5000u}) {
    std::vector<std::atomic<int>> hits(10007);
    for (auto& h : hits) h.store(0);
    pool.parallel_for(0, hits.size(), [&](size_t i) { hits[i].fetch_add(1); }, grain);
    int bad = 0;
    for (auto& h : hits) bad += h.load() != 1;
    CHECK_EQ(bad, 0);
  }
  int calls = 0;
  pool.parallel_for(5, 5, [&](size_t) { ++calls; });
  CHECK_EQ(calls, 0);
}

TEST(thread_pool_wait_idle_and_destructor_drains) {
  std::atomic<int> done{0};
  {
    ts::ThreadPool pool(3);
    for (int i = 0; i < 50; ++i) pool.submit([&] { done.fetch_add(1); });
    pool.wait_idle();
    CHECK_EQ(done.load(), 50);
    for (int i = 0; i < 50; ++i) pool.submit([&] { done.fetch_add(1); });
  }
  CHECK_EQ(done.load(), 100);
}
