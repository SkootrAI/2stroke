// The host backend itself: work is deferred, captures refuse what a real one refuses, and misuse is counted.
#include <string>
#include <vector>

#include "backend/host/host_backend.h"
#include "core/test.h"

using namespace ts;
using namespace ts::backend;
using namespace ts::backend::host;

TEST(host_work_is_deferred_until_synchronize) {
  auto d = create_host_device();
  auto s = std::move(d->create_stream()).value();
  auto b = std::move(d->alloc(64)).value();
  CHECK_EQ(b.as<uint8_t>()[0], 0xCD);  // new memory is not zero
  CHECK_EQ(reinterpret_cast<uintptr_t>(b.data()) % 256, 0u);
  CHECK_OK(d->fill_bytes_async(b, 0, 7, 64, *s));
  CHECK(!s->idle());
  CHECK_EQ(b.as<uint8_t>()[0], 0xCD);
  CHECK_OK(s->synchronize());
  CHECK_EQ(b.as<uint8_t>()[0], 7);
  CHECK_EQ(d->violations(), 0u);
}

TEST(host_thread_mode_runs_in_order) {
  HostOptions o;
  o.exec = Exec::kThread;
  auto d = create_host_device(o);
  auto s = std::move(d->create_stream()).value();
  auto b = std::move(d->alloc(8)).value();
  int64_t* p = b.as<int64_t>();
  CHECK_OK(d->fill_bytes_async(b, 0, 0, 8, *s));
  for (int i = 0; i < 1000; ++i) CHECK_OK(enqueue(*s, "step", [p, i] { *p = *p * 3 % 1000003 + i; }));
  CHECK_OK(s->synchronize());
  int64_t want = 0;
  for (int i = 0; i < 1000; ++i) want = want * 3 % 1000003 + i;
  CHECK_EQ(*p, want);
}

TEST(host_capture_records_and_replays) {
  auto d = create_host_device();
  auto s = std::move(d->create_stream()).value();
  auto b = std::move(d->alloc(4)).value();
  int32_t* p = b.as<int32_t>();
  CHECK_OK(d->fill_bytes_async(b, 0, 0, 4, *s));
  CHECK_OK(s->begin_capture());
  CHECK_OK(enqueue(*s, "inc", [p] { *p += 1; }));
  auto g = std::move(s->end_capture()).value();
  CHECK_EQ(g->node_count(), 1u);
  void* h = s->native_handle();
  CHECK_OK(g->launch(*s));
  CHECK_OK(s->recycle());
  CHECK(s->native_handle() != h);
  CHECK_OK(g->launch(*s));
  CHECK_OK(s->synchronize());
  CHECK_EQ(*p, 2);
  CHECK_EQ(d->violations(), 0u);
}

TEST(host_capture_refuses_alloc_sync_and_blocking_copies) {
  auto d = create_host_device();
  auto s = std::move(d->create_stream()).value();
  auto b = std::move(d->alloc(4)).value();
  int x = 0;
  CHECK_OK(s->begin_capture());
  CHECK(!d->alloc(4).is_ok());
  CHECK(!s->synchronize().is_ok());
  CHECK(!d->copy_to_host(&x, b, 0, 4).is_ok());
  CHECK(!d->copy_to_device(b, 0, &x, 4).is_ok());
  CHECK(!s->recycle().is_ok());
  CHECK(s->end_capture().is_ok());
  CHECK_EQ(d->violations(), 5u);
  CHECK_OK(s->synchronize());
}

TEST(host_counts_misuse) {
  auto d = create_host_device();
  auto s = std::move(d->create_stream()).value();
  auto b = std::move(d->alloc(4)).value();
  auto pinned = std::move(d->alloc(4, MemoryKind::kHostPinned)).value();
  int x = 0;
  CHECK_OK(d->copy_to_host_async(pinned.data(), b, 0, 4, *s));
  CHECK_EQ(d->violations(), 0u);
  CHECK_OK(d->copy_to_host_async(&x, b, 0, 4, *s));  // pageable
  CHECK_EQ(d->violations(), 1u);
  CHECK_OK(d->copy_to_host(&x, b, 0, 4));  // blocking, work in flight
  CHECK_EQ(d->violations(), 2u);
  CHECK_OK(s->synchronize());
  CHECK_OK(s->begin_capture());
  auto g = std::move(s->end_capture()).value();
  CHECK_OK(g->launch(*s));
  g.reset();  // in flight
  CHECK_EQ(d->violations(), 3u);
  CHECK_OK(s->synchronize());
  CHECK_OK(d->copy_to_device_async(b, 0, pinned.data(), 4, *s));
  *pinned.as<int32_t>() = 77;  // too early
  CHECK_OK(s->synchronize());
  CHECK_EQ(d->violations(), 4u);
  CHECK(!d->copy_to_host(&x, b, 2, 4).is_ok());  // out of range
  CHECK_EQ(d->violations(), 4u);
}

TEST(host_planned_faults_and_memory_limit) {
  HostOptions o;
  o.total_memory = 1000;
  auto d = create_host_device(o);
  auto s = std::move(d->create_stream()).value();
  auto b = std::move(d->alloc(600)).value();
  CHECK(d->alloc(600).status().code() == StatusCode::kResourceExhausted);
  size_t free_b = 0;
  CHECK_OK(d->memory_usage(&free_b, nullptr));
  CHECK_EQ(free_b, 400u);
  d->fail(Op::kFillAsync, 2);
  CHECK_OK(d->fill_bytes_async(b, 0, 1, 4, *s));
  CHECK(!d->fill_bytes_async(b, 0, 1, 4, *s).is_ok());
  CHECK_OK(d->fill_bytes_async(b, 0, 1, 4, *s));
  CHECK_OK(s->synchronize());
  d->fail(Op::kExec);
  CHECK_OK(d->fill_bytes_async(b, 0, 2, 4, *s));  // the error comes with the synchronize, and stays
  CHECK(!s->synchronize().is_ok());
  CHECK(!s->synchronize().is_ok());
  b.reset();
  CHECK_EQ(d->live_buffers(), 0u);
}
