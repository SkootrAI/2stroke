// Backend tests on real devices. Every test runs on each visible device (select with
// HIP_VISIBLE_DEVICES). Run under flock /tmp/2stroke-gpu<N>.lock.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

#include "backend/backend.h"
#include "core/test.h"
#include "kernels/smoke.h"

using namespace ts::backend;

namespace {

Backend* backend_or_null() {
  static auto backend = create_default_backend();
  return backend.is_ok() ? backend->get() : nullptr;
}

void for_each_device(const std::function<void(Device&)>& fn) {
  Backend* b = backend_or_null();
  if (!b) SKIP("no GPU backend");
  for (int i = 0; i < b->device_count(); ++i) {
    auto dev = b->open_device(i);
    REQUIRE_OK(dev);
    fn(**dev);
  }
}

}  // namespace

TEST(gpu_device_info) {
  for_each_device([](Device& d) {
    const DeviceInfo& info = d.info();
    CHECK(!info.name.empty());
    CHECK(info.arch.rfind("gfx", 0) == 0 || info.arch.rfind("sm_", 0) == 0 || info.arch.rfind("apple_", 0) == 0);
    CHECK(info.arch.find(':') == std::string::npos);
    CHECK_GT(info.compute_units, 0);
    CHECK_EQ(info.warp_size, 32);
    CHECK_GT(info.total_memory, static_cast<size_t>(1) << 30);
    size_t free_b = 0, total_b = 0;
    CHECK_OK(d.memory_usage(&free_b, &total_b));
    CHECK_GT(free_b, 0u);
    CHECK_LE(free_b, total_b);
  });
}

TEST(gpu_buffers_and_copies) {
  for_each_device([](Device& d) {
    const size_t n = 1 << 16;
    std::vector<float> host(n), back(n, -1.0f);
    for (size_t i = 0; i < n; ++i) host[i] = static_cast<float>(i) * 0.5f;
    auto a = d.alloc(n * sizeof(float));
    auto b = d.alloc(n * sizeof(float));
    REQUIRE_OK(a);
    REQUIRE_OK(b);
    CHECK_OK(d.copy_to_device(*a, 0, host.data(), n * sizeof(float)));
    CHECK_OK(d.copy_device(*b, 0, *a, 0, n * sizeof(float)));
    CHECK_OK(d.copy_to_host(back.data(), *b, 0, n * sizeof(float)));
    CHECK(back == host);
    // Offsets and range checks.
    float four[4] = {0, 0, 0, 0};
    CHECK_OK(d.copy_to_host(four, *a, 8 * sizeof(float), sizeof(four)));
    CHECK_EQ(four[0], 4.0f);
    CHECK(d.copy_to_host(four, *a, n * sizeof(float) - 4, sizeof(four)).code() == ts::StatusCode::kOutOfRange);
    CHECK(!d.alloc(0).is_ok());
    // Move semantics.
    Buffer moved = std::move(*a);
    CHECK(moved.valid());
    CHECK(!a->valid());
    moved.reset();
    CHECK(!moved.valid());
  });
}

TEST(gpu_pinned_async_and_events) {
  for_each_device([](Device& d) {
    const size_t n = 1 << 20;
    auto pinned = d.alloc(n * sizeof(float), MemoryKind::kHostPinned);
    auto dev = d.alloc(n * sizeof(float));
    auto stream = d.create_stream();
    auto e0 = d.create_event();
    auto e1 = d.create_event();
    REQUIRE_OK(pinned);
    REQUIRE_OK(dev);
    REQUIRE_OK(stream);
    REQUIRE_OK(e0);
    REQUIRE_OK(e1);
    float* p = pinned->as<float>();
    for (size_t i = 0; i < n; ++i) p[i] = 1.0f;
    Stream& s = **stream;
    CHECK_OK((*e0)->record(s));
    CHECK_OK(d.copy_to_device_async(*dev, 0, p, n * sizeof(float), s));
    CHECK_OK(ts::kernels::scale_bias(s, dev->as<float>(), n, 3.0f, 1.0f));
    CHECK_OK(d.copy_to_host_async(p, *dev, 0, n * sizeof(float), s));
    CHECK_OK((*e1)->record(s));
    CHECK_OK((*e1)->synchronize());
    CHECK((*e1)->done());
    CHECK(s.idle());
    auto ms = (*e1)->elapsed_ms_since(**e0);
    REQUIRE_OK(ms);
    CHECK_GT(*ms, 0.0f);
    CHECK_LT(*ms, 5000.0f);
    int wrong = 0;
    for (size_t i = 0; i < n; ++i) wrong += p[i] != 4.0f;
    CHECK_EQ(wrong, 0);
    auto no_timing = d.create_event(false);
    REQUIRE_OK(no_timing);
    CHECK_OK((*no_timing)->record(s));
    CHECK_OK((*no_timing)->synchronize());
    CHECK(!(*no_timing)->elapsed_ms_since(**e0).is_ok());
    // A failed API call must not make the next launch report its error.
    CHECK_OK(ts::kernels::scale_bias(s, dev->as<float>(), n, 1.0f, 0.0f));
    CHECK_OK(s.synchronize());
  });
}

TEST(gpu_vector_add) {
  for_each_device([](Device& d) {
    const size_t n = (1 << 22) + 13;  // not a multiple of the block size
    std::vector<float> a(n), b(n), c(n);
    for (size_t i = 0; i < n; ++i) {
      a[i] = static_cast<float>(i % 1000);
      b[i] = 0.25f * static_cast<float>(i % 17);
    }
    auto da = d.alloc(n * 4), db = d.alloc(n * 4), dc = d.alloc(n * 4);
    auto stream = d.create_stream();
    REQUIRE_OK(da);
    REQUIRE_OK(db);
    REQUIRE_OK(dc);
    REQUIRE_OK(stream);
    CHECK_OK(d.copy_to_device(*da, 0, a.data(), n * 4));
    CHECK_OK(d.copy_to_device(*db, 0, b.data(), n * 4));
    CHECK_OK(ts::kernels::vector_add(**stream, da->as<float>(), db->as<float>(), dc->as<float>(), n));
    CHECK_OK((*stream)->synchronize());
    CHECK_OK(d.copy_to_host(c.data(), *dc, 0, n * 4));
    int wrong = 0;
    for (size_t i = 0; i < n; ++i) wrong += c[i] != a[i] + b[i];
    CHECK_EQ(wrong, 0);
  });
}

TEST(gpu_read_sum_matches_host) {
  for_each_device([](Device& d) {
    const size_t n = 1 << 22;
    auto src = d.alloc(n * 4);
    const uint32_t blocks = ts::kernels::read_bandwidth_blocks(d.info());
    auto partials = d.alloc(blocks * 4);
    auto stream = d.create_stream();
    REQUIRE_OK(src);
    REQUIRE_OK(partials);
    REQUIRE_OK(stream);
    // ramp of small integers repeated -> exact float sums per block are not needed; compare total.
    CHECK_OK(ts::kernels::fill_ramp(**stream, src->as<float>(), n, 1.0f, 0.0f));
    CHECK_OK(ts::kernels::read_sum(**stream, src->as<float>(), n, partials->as<float>(), blocks));
    CHECK_OK((*stream)->synchronize());
    std::vector<float> host(blocks);
    CHECK_OK(d.copy_to_host(host.data(), *partials, 0, blocks * 4));
    double total = 0;
    for (float v : host) total += v;
    CHECK_NEAR(total, static_cast<double>(n), 0.5);
    CHECK(!ts::kernels::read_sum(**stream, src->as<float>(), n - 1, partials->as<float>(), blocks).is_ok());
  });
}

TEST(gpu_launch_from_another_thread) {
  // The scheduler launches from its own thread. A new thread starts on device 0; TS_LAUNCH must
  // switch to the stream's device (the runtime rejects a launch on another device's stream).
  for_each_device([](Device& d) {
    const size_t n = 1 << 16;
    auto buf = d.alloc(n * 4);
    auto stream = d.create_stream();
    REQUIRE_OK(buf);
    REQUIRE_OK(stream);
    ts::Status launch, sync;
    std::thread t([&] {
      launch = ts::kernels::fill_ramp(**stream, buf->as<float>(), n, 2.0f, 0.0f);
      sync = (*stream)->synchronize();
    });
    t.join();
    CHECK_OK(launch);
    CHECK_OK(sync);
    std::vector<float> host(n);
    CHECK_OK(d.copy_to_host(host.data(), *buf, 0, n * 4));
    int wrong = 0;
    for (float x : host) wrong += x != 2.0f;
    CHECK_EQ(wrong, 0);
  });
}

TEST(gpu_half_bf16_roundtrip) {
  // Values exactly representable in both formats come back unchanged; others are rounded to
  // nearest (half: 11-bit significand, bf16: 8-bit).
  const std::vector<float> in = {0.0f, 1.0f, -2.5f, 0.15625f, 1024.0f, 65504.0f, 1.0f / 3.0f, 3.0e5f};
  for_each_device([&](Device& d) {
    const size_t n = in.size();
    auto din = d.alloc(n * 4), dh = d.alloc(n * 4), db = d.alloc(n * 4);
    auto stream = d.create_stream();
    REQUIRE_OK(din);
    REQUIRE_OK(dh);
    REQUIRE_OK(db);
    REQUIRE_OK(stream);
    CHECK_OK(d.copy_to_device(*din, 0, in.data(), n * 4));
    CHECK_OK(ts::kernels::half_bf16_roundtrip(**stream, din->as<float>(), dh->as<float>(), db->as<float>(), n));
    CHECK_OK((*stream)->synchronize());
    std::vector<float> h(n), b(n);
    CHECK_OK(d.copy_to_host(h.data(), *dh, 0, n * 4));
    CHECK_OK(d.copy_to_host(b.data(), *db, 0, n * 4));
    for (size_t i = 0; i < 5; ++i) {
      CHECK_EQ(h[i], in[i]);
      CHECK_EQ(b[i], in[i]);
    }
    CHECK_EQ(h[5], 65504.0f);                    // largest finite half
    CHECK_NEAR(h[6], 1.0 / 3.0, 1.0 / 3.0 * 1e-3);  // half rel. error <= 2^-11
    CHECK_NEAR(b[6], 1.0 / 3.0, 1.0 / 3.0 * 4e-3);  // bf16 rel. error <= 2^-8
    CHECK(std::isinf(h[7]));                     // overflows half
    CHECK_NEAR(b[7], 3.0e5, 3.0e5 * 4e-3);       // fits bf16
  });
}

TEST(gpu_graph_capture_replay) {
  for_each_device([](Device& d) {
    const size_t n = 4096;
    auto buf = d.alloc(n * 4);
    auto stream = d.create_stream();
    REQUIRE_OK(buf);
    REQUIRE_OK(stream);
    Stream& s = **stream;
    CHECK_OK(ts::kernels::fill_ramp(s, buf->as<float>(), n, 0.0f, 0.0f));
    CHECK_OK(s.synchronize());
    // Graph: x = x*2 + 1, then x = x + 3  (two kernel nodes).
    REQUIRE_OK(s.begin_capture());
    CHECK_OK(ts::kernels::scale_bias(s, buf->as<float>(), n, 2.0f, 1.0f));
    CHECK_OK(ts::kernels::scale_bias(s, buf->as<float>(), n, 1.0f, 3.0f));
    auto graph = s.end_capture();
    REQUIRE_OK(graph);
    CHECK_EQ((*graph)->node_count(), 2u);
    // Captured work did not run.
    float v = -1.0f;
    CHECK_OK(d.copy_to_host(&v, *buf, 0, 4));
    CHECK_EQ(v, 0.0f);
    // Replay three times: 0 -> 4 -> 12 -> 28.
    for (int i = 0; i < 3; ++i) CHECK_OK((*graph)->launch(s));
    CHECK_OK(s.synchronize());
    std::vector<float> host(n);
    CHECK_OK(d.copy_to_host(host.data(), *buf, 0, n * 4));
    int wrong = 0;
    for (float x : host) wrong += x != 28.0f;
    CHECK_EQ(wrong, 0);
  });
}

// Copies of pageable memory of many sizes: every byte, odd sizes and offsets, both ways, repeated
// so that a copy that returned before its piece was done would mix pieces.
TEST(gpu_blocking_copies) {
  for_each_device([](Device& d) {
    const size_t cap = (size_t{9} << 20) + 64;
    auto a = d.alloc(cap);
    REQUIRE_OK(a);
    const size_t sizes[] = {16383, 16384, 16385, (size_t{4} << 20) - 1, size_t{4} << 20, (size_t{4} << 20) + 1, size_t{9} << 20};
    uint32_t x = 1;
    for (int round = 0; round < 3; ++round)
      for (size_t n : sizes)
        for (size_t off : {size_t{0}, size_t{13}}) {
          std::vector<uint8_t> src(n), dst(n + 1, 0xEE);
          for (auto& v : src) v = static_cast<uint8_t>((x = x * 1664525u + 1013904223u) >> 24);
          REQUIRE_OK(d.copy_to_device(*a, off, src.data(), n));
          REQUIRE_OK(d.copy_to_host(dst.data(), *a, off, n));
          CHECK(std::equal(src.begin(), src.end(), dst.begin()));
          CHECK_EQ(static_cast<int>(dst[n]), 0xEE);
        }
  });
}

#if defined(__APPLE__)
#include <mach/mach.h>
#endif

// Host memory kept per blocking copy. On the null stream, ROCm 7.1 kept about 900 bytes for each
// copy until the process ended: these 40,000 copies would keep about 35 MB. The bar is 2 MB.
static long anon_kb() {
#if defined(__APPLE__)
  mach_task_basic_info_data_t info{};
  mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
  if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS)
    return -1;
  return static_cast<long>(info.resident_size / 1024);
#else
  FILE* f = std::fopen("/proc/self/status", "r");
  if (f == nullptr) return -1;
  char line[256];
  long kb = -1;
  while (std::fgets(line, sizeof line, f))
    if (std::strncmp(line, "RssAnon:", 8) == 0) kb = std::atol(line + 8);
  std::fclose(f);
  return kb;
#endif
}

TEST(gpu_blocking_copies_keep_no_memory) {
  for_each_device([](Device& d) {
    auto a = d.alloc(4096);
    REQUIRE_OK(a);
    uint32_t v[16] = {7};
    for (int i = 0; i < 2000; ++i) REQUIRE_OK(d.copy_to_device(*a, 0, v, sizeof v));  // warm the runtime
    const long before = anon_kb();
    REQUIRE(before > 0);
    for (int i = 0; i < 20000; ++i) {
      REQUIRE_OK(d.copy_to_device(*a, 0, v, sizeof v));
      REQUIRE_OK(d.copy_to_host(v, *a, 0, sizeof v));
    }
    const long grown = anon_kb() - before;
    CHECK(grown < 2048);
  });
}
