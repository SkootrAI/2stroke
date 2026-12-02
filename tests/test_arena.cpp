#include <cstdint>
#include <cstring>

#include "core/arena.h"
#include "core/test.h"

TEST(arena_alignment_and_distinct) {
  ts::Arena a(1024);
  void* prev = nullptr;
  for (size_t align : {1u, 2u, 4u, 8u, 16u, 64u, 256u}) {
    void* p = a.alloc(3, align);
    REQUIRE(p != nullptr);
    CHECK_EQ(reinterpret_cast<uintptr_t>(p) % align, 0u);
    CHECK(p != prev);
    prev = p;
  }
}

TEST(arena_many_blocks_and_large) {
  ts::Arena a(256);
  std::vector<uint8_t*> ptrs;
  for (int i = 0; i < 1000; ++i) {
    auto* p = static_cast<uint8_t*>(a.alloc(100, 8));
    std::memset(p, i & 0xff, 100);
    ptrs.push_back(p);
  }
  for (int i = 0; i < 1000; ++i) CHECK_EQ(static_cast<int>(ptrs[i][99]), i & 0xff);
  auto* big = static_cast<uint8_t*>(a.alloc(1 << 20, 64));
  std::memset(big, 1, 1 << 20);
  CHECK_GE(a.bytes_reserved(), static_cast<size_t>(1 << 20));
  CHECK_GE(a.bytes_used(), static_cast<size_t>(1000 * 100 + (1 << 20)));
}

TEST(arena_reset_reuses_memory) {
  ts::Arena a(4096);
  void* first = a.alloc(64);
  for (int i = 0; i < 200; ++i) a.alloc(64);
  const size_t reserved = a.bytes_reserved();
  a.reset();
  CHECK_EQ(a.bytes_used(), 0u);
  CHECK_EQ(a.alloc(64), first);
  for (int i = 0; i < 200; ++i) a.alloc(64);
  CHECK_EQ(a.bytes_reserved(), reserved);  // no new blocks needed
  a.release();
  CHECK_EQ(a.bytes_reserved(), 0u);
}

TEST(arena_mark_rewind) {
  ts::Arena a(512);
  a.alloc(100);
  const ts::Arena::Mark m = a.mark();
  const size_t used = a.bytes_used();
  void* p = a.alloc(32);
  for (int i = 0; i < 50; ++i) a.alloc(100);  // spills into new blocks
  a.rewind(m);
  CHECK_EQ(a.bytes_used(), used);
  CHECK_EQ(a.alloc(32), p);
}

TEST(arena_make_and_array) {
  struct Pod {
    int a;
    float b;
  };
  ts::Arena a;
  Pod* p = a.make<Pod>(Pod{3, 1.5f});
  CHECK_EQ(p->a, 3);
  CHECK_NEAR(p->b, 1.5, 0);
  int* arr = a.alloc_array<int>(1000);
  long sum = 0;
  for (int i = 0; i < 1000; ++i) sum += arr[i];
  CHECK_EQ(sum, 0);  // value-initialised
  CHECK(a.alloc(0) != nullptr);
}
