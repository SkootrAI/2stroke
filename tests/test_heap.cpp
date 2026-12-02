// The heap keeps freed memory mapped (core/heap.h).
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "core/heap.h"
#include "core/test.h"

#if defined(__GLIBC__)
#include <malloc.h>
#endif

#if defined(__GLIBC__) && !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
namespace {
int map_lines_and_heap(size_t* heap) {
  int n = 0;
  char line[512];
  FILE* f = std::fopen("/proc/self/maps", "r");
  if (!f) return -1;
  while (std::fgets(line, sizeof(line), f)) {
    ++n;
    unsigned long a = 0, b = 0;
    if (std::strstr(line, "[heap]") && std::sscanf(line, "%lx-%lx", &a, &b) == 2) *heap = b - a;
  }
  std::fclose(f);
  return n;
}
void churn() {
  for (int i = 0; i < 50; ++i)
    for (size_t n : {size_t{800256}, size_t{12804096}}) {
      std::vector<char> v(n, 1);
      volatile char c = v[n / 2];
      (void)c;
    }
}
}  // namespace

TEST(heap_keeps_freed_memory_mapped) {
  if (!ts::keep_heap_mapped()) SKIP("TWOSTROKE_HEAP_KEEP=0");
  churn();
  std::thread(churn).join();
  size_t h0 = 0, h1 = 0;
  const int m0 = map_lines_and_heap(&h0);
  for (int k = 0; k < 10; ++k) {
    churn();
    const int m1 = map_lines_and_heap(&h1);
    CHECK_EQ(m1, m0);
    CHECK_EQ(h1, h0);
  }
  // The large blocks came from the arena and stay there. When the program break cannot grow (another mapping sits above
  // it), glibc extends the main arena with a mapping that is not "[heap]", so the arena counts, not the "[heap]" line.
  const struct mallinfo2 mi = mallinfo2();
  CHECK_GE(mi.arena, size_t{12804096});
  CHECK_EQ(mi.hblks, size_t{0});
}

// Large blocks from several threads come from the one arena: no new mappings beside the stacks.
TEST(heap_threads_share_the_arena) {
  if (!ts::keep_heap_mapped()) SKIP("TWOSTROKE_HEAP_KEEP=0");
  std::vector<std::thread> t;
  for (int i = 0; i < 4; ++i) t.emplace_back(churn);
  for (auto& x : t) x.join();
  t.clear();
  size_t h0 = 0, h1 = 0;
  const int m0 = map_lines_and_heap(&h0);
  for (int i = 0; i < 4; ++i) t.emplace_back(churn);
  for (auto& x : t) x.join();
  const int m1 = map_lines_and_heap(&h1);
  CHECK_LE(m1, m0);
  CHECK_GE(h1, h0);
}
#endif
