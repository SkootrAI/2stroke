#include "core/heap.h"

#include <cstdlib>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace ts {

bool keep_heap_mapped() {
  static const bool on = [] {
    const char* e = std::getenv("TWOSTROKE_HEAP_KEEP");
    if (e && e[0] == '0' && e[1] == 0) return false;
#if defined(__GLIBC__)
    // M_TRIM_THRESHOLD -1: never trim. One arena: the other arenas unmap whole heaps when they are empty.
    return mallopt(M_MMAP_MAX, 0) == 1 && mallopt(M_TRIM_THRESHOLD, -1) == 1 && mallopt(M_TOP_PAD, 256 << 20) == 1 &&
           mallopt(M_ARENA_MAX, 1) == 1;
#else
    return false;
#endif
  }();
  return on;
}

}  // namespace ts
