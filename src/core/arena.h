// Arena (bump) allocator for host memory with short, shared lifetimes: per-step scratch, parse
// trees, temporary index lists. Allocation is a pointer bump; everything is freed at once by
// reset(), or back to a mark() by rewind(). Destructors of objects placed here are NOT run, so only
// put trivially destructible types in it (enforced for make<T> / alloc_array<T>).
// Not thread-safe: use one arena per thread.
#pragma once

#include <cstddef>
#include <cstdint>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

namespace ts {

class Arena {
 public:
  // block_size: size of each underlying block; larger requests get a dedicated block.
  explicit Arena(size_t block_size = 64 * 1024);
  ~Arena();
  Arena(const Arena&) = delete;
  Arena& operator=(const Arena&) = delete;

  // Returns memory aligned to `align` (a power of two). Never returns null for size > 0
  // (throws std::bad_alloc like operator new when the system is out of memory).
  // size == 0 returns a valid, unique-enough non-null pointer that must not be dereferenced.
  void* alloc(size_t size, size_t align = alignof(std::max_align_t));

  template <typename T, typename... Args>
  T* make(Args&&... args) {
    static_assert(std::is_trivially_destructible<T>::value, "Arena does not run destructors");
    return new (alloc(sizeof(T), alignof(T))) T(std::forward<Args>(args)...);
  }

  // Uninitialised-but-value-constructed array of n T.
  template <typename T>
  T* alloc_array(size_t n) {
    static_assert(std::is_trivially_destructible<T>::value, "Arena does not run destructors");
    if (n > SIZE_MAX / sizeof(T)) throw std::bad_alloc();
    T* p = static_cast<T*>(alloc(n * sizeof(T), alignof(T)));
    for (size_t i = 0; i < n; ++i) new (p + i) T();
    return p;
  }

  struct Mark {
    size_t block = 0;
    size_t offset = 0;
  };
  Mark mark() const;
  // Free everything allocated after `m` (blocks are kept for reuse).
  void rewind(Mark m);
  // Free everything; keeps the blocks for reuse.
  void reset();
  // Return all blocks to the system.
  void release();

  size_t bytes_used() const;      // sum of live allocations including alignment padding
  size_t bytes_reserved() const;  // sum of block sizes held

 private:
  struct Block {
    uint8_t* data;
    size_t size;
    size_t used;
  };
  void add_block(size_t min_size);

  size_t block_size_;
  std::vector<Block> blocks_;
  size_t current_ = 0;  // index of the block being filled
};

}  // namespace ts
