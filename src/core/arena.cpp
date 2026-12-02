#include "core/arena.h"

#include <cassert>
#include <cstdlib>

namespace ts {

Arena::Arena(size_t block_size) : block_size_(block_size < 256 ? 256 : block_size) {}

Arena::~Arena() { release(); }

void Arena::add_block(size_t min_size) {
  const size_t size = min_size > block_size_ ? min_size : block_size_;
  // max_align_t alignment from operator new; larger alignments are handled by padding.
  auto* data = static_cast<uint8_t*>(::operator new(size));
  blocks_.push_back(Block{data, size, 0});
}

void* Arena::alloc(size_t size, size_t align) {
  assert(align != 0 && (align & (align - 1)) == 0 && "alignment must be a power of two");
  if (size == 0) size = 1;
  // Try the current block, then any later (reset) blocks that fit.
  while (current_ < blocks_.size()) {
    Block& b = blocks_[current_];
    const uintptr_t base = reinterpret_cast<uintptr_t>(b.data);
    const uintptr_t at = (base + b.used + (align - 1)) & ~(static_cast<uintptr_t>(align) - 1);
    const size_t offset = static_cast<size_t>(at - base);
    if (offset <= b.size && size <= b.size - offset) {
      b.used = offset + size;
      return b.data + offset;
    }
    ++current_;
    if (current_ < blocks_.size()) blocks_[current_].used = 0;
  }
  if (size > SIZE_MAX - align) throw std::bad_alloc();
  add_block(size + align);
  current_ = blocks_.size() - 1;
  return alloc(size, align);
}

Arena::Mark Arena::mark() const {
  if (blocks_.empty()) return Mark{};
  return Mark{current_, blocks_[current_].used};
}

void Arena::rewind(Mark m) {
  if (blocks_.empty()) return;
  assert(m.block <= current_);
  current_ = m.block;
  blocks_[current_].used = m.offset;
}

void Arena::reset() {
  current_ = 0;
  if (!blocks_.empty()) blocks_[0].used = 0;
}

void Arena::release() {
  for (Block& b : blocks_) ::operator delete(b.data);
  blocks_.clear();
  current_ = 0;
}

size_t Arena::bytes_used() const {
  size_t total = 0;
  for (size_t i = 0; i < blocks_.size() && i <= current_; ++i) total += blocks_[i].used;
  return total;
}

size_t Arena::bytes_reserved() const {
  size_t total = 0;
  for (const Block& b : blocks_) total += b.size;
  return total;
}

}  // namespace ts
