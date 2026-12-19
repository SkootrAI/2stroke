#include "lm/upload.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

#if defined(__APPLE__) || defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace ts {
namespace lm {

namespace {

struct Slot {
  backend::Buffer buf;
  std::unique_ptr<backend::Event> done;
  bool used = false;
};

void release_mmap_pages(const void* ptr, size_t nbytes) {
#if defined(__APPLE__) || defined(__linux__)
  constexpr size_t kMinBytes = size_t{1} << 20;  // 1 MiB
  if (!ptr || nbytes < kMinBytes) return;
  static const size_t page_size = []() {
    const long ps = ::sysconf(_SC_PAGESIZE);
    return ps > 0 ? static_cast<size_t>(ps) : size_t{4096};
  }();
  const uintptr_t raw_start = reinterpret_cast<uintptr_t>(ptr);
  const uintptr_t raw_end = raw_start + nbytes;
  if (raw_end < raw_start) return;
  const uintptr_t aligned_start = (raw_start + page_size - 1) & ~(page_size - 1);
  const uintptr_t aligned_end = raw_end & ~(page_size - 1);
  if (aligned_end > aligned_start) {
    (void)::madvise(reinterpret_cast<void*>(aligned_start), static_cast<size_t>(aligned_end - aligned_start),
                    MADV_DONTNEED);
  }
#else
  (void)ptr;
  (void)nbytes;
#endif
}

Status copy_all(const weights::TensorPlan& plan, backend::Device& dev, backend::Stream& s, backend::Buffer* image,
                std::vector<Slot>& pool, const UploadOptions& o, UploadStats* st) {
  const size_t piece = o.piece_bytes;
  size_t next = 0;
  std::vector<uint8_t> group;  // one group of rows as stored
  for (const weights::PlanItem& i : plan.items) {
    const ItemLayout layout = o.layout ? o.layout(i) : ItemLayout();
    uint64_t step = piece / i.row_bytes;
    if (layout.rows > 0) {
      step = step / layout.rows * layout.rows;
      if (step == 0 || i.rows % layout.rows != 0)
        return resource_exhausted("tensor '%s': %llu rows of %llu bytes in groups of %llu, a piece has %zu bytes", i.src->name.c_str(),
                                  static_cast<unsigned long long>(i.rows), static_cast<unsigned long long>(i.row_bytes),
                                  static_cast<unsigned long long>(layout.rows), piece);
      group.resize(std::max<size_t>(group.size(), static_cast<size_t>(layout.rows * i.row_bytes)));
    }
    for (uint64_t r = 0; r < i.rows; r += step) {
      const uint64_t k = std::min(step, i.rows - r);
      Slot& slot = pool[next];
      next = (next + 1) % pool.size();
      if (slot.used) TS_RETURN_IF_ERROR(slot.done->synchronize());  // its last copy may still be in flight
      slot.used = false;
      if (layout.rows == 0) {
        TS_RETURN_IF_ERROR(weights::read_rows(i, r, k, slot.buf.as<uint8_t>()));
      } else {
        for (uint64_t g = 0; g < k; g += layout.rows) {
          TS_RETURN_IF_ERROR(weights::read_rows(i, r + g, layout.rows, group.data()));
          layout.place(group.data(), layout.rows, slot.buf.as<uint8_t>() + g * i.row_bytes);
        }
      }
      const size_t n = static_cast<size_t>(k * i.row_bytes);
      if (i.src && i.src->data) {
        release_mmap_pages(i.src->data + r * i.row_bytes, n);
      }
      TS_RETURN_IF_ERROR(dev.copy_to_device_async(*image, static_cast<size_t>(i.offset + r * i.row_bytes), slot.buf.data(), n, s));
      TS_RETURN_IF_ERROR(slot.done->record(s));
      slot.used = true;
      st->bytes += n;
      st->copies += 1;
    }
    if (i.src && i.src->data) {
      release_mmap_pages(i.src->data, static_cast<size_t>(i.src->nbytes));
    }
  }
  return Status::ok();
}

}  // namespace

Status upload_plan(const weights::TensorPlan& plan, backend::Device& dev, backend::Stream& s, backend::Buffer* image,
                   const UploadOptions& o, UploadStats* stats) {
  UploadStats local;
  UploadStats* st = stats ? stats : &local;
  *st = UploadStats();
  image->reset();
  if (plan.items.empty() || plan.total_bytes == 0) return invalid_argument("upload: an empty plan");
  if (o.pieces < 1 || o.piece_bytes == 0) return invalid_argument("upload: %d pieces of %zu bytes", o.pieces, o.piece_bytes);
  for (const weights::PlanItem& i : plan.items) {
    if (i.row_bytes == 0 || i.row_bytes > o.piece_bytes)
      return resource_exhausted("tensor '%s': a row has %llu bytes, a piece %zu", i.src->name.c_str(),
                                static_cast<unsigned long long>(i.row_bytes), o.piece_bytes);
    if (i.offset > plan.total_bytes || i.nbytes > plan.total_bytes - i.offset) return internal_error("upload: an item outside the image");
  }
  std::vector<Slot> pool(static_cast<size_t>(o.pieces));
  for (Slot& p : pool) {
    TS_ASSIGN_OR_RETURN(p.buf, dev.alloc(o.piece_bytes, backend::MemoryKind::kHostPinned));
    TS_ASSIGN_OR_RETURN(p.done, dev.create_event(false));
    st->pinned_bytes += o.piece_bytes;
  }
  TS_ASSIGN_OR_RETURN(backend::Buffer b, dev.alloc(static_cast<size_t>(plan.total_bytes)));
  const Status copied = copy_all(plan, dev, s, &b, pool, o, st);
  const Status y = s.synchronize();  // queued copies use the pool and the image
  TS_RETURN_IF_ERROR(copied);
  TS_RETURN_IF_ERROR(y);
  *image = std::move(b);
  return Status::ok();
}

}  // namespace lm
}  // namespace ts
