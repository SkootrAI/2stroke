#include "weights/loader.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>

#if defined(__APPLE__) || defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "core/thread_pool.h"
#include "core/timer.h"
#include "weights/inkling.h"

namespace ts {
namespace weights {

namespace {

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

// Copies [0, bytes) of the data section into dst through two alternating pinned staging buffers.
// Waits for every queued copy before returning, also on error, so no copy outlives its staging
// buffer.
Status copy_pieces(backend::Device& device, const WeightFile& file, uint64_t bytes, const UploadOptions& options,
                   backend::Buffer& dst, uint64_t* copies) {
  TS_ASSIGN_OR_RETURN(std::unique_ptr<backend::Stream> stream, device.create_stream());
  const size_t piece = static_cast<size_t>(std::min<uint64_t>(options.piece_bytes, bytes));
  backend::Buffer staging[2];
  std::unique_ptr<backend::Event> done[2];
  for (int i = 0; i < 2; ++i) {
    TS_ASSIGN_OR_RETURN(staging[i], device.alloc(piece, backend::MemoryKind::kHostPinned));
    TS_ASSIGN_OR_RETURN(done[i], device.create_event(false));
  }
  ThreadPool pool(options.memcpy_threads > 1 ? static_cast<size_t>(options.memcpy_threads) : 1);
  const uint8_t* src = file.data_base();
  bool pending[2] = {false, false};
  uint64_t off = 0;
  int slot = 0;
  Status status;
  while (off < bytes && status.is_ok()) {
    const size_t n = static_cast<size_t>(std::min<uint64_t>(piece, bytes - off));
    if (pending[slot]) {
      status = done[slot]->synchronize();
      if (!status.is_ok()) break;
    }
    uint8_t* stage = staging[slot].as<uint8_t>();
    // Parallel memcpy (also faults the mapped file pages in from several threads).
    const size_t parts = pool.size();
    const size_t step = (n / parts + 4095) / 4096 * 4096;
    pool.parallel_for(0, parts, [&](size_t p) {
      const size_t b = p * step;
      if (b >= n) return;
      std::memcpy(stage + b, src + off + b, std::min(step, n - b));
    });
    release_mmap_pages(src + off, n);
    status = device.copy_to_device_async(dst, off, stage, n, *stream);
    if (status.is_ok()) status = done[slot]->record(*stream);
    pending[slot] = true;
    ++*copies;
    off += n;
    slot ^= 1;
  }
  const Status sync = stream->synchronize();
  return status.is_ok() ? sync : status;
}

}  // namespace

Result<backend::Buffer> upload_data(backend::Device& device, const WeightFile& file, const UploadOptions& options,
                                    UploadStats* stats) {
  if (!file.data_base()) return invalid_argument("upload_data: file is not open");
  if (options.piece_bytes < (1u << 20) || options.piece_bytes % kTensorAlign != 0)
    return invalid_argument("upload_data: piece_bytes must be >= 1 MiB and a multiple of %zu", kTensorAlign);
  const uint64_t bytes = options.include_vision ? file.data_bytes() : file.text_bytes();
  if (bytes == 0) return invalid_argument("upload_data: nothing to upload");
  UploadStats st;
  Timer timer;
  size_t free0 = 0, total = 0;
  TS_RETURN_IF_ERROR(device.memory_usage(&free0, &total));
  if (bytes > free0)
    return resource_exhausted("weights need %.2f GB, the device has %.2f GB free", static_cast<double>(bytes) / 1e9,
                              static_cast<double>(free0) / 1e9);

  TS_ASSIGN_OR_RETURN(backend::Buffer dst, device.alloc(bytes, backend::MemoryKind::kDevice));
  if (reinterpret_cast<uintptr_t>(dst.data()) % kTensorAlign != 0)
    return internal_error("device allocation is not %zu-byte aligned", kTensorAlign);
  TS_RETURN_IF_ERROR(copy_pieces(device, file, bytes, options, dst, &st.copies));
  st.bytes = bytes;
  st.seconds = timer.elapsed_s();
  size_t free1 = 0;
  TS_RETURN_IF_ERROR(device.memory_usage(&free1, &total));
  st.vram_used = free0 > free1 ? free0 - free1 : 0;
  st.vram_free_after = free1;
  st.vram_total = total;
  if (stats) *stats = st;
  return dst;
}

Result<DeviceModel> upload_model(backend::Device& device, const WeightFile& file, const UploadOptions& options) {
  // Bind against the host mapping first: catches a bad file before any device work.
  model::ModelWeights host_view;
  TS_RETURN_IF_ERROR(bind_model_weights(file, file.data_base(), &host_view));
  DeviceModel dm;
  TS_ASSIGN_OR_RETURN(dm.buffer, upload_data(device, file, options, &dm.stats));
  TS_RETURN_IF_ERROR(bind_model_weights(file, dm.buffer.data(), &dm.weights));
  return dm;
}

Result<DeviceModel> upload_inkling2_mini_source(backend::Device& device, const ModelSource& source,
                                                const ConvertOptions& convert_options,
                                                const UploadOptions& upload_options) {
  Timer timer;
  size_t free0 = 0, total = 0;
  TS_RETURN_IF_ERROR(device.memory_usage(&free0, &total));
  TS_ASSIGN_OR_RETURN(std::unique_ptr<backend::Stream> stream, device.create_stream());
  const size_t piece = std::max<size_t>(upload_options.piece_bytes, 16u << 20);
  backend::Buffer staging[2];
  std::unique_ptr<backend::Event> done[2];
  bool pending[2] = {false, false};
  for (int i = 0; i < 2; ++i) {
    TS_ASSIGN_OR_RETURN(staging[i], device.alloc(piece, backend::MemoryKind::kHostPinned));
    TS_ASSIGN_OR_RETURN(done[i], device.create_event(false));
  }

  DeviceModel dm;
  ModelConfig cfg{};
  std::vector<TensorInfo> tensors;
  std::unordered_map<std::string, float> host_scalars;
  uint64_t total_bytes = 0;
  int slot = 0;

  Status s = stream_inkling2_mini_source(
      source, convert_options,
      [&](const ModelConfig& c, const std::vector<TensorInfo>& ts_list, uint64_t text_bytes) -> Status {
        cfg = c;
        tensors = ts_list;
        total_bytes = text_bytes;
        if (text_bytes == 0) return invalid_argument("upload_inkling2_mini_source: empty text weights");
        if (text_bytes > free0)
          return resource_exhausted("weights need %.2f GB, the device has %.2f GB free",
                                    static_cast<double>(text_bytes) / 1e9, static_cast<double>(free0) / 1e9);
        TS_ASSIGN_OR_RETURN(dm.buffer, device.alloc(text_bytes, backend::MemoryKind::kDevice));
        if (reinterpret_cast<uintptr_t>(dm.buffer.data()) % kTensorAlign != 0)
          return internal_error("device allocation is not %zu-byte aligned", kTensorAlign);
        return Status::ok();
      },
      [&](const TensorInfo& ti, const uint8_t* data, size_t nbytes) -> Status {
        if (ti.dtype == DType::kF32 && nbytes == sizeof(float)) {
          float v = 1.0f;
          std::memcpy(&v, data, sizeof(float));
          host_scalars[ti.name] = v;
        }
        size_t pos = 0;
        while (pos < nbytes) {
          const size_t n = std::min(piece, nbytes - pos);
          if (pending[slot]) TS_RETURN_IF_ERROR(done[slot]->synchronize());
          std::memcpy(staging[slot].data(), data + pos, n);
          TS_RETURN_IF_ERROR(device.copy_to_device_async(dm.buffer, static_cast<size_t>(ti.offset + pos),
                                                         staging[slot].data(), n, *stream));
          TS_RETURN_IF_ERROR(done[slot]->record(*stream));
          pending[slot] = true;
          ++dm.stats.copies;
          pos += n;
          slot ^= 1;
        }
        return Status::ok();
      });
  const Status sync = stream->synchronize();
  TS_RETURN_IF_ERROR(s);
  TS_RETURN_IF_ERROR(sync);

  const uint32_t q8_group =
      (convert_options.dense == DenseMode::kQ8 || convert_options.dense == DenseMode::kNvfp4)
          ? static_cast<uint32_t>(convert_options.group)
          : 0;
  TS_RETURN_IF_ERROR(
      bind_model_weights(cfg, convert_options.dense, q8_group, tensors, dm.buffer.data(), &dm.weights, &host_scalars));
  dm.stats.bytes = total_bytes;
  dm.stats.seconds = timer.elapsed_s();
  size_t free1 = 0;
  TS_RETURN_IF_ERROR(device.memory_usage(&free1, &total));
  dm.stats.vram_used = free0 > free1 ? free0 - free1 : 0;
  dm.stats.vram_free_after = free1;
  dm.stats.vram_total = total;
  return dm;
}

}  // namespace weights
}  // namespace ts
