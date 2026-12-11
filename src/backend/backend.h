// Device abstraction. Everything above src/backend/ talks to GPUs only through this header, so a
// CUDA backend can be added later without touching model, scheduler or server code.
// No vendor types appear here; native handles are exposed as void* for kernel launchers.
//
// Ownership: a Device owns nothing it hands out. Buffers, Streams, Events and Graphs are RAII
// objects that must be destroyed before their Device.
//
// Copies are always explicit and named by direction. Async copies need pinned host memory to be
// truly asynchronous; with pageable memory the runtime may stage them synchronously.
//
// Kernels live in .hip files (under src/kernels/ and src/blocks/), include only backend/device_compat.h, and are
// launched only with TS_LAUNCH (defined there) from host launcher functions that take a Stream&: a launch passes through
// Stream::begin_launch, then the kernel goes to the stream's native queue.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/status.h"

namespace ts {
namespace backend {

class Device;

struct DeviceInfo {
  int index = -1;                    // ordinal as seen by the runtime (after HIP_VISIBLE_DEVICES)
  std::string name;                  // marketing name, e.g. "AMD Radeon AI PRO R9700"
  std::string arch;                  // e.g. "gfx1201" (feature suffixes such as ":xnack-" stripped)
  std::string pci_bus_id;            // "0000:03:00.0", empty if unknown
  int compute_units = 0;
  int warp_size = 0;                 // 32 on RDNA3/4 (wave32)
  int max_threads_per_block = 0;
  size_t shared_mem_per_block = 0;   // LDS bytes per block
  size_t total_memory = 0;           // device memory in bytes
  size_t free_memory = 0;            // at query time
  size_t l2_cache_bytes = 0;
  int clock_khz = 0;                 // peak shader clock
  // Raw runtime values. Peak bandwidth cannot be derived from them portably (the clock's meaning
  // depends on the memory type: GDDR6 and LPDDR5X differ by 2x), so measure it (2stroke-info).
  int memory_clock_khz = 0;
  int memory_bus_bits = 0;
  bool integrated = false;           // shares system memory (APU)
  bool managed_memory = false;       // supports managed (unified) allocations
};

enum class MemoryKind {
  kDevice,      // device-local memory
  kHostPinned,  // page-locked host memory, mapped for the device
  kManaged,     // unified memory migrated on demand (useful on the iGPU)
};

// An owning, movable allocation. data() is a device pointer for kDevice/kManaged, and a host
// pointer (that is also device-accessible) for kHostPinned.
class Buffer {
 public:
  Buffer() = default;
  ~Buffer();
  Buffer(Buffer&& other) noexcept;
  Buffer& operator=(Buffer&& other) noexcept;
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;

  void* data() const { return data_; }
  template <typename T>
  T* as() const {
    return static_cast<T*>(data_);
  }
  size_t size() const { return size_; }
  MemoryKind kind() const { return kind_; }
  bool valid() const { return data_ != nullptr; }
  Device* device() const { return device_; }

  // Frees now (also done by the destructor).
  void reset();

 private:
  friend class Device;
  Buffer(Device* device, void* data, size_t size, MemoryKind kind)
      : device_(device), data_(data), size_(size), kind_(kind) {}

  Device* device_ = nullptr;
  void* data_ = nullptr;
  size_t size_ = 0;
  MemoryKind kind_ = MemoryKind::kDevice;
};

class Graph;

// An in-order queue of device work.
class Stream {
 public:
  virtual ~Stream() = default;
  virtual Status synchronize() = 0;
  // Submit queued device work asynchronously without blocking the calling thread (no-op if immediate).
  virtual void flush() {}
  // Synchronizes and replaces the native stream, which frees what the runtime still holds for its finished work. The
  // object stays the same; native_handle() changes. Not during a capture.
  virtual Status recycle() = 0;
  // True if all work queued so far has completed.
  virtual bool idle() = 0;
  // hipStream_t / cudaStream_t, for kernel launchers.
  virtual void* native_handle() const = 0;
  // Make this stream's device current on the calling thread. The runtime rejects a launch on a
  // stream of another device, so TS_LAUNCH calls this first (it is a cached thread-local check).
  virtual Status make_current() = 0;

  // The launch interface. Every kernel launch starts here, with the kernel's name, just before the kernel is queued on
  // native_handle() (TS_LAUNCH in device_compat.h). A backend may trace, count or refuse it: an error stops the launch.
  virtual Status begin_launch(const char* kernel) {
    (void)kernel;
    return make_current();
  }

  // Graph capture: work queued on this stream between begin_capture() and end_capture() is
  // recorded instead of run. Kernel arguments are baked in at capture time, so captured kernels
  // should read per-step values (positions, lengths) from device memory.
  virtual Status begin_capture() = 0;
  virtual Result<std::unique_ptr<Graph>> end_capture() = 0;
};

// A captured, instantiated sequence of device work that can be replayed with one call.
class Graph {
 public:
  virtual ~Graph() = default;
  virtual Status launch(Stream& stream) = 0;
  virtual size_t node_count() const = 0;
};

// A marker in a stream, for synchronization and device-side timing.
class Event {
 public:
  virtual ~Event() = default;
  virtual Status record(Stream& stream) = 0;
  virtual Status synchronize() = 0;
  // True if the work before the record has completed.
  virtual bool done() = 0;
  // Make `stream` wait (on the device) until this event has completed.
  virtual Status wait_on(Stream& stream) = 0;
  // Milliseconds between `start` (recorded earlier) and this event. Both must be timing events
  // and have completed.
  virtual Result<float> elapsed_ms_since(const Event& start) const = 0;
};

class Device {
 public:
  virtual ~Device() = default;

  virtual const DeviceInfo& info() const = 0;
  // Refreshes free/total memory.
  virtual Status memory_usage(size_t* free_bytes, size_t* total_bytes) = 0;

  virtual Result<Buffer> alloc(size_t bytes, MemoryKind kind = MemoryKind::kDevice) = 0;

  // Synchronous copies (block until done).
  virtual Status copy_to_device(Buffer& dst, size_t dst_offset, const void* src, size_t bytes) = 0;
  virtual Status copy_to_host(void* dst, const Buffer& src, size_t src_offset, size_t bytes) = 0;
  virtual Status copy_device(Buffer& dst, size_t dst_offset, const Buffer& src, size_t src_offset,
                             size_t bytes) = 0;
  // Asynchronous copies queued on `stream`. Host memory must stay valid until the stream reaches them.
  virtual Status copy_to_device_async(Buffer& dst, size_t dst_offset, const void* src, size_t bytes,
                                      Stream& stream) = 0;
  virtual Status copy_to_host_async(void* dst, const Buffer& src, size_t src_offset, size_t bytes,
                                    Stream& stream) = 0;
  virtual Status copy_device_async(Buffer& dst, size_t dst_offset, const Buffer& src, size_t src_offset,
                                   size_t bytes, Stream& stream) = 0;
  virtual Status fill_bytes_async(Buffer& dst, size_t offset, uint8_t value, size_t bytes, Stream& stream) = 0;

  virtual Result<std::unique_ptr<Stream>> create_stream() = 0;
  // timing=false makes a lighter event that cannot be used with elapsed_ms_since().
  virtual Result<std::unique_ptr<Event>> create_event(bool timing = true) = 0;

  // Wait for all work on this device.
  virtual Status synchronize() = 0;
  // Make this device current on the calling thread. Device, Stream, Event and Graph methods and
  // TS_LAUNCH do this themselves; the backend caches the current device per thread, so code must
  // not call the runtime's set-device function directly.
  virtual Status make_current() = 0;

 protected:
  friend class Buffer;
  static Buffer wrap_buffer(Device* d, void* p, size_t n, MemoryKind k) { return Buffer(d, p, n, k); }
  virtual void free_buffer(void* data, MemoryKind kind) = 0;
};

// A GPU runtime (HIP today, CUDA later).
class Backend {
 public:
  virtual ~Backend() = default;
  virtual const char* name() const = 0;
  virtual int device_count() const = 0;
  virtual Result<DeviceInfo> device_info(int index) const = 0;
  virtual Result<std::unique_ptr<Device>> open_device(int index) = 0;
};

// kUnimplemented, by name, unless `arch` (for example "gfx1151") is in `built`, the comma-separated list of chips this
// binary has GPU code for (feature suffixes such as ":xnack-" are ignored). An empty list accepts every chip.
Status check_built_for(const std::string& arch, const std::string& built);

// The backend compiled into this binary, or kUnavailable if none (host-only build) or if the
// runtime cannot be initialised (no driver, no device).
Result<std::unique_ptr<Backend>> create_default_backend();

// Ceiling division for grid sizes: div_up(n, 256).
template <typename T>
constexpr T div_up(T n, T d) {
  return (n + d - 1) / d;
}

}  // namespace backend
}  // namespace ts
