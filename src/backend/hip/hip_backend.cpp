// Host-side HIP runtime calls. Compiled as plain C++ against the HIP host headers; kernels are in
// .hip files elsewhere.
#include "backend/hip/hip_backend.h"

#include <hip/hip_runtime_api.h>

#include <unistd.h>

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

#include "core/heap.h"
#include "core/log.h"

namespace ts {
namespace backend {
namespace hip {
namespace {

Status hip_status(hipError_t err, const char* what) {
  if (err == hipSuccess) return Status::ok();
  // The error is reported here; clear it so the next kernel launch check does not see it again.
  (void)hipGetLastError();
  return device_error("%s: %s (%d)", what, hipGetErrorString(err), static_cast<int>(err));
}

#define TS_HIP_RETURN_IF_ERROR(call) TS_RETURN_IF_ERROR(hip_status((call), #call))

// The runtime reads both variables before main().
// 1. HIP_ENABLE_DEFERRED_LOADING=0 avoids R9700 lockups during first kernel launches while other work is queued.
// 2. HSA_ENABLE_SDMA=0 routes H2D/D2H copies through compute blit shaders instead of hardware SDMA, avoiding silent
//    libhsa-runtime64 sched_yield hangs on RDNA4 / USB4-attached GPUs under sustained multi-turn prefill.
// Operators' own values are always respected (e.g. set either to 1 for the runtime default).
__attribute__((constructor)) void load_kernel_code_at_start(int, char** argv, char**) {
  if (!argv || !argv[0]) return;
  bool changed = false;
  if (!std::getenv("HIP_ENABLE_DEFERRED_LOADING")) {
    if (setenv("HIP_ENABLE_DEFERRED_LOADING", "0", 1) == 0) changed = true;
  }
  if (!std::getenv("HSA_ENABLE_SDMA")) {
    if (setenv("HSA_ENABLE_SDMA", "0", 1) == 0) changed = true;
  }
  if (!changed) return;
  (void)execv("/proc/self/exe", argv);  // returns only on failure; the program then runs as it is
}

// Every device switch in this file goes through here, so the thread-local cache stays exact and
// repeated launches on one device cost no runtime call.
thread_local int t_current_device = -1;

Status ensure_device(int device) {
  if (t_current_device == device) return Status::ok();
  const hipError_t err = hipSetDevice(device);
  if (err != hipSuccess) {
    t_current_device = -1;
    return hip_status(err, "hipSetDevice");
  }
  t_current_device = device;
  return Status::ok();
}

std::string strip_features(const char* arch) {
  // "gfx1151:sramecc-:xnack-" -> "gfx1151"
  std::string s(arch);
  const size_t colon = s.find(':');
  if (colon != std::string::npos) s.resize(colon);
  return s;
}

Result<DeviceInfo> query_info(int index) {
  hipDeviceProp_t p;
  std::memset(&p, 0, sizeof(p));
  TS_HIP_RETURN_IF_ERROR(hipGetDeviceProperties(&p, index));
  DeviceInfo info;
  info.index = index;
  info.name = p.name;
  info.arch = strip_features(p.gcnArchName);
  char bus[32];
  std::snprintf(bus, sizeof(bus), "%04x:%02x:%02x.0", p.pciDomainID, p.pciBusID, p.pciDeviceID);
  info.pci_bus_id = bus;
  info.compute_units = p.multiProcessorCount;
  info.warp_size = p.warpSize;
  info.max_threads_per_block = p.maxThreadsPerBlock;
  info.shared_mem_per_block = p.sharedMemPerBlock;
  info.total_memory = p.totalGlobalMem;
  info.l2_cache_bytes = p.l2CacheSize > 0 ? static_cast<size_t>(p.l2CacheSize) : 0;
  info.clock_khz = p.clockRate;
  info.memory_clock_khz = p.memoryClockRate;
  info.memory_bus_bits = p.memoryBusWidth;
  info.integrated = p.integrated != 0;
  info.managed_memory = p.managedMemory != 0;

  if (ensure_device(index).is_ok()) {
    size_t free_b = 0, total_b = 0;
    if (hipMemGetInfo(&free_b, &total_b) == hipSuccess) info.free_memory = free_b;
  }
  return info;
}

class HipGraph final : public Graph {
 public:
  HipGraph(hipGraph_t graph, hipGraphExec_t exec, size_t nodes) : graph_(graph), exec_(exec), nodes_(nodes) {}
  ~HipGraph() override {
    if (exec_) (void)hipGraphExecDestroy(exec_);
    if (graph_) (void)hipGraphDestroy(graph_);
  }
  Status launch(Stream& stream) override {
    TS_RETURN_IF_ERROR(stream.make_current());
    return hip_status(hipGraphLaunch(exec_, static_cast<hipStream_t>(stream.native_handle())), "hipGraphLaunch");
  }
  size_t node_count() const override { return nodes_; }

 private:
  hipGraph_t graph_;
  hipGraphExec_t exec_;
  size_t nodes_;
};

class HipStream final : public Stream {
 public:
  HipStream(int device, hipStream_t s) : device_(device), stream_(s) {}
  ~HipStream() override {
    (void)ensure_device(device_);
    (void)hipStreamDestroy(stream_);
  }
  Status synchronize() override { return hip_status(hipStreamSynchronize(stream_), "hipStreamSynchronize"); }
  Status recycle() override {
    TS_RETURN_IF_ERROR(ensure_device(device_));
    TS_RETURN_IF_ERROR(synchronize());
    hipStream_t fresh = nullptr;
    TS_HIP_RETURN_IF_ERROR(hipStreamCreateWithFlags(&fresh, hipStreamNonBlocking));
    hipStream_t old = stream_;
    stream_ = fresh;
    return hip_status(hipStreamDestroy(old), "hipStreamDestroy");
  }
  bool idle() override { return hipStreamQuery(stream_) == hipSuccess; }
  void* native_handle() const override { return stream_; }
  Status make_current() override { return ensure_device(device_); }

  Status begin_capture() override {
    TS_RETURN_IF_ERROR(ensure_device(device_));
    // Global mode: unsafe API calls from any thread during capture are errors, which catches
    // accidental synchronous work inside a captured region.
    return hip_status(hipStreamBeginCapture(stream_, hipStreamCaptureModeGlobal), "hipStreamBeginCapture");
  }

  Result<std::unique_ptr<Graph>> end_capture() override {
    hipGraph_t graph = nullptr;
    TS_HIP_RETURN_IF_ERROR(hipStreamEndCapture(stream_, &graph));
    size_t nodes = 0;
    Status st = hip_status(hipGraphGetNodes(graph, nullptr, &nodes), "hipGraphGetNodes");
    hipGraphExec_t exec = nullptr;
    if (st.is_ok()) st = hip_status(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "hipGraphInstantiate");
    if (!st.is_ok()) {
      (void)hipGraphDestroy(graph);
      return st;
    }
    return std::unique_ptr<Graph>(new HipGraph(graph, exec, nodes));
  }

 private:
  int device_;
  hipStream_t stream_;
};

hipStream_t native(Stream& s) { return static_cast<hipStream_t>(s.native_handle()); }

class HipEvent final : public Event {
 public:
  HipEvent(int device, hipEvent_t e) : device_(device), event_(e) {}
  ~HipEvent() override {
    (void)ensure_device(device_);
    (void)hipEventDestroy(event_);
  }
  Status record(Stream& stream) override {
    TS_RETURN_IF_ERROR(stream.make_current());
    return hip_status(hipEventRecord(event_, native(stream)), "hipEventRecord");
  }
  Status synchronize() override { return hip_status(hipEventSynchronize(event_), "hipEventSynchronize"); }
  bool done() override { return hipEventQuery(event_) == hipSuccess; }
  Status wait_on(Stream& stream) override {
    TS_RETURN_IF_ERROR(stream.make_current());
    return hip_status(hipStreamWaitEvent(native(stream), event_, 0), "hipStreamWaitEvent");
  }
  Result<float> elapsed_ms_since(const Event& start) const override {
    const auto* s = dynamic_cast<const HipEvent*>(&start);
    if (!s) return invalid_argument("elapsed_ms_since: start event is from another backend");
    float ms = 0.0f;
    TS_HIP_RETURN_IF_ERROR(hipEventElapsedTime(&ms, s->event_, event_));
    return ms;
  }

 private:
  int device_;
  hipEvent_t event_;
};

class HipDevice final : public Device {
 public:
  explicit HipDevice(DeviceInfo info) : info_(std::move(info)) {}
  ~HipDevice() override {
    if (copy_stream_ != nullptr && ensure_device(info_.index).is_ok()) (void)hipStreamDestroy(copy_stream_);
  }

  const DeviceInfo& info() const override { return info_; }

  Status memory_usage(size_t* free_bytes, size_t* total_bytes) override {
    TS_RETURN_IF_ERROR(make_current());
    size_t f = 0, t = 0;
    TS_HIP_RETURN_IF_ERROR(hipMemGetInfo(&f, &t));
    info_.free_memory = f;
    if (free_bytes) *free_bytes = f;
    if (total_bytes) *total_bytes = t;
    return Status::ok();
  }

  Result<Buffer> alloc(size_t bytes, MemoryKind kind) override {
    if (bytes == 0) return invalid_argument("alloc of 0 bytes");
    TS_RETURN_IF_ERROR(make_current());
    void* p = nullptr;
    hipError_t err = hipSuccess;
    switch (kind) {
      case MemoryKind::kDevice: err = hipMalloc(&p, bytes); break;
      case MemoryKind::kHostPinned: err = hipHostMalloc(&p, bytes, hipHostMallocDefault); break;
      case MemoryKind::kManaged: err = hipMallocManaged(&p, bytes, hipMemAttachGlobal); break;
    }
    if (err != hipSuccess) {
      (void)hipGetLastError();  // clear the sticky error so later launches are not blamed
      if (err == hipErrorOutOfMemory || err == hipErrorMemoryAllocation)
        return resource_exhausted("device %d: out of memory allocating %zu bytes", info_.index, bytes);
      return hip_status(err, "alloc");
    }
    return wrap_buffer(this, p, bytes, kind);
  }

  Status copy_to_device(Buffer& dst, size_t off, const void* src, size_t bytes) override {
    TS_RETURN_IF_ERROR(check_range(dst, off, bytes, "copy_to_device"));
    TS_RETURN_IF_ERROR(make_current());
    return blocking_copy(dst.as<uint8_t>() + off, src, bytes, hipMemcpyHostToDevice, "copy H2D");
  }
  Status copy_to_host(void* dst, const Buffer& src, size_t off, size_t bytes) override {
    TS_RETURN_IF_ERROR(check_range(src, off, bytes, "copy_to_host"));
    TS_RETURN_IF_ERROR(make_current());
    return blocking_copy(dst, src.as<const uint8_t>() + off, bytes, hipMemcpyDeviceToHost, "copy D2H");
  }
  Status copy_device(Buffer& dst, size_t doff, const Buffer& src, size_t soff, size_t bytes) override {
    TS_RETURN_IF_ERROR(check_range(dst, doff, bytes, "copy_device dst"));
    TS_RETURN_IF_ERROR(check_range(src, soff, bytes, "copy_device src"));
    TS_RETURN_IF_ERROR(make_current());
    return blocking_copy(dst.as<uint8_t>() + doff, src.as<const uint8_t>() + soff, bytes, hipMemcpyDeviceToDevice,
                         "copy D2D");
  }
  Status copy_to_device_async(Buffer& dst, size_t off, const void* src, size_t bytes, Stream& s) override {
    TS_RETURN_IF_ERROR(check_range(dst, off, bytes, "copy_to_device_async"));
    TS_RETURN_IF_ERROR(s.make_current());
    return hip_status(hipMemcpyAsync(dst.as<uint8_t>() + off, src, bytes, hipMemcpyHostToDevice, native(s)),
                      "hipMemcpyAsync H2D");
  }
  Status copy_to_host_async(void* dst, const Buffer& src, size_t off, size_t bytes, Stream& s) override {
    TS_RETURN_IF_ERROR(check_range(src, off, bytes, "copy_to_host_async"));
    TS_RETURN_IF_ERROR(s.make_current());
    return hip_status(hipMemcpyAsync(dst, src.as<const uint8_t>() + off, bytes, hipMemcpyDeviceToHost, native(s)),
                      "hipMemcpyAsync D2H");
  }
  Status copy_device_async(Buffer& dst, size_t doff, const Buffer& src, size_t soff, size_t bytes,
                           Stream& s) override {
    TS_RETURN_IF_ERROR(check_range(dst, doff, bytes, "copy_device_async dst"));
    TS_RETURN_IF_ERROR(check_range(src, soff, bytes, "copy_device_async src"));
    TS_RETURN_IF_ERROR(s.make_current());
    return hip_status(hipMemcpyAsync(dst.as<uint8_t>() + doff, src.as<const uint8_t>() + soff, bytes,
                                     hipMemcpyDeviceToDevice, native(s)),
                      "hipMemcpyAsync D2D");
  }
  Status fill_bytes_async(Buffer& dst, size_t off, uint8_t value, size_t bytes, Stream& s) override {
    TS_RETURN_IF_ERROR(check_range(dst, off, bytes, "fill_bytes_async"));
    TS_RETURN_IF_ERROR(s.make_current());
    return hip_status(hipMemsetAsync(dst.as<uint8_t>() + off, value, bytes, native(s)), "hipMemsetAsync");
  }

  Result<std::unique_ptr<Stream>> create_stream() override {
    TS_RETURN_IF_ERROR(make_current());
    hipStream_t s = nullptr;
    TS_HIP_RETURN_IF_ERROR(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    return std::unique_ptr<Stream>(new HipStream(info_.index, s));
  }

  Result<std::unique_ptr<Event>> create_event(bool timing) override {
    TS_RETURN_IF_ERROR(make_current());
    hipEvent_t e = nullptr;
    TS_HIP_RETURN_IF_ERROR(hipEventCreateWithFlags(&e, timing ? hipEventDefault : hipEventDisableTiming));
    return std::unique_ptr<Event>(new HipEvent(info_.index, e));
  }

  Status synchronize() override {
    TS_RETURN_IF_ERROR(make_current());
    return hip_status(hipDeviceSynchronize(), "hipDeviceSynchronize");
  }

  Status make_current() override { return ensure_device(info_.index); }

 protected:
  void free_buffer(void* data, MemoryKind kind) override {
    (void)ensure_device(info_.index);
    hipError_t err = kind == MemoryKind::kHostPinned ? hipHostFree(data) : hipFree(data);
    if (err != hipSuccess) TS_LOG_WARN("freeing device buffer failed: %s", hipGetErrorString(err));
  }

 private:
  static Status check_range(const Buffer& b, size_t off, size_t bytes, const char* what) {
    if (!b.valid()) return invalid_argument("%s: invalid buffer", what);
    if (off > b.size() || bytes > b.size() - off)
      return out_of_range("%s: [%zu, +%zu) outside buffer of %zu bytes", what, off, bytes, b.size());
    return Status::ok();
  }

  // A blocking hipMemcpy runs on the null stream, and ROCm 7.1 keeps about 900 bytes of host memory for each one
  // until the process ends (R9700, 200,000 copies of 64 bytes). The same copy on a stream of our own,
  // then a wait on that stream, kept nothing, also with no stream replacement. Like hipMemcpy, it is not ordered
  // with the other (non-blocking) streams, and the host buffer can be used again when it returns.
  Status blocking_copy(void* dst, const void* src, size_t bytes, hipMemcpyKind kind, const char* what) {
    std::lock_guard<std::mutex> lock(copy_mu_);
    if (copy_stream_ == nullptr) TS_HIP_RETURN_IF_ERROR(hipStreamCreateWithFlags(&copy_stream_, hipStreamNonBlocking));
    TS_RETURN_IF_ERROR(hip_status(hipMemcpyAsync(dst, src, bytes, kind, copy_stream_), what));
    return hip_status(hipStreamSynchronize(copy_stream_), what);
  }

  DeviceInfo info_;
  std::mutex copy_mu_;
  hipStream_t copy_stream_ = nullptr;
};

class HipBackend final : public Backend {
 public:
  explicit HipBackend(int count) : count_(count) {}
  const char* name() const override { return "hip"; }
  int device_count() const override { return count_; }
  Result<DeviceInfo> device_info(int index) const override {
    if (index < 0 || index >= count_) return out_of_range("device %d of %d", index, count_);
    return query_info(index);
  }
  Result<std::unique_ptr<Device>> open_device(int index) override {
    TS_ASSIGN_OR_RETURN(DeviceInfo info, device_info(index));
#if defined(TWOSTROKE_HIP_ARCHS)
    TS_RETURN_IF_ERROR(check_built_for(info.arch, TWOSTROKE_HIP_ARCHS));
#endif
    TS_RETURN_IF_ERROR(ensure_device(index));
    TS_HIP_RETURN_IF_ERROR(hipFree(nullptr));  // force context creation now, not on first use
    return std::unique_ptr<Device>(new HipDevice(std::move(info)));
  }

 private:
  int count_;
};

}  // namespace

Result<std::unique_ptr<Backend>> create_hip_backend() {
  (void)keep_heap_mapped();  // before the runtime starts
  int count = 0;
  const hipError_t err = hipGetDeviceCount(&count);
  if (err != hipSuccess) return unavailable("HIP runtime: %s", hipGetErrorString(err));
  if (count == 0) return unavailable("HIP runtime: no devices");
  return std::unique_ptr<Backend>(new HipBackend(count));
}

}  // namespace hip
}  // namespace backend
}  // namespace ts
