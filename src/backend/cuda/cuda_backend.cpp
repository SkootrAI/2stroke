// Host-side CUDA runtime calls. Compiled as plain C++ against the CUDA runtime headers; kernels
// are in .hip files elsewhere (compiled as LANGUAGE CUDA when TWOSTROKE_ENABLE_CUDA=ON).
#include "backend/cuda/cuda_backend.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>

#include "core/heap.h"
#include "core/log.h"

namespace ts {
namespace backend {
namespace cuda {
namespace {

Status cuda_status(cudaError_t err, const char* what) {
  if (err == cudaSuccess) return Status::ok();
  (void)cudaGetLastError();
  return device_error("%s: %s (%d)", what, cudaGetErrorString(err), static_cast<int>(err));
}

#define TS_CUDA_RETURN_IF_ERROR(call) TS_RETURN_IF_ERROR(cuda_status((call), #call))

thread_local int t_current_device = -1;

Status ensure_device(int device) {
  if (t_current_device == device) return Status::ok();
  const cudaError_t err = cudaSetDevice(device);
  if (err != cudaSuccess) {
    t_current_device = -1;
    return cuda_status(err, "cudaSetDevice");
  }
  t_current_device = device;
  return Status::ok();
}

size_t adjust_integrated_free(bool integrated, size_t free_b, size_t total_b) {
  if (!integrated) return free_b;
#if defined(__linux__)
  // On Linux unified-memory CUDA GPUs (e.g. GB10 / Grace-Blackwell), cudaMemGetInfo reports
  // MemFree and excludes reclaimable page cache. After reading a large .2sw file, page cache
  // can make free_b look near zero even when tens of GiB are immediately reclaimable.
  std::ifstream f("/proc/meminfo");
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind("MemAvailable:", 0) == 0) {
      unsigned long long kb = 0;
      if (std::sscanf(line.c_str() + 13, "%llu", &kb) == 1) {
        const size_t avail = static_cast<size_t>(kb) * 1024ULL;
        if (avail > free_b) free_b = avail;
      }
      break;
    }
  }
  if (total_b > 0 && free_b > total_b) free_b = total_b;
#else
  (void)total_b;
#endif
  return free_b;
}

Result<DeviceInfo> query_info(int index) {
  cudaDeviceProp p;
  std::memset(&p, 0, sizeof(p));
  TS_CUDA_RETURN_IF_ERROR(cudaGetDeviceProperties(&p, index));
  DeviceInfo info;
  info.index = index;
  info.name = p.name;
  char arch[32];
  std::snprintf(arch, sizeof(arch), "sm_%d%d", p.major, p.minor);
  info.arch = arch;
  char bus[32];
  std::snprintf(bus, sizeof(bus), "%04x:%02x:%02x.0", p.pciDomainID, p.pciBusID, p.pciDeviceID);
  info.pci_bus_id = bus;
  info.compute_units = p.multiProcessorCount;
  info.warp_size = p.warpSize;
  info.max_threads_per_block = p.maxThreadsPerBlock;
  info.shared_mem_per_block = p.sharedMemPerBlock;
  info.total_memory = p.totalGlobalMem;
  info.l2_cache_bytes = p.l2CacheSize > 0 ? static_cast<size_t>(p.l2CacheSize) : 0;
  int clock_khz = 0;
  if (cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, index) == cudaSuccess) info.clock_khz = clock_khz;
  int mem_clock_khz = 0;
  if (cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, index) == cudaSuccess)
    info.memory_clock_khz = mem_clock_khz;
  info.memory_bus_bits = p.memoryBusWidth;
  info.integrated = p.integrated != 0;
  info.managed_memory = p.managedMemory != 0;

  if (ensure_device(index).is_ok()) {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess)
      info.free_memory = adjust_integrated_free(info.integrated, free_b, total_b);
  }
  return info;
}

class CudaGraph final : public Graph {
 public:
  CudaGraph(cudaGraph_t graph, cudaGraphExec_t exec, size_t nodes) : graph_(graph), exec_(exec), nodes_(nodes) {}
  ~CudaGraph() override {
    if (exec_) (void)cudaGraphExecDestroy(exec_);
    if (graph_) (void)cudaGraphDestroy(graph_);
  }
  Status launch(Stream& stream) override {
    TS_RETURN_IF_ERROR(stream.make_current());
    return cuda_status(cudaGraphLaunch(exec_, static_cast<cudaStream_t>(stream.native_handle())), "cudaGraphLaunch");
  }
  size_t node_count() const override { return nodes_; }

 private:
  cudaGraph_t graph_;
  cudaGraphExec_t exec_;
  size_t nodes_;
};

class CudaStream final : public Stream {
 public:
  CudaStream(int device, cudaStream_t s) : device_(device), stream_(s) {}
  ~CudaStream() override {
    (void)ensure_device(device_);
    (void)cudaStreamDestroy(stream_);
  }
  Status synchronize() override { return cuda_status(cudaStreamSynchronize(stream_), "cudaStreamSynchronize"); }
  Status recycle() override {
    TS_RETURN_IF_ERROR(ensure_device(device_));
    TS_RETURN_IF_ERROR(synchronize());
    cudaStream_t fresh = nullptr;
    TS_CUDA_RETURN_IF_ERROR(cudaStreamCreateWithFlags(&fresh, cudaStreamNonBlocking));
    cudaStream_t old = stream_;
    stream_ = fresh;
    return cuda_status(cudaStreamDestroy(old), "cudaStreamDestroy");
  }
  bool idle() override { return cudaStreamQuery(stream_) == cudaSuccess; }
  void* native_handle() const override { return stream_; }
  Status make_current() override { return ensure_device(device_); }

  Status begin_capture() override {
    TS_RETURN_IF_ERROR(ensure_device(device_));
    return cuda_status(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal), "cudaStreamBeginCapture");
  }

  Result<std::unique_ptr<Graph>> end_capture() override {
    cudaGraph_t graph = nullptr;
    TS_CUDA_RETURN_IF_ERROR(cudaStreamEndCapture(stream_, &graph));
    size_t nodes = 0;
    Status st = cuda_status(cudaGraphGetNodes(graph, nullptr, &nodes), "cudaGraphGetNodes");
    cudaGraphExec_t exec = nullptr;
#if CUDART_VERSION >= 12000
    if (st.is_ok()) st = cuda_status(cudaGraphInstantiate(&exec, graph, 0), "cudaGraphInstantiate");
#else
    if (st.is_ok()) st = cuda_status(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "cudaGraphInstantiate");
#endif
    if (!st.is_ok()) {
      (void)cudaGraphDestroy(graph);
      return st;
    }
    return std::unique_ptr<Graph>(new CudaGraph(graph, exec, nodes));
  }

 private:
  int device_;
  cudaStream_t stream_;
};

cudaStream_t native(Stream& s) { return static_cast<cudaStream_t>(s.native_handle()); }

class CudaEvent final : public Event {
 public:
  CudaEvent(int device, cudaEvent_t e) : device_(device), event_(e) {}
  ~CudaEvent() override {
    (void)ensure_device(device_);
    (void)cudaEventDestroy(event_);
  }
  Status record(Stream& stream) override {
    TS_RETURN_IF_ERROR(stream.make_current());
    return cuda_status(cudaEventRecord(event_, native(stream)), "cudaEventRecord");
  }
  Status synchronize() override { return cuda_status(cudaEventSynchronize(event_), "cudaEventSynchronize"); }
  bool done() override { return cudaEventQuery(event_) == cudaSuccess; }
  Status wait_on(Stream& stream) override {
    TS_RETURN_IF_ERROR(stream.make_current());
    return cuda_status(cudaStreamWaitEvent(native(stream), event_, 0), "cudaStreamWaitEvent");
  }
  Result<float> elapsed_ms_since(const Event& start) const override {
    const auto* s = dynamic_cast<const CudaEvent*>(&start);
    if (!s) return invalid_argument("elapsed_ms_since: start event is from another backend");
    float ms = 0.0f;
    TS_CUDA_RETURN_IF_ERROR(cudaEventElapsedTime(&ms, s->event_, event_));
    return ms;
  }

 private:
  int device_;
  cudaEvent_t event_;
};

class CudaDevice final : public Device {
 public:
  explicit CudaDevice(DeviceInfo info) : info_(std::move(info)) {}
  ~CudaDevice() override {
    if (copy_stream_ != nullptr && ensure_device(info_.index).is_ok()) (void)cudaStreamDestroy(copy_stream_);
  }

  const DeviceInfo& info() const override { return info_; }

  Status memory_usage(size_t* free_bytes, size_t* total_bytes) override {
    TS_RETURN_IF_ERROR(make_current());
    size_t f = 0, t = 0;
    TS_CUDA_RETURN_IF_ERROR(cudaMemGetInfo(&f, &t));
    f = adjust_integrated_free(info_.integrated, f, t);
    info_.free_memory = f;
    if (free_bytes) *free_bytes = f;
    if (total_bytes) *total_bytes = t;
    return Status::ok();
  }

  Result<Buffer> alloc(size_t bytes, MemoryKind kind) override {
    if (bytes == 0) return invalid_argument("alloc of 0 bytes");
    TS_RETURN_IF_ERROR(make_current());
    void* p = nullptr;
    cudaError_t err = cudaSuccess;
    switch (kind) {
      case MemoryKind::kDevice: err = cudaMalloc(&p, bytes); break;
      case MemoryKind::kHostPinned: err = cudaHostAlloc(&p, bytes, cudaHostAllocDefault); break;
      case MemoryKind::kManaged: err = cudaMallocManaged(&p, bytes, cudaMemAttachGlobal); break;
    }
    if (err != cudaSuccess) {
      (void)cudaGetLastError();
      if (err == cudaErrorMemoryAllocation)
        return resource_exhausted("device %d: out of memory allocating %zu bytes", info_.index, bytes);
      return cuda_status(err, "alloc");
    }
    return wrap_buffer(this, p, bytes, kind);
  }

  Status copy_to_device(Buffer& dst, size_t off, const void* src, size_t bytes) override {
    TS_RETURN_IF_ERROR(check_range(dst, off, bytes, "copy_to_device"));
    TS_RETURN_IF_ERROR(make_current());
    return blocking_copy(dst.as<uint8_t>() + off, src, bytes, cudaMemcpyHostToDevice, "copy H2D");
  }
  Status copy_to_host(void* dst, const Buffer& src, size_t off, size_t bytes) override {
    TS_RETURN_IF_ERROR(check_range(src, off, bytes, "copy_to_host"));
    TS_RETURN_IF_ERROR(make_current());
    return blocking_copy(dst, src.as<const uint8_t>() + off, bytes, cudaMemcpyDeviceToHost, "copy D2H");
  }
  Status copy_device(Buffer& dst, size_t doff, const Buffer& src, size_t soff, size_t bytes) override {
    TS_RETURN_IF_ERROR(check_range(dst, doff, bytes, "copy_device dst"));
    TS_RETURN_IF_ERROR(check_range(src, soff, bytes, "copy_device src"));
    TS_RETURN_IF_ERROR(make_current());
    return blocking_copy(dst.as<uint8_t>() + doff, src.as<const uint8_t>() + soff, bytes, cudaMemcpyDeviceToDevice,
                         "copy D2D");
  }
  Status copy_to_device_async(Buffer& dst, size_t off, const void* src, size_t bytes, Stream& s) override {
    TS_RETURN_IF_ERROR(check_range(dst, off, bytes, "copy_to_device_async"));
    TS_RETURN_IF_ERROR(s.make_current());
    return cuda_status(cudaMemcpyAsync(dst.as<uint8_t>() + off, src, bytes, cudaMemcpyHostToDevice, native(s)),
                       "cudaMemcpyAsync H2D");
  }
  Status copy_to_host_async(void* dst, const Buffer& src, size_t off, size_t bytes, Stream& s) override {
    TS_RETURN_IF_ERROR(check_range(src, off, bytes, "copy_to_host_async"));
    TS_RETURN_IF_ERROR(s.make_current());
    return cuda_status(cudaMemcpyAsync(dst, src.as<const uint8_t>() + off, bytes, cudaMemcpyDeviceToHost, native(s)),
                       "cudaMemcpyAsync D2H");
  }
  Status copy_device_async(Buffer& dst, size_t doff, const Buffer& src, size_t soff, size_t bytes,
                           Stream& s) override {
    TS_RETURN_IF_ERROR(check_range(dst, doff, bytes, "copy_device_async dst"));
    TS_RETURN_IF_ERROR(check_range(src, soff, bytes, "copy_device_async src"));
    TS_RETURN_IF_ERROR(s.make_current());
    return cuda_status(cudaMemcpyAsync(dst.as<uint8_t>() + doff, src.as<const uint8_t>() + soff, bytes,
                                       cudaMemcpyDeviceToDevice, native(s)),
                       "cudaMemcpyAsync D2D");
  }
  Status fill_bytes_async(Buffer& dst, size_t off, uint8_t value, size_t bytes, Stream& s) override {
    TS_RETURN_IF_ERROR(check_range(dst, off, bytes, "fill_bytes_async"));
    TS_RETURN_IF_ERROR(s.make_current());
    return cuda_status(cudaMemsetAsync(dst.as<uint8_t>() + off, value, bytes, native(s)), "cudaMemsetAsync");
  }

  Result<std::unique_ptr<Stream>> create_stream() override {
    TS_RETURN_IF_ERROR(make_current());
    cudaStream_t s = nullptr;
    TS_CUDA_RETURN_IF_ERROR(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    return std::unique_ptr<Stream>(new CudaStream(info_.index, s));
  }

  Result<std::unique_ptr<Event>> create_event(bool timing) override {
    TS_RETURN_IF_ERROR(make_current());
    cudaEvent_t e = nullptr;
    TS_CUDA_RETURN_IF_ERROR(cudaEventCreateWithFlags(&e, timing ? cudaEventDefault : cudaEventDisableTiming));
    return std::unique_ptr<Event>(new CudaEvent(info_.index, e));
  }

  Status synchronize() override {
    TS_RETURN_IF_ERROR(make_current());
    return cuda_status(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
  }

  Status make_current() override { return ensure_device(info_.index); }

 protected:
  void free_buffer(void* data, MemoryKind kind) override {
    (void)ensure_device(info_.index);
    cudaError_t err = kind == MemoryKind::kHostPinned ? cudaFreeHost(data) : cudaFree(data);
    if (err != cudaSuccess) TS_LOG_WARN("freeing device buffer failed: %s", cudaGetErrorString(err));
  }

 private:
  static Status check_range(const Buffer& b, size_t off, size_t bytes, const char* what) {
    if (!b.valid()) return invalid_argument("%s: invalid buffer", what);
    if (off > b.size() || bytes > b.size() - off)
      return out_of_range("%s: [%zu, +%zu) outside buffer of %zu bytes", what, off, bytes, b.size());
    return Status::ok();
  }

  Status blocking_copy(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind, const char* what) {
    std::lock_guard<std::mutex> lock(copy_mu_);
    if (copy_stream_ == nullptr) TS_CUDA_RETURN_IF_ERROR(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking));
    TS_RETURN_IF_ERROR(cuda_status(cudaMemcpyAsync(dst, src, bytes, kind, copy_stream_), what));
    return cuda_status(cudaStreamSynchronize(copy_stream_), what);
  }

  DeviceInfo info_;
  std::mutex copy_mu_;
  cudaStream_t copy_stream_ = nullptr;
};

class CudaBackend final : public Backend {
 public:
  explicit CudaBackend(int count) : count_(count) {}
  const char* name() const override { return "cuda"; }
  int device_count() const override { return count_; }
  Result<DeviceInfo> device_info(int index) const override {
    if (index < 0 || index >= count_) return out_of_range("device %d of %d", index, count_);
    return query_info(index);
  }
  Result<std::unique_ptr<Device>> open_device(int index) override {
    TS_ASSIGN_OR_RETURN(DeviceInfo info, device_info(index));
    TS_RETURN_IF_ERROR(ensure_device(index));
    TS_CUDA_RETURN_IF_ERROR(cudaFree(nullptr));  // force context creation now
    return std::unique_ptr<Device>(new CudaDevice(std::move(info)));
  }

 private:
  int count_;
};

}  // namespace

Result<std::unique_ptr<Backend>> create_cuda_backend() {
  (void)keep_heap_mapped();
  int count = 0;
  const cudaError_t err = cudaGetDeviceCount(&count);
  if (err != cudaSuccess) return unavailable("CUDA runtime: %s", cudaGetErrorString(err));
  if (count == 0) return unavailable("CUDA runtime: no devices");
  return std::unique_ptr<Backend>(new CudaBackend(count));
}

}  // namespace cuda
}  // namespace backend
}  // namespace ts
