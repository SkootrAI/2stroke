// A backend without a GPU, for tests of code that drives a device: the same Device, Stream, Event and Graph calls on
// host memory. It is strict where a GPU would fail late or not at all:
//  - queued work (kernels, asynchronous copies, fills, graph launches) is deferred. Exec::kLazy runs it at the next
//    synchronize (a read without a synchronize, or a staging buffer written too early, gives wrong data every time);
//    Exec::kThread runs it on a worker thread (the thread sanitizer then sees the same mistakes as races).
//  - an allocation, a blocking copy or a synchronize during a capture is an error.
//  - new memory is filled with 0xCD (up to poison_limit bytes), so memory that nobody cleared shows.
//  - a blocking copy while work is in flight, a buffer freed or a graph destroyed while work is in flight, host memory
//    written while its copy to the device is queued, and a queued copy into pageable memory are counted as violations.
//  - every operation is counted, and the n-th next one can be made to fail.
// "In flight" means queued and not synchronized since, in both modes, so the counts are repeatable.
//
// Like a real device it is driven by one thread at a time. Not linked into any product binary.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "backend/backend.h"

namespace ts {
namespace backend {
namespace host {

enum class Exec { kLazy, kThread };

enum class Op : int {
  kAlloc = 0,
  kCopyToDevice,       // blocking
  kCopyToHost,         // blocking
  kCopyDevice,         // blocking
  kCopyToDeviceAsync,
  kCopyToHostAsync,
  kCopyDeviceAsync,
  kFillAsync,
  kKernel,             // enqueue() of a kernel (in a capture or not)
  kSynchronize,
  kRecycle,
  kBeginCapture,
  kEndCapture,
  kGraphLaunch,
  kExec,               // a piece of queued work at the time it runs: the stream's synchronize reports the error
  kCount
};

struct HostOptions {
  Exec exec = Exec::kLazy;
  size_t total_memory = size_t{8} << 30;   // of device memory (what memory_usage reports)
  size_t poison_limit = size_t{16} << 20;  // larger allocations are zero-filled lazily by the system
};

struct AllocRecord {
  size_t bytes = 0;
  MemoryKind kind = MemoryKind::kDevice;
  const void* data = nullptr;
};

class HostDevice : public Device {
 public:
  // Operations so far (calls, failed ones included).
  virtual uint64_t count(Op op) const = 0;
  virtual uint64_t bytes_to_host() const = 0;   // both kinds of copy to the host
  virtual uint64_t violations() const = 0;
  virtual std::string last_violation() const = 0;
  // Every allocation so far, in order.
  virtual std::vector<AllocRecord> allocations() const = 0;
  virtual size_t live_buffers() const = 0;
  // The nth next operation of this kind fails with kDeviceError (n = 1: the next one). times: how many in a row.
  virtual void fail(Op op, uint64_t nth = 1, uint64_t times = 1) = 0;
};

std::unique_ptr<HostDevice> create_host_device(const HostOptions& options = HostOptions());

// Queues fn on a stream of a host device (a "kernel launch"), or records it while the stream captures. fn may only
// touch device memory, and must carry everything else by value, as a kernel's arguments.
Status enqueue(Stream& stream, const char* name, std::function<void()> fn);

}  // namespace host
}  // namespace backend
}  // namespace ts
