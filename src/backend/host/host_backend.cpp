#include "backend/host/host_backend.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <map>
#include <mutex>
#include <thread>

#include "core/log.h"

namespace ts {
namespace backend {
namespace host {
namespace {

using Work = std::function<void()>;
using Clock = std::chrono::steady_clock;

class HostStream;

// What streams, graphs and the device share; it outlives the streams by shared ownership.
struct State {
  explicit State(const HostOptions& o) : opt(o) {}
  HostOptions opt;
  mutable std::mutex mu;
  uint64_t counts[static_cast<int>(Op::kCount)] = {};
  struct Fault {
    uint64_t skip = 0, times = 0;
  };
  std::map<Op, Fault> faults;
  uint64_t bytes_to_host = 0;
  uint64_t violations = 0;
  std::string last_violation;
  std::vector<AllocRecord> allocs;
  std::map<void*, AllocRecord> live;
  size_t used = 0;
  int in_flight = 0;   // streams with work that was not synchronized
  int capturing = 0;

  void violation(const char* what) {
    std::lock_guard<std::mutex> l(mu);
    violations += 1;
    last_violation = what;
  }
  // Counts the operation and applies a planned fault.
  Status hit(Op op, const char* what) {
    std::lock_guard<std::mutex> l(mu);
    counts[static_cast<int>(op)] += 1;
    auto it = faults.find(op);
    if (it == faults.end()) return Status::ok();
    if (it->second.skip > 0) {
      it->second.skip -= 1;
      return Status::ok();
    }
    if (--it->second.times == 0) faults.erase(it);
    return device_error("host backend: planned fault in %s", what);
  }
  Status not_capturing(const char* what) {
    std::lock_guard<std::mutex> l(mu);
    if (capturing == 0) return Status::ok();
    violations += 1;
    last_violation = std::string(what) + " during a capture";
    return device_error("host backend: %s during a capture", what);
  }
  void no_work_in_flight(const char* what) {
    std::lock_guard<std::mutex> l(mu);
    if (in_flight == 0) return;
    violations += 1;
    last_violation = std::string(what) + " while work is in flight";
  }
  bool pinned(const void* p, size_t bytes) const {
    std::lock_guard<std::mutex> l(mu);
    auto it = live.upper_bound(const_cast<void*>(p));
    if (it == live.begin()) return false;
    --it;
    const char* b = static_cast<const char*>(it->first);
    const char* q = static_cast<const char*>(p);
    return it->second.kind == MemoryKind::kHostPinned && q + bytes <= b + it->second.bytes;
  }
};

struct GraphBody {
  std::vector<Work> nodes;
  int in_flight = 0;  // launches that were not synchronized (API thread only)
};

class HostGraph final : public Graph {
 public:
  HostGraph(std::shared_ptr<State> st, std::shared_ptr<GraphBody> body) : st_(std::move(st)), body_(std::move(body)) {}
  ~HostGraph() override {
    if (body_->in_flight > 0) st_->violation("graph destroyed while work is in flight");
  }
  Status launch(Stream& stream) override;
  size_t node_count() const override { return body_->nodes.size(); }

 private:
  std::shared_ptr<State> st_;
  std::shared_ptr<GraphBody> body_;
};

class HostStream final : public Stream {
 public:
  explicit HostStream(std::shared_ptr<State> st) : st_(std::move(st)), handle_(next_handle()) {
    if (st_->opt.exec == Exec::kThread) worker_ = std::thread([this] { run_worker(); });
  }
  ~HostStream() override {
    if (unsynced_) {
      st_->violation("stream destroyed while work is in flight");
      (void)drain();
    }
    if (worker_.joinable()) {
      {
        std::lock_guard<std::mutex> l(mu_);
        stop_ = true;
      }
      cv_.notify_all();
      worker_.join();
    }
  }

  Status synchronize() override {
    TS_RETURN_IF_ERROR(st_->not_capturing("synchronize"));
    TS_RETURN_IF_ERROR(st_->hit(Op::kSynchronize, "synchronize"));
    return drain();
  }
  Status recycle() override {
    TS_RETURN_IF_ERROR(st_->not_capturing("recycle"));
    TS_RETURN_IF_ERROR(st_->hit(Op::kRecycle, "recycle"));
    TS_RETURN_IF_ERROR(drain());
    handle_ = next_handle();
    return Status::ok();
  }
  bool idle() override { return !unsynced_; }
  void* native_handle() const override { return handle_; }
  Status make_current() override { return Status::ok(); }

  Status begin_capture() override {
    TS_RETURN_IF_ERROR(st_->hit(Op::kBeginCapture, "begin_capture"));
    if (capture_) return invalid_argument("host backend: the stream is already capturing");
    capture_ = std::make_shared<GraphBody>();
    std::lock_guard<std::mutex> l(st_->mu);
    st_->capturing += 1;
    return Status::ok();
  }
  Result<std::unique_ptr<Graph>> end_capture() override {
    if (!capture_) return invalid_argument("host backend: the stream is not capturing");
    std::shared_ptr<GraphBody> body = std::move(capture_);
    capture_.reset();
    {
      std::lock_guard<std::mutex> l(st_->mu);
      st_->capturing -= 1;
    }
    TS_RETURN_IF_ERROR(st_->hit(Op::kEndCapture, "end_capture"));
    return std::unique_ptr<Graph>(new HostGraph(st_, std::move(body)));
  }

  bool capturing() const { return capture_ != nullptr; }
  // Queues one piece of work, or records it.
  void push(Work w) {
    if (capture_) {
      capture_->nodes.push_back(std::move(w));
      return;
    }
    mark_unsynced();
    {
      std::lock_guard<std::mutex> l(mu_);
      queue_.push_back(std::move(w));
    }
    cv_.notify_all();
  }
  void push_graph(const std::shared_ptr<GraphBody>& body) {
    body->in_flight += 1;
    launched_.push_back(body);
    mark_unsynced();
    {
      std::lock_guard<std::mutex> l(mu_);
      for (const Work& w : body->nodes) queue_.push_back(w);
    }
    cv_.notify_all();
  }
  const std::shared_ptr<State>& state() const { return st_; }

 private:
  static void* next_handle() {
    static std::mutex m;
    static uintptr_t n = 0x1000;
    std::lock_guard<std::mutex> l(m);
    n += 16;
    return reinterpret_cast<void*>(n);
  }
  void mark_unsynced() {
    if (unsynced_) return;
    unsynced_ = true;
    std::lock_guard<std::mutex> l(st_->mu);
    st_->in_flight += 1;
  }
  void execute(const Work& w) {
    Status s = st_->hit(Op::kExec, "queued work");
    if (!s.is_ok()) {
      std::lock_guard<std::mutex> l(mu_);
      if (error_.is_ok()) error_ = s;
      return;
    }
    w();
  }
  Status drain() {
    if (worker_.joinable()) {
      std::unique_lock<std::mutex> l(mu_);
      cv_.wait(l, [&] { return queue_.empty() && !busy_; });
    } else {
      for (;;) {
        Work w;
        {
          std::lock_guard<std::mutex> l(mu_);
          if (queue_.empty()) break;
          w = std::move(queue_.front());
          queue_.pop_front();
        }
        execute(w);
      }
    }
    for (auto& b : launched_) b->in_flight -= 1;
    launched_.clear();
    if (unsynced_) {
      unsynced_ = false;
      std::lock_guard<std::mutex> l(st_->mu);
      st_->in_flight -= 1;
    }
    std::lock_guard<std::mutex> l(mu_);
    return error_;  // sticky, like a lost device
  }
  void run_worker() {
    try {
      std::unique_lock<std::mutex> l(mu_);
      for (;;) {
        cv_.wait(l, [&] { return stop_ || !queue_.empty(); });
        if (queue_.empty()) return;
        Work w = std::move(queue_.front());
        queue_.pop_front();
        busy_ = true;
        l.unlock();
        try {
          execute(w);
        } catch (const std::exception& e) {
          TS_LOG_ERROR("host_backend: uncaught exception in worker: %s", e.what());
          std::lock_guard<std::mutex> el(mu_);
          if (error_.is_ok()) error_ = internal_error("host worker exception: %s", e.what());
        } catch (...) {
          TS_LOG_ERROR("host_backend: unknown uncaught exception in worker");
          std::lock_guard<std::mutex> el(mu_);
          if (error_.is_ok()) error_ = internal_error("host worker unknown exception");
        }
        w = nullptr;
        l.lock();
        busy_ = false;
        cv_.notify_all();
      }
    } catch (const std::exception& e) {
      TS_LOG_ERROR("host_backend: fatal uncaught exception in worker loop: %s", e.what());
      std::lock_guard<std::mutex> l(mu_);
      if (error_.is_ok()) error_ = internal_error("host worker fatal exception: %s", e.what());
      busy_ = false;
      queue_.clear();
      cv_.notify_all();
    } catch (...) {
      TS_LOG_ERROR("host_backend: fatal unknown uncaught exception in worker loop");
      std::lock_guard<std::mutex> l(mu_);
      if (error_.is_ok()) error_ = internal_error("host worker fatal unknown exception");
      busy_ = false;
      queue_.clear();
      cv_.notify_all();
    }
  }

  std::shared_ptr<State> st_;
  void* handle_;
  std::shared_ptr<GraphBody> capture_;
  std::vector<std::shared_ptr<GraphBody>> launched_;
  bool unsynced_ = false;
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<Work> queue_;
  bool busy_ = false, stop_ = false;
  Status error_;
  std::thread worker_;
};

Status HostGraph::launch(Stream& stream) {
  auto* s = dynamic_cast<HostStream*>(&stream);
  if (!s) return invalid_argument("host backend: the stream is from another backend");
  if (s->capturing()) return invalid_argument("host backend: graph launch during a capture");
  TS_RETURN_IF_ERROR(st_->hit(Op::kGraphLaunch, "graph launch"));
  s->push_graph(body_);
  return Status::ok();
}

class HostEvent final : public Event {
 public:
  Status record(Stream& stream) override {
    auto* s = dynamic_cast<HostStream*>(&stream);
    if (!s) return invalid_argument("host backend: the stream is from another backend");
    stream_ = s;
    auto at = at_;
    s->push([at] {
      std::lock_guard<std::mutex> l(at->mu);
      at->t = Clock::now();
      at->done = true;
    });
    return Status::ok();
  }
  Status synchronize() override { return stream_ ? stream_->synchronize() : Status::ok(); }
  bool done() override {
    std::lock_guard<std::mutex> l(at_->mu);
    return !stream_ || at_->done;
  }
  Status wait_on(Stream& stream) override {
    (void)stream;
    return stream_ ? stream_->synchronize() : Status::ok();
  }
  Result<float> elapsed_ms_since(const Event& start) const override {
    const auto* s = dynamic_cast<const HostEvent*>(&start);
    if (!s) return invalid_argument("elapsed_ms_since: start event is from another backend");
    return std::chrono::duration<float, std::milli>(at_->t - s->at_->t).count();
  }

 private:
  struct At {
    std::mutex mu;
    Clock::time_point t;
    bool done = false;
  };
  std::shared_ptr<At> at_ = std::make_shared<At>();
  HostStream* stream_ = nullptr;
};

class HostDeviceImpl final : public HostDevice {
 public:
  explicit HostDeviceImpl(const HostOptions& o) : st_(std::make_shared<State>(o)) {
    info_.index = 0;
    info_.name = "host";
    info_.arch = "host";
    info_.total_memory = info_.free_memory = o.total_memory;
  }

  const DeviceInfo& info() const override { return info_; }
  Status memory_usage(size_t* free_bytes, size_t* total_bytes) override {
    std::lock_guard<std::mutex> l(st_->mu);
    info_.free_memory = st_->opt.total_memory - st_->used;
    if (free_bytes) *free_bytes = info_.free_memory;
    if (total_bytes) *total_bytes = st_->opt.total_memory;
    return Status::ok();
  }

  Result<Buffer> alloc(size_t bytes, MemoryKind kind) override {
    if (bytes == 0) return invalid_argument("alloc of 0 bytes");
    TS_RETURN_IF_ERROR(st_->not_capturing("alloc"));
    TS_RETURN_IF_ERROR(st_->hit(Op::kAlloc, "alloc"));
    const bool device = kind != MemoryKind::kHostPinned;
    if (device) {
      std::lock_guard<std::mutex> l(st_->mu);
      if (bytes > st_->opt.total_memory - st_->used)
        return resource_exhausted("host device: out of memory allocating %zu bytes", bytes);
    }
    // 256-byte alignment, as device allocations have.
    const size_t size = (bytes + 255) / 256 * 256;
    void* p = nullptr;
    if (bytes > st_->opt.poison_limit) {
      p = std::calloc(1, size + 256);  // untouched pages stay unbacked
    } else {
      p = std::malloc(size + 256);
      if (p) std::memset(p, 0xCD, size + 256);
    }
    if (!p) return resource_exhausted("host device: out of memory allocating %zu bytes", bytes);
    void* q = reinterpret_cast<void*>((reinterpret_cast<uintptr_t>(p) + 255) / 256 * 256);
    std::lock_guard<std::mutex> l(st_->mu);
    raw_[q] = p;
    AllocRecord r;
    r.bytes = bytes;
    r.kind = kind;
    r.data = q;
    st_->allocs.push_back(r);
    st_->live[q] = r;
    if (device) st_->used += bytes;
    return wrap_buffer(this, q, bytes, kind);
  }

  Status copy_to_device(Buffer& dst, size_t off, const void* src, size_t bytes) override {
    TS_RETURN_IF_ERROR(blocking(Op::kCopyToDevice, "copy_to_device", dst, off, bytes));
    std::memcpy(dst.as<uint8_t>() + off, src, bytes);
    return Status::ok();
  }
  Status copy_to_host(void* dst, const Buffer& src, size_t off, size_t bytes) override {
    TS_RETURN_IF_ERROR(blocking(Op::kCopyToHost, "copy_to_host", src, off, bytes));
    count_to_host(bytes);
    std::memcpy(dst, src.as<uint8_t>() + off, bytes);
    return Status::ok();
  }
  Status copy_device(Buffer& dst, size_t doff, const Buffer& src, size_t soff, size_t bytes) override {
    TS_RETURN_IF_ERROR(check_range(src, soff, bytes, "copy_device src"));
    TS_RETURN_IF_ERROR(blocking(Op::kCopyDevice, "copy_device", dst, doff, bytes));
    std::memmove(dst.as<uint8_t>() + doff, src.as<uint8_t>() + soff, bytes);
    return Status::ok();
  }
  Status copy_to_device_async(Buffer& dst, size_t off, const void* src, size_t bytes, Stream& s) override {
    TS_ASSIGN_OR_RETURN(HostStream * h, queued(Op::kCopyToDeviceAsync, "copy_to_device_async", dst, off, bytes, s));
    uint8_t* d = dst.as<uint8_t>() + off;
    if (st_->opt.exec == Exec::kThread || h->capturing()) {
      h->push([d, src, bytes] { std::memcpy(d, src, bytes); });  // the thread sanitizer sees a source that is written to
      return Status::ok();
    }
    const uint8_t* b = static_cast<const uint8_t*>(src);
    auto st = st_;
    h->push([d, src, bytes, st, seen = std::vector<uint8_t>(b, b + bytes)] {
      if (std::memcmp(seen.data(), src, bytes) != 0) st->violation("host memory changed while its copy to the device was in flight");
      std::memcpy(d, src, bytes);
    });
    return Status::ok();
  }
  Status copy_to_host_async(void* dst, const Buffer& src, size_t off, size_t bytes, Stream& s) override {
    TS_ASSIGN_OR_RETURN(HostStream * h, queued(Op::kCopyToHostAsync, "copy_to_host_async", src, off, bytes, s));
    if (!st_->pinned(dst, bytes)) st_->violation("asynchronous copy to pageable host memory");
    count_to_host(bytes);
    const uint8_t* p = src.as<uint8_t>() + off;
    h->push([dst, p, bytes] { std::memcpy(dst, p, bytes); });
    return Status::ok();
  }
  Status copy_device_async(Buffer& dst, size_t doff, const Buffer& src, size_t soff, size_t bytes, Stream& s) override {
    TS_RETURN_IF_ERROR(check_range(src, soff, bytes, "copy_device_async src"));
    TS_ASSIGN_OR_RETURN(HostStream * h, queued(Op::kCopyDeviceAsync, "copy_device_async", dst, doff, bytes, s));
    uint8_t* d = dst.as<uint8_t>() + doff;
    const uint8_t* p = src.as<uint8_t>() + soff;
    h->push([d, p, bytes] { std::memmove(d, p, bytes); });
    return Status::ok();
  }
  Status fill_bytes_async(Buffer& dst, size_t off, uint8_t value, size_t bytes, Stream& s) override {
    TS_ASSIGN_OR_RETURN(HostStream * h, queued(Op::kFillAsync, "fill_bytes_async", dst, off, bytes, s));
    uint8_t* d = dst.as<uint8_t>() + off;
    h->push([d, value, bytes] { std::memset(d, value, bytes); });
    return Status::ok();
  }

  Result<std::unique_ptr<Stream>> create_stream() override {
    return std::unique_ptr<Stream>(new HostStream(st_));
  }
  Result<std::unique_ptr<Event>> create_event(bool timing) override {
    (void)timing;
    return std::unique_ptr<Event>(new HostEvent());
  }
  Status synchronize() override {
    st_->no_work_in_flight("device synchronize");  // only streams know their work here
    return Status::ok();
  }
  Status make_current() override { return Status::ok(); }

  uint64_t count(Op op) const override {
    std::lock_guard<std::mutex> l(st_->mu);
    return st_->counts[static_cast<int>(op)];
  }
  uint64_t bytes_to_host() const override {
    std::lock_guard<std::mutex> l(st_->mu);
    return st_->bytes_to_host;
  }
  uint64_t violations() const override {
    std::lock_guard<std::mutex> l(st_->mu);
    return st_->violations;
  }
  std::string last_violation() const override {
    std::lock_guard<std::mutex> l(st_->mu);
    return st_->last_violation;
  }
  std::vector<AllocRecord> allocations() const override {
    std::lock_guard<std::mutex> l(st_->mu);
    return st_->allocs;
  }
  size_t live_buffers() const override {
    std::lock_guard<std::mutex> l(st_->mu);
    return st_->live.size();
  }
  void fail(Op op, uint64_t nth, uint64_t times) override {
    std::lock_guard<std::mutex> l(st_->mu);
    State::Fault f;
    f.skip = nth > 0 ? nth - 1 : 0;
    f.times = times;
    if (times > 0)
      st_->faults[op] = f;
    else
      st_->faults.erase(op);
  }

 protected:
  void free_buffer(void* data, MemoryKind kind) override {
    st_->no_work_in_flight("buffer freed");
    void* p = nullptr;
    {
      std::lock_guard<std::mutex> l(st_->mu);
      auto it = st_->live.find(data);
      if (it != st_->live.end()) {
        if (kind != MemoryKind::kHostPinned) st_->used -= it->second.bytes;
        st_->live.erase(it);
      }
      p = raw_[data];
      raw_.erase(data);
    }
    std::free(p);
  }

 private:
  void count_to_host(size_t bytes) {
    std::lock_guard<std::mutex> l(st_->mu);
    st_->bytes_to_host += bytes;
  }
  static Status check_range(const Buffer& b, size_t off, size_t bytes, const char* what) {
    if (!b.valid()) return invalid_argument("%s: invalid buffer", what);
    if (off > b.size() || bytes > b.size() - off)
      return out_of_range("%s: [%zu, +%zu) outside buffer of %zu bytes", what, off, bytes, b.size());
    return Status::ok();
  }
  Status blocking(Op op, const char* what, const Buffer& b, size_t off, size_t bytes) {
    TS_RETURN_IF_ERROR(check_range(b, off, bytes, what));
    TS_RETURN_IF_ERROR(st_->not_capturing(what));
    st_->no_work_in_flight(what);
    return st_->hit(op, what);
  }
  Result<HostStream*> queued(Op op, const char* what, const Buffer& b, size_t off, size_t bytes, Stream& s) {
    TS_RETURN_IF_ERROR(check_range(b, off, bytes, what));
    auto* h = dynamic_cast<HostStream*>(&s);
    if (!h) return invalid_argument("%s: the stream is from another backend", what);
    TS_RETURN_IF_ERROR(st_->hit(op, what));
    return h;
  }

  std::shared_ptr<State> st_;
  std::map<void*, void*> raw_;
  DeviceInfo info_;
};

}  // namespace

std::unique_ptr<HostDevice> create_host_device(const HostOptions& options) {
  return std::unique_ptr<HostDevice>(new HostDeviceImpl(options));
}

Status enqueue(Stream& stream, const char* name, std::function<void()> fn) {
  auto* s = dynamic_cast<HostStream*>(&stream);
  if (!s) return invalid_argument("host backend: %s: the stream is from another backend", name);
  TS_RETURN_IF_ERROR(s->state()->hit(Op::kKernel, name));
  s->push(std::move(fn));
  return Status::ok();
}

}  // namespace host
}  // namespace backend
}  // namespace ts
