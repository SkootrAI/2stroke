// Apple Metal backend implementation (Objective-C++, ARC).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "backend/metal/metal_backend.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <unordered_map>
#include <vector>

#include "core/log.h"

namespace ts {
namespace backend {
namespace metal {
namespace {

size_t metal_vram_limit_bytes() {
  const char* v = std::getenv("TS_METAL_VRAM_LIMIT_MB");
  if (!v || !*v) return 0;
  char* end = nullptr;
  const unsigned long long mb = std::strtoull(v, &end, 10);
  if (end == v || *end != '\0') {
    TS_LOG_WARN("TS_METAL_VRAM_LIMIT_MB='%s' is not a valid integer in MB; ignoring", v);
    return 0;
  }
  if (mb == 0) return 0;
  if (mb > (std::numeric_limits<size_t>::max() >> 20)) return 0;
  return static_cast<size_t>(mb) * (1024ULL * 1024ULL);
}

struct AllocEntry {
  id<MTLBuffer> buf;
  size_t size;
  MemoryKind kind;
  bool mlocked = false;
};

class MetalDevice;
class MetalStream;

struct RecordedOp {
  enum class Kind { kCompute, kBlitCopy, kBlitFill };
  Kind kind = Kind::kCompute;
  std::string name;

  // kCompute
  id<MTLComputePipelineState> pso = nil;
  MTLSize grid{1, 1, 1};
  MTLSize tg{1, 1, 1};
  uint32_t smem_bytes = 0;
  struct BufBind {
    int index;
    id<MTLBuffer> buf;
    size_t offset;
  };
  struct BytesBind {
    int index;
    std::vector<uint8_t> data;
  };
  std::vector<BufBind> bufs;
  std::vector<BytesBind> bytes;

  // kBlitCopy / kBlitFill
  id<MTLBuffer> dst_buf = nil;
  size_t dst_off = 0;
  id<MTLBuffer> src_buf = nil;
  size_t src_off = 0;
  size_t len = 0;
  uint8_t fill_val = 0;
};

class MetalGraph final : public Graph {
 public:
  explicit MetalGraph(std::vector<RecordedOp> ops) : ops_(std::move(ops)) {}
  Status launch(Stream& stream) override;
  size_t node_count() const override { return ops_.size(); }
  const std::vector<RecordedOp>& ops() const { return ops_; }

 private:
  std::vector<RecordedOp> ops_;
};

class MetalEvent final : public Event {
 public:
  explicit MetalEvent(bool timing) : timing_(timing) {}
  ~MetalEvent() override = default;

  Status record(Stream& stream) override;
  Status synchronize() override;
  bool done() override;
  Status wait_on(Stream& stream) override;
  Result<float> elapsed_ms_since(const Event& start) const override;

  bool timing() const { return timing_; }
  double timestamp_ms() const { return timestamp_ms_; }

 private:
  bool timing_ = true;
  id<MTLCommandBuffer> cb_ = nil;
  double timestamp_ms_ = 0.0;
  bool recorded_ = false;
};

class MetalStream final : public Stream {
 public:
  MetalStream(MetalDevice* dev, id<MTLCommandQueue> queue) : dev_(dev), queue_(queue) {}
  ~MetalStream() override { (void)synchronize(); }

  MetalDevice* device() const { return dev_; }

  void reset_encoder_state() {
    cur_pso_ = nil;
    cur_smem_ = 0;
    for (int i = 0; i < kTrackedSlots; ++i) {
      cur_bufs_[i] = nil;
      cur_offs_[i] = 0;
    }
  }

  void end_encoder() {
    if (compute_enc_) {
      [compute_enc_ endEncoding];
      compute_enc_ = nil;
      reset_encoder_state();
    }
    if (blit_enc_) {
      [blit_enc_ endEncoding];
      blit_enc_ = nil;
    }
  }

  id<MTLCommandBuffer> ensure_cmd() {
    if (!cmd_) {
      cmd_ = [queue_ commandBufferWithUnretainedReferences];
    }
    return cmd_;
  }

  id<MTLComputeCommandEncoder> ensure_compute() {
    if (blit_enc_) {
      [blit_enc_ endEncoding];
      blit_enc_ = nil;
    }
    if (!compute_enc_) {
      compute_enc_ = [ensure_cmd() computeCommandEncoder];
      reset_encoder_state();
    }
    return compute_enc_;
  }

  id<MTLBlitCommandEncoder> ensure_blit() {
    if (compute_enc_) {
      [compute_enc_ endEncoding];
      compute_enc_ = nil;
      reset_encoder_state();
    }
    if (!blit_enc_) {
      blit_enc_ = [ensure_cmd() blitCommandEncoder];
    }
    return blit_enc_;
  }

  inline void bind_pso(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso) {
    if (cur_pso_ != pso) {
      [enc setComputePipelineState:pso];
      cur_pso_ = pso;
    }
  }

  inline void bind_buffer(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> buf, size_t off, int idx) {
    if (idx >= 0 && idx < kTrackedSlots) {
      if (cur_bufs_[idx] == buf && cur_offs_[idx] == off) return;
      cur_bufs_[idx] = buf;
      cur_offs_[idx] = off;
    }
    [enc setBuffer:buf offset:off atIndex:static_cast<NSUInteger>(idx)];
  }

  inline void bind_bytes(id<MTLComputeCommandEncoder> enc, const void* data, size_t len, int idx) {
    if (idx >= 0 && idx < kTrackedSlots) {
      cur_bufs_[idx] = nil;
      cur_offs_[idx] = 0;
    }
    [enc setBytes:data length:len atIndex:static_cast<NSUInteger>(idx)];
  }

  inline void bind_smem(id<MTLComputeCommandEncoder> enc, uint32_t smem_bytes) {
    if (smem_bytes > 0 && smem_bytes != cur_smem_) {
      [enc setThreadgroupMemoryLength:smem_bytes atIndex:0];
      cur_smem_ = smem_bytes;
    }
  }

  static bool early_flush_enabled() {
    static const bool on = []() {
      const char* v = std::getenv("TS_MTL_EARLY_FLUSH");
      return v == nullptr || v[0] != '0';
    }();
    return on;
  }

  inline void note_compute_dispatch() {
    const uint32_t d = ++dispatches_since_sync_;
    if (early_flush_enabled() && (d == 48u || (d > 48u && ((d - 48u) & 255u) == 0u))) {
      (void)flush_cmd();
    }
  }

  id<MTLCommandBuffer> flush_cmd() {
    end_encoder();
    if (!cmd_) return last_cmd_;
    id<MTLCommandBuffer> c = cmd_;
    cmd_ = nil;
    if (!staged_bufs_.empty()) {
      NSMutableArray* held = [NSMutableArray arrayWithCapacity:staged_bufs_.size()];
      for (id<MTLBuffer> b : staged_bufs_) {
        if (b) [held addObject:b];
      }
      staged_bufs_.clear();
      [c addCompletedHandler:^(id<MTLCommandBuffer>) {
        (void)held;
      }];
    }
    [c commit];
    last_cmd_ = c;
    return c;
  }

  void flush() override {
    @autoreleasepool {
      (void)flush_cmd();
    }
  }

  Status synchronize() override {
    @autoreleasepool {
      dispatches_since_sync_ = 0;
      id<MTLCommandBuffer> c = flush_cmd();
      if (c) {
        [c waitUntilCompleted];
        if (c.status == MTLCommandBufferStatusError) {
          NSError* err = c.error;
          return device_error("Metal command buffer failed: %s",
                              err ? err.localizedDescription.UTF8String : "unknown error");
        }
      }
      return Status::ok();
    }
  }

  Status recycle() override {
    if (capturing_) return invalid_argument("MetalStream::recycle during capture");
    TS_RETURN_IF_ERROR(synchronize());
    last_cmd_ = nil;
    return Status::ok();
  }

  bool idle() override {
    if (cmd_) return false;
    if (!last_cmd_) return true;
    const MTLCommandBufferStatus st = last_cmd_.status;
    return st == MTLCommandBufferStatusCompleted || st == MTLCommandBufferStatusError;
  }

  void* native_handle() const override { return (__bridge void*)queue_; }
  Status make_current() override { return Status::ok(); }

  Status begin_capture() override {
    if (capturing_) return invalid_argument("MetalStream: already capturing");
    capturing_ = true;
    captured_.clear();
    return Status::ok();
  }

  Result<std::unique_ptr<Graph>> end_capture() override;

  bool capturing() const { return capturing_; }
  void record_op(RecordedOp op) { captured_.push_back(std::move(op)); }
  void retain_staging(id<MTLBuffer> buf) {
    if (buf) staged_bufs_.push_back(buf);
  }

  static bool profile_enabled() {
    static const bool on = std::getenv("TS_MTL_PROFILE") != nullptr && std::getenv("TS_MTL_PROFILE")[0] == '1';
    return on;
  }

  static void record_profile(const std::string& name, double ms) {
    struct Entry { double ms = 0.0; uint64_t n = 0; };
    struct Table {
      std::mutex mu;
      std::unordered_map<std::string, Entry> map;
      ~Table() {
        if (map.empty()) return;
        std::vector<std::pair<std::string, Entry>> v(map.begin(), map.end());
        std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
        double tot = 0.0;
        for (const auto& kv : v) tot += kv.second.ms;
        std::fprintf(stderr, "\n=== TS_MTL_PROFILE (total %.2f ms) ===\n", tot);
        for (size_t i = 0; i < std::min<size_t>(v.size(), 30); ++i) {
          std::fprintf(stderr, "  %-36s %8.2f ms (%5.1f%%)  n=%6llu  avg=%6.3f ms\n",
                       v[i].first.c_str(), v[i].second.ms, tot > 0 ? 100.0 * v[i].second.ms / tot : 0.0,
                       static_cast<unsigned long long>(v[i].second.n),
                       v[i].second.n ? v[i].second.ms / double(v[i].second.n) : 0.0);
        }
      }
    };
    static Table tbl;
    std::lock_guard<std::mutex> lock(tbl.mu);
    auto& e = tbl.map[name];
    e.ms += ms;
    e.n += 1;
    static uint64_t total_ops = 0;
    if (++total_ops % 2000 == 0) {
      std::vector<std::pair<std::string, Entry>> v(tbl.map.begin(), tbl.map.end());
      std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
      double tot = 0.0;
      for (const auto& kv : v) tot += kv.second.ms;
      std::fprintf(stderr, "\n=== TS_MTL_PROFILE (%llu ops, total %.2f ms) ===\n",
                   static_cast<unsigned long long>(total_ops), tot);
      for (size_t i = 0; i < std::min<size_t>(v.size(), 25); ++i) {
        std::fprintf(stderr, "  %-36s %8.2f ms (%5.1f%%)  n=%6llu  avg=%6.3f ms\n",
                     v[i].first.c_str(), v[i].second.ms, tot > 0 ? 100.0 * v[i].second.ms / tot : 0.0,
                     static_cast<unsigned long long>(v[i].second.n),
                     v[i].second.n ? v[i].second.ms / double(v[i].second.n) : 0.0);
      }
      std::fflush(stderr);
    }
  }

  Status execute_op(const RecordedOp& op) {
    const bool prof = profile_enabled();
    if (prof) {
      id<MTLCommandBuffer> prev = flush_cmd();
      if (prev) [prev waitUntilCompleted];
    }
    if (op.kind == RecordedOp::Kind::kCompute) {
      id<MTLComputeCommandEncoder> enc = ensure_compute();
      bind_pso(enc, op.pso);
      for (const auto& b : op.bufs) {
        bind_buffer(enc, b.buf, b.offset, b.index);
      }
      for (const auto& by : op.bytes) {
        bind_bytes(enc, by.data.data(), by.data.size(), by.index);
      }
      bind_smem(enc, op.smem_bytes);
      [enc dispatchThreadgroups:op.grid threadsPerThreadgroup:op.tg];
      if (!prof) note_compute_dispatch();
    } else if (op.kind == RecordedOp::Kind::kBlitCopy) {
      if (op.len > 0) {
        id<MTLBlitCommandEncoder> enc = ensure_blit();
        [enc copyFromBuffer:op.src_buf
               sourceOffset:op.src_off
                   toBuffer:op.dst_buf
          destinationOffset:op.dst_off
                       size:op.len];
      }
    } else if (op.kind == RecordedOp::Kind::kBlitFill) {
      if (op.len > 0) {
        id<MTLBlitCommandEncoder> enc = ensure_blit();
        [enc fillBuffer:op.dst_buf range:NSMakeRange(op.dst_off, op.len) value:op.fill_val];
      }
    }
    if (prof) {
      id<MTLCommandBuffer> c = flush_cmd();
      if (c) {
        [c waitUntilCompleted];
        const double ms = (c.GPUEndTime > c.GPUStartTime) ? (c.GPUEndTime - c.GPUStartTime) * 1000.0 : 0.0;
        record_profile(op.name.empty() ? (op.kind == RecordedOp::Kind::kBlitCopy ? "blit_copy" : "blit_fill") : op.name,
                       ms);
      }
    }
    return Status::ok();
  }

  struct PsoCacheEntry {
    const char* lib = nullptr;
    const char* kern = nullptr;
    id<MTLComputePipelineState> pso = nil;
  };
  struct BufCacheEntry {
    uintptr_t base = 0;
    size_t size = 0;
    id<MTLBuffer> buf = nil;
  };
  static constexpr int kTrackedSlots = 16;
  static constexpr size_t kPsoCacheSize = 256;
  static constexpr size_t kBufCacheSize = 64;

  id<MTLComputePipelineState> lookup_pso_cached(const char* lib, const char* kern) const {
    const size_t h = (reinterpret_cast<uintptr_t>(kern) >> 3) ^ (reinterpret_cast<uintptr_t>(lib) >> 3);
    for (size_t i = 0; i < 4; ++i) {
      const auto& e = pso_cache_[(h + i) & (kPsoCacheSize - 1)];
      if (e.kern == kern && e.lib == lib) return e.pso;
      if (!e.kern) return nil;
    }
    return nil;
  }

  void insert_pso_cached(const char* lib, const char* kern, id<MTLComputePipelineState> pso) {
    const size_t h = (reinterpret_cast<uintptr_t>(kern) >> 3) ^ (reinterpret_cast<uintptr_t>(lib) >> 3);
    for (size_t i = 0; i < 4; ++i) {
      auto& e = pso_cache_[(h + i) & (kPsoCacheSize - 1)];
      if (!e.kern || (e.kern == kern && e.lib == lib)) {
        e.lib = lib;
        e.kern = kern;
        e.pso = pso;
        return;
      }
    }
    auto& e = pso_cache_[h & (kPsoCacheSize - 1)];
    e.lib = lib;
    e.kern = kern;
    e.pso = pso;
  }

  bool resolve_ptr_cached(const void* ptr, uint64_t gen, id<MTLBuffer>* out_buf, size_t* out_offset) {
    if (buf_cache_gen_ != gen) {
      for (size_t i = 0; i < buf_cache_count_; ++i) buf_cache_[i].buf = nil;
      buf_cache_count_ = 0;
      buf_cache_gen_ = gen;
    }
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    for (size_t i = 0; i < buf_cache_count_; ++i) {
      const auto& e = buf_cache_[i];
      if (addr >= e.base && addr < e.base + e.size) {
        *out_buf = e.buf;
        *out_offset = static_cast<size_t>(addr - e.base);
        if (i > 0) std::swap(buf_cache_[i], buf_cache_[i - 1]);
        return true;
      }
    }
    return false;
  }

  void insert_buf_cached(uintptr_t base, size_t size, id<MTLBuffer> buf) {
    const size_t n = std::min(buf_cache_count_, kBufCacheSize - 1);
    for (size_t i = n; i > 0; --i) buf_cache_[i] = buf_cache_[i - 1];
    buf_cache_[0] = BufCacheEntry{base, size, buf};
    if (buf_cache_count_ < kBufCacheSize) ++buf_cache_count_;
  }

 private:
  MetalDevice* dev_ = nullptr;
  id<MTLCommandQueue> queue_ = nil;
  id<MTLCommandBuffer> cmd_ = nil;
  id<MTLCommandBuffer> last_cmd_ = nil;
  id<MTLComputeCommandEncoder> compute_enc_ = nil;
  id<MTLBlitCommandEncoder> blit_enc_ = nil;
  id<MTLComputePipelineState> cur_pso_ = nil;
  uint32_t cur_smem_ = 0;
  uint32_t dispatches_since_sync_ = 0;
  id<MTLBuffer> cur_bufs_[kTrackedSlots] = {nil};
  size_t cur_offs_[kTrackedSlots] = {0};
  PsoCacheEntry pso_cache_[kPsoCacheSize];
  BufCacheEntry buf_cache_[kBufCacheSize];
  size_t buf_cache_count_ = 0;
  uint64_t buf_cache_gen_ = 0;
  bool capturing_ = false;
  std::vector<RecordedOp> captured_;
  std::vector<id<MTLBuffer>> staged_bufs_;
};

class MetalDevice final : public Device {
 public:
  MetalDevice(id<MTLDevice> dev, DeviceInfo info)
      : dev_(dev), info_(std::move(info)), vram_limit_bytes_(metal_vram_limit_bytes()) {}
  ~MetalDevice() override = default;

  id<MTLDevice> mtl_device() const { return dev_; }

  const DeviceInfo& info() const override { return info_; }

  Status memory_usage(size_t* free_bytes, size_t* total_bytes) override {
    size_t total = static_cast<size_t>(dev_.recommendedMaxWorkingSetSize);
    size_t used = static_cast<size_t>(dev_.currentAllocatedSize);
    if (vram_limit_bytes_ > 0) {
      total = std::min(total, vram_limit_bytes_);
      used = tracked_bytes_.load(std::memory_order_relaxed);
    }
    if (total_bytes) *total_bytes = total;
    if (free_bytes) *free_bytes = used < total ? (total - used) : 0;
    return Status::ok();
  }

  Result<Buffer> alloc(size_t bytes, MemoryKind kind) override {
    if (bytes == 0) return invalid_argument("metal: cannot allocate 0 bytes");
    if (vram_limit_bytes_ > 0) {
      const size_t cur = tracked_bytes_.load(std::memory_order_relaxed);
      if (bytes > vram_limit_bytes_ || cur > vram_limit_bytes_ - bytes) {
        return resource_exhausted("metal: allocation of %zu bytes exceeds VRAM limit (%zu / %zu bytes used)",
                                  bytes, cur, vram_limit_bytes_);
      }
    }
    @autoreleasepool {
      // Unified memory on Apple Silicon: StorageModeShared gives direct CPU + GPU access.
      const MTLResourceOptions opts = MTLResourceStorageModeShared;
      id<MTLBuffer> buf = [dev_ newBufferWithLength:bytes options:opts];
      if (!buf) {
        return resource_exhausted("metal: failed to allocate %zu bytes", bytes);
      }
      void* ptr = buf.contents;
      if (!ptr) return internal_error("metal: shared buffer returned null contents");
      static const bool mlock_enabled = []() {
        const char* v = std::getenv("TS_MTL_MLOCK");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
      }();
      bool locked = false;
      if (mlock_enabled && kind == MemoryKind::kDevice && bytes >= (size_t{4} << 20)) {
        locked = (::mlock(ptr, bytes) == 0);
      }
      {
        std::lock_guard<std::mutex> lock(alloc_mu_);
        if (vram_limit_bytes_ > 0) {
          const size_t cur = tracked_bytes_.load(std::memory_order_relaxed);
          if (bytes > vram_limit_bytes_ || cur > vram_limit_bytes_ - bytes) {
            if (locked) (void)::munlock(ptr, bytes);
            return resource_exhausted("metal: allocation of %zu bytes exceeds VRAM limit (%zu / %zu bytes used)",
                                      bytes, cur, vram_limit_bytes_);
          }
        }
        allocs_[reinterpret_cast<uintptr_t>(ptr)] = AllocEntry{buf, bytes, kind, locked};
        tracked_bytes_.fetch_add(bytes, std::memory_order_relaxed);
      }
      return wrap_buffer(this, ptr, bytes, kind);
    }
  }

  uint64_t alloc_gen() const { return alloc_gen_.load(std::memory_order_acquire); }

  bool resolve_ptr_range(const void* ptr, uintptr_t* out_base, size_t* out_size, id<MTLBuffer>* out_buf,
                         size_t* out_offset) const {
    if (!ptr) return false;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    std::lock_guard<std::mutex> lock(alloc_mu_);
    auto it = allocs_.upper_bound(addr);
    if (it == allocs_.begin()) return false;
    --it;
    const uintptr_t base = it->first;
    if (addr >= base && addr < base + it->second.size) {
      if (out_base) *out_base = base;
      if (out_size) *out_size = it->second.size;
      *out_buf = it->second.buf;
      *out_offset = static_cast<size_t>(addr - base);
      return true;
    }
    return false;
  }

  bool resolve_ptr(const void* ptr, id<MTLBuffer>* out_buf, size_t* out_offset) const {
    return resolve_ptr_range(ptr, nullptr, nullptr, out_buf, out_offset);
  }

  Status check_range(const Buffer& b, size_t off, size_t bytes, const char* what) const {
    if (!b.valid()) return invalid_argument("%s: invalid buffer", what);
    if (off > b.size() || bytes > b.size() - off)
      return out_of_range("%s: [%zu, +%zu) exceeds buffer of %zu bytes", what, off, bytes, b.size());
    return Status::ok();
  }

  Status copy_to_device(Buffer& dst, size_t dst_offset, const void* src, size_t bytes) override {
    TS_RETURN_IF_ERROR(check_range(dst, dst_offset, bytes, "copy_to_device"));
    if (bytes > 0 && !src) return invalid_argument("copy_to_device: null src");
    if (bytes > 0) std::memcpy(static_cast<uint8_t*>(dst.data()) + dst_offset, src, bytes);
    return Status::ok();
  }

  Status copy_to_host(void* dst, const Buffer& src, size_t src_offset, size_t bytes) override {
    TS_RETURN_IF_ERROR(check_range(src, src_offset, bytes, "copy_to_host"));
    if (bytes > 0 && !dst) return invalid_argument("copy_to_host: null dst");
    if (bytes > 0) std::memcpy(dst, static_cast<const uint8_t*>(src.data()) + src_offset, bytes);
    return Status::ok();
  }

  Status copy_device(Buffer& dst, size_t dst_offset, const Buffer& src, size_t src_offset, size_t bytes) override {
    TS_RETURN_IF_ERROR(check_range(dst, dst_offset, bytes, "copy_device dst"));
    TS_RETURN_IF_ERROR(check_range(src, src_offset, bytes, "copy_device src"));
    if (bytes > 0) {
      std::memmove(static_cast<uint8_t*>(dst.data()) + dst_offset,
                   static_cast<const uint8_t*>(src.data()) + src_offset, bytes);
    }
    return Status::ok();
  }

  Status copy_to_device_async(Buffer& dst, size_t dst_offset, const void* src, size_t bytes, Stream& stream) override {
    TS_RETURN_IF_ERROR(check_range(dst, dst_offset, bytes, "copy_to_device_async"));
    if (bytes == 0) return Status::ok();
    if (!src) return invalid_argument("copy_to_device_async: null src");
    auto& ms = static_cast<MetalStream&>(stream);
    id<MTLBuffer> dst_buf = nil;
    size_t dst_off = 0;
    if (!resolve_ptr(static_cast<const uint8_t*>(dst.data()) + dst_offset, &dst_buf, &dst_off))
      return internal_error("copy_to_device_async: unknown dst buffer");
    id<MTLBuffer> src_buf = nil;
    size_t src_off = 0;
    if (resolve_ptr(src, &src_buf, &src_off)) {
      RecordedOp op;
      op.kind = RecordedOp::Kind::kBlitCopy;
      op.dst_buf = dst_buf;
      op.dst_off = dst_off;
      op.src_buf = src_buf;
      op.src_off = src_off;
      op.len = bytes;
      if (ms.capturing()) {
        ms.record_op(std::move(op));
        return Status::ok();
      }
      return ms.execute_op(op);
    }
    // Pageable host pointer: stage into a temporary shared MTLBuffer and blit in-order on the stream.
    @autoreleasepool {
      id<MTLBuffer> tmp = [dev_ newBufferWithBytes:src length:bytes options:MTLResourceStorageModeShared];
      if (!tmp) return resource_exhausted("copy_to_device_async: staging alloc failed (%zu bytes)", bytes);
      RecordedOp op;
      op.kind = RecordedOp::Kind::kBlitCopy;
      op.dst_buf = dst_buf;
      op.dst_off = dst_off;
      op.src_buf = tmp;
      op.src_off = 0;
      op.len = bytes;
      if (ms.capturing()) {
        ms.record_op(std::move(op));
        return Status::ok();
      }
      ms.retain_staging(tmp);
      return ms.execute_op(op);
    }
  }

  Status copy_to_host_async(void* dst, const Buffer& src, size_t src_offset, size_t bytes, Stream& stream) override {
    TS_RETURN_IF_ERROR(check_range(src, src_offset, bytes, "copy_to_host_async"));
    if (bytes == 0) return Status::ok();
    if (!dst) return invalid_argument("copy_to_host_async: null dst");
    auto& ms = static_cast<MetalStream&>(stream);
    id<MTLBuffer> src_buf = nil;
    size_t src_off = 0;
    if (!resolve_ptr(static_cast<const uint8_t*>(src.data()) + src_offset, &src_buf, &src_off))
      return internal_error("copy_to_host_async: unknown src buffer");
    id<MTLBuffer> dst_buf = nil;
    size_t dst_off = 0;
    if (resolve_ptr(dst, &dst_buf, &dst_off)) {
      RecordedOp op;
      op.kind = RecordedOp::Kind::kBlitCopy;
      op.dst_buf = dst_buf;
      op.dst_off = dst_off;
      op.src_buf = src_buf;
      op.src_off = src_off;
      op.len = bytes;
      if (ms.capturing()) {
        ms.record_op(std::move(op));
        return Status::ok();
      }
      return ms.execute_op(op);
    }
    // Pageable host pointer: synchronize stream then copy directly from shared buffer.
    TS_RETURN_IF_ERROR(ms.synchronize());
    std::memcpy(dst, static_cast<const uint8_t*>(src.data()) + src_offset, bytes);
    return Status::ok();
  }

  Status copy_device_async(Buffer& dst, size_t dst_offset, const Buffer& src, size_t src_offset, size_t bytes,
                           Stream& stream) override {
    TS_RETURN_IF_ERROR(check_range(dst, dst_offset, bytes, "copy_device_async dst"));
    TS_RETURN_IF_ERROR(check_range(src, src_offset, bytes, "copy_device_async src"));
    if (bytes == 0) return Status::ok();
    auto& ms = static_cast<MetalStream&>(stream);
    id<MTLBuffer> dst_buf = nil, src_buf = nil;
    size_t dst_off = 0, src_off = 0;
    if (!resolve_ptr(static_cast<const uint8_t*>(dst.data()) + dst_offset, &dst_buf, &dst_off) ||
        !resolve_ptr(static_cast<const uint8_t*>(src.data()) + src_offset, &src_buf, &src_off))
      return internal_error("copy_device_async: unknown buffer");
    RecordedOp op;
    op.kind = RecordedOp::Kind::kBlitCopy;
    op.dst_buf = dst_buf;
    op.dst_off = dst_off;
    op.src_buf = src_buf;
    op.src_off = src_off;
    op.len = bytes;
    if (ms.capturing()) {
      ms.record_op(std::move(op));
      return Status::ok();
    }
    return ms.execute_op(op);
  }

  Status fill_bytes_async(Buffer& dst, size_t offset, uint8_t value, size_t bytes, Stream& stream) override {
    TS_RETURN_IF_ERROR(check_range(dst, offset, bytes, "fill_bytes_async"));
    if (bytes == 0) return Status::ok();
    auto& ms = static_cast<MetalStream&>(stream);
    id<MTLBuffer> dst_buf = nil;
    size_t dst_off = 0;
    if (!resolve_ptr(static_cast<const uint8_t*>(dst.data()) + offset, &dst_buf, &dst_off))
      return internal_error("fill_bytes_async: unknown buffer");
    RecordedOp op;
    op.kind = RecordedOp::Kind::kBlitFill;
    op.dst_buf = dst_buf;
    op.dst_off = dst_off;
    op.len = bytes;
    op.fill_val = value;
    if (ms.capturing()) {
      ms.record_op(std::move(op));
      return Status::ok();
    }
    return ms.execute_op(op);
  }

  Result<std::unique_ptr<Stream>> create_stream() override {
    @autoreleasepool {
      id<MTLCommandQueue> q = [dev_ newCommandQueue];
      if (!q) return device_error("metal: newCommandQueue failed");
      return std::unique_ptr<Stream>(new MetalStream(this, q));
    }
  }

  Result<std::unique_ptr<Event>> create_event(bool timing) override {
    return std::unique_ptr<Event>(new MetalEvent(timing));
  }

  Status synchronize() override { return Status::ok(); }
  Status make_current() override { return Status::ok(); }

  Result<id<MTLComputePipelineState>> get_pipeline(const char* lib_name, const char* msl_src, const char* kernel_name) {
    const std::string key = std::string(lib_name) + "::" + kernel_name;
    {
      std::lock_guard<std::mutex> lock(pso_mu_);
      auto it = psos_.find(key);
      if (it != psos_.end()) return it->second;
    }
    @autoreleasepool {
      id<MTLLibrary> lib = nil;
      {
        std::lock_guard<std::mutex> lock(pso_mu_);
        auto it = libs_.find(lib_name);
        if (it != libs_.end()) lib = it->second;
      }
      if (!lib) {
        NSError* err = nil;
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.mathMode = MTLMathModeSafe;
        NSString* src = [NSString stringWithUTF8String:msl_src];
        lib = [dev_ newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
          return device_error("metal: MSL compile failed (%s): %s", lib_name,
                              err ? err.localizedDescription.UTF8String : "unknown");
        }
        std::lock_guard<std::mutex> lock(pso_mu_);
        libs_[lib_name] = lib;
      }
      NSString* fn_name = [NSString stringWithUTF8String:kernel_name];
      id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
      if (!fn) {
        return internal_error("metal: kernel '%s' not found in library '%s'", kernel_name, lib_name);
      }
      NSError* err = nil;
      id<MTLComputePipelineState> pso = [dev_ newComputePipelineStateWithFunction:fn error:&err];
      if (!pso) {
        return device_error("metal: pipeline creation failed (%s): %s", kernel_name,
                            err ? err.localizedDescription.UTF8String : "unknown");
      }
      std::lock_guard<std::mutex> lock(pso_mu_);
      psos_[key] = pso;
      return pso;
    }
  }

  void mark_graph_captured() { graphs_ever_captured_.store(true, std::memory_order_release); }

  void* get_scratch(const char* tag, size_t bytes, bool capturing, MetalStream* ms = nullptr) {
    if (!tag || bytes == 0) return nullptr;
    Buffer old_buf;
    void* ptr = nullptr;
    {
      std::lock_guard<std::mutex> lock(scratch_mu_);
      auto it = scratch_.find(tag);
      if (it != scratch_.end() && it->second.size() >= bytes) return it->second.data();
      auto buf = alloc(bytes, MemoryKind::kDevice);
      if (!buf.is_ok()) return nullptr;
      ptr = buf.value().data();
      if (it != scratch_.end()) {
        if (capturing || graphs_ever_captured_.load(std::memory_order_acquire)) {
          // Keep the replaced buffer alive for the lifetime of the device so any already-captured
          // MetalGraph referencing the previous pointer never dangles.
          retired_scratch_.push_back(std::move(it->second));
        } else {
          old_buf = std::move(it->second);
        }
        it->second = std::move(buf.value());
      } else {
        scratch_.emplace(tag, std::move(buf.value()));
      }
    }
    if (old_buf.data() && ms && !ms->idle()) {
      (void)ms->synchronize();
    }
    return ptr;
  }

  void release_scratch(const char* tag, bool capturing) {
    if (!tag || capturing) return;
    std::lock_guard<std::mutex> lock(scratch_mu_);
    scratch_.erase(tag);
  }

 protected:
  void free_buffer(void* data, MemoryKind) override {
    if (!data) return;
    std::lock_guard<std::mutex> lock(alloc_mu_);
    auto it = allocs_.find(reinterpret_cast<uintptr_t>(data));
    if (it != allocs_.end()) {
      if (it->second.mlocked) (void)::munlock(data, it->second.size);
      tracked_bytes_.fetch_sub(it->second.size, std::memory_order_relaxed);
      allocs_.erase(it);
      alloc_gen_.fetch_add(1, std::memory_order_release);
    }
  }

 private:
  id<MTLDevice> dev_ = nil;
  DeviceInfo info_;
  size_t vram_limit_bytes_ = 0;
  std::atomic<size_t> tracked_bytes_{0};
  mutable std::mutex alloc_mu_;
  std::map<uintptr_t, AllocEntry> allocs_;
  std::atomic<uint64_t> alloc_gen_{1};
  std::mutex pso_mu_;
  std::unordered_map<std::string, id<MTLLibrary>> libs_;
  std::unordered_map<std::string, id<MTLComputePipelineState>> psos_;
  std::mutex scratch_mu_;
  std::unordered_map<std::string, Buffer> scratch_;
  std::vector<Buffer> retired_scratch_;
  std::atomic<bool> graphs_ever_captured_{false};
};

Result<std::unique_ptr<Graph>> MetalStream::end_capture() {
  if (!capturing_) return invalid_argument("MetalStream: not capturing");
  capturing_ = false;
  std::vector<RecordedOp> ops = std::move(captured_);
  captured_.clear();
  if (dev_) dev_->mark_graph_captured();
  return std::unique_ptr<Graph>(new MetalGraph(std::move(ops)));
}

Status MetalGraph::launch(Stream& stream) {
  @autoreleasepool {
    auto& ms = static_cast<MetalStream&>(stream);
    for (const auto& op : ops_) {
      TS_RETURN_IF_ERROR(ms.execute_op(op));
    }
    return Status::ok();
  }
}

Status MetalEvent::record(Stream& stream) {
  @autoreleasepool {
    auto& ms = static_cast<MetalStream&>(stream);
    cb_ = ms.flush_cmd();
    if (!cb_) {
      // Empty stream: record a lightweight empty command buffer for timing/ordering.
      cb_ = ms.ensure_cmd();
      cb_ = ms.flush_cmd();
    }
    recorded_ = true;
    timestamp_ms_ =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    return Status::ok();
  }
}

Status MetalEvent::synchronize() {
  if (!recorded_ || !cb_) return Status::ok();
  [cb_ waitUntilCompleted];
  if (cb_.status == MTLCommandBufferStatusError) {
    NSError* err = cb_.error;
    return device_error("metal event sync failed: %s", err ? err.localizedDescription.UTF8String : "unknown");
  }
  if (timing_ && cb_.GPUEndTime > 0.0) {
    timestamp_ms_ = cb_.GPUEndTime * 1000.0;
  } else {
    timestamp_ms_ =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
  }
  return Status::ok();
}

bool MetalEvent::done() {
  if (!recorded_ || !cb_) return true;
  const MTLCommandBufferStatus st = cb_.status;
  return st == MTLCommandBufferStatusCompleted || st == MTLCommandBufferStatusError;
}

Status MetalEvent::wait_on(Stream& stream) {
  if (!recorded_ || !cb_) return Status::ok();
  (void)stream;
  [cb_ waitUntilCompleted];
  return Status::ok();
}

Result<float> MetalEvent::elapsed_ms_since(const Event& start) const {
  const auto& s = static_cast<const MetalEvent&>(start);
  if (!timing_ || !s.timing_) return invalid_argument("metal: elapsed_ms_since requires timing events");
  if (!recorded_ || !s.recorded_) return invalid_argument("metal: event not recorded");
  double dt = timestamp_ms_ - s.timestamp_ms_;
  if (dt <= 0.0) dt = 0.001;
  return static_cast<float>(dt);
}

DeviceInfo make_device_info(id<MTLDevice> dev, int index) {
  DeviceInfo info;
  info.index = index;
  info.name = dev.name ? dev.name.UTF8String : "Apple Metal GPU";
  std::string arch;
  for (char c : info.name) {
    if (c >= 'A' && c <= 'Z') arch.push_back(static_cast<char>(c - 'A' + 'a'));
    else if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) arch.push_back(c);
    else if (c == ' ' || c == '-') arch.push_back('_');
  }
  if (arch.rfind("apple_", 0) != 0) arch = "apple_" + arch;
  info.arch = arch;
  info.compute_units = 64;  // M1 Ultra has 64 GPU cores; Metal doesn't expose core count directly
  info.warp_size = 32;      // Apple Silicon SIMD width is 32
  info.max_threads_per_block = static_cast<int>(dev.maxThreadsPerThreadgroup.width);
  info.shared_mem_per_block = static_cast<size_t>(dev.maxThreadgroupMemoryLength);
  info.total_memory = static_cast<size_t>(dev.recommendedMaxWorkingSetSize);
  size_t used = static_cast<size_t>(dev.currentAllocatedSize);
  const size_t vram_limit = metal_vram_limit_bytes();
  if (vram_limit > 0) {
    info.total_memory = std::min(info.total_memory, vram_limit);
    used = 0;
  }
  info.free_memory = used < info.total_memory ? (info.total_memory - used) : 0;
  info.integrated = dev.hasUnifiedMemory ? true : false;
  info.managed_memory = true;
  return info;
}

class MetalBackend final : public Backend {
 public:
  explicit MetalBackend(NSArray<id<MTLDevice>>* devices) : devices_(devices) {}
  const char* name() const override { return "metal"; }
  int device_count() const override { return static_cast<int>(devices_.count); }
  Result<DeviceInfo> device_info(int index) const override {
    if (index < 0 || index >= device_count()) return out_of_range("metal: device %d out of range", index);
    return make_device_info(devices_[static_cast<NSUInteger>(index)], index);
  }
  Result<std::unique_ptr<Device>> open_device(int index) override {
    if (index < 0 || index >= device_count()) return out_of_range("metal: device %d out of range", index);
    id<MTLDevice> dev = devices_[static_cast<NSUInteger>(index)];
    return std::unique_ptr<Device>(new MetalDevice(dev, make_device_info(dev, index)));
  }

 private:
  NSArray<id<MTLDevice>>* devices_;
};

}  // namespace

Result<std::unique_ptr<Backend>> create_metal_backend() {
  @autoreleasepool {
    NSArray<id<MTLDevice>>* devs = MTLCopyAllDevices();
    if (!devs || devs.count == 0) {
      id<MTLDevice> d = MTLCreateSystemDefaultDevice();
      if (!d) return unavailable("metal: no Metal devices found");
      devs = @[ d ];
    }
    return std::unique_ptr<Backend>(new MetalBackend(devs));
  }
}

Status dispatch(Stream& stream, const Dispatch& d) {
  if (!d.library_name || !d.msl_source || !d.kernel_name)
    return invalid_argument("metal::dispatch: missing library/source/kernel name");
  TS_RETURN_IF_ERROR(stream.begin_launch(d.kernel_name));
  auto& ms = static_cast<MetalStream&>(stream);
  MetalDevice* dev = ms.device();

  id<MTLComputePipelineState> pso = ms.lookup_pso_cached(d.library_name, d.kernel_name);
  if (!pso) {
    TS_ASSIGN_OR_RETURN(pso, dev->get_pipeline(d.library_name, d.msl_source, d.kernel_name));
    ms.insert_pso_cached(d.library_name, d.kernel_name, pso);
  }

  const uint64_t gen = dev->alloc_gen();
  if (!ms.capturing() && !MetalStream::profile_enabled()) {
    id<MTLComputeCommandEncoder> enc = ms.ensure_compute();
    ms.bind_pso(enc, pso);
    for (int i = 0; i < d.num_bufs; ++i) {
      const void* ptr = d.bufs[i].ptr;
      if (!ptr) continue;
      id<MTLBuffer> buf = nil;
      size_t off = 0;
      if (!ms.resolve_ptr_cached(ptr, gen, &buf, &off)) {
        uintptr_t base = 0;
        size_t sz = 0;
        if (!dev->resolve_ptr_range(ptr, &base, &sz, &buf, &off)) {
          return invalid_argument("metal::dispatch(%s): buffer arg %d (slot %d) is not a Metal allocation",
                                  d.kernel_name, i, d.bufs[i].index);
        }
        ms.insert_buf_cached(base, sz, buf);
      }
      ms.bind_buffer(enc, buf, off, d.bufs[i].index);
    }
    for (int i = 0; i < d.num_bytes; ++i) {
      if (!d.bytes[i].data || d.bytes[i].size == 0) continue;
      ms.bind_bytes(enc, d.bytes[i].data, d.bytes[i].size, d.bytes[i].index);
    }
    ms.bind_smem(enc, d.smem_bytes);
    [enc dispatchThreadgroups:MTLSizeMake(d.grid[0], d.grid[1], d.grid[2])
        threadsPerThreadgroup:MTLSizeMake(d.tg[0], d.tg[1], d.tg[2])];
    ms.note_compute_dispatch();
    return Status::ok();
  }

  RecordedOp op;
  op.kind = RecordedOp::Kind::kCompute;
  if (MetalStream::profile_enabled()) op.name = d.kernel_name;
  op.pso = pso;
  op.grid = MTLSizeMake(d.grid[0], d.grid[1], d.grid[2]);
  op.tg = MTLSizeMake(d.tg[0], d.tg[1], d.tg[2]);
  op.smem_bytes = d.smem_bytes;
  op.bufs.reserve(static_cast<size_t>(d.num_bufs));
  for (int i = 0; i < d.num_bufs; ++i) {
    const void* ptr = d.bufs[i].ptr;
    if (!ptr) continue;
    id<MTLBuffer> buf = nil;
    size_t off = 0;
    if (!ms.resolve_ptr_cached(ptr, gen, &buf, &off)) {
      uintptr_t base = 0;
      size_t sz = 0;
      if (!dev->resolve_ptr_range(ptr, &base, &sz, &buf, &off)) {
        return invalid_argument("metal::dispatch(%s): buffer arg %d (slot %d) is not a Metal allocation",
                                d.kernel_name, i, d.bufs[i].index);
      }
      ms.insert_buf_cached(base, sz, buf);
    }
    op.bufs.push_back(RecordedOp::BufBind{d.bufs[i].index, buf, off});
  }
  op.bytes.reserve(static_cast<size_t>(d.num_bytes));
  for (int i = 0; i < d.num_bytes; ++i) {
    if (!d.bytes[i].data || d.bytes[i].size == 0) continue;
    RecordedOp::BytesBind by;
    by.index = d.bytes[i].index;
    by.data.resize(d.bytes[i].size);
    std::memcpy(by.data.data(), d.bytes[i].data, d.bytes[i].size);
    op.bytes.push_back(std::move(by));
  }

  if (ms.capturing()) {
    ms.record_op(std::move(op));
    return Status::ok();
  }
  return ms.execute_op(op);
}

void* scratch_buffer(Stream& stream, const char* tag, size_t bytes) {
  auto& ms = static_cast<MetalStream&>(stream);
  return ms.device()->get_scratch(tag, bytes, ms.capturing(), &ms);
}

void release_scratch(Stream& stream, const char* tag) {
  auto& ms = static_cast<MetalStream&>(stream);
  ms.device()->release_scratch(tag, ms.capturing());
}

}  // namespace metal
}  // namespace backend
}  // namespace ts
