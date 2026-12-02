// The record / check split of the linear block tests. Host memory must not be registered and moved under a running GPU
// (a suspect of eGPU hangs), so a short GPU process only runs the kernels and writes what they gave to files, and a process
// without a device computes the references and checks. Both build the same inputs from the same index functions.
//
//   TS_BLOCKS_RECORD=1  the GPU process: one device arena and one pinned buffer for its whole life; every transfer goes
//                       through the pinned buffer in pieces; no large host array.
//   TS_BLOCKS_RECORD=0  the check process: links no runtime.
// The directory is $TWOSTROKE_BLOCKS_RECORDS (default blocks_records).
#pragma once

#include <sys/stat.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/test.h"
#include "kernels/dense/dense_format.h"
#if TS_BLOCKS_RECORD
#include "backend/backend.h"
#include "kernels/dense/dense.h"
#endif
#if TS_BLOCKS_RECORD && !TS_BLOCKS_EMU
#include "device_trace.h"
#endif
#if TS_BLOCKS_EMU  // the record process on the host device layer (tests/blocks/emu)
#include "backend/host/host_backend.h"
#endif

namespace ts {
namespace blocks_test {

// A uniform value in [-scale, scale) from (seed, index).
inline float value(uint64_t seed, size_t i, float scale) {
  uint64_t z = (static_cast<uint64_t>(i) + seed * 0x9e3779b97f4a7c15ull + 1) * 0xbf58476d1ce4e5b9ull;
  z ^= z >> 29;
  z *= 0x94d049bb133111ebull;
  z ^= z >> 32;
  return (static_cast<float>(z & 0xffffff) / 8388608.0f - 1.0f) * scale;
}
inline uint16_t value_bf16(uint64_t seed, size_t i, float scale) { return kernels::dense::float_to_bf16_bits(value(seed, i, scale)); }
inline float to_float(uint16_t b) { return kernels::dense::bf16_bits_to_float(b); }

constexpr uint8_t kGuard = 0x7b;

// Emulated kernels are slow: the two processes of an emulated run skip what is large.
inline bool small_run() {
  const char* e = std::getenv("TWOSTROKE_BLOCKS_SMALL");
  return e && *e == '1';
}

inline std::string record_path(const char* test) {
  const char* d = std::getenv("TWOSTROKE_BLOCKS_RECORDS");
  const std::string dir = d && *d ? d : "blocks_records";
  ::mkdir(dir.c_str(), 0755);
  return dir + "/" + test + ".rec";
}

inline void ok_or_throw(const Status& s) {
  if (!s.is_ok()) throw std::runtime_error(s.to_string());
}

#if TS_BLOCKS_RECORD

// The process-wide GPU objects.
struct Gpu {
#if TS_BLOCKS_EMU
  static constexpr size_t kArena = size_t{512} << 20;
#else
  static constexpr size_t kArena = size_t{3} << 30;
#endif
  static constexpr size_t kPinned = size_t{32} << 20, kAlign = 256;
  std::unique_ptr<backend::Backend> backend;
  std::unique_ptr<backend::Device> host;       // emulation
#if !TS_BLOCKS_EMU
  std::unique_ptr<TracedDevice> traced;
#endif
  backend::Device* dev = nullptr;
  std::unique_ptr<backend::Stream> s;
  backend::Buffer arena, pinned;

  static Gpu* get() {
    static std::unique_ptr<Gpu> g = open();
    return g.get();
  }

 private:
  static std::unique_ptr<Gpu> open() {
    auto g = std::make_unique<Gpu>();
#if !TS_BLOCKS_EMU
    auto b = backend::create_default_backend();
    if (!b.is_ok() || (*b)->device_count() < 1) return nullptr;
    g->backend = std::move(*b);
#endif
    const auto take = [](auto r) {
      ok_or_throw(r.status());
      return std::move(*r);
    };
#if TS_BLOCKS_EMU
    g->host = backend::host::create_host_device();
    g->dev = g->host.get();
#else
    g->traced = std::make_unique<TracedDevice>(take(g->backend->open_device(0)));
    g->dev = g->traced->dev.get();
#endif
    g->s = take(g->dev->create_stream());
    g->arena = take(g->dev->alloc(kArena));
    g->pinned = take(g->dev->alloc(kPinned, backend::MemoryKind::kHostPinned));
    std::printf("  [device 0: %s]\n", g->dev->info().arch.c_str());
    return g;
  }
};

// One test's records. Device memory is the arena, from the start again at reset().
class Rig {
 public:
  explicit Rig(const char* test) : g_(*need()) {
    f_ = std::fopen(record_path(test).c_str(), "wb");
    if (!f_) throw std::runtime_error("cannot write the record file");
  }
  ~Rig() {
    if (f_) std::fclose(f_);
  }
  backend::Stream& s() { return *g_.s; }
  backend::Device& dev() { return *g_.dev; }
  void sync() { ok_or_throw(g_.s->synchronize()); }
  void reset() {
    sync();
    used_ = 0;
  }
  void* raw(size_t bytes) {
    const size_t off = used_;
    used_ = (used_ + bytes + 2 * Gpu::kAlign - 1) / Gpu::kAlign * Gpu::kAlign;
    if (used_ > Gpu::kArena) throw std::runtime_error("the test arena is too small");
    return g_.arena.as<uint8_t>() + off;
  }
  template <typename T>
  T* filled(size_t n, uint8_t byte) {
    T* p = static_cast<T*>(raw(n * sizeof(T)));
    fill(p, n * sizeof(T), byte);
    return p;
  }
  template <typename T>
  T* zeros(size_t n) { return filled<T>(n, 0); }
  void fill(void* p, size_t bytes, uint8_t byte) { ok_or_throw(g_.dev->fill_bytes_async(g_.arena, off(p), byte, bytes, *g_.s)); }
  // p[i] = fn(i).
  template <typename T, typename F>
  void put(T* p, size_t n, const F& fn) {
    const size_t per = Gpu::kPinned / sizeof(T);
    for (size_t at = 0; at < n; at += per) {
      const size_t c = std::min(per, n - at);
      sync();  // the pinned buffer may be in flight
      T* h = g_.pinned.as<T>();
      for (size_t i = 0; i < c; ++i) h[i] = fn(at + i);
      ok_or_throw(g_.dev->copy_to_device_async(g_.arena, off(p) + at * sizeof(T), h, c * sizeof(T), *g_.s));
    }
    sync();
  }
  template <typename T, typename F>
  T* up(size_t n, const F& fn) {
    T* p = static_cast<T*>(raw(n * sizeof(T)));
    put(p, n, fn);
    return p;
  }
  template <typename T>
  T* up(const std::vector<T>& v) { return up<T>(v.size(), [&](size_t i) { return v[i]; }); }
  // The bytes in the pinned buffer, until the next call.
  const uint8_t* peek(const void* p, size_t bytes, size_t at = 0) {
    if (at + bytes > Gpu::kPinned) throw std::runtime_error("peek is too large");
    sync();
    ok_or_throw(g_.dev->copy_to_host_async(g_.pinned.as<uint8_t>() + at, g_.arena, off(p), bytes, *g_.s));
    sync();
    return g_.pinned.as<uint8_t>() + at;
  }
  bool equal(const void* a, const void* b, size_t bytes) {
    const size_t half = Gpu::kPinned / 2;
    for (size_t at = 0; at < bytes; at += half) {
      const size_t c = std::min(half, bytes - at);
      const uint8_t* x = peek(static_cast<const uint8_t*>(a) + at, c);
      const uint8_t* y = peek(static_cast<const uint8_t*>(b) + at, c, half);
      if (std::memcmp(x, y, c) != 0) return false;
    }
    return true;
  }
  void save(const void* p, size_t bytes) {
    const uint64_t n = bytes;
    write(&n, 8);
    for (size_t at = 0; at < bytes; at += Gpu::kPinned) {
      const size_t c = std::min(Gpu::kPinned, bytes - at);
      write(peek(static_cast<const uint8_t*>(p) + at, c), c);
    }
  }
  // The generation of the device (11 or 12; 12 on the host), and a value of the host in the record.
  int32_t generation() const { return g_.dev->info().arch.compare(0, 5, "gfx11") == 0 ? 11 : 12; }
  void save_value(int32_t v) {
    const uint64_t n = sizeof v;
    write(&n, 8);
    write(&v, sizeof v);
  }

 private:
  static Gpu* need() {
    Gpu* g = Gpu::get();
    if (!g) SKIP("no GPU backend");
    return g;
  }
  size_t off(const void* p) const { return static_cast<size_t>(static_cast<const uint8_t*>(p) - g_.arena.as<uint8_t>()); }
  void write(const void* p, size_t n) {
    if (std::fwrite(p, 1, n, f_) != n) throw std::runtime_error("cannot write the record file");
  }
  Gpu& g_;
  std::FILE* f_ = nullptr;
  size_t used_ = 0;
};

#else

class Rig {
 public:
  explicit Rig(const char* test) {
    f_ = std::fopen(record_path(test).c_str(), "rb");
    if (!f_) SKIP("no record: run the record binary first");
  }
  ~Rig() {
    if (f_) std::fclose(f_);
  }
  std::vector<uint8_t> load(size_t bytes) {
    uint64_t n = 0;
    read(&n, 8);
    if (n != bytes) throw std::runtime_error("the record does not belong to this test");
    std::vector<uint8_t> v(bytes);
    read(v.data(), bytes);
    return v;
  }
  template <typename T>
  std::vector<T> load_as(size_t n) {
    const auto raw = load(n * sizeof(T));
    std::vector<T> v(n);
    std::memcpy(v.data(), raw.data(), raw.size());
    return v;
  }

 private:
  void read(void* p, size_t n) {
    if (std::fread(p, 1, n, f_) != n) throw std::runtime_error("the record is short");
  }
  std::FILE* f_ = nullptr;
};

#endif

}  // namespace blocks_test
}  // namespace ts
