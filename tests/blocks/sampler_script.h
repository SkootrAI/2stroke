// The sampler tests in three processes, so that no process moves host memory while the GPU works (linear_rig.h says why):
//   twostroke_sampler_prepare   no device: writes every device operation of the tests, inputs included, to scripts
//   twostroke_sampler_record    the GPU process: plays the scripts through one pinned buffer and writes what it reads back
//   twostroke_sampler_check     no device: the same test code again, with the records in the place of the device
// The test code (test_sampler_gpu.cpp) runs in the first and the last one. Device addresses in a script are offsets into
// the record process's arena, from kBase. Directory: $TWOSTROKE_BLOCKS_RECORDS (default blocks_records).
#pragma once

#include <sys/stat.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "blocks/sampler/sampler.h"

namespace ts {
namespace sampler_script {

constexpr uint64_t kBase = uint64_t{1} << 44;
constexpr uint64_t kArena = uint64_t{1} << 30;  // the tests' buffers
constexpr uint32_t kMagic = 0x53535431;

enum class Op : uint32_t {
  kEnd = 0,
  kFill,      // a, n, value
  kUpload,    // a, n; n bytes follow
  kDown,      // a, n; n bytes go to the record
  kEqual,     // a, b, n; one byte goes to the record
  kSample,    // SampleOp follows
  kSeed,      // HistoryOp follows
  kMark,      // HistoryOp follows
  kPhilox,    // PhiloxOp follows
  kInkling,   // SampleOp follows: the same arguments for the Inkling sampler
};

struct Head {
  Op op = Op::kEnd;
  uint32_t value = 0;
  uint64_t a = 0, b = 0, n = 0;
};

enum Which : int32_t { kGeneric, kSelected151669, kFixed200058, kFixed151669, kFixed248320, kTrial248320, kBuilds };

// args: pointers as kBase + offset. The workspace is the record process's own, of exactly the needed size.
struct SampleOp {
  blocks::sampler::SamplerArgs args;
  int32_t build = kGeneric;
  int32_t ws_short = 0;      // bytes taken off the workspace size
  int32_t expect_ok = 1;     // 0: the launcher must refuse
  int32_t pad = 0;
};
struct HistoryOp {
  int32_t vocab = 0, n = 0, seq = 0, pad = 0;
  uint64_t ids = 0, counts = 0, seen = 0, rng = 0;
};
struct PhiloxOp {
  uint64_t seed = 0, step = 0, out = 0;
  int32_t n = 0, pad = 0;
};

inline std::string record_file(const std::string& name, const char* suffix) {
  const char* d = std::getenv("TWOSTROKE_BLOCKS_RECORDS");
  const std::string dir = d && *d ? d : "blocks_records";
  ::mkdir(dir.c_str(), 0755);
  return dir + "/sampler_" + name + suffix;
}

inline void put(std::FILE* f, const void* p, size_t n) {
  if (n && std::fwrite(p, 1, n, f) != n) throw std::runtime_error("cannot write a script or record");
}
inline void get(std::FILE* f, void* p, size_t n) {
  if (n && std::fread(p, 1, n, f) != n) throw std::runtime_error("a script or record is short");
}

// FNV-1a of a script, so a record of another script is refused.
inline uint64_t file_hash(const std::string& path) {
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return 0;
  uint64_t h = 1469598103934665603ull;
  std::vector<uint64_t> buf(1 << 17);
  size_t n;
  while ((n = std::fread(buf.data(), 1, buf.size() * 8, f)) > 0) {
    if (n % 8) std::memset(reinterpret_cast<uint8_t*>(buf.data()) + n, 0, 8 - n % 8);
    for (size_t i = 0; i < (n + 7) / 8; ++i) h = (h ^ buf[i]) * 1099511628211ull;
  }
  std::fclose(f);
  return h;
}

// What the test code sees. Not for the record process.
class Script {
 public:
  Script(const char* name, bool checking) : checking_(checking) {
    const std::string in = record_file(name, ".script");
    if (checking_) {
      rec_ = std::fopen(record_file(name, ".rec").c_str(), "rb");
      if (!rec_) return;
      uint64_t h[2] = {};
      get(rec_, h, 16);
      if (h[0] != kMagic || h[1] != file_hash(in)) throw std::runtime_error("the record is of another script");
    } else {
      out_ = std::fopen(in.c_str(), "wb");
      if (!out_) throw std::runtime_error("cannot write " + in);
      const uint32_t m[2] = {kMagic, 0};
      put(out_, m, 8);
    }
  }
  ~Script() {
    if (out_) {
      const Head end;
      std::fwrite(&end, 1, sizeof end, out_);
      std::fclose(out_);
    }
    if (rec_) std::fclose(rec_);
  }
  Script(const Script&) = delete;
  Script& operator=(const Script&) = delete;
  bool checking() const { return checking_; }
  bool missing() const { return checking_ && !rec_; }

  // All buffers so far are dead; the arena starts again.
  void reset() { used_ = 0; }
  template <typename T>
  T* zeros(size_t n) {
    T* p = reinterpret_cast<T*>(static_cast<uintptr_t>(kBase + used_));
    used_ = (used_ + n * sizeof(T) + 511) / 256 * 256;
    if (used_ > kArena) throw std::runtime_error("the script's arena is too small");
    fill(p, n, 0);
    return p;
  }
  template <typename T>
  void fill(T* p, size_t n, uint8_t v) {
    Head h;
    h.op = Op::kFill;
    h.value = v;
    h.a = addr(p);
    h.n = n * sizeof(T);
    emit(h);
  }
  template <typename T>
  void put_at(T* p, const std::vector<T>& v, size_t elem_off = 0) {
    Head h;
    h.op = Op::kUpload;
    h.a = addr(p + elem_off);
    h.n = v.size() * sizeof(T);
    emit(h, v.data(), h.n);
  }
  template <typename T>
  T* up(const std::vector<T>& v) {
    T* p = zeros<T>(v.empty() ? 1 : v.size());
    put_at(p, v);
    return p;
  }
  template <typename T>
  std::vector<T> down(const T* p, size_t n) {
    Head h;
    h.op = Op::kDown;
    h.a = addr(p);
    h.n = n * sizeof(T);
    emit(h);
    std::vector<typename std::remove_const<T>::type> v(n);
    if (checking_) get(rec_, v.data(), n * sizeof(T));
    return v;
  }
  // The bytes of two buffers are the same (compared in the record process). True while preparing.
  template <typename T>
  bool equal(const T* a, const T* b, size_t n) {
    Head h;
    h.op = Op::kEqual;
    h.a = addr(a);
    h.b = addr(b);
    h.n = n * sizeof(T);
    emit(h);
    uint8_t same = 1;
    if (checking_) get(rec_, &same, 1);
    return same == 1;
  }
  void sample(Which build, const blocks::sampler::SamplerArgs& a, bool expect_ok = true, int ws_short = 0, Op op = Op::kSample) {
    static_assert(std::is_trivially_copyable<SampleOp>::value, "written as bytes");
    SampleOp s;
    s.args = a;
    s.build = build;
    s.ws_short = ws_short;
    s.expect_ok = expect_ok;
    Head h;
    h.op = op;
    h.n = sizeof s;
    emit(h, &s, sizeof s);
  }
  void seed_history(int vocab, const int32_t* ids, int n, int seq, uint16_t* counts, uint32_t* seen, uint64_t* rng) {
    history(Op::kSeed, vocab, ids, n, seq, counts, seen, rng);
  }
  void mark_seen(int vocab, const int32_t* ids, int n, int seq, uint32_t* seen) {
    history(Op::kMark, vocab, ids, n, seq, nullptr, seen, nullptr);
  }
  void philox(uint64_t seed, uint64_t step, int n, uint32_t* out) {
    PhiloxOp p;
    p.seed = seed;
    p.step = step;
    p.n = n;
    p.out = addr(out);
    Head h;
    h.op = Op::kPhilox;
    h.n = sizeof p;
    emit(h, &p, sizeof p);
  }

 private:
  static uint64_t addr(const void* p) { return p ? static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p)) : 0; }
  void history(Op op, int vocab, const int32_t* ids, int n, int seq, uint16_t* counts, uint32_t* seen, uint64_t* rng) {
    HistoryOp o;
    o.vocab = vocab;
    o.n = n;
    o.seq = seq;
    o.ids = addr(ids);
    o.counts = addr(counts);
    o.seen = addr(seen);
    o.rng = addr(rng);
    Head h;
    h.op = op;
    h.n = sizeof o;
    emit(h, &o, sizeof o);
  }
  void emit(const Head& h, const void* data = nullptr, size_t n = 0) {
    if (checking_) return;
    put(out_, &h, sizeof h);
    put(out_, data, n);
  }
  bool checking_;
  uint64_t used_ = 0;
  std::FILE *out_ = nullptr, *rec_ = nullptr;
};

}  // namespace sampler_script
}  // namespace ts
