// Shared by the GPU tests and the benchmark of the decode attention: a paged KV pool whose block ids are shuffled over
// the sequences and layers, the arrays of one step, and the three builds of a shape.
//
// The tests are compiled twice (GPU safety: the process that holds the device does no reference work, and no ordinary
// host memory is ever handed to a copy):
//   TS_ATTN_RECORD=1  runs the steps and writes what the device did to files; checks nothing
//   TS_ATTN_RECORD=2  the same with the host emulation in the place of the device (test_attn_emu.h): it proves the
//                     recording and the checks, not the kernel. TWOSTROKE_ATTN_MUTATE damages one thing
//   TS_ATTN_RECORD=0  has no device: reads the files, computes the FP64 reference and checks
// Every copy goes through one pinned buffer. The KV pool is filled by a test kernel; after each step another kernel
// compares it with a copy of itself on the device and only changed blocks come back.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>


#include "backend/backend.h"
#include "blocks/attn_decode.h"
#if defined(TS_ATTN_RIG_POLICY)
#include "test_prefill_fixed.h"  // policy_codec()
#elif defined(TS_ATTN_RIG_KV)
#include "blocks/attn_kv.h"
#endif
#include "core/device_error.h"
#include "test_attn_emu.h"
#include "test_attn_fixed.h"
#include "test_attn_kernels.h"
#include "test_attn_ref.h"

#ifndef TS_ATTN_RECORD
#define TS_ATTN_RECORD 1
#endif
#ifndef TS_ATTN_EMU
#define TS_ATTN_EMU 0  // 1: the record process on the host device layer (tests/blocks/emu): the kernels run as written, on fibers
#endif
#if TS_ATTN_RECORD == 1
#if TS_ATTN_EMU
#include "backend/host/host_backend.h"
#else
#include "device_trace.h"
#endif
#endif

namespace ts {
namespace attn_rig {

using namespace blocks;

inline void die(const Status& s, const char* file, int line) {
  std::fprintf(stderr, "%s:%d: %s\n", file, line, s.to_string().c_str());
  std::exit(1);
}
#define RIG_OK(expr)                                           \
  do {                                                         \
    const ::ts::Status rig_st_ = (expr);                       \
    if (!rig_st_.is_ok()) ::ts::attn_rig::die(rig_st_, __FILE__, __LINE__); \
  } while (0)
template <typename T>
T rig_value(Result<T> r) {
  if (!r.is_ok()) die(r.status(), __FILE__, __LINE__);
  return std::move(*r);
}

template <class F>
void parallel(int n, F f) {
  const int nt = std::min(n, 16);
  std::vector<std::thread> th;
  for (int t = 0; t < nt; ++t)
    th.emplace_back([=, &f] {
      for (int i = t; i < n; i += nt) f(i);
    });
  for (auto& t : th) t.join();
}

enum class Build { kRuntime, kClass, kFixed, kFourChains, kCopy, kAuto };
inline const char* build_name(Build b) {
  return b == Build::kRuntime ? "runtime" : b == Build::kClass ? "class" : b == Build::kFixed ? "fixed" : b == Build::kCopy ? "copy" : b == Build::kAuto ? "auto" : "four chains";
}
#if TS_ATTN_RECORD == 1
using Launch = Status (*)(backend::Stream&, const AttnShape&, const AttnOptions&, const AttnArgs&);
inline Launch fixed_build(const AttnShape& s) {
  return s.heads == 32 ? fixed_32x8x128::attn_decode : fixed_16x8x128::attn_decode;
}
inline Status launch_build(Build b, backend::Stream& st, const AttnShape& s, AttnOptions o, AttnArgs a) {
#if defined(TS_ATTN_RIG_POLICY)  // the same steps with FP16 through the KV policy: the records must not change
  if (b != Build::kFourChains) {
    if (b == Build::kAuto || b == Build::kCopy) a.q_codes = nullptr;
    if (b == Build::kFixed) a.q_codes = nullptr;
    a.kv.codec = policy_codec();
    o.build = AttnBuild::kRuntime;
    return attn_decode_kv(st, s, o, a);
  }
#endif
  if (b == Build::kAuto) {  // what the engine runs
    a.q_codes = nullptr;
    return attn_decode(st, s, o, a);
  }
  if (b == Build::kCopy) {
    a.q_codes = nullptr;  // the copies have no test output
    o.build = AttnBuild::kCopy;
    return attn_decode(st, s, o, a);
  }
  if (b == Build::kFixed) return fixed_build(s)(st, s, o, a);
  if (b == Build::kFourChains) return four_chains::attn_decode(st, s, o, a);
  o.build = b == Build::kRuntime ? AttnBuild::kRuntime : AttnBuild::kClass;
  return attn_decode(st, s, o, a);
}

#endif

struct Row {
  int seq = -1;
  int npast = 0;
  int angle_pos = -1;  // -1: npast
};

#if TS_ATTN_RECORD == 1
// The device and the one pinned buffer, for the life of the process. Every operation is traced (device_trace.h).
struct Machine {
  std::unique_ptr<backend::Backend> be;
#if TS_ATTN_EMU
  std::unique_ptr<backend::Device> traced;
#else
  std::unique_ptr<blocks_test::TracedDevice> traced;
#endif
  backend::Device* dev = nullptr;
  std::unique_ptr<backend::Stream> st;
  backend::Buffer pinned;
  static constexpr size_t kPinned = size_t{4} << 20;
};
inline Machine& machine() {
  static Machine m;
  static bool ready = false;
  if (!ready) {
    ready = true;
#if TS_ATTN_EMU
    m.traced = backend::host::create_host_device();
    m.dev = m.traced.get();
#else
    m.be = rig_value(backend::create_default_backend());
    m.traced = std::make_unique<blocks_test::TracedDevice>(rig_value(m.be->open_device(0)));
    m.dev = m.traced->dev.get();
#endif
    m.st = rig_value(m.dev->create_stream());
    m.pinned = rig_value(m.dev->alloc(Machine::kPinned, backend::MemoryKind::kHostPinned));
    std::printf("device %s\n", m.dev->info().arch.c_str());
  }
  return m;
}
#endif

// What one step did. Record: written to the file; check: read from it.
struct Step {
  std::vector<std::vector<uint16_t>> out;             // per row, sentinels where nothing was written
  std::vector<uint32_t> err;                          // per slot
  std::vector<int32_t> changed;                       // pool blocks that differ from before the step
  std::vector<std::vector<uint16_t>> blocks;          // their contents
  bool table_same = false;
  std::vector<float> part;                            // the workspace, when asked for
  std::vector<std::vector<uint16_t>> q;               // per row, the device's q codes (empty: a fixed build); sentinels
                                                      // where nothing was written
};

struct Rig {
  AttnShape shape;
  int seqs, layers, blocks_per_seq, num_blocks;
  size_t block_bytes;
  double gain;
  std::vector<int32_t> table, cap;
  std::vector<uint16_t> pool;  // check mode: what the device's pool held before the step
  std::vector<uint32_t> error;
  std::vector<uint16_t> q_gain, k_gain;
  backend::Buffer d_pool, d_shadow, d_table, d_table2, d_cap, d_err, d_rows, d_qkv, d_out, d_q, d_ws, d_turns, d_gain, d_mask;
  AttnOptions opt;
  int pad_qkv = 0, pad_out = 0;
  bool use_gains = true;
#if defined(TS_ATTN_RIG_KV)
  int kv_format = kKvFp16;  // blocks/attn_kv.h
  bool kv_copy = false;     // the exact copy, which has no test outputs
  backend::Buffer d_pair;   // pair scales, if the format has them
#endif
  int max_rows;
  FILE* file = nullptr;
  static constexpr uint16_t kSentinel = 0x5a5a;

  size_t qdim() const { return static_cast<size_t>(shape.heads) * shape.head_dim; }
  size_t kdim() const { return static_cast<size_t>(shape.kv_heads) * shape.head_dim; }
  size_t ld() const { return qdim() + 2 * kdim() + static_cast<size_t>(pad_qkv); }
  size_t out_ld() const { return qdim() + static_cast<size_t>(pad_out); }

  Rig(FILE* f, AttnShape sh, int seqs_, int max_ctx, int layers_ = 1, int rows_ = 16, double gain_ = 1.2, bool shadow = true,
      size_t kv_block_bytes = 0)
      : shape(sh), seqs(seqs_), layers(layers_), gain(gain_), max_rows(rows_), file(f) {
    blocks_per_seq = backend::div_up(max_ctx, kKvBlockTokens);
    num_blocks = seqs * layers * blocks_per_seq + 3;
    block_bytes = kv_block_bytes ? kv_block_bytes : static_cast<size_t>(4) * kKvBlockTokens * kdim();
    std::vector<int32_t> ids(static_cast<size_t>(num_blocks));
    for (int i = 0; i < num_blocks; ++i) ids[static_cast<size_t>(i)] = i;
    uint64_t z = 12345;
    for (size_t i = ids.size(); i-- > 1;) {
      z = z * 6364136223846793005ull + 1442695040888963407ull;
      std::swap(ids[i], ids[(z >> 33) % (i + 1)]);
    }
    table.assign(static_cast<size_t>(seqs) * layers * blocks_per_seq, -1);
    for (size_t i = 0; i < table.size(); ++i) table[i] = ids[i];
    cap.assign(static_cast<size_t>(seqs), blocks_per_seq * kKvBlockTokens);
    error.assign(static_cast<size_t>(seqs), 0);
    for (int j = 0; j < sh.head_dim; ++j) {
      q_gain.push_back(attn_ref::to_bf16(gain * (1.0 + 0.35 * attn_ref::noise(101, j, 0))));
      k_gain.push_back(attn_ref::to_bf16(gain * (1.0 + 0.35 * attn_ref::noise(102, j, 0))));
    }
    // keys of about unit variance times the gain, values around one
    std::vector<uint16_t> lut(2 * kPoolLut);
    for (int i = 0; i < kPoolLut; ++i) {
      lut[static_cast<size_t>(i)] = attn_ref::to_f16(gain * attn_ref::noise(201, i, 0));
      lut[static_cast<size_t>(kPoolLut + i)] = attn_ref::to_f16(attn_ref::noise(202, i, 0));
    }
#if TS_ATTN_RECORD == 1
    d_pool = alloc(block_bytes * static_cast<size_t>(num_blocks));
    if (shadow) d_shadow = alloc(d_pool.size());
    d_table = alloc(table.size() * 4);
    d_table2 = alloc(table.size() * 4);
    d_cap = alloc(cap.size() * 4);
    d_err = alloc(error.size() * 4);
    d_mask = alloc(static_cast<size_t>(num_blocks) * 4);
    d_rows = alloc(static_cast<size_t>(max_rows) * 4 * 5);
    d_qkv = alloc(static_cast<size_t>(max_rows) * (qdim() + 2 * kdim() + 64) * 2);
    d_out = alloc(static_cast<size_t>(max_rows) * (qdim() + 64) * 2);
    d_q = alloc(static_cast<size_t>(max_rows) * qdim() * 2);
    const std::vector<uint64_t> turns = rope_turns(1e6, sh.head_dim);
    d_turns = alloc(turns.size() * 8);
    put(d_turns, 0, turns.data(), turns.size() * 8);
    d_gain = alloc(static_cast<size_t>(sh.head_dim) * 4);
    sync_gains();
    backend::Buffer d_lut = alloc(lut.size() * 2);
    put(d_lut, 0, lut.data(), lut.size() * 2);
    RIG_OK(pool_fill(st(), d_pool.as<uint16_t>(), block_bytes / 2, num_blocks, d_lut.as<uint16_t>()));
    RIG_OK(st().synchronize());
    if (shadow) {
      RIG_OK(dev().copy_device_async(d_shadow, 0, d_pool, 0, d_pool.size(), st()));
      RIG_OK(st().synchronize());
    }
    sync_host();
#else
    (void)shadow;
    pool.resize(block_bytes / 2 * static_cast<size_t>(num_blocks));
    const size_t n = block_bytes / 2;
    parallel(16, [&](int part) {
      for (size_t b = static_cast<size_t>(part); b < static_cast<size_t>(num_blocks); b += 16)
        for (size_t i = 0; i < n; ++i) pool[b * n + i] = lut[pool_lut_index(b, i, n)];
    });
#endif
  }

#if TS_ATTN_RECORD == 1
  backend::Device& dev() const { return *machine().dev; }
  backend::Stream& st() const { return *machine().st; }
  backend::Buffer alloc(size_t n) const { return rig_value(dev().alloc(std::max<size_t>(n, 256))); }
  // The only copies between host and device: through the pinned buffer, in pieces.
  void put(backend::Buffer& dst, size_t off, const void* src, size_t n) const {
    Machine& m = machine();
    for (size_t i = 0; i < n; i += Machine::kPinned) {
      const size_t k = std::min(n - i, Machine::kPinned);
      std::memcpy(m.pinned.data(), static_cast<const uint8_t*>(src) + i, k);
      RIG_OK(m.dev->copy_to_device_async(dst, off + i, m.pinned.data(), k, *m.st));
      RIG_OK(m.st->synchronize());
    }
  }
  const void* get(const backend::Buffer& src, size_t off, size_t n) const {  // valid until the next copy
    Machine& m = machine();
    if (n > Machine::kPinned) std::exit(3);
    RIG_OK(m.dev->copy_to_host_async(m.pinned.data(), src, off, n, *m.st));
    RIG_OK(m.st->synchronize());
    return m.pinned.data();
  }
  void sync_gains() {
    put(d_gain, 0, q_gain.data(), q_gain.size() * 2);
    put(d_gain, q_gain.size() * 2, k_gain.data(), k_gain.size() * 2);
  }
  void sync_host() {  // table, cap, error
    put(d_table, 0, table.data(), table.size() * 4);
    put(d_table2, 0, table.data(), table.size() * 4);
    put(d_cap, 0, cap.data(), cap.size() * 4);
    put(d_err, 0, error.data(), error.size() * 4);
  }
  AttnArgs args(int rows, int kv_len, int layer) {
    AttnArgs a;
    a.step.rows = a.step.tokens = rows;
    a.step.kv_len = kv_len;
    const int32_t* r = d_rows.as<int32_t>();
    a.step.row_seq = r;
    a.step.row_npast = r + max_rows;
    a.step.row_tok0 = r + 2 * max_rows;
    a.step.tok_pos = r + 3 * max_rows + 1;
    a.seqs = {d_cap.as<int32_t>(), d_err.as<uint32_t>(), seqs};
    a.kv = {d_pool.data(), d_table.as<int32_t>(), num_blocks, seqs, layers, blocks_per_seq, kKvBlockTokens,
            block_bytes, kKvFp16, shape.kv_heads, shape.head_dim};
    a.layer = layer;
    a.qkv = d_qkv.as<uint16_t>();
    a.qkv_ld = static_cast<int>(ld());
    if (use_gains) {
      a.q_gain = d_gain.as<uint16_t>();
      a.k_gain = d_gain.as<uint16_t>() + shape.head_dim;
    }
    a.rope = d_turns.as<uint64_t>();
    const size_t ws = attn_workspace_bytes(shape, opt, rows, kv_len);
    if (ws > 0 && ws > d_ws.size()) d_ws = alloc(ws);
    a.workspace = d_ws.valid() ? d_ws.as<float>() : nullptr;
    a.out = d_out.as<uint16_t>();
    a.out_ld = static_cast<int>(out_ld());
    if (file) a.q_codes = d_q.as<uint16_t>();  // not in the benchmark
    return a;
  }
  void upload_rows(const std::vector<Row>& rows) {
    std::vector<int32_t> h(static_cast<size_t>(max_rows) * 5, 0);
    for (size_t b = 0; b < rows.size(); ++b) {
      h[b] = rows[b].seq;
      h[static_cast<size_t>(max_rows) + b] = rows[b].npast;
      h[2 * static_cast<size_t>(max_rows) + b] = static_cast<int32_t>(b);
      h[3 * static_cast<size_t>(max_rows) + 1 + b] = rows[b].angle_pos >= 0 ? rows[b].angle_pos : rows[b].npast;
    }
    // the slots of the error tests are bad on purpose: only their token rows are checked
    std::vector<int32_t> seq(h.begin(), h.begin() + static_cast<long>(rows.size()));
    for (int32_t& q : seq)
      if (q >= seqs) q = -1;
    RIG_OK(attn_check_rows(static_cast<int>(rows.size()), static_cast<int>(rows.size()), seqs, seq.data(), &h[2 * static_cast<size_t>(max_rows)]));
    put(d_rows, 0, h.data(), h.size() * 4);
  }
  void upload_qkv(const std::vector<std::vector<uint16_t>>& q) {
    for (size_t b = 0; b < q.size(); ++b)
      if (!q[b].empty()) put(d_qkv, b * ld() * 2, q[b].data(), q[b].size() * 2);
  }
  void write(const void* p, size_t n) {
    if (std::fwrite(p, 1, n, file) != n) std::exit(4);
  }
  // keep: the changed blocks stay (a running sequence); else the pool goes back to what it was.
  template <class Run>
  Step run_with(Run launch, const std::vector<Row>& rows, const std::vector<std::vector<uint16_t>>& qkv, int kv_len, bool keep,
                bool part) {
    const size_t out_bytes = rows.size() * out_ld() * 2;
    upload_rows(rows);
    upload_qkv(qkv);
    RIG_OK(dev().fill_bytes_async(d_out, 0, 0x5a, out_bytes, st()));
    RIG_OK(dev().fill_bytes_async(d_q, 0, 0x5a, rows.size() * qdim() * 2, st()));
    heartbeat("launch");
    launch();
    RIG_OK(pool_diff(st(), d_pool.as<uint16_t>(), d_shadow.as<uint16_t>(), block_bytes / 2, num_blocks, d_table.as<int32_t>(),
                     d_table2.as<int32_t>(), static_cast<int>(table.size()), d_mask.as<uint32_t>()));
    RIG_OK(st().synchronize());
    heartbeat("done");
    write(get(d_out, 0, out_bytes), out_bytes);
    write(get(d_err, 0, error.size() * 4), error.size() * 4);
    const uint32_t* mask = static_cast<const uint32_t*>(get(d_mask, 0, static_cast<size_t>(num_blocks) * 4));
    std::vector<int32_t> changed;
    for (int b = 0; b < num_blocks; ++b)
      if (mask[b] & 1u) changed.push_back(b);
    const int32_t same_table = (mask[0] & 0x80000000u) ? 0 : 1;
    const int32_t head2[2] = {static_cast<int32_t>(changed.size()), same_table};
    write(head2, 8);
    if (changed.size() > 64) std::exit(5);
    for (int32_t b : changed) {
      write(&b, 4);
      write(get(d_pool, static_cast<size_t>(b) * block_bytes, block_bytes), block_bytes);
      backend::Buffer &to = keep ? d_shadow : d_pool, &from = keep ? d_pool : d_shadow;
      RIG_OK(dev().copy_device_async(to, static_cast<size_t>(b) * block_bytes, from, static_cast<size_t>(b) * block_bytes,
                                     block_bytes, st()));
    }
    RIG_OK(st().synchronize());
    if (part) {
      const size_t n = attn_workspace_bytes(shape, opt, static_cast<int>(rows.size()), kv_len);
      write(get(d_ws, 0, n), n);
    }
    const size_t qb = rows.size() * qdim() * 2;
    write(get(d_q, 0, qb), qb);
    return Step{};
  }
  // One flushed line before and after each launch, so a silent process is known to wait for the device and where.
  void heartbeat(const char* what) const {
    static int n = 0;
    static const auto t0 = std::chrono::steady_clock::now();
    if (what[0] == 'l') ++n;
    std::printf("step %d %s at %.3f s\n", n, what, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    std::fflush(stdout);
  }
  Step run(Build build, const std::vector<Row>& rows, const std::vector<std::vector<uint16_t>>& qkv, int kv_len, int layer = 0,
           bool keep = false, bool part = false) {
    return run_with(
        [&] {
          AttnArgs a = args(static_cast<int>(rows.size()), kv_len, layer);
#if defined(TS_ATTN_RIG_KV)
          if (kv_format != kKvFp16) {
            a.kv.codec = kv_format;
            AttnKvArgs kv;
            if (d_pair.valid()) kv.pair_scales = d_pair.as<float>();
            AttnOptions o = opt;
            o.build = kv_copy ? AttnBuild::kCopy : AttnBuild::kRuntime;
            if (kv_copy) a.q_codes = nullptr;
            RIG_OK(attn_decode_kv(st(), shape, o, a, kv));
            return;
          }
#endif
          RIG_OK(launch_build(build, st(), shape, opt, a));
        },
        rows, qkv,
        kv_len, keep, part);
  }
#elif TS_ATTN_RECORD == 2
  std::vector<uint32_t> dev_err;
  void sync_gains() {}
  void sync_host() { dev_err = error; }
  void write(const void* p, size_t n) {
    if (std::fwrite(p, 1, n, file) != n) std::exit(4);
  }
  static bool mutate(const char* what) {
    const char* m = std::getenv("TWOSTROKE_ATTN_MUTATE");
    return m && !std::strcmp(m, what);
  }
  Step run(Build build, const std::vector<Row>& rows, const std::vector<std::vector<uint16_t>>& qkv, int kv_len, int layer = 0,
           bool keep = false, bool part = false) {
    attn_emu::compensate() = build != Build::kFourChains;
    std::vector<uint16_t> qout(rows.size() * qdim(), kSentinel);
    if (dev_err.empty()) dev_err = error;
    const std::vector<uint16_t> before = pool;
    const int R = shape.heads / shape.kv_heads, d = shape.head_dim, chunk = opt.chunk ? opt.chunk : kAttnChunk;
    const size_t D = static_cast<size_t>(d);
    const int nsplit = backend::div_up(kv_len, chunk);
    const float scale = opt.score_scale > 0 ? opt.score_scale : static_cast<float>(1.0 / std::sqrt(static_cast<double>(d)));
    std::vector<uint16_t> out(rows.size() * out_ld(), kSentinel);
    std::vector<float> ws(attn_workspace_bytes(shape, opt, static_cast<int>(rows.size()), kv_len) / 4);
    static std::vector<float> lut;
    if (lut.empty())
      for (int h = 0; h < 65536; ++h) lut.push_back(static_cast<float>(attn_ref::f16_value(static_cast<uint16_t>(h))));
    auto block = [&](int seq, int pos) {
      const int id = block_of(seq, layer, pos);
      return id >= 0 && id < num_blocks ? id : -1;
    };
    for (size_t b = 0; b < rows.size(); ++b) {
      const Row& r = rows[b];
      if (r.seq < 0 || r.seq >= seqs) continue;
      uint32_t& err = dev_err[static_cast<size_t>(r.seq)];
      const int nsr = r.npast / chunk + 1;
      if (r.npast < 0 || nsr > nsplit || r.npast >= blocks_per_seq * kKvBlockTokens || r.npast >= cap[static_cast<size_t>(r.seq)]) {
        err |= model::kErrPastCap;
        continue;
      }
      const attn_ref::Token tok = token(qkv[b], r.angle_pos >= 0 ? r.angle_pos : r.npast);
      std::vector<uint16_t> kc(kdim()), vc(kdim()), qc(qdim());
      auto inf = [](uint16_t h) { return (h & 0x7c00) == 0x7c00; };
      bool bad = false;
      for (size_t i = 0; i < kdim(); ++i) {
        kc[i] = attn_ref::to_f16(static_cast<double>(tok.fk[i]));
        vc[i] = attn_ref::to_f16(tok.v[i]);
        bad = bad || inf(kc[i]) || inf(vc[i]);
      }
      for (size_t i = 0; i < qdim(); ++i) {
        qc[i] = attn_ref::to_f16(static_cast<double>(tok.fq[i]));
        bad = bad || inf(qc[i]);
      }
      if (bad) err |= model::kErrNonFinite;
      if (mutate("q_code")) {  // one step of the largest element of a middle head
        size_t best = qdim() / 2;
        for (size_t i = best; i < qdim() / 2 + D; ++i)
          if ((qc[i] & 0x7fff) > (qc[best] & 0x7fff)) best = i;
        qc[best] ^= 1;
      }
      if (build != Build::kFixed && build != Build::kCopy && build != Build::kAuto) std::copy(qc.begin(), qc.end(), qout.begin() + static_cast<long>(b * qdim()));
      if (mutate("q_record")) qout[b * qdim() + 9] ^= 1;
      const bool own = block(r.seq, r.npast) >= 0;
      if (!own) err |= model::kErrKvBlockMissing;
      for (int p = 0; p < r.npast; p += kKvBlockTokens)
        if (block(r.seq, p) < 0) err |= model::kErrKvBlockMissing;
      if (own && !mutate("no_write"))
        for (int g = 0; g < shape.kv_heads; ++g) {
          std::copy_n(&kc[static_cast<size_t>(g) * D], d, &pool[group_at(r.seq, layer, r.npast, false, g)]);
          std::copy_n(&vc[static_cast<size_t>(g) * D], d, &pool[group_at(r.seq, layer, r.npast, true, g)]);
        }
      parallel(shape.heads, [&](int c) {
        const int g = c / R;
        std::vector<float> q(D), kb(D), vb(D);
        for (size_t j = 0; j < D; ++j) q[j] = lut[qc[static_cast<size_t>(c) * D + j]];
        auto load = [&](int p, bool is_v, std::vector<float>& to) -> const float* {
          const uint16_t* src;
          if (p == r.npast) src = &(is_v ? vc : kc)[static_cast<size_t>(g) * D];
          else if (block(r.seq, p) < 0) return nullptr;
          else src = &pool[group_at(r.seq, layer, p, is_v, g)];
          for (size_t j = 0; j < D; ++j) to[j] = lut[src[j]];
          return to.data();
        };
        std::vector<attn_emu::Soft> parts;
        for (int s = 0; s < nsr; ++s)
          parts.push_back(attn_emu::split(q.data(), d, scale, R, s * chunk, std::min((s + 1) * chunk, r.npast + 1),
                                          [&](int p) { return load(p, false, kb); }, [&](int p) { return load(p, true, vb); }));
        if (nsplit > 1)
          for (size_t s = 0; s < parts.size(); ++s) {
            float* p = &ws[((b * static_cast<size_t>(shape.heads) + static_cast<size_t>(c)) * static_cast<size_t>(nsplit) + s) * (D + 4)];
            p[0] = parts[s].m;
            p[1] = parts[s].l;
            std::copy_n(parts[s].o.data(), d, p + 4);
          }
        const attn_emu::Soft a = nsplit > 1 ? attn_emu::combine(parts, d) : parts[0];
        for (size_t j = 0; j < D; ++j) out[b * out_ld() + static_cast<size_t>(c) * D + j] = blk_to_bf16(a.o[j] / a.l);
      });
      for (size_t i = 0; i < qdim(); ++i)
        if (!blk_finite(blk_bf16(out[b * out_ld() + i]))) err |= model::kErrNonFinite;
      if (mutate("out_code")) {
        size_t best = 0;  // the largest value of head 0
        for (size_t i = 1; i < D; ++i)
          if ((out[b * out_ld() + i] & 0x7fff) > (out[b * out_ld() + best] & 0x7fff)) best = i;
        out[b * out_ld() + best] ^= 1;
      }
      if (own) {
        const size_t at = group_at(r.seq, layer, r.npast, false, 1);
        if (mutate("k_code")) pool[at + 5] ^= 1;
        if (mutate("v_code")) pool[group_at(r.seq, layer, r.npast, true, 1) + 5] ^= 1;
        if (mutate("other_slot")) pool[group_at(r.seq, layer, r.npast ^ 1, false, 1) + 5] ^= 1;
      }
    }
    if (mutate("stray_block")) pool.back() ^= 1;
    if (mutate("inactive_out"))
      for (size_t b = 0; b < rows.size(); ++b)
        if (rows[b].seq < 0) out[b * out_ld() + 7] = 0;
    write(out.data(), out.size() * 2);
    std::vector<uint32_t> e = dev_err;
    if (mutate("error_lost"))
      for (uint32_t& x : e) x = 0;
    if (mutate("error_other_slot")) e.back() |= 1;
    write(e.data(), e.size() * 4);
    std::vector<int32_t> changed;
    const size_t n = block_bytes / 2;
    for (int b = 0; b < num_blocks; ++b)
      if (std::memcmp(&pool[static_cast<size_t>(b) * n], &before[static_cast<size_t>(b) * n], block_bytes)) changed.push_back(b);
    const int32_t head[2] = {static_cast<int32_t>(changed.size()), mutate("table") ? 0 : 1};
    write(head, 8);
    for (int32_t b : changed) {
      write(&b, 4);
      write(&pool[static_cast<size_t>(b) * n], block_bytes);
    }
    if (part) write(ws.data(), ws.size() * 4);
    write(qout.data(), qout.size() * 2);
    if (!keep) pool = before;
    return Step{};
  }
#else
  void sync_gains() {}
  void sync_host() {}
  void read(void* p, size_t n) {
    if (std::fread(p, 1, n, file) != n) {
      std::fprintf(stderr, "the record is too short\n");
      std::exit(4);
    }
  }
  Step run(Build build, const std::vector<Row>& rows, const std::vector<std::vector<uint16_t>>&, int kv_len, int = 0, bool = false,
           bool part = false) {
    Step s;
    for (size_t b = 0; b < rows.size(); ++b) {
      s.out.emplace_back(out_ld());
      read(s.out.back().data(), out_ld() * 2);
    }
    s.err.resize(error.size());
    read(s.err.data(), s.err.size() * 4);
    int32_t head[2];
    read(head, 8);
    s.table_same = head[1] == 1;
    for (int i = 0; i < head[0]; ++i) {
      int32_t id;
      read(&id, 4);
      s.changed.push_back(id);
      s.blocks.emplace_back(block_bytes / 2);
      read(s.blocks.back().data(), block_bytes);
    }
    if (part) {
      s.part.resize(attn_workspace_bytes(shape, opt, static_cast<int>(rows.size()), kv_len) / 4);
      read(s.part.data(), s.part.size() * 4);
    }
    for (size_t b = 0; b < rows.size(); ++b) {
      s.q.emplace_back(qdim());
      read(s.q.back().data(), qdim() * 2);
    }
    if (build == Build::kFixed || build == Build::kCopy || build == Build::kAuto) s.q.clear();
    return s;
  }
#endif
  int block_of(int seq, int layer, int pos) const {
    return table[(static_cast<size_t>(seq) * layers + layer) * blocks_per_seq + pos / kKvBlockTokens];
  }
  // index into pool (u16) of group (g, pos) of a sequence
  size_t group_at(int seq, int layer, int pos, bool is_v, int g) const {
    const int id = block_of(seq, layer, pos);
    return static_cast<size_t>(id) * block_bytes / 2 +
           kv_group_offset(static_cast<size_t>(shape.head_dim) * 2, shape.kv_heads, is_v, g, pos % kKvBlockTokens) / 2;
  }

  // The projections of (data seed, position): q and k about unit, v scaled.
  std::vector<uint16_t> projections(uint64_t data, int pos, double vscale = 1.0) const {
    std::vector<uint16_t> r(ld(), 0x7fc0);  // padding: NaN, it must never be read
    for (size_t i = 0; i < qdim() + 2 * kdim(); ++i) {
      const bool v = i >= qdim() + kdim();
      r[i] = attn_ref::to_bf16((v ? vscale : 0.7) * attn_ref::noise(data, static_cast<uint64_t>(pos), i));
    }
    return r;
  }

  attn_ref::Spec spec() const {
    attn_ref::Spec s;
    s.heads = shape.heads;
    s.kv_heads = shape.kv_heads;
    s.d = shape.head_dim;
    if (use_gains) {
      s.q_gain = q_gain.data();
      s.k_gain = k_gain.data();
    }
    s.eps = opt.norm_eps;
    s.scale = opt.score_scale;
    return s;
  }
  attn_ref::Token token(const std::vector<uint16_t>& row, int64_t pos) const {
    auto part = [&](size_t off, size_t n) {
      std::vector<double> x(n);
      for (size_t i = 0; i < n; ++i) x[i] = attn_ref::bf16_value(row[off + i]);
      return x;
    };
    return attn_ref::new_token(spec(), part(0, qdim()), part(qdim(), kdim()), part(qdim() + kdim(), kdim()), pos);
  }
  // The reference output of one row from the host's KV copy, where the new token already is, as stored.
  // fp32_q: q as the kernel has it (the FP32 recipe, then FP16).
  std::vector<double> reference(const Row& r, const attn_ref::Token& tok, int layer = 0, bool fp32_q = true) const {
    std::vector<double> out(qdim());
    const attn_ref::Spec s = spec();
    parallel(shape.heads, [&](int c) {
      std::vector<double> q(static_cast<size_t>(s.d));
      for (int j = 0; j < s.d; ++j) {
        const size_t at = static_cast<size_t>(c * s.d + j);
        q[static_cast<size_t>(j)] = fp32_q ? attn_ref::f16_value(attn_ref::to_f16(tok.fq[at])) : tok.q[at];
      }
      const int g = c / s.group();
      static thread_local std::vector<double> lut;
      if (lut.empty())
        for (int h = 0; h < 65536; ++h) lut.push_back(attn_ref::f16_value(static_cast<uint16_t>(h)));
      std::vector<size_t> ka(static_cast<size_t>(r.npast) + 1), va(ka.size());
      for (int p = 0; p <= r.npast; ++p) {
        ka[static_cast<size_t>(p)] = group_at(r.seq, layer, p, false, g);
        va[static_cast<size_t>(p)] = group_at(r.seq, layer, p, true, g);
      }
      const double* L = lut.data();
      attn_ref::attend(s, q.data(), r.npast + 1,
                       [&](int64_t p, int j) { return L[pool[ka[static_cast<size_t>(p)] + static_cast<size_t>(j)]]; },
                       [&](int64_t p, int j) { return L[pool[va[static_cast<size_t>(p)] + static_cast<size_t>(j)]]; },
                       &out[static_cast<size_t>(c) * static_cast<size_t>(s.d)]);
    });
    return out;
  }
};

}  // namespace attn_rig
}  // namespace ts
