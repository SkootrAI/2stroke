// Test and benchmark harness for the attention kernels: device buffers for one visit's slot, a host
// block allocator that fills the paged-KV tables like the engine will, and StepBatch construction for
// mixed batches. Header-only; used by tests/attn/test_attn_gpu.cpp and tools/bench_attn.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <deque>
#include <stdexcept>
#include <string>
#include <vector>

#include "backend/backend.h"
#include "kernels/attn/attn.h"
#include "kernels/attn/attn_common.h"
#include "kernels/attn/attn_ref.h"
#include "blocks/inkling2/layout.h"

namespace ts {
namespace attn_test {

using namespace ::ts::model;
using ::ts::backend::Buffer;
using ::ts::backend::Device;
using ::ts::backend::Stream;

inline void ok_or_throw(const Status& s, const char* what) {
  if (!s.is_ok()) throw std::runtime_error(std::string(what) + ": " + s.to_string());
}

inline Buffer alloc_or_throw(Device& d, size_t bytes) {
  auto r = d.alloc(bytes < 256 ? 256 : bytes);
  if (!r.is_ok()) throw std::runtime_error("alloc: " + r.status().to_string());
  return std::move(*r);
}

struct HarnessConfig {
  int visit = 0;               // layer visit (selects the slot and the layer type)
  KvDType dtype = KvDType::kF16;
  int max_seqs = 4;
  int max_rows = 8;            // batch rows (bucket size)
  int max_tokens = 4096;       // token rows per step
  int max_ctx = 4096;          // per-sequence cap (global table length)
  int num_blocks = 0;          // 0: enough for every sequence at max_ctx in this slot
  uint64_t seed = 1;           // projection data seed (sequence s uses seed + s)
  uint64_t weight_seed = 7;
};

// One row of a step: sequence slot and new tokens (0 = inactive bucket row).
struct RowSpec {
  int seq = -1;
  int ntok = 0;
};

class Harness {
 public:
  Harness(Device& dev, Stream& stream, const HarnessConfig& cfg)
      : dev_(dev), st_(stream), cfg_(cfg), vi_(visit_info(cfg.visit)) {
    global_ = vi_.global;
    kind_index_ = slot_kind_index(vi_.slot);
    layer_ = kernels::attn::ref::make_test_layer(global_, cfg.weight_seed);
    global_blocks_ = (cfg.max_ctx + kKvBlockTokens - 1) / kKvBlockTokens;
    num_blocks_ = cfg.num_blocks > 0 ? cfg.num_blocks
                                     : cfg.max_seqs * (global_ ? global_blocks_ : kLocalRingBlocks) + 4;
    // weights
    w_q_ = upload(layer_.q_scale.data(), layer_.q_scale.size() * 4);
    w_rel_ = upload(layer_.rel_scale.data(), layer_.rel_scale.size() * 4);
    w_table_ = upload(layer_.rel_table.data(), layer_.rel_table.size() * 2);
    w_k_ = upload(layer_.k_taps.data(), layer_.k_taps.size() * 4);
    w_v_ = upload(layer_.v_taps.data(), layer_.v_taps.size() * 4);
    // activations
    proj_ = alloc_or_throw(dev_, static_cast<size_t>(cfg.max_tokens) * kProjLd * 2);
    kv_new_ = alloc_or_throw(dev_, static_cast<size_t>(cfg.max_tokens) * 2 * kKvDim * kv_elem_bytes(cfg.dtype));
    out_ = alloc_or_throw(dev_, static_cast<size_t>(cfg.max_tokens) * kQDim * 2);
    int bucket = 1;  // decode graphs use power-of-two max_kv_len buckets
    while (bucket < cfg.max_ctx) bucket *= 2;
    ws_bytes_ = kernels::attn::attention_workspace_bytes_with_config(cfg.max_rows, bucket,
                                                                      kernels::attn::AttnConfig{64});
    ws_ = alloc_or_throw(dev_, ws_bytes_);
    // state
    pool_ = alloc_or_throw(dev_, static_cast<size_t>(num_blocks_) * kv_block_bytes(cfg.dtype));
    ok_or_throw(dev_.fill_bytes_async(pool_, 0, 0, pool_.size(), st_), "zero pool");
    local_host_.assign(static_cast<size_t>(cfg.max_seqs) * kNumLocalSlots * kLocalRingBlocks, -1);
    global_host_.assign(static_cast<size_t>(cfg.max_seqs) * kNumGlobalSlots * global_blocks_, -1);
    local_tab_ = alloc_or_throw(dev_, local_host_.size() * 4);
    global_tab_ = alloc_or_throw(dev_, global_host_.size() * 4);
    tables_dirty_ = true;
    conv_ = alloc_or_throw(dev_, static_cast<size_t>(cfg.max_seqs) * kSlots * kConvFrames * kConvWidth * 2);
    ok_or_throw(dev_.fill_bytes_async(conv_, 0, 0, conv_.size(), st_), "zero conv");
    cap_host_.assign(cfg.max_seqs, cfg.max_ctx);
    cap_ = upload(cap_host_.data(), cap_host_.size() * 4);
    err_ = alloc_or_throw(dev_, static_cast<size_t>(cfg.max_seqs) * 4);
    ok_or_throw(dev_.fill_bytes_async(err_, 0, 0, err_.size(), st_), "zero errors");
    batch_buf_ = alloc_or_throw(dev_, static_cast<size_t>(6 * cfg.max_rows + 2 * cfg.max_tokens + 64) * 4);
    npast_.assign(cfg.max_seqs, 0);
    for (int s = 0; s < cfg.max_seqs; ++s) refs_.emplace_back(layer_, cfg.seed + s, cfg.dtype);
    ok_or_throw(st_.synchronize(), "init sync");
  }

  bool global() const { return global_; }
  int npast(int seq) const { return npast_[seq]; }
  kernels::attn::ref::RefSequence& ref(int seq) { return refs_[seq]; }
  const StepBatch& batch() const { return batch_; }
  int token_row(int b) const { return tok0_host_[b]; }
  int max_kv_len() const { return batch_.max_kv_len; }

  // Sets a sequence's cap (on the device, at once).
  void set_cap(int seq, int cap) {
    cap_host_[seq] = cap;
    ok_or_throw(dev_.copy_to_device(cap_, 0, cap_host_.data(), cap_host_.size() * 4), "cap");
  }
  // Drops a block-table entry (for the missing-block test).
  void clear_block(int seq, int pos) {
    table_entry(seq, pos) = -1;
    tables_dirty_ = true;
  }

  // Builds the StepBatch for these rows (allocating blocks for the new positions) and fills proj.
  // decode: every live row must have ntok == 1. kv_bucket: max_kv_len override (0 = next power of 2).
  void prepare(const std::vector<RowSpec>& rows, bool decode, int kv_bucket = 0) {
    const int B = static_cast<int>(rows.size());
    if (B > cfg_.max_rows) throw std::runtime_error("too many rows");
    std::vector<int32_t> row_seq(B), row_npast(B), row_ntok(B), row_tok0(B + 1), row_logit(B);
    std::vector<int32_t> tok_row, tok_pos;
    int ttot = 0, maxkv = 1;
    for (int b = 0; b < B; ++b) {
      const RowSpec& r = rows[b];
      const bool live = r.seq >= 0 && r.ntok > 0;
      row_seq[b] = live ? r.seq : -1;
      row_npast[b] = live ? npast_[r.seq] : 0;
      row_ntok[b] = live ? r.ntok : 0;
      row_tok0[b] = ttot;
      const int nt = live ? r.ntok : (decode ? 1 : 0);
      for (int i = 0; i < nt; ++i) {
        tok_row.push_back(live ? b : -1);
        tok_pos.push_back(live ? npast_[r.seq] + i : 0);
      }
      if (live) {
        for (int i = 0; i < r.ntok; ++i) ensure_block(r.seq, npast_[r.seq] + i);
        maxkv = std::max(maxkv, npast_[r.seq] + r.ntok);
      }
      row_logit[b] = live ? ttot + nt - 1 : -1;
      ttot += nt;
    }
    row_tok0[B] = ttot;
    if (ttot > cfg_.max_tokens) throw std::runtime_error("too many tokens");
    int bucket = kv_bucket;
    if (bucket == 0) {
      bucket = 1;
      while (bucket < maxkv) bucket *= 2;
    }
    tok0_host_ = row_tok0;
    // pack into one device buffer
    std::vector<int32_t> pack;
    auto put = [&](const std::vector<int32_t>& v, size_t cap) {
      const size_t at = pack.size();
      pack.insert(pack.end(), v.begin(), v.end());
      pack.resize(at + cap + ((cap % 64) ? 64 - cap % 64 : 0), -1);
      return at;
    };
    const size_t o_seq = put(row_seq, B), o_np = put(row_npast, B), o_nt = put(row_ntok, B);
    const size_t o_t0 = put(row_tok0, B + 1), o_lg = put(row_logit, B);
    const size_t o_tr = put(tok_row, tok_row.size()), o_tp = put(tok_pos, tok_pos.size());
    if (pack.size() * 4 > batch_buf_.size()) batch_buf_ = alloc_or_throw(dev_, pack.size() * 4);
    ok_or_throw(dev_.copy_to_device(batch_buf_, 0, pack.data(), pack.size() * 4), "batch");
    if (tables_dirty_) {
      ok_or_throw(dev_.copy_to_device(local_tab_, 0, local_host_.data(), local_host_.size() * 4), "local table");
      ok_or_throw(dev_.copy_to_device(global_tab_, 0, global_host_.data(), global_host_.size() * 4), "global table");
      tables_dirty_ = false;
    }
    const int32_t* base = batch_buf_.as<int32_t>();
    batch_ = StepBatch{};
    batch_.rows = B;
    batch_.tokens = ttot;
    batch_.decode = decode;
    batch_.max_kv_len = bucket;
    batch_.row_seq = base + o_seq;
    batch_.row_npast = base + o_np;
    batch_.row_ntok = base + o_nt;
    batch_.row_tok0 = base + o_t0;
    batch_.row_logit = base + o_lg;
    batch_.tok_row = base + o_tr;
    batch_.tok_pos = base + o_tp;
    ok_or_throw(kernels::attn::fill_proj_test(st_, batch_, proj_.as<uint16_t>(), cfg_.seed), "fill proj");
    rows_ = rows;
  }

  VisitCtx ctx() {
    lw_ = LayerWeights{};
    lw_.attn.q_clip_scale = w_q_.as<float>();
    lw_.attn.rel_clip_scale = w_rel_.as<float>();
    lw_.attn.rel_table = w_table_.as<uint16_t>();
    lw_.attn.k_taps = w_k_.as<float>();
    lw_.attn.v_taps = w_v_.as<float>();
    sb_ = StepBuffers{};
    sb_.capacity_tokens = cfg_.max_tokens;
    sb_.capacity_rows = cfg_.max_rows;
    sb_.proj = proj_.as<uint16_t>();
    sb_.kv_new = kv_new_.data();
    sb_.attn_out = out_.as<uint16_t>();
    sb_.ws.ptr = ws_.data();
    sb_.ws.bytes = ws_bytes_;
    VisitCtx c;
    c.visit = cfg_.visit;
    c.layer = &lw_;
    c.batch = &batch_;
    c.buf = &sb_;
    c.kv.pool = pool_.data();
    c.kv.dtype = cfg_.dtype;
    c.kv.num_blocks = num_blocks_;
    c.kv.max_seqs = cfg_.max_seqs;
    c.kv.global_blocks = global_blocks_;
    c.kv.local_table = local_tab_.as<int32_t>();
    c.kv.global_table = global_tab_.as<int32_t>();
    c.conv.data = conv_.as<uint16_t>();
    c.conv.max_seqs = cfg_.max_seqs;
    c.seqs.cap = cap_.as<int32_t>();
    c.seqs.error = err_.as<uint32_t>();
    c.seqs.max_seqs = cfg_.max_seqs;
    return c;
  }

  // Runs attention on the prepared step and advances the host position counters.
  Status run(const kernels::attn::AttnConfig& config = {}) {
    VisitCtx c = ctx();
    TS_RETURN_IF_ERROR(kernels::attn::attention_with_config(st_, c, config));
    advance();
    return Status::ok();
  }
  void advance() {
    for (const RowSpec& r : rows_)
      if (r.seq >= 0 && r.ntok > 0) npast_[r.seq] += r.ntok;
  }

  std::vector<uint32_t> errors() {
    std::vector<uint32_t> e(cfg_.max_seqs);
    ok_or_throw(st_.synchronize(), "sync");
    ok_or_throw(dev_.copy_to_host(e.data(), err_, 0, e.size() * 4), "errors");
    return e;
  }
  void clear_errors() { ok_or_throw(dev_.fill_bytes_async(err_, 0, 0, err_.size(), st_), "zero errors"); }

  // Gated attention output of token row t (bf16-valued floats).
  std::vector<float> out_row(int t) {
    std::vector<uint16_t> raw(kQDim);
    ok_or_throw(dev_.copy_to_host(raw.data(), out_, static_cast<size_t>(t) * kQDim * 2, kQDim * 2), "out");
    std::vector<float> v(kQDim);
    for (int i = 0; i < kQDim; ++i) v[i] = kernels::attn::bf16_bits_to_f32(raw[i]);
    return v;
  }

  // Cache codes of position pos (K then V, [2][1024] channels g * 128 + d) or empty if unallocated.
  std::vector<uint32_t> cache_codes(int seq, int pos) {
    const int id = table_entry(seq, pos);
    std::vector<uint32_t> codes;
    if (id < 0) return codes;
    const size_t eb = kv_elem_bytes(cfg_.dtype);
    std::vector<uint8_t> blk(kv_block_bytes(cfg_.dtype));
    ok_or_throw(dev_.copy_to_host(blk.data(), pool_, static_cast<size_t>(id) * blk.size(), blk.size()), "block");
    codes.resize(2 * kKvDim);
    for (int kv = 0; kv < 2; ++kv)
      for (int g = 0; g < kKvHeads; ++g)
        for (int d = 0; d < kHeadDim; ++d) {
          const size_t e = kv ? kv_v_index(g, pos % 16, d) : kv_k_index(g, pos % 16, d);
          uint32_t c = 0;
          std::memcpy(&c, &blk[e * eb], eb);
          codes[kv * kKvDim + g * kHeadDim + d] = c;
        }
    return codes;
  }

  // Conv frame of position pos: bf16 bits of the k (0..1023) and v (1024..2047) conv inputs.
  std::vector<uint16_t> conv_frame(int seq, int pos) {
    std::vector<uint16_t> f(2 * kKvDim);
    ok_or_throw(dev_.copy_to_host(f.data(), conv_, conv_index(seq, vi_.slot, pos & (kConvFrames - 1), kConvOffK) * 2, f.size() * 2),
                "conv");
    return f;
  }

  Stream& stream() { return st_; }
  Device& device() { return dev_; }
  Buffer& pool() { return pool_; }
  int num_blocks() const { return num_blocks_; }

  // Copies the prepared step's device arrays into a buffer of their own, so several prepared steps can
  // be replayed (benchmarks). Valid for the harness's lifetime.
  StepBatch snapshot() {
    const StepBatch& b = batch_;
    const size_t bytes = batch_buf_.size();
    snapshots_.push_back(alloc_or_throw(dev_, bytes));
    Buffer& nb = snapshots_.back();
    ok_or_throw(dev_.copy_device(nb, 0, batch_buf_, 0, bytes), "snapshot");
    const int32_t* ob = batch_buf_.as<int32_t>();
    const int32_t* nbp = nb.as<int32_t>();
    auto rebase = [&](const int32_t* q) { return q ? nbp + (q - ob) : nullptr; };
    StepBatch c = b;
    c.row_seq = rebase(b.row_seq);
    c.row_npast = rebase(b.row_npast);
    c.row_ntok = rebase(b.row_ntok);
    c.row_tok0 = rebase(b.row_tok0);
    c.row_logit = rebase(b.row_logit);
    c.tok_row = rebase(b.tok_row);
    c.tok_pos = rebase(b.tok_pos);
    return c;
  }

  // Allocates every block a sequence needs for positions [0, upto) without running anything (bench).
  void preallocate(int seq, int upto) {
    for (int p = 0; p < upto; p += kKvBlockTokens) ensure_block(seq, p);
  }
  void set_npast(int seq, int n) { npast_[seq] = n; }

 private:
  Buffer upload(const void* src, size_t bytes) {
    Buffer b = alloc_or_throw(dev_, bytes);
    ok_or_throw(dev_.copy_to_device(b, 0, src, bytes), "upload");
    return b;
  }
  int32_t& table_entry(int seq, int pos) {
    if (global_)
      return global_host_[(static_cast<size_t>(seq) * kNumGlobalSlots + kind_index_) * global_blocks_ + pos / 16];
    return local_host_[(static_cast<size_t>(seq) * kNumLocalSlots + kind_index_) * kLocalRingBlocks +
                       (pos / 16) % kLocalRingBlocks];
  }
  void ensure_block(int seq, int pos) {
    if (pos >= cfg_.max_ctx) return;  // past the cap: the kernels refuse it
    int32_t& e = table_entry(seq, pos);
    if (e >= 0) return;
    if (next_block_ >= num_blocks_) throw std::runtime_error("out of KV blocks");
    e = next_block_++;
    tables_dirty_ = true;
  }

  Device& dev_;
  Stream& st_;
  HarnessConfig cfg_;
  VisitInfo vi_;
  bool global_ = false;
  int kind_index_ = 0;
  int global_blocks_ = 0;
  int num_blocks_ = 0;
  int next_block_ = 0;
  kernels::attn::ref::RefLayer layer_;
  std::deque<kernels::attn::ref::RefSequence> refs_;  // (not movable: deque never relocates)
  Buffer w_q_, w_rel_, w_table_, w_k_, w_v_;
  Buffer proj_, kv_new_, out_, ws_;
  size_t ws_bytes_ = 0;
  Buffer pool_, local_tab_, global_tab_, conv_, cap_, err_, batch_buf_;
  std::vector<int32_t> local_host_, global_host_, cap_host_, tok0_host_;
  bool tables_dirty_ = false;
  std::vector<int> npast_;
  std::vector<RowSpec> rows_;
  std::vector<Buffer> snapshots_;
  StepBatch batch_;
  LayerWeights lw_;
  StepBuffers sb_;
};

}  // namespace attn_test
}  // namespace ts
