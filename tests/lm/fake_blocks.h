// Deterministic blocks on the host backend, for tests of the core (src/lm). No host-side knowledge of a sequence: the
// forward writes every token's id into every layer's KV block through the block table, and the logits are made from the
// history it reads back from device memory. A wrong table, position, block, slot or replay gives other tokens; the
// tests compare with fake_token(), which is computed from the plain list of ids.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "backend/host/host_backend.h"
#include "lm/kv_type.h"
#include "lm/step_blocks.h"
#include "core/device_error.h"

namespace ts {
namespace test_lm {

using Hist = std::vector<int32_t>;

struct FakeModelConfig {
  int embed_rows = 1200;
  int sample_rows = 1000;
  int token_base = 100, token_mod = 800;  // sampled ids are token_base + hash % token_mod
  int eot = 50, eot_trigger = 7;          // a history ending in eot_trigger samples eot
  int max_context = 1024;
  int prefill_chunk = 64;
  blocks::KvLayout kv;            // layers == 0: filled with 3 layers of FP16, 2 heads of 4
  bool mtp = false, host_verify = false;
  bool sync_mtp_on_decode = false;
  Hist mtp_prompt;  // Single-sequence Qwen4 fixture with offset-one pairs, including prompt and lookup.
  bool no_kv = false;             // a model without attention
  size_t fixed_bytes = 0;         // >= 16: a running hash, checked against the KV history
  bool can_ban = true;
  bool masks = true;
  std::vector<int32_t> ban_ids = {60};
  std::function<std::vector<int32_t>(const Hist&)> script;   // ranked choices before the hash id
  std::function<uint32_t(const Hist&)> device_error;         // error bits after a step of a sequence
  std::function<Status()> forward_status;                    // a launcher that fails
};

// What the kernels saw (kernels run on another thread in Exec::kThread).
struct FakeProbe {
  std::atomic<int> violations{0};   // a contract of StepView / KvView / state was broken
  std::atomic<int> forwards{0};     // forward() calls (captures included)
  std::atomic<int> heads{0};        // of which with a head
  std::atomic<int> state_only{0};
  std::atomic<int> max_kv_len{0};
  std::atomic<int> rows_seen{0};    // bit n: a step with n rows ran
  Hist mtp_decode_ids;
  Hist mtp_positions;
  int committed_tokens = 0;
};

inline uint64_t fake_hash(const Hist& h) {
  uint64_t x = 1469598103934665603ull;
  for (int32_t id : h) x = (x ^ static_cast<uint32_t>(id)) * 1099511628211ull;
  return x;
}
inline int32_t fake_pick(uint64_t h, float temperature, uint64_t seed, uint64_t rng, const FakeModelConfig& c) {
  if (temperature > 0.0f) h ^= (seed * 0x9e3779b97f4a7c15ull) + rng * 0xbf58476d1ce4e5b9ull;
  h ^= h >> 29;
  return c.token_base + static_cast<int32_t>(h % static_cast<uint64_t>(c.token_mod));
}
// The oracle: the id sampled after `h` without script, masks and penalties.
inline int32_t fake_token(const Hist& h, const FakeModelConfig& c, float temperature = 0.0f, uint64_t seed = 0, uint64_t rng = 0) {
  if (!h.empty() && h.back() == c.eot_trigger) return c.eot;
  return fake_pick(fake_hash(h), temperature, seed, rng, c);
}

// A second KV type with other block bytes, scales in the block, for the tests that the core has no FP16 in it.
constexpr int kTestCodec8 = 100;
inline blocks::KvLayout test_layout8(int layers, int heads, int dim) {
  blocks::KvLayout l;
  l.format = "test8";
  l.codec = kTestCodec8;
  l.layers = layers;
  l.heads = heads;
  l.head_dim = dim;
  l.block_bytes = lm::kv_align_block(static_cast<size_t>(2) * heads * l.block_tokens * (dim + 4));
  return l;
}

// One token's place in a block: 4 bytes of it carry the id.
inline void kv_put(const blocks::KvView& kv, uint8_t* block, int t, uint32_t v) {
  if (kv.codec == kTestCodec8) {
    const size_t values = static_cast<size_t>(2) * kv.heads * kv.block_tokens * kv.head_dim;
    std::memcpy(block + values + static_cast<size_t>(t) * 4, &v, 4);  // the K scale of head 0
  } else {
    uint16_t* e = reinterpret_cast<uint16_t*>(block);
    const size_t half = static_cast<size_t>(kv.heads) * kv.block_tokens * kv.head_dim;
    e[static_cast<size_t>(t) * kv.head_dim] = static_cast<uint16_t>(v);  // K[0][t][0]
    e[half + (static_cast<size_t>(kv.heads - 1) * kv.block_tokens + t) * kv.head_dim + kv.head_dim - 1] = static_cast<uint16_t>(v >> 16);
  }
}
inline uint32_t kv_get(const blocks::KvView& kv, const uint8_t* block, int t) {
  if (kv.codec == kTestCodec8) {
    uint32_t v;
    std::memcpy(&v, block + static_cast<size_t>(2) * kv.heads * kv.block_tokens * kv.head_dim + static_cast<size_t>(t) * 4, 4);
    return v;
  }
  const uint16_t* e = reinterpret_cast<const uint16_t*>(block);
  const size_t half = static_cast<size_t>(kv.heads) * kv.block_tokens * kv.head_dim;
  return e[static_cast<size_t>(t) * kv.head_dim] |
         static_cast<uint32_t>(e[half + (static_cast<size_t>(kv.heads - 1) * kv.block_tokens + t) * kv.head_dim + kv.head_dim - 1]) << 16;
}
inline uint32_t kv_salt(int layer, int pos) { return static_cast<uint32_t>(layer) * 0x10001u + static_cast<uint32_t>(pos) * 0x1000193u; }

inline uint8_t* kv_block(const blocks::KvView& kv, int seq, int layer, int pos) {
  const int j = pos / kv.block_tokens;
  if (j >= kv.blocks_per_seq) return nullptr;
  const int32_t b = kv.table[(static_cast<size_t>(seq) * kv.layers + layer) * kv.blocks_per_seq + j];
  if (b < 0 || b >= kv.num_blocks) return nullptr;
  return static_cast<uint8_t*>(kv.pool) + static_cast<size_t>(b) * kv.block_bytes;
}

constexpr int kTail = 64;       // extra columns of a logits row: what the fake sampler needs
constexpr int kMaxRanked = 40;

class FakeForward final : public lm::ForwardModel {
 public:
  FakeForward(std::shared_ptr<const FakeModelConfig> c, std::shared_ptr<FakeProbe> p) : c_(std::move(c)), probe_(std::move(p)) {}
  lm::ModelShape shape() const override { return {c_->embed_rows, c_->sample_rows, c_->sample_rows + kTail}; }
  blocks::StateLayout state() const override {
    blocks::StateLayout s;
    s.kv = c_->kv;
    s.fixed = {"fake recurrent", c_->fixed_bytes};
    return s;
  }
  Status allocate(backend::Device& d, backend::Stream&, const lm::Limits& l) override {
    TS_ASSIGN_OR_RETURN(scratch_, d.alloc(static_cast<size_t>(l.max_tokens) * 16));
    return Status::ok();
  }
  Status forward(backend::Stream& s, const lm::ForwardArgs& a) override {
    if (c_->forward_status) TS_RETURN_IF_ERROR(c_->forward_status());
    probe_->forwards += 1;
    if (a.logits) probe_->heads += 1;
    if (a.prefill_state_only) {
      ++probe_->state_only;
      if (a.logits || a.step.decode || a.save_steps) ++probe_->violations;
    }
    if (a.step.kv_len > probe_->max_kv_len) probe_->max_kv_len = a.step.kv_len;
    auto c = c_;
    auto p = probe_;
    // Two kernels, so that a graph has several nodes.
    TS_RETURN_IF_ERROR(backend::host::enqueue(s, "fake layers", [a, c, p] { layers(a, *c, *p); }));
    return backend::host::enqueue(s, "fake head", [a, c, p] { run_head(a, *c, *p); });
  }

  // Draft and target agree on a slot-specific token, including after graph replay.
  bool has_mtp() const override { return c_->mtp; }
  bool sync_mtp_on_decode() const override { return c_->sync_mtp_on_decode; }
  int mtp_pos_offset() const override { return c_->sync_mtp_on_decode || !c_->mtp_prompt.empty() ? 1 : 0; }
  Status commit_verify_hidden(backend::Stream& s, int, int tok_idx) override {
    if (c_->mtp_prompt.empty()) return Status::ok();
    return backend::host::enqueue(s, "fake hidden commit", [p = probe_, tok_idx] { p->committed_tokens += tok_idx + 1; });
  }
  bool needs_host_verify_ids() const override { return c_->host_verify; }
  Status prepare_step(backend::Stream&, const lm::ForwardArgs& a) override {
    if (c_->host_verify && !a.logits) {
      for (int b = 0; b < a.step.rows; ++b)
        for (int i = 1; i < a.host_row_ntok[b]; ++i)
          if (a.host_input_ids[a.host_row_tok0[b] + i] != 200 + a.host_row_seq[b]) probe_->violations++;
    }
    return Status::ok();
  }
  Status mtp_draft(backend::Stream& s, const lm::MtpDraftArgs& a) override {
    return backend::host::enqueue(s, "fake draft", [a, p = probe_, sync = mtp_pos_offset() == 1] {
      if (sync && a.use_last_hidden) p->mtp_positions.push_back(a.step.tok_pos[0]);
      for (int b = 0; b < a.step.rows; ++b) a.out_id[b] = 200 + a.step.row_seq[b];
    });
  }
  Status transpose_ids(backend::Stream& s, const int32_t* in, int32_t* out, int rows, int cols) override {
    return backend::host::enqueue(s, "fake transpose", [=] {
      for (int i = 0; i < rows * cols; ++i) out[i % cols * rows + i / cols] = in[i];
    });
  }
  Status head(backend::Stream& s, const lm::ForwardArgs& a) override {
    const int ld = shape().logits_ld;
    return backend::host::enqueue(s, "fake verify head", [=] {
      for (int b = 0; b < a.step.rows; ++b) a.logits[b * ld] = static_cast<float>(200 + a.step.row_seq[b]);
    });
  }
  Status argmax_logits(backend::Stream& s, const float* x, int rows, int ld, int32_t* out) override {
    return backend::host::enqueue(s, "fake argmax", [=] {
      for (int i = 0; i < rows; ++i) out[i] = static_cast<int32_t>(x[i * ld]);
    });
  }
  Status mtp_sync_kv(backend::Stream& s, const lm::ForwardArgs& a, int previous_seq) override {
    auto p = probe_;
    return backend::host::enqueue(s, "fake MTP sync", [a, p, previous_seq, c = c_] {
      const auto& v = a.step;
      if (previous_seq >= 0) {
        if (v.tokens != 1 || v.decode || previous_seq != v.row_seq[0] || v.tok_pos[0] != v.row_npast[0])
          ++p->violations;
        if (!c->mtp_prompt.empty() && p->committed_tokens != v.tok_pos[0]) ++p->violations;
        p->mtp_positions.push_back(v.tok_pos[0]);
        p->mtp_decode_ids.push_back(v.input_ids[0]);
        return;
      }
      for (int i = 0; i < v.tokens; ++i) {
        const int b = v.tok_row[i];
        if (b < 0) continue;
        if (b >= v.rows || v.tok_pos[i] != v.row_npast[b] + i - v.row_tok0[b]) {
          ++p->violations;
          continue;
        }
        const size_t pos = static_cast<size_t>(v.tok_pos[i]);
        if (!c->mtp_prompt.empty()) p->mtp_positions.push_back(v.tok_pos[i]);
        const int32_t expected = pos < c->mtp_prompt.size() ? c->mtp_prompt[pos] : 200 + v.row_seq[b];
        if (v.row_npast[b] > 0 && v.input_ids[i] != expected) ++p->violations;
      }
    });
  }

  static Hist history(const lm::ForwardArgs& a, int seq, int n, FakeProbe& p) {
    Hist h;
    for (int i = 0; i < n; ++i) {
      uint32_t v = 0;
      for (int l : {0, i % a.kv.layers, a.kv.layers - 1}) {
        const uint8_t* b = kv_block(a.kv, seq, l, i);
        const uint32_t x = b ? kv_get(a.kv, b, i % a.kv.block_tokens) ^ kv_salt(l, i) : 0xffffffffu;
        if (l == 0 && h.size() == static_cast<size_t>(i)) {
          v = x;
          h.push_back(static_cast<int32_t>(v));
        } else if (x != v) {
          p.violations += 1;
        }
      }
    }
    return h;
  }

 private:
  static void layers(const lm::ForwardArgs& a, const FakeModelConfig& c, FakeProbe& p) {
    const blocks::StepView& v = a.step;
    p.rows_seen |= 1 << v.rows;
    for (int b = 0; b < v.rows; ++b) {
      const int s = v.row_seq[b];
      if (s < 0) {
        if (v.row_ntok[b] != 0 || v.row_logit[b] != -1) p.violations += 1;
        continue;
      }
      if (v.row_npast[b] + v.row_ntok[b] > v.kv_len) p.violations += 1;
      if (v.row_tok0[b + 1] - v.row_tok0[b] != v.row_ntok[b]) p.violations += 1;
    }
    for (int t = 0; t < v.tokens; ++t) {
      const int b = v.tok_row[t];
      if (b < 0) continue;
      const int s = v.row_seq[b];
      if (s < 0) continue;
      if (s >= a.seqs.max_seqs) {
        p.violations += 1;
        continue;
      }
      const int pos = v.tok_pos[t], id = v.input_ids[t];
      if (pos != v.row_npast[b] + (t - v.row_tok0[b])) p.violations += 1;
      if (id < 0 || id >= c.embed_rows) a.seqs.error[s] |= model::kErrBadToken;
      if (pos >= a.seqs.cap[s]) {
        a.seqs.error[s] |= model::kErrPastCap;
        continue;
      }
      for (int l = 0; l < a.kv.layers; ++l) {
        uint8_t* blk = kv_block(a.kv, s, l, pos);
        if (!blk) {
          a.seqs.error[s] |= model::kErrKvBlockMissing;
          continue;
        }
        kv_put(a.kv, blk, pos % a.kv.block_tokens, static_cast<uint32_t>(id) ^ kv_salt(l, pos));
      }
      if (a.fixed.data) {
        uint64_t* f = reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(a.fixed.data) + static_cast<size_t>(s) * a.fixed.stride);
        const uint64_t h = f[0] == 0 ? 1469598103934665603ull : f[1];
        f[1] = (h ^ static_cast<uint32_t>(id)) * 1099511628211ull;
        f[0] += 1;
      }
    }
  }
  static void run_head(const lm::ForwardArgs& a, const FakeModelConfig& c, FakeProbe& p) {
    const blocks::StepView& v = a.step;
    const size_t ld = static_cast<size_t>(c.sample_rows) + kTail;
    for (int b = 0; b < v.rows; ++b) {
      const int s = v.row_seq[b];
      if (s < 0) continue;
      const int n = v.row_npast[b] + v.row_ntok[b];
      const bool want = a.logits && v.row_logit[b] >= 0;
      if (!want && !c.device_error) continue;
      Hist h;
      uint64_t hash = 0;
      if (a.kv.layers > 0) {
        h = history(a, s, n, p);
        hash = fake_hash(h);
      }
      if (a.fixed.data) {
        const uint64_t* f = reinterpret_cast<const uint64_t*>(static_cast<uint8_t*>(a.fixed.data) + static_cast<size_t>(s) * a.fixed.stride);
        if (f[0] != static_cast<uint64_t>(n) || (a.kv.layers > 0 && f[1] != hash)) p.violations += 1;
        hash = f[1];
      }
      if (c.device_error) a.seqs.error[s] |= c.device_error(h);
      if (!want) continue;
      float* row = a.logits + static_cast<size_t>(b) * ld;
      int32_t* tail = reinterpret_cast<int32_t*>(row + c.sample_rows);
      for (int i = 0; i < tail[0] && i < kMaxRanked; ++i) row[tail[1 + i]] = 0.0f;  // only what the last step set
      std::vector<int32_t> ranked;
      if (c.script && !h.empty()) ranked = c.script(h);
      const bool eot = !h.empty() && h.back() == c.eot_trigger;
      ranked.push_back(eot ? c.eot : fake_pick(hash, 0.0f, 0, 0, c));
      tail[0] = static_cast<int32_t>(ranked.size());
      for (size_t i = 0; i < ranked.size() && i < kMaxRanked; ++i) {
        tail[1 + i] = ranked[i];
        if (row[ranked[i]] == 0.0f) row[ranked[i]] = 20.0f - static_cast<float>(i);
      }
      std::memcpy(tail + 44, &hash, 8);
      tail[46] = eot;
    }
  }

  std::shared_ptr<const FakeModelConfig> c_;
  std::shared_ptr<FakeProbe> probe_;
  backend::Buffer scratch_;
};

class FakeSampler final : public lm::Sampler {
 public:
  explicit FakeSampler(std::shared_ptr<const FakeModelConfig> c) : c_(std::move(c)) {}
  struct Params {
    float temperature;
    float repetition_penalty;
    uint64_t seed;
    uint32_t use_mask, ban;
  };
  int mask_words() const override { return c_->masks ? (c_->sample_rows + 31) / 32 : 0; }
  bool can_ban() const override { return c_->can_ban; }
  size_t params_bytes() const override { return sizeof(Params); }
  void encode(const lm::SampleParams& p, void* out) const override {
    Params d{};
    d.temperature = p.temperature;
    d.repetition_penalty = p.repetition_penalty;
    d.seed = p.seed;
    d.use_mask = p.use_mask;
    d.ban = p.ban;
    std::memcpy(out, &d, sizeof(d));
  }
  Status allocate(backend::Device& d, backend::Stream&, const lm::Limits& l, const lm::ModelShape&) override {
    TS_ASSIGN_OR_RETURN(state_, d.alloc(static_cast<size_t>(l.max_seqs) * 16));  // not cleared: reset() does it
    return Status::ok();
  }
  Status reset(backend::Stream& s, int seq) override {
    uint64_t* st = state_.as<uint64_t>() + static_cast<size_t>(seq) * 2;
    return backend::host::enqueue(s, "fake sampler reset", [st] { st[0] = st[1] = 0; });
  }
  Status add_prompt(backend::Stream& s, int seq, const int32_t* ids, int n) override {
    uint64_t* st = state_.as<uint64_t>() + static_cast<size_t>(seq) * 2;
    return backend::host::enqueue(s, "fake add_prompt", [st, ids, n] {
      for (int i = 0; i < n; ++i) st[1] += static_cast<uint64_t>(ids[i]) * 0x9e3779b1u + 1;
    });
  }
  Status sample(backend::Stream& s, const lm::SampleArgs& a) override {
    auto c = c_;
    uint64_t* state = state_.as<uint64_t>();
    const size_t words = static_cast<size_t>(mask_words());
    return backend::host::enqueue(s, "fake sample", [a, c, state, words] {
      const size_t ld = static_cast<size_t>(c->sample_rows) + kTail;
      for (int b = 0; b < a.step.rows; ++b) {
        const int q = a.step.row_seq[b];
        if (q < 0 || a.step.row_logit[b] < 0) continue;
        const Params& p = static_cast<const Params*>(a.params)[b];
        uint64_t* st = state + static_cast<size_t>(q) * 2;
        const float* row = a.logits + static_cast<size_t>(b) * ld;
        const int32_t* tail = reinterpret_cast<const int32_t*>(row + c->sample_rows);
        const uint32_t* mask = p.use_mask ? a.allow_mask + static_cast<size_t>(b) * words : nullptr;
        auto allowed = [&](int32_t id) {
          if (id < 0 || id >= c->sample_rows) return false;
          if (p.ban)
            for (int32_t x : c->ban_ids)
              if (x == id) return false;
          return !mask || ((mask[id >> 5] >> (id & 31)) & 1u) != 0;
        };
        uint64_t hash;
        std::memcpy(&hash, tail + 44, 8);
        if (p.repetition_penalty != 1.0f) hash += st[1];
        const int32_t drawn = tail[46] ? c->eot : fake_pick(hash, p.temperature, p.seed, st[0], *c);
        int32_t id = -1;
        for (int i = 0; i < tail[0] - 1 && id < 0; ++i)
          if (allowed(tail[1 + i])) id = tail[1 + i];
        if (id < 0 && allowed(drawn)) id = drawn;
        for (int32_t i = 0; id < 0 && i < c->sample_rows; ++i)
          if (allowed(i)) id = i;
        if (id < 0) {
          id = 0;
          a.seqs.error[q] |= model::kErrNonFinite;
        }
        st[0] += 1;
        a.out_token[b] = id;
      }
    });
  }
  const backend::Buffer& state() const { return state_; }

 private:
  std::shared_ptr<const FakeModelConfig> c_;
  backend::Buffer state_;  // [S]: random position, prompt sum
};

class FakeOps final : public lm::CoreOps {
 public:
  Status gather_inputs(backend::Stream& s, int rows, const int32_t* row_seq, const int32_t* last_tok, int32_t* input_ids) override {
    return backend::host::enqueue(s, "fake gather", [=] {
      for (int b = 0; b < rows; ++b) input_ids[b] = row_seq[b] >= 0 ? last_tok[row_seq[b]] : 0;
    });
  }
  Status step_end(backend::Stream& s, int rows, const int32_t* row_seq, const int32_t* out_token, int32_t* last_tok,
                  int32_t* row_npast, int32_t* tok_pos, int32_t* next_ids) override {
    return backend::host::enqueue(s, "fake step end", [=] {
      for (int b = 0; b < rows; ++b) {
        if (row_seq[b] < 0) continue;
        last_tok[row_seq[b]] = out_token[b];
        if (!next_ids) continue;
        row_npast[b] += 1;
        tok_pos[b] += 1;
        next_ids[b] = out_token[b];
      }
    });
  }
};

inline FakeModelConfig resolved(FakeModelConfig c) {
  if (c.no_kv) {
    c.kv = blocks::KvLayout{};
    c.kv.format = "none";
  } else if (c.kv.layers == 0) {
    c.kv = lm::kv_layout(lm::KvType::kFp16, 3, 2, 4).value();
  }
  return c;
}

inline lm::LmModel fake_model(const FakeModelConfig& config, std::shared_ptr<FakeProbe> probe) {
  auto c = std::make_shared<const FakeModelConfig>(resolved(config));
  lm::LmModel m;
  m.id = "fake-lm";
  m.max_context = c->max_context;
  m.prefill_chunk = c->prefill_chunk;
  m.kv_auto_limit = size_t{64} << 20;
  m.forward = std::make_unique<FakeForward>(c, std::move(probe));
  m.sampler = std::make_unique<FakeSampler>(c);
  m.ops = std::make_unique<FakeOps>();
  return m;
}

// TWOSTROKE_HOST_EXEC=thread runs the same tests with work on the stream's own thread.
inline backend::host::HostOptions host_options() {
  backend::host::HostOptions o;
  const char* e = std::getenv("TWOSTROKE_HOST_EXEC");
  if (e && std::string(e) == "thread") o.exec = backend::host::Exec::kThread;
  return o;
}

}  // namespace test_lm
}  // namespace ts
