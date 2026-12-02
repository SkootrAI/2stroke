// The attention block behind the core's views: a forward model that builds the block's arguments from ForwardArgs, as a
// family's recipe will, and checks them instead of launching. The fake blocks still make the tokens.
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

#include "blocks/attn_decode_layer.h"
#include "lm/kv_type.h"
#include "lm/rig.h"

namespace {

using namespace ts;
using namespace ts::blocks;
using namespace ts::test_lm;

constexpr int kLayers = 3;

struct Seen {
  int decode = 0, prefill = 0, max_rows = 0, max_kv = 0, with_combine = 0;
};

class AttnForward final : public lm::ForwardModel {
 public:
  AttnForward(std::unique_ptr<lm::ForwardModel> inner, const AttnShape& shape, std::shared_ptr<Seen> seen)
      : inner_(std::move(inner)), want_(shape), seen_(std::move(seen)) {}
  lm::ModelShape shape() const override { return inner_->shape(); }
  StateLayout state() const override { return inner_->state(); }
  Status allocate(backend::Device& d, backend::Stream& s, const lm::Limits& l) override {
    TS_RETURN_IF_ERROR(block_.allocate(d, want_, AttnOptions{}, 1e6, inner_->state().kv, l.max_rows, l.max_context));
    TS_ASSIGN_OR_RETURN(io_, d.alloc(static_cast<size_t>(l.max_tokens) * static_cast<size_t>(block_.qkv_width() + block_.out_width()) * 2));
    TS_ASSIGN_OR_RETURN(gain_, d.alloc(static_cast<size_t>(want_.head_dim) * 4));
    return inner_->allocate(d, s, l);
  }
  Status forward(backend::Stream& s, const lm::ForwardArgs& a) override {
    if (!a.step.decode) {
      ++seen_->prefill;
      return inner_->forward(s, a);
    }
    ++seen_->decode;
    TS_RETURN_IF_ERROR(block_.check(a.step));
    for (int l = 0; l < kLayers; ++l) {
      const uint16_t* g = gain_.as<uint16_t>();
      const AttnArgs x = block_.args(a.step, a.seqs, a.kv, {l, g, g + want_.head_dim}, io_.as<uint16_t>(), 0,
                                     io_.as<uint16_t>() + static_cast<size_t>(block_.qkv_width()) * 16, 0);
      TS_RETURN_IF_ERROR(attn_check(block_.shape(), block_.options(), x));
      // the workspace the block took holds this step
      const size_t need = attn_workspace_bytes(block_.shape(), block_.options(), a.step.rows, a.step.kv_len);
      if (need > block_.device_bytes()) return internal_error("workspace");
      seen_->with_combine += need > 0;
      if (x.layer != l || x.kv.pool != a.kv.pool || x.kv.table != a.kv.table || x.seqs.error != a.seqs.error ||
          x.step.row_npast != a.step.row_npast || x.step.tok_pos != a.step.tok_pos || x.q_codes != nullptr)
        return internal_error("the views did not arrive");
    }
    seen_->max_rows = std::max(seen_->max_rows, a.step.rows);
    seen_->max_kv = std::max(seen_->max_kv, a.step.kv_len);
    return inner_->forward(s, a);
  }

 private:
  std::unique_ptr<lm::ForwardModel> inner_;
  AttnShape want_;
  std::shared_ptr<Seen> seen_;
  AttnBlock block_;
  backend::Buffer io_, gain_;
};

TEST(attn_block_behind_the_core) {
  for (const AttnShape& s : {AttnShape{32, 8, 128}, AttnShape{16, 8, 128}, AttnShape{24, 4, 256}})
    for (bool graphs : {true, false}) {
      FakeModelConfig cfg;
      auto kv = lm::kv_layout(lm::KvType::kFp16, kLayers, s.kv_heads, s.head_dim);
      REQUIRE_OK(kv.status());
      cfg.kv = *kv;
      cfg.max_context = 3000;  // not a power of two: the last bucket is the context
      cfg = resolved(cfg);
      auto probe = std::make_shared<FakeProbe>();
      auto seen = std::make_shared<Seen>();
      auto dev = backend::host::create_host_device(host_options());
      lm::LmModel m = fake_model(cfg, probe);
      m.forward = std::make_unique<AttnForward>(std::move(m.forward), s, seen);
      lm::CoreOptions o;
      o.max_seqs = 4;
      o.max_batch = 4;
      o.graphs = graphs;
      o.stream_recycle = 0;
      o.kv_gb = 0.9;
      auto core = lm::StepCore::create(*dev, std::move(m), o);
      REQUIRE_OK(core.status());
      std::vector<int> seqs;
      for (int n : {10, 1020, 2990}) {
        auto q = (*core)->add_sequence(3000);
        REQUIRE_OK(q.status());
        const Hist p = ids(n, n);
        lm::StepTokens t;
        CHECK_OK((*core)->prefill(*q, p.data(), n, false, &t));
        seqs.push_back(*q);
      }
      lm::StepTokens t;
      for (int i = 0; i < 8; ++i) CHECK_OK((*core)->decode(seqs, {}, &t));
      for (int i = 0; i < 8; ++i) CHECK_OK((*core)->decode({seqs[0]}, {}, &t));
      CHECK_OK((*core)->warm_graphs(3000));
      CHECK(seen->prefill >= 3 && seen->decode >= 2);
      CHECK_EQ(seen->max_rows, 4);
      CHECK_EQ(seen->max_kv, 3000);
      CHECK(seen->with_combine > 0);
      CHECK_EQ(dev->violations(), 0u);
    }
}

TEST(attn_block_refusals) {
  auto dev = backend::host::create_host_device(host_options());
  auto kv = lm::kv_layout(lm::KvType::kFp16, 2, 8, 128);
  REQUIRE_OK(kv.status());
  const AttnShape s{32, 8, 128};
  auto make = [&](AttnShape x, AttnOptions o, double base, KvLayout l, int rows, int ctx) {
    AttnBlock b;
    return b.allocate(*dev, x, o, base, l, rows, ctx).is_ok();
  };
  CHECK(make(s, {}, 1e6, *kv, 16, 40960));
  CHECK(!make({32, 8, 64}, {}, 1e6, *kv, 16, 40960));
  CHECK(!make({24, 4, 256}, {}, 1e6, *kv, 16, 40960));  // not the KV layout's heads
  CHECK(!make(s, {}, 1.0, *kv, 16, 40960));
  CHECK(!make(s, {}, NAN, *kv, 16, 40960));
  CHECK(!make(s, {}, 1e6, *kv, 0, 40960));
  AttnOptions gate;
  gate.output_gate = true;
  CHECK(!make(s, gate, 1e6, *kv, 16, 40960));
  KvLayout other = *kv;
  other.codec = kKvInt8;
  CHECK(!make(s, {}, 1e6, other, 16, 40960));
  AttnBlock b;
  REQUIRE_OK(b.allocate(*dev, s, {}, 1e6, *kv, 4, 2000));
  StepView v;
  v.rows = v.tokens = 4;
  v.kv_len = 2000;
  CHECK_OK(b.check(v));
  v.rows = 5;
  CHECK(!b.check(v).is_ok());
  v.rows = 4;
  v.kv_len = 2001;
  CHECK(!b.check(v).is_ok());
}

}  // namespace
