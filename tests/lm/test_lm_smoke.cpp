// The core's host flow on a real device, without one kernel: the blocks are copies between device buffers. What it
// shows there is what the host backend cannot: allocations, the block tables, asynchronous uploads, capture and replay,
// the pinned read and the stream replacement on the vendor runtime. One sequence, because without a kernel a
// block cannot read row_seq. The host build runs the same code on the host backend.
#include <algorithm>
#include <cstring>
#include <memory>
#include <vector>

#include "backend/backend.h"
#include "core/test.h"
#include "lm/kv_type.h"
#include "lm/step_core.h"
#if !defined(TWOSTROKE_LM_SMOKE_DEVICE)
#include "lm/fake_blocks.h"
#endif

using namespace ts;

namespace {

constexpr int kVocabRows = 64;

struct Shared {
  backend::Device* dev = nullptr;
  lm::StepCore* core = nullptr;  // set after create
  backend::Buffer tokens;        // the id every step "samples": 41
};

class CopyForward final : public lm::ForwardModel {
 public:
  explicit CopyForward(std::shared_ptr<Shared> s) : s_(std::move(s)) {}
  lm::ModelShape shape() const override { return {kVocabRows, kVocabRows, kVocabRows}; }
  blocks::StateLayout state() const override {
    blocks::StateLayout st;
    st.kv = lm::kv_layout(lm::KvType::kFp16, 2, 8, 128).value();
    st.fixed = {"smoke", 4096};
    return st;
  }
  Status allocate(backend::Device& d, backend::Stream&, const lm::Limits&) override {
    TS_ASSIGN_OR_RETURN(s_->tokens, d.alloc(256));
    const std::vector<int32_t> ids(64, 41);
    TS_RETURN_IF_ERROR(d.copy_to_device(s_->tokens, 0, ids.data(), 256));
    TS_ASSIGN_OR_RETURN(scratch_, d.alloc(1 << 20));
    return Status::ok();
  }
  Status forward(backend::Stream& st, const lm::ForwardArgs&) override {
    return s_->dev->fill_bytes_async(scratch_, 0, 1, scratch_.size(), st);
  }

 private:
  std::shared_ptr<Shared> s_;
  backend::Buffer scratch_;
};

class CopySampler final : public lm::Sampler {
 public:
  explicit CopySampler(std::shared_ptr<Shared> s) : s_(std::move(s)) {}
  int mask_words() const override { return 2; }
  bool can_ban() const override { return false; }
  size_t params_bytes() const override { return 64; }
  void encode(const lm::SampleParams&, void* out) const override { std::memset(out, 0, 64); }
  Status allocate(backend::Device&, backend::Stream&, const lm::Limits&, const lm::ModelShape&) override { return Status::ok(); }
  Status reset(backend::Stream&, int) override { return Status::ok(); }
  Status add_prompt(backend::Stream&, int, const int32_t*, int) override { return Status::ok(); }
  Status sample(backend::Stream& st, const lm::SampleArgs& a) override {
    size_t off = 0;
    backend::Buffer* b = s_->core->find_buffer(a.out_token, &off);
    if (!b) return internal_error("smoke: out_token is not a buffer of the core");
    return s_->dev->copy_device_async(*b, off, s_->tokens, 0, 4, st);
  }

 private:
  std::shared_ptr<Shared> s_;
};

class CopyOps final : public lm::CoreOps {
 public:
  explicit CopyOps(std::shared_ptr<Shared> s) : s_(std::move(s)) {}
  Status gather_inputs(backend::Stream& st, int, const int32_t*, const int32_t* last, int32_t* ids) override {
    return copy(st, ids, last);
  }
  Status step_end(backend::Stream& st, int, const int32_t*, const int32_t* out, int32_t* last, int32_t*, int32_t*,
                  int32_t* next) override {
    TS_RETURN_IF_ERROR(copy(st, last, out));
    return next ? copy(st, next, out) : Status::ok();
  }

 private:
  Status copy(backend::Stream& st, const int32_t* dst, const int32_t* src) {
    size_t d = 0, o = 0;
    backend::Buffer* db = s_->core->find_buffer(dst, &d);
    backend::Buffer* sb = s_->core->find_buffer(src, &o);
    if (!db || !sb) return internal_error("smoke: not a buffer of the core");
    return s_->dev->copy_device_async(*db, d, *sb, o, 4, st);
  }
  std::shared_ptr<Shared> s_;
};

}  // namespace

TEST(lm_device_smoke) {
#if defined(TWOSTROKE_LM_SMOKE_DEVICE)
  auto backend = backend::create_default_backend();
  if (!backend.is_ok()) SKIP(backend.status().to_string());
  std::unique_ptr<backend::Device> dev = std::move(backend.value()->open_device(0)).value();
#else
  std::unique_ptr<backend::Device> dev = backend::host::create_host_device(test_lm::host_options());
#endif
  size_t free0 = 0, free1 = 0;
  CHECK_OK(dev->memory_usage(&free0, nullptr));
  {
    auto shared = std::make_shared<Shared>();
    shared->dev = dev.get();
    lm::LmModel m;
    m.id = "smoke";
    m.max_context = 40960;
    m.prefill_chunk = 512;
    m.forward = std::make_unique<CopyForward>(shared);
    m.sampler = std::make_unique<CopySampler>(shared);
    m.ops = std::make_unique<CopyOps>(shared);
    lm::CoreOptions o;
    o.max_seqs = 1;
    o.max_batch = 1;
    o.kv_gb = 0.4;
    o.stream_recycle = 100;
    auto made = lm::StepCore::create(*dev, std::move(m), o);
    REQUIRE_OK(made.status());
    std::unique_ptr<lm::StepCore> core = std::move(made).value();
    shared->core = core.get();
    CHECK_OK(core->warm_graphs(40960));
    CHECK_EQ(core->graphs(), 11u);  // 64 .. 32768, 40960
    const std::vector<int32_t> prompt(1300, 5);
    for (int round = 0; round < 5; ++round) {
      auto s = core->add_sequence(2048);
      REQUIRE_OK(s.status());
      const std::vector<uint32_t> mask(2, ~0u);
      CHECK_OK(core->set_masks({mask.data()}));
      lm::StepTokens t;
      CHECK_OK(core->prefill(*s, prompt.data(), 1300, false, &t));
      REQUIRE(t.ids.size() == 1u);
      CHECK_EQ(t.ids[0], 41);
      CHECK_EQ(t.errors[0], 0u);
      for (int i = 0; i < 99; ++i) {
        CHECK_OK(core->decode({*s}, {}, &t));
        CHECK_EQ(t.ids[0], 41);
        CHECK_EQ(t.errors[0], 0u);
      }
      CHECK_EQ(core->npast(*s), 1399);
      CHECK_OK(core->remove_sequence(*s));
    }
    CHECK_EQ(core->recycles(), 5u);
    CHECK_EQ(core->kv().blocks_free(), core->kv().blocks_total());
    shared->core = nullptr;
  }
  CHECK_OK(dev->memory_usage(&free1, nullptr));
  // The runtime may keep a little; the 400 MB pool must be back.
  CHECK(free1 + (size_t{64} << 20) >= free0);
}
