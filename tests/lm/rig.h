// A StepCore on the host backend with the fake blocks, and the id list that each sequence should hold.
#pragma once

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

#include "core/test.h"
#include "lm/fake_blocks.h"
#include "lm/step_core.h"

namespace ts {
namespace test_lm {

using backend::host::Op;

struct Rig {
  std::unique_ptr<backend::host::HostDevice> dev;  // outlives the core
  FakeModelConfig cfg;
  std::shared_ptr<FakeProbe> probe = std::make_shared<FakeProbe>();
  std::unique_ptr<lm::StepCore> core;

  explicit Rig(FakeModelConfig c = FakeModelConfig(), lm::CoreOptions o = lm::CoreOptions(),
               backend::host::HostOptions h = host_options())
      : dev(backend::host::create_host_device(h)), cfg(resolved(std::move(c))) {
    if (o.stream_recycle < 0) o.stream_recycle = 0;
    auto r = lm::StepCore::create(*dev, fake_model(cfg, probe), o);
    REQUIRE_OK(r.status());
    core = std::move(r).value();
  }
  bool clean() const {
    if (dev->violations()) std::fprintf(stderr, "    host backend: %s\n", dev->last_violation().c_str());
    return probe->violations == 0 && dev->violations() == 0;
  }
  // A view of the device's state, for byte comparisons (the stream must be synchronized).
  std::vector<uint8_t> kv_bytes(int seq) const {
    std::vector<uint8_t> out;
    const auto& v = core->kv().view();
    for (int32_t b : core->kv().blocks_of(seq)) {
      const uint8_t* p = static_cast<const uint8_t*>(v.pool) + static_cast<size_t>(b) * v.block_bytes;
      out.insert(out.end(), p, p + v.block_bytes);
    }
    return out;
  }
};

inline Hist ids(int n, int salt = 0) {
  Hist h;
  for (int i = 0; i < n; ++i) h.push_back(100 + (i * 7 + salt * 13) % 800);
  return h;
}

// One sequence of a Rig with its oracle.
struct Seq {
  Rig& r;
  int id = -1;
  Hist hist;       // fed ids
  int32_t last = -1;
  Seq(Rig& rig, int cap, const Hist& prompt) : r(rig) {
    auto s = r.core->add_sequence(cap);
    REQUIRE_OK(s.status());
    id = *s;
    prefill(prompt);
  }
  void prefill(const Hist& p) {
    lm::StepTokens t;
    CHECK_OK(r.core->prefill(id, p.data(), static_cast<int>(p.size()), false, &t));
    hist.insert(hist.end(), p.begin(), p.end());
    take(t, 0);
  }
  void take(const lm::StepTokens& t, size_t row) {
    REQUIRE(t.ids.size() > row);
    last = t.ids[row];
    CHECK_EQ(t.errors[row], 0u);
    CHECK_EQ(last, fake_token(hist, r.cfg));
  }
};

// A decode step of these sequences, checked against the oracle.
inline void decode(Rig& r, const std::vector<Seq*>& seqs) {
  std::vector<int> q;
  for (Seq* s : seqs) q.push_back(s->id);
  lm::StepTokens t;
  CHECK_OK(r.core->decode(q, {}, &t));
  REQUIRE(t.ids.size() == seqs.size());
  for (size_t i = 0; i < seqs.size(); ++i) {
    seqs[i]->hist.push_back(seqs[i]->last);
    seqs[i]->take(t, i);
  }
}

}  // namespace test_lm
}  // namespace ts
