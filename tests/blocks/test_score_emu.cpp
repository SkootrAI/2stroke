// blocks/score.hip on the host device layer (tests/blocks/emu) against the same comparison written a second time. Built by
// tests/blocks/emu/run_score.sh, not by CMake.
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

#include "backend/host/host_backend.h"
#include "core/test.h"
#include "lm/host_dense.h"

using namespace ts;

TEST(score_kernel_matches_the_host) {
  auto dev = backend::host::create_host_device();
  auto s = std::move(dev->create_stream()).value();
  std::mt19937 rng(7);
  for (int V : {20, 21, 255, 256, 257, 1000, 4099, 151936}) {
    const int rows = V > 10000 ? 3 : 16, ld = V + 13, rld = V + 5;
    std::vector<float> x(static_cast<size_t>(rows) * ld, 99.0f), r(static_cast<size_t>(rows) * rld, 99.0f);
    std::normal_distribution<float> n(0.0f, 3.0f);
    for (int b = 0; b < rows; ++b)
      for (int i = 0; i < V; ++i) {
        float& a = x[static_cast<size_t>(b) * ld + i];
        float& c = r[static_cast<size_t>(b) * rld + i];
        c = n(rng);
        a = c + 0.01f * n(rng);
        if (b == 1) a = c = std::floor(c);          // many ties
        if (b == 2) a = c;                          // equal rows
      }
    if (rows > 8) {
      x[static_cast<size_t>(3) * ld + 4] = NAN;
      x[static_cast<size_t>(3) * ld + 5] = INFINITY;
      r[static_cast<size_t>(4) * rld + 6] = -INFINITY;
      for (int i = 0; i < V; ++i) x[static_cast<size_t>(5) * ld + i] = NAN;  // nothing finite
      for (int i = 0; i < V; ++i) r[static_cast<size_t>(6) * rld + i] = 1e30f * (i == 7);
      for (int i = 0; i < V; ++i) x[static_cast<size_t>(7) * ld + i] = r[static_cast<size_t>(7) * rld + i] = -200.0f * static_cast<float>(i);
    }
    std::vector<blocks::ScoreRow> a(static_cast<size_t>(rows)), b(static_cast<size_t>(rows));
    std::memset(static_cast<void*>(a.data()), 0xee, a.size() * sizeof a[0]);  // every field is written
    blocks::ScoreArgs k;
    k.logits = x.data();
    k.ld = ld;
    k.ref = r.data();
    k.ref_ld = rld;
    k.vocab = V;
    k.rows = rows;
    k.out = a.data();
    REQUIRE_OK(blocks::score(*s, k));
    CHECK_OK(s->synchronize());
    k.out = b.data();
    REQUIRE_OK(test_lm::host_score(*s, k));
    CHECK_OK(s->synchronize());
    std::vector<blocks::DiffRow> da(static_cast<size_t>(rows)), db(static_cast<size_t>(rows));
    std::memset(static_cast<void*>(da.data()), 0xee, da.size() * sizeof da[0]);
    REQUIRE_OK(blocks::score_diff(*s, k, da.data()));
    REQUIRE_OK(test_lm::host_score_diff(*s, k, db.data()));
    CHECK_OK(s->synchronize());
    for (int i = 0; i < rows; ++i) {
      const auto &p = da[static_cast<size_t>(i)], &q = db[static_cast<size_t>(i)];
      const double *u = &p.n, *v = &q.n;
      for (int j = 0; j < 8 + 3 * blocks::kDiffBands; ++j) CHECK(u[j] == v[j] || std::fabs(u[j] - v[j]) <= 1e-9 * (1 + std::fabs(v[j])));
      CHECK_EQ(p.worst_id, q.worst_id);
      CHECK_EQ(p.worst_logit, q.worst_logit);
      CHECK_EQ(p.worst_ref, q.worst_ref);
      CHECK(p.worst_logp == q.worst_logp || std::fabs(p.worst_logp - q.worst_logp) < 1e-9 * (1 + std::fabs(q.worst_logp)));
      CHECK(std::fabs(p.max_dev - q.max_dev) <= 1e-6f * (1 + q.max_dev));
      for (int j = 0; j < blocks::kDiffBands; ++j) CHECK_EQ(p.max_abs[j], q.max_abs[j]);
    }
    for (int i = 0; i < rows; ++i) {
      const auto &p = a[static_cast<size_t>(i)], &q = b[static_cast<size_t>(i)];
      CHECK(std::memcmp(p.top, q.top, sizeof p.top) == 0);
      CHECK(std::memcmp(p.ref_top, q.ref_top, sizeof p.ref_top) == 0);
      CHECK_EQ(p.bad, q.bad);
      CHECK_EQ(p.ref_bad, q.ref_bad);
      CHECK_EQ(p.max_abs, q.max_abs);
      CHECK((p.margin == q.margin) || (std::isnan(p.margin) && std::isnan(q.margin)));
      CHECK((std::isnan(p.kl) && std::isnan(q.kl)) || p.kl == q.kl || std::fabs(p.kl - q.kl) < 1e-9 * (1 + std::fabs(q.kl)));
    }
  }
  blocks::ScoreArgs bad;
  blocks::DiffRow none;
  CHECK(!blocks::score_diff(*s, bad, &none).is_ok());
  CHECK(!blocks::score(*s, bad).is_ok());
}
