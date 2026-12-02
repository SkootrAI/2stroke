// GPU tests of the forward pass on the real model (SKIP when the .2sw file or the golden data are absent).
// The model is loaded once per process (TWOSTROKE_2SW, default the Q8G file) on device 0 of the visible
// devices (the ctest entry selects the iGPU with HIP_VISIBLE_DEVICES=1).
//  - story_golden: one-shot prefill of `story` against the golden logits (T1 bar for the loaded file).
//  - graph_equals_eager: decode steps replayed as graphs give the same bits as the plain launches.
//  - chunked_prefill: 20 + 30 + 2 chunks agree with one chunk (argmax, small KL).
//  - batch16_vs_batch1: 16 copies of a prompt decoded together give each row the B = 1 tokens.
//  - sampler_seed: a seeded temperature-1 run reproduces itself.
//  - decode_fusion: the bit-exact decode fusions give the unfused bits; all fusions give the same tokens.
//  - verify_samples_as_decode: a verify round samples every chunk row as a plain decode step samples its row (the
//    sampler definition on that row's logits, the sequence's params, its RNG position), accepts by the rule, and a
//    decode step after the round continues at the right RNG position.
//  - error_words_with_tokens: an id past the vocabulary (refused by the embed kernel, no access) sets kErrBadToken for
//    its own row only, read with the tokens of prefill, decode and verify; a reused slot starts at 0.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "backend/backend.h"
#include "core/test.h"
#include "blocks/inkling2/inkling2_mini.h"
#include "ref/compare.h"
#include "ref/io.h"
#include "weights/file.h"
#include "../misc/sampling_ref.h"

using namespace ts;
using model::kVocab;

namespace {

std::string env_or(const char* name, const char* def) {
  const char* v = std::getenv(name);
  return v && *v ? v : def;
}

struct Fixture {
  std::unique_ptr<backend::Backend> be;
  std::unique_ptr<backend::Device> dev;
  std::unique_ptr<weights::WeightFile> file;
  std::unique_ptr<model::Inkling2MiniModel> m;
  std::string skip;
};

Fixture& fx() {
  static Fixture f;
  static bool done = false;
  if (done) return f;
  done = true;
  const std::string path = env_or("TWOSTROKE_2SW", "/srv/models/2stroke/inkling2-mini.2sw");
  if (FILE* fp = std::fopen(path.c_str(), "rb")) std::fclose(fp);
  else {
    f.skip = "no model file " + path;
    return f;
  }
  auto be = backend::create_default_backend();
  if (!be.is_ok() || be.value()->device_count() < 1) {
    f.skip = "no device";
    return f;
  }
  f.be = std::move(be).value();
  auto d = f.be->open_device(0);
  if (!d.is_ok()) {
    f.skip = d.status().to_string();
    return f;
  }
  f.dev = std::move(d).value();
  f.file = std::make_unique<weights::WeightFile>();
  Status s = f.file->open(path);
  if (!s.is_ok()) {
    f.skip = s.to_string();
    return f;
  }
  model::Inkling2MiniOptions o;
  o.max_seqs = 17;
  o.max_context = 4096;
  o.prefill_chunk = 256;
  o.kv_gb = 2.0;
  auto m = model::Inkling2MiniModel::create(*f.dev, *f.file, o);
  if (!m.is_ok()) {
    f.skip = m.status().to_string();
    return f;
  }
  f.m = std::move(m).value();
  return f;
}

std::string golden() { return env_or("TWOSTROKE_GOLDEN_DIR", ""); }

std::vector<int32_t> story_ids() {
  auto a = ref::npy_load(golden() + "/story.ids.npy");
  std::vector<int32_t> ids;
  if (a.is_ok())
    for (int64_t v : a.value().i) ids.push_back(static_cast<int32_t>(v));
  return ids;
}

model::Inkling2MiniModel& model_or_skip() {
  Fixture& f = fx();
  if (!f.m) SKIP(f.skip);
  return *f.m;
}

std::vector<int32_t> ids_or_skip() {
  std::vector<int32_t> ids = story_ids();
  if (ids.empty()) SKIP("no golden story ids");
  return ids;
}

// prefill + `steps` greedy decode steps; returns the per-step logits rows (step 0 = last prompt position).
std::vector<float> run_greedy(model::Inkling2MiniModel& m, const std::vector<int32_t>& ids, int steps, bool graphs,
                              std::vector<int32_t>* tokens) {
  const int n = static_cast<int>(ids.size());
  auto s = m.add_sequence(n + steps + 1);
  REQUIRE_OK(s);
  model::PrefillOptions po;
  po.logit_positions = {n - 1};
  model::PrefillResult pr;
  REQUIRE_OK(m.prefill(s.value(), ids.data(), n, po, &pr));
  std::vector<float> out = pr.logits;
  REQUIRE_OK(m.decode_set_batch({s.value()}));
  m.set_graphs(graphs);
  std::vector<float> lg;
  for (int i = 0; i < steps; ++i) {
    model::DecodeStepOptions o;
    o.logits = &lg;
    REQUIRE_OK(m.decode_step(o));
    out.insert(out.end(), lg.begin(), lg.end());
  }
  m.set_graphs(true);
  auto g = m.generated(s.value());
  REQUIRE_OK(g);
  *tokens = g.value();
  REQUIRE_OK(m.remove_sequence(s.value()));
  return out;
}

}  // namespace

TEST(model_story_golden) {
  model::Inkling2MiniModel& m = model_or_skip();
  const std::vector<int32_t> ids = ids_or_skip();
  auto gl = ref::npy_load(golden() + "/story.logits.npy");
  if (!gl.is_ok()) SKIP("no golden story logits");
  const int n = static_cast<int>(ids.size());
  auto s = m.add_sequence(n + 1);
  REQUIRE_OK(s);
  model::PrefillOptions po;
  po.chunks = {n};
  for (int i = 0; i < n; ++i) po.logit_positions.push_back(i);
  po.sample = false;
  model::PrefillResult pr;
  REQUIRE_OK(m.prefill(s.value(), ids.data(), n, po, &pr));
  const ref::LogitStats st = ref::compare_logits(gl.value().f.data(), pr.logits.data(), n, kVocab);
  std::printf("    story: top1 %lld/%d, median KL %.2e, max KL %.2e, max|d| %.3f\n", static_cast<long long>(st.top1_agree), n,
              st.median_kl, st.max_kl, st.max_abs);
  // the int8 production bar of T1 (the BF16 file has the tighter one)
  CHECK_GE(st.top1_rate(), 0.96);
  CHECK_LE(st.median_kl, 1e-2);
  auto e = m.error_bits(s.value());
  REQUIRE_OK(e);
  CHECK_EQ(e.value(), 0u);
  REQUIRE_OK(m.remove_sequence(s.value()));
}

TEST(model_graph_equals_eager) {
  model::Inkling2MiniModel& m = model_or_skip();
  const std::vector<int32_t> ids = ids_or_skip();
  std::vector<int32_t> ta, tb;
  const std::vector<float> a = run_greedy(m, ids, 12, true, &ta);
  const std::vector<float> b = run_greedy(m, ids, 12, false, &tb);
  REQUIRE(a.size() == b.size());
  size_t diff = 0;
  for (size_t i = 0; i < a.size(); ++i) diff += std::memcmp(&a[i], &b[i], 4) != 0 ? 1 : 0;
  CHECK_EQ(diff, 0u);
  CHECK(ta == tb);
  CHECK_EQ(ta.size(), 13u);
}

// The decode fusions that keep every rounding point and summation order (model.h kFuseExactDecode) must
// give the unfused logits bit for bit; the others (summation order changes) the same greedy tokens.
TEST(model_decode_fusion) {
  model::Inkling2MiniModel& m = model_or_skip();
  const std::vector<int32_t> ids = ids_or_skip();
  const unsigned saved = m.options().decode_fusion;
  std::vector<int32_t> t0, t1, t2;
  REQUIRE_OK(m.set_decode_fusion(0));
  const std::vector<float> a = run_greedy(m, ids, 24, true, &t0);
  REQUIRE_OK(m.set_decode_fusion(model::kFuseExactDecode));
  const std::vector<float> b = run_greedy(m, ids, 24, true, &t1);
  REQUIRE_OK(m.set_decode_fusion(model::kFuseAllDecode));
  const std::vector<float> c = run_greedy(m, ids, 24, true, &t2);
  REQUIRE_OK(m.set_decode_fusion(saved));
  REQUIRE(a.size() == b.size() && a.size() == c.size());
  size_t diff = 0;
  for (size_t i = 0; i < a.size(); ++i) diff += std::memcmp(&a[i], &b[i], 4) != 0 ? 1 : 0;
  // The other fusions change summation orders, so a near-tie can flip a greedy token; compare the rows whose
  // contexts are still the same (up to and including the first differing token).
  int rows = static_cast<int>(a.size() / kVocab);
  for (int i = 0; i < rows && i < static_cast<int>(t0.size()) && i < static_cast<int>(t2.size()); ++i)
    if (t0[i] != t2[i]) {
      rows = i + 1;
      break;
    }
  const ref::LogitStats st = ref::compare_logits(a.data(), c.data(), rows, kVocab);
  std::printf("    exact fusions: %zu differing logits; all fusions: top1 %lld/%d (same-context rows), median KL %.2e, "
              "max|d| %.3f\n",
              diff, static_cast<long long>(st.top1_agree), rows, st.median_kl, st.max_abs);
  CHECK_GE(rows, 8);
  CHECK_EQ(diff, 0u);
  CHECK(t0 == t1);
  CHECK_GE(st.top1_agree, rows - 1);
  CHECK_LE(st.median_kl, 1e-3);
}

TEST(model_chunked_prefill) {
  model::Inkling2MiniModel& m = model_or_skip();
  const std::vector<int32_t> ids = ids_or_skip();
  const int n = static_cast<int>(ids.size());
  std::vector<std::vector<float>> logits;
  for (const std::vector<int>& chunks : {std::vector<int>{n}, std::vector<int>{20, 30, 2}, std::vector<int>{1, 1, 50}}) {
    auto s = m.add_sequence(n + 1);
    REQUIRE_OK(s);
    model::PrefillOptions po;
    po.chunks = chunks;
    for (int i = n - 8; i < n; ++i) po.logit_positions.push_back(i);
    po.sample = false;
    model::PrefillResult pr;
    REQUIRE_OK(m.prefill(s.value(), ids.data(), n, po, &pr));
    logits.push_back(pr.logits);
    REQUIRE_OK(m.remove_sequence(s.value()));
  }
  for (size_t k = 1; k < logits.size(); ++k) {
    const ref::LogitStats st = ref::compare_logits(logits[0].data(), logits[k].data(), 8, kVocab);
    std::printf("    chunking %zu vs one chunk: top1 %lld/8, median KL %.2e, max|d| %.3f\n", k,
                static_cast<long long>(st.top1_agree), st.median_kl, st.max_abs);
    CHECK_GE(st.top1_agree, 7);
    CHECK_LE(st.median_kl, 1e-2);
  }
}

TEST(model_batch16_vs_batch1) {
  model::Inkling2MiniModel& m = model_or_skip();
  const std::vector<int32_t> ids = ids_or_skip();
  const int n = static_cast<int>(ids.size()), steps = 8;
  std::vector<int32_t> t1;
  (void)run_greedy(m, ids, steps, true, &t1);
  std::vector<int> seqs;
  for (int b = 0; b < 16; ++b) {
    auto s = m.add_sequence(n + steps + 1);
    REQUIRE_OK(s);
    model::PrefillOptions po;
    REQUIRE_OK(m.prefill(s.value(), ids.data(), n, po, nullptr));
    seqs.push_back(s.value());
  }
  REQUIRE_OK(m.decode_set_batch(seqs));
  for (int i = 0; i < steps; ++i) REQUIRE_OK(m.decode_step());
  int same = 0;
  for (int s : seqs) {
    auto g = m.generated(s);
    REQUIRE_OK(g);
    same += g.value() == t1 ? 1 : 0;
    REQUIRE_OK(m.remove_sequence(s));
  }
  std::printf("    %d of 16 batch rows reproduce the B = 1 greedy tokens\n", same);
  CHECK_EQ(same, 16);
}

TEST(model_sampler_seed) {
  model::Inkling2MiniModel& m = model_or_skip();
  const std::vector<int32_t> ids = ids_or_skip();
  const int n = static_cast<int>(ids.size());
  std::vector<std::vector<int32_t>> runs;
  for (int r = 0; r < 2; ++r) {
    auto s = m.add_sequence(n + 17);
    REQUIRE_OK(s);
    model::SampleParams p{};
    p.temperature = 1.0f;
    p.top_p = 0.95f;
    p.repetition_penalty = 1.0f;
    p.seed = 1234;
    REQUIRE_OK(m.set_sample_params(s.value(), p));
    REQUIRE_OK(m.prefill(s.value(), ids.data(), n, model::PrefillOptions(), nullptr));
    REQUIRE_OK(m.decode_set_batch({s.value()}));
    for (int i = 0; i < 16; ++i) REQUIRE_OK(m.decode_step());
    auto g = m.generated(s.value());
    REQUIRE_OK(g);
    runs.push_back(g.value());
    REQUIRE_OK(m.remove_sequence(s.value()));
  }
  CHECK(runs[0] == runs[1]);
  CHECK_EQ(runs[0].size(), 17u);
}

// Three different prompts (story, code, chat) decoded together in a bucket of 4 (one inactive row) give each
// row the greedy tokens it gets alone.
TEST(model_mixed_batch_partial_bucket) {
  model::Inkling2MiniModel& m = model_or_skip();
  std::vector<std::vector<int32_t>> prompts;
  for (const char* name : {"story", "code", "chat"}) {
    auto a = ref::npy_load(golden() + "/" + name + ".ids.npy");
    if (!a.is_ok()) SKIP("no golden ids");
    std::vector<int32_t> ids;
    for (int64_t v : a.value().i) ids.push_back(static_cast<int32_t>(v));
    prompts.push_back(ids);
  }
  const int steps = 8;
  std::vector<std::vector<int32_t>> alone(3);
  for (int i = 0; i < 3; ++i) (void)run_greedy(m, prompts[i], steps, true, &alone[i]);
  std::vector<int> seqs;
  for (int i = 0; i < 3; ++i) {
    const int n = static_cast<int>(prompts[i].size());
    auto s = m.add_sequence(n + steps + 1);
    REQUIRE_OK(s);
    REQUIRE_OK(m.prefill(s.value(), prompts[i].data(), n, model::PrefillOptions(), nullptr));
    seqs.push_back(s.value());
  }
  REQUIRE_OK(m.decode_set_batch(seqs));
  for (int i = 0; i < steps; ++i) REQUIRE_OK(m.decode_step());
  for (int i = 0; i < 3; ++i) {
    auto g = m.generated(seqs[i]);
    REQUIRE_OK(g);
    int same = 0;
    for (size_t k = 0; k < g.value().size() && k < alone[i].size(); ++k) same += g.value()[k] == alone[i][k] ? 1 : 0;
    std::printf("    row %d: %d of %zu tokens equal the B = 1 run\n", i, same, alone[i].size());
    CHECK_EQ(g.value().size(), alone[i].size());
    CHECK_GE(same, static_cast<int>(alone[i].size()) - 2);  // a near-tie may flip between GEMV paths
    auto e = m.error_bits(seqs[i]);
    REQUIRE_OK(e);
    CHECK_EQ(e.value(), 0u);
    REQUIRE_OK(m.remove_sequence(seqs[i]));
  }
}

// Speculative decoding: under temperature + top-k + top-p, every token a verify round
// commits is the CPU reference sampler (kernels/sampling/sampling.h) applied to that chunk row's own logits with the
// sequence's SampleParams at RNG position 1 + i (the prefill sampled position 0), exactly what a plain decode step
// computes from its logits; drafts are accepted while they equal the sample; a decode step after the round samples
// at RNG position 1 + committed. Three rows in one round: all k drafts right, d_1 wrong, d_3 wrong.
TEST(model_verify_samples_as_decode) {
  model::Inkling2MiniModel& m = model_or_skip();
  Fixture& f = fx();
  std::vector<int32_t> ids = ids_or_skip();
  if (ids.size() > 64) ids.resize(64);
  const int n = static_cast<int>(ids.size());
  constexpr int K = 4, T = K + 1, R = 3;
  model::SampleParams p{};
  p.temperature = 0.7f;
  p.top_k = 40;
  p.top_p = 0.9f;
  p.repetition_penalty = 1.0f;
  auto seed_of = [](int r) { return static_cast<uint64_t>(100 + r); };
  auto ref_token = [&](const float* row, int r, uint64_t step) {
    sampling_ref::RowInput in;
    in.logits = row;
    in.P = p;
    in.P.seed = seed_of(r);
    in.rng_step = step;
    return sampling_ref::sample_row(in).token;
  };
  auto db = f.dev->alloc(R * K * 4 + 256);
  REQUIRE_OK(db);
  backend::Buffer dbuf = std::move(db).value();
  std::vector<int32_t> drafts(R * K, 13);  // row r: d_1..d_K at r * K
  std::vector<int> seqs;
  std::vector<float> lg;  // [R][T][kVocab]
  model::VerifyResult vr;
  auto row = [&](int r, int i) { return lg.data() + (static_cast<size_t>(r) * T + i) * kVocab; };
  // One round on R fresh sequences (the prompt prefilled, seed 100 + r) with the current drafts.
  auto round = [&]() {
    seqs.clear();
    for (int r = 0; r < R; ++r) {
      auto s = m.add_sequence(n + 32);
      REQUIRE_OK(s);
      model::SampleParams q = p;
      q.seed = seed_of(r);
      REQUIRE_OK(m.set_sample_params(s.value(), q));
      REQUIRE_OK(m.prefill(s.value(), ids.data(), n, model::PrefillOptions(), nullptr));
      seqs.push_back(s.value());
    }
    REQUIRE_OK(m.stream().synchronize());
    REQUIRE_OK(f.dev->copy_to_device(dbuf, 0, drafts.data(), drafts.size() * 4));
    model::VerifyOptions vo;
    vo.seqs = seqs;
    vo.k = K;
    vo.drafts = dbuf.as<int32_t>();
    vo.drafts_ld = K;
    vo.logits = &lg;
    REQUIRE_OK(m.verify(vo, &vr));
  };
  // Drafts the sampler accepts, one position per pass: d_{i+1} = the reference sample of chunk row i.
  for (int i = 0; i < K; ++i) {
    round();
    for (int r = 0; r < R; ++r) {
      drafts[r * K + i] = ref_token(row(r, i), r, 1 + i);
      REQUIRE_OK(m.remove_sequence(seqs[r]));
    }
  }
  drafts[1 * K + 0] = (drafts[1 * K + 0] + 1) % kVocab;  // row 1: d_1 wrong
  drafts[2 * K + 2] = (drafts[2 * K + 2] + 1) % kVocab;  // row 2: d_3 wrong
  round();
  const int want_acc[R] = {K, 0, 2};
  std::vector<int> committed(R);
  for (int r = 0; r < R; ++r) {
    // the rule on this round's own logits
    int a = 0;
    while (a < K && ref_token(row(r, a), r, 1 + a) == drafts[r * K + a]) ++a;
    std::printf("    row %d: accepted %d (rule on its logits %d, built for %d)\n", r, vr.accepted[r], a, want_acc[r]);
    CHECK_EQ(vr.accepted[r], a);
    CHECK_EQ(vr.accepted[r], want_acc[r]);
    REQUIRE(static_cast<int>(vr.tokens[r].size()) == vr.accepted[r] + 1);
    for (int i = 0; i <= vr.accepted[r]; ++i) CHECK_EQ(vr.tokens[r][i], ref_token(row(r, i), r, 1 + i));
    committed[r] = 1 + vr.accepted[r] + 1;  // prefill sample + round
  }
  // a plain decode step after the round: RNG position = tokens committed so far
  REQUIRE_OK(m.decode_set_batch(seqs));
  std::vector<float> dl;
  model::DecodeStepOptions o;
  o.logits = &dl;
  REQUIRE_OK(m.decode_step(o));
  for (int r = 0; r < R; ++r) {
    auto g = m.generated(seqs[r]);
    REQUIRE_OK(g);
    REQUIRE(static_cast<int>(g.value().size()) == committed[r] + 1);
    sampling_ref::RowInput in;
    in.logits = dl.data() + static_cast<size_t>(r) * kVocab;
    in.P = p;
    in.P.seed = seed_of(r);
    in.rng_step = static_cast<uint64_t>(committed[r]);
    CHECK_EQ(g.value().back(), sampling_ref::sample_row(in).token);
    auto e = m.error_bits(seqs[r]);
    REQUIRE_OK(e);
    CHECK_EQ(e.value(), 0u);
    REQUIRE_OK(m.remove_sequence(seqs[r]));
  }
}

// The device error word. The bad id is kVocab: embed writes zeros for it and sets kErrBadToken, and kVocab is still a row of the
// embedding table, so nothing is read or written out of bounds. The zero row stays finite: every RMS norm and L2 clip
// has an epsilon, and the router's selection is bounded for any key (route_device.h).
TEST(model_error_words_with_tokens) {
  model::Inkling2MiniModel& m = model_or_skip();
  Fixture& f = fx();
  const std::vector<int32_t> ids = {300, 301, 302, 303, 304, 305, 306, 307};
  const int n = static_cast<int>(ids.size());
  const uint32_t bad = model::kErrBadToken;
  std::vector<int> seqs;
  auto admit = [&]() {
    seqs.clear();
    for (int r = 0; r < 3; ++r) {
      auto s = m.add_sequence(64);
      REQUIRE_OK(s);
      seqs.push_back(s.value());
      REQUIRE_OK(m.prefill(s.value(), ids.data(), n, model::PrefillOptions(), nullptr));
    }
    std::vector<uint32_t> e;
    REQUIRE_OK(m.last_tokens(seqs, &e));
    REQUIRE(e.size() == 3u);
    for (uint32_t w : e) CHECK_EQ(w, 0u);  // a reused slot starts clean
  };
  auto remove = [&]() {
    for (int s : seqs) REQUIRE_OK(m.remove_sequence(s));
  };
  std::vector<uint32_t> e;
  auto only_middle = [&](const std::vector<uint32_t>& w) {
    REQUIRE(w.size() == 3u);
    std::printf("    words 0x%x 0x%x 0x%x\n", w[0], w[1], w[2]);
    CHECK_EQ(w[0], 0u);
    CHECK_EQ(w[1] & bad, bad);
    CHECK_EQ(w[2], 0u);
  };

  // prefill: the bad id in the first of three chunks; the word is sticky until the sample
  {
    std::vector<int32_t> p = ids;
    p[1] = kVocab;
    auto s = m.add_sequence(64);
    REQUIRE_OK(s);
    model::PrefillOptions po;
    po.chunks = {3, 3, 2};
    REQUIRE_OK(m.prefill(s.value(), p.data(), n, po, nullptr));
    REQUIRE_OK(m.last_tokens({s.value()}, &e));
    CHECK_EQ(e[0] & bad, bad);
    auto eb = m.error_bits(s.value());
    REQUIRE_OK(eb);
    CHECK_EQ(eb.value(), e[0]);
    REQUIRE_OK(m.remove_sequence(s.value()));
  }

  // decode: graph replay and plain launches
  for (bool graphs : {true, false}) {
    m.set_graphs(graphs);
    admit();
    REQUIRE_OK(m.decode_set_batch(seqs));
    const int32_t forced[3] = {300, kVocab, 301};
    model::DecodeStepOptions o;
    o.forced_ids = forced;
    REQUIRE_OK(m.decode_step(o));
    auto t = m.last_tokens({seqs[2], seqs[1], seqs[0]}, &e);  // the order asked for, not the slot order
    REQUIRE_OK(t);
    only_middle(e);
    for (int32_t id : t.value()) CHECK(id >= 0 && id < kVocab);
    REQUIRE_OK(m.decode_step());
    REQUIRE_OK(m.last_tokens(seqs, &e));
    only_middle(e);  // sticky, and still only this row
    remove();
  }
  m.set_graphs(true);

  // verify: a drafted id past the vocabulary in the middle row
  admit();
  const int32_t drafts[6] = {300, 301, kVocab, 301, 300, 301};
  auto d = f.dev->alloc(256);
  REQUIRE_OK(d.status());
  backend::Buffer dbuf = std::move(d).value();
  REQUIRE_OK(f.dev->copy_to_device(dbuf, 0, drafts, sizeof drafts));
  model::VerifyOptions vo;
  vo.seqs = seqs;
  vo.k = 2;
  vo.drafts = dbuf.as<int32_t>();
  vo.drafts_ld = 2;
  model::VerifyResult vr;
  REQUIRE_OK(m.verify(vo, &vr));
  only_middle(vr.errors);
  CHECK_EQ(vr.accepted[1], 0);
  remove();
  admit();
  remove();
}
