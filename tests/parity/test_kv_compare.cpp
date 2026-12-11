// A KV format against FP16 KV (parity/kv_compare.h), and the assembled model with compressed KV through the engine, on the host
// backend: the attention stores and reads each format's groups with its host form (tests/lm/host_dense.cpp); the kernels have their
// own tests.
#include <cmath>
#include <cstring>

#include "blocks/attn_kv.h"
#include "blocks/kv_codecs_split.h"
#include "engine/engine.h"
#include "lm/block_attention.h"
#include "lm/block_ops.h"
#include "lm/block_sampler.h"
#include "lm/lm_engine.h"
#include "parity/kv_compare.h"
#include "parity/small_model.h"

using namespace ts;
using namespace ts::parity;
using namespace ts::test_parity;

namespace {

using lm::KvType;
const KvType kTypes[] = {KvType::kFp16Int8, KvType::kInt8Pair, KvType::kFp16Int4s, KvType::kFp16Nvfp4s};

lm::MakeAttention block_attention() {
  return []() -> Result<std::unique_ptr<lm::Attention>> { return std::unique_ptr<lm::Attention>(new lm::BlockAttention()); };
}

SmallSizes sizes(int H = 2, int G = 1) {
  SmallSizes z;
  z.H = H;
  z.G = G;
  z.d = 128;
  return z;
}

// The FP16 model of a small folder and a second core over its weights.
struct Pair {
  Quiet q;
  SmallFolder f;
  std::unique_ptr<Rig> rig;
  std::unique_ptr<lm::StepCore> core;  // of the type; goes before the rig's
  explicit Pair(KvType type, int chunk = 0, bool graphs = true, SmallSizes z = sizes()) : f(z) {
    lm::CoreOptions co;
    co.graphs = graphs;
    co.prefill_chunk = chunk;
    rig = std::make_unique<Rig>(f.path, f.create(), co, true, size_t{1} << 30, true, block_attention());
    auto attention = block_attention()();
    auto sampler = lm::BlockSampler::create(z.ids, {});
    REQUIRE_OK(sampler);
    auto m = with_kv_type(rig->core->model(), type, std::move(attention).value(), std::move(sampler).value(), std::make_unique<lm::BlockOps>());
    REQUIRE_OK(m);
    lm::CoreOptions c2 = rig->core->options();
    auto c = lm::StepCore::create(*rig->dev, std::move(m).value(), c2);
    REQUIRE_OK(c);
    core = std::move(c).value();
  }
  Result<KvCompareResult> run(const GoldenSet& set, bool decode) {
    KvCompareOptions o;
    o.decode = decode;
    return run_kv_compare(*rig->core, *core, *rig->dev, set, o, &test_lm::host_score);
  }
};

struct Ids : Dir {
  Ids() {
    const std::pair<const char*, int> cases[] = {{"a", 37}, {"b", 1}, {"c", 16}};
    for (const auto& c : cases) {
      const auto ids = prompt(c.second, c.second);
      write(std::string(c.first) + ".ids.npy", npy("<i4", std::to_string(ids.size()) + ",", ids.data(), ids.size() * 4));
    }
    write("README.md", "not ids");
  }
};

bool has(const Status& s, const std::string& part) { return !s.is_ok() && s.message().find(part) != std::string::npos; }
ParityBar bar_of(const std::string& n) {
  auto b = kv_bar(n);
  REQUIRE_OK(b);
  return *b;
}
GoldenSet ids_set(const Ids& d) {
  auto set = open_ids_set(d.path);
  REQUIRE_OK(set);
  return std::move(set).value();
}

}  // namespace

TEST(kv_compare_ids_set) {
  Ids d;
  const GoldenSet set = ids_set(d);
  REQUIRE(set.cases.size() == 3u);
  CHECK_EQ(set.cases[0].name, "a");
  CHECK(set.cases[0].ids == prompt(37, 37));
  CHECK(set.cases[0].natural);
  Dir empty;
  CHECK(open_ids_set(empty.path).status().code() == StatusCode::kNotFound);
  CHECK(!open_ids_set(empty.path + "/none").is_ok());
  empty.write("x.ids.npy", "junk");
  CHECK(!open_ids_set(empty.path).is_ok());
}

TEST(kv_compare_fp16_is_the_same) {
  Ids d;
  const GoldenSet set = ids_set(d);
  for (const bool decode : {false, true})
    for (const bool graphs : {false, true}) {
      Pair m(KvType::kFp16, graphs ? 7 : 0, graphs);
      auto r = m.run(set, decode);
      REQUIRE_OK(r);
      CHECK_EQ(r->natural.positions, 54);
      CHECK_EQ(r->natural.agree, 54);
      CHECK_EQ(r->natural.max_kl, 0.0);
      CHECK_EQ(r->natural.max_abs, 0.0f);
      CHECK_EQ(r->bad, 0);
      CHECK_EQ(r->errors, 0);
      CHECK(judge(*r, bar_of("fp16")) == Verdict::kTooFew);
      CHECK_EQ(m.rig->dev->violations(), 0u);
    }
}

// Every format: near FP16, not equal to it, the same numbers whichever way the ids were fed.
TEST(kv_compare_formats) {
  Ids d;
  const GoldenSet set = ids_set(d);
  double int8 = 0, nvfp4 = 0;
  for (KvType t : kTypes) {
    double kl[3] = {0, 0, 0};
    for (int way = 0; way < 3; ++way) {  // chunks, decode graphs, eager decode
      Pair m(t, way == 0 ? 7 : 0, way != 2);
      test_lm::host_dense_log().kv_calls = 0;
      auto r = m.run(set, way > 0);
      REQUIRE_OK(r);
      CHECK_EQ(r->natural.positions, 54);
      CHECK_EQ(r->errors, 0);
      CHECK_EQ(r->bad, 0);
      CHECK(r->natural.max_abs > 0.0f);
      CHECK(r->natural.max_kl < 1.0);
      CHECK(test_lm::host_dense_log().kv_calls > 0);
      CHECK_EQ(test_lm::host_dense_log().kv_codec, static_cast<int>(t));
      CHECK_EQ(m.core->kv().layout().format, std::string(lm::kv_type_name(t)));
      CHECK_EQ(m.rig->dev->violations(), 0u);
      kl[way] = r->natural.mean_kl;
    }
    CHECK(kl[0] > 0);
    CHECK(std::fabs(kl[0] - kl[1]) < 1e-5 * kl[0]);
    CHECK(std::fabs(kl[1] - kl[2]) < 1e-9 * kl[1] + 1e-15);
    std::printf("%s: mean KL against fp16 %.2e (random small model)\n", lm::kv_type_name(t), kl[0]);
    if (t == KvType::kFp16Int8) int8 = kl[0];
    if (t == KvType::kFp16Nvfp4s) nvfp4 = kl[0];
  }
  CHECK(int8 < nvfp4);
}

// The same over NVFP4 weights: nothing serves it, the tool can measure it. The exact twin in BF16 gives the same comparison.
TEST(kv_compare_over_nvfp4_weights) {
  Ids d;
  const GoldenSet set = ids_set(d);
  for (KvType t : {KvType::kFp16, KvType::kFp16Int8, KvType::kInt8Pair, KvType::kFp16Nvfp4s}) {
    double kl[2] = {0, 0};
    for (const bool twin : {false, true}) {
      SmallSizes z = sizes();
      z.projections = twin ? SmallSizes::Projections::kTwin : SmallSizes::Projections::kNvfp4;
      Pair m(t, 0, true, z);
      CHECK(dynamic_cast<const lm::DenseForward&>(*m.core->model().forward).model().layers[0].q.format ==
            (twin ? blocks::MatrixFormat::kBF16 : blocks::MatrixFormat::kNVFP4));
      auto r = m.run(set, true);
      REQUIRE_OK(r);
      CHECK_EQ(r->natural.positions, 54);
      CHECK_EQ(r->errors, 0);
      CHECK_EQ(r->bad, 0);
      kl[twin] = r->natural.mean_kl;
      if (t == KvType::kFp16) CHECK_EQ(r->natural.max_kl, 0.0);
      else CHECK(r->natural.mean_kl > 0);
    }
    CHECK_EQ(kl[0], kl[1]);
  }
}

TEST(kv_compare_pair_scales_belong_to_the_layer) {
  Ids d;
  const GoldenSet set = ids_set(d);
  Pair m(KvType::kInt8Pair, 0, false);
  auto om = family::open_model(m.f.path, m.f.create());
  REQUIRE_OK(om);
  const auto& dense = dynamic_cast<const lm::DenseForward&>(*m.core->model().forward).model();
  const auto& scales = dense.attention.pair_scales;
  REQUIRE(scales.size() == 3u);
  CHECK(scales[0] != scales[1]);
  for (int l = 0; l < 3; ++l) {
    const weights::PlanItem* i = (*om)->model.plan.find(weights::TensorRole::kKNorm, l);
    REQUIRE(i != nullptr);
    std::vector<float> gain, want(128);
    for (size_t j = 0; j < 128; ++j) {
      uint16_t b;
      std::memcpy(&b, i->src->data + 2 * j, 2);
      gain.push_back(blocks::blk_bf16(b));
    }
    blocks::kv_pair_scales(gain.data(), 128, want.data());
    CHECK(scales[static_cast<size_t>(l)] == want);
  }
  auto r = m.run(set, true);
  REQUIRE_OK(r);
  const auto& log = test_lm::host_dense_log();
  CHECK_EQ(log.kv_layer, 2);  // the last launch
  REQUIRE(log.kv_pairs != nullptr);
  CHECK(std::memcmp(log.kv_pairs, scales[2].data(), 128 * 4) == 0);
  Pair plain(KvType::kFp16Int8, 0, false);
  auto r2 = plain.run(set, false);
  REQUIRE_OK(r2);
  CHECK(log.kv_pairs == nullptr);
}

// What serving gives the kernels is what the exact copies of the two served shapes are made for.
TEST(kv_serving_takes_the_exact_copies) {
  for (KvType t : kTypes)
    for (const int H : {32, 16}) {
      auto dev = backend::host::create_host_device();
      auto s = std::move(dev->create_stream()).value();
      const auto kv = lm::kv_layout(t, 1, 8, 128).value();
      CHECK_EQ(kv.block_bytes % 256, 0u);
      lm::AttentionSpec sp;
      sp.heads = H;
      sp.kv_heads = 8;
      sp.head_dim = sp.rope_dims = 128;
      sp.norm_eps = 1e-6;
      sp.rope_theta = 1e6;
      sp.score_scale = static_cast<float>(1.0 / std::sqrt(128.0));
      if (t == KvType::kInt8Pair) sp.pair_scales.assign(1, std::vector<float>(128, 1.0f));
      lm::Limits l;
      l.max_rows = 2;
      l.max_tokens = 4;
      l.max_context = 64;
      lm::BlockAttention a;
      REQUIRE_OK(a.allocate(*dev, *s, sp, kv, l));
      std::vector<uint8_t> pool(kv.block_bytes);
      int32_t ints[64] = {};
      uint32_t err[2] = {};
      lm::AttentionArgs x;
      x.step.rows = x.step.tokens = 1;
      x.step.kv_len = 64;
      x.step.row_ntok = x.step.tok_row = x.step.row_seq = x.step.row_npast = x.step.row_tok0 = x.step.tok_pos = ints;
      x.seqs.cap = ints;  // 0: nothing is written
      x.seqs.error = err;
      x.seqs.max_seqs = 2;
      x.kv.pool = pool.data();
      x.kv.table = ints;
      x.kv.layers = 1;
      x.kv.heads = 8;
      x.kv.head_dim = 128;
      x.kv.block_tokens = 16;
      x.kv.block_bytes = kv.block_bytes;
      x.kv.codec = kv.codec;
      std::vector<uint16_t> qkv(static_cast<size_t>(sp.qkv_width())), out(static_cast<size_t>(sp.out_width())), gain(128, 0x3f80);
      x.qkv = qkv.data();
      x.qkv_ld = sp.qkv_width();
      x.out = out.data();
      x.out_ld = sp.out_width();
      x.q_gain = x.k_gain = gain.data();
      for (const bool decode : {true, false}) {
        x.step.decode = decode;
        CHECK_OK(a.run(*s, x));
        CHECK_EQ(test_lm::host_dense_log().kv_copy, H == 32 ? "32x8x128" : "16x8x128");
      }
      x.kv.codec = blocks::kKvFp16;  // a pool of another format
      CHECK(a.run(*s, x).code() == StatusCode::kInternal);
      CHECK_OK(s->synchronize());
      if (t == KvType::kInt8Pair) {
        sp.pair_scales.clear();
        lm::BlockAttention b;
        CHECK(has(b.allocate(*dev, *s, sp, kv, l), "pair scales"));
      }
    }
}

TEST(kv_compare_positions_of_a_golden_set) {
  Pair m(KvType::kFp16Int8);
  Dir golden;
  const auto a = prompt(30, 30), b = prompt(9, 9);
  write_case(golden, "a", a, m.f.reference(a));
  write_case(golden, "b", b, m.f.reference(b), 4);
  auto set = open_golden_set(golden.path);
  REQUIRE_OK(set);
  set->cases[1].natural = false;
  auto r = m.run(*set, false);
  REQUIRE_OK(r);
  CHECK_EQ(r->natural.positions, 30);
  CHECK_EQ(r->other.positions, 4);
}

// A run in parts: the rows of the parts are those of the whole.
TEST(kv_compare_in_parts) {
  Ids d;
  const GoldenSet whole = ids_set(d);
  for (const bool decode : {false, true}) {
    Pair m(KvType::kFp16Nvfp4s);
    auto all = m.run(whole, decode);
    REQUIRE_OK(all);
    CHECK_EQ(all->rows.size(), 54u);
    std::string joined;
    int agree = 0;
    for (const std::vector<std::string>& part : {std::vector<std::string>{"a"}, {"b", "c"}}) {
      GoldenSet some = ids_set(d);
      REQUIRE_OK(keep_prompts(part, &some));
      CHECK_EQ(some.cases.size(), part.size());
      auto r = m.run(some, decode);
      REQUIRE_OK(r);
      const std::string t = rows_text(*r, "fp16+nvfp4s", "x");
      CHECK_EQ(t.substr(0, t.find('\n')), std::string("# kv rows 1\tfp16+nvfp4s\tx\terrors 0"));
      joined += t.substr(t.find('\n') + 1);
      for (const KvRow& x : r->rows) agree += x.agree;
    }
    const std::string t = rows_text(*all, "fp16+nvfp4s", "x");
    CHECK_EQ(joined, t.substr(t.find('\n') + 1));
    CHECK_EQ(agree, all->natural.agree);
    CHECK(all->rows[0].name == "a" && all->rows[36].position == 36);
  }
  GoldenSet some = ids_set(d);
  CHECK(has(keep_prompts({"a", "nothing"}, &some), "nothing"));
  some = ids_set(d);
  CHECK(has(keep_prompts({"a", "a"}, &some), "twice"));
}

TEST(kv_compare_errors_fail) {
  Ids d;
  const GoldenSet set = ids_set(d);
  for (const bool decode : {false, true}) {
    Pair m(KvType::kFp16Int8);
    test_lm::host_dense_log().refuse_pos = 20;  // reached by the prompt of 37 only
    auto r = m.run(set, decode);
    test_lm::host_dense_log().refuse_pos = -1;
    REQUIRE_OK(r);
    CHECK(r->errors > 0);
    CHECK(judge(*r, bar_of("fp16+int8")) == Verdict::kFail);
  }
}

TEST(kv_compare_bars_and_refusals) {
  CHECK_EQ(bar_of("fp16").top1, 1.0);
  CHECK_EQ(bar_of("int8 pair").top1, 0.98);
  CHECK_EQ(bar_of("fp16+int8").median_kl, 2e-3);
  CHECK_EQ(bar_of("fp16+int4s").top1, 0.96);
  CHECK_EQ(bar_of("fp16+nvfp4s").median_kl, 1e-2);
  CHECK_EQ(bar_of("int4").top1, 0.96);
  CHECK_EQ(bar_of("nvfp4").median_kl, 1e-2);
  CHECK_EQ(bar_of("turboquant").top1, 0.96);
  CHECK(!kv_bar("int8").is_ok());
  for (KvType t : kTypes) (void)bar_of(lm::kv_type_name(t));
  KvCompareResult r;
  r.natural.positions = 600;
  r.natural.agree = 588;
  r.natural.median_kl = 1.9e-3;
  CHECK(judge(r, bar_of("fp16+int8")) == Verdict::kPass);
  r.natural.agree = 587;
  CHECK(judge(r, bar_of("fp16+int8")) == Verdict::kFail);
  r.natural.agree = 588;
  r.bad = 1;
  CHECK(judge(r, bar_of("fp16+int8")) == Verdict::kFail);
  r.bad = 0;
  r.natural.median_kl = NAN;
  CHECK(judge(r, bar_of("fp16+int8")) == Verdict::kFail);
  Ids d;
  GoldenSet set = ids_set(d);
  Pair m(KvType::kFp16Int8);
  KvCompareOptions o;
  CHECK(has(run_kv_compare(*m.core, *m.rig->core, *m.rig->dev, set, o, &test_lm::host_score).status(), "first core"));
  CHECK(!run_kv_compare(*m.rig->core, *m.core, *m.rig->dev, set, o, nullptr).is_ok());
  CHECK(!m.run(GoldenSet(), false).is_ok());
  set.cases[0].ids[3] = 320;
  CHECK(has(m.run(set, false).status(), "id 320"));
  set.cases[0].ids = prompt(2000, 1);
  CHECK(has(m.run(set, false).status(), "context"));
}

// ---- through the engine -------------------------------------------------------------------------------------------------

namespace {

struct Out {
  std::vector<int32_t> tokens;
  engine::Event last;
};
Out collect(engine::EventQueue& q) {
  Out o;
  engine::Event e;
  while (q.pop(&e, 60000)) {
    if (e.type == engine::Event::Type::kToken) o.tokens.push_back(e.token);
    if (!e.terminal()) continue;
    o.last = e;
    return o;
  }
  o.last.type = engine::Event::Type::kError;
  o.last.error = internal_error("timeout");
  return o;
}

// The small model served with a KV type (a record of its own admits it), prefix cache on.
struct Served {
  Quiet q;
  SmallFolder f{sizes()};
  std::unique_ptr<backend::host::HostDevice> dev;
  std::unique_ptr<engine::Engine> e;
  explicit Served(KvType type, bool cache = true, double kv_gb = 0.02) {
    backend::host::HostOptions h = test_lm::host_options();
    h.total_memory = size_t{1} << 30;
    dev = backend::host::create_host_device(h);
    family::Qwen3BlockOptions b;
    b.attention = block_attention();
    b.upload.piece_bytes = 1 << 16;
    b.upload.pieces = 2;
    family::CreateOptions fo = f.create();
    auto m = family::create({family::qwen3_dense_family(family::qwen3_blocks(b))}, *dev, f.path, fo);  // FP16; the type below
    REQUIRE_OK(m);
    auto attention = block_attention()();
    auto sampler = lm::BlockSampler::create(f.z.ids, {});
    REQUIRE_OK(sampler);
    base = std::move(m).value();
    auto t = with_kv_type(base, type, std::move(attention).value(), std::move(sampler).value(), std::make_unique<lm::BlockOps>());
    REQUIRE_OK(t);
    lm::LmEngineOptions o;
    o.core.kv_gb = kv_gb;
    o.core.max_seqs = 4;
    o.core.max_batch = 4;
    o.scheduler.info.end_of_turn = 5;
    o.scheduler.prefix_cache = cache;
    o.scheduler.prefix_cache_min_tokens = 8;
    auto r = lm::create_lm_engine(*dev, std::move(t).value(), o);
    REQUIRE_OK(r);
    e = std::move(r).value();
  }
  ~Served() { e.reset(); }
  lm::LmModel base;  // the weights' owner
  engine::RequestHandle submit(const std::vector<int32_t>& p, int n, int stable = 0) {
    engine::Request r;
    r.prompt = p;
    r.sampling.temperature = 0.0f;
    r.sampling.max_tokens = n;
    r.tenant = "t";
    r.stable_prefix = stable;
    auto h = e->submit(r);
    REQUIRE_OK(h);
    return *h;
  }
  Out run(const std::vector<int32_t>& p, int n, int stable = 0) { return collect(*submit(p, n, stable).events); }
};

std::vector<int32_t> cat(std::vector<int32_t> a, const std::vector<int32_t>& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

}  // namespace

TEST(kv_serving_hits_and_truncated_hits_give_the_cold_tokens) {
  for (KvType t : kTypes) {
    Served warm(t), cold(t, false);
    const auto p = prompt(50, 3);
    const Out one = warm.run(p, 12, 45);
    REQUIRE(one.last.type == engine::Event::Type::kFinished);
    CHECK(one.tokens == cold.run(p, 12).tokens);
    // an extension
    const auto next = cat(cat(p, one.tokens), prompt(11, 8));
    const Out two = warm.run(next, 10, 60);
    CHECK(two.last.usage.cached_prompt_tokens >= 50);
    CHECK(two.tokens == cold.run(next, 10).tokens);
    // leaves the history inside a block: the groups behind the cut are written again
    Served trunc(t);
    (void)trunc.run(p, 12, 45);
    const auto cut = cat(std::vector<int32_t>(p.begin(), p.begin() + 47), prompt(20, 9));
    const Out three = trunc.run(cut, 10, 60);
    CHECK_EQ(three.last.usage.cached_prompt_tokens, 47);
    CHECK(three.tokens == cold.run(cut, 10).tokens);
    CHECK_EQ(warm.dev->violations(), 0u);
  }
}

// A refused group ends its own request with an error; the one beside it and the next one are as if it were alone, and what failed is
// not in the cache.
TEST(kv_serving_a_refused_group_ends_its_request_only) {
  for (KvType t : kTypes)
    for (const int at : {3, 40, 63}) {  // in the prompt of both chunks, in the decode steps
      Served s(t), alone(t, false);
      const auto a = prompt(60, 5), b = prompt(at <= 3 ? 3 : 20, 6);
      const int nb = at == 3 ? 1 : 10;
      const Out want = alone.run(b, nb);
      test_lm::host_dense_log().refuse_pos = at;
      const auto ha = s.submit(a, 20), hb = s.submit(b, nb);
      const Out oa = collect(*ha.events), ob = collect(*hb.events);
      CHECK(oa.last.type == engine::Event::Type::kError);
      CHECK(oa.last.error.message().find("device error") != std::string::npos);
      CHECK(ob.last.type == engine::Event::Type::kFinished);
      CHECK(ob.tokens == want.tokens);
      test_lm::host_dense_log().refuse_pos = -1;
      const Out again = s.run(a, 20);  // the same prompt: cold, and clean
      CHECK(again.last.type == engine::Event::Type::kFinished);
      CHECK_EQ(again.last.usage.cached_prompt_tokens, 0);
      CHECK(again.tokens == alone.run(a, 20).tokens);
      CHECK_EQ(s.dev->violations(), 0u);
    }
}

// The same bytes hold more tokens, admission follows, and everything comes back.
TEST(kv_serving_pool_sizes) {
  const size_t bytes = 20000000;
  for (KvType t : kTypes) {
    Served s(t);
    const auto layout = lm::kv_layout(t, 3, 1, 128).value(), fp16 = lm::kv_layout(KvType::kFp16, 3, 1, 128).value();
    CHECK(layout.block_bytes < fp16.block_bytes);
    const Out o = s.run(prompt(40, 1), 5);
    CHECK_EQ(s.e->stats().kv_blocks_total, static_cast<int>(bytes / layout.block_bytes));
    CHECK(o.last.type == engine::Event::Type::kFinished);
    Served tiny(t, true, static_cast<double>(layout.block_bytes) * 3 * 5 / 1e9);  // 5 blocks a layer: 80 positions
    std::vector<engine::RequestHandle> hs;
    for (int i = 0; i < 4; ++i) hs.push_back(tiny.submit(prompt(50, 20 + i), 10));  // one at a time, the idle one is evicted
    for (auto& h : hs) CHECK(collect(*h.events).last.type == engine::Event::Type::kFinished);
    CHECK_EQ(tiny.e->stats().kv_blocks_total, 15);
    CHECK_EQ(tiny.dev->violations(), 0u);
  }
}
