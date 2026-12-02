// The assembled model: recipe, upload, walker, core, with the blocks on the host backend, against the CPU reference; its
// launches, refusals, failures, unload and reload.
#include <cmath>
#include <cstring>

#include "lm/block_attention.h"
#include "lm/block_sampler.h"
#include "lm/lm_engine.h"
#include "parity/small_model.h"

using namespace ts;
using namespace ts::test_parity;
using backend::host::Op;

namespace {

// Logits of every position through one way of feeding them.
std::vector<float> logits_of(Rig& r, const std::vector<int32_t>& ids, int V, bool decode, int cut = 0) {
  std::vector<float> out(ids.size() * static_cast<size_t>(V));
  const int s = *r.core->add_sequence(static_cast<int>(ids.size()));
  auto take = [&](backend::Stream& st, const float* l, int ld, const std::vector<int>& at) -> Status {
    TS_RETURN_IF_ERROR(st.synchronize());
    for (size_t b = 0; b < at.size(); ++b) std::memcpy(&out[static_cast<size_t>(at[b]) * V], l + b * static_cast<size_t>(ld), static_cast<size_t>(V) * 4);
    return Status::ok();
  };
  auto range = [](int a, int b) {
    std::vector<int> v;
    for (int i = a; i < b; ++i) v.push_back(i);
    return v;
  };
  const int n = static_cast<int>(ids.size());
  const int head = decode ? 1 : cut ? cut : n;
  CHECK_OK(r.core->score_prompt(s, ids.data(), head, range(0, head), take));
  if (!decode && head < n) CHECK_OK(r.core->score_prompt(s, ids.data() + head, n - head, range(head, n), take));
  for (int p = 1; decode && p < n; ++p) CHECK_OK(r.core->score_decode({s}, {ids[static_cast<size_t>(p)]}, take));
  CHECK_OK(r.core->remove_sequence(s));
  return out;
}

family::Qwen3BlockOptions all_rows() {
  family::Qwen3BlockOptions o;
  o.all_logits = true;
  return o;
}

// The host blocks round activations to BF16, the reference does not: close, not equal.
double worst(const std::vector<float>& a, const std::vector<float>& b) {
  double w = 0;
  REQUIRE(a.size() == b.size());
  for (size_t i = 0; i < a.size(); ++i) w = std::max(w, std::fabs(static_cast<double>(a[i]) - b[i]));
  return w;
}

}  // namespace

TEST(assembly_matches_the_reference) {
  for (const bool tied : {false, true})
    for (const int D : {64, 128}) {
      SmallSizes z;
      z.D = D;
      z.tied = tied;
      SmallFolder f(z);
      Rig r(f.path, f.create());
      CHECK_EQ(r.core->shape().embed_rows, 320);
      CHECK_EQ(r.core->shape().sample_rows, 300);
      const auto ids = prompt(40, 1);
      const std::vector<float> want = f.reference(ids);
      const std::vector<float> one = logits_of(r, ids, z.V, false);
      const double spread = worst(one, want);
      CHECK_LT(spread, 0.6);
      double size = 0;
      for (float x : want) size = std::max(size, std::fabs(static_cast<double>(x)));
      CHECK_GT(size, 10 * spread);  // the comparison means something
      // chunked, and one id at a time, with and without graphs: the same numbers
      CHECK(logits_of(r, ids, z.V, false, 17) == one);
      CHECK(logits_of(r, ids, z.V, true) == one);
      lm::CoreOptions co;
      co.prefill_chunk = 7;
      co.graphs = false;
      Rig eager(f.path, f.create(), co);
      CHECK(logits_of(eager, ids, z.V, false) == one);
      CHECK(logits_of(eager, ids, z.V, true) == one);
      CHECK_EQ(r.dev->violations(), 0u);
      CHECK_EQ(eager.dev->violations(), 0u);
    }
}

// A wrong model must be far away: what the closeness above can tell apart.
TEST(assembly_sees_a_wrong_matrix) {
  SmallFolder a(SmallSizes(), 1), b(SmallSizes(), 2);
  Rig r(a.path, a.create());
  const auto ids = prompt(20, 3);
  CHECK_GT(worst(logits_of(r, ids, 320, false), b.reference(ids)), 5.0);
}

TEST(assembly_launches_of_a_step) {
  SmallFolder f;
  const auto ids = prompt(25, 2);
  std::vector<float> first;
  for (const bool stack : {true, false}) {
    Rig r(f.path, f.create(), lm::CoreOptions(), true, size_t{1} << 30, stack);
    auto nodes = r.core->decode_graph_nodes(1, 10);
    REQUIRE_OK(nodes.status());
    // 7 a layer, 9 without one matrix for q, k and v. Outside: embed, head norm, head, sample, step end (the real sampler
    // is two launches).
    CHECK_EQ(*nodes, static_cast<size_t>(3 * (stack ? 7 : 9) + 5));
    const auto got = logits_of(r, ids, 320, true);
    if (stack) first = got;
    CHECK(got == first);
  }
}

// The attention blocks behind the interface: prompts and decode steps, the reference's numbers, and the arguments that the
// compiled copies of the two shapes need.
TEST(assembly_with_the_attention_blocks) {
  auto blocks_attention = []() -> Result<std::unique_ptr<lm::Attention>> { return std::unique_ptr<lm::Attention>(new lm::BlockAttention()); };
  Quiet q;
  SmallSizes z;
  z.H = 2;
  z.G = 1;
  z.d = 128;
  SmallFolder f(z);
  Rig r(f.path, f.create(), lm::CoreOptions(), true, size_t{1} << 30, true, blocks_attention);
  CHECK_GT(r.core->options().prefill_chunk, 1);
  const int before_prefills = test_lm::host_dense_log().prefill_calls;
  const auto ids = prompt(25, 6);
  const auto want = f.reference(ids);
  const auto one = logits_of(r, ids, z.V, false);
  CHECK_LT(worst(one, want), 0.6);
  CHECK_EQ(test_lm::host_dense_log().prefill_calls - before_prefills, 3);  // one chunk, three layers
  CHECK(logits_of(r, ids, z.V, false, 9) == one);
  CHECK(logits_of(r, ids, z.V, true) == one);
  Rig plain(f.path, f.create());  // the test's own attention
  CHECK_LT(worst(logits_of(plain, ids, z.V, false), one), 0.5);
  CHECK_EQ(r.dev->violations(), 0u);
  // the two shapes
  for (const int H : {32, 16}) {
    auto dev = backend::host::create_host_device();  // outlives the block's memory
    lm::BlockAttention a;
    auto s = std::move(dev->create_stream()).value();
    lm::AttentionSpec sp;
    sp.heads = H;
    sp.kv_heads = 8;
    sp.head_dim = sp.rope_dims = 128;
    sp.norm_eps = 1e-6;
    sp.rope_theta = 1e6;
    sp.score_scale = static_cast<float>(1.0 / std::sqrt(128.0));
    lm::Limits l;
    l.max_rows = 2;
    l.max_tokens = 4;
    l.max_context = 64;
    const auto kv = lm::kv_layout(lm::KvType::kFp16, 1, 8, 128).value();
    REQUIRE_OK(a.allocate(*dev, *s, sp, kv, l));
    lm::AttentionArgs t;
    int32_t ints[64] = {};
    uint32_t err[2] = {};
    t.step.rows = t.step.tokens = 1;
    t.step.kv_len = 64;
    t.step.row_ntok = t.step.tok_row = t.step.row_seq = t.step.row_npast = t.step.row_tok0 = t.step.tok_pos = ints;
    t.seqs.cap = ints;  // 0: nothing is written
    t.seqs.error = err;
    t.seqs.max_seqs = 2;
    t.kv.pool = ints;
    t.kv.table = ints;
    t.kv.layers = 1;
    t.kv.heads = 8;
    t.kv.head_dim = 128;
    t.kv.block_tokens = 16;
    t.kv.block_bytes = kv.block_bytes;
    std::vector<uint16_t> qkv(static_cast<size_t>(sp.qkv_width())), out(static_cast<size_t>(sp.out_width())), gain(128, 0x3f80);
    t.qkv = qkv.data();
    t.qkv_ld = sp.qkv_width();
    t.out = out.data();
    t.out_ld = sp.out_width();
    t.q_gain = t.k_gain = gain.data();
    const int before = test_lm::host_dense_log().exact_copies;
    CHECK_OK(a.run(*s, t));
    CHECK_EQ(test_lm::host_dense_log().exact_copies - before, 1);
    t.step.decode = false;
    CHECK_OK(a.run(*s, t));
    CHECK_EQ(test_lm::host_dense_log().exact_copies - before, 2);  // prefill's copy too
    t.step.tokens = 5;
    CHECK(a.run(*s, t).code() == StatusCode::kInvalidArgument);  // more than it was made for
    CHECK_OK(s->synchronize());
    sp.rope_half = false;
    lm::BlockAttention b;
    CHECK(b.allocate(*dev, *s, sp, kv, l).code() == StatusCode::kUnimplemented);
  }
}

TEST(assembly_stacks_qkv_where_there_is_no_gap) {
  SmallFolder f;
  Quiet q;
  auto m = family::open_model(f.path, f.create());
  REQUIRE_OK(m.status());
  auto r = family::qwen3_dense((*m)->model, f.create());
  REQUIRE_OK(r.status());
  auto v = family::qwen3_model(*r, (*m)->model.plan, reinterpret_cast<const uint8_t*>(0x10000), family::Qwen3BlockOptions());
  REQUIRE_OK(v.status());
  CHECK_EQ(v->layers.size(), 3u);
  CHECK_EQ(v->head_rows, 300);
  for (const auto& l : v->layers) {
    CHECK_EQ(l.qkv.n, l.q.n + l.k.n + l.v.n);
    CHECK(l.qkv.data == l.q.data);
    CHECK(static_cast<const uint8_t*>(l.k.data) == static_cast<const uint8_t*>(l.q.data) + l.q.bytes());
  }
  // a gap: three matrices
  weights::TensorPlan plan = (*m)->model.plan;
  for (auto& i : plan.items)
    if (i.role == weights::TensorRole::kVProj && i.layer == 1) i.offset += 256;
  auto w = family::qwen3_model(*r, plan, reinterpret_cast<const uint8_t*>(0x10000), family::Qwen3BlockOptions());
  REQUIRE_OK(w.status());
  CHECK_EQ(w->layers[1].qkv.n, 0);
  CHECK_GT(w->layers[0].qkv.n, 0);
}

TEST(assembly_refusals) {
  Quiet q;
  SmallFolder f;
  auto dev = backend::host::create_host_device();
  auto make = [&](family::Qwen3BlockOptions b, family::CreateOptions o, backend::host::HostDevice& d) {
    return family::create({family::qwen3_dense_family(family::qwen3_blocks(b))}, d, f.path, o).status();
  };
  family::Qwen3BlockOptions b;
  CHECK(make(b, f.create(), *dev).message().find("no attention kernels") != std::string::npos);
  CHECK_EQ(dev->allocations().size(), 0u);  // refused before anything is loaded
  b.attention = test_lm::host_attention();
  b.upload.piece_bytes = 64;  // less than a row
  CHECK(make(b, f.create(), *dev).code() == StatusCode::kResourceExhausted);
  CHECK_EQ(dev->live_buffers(), 0u);
  b.upload = lm::UploadOptions();
  backend::host::HostOptions tiny;
  tiny.total_memory = 1000;
  auto small = backend::host::create_host_device(tiny);
  const Status s = make(b, f.create(), *small);
  CHECK(s.code() == StatusCode::kResourceExhausted);
  CHECK(s.message().find("weights are") != std::string::npos);
  CHECK_EQ(small->allocations().size(), 0u);
  // the attention's own refusal comes from the core's creation
  test_lm::HostAttentionOptions no;
  no.refuse = true;
  b.attention = test_lm::host_attention(no);
  auto m = family::create({family::qwen3_dense_family(family::qwen3_blocks(b))}, *dev, f.path, f.create());
  REQUIRE_OK(m.status());
  CHECK(lm::StepCore::create(*dev, std::move(m).value(), lm::CoreOptions()).status().message().find("planned refusal") != std::string::npos);
  CHECK_EQ(dev->live_buffers(), 0u);
  CHECK_EQ(dev->violations(), 0u);
}

TEST(dense_forward_refuses_wrong_shapes) {
  SmallFolder f;
  Quiet q;
  auto m = family::open_model(f.path, f.create());
  REQUIRE_OK(m.status());
  auto r = family::qwen3_dense((*m)->model, f.create());
  const auto* base = reinterpret_cast<const uint8_t*>(0x10000);
  auto make = [&](const std::function<void(lm::DenseModel&)>& change) {
    lm::DenseModel d = std::move(family::qwen3_model(*r, (*m)->model.plan, base, all_rows())).value();
    change(d);
    auto a = test_lm::host_attention()();
    return lm::DenseForward::create(std::move(d), backend::Buffer(), std::move(a).value()).status();
  };
  CHECK_OK(make([](lm::DenseModel&) {}));
  CHECK(make([](lm::DenseModel& d) { d.layers[1].o.n += 1; }).message().find("layer 1 o") != std::string::npos);
  CHECK(make([](lm::DenseModel& d) { d.layers[2].gate.k = 128; }).message().find("layer 2 gate") != std::string::npos);
  CHECK(make([](lm::DenseModel& d) { d.layers[0].down.format = blocks::MatrixFormat::kNVFP4; }).message().find("layer 0 down") != std::string::npos);
  CHECK(!make([](lm::DenseModel& d) { d.layers[0].q_norm = nullptr; }).is_ok());
  CHECK(!make([](lm::DenseModel& d) { d.head_rows = d.embed_rows + 1; }).is_ok());
  CHECK(!make([](lm::DenseModel& d) { d.state.kv.layers = 2; }).is_ok());
  CHECK(!make([](lm::DenseModel& d) { d.state.fixed.bytes_per_seq = 16; }).is_ok());
  CHECK(!make([](lm::DenseModel& d) { d.attention.kv_heads = 3; }).is_ok());
  CHECK(!make([](lm::DenseModel& d) { d.embedding = nullptr; }).is_ok());
  lm::DenseModel d = std::move(family::qwen3_model(*r, (*m)->model.plan, base, all_rows())).value();
  CHECK(!lm::DenseForward::create(std::move(d), backend::Buffer(), nullptr).is_ok());
}

// A launcher that fails, in prefill or in a capture: an error that names the place, and the sequence is dropped.
TEST(assembly_launch_failures) {
  SmallFolder f;
  for (const char* name : {"embed", "rmsnorm", "linear", "attention", "swiglu"}) {
    Rig r(f.path, f.create());
    const auto ids = prompt(10, 4);
    const int s = *r.core->add_sequence(32);
    lm::StepTokens t;
    CHECK_OK(r.core->prefill(s, ids.data(), 10, false, &t));
    test_lm::host_dense_log().fail = name;
    const Status d = r.core->decode({s}, {}, &t);
    const int s2 = *r.core->add_sequence(32);
    const Status p = r.core->prefill(s2, ids.data(), 10, false, &t);
    test_lm::host_dense_log().fail = "";
    CHECK(d.message().find("planned fault") != std::string::npos);
    CHECK(p.message().find("planned fault") != std::string::npos);
    if (std::string(name) == "attention") CHECK(p.message().find("layer 0") != std::string::npos);
    CHECK(!r.core->decode({s}, {}, &t).is_ok());
    CHECK_OK(r.core->remove_sequence(s));
    CHECK_OK(r.core->remove_sequence(s2));
    const int s3 = *r.core->add_sequence(32);
    CHECK_OK(r.core->prefill(s3, ids.data(), 10, false, &t));
    CHECK_OK(r.core->decode({s3}, {}, &t));
    CHECK_EQ(r.dev->violations(), 0u);
  }
}

// Every allocation, copy and wait of loading may fail; nothing stays.
TEST(assembly_load_failures) {
  Quiet q;
  SmallFolder f;
  for (Op op : {Op::kAlloc, Op::kCopyToDeviceAsync, Op::kSynchronize, Op::kExec, Op::kFillAsync}) {
    for (uint64_t nth = 1; nth < 400; nth += nth < 30 ? 1 : 37) {
      auto dev = backend::host::create_host_device(test_lm::host_options());
      dev->fail(op, nth);
      family::Qwen3BlockOptions b;
      b.attention = test_lm::host_attention();
      b.upload.piece_bytes = 4096;
      bool ok = false;
      {
        auto m = family::create({family::qwen3_dense_family(family::qwen3_blocks(b))}, *dev, f.path, f.create());
        if (m.is_ok()) {
          lm::CoreOptions co;
          co.kv_gb = 0.01;
          ok = lm::StepCore::create(*dev, std::move(m).value(), co).is_ok();
        }
      }
      CHECK_EQ(dev->live_buffers(), 0u);
      if (op != Op::kSynchronize) CHECK_EQ(dev->violations(), 0u);
      if (ok) break;
    }
  }
}

TEST(assembly_unload_and_reload) {
  SmallFolder f;
  Quiet q;
  auto dev = backend::host::create_host_device(test_lm::host_options());
  std::vector<int32_t> first;
  for (int round = 0; round < 3; ++round) {
    family::Qwen3BlockOptions b;
    b.attention = test_lm::host_attention();
    auto m = family::create({family::qwen3_dense_family(family::qwen3_blocks(b))}, *dev, f.path, f.create());
    REQUIRE_OK(m.status());
    lm::CoreOptions co;
    co.kv_gb = 0.01;
    auto core = std::move(lm::StepCore::create(*dev, std::move(m).value(), co)).value();
    const int s = *core->add_sequence(64);
    const auto ids = prompt(12, 5);
    lm::StepTokens t;
    CHECK_OK(core->prefill(s, ids.data(), 12, false, &t));
    std::vector<int32_t> got = t.ids;
    for (int i = 0; i < 12; ++i) {
      CHECK_OK(core->decode({s}, {}, &t));
      CHECK_EQ(t.errors[0], 0u);
      got.push_back(t.ids[0]);
    }
    if (round == 0) first = got;
    CHECK(got == first);
    core.reset();
    CHECK_EQ(dev->live_buffers(), 0u);
  }
  CHECK_EQ(dev->violations(), 0u);
}

// The host holds no more pinned memory than the pool and the core's own small staging; the device what was computed.
TEST(assembly_memory_ceiling) {
  SmallFolder f;
  Rig r(f.path, f.create());
  size_t pinned_largest = 0, device = 0;
  for (const auto& a : r.dev->allocations()) {
    if (a.kind == backend::MemoryKind::kHostPinned)
      pinned_largest = std::max(pinned_largest, a.bytes);
    else
      device += a.bytes;
  }
  CHECK_LE(pinned_largest, 65536u);
  const auto& fw = static_cast<const lm::DenseForward&>(*r.core->model().forward);
  lm::Limits l;
  l.max_seqs = 4;
  l.max_rows = 16;
  l.max_tokens = r.core->options().prefill_chunk;
  l.max_context = 256;
  CHECK_GT(device, fw.scratch_bytes(l));
}

// Through the engine: the block sampler, graphs, batching, and the same ids as a sampled-rows head.
TEST(assembly_engine_generates) {
  Quiet q;
  SmallFolder f;
  auto dev = backend::host::create_host_device(test_lm::host_options());
  family::Qwen3BlockOptions b;
  b.attention = test_lm::host_attention();
  auto m = family::create({family::qwen3_dense_family(family::qwen3_blocks(b))}, *dev, f.path, f.create());
  REQUIRE_OK(m.status());
  lm::LmEngineOptions o;
  o.core.kv_gb = 0.02;
  o.core.max_seqs = 4;
  o.scheduler.info.end_of_turn = 299;
  o.scheduler.info.reply.end_of_turn = {299};
  auto e = lm::create_lm_engine(*dev, std::move(m).value(), o);
  REQUIRE_OK(e.status());
  CHECK_EQ((*e)->model_info().vocab_size, 300);
  CHECK_EQ((*e)->model_info().max_context, 256);
  std::vector<engine::RequestHandle> hs;
  for (int i = 0; i < 4; ++i) {
    engine::Request rq;
    rq.prompt = prompt(10 + 3 * (i % 2), i % 2);
    rq.sampling.temperature = 0;
    rq.sampling.max_tokens = 12;
    rq.sampling.ignore_eos = true;
    hs.push_back(*(*e)->submit(rq));
  }
  std::vector<std::vector<int32_t>> got(4);
  for (int i = 0; i < 4; ++i) {
    engine::Event ev;
    while (hs[static_cast<size_t>(i)].events->pop(&ev, 60000) && !ev.terminal()) got[static_cast<size_t>(i)].push_back(ev.token);
    CHECK(ev.type == engine::Event::Type::kFinished);
    CHECK_EQ(got[static_cast<size_t>(i)].size(), 12u);
    for (int32_t id : got[static_cast<size_t>(i)]) CHECK(id >= 0 && id < 300);  // never a row without a token
  }
  CHECK(got[0] == got[2]);
  CHECK(got[1] == got[3]);
  // greedy is the argmax of the reference, as long as it is not close
  const auto ref = f.reference(prompt(10, 0));
  const float* last = ref.data() + 9 * 320;
  CHECK_EQ(got[0][0], static_cast<int32_t>(std::max_element(last, last + 300) - last));
  (*e)->shutdown();
  CHECK_EQ(dev->violations(), 0u);
}
