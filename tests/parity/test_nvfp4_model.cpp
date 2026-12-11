// Qwen3 with NVFP4 projections (weights only), assembled on the host backend: the loader's bytes, the model against the BF16 model of the
// same values, the launches, .2sw, refusals.
#include <cmath>
#include <cstring>
#include <set>

#include "parity/small_model.h"
#include "weights/pack.h"

using namespace ts;
using namespace ts::test_parity;
using backend::host::Op;
using Projections = SmallSizes::Projections;

namespace {

SmallSizes sizes(Projections p, bool s_power2 = true, bool tied = false) {
  SmallSizes z;
  z.projections = p;
  z.s_power2 = s_power2;
  z.tied = tied;
  return z;
}

// Logits of every position; cut > 0: two chunks; decode: one id at a time.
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
  const int n = static_cast<int>(ids.size()), head = decode ? 1 : cut ? cut : n;
  CHECK_OK(r.core->score_prompt(s, ids.data(), head, range(0, head), take));
  if (!decode && head < n) CHECK_OK(r.core->score_prompt(s, ids.data() + head, n - head, range(head, n), take));
  for (int p = 1; decode && p < n; ++p) CHECK_OK(r.core->score_decode({s}, {ids[static_cast<size_t>(p)]}, take));
  CHECK_OK(r.core->remove_sequence(s));
  return out;
}

double worst(const std::vector<float>& a, const std::vector<float>& b) {
  double w = 0;
  REQUIRE(a.size() == b.size());
  for (size_t i = 0; i < a.size(); ++i) w = std::max(w, std::isfinite(a[i]) ? std::fabs(static_cast<double>(a[i]) - b[i]) : 1e9);
  return w;
}

bool has(const Status& s, const std::string& part) { return !s.is_ok() && s.message().find(part) != std::string::npos; }

Status create_status(const std::string& path, const family::CreateOptions& o, backend::host::HostDevice& dev, lm::UploadOptions up = lm::UploadOptions()) {
  family::Qwen3BlockOptions b;
  b.attention = test_lm::host_attention();
  b.upload = up;
  return family::create({family::qwen3_dense_family(family::qwen3_blocks(b))}, dev, path, o).status();
}

}  // namespace

// Every product of the codes and scales is exact in BF16, so the BF16 twin has the same weights and must give the same bits.
TEST(nvfp4_model_is_its_exact_twin) {
  const auto ids = prompt(40, 1);
  for (const bool tied : {false, true})
    for (const Projections layout : {Projections::kNvfp4, Projections::kNvfp4Ct}) {
    SmallFolder a(sizes(layout, true, tied)), b(sizes(Projections::kTwin, true, tied));
    Rig r(a.path, a.create()), twin(b.path, b.create());
    const auto want = logits_of(twin, ids, 320, false);
    double size = 0;
    for (float x : want) size = std::max(size, std::fabs(static_cast<double>(x)));
    CHECK(std::isfinite(size) && size > 0.5);
    CHECK(logits_of(r, ids, 320, false) == want);
    CHECK(logits_of(r, ids, 320, false, 17) == want);
    CHECK(logits_of(r, ids, 320, true) == want);
    lm::CoreOptions co;
    co.prefill_chunk = 7;
    co.graphs = false;
    Rig eager(a.path, a.create(), co), plain(a.path, a.create(), lm::CoreOptions(), true, size_t{1} << 30, false);  // q, k and v apart
    CHECK(logits_of(eager, ids, 320, true) == want);
    CHECK(logits_of(plain, ids, 320, false) == want);
    CHECK_EQ(r.dev->violations(), 0u);
  }
}

// S of every matrix is its own and no power of two: each matrix has the S of its own tensor, against the CPU reference of the BF16
// rounded values.
TEST(nvfp4_model_matches_the_reference) {
  SmallFolder a(sizes(Projections::kNvfp4, false)), b(sizes(Projections::kTwin, false));
  Rig r(a.path, a.create());
  const auto ids = prompt(40, 2);
  const auto want = b.reference(ids);
  double size = 0;
  for (float x : want) size = std::max(size, std::fabs(static_cast<double>(x)));
  const double off = worst(logits_of(r, ids, 320, false), want);
  std::printf("worst %.3f of logits up to %.1f\n", off, size);
  CHECK_LT(off, 0.1 * size);
  SmallFolder other(sizes(Projections::kTwin, false), 2);  // other embedding, norms and head: the comparison means something
  CHECK_GT(worst(logits_of(r, ids, 320, false), other.reference(ids)), 0.3 * size);
}

// The two layouts of one model, with scales that are not powers of two: what is stored is G, and S = FP32(1 / G).
TEST(nvfp4_model_compressed_tensors) {
  SmallFolder a(sizes(Projections::kNvfp4Ct, false)), b(sizes(Projections::kTwin, false));
  auto m = family::open_model(a.path, a.create());
  REQUIRE_OK(m);
  auto r = family::qwen3_dense((*m)->model, a.create());
  REQUIRE_OK(r);
  auto plan = family::qwen3_device_plan(*r, (*m)->model.plan);
  REQUIRE_OK(plan);
  for (const auto& i : plan->items) CHECK(i.part == weights::TensorPart::kValues || i.part == weights::TensorPart::kScales);
  auto d = family::qwen3_model(*r, *plan, reinterpret_cast<const uint8_t*>(0x10000), family::Qwen3BlockOptions());
  REQUIRE_OK(d);
  const weights::PlanMatrix* up = (*m)->model.plan.matrix(weights::TensorRole::kUpProj, 2);
  float g;
  std::memcpy(&g, up->format.global_scale->data, 4);
  CHECK_EQ(d->layers[2].up.segments[0].scale, 1.0f / g);
  CHECK(d->layers[2].qkv.num_segments == 3);
  REQUIRE(r->spec.notes.size() >= 1u);
  CHECK(r->spec.notes.back().find("compressed-tensors") != std::string::npos);
  Rig rig(a.path, a.create());
  const auto ids = prompt(40, 2);
  const auto want = b.reference(ids);
  double size = 0;
  for (float x : want) size = std::max(size, std::fabs(static_cast<double>(x)));
  CHECK_LT(worst(logits_of(rig, ids, 320, false), want), 0.1 * size);
}

TEST(nvfp4_model_launches) {
  SmallFolder f(sizes(Projections::kNvfp4));
  for (const bool stack : {true, false}) {
    Rig r(f.path, f.create(), lm::CoreOptions(), true, size_t{1} << 30, stack);
    auto nodes = r.core->decode_graph_nodes(1, 10);
    REQUIRE_OK(nodes);
    CHECK_EQ(*nodes, static_cast<size_t>(3 * (stack ? 7 : 9) + 5));  // as the BF16 model
  }
}

// What lies on the device: the kernels' permutation of the stored codes and scales, the norms as stored, no unused scale.
TEST(nvfp4_model_device_bytes) {
  SmallFolder f(sizes(Projections::kNvfp4, false));
  auto m = family::open_model(f.path, f.create());
  REQUIRE_OK(m);
  auto r = family::qwen3_dense((*m)->model, f.create());
  REQUIRE_OK(r);
  const weights::TensorPlan& stored = (*m)->model.plan;
  auto plan = family::qwen3_device_plan(*r, stored);
  REQUIRE_OK(plan);
  uint64_t end = 0;
  for (const auto& i : plan->items) {
    CHECK(i.part == weights::TensorPart::kValues || i.part == weights::TensorPart::kScales);
    CHECK_EQ(i.offset % 256, 0u);
    CHECK(i.offset >= end);
    end = i.offset + i.nbytes;
  }
  CHECK(plan->total_bytes < stored.total_bytes);
  size_t values = 0;
  for (const auto& i : stored.items) values += i.part == weights::TensorPart::kValues || i.part == weights::TensorPart::kScales;
  CHECK_EQ(plan->items.size(), values);
  std::vector<uint8_t> first;
  for (size_t piece : {size_t{2048}, size_t{5000}, size_t{1} << 20})
    for (int pieces : {1, 3}) {
      auto dev = backend::host::create_host_device(test_lm::host_options());
      auto s = std::move(dev->create_stream()).value();
      backend::Buffer image;
      lm::UploadOptions o;
      o.piece_bytes = piece;
      o.pieces = pieces;
      o.layout = family::qwen3_layout(*r);
      lm::UploadStats st;
      REQUIRE_OK(lm::upload_plan(*plan, *dev, *s, &image, o, &st));
      CHECK_EQ(st.pinned_bytes, piece * static_cast<size_t>(pieces));
      size_t pinned = 0;
      for (const auto& a : dev->allocations()) pinned += a.kind == backend::MemoryKind::kHostPinned ? a.bytes : 0;
      CHECK_EQ(pinned, st.pinned_bytes);
      CHECK_EQ(dev->live_buffers(), 1u);
      CHECK_EQ(dev->violations(), 0u);
      for (const auto& i : plan->items) {
        std::vector<uint8_t> want(static_cast<size_t>(i.nbytes));
        const bool nvfp4 = i.src->dtype == weights::StDType::kU8 || i.src->dtype == weights::StDType::kF8E4M3;
        if (i.src->dtype == weights::StDType::kU8)
          blocks::nvfp4::pack_codes(i.src->data, static_cast<int>(i.row_bytes * 2), 0, static_cast<int>(i.rows), want.data());
        else if (i.src->dtype == weights::StDType::kF8E4M3)
          blocks::nvfp4::pack_scales(i.src->data, static_cast<int>(i.row_bytes * 16), 0, static_cast<int>(i.rows), want.data());
        else
          std::memcpy(want.data(), i.src->data, want.size());
        CHECK(std::memcmp(image.as<uint8_t>() + i.offset, want.data(), want.size()) == 0);
        if (nvfp4 && i.row_bytes > 16) CHECK(std::memcmp(want.data(), i.src->data, want.size()) != 0);
      }
    }
  // a band of 16 rows must fit a piece
  auto dev = backend::host::create_host_device(test_lm::host_options());
  auto s = std::move(dev->create_stream()).value();
  backend::Buffer image;
  lm::UploadOptions o;
  o.piece_bytes = 960;
  o.layout = family::qwen3_layout(*r);
  CHECK(has(lm::upload_plan(*plan, *dev, *s, &image, o), "groups of 16"));
  CHECK(!image.valid());
  CHECK_EQ(dev->live_buffers(), 0u);
}

// The segments of the stacked matrix, and where each matrix lies.
TEST(nvfp4_model_descriptions) {
  SmallFolder f(sizes(Projections::kNvfp4, false));
  auto m = family::open_model(f.path, f.create());
  REQUIRE_OK(m);
  auto r = family::qwen3_dense((*m)->model, f.create());
  REQUIRE_OK(r);
  auto plan = family::qwen3_device_plan(*r, (*m)->model.plan);
  REQUIRE_OK(plan);
  auto d = family::qwen3_model(*r, *plan, reinterpret_cast<const uint8_t*>(0x10000), family::Qwen3BlockOptions());
  REQUIRE_OK(d);
  std::set<float> scales;
  for (size_t l = 0; l < 3; ++l) {
    const lm::DenseLayer& x = d->layers[l];
    REQUIRE(x.qkv.num_segments == 3);
    CHECK_EQ(x.qkv.n, 128 + 64 + 64);
    CHECK(x.qkv.data == x.q.data && x.qkv.scales == x.q.scales);
    CHECK_EQ(x.qkv.segments[1].row_begin, 128);
    CHECK_EQ(x.qkv.segments[2].row_begin, 192);
    CHECK_EQ(x.qkv.segments[2].row_end, 256);
    CHECK_EQ(x.qkv.segments[0].scale, x.q.segments[0].scale);
    CHECK_EQ(x.qkv.segments[1].scale, x.k.segments[0].scale);
    CHECK_EQ(x.qkv.segments[2].scale, x.v.segments[0].scale);
    for (const blocks::MatrixDesc* w : {&x.qkv, &x.q, &x.k, &x.v, &x.o, &x.gate, &x.up, &x.down}) {
      CHECK(w->format == blocks::MatrixFormat::kNVFP4);
      CHECK_OK(blocks::check_matrix(*w, "w"));
      scales.insert(w->segments[0].scale);
    }
  }
  CHECK_EQ(scales.size(), 21u);  // every matrix its own
  CHECK(d->head.format == blocks::MatrixFormat::kBF16);
  // A BF16 model: qwen3_device_plan keeps every tensor without repacking, grouped in device order.
  SmallFolder b;
  auto m2 = family::open_model(b.path, b.create());
  REQUIRE_OK(m2);
  auto r2 = family::qwen3_dense((*m2)->model, b.create());
  REQUIRE_OK(r2);
  auto same = family::qwen3_device_plan(*r2, (*m2)->model.plan);
  REQUIRE_OK(same);
  CHECK_EQ(same->items.size(), (*m2)->model.plan.items.size());
  for (size_t i = 0; i < same->items.size(); ++i) {
    const weights::PlanItem* orig = (*m2)->model.plan.find(same->items[i].role, same->items[i].layer, same->items[i].part);
    REQUIRE(orig != nullptr);
    CHECK(same->items[i].src == orig->src);
    CHECK_EQ(same->items[i].nbytes, orig->nbytes);
    CHECK(family::qwen3_layout(*r2)(same->items[i]).rows == 0);
  }
}

// Packed into one file, verified, and the same model.
TEST(nvfp4_model_2sw) {
  for (const Projections layout : {Projections::kNvfp4, Projections::kNvfp4Ct}) {
  SmallFolder a(sizes(layout, false));
  Dir out;
  const std::string file = out.path + "/m.2sw";
  {
    weights::HfFolder h;
    REQUIRE(h.open(a.path).is_ok());
    weights::DetectOptions o;
    o.allow_untested = true;
    auto m = weights::detect_hf_model(h, o);
    REQUIRE_OK(m);
    auto r = weights::pack_model(h, *m, file, weights::PackOptions());
    REQUIRE_OK(r);
    CHECK_EQ(r->tensors, m->plan.items.size());  // the unused scales too: nothing is lost
  }
  Rig folder(a.path, a.create()), packed(file, a.create());
  const auto ids = prompt(25, 4);
  CHECK(logits_of(folder, ids, 320, false) == logits_of(packed, ids, 320, false));
  weights::Sw2File f;
  REQUIRE(f.open(file).is_ok());
  CHECK_OK(f.verify());
  auto m = family::open_model(file, a.create());
  REQUIRE_OK(m);
  CHECK((*m)->model.quant.layout == (layout == Projections::kNvfp4 ? weights::Nvfp4Layout::kModelOpt : weights::Nvfp4Layout::kCompressedTensors));
  }
}

TEST(nvfp4_model_refusals) {
  Quiet q;
  auto dev = backend::host::create_host_device(test_lm::host_options());
  SmallFolder good(sizes(Projections::kNvfp4));
  CHECK_OK(create_status(good.path, good.create(), *dev));
  {  // a NaN scale: found while loading, named, and nothing stays
    SmallSizes z = sizes(Projections::kNvfp4);
    z.bad_scale = true;
    SmallFolder f(z);
    const Status s = create_status(f.path, f.create(), *dev);
    CHECK(has(s, "weight_scale") && has(s, "not finite"));
    CHECK_EQ(dev->live_buffers(), 0u);
  }
  {  // no quantization config
    SmallFolder f(sizes(Projections::kNvfp4));
    f.write("hf_quant_config.json", "{\"producer\":{\"name\":\"modelopt\",\"version\":\"0\"},\"quantization\":{\"quant_algo\":\"FP8\",\"exclude_modules\":[\"lm_head\"]}}");
    const Status s = create_status(f.path, f.create(), *dev);
    CHECK(has(s, "quant_algo"));
  }
  {  // a config that excludes a matrix that is NVFP4
    SmallFolder f(sizes(Projections::kNvfp4));
    f.write("hf_quant_config.json",
            "{\"producer\":{\"name\":\"modelopt\",\"version\":\"0\"},\"quantization\":{\"quant_algo\":\"NVFP4\",\"kv_cache_quant_algo\":\"FP8\",\"exclude_modules\":[\"lm_head\",\"model.layers.1.mlp.up_proj\"]}}");
    const Status s = create_status(f.path, f.create(), *dev);
    CHECK(has(s, "up_proj"));
  }
  {  // widths the kernels do not take
    SmallSizes z = sizes(Projections::kNvfp4);
    z.D = 96;
    SmallFolder f(z);
    CHECK(has(create_status(f.path, f.create(), *dev), "multiple of 64"));
  }
  // every allocation and copy that fails leaves nothing behind
  for (Op op : {Op::kAlloc, Op::kCopyToDeviceAsync})
    for (uint64_t nth : {uint64_t{1}, uint64_t{2}, uint64_t{5}, uint64_t{40}}) {
      dev->fail(op, nth);
      (void)create_status(good.path, good.create(), *dev);
      dev->fail(op, 1, 0);
      CHECK_EQ(dev->live_buffers(), 0u);
    }
  CHECK_EQ(dev->violations(), 0u);
}
