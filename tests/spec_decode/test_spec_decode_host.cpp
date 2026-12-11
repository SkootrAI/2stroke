// Host unit tests for spec_decode (DSpark Drafter and DFlash2Drafter config, tensor detection,
// parameter validation, error paths, and host candidate selection math).
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "backend/backend.h"
#include "core/test.h"
#include "kernels/dense/dense_format.h"
#include "spec_decode/dflash2.h"
#include "spec_decode/drafter.h"
#include "weights/model_source.h"

namespace {

using ts::Result;
using ts::Status;
using ts::StatusCode;
using ts::backend::Buffer;
using ts::backend::Device;
using ts::backend::DeviceInfo;
using ts::backend::Event;
using ts::backend::Graph;
using ts::backend::MemoryKind;
using ts::backend::Stream;
using ts::kernels::dense::DenseWeights;
using ts::kernels::dense::bf16_bits_to_float;
using ts::kernels::dense::float_to_bf16_bits;
using ts::spec::DFlash2Config;
using ts::spec::DFlash2Drafter;
using ts::spec::DraftArgs;
using ts::spec::Drafter;
using ts::spec::DrafterOptions;
using ts::weights::StDType;
using ts::weights::StTensor;
using ts::weights::TensorList;

// Minimal host-memory Device/Stream stub so spec_decode validation and lifecycle paths run on host
// with zero GPU dependency.
class StubStream final : public Stream {
 public:
  Status synchronize() override { return Status::ok(); }
  Status recycle() override { return Status::ok(); }
  bool idle() override { return true; }
  void* native_handle() const override { return nullptr; }
  Status make_current() override { return Status::ok(); }
  Status begin_capture() override { return ts::unimplemented("stub stream: capture unsupported"); }
  Result<std::unique_ptr<Graph>> end_capture() override {
    return ts::unimplemented("stub stream: capture unsupported");
  }
};

class StubDevice final : public Device {
 public:
  StubDevice() {
    info_.index = 0;
    info_.name = "stub_host";
    info_.arch = "host";
    info_.integrated = true;
    info_.total_memory = 1ULL << 30;
    info_.free_memory = 1ULL << 30;
  }

  const DeviceInfo& info() const override { return info_; }
  Status memory_usage(size_t* free_bytes, size_t* total_bytes) override {
    if (free_bytes) *free_bytes = info_.free_memory;
    if (total_bytes) *total_bytes = info_.total_memory;
    return Status::ok();
  }
  Result<Buffer> alloc(size_t bytes, MemoryKind kind) override {
    const size_t n = bytes == 0 ? 16u : bytes;
    void* p = std::calloc(1, n);
    if (!p) return ts::internal_error("stub alloc failed");
    return wrap_buffer(this, p, n, kind);
  }
  Status copy_to_device(Buffer& dst, size_t dst_offset, const void* src, size_t bytes) override {
    if (dst_offset + bytes > dst.size()) return ts::invalid_argument("stub copy_to_device out of bounds");
    if (bytes > 0) std::memcpy(dst.as<uint8_t>() + dst_offset, src, bytes);
    return Status::ok();
  }
  Status copy_to_host(void* dst, const Buffer& src, size_t src_offset, size_t bytes) override {
    if (src_offset + bytes > src.size()) return ts::invalid_argument("stub copy_to_host out of bounds");
    if (bytes > 0) std::memcpy(dst, src.as<const uint8_t>() + src_offset, bytes);
    return Status::ok();
  }
  Status copy_device(Buffer& dst, size_t dst_offset, const Buffer& src, size_t src_offset, size_t bytes) override {
    if (dst_offset + bytes > dst.size() || src_offset + bytes > src.size()) {
      return ts::invalid_argument("stub copy_device out of bounds");
    }
    if (bytes > 0) std::memmove(dst.as<uint8_t>() + dst_offset, src.as<const uint8_t>() + src_offset, bytes);
    return Status::ok();
  }
  Status copy_to_device_async(Buffer& dst, size_t dst_offset, const void* src, size_t bytes, Stream&) override {
    return copy_to_device(dst, dst_offset, src, bytes);
  }
  Status copy_to_host_async(void* dst, const Buffer& src, size_t src_offset, size_t bytes, Stream&) override {
    return copy_to_host(dst, src, src_offset, bytes);
  }
  Status copy_device_async(Buffer& dst, size_t dst_offset, const Buffer& src, size_t src_offset, size_t bytes,
                           Stream&) override {
    return copy_device(dst, dst_offset, src, src_offset, bytes);
  }
  Status fill_bytes_async(Buffer& dst, size_t offset, uint8_t value, size_t bytes, Stream&) override {
    if (offset + bytes > dst.size()) return ts::invalid_argument("stub fill_bytes_async out of bounds");
    if (bytes > 0) std::memset(dst.as<uint8_t>() + offset, value, bytes);
    return Status::ok();
  }
  Result<std::unique_ptr<Stream>> create_stream() override { return std::unique_ptr<Stream>(new StubStream()); }
  Result<std::unique_ptr<Event>> create_event(bool) override { return ts::unimplemented("stub event unsupported"); }
  Status synchronize() override { return Status::ok(); }
  Status make_current() override { return Status::ok(); }

 protected:
  void free_buffer(void* data, MemoryKind) override { std::free(data); }

 private:
  DeviceInfo info_;
};

// Owns synthetic tensor backing storage so StTensor::data pointers stay valid for the lifetime of the bundle.
struct SyntheticDFlash2Bundle {
  std::vector<std::vector<uint8_t>> storage;
  std::vector<StTensor> tensors;

  void add_bf16(const std::string& name, std::vector<int64_t> shape, float fill_val = 0.0f) {
    int64_t numel = 1;
    for (int64_t d : shape) numel *= d;
    std::vector<uint8_t> buf(static_cast<size_t>(numel) * sizeof(uint16_t));
    const uint16_t bits = float_to_bf16_bits(fill_val);
    for (int64_t i = 0; i < numel; ++i) {
      std::memcpy(buf.data() + static_cast<size_t>(i) * 2u, &bits, 2u);
    }
    storage.push_back(std::move(buf));
    StTensor t;
    t.name = name;
    t.dtype = StDType::kBF16;
    t.shape = std::move(shape);
    t.data = storage.back().data();
    t.nbytes = storage.back().size();
    tensors.push_back(std::move(t));
  }

  void add_f32(const std::string& name, std::vector<int64_t> shape, float fill_val = 1.0f) {
    int64_t numel = 1;
    for (int64_t d : shape) numel *= d;
    std::vector<uint8_t> buf(static_cast<size_t>(numel) * sizeof(float));
    for (int64_t i = 0; i < numel; ++i) {
      std::memcpy(buf.data() + static_cast<size_t>(i) * 4u, &fill_val, 4u);
    }
    storage.push_back(std::move(buf));
    StTensor t;
    t.name = name;
    t.dtype = StDType::kF32;
    t.shape = std::move(shape);
    t.data = storage.back().data();
    t.nbytes = storage.back().size();
    tensors.push_back(std::move(t));
  }

  Result<TensorList> build() const { return TensorList::make(tensors); }
};

DFlash2Config make_tiny_dflash2_config() {
  DFlash2Config cfg;
  cfg.hidden = 64;
  cfg.ffn = 128;
  cfg.n_layers = 1;
  cfg.n_heads = 4;
  cfg.n_kv_heads = 2;
  cfg.head_dim = 16;
  cfg.vocab = 32;
  cfg.block_size = 4;
  cfg.mask_token_id = 31;
  cfg.conv_taps = 2;
  cfg.conv_group_size = 16;
  cfg.selector_rank = 16;
  cfg.selector_top_k = 4;
  cfg.rms_eps = 1e-5f;
  cfg.rope_theta = 10000.0f;
  cfg.target_layer_ids = {0, 1, 2, 3, 4};
  cfg.max_ctx = 16;
  cfg.max_seqs = 2;
  return cfg;
}

SyntheticDFlash2Bundle make_tiny_dflash2_bundle(const DFlash2Config& cfg) {
  SyntheticDFlash2Bundle b;
  const int num_caps = static_cast<int>(cfg.target_layer_ids.size());
  const int cap_width = num_caps * cfg.hidden;
  const int q_dim = cfg.n_heads * cfg.head_dim;
  const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
  const int conv_groups = cfg.hidden / cfg.conv_group_size;
  const int conv_proj_dim = 2 * cfg.conv_taps * conv_groups;

  b.add_bf16("dflash2.fc.weight", {cfg.hidden, cap_width}, 0.01f);
  b.add_f32("dflash2.hidden_norm.weight", {cfg.hidden}, 1.0f);
  b.add_f32("dflash2.norm.weight", {cfg.hidden}, 1.0f);

  for (int l = 0; l < cfg.n_layers; ++l) {
    const std::string pfx = "dflash2.layers." + std::to_string(l);
    b.add_f32(pfx + ".input_layernorm.weight", {cfg.hidden}, 1.0f);
    b.add_f32(pfx + ".post_attention_layernorm.weight", {cfg.hidden}, 1.0f);
    b.add_f32(pfx + ".self_attn.q_norm.weight", {cfg.head_dim}, 1.0f);
    b.add_f32(pfx + ".self_attn.k_norm.weight", {cfg.head_dim}, 1.0f);
    b.add_bf16(pfx + ".self_attn.q_proj.weight", {q_dim, cfg.hidden}, 0.01f);
    b.add_bf16(pfx + ".self_attn.k_proj.weight", {kv_dim, cfg.hidden}, 0.01f);
    b.add_bf16(pfx + ".self_attn.v_proj.weight", {kv_dim, cfg.hidden}, 0.01f);
    b.add_bf16(pfx + ".self_attn.o_proj.weight", {cfg.hidden, q_dim}, 0.01f);
    b.add_bf16(pfx + ".mlp.gate_proj.weight", {cfg.ffn, cfg.hidden}, 0.01f);
    b.add_bf16(pfx + ".mlp.up_proj.weight", {cfg.ffn, cfg.hidden}, 0.01f);
    b.add_bf16(pfx + ".mlp.down_proj.weight", {cfg.hidden, cfg.ffn}, 0.01f);
    b.add_bf16(pfx + ".attention_conv.base_kernel", {2, cfg.conv_taps, cfg.hidden}, 0.01f);
    b.add_bf16(pfx + ".attention_conv.kernel_projection.weight", {conv_proj_dim, cfg.hidden}, 0.01f);
    b.add_bf16(pfx + ".mlp_conv.base_kernel", {2, cfg.conv_taps, cfg.hidden}, 0.01f);
    b.add_bf16(pfx + ".mlp_conv.kernel_projection.weight", {conv_proj_dim, cfg.hidden}, 0.01f);
  }
  b.add_bf16("dflash2.candidate_selector.hidden_projection.weight", {cfg.selector_rank, cfg.hidden}, 0.01f);
  b.add_bf16("dflash2.candidate_selector.predecessor_codebook", {cfg.vocab, cfg.selector_rank}, 0.01f);
  b.add_bf16("dflash2.candidate_selector.successor_codebook", {cfg.vocab, cfg.selector_rank}, 0.01f);
  return b;
}

}  // namespace

TEST(spec_decode_drafter_constants_and_options) {
  CHECK_EQ(ts::spec::kDHidden, 2304);
  CHECK_EQ(ts::spec::kDLayers, 3);
  CHECK_EQ(ts::spec::kDQ, ts::spec::kDHeads * ts::spec::kDHeadDim);
  CHECK_EQ(ts::spec::kDKv, ts::spec::kDKvHeads * ts::spec::kDHeadDim);
  CHECK_EQ(ts::spec::kDQkv, ts::spec::kDQ + 2 * ts::spec::kDKv);
  CHECK_EQ(ts::spec::kZ, 2 * ts::spec::kRank + 2 * ts::spec::kDHidden);
  CHECK_EQ(ts::spec::kMaxSlots, ts::spec::kMaxDraft + 1);
  CHECK_GE(ts::spec::kCtxRing, ts::spec::kCtxWindow);
  CHECK_EQ(ts::spec::kCtxRing & (ts::spec::kCtxRing - 1), 0);

  DrafterOptions opt;
  CHECK_EQ(opt.max_seqs, 16);
  CHECK_EQ(opt.max_context, 32768);
  CHECK_EQ(opt.max_rows, 16);
  CHECK_EQ(opt.max_tokens, 2048);
  CHECK(!opt.keep_all_cm);
  CHECK(!opt.g_zero);
  CHECK(!opt.causal_block);
  CHECK_EQ(opt.window, ts::spec::kCtxWindow);

  DraftArgs args;
  CHECK_EQ(args.k, 7);
  CHECK(args.anchor_ids == nullptr);
  CHECK(args.last_tok == nullptr);
  CHECK(args.forced == nullptr);
  CHECK(args.target == nullptr);
}

TEST(spec_decode_drafter_create_validation) {
  StubDevice dev;
  StubStream stream;
  ts::weights::WeightFile empty_file;
  ts::model::ModelWeights dummy_target{};

  {
    DrafterOptions opt;
    opt.max_seqs = 0;
    auto r = Drafter::create(dev, stream, empty_file, dummy_target, opt);
    CHECK(!r.is_ok());
    CHECK_EQ(static_cast<int>(r.status().code()), static_cast<int>(StatusCode::kInvalidArgument));
  }
  {
    DrafterOptions opt;
    opt.max_context = 15;
    auto r = Drafter::create(dev, stream, empty_file, dummy_target, opt);
    CHECK(!r.is_ok());
    CHECK_EQ(static_cast<int>(r.status().code()), static_cast<int>(StatusCode::kInvalidArgument));
  }
  {
    DrafterOptions opt;
    opt.max_rows = 0;
    auto r = Drafter::create(dev, stream, empty_file, dummy_target, opt);
    CHECK(!r.is_ok());
    CHECK_EQ(static_cast<int>(r.status().code()), static_cast<int>(StatusCode::kInvalidArgument));
  }
  {
    DrafterOptions opt;
    opt.max_rows = 65;
    auto r = Drafter::create(dev, stream, empty_file, dummy_target, opt);
    CHECK(!r.is_ok());
    CHECK_EQ(static_cast<int>(r.status().code()), static_cast<int>(StatusCode::kInvalidArgument));
  }
  {
    DrafterOptions opt;
    opt.max_tokens = 0;
    auto r = Drafter::create(dev, stream, empty_file, dummy_target, opt);
    CHECK(!r.is_ok());
    CHECK_EQ(static_cast<int>(r.status().code()), static_cast<int>(StatusCode::kInvalidArgument));
  }
  {
    DrafterOptions opt;
    opt.window = 0;
    auto r = Drafter::create(dev, stream, empty_file, dummy_target, opt);
    CHECK(!r.is_ok());
    CHECK_EQ(static_cast<int>(r.status().code()), static_cast<int>(StatusCode::kInvalidArgument));
  }
  {
    // Valid options, but empty WeightFile has model_id == 0 != kModelInkling2MiniDrafter.
    DrafterOptions opt;
    auto r = Drafter::create(dev, stream, empty_file, dummy_target, opt);
    CHECK(!r.is_ok());
    CHECK_EQ(static_cast<int>(r.status().code()), static_cast<int>(StatusCode::kInvalidArgument));
  }
}

TEST(spec_decode_dflash2_config_and_has_tensors) {
  DFlash2Config cfg;
  CHECK_EQ(cfg.hidden, 3072);
  CHECK_EQ(cfg.ffn, 10752);
  CHECK_EQ(cfg.n_layers, 5);
  CHECK_EQ(cfg.n_heads, 48);
  CHECK_EQ(cfg.n_kv_heads, 8);
  CHECK_EQ(cfg.head_dim, 128);
  CHECK_EQ(cfg.vocab, 166144);
  CHECK_EQ(cfg.block_size, 8);
  CHECK_EQ(cfg.conv_taps, 2);
  CHECK_EQ(cfg.conv_group_size, 16);
  CHECK_EQ(cfg.selector_rank, 256);
  CHECK_EQ(cfg.selector_top_k, 16);
  CHECK_EQ(cfg.target_layer_ids[0], 1);
  CHECK_EQ(cfg.target_layer_ids[4], 40);

  TensorList empty_tl;
  CHECK(!DFlash2Drafter::has_tensors(empty_tl));

  const std::vector<std::string> required_names = {
      "dflash2.fc.weight",
      "dflash2.hidden_norm.weight",
      "dflash2.norm.weight",
      "dflash2.layers.0.self_attn.q_proj.weight",
      "dflash2.candidate_selector.hidden_projection.weight",
      "dflash2.candidate_selector.predecessor_codebook",
      "dflash2.candidate_selector.successor_codebook",
  };
  uint16_t dummy_word = 0;
  auto make_list_skipping = [&](int skip_idx) -> TensorList {
    std::vector<StTensor> ts_vec;
    for (int i = 0; i < static_cast<int>(required_names.size()); ++i) {
      if (i == skip_idx) continue;
      StTensor t;
      t.name = required_names[static_cast<size_t>(i)];
      t.dtype = StDType::kBF16;
      t.shape = {1};
      t.data = reinterpret_cast<const uint8_t*>(&dummy_word);
      t.nbytes = sizeof(dummy_word);
      ts_vec.push_back(std::move(t));
    }
    auto res = TensorList::make(std::move(ts_vec));
    REQUIRE_OK(res);
    return std::move(res).value();
  };

  CHECK(DFlash2Drafter::has_tensors(make_list_skipping(-1)));
  for (int i = 0; i < static_cast<int>(required_names.size()); ++i) {
    CHECK(!DFlash2Drafter::has_tensors(make_list_skipping(i)));
  }
}

TEST(spec_decode_dflash2_create_validation) {
  StubDevice dev;
  StubStream stream;
  TensorList empty_tl;

  auto expect_invalid = [&](DFlash2Config c) {
    auto r = DFlash2Drafter::create(dev, stream, empty_tl, c);
    CHECK(!r.is_ok());
    CHECK_EQ(static_cast<int>(r.status().code()), static_cast<int>(StatusCode::kInvalidArgument));
  };

  {
    DFlash2Config c = make_tiny_dflash2_config();
    c.hidden = 0;
    expect_invalid(c);
  }
  {
    DFlash2Config c = make_tiny_dflash2_config();
    c.ffn = -1;
    expect_invalid(c);
  }
  {
    DFlash2Config c = make_tiny_dflash2_config();
    c.n_layers = 0;
    expect_invalid(c);
  }
  {
    DFlash2Config c = make_tiny_dflash2_config();
    c.block_size = 1;
    expect_invalid(c);
  }
  {
    DFlash2Config c = make_tiny_dflash2_config();
    c.max_ctx = 0;
    expect_invalid(c);
  }
  {
    DFlash2Config c = make_tiny_dflash2_config();
    c.max_seqs = 0;
    expect_invalid(c);
  }
  {
    DFlash2Config c = make_tiny_dflash2_config();
    c.conv_group_size = 0;
    expect_invalid(c);
  }
  {
    DFlash2Config c = make_tiny_dflash2_config();
    c.conv_group_size = 12;  // 64 % 12 != 0
    expect_invalid(c);
  }
  {
    DFlash2Config c = make_tiny_dflash2_config();
    c.conv_taps = 0;
    expect_invalid(c);
  }
  {
    DFlash2Config c = make_tiny_dflash2_config();
    c.selector_rank = 0;
    expect_invalid(c);
  }
  {
    DFlash2Config c = make_tiny_dflash2_config();
    c.selector_top_k = 0;
    expect_invalid(c);
  }
  {
    DFlash2Config c = make_tiny_dflash2_config();
    c.selector_top_k = 33;  // > 32
    expect_invalid(c);
  }
  {
    // Valid config, but missing required tensors -> kNotFound.
    DFlash2Config c = make_tiny_dflash2_config();
    auto r = DFlash2Drafter::create(dev, stream, empty_tl, c);
    CHECK(!r.is_ok());
    CHECK_EQ(static_cast<int>(r.status().code()), static_cast<int>(StatusCode::kNotFound));
  }
}

TEST(spec_decode_dflash2_synthetic_lifecycle_and_errors) {
  StubDevice dev;
  StubStream stream;
  const DFlash2Config cfg = make_tiny_dflash2_config();
  SyntheticDFlash2Bundle bundle = make_tiny_dflash2_bundle(cfg);
  auto tl = bundle.build();
  REQUIRE_OK(tl);
  CHECK(DFlash2Drafter::has_tensors(tl.value()));

  auto created = DFlash2Drafter::create(dev, stream, tl.value(), cfg);
  REQUIRE_OK(created);
  DFlash2Drafter& d = *created.value();
  CHECK_EQ(d.max_draft(), cfg.block_size - 1);
  CHECK_EQ(d.max_ctx(), cfg.max_ctx);
  CHECK_EQ(d.config().hidden, cfg.hidden);

  // ensure_seq bounds and idempotence.
  CHECK_EQ(static_cast<int>(d.ensure_seq(-1).code()), static_cast<int>(StatusCode::kInvalidArgument));
  CHECK_EQ(static_cast<int>(d.ensure_seq(cfg.max_seqs).code()), static_cast<int>(StatusCode::kInvalidArgument));
  CHECK_OK(d.ensure_seq(0));
  CHECK_OK(d.ensure_seq(0));
  CHECK_OK(d.ensure_seq(1));

  // consume_captures no-op and argument checks.
  uint16_t dummy_cap = 0;
  int32_t dummy_idx = 0;
  CHECK_OK(d.consume_captures(stream, nullptr, 0, 0, nullptr, nullptr, 0));
  CHECK_EQ(static_cast<int>(d.consume_captures(stream, nullptr, 5 * cfg.hidden, 0, &dummy_idx, &dummy_idx, 1).code()),
           static_cast<int>(StatusCode::kInvalidArgument));
  CHECK_EQ(static_cast<int>(d.consume_captures(stream, &dummy_cap, 5 * cfg.hidden - 1, 0, &dummy_idx, &dummy_idx, 1).code()),
           static_cast<int>(StatusCode::kInvalidArgument));
  CHECK_EQ(static_cast<int>(d.consume_captures(stream, &dummy_cap, 5 * cfg.hidden, cfg.max_seqs, &dummy_idx, &dummy_idx, 1).code()),
           static_cast<int>(StatusCode::kInvalidArgument));

  // draft_greedy argument checks.
  DenseWeights bad_lm;
  std::vector<int32_t> drafts;
  CHECK_EQ(static_cast<int>(d.draft_greedy(stream, 0, 1, 0, nullptr, bad_lm, &drafts).code()),
           static_cast<int>(StatusCode::kInvalidArgument));
  CHECK_EQ(static_cast<int>(d.draft_greedy(stream, 0, 1, 0, &dummy_cap, bad_lm, nullptr).code()),
           static_cast<int>(StatusCode::kInvalidArgument));
  CHECK_EQ(static_cast<int>(d.draft_greedy(stream, 0, 1, 0, &dummy_cap, bad_lm, &drafts).code()),
           static_cast<int>(StatusCode::kInvalidArgument));
  bad_lm.data = &dummy_cap;
  bad_lm.n = cfg.vocab;
  bad_lm.k = cfg.hidden + 16;  // mismatched k
  CHECK_EQ(static_cast<int>(d.draft_greedy(stream, 0, 1, 0, &dummy_cap, bad_lm, &drafts).code()),
           static_cast<int>(StatusCode::kInvalidArgument));
  bad_lm.k = cfg.hidden;
  CHECK_EQ(static_cast<int>(d.draft_greedy(stream, -1, 1, 0, &dummy_cap, bad_lm, &drafts).code()),
           static_cast<int>(StatusCode::kInvalidArgument));

  // Truncated weight tensor detection in DFlash2Drafter::create.
  {
    SyntheticDFlash2Bundle bad = make_tiny_dflash2_bundle(cfg);
    for (StTensor& t : bad.tensors) {
      if (t.name == "dflash2.fc.weight") {
        t.nbytes = 4;  // truncated
        break;
      }
    }
    auto bad_tl = bad.build();
    REQUIRE_OK(bad_tl);
    auto r = DFlash2Drafter::create(dev, stream, bad_tl.value(), cfg);
    CHECK(!r.is_ok());
    CHECK_EQ(static_cast<int>(r.status().code()), static_cast<int>(StatusCode::kInvalidArgument));
  }

  // Wrong norm element count detection in DFlash2Drafter::create.
  {
    SyntheticDFlash2Bundle bad = make_tiny_dflash2_bundle(cfg);
    for (StTensor& t : bad.tensors) {
      if (t.name == "dflash2.norm.weight") {
        t.shape = {cfg.hidden - 1};
        break;
      }
    }
    auto bad_tl = bad.build();
    REQUIRE_OK(bad_tl);
    auto r = DFlash2Drafter::create(dev, stream, bad_tl.value(), cfg);
    CHECK(!r.is_ok());
    CHECK_EQ(static_cast<int>(r.status().code()), static_cast<int>(StatusCode::kInvalidArgument));
  }
}

TEST(spec_decode_shortlist_and_candidate_walk_math) {
  // Verify the 3-band draft shortlist remapping boundaries match Nanbeige full-vocab bands:
  // [0..65536) U [152320..152832) U [166080..166144) = 66112 rows.
  constexpr int kBand0Count = 65536;
  constexpr int kBand1Start = 152320;
  constexpr int kBand1Count = 512;
  constexpr int kBand2Start = 166080;
  constexpr int kBand2Count = 64;
  auto remap = [](int32_t id) -> int32_t {
    if (id >= kBand0Count + kBand1Count) return kBand2Start + (id - (kBand0Count + kBand1Count));
    if (id >= kBand0Count) return kBand1Start + (id - kBand0Count);
    return id;
  };
  CHECK_EQ(remap(0), 0);
  CHECK_EQ(remap(65535), 65535);
  CHECK_EQ(remap(65536), 152320);
  CHECK_EQ(remap(65536 + 511), 152831);
  CHECK_EQ(remap(65536 + 512), 166080);
  CHECK_EQ(remap(65536 + 512 + kBand2Count - 1), 166143);

  // Verify BF16 round-trip used for host codebook scoring is lossless for exact binary fractions.
  for (float v : {-2.5f, -0.25f, 0.0f, 0.125f, 1.5f, 3.75f}) {
    CHECK_NEAR(bf16_bits_to_float(float_to_bf16_bits(v)), v, 1e-6f);
  }
}
