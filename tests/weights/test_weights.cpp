// Host tests for src/weights: checksum, safetensors reader hardening, the .2sw writer/reader and its
// corruption checks, T16 tiling, global scale, config parsing. No model files needed.
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "core/test.h"
#include "kernels/dense/dense_format.h"
#include "blocks/inkling2/layout.h"
#include "weights/convert.h"
#include "weights/file.h"
#include "weights/format.h"
#include "weights/inkling.h"
#include "weights/safetensors.h"

using namespace ts;
using namespace ts::weights;

namespace {

std::string temp_path(const std::string& tag) {
  const char* d = std::getenv("TMPDIR");
  std::string dir = d && *d ? d : "/tmp";
  return dir + "/2stroke_weights_test_" + std::to_string(::getpid()) + "_" + tag;
}

void write_file(const std::string& path, const std::string& bytes) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

std::string read_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

// A safetensors file from a header JSON and a data buffer.
std::string st_bytes(const std::string& header, const std::string& data) {
  std::string out(8, '\0');
  const uint64_t n = header.size();
  for (int i = 0; i < 8; ++i) out[i] = static_cast<char>((n >> (8 * i)) & 0xff);
  return out + header + data;
}

Status open_st(const std::string& header, const std::string& data, SafetensorsFile* f, bool dense = true) {
  const std::string p = temp_path("st");
  write_file(p, st_bytes(header, data));
  StOpenOptions o;
  o.require_dense = dense;
  Status s = f->open(p, o);
  ::unlink(p.c_str());  // the mapping stays valid
  return s;
}

}  // namespace

// ---- checksum ------------------------------------------------------------------------------------

TEST(weights_hash_streaming_matches_one_shot) {
  std::vector<uint8_t> buf(10007);
  kernels::dense::Rng rng(1);
  for (auto& b : buf) b = static_cast<uint8_t>(rng.next_u64());
  const uint64_t whole = hash64(buf.data(), buf.size());
  for (size_t split : {0u, 1u, 7u, 31u, 32u, 33u, 64u, 5000u, 10006u, 10007u}) {
    Hasher h;
    h.update(buf.data(), split);
    // feed the rest in uneven pieces
    size_t off = split;
    size_t step = 3;
    while (off < buf.size()) {
      const size_t n = std::min(step, buf.size() - off);
      h.update(buf.data() + off, n);
      off += n;
      step = step * 2 + 1;
    }
    CHECK_EQ(h.finish(), whole);
  }
  // Sensitive to a single bit, to the length and to the seed.
  buf[5000] ^= 1;
  CHECK_NE(hash64(buf.data(), buf.size()), whole);
  buf[5000] ^= 1;
  CHECK_NE(hash64(buf.data(), buf.size() - 1), whole);
  CHECK_NE(hash64(buf.data(), buf.size(), 7), whole);
  const uint8_t zeros[64] = {};
  CHECK_NE(hash64(zeros, 32), hash64(zeros, 33));
  CHECK_NE(hash64(zeros, 0), hash64(zeros, 1));
}

// ---- safetensors ---------------------------------------------------------------------------------

TEST(safetensors_valid_file) {
  // a: BF16 [2, 2] at 0..8, b: F32 [3] at 8..20, metadata, trailing-space padding.
  std::string data(20, '\0');
  for (int i = 0; i < 20; ++i) data[i] = static_cast<char>(i);
  const std::string h =
      R"({"__metadata__":{"format":"pt"},"b":{"dtype":"F32","shape":[3],"data_offsets":[8,20]},)"
      R"("a":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]}}   )";
  SafetensorsFile f;
  REQUIRE(open_st(h, data, &f).is_ok());
  CHECK_EQ(f.tensors().size(), 2u);
  CHECK_EQ(f.tensors()[0].name, std::string("a"));  // sorted by name
  const StTensor* b = f.find("b");
  REQUIRE(b != nullptr);
  CHECK(b->dtype == StDType::kF32);
  CHECK_EQ(b->numel(), 3);
  CHECK_EQ(b->nbytes, 12u);
  CHECK_EQ(static_cast<int>(b->data[0]), 8);
  CHECK_EQ(f.metadata().at("format"), std::string("pt"));
  CHECK(f.get("a", StDType::kBF16, {2, 2}).is_ok());
  CHECK(!f.get("a", StDType::kF32, {2, 2}).is_ok());
  CHECK(!f.get("a", StDType::kBF16, {4}).is_ok());
  CHECK(f.get("zz", StDType::kBF16, {4}).status().code() == StatusCode::kNotFound);
  CHECK(f.find("__metadata__") == nullptr);
}

TEST(safetensors_rejects_malformed) {
  const std::string d8(8, '\0');
  struct Case {
    const char* what;
    std::string header;
    std::string data;
  } cases[] = {
      {"not json", "{nope", d8},
      {"not an object", "[1,2]", d8},
      {"unknown dtype", R"({"a":{"dtype":"Q4","shape":[4],"data_offsets":[0,8]}})", d8},
      {"negative dim", R"({"a":{"dtype":"U8","shape":[-8],"data_offsets":[0,8]}})", d8},
      {"fractional dim", R"({"a":{"dtype":"U8","shape":[8.5],"data_offsets":[0,8]}})", d8},
      {"size mismatch", R"({"a":{"dtype":"F32","shape":[4],"data_offsets":[0,8]}})", d8},
      {"past the buffer", R"({"a":{"dtype":"U8","shape":[16],"data_offsets":[0,16]}})", d8},
      {"reversed offsets", R"({"a":{"dtype":"U8","shape":[0],"data_offsets":[8,0]}})", d8},
      {"one offset", R"({"a":{"dtype":"U8","shape":[8],"data_offsets":[8]}})", d8},
      {"missing shape", R"({"a":{"dtype":"U8","data_offsets":[0,8]}})", d8},
      {"extra key", R"({"a":{"dtype":"U8","shape":[8],"data_offsets":[0,8],"x":1}})", d8},
      {"overlap",
       R"({"a":{"dtype":"U8","shape":[6],"data_offsets":[0,6]},"b":{"dtype":"U8","shape":[4],"data_offsets":[4,8]}})",
       d8},
      {"duplicate name",
       R"({"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"a":{"dtype":"U8","shape":[4],"data_offsets":[4,8]}})",
       d8},
      {"hole", R"({"a":{"dtype":"U8","shape":[4],"data_offsets":[4,8]}})", d8},
      {"undescribed tail", R"({"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}})", d8},
      {"numel overflow",
       R"({"a":{"dtype":"F64","shape":[4294967296,4294967296,16],"data_offsets":[0,8]}})", d8},
      {"bad metadata", R"({"__metadata__":{"k":1},"a":{"dtype":"U8","shape":[8],"data_offsets":[0,8]}})", d8},
      {"leading space", R"( {"a":{"dtype":"U8","shape":[8],"data_offsets":[0,8]}})", d8},
  };
  for (const Case& c : cases) {
    SafetensorsFile f;
    const Status s = open_st(c.header, c.data, &f);
    if (s.is_ok()) ::ts::test::report_failure(__FILE__, __LINE__, std::string("accepted: ") + c.what);
    CHECK(f.tensors().empty());
  }
  // A hole is fine when density is not required.
  SafetensorsFile f;
  CHECK(open_st(R"({"a":{"dtype":"U8","shape":[4],"data_offsets":[4,8]}})", d8, &f, false).is_ok());
}

TEST(safetensors_rejects_bad_header_length) {
  const std::string p = temp_path("hl");
  // Header length larger than the file.
  std::string bytes = st_bytes(R"({"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}})", "x");
  bytes[0] = static_cast<char>(0xff);
  bytes[1] = static_cast<char>(0xff);
  write_file(p, bytes);
  SafetensorsFile f;
  CHECK(!f.open(p).is_ok());
  // Too short to hold the length.
  write_file(p, "abc");
  CHECK(!f.open(p).is_ok());
  // Zero-length header.
  write_file(p, std::string(8, '\0'));
  CHECK(!f.open(p).is_ok());
  // Missing file.
  ::unlink(p.c_str());
  CHECK(f.open(p).code() == StatusCode::kIoError);
}

// ---- .2sw writer / reader --------------------------------------------------------------------------

namespace {

struct Synth {
  std::vector<TensorInfo> specs;
  std::vector<std::vector<uint8_t>> bytes;
};

Synth synth_tensors() {
  Synth s;
  auto add = [&](const char* name, DType dt, std::vector<int64_t> shape, Group g, Layout l = Layout::kPlain) {
    TensorInfo t;
    t.name = name;
    t.dtype = dt;
    t.shape = shape;
    t.group = g;
    t.layout = l;
    size_t n = dtype_size(dt);
    for (int64_t d : shape) n *= static_cast<size_t>(d);
    std::vector<uint8_t> b(n);
    for (size_t i = 0; i < n; ++i) b[i] = static_cast<uint8_t>(i * 131 + s.specs.size() * 7);
    s.specs.push_back(t);
    s.bytes.push_back(b);
  };
  add("vis.w", DType::kBF16, {33, 5}, Group::kVision);  // given first, stored after the text part
  add("a", DType::kF32, {3}, Group::kText);
  add("m.q", DType::kI8, {17, 32}, Group::kText, Layout::kQ8Values);
  add("m.s", DType::kF32, {17, 1}, Group::kText, Layout::kQ8Scales);
  add("experts.codes", DType::kU8, {2, 32, 16}, Group::kText, Layout::kT16Nvfp4Codes);
  return s;
}

Status write_synth(const std::string& path, const Synth& s, std::vector<TensorInfo>* placed = nullptr) {
  FileOptions o;
  o.config = expected_config();
  o.meta_json = R"({"test":true})";
  FileWriter w;
  TS_RETURN_IF_ERROR(w.begin(path, o, s.specs));
  for (size_t i = s.specs.size(); i-- > 0;) TS_RETURN_IF_ERROR(w.write(i, s.bytes[i].data(), s.bytes[i].size()));
  if (placed) *placed = w.tensors();
  return w.finish();
}

}  // namespace

TEST(w2_round_trip) {
  const std::string p = temp_path("rt.2sw");
  const Synth s = synth_tensors();
  std::vector<TensorInfo> placed;
  REQUIRE(write_synth(p, s, &placed).is_ok());
  CHECK(::access((p + ".tmp").c_str(), F_OK) != 0);

  WeightFile f;
  ReadOptions ro;
  ro.verify_data = true;
  REQUIRE(f.open(p, ro).is_ok());
  CHECK_EQ(f.header().tensor_count, 5u);
  CHECK_EQ(f.meta_json(), std::string(R"({"test":true})"));
  CHECK(check_config(f.config()).is_ok());
  CHECK_EQ(f.header().flags & 1u, 1u);
  CHECK_EQ(reinterpret_cast<uintptr_t>(f.data_base()) % 4096, 0u);
  CHECK_EQ(f.header().data_offset % 4096, 0u);
  // The vision tensor comes after the text part, which ends at text_bytes.
  const TensorInfo* v = f.find("vis.w");
  REQUIRE(v != nullptr);
  CHECK_GE(v->offset, f.text_bytes());
  CHECK_EQ(f.text_bytes() % kTensorAlign, 0u);
  for (size_t i = 0; i < s.specs.size(); ++i) {
    const TensorInfo* t = f.find(s.specs[i].name);
    REQUIRE(t != nullptr);
    CHECK(t->dtype == s.specs[i].dtype);
    CHECK(t->layout == s.specs[i].layout);
    CHECK(t->shape == s.specs[i].shape);
    CHECK_EQ(t->offset % kTensorAlign, 0u);
    CHECK_EQ(t->offset, placed[i].offset);
    CHECK(std::memcmp(f.data(*t), s.bytes[i].data(), s.bytes[i].size()) == 0);
  }
  ::unlink(p.c_str());
}

TEST(w2_detects_corruption) {
  const std::string p = temp_path("bad.2sw");
  const Synth s = synth_tensors();
  REQUIRE(write_synth(p, s).is_ok());
  const std::string good = read_file(p);
  WeightFile f;
  REQUIRE(f.open(p).is_ok());
  const uint64_t data_off = f.header().data_offset;
  const uint64_t a_off = f.find("a")->offset;
  f.close();

  auto try_open = [&](const std::string& bytes, bool verify) {
    write_file(p, bytes);
    WeightFile g;
    ReadOptions ro;
    ro.verify_data = verify;
    return g.open(p, ro);
  };
  std::string b = good;
  b[data_off + a_off + 1] ^= 0x10;  // a data byte: only the full check sees it
  CHECK(try_open(b, false).is_ok());
  CHECK(!try_open(b, true).is_ok());
  b = good;
  b[kHeaderRegion + 20] ^= 1;  // an index byte
  CHECK(!try_open(b, false).is_ok());
  b = good;
  b[13] ^= 1;  // a header byte
  CHECK(!try_open(b, false).is_ok());
  b = good;
  b[0] = 'X';  // magic
  CHECK(!try_open(b, false).is_ok());
  CHECK(!try_open(good.substr(0, good.size() - 1), false).is_ok());  // truncated
  CHECK(!try_open(good + std::string(256, '\0'), false).is_ok());     // extended
  CHECK(!try_open(good.substr(0, 100), false).is_ok());               // tiny
  CHECK(try_open(good, true).is_ok());
  ::unlink(p.c_str());
}

TEST(w2_writer_contract) {
  const std::string p = temp_path("w.2sw");
  Synth s = synth_tensors();
  FileOptions o;
  {
    FileWriter w;
    REQUIRE(w.begin(p, o, s.specs).is_ok());
    CHECK(::access((p + ".tmp").c_str(), F_OK) == 0);
    CHECK(!w.write(0, s.bytes[0].data(), s.bytes[0].size() - 1).is_ok());  // wrong size
    CHECK(w.write(0, s.bytes[0].data(), s.bytes[0].size()).is_ok());
    CHECK(!w.write(0, s.bytes[0].data(), s.bytes[0].size()).is_ok());      // twice
    CHECK(!w.write(99, s.bytes[0].data(), 1).is_ok());
    CHECK(!w.finish().is_ok());  // not all written
  }
  // The destructor removed the temporary file; nothing was renamed into place.
  CHECK(::access((p + ".tmp").c_str(), F_OK) != 0);
  CHECK(::access(p.c_str(), F_OK) != 0);
  FileWriter w;
  Synth dup = synth_tensors();
  dup.specs[1].name = dup.specs[2].name;
  CHECK(!w.begin(p, o, dup.specs).is_ok());
  Synth bad = synth_tensors();
  bad.specs[1].name = "has space";
  CHECK(!w.begin(p, o, bad.specs).is_ok());
  bad = synth_tensors();
  bad.specs[1].shape = {3, 0};
  CHECK(!w.begin(p, o, bad.specs).is_ok());
}

// ---- layout helpers ----------------------------------------------------------------------------------

TEST(t16_tiling_matches_layout_contract) {
  namespace m = ts::model;
  kernels::dense::Rng rng(3);
  for (int row_bytes : {1152, 576, 2304, 144, 72, 36}) {
    const int unit = row_bytes >= 576 ? kT16CodeUnit : kT16ScaleUnit;
    const int rows = 64;
    std::vector<uint8_t> src(static_cast<size_t>(rows) * row_bytes), tiled(src.size()), back(src.size());
    for (auto& b : src) b = static_cast<uint8_t>(rng.next_u64());
    t16_tile(src.data(), rows, row_bytes, unit, tiled.data());
    t16_untile(tiled.data(), rows, row_bytes, unit, back.data());
    CHECK(back == src);
    for (int t = 0; t < 200; ++t) {
      const int n = static_cast<int>(rng.next_u64() % rows);
      const int j = static_cast<int>(rng.next_u64() % row_bytes);
      const size_t off = t16_byte_offset(row_bytes, unit, n, j);
      CHECK_EQ(tiled[off], src[static_cast<size_t>(n) * row_bytes + j]);
      // The contract's own formulas (layout.h 3.2).
      const size_t contract = unit == 16 ? m::t16_code_offset(row_bytes, n, j / 16) + j % 16
                                         : m::t16_scale_offset(row_bytes, n, j / 4) + j % 4;
      CHECK_EQ(off, contract);
    }
  }
}

TEST(nvfp4_global_scale_rounds_amax_to_bf16_first) {
  // Example: 0.12112041 rounds to 0.12109375 in bf16.
  CHECK_EQ(nvfp4_global_scale(0.12112041f, 2688.0f), 0.12109375f / 2688.0f);
  CHECK_NE(nvfp4_global_scale(0.12112041f, 2688.0f), 0.12112041f / 2688.0f);
}

TEST(model_config_parse_and_check) {
  const std::string cfg = R"({"eos_token_id":200006,"text_config":{
    "hidden_size":2304,"num_hidden_layers":24,"num_attention_heads":24,"num_key_value_heads":8,"head_dim":128,
    "d_rel":16,"rel_extent":1024,"sliding_window_size":1024,"n_routed_experts":128,"num_experts_per_tok":8,
    "intermediate_size":1152,"unpadded_vocab_size":200058,"vocab_size":201024,"sconv_kernel_size":4,
    "n_layers_per_attn_res_block":6,"rms_norm_eps":1e-06,"qk_l2_clip_threshold":22.627416997969522,
    "rel_l2_clip_threshold":8.0,"log_scaling_n_floor":8192,"log_scaling_alpha":0.1,"mlp_gate_softcap":4.0,
    "mlp_up_softcap":25.0,"route_scale":8.0,"final_logit_softcapping":30.0,"n_shared_experts":0,
    "swa_head_dim":128,"swa_num_attention_heads":24,"swa_num_key_value_heads":8,"q_bias":false,"o_bias":false,
    "use_value_norm_no_gamma":true,"attn_res_normalize_values":true,
    "local_layer_ids":[0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],
    "loop_config":{"core_start":6,"core_end":18,"num_passes":3,"gate_rank":64,"is_varloop":false}}})";
  auto r = parse_model_config(cfg);
  REQUIRE(r.is_ok());
  ModelConfig c = r.value();
  c.nvfp4_denominator = 2688.0f;
  CHECK(check_config(c).is_ok());
  CHECK_EQ(c.global_mask, (1u << 5) | (1u << 11) | (1u << 17) | (1u << 23));
  CHECK_EQ(c.eos_token_id, 200006);
  ModelConfig d = c;
  d.window = 2048;
  CHECK(!check_config(d).is_ok());
  d = c;
  d.global_mask ^= 1u;
  CHECK(!check_config(d).is_ok());
  std::string bad = cfg;
  bad.replace(bad.find("\"n_shared_experts\":0"), 20, "\"n_shared_experts\":1");
  CHECK(!parse_model_config(bad).is_ok());
}
