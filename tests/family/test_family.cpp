// family::create and the Qwen3 recipe: the 8B and the 0.6B from their published configs and tensor headers (no weight
// data), untested and odd models, and the seam where the blocks plug in (fake blocks on the host backend).
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <cctype>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "core/log.h"
#include "core/sha256.h"
#include "core/test.h"
#include "family/family.h"
#include "family/qwen3_dense.h"
#include "family/qwen4_moe.h"
#include "lm/fake_blocks.h"
#include "lm/lm_engine.h"

using namespace ts;
using namespace ts::family;
using weights::NumberFormat;

namespace {

// Keeps addresses: the plan points into it.
struct Headers {
  std::string config, quant, generation;
  std::vector<uint8_t> scalar = {0, 0, 0x80, 0x3f};  // 1.0f, the data of every scale
  std::map<std::string, weights::StTensor> t;
  weights::TensorList list;

  void add(const std::string& name, weights::StDType d, std::vector<int64_t> shape) {
    weights::StTensor x;
    x.name = name;
    x.dtype = d;
    x.shape = std::move(shape);
    x.nbytes = weights::st_dtype_size(d);
    for (int64_t n : x.shape) x.nbytes *= static_cast<uint64_t>(n);
    x.data = scalar.data();  // only scalar scales are read
    t[name] = x;
  }
  Result<weights::HfModel> detect(bool allow = true) {
    std::vector<weights::StTensor> v;
    for (auto& kv : t) {
      kv.second.data = scalar.data();  // a copy of the headers has its own
      v.push_back(kv.second);
    }
    list = std::move(weights::TensorList::make(std::move(v))).value();
    weights::DetectOptions o;
    o.allow_untested = allow;
    return weights::detect_hf_model(config, quant, generation, list, o);
  }
};

struct Sizes {
  int width, ffn, heads, layers;
  bool tied;
  int kv = 8, dim = 128, rows = 151936;
};
constexpr Sizes k8B{4096, 12288, 32, 36, false};
constexpr Sizes k06B{1024, 3072, 16, 28, true};

std::string config_text(const Sizes& z) {
  auto n = [](int v) { return std::to_string(v); };
  return "{\n  \"architectures\": [\n    \"Qwen3ForCausalLM\"\n  ],\n  \"attention_bias\": false,\n  \"attention_dropout\": 0.0,\n"
         "  \"bos_token_id\": 151643,\n  \"eos_token_id\": 151645,\n  \"head_dim\": " + n(z.dim) +
         ",\n  \"hidden_act\": \"silu\",\n  \"hidden_size\": " + n(z.width) + ",\n  \"initializer_range\": 0.02,\n  \"intermediate_size\": " +
         n(z.ffn) + ",\n  \"max_position_embeddings\": 40960,\n  \"max_window_layers\": " + n(z.layers) +
         ",\n  \"model_type\": \"qwen3\",\n  \"num_attention_heads\": " + n(z.heads) + ",\n  \"num_hidden_layers\": " + n(z.layers) +
         ",\n  \"num_key_value_heads\": " + n(z.kv) +
         ",\n  \"rms_norm_eps\": 1e-06,\n  \"rope_scaling\": null,\n  \"rope_theta\": 1000000,\n  \"sliding_window\": null,\n"
         "  \"tie_word_embeddings\": " + (z.tied ? "true" : "false") +
         ",\n  \"torch_dtype\": \"bfloat16\",\n  \"transformers_version\": \"4.51.0\",\n  \"use_cache\": true,\n"
         "  \"use_sliding_window\": false,\n  \"vocab_size\": " + n(z.rows) + "\n}";
}

const char* const kGeneration =
    "{\n    \"bos_token_id\": 151643,\n    \"do_sample\": true,\n    \"eos_token_id\": [\n        151645,\n        151643\n    ],\n"
    "    \"pad_token_id\": 151643,\n    \"temperature\": 0.6,\n    \"top_k\": 20,\n    \"top_p\": 0.95,\n"
    "    \"transformers_version\": \"4.51.0\"\n}";

Headers headers(const Sizes& z, bool nvfp4 = false) {
  Headers h;
  h.config = config_text(z);
  h.generation = kGeneration;
  using D = weights::StDType;
  auto lin = [&](const std::string& n, int64_t out, int64_t in) {
    if (!nvfp4) return h.add(n + ".weight", D::kBF16, {out, in});
    h.add(n + ".weight", D::kU8, {out, in / 2});
    h.add(n + ".weight_scale", D::kF8E4M3, {out, in / 16});
    h.add(n + ".weight_scale_2", D::kF32, {});
    h.add(n + ".input_scale", D::kF32, {});
  };
  h.add("model.embed_tokens.weight", D::kBF16, {z.rows, z.width});
  h.add("model.norm.weight", D::kBF16, {z.width});
  if (!z.tied) h.add("lm_head.weight", D::kBF16, {z.rows, z.width});
  for (int l = 0; l < z.layers; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    h.add(p + "input_layernorm.weight", D::kBF16, {z.width});
    h.add(p + "post_attention_layernorm.weight", D::kBF16, {z.width});
    h.add(p + "self_attn.q_norm.weight", D::kBF16, {z.dim});
    h.add(p + "self_attn.k_norm.weight", D::kBF16, {z.dim});
    lin(p + "self_attn.q_proj", z.heads * z.dim, z.width);
    lin(p + "self_attn.k_proj", z.kv * z.dim, z.width);
    lin(p + "self_attn.v_proj", z.kv * z.dim, z.width);
    lin(p + "self_attn.o_proj", z.width, z.heads * z.dim);
    lin(p + "mlp.gate_proj", z.ffn, z.width);
    lin(p + "mlp.up_proj", z.ffn, z.width);
    lin(p + "mlp.down_proj", z.width, z.ffn);
    if (nvfp4) {
      h.add(p + "self_attn.k_proj.k_scale", D::kF32, {});
      h.add(p + "self_attn.v_proj.v_scale", D::kF32, {});
    }
  }
  if (nvfp4)
    h.quant = R"({"producer":{"name":"modelopt","version":"0.35.0"},"quantization":{"quant_algo":"NVFP4",)"
              R"("kv_cache_quant_algo":"FP8","group_size":16,"exclude_modules":["lm_head"]}})";
  return h;
}

// The NVFP4 headers in the compressed-tensors layout.
Headers compressed_tensors(Headers h) {
  std::map<std::string, weights::StTensor> in;
  in.swap(h.t);
  auto ends = [](const std::string& n, const std::string& e) { return n.size() > e.size() && n.compare(n.size() - e.size(), e.size(), e) == 0; };
  for (auto& kv : in) {
    const std::string& n = kv.first;
    const weights::StTensor& x = kv.second;
    if (ends(n, ".k_scale") || ends(n, ".v_scale")) continue;
    if (ends(n, ".weight") && x.dtype == weights::StDType::kU8) h.add(n + "_packed", x.dtype, x.shape);
    else if (ends(n, ".weight_scale_2")) h.add(n.substr(0, n.size() - 15) + ".weight_global_scale", x.dtype, {1});
    else if (ends(n, ".input_scale")) h.add(n.substr(0, n.size() - 12) + ".input_global_scale", x.dtype, {1});
    else h.add(n, x.dtype, x.shape);
  }
  h.quant.clear();
  const std::string args = R"({"dynamic":false,"group_size":16,"num_bits":4,"observer":"mse","observer_kwargs":{},"strategy":"tensor_group",)"
                           R"("symmetric":true,"type":"float"})";
  std::string local = args;
  local.replace(local.find("false"), 5, "\"local\"");
  h.config.insert(h.config.rfind('}'), R"(,"quantization_config":{"config_groups":{"group_0":{"format":"nvfp4-pack-quantized","input_activations":)" + local +
                                           R"(,"output_activations":null,"targets":["Linear"],"weights":)" + args +
                                           R"(}},"format":"nvfp4-pack-quantized","ignore":["lm_head"],"kv_cache_scheme":null,)"
                                           R"("quant_method":"compressed-tensors","quantization_status":"compressed"})");
  return h;
}

Status recipe_status(Headers h, CreateOptions o = CreateOptions()) {
  auto m = h.detect();
  if (!m.is_ok()) return m.status();
  return qwen3_dense(*m, o).status();
}
bool has(const Status& s, const std::string& part) { return s.message().find(part) != std::string::npos; }

// The engine's texts give no measurement and no claim about accuracy: no share, distance, score, bar or verdict.
bool no_measurement(const std::string& s) {
  for (const char* word : {"%", "KL", "top-1", "top1", "median", "points", "bar ", "problems", "e-", "pass", "fail", "miss", "measured", "lossless", "accurate",
                           "agree"})
    if (s.find(word) != std::string::npos) return false;
  for (size_t i = 1; i + 1 < s.size(); ++i)  // no decimal number
    if (s[i] == '.' && std::isdigit(static_cast<unsigned char>(s[i - 1])) && std::isdigit(static_cast<unsigned char>(s[i + 1]))) return false;
  return true;
}

struct Quiet {
  Quiet() { set_log_sink([](LogLevel, const std::string&) {}); }
  ~Quiet() { set_log_sink(nullptr); }
};

// A small model on disk.
class Folder {
 public:
  explicit Folder(const Headers& h) {
    const char* d = std::getenv("TMPDIR");
    path = std::string(d && *d ? d : "/tmp") + "/2stroke_family_XXXXXX";
    REQUIRE(::mkdtemp(&path[0]) != nullptr);
    write("config.json", h.config);
    write("generation_config.json", h.generation);
    write("tokenizer.json", "{}");
    std::string header = "{", data;
    for (const auto& kv : h.t) {
      header += (header.size() > 1 ? ",\"" : "\"") + kv.first + "\":{\"dtype\":\"BF16\",\"shape\":[";
      for (size_t i = 0; i < kv.second.shape.size(); ++i) header += (i ? "," : "") + std::to_string(kv.second.shape[i]);
      header += "],\"data_offsets\":[" + std::to_string(data.size()) + ",";
      data.append(kv.second.nbytes, '\x3c');
      header += std::to_string(data.size()) + "]}";
    }
    header += "}";
    std::string n(8, '\0');
    for (int i = 0; i < 8; ++i) n[static_cast<size_t>(i)] = static_cast<char>((header.size() >> (8 * i)) & 0xff);
    write("model.safetensors", n + header + data);
  }
  ~Folder() {
    if (DIR* d = ::opendir(path.c_str())) {
      while (const dirent* e = ::readdir(d)) ::unlink((path + "/" + e->d_name).c_str());
      ::closedir(d);
    }
    ::rmdir(path.c_str());
  }
  std::string path;

 private:
  void write(const std::string& name, const std::string& bytes) {
    std::ofstream(path + "/" + name, std::ios::binary) << bytes;
  }
};
constexpr Sizes kSmall{64, 128, 4, 2, true, 2, 16, 1000};
Headers small_headers() {
  Headers h = headers(kSmall);
  auto set = [&](const std::string& a, const std::string& b) {
    for (size_t at; (at = h.config.find(a)) != std::string::npos;) h.config.replace(at, a.size(), b);
    for (size_t at; (at = h.generation.find(a)) != std::string::npos;) h.generation.replace(at, a.size(), b);
  };
  set("151643", "53");
  set("151645", "50");
  set("40960", "256");
  return h;
}

// What step 12 will do, with the fake blocks: everything comes from the recipe.
MakeBlocks fake_blocks(std::shared_ptr<test_lm::FakeProbe> probe, int* calls) {
  return [probe, calls](backend::Device&, const OpenModel& m, const Qwen3Dense& r) -> Result<lm::LmModel> {
    *calls += 1;
    CHECK_EQ(r.manifest.layers.size(), static_cast<size_t>(r.spec.layers()));
    CHECK(m.folder.tensors().find(r.manifest.embedding->format.values->name) == r.manifest.embedding->format.values);
    test_lm::FakeModelConfig c;
    c.embed_rows = r.spec.embed_rows;
    c.sample_rows = r.spec.sample_rows;
    c.kv = r.spec.state.kv;
    c.max_context = r.spec.max_context;
    return test_lm::fake_model(c, probe);
  };
}

}  // namespace

TEST(family_qwen4_fp8_scale_layout) {
  using weights::StDType;
  using Layout = Qwen4Fp8Scale;
  weights::StTensor sc;
  const uint16_t raw[12] = {0x3f80, 0x3e00, 0x0080, 0x7f7f};
  sc.data = reinterpret_cast<const uint8_t*>(raw);
  for (auto dtype : {StDType::kF32, StDType::kBF16}) {
    sc.dtype = dtype;
    const size_t elem = dtype == StDType::kF32 ? 4 : 2;
    sc.shape = {};
    sc.nbytes = elem;
    CHECK(qwen4_fp8_scale(sc, 4, 8192) == Layout::kScalar);
    sc.shape = {1};
    CHECK(qwen4_fp8_scale(sc, 4, 8192) == Layout::kScalar);
    // All FP8 projection shapes in the Qwen4 premix, including the vocabulary head.
    const int shapes[][2] = {{248320, 2048}, {256, 8192}, {8192, 256}, {8192, 2048}, {4096, 2048},
                             {2048, 4096}, {2048, 512}, {512, 2048}, {2048, 2048}, {4, 8192}};
    for (const auto& shape : shapes) {
      const int n = shape[0], k = shape[1];
      sc.shape = {n};
      sc.nbytes = n * elem;
      CHECK(qwen4_fp8_scale(sc, n, k) == Layout::kRow);
      sc.shape = {n, 1};
      CHECK(qwen4_fp8_scale(sc, n, k) == Layout::kRow);
    }
    sc.shape = {4, 1};
    sc.nbytes = 4 * elem;
    CHECK(qwen4_fp8_scale(sc, 5, 8192) == Layout::kInvalid);
    --sc.nbytes;
    CHECK(qwen4_fp8_scale(sc, 4, 8192) == Layout::kInvalid);
  }
  uint32_t out[4] = {};
  qwen4_expand_bf16_scales(sc.data, reinterpret_cast<uint8_t*>(out), 4);
  for (int i = 0; i < 4; ++i) CHECK_EQ(out[i], static_cast<uint32_t>(raw[i]) << 16);
  sc.shape = {2, 3};
  sc.nbytes = 24;
  sc.dtype = StDType::kF32;
  CHECK(qwen4_fp8_scale(sc, 129, 257) == Layout::kBlock128);
  sc.dtype = StDType::kBF16;
  sc.nbytes = 12;
  CHECK(qwen4_fp8_scale(sc, 129, 257) == Layout::kInvalid);
  sc.dtype = StDType::kF32;
  sc.shape = {2, 1};
  sc.nbytes = 8;
  CHECK(qwen4_fp8_scale(sc, 129, 128) == Layout::kBlock128);
}

// The texts are the published files (the 0.6B's are of its pinned revision).
TEST(family_published_configs) {
  auto sha = [](const std::string& s) { return Sha256::hex(Sha256::of(s.data(), s.size())); };
  CHECK_EQ(config_text(k8B).size(), 728u);
  CHECK_EQ(sha(config_text(k8B)), "f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30");
  CHECK_EQ(sha(config_text(k06B)), "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd");
  CHECK_EQ(sha(kGeneration), "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2");
}

TEST(family_qwen3_recipes_from_headers) {
  for (bool big : {true, false}) {
    const Sizes z = big ? k8B : k06B;
    Headers h = headers(z);
    auto m = h.detect();
    REQUIRE_OK(m.status());
    auto made = qwen3_dense(*m, CreateOptions());
    REQUIRE_OK(made.status());
    const ModelSpec& s = made->spec;
    CHECK_EQ(s.family, "qwen3");
    CHECK_EQ(s.name, big ? "qwen3-8b" : "qwen3-0.6b");
    CHECK(s.tested);
    CHECK_EQ(s.width, z.width);
    CHECK_EQ(s.ffn, z.ffn);
    CHECK_EQ(s.heads, z.heads);
    CHECK_EQ(s.kv_heads, 8);
    CHECK_EQ(s.head_dim, 128);  // read, not width / heads (64 in the 0.6B)
    CHECK_EQ(s.layers(), z.layers);
    CHECK_EQ(s.embed_rows, 151936);
    CHECK_EQ(s.sample_rows, 151669);
    CHECK_EQ(s.max_context, 40960);
    CHECK_EQ(s.tied_head, z.tied);
    CHECK_EQ(s.rms_eps, 1e-6);
    CHECK_EQ(s.rope_theta, 1e6);
    CHECK_EQ(s.rope_dims, 128);
    CHECK(s.rope_layout == RopeLayout::kHalf);
    CHECK_NEAR(s.score_scale, 1.0 / std::sqrt(128.0), 1e-8);
    CHECK(s.residual == ResidualType::kBf16);
    CHECK_EQ(s.group_of(0), 0);
    CHECK_EQ(s.group_of(z.heads - 1), 7);
    CHECK_EQ(s.group_of(z.heads / 8), 1);
    CHECK_EQ(s.group_of(z.heads / 8 - 1), 0);
    CHECK(s.notes.empty());
    // KV
    CHECK_EQ(s.state.kv.format, "fp16");
    CHECK_EQ(s.state.kv.layers, z.layers);
    CHECK_EQ(s.state.kv.block_bytes, size_t{64} << 10);
    CHECK_EQ(s.state.kv.block_bytes * s.state.kv.layers / 16, big ? 147456u : 114688u);  // bytes a token
    CHECK(s.state.can_truncate());
    CHECK_EQ(s.prefill_chunk, 2048);
    CHECK_EQ(s.max_batch, 16);
    // sampling and stops
    CHECK_NEAR(made->serve.thinking.temperature, 0.6, 1e-6);
    CHECK_NEAR(made->serve.thinking.top_p, 0.95, 1e-6);
    CHECK_EQ(made->serve.thinking.top_k, 20);
    CHECK_NEAR(made->serve.plain.temperature, 0.7, 1e-6);
    CHECK_NEAR(made->serve.plain.top_p, 0.8, 1e-6);
    CHECK_EQ(made->serve.plain.top_k, 20);
    CHECK_EQ(made->serve.plain.repetition_penalty, 1.0f);
    CHECK(made->serve.stop_ids == (std::vector<engine::TokenId>{151645, 151643}));
    CHECK_EQ(made->serve.token_ids.size(), 7u);
    const engine::ReplyFormat& f = made->serve.reply;
    CHECK(f.kind == engine::ReplyFormat::Kind::kInlineThink);
    CHECK(f.end_of_turn == made->serve.stop_ids);
    CHECK_EQ(f.think_open, 151667);
    CHECK_EQ(f.think_close, 151668);
    CHECK(f.forced_close == (std::vector<engine::TokenId>{198, 151668, 271}));
    CHECK_EQ(f.tool_open, 151657);
    CHECK_LT(f.max_id(), s.sample_rows);
    // tensors
    const DenseManifest& d = made->manifest;
    CHECK_EQ(h.t.size(), big ? 399u : 310u);
    CHECK_EQ(d.layers.size(), static_cast<size_t>(z.layers));
    CHECK_EQ(d.head == d.embedding, z.tied);
    CHECK_EQ(d.head->format.out, 151936);
    CHECK_EQ(d.final_norm->nbytes, static_cast<uint64_t>(z.width) * 2);
    uint64_t bytes = 0;
    std::map<const weights::StTensor*, int> seen;
    for (const auto& i : m->plan.items) bytes += i.nbytes;
    if (big) CHECK_EQ(bytes, 16381470720u);  // 01 section 3
    CHECK_GE(d.image_bytes, bytes);
    for (int l = 0; l < z.layers; ++l) {
      const DenseLayerTensors& t = d.layers[static_cast<size_t>(l)];
      for (const auto* x : {t.q, t.k, t.v, t.o, t.gate, t.up, t.down}) {
        CHECK_EQ(x->layer, l);
        seen[x->format.values] += 1;
      }
      for (const auto* x : {t.input_norm, t.post_norm, t.q_norm, t.k_norm}) {
        CHECK_EQ(x->layer, l);
        seen[x->src] += 1;
      }
      CHECK_EQ(t.q->format.out, z.heads * 128);
      CHECK_EQ(t.o->format.in, z.heads * 128);
      CHECK_EQ(t.k->format.out, 1024);
      CHECK_EQ(t.down->format.in, z.ffn);
      CHECK_EQ(t.q_norm->nbytes, 256u);
      CHECK_EQ(t.gate->format.values->name, "model.layers." + std::to_string(l) + ".mlp.gate_proj.weight");
      CHECK_EQ(t.post_norm->src->name, "model.layers." + std::to_string(l) + ".post_attention_layernorm.weight");
    }
    CHECK_EQ(seen.size(), static_cast<size_t>(z.layers) * 11);  // all different
  }
}

TEST(family_qwen3_nvfp4) {
  Headers h = headers(k8B, true);
  auto m = h.detect();
  REQUIRE_OK(m.status());
  auto r = qwen3_dense(*m, CreateOptions());
  REQUIRE_OK(r.status());
  CHECK(r->manifest.layers[35].down->format.kind == NumberFormat::kNVFP4);
  CHECK(r->manifest.head->format.kind == NumberFormat::kBF16);
  REQUIRE(r->spec.notes.size() == 1u);
  CHECK_EQ(r->spec.notes[0], "weights-only NVFP4: activation FP4 and KV FP8 of the producer are not used");
}

TEST(family_qwen3_refuses) {
  Headers h = headers(k06B);
  CHECK_OK(recipe_status(h));
  CreateOptions o;
  o.kv_type = lm::KvType::kInt8;
  CHECK(recipe_status(h, o).code() == StatusCode::kUnimplemented);
  for (lm::KvType t : {lm::KvType::kFp16Nvfp4s, lm::KvType::kFp16Int8}) {
    o.kv_type = t;
    CHECK_OK(recipe_status(h, o));
  }
  o = CreateOptions();
  o.tokenizer_ids = 151669;
  CHECK_OK(recipe_status(h, o));
  o.tokenizer_ids = 151668;
  CHECK(has(recipe_status(h, o), "the tokenizer has 151668"));
  // number formats that no block takes
  Headers x = h;
  x.add("model.layers.3.mlp.up_proj.weight", weights::StDType::kF32, {3072, 1024});
  CHECK(has(recipe_status(x), "model.layers.3.mlp.up_proj.weight"));
  x = h;
  x.add("model.norm.weight", weights::StDType::kF32, {1024});
  CHECK(has(recipe_status(x), "model.norm.weight"));
  x = h;
  x.add("model.layers.27.self_attn.k_norm.weight", weights::StDType::kF32, {128});
  CHECK(has(recipe_status(x), "k_norm"));
  x = h;
  x.add("model.embed_tokens.weight", weights::StDType::kF32, {151936, 1024});
  CHECK(has(recipe_status(x), "model.embed_tokens.weight"));
  // gate and up of one layer in two formats (the config excludes one of them)
  x = headers(k8B, true);
  const std::string gate = "model.layers.1.mlp.gate_proj";
  for (const char* tail : {".weight", ".weight_scale", ".weight_scale_2", ".input_scale"}) x.t.erase(gate + tail);
  x.add(gate + ".weight", weights::StDType::kBF16, {12288, 4096});
  x.quant.replace(x.quant.find("\"lm_head\""), 9, "\"lm_head\",\"" + gate + "\"");
  CHECK(has(recipe_status(x), "gate is BF16 and up is NVFP4"));
  // no end id anywhere
  x = h;
  x.generation = "";
  CHECK_OK(recipe_status(x));  // the config's 151645
  x.config.replace(x.config.find("\"eos_token_id\": 151645"), 22, "\"eos_token_id\": null");
  o = CreateOptions();
  o.tokenizer_ids = 151669;  // another end id: not the known model
  CHECK(has(recipe_status(x, o), "no end-of-turn id"));
  weights::HfModel other;
  other.family = "other";
  CHECK(!qwen3_dense(other, CreateOptions()).is_ok());
}

// Same family, sizes nobody tested: the config's values are used, and what no config says must be given.
TEST(family_qwen3_unknown_sizes) {
  Headers h = small_headers();
  CHECK(!h.detect(false).is_ok());
  CHECK(has(recipe_status(h), "id count is needed"));
  CreateOptions o;
  o.tokenizer_ids = 1001;
  CHECK(has(recipe_status(h, o), "1000 embedding rows"));
  o.tokenizer_ids = 52;
  CHECK(has(recipe_status(h, o), "end-of-turn id 53"));
  o.tokenizer_ids = 900;
  h.generation.replace(h.generation.find("\"top_k\": 20"), 11, "\"top_k\": 7, \"repetition_penalty\": 1.1, \"max_new_tokens\": 99");
  auto m = h.detect();
  REQUIRE_OK(m.status());
  auto r = qwen3_dense(*m, o);
  REQUIRE_OK(r.status());
  CHECK_EQ(r->spec.name, "qwen3");
  CHECK_EQ(r->spec.sample_rows, 900);
  CHECK_EQ(r->spec.max_context, 256);
  CHECK_EQ(r->spec.head_dim, 16);
  CHECK_EQ(r->serve.plain.top_k, 7);
  CHECK_NEAR(r->serve.plain.temperature, 0.6, 1e-6);
  CHECK_NEAR(r->serve.thinking.repetition_penalty, 1.1, 1e-6);
  CHECK_EQ(r->serve.thinking.max_tokens, 99);
  CHECK(r->serve.token_ids.empty());
  h.generation.replace(h.generation.find("\"do_sample\": true"), 17, "\"do_sample\": false");
  auto g = h.detect();
  REQUIRE_OK(g.status());
  CHECK_EQ(qwen3_dense(*g, o)->serve.plain.temperature, 0.0f);
}

// Without the flag: the published config and BF16 headers of both models, and nothing that differs from them.
TEST(family_tested_models_and_their_variants) {
  for (const Sizes& z : {k8B, k06B}) {
    const std::string known = z.width == 4096 ? "qwen3-8b" : "qwen3-0.6b";
    Headers h = headers(z);
    auto m = h.detect(false);
    REQUIRE_OK(m.status());
    CHECK(m->tested);
    CHECK_EQ(std::string(m->profile->name), known);
    auto refused = [&](const char* what, const char* part, const std::function<void(Headers&)>& change) {
      Headers v = headers(z);
      change(v);
      const Status s = v.detect(false).status();
      if (!has(s, part) || !has(s, "allow_untested")) test::report_failure(__FILE__, __LINE__, std::string(what) + ": " + s.to_string());
      auto allowed = v.detect(true);  // the flag takes it, and it stays untested
      REQUIRE_OK(allowed.status());
      CHECK(!allowed->tested);
    };
    auto config = [](const std::string& from, const std::string& to) {
      return [from, to](Headers& v) {
        const size_t at = v.config.find(from);
        REQUIRE(at != std::string::npos);
        v.config.replace(at, from.size(), to);
      };
    };
    const char* none = "no known model has this config";
    refused("context", none, config("\"max_position_embeddings\": 40960", "\"max_position_embeddings\": 32768"));
    refused("rope", none, config("\"rope_theta\": 1000000", "\"rope_theta\": 10000"));
    refused("end token", none, config("\"eos_token_id\": 151645", "\"eos_token_id\": 151643"));
    refused("start token", none, config("\"bos_token_id\": 151643", "\"bos_token_id\": 151644"));
    refused("norm eps", none, config("1e-06", "1e-05"));
    const char* formats = "not tested with these number formats";
    using D = weights::StDType;
    refused("F32 matrix", formats, [&](Headers& v) { v.add("model.layers.3.mlp.up_proj.weight", D::kF32, {z.ffn, z.width}); });
    refused("F32 norm", formats, [&](Headers& v) { v.add("model.layers.3.input_layernorm.weight", D::kF32, {z.width}); });
    refused("F32 final norm", formats, [&](Headers& v) { v.add("model.norm.weight", D::kF32, {z.width}); });
    refused("F32 embedding", formats, [&](Headers& v) { v.add("model.embed_tokens.weight", D::kF32, {z.rows, z.width}); });
    if (z.width != 4096) {  // no run of this size
      refused("NVFP4", formats, [&](Headers& v) { v = headers(z, true); });
    } else {
      refused("NVFP4 and another context", none, [&](Headers& v) {
        v = headers(z, true);
        config("\"max_position_embeddings\": 40960", "\"max_position_embeddings\": 32768")(v);
      });
      refused("NVFP4 and an F32 norm", formats, [&](Headers& v) {
        v = headers(z, true);
        v.add("model.norm.weight", D::kF32, {z.width});
      });
    }
    if (!z.tied) refused("F32 head", formats, [&](Headers& v) { v.add("lm_head.weight", D::kF32, {z.rows, z.width}); });
  }
  // Another size of the family: one layer fewer.
  Sizes other = k06B;
  other.layers = 27;
  Headers h = headers(other);
  CHECK(has(h.detect(false).status(), "no known model has this config"));
}

// Headers as the place a model comes from.
struct HeaderSource final : weights::ModelSource {
  explicit HeaderSource(Headers& h) : h_(h) {}
  const std::string& dir() const override { return dir_; }
  const weights::TensorList& tensors() const override { return h_.list; }
  uint64_t tensor_bytes() const override { return 0; }
  const std::string& config_text() const override { return h_.config; }
  const std::string& quant_text() const override { return h_.quant; }
  const std::string& generation_text() const override { return h_.generation; }
  Result<std::string> text(const std::string&) const override { return not_found("no text"); }
  Headers& h_;
  std::string dir_ = "headers";
};

// The 8B in NVFP4: tested on the two devices its runs were made on, and what is known about it is said.
TEST(family_qwen3_nvfp4_is_tested_per_device) {
  Headers h = headers(k8B, true);
  auto m = h.detect(false);
  REQUIRE_OK(m.status());
  CHECK(m->tested);
  for (const char* arch : {"gfx1201", "gfx1151"}) CHECK_OK(weights::check_tested_on(*m, arch, false));
  for (const char* arch : {"gfx1200", "gfx1100", "host"}) {
    const Status s = weights::check_tested_on(*m, arch, false);
    CHECK(s.code() == StatusCode::kUnimplemented);
    CHECK(has(s, "qwen3-8b") && has(s, "gfx1201, gfx1151") && has(s, arch) && has(s, "allow_untested"));
    CHECK_OK(weights::check_tested_on(*m, arch, true));
  }
  auto r = qwen3_dense(*m, CreateOptions());
  REQUIRE_OK(r.status());
  CHECK(r->spec.tested);
  REQUIRE(r->spec.notes.size() == 1u);
  CHECK(r->spec.notes[0].find("weights-only NVFP4") == 0);
  // the other layout: tested on the same devices
  Headers hc = compressed_tensors(headers(k8B, true));
  auto ct = hc.detect(false);
  REQUIRE_OK(ct.status());
  CHECK(ct->tested && ct->quant.layout == weights::Nvfp4Layout::kCompressedTensors);
  for (const char* arch : {"gfx1201", "gfx1151"}) CHECK_OK(weights::check_tested_on(*ct, arch, false));
  for (const char* arch : {"gfx1200", "gfx1100", "host"}) {
    const Status st = weights::check_tested_on(*ct, arch, false);
    CHECK(st.code() == StatusCode::kUnimplemented);
    CHECK(has(st, "gfx1201, gfx1151") && has(st, arch) && no_measurement(st.message()));
  }
  auto rc = qwen3_dense(*ct, CreateOptions());
  REQUIRE_OK(rc.status());
  CHECK(rc->spec.tested);
  REQUIRE(rc->spec.notes.size() == 1u);
  CHECK(rc->spec.notes[0].find("compressed-tensors layout") != std::string::npos);
  Headers plain = headers(k8B);
  auto bf16 = plain.detect(false);
  REQUIRE_OK(bf16.status());
  CHECK(bf16->tested_archs.empty());
  auto r2 = qwen3_dense(*bf16, CreateOptions());
  REQUIRE_OK(r2.status());
  CHECK(r2->spec.notes.empty());
  // created on another device: refused before anything is loaded
  Quiet q;
  OpenModel open(std::make_unique<HeaderSource>(h));
  open.model = std::move(*m);
  auto dev = backend::host::create_host_device(test_lm::host_options());
  auto probe = std::make_shared<test_lm::FakeProbe>();
  int calls = 0;
  const Family f = qwen3_dense_family(fake_blocks(probe, &calls));
  CHECK(has(f.create(*dev, open, CreateOptions()).status(), "not on " + dev->info().arch));
  CHECK_EQ(calls, 0);
  CreateOptions allow;
  allow.allow_untested = true;
  auto made = f.create(*dev, open, allow);
  CHECK(made.is_ok());
  CHECK_EQ(calls, 1);
}

// From a folder on disk to tokens. The one refusal is detect_hf_model's.
TEST(family_create_plugs_blocks_in) {
  Quiet q;
  Folder f(small_headers());
  auto dev = backend::host::create_host_device(test_lm::host_options());
  auto probe = std::make_shared<test_lm::FakeProbe>();
  int calls = 0;
  const std::vector<Family> families = {qwen3_dense_family(fake_blocks(probe, &calls))};
  CreateOptions o;
  o.tokenizer_ids = 900;
  Status s = family::create(families, *dev, f.path, o).status();
  CHECK(has(s, "not tested"));
  CHECK(has(s, "allow_untested"));
  CHECK_EQ(calls, 0);
  o.allow_untested = true;
  CHECK(!family::create(families, *dev, f.path + "/nowhere", o).is_ok());
  s = family::create({}, *dev, f.path, o).status();
  CHECK(has(s, "no family 'qwen3'"));
  CHECK(has(family::create({qwen3_dense_family(nullptr)}, *dev, f.path, o).status(), "no device code"));
  auto m = family::create(families, *dev, f.path, o);
  REQUIRE_OK(m.status());
  CHECK_EQ(calls, 1);
  CHECK_EQ(m->id, "qwen3");
  CHECK_EQ(m->max_context, 256);
  CHECK_EQ(m->prefill_chunk, 2048);
  lm::LmEngineOptions eo;
  eo.scheduler.info.reply.end_of_turn = {50};
  auto e = lm::create_lm_engine(*dev, std::move(m).value(), eo);
  REQUIRE_OK(e.status());
  CHECK_EQ((*e)->model_info().max_context, 256);
  CHECK_EQ((*e)->model_info().vocab_size, 900);
  engine::Request r;
  r.prompt = {100, 101, 102};
  r.sampling.temperature = 0.0f;
  r.sampling.max_tokens = 5;
  auto h = (*e)->submit(r);
  REQUIRE_OK(h.status());
  engine::Event ev;
  int n = 0;
  while (h->events->pop(&ev, 20000) && !ev.terminal()) ++n;
  CHECK(ev.type == engine::Event::Type::kFinished);
  CHECK_EQ(n, 5);
  (*e)->shutdown();
  CHECK_EQ(probe->violations.load(), 0);
}

// Device code that is not the recipe's is a bug, found before anything runs.
TEST(family_checks_the_blocks_against_the_recipe) {
  Quiet q;
  Folder f(small_headers());
  auto dev = backend::host::create_host_device();
  CreateOptions o;
  o.allow_untested = true;
  o.tokenizer_ids = 900;
  for (int bad = 0; bad < 4; ++bad) {
    MakeBlocks make = [bad](backend::Device&, const OpenModel&, const Qwen3Dense& r) -> Result<lm::LmModel> {
      test_lm::FakeModelConfig c;
      c.embed_rows = r.spec.embed_rows;
      c.sample_rows = r.spec.sample_rows - (bad == 0);
      c.kv = r.spec.state.kv;
      if (bad == 1) c.kv = test_lm::test_layout8(r.spec.layers(), 2, 16);
      if (bad == 2) c.fixed_bytes = 64;
      lm::LmModel m = test_lm::fake_model(c, std::make_shared<test_lm::FakeProbe>());
      if (bad == 3) m.ops.reset();
      return m;
    };
    CHECK(family::create({qwen3_dense_family(make)}, *dev, f.path, o).status().code() == StatusCode::kInternal);
  }
}

TEST(family_real_qwen3_06b) {
  const char* dir = std::getenv("TWOSTROKE_QWEN06_DIR");
  if (!dir || !*dir) SKIP("TWOSTROKE_QWEN06_DIR is not set");
  Quiet q;
  CreateOptions o;
  auto m = open_model(dir, o);  // tested: no flag
  REQUIRE_OK(m.status());
  auto r = qwen3_dense((*m)->model, o);
  REQUIRE_OK(r.status());
  CHECK_EQ(r->spec.name, "qwen3-0.6b");
  CHECK(r->manifest.head == r->manifest.embedding);
  CHECK_EQ(r->manifest.layers.size(), 28u);
  CHECK(r->serve.stop_ids == (std::vector<engine::TokenId>{151645, 151643}));
}

// A compressed KV format needs a known name and a device of the KV kernel tests, whatever the model and its weights.
TEST(family_kv_formats) {
  using lm::KvType;
  std::vector<Headers> models = {headers(k8B), headers(k06B), headers(k8B, true), headers(k06B, true), compressed_tensors(headers(k8B, true))};
  Headers unknown = headers(k8B);  // of no known model
  const size_t at = unknown.config.find("40960");
  REQUIRE(at != std::string::npos);
  unknown.config.replace(at, 5, "32768");
  models.push_back(unknown);
  for (Headers& h : models) {
    auto m = h.detect();
    REQUIRE_OK(m.status());
    CreateOptions o;
    if (!m->profile) o.tokenizer_ids = 151669;
    auto r = qwen3_dense(*m, o);
    REQUIRE_OK(r.status());
    const size_t notes = r->spec.notes.size();
    for (const std::string& n : r->spec.notes) CHECK(no_measurement(n));
    for (KvType t : {KvType::kFp16Int8, KvType::kInt8Pair, KvType::kFp16Int4s, KvType::kFp16Nvfp4s, KvType::kInt4,
                     KvType::kNvfp4, KvType::kTurboQuant}) {
      o.kv_type = t;
      auto c = qwen3_dense(*m, o);
      REQUIRE_OK(c.status());
      CHECK_EQ(c->spec.state.kv.format, lm::kv_type_name(t));
      REQUIRE(c->spec.notes.size() == notes + 1);  // one line, the same for all
      CHECK_EQ(c->spec.notes[0], "compressed KV can reduce accuracy");
      for (const std::string& n : c->spec.notes) CHECK(no_measurement(n));
    }
    for (KvType t : {KvType::kBf16, KvType::kInt8, KvType::kFp8}) {
      o.kv_type = t;
      const Status s = qwen3_dense(*m, o).status();
      CHECK(s.code() == StatusCode::kUnimplemented);
      CHECK(has(s, lm::kv_type_name(t)) && no_measurement(s.message()));
    }
  }
  CHECK(no_measurement("KV int8 pair on gfx1201") && !no_measurement("87.7 of them") && !no_measurement("96 %") && !no_measurement("median KL"));
}

TEST(family_kv_formats_of_a_device) {
  using lm::KvType;
  for (const char* arch : {"", "gfx1201", "gfx1151", "gfx1200", "gfx1100", "host"}) {
    CHECK_OK(lm::check_kv_device(KvType::kFp16, arch));
    const bool kernels = !std::strcmp(arch, "gfx1201") || !std::strcmp(arch, "gfx1151");
    for (KvType t : {KvType::kFp16Int8, KvType::kInt8Pair, KvType::kFp16Int4s, KvType::kFp16Nvfp4s}) {
      const Status s = lm::check_kv_device(t, arch);
      CHECK_EQ(s.is_ok(), kernels);
      if (kernels) continue;
      CHECK(s.code() == StatusCode::kUnimplemented);
      CHECK(has(s, lm::kv_type_name(t)) && has(s, arch) && has(s, "gfx1201, gfx1151") && has(s, "fp16 is") && no_measurement(s.message()));
    }
  }
  // at creation: refused before anything is loaded
  Quiet q;
  Headers h = headers(k06B);
  auto m = h.detect();
  REQUIRE_OK(m.status());
  OpenModel open(std::make_unique<HeaderSource>(h));
  open.model = std::move(*m);
  auto dev = backend::host::create_host_device(test_lm::host_options());
  auto probe = std::make_shared<test_lm::FakeProbe>();
  int calls = 0;
  CreateOptions o;
  o.kv_type = KvType::kFp16Int8;
  CHECK(has(qwen3_dense_family(fake_blocks(probe, &calls)).create(*dev, open, o).status(), "is not offered on " + dev->info().arch));
  CHECK_EQ(calls, 0);
}
