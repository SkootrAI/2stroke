// Host tests for the Hugging Face folder reader: files and shards (hf_folder), family and number formats (hf_detect),
// the tensor plan (tensor_plan). All folders are synthetic, with small sizes and the Qwen3-8B layouts, but
// for the last test, which reads a real Qwen3-0.6B folder and SKIPs unless TWOSTROKE_QWEN06_DIR points at one.
#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "core/sha256.h"
#include "core/test.h"
#include "server/json.h"
#include "weights/hf_detect.h"
#include "weights/hf_folder.h"
#include "weights/pack.h"
#include "weights/sw2.h"
#include "weights/tensor_plan.h"

using namespace ts;
using namespace ts::weights;

namespace {

// Temporary folder, removed at the end.
class TempDir {
 public:
  TempDir() {
    const char* d = std::getenv("TMPDIR");
    std::string t = std::string(d && *d ? d : "/tmp") + "/2stroke_hf_XXXXXX";
    REQUIRE(::mkdtemp(&t[0]) != nullptr);
    path = t;
  }
  ~TempDir() { remove_all(path); }
  static void remove_all(const std::string& p) {
    if (DIR* d = ::opendir(p.c_str())) {
      while (const dirent* e = ::readdir(d)) {
        const std::string n = e->d_name;
        if (n == "." || n == "..") continue;
        struct stat st;
        const std::string q = p + "/" + n;
        if (::lstat(q.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) remove_all(q);
        else ::unlink(q.c_str());
      }
      ::closedir(d);
    }
    ::rmdir(p.c_str());
  }
  std::string path;
};

void write_file(const std::string& path, const std::string& bytes) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

struct T {
  std::string dtype;
  std::vector<int64_t> shape;
  std::string data;
};
using Tensors = std::map<std::string, T>;

size_t dtype_size(const std::string& d) { return st_dtype_size(*parse_st_dtype(d)); }

// Finite, positive, different everywhere.
T make(const std::string& dtype, const std::vector<int64_t>& shape, uint32_t seed) {
  T t{dtype, shape, {}};
  size_t n = 1;
  for (int64_t d : shape) n *= static_cast<size_t>(d);
  for (size_t i = 0; i < n; ++i) {
    const uint32_t v = seed * 7919 + static_cast<uint32_t>(i) * 31;
    if (dtype == "F32") {
      const float f = 0.5f + static_cast<float>(v % 1000) / 1000;
      t.data.append(reinterpret_cast<const char*>(&f), 4);
    } else if (dtype == "U8") {
      t.data += static_cast<char>(v & 0xff);
    } else if (dtype == "F8_E4M3") {
      t.data += static_cast<char>(v % 0x7f);
    } else if (dtype_size(dtype) == 2) {
      const uint16_t b = static_cast<uint16_t>(0x3c00 + v % 0x200);
      t.data.append(reinterpret_cast<const char*>(&b), 2);
    } else {
      t.data.append(dtype_size(dtype), '\1');
    }
  }
  return t;
}

std::string st_file(const Tensors& tensors, const std::string& extra_header = "") {
  std::string header = "{\"__metadata__\":{\"format\":\"pt\"}" + extra_header, data;
  for (const auto& kv : tensors) {
    header += "," + json::quote(kv.first) + ":{\"dtype\":\"" + kv.second.dtype + "\",\"shape\":[";
    for (size_t i = 0; i < kv.second.shape.size(); ++i) header += (i ? "," : "") + std::to_string(kv.second.shape[i]);
    header += "],\"data_offsets\":[" + std::to_string(data.size()) + ",";
    data += kv.second.data;
    header += std::to_string(data.size()) + "]}";
  }
  header += "}";
  std::string out(8, '\0');
  for (int i = 0; i < 8; ++i) out[i] = static_cast<char>((header.size() >> (8 * i)) & 0xff);
  return out + header + data;
}

// A small model: every text and tensor can be changed before it is written or detected.
struct Model {
  int D = 32, layers = 2, H = 4, G = 2, hd = 16, F = 48, V = 40;
  bool tied = false;
  json::Value config, generation;
  std::string quant;  // text, "" = no file
  Tensors tensors;

  explicit Model(bool nvfp4 = false, bool tie = false) : tied(tie) {
    config = json::Value::object();
    config.set("architectures", json::Array{json::Value("Qwen3ForCausalLM")});
    config.set("model_type", "qwen3");
    config.set("hidden_size", D);
    config.set("num_hidden_layers", layers);
    config.set("num_attention_heads", H);
    config.set("num_key_value_heads", G);
    config.set("head_dim", hd);
    config.set("intermediate_size", F);
    config.set("vocab_size", V);
    config.set("max_position_embeddings", 512);
    config.set("rms_norm_eps", 1e-6);
    config.set("rope_theta", 1000000);
    config.set("tie_word_embeddings", tie);
    config.set("bos_token_id", 3);
    config.set("eos_token_id", 5);
    config.set("hidden_act", "silu");
    config.set("attention_bias", false);
    config.set("attention_dropout", 0.0);
    config.set("rope_scaling", nullptr);
    config.set("sliding_window", nullptr);
    config.set("use_sliding_window", false);
    config.set("max_window_layers", layers);
    config.set("initializer_range", 0.02);
    config.set("use_cache", true);
    config.set("transformers_version", "4.51.0");
    config.set("torch_dtype", "bfloat16");
    generation = json::Value::object();
    generation.set("eos_token_id", json::Array{json::Value(5), json::Value(3)});
    generation.set("bos_token_id", 3);
    generation.set("pad_token_id", 3);
    generation.set("do_sample", true);
    generation.set("temperature", 0.6);
    generation.set("top_k", 20);
    generation.set("top_p", 0.95);

    uint32_t seed = 1;
    auto bf16 = [&](const std::string& n, std::vector<int64_t> s) { tensors[n + ".weight"] = make("BF16", s, seed++); };
    auto lin = [&](const std::string& n, int64_t out, int64_t in) {
      if (!nvfp4) return bf16(n, {out, in});
      tensors[n + ".weight"] = make("U8", {out, in / 2}, seed++);
      tensors[n + ".weight_scale"] = make("F8_E4M3", {out, in / 16}, seed++);
      tensors[n + ".weight_scale_2"] = make("F32", {}, seed++);
      tensors[n + ".input_scale"] = make("F32", {}, seed++);
    };
    bf16("model.embed_tokens", {V, D});
    bf16("model.norm", {D});
    if (!tie) bf16("lm_head", {V, D});
    for (int l = 0; l < layers; ++l) {
      const std::string p = "model.layers." + std::to_string(l) + ".";
      bf16(p + "input_layernorm", {D});
      bf16(p + "post_attention_layernorm", {D});
      bf16(p + "self_attn.q_norm", {hd});
      bf16(p + "self_attn.k_norm", {hd});
      lin(p + "self_attn.q_proj", H * hd, D);
      lin(p + "self_attn.k_proj", G * hd, D);
      lin(p + "self_attn.v_proj", G * hd, D);
      lin(p + "self_attn.o_proj", D, H * hd);
      lin(p + "mlp.gate_proj", F, D);
      lin(p + "mlp.up_proj", F, D);
      lin(p + "mlp.down_proj", D, F);
      if (nvfp4) {
        tensors[p + "self_attn.k_proj.k_scale"] = make("F32", {}, seed++);
        tensors[p + "self_attn.v_proj.v_scale"] = make("F32", {}, seed++);
      }
    }
    if (nvfp4) {
      quant = R"({"producer":{"name":"modelopt","version":"0.35.0"},"quantization":{"quant_algo":"NVFP4",)"
              R"("kv_cache_quant_algo":"FP8","group_size":16,"exclude_modules":["lm_head"]}})";
      json::Array types;
      for (int l = 0; l < layers; ++l) types.emplace_back("full_attention");
      config.set("layer_types", types);
      config.set("quantization_config", quantization_config());
    }
  }

  static json::Value quantization_config() {
    auto r = json::parse(
        R"({"config_groups":{"group_0":{"input_activations":{"dynamic":false,"num_bits":4,"type":"float","group_size":16},)"
        R"("weights":{"dynamic":false,"num_bits":4,"type":"float","group_size":16},"targets":["Linear"]}},)"
        R"("ignore":["lm_head"],"quant_algo":"NVFP4","kv_cache_scheme":{"dynamic":false,"num_bits":8,"type":"float"},)"
        R"("producer":{"name":"modelopt","version":"0.35.0"},"quant_method":"modelopt"})");
    REQUIRE(r.is_ok());
    return *r;
  }

  // An NVFP4 model as the compressed-tensors layout stores it.
  Model& compressed_tensors() {
    Tensors out;
    for (auto& kv : tensors) {
      std::string n = kv.first;
      T t = kv.second;
      auto ends = [&](const char* e) { return n.size() > std::strlen(e) && n.compare(n.size() - std::strlen(e), std::string::npos, e) == 0; };
      if (ends(".k_scale") || ends(".v_scale")) continue;
      if (ends(".weight") && t.dtype == "U8") n = n.substr(0, n.size() - 7) + ".weight_packed";
      if (ends(".weight_scale_2")) n = n.substr(0, n.size() - 15) + ".weight_global_scale", t.shape = {1};
      if (ends(".input_scale")) n = n.substr(0, n.size() - 12) + ".input_global_scale", t.shape = {1};
      out[n] = t;
    }
    tensors = out;
    quant.clear();
    config.set("quantization_config", ct_config());
    config.set("dtype", "bfloat16");
    return *this;
  }
  // The published checkpoint's object, as in its config.json.
  static json::Value ct_config() {
    auto r = json::parse(
        R"({"config_groups":{"group_0":{"format":"nvfp4-pack-quantized","input_activations":{"actorder":null,"block_structure":null,)"
        R"("dynamic":"local","group_size":16,"num_bits":4,"observer":"mse","observer_kwargs":{},"strategy":"tensor_group","symmetric":true,)"
        R"("type":"float"},"output_activations":null,"targets":["Linear"],"weights":{"actorder":null,"block_structure":null,"dynamic":false,)"
        R"("group_size":16,"num_bits":4,"observer":"mse","observer_kwargs":{},"strategy":"tensor_group","symmetric":true,"type":"float"}}},)"
        R"("format":"nvfp4-pack-quantized","global_compression_ratio":null,"ignore":["lm_head"],"kv_cache_scheme":null,)"
        R"("quant_method":"compressed-tensors","quantization_status":"compressed","sparsity_config":{},"transform_config":{},)"
        R"("version":"0.11.1.a20250917"})");
    REQUIRE(r.is_ok());
    return *r;
  }

  T& t(const std::string& name) {
    REQUIRE(tensors.count(name));
    return tensors[name];
  }

  void write_texts(const std::string& dir) const {
    write_file(dir + "/config.json", json::serialize(config));
    if (!generation.is_null()) write_file(dir + "/generation_config.json", json::serialize(generation));
    if (!quant.empty())  // tests may give the inner object alone
      write_file(dir + "/hf_quant_config.json",
                 quant.rfind("{\"quant_algo\"", 0) == 0 ? "{\"quantization\":" + quant + "}" : quant);
    write_file(dir + "/tokenizer.json", "{}");
    write_file(dir + "/tokenizer_config.json", "{}");
  }
  void write_single(const std::string& dir) const {
    write_texts(dir);
    write_file(dir + "/model.safetensors", st_file(tensors));
  }
};

constexpr const char* kS1 = "model-00001-of-00002.safetensors";
constexpr const char* kS2 = "model-00002-of-00002.safetensors";

// Two shards; layer 1 is split over both, as in the real checkpoints. `index` may be edited before write().
struct Sharded {
  Tensors shard[2];
  json::Value index = json::Value::object();

  explicit Sharded(const Model& m) {
    size_t bytes = 0, i = 0;
    json::Value map = json::Value::object();
    for (const auto& kv : m.tensors) {
      const int s = i++ < m.tensors.size() / 2 ? 0 : 1;
      shard[s].insert(kv);
      map.set(kv.first, s ? kS2 : kS1);
      bytes += kv.second.data.size();
    }
    json::Value meta = json::Value::object();
    meta.set("total_size", static_cast<int64_t>(bytes));
    meta.set("total_parameters", 123);
    index.set("metadata", meta);
    index.set("weight_map", map);
  }
  void write(const std::string& dir) const {
    write_file(dir + "/model.safetensors.index.json", json::serialize(index));
    write_file(dir + "/" + kS1, st_file(shard[0]));
    write_file(dir + "/" + kS2, st_file(shard[1]));
  }
};

DetectOptions untested() {
  DetectOptions o;
  o.allow_untested = true;
  return o;
}

// The error of `s` has this code and mentions every part.
#define CHECK_REFUSED(status, want_code, ...) check_refused(__FILE__, __LINE__, status, want_code, {__VA_ARGS__})
void check_refused(const char* file, int line, const Status& s, StatusCode code, std::vector<std::string> parts) {
  if (s.is_ok()) return test::report_failure(file, line, "accepted, but must be refused");
  if (s.code() != code)
    test::report_failure(file, line, std::string("wrong code: ") + s.to_string());
  for (const std::string& p : parts)
    if (s.message().find(p) == std::string::npos)
      test::report_failure(file, line, "message without '" + p + "': " + s.message());
  for (char c : s.message())
    if (c < 0x20 || c > 0x7e) return test::report_failure(file, line, "raw control or non-ASCII byte in: " + s.message());
}

constexpr StatusCode kBad = StatusCode::kInvalidArgument;
constexpr StatusCode kNoSupport = StatusCode::kUnimplemented;
constexpr StatusCode kRange = StatusCode::kOutOfRange;
constexpr StatusCode kTooBig = StatusCode::kResourceExhausted;
constexpr StatusCode kMissing = StatusCode::kNotFound;

Status open_status(const std::string& dir, const HfLimits& limits = HfLimits()) {
  HfFolder f;
  return f.open(dir, limits);
}

// Open + detect of a model written as one file.
Status detect_status(const Model& m, const DetectOptions& o = untested()) {
  TempDir d;
  m.write_single(d.path);
  HfFolder f;
  Status s = f.open(d.path);
  if (!s.is_ok()) return s;
  auto r = detect_hf_model(f, o);
  return r.is_ok() ? Status::ok() : r.status();
}

Status detect_changed(bool nvfp4, const std::function<void(Model&)>& change) {
  Model m(nvfp4);
  change(m);
  return detect_status(m);
}
Status with_config(const std::string& key, json::Value v) {
  return detect_changed(false, [&](Model& m) { m.config.set(key, std::move(v)); });
}
void erase_key(json::Value& obj, const std::string& key) {
  auto& o = obj.as_object();
  for (size_t i = 0; i < o.size(); ++i)
    if (o[i].key == key) {
      o.erase(o.begin() + static_cast<long>(i));
      return;
    }
  REQUIRE(false);
}

// Keeps the image; checks order, bounds and that every byte of every item is written exactly once.
class MemorySink final : public PlanSink {
 public:
  Status begin(const TensorPlan& plan) override {
    ++begun;
    image.assign(static_cast<size_t>(plan.total_bytes), '\0');
    return Status::ok();
  }
  Status write(const PlanItem& item, uint64_t offset, const uint8_t* bytes, size_t n) override {
    if (offset < end || offset < item.offset || offset + n > item.offset + item.nbytes || n == 0)
      return internal_error("bad piece");
    largest = std::max(largest, n);
    image.replace(static_cast<size_t>(offset), n, reinterpret_cast<const char*>(bytes), n);
    end = offset + n;
    written += n;
    return Status::ok();
  }
  Status finish() override {
    ++finished;
    return Status::ok();
  }
  std::string image;
  uint64_t end = 0, written = 0;
  size_t largest = 0;
  int begun = 0, finished = 0;
};

void check_plan(const TensorPlan& plan, size_t piece) {
  MemorySink sink;
  Status s = run_plan(plan, &sink, piece);
  if (!s.is_ok()) return test::report_failure(__FILE__, __LINE__, s.to_string());
  uint64_t bytes = 0, prev = 0;
  for (const PlanItem& i : plan.items) {
    CHECK_EQ(i.offset % TensorPlan::kAlign, 0u);
    CHECK(i.offset >= prev);
    prev = i.offset + i.nbytes;
    bytes += i.nbytes;
    CHECK_EQ(i.nbytes, i.src->nbytes);
    CHECK_EQ(i.rows * i.row_bytes, i.nbytes);
    CHECK(std::memcmp(sink.image.data() + i.offset, i.src->data, static_cast<size_t>(i.nbytes)) == 0);
  }
  CHECK_EQ(prev, plan.total_bytes);
  CHECK_EQ(sink.written, bytes);
  CHECK_LE(sink.largest, piece);
  CHECK_EQ(sink.begun, 1);
  CHECK_EQ(sink.finished, 1);
}

}  // namespace

// ---- accepted folders ------------------------------------------------------------------------------------

TEST(hf_single_file_bf16) {
  Model m;
  TempDir d;
  m.write_single(d.path);
  write_file(d.path + "/README.md", "ignored");
  HfFolder f;
  Status s = f.open(d.path);
  CHECK_EQ(s.to_string(), "OK");
  REQUIRE(s.is_ok());
  CHECK_EQ(f.shard_count(), 1u);
  CHECK_EQ(f.tensors().all().size(), m.tensors.size());
  CHECK(f.text_file("tokenizer.json").find("/tokenizer.json") != std::string::npos);
  CHECK_EQ(f.text_file("vocab.json"), "");
  auto r = detect_hf_model(f, untested());
  CHECK_EQ(r.status().to_string(), "OK");
  REQUIRE(r.is_ok());
  CHECK_EQ(r->family, "qwen3");
  CHECK_EQ(r->config.hidden_size, 32);
  CHECK_EQ(r->config.head_dim, 16);
  CHECK_NEAR(r->config.rope_theta, 1e6, 0);
  CHECK_EQ(r->generation.eos_token_ids.size(), 2u);
  CHECK_EQ(r->generation.top_k, 20);
  CHECK(!r->quant.present);
  CHECK(!r->tied_head);
  CHECK(!r->tested);
  CHECK(r->profile == nullptr);
  CHECK_EQ(r->formats, format_bit(NumberFormat::kBF16));
  CHECK_EQ(r->plan.items.size(), m.tensors.size());
  CHECK_EQ(r->plan.matrices.size(), 2u + 7u * 2u);
  const PlanItem* q = r->plan.find(TensorRole::kQProj, 1);
  REQUIRE(q != nullptr);
  CHECK_EQ(q->src->name, "model.layers.1.self_attn.q_proj.weight");
  CHECK_EQ(q->rows, 64u);
  CHECK_EQ(q->row_bytes, 64u);
  CHECK(r->plan.find(TensorRole::kQProj, 2) == nullptr);
  for (size_t piece : {128u, 1000u, 1u << 20}) check_plan(r->plan, piece);
}

TEST(hf_sharded) {
  Model m;
  TempDir d;
  m.write_texts(d.path);
  Sharded(m).write(d.path);
  HfFolder f;
  Status s = f.open(d.path);
  CHECK_EQ(s.to_string(), "OK");
  REQUIRE(s.is_ok());
  CHECK_EQ(f.shard_count(), 2u);
  auto r = detect_hf_model(f, untested());
  REQUIRE(r.is_ok());
  check_plan(r->plan, 1 << 16);
  // The mappings stay valid after the files are gone.
  ::unlink((d.path + "/" + kS1).c_str());
  check_plan(r->plan, 1 << 16);
}

TEST(hf_sizes_are_values) {
  // Not H * hd == D, and another number of everything.
  Model m;
  CHECK_NE(m.H * m.hd, m.D);
  CHECK_EQ(detect_status(m).to_string(), "OK");
  // Layers as a value.
  m.config.set("num_hidden_layers", 1);
  for (auto it = m.tensors.begin(); it != m.tensors.end();)
    it = it->first.find(".layers.1.") != std::string::npos ? m.tensors.erase(it) : std::next(it);
  CHECK_EQ(detect_status(m).to_string(), "OK");
}

TEST(hf_nvfp4) {
  Model m(true);
  TempDir d;
  m.write_single(d.path);
  HfFolder f;
  REQUIRE(f.open(d.path).is_ok());
  CHECK_EQ(m.tensors.size(), 2u * 34u + 3u);  // Tensor count of the Qwen3-8B layout
  auto r = detect_hf_model(f, untested());
  CHECK_EQ(r.status().to_string(), "OK");
  REQUIRE(r.is_ok());
  CHECK(r->quant.present && r->quant.kv_fp8);
  CHECK_EQ(r->formats, format_bit(NumberFormat::kBF16) | format_bit(NumberFormat::kNVFP4));
  const PlanMatrix* g = r->plan.matrix(TensorRole::kGateProj, 1);
  REQUIRE(g != nullptr);
  CHECK(g->format.kind == NumberFormat::kNVFP4);
  CHECK_EQ(g->format.out, 48);
  CHECK_EQ(g->format.in, 32);
  CHECK_EQ(g->format.group, 16);
  CHECK_EQ(g->format.scales->describe(), "F8_E4M3[48, 2]");
  CHECK_EQ(g->format.describe(),
           "NVFP4 [48, 32] group 16 (weight U8[48, 16], weight_scale F8_E4M3[48, 2], weight_scale_2 F32[], "
           "input_scale F32[])");
  CHECK(r->plan.matrix(TensorRole::kHead, -1)->format.kind == NumberFormat::kBF16);
  for (TensorPart p : {TensorPart::kValues, TensorPart::kScales, TensorPart::kGlobalScale, TensorPart::kInputScale,
                       TensorPart::kKvScale})
    CHECK(r->plan.find(TensorRole::kVProj, 0, p) != nullptr);
  CHECK_EQ(r->plan.items.size(), m.tensors.size());  // all placed: a pack keeps them
  check_plan(r->plan, 256);

  // Either quantization config alone is enough.
  m.quant.clear();
  CHECK_EQ(detect_status(m).to_string(), "OK");
  erase_key(m.config, "quantization_config");
  m.quant = R"({"quant_algo":"NVFP4","kv_cache_quant_algo":"FP8","group_size":16,"exclude_modules":["lm_head"]})";
  CHECK_EQ(detect_status(m).to_string(), "OK");
}

TEST(hf_nvfp4_compressed_tensors) {
  Model m(true);
  m.compressed_tensors();
  TempDir d;
  m.write_single(d.path);
  HfFolder f;
  REQUIRE(f.open(d.path).is_ok());
  auto r = detect_hf_model(f, untested());
  CHECK_EQ(r.status().to_string(), "OK");
  REQUIRE(r.is_ok());
  CHECK_EQ(m.tensors.size(), 2u * 32u + 3u);  // as the 8B: 32 a layer, no KV scales
  CHECK(r->quant.present && !r->quant.kv_fp8);
  CHECK(r->quant.layout == Nvfp4Layout::kCompressedTensors);
  CHECK_EQ(r->formats, format_bit(NumberFormat::kBF16) | format_bit(NumberFormat::kNVFP4));
  const PlanMatrix* g = r->plan.matrix(TensorRole::kGateProj, 1);
  REQUIRE(g != nullptr);
  CHECK(g->format.kind == NumberFormat::kNVFP4 && g->format.layout == Nvfp4Layout::kCompressedTensors);
  CHECK_EQ(g->format.out, 48);
  CHECK_EQ(g->format.in, 32);
  CHECK_EQ(g->format.values->name, "model.layers.1.mlp.gate_proj.weight_packed");
  CHECK_EQ(g->format.describe(),
           "NVFP4 [48, 32] group 16 (weight_packed U8[48, 16], weight_scale F8_E4M3[48, 2], weight_global_scale F32[1], "
           "input_global_scale F32[1])");
  float stored;
  std::memcpy(&stored, g->format.global_scale->data, 4);
  CHECK_EQ(g->format.nvfp4_scale(), 1.0f / stored);
  CHECK(r->plan.matrix(TensorRole::kHead, -1)->format.kind == NumberFormat::kBF16);
  CHECK_EQ(r->plan.items.size(), m.tensors.size());  // all placed: a pack keeps them
  check_plan(r->plan, 256);
  // Optional keys may be missing, and the group may leave its format to the outer one.
  auto ok = [](const std::function<void(json::Value&)>& change) {
    return detect_changed(true, [&](Model& x) {
      x.compressed_tensors();
      json::Value v = Model::ct_config();
      change(v);
      x.config.set("quantization_config", v);
    });
  };
  for (const char* key : {"kv_cache_scheme", "sparsity_config", "transform_config", "global_compression_ratio", "version"})
    CHECK_EQ(ok([&](json::Value& v) { erase_key(v, key); }).to_string(), "OK");
  for (const char* key : {"sparsity_config", "transform_config"})
    CHECK_EQ(ok([&](json::Value& v) { v.set(key, nullptr); }).to_string(), "OK");
  CHECK_EQ(ok([](json::Value& v) { v.find("config_groups")->as_object()[0].value.set("format", nullptr); }).to_string(), "OK");
  // another layer_types, torch_dtype and dtype keys are both fine
  CHECK_EQ(detect_changed(true, [](Model& x) { x.compressed_tensors(); erase_key(x.config, "torch_dtype"); }).to_string(), "OK");
}

TEST(hf_refuses_compressed_tensors) {
  const std::string q = "model.layers.1.self_attn.q_proj";
  auto with = [](const std::function<void(Model&)>& change) {
    return detect_changed(true, [&](Model& m) {
      m.compressed_tensors();
      change(m);
    });
  };
  auto scalar = [](float f, std::vector<int64_t> shape) {
    T t{"F32", shape, std::string(4, '\0')};
    std::memcpy(&t.data[0], &f, 4);
    return t;
  };
  // Tensors.
  for (const char* c : {".weight_scale", ".weight_global_scale", ".input_global_scale"})
    CHECK_REFUSED(with([&](Model& m) { m.tensors.erase(q + c); }), kNoSupport, q, "without all NVFP4 companions");
  CHECK_REFUSED(with([&](Model& m) { m.tensors.erase(q + ".weight_packed"); }), kMissing, q);
  CHECK_REFUSED(with([&](Model& m) { m.tensors[q + ".weight_packed"] = make("I8", {64, 16}, 1); }), kNoSupport, q, "not U8");
  CHECK_REFUSED(with([&](Model& m) { m.tensors[q + ".weight_packed"] = make("U8", {64, 32}, 1); }), kNoSupport, q);
  CHECK_REFUSED(with([&](Model& m) { m.tensors[q + ".weight_scale"] = make("F8_E4M3", {64, 4}, 1); }), kNoSupport, q);
  CHECK_REFUSED(with([&](Model& m) { m.tensors[q + ".weight"] = make("U8", {64, 16}, 1); }), kNoSupport, q, "two layouts");
  CHECK_REFUSED(with([&](Model& m) { m.tensors[q + ".weight_scale_2"] = scalar(1, {}); }), kNoSupport, q, "two layouts");
  for (const char* c : {".weight_global_scale", ".input_global_scale"}) {
    CHECK_REFUSED(with([&](Model& m) { m.tensors[q + c] = scalar(1, {}); }), kNoSupport, q + c, "F32[1]");
    CHECK_REFUSED(with([&](Model& m) { m.tensors[q + c] = make("F32", {2}, 1); }), kNoSupport, q + c, "F32[1]");
    CHECK_REFUSED(with([&](Model& m) { m.tensors[q + c] = make("BF16", {1}, 1); }), kNoSupport, q + c, "F32[1]");
    for (float f : {0.0f, -1.0f, INFINITY, NAN}) CHECK_REFUSED(with([&](Model& m) { m.tensors[q + c] = scalar(f, {1}); }), kBad, c, "finite and above 0");
  }
  for (float f : {1e-39f, 3e38f})  // its reciprocal is not a normal number
    CHECK_REFUSED(with([&](Model& m) { m.tensors[q + ".weight_global_scale"] = scalar(f, {1}); }), kBad, "weight_global_scale", "normal");
  CHECK_REFUSED(with([&](Model& m) { m.tensors["model.layers.0.self_attn.q_proj.weight_zero_point"] = make("I8", {1}, 1); }), kNoSupport, "weight_zero_point");
  CHECK_REFUSED(with([&](Model& m) { m.tensors["model.layers.0.self_attn.k_proj.k_scale"] = scalar(1, {1}); }), kNoSupport, "k_scale");
  // Mixed precision: the config says NVFP4 for a matrix that is not, and the other way round.
  CHECK_REFUSED(with([&](Model& m) {
                  for (const char* c : {".weight_packed", ".weight_scale", ".weight_global_scale", ".input_global_scale"}) m.tensors.erase(q + c);
                  m.tensors[q + ".weight"] = make("BF16", {64, 32}, 1);
                }), kBad, q, "says NVFP4 for it");
  // A folder of one layout with the config of the other, and the two files together.
  CHECK_REFUSED(with([](Model& m) { m.config.set("quantization_config", Model::quantization_config()); }), kBad, "compressed-tensors layout", "modelopt");
  CHECK_REFUSED(detect_changed(true, [](Model& m) { m.quant.clear(); m.config.set("quantization_config", Model::ct_config()); }), kBad, "modelopt layout", "compressed-tensors");
  CHECK_REFUSED(with([](Model& m) { m.quant = R"({"quant_algo":"NVFP4","exclude_modules":["lm_head"]})"; }), kBad, "modelopt layout", "compressed-tensors");
  CHECK_REFUSED(with([](Model& m) { erase_key(m.config, "quantization_config"); }), kBad, "no quantization config");
  // The config: every key that could change what the weights mean.
  auto qc = [&](const std::function<void(json::Value&)>& change) {
    return with([&](Model& m) {
      json::Value v = Model::ct_config();
      change(v);
      m.config.set("quantization_config", v);
    });
  };
  auto group = [](json::Value& v) -> json::Value& { return v.find("config_groups")->as_object()[0].value; };
  CHECK_REFUSED(qc([](json::Value& v) { v.set("format", "float-quantized"); }), kNoSupport, "'format'", "float-quantized", "nvfp4-pack-quantized");
  CHECK_REFUSED(qc([](json::Value& v) { v.set("format", "mxfp4-pack-quantized"); }), kNoSupport, "mxfp4");
  CHECK_REFUSED(qc([](json::Value& v) { erase_key(v, "format"); }), kBad, "'format'");
  CHECK_REFUSED(qc([](json::Value& v) { v.set("quantization_status", "frozen"); }), kNoSupport, "quantization_status", "frozen");
  CHECK_REFUSED(qc([](json::Value& v) { v.set("bits", 4); }), kNoSupport, "'bits'");
  CHECK_REFUSED(qc([](json::Value& v) { v.set("kv_cache_scheme", json::Value::object()).set("num_bits", 8); }), kNoSupport, "kv_cache_scheme");
  CHECK_REFUSED(qc([](json::Value& v) { v.set("kv_cache_scheme", "fp8"); }), kNoSupport, "kv_cache_scheme", "fp8");
  for (const char* key : {"sparsity_config", "transform_config"})
    CHECK_REFUSED(qc([&](json::Value& v) {
                    json::Value o = json::Value::object();
                    o.set("format", "sparse-bitmask");
                    v.set(key, o);
                  }), kNoSupport, key, "sparse-bitmask");
  CHECK_REFUSED(qc([](json::Value& v) { v.find("config_groups")->set("group_1", 1); }), kNoSupport, "2 config_groups");
  CHECK_REFUSED(qc([&](json::Value& v) { group(v).set("targets", json::Array{json::Value("re:.*mlp.*")}); }), kNoSupport, "targets", "re:.*mlp.*");
  CHECK_REFUSED(qc([&](json::Value& v) { group(v).set("format", "pack-quantized"); }), kNoSupport, "pack-quantized");
  CHECK_REFUSED(qc([&](json::Value& v) { group(v).set("output_activations", 1); }), kNoSupport, "output_activations");
  CHECK_REFUSED(qc([&](json::Value& v) { group(v).set("input_activations", nullptr); }), kBad, "input_activations");
  CHECK_REFUSED(qc([&](json::Value& v) { group(v).set("x", 1); }), kNoSupport, "'x'");
  for (const char* side : {"weights", "input_activations"}) {
    auto s = [&](const char* key, json::Value to) { return qc([&](json::Value& v) { group(v).find(side)->set(key, to); }); };
    CHECK_REFUSED(s("num_bits", 8), kNoSupport, side, "num_bits");
    CHECK_REFUSED(s("type", "int"), kNoSupport, side, "'type'");
    CHECK_REFUSED(s("symmetric", false), kNoSupport, side, "symmetric");
    CHECK_REFUSED(s("group_size", 32), kNoSupport, side, "group_size", "32");
    CHECK_REFUSED(s("strategy", "channel"), kNoSupport, side, "strategy", "channel");
    CHECK_REFUSED(s("actorder", "weight"), kNoSupport, side, "actorder", "weight");
    CHECK_REFUSED(s("block_structure", json::Array{json::Value(1)}), kNoSupport, side, "block_structure");
    CHECK_REFUSED(s("zp_dtype", "torch.int8"), kNoSupport, side, "zp_dtype");
    CHECK_REFUSED(s("dynamic", true), kNoSupport, side, "dynamic");
  }
  CHECK_REFUSED(qc([&](json::Value& v) { group(v).find("input_activations")->set("dynamic", false); }), kNoSupport, "dynamic", "local");
  CHECK_REFUSED(qc([](json::Value& v) { v.set("ignore", json::Array{json::Value("re:.*lm_head")}); }), kBad, "lm_head", "says NVFP4");
  CHECK_REFUSED(qc([&](json::Value& v) { v.set("ignore", json::Array{json::Value("lm_head"), json::Value(q)}); }), kBad, q, "excludes it");
  CHECK_REFUSED(qc([](json::Value& v) { v.set("ignore", json::Array{json::Value("lm_head"), json::Value("vision")}); }), kNoSupport, "'vision'");
  CHECK_REFUSED(qc([](json::Value& v) { v.set("quant_method", "compressed_tensors"); }), kNoSupport, "compressed_tensors", "compressed-tensors");
}

// The config texts of nvidia/Qwen3-8B-NVFP4, rebuilt byte for byte: their SHA-256 values are listed in the notes.
TEST(hf_published_nvfp4_configs) {
  const std::string quant = R"({
    "producer": {
        "name": "modelopt",
        "version": "0.35.0"
    },
    "quantization": {
        "quant_algo": "NVFP4",
        "kv_cache_quant_algo": "FP8",
        "group_size": 16,
        "exclude_modules": [
            "lm_head"
        ]
    }
})";
  const std::string generation = R"({
  "bos_token_id": 151643,
  "do_sample": true,
  "eos_token_id": [
    151645,
    151643
  ],
  "pad_token_id": 151643,
  "temperature": 0.6,
  "top_k": 20,
  "top_p": 0.95,
  "transformers_version": "4.53.1"
}
)";
  std::string types;
  for (int l = 0; l < 36; ++l) types += std::string(l ? ",\n" : "") + "        \"full_attention\"";
  const std::string config = R"({
    "architectures": [
        "Qwen3ForCausalLM"
    ],
    "attention_bias": false,
    "attention_dropout": 0.0,
    "bos_token_id": 151643,
    "eos_token_id": 151645,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 4096,
    "initializer_range": 0.02,
    "intermediate_size": 12288,
    "layer_types": [
)" + types + R"(
    ],
    "max_position_embeddings": 40960,
    "max_window_layers": 36,
    "model_type": "qwen3",
    "num_attention_heads": 32,
    "num_hidden_layers": 36,
    "num_key_value_heads": 8,
    "rms_norm_eps": 1e-06,
    "rope_scaling": null,
    "rope_theta": 1000000,
    "sliding_window": null,
    "tie_word_embeddings": false,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.53.1",
    "use_cache": true,
    "use_sliding_window": false,
    "vocab_size": 151936,
    "quantization_config": {
        "config_groups": {
            "group_0": {
                "input_activations": {
                    "dynamic": false,
                    "num_bits": 4,
                    "type": "float",
                    "group_size": 16
                },
                "weights": {
                    "dynamic": false,
                    "num_bits": 4,
                    "type": "float",
                    "group_size": 16
                },
                "targets": [
                    "Linear"
                ]
            }
        },
        "ignore": [
            "lm_head"
        ],
        "quant_algo": "NVFP4",
        "kv_cache_scheme": {
            "dynamic": false,
            "num_bits": 8,
            "type": "float"
        },
        "producer": {
            "name": "modelopt",
            "version": "0.35.0"
        },
        "quant_method": "modelopt"
    }
})";
  CHECK_EQ(config.size(), 2679u);
  CHECK_EQ(Sha256::hex(Sha256::of(config.data(), config.size())), "3442fb5c8fa88d838108bdb7b2ffdba7811d39741759644ac06b4787f5e8346a");
  CHECK_EQ(Sha256::hex(Sha256::of(quant.data(), quant.size())), "a7338e63f043d3173377a8aae3796db939243d2727e15a324fe2bd9371b2cae6");
  CHECK_EQ(Sha256::hex(Sha256::of(generation.data(), generation.size())), "0419e3a8fd1ead1af64a9861a404179d26867fd2e9f98d562d4e5303f6705a8e");
  // All three pass; the only thing this list of one tensor lacks is the rest of the model.
  const uint8_t b[2] = {};
  StTensor t;
  t.name = "model.norm.weight";
  t.dtype = StDType::kBF16;
  t.shape = {1};
  t.nbytes = 2;
  t.data = b;
  auto list = TensorList::make({t});
  REQUIRE(list.is_ok());
  CHECK_REFUSED(detect_hf_model(config, quant, generation, *list, untested()).status(), kMissing,
                "model.embed_tokens.weight");
}

TEST(hf_mixed_formats_per_matrix) {
  // One excluded matrix stays BF16, the head is F32, a norm is F32.
  Model m(true);
  const std::string base = "model.layers.0.mlp.up_proj";
  for (const char* s : {".weight", ".weight_scale", ".weight_scale_2", ".input_scale"}) m.tensors.erase(base + s);
  m.tensors[base + ".weight"] = make("BF16", {48, 32}, 99);
  m.tensors["lm_head.weight"] = make("F32", {40, 32}, 98);
  m.tensors["model.norm.weight"] = make("F32", {32}, 97);
  erase_key(m.config, "quantization_config");
  m.quant = R"({"quant_algo":"NVFP4","kv_cache_quant_algo":"FP8","exclude_modules":["lm_head",")" + base + "\"]}";
  TempDir d;
  m.write_single(d.path);
  HfFolder f;
  REQUIRE(f.open(d.path).is_ok());
  auto r = detect_hf_model(f, untested());
  CHECK_EQ(r.status().to_string(), "OK");
  REQUIRE(r.is_ok());
  CHECK(r->plan.matrix(TensorRole::kUpProj, 0)->format.kind == NumberFormat::kBF16);
  CHECK(r->plan.matrix(TensorRole::kUpProj, 1)->format.kind == NumberFormat::kNVFP4);
  CHECK(r->plan.matrix(TensorRole::kHead, -1)->format.kind == NumberFormat::kF32);
  check_plan(r->plan, 4096);
}

TEST(hf_tied_head) {
  Model no_head(false, true);
  CHECK_EQ(detect_status(no_head).to_string(), "OK");
  Model equal(false, true);
  equal.tensors["lm_head.weight"] = equal.t("model.embed_tokens.weight");
  TempDir d;
  equal.write_single(d.path);
  HfFolder f;
  REQUIRE(f.open(d.path).is_ok());
  auto r = detect_hf_model(f, untested());
  REQUIRE(r.is_ok());
  CHECK(r->tied_head);
  CHECK(r->plan.find(TensorRole::kHead, -1) == nullptr);
  CHECK(r->plan.find(TensorRole::kEmbedding, -1) != nullptr);
  REQUIRE(r->plan.skipped.size() == 1u);
  CHECK_EQ(r->plan.skipped[0]->name, "lm_head.weight");
  CHECK_EQ(r->plan.items.size(), equal.tensors.size() - 1);
  check_plan(r->plan, 4096);
  // One bit differs, in the last byte.
  equal.t("lm_head.weight").data.back() ^= 1;
  CHECK_REFUSED(detect_status(equal), kBad, "tie_word_embeddings", "lm_head", "not the same bytes");
  // Same values, another format.
  equal.tensors["lm_head.weight"] = make("F32", {40, 32}, 1);
  CHECK_REFUSED(detect_status(equal), kBad, "lm_head (F32", "model.embed_tokens (BF16");
  // Tied, but only the head is stored.
  Model only_head(false, true);
  only_head.tensors["lm_head.weight"] = only_head.t("model.embed_tokens.weight");
  only_head.tensors.erase("model.embed_tokens.weight");
  CHECK_REFUSED(detect_status(only_head), kMissing, "model.embed_tokens.weight");
  // Not tied and no head.
  CHECK_REFUSED(detect_changed(false, [](Model& m) { m.tensors.erase("lm_head.weight"); }), kMissing, "lm_head.weight");
  // Tied NVFP4 model without a head: the exclude entry for it is fine.
  Model q(true, true);
  CHECK_EQ(detect_status(q).to_string(), "OK");
}

TEST(hf_profiles) {
  Model m;
  CHECK_REFUSED(detect_status(m, DetectOptions()), kNoSupport, "qwen3", "2 layers of width 32", "BF16",
                "no known model has this config", "allow_untested");
  HfProfile p{"small", {32, 2, 4, 2, 16, 48, 40, 512, 1e-6, 1e6, false, 3, 5}, format_bit(NumberFormat::kBF16)};
  DetectOptions o;
  o.profiles = {&p, 1};
  CHECK_EQ(detect_status(m, o).to_string(), "OK");
  // The profile covers BF16 only.
  CHECK_REFUSED(detect_status(Model(true), o), kNoSupport, "NVFP4", "the config is that of small", "tested models: small");
  p.tested_formats |= format_bit(NumberFormat::kNVFP4);
  CHECK_EQ(detect_status(Model(true), o).to_string(), "OK");
  // So do the norms: their number format is part of what was measured.
  Model norms;
  norms.tensors["model.norm.weight"] = make("F32", {32}, 1);
  p.tested_formats = format_bit(NumberFormat::kBF16);
  CHECK_REFUSED(detect_status(norms, o), kNoSupport, "BF16, F32", "the config is that of small");
  p.tested_formats |= format_bit(NumberFormat::kF32);
  CHECK_EQ(detect_status(norms, o).to_string(), "OK");
  // Formats of single devices.
  p.tested_formats = format_bit(NumberFormat::kBF16);
  const uint32_t both = format_bit(NumberFormat::kBF16) | format_bit(NumberFormat::kNVFP4);
  const HfTestedRun runs[] = {{both, Nvfp4Layout::kModelOpt, "gfx1"},
                              {both, Nvfp4Layout::kModelOpt, "gfx2"},
                              {format_bit(NumberFormat::kF32), Nvfp4Layout::kNone, "gfx3"}};
  p.runs = runs;
  p.num_runs = 3;
  CHECK_EQ(detect_status(Model(true), o).to_string(), "OK");
  {
    auto detect = [&](const Model& x, TempDir& d, HfFolder& f) {
      x.write_single(d.path);
      REQUIRE(f.open(d.path).is_ok());
      return detect_hf_model(f, o);
    };
    TempDir d1, d2;
    HfFolder f1, f2;
    auto t = detect(Model(true), d1, f1);
    REQUIRE(t.is_ok());
    CHECK(t->tested);
    REQUIRE(t->tested_archs.size() == 2u);
    CHECK_EQ(t->tested_archs[1], "gfx2");
    CHECK_EQ(check_tested_on(*t, "gfx1", false).to_string(), "OK");
    CHECK_EQ(check_tested_on(*t, "gfx2", false).to_string(), "OK");
    CHECK_REFUSED(check_tested_on(*t, "gfx3", false), kNoSupport, "small", "gfx1, gfx2", "gfx3", "allow_untested");
    CHECK_EQ(check_tested_on(*t, "gfx3", true).to_string(), "OK");
    auto plain = detect(Model(), d2, f2);  // BF16: every device
    REQUIRE(plain.is_ok());
    CHECK(plain->tested && plain->tested_archs.empty());
    CHECK_EQ(check_tested_on(*plain, "gfx3", false).to_string(), "OK");
  }
  // The other layout of the same formats has no run of its own.
  {
    Model ct(true);
    ct.compressed_tensors();
    CHECK_REFUSED(detect_status(ct, o), kNoSupport, "NVFP4", "compressed-tensors layout", "the config is that of small");
    const HfTestedRun own[] = {{both, Nvfp4Layout::kCompressedTensors, "gfx9"}};
    p.runs = own;
    p.num_runs = 1;
    CHECK_EQ(detect_status(ct, o).to_string(), "OK");
    CHECK_REFUSED(detect_status(Model(true), o), kNoSupport, "modelopt layout");
    p.runs = runs;
    p.num_runs = 3;
  }
  CHECK_REFUSED(detect_status(norms, o), kNoSupport, "BF16, F32");  // no run has the two together
  // Every field counts: a base model has the same sizes and another end token.
  p.config.eos_token_id = 6;
  CHECK_REFUSED(detect_status(m, o), kNoSupport, "no known model");
  // The built-in list includes Qwen3-8B (with 5 NVFP4 runs), Qwen3.5, Gemma 4, SenseNova-Loop, and Inkling 2 Mini.
  REQUIRE(builtin_profiles().size >= 5u);
  REQUIRE(builtin_profiles().data[0].num_runs == 5u);
  for (Nvfp4Layout l : {Nvfp4Layout::kModelOpt, Nvfp4Layout::kCompressedTensors})
    for (const char* arch : {"gfx1201", "gfx1151"}) {
      int n = 0;
      for (size_t i = 0; i < builtin_profiles().data[0].num_runs; ++i) {
        const HfTestedRun& r = builtin_profiles().data[0].runs[i];
        n += r.formats == both && r.layout == l && std::string(r.arch) == arch;
      }
      CHECK_EQ(n, 1);
    }
  {
    int n = 0;
    for (size_t i = 0; i < builtin_profiles().data[0].num_runs; ++i) {
      const HfTestedRun& r = builtin_profiles().data[0].runs[i];
      n += r.formats == both && r.layout == Nvfp4Layout::kModelOpt && std::string(r.arch) == "sm_120";
    }
    CHECK_EQ(n, 1);
  }
}

// ---- refused: files ----------------------------------------------------------------------------------------

TEST(hf_refuses_missing_and_odd_files) {
  CHECK_REFUSED(open_status(""), kBad, "empty path");
  CHECK_REFUSED(open_status("/no/such/folder"), StatusCode::kIoError, "/no/such/folder");
  Model m;
  {
    TempDir d;
    write_file(d.path + "/f", "x");
    CHECK_REFUSED(open_status(d.path + "/f"), StatusCode::kIoError, "directory");
    CHECK_REFUSED(open_status(d.path), kMissing, "config.json");
  }
  auto with = [&](const std::function<void(const std::string&)>& change, const HfLimits& limits = HfLimits()) {
    TempDir d;
    m.write_single(d.path);
    change(d.path);
    return open_status(d.path, limits);
  };
  auto rm = [](const std::string& name) { return [name](const std::string& d) { ::unlink((d + "/" + name).c_str()); }; };
  CHECK_EQ(with([](const std::string&) {}).to_string(), "OK");
  CHECK_REFUSED(with(rm("config.json")), kMissing, "config.json");
  CHECK_REFUSED(with(rm("tokenizer.json")), kMissing, "tokenizer.json");
  CHECK_EQ(with(rm("generation_config.json")).to_string(), "OK");
  CHECK_REFUSED(with(rm("model.safetensors")), kMissing, "no weight file", "model.safetensors");
  CHECK_REFUSED(with([&](const std::string& d) {
                  rm("model.safetensors")(d);
                  write_file(d + "/pytorch_model.bin", "x");
                  write_file(d + "/m.gguf", "x");
                }), kMissing, "m.gguf, pytorch_model.bin", "supported");
  CHECK_REFUSED(with([](const std::string& d) { write_file(d + "/other.safetensors", "x"); }), kBad,
                "model.safetensors, other.safetensors", "no index");
  CHECK_REFUSED(with([](const std::string& d) {
                  ::rename((d + "/model.safetensors").c_str(), (d + "/weights.safetensors").c_str());
                }), kBad, "weights.safetensors", "model.safetensors");
  CHECK_REFUSED(with([](const std::string& d) { write_file(d + "/other.safetensors.index.json", "{}"); }), kBad,
                "other.safetensors.index.json");
  CHECK_REFUSED(with([](const std::string& d) { write_file(d + "/config.json", ""); }), kBad, "config.json: empty");
  CHECK_REFUSED(with([](const std::string& d) { write_file(d + "/hf_quant_config.json", ""); }), kBad, "hf_quant_config.json");

  // Not regular files. A pipe must not block.
  auto pipe_at = [](const std::string& name) {
    return [name](const std::string& d) {
      ::unlink((d + "/" + name).c_str());
      REQUIRE(::mkfifo((d + "/" + name).c_str(), 0600) == 0);
    };
  };
  for (const char* n : {"config.json", "model.safetensors", "tokenizer.json", "vocab.json", "generation_config.json"})
    CHECK_REFUSED(with(pipe_at(n)), kBad, n, "regular file");
  CHECK_REFUSED(with([&](const std::string& d) {
                  rm("config.json")(d);
                  ::mkdir((d + "/config.json").c_str(), 0700);
                }), kBad, "config.json", "regular file");

  // Symlinks: inside is fine, out of the folder is not, whether relative, absolute, or through a link.
  auto link_at = [](const std::string& name, const std::string& target) {
    return [=](const std::string& d) {
      ::unlink((d + "/" + name).c_str());
      REQUIRE(::symlink(target.c_str(), (d + "/" + name).c_str()) == 0);
    };
  };
  CHECK_EQ(with([&](const std::string& d) {
             ::rename((d + "/config.json").c_str(), (d + "/real").c_str());
             link_at("config.json", "real")(d);
           }).to_string(), "OK");
  for (const char* n : {"config.json", "model.safetensors", "tokenizer.json", "merges.txt"}) {
    CHECK_REFUSED(with(link_at(n, "/etc/passwd")), kBad, n, "symlink out of", "/etc/passwd");
    CHECK_REFUSED(with(link_at(n, "../../etc/passwd")), kBad, n);
    CHECK_REFUSED(with(link_at(n, "/dev/zero")), kBad, n, "symlink out of");
    CHECK_REFUSED(with(link_at(n, "nowhere")), kBad, n, "broken link");
    CHECK_REFUSED(with(link_at(n, n)), kBad, n, "broken link");
  }
  // A sibling folder whose name starts with the folder's name is outside.
  {
    TempDir d;
    m.write_single(d.path);
    const std::string sibling = d.path + "x";
    ::mkdir(sibling.c_str(), 0700);
    write_file(sibling + "/config.json", "{}");
    link_at("config.json", sibling + "/config.json")(d.path);
    CHECK_REFUSED(open_status(d.path), kBad, "symlink out of");
    TempDir::remove_all(sibling);
  }
  // The folder itself may be a link.
  {
    TempDir d;
    m.write_single(d.path);
    const std::string l = d.path + "l";
    REQUIRE(::symlink(d.path.c_str(), l.c_str()) == 0);
    CHECK_EQ(open_status(l).to_string(), "OK");
    ::unlink(l.c_str());
  }

  // Limits.
  HfLimits lim;
  lim.max_config_bytes = 64;
  CHECK_REFUSED(with([](const std::string&) {}, lim), kTooBig, "config.json", "64");
  lim = HfLimits();
  lim.max_tokenizer_bytes = 1;
  CHECK_REFUSED(with([](const std::string&) {}, lim), kTooBig, "tokenizer.json");
  lim = HfLimits();
  lim.max_dir_entries = 3;
  CHECK_REFUSED(with([](const std::string&) {}, lim), kTooBig, "3 directory entries");
  lim = HfLimits();
  lim.max_header_bytes = 100;
  CHECK_REFUSED(with([](const std::string&) {}, lim), kTooBig, "headers", "100");
  lim = HfLimits();
  lim.max_tensors = 4;
  CHECK_REFUSED(with([](const std::string&) {}, lim), kTooBig, "4 tensors");
  // Very many JSON values are refused before they are parsed.
  CHECK_REFUSED(with([](const std::string& d) {
                  std::string h = "{\"a\":[" + std::string(4000000, '0');
                  for (size_t i = 7; i < h.size(); i += 2) h[i] = ',';
                  h += "]}";
                  std::string b(8, '\0');
                  for (int i = 0; i < 8; ++i) b[i] = static_cast<char>((h.size() >> (8 * i)) & 0xff);
                  write_file(d + "/model.safetensors", b + h);
                }), kTooBig, "model.safetensors", "131072 tensors");
}

TEST(hf_refuses_bad_safetensors) {
  Model m;
  auto with_bytes = [&](const std::string& bytes) {
    TempDir d;
    m.write_texts(d.path);
    write_file(d.path + "/model.safetensors", bytes);
    return open_status(d.path);
  };
  auto with_header = [&](const std::string& h, size_t data = 8) {
    std::string b(8, '\0');
    for (int i = 0; i < 8; ++i) b[i] = static_cast<char>((h.size() >> (8 * i)) & 0xff);
    return with_bytes(b + h + std::string(data, '\0'));
  };
  const std::string good = st_file(m.tensors);
  CHECK_EQ(with_bytes(good).to_string(), "OK");
  CHECK_REFUSED(with_bytes(""), kBad, "model.safetensors: 0 bytes");
  CHECK_REFUSED(with_bytes("abc"), kBad, "too small");
  CHECK_REFUSED(with_bytes(good.substr(0, good.size() - 1)), kRange, "outside");
  CHECK_REFUSED(with_bytes(good + "x"), kBad, "1 bytes after the last tensor");
  CHECK_REFUSED(with_bytes(std::string(8, '\xff') + "{}"), kBad, "header length");
  CHECK_REFUSED(with_header("{}", 0), kBad, "no tensors");
  CHECK_REFUSED(with_header("{\"a\":{\"dtype\":\"Q4_K\",\"shape\":[8],\"data_offsets\":[0,8]}}"), kBad, "'Q4_K'", "'a'");
  CHECK_REFUSED(with_header("{\"a\":{\"dtype\":\"U8\",\"shape\":[8],\"data_offsets\":[0,8]},"
                            "\"a\":{\"dtype\":\"U8\",\"shape\":[8],\"data_offsets\":[0,8]}}"), kBad, "duplicate key");
  CHECK_REFUSED(with_header("{\"a\":{\"dtype\":\"U8\",\"shape\":[8],\"data_offsets\":[0,8]},"
                            "\"b\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[4,8]}}"), kBad, "overlaps");
  CHECK_REFUSED(with_header("{\"a\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[4,8]}}"), kBad, "hole");
  CHECK_REFUSED(with_header("{\"a\":{\"dtype\":\"U8\",\"shape\":[4611686018427387904,4],\"data_offsets\":[0,8]}}"), kBad,
                "overflow");
  CHECK_REFUSED(with_header("{\"a\":{\"dtype\":\"U8\",\"shape\":[-8],\"data_offsets\":[0,8]}}"), kBad, "shape");
  CHECK_REFUSED(with_header("{\"a\":{\"dtype\":\"U8\",\"shape\":[1e1],\"data_offsets\":[0,8]}}"), kBad, "shape");
  CHECK_REFUSED(with_header("{\"a\":{\"dtype\":\"F32\",\"shape\":[8],\"data_offsets\":[0,8]}}"), kBad, "needs 32");
  // Names that would spoil a log or a file name.
  CHECK_REFUSED(with_header("{\"a\\u0000b\":{\"dtype\":\"U8\",\"shape\":[8],\"data_offsets\":[0,8]}}"), kBad, "a?b");
  CHECK_REFUSED(with_header("{\"a\\n\\u001b\":{\"dtype\":\"XX\",\"shape\":[8],\"data_offsets\":[0,8]}}"), kBad, "a??");
  CHECK_REFUSED(with_header("{\"" + std::string(300, 'n') + "\":{\"dtype\":\"U8\",\"shape\":[8],\"data_offsets\":[0,8]}}"),
                kBad, "longer than 256");
}

TEST(hf_refuses_bad_index) {
  Model m;
  auto with = [&](const std::function<void(Sharded&)>& change, const HfLimits& limits = HfLimits()) {
    TempDir d;
    m.write_texts(d.path);
    Sharded s(m);
    change(s);
    s.write(d.path);
    return open_status(d.path, limits);
  };
  const std::string first = m.tensors.begin()->first, last = m.tensors.rbegin()->first;
  CHECK_EQ(with([](Sharded&) {}).to_string(), "OK");
  auto map = [](Sharded& s) -> json::Value& { return *s.index.find("weight_map"); };
  // Entry without the tensor, tensor without an entry, entry with the wrong shard, tensor in two shards.
  CHECK_REFUSED(with([&](Sharded& s) { map(s).set("ghost.weight", kS1); }), kBad, "ghost.weight", kS1);
  CHECK_REFUSED(with([&](Sharded& s) { erase_key(map(s), first); }), kBad, first, "not in the index");
  CHECK_REFUSED(with([&](Sharded& s) { map(s).set(first, kS2); }), kBad, first, kS1, kS2);
  CHECK_REFUSED(with([&](Sharded& s) { s.shard[1][first] = s.shard[0][first]; }), kBad, first, "two shards");
  CHECK_REFUSED(with([&](Sharded& s) {
                  s.shard[0].erase(first);
                }), kBad, first, "does not have it");
  // Total size.
  CHECK_REFUSED(with([&](Sharded& s) { s.index.find("metadata")->set("total_size", 17); }), kBad, "17");
  CHECK_REFUSED(with([&](Sharded& s) { s.index.find("metadata")->set("total_size", -1); }), kBad, "total_size");
  CHECK_REFUSED(with([&](Sharded& s) { s.index.find("metadata")->set("total_size", 1.5); }), kBad, "total_size");
  CHECK_REFUSED(with([&](Sharded& s) { s.index.find("metadata")->set("what", 1); }), kBad, "metadata.what", "total_size");
  CHECK_REFUSED(with([&](Sharded& s) { s.index.set("metadata", 1); }), kBad, "metadata", "number");
  CHECK_EQ(with([&](Sharded& s) { erase_key(s.index, "metadata"); }).to_string(), "OK");
  CHECK_REFUSED(with([&](Sharded& s) { s.index.set("extra", 1); }), kBad, "'extra'", "weight_map");
  CHECK_REFUSED(with([&](Sharded& s) { erase_key(s.index, "weight_map"); }), kBad, "weight_map");
  CHECK_REFUSED(with([&](Sharded& s) { s.index.set("weight_map", json::Value::array()); }), kBad, "weight_map", "array");
  CHECK_REFUSED(with([&](Sharded& s) { s.index.set("weight_map", json::Value::object()); }), kBad, "empty");
  CHECK_REFUSED(with([&](Sharded& s) { map(s).set(first, 1); }), kBad, first, "not a string");
  CHECK_REFUSED(with([&](Sharded& s) { map(s).set(first, "gone.safetensors"); }), kMissing, "gone.safetensors");
  // Paths and odd names.
  for (const char* bad : {"../x.safetensors", "/etc/x.safetensors", "a/b.safetensors", "..", "", ".x.safetensors",
                          "x.bin", "x\\y.safetensors", "x .safetensors", "x\n.safetensors", "\xc3\xa9.safetensors",
                          "./model-00001-of-00002.safetensors", "CON:.safetensors"})
    CHECK_REFUSED(with([&](Sharded& s) { map(s).set(first, bad); }), kBad, first, "is not a shard file name");
  CHECK_REFUSED(with([&](Sharded& s) { map(s).set(first, std::string("a\0.safetensors", 14)); }), kBad, "a?.safetensors");
  CHECK_REFUSED(with([&](Sharded& s) { map(s).set(first, std::string(300, 'a') + ".safetensors"); }), kBad, "shard file");
  // Limits.
  HfLimits lim;
  lim.max_shards = 1;
  CHECK_REFUSED(with([](Sharded&) {}, lim), kTooBig, "1 shards");
  lim = HfLimits();
  lim.max_index_bytes = 100;
  CHECK_REFUSED(with([](Sharded&) {}, lim), kTooBig, "index.json");
  lim = HfLimits();
  lim.max_tensors = 5;
  CHECK_REFUSED(with([](Sharded&) {}, lim), kTooBig);
  lim = HfLimits();
  const std::string first_file = st_file(Sharded(m).shard[0]);
  lim.max_header_bytes = static_cast<uint8_t>(first_file[0]) + 256u * static_cast<uint8_t>(first_file[1]);  // one header
  CHECK_REFUSED(with([](Sharded&) {}, lim), kTooBig, "headers");
  CHECK_REFUSED(parse_hf_index("{\"weight_map\":{\"a\":\"x.safetensors\",\"a\":\"x.safetensors\"}}").status(), kBad,
                "duplicate key");
  CHECK_REFUSED(parse_hf_index("[]").status(), kBad, "object");
  CHECK_REFUSED(parse_hf_index("{").status(), kBad, "JSON");

  // Files beside the index.
  TempDir d;
  m.write_texts(d.path);
  Sharded s(m);
  s.write(d.path);
  write_file(d.path + "/model.safetensors", st_file(m.tensors));
  CHECK_REFUSED(open_status(d.path), kBad, "does not name: model.safetensors");
  ::unlink((d.path + "/model.safetensors").c_str());
  // A shard that is a link to the other one has the same tensors.
  ::unlink((d.path + "/" + kS2).c_str());
  REQUIRE(::symlink(kS1, (d.path + "/" + kS2).c_str()) == 0);
  CHECK_REFUSED(open_status(d.path), kBad, "two shards");
  // A shard outside.
  ::unlink((d.path + "/" + kS2).c_str());
  TempDir other;
  write_file(other.path + "/x", st_file(s.shard[1]));
  REQUIRE(::symlink((other.path + "/x").c_str(), (d.path + "/" + kS2).c_str()) == 0);
  CHECK_REFUSED(open_status(d.path), kBad, kS2, "symlink out of");
  // A broken second shard is found.
  ::unlink((d.path + "/" + kS2).c_str());
  write_file(d.path + "/" + kS2, st_file(s.shard[1]) + "x");
  CHECK_REFUSED(open_status(d.path), kBad, kS2, "after the last tensor");
}

// ---- refused: config -----------------------------------------------------------------------------------------

TEST(hf_refuses_other_families) {
  CHECK_REFUSED(with_config("model_type", "llama"), kNoSupport, "llama", "qwen3");
  CHECK_REFUSED(with_config("model_type", 3), kNoSupport, "model_type (3)");
  CHECK_REFUSED(with_config("architectures", json::Array{json::Value("Qwen3MoeForCausalLM")}), kNoSupport,
                "Qwen3MoeForCausalLM", "do not name the same");
  CHECK_REFUSED(with_config("architectures", json::Array{json::Value("Qwen3ForCausalLM"), json::Value("X")}), kNoSupport);
  CHECK_REFUSED(with_config("architectures", "Qwen3ForCausalLM"), kNoSupport);
  CHECK_REFUSED(detect_changed(false, [](Model& m) {
                  m.config.set("model_type", "inkling2");
                  m.config.set("architectures", json::Array{json::Value("InklingForCausalLM")});
                }), kNoSupport, "inkling2", "InklingForCausalLM", "is not a supported family", "Qwen3ForCausalLM");
  CHECK_REFUSED(detect_changed(false, [](Model& m) { erase_key(m.config, "model_type"); }), kNoSupport, "no key");
  CHECK_REFUSED(detect_changed(false, [](Model& m) { erase_key(m.config, "architectures"); }), kNoSupport, "no key");
  // The labels of Qwen3 with the tensors of something else.
  CHECK_REFUSED(detect_changed(false, [](Model& m) {
                  for (int l = 0; l < 2; ++l) m.tensors.erase("model.layers." + std::to_string(l) + ".self_attn.q_norm.weight");
                }), kMissing, "q_norm.weight");
  CHECK_REFUSED(detect_changed(false, [](Model& m) { m.tensors["model.layers.0.mlp.experts.0.up_proj.weight"] = make("BF16", {4, 4}, 1); }),
                kNoSupport, "experts.0.up_proj.weight BF16[4, 4]", "1 tensors");
}

TEST(hf_refuses_config_keys_and_kinds) {
  CHECK_REFUSED(with_config("quantum_heads", 5), kNoSupport, "unknown key 'quantum_heads' = 5", "hidden_size", "rope_theta");
  CHECK_REFUSED(with_config("x\ny", "\x1b[0m"), kNoSupport, "x?y");
  // Every required key, one at a time.
  for (const char* key : {"hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim",
                          "intermediate_size", "vocab_size", "max_position_embeddings", "rms_norm_eps", "rope_theta",
                          "tie_word_embeddings", "hidden_act", "attention_bias"})
    CHECK_REFUSED(detect_changed(false, [&](Model& m) { erase_key(m.config, key); }), kBad, std::string("'") + key + "'");
  // Every key with a kind it does not have.
  const Model sample;
  for (const json::Member& k : sample.config.as_object()) {
    if (k.key == "model_type" || k.key == "architectures") continue;  // above
    CHECK_REFUSED(with_config(k.key, json::Value::array()), kBad, "'" + k.key + "' is []", "supported: ");
  }
  CHECK_REFUSED(with_config("hidden_size", 32.5), kBad, "'hidden_size' is 32.5", "integer");
  CHECK_REFUSED(with_config("hidden_size", "32"), kBad, "integer");
  CHECK_REFUSED(with_config("hidden_size", uint64_t(1) << 63), kBad, "integer");
  CHECK_REFUSED(with_config("hidden_size", nullptr), kBad, "null");
  CHECK_EQ(with_config("rope_theta", 1000000.0).to_string(), "OK");
  CHECK_EQ(with_config("eos_token_id", nullptr).to_string(), "OK");
  // Sizes that make no sense.
  for (const char* key : {"hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim",
                          "intermediate_size", "vocab_size", "max_position_embeddings"})
    for (int64_t v : {int64_t{0}, int64_t{-1}, int64_t{1} << 40, INT64_MAX, INT64_MIN})
      CHECK_REFUSED(with_config(key, v), kRange, std::string("'") + key + "' is " + std::to_string(v), "supported");
  CHECK_REFUSED(with_config("num_hidden_layers", 1000), kMissing, "model.layers.2.");
  CHECK_REFUSED(with_config("num_hidden_layers", 1), kNoSupport, "11 tensors", "model.layers.1.");
  CHECK_REFUSED(with_config("num_key_value_heads", 3), kBad, "multiple");
  CHECK_REFUSED(with_config("head_dim", 15), kBad, "even");
  for (double v : {0.0, -1e-6, 0.5, 1e300}) CHECK_REFUSED(with_config("rms_norm_eps", v), kRange, "rms_norm_eps");
  for (double v : {0.0, 1.0, -5.0, 1e300}) CHECK_REFUSED(with_config("rope_theta", v), kRange, "rope_theta");
  CHECK_REFUSED(with_config("eos_token_id", 40), kRange, "'eos_token_id' is 40", "39");
  CHECK_REFUSED(with_config("bos_token_id", -1), kRange, "bos_token_id");
  // Values that would need other math.
  CHECK_REFUSED(with_config("hidden_act", "gelu"), kNoSupport, "\"gelu\"", "\"silu\"");
  CHECK_REFUSED(with_config("attention_bias", true), kNoSupport, "attention_bias");
  CHECK_REFUSED(with_config("attention_dropout", 0.1), kNoSupport, "attention_dropout");
  CHECK_REFUSED(with_config("use_sliding_window", true), kNoSupport, "use_sliding_window");
  CHECK_REFUSED(with_config("sliding_window", 4096), kBad, "'sliding_window' is 4096");
  CHECK_REFUSED(with_config("rope_scaling", json::Value::object()), kBad, "'rope_scaling' is {}", "null");
  CHECK_REFUSED(with_config("layer_types", json::Array{json::Value("full_attention")}), kBad, "1 entries for 2 layers");
  CHECK_REFUSED(with_config("layer_types", json::Array{json::Value("full_attention"), json::Value("linear")}), kNoSupport,
                "\"linear\"");
  // Not JSON, not an object, too deep, a number out of range, a duplicate key.
  auto text = [](const std::string& config) {
    Model m;
    TempDir d;
    m.write_single(d.path);
    write_file(d.path + "/config.json", config);
    HfFolder f;
    Status s = f.open(d.path);
    return s.is_ok() ? detect_hf_model(f, untested()).status() : s;
  };
  CHECK_REFUSED(text("{"), kBad, "config.json");
  CHECK_REFUSED(text("[]"), kBad, "config.json", "array");
  CHECK_REFUSED(text(std::string(100, '[')), kTooBig, "nesting");
  CHECK_REFUSED(text("{\"rope_theta\":1e999}"), kBad, "config.json");
  CHECK_REFUSED(text("{\"rope_theta\":NaN}"), kBad, "config.json");
  CHECK_REFUSED(text("{\"a\":1,\"a\":1}"), kBad, "duplicate key");
}

TEST(hf_refuses_generation_config) {
  auto with = [](const std::string& key, json::Value v) {
    return detect_changed(false, [&](Model& m) { m.generation.set(key, std::move(v)); });
  };
  CHECK_REFUSED(with("typical_p", 0.5), kNoSupport, "generation_config.json", "typical_p", "supported: 1");
  CHECK_REFUSED(with("sampler_seeds", 0.5), kNoSupport, "unknown key", "sampler_seeds", "top_p");
  CHECK_REFUSED(with("eos_token_id", 40), kRange, "eos_token_id", "40");
  CHECK_REFUSED(with("eos_token_id", json::Array{json::Value(1), json::Value(1)}), kBad, "twice");
  CHECK_REFUSED(with("eos_token_id", json::Array{json::Value("x")}), kBad, "integers");
  CHECK_REFUSED(with("eos_token_id", json::Value::array()), kBad, "0 entries");
  CHECK_REFUSED(with("eos_token_id", json::Array(17, json::Value(1))), kBad, "17 entries");
  CHECK_REFUSED(with("pad_token_id", -2), kRange, "pad_token_id");
  CHECK_REFUSED(with("temperature", -1), kRange, "temperature");
  CHECK_REFUSED(with("temperature", 1e30), kRange, "temperature");
  CHECK_REFUSED(with("top_p", 0), kRange, "top_p");
  CHECK_REFUSED(with("top_p", 1.5), kRange, "top_p");
  CHECK_REFUSED(with("top_k", -1), kRange, "top_k");
  CHECK_REFUSED(with("top_k", 1000000), kRange, "top_k");
  CHECK_REFUSED(with("top_k", 1.5), kBad, "top_k");
  CHECK_REFUSED(with("do_sample", 1), kBad, "do_sample");
  CHECK_EQ(with("eos_token_id", 5).to_string(), "OK");
  CHECK_EQ(with("pad_token_id", nullptr).to_string(), "OK");
  CHECK_REFUSED(with("repetition_penalty", 0), kRange, "repetition_penalty");
  CHECK_REFUSED(with("repetition_penalty", 11), kRange, "repetition_penalty");
  CHECK_REFUSED(with("repetition_penalty", "x"), kBad, "repetition_penalty");
  CHECK_REFUSED(with("min_p", 1.1), kRange, "min_p");
  CHECK_REFUSED(with("presence_penalty", -3), kRange, "presence_penalty");
  CHECK_REFUSED(with("frequency_penalty", 2.5), kRange, "frequency_penalty");
  CHECK_REFUSED(with("max_new_tokens", 0), kRange, "max_new_tokens");
  CHECK_REFUSED(with("num_beams", 4), kNoSupport, "num_beams", "supported: 1");
  CHECK_REFUSED(with("no_repeat_ngram_size", 3), kNoSupport, "no_repeat_ngram_size");
  CHECK_REFUSED(with("penalty_alpha", 0.6), kNoSupport, "penalty_alpha");
}

// The sampling keys a model card may use are defaults, not errors.
TEST(hf_generation_sampling_keys) {
  Model m;
  auto detect = [&] {
    auto list = [&] {
      std::vector<StTensor> ts;
      for (const auto& kv : m.tensors) {
        StTensor t;
        t.name = kv.first;
        t.dtype = *parse_st_dtype(kv.second.dtype);
        t.shape = kv.second.shape;
        t.nbytes = kv.second.data.size();
        t.data = reinterpret_cast<const uint8_t*>(kv.second.data.data());
        ts.push_back(t);
      }
      return std::move(TensorList::make(std::move(ts))).value();
    }();
    auto r = detect_hf_model(json::serialize(m.config), "", json::serialize(m.generation), list, untested());
    CHECK_EQ(r.status().to_string(), "OK");
    REQUIRE(r.is_ok());
    return r->generation;
  };
  HfGeneration g = detect();
  CHECK(!g.repetition_penalty && !g.min_p && !g.presence_penalty && !g.frequency_penalty && !g.max_new_tokens);
  m.generation.set("repetition_penalty", 1.05);
  m.generation.set("min_p", 0.01);
  m.generation.set("presence_penalty", 1.5);
  m.generation.set("frequency_penalty", -0.5);
  m.generation.set("max_new_tokens", 2048);
  m.generation.set("num_beams", 1);
  m.generation.set("typical_p", 1.0);
  m.generation.set("no_repeat_ngram_size", 0);
  m.generation.set("penalty_alpha", nullptr);
  m.generation.set("use_cache", true);
  g = detect();
  CHECK_EQ(*g.repetition_penalty, 1.05);
  CHECK_EQ(*g.min_p, 0.01);
  CHECK_EQ(*g.presence_penalty, 1.5);
  CHECK_EQ(*g.frequency_penalty, -0.5);
  CHECK_EQ(*g.max_new_tokens, 2048);
  m.generation.set("repetition_penalty", nullptr);
  CHECK(!detect().repetition_penalty);
}

// models--ORG--NAME/{blobs/HASH, snapshots/REVISION/file -> ../../blobs/HASH}
TEST(hf_download_cache) {
  struct Cache {
    TempDir d;
    std::string repo, blobs, snap;
    int n = 0;
    explicit Cache(const std::string& name = "models--Org--Small") {
      repo = d.path + "/" + name;
      blobs = repo + "/blobs";
      ::mkdir(repo.c_str(), 0700);
      ::mkdir(blobs.c_str(), 0700);
      ::mkdir((repo + "/snapshots").c_str(), 0700);
      snap = repo + "/snapshots/0123abc";
      ::mkdir(snap.c_str(), 0700);
      Model m;
      m.write_single(snap);
      for (const char* f : {"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"}) {
        const std::string hash = std::string(n % 2 ? 63 : 39, 'a') + std::to_string(n);
        ++n;
        REQUIRE(::rename((snap + "/" + f).c_str(), (blobs + "/" + hash).c_str()) == 0);
        link(f, "../../blobs/" + hash);
      }
    }
    void link(const std::string& f, const std::string& target) {
      ::unlink((snap + "/" + f).c_str());
      REQUIRE(::symlink(target.c_str(), (snap + "/" + f).c_str()) == 0);
    }
  };
  {
    Cache c;
    HfFolder f;
    CHECK_EQ(f.open(c.snap).to_string(), "OK");
    auto r = detect_hf_model(f, untested());
    CHECK_EQ(r.status().to_string(), "OK");
    CHECK(f.text_file("tokenizer.json").find("/blobs/") != std::string::npos);
    // through a link to the snapshot, and with an absolute link to the blob
    REQUIRE(::symlink(c.snap.c_str(), (c.d.path + "/l").c_str()) == 0);
    CHECK_EQ(open_status(c.d.path + "/l").to_string(), "OK");
    char real[4096];
    REQUIRE(::realpath((c.snap + "/config.json").c_str(), real) != nullptr);
    c.link("config.json", real);
    CHECK_EQ(open_status(c.snap).to_string(), "OK");
  }
  // Everything else a link can do is refused.
  const std::string hash(40, 'b');
  for (const char* f : {"config.json", "tokenizer.json", "model.safetensors"}) {
    Cache c;
    auto refused = [&](const std::string& target) {
      c.link(f, target);
      CHECK_REFUSED(open_status(c.snap), kBad, f, "symlink out of");
    };
    refused("/etc/passwd");
    write_file(c.repo + "/loose", "{}");
    refused("../../loose");                       // in the cache, not a blob
    write_file(c.blobs + "/not-a-hash", "{}");
    refused("../../blobs/not-a-hash");
    write_file(c.blobs + "/" + hash + ".incomplete", "{}");
    refused("../../blobs/" + hash + ".incomplete");
    ::mkdir((c.blobs + "/sub").c_str(), 0700);
    write_file(c.blobs + "/sub/" + hash, "{}");
    refused("../../blobs/sub/" + hash);
    ::mkdir((c.repo + "/snapshots/other").c_str(), 0700);
    write_file(c.repo + "/snapshots/other/" + f, "{}");
    refused(std::string("../other/") + f);        // another revision
    ::mkdir((c.d.path + "/models--Org--Other").c_str(), 0700);
    ::mkdir((c.d.path + "/models--Org--Other/blobs").c_str(), 0700);
    write_file(c.d.path + "/models--Org--Other/blobs/" + hash, "{}");
    refused("../../../models--Org--Other/blobs/" + hash);  // another model
    write_file(c.d.path + "/outside", "{}");
    REQUIRE(::symlink("../../outside", (c.blobs + "/" + hash).c_str()) == 0);
    refused("../../blobs/" + hash);               // a blob that is a link out of the cache
    ::unlink((c.blobs + "/" + hash).c_str());
    ::mkdir((c.blobs + "/" + hash).c_str(), 0700);
    c.link(f, "../../blobs/" + hash);
    CHECK_REFUSED(open_status(c.snap), kBad, f, "regular file");
    c.link(f, "../../blobs/" + std::string(40, 'c'));
    CHECK_REFUSED(open_status(c.snap), kBad, f, "broken link");
  }
  {
    Cache c;  // blobs is itself a link
    REQUIRE(::rename(c.blobs.c_str(), (c.d.path + "/elsewhere").c_str()) == 0);
    REQUIRE(::symlink("../elsewhere", c.blobs.c_str()) == 0);
    CHECK_REFUSED(open_status(c.snap), kBad, "symlink out of");
  }
  {
    Cache c("small");  // not the cache's layout
    CHECK_REFUSED(open_status(c.snap), kBad, "symlink out of");
  }
  {
    Cache c;
    REQUIRE(::rename((c.repo + "/snapshots").c_str(), (c.repo + "/snaps").c_str()) == 0);
    CHECK_REFUSED(open_status(c.repo + "/snaps/0123abc"), kBad, "symlink out of");
  }
}

// ---- refused: tensors and number formats --------------------------------------------------------------------

TEST(hf_refuses_tensors) {
  const std::string p = "model.layers.1.";
  // Every tensor missing, one at a time.
  const Model sample;
  for (const auto& kv : sample.tensors)
    CHECK_REFUSED(detect_changed(false, [&](Model& m) { m.tensors.erase(kv.first); }), kMissing, kv.first);
  // Every tensor with one more element in its first dimension.
  for (const auto& kv : sample.tensors) {
    std::vector<int64_t> s = kv.second.shape;
    s[0] += 1;
    const Status r = detect_changed(false, [&](Model& m) { m.tensors[kv.first] = make("BF16", s, 1); });
    CHECK_REFUSED(r, s.size() == 1 ? kNoSupport : kBad, kv.first.substr(0, kv.first.size() - 7), "BF16");
  }
  // Every tensor in every other dtype.
  for (const auto& kv : sample.tensors)
    for (const char* dt : {"F16", "F64", "I8", "U8", "I32", "F8_E4M3", "F8_E5M2", "BOOL"})
      CHECK_REFUSED(detect_changed(false, [&](Model& m) { m.tensors[kv.first] = make(dt, kv.second.shape, 1); }),
                    kNoSupport, kv.first.substr(0, kv.first.size() - 7), dt, "supported", "BF16");
  // Transposed.
  CHECK_REFUSED(detect_changed(false, [&](Model& m) { m.tensors[p + "mlp.up_proj.weight"] = make("BF16", {32, 48}, 1); }),
                kBad, p + "mlp.up_proj", "[32, 48]", "[48, 32]");
  CHECK_REFUSED(detect_changed(false, [&](Model& m) { m.tensors[p + "mlp.up_proj.weight"] = make("BF16", {48, 32, 1}, 1); }),
                kNoSupport, "not a matrix", "BF16[48, 32, 1]");
  CHECK_REFUSED(detect_changed(false, [&](Model& m) { m.tensors[p + "mlp.up_proj.weight"] = make("BF16", {0, 32}, 1); }),
                kNoSupport, "not a matrix");
  // Unmatched tensors.
  for (const char* extra : {"model.layers.1.self_attn.q_proj.bias", "model.layers.2.input_layernorm.weight",
                            "model.layers.01.input_layernorm.weight", "model.rotary_emb.inv_freq", "visual.patch.weight",
                            "model.layers.1.self_attn.k_proj.k_scale", "model.embed_tokens.weights", "lm_head.bias"})
    CHECK_REFUSED(detect_changed(false, [&](Model& m) { m.tensors[extra] = make("F32", {3}, 1); }), kNoSupport,
                  "1 tensors", std::string(extra) + " F32[3]");
  CHECK_REFUSED(detect_changed(false, [&](Model& m) {
                  for (int i = 0; i < 20; ++i) m.tensors["extra." + std::to_string(i)] = make("F32", {3}, 1);
                }), kNoSupport, "20 tensors", "extra.0 F32[3]", "...");
  // AWQ / GPTQ style groups.
  CHECK_REFUSED(detect_changed(false, [&](Model& m) {
                  m.tensors.erase(p + "mlp.up_proj.weight");
                  m.tensors[p + "mlp.up_proj.qweight"] = make("I32", {4, 48}, 1);
                  m.tensors[p + "mlp.up_proj.qzeros"] = make("I32", {1, 6}, 1);
                }), kMissing, p + "mlp.up_proj.weight", "qweight I32[4, 48]", "qzeros I32[1, 6]");
  CHECK_REFUSED(with_config("quantization_config", *json::parse("{\"quant_method\":\"awq\",\"bits\":4}")), kNoSupport,
                "\"awq\"", "NVFP4");
  // FP8 is supported by the family; F16 is described exactly, and not supported.
  const std::string q = p + "self_attn.q_proj";
  CHECK_EQ(detect_changed(false, [&](Model& m) {
             m.tensors[q + ".weight"] = make("F8_E4M3", {64, 32}, 1);
             m.tensors[q + ".weight_scale"] = make("F32", {64, 1}, 1);
           }).to_string(), "OK");
  CHECK_REFUSED(detect_changed(false, [&](Model& m) {
                  m.tensors[q + ".weight"] = make("F16", {64, 32}, 1);
                }), kNoSupport, q, "F16 [64, 32]", "BF16, F32, NVFP4, FP8, Q8_0");
}

TEST(hf_describe_matrix) {
  auto describe = [](const Tensors& ts, std::string* text) {
    std::vector<StTensor> v;
    for (const auto& kv : ts) {
      StTensor t;
      t.name = kv.first;
      t.dtype = *parse_st_dtype(kv.second.dtype);
      t.shape = kv.second.shape;
      t.nbytes = kv.second.data.size();
      t.data = reinterpret_cast<const uint8_t*>(kv.second.data.data());
      v.push_back(t);
    }
    auto l = TensorList::make(v);
    REQUIRE(l.is_ok());
    std::vector<bool> used(l->all().size());
    auto r = describe_matrix(*l, "m", &used);
    if (!r.is_ok()) return r.status();
    for (bool u : used) CHECK(u);
    *text = r->describe();
    return Status::ok();
  };
  std::string s;
  for (const char* dt : {"BF16", "F32", "F16"}) {
    CHECK(describe({{"m.weight", make(dt, {4, 32}, 1)}}, &s).is_ok());
    CHECK_EQ(s, std::string(dt) + " [4, 32] (weight " + dt + "[4, 32])");
  }
  const T w8 = make("F8_E4M3", {4, 32}, 1);
  CHECK(describe({{"m.weight", w8}, {"m.weight_scale", make("F32", {}, 1)}}, &s).is_ok());
  CHECK_EQ(s, "FP8 [4, 32] one scale (weight F8_E4M3[4, 32], weight_scale F32[])");
  CHECK(describe({{"m.weight", w8}, {"m.weight_scale", make("BF16", {4}, 1)}, {"m.input_scale", make("F32", {}, 1)}}, &s)
            .is_ok());
  CHECK_EQ(s, "FP8 [4, 32] one scale per row (weight F8_E4M3[4, 32], weight_scale BF16[4], input_scale F32[])");
  CHECK_REFUSED(describe({{"m.weight", w8}}, &s), kNoSupport, "FP8 weight needs");
  CHECK_REFUSED(describe({{"m.weight", w8}, {"m.weight_scale", make("F32", {32}, 1)}}, &s), kNoSupport, "does not fit",
                "weight_scale F32[32]");
  CHECK_REFUSED(describe({{"m.weight", make("F8_E5M2", {4, 32}, 1)}}, &s), kNoSupport, "unknown number format", "F8_E5M2");
  CHECK_REFUSED(describe({{"m.weight", make("BF16", {4, 32}, 1)}, {"m.weight_scale", make("F32", {}, 1)}}, &s), kNoSupport,
                "plain weight with scales", "weight_scale F32[]");
  CHECK_REFUSED(describe({{"m.weight", make("U8", {4, 4}, 1)},
                          {"m.weight_scale", make("F8_E4M3", {4, 1}, 1)},
                          {"m.weight_scale_2", make("F32", {}, 1)},
                          {"m.input_scale", make("F32", {}, 1)}}, &s), kNoSupport, "multiple of 16");
  CHECK_REFUSED(describe({{"x.weight", make("U8", {4, 4}, 1)}}, &s), kMissing, "m.weight", "found nothing");
}

TEST(hf_refuses_nvfp4) {
  const std::string q = "model.layers.1.self_attn.q_proj";
  auto with = [](const std::function<void(Model&)>& change) { return detect_changed(true, change); };
  auto scalar = [](float f) {
    T t{"F32", {}, std::string(4, '\0')};
    std::memcpy(&t.data[0], &f, 4);
    return t;
  };
  // Companions: missing, wrong dtype, wrong shape.
  for (const char* c : {".weight_scale", ".weight_scale_2", ".input_scale"})
    CHECK_REFUSED(with([&](Model& m) { m.tensors.erase(q + c); }), kNoSupport, q, "without all NVFP4 companions", "U8[64, 16]");
  CHECK_REFUSED(with([&](Model& m) { m.tensors[q + ".weight_scale"] = make("F32", {64, 2}, 1); }), kNoSupport, q, "F32[64, 2]");
  CHECK_REFUSED(with([&](Model& m) { m.tensors[q + ".weight_scale"] = make("F8_E4M3", {64, 4}, 1); }), kNoSupport, q, "[64, 4]");
  CHECK_REFUSED(with([&](Model& m) { m.tensors[q + ".weight_scale"] = make("F8_E4M3", {128}, 1); }), kNoSupport, q);
  for (const char* c : {".weight_scale_2", ".input_scale"}) {
    CHECK_REFUSED(with([&](Model& m) { m.tensors[q + c] = make("F32", {1}, 1); }), kNoSupport, q + c, "F32[1]");
    CHECK_REFUSED(with([&](Model& m) { m.tensors[q + c] = make("BF16", {}, 1); }), kNoSupport, q + c, "BF16[]");
  }
  // Scalars: zero, negative, infinite, NaN.
  for (const char* c : {"q_proj.weight_scale_2", "q_proj.input_scale", "k_proj.k_scale", "v_proj.v_scale"})
    for (float f : {0.0f, -1.0f, INFINITY, -INFINITY, NAN})
      CHECK_REFUSED(with([&](Model& m) { m.tensors[std::string("model.layers.0.self_attn.") + c] = scalar(f); }), kBad, c,
                    "finite and above 0");
  // Wrong width.
  CHECK_REFUSED(with([&](Model& m) { m.tensors[q + ".weight"] = make("U8", {64, 32}, 1); }), kNoSupport, q);
  CHECK_REFUSED(with([&](Model& m) { m.tensors[q + ".weight"] = make("I8", {64, 16}, 1); }), kNoSupport, q, "I8[64, 16]");
  // KV scales must be all there when the config declares them, and not there when it does not.
  CHECK_REFUSED(with([&](Model& m) { m.tensors.erase("model.layers.1.self_attn.v_proj.v_scale"); }), kMissing, "v_scale");
  CHECK_REFUSED(with([&](Model& m) {
                  erase_key(m.config, "quantization_config");
                  m.quant = R"({"quant_algo":"NVFP4","exclude_modules":["lm_head"]})";
                }), kNoSupport, "4 tensors", "k_scale");
  // Config against tensors.
  CHECK_REFUSED(with([&](Model& m) {
                  erase_key(m.config, "quantization_config");
                  m.quant.clear();
                }), kBad, "no quantization config", "NVFP4");
  CHECK_REFUSED(detect_changed(false, [&](Model& m) {
                  m.quant = R"({"quant_algo":"NVFP4","exclude_modules":["lm_head"]})";
                }), kBad, "says NVFP4 for it", "BF16");
  CHECK_REFUSED(detect_changed(false, [&](Model& m) { m.quant = R"({"quant_algo":"NVFP4"})"; }), kBad, "lm_head", "says NVFP4");
  CHECK_REFUSED(with([&](Model& m) {
                  erase_key(m.config, "quantization_config");
                  m.quant = R"({"quant_algo":"NVFP4","kv_cache_quant_algo":"FP8","exclude_modules":["lm_head",")" + q + "\"]}";
                }), kBad, q, "excludes it");
  CHECK_REFUSED(with([&](Model& m) {
                  erase_key(m.config, "quantization_config");
                  m.quant = R"({"quant_algo":"NVFP4","kv_cache_quant_algo":"FP8","exclude_modules":["lm_head","*router*"]})";
                }), kNoSupport, "'*router*'", "not a module");
  // All matrices excluded: the label says NVFP4 and nothing is.
  {
    Model m;
    std::string names = "\"lm_head\"";
    for (const auto& kv : m.tensors)
      if (kv.first.find("_proj.weight") != std::string::npos) names += ",\"" + kv.first.substr(0, kv.first.size() - 7) + "\"";
    m.quant = R"({"quant_algo":"NVFP4","exclude_modules":[)" + names + "]}";
    CHECK_REFUSED(detect_status(m), kBad, "no matrix is stored as NVFP4");
  }
  // The embedding is never NVFP4.
  CHECK_REFUSED(with([&](Model& m) {
                  const std::string e = "model.embed_tokens";
                  m.tensors[e + ".weight"] = make("U8", {40, 16}, 1);
                  m.tensors[e + ".weight_scale"] = make("F8_E4M3", {40, 2}, 1);
                  m.tensors[e + ".weight_scale_2"] = m.tensors[e + ".input_scale"] = scalar(1);
                }), kNoSupport, "supported for the embedding");

  // The two files: unknown keys, other algorithms, contradictions.
  auto quant = [&](const std::string& text) { return with([&](Model& m) { m.quant = text; }); };
  CHECK_REFUSED(quant("{"), kBad, "hf_quant_config.json");
  CHECK_REFUSED(quant("[]"), kBad, "hf_quant_config.json", "array");
  CHECK_REFUSED(quant(R"({"quantization":{}})"), kBad, "no key 'quant_algo'");
  CHECK_REFUSED(quant(R"({"producer":{"name":"modelopt"}})"), kBad, "no key 'quantization'");
  CHECK_REFUSED(quant(R"({ "quant_algo":"NVFP4"})"), kNoSupport, "unknown key 'quant_algo'");
  CHECK_REFUSED(quant(R"({"quant_algo":"FP8"})"), kNoSupport, "\"FP8\"", "\"NVFP4\"");
  CHECK_REFUSED(quant(R"({"quant_algo":null})"), kNoSupport, "null", "\"NVFP4\"");
  CHECK_REFUSED(quant(R"({"quant_algo":"NVFP4","group_size":32})"), kNoSupport, "group_size", "32", "16");
  CHECK_REFUSED(quant(R"({"quant_algo":"NVFP4","kv_cache_quant_algo":"INT8"})"), kNoSupport, "INT8", "FP8");
  CHECK_REFUSED(quant(R"({"quant_algo":"NVFP4","has_zero_point":true})"), kNoSupport, "has_zero_point");
  CHECK_REFUSED(quant(R"({"quant_algo":"NVFP4","exclude_modules":[1]})"), kBad, "exclude_modules");
  CHECK_REFUSED(quant(R"({"quant_algo":"NVFP4","exclude_modules":["a","a"]})"), kBad, "twice");
  CHECK_REFUSED(quant(R"({"quantization":{"quant_algo":"NVFP4"},"x":1})"), kNoSupport, "'x'");
  CHECK_REFUSED(quant(R"({"producer":{"name":"other"},"quantization":{"quant_algo":"NVFP4"}})"), kNoSupport, "other", "modelopt");
  CHECK_REFUSED(quant(R"({"quant_algo":"NVFP4","exclude_modules":["lm_head"]})"), kBad, "disagree", "KV cache");
  CHECK_REFUSED(quant(R"({"quant_algo":"NVFP4","kv_cache_quant_algo":"FP8"})"), kBad, "disagree", "excluded modules");
  auto qc = [&](const std::function<void(json::Value&)>& change) {
    return with([&](Model& m) {
      json::Value v = Model::quantization_config();
      change(v);
      m.config.set("quantization_config", v);
    });
  };
  CHECK_REFUSED(qc([](json::Value& v) { v.set("quant_method", "gptq"); }), kNoSupport, "\"gptq\"", "modelopt");
  CHECK_REFUSED(qc([](json::Value& v) { erase_key(v, "quant_method"); }), kNoSupport, "quant_method is no key");
  CHECK_REFUSED(qc([](json::Value& v) { v.set("bits", 4); }), kNoSupport, "'bits'");
  CHECK_REFUSED(qc([](json::Value& v) { v.set("quant_algo", "MXFP4"); }), kNoSupport, "MXFP4");
  CHECK_REFUSED(qc([](json::Value& v) { v.find("config_groups")->set("group_1", 1); }), kNoSupport, "2 config_groups");
  auto group = [](json::Value& v) -> json::Value& { return v.find("config_groups")->as_object()[0].value; };
  CHECK_REFUSED(qc([&](json::Value& v) { group(v).set("targets", json::Array{json::Value("Conv")}); }), kNoSupport, "Conv");
  CHECK_REFUSED(qc([&](json::Value& v) { group(v).find("weights")->set("num_bits", 8); }), kNoSupport, "num_bits", "8");
  CHECK_REFUSED(qc([&](json::Value& v) { group(v).find("weights")->set("type", "int"); }), kNoSupport, "int");
  CHECK_REFUSED(qc([&](json::Value& v) { group(v).find("weights")->set("group_size", 32); }), kNoSupport, "32");
  CHECK_REFUSED(qc([&](json::Value& v) { group(v).find("input_activations")->set("dynamic", true); }), kNoSupport, "dynamic");
  CHECK_REFUSED(qc([&](json::Value& v) { group(v).find("weights")->set("zero_point", 0); }), kNoSupport, "zero_point");
  CHECK_REFUSED(qc([&](json::Value& v) { group(v) = json::Value(1); }), kBad, "group", "number");
  CHECK_REFUSED(qc([&](json::Value& v) { group(v).set("weights", 1); }), kBad, "weights");
  CHECK_REFUSED(qc([&](json::Value& v) { group(v).set("output_activations", nullptr); }), kNoSupport, "output_activations");
  CHECK_REFUSED(qc([&](json::Value& v) { group(v).find("weights")->set("dynamic", 1); }), kBad, "dynamic");
  CHECK_REFUSED(qc([](json::Value& v) { v.find("kv_cache_scheme")->set("x", 1); }), kNoSupport, "kv_cache_scheme", "'x'");
  CHECK_REFUSED(qc([](json::Value& v) { v.set("producer", json::Value::object()); }), kBad, "producer");
  CHECK_REFUSED(qc([](json::Value& v) { v.find("kv_cache_scheme")->set("num_bits", 4); }), kNoSupport, "kv_cache_scheme");
  CHECK_REFUSED(qc([](json::Value& v) {
                  erase_key(v, "config_groups");
                  erase_key(v, "quant_algo");
                }), kBad, "no 'config_groups'");
}

// ---- the plan ---------------------------------------------------------------------------------------------------

TEST(hf_plan_refuses_bad_values) {
  // Values are checked when the bytes are read, so a NaN in the last element of any tensor is found.
  auto run = [](Model& m) {
    TempDir d;
    m.write_single(d.path);
    HfFolder f;
    REQUIRE(f.open(d.path).is_ok());
    auto r = detect_hf_model(f, untested());
    REQUIRE(r.is_ok());
    MemorySink sink;
    Status s = run_plan(r->plan, &sink, 128);
    CHECK_EQ(sink.finished, s.is_ok() ? 1 : 0);
    return s;
  };
  const Model sample;
  for (const auto& kv : sample.tensors) {
    for (uint16_t bad : {0x7F80, 0xFF80, 0x7FC0}) {
      Model m;
      std::string& b = m.t(kv.first).data;
      std::memcpy(&b[b.size() - 2], &bad, 2);
      CHECK_REFUSED(run(m), kBad, kv.first, "not finite", "element " + std::to_string(b.size() / 2 - 1));
    }
  }
  const std::string scale = "model.layers.1.mlp.down_proj.weight_scale";
  for (int bad : {0x7f, 0xff}) {
    Model m(true);
    m.t(scale).data[7] = static_cast<char>(bad);
    CHECK_REFUSED(run(m), kBad, scale, "element 7", "not finite");
  }
  Model neg(true);
  neg.t(scale).data[90] = static_cast<char>(0x85);
  CHECK_REFUSED(run(neg), kBad, scale, "element 90", "negative scale");
  Model f32;
  f32.tensors["model.norm.weight"] = make("F32", {32}, 1);
  const float inf = INFINITY;
  std::memcpy(&f32.t("model.norm.weight").data[4], &inf, 4);
  CHECK_REFUSED(run(f32), kBad, "model.norm.weight", "element 1 ");
  Model any(true);  // U8 codes: every byte is a value
  for (char& c : any.t("model.layers.0.mlp.up_proj.weight").data) c = '\xff';
  CHECK_EQ(run(any).to_string(), "OK");
}

TEST(hf_plan_bounds) {
  Model m;
  TempDir d;
  m.write_single(d.path);
  HfFolder f;
  REQUIRE(f.open(d.path).is_ok());
  auto r = detect_hf_model(f, untested());
  REQUIRE(r.is_ok());
  MemorySink sink;
  CHECK_REFUSED(run_plan(r->plan, &sink, 127), kTooBig, "a row has 128 bytes", "127");
  CHECK_EQ(sink.begun, 0);
  uint8_t buf[256];
  const PlanItem& i = *r->plan.find(TensorRole::kQNorm, 0);
  CHECK(read_rows(i, 0, 1, buf).is_ok());
  CHECK(read_rows(i, 1, 0, buf).is_ok());
  CHECK_REFUSED(read_rows(i, 1, 1, buf), kRange, "q_norm");
  CHECK_REFUSED(read_rows(i, 2, UINT64_MAX, buf), kRange);
  // Sizes that would overflow the image.
  StTensor t;
  t.name = "huge";
  t.shape = {int64_t{1} << 30, int64_t{1} << 29};
  t.nbytes = 1ull << 59;
  TensorPlan plan;
  CHECK(plan.add(&t, TensorRole::kHead, -1, TensorPart::kValues).is_ok());
  CHECK(plan.add(&t, TensorRole::kHead, -1, TensorPart::kValues).is_ok());
  CHECK_REFUSED(plan.add(&t, TensorRole::kHead, -1, TensorPart::kValues), kTooBig, "2^60");
  t.shape = {0, 4};
  t.nbytes = 0;
  CHECK_REFUSED(plan.add(&t, TensorRole::kHead, -1, TensorPart::kValues), kBad, "no data");
  // F16 is not loaded by a family yet, but is read with the same check.
  const uint16_t f16[2] = {0x3C00, 0x7C00};
  StTensor h;
  h.name = "half";
  h.dtype = StDType::kF16;
  h.shape = {2};
  h.nbytes = 4;
  h.data = reinterpret_cast<const uint8_t*>(f16);
  TensorPlan half;
  REQUIRE(half.add(&h, TensorRole::kHead, -1, TensorPart::kValues).is_ok());
  CHECK_REFUSED(read_rows(half.items[0], 0, 1, buf), kBad, "half", "element 1 ", "not finite");
  // A list: duplicates, limit, none.
  CHECK_REFUSED(TensorList::make({h, h}).status(), kBad, "half", "twice");
  HfLimits one;
  one.max_tensors = 1;
  CHECK_REFUSED(TensorList::make({h, h}, one).status(), kTooBig, "2 tensors", "limit is 1");
  CHECK_REFUSED(TensorList::make({}).status(), kBad, "no tensors");
  // A sink error stops the run.
  struct Stop final : PlanSink {
    Status begin(const TensorPlan&) override { return Status::ok(); }
    Status write(const PlanItem&, uint64_t, const uint8_t*, size_t) override { return io_error("disk full"); }
    Status finish() override { return Status::ok(); }
  } stop;
  CHECK_REFUSED(run_plan(r->plan, &stop, 4096), StatusCode::kIoError, "disk full");
}

// ---- a real folder --------------------------------------------------------------------------------------------

TEST(hf_real_qwen3_06b) {
  const char* dir = std::getenv("TWOSTROKE_QWEN06_DIR");
  if (!dir || !*dir) SKIP("TWOSTROKE_QWEN06_DIR is not set");
  HfFolder f;
  Status s = f.open(dir);
  CHECK_EQ(s.to_string(), "OK");
  REQUIRE(s.is_ok());
  CHECK_EQ(f.tensors().all().size(), 311u);
  CHECK_EQ(f.text_file("chat_template.jinja"), "");
  CHECK(!f.text_file("merges.txt").empty());
  auto r = detect_hf_model(f);  // tested: no flag
  CHECK_EQ(r.status().to_string(), "OK");
  REQUIRE(r.is_ok());
  REQUIRE(r->profile != nullptr);
  CHECK_EQ(std::string(r->profile->name), "qwen3-0.6b");
  CHECK(r->tested);
  CHECK_EQ(r->vector_formats, format_bit(NumberFormat::kBF16));
  CHECK(r->tied_head);
  REQUIRE(r->plan.skipped.size() == 1u);
  CHECK_EQ(r->plan.items.size(), 310u);
  CHECK_EQ(r->plan.matrices.size(), 1u + 28u * 7u);
  CHECK_EQ(r->formats, format_bit(NumberFormat::kBF16));
  CHECK_EQ(r->plan.matrix(TensorRole::kQProj, 27)->format.describe(), "BF16 [2048, 1024] (weight BF16[2048, 1024])");
  CHECK_EQ(r->generation.eos_token_ids.size(), 2u);
  // All values are finite, every byte is placed once, 8 MiB of host memory.
  struct Count final : PlanSink {
    uint64_t end = 0, bytes = 0;
    Status begin(const TensorPlan&) override { return Status::ok(); }
    Status write(const PlanItem& i, uint64_t at, const uint8_t* p, size_t n) override {
      if (at < end || std::memcmp(p, i.src->data + (at - i.offset), n) != 0) return internal_error("piece");
      end = at + n;
      bytes += n;
      return Status::ok();
    }
    Status finish() override { return Status::ok(); }
  } count;
  s = run_plan(r->plan, &count, 8u << 20);
  CHECK_EQ(s.to_string(), "OK");
  CHECK_EQ(count.bytes, f.tensor_bytes() - 311164928u);  // without the second copy of the embedding
  CHECK_EQ(count.end, r->plan.total_bytes);
}

TEST(hf_nemochonk_folder_and_detect) {
  // Tiny NemoChonk-style model exercising all 4 layer groups (M, -, *E, ME), MTP, vision,
  // params.json fallback, tekken.json fallback, and consolidated.safetensors(.index.json).
  const int64_t d = 32, ffn_dim = 64, vocab = 64;
  const int64_t n_heads = 2, n_kv_heads = 1, head_dim = 16;
  const int64_t q_dim = n_heads * head_dim, kv_dim = n_kv_heads * head_dim;
  const int64_t n_res = 3;
  const int64_t gdp_qk_h = 2, gdp_v_h = 2, gdp_qk_d = 16, gdp_v_d = 8, gdp_hh = 2, gdp_conv = 4;
  const int64_t gdp_q = gdp_qk_h * gdp_qk_d, gdp_k = gdp_qk_h * gdp_hh * gdp_qk_d;
  const int64_t gdp_v = gdp_v_h * gdp_hh * gdp_v_d, gdp_o = gdp_v_h * gdp_v_d, gdp_beta = gdp_v_h * gdp_hh;
  const int64_t dsa_h = 2, dsa_d = 16, dsa_q = dsa_h * dsa_d;
  const int64_t n_exp = 2, exp_h = 64, exp_lat = 32;
  const int64_t vd = 16, vi = 32, vp = 2, vm = 2;
  // Pattern "M-*EME" has length 6 -> physical indices 0 (M), 1 (-), 2 (*E), 4 (ME).
  const std::string params = R"({
    "dim": 32, "n_layers": 6, "head_dim": 16, "hidden_dim": 64, "n_heads": 2, "n_kv_heads": 1,
    "rope_theta": 10000.0, "norm_eps": 1e-5, "vocab_size": 64, "tied_embeddings": false,
    "max_position_embeddings": 1024, "hybrid_layer_pattern": "M-*EME",
    "squared_relu_tanh_clamp_scale": 16.0, "unemb_logits_in_fp32": true,
    "residual": {"wide_residual": {"num_residuals": 3, "wide_embedding": false, "retention": {"max_forget": 0.1}}},
    "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 16, "v_head_dim": 8, "conv_kernel_size": 4, "output_gate": "mamba2", "num_householder": 2},
    "dsa": {"topk": 16, "n_heads": 2, "head_dim": 16, "norm_eps": 1e-6, "fp8_indexer": true},
    "moe": {"num_experts": 2, "num_experts_per_tok": 1, "routed_scale": 3.16, "expert_hidden_dim": 64, "expert_latent_dim": 32, "expert_latent_rms_norm": true, "num_shared_experts": 1, "shortcut_moe_pos1": true, "experts_fake_quant": "mxfp4"},
    "mtp": {"n_layers": 1, "depth": 3, "is_moe": true, "shortcut_moe": true},
    "vision_encoder": {"image_token_id": 10, "image_break_token_id": 12, "image_end_token_id": 13, "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2, "patch_size": 2, "image_size": 16, "spatial_merge_size": 2, "rope_theta": 10000.0}
  })";

  Tensors t;
  uint32_t seed = 1;
  auto add_bf16 = [&](const std::string& name, std::vector<int64_t> sh) { t[name] = make("BF16", sh, seed++); };
  auto add_f32 = [&](const std::string& name, std::vector<int64_t> sh) { t[name] = make("F32", sh, seed++); };
  auto add_lin = [&](const std::string& base, int64_t out, int64_t in, bool qscale) {
    add_bf16(base + ".weight", {out, in});
    if (qscale) add_f32(base + ".qscale_weight", {out, in / 32});
  };
  auto add_conn = [&](const std::string& pfx) {
    add_bf16(pfx + ".reader.read_logit", {n_res});
    add_bf16(pfx + ".writer.write_logit", {n_res});
    add_bf16(pfx + ".writer.discount.retention_logit", {n_res});
  };
  auto add_gdp = [&](const std::string& p) {
    add_bf16(p + "attention_norm.weight", {d});
    add_lin(p + "attention.wq", gdp_q, d, false);
    add_lin(p + "attention.wk", gdp_k, d, false);
    add_lin(p + "attention.wv", gdp_v, d, false);
    add_lin(p + "attention.wo_gate", gdp_o, d, false);
    add_lin(p + "attention.wo", d, gdp_o, false);
    add_lin(p + "attention.w_decay", gdp_v_h, d, false);
    add_lin(p + "attention.w_beta", gdp_beta, d, false);
    add_bf16(p + "attention.q_conv1d.weight", {gdp_q, gdp_conv});
    add_bf16(p + "attention.k_conv1d.weight", {gdp_k, gdp_conv});
    add_bf16(p + "attention.v_conv1d.weight", {gdp_v, gdp_conv});
    add_bf16(p + "attention.decay.A_log", {gdp_v_h});
    add_bf16(p + "attention.decay.dt_bias", {gdp_v_h});
    add_bf16(p + "attention.o_norm.weight", {gdp_o});
  };
  auto add_mqa = [&](const std::string& p) {
    add_bf16(p + "attention_norm.weight", {d});
    add_lin(p + "attention.wq", q_dim, d, true);
    add_lin(p + "attention.wk", kv_dim, d, true);
    add_lin(p + "attention.wv", kv_dim, d, true);
    add_lin(p + "attention.wo", d, q_dim, true);
    add_bf16(p + "attention.indexer.q_input_norm.weight", {d});
    add_bf16(p + "attention.indexer.q_input_norm.bias", {d});
    add_bf16(p + "attention.indexer.k_norm.weight", {dsa_d});
    add_bf16(p + "attention.indexer.k_norm.bias", {dsa_d});
    add_lin(p + "attention.indexer.wq_b", dsa_q, d, true);
    add_lin(p + "attention.indexer.wk", dsa_d, d, false);
    add_lin(p + "attention.indexer.weights_proj", dsa_h, d, false);
  };
  auto add_moe = [&](const std::string& p, bool wide) {
    add_bf16(p + "ffn_norm.weight", {d});
    add_bf16(p + "shortcut_moe_pre_norm.weight", {d});
    if (wide) add_bf16(p + "shortcut_moe_reader.read_logit", {n_res});
    add_lin(p + "gate", n_exp, d, false);
    add_f32(p + "router_biases", {n_exp});
    add_lin(p + "routed_expert_down_proj", exp_lat, d, false);
    add_bf16(p + "routed_expert_norm.weight", {exp_lat});
    add_lin(p + "routed_expert_up_proj", d, exp_lat, false);
    add_lin(p + "shared_experts.w1", exp_h, d, true);
    add_lin(p + "shared_experts.w2", d, exp_h, true);
    for (int64_t e = 0; e < n_exp; ++e) {
      const std::string ep = p + "experts." + std::to_string(e) + ".";
      t[ep + "w1.weight"] = make("U8", {exp_h, exp_lat / 2}, seed++);
      t[ep + "w1.weight_scale"] = make("U8", {exp_h, exp_lat / 32}, seed++);
      t[ep + "w2.weight"] = make("U8", {exp_lat, exp_h / 2}, seed++);
      t[ep + "w2.weight_scale"] = make("U8", {exp_lat, exp_h / 32}, seed++);
    }
  };

  add_bf16("tok_embeddings.weight", {vocab, d});
  add_bf16("norm.weight", {d});
  add_bf16("output.weight", {vocab, d});
  add_bf16("wide_residual_readout.read_logit", {n_res});

  // Layer 0 (M)
  add_conn("layers.0.attention_connection");
  add_gdp("layers.0.");
  // Layer 1 (-)
  add_conn("layers.1.ffn_connection");
  add_bf16("layers.1.ffn_norm.weight", {d});
  add_lin("layers.1.ffn.ffn.w1", ffn_dim, d, true);
  add_lin("layers.1.ffn.ffn.w2", d, ffn_dim, true);
  // Layer 2 (*E)
  add_conn("layers.2.attention_connection");
  add_mqa("layers.2.");
  add_conn("layers.2.ffn_connection");
  add_moe("layers.2.", true);
  // Layer 4 (ME)
  add_conn("layers.4.attention_connection");
  add_gdp("layers.4.");
  add_conn("layers.4.ffn_connection");
  add_moe("layers.4.", true);

  // MTP
  add_bf16("mtp_norm_e.weight", {d});
  add_bf16("mtp_norm_h.weight", {d});
  add_lin("mtp_linear", d, 2 * d, true);
  add_bf16("mtp_norm.weight", {d});
  add_mqa("mtp_layers.0.");
  add_moe("mtp_layers.0.", false);

  // Vision
  add_bf16("vision_encoder.patch_conv.weight", {vd, 3, vp, vp});
  add_bf16("vision_encoder.ln_pre.weight", {vd});
  add_bf16("vision_encoder.transformer.layers.0.attention_norm.weight", {vd});
  add_lin("vision_encoder.transformer.layers.0.attention.wq", vd, vd, false);
  add_lin("vision_encoder.transformer.layers.0.attention.wk", vd, vd, false);
  add_lin("vision_encoder.transformer.layers.0.attention.wv", vd, vd, false);
  add_lin("vision_encoder.transformer.layers.0.attention.wo", vd, vd, false);
  add_bf16("vision_encoder.transformer.layers.0.ffn_norm.weight", {vd});
  add_lin("vision_encoder.transformer.layers.0.feed_forward.w1", vi, vd, false);
  add_lin("vision_encoder.transformer.layers.0.feed_forward.w2", vd, vi, false);
  add_lin("vision_encoder.transformer.layers.0.feed_forward.w3", vi, vd, false);
  add_bf16("pre_mm_projector_norm.weight", {vd});
  add_lin("patch_merger.merging_layer", vd, vd * vm * vm, false);
  add_lin("vision_language_adapter.w_in", d, vd, false);
  add_lin("vision_language_adapter.w_out", d, d, false);

  // 1) Single-file consolidated.safetensors + params.json + tekken.json
  TempDir d1;
  write_file(d1.path + "/params.json", params);
  write_file(d1.path + "/tekken.json", "{\"config\":{\"version\":\"v15\"}}");
  write_file(d1.path + "/consolidated.safetensors", st_file(t));
  HfFolder f1;
  Status s = f1.open(d1.path);
  CHECK_EQ(s.to_string(), "OK");
  REQUIRE(s.is_ok());
  auto tok_txt = f1.text("tokenizer.json");
  CHECK_EQ(tok_txt.status().to_string(), "OK");
  REQUIRE(tok_txt.is_ok());
  CHECK_EQ(*tok_txt, "{\"config\":{\"version\":\"v15\"}}");

  DetectOptions opts;
  opts.allow_untested = true;
  auto det = detect_hf_model(f1, opts);
  CHECK_EQ(det.status().to_string(), "OK");
  REQUIRE(det.is_ok());
  CHECK_EQ(det->family, "nemochonk_moe");
  CHECK(det->nemochonk.present);
  CHECK(det->nemochonk.has_mtp);
  CHECK(det->nemochonk.has_vision);
  CHECK_EQ(det->plan.items.size(), 3u);
  CHECK_EQ(det->plan.skipped.size(), t.size() - 3u);

  // 2) Sharded consolidated.safetensors.index.json + leftover tensor rejection
  TempDir d2;
  write_file(d2.path + "/params.json", params);
  write_file(d2.path + "/tekken.json", "{}");
  t["unexpected.weight"] = make("BF16", {4}, seed++);
  write_file(d2.path + "/consolidated-00001-of-00001.safetensors", st_file(t));
  json::Object wm;
  uint64_t total_sz = 0;
  for (const auto& kv : t) {
    wm.push_back({kv.first, json::Value("consolidated-00001-of-00001.safetensors")});
    total_sz += kv.second.data.size();
  }
  json::Object meta{{"total_size", json::Value(total_sz)}};
  json::Object idx{{"metadata", json::Value(std::move(meta))}, {"weight_map", json::Value(std::move(wm))}};
  write_file(d2.path + "/consolidated.safetensors.index.json", json::serialize(json::Value(std::move(idx))));
  HfFolder f2;
  CHECK_EQ(f2.open(d2.path).to_string(), "OK");
  auto det2 = detect_hf_model(f2, opts);
  CHECK_REFUSED(det2.status(), kNoSupport, "unexpected tensor 'unexpected.weight'");
}

TEST(hf_nemochonk_opt1_pack_and_detect) {
  // Tiny NemoChonk model with 64-aligned inner dimensions to exercise Option 1 .2sw packing:
  // Q8_0 tok_embeddings + output + 2D vision linears, FP8 per-row linears (dropping .qscale_weight),
  // stacked 3D MXFP4 experts, BF16 norms/gates/patch_conv.
  const int64_t d = 64, ffn_dim = 128, vocab = 64;
  const int64_t n_heads = 2, n_kv_heads = 1, head_dim = 32;
  const int64_t q_dim = n_heads * head_dim, kv_dim = n_kv_heads * head_dim;
  const int64_t n_res = 3;
  const int64_t gdp_qk_h = 2, gdp_v_h = 2, gdp_qk_d = 32, gdp_v_d = 32, gdp_hh = 2, gdp_conv = 4;
  const int64_t gdp_q = gdp_qk_h * gdp_qk_d, gdp_k = gdp_qk_h * gdp_hh * gdp_qk_d;
  const int64_t gdp_v = gdp_v_h * gdp_hh * gdp_v_d, gdp_o = gdp_v_h * gdp_v_d, gdp_beta = gdp_v_h * gdp_hh;
  const int64_t dsa_h = 2, dsa_d = 16, dsa_q = dsa_h * dsa_d;
  const int64_t n_exp = 2, exp_h = 128, exp_lat = 64;
  const int64_t vd = 32, vi = 64, vp = 2, vm = 2;
  const std::string params = R"({
    "dim": 64, "n_layers": 6, "head_dim": 32, "hidden_dim": 128, "n_heads": 2, "n_kv_heads": 1,
    "rope_theta": 10000.0, "norm_eps": 1e-5, "vocab_size": 64, "tied_embeddings": false,
    "max_position_embeddings": 1024, "hybrid_layer_pattern": "M-*EME",
    "squared_relu_tanh_clamp_scale": 16.0, "unemb_logits_in_fp32": true,
    "residual": {"wide_residual": {"num_residuals": 3, "wide_embedding": false, "retention": {"max_forget": 0.1}}},
    "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 32, "v_head_dim": 32, "conv_kernel_size": 4, "output_gate": "mamba2", "num_householder": 2},
    "dsa": {"topk": 16, "n_heads": 2, "head_dim": 16, "norm_eps": 1e-6, "fp8_indexer": true},
    "moe": {"num_experts": 2, "num_experts_per_tok": 1, "routed_scale": 3.16, "expert_hidden_dim": 128, "expert_latent_dim": 64, "expert_latent_rms_norm": true, "num_shared_experts": 1, "shortcut_moe_pos1": true, "experts_fake_quant": "mxfp4"},
    "mtp": {"n_layers": 1, "depth": 3, "is_moe": true, "shortcut_moe": true},
    "vision_encoder": {"image_token_id": 10, "image_break_token_id": 12, "image_end_token_id": 13, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2, "patch_size": 2, "image_size": 16, "spatial_merge_size": 2, "rope_theta": 10000.0}
  })";

  Tensors t;
  uint32_t seed = 100;
  auto add_bf16 = [&](const std::string& name, std::vector<int64_t> sh) { t[name] = make("BF16", sh, seed++); };
  auto add_f32 = [&](const std::string& name, std::vector<int64_t> sh) { t[name] = make("F32", sh, seed++); };
  auto add_lin = [&](const std::string& base, int64_t out, int64_t in, bool qscale) {
    add_bf16(base + ".weight", {out, in});
    if (qscale) add_f32(base + ".qscale_weight", {out, in / 32});
  };
  auto add_conn = [&](const std::string& pfx) {
    add_bf16(pfx + ".reader.read_logit", {n_res});
    add_bf16(pfx + ".writer.write_logit", {n_res});
    add_bf16(pfx + ".writer.discount.retention_logit", {n_res});
  };
  auto add_gdp = [&](const std::string& p) {
    add_bf16(p + "attention_norm.weight", {d});
    add_lin(p + "attention.wq", gdp_q, d, false);
    add_lin(p + "attention.wk", gdp_k, d, false);
    add_lin(p + "attention.wv", gdp_v, d, false);
    add_lin(p + "attention.wo_gate", gdp_o, d, false);
    add_lin(p + "attention.wo", d, gdp_o, false);
    add_lin(p + "attention.w_decay", gdp_v_h, d, false);
    add_lin(p + "attention.w_beta", gdp_beta, d, false);
    add_bf16(p + "attention.q_conv1d.weight", {gdp_q, gdp_conv});
    add_bf16(p + "attention.k_conv1d.weight", {gdp_k, gdp_conv});
    add_bf16(p + "attention.v_conv1d.weight", {gdp_v, gdp_conv});
    add_bf16(p + "attention.decay.A_log", {gdp_v_h});
    add_bf16(p + "attention.decay.dt_bias", {gdp_v_h});
    add_bf16(p + "attention.o_norm.weight", {gdp_o});
  };
  auto add_mqa = [&](const std::string& p) {
    add_bf16(p + "attention_norm.weight", {d});
    add_lin(p + "attention.wq", q_dim, d, true);
    add_lin(p + "attention.wk", kv_dim, d, true);
    add_lin(p + "attention.wv", kv_dim, d, true);
    add_lin(p + "attention.wo", d, q_dim, true);
    add_bf16(p + "attention.indexer.q_input_norm.weight", {d});
    add_bf16(p + "attention.indexer.q_input_norm.bias", {d});
    add_bf16(p + "attention.indexer.k_norm.weight", {dsa_d});
    add_bf16(p + "attention.indexer.k_norm.bias", {dsa_d});
    add_lin(p + "attention.indexer.wq_b", dsa_q, d, true);
    add_lin(p + "attention.indexer.wk", dsa_d, d, false);
    add_lin(p + "attention.indexer.weights_proj", dsa_h, d, false);
  };
  auto add_moe = [&](const std::string& p, bool wide) {
    add_bf16(p + "ffn_norm.weight", {d});
    add_bf16(p + "shortcut_moe_pre_norm.weight", {d});
    if (wide) add_bf16(p + "shortcut_moe_reader.read_logit", {n_res});
    add_lin(p + "gate", n_exp, d, false);
    add_f32(p + "router_biases", {n_exp});
    add_lin(p + "routed_expert_down_proj", exp_lat, d, false);
    add_bf16(p + "routed_expert_norm.weight", {exp_lat});
    add_lin(p + "routed_expert_up_proj", d, exp_lat, false);
    add_lin(p + "shared_experts.w1", exp_h, d, true);
    add_lin(p + "shared_experts.w2", d, exp_h, true);
    for (int64_t e = 0; e < n_exp; ++e) {
      const std::string ep = p + "experts." + std::to_string(e) + ".";
      t[ep + "w1.weight"] = make("U8", {exp_h, exp_lat / 2}, seed++);
      t[ep + "w1.weight_scale"] = make("U8", {exp_h, exp_lat / 32}, seed++);
      t[ep + "w2.weight"] = make("U8", {exp_lat, exp_h / 2}, seed++);
      t[ep + "w2.weight_scale"] = make("U8", {exp_lat, exp_h / 32}, seed++);
    }
  };

  add_bf16("tok_embeddings.weight", {vocab, d});
  add_bf16("norm.weight", {d});
  add_bf16("output.weight", {vocab, d});
  add_bf16("wide_residual_readout.read_logit", {n_res});
  add_conn("layers.0.attention_connection");
  add_gdp("layers.0.");
  add_conn("layers.1.ffn_connection");
  add_bf16("layers.1.ffn_norm.weight", {d});
  add_lin("layers.1.ffn.ffn.w1", ffn_dim, d, true);
  add_lin("layers.1.ffn.ffn.w2", d, ffn_dim, true);
  add_conn("layers.2.attention_connection");
  add_mqa("layers.2.");
  add_conn("layers.2.ffn_connection");
  add_moe("layers.2.", true);
  add_conn("layers.4.attention_connection");
  add_gdp("layers.4.");
  add_conn("layers.4.ffn_connection");
  add_moe("layers.4.", true);
  add_bf16("mtp_norm_e.weight", {d});
  add_bf16("mtp_norm_h.weight", {d});
  add_lin("mtp_linear", d, 2 * d, true);
  add_bf16("mtp_norm.weight", {d});
  add_mqa("mtp_layers.0.");
  add_moe("mtp_layers.0.", false);
  add_bf16("vision_encoder.patch_conv.weight", {vd, 3, vp, vp});
  add_bf16("vision_encoder.ln_pre.weight", {vd});
  add_bf16("vision_encoder.transformer.layers.0.attention_norm.weight", {vd});
  add_lin("vision_encoder.transformer.layers.0.attention.wq", vd, vd, false);
  add_lin("vision_encoder.transformer.layers.0.attention.wk", vd, vd, false);
  add_lin("vision_encoder.transformer.layers.0.attention.wv", vd, vd, false);
  add_lin("vision_encoder.transformer.layers.0.attention.wo", vd, vd, false);
  add_bf16("vision_encoder.transformer.layers.0.ffn_norm.weight", {vd});
  add_lin("vision_encoder.transformer.layers.0.feed_forward.w1", vi, vd, false);
  add_lin("vision_encoder.transformer.layers.0.feed_forward.w2", vd, vi, false);
  add_lin("vision_encoder.transformer.layers.0.feed_forward.w3", vi, vd, false);
  add_bf16("pre_mm_projector_norm.weight", {vd});
  add_lin("patch_merger.merging_layer", vd, vd * vm * vm, false);
  add_lin("vision_language_adapter.w_in", d, vd, false);
  add_lin("vision_language_adapter.w_out", d, d, false);

  TempDir src_dir, out_dir;
  write_file(src_dir.path + "/params.json", params);
  write_file(src_dir.path + "/tekken.json", "{\"config\":{\"version\":\"v15\"}}");
  write_file(src_dir.path + "/consolidated.safetensors", st_file(t));

  HfFolder folder;
  REQUIRE_OK(folder.open(src_dir.path));
  DetectOptions opts;
  opts.allow_untested = true;
  auto det = detect_hf_model(folder, opts);
  REQUIRE_OK(det.status());

  PackOptions po;
  po.name = "nemochonk-tiny-opt1";
  po.quantization = "opt1";
  auto est_bytes = packed_bytes(folder, *det, po);
  REQUIRE_OK(est_bytes.status());

  const std::string out_path = out_dir.path + "/nemochonk-tiny-opt1.2sw";
  auto packed = pack_model(folder, *det, out_path, po);
  CHECK_EQ(packed.status().to_string(), "OK");
  REQUIRE_OK(packed.status());
  CHECK_EQ(packed->file_bytes, *est_bytes);

  Sw2File sw2;
  REQUIRE_OK(sw2.open(out_path));
  REQUIRE_OK(sw2.verify());
  CHECK(sw2.manifest().quantization.find("nemochonk-opt1") == 0);
  CHECK(sw2.manifest().quantization.find("q8_0-vision") != std::string::npos);

  auto det_sw2 = detect_hf_model(sw2, opts);
  CHECK_EQ(det_sw2.status().to_string(), "OK");
  REQUIRE_OK(det_sw2.status());
  CHECK_EQ(det_sw2->family, "nemochonk_moe");
  CHECK(det_sw2->nemochonk.has_mtp);
  CHECK(det_sw2->nemochonk.has_vision);

  // Verify Option 1 tensor formats.
  const TensorList& tl = sw2.tensors();
  const StTensor* emb = tl.find("tok_embeddings.weight");
  const StTensor* head = tl.find("output.weight");
  REQUIRE(emb != nullptr && head != nullptr);
  CHECK(emb->dtype == StDType::kU8);
  CHECK(emb->shape == (std::vector<int64_t>{vocab, d / 32, 34}));
  CHECK(head->dtype == StDType::kU8);
  CHECK(head->shape == (std::vector<int64_t>{vocab, d / 32, 34}));

  const StTensor* ffn_w1 = tl.find("layers.1.ffn.ffn.w1.weight");
  const StTensor* ffn_w1_sc = tl.find("layers.1.ffn.ffn.w1.weight_scale");
  REQUIRE(ffn_w1 != nullptr && ffn_w1_sc != nullptr);
  CHECK(ffn_w1->dtype == StDType::kF8E4M3);
  CHECK(ffn_w1_sc->dtype == StDType::kF32);
  CHECK(ffn_w1_sc->shape == (std::vector<int64_t>{ffn_dim}));
  CHECK(tl.find("layers.1.ffn.ffn.w1.qscale_weight") == nullptr);

  const StTensor* stacked_w1 = tl.find("layers.2.experts.w1.weight");
  const StTensor* stacked_w1_sc = tl.find("layers.2.experts.w1.weight_scale");
  REQUIRE(stacked_w1 != nullptr && stacked_w1_sc != nullptr);
  CHECK(stacked_w1->dtype == StDType::kU8);
  CHECK(stacked_w1->shape == (std::vector<int64_t>{n_exp, exp_h, exp_lat / 2}));
  CHECK(stacked_w1_sc->shape == (std::vector<int64_t>{n_exp, exp_h, exp_lat / 32}));
  CHECK(tl.find("layers.2.experts.0.w1.weight") == nullptr);

  const StTensor* gate = tl.find("layers.2.gate.weight");
  const StTensor* vis_conv = tl.find("vision_encoder.patch_conv.weight");
  const StTensor* vis_ln = tl.find("vision_encoder.ln_pre.weight");
  const StTensor* vis_q = tl.find("vision_encoder.transformer.layers.0.attention.wq.weight");
  const StTensor* vis_w1 = tl.find("vision_encoder.transformer.layers.0.feed_forward.w1.weight");
  const StTensor* vis_merge = tl.find("patch_merger.merging_layer.weight");
  const StTensor* vis_in = tl.find("vision_language_adapter.w_in.weight");
  const StTensor* vis_out = tl.find("vision_language_adapter.w_out.weight");
  REQUIRE(gate != nullptr && vis_conv != nullptr && vis_ln != nullptr && vis_q != nullptr && vis_w1 != nullptr &&
          vis_merge != nullptr && vis_in != nullptr && vis_out != nullptr);
  CHECK(gate->dtype == StDType::kBF16);
  CHECK(vis_conv->dtype == StDType::kBF16);
  CHECK(vis_ln->dtype == StDType::kBF16);
  CHECK(vis_q->dtype == StDType::kU8);
  CHECK(vis_q->shape == (std::vector<int64_t>{vd, vd / 32, 34}));
  CHECK(vis_w1->dtype == StDType::kU8);
  CHECK(vis_w1->shape == (std::vector<int64_t>{vi, vd / 32, 34}));
  CHECK(vis_merge->dtype == StDType::kU8);
  CHECK(vis_merge->shape == (std::vector<int64_t>{vd, (vd * vm * vm) / 32, 34}));
  CHECK(vis_in->dtype == StDType::kU8);
  CHECK(vis_in->shape == (std::vector<int64_t>{d, vd / 32, 34}));
  CHECK(vis_out->dtype == StDType::kU8);
  CHECK(vis_out->shape == (std::vector<int64_t>{d, d / 32, 34}));
}
