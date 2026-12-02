#include "weights/drafter_convert.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fstream>
#include <set>
#include <sstream>
#include <vector>

#include "core/timer.h"
#include "server/json.h"
#include "weights/file.h"
#include "weights/safetensors.h"

namespace ts {
namespace weights {

namespace {

constexpr const char* kDrafterFile = "mtp.safetensors";
constexpr int kD = 2304, kLayersD = 3, kQ = 3072, kKv = 1024, kInterD = 9216, kRank = 256, kCodeRows = 201024;

Result<std::string> read_text(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return io_error("cannot open %s", path.c_str());
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

Status expect_num(const json::Value& o, const char* key, double want) {
  const json::Value* v = o.find(key);
  if (!v || !v->is_number()) return invalid_argument("mtp_config: '%s' missing", key);
  if (std::fabs(v->as_double() - want) > 1e-9 * std::fabs(want) + 1e-12)
    return invalid_argument("mtp_config: %s = %g, the drafter kernels need %g", key, v->as_double(), want);
  return Status::ok();
}

Status expect_ints(const json::Value& o, const char* key, const std::vector<int64_t>& want) {
  const json::Value* v = o.find(key);
  if (!v || !v->is_array() || v->size() != want.size()) return invalid_argument("mtp_config: '%s' missing or wrong length", key);
  for (size_t i = 0; i < want.size(); ++i) {
    int64_t x = 0;
    if (!v->as_array()[i].get_int64(&x) || x != want[i]) return invalid_argument("mtp_config: %s[%zu] differs from the expected value", key, i);
  }
  return Status::ok();
}

// One output tensor: the source tensors stacked by rows (all bf16 with the same column count).
struct Item {
  std::string out;
  std::vector<std::string> src;
  std::vector<int64_t> shape;  // output shape
};

}  // namespace

Result<ModelConfig> parse_drafter_config(const std::string& config_json) {
  TS_ASSIGN_OR_RETURN(json::Value root, json::parse(config_json));
  const json::Value* m = root.find("mtp_config");
  if (!m || !m->is_object()) return invalid_argument("config.json: no mtp_config");
  TS_RETURN_IF_ERROR(expect_num(*m, "hidden_size", kD));
  TS_RETURN_IF_ERROR(expect_num(*m, "num_hidden_layers", kLayersD));
  TS_RETURN_IF_ERROR(expect_num(*m, "num_attention_heads", 24));
  TS_RETURN_IF_ERROR(expect_num(*m, "num_key_value_heads", 8));
  TS_RETURN_IF_ERROR(expect_num(*m, "head_dim", 128));
  TS_RETURN_IF_ERROR(expect_num(*m, "intermediate_size", kInterD));
  TS_RETURN_IF_ERROR(expect_num(*m, "rms_norm_eps", 1e-6));
  TS_RETURN_IF_ERROR(expect_num(*m, "rope_theta", 1e6));
  TS_RETURN_IF_ERROR(expect_num(*m, "sliding_window_size", 1024));
  TS_RETURN_IF_ERROR(expect_num(*m, "block_size", 8));
  TS_RETURN_IF_ERROR(expect_num(*m, "markov_rank", kRank));
  TS_RETURN_IF_ERROR(expect_ints(*m, "local_layer_ids", {0, 2}));
  TS_RETURN_IF_ERROR(expect_ints(*m, "target_layer_ids", {5, 23, 41, 48}));
  const json::Value* ht = m->find("markov_head_type");
  if (!ht || !ht->is_string() || ht->as_string() != "rnn_hidden") return invalid_argument("mtp_config: markov_head_type is not rnn_hidden");
  for (const char* b : {"q_bias", "o_bias"}) {
    const json::Value* v = m->find(b);
    if (v && v->is_bool() && v->as_bool()) return invalid_argument("mtp_config: %s is set; the drafter has no biases", b);
  }
  ModelConfig c;
  std::memset(&c, 0, sizeof(c));
  c.hidden = kD;
  c.layers = kLayersD;
  c.heads = 24;
  c.kv_heads = 8;
  c.head_dim = 128;
  c.window = 1024;
  c.inter = kInterD;
  c.vocab = 200058;
  c.vocab_embed = kCodeRows;
  c.rms_eps = 1e-6f;
  c.gate_rank = kRank;  // Markov rank
  return c;
}

Result<DrafterConvertStats> convert_inkling2_mini_drafter(const DrafterConvertOptions& o) {
  Timer timer;
  TS_ASSIGN_OR_RETURN(std::string config_text, read_text(o.model_dir + "/config.json"));
  TS_ASSIGN_OR_RETURN(ModelConfig cfg, parse_drafter_config(config_text));
  SafetensorsFile st;
  TS_RETURN_IF_ERROR(st.open(o.model_dir + "/" + kDrafterFile));

  std::vector<Item> items;
  auto add = [&](std::string out, std::vector<std::string> src, std::vector<int64_t> shape) {
    items.push_back(Item{std::move(out), std::move(src), std::move(shape)});
  };
  add("fuse_weight", {"fuse_weight"}, {4, 4});
  add("mask_embed", {"mask_embed"}, {kD});
  add("norm.weight", {"norm.weight"}, {kD});
  for (int l = 0; l < kLayersD; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    const std::string a = p + "self_attn.";
    add(p + "dflare_norm.weight", {p + "dflare_norm.weight"}, {kD});
    add(p + "input_layernorm.weight", {p + "input_layernorm.weight"}, {kD});
    add(p + "post_attention_layernorm.weight", {p + "post_attention_layernorm.weight"}, {kD});
    add(a + "q_norm.weight", {a + "q_norm.weight"}, {128});
    add(a + "k_norm.weight", {a + "k_norm.weight"}, {128});
    add(a + "k_norm_ctx.weight", {a + "k_norm_ctx.weight"}, {128});
    add(p + "qkv", {a + "q_proj.weight", a + "k_proj.weight", a + "v_proj.weight"}, {kQ + 2 * kKv, kD});
    add(p + "kv_ctx", {a + "k_proj_ctx.weight", a + "v_proj_ctx.weight"}, {2 * kKv, kD});
    add(a + "o_proj.weight", {a + "o_proj.weight"}, {kD, kQ});
    add(p + "mlp.gate_proj.weight", {p + "mlp.gate_proj.weight"}, {kInterD, kD});
    add(p + "mlp.up_proj.weight", {p + "mlp.up_proj.weight"}, {kInterD, kD});
    add(p + "mlp.down_proj.weight", {p + "mlp.down_proj.weight"}, {kD, kInterD});
  }
  const std::string mh = "markov_head.";
  add(mh + "markov_w1.weight", {mh + "markov_w1.weight"}, {kCodeRows, kRank});
  add(mh + "rnn_proj.weight", {mh + "rnn_proj.weight"}, {3 * kRank, 2 * kRank + 2 * kD});
  add(mh + "rnn_proj.bias", {mh + "rnn_proj.bias"}, {3 * kRank});
  add(mh + "hidden_out.weight", {mh + "hidden_out.weight"}, {kD, kRank});
  add(mh + "hidden_out.bias", {mh + "hidden_out.bias"}, {kD});
  add(mh + "dflare_norm.weight", {mh + "dflare_norm.weight"}, {kD});

  // Validate every source (dtype bf16, columns = output columns) and that every checkpoint tensor is used.
  std::set<std::string> used;
  std::vector<std::vector<const StTensor*>> srcs(items.size());
  uint64_t params = 0;
  for (size_t i = 0; i < items.size(); ++i) {
    const Item& it = items[i];
    const int64_t cols = it.shape.size() == 2 ? it.shape[1] : -1;
    int64_t rows = 0;
    for (const std::string& name : it.src) {
      const StTensor* t = st.find(name);
      if (!t) return not_found("%s: tensor %s is missing", kDrafterFile, name.c_str());
      if (t->dtype != StDType::kBF16) return invalid_argument("%s: %s is %s, not BF16", kDrafterFile, name.c_str(), t->describe().c_str());
      if (t->shape.size() != it.shape.size()) return invalid_argument("%s: %s has shape %s", kDrafterFile, name.c_str(), t->describe().c_str());
      if (cols >= 0 && t->shape[1] != cols) return invalid_argument("%s: %s has shape %s", kDrafterFile, name.c_str(), t->describe().c_str());
      rows += t->shape[0];
      if (!used.insert(name).second) return internal_error("drafter converter: %s used twice", name.c_str());
      params += static_cast<uint64_t>(t->numel());
      srcs[i].push_back(t);
    }
    if (rows != it.shape[0]) return invalid_argument("%s: %s rows %lld, want %lld", kDrafterFile, it.out.c_str(),
                                                     static_cast<long long>(rows), static_cast<long long>(it.shape[0]));
  }
  for (const StTensor& t : st.tensors())
    if (!used.count(t.name)) return invalid_argument("%s: unexpected tensor %s", kDrafterFile, t.name.c_str());

  std::vector<TensorInfo> infos;
  for (const Item& it : items) {
    TensorInfo ti;
    ti.name = it.out;
    ti.dtype = DType::kBF16;
    ti.layout = Layout::kPlain;
    ti.group = Group::kText;
    ti.shape = it.shape;
    infos.push_back(ti);
  }
  json::Value meta = json::Value::object();
  meta.set("converter", "2stroke-convert-drafter");
  meta.set("converter_version", 1);
  meta.set("model", "inkling2-mini-drafter");
  meta.set("source_dir", o.model_dir);
  meta.set("source_file", std::string(kDrafterFile));
  meta.set("source_bytes", static_cast<int64_t>(st.file_bytes()));
  {
    char hx[24];
    std::snprintf(hx, sizeof(hx), "%016llx", static_cast<unsigned long long>(hash64(st.header_text(), st.header_bytes())));
    meta.set("source_header_hash64", std::string(hx));
  }
  meta.set("source_params", static_cast<int64_t>(params));
  meta.set("created_unix", static_cast<int64_t>(std::time(nullptr)));
  {
    TS_ASSIGN_OR_RETURN(json::Value root, json::parse(config_text));
    const json::Value* m = root.find("mtp_config");
    meta.set("mtp_config", *m);
  }
  FileOptions fo;
  fo.model_id = kModelInkling2MiniDrafter;
  fo.dense_mode = DenseMode::kBF16;
  fo.q8_group = 0;
  fo.q8_method = 0;
  fo.config = cfg;
  fo.meta_json = json::serialize(meta);
  FileWriter w;
  TS_RETURN_IF_ERROR(w.begin(o.out_path, fo, infos));
  std::vector<uint8_t> buf;
  for (size_t i = 0; i < items.size(); ++i) {
    buf.clear();
    for (const StTensor* t : srcs[i]) buf.insert(buf.end(), t->data, t->data + t->nbytes);
    TS_RETURN_IF_ERROR(w.write(i, buf.data(), buf.size()).with_context(items[i].out));
  }
  TS_RETURN_IF_ERROR(w.finish());
  DrafterConvertStats s;
  s.tensors = items.size();
  s.source_params = params;
  s.data_bytes = w.data_bytes();
  s.file_bytes = w.file_bytes();
  s.seconds = timer.elapsed_s();
  return s;
}

Result<DrafterConvertStats> convert_inkling2_mini_drafter_source(const ModelSource& source, const std::string& out_path) {
  Timer timer;
  const TensorList& tl = source.tensors();
  if (!tl.find("mtp.fuse_weight")) return not_found("no embedded mtp.* drafter tensors");
  const std::string& config_text = source.config_text();
  TS_ASSIGN_OR_RETURN(ModelConfig cfg, parse_drafter_config(config_text));

  struct Item {
    std::string out;
    std::vector<std::string> src;
    std::vector<int64_t> shape;
  };
  std::vector<Item> items;
  auto add = [&](std::string out, std::vector<std::string> src, std::vector<int64_t> shape) {
    items.push_back({std::move(out), std::move(src), std::move(shape)});
  };
  add("fuse_weight", {"fuse_weight"}, {4, 4});
  add("mask_embed", {"mask_embed"}, {kD});
  add("norm.weight", {"norm.weight"}, {kD});
  for (int l = 0; l < kLayersD; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    const std::string a = p + "self_attn.";
    add(p + "input_layernorm.weight", {p + "input_layernorm.weight"}, {kD});
    add(p + "post_attention_layernorm.weight", {p + "post_attention_layernorm.weight"}, {kD});
    add(p + "dflare_norm.weight", {p + "dflare_norm.weight"}, {kD});
    add(a + "q_norm.weight", {a + "q_norm.weight"}, {128});
    add(a + "k_norm.weight", {a + "k_norm.weight"}, {128});
    add(a + "k_norm_ctx.weight", {a + "k_norm_ctx.weight"}, {128});
    add(p + "qkv", {a + "q_proj.weight", a + "k_proj.weight", a + "v_proj.weight"}, {kQ + 2 * kKv, kD});
    add(p + "kv_ctx", {a + "k_proj_ctx.weight", a + "v_proj_ctx.weight"}, {2 * kKv, kD});
    add(a + "o_proj.weight", {a + "o_proj.weight"}, {kD, kQ});
    add(p + "mlp.gate_proj.weight", {p + "mlp.gate_proj.weight"}, {kInterD, kD});
    add(p + "mlp.up_proj.weight", {p + "mlp.up_proj.weight"}, {kInterD, kD});
    add(p + "mlp.down_proj.weight", {p + "mlp.down_proj.weight"}, {kD, kInterD});
  }
  const std::string mh = "markov_head.";
  add(mh + "markov_w1.weight", {mh + "markov_w1.weight"}, {kCodeRows, kRank});
  add(mh + "rnn_proj.weight", {mh + "rnn_proj.weight"}, {3 * kRank, 2 * kRank + 2 * kD});
  add(mh + "rnn_proj.bias", {mh + "rnn_proj.bias"}, {3 * kRank});
  add(mh + "hidden_out.weight", {mh + "hidden_out.weight"}, {kD, kRank});
  add(mh + "hidden_out.bias", {mh + "hidden_out.bias"}, {kD});
  add(mh + "dflare_norm.weight", {mh + "dflare_norm.weight"}, {kD});

  std::vector<std::vector<const StTensor*>> srcs(items.size());
  uint64_t params = 0;
  for (size_t i = 0; i < items.size(); ++i) {
    const Item& it = items[i];
    for (const std::string& name : it.src) {
      const StTensor* t = tl.find("mtp." + name);
      if (!t) return not_found("drafter: tensor mtp.%s is missing", name.c_str());
      if (t->dtype != StDType::kBF16) return invalid_argument("drafter: mtp.%s is not BF16", name.c_str());
      params += static_cast<uint64_t>(t->numel());
      srcs[i].push_back(t);
    }
  }
  std::vector<TensorInfo> infos;
  for (const Item& it : items) {
    TensorInfo ti;
    ti.name = it.out;
    ti.dtype = DType::kBF16;
    ti.layout = Layout::kPlain;
    ti.group = Group::kText;
    ti.shape = it.shape;
    infos.push_back(ti);
  }
  FileOptions fo;
  fo.model_id = kModelInkling2MiniDrafter;
  fo.dense_mode = DenseMode::kBF16;
  fo.config = cfg;
  fo.meta_json = "{}";
  FileWriter w;
  TS_RETURN_IF_ERROR(w.begin(out_path, fo, infos));
  std::vector<uint8_t> buf;
  for (size_t i = 0; i < items.size(); ++i) {
    buf.clear();
    for (const StTensor* t : srcs[i]) buf.insert(buf.end(), t->data, t->data + t->nbytes);
    TS_RETURN_IF_ERROR(w.write(i, buf.data(), buf.size()).with_context(items[i].out));
  }
  TS_RETURN_IF_ERROR(w.finish());
  DrafterConvertStats s;
  s.tensors = items.size();
  s.source_params = params;
  s.data_bytes = w.data_bytes();
  s.file_bytes = w.file_bytes();
  s.seconds = timer.elapsed_s();
  return s;
}

Status build_inkling2_drafter_memory(const ModelSource& source, WeightFile* out) {
  if (!out) return invalid_argument("build_inkling2_drafter_memory: null out");
  const TensorList& tl = source.tensors();
  if (!tl.find("mtp.fuse_weight")) return not_found("no embedded mtp.* drafter tensors");
  TS_ASSIGN_OR_RETURN(ModelConfig cfg, parse_drafter_config(source.config_text()));

  struct Item {
    std::string out;
    std::vector<std::string> src;
    std::vector<int64_t> shape;
  };
  std::vector<Item> items;
  auto add = [&](std::string o, std::vector<std::string> src, std::vector<int64_t> shape) {
    items.push_back({std::move(o), std::move(src), std::move(shape)});
  };
  add("fuse_weight", {"fuse_weight"}, {4, 4});
  add("mask_embed", {"mask_embed"}, {kD});
  add("norm.weight", {"norm.weight"}, {kD});
  for (int l = 0; l < kLayersD; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    const std::string a = p + "self_attn.";
    add(p + "input_layernorm.weight", {p + "input_layernorm.weight"}, {kD});
    add(p + "post_attention_layernorm.weight", {p + "post_attention_layernorm.weight"}, {kD});
    add(p + "dflare_norm.weight", {p + "dflare_norm.weight"}, {kD});
    add(a + "q_norm.weight", {a + "q_norm.weight"}, {128});
    add(a + "k_norm.weight", {a + "k_norm.weight"}, {128});
    add(a + "k_norm_ctx.weight", {a + "k_norm_ctx.weight"}, {128});
    add(p + "qkv", {a + "q_proj.weight", a + "k_proj.weight", a + "v_proj.weight"}, {kQ + 2 * kKv, kD});
    add(p + "kv_ctx", {a + "k_proj_ctx.weight", a + "v_proj_ctx.weight"}, {2 * kKv, kD});
    add(a + "o_proj.weight", {a + "o_proj.weight"}, {kD, kQ});
    add(p + "mlp.gate_proj.weight", {p + "mlp.gate_proj.weight"}, {kInterD, kD});
    add(p + "mlp.up_proj.weight", {p + "mlp.up_proj.weight"}, {kInterD, kD});
    add(p + "mlp.down_proj.weight", {p + "mlp.down_proj.weight"}, {kD, kInterD});
  }
  const std::string mh = "markov_head.";
  add(mh + "markov_w1.weight", {mh + "markov_w1.weight"}, {kCodeRows, kRank});
  add(mh + "rnn_proj.weight", {mh + "rnn_proj.weight"}, {3 * kRank, 2 * kRank + 2 * kD});
  add(mh + "rnn_proj.bias", {mh + "rnn_proj.bias"}, {3 * kRank});
  add(mh + "hidden_out.weight", {mh + "hidden_out.weight"}, {kD, kRank});
  add(mh + "hidden_out.bias", {mh + "hidden_out.bias"}, {kD});
  add(mh + "dflare_norm.weight", {mh + "dflare_norm.weight"}, {kD});

  std::vector<std::vector<const StTensor*>> srcs(items.size());
  std::vector<TensorInfo> infos;
  infos.reserve(items.size());
  uint64_t off = 0;
  for (size_t i = 0; i < items.size(); ++i) {
    uint64_t nb = 0;
    for (const std::string& name : items[i].src) {
      const StTensor* t = tl.find("mtp." + name);
      if (!t) return not_found("drafter: tensor mtp.%s is missing", name.c_str());
      if (t->dtype != StDType::kBF16) return invalid_argument("drafter: mtp.%s is not BF16", name.c_str());
      srcs[i].push_back(t);
      nb += t->nbytes;
    }
    TensorInfo ti;
    ti.name = items[i].out;
    ti.dtype = DType::kBF16;
    ti.layout = Layout::kPlain;
    ti.group = Group::kText;
    ti.shape = items[i].shape;
    ti.offset = off;
    ti.nbytes = nb;
    off = align_up(off + nb, kTensorAlign);
    infos.push_back(std::move(ti));
  }
  std::vector<uint8_t> data(static_cast<size_t>(off), 0);
  for (size_t i = 0; i < items.size(); ++i) {
    size_t dst = static_cast<size_t>(infos[i].offset);
    for (const StTensor* t : srcs[i]) {
      std::memcpy(data.data() + dst, t->data, static_cast<size_t>(t->nbytes));
      dst += static_cast<size_t>(t->nbytes);
    }
  }
  FileHeader h{};
  h.format_version = kFormatVersion;
  h.model_id = kModelInkling2MiniDrafter;
  h.dense_mode = static_cast<uint32_t>(DenseMode::kBF16);
  h.data_bytes = off;
  h.text_bytes = off;
  out->open_memory(h, cfg, std::move(infos), std::move(data), "<inkling2-drafter>");
  return Status::ok();
}

}  // namespace weights
}  // namespace ts
