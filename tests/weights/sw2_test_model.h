// A small Qwen3 folder on disk for the pack tests, and a temporary directory.
#pragma once

#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "core/test.h"
#include "server/json.h"
#include "weights/hf_detect.h"
#include "weights/hf_folder.h"

namespace ts {
namespace weights {
namespace sw2_test {

class TempDir {
 public:
  TempDir() {
    const char* d = std::getenv("TMPDIR");
    std::string t = std::string(d && *d ? d : "/tmp") + "/2stroke_sw2_XXXXXX";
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

inline void write_file(const std::string& path, const std::string& bytes) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}
inline std::string read_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}
inline bool exists(const std::string& path) {
  struct stat st;
  return ::lstat(path.c_str(), &st) == 0;
}
inline std::vector<std::string> names_in(const std::string& dir) {
  std::vector<std::string> out;
  if (DIR* d = ::opendir(dir.c_str())) {
    while (const dirent* e = ::readdir(d))
      if (std::string(e->d_name) != "." && std::string(e->d_name) != "..") out.push_back(e->d_name);
    ::closedir(d);
  }
  return out;
}

struct SmallTensor {
  std::string name, dtype;
  std::vector<int64_t> shape;
  std::string data;
};

// The model's texts and tensors can be changed before write().
struct SmallModel {
  std::string config, quant, generation, license = "The license text.\n";
  std::vector<SmallTensor> tensors;

  explicit SmallModel(bool nvfp4 = false, bool tied = false) {
    const int D = 32, H = 4, G = 2, hd = 16, F = 48, V = 40, L = 2;
    config = std::string(R"({"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":32,"num_hidden_layers":2,)") +
             R"("num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"intermediate_size":48,"vocab_size":40,)"
             R"("max_position_embeddings":512,"rms_norm_eps":1e-06,"rope_theta":1000000,"bos_token_id":3,"eos_token_id":5,)"
             R"("hidden_act":"silu","attention_bias":false,"attention_dropout":0.0,"rope_scaling":null,"sliding_window":null,)"
             R"("use_sliding_window":false,"max_window_layers":2,"initializer_range":0.02,"use_cache":true,)"
             R"("transformers_version":"4.51.0","torch_dtype":"bfloat16","tie_word_embeddings":)" +
             (tied ? "true" : "false");
    if (nvfp4)
      config += R"(,"layer_types":["full_attention","full_attention"],"quantization_config":{"config_groups":{"group_0":)"
                R"({"input_activations":{"dynamic":false,"num_bits":4,"type":"float","group_size":16},"weights":)"
                R"({"dynamic":false,"num_bits":4,"type":"float","group_size":16},"targets":["Linear"]}},"ignore":["lm_head"],)"
                R"("quant_algo":"NVFP4","kv_cache_scheme":{"dynamic":false,"num_bits":8,"type":"float"},)"
                R"("producer":{"name":"modelopt","version":"0.35.0"},"quant_method":"modelopt"})";
    config += "}";
    if (nvfp4)
      quant = R"({"producer":{"name":"modelopt","version":"0.35.0"},"quantization":{"quant_algo":"NVFP4",)"
              R"("kv_cache_quant_algo":"FP8","group_size":16,"exclude_modules":["lm_head"]}})";
    generation = R"({"eos_token_id":[5,3],"bos_token_id":3,"pad_token_id":3,"do_sample":true,"temperature":0.6,"top_k":20,"top_p":0.95})";
    auto bf16 = [&](const std::string& n, std::vector<int64_t> s) { add(n + ".weight", "BF16", std::move(s)); };
    auto lin = [&](const std::string& n, int64_t out, int64_t in) {
      if (!nvfp4) return bf16(n, {out, in});
      add(n + ".weight", "U8", {out, in / 2});
      add(n + ".weight_scale", "F8_E4M3", {out, in / 16});
      add(n + ".weight_scale_2", "F32", {});
      add(n + ".input_scale", "F32", {});
    };
    bf16("model.embed_tokens", {V, D});
    bf16("model.norm", {D});
    if (!tied) bf16("lm_head", {V, D});
    if (tied) {
      tensors.push_back(tensors[0]);  // the second copy of the embedding
      tensors.back().name = "lm_head.weight";
    }
    for (int l = 0; l < L; ++l) {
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
        add(p + "self_attn.k_proj.k_scale", "F32", {});
        add(p + "self_attn.v_proj.v_scale", "F32", {});
      }
    }
  }

  // Finite, positive, different everywhere.
  void add(const std::string& name, const std::string& dtype, std::vector<int64_t> shape) {
    size_t n = 1;
    for (int64_t d : shape) n *= static_cast<size_t>(d);
    SmallTensor t{name, dtype, std::move(shape), {}};
    for (size_t i = 0; i < n; ++i) {
      const uint32_t v = static_cast<uint32_t>(tensors.size() + 1) * 7919 + static_cast<uint32_t>(i) * 31;
      if (dtype == "F32") {
        const float f = 0.5f + static_cast<float>(v % 1000) / 1000;
        t.data.append(reinterpret_cast<const char*>(&f), 4);
      } else if (dtype == "BF16") {
        const uint16_t b = static_cast<uint16_t>(0x3c00 + v % 0x200);
        t.data.append(reinterpret_cast<const char*>(&b), 2);
      } else {
        t.data += static_cast<char>(dtype == "U8" ? v & 0xff : v % 0x7f);
      }
    }
    tensors.push_back(std::move(t));
  }

  static std::string st(const std::vector<SmallTensor>& list) {
    std::string header = "{", data;
    for (const SmallTensor& t : list) {
      header += (header.size() > 1 ? "," : "") + json::quote(t.name) + ":{\"dtype\":\"" + t.dtype + "\",\"shape\":[";
      for (size_t i = 0; i < t.shape.size(); ++i) header += (i ? "," : "") + std::to_string(t.shape[i]);
      header += "],\"data_offsets\":[" + std::to_string(data.size()) + ",";
      data += t.data;
      header += std::to_string(data.size()) + "]}";
    }
    header += "}";
    std::string out(8, '\0');
    for (int i = 0; i < 8; ++i) out[static_cast<size_t>(i)] = static_cast<char>((header.size() >> (8 * i)) & 0xff);
    return out + header + data;
  }

  void write(const std::string& dir, bool sharded = false) const {
    write_file(dir + "/config.json", config);
    if (!quant.empty()) write_file(dir + "/hf_quant_config.json", quant);
    if (!generation.empty()) write_file(dir + "/generation_config.json", generation);
    write_file(dir + "/tokenizer.json", "{\"tokenizer\":\"\xc3\xa9\"}");
    write_file(dir + "/tokenizer_config.json", "{}");
    write_file(dir + "/merges.txt", "a b\n");
    write_file(dir + "/chat_template.jinja", std::string("{{ a }}\0\n", 9));
    if (!license.empty()) write_file(dir + "/LICENSE", license);
    if (!sharded) return write_file(dir + "/model.safetensors", st(tensors));
    const size_t half = tensors.size() / 2;
    const std::vector<SmallTensor> a(tensors.begin(), tensors.begin() + static_cast<long>(half)), b(tensors.begin() + static_cast<long>(half), tensors.end());
    write_file(dir + "/a-1.safetensors", st(a));
    write_file(dir + "/a-2.safetensors", st(b));
    std::string map;
    for (size_t i = 0; i < tensors.size(); ++i)
      map += (i ? "," : "") + json::quote(tensors[i].name) + ":\"" + (i < half ? "a-1" : "a-2") + ".safetensors\"";
    write_file(dir + "/model.safetensors.index.json", "{\"metadata\":{},\"weight_map\":{" + map + "}}");
  }
};

inline DetectOptions untested() {
  DetectOptions o;
  o.allow_untested = true;
  return o;
}

}  // namespace sw2_test
}  // namespace weights
}  // namespace ts
