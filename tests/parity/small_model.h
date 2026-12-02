// A small random Qwen3 folder (BF16, real sizes are values), its CPU reference and reference files, for the assembly tests.
#pragma once

#include <dirent.h>
#include <unistd.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "core/log.h"
#include "core/test.h"
#include "blocks/nvfp4_format.h"
#include "family/qwen3_blocks.h"
#include "lm/fake_blocks.h"
#include "lm/host_dense.h"
#include "parity/parity.h"
#include "ref/qwen3.h"

namespace ts {
namespace test_parity {

struct Quiet {
  Quiet() { set_log_sink([](LogLevel, const std::string&) {}); }
  ~Quiet() { set_log_sink(nullptr); }
};

class Dir {
 public:
  Dir() {
    const char* d = std::getenv("TMPDIR");
    path = std::string(d && *d ? d : "/tmp") + "/2stroke_asm_XXXXXX";
    REQUIRE(::mkdtemp(&path[0]) != nullptr);
  }
  ~Dir() {
    if (DIR* d = ::opendir(path.c_str())) {
      while (const dirent* e = ::readdir(d)) ::unlink((path + "/" + e->d_name).c_str());
      ::closedir(d);
    }
    ::rmdir(path.c_str());
  }
  void write(const std::string& name, const std::string& bytes) const { std::ofstream(path + "/" + name, std::ios::binary) << bytes; }
  std::string path;
};

struct SmallSizes {
  int D = 64, F = 128, H = 4, G = 2, d = 32, L = 3, V = 320, ids = 300;
  bool tied = false;
  // The projections in NVFP4 (random codes and scales), or BF16 with the values of exactly those: with s_power2, where every product is
  // exact in BF16, the two are the same model.
  enum class Projections { kPlain, kNvfp4, kNvfp4Ct, kTwin } projections = Projections::kPlain;
  bool s_power2 = true;
  bool bad_scale = false;  // a NaN scale code
};

// Folder with random weights; a real layout in small.
struct SmallFolder : Dir {
  SmallSizes z;
  explicit SmallFolder(SmallSizes sizes = SmallSizes(), unsigned seed = 1) : z(sizes) {
    auto n = [](int v) { return std::to_string(v); };
    std::string quant_config;
    auto write_config = [&] {
      write("config.json", "{\"architectures\":[\"Qwen3ForCausalLM\"],\"model_type\":\"qwen3\",\"attention_bias\":false,\"attention_dropout\":0.0,\"bos_token_id\":3,"
          "\"eos_token_id\":5,\"head_dim\":" + n(z.d) + ",\"hidden_act\":\"silu\",\"hidden_size\":" + n(z.D) + ",\"intermediate_size\":" + n(z.F) +
          ",\"max_position_embeddings\":256,\"num_attention_heads\":" + n(z.H) + ",\"num_hidden_layers\":" + n(z.L) + ",\"num_key_value_heads\":" + n(z.G) +
          ",\"rms_norm_eps\":1e-06,\"rope_scaling\":null,\"rope_theta\":1000000,\"sliding_window\":null,\"tie_word_embeddings\":" + (z.tied ? "true" : "false") +
          ",\"use_sliding_window\":false,\"vocab_size\":" + n(z.V) + quant_config + "}");
    };
    write_config();
    write("generation_config.json", "{\"eos_token_id\":[5,3],\"do_sample\":true,\"temperature\":0.6,\"top_k\":20,\"top_p\":0.95}");
    write("tokenizer.json", "{}");
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal;
    if (z.projections == SmallSizes::Projections::kNvfp4)
      write("hf_quant_config.json", std::string("{\"producer\":{\"name\":\"modelopt\",\"version\":\"0\"},\"quantization\":{\"quant_algo\":\"NVFP4\",\"kv_cache_quant_algo\":\"FP8\",") +
                                        "\"group_size\":16,\"exclude_modules\":[" + (z.tied ? "" : "\"lm_head\"") + "]}}");
    std::string head = "{", data;
    auto tensor = [&](const std::string& name, const char* dtype, std::vector<int> shape, const std::string& bytes) {
      head += (head.size() > 1 ? ",\"" : "\"") + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[";
      for (size_t i = 0; i < shape.size(); ++i) head += (i ? "," : "") + n(shape[i]);
      head += "],\"data_offsets\":[" + std::to_string(data.size()) + "," + std::to_string(data.size() + bytes.size()) + "]}";
      data += bytes;
    };
    if (z.projections == SmallSizes::Projections::kNvfp4Ct) {
      const std::string scheme = "\"actorder\":null,\"block_structure\":null,\"group_size\":16,\"num_bits\":4,\"observer\":\"mse\",\"observer_kwargs\":{},\"strategy\":\"tensor_group\",\"symmetric\":true,\"type\":\"float\"";
      quant_config = ",\"quantization_config\":{\"quant_method\":\"compressed-tensors\",\"format\":\"nvfp4-pack-quantized\",\"quantization_status\":\"compressed\",\"ignore\":[" + std::string(z.tied ? "" : "\"lm_head\"") +
                     "],\"kv_cache_scheme\":null,\"sparsity_config\":{},\"transform_config\":{},\"config_groups\":{\"group_0\":{\"targets\":[\"Linear\"],\"output_activations\":null,\"weights\":{\"dynamic\":false," + scheme +
                     "},\"input_activations\":{\"dynamic\":\"local\"," + scheme + "}}}}";
      write_config();
    }
    int matrices = 0;
    // A projection, as NVFP4 or as the BF16 values of the same codes.
    auto quantized = [&](const std::string& name, int out, int in) {
      const size_t nc = static_cast<size_t>(out) * in / 2, ns = static_cast<size_t>(out) * in / 16;
      std::mt19937 r2(static_cast<unsigned>(1000 + matrices));
      std::string codes(nc, 0), scales(ns, 0);
      for (char& c : codes) c = static_cast<char>(r2());
      for (char& c : scales) c = static_cast<char>(0x2c + r2() % 16);
      if (z.bad_scale && matrices == 9) scales[ns / 2] = 0x7f;
      const float S = (z.s_power2 ? 1.0f : 0.77f + 0.01f * static_cast<float>(matrices)) / static_cast<float>(8 << (matrices % 3));
      ++matrices;
      auto f32 = [](float f) { return std::string(reinterpret_cast<const char*>(&f), 4); };
      if (z.projections == SmallSizes::Projections::kNvfp4) {
        tensor(name + ".weight", "U8", {out, in / 2}, codes);
        tensor(name + ".weight_scale", "F8_E4M3", {out, in / 16}, scales);
        tensor(name + ".weight_scale_2", "F32", {}, f32(S));
        tensor(name + ".input_scale", "F32", {}, f32(0.25f));
        if (name.find("k_proj") != std::string::npos) tensor(name + ".k_scale", "F32", {}, f32(1.0f));
        if (name.find("v_proj") != std::string::npos) tensor(name + ".v_scale", "F32", {}, f32(1.0f));
        return;
      }
      if (z.projections == SmallSizes::Projections::kNvfp4Ct) {
        tensor(name + ".weight_packed", "U8", {out, in / 2}, codes);
        tensor(name + ".weight_scale", "F8_E4M3", {out, in / 16}, scales);
        tensor(name + ".weight_global_scale", "F32", {1}, f32(1.0f / S));  // what is stored divides
        tensor(name + ".input_global_scale", "F32", {1}, f32(4.0f));
        return;
      }
      std::string v;
      std::vector<float> row(static_cast<size_t>(in));
      for (int o = 0; o < out; ++o) {
        blocks::nvfp4::decode_row(reinterpret_cast<const uint8_t*>(codes.data()) + static_cast<size_t>(o) * in / 2,
                                  reinterpret_cast<const uint8_t*>(scales.data()) + static_cast<size_t>(o) * in / 16, in, S, row.data());
        for (float f : row) {
          uint32_t u;
          std::memcpy(&u, &f, 4);
          if (z.s_power2) REQUIRE((u & 0xffffu) == 0);  // exact in BF16
          u += 0x7fffu + ((u >> 16) & 1u);
          const uint16_t b = static_cast<uint16_t>(u >> 16);
          v.append(reinterpret_cast<const char*>(&b), 2);
        }
      }
      tensor(name + ".weight", "BF16", {out, in}, v);
    };
    auto add = [&](const std::string& name, std::vector<int> shape, float scale, float offset = 0) {
      head += (head.size() > 1 ? ",\"" : "\"") + name + ".weight\":{\"dtype\":\"BF16\",\"shape\":[";
      size_t count = 1;
      for (size_t i = 0; i < shape.size(); ++i) {
        head += (i ? "," : "") + n(shape[i]);
        count *= static_cast<size_t>(shape[i]);
      }
      head += "],\"data_offsets\":[" + std::to_string(data.size()) + ",";
      for (size_t i = 0; i < count; ++i) {
        const float f = offset + scale * normal(rng);
        uint32_t u;
        std::memcpy(&u, &f, 4);
        const uint16_t b = static_cast<uint16_t>(u >> 16);
        data.append(reinterpret_cast<const char*>(&b), 2);
      }
      head += std::to_string(data.size()) + "]}";
    };
    add("model.embed_tokens", {z.V, z.D}, 1.0f);
    add("model.norm", {z.D}, 0.1f, 1.0f);
    if (!z.tied) add("lm_head", {z.V, z.D}, 0.5f);
    for (int l = 0; l < z.L; ++l) {
      const std::string p = "model.layers." + n(l) + ".";
      add(p + "input_layernorm", {z.D}, 0.1f, 1.0f);
      add(p + "post_attention_layernorm", {z.D}, 0.1f, 1.0f);
      add(p + "self_attn.q_norm", {z.d}, 0.2f, 1.0f);
      add(p + "self_attn.k_norm", {z.d}, 0.2f, 1.0f);
      const struct {
        const char* name;
        int out, in;
        float scale;
      } projections[] = {{"self_attn.q_proj", z.H * z.d, z.D, 0.12f}, {"self_attn.k_proj", z.G * z.d, z.D, 0.12f},
                         {"self_attn.v_proj", z.G * z.d, z.D, 0.12f}, {"self_attn.o_proj", z.D, z.H * z.d, 0.1f},
                         {"mlp.gate_proj", z.F, z.D, 0.12f},          {"mlp.up_proj", z.F, z.D, 0.12f},
                         {"mlp.down_proj", z.D, z.F, 0.1f}};
      for (const auto& q : projections) {
        if (z.projections == SmallSizes::Projections::kPlain)
          add(p + q.name, {q.out, q.in}, q.scale);
        else
          quantized(p + q.name, q.out, q.in);
      }
    }
    head += "}";
    while (head.size() % 8 != 0) head += ' ';
    std::string len(8, '\0');
    for (int i = 0; i < 8; ++i) len[static_cast<size_t>(i)] = static_cast<char>((head.size() >> (8 * i)) & 0xff);
    write("model.safetensors", len + head + data);
  }
  family::CreateOptions create() const {
    family::CreateOptions o;
    o.allow_untested = true;
    o.tokenizer_ids = z.ids;
    return o;
  }
  // FP32 logits of every position.
  std::vector<float> reference(const std::vector<int32_t>& ids) const {
    ref::qwen3::Config c;
    c.hidden = z.D;
    c.layers = z.L;
    c.heads = z.H;
    c.kv_heads = z.G;
    c.head_dim = z.d;
    c.ffn = z.F;
    c.vocab = z.V;
    c.rms_eps = 1e-6;
    c.rope_theta = 1e6;
    c.tied_head = z.tied;
    weights::SafetensorsFile f;
    REQUIRE_OK(f.open(path + "/model.safetensors"));
    ref::qwen3::Model m;
    REQUIRE_OK(m.bind(c, {&f}));
    ref::qwen3::Cache cache;
    const auto states = m.forward(cache, std::vector<int64_t>(ids.begin(), ids.end()));
    return m.head(states, 0, states.rows).v;
  }
};

inline std::vector<int32_t> prompt(int n, int salt, int ids = 300) {
  std::vector<int32_t> v;
  for (int i = 0; i < n; ++i) v.push_back((i * 37 + salt * 101 + i * i) % ids);
  return v;
}

inline std::string npy(const char* descr, const std::string& shape, const void* data, size_t bytes) {
  std::string h = "{'descr': '" + std::string(descr) + "', 'fortran_order': False, 'shape': (" + shape + "), }";
  while ((10 + h.size() + 1) % 64 != 0) h += ' ';
  h += '\n';
  std::string out("\x93NUMPY\x01\x00", 8);
  out += static_cast<char>(h.size() & 0xff);
  out += static_cast<char>(h.size() >> 8);
  return out + h + std::string(static_cast<const char*>(data), bytes);
}

// Writes a case: its ids and the logits of its last `last` positions (0: all).
inline void write_case(const Dir& d, const std::string& name, const std::vector<int32_t>& ids, const std::vector<float>& logits, int last = 0) {
  const size_t V = logits.size() / ids.size(), rows = last ? static_cast<size_t>(last) : ids.size();
  d.write(name + ".ids.npy", npy("<i4", std::to_string(ids.size()) + ",", ids.data(), ids.size() * 4));
  d.write(name + (last ? ".logits_last" + std::to_string(last) : std::string(".logits")) + ".npy",
          npy("<f4", std::to_string(rows) + ", " + std::to_string(V), logits.data() + (ids.size() - rows) * V, rows * V * 4));
}

// The model of a folder on the host device, all logits.
struct Rig {
  std::unique_ptr<backend::host::HostDevice> dev;
  std::unique_ptr<lm::StepCore> core;
  Rig(const std::string& path, const family::CreateOptions& o, lm::CoreOptions co = lm::CoreOptions(), bool all = true,
      size_t memory = size_t{1} << 30, bool stack = true,
      lm::MakeAttention attention = test_lm::host_attention(), int seqs = 4) {
    Quiet q;
    backend::host::HostOptions h = test_lm::host_options();
    h.total_memory = memory;
    dev = backend::host::create_host_device(h);
    family::Qwen3BlockOptions b;
    b.attention = std::move(attention);
    b.all_logits = all;
    b.stack_qkv = stack;
    b.upload.piece_bytes = 1 << 16;
    b.upload.pieces = 2;
    auto m = family::create({family::qwen3_dense_family(family::qwen3_blocks(b))}, *dev, path, o);
    REQUIRE_OK(m.status());
    if (co.kv_gb == 0) co.kv_gb = 0.05;
    co.max_seqs = std::min(co.max_seqs, seqs);
    auto c = lm::StepCore::create(*dev, std::move(m).value(), co);
    REQUIRE_OK(c.status());
    core = std::move(c).value();
  }
};

}  // namespace test_parity
}  // namespace ts
