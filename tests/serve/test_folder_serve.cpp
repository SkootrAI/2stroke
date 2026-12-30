// Serving a model folder end to end on the host device: a Qwen3-0.6B folder (its published config, a sparse weight file of
// zeros, a small tokenizer with Qwen3's ids), family::create with fake blocks, and HTTP requests. The flags and refusals
// of plan_folder. The last tests read the real 0.6B folder (TWOSTROKE_QWEN06_DIR) and SKIP without it.
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

#include "core/env.h"
#include "core/log.h"
#include "core/test.h"
#include "core/timer.h"
#include "engine/reasoning_tracker.h"
#include "family/qwen3_blocks.h"
#include "lm/fake_blocks.h"
#include "lm/host_dense.h"
#include "serve/folder_serve.h"
#include "support/http_client.h"
#include "text/pretokenizer.h"
#include "text/qwen3_chat.h"
#include "text/template_json.h"
#include "text/utf8.h"
#include "weights/pack.h"
#include "weights/sw2.h"

using namespace ts;
using namespace ts::serve;
namespace json = ts::json;

namespace {

struct Quiet {
  Quiet() { set_log_sink([](LogLevel, const std::string&) {}); }
  ~Quiet() { set_log_sink(nullptr); }
};

// Byte symbols; ids 0..255 but the line feed, which is 198 as in Qwen3's tokenizer; LF LF is 271.
int byte_id(int b) { return b == '\n' ? 198 : b == 198 ? '\n' : b; }
std::string symbol(int b) {
  auto printable = [](int x) { return (x >= 0x21 && x <= 0x7E) || (x >= 0xA1 && x <= 0xAC) || x >= 0xAE; };
  int cp = b;
  if (!printable(b)) {
    cp = 256;
    for (int x = 0; x < b; ++x) cp += !printable(x);
  }
  std::string s;
  text::append_utf8(static_cast<uint32_t>(cp), &s);
  return s;
}
std::string tokenizer_json(int think_close = 151668) {
  std::string j = "{\"normalizer\":{\"type\":\"NFC\"},\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Split\",\"pattern\":{\"Regex\":";
  text::tjson::write_string(text::kQwen3SplitPattern, &j);
  j += "},\"behavior\":\"Isolated\",\"invert\":false},{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"use_regex\":false}]},\"added_tokens\":[";
  const struct {
    const char* text;
    int id;
  } added[] = {{"<|endoftext|>", 151643}, {"<|im_start|>", 151644},   {"<|im_end|>", 151645},     {"<tool_call>", 151657},
               {"</tool_call>", 151658},  {"<tool_response>", 151665}, {"</tool_response>", 151666}, {"<think>", 151667}};
  for (const auto& a : added)
    j += "{\"id\":" + std::to_string(a.id) + ",\"content\":\"" + a.text + "\",\"special\":" + (a.id < 151657 ? "true" : "false") + "},";
  j += "{\"id\":" + std::to_string(think_close) + ",\"content\":\"</think>\",\"special\":false}],\"model\":{\"type\":\"BPE\",\"vocab\":{";
  for (int b = 0; b < 256; ++b) {
    text::tjson::write_string(symbol(b), &j);
    j += ":" + std::to_string(byte_id(b)) + ",";
  }
  text::tjson::write_string(symbol('\n') + symbol('\n'), &j);
  j += ":271},\"merges\":[[";
  text::tjson::write_string(symbol('\n'), &j);
  j += ",";
  text::tjson::write_string(symbol('\n'), &j);
  return j + "]]}}";
}

// layers == 2: small sizes that no profile has.
constexpr const char* kConfig =
    "{\"architectures\":[\"Qwen3ForCausalLM\"],\"attention_bias\":false,\"attention_dropout\":0.0,\"bos_token_id\":151643,"
    "\"eos_token_id\":151645,\"head_dim\":128,\"hidden_act\":\"silu\",\"hidden_size\":1024,\"initializer_range\":0.02,"
    "\"intermediate_size\":3072,\"max_position_embeddings\":40960,\"max_window_layers\":28,\"model_type\":\"qwen3\","
    "\"num_attention_heads\":16,\"num_hidden_layers\":28,\"num_key_value_heads\":8,\"rms_norm_eps\":1e-06,\"rope_scaling\":null,"
    "\"rope_theta\":1000000,\"sliding_window\":null,\"tie_word_embeddings\":true,\"torch_dtype\":\"bfloat16\","
    "\"transformers_version\":\"4.51.0\",\"use_cache\":true,\"use_sliding_window\":false,\"vocab_size\":151936}";
constexpr const char* kGeneration =
    "{\"bos_token_id\":151643,\"do_sample\":true,\"eos_token_id\":[151645,151643],\"pad_token_id\":151643,\"temperature\":0.6,"
    "\"top_k\":20,\"top_p\":0.95,\"transformers_version\":\"4.51.0\"}";

class Folder {
 public:
  std::string path;
  explicit Folder(bool small = false) {
    const int D = small ? 64 : 1024, F = small ? 128 : 3072, L = small ? 2 : 28, Q = small ? 64 : 2048, K = small ? 32 : 1024, hd = small ? 16 : 128;
    const char* d = std::getenv("TMPDIR");
    path = std::string(d && *d ? d : "/tmp") + "/2stroke_serve_XXXXXX";
    REQUIRE(::mkdtemp(&path[0]) != nullptr);
    std::string config = kConfig;
    if (small) {
      const std::pair<const char*, const char*> to[] = {{"\"hidden_size\":1024", "\"hidden_size\":64"}, {"\"intermediate_size\":3072", "\"intermediate_size\":128"},
          {"\"num_hidden_layers\":28", "\"num_hidden_layers\":2"}, {"\"max_window_layers\":28", "\"max_window_layers\":2"}, {"\"num_attention_heads\":16", "\"num_attention_heads\":4"},
          {"\"num_key_value_heads\":8", "\"num_key_value_heads\":2"}, {"\"head_dim\":128", "\"head_dim\":16"}};
      for (const auto& x : to) config.replace(config.find(x.first), std::string(x.first).size(), x.second);
    }
    write("config.json", config);
    write("generation_config.json", kGeneration);
    write("tokenizer.json", tokenizer_json());
    write("tokenizer_config.json", "{\"chat_template\":\"not the template\"}");
    std::string h = "{";
    uint64_t at = 0;
    auto add = [&](const std::string& name, std::vector<int64_t> shape) {
      uint64_t n = 2;
      for (int64_t x : shape) n *= static_cast<uint64_t>(x);
      h += (h.size() > 1 ? ",\"" : "\"") + name + ".weight\":{\"dtype\":\"BF16\",\"shape\":[";
      for (size_t i = 0; i < shape.size(); ++i) h += (i ? "," : "") + std::to_string(shape[i]);
      h += "],\"data_offsets\":[" + std::to_string(at) + "," + std::to_string(at + n) + "]}";
      at += n;
    };
    add("model.embed_tokens", {151936, D});
    add("model.norm", {D});
    for (int l = 0; l < L; ++l) {
      const std::string p = "model.layers." + std::to_string(l) + ".";
      add(p + "input_layernorm", {D});
      add(p + "post_attention_layernorm", {D});
      add(p + "self_attn.q_norm", {hd});
      add(p + "self_attn.k_norm", {hd});
      add(p + "self_attn.q_proj", {Q, D});
      add(p + "self_attn.k_proj", {K, D});
      add(p + "self_attn.v_proj", {K, D});
      add(p + "self_attn.o_proj", {D, Q});
      add(p + "mlp.gate_proj", {F, D});
      add(p + "mlp.up_proj", {F, D});
      add(p + "mlp.down_proj", {D, F});
    }
    h += "}";
    std::string n(8, '\0');
    for (int i = 0; i < 8; ++i) n[static_cast<size_t>(i)] = static_cast<char>((h.size() >> (8 * i)) & 0xff);
    write("model.safetensors", n + h);
    REQUIRE(::truncate((path + "/model.safetensors").c_str(), static_cast<off_t>(8 + h.size() + at)) == 0);  // zeros, no blocks
  }
  ~Folder() {
    if (DIR* d = ::opendir(path.c_str())) {
      while (const dirent* e = ::readdir(d)) ::unlink((path + "/" + e->d_name).c_str());
      ::closedir(d);
    }
    ::rmdir(path.c_str());
  }
  void write(const std::string& name, const std::string& bytes) const { std::ofstream(path + "/" + name, std::ios::binary) << bytes; }
};

// The shared folder of the tests that do not change it.
const Folder& folder() {
  static const Folder f;
  return f;
}

Config flags(const std::string& dir, std::vector<std::string> more = {}, bool allow = true) {
  std::vector<std::string> a = {"x", "--model=" + dir, "--port=0"};
  if (allow) {
    a.push_back("--allow-untested-model");
    a.push_back("--allow-unknown-template");
  }
  a.insert(a.end(), more.begin(), more.end());
  std::vector<const char*> v;
  for (const std::string& s : a) v.push_back(s.c_str());
  return std::move(Config::from_args(static_cast<int>(v.size()), v.data())).value();
}

using Script = std::function<std::vector<int32_t>(const test_lm::Hist&)>;
std::vector<family::Family> families(Script script = nullptr, std::shared_ptr<test_lm::FakeProbe> probe = nullptr) {
  if (!probe) probe = std::make_shared<test_lm::FakeProbe>();
  return {family::qwen3_dense_family([script, probe](backend::Device&, const family::OpenModel&, const family::Qwen3Dense& r) -> Result<lm::LmModel> {
    test_lm::FakeModelConfig c;
    c.embed_rows = r.spec.embed_rows;
    c.sample_rows = r.spec.sample_rows;
    c.token_base = 'a';
    c.token_mod = 26;
    c.eot = 151645;
    c.eot_trigger = -1;
    c.ban_ids = {151667};
    c.max_context = r.spec.max_context;
    c.kv = r.spec.state.kv;
    c.script = script;
    return test_lm::fake_model(c, probe);
  })};
}

Status plan_status(const std::string& dir, std::vector<std::string> more = {}, bool allow = true) {
  const auto f = families();
  return plan_folder(flags(dir, std::move(more), allow), f).status();
}
bool has(const Status& s, const std::string& part) { return !s.is_ok() && s.message().find(part) != std::string::npos; }
bool any_line(const std::vector<std::string>& lines, const std::string& part) {
  for (const std::string& l : lines)
    if (l.find(part) != std::string::npos) return true;
  return false;
}

// Writes one fixed reply after every chat prompt: what follows the last "<|im_start|>assistant\n".
Script reply_script(std::vector<int32_t> reply) {
  return [reply](const test_lm::Hist& h) -> std::vector<int32_t> {
    size_t start = h.size();
    while (start > 0 && h[start - 1] != 151644) --start;
    size_t n = 0;
    for (size_t i = start; i < h.size(); ++i)
      if (h[i] == 198) {
        n = h.size() - i - 1;
        break;
      }
    // an off prompt ends in <think> LFLF </think> LFLF
    if (n >= 4 && h[h.size() - n] == 151667 && h[h.size() - n + 1] == 271) n -= 4;
    if (n < reply.size()) return {reply[n]};
    return {151645};
  };
}
std::vector<int32_t> ids_of(const std::string& s) {
  std::vector<int32_t> v;
  for (char c : s) v.push_back(byte_id(static_cast<uint8_t>(c)));
  return v;
}
std::vector<int32_t> cat(std::vector<int32_t> a, const std::vector<int32_t>& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

struct Served {
  std::unique_ptr<backend::host::HostDevice> dev;
  std::vector<family::Family> fam;
  std::shared_ptr<test_lm::FakeProbe> probe = std::make_shared<test_lm::FakeProbe>();
  std::unique_ptr<FolderServer> server;
  explicit Served(Script script, std::vector<std::string> more = {}, const std::string& dir = folder().path, bool allow = true) {
    Quiet q;
    backend::host::HostOptions o = test_lm::host_options();
    o.total_memory = size_t{4} << 30;
    dev = backend::host::create_host_device(o);
    fam = families(std::move(script), probe);
    more.push_back("--warm-graphs=0");
    more.push_back("--kv-gb=1.2");
    auto p = plan_folder(flags(dir, more, allow), fam);
    REQUIRE_OK(p.status());
    auto s = FolderServer::start(std::move(p).value(), *dev);
    REQUIRE_OK(s.status());
    server = std::move(s).value();
  }
  std::string with_model(const std::string& body) {
    if (body.empty() || body.find("\"model\"") != std::string::npos) return body;
    return "{\"model\":" + json::quote(server->engine().model_info().id) + "," + body.substr(1);
  }
  json::Value call(const std::string& method, const std::string& path, const std::string& body = "", int want = 200) {
    auto r = testing::http_request(server->port(), method, path, with_model(body));
    CHECK(r.ok);
    if (r.status != want) std::fprintf(stderr, "    %s\n", r.body.c_str());
    REQUIRE(r.status == want);
    auto v = json::parse(r.body);
    REQUIRE(v.is_ok());
    return *v;
  }
  json::Value chat(const std::string& fields) {
    return call("POST", "/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]" + fields + "}");
  }
  ~Served() {
    server->stop();
    CHECK_EQ(probe->violations.load(), 0);
    CHECK_EQ(dev->violations(), 0u);
  }
};
const json::Value& message(const json::Value& r) { return *r.find("choices")->as_array()[0].find("message"); }

}  // namespace

TEST(folder_plan_takes_the_model_values) {
  Quiet q;
  const auto f = families();
  auto r = plan_folder(flags(folder().path), f);
  REQUIRE_OK(r.status());
  FolderPlan& p = **r;
  CHECK(is_model_source(folder().path));
  CHECK(!is_model_source(folder().path + "/config.json"));
  CHECK_EQ(p.about.spec.name, "qwen3-0.6b");
  const engine::ModelInfo& i = p.engine.scheduler.info;
  CHECK_EQ(i.id, "qwen3-0.6b");
  CHECK_EQ(p.engine.scheduler.prefix_cache_headroom, 2048);
  CHECK_EQ(i.max_context, 40960);  // the model's own
  CHECK_EQ(p.engine.core.max_context, 40960);
  CHECK_EQ(i.end_of_turn, 151645);
  CHECK(i.reply.kind == engine::ReplyFormat::Kind::kInlineThink);
  CHECK(i.reply.end_of_turn == (std::vector<engine::TokenId>{151645, 151643}));
  CHECK_EQ(i.reply.think_open, 151667);
  CHECK(engine::framing_matches(i));
  CHECK_EQ(std::string(p.chat->name()), "qwen3");
  CHECK(p.server.chat_format == p.chat);
  CHECK(p.vocab != nullptr);
  CHECK(p.server.sampling_defaults.set);
  CHECK_NEAR(p.server.sampling_defaults.thinking.temperature, 0.6, 1e-6);
  CHECK_NEAR(p.server.sampling_defaults.plain.temperature, 0.7, 1e-6);
  CHECK_NEAR(p.server.sampling_defaults.plain.top_p, 0.8, 1e-6);
  CHECK(p.server.reasoning.hard_off);  // Qwen3's off is no thinking
  CHECK(p.server.reasoning.none_is_off);
  CHECK_EQ(p.server.reasoning.default_budget, 0);  // no budget by default
  for (const char* part : {"model qwen3-0.6b (family qwen3, weights tested)", "28 layers", "BF16",
                           "context 40960 of the model's 40960", "turboquant", "template UNKNOWN, --allow-unknown-template",
                           "stop ids 151645, 151643", "thinking: temperature 0.6, top-p 0.95, top-k 20",
                           "no thinking: temperature 0.7, top-p 0.8, top-k 20"})
    CHECK(any_line(p.report, part));
}

TEST(folder_plan_flags) {
  Quiet q;
  const auto f = families();
  auto r = plan_folder(flags(folder().path, {"--max-context=4096", "--served-model-name=mine", "--default-temperature=0.1", "--default-top-k=5",
                                             "--default-repetition-penalty=1.1", "--default-max-tokens=77", "--constrained=false",
                                             "--prefill-chunk=256", "--prefix-cache-headroom=8192", "--max-seqs=3", "--default-reasoning=off"}), f);
  REQUIRE_OK(r.status());
  FolderPlan& p = **r;
  CHECK_EQ(p.engine.core.max_context, 4096);
  CHECK_EQ(p.server.max_context, 4096);
  CHECK_EQ(p.engine.scheduler.info.id, "mine");
  CHECK_EQ(p.engine.core.prefill_chunk, 256);
  CHECK_EQ(p.engine.scheduler.prefix_cache_headroom, 8192);
  CHECK_EQ(p.engine.core.max_batch, 3);
  for (const auto* s : {&p.server.sampling_defaults.thinking, &p.server.sampling_defaults.plain}) {
    CHECK_NEAR(s->temperature, 0.1, 1e-6);
    CHECK_EQ(s->top_k, 5);
    CHECK_NEAR(s->repetition_penalty, 1.1, 1e-6);
  }
  CHECK_NEAR(p.server.sampling_defaults.plain.top_p, 0.8, 1e-6);
  CHECK_EQ(p.server.default_max_tokens, 77);
  CHECK(p.vocab == nullptr);
  CHECK(!p.server.reasoning.default_on);
}

// The plan knows no device; the start does, and refuses before the weights.
TEST(folder_start_needs_a_device_with_the_kv_format) {
  Quiet q;
  auto dev = backend::host::create_host_device(test_lm::host_options());
  const auto fam = families();
  auto p = plan_folder(flags(folder().path, {"--kv-dtype=fp16+int8", "--warm-graphs=0", "--kv-gb=0.5"}), fam);
  REQUIRE_OK(p.status());
  CHECK(any_line((*p)->report, "KV fp16+int8"));
  CHECK(any_line((*p)->report, "compressed KV can reduce accuracy"));
  {
    auto plain = plan_folder(flags(folder().path, {"--kv-dtype=fp16", "--warm-graphs=0", "--kv-gb=0.5"}), fam);
    REQUIRE_OK(plain.status());
    CHECK(!any_line((*plain)->report, "reduce accuracy"));
  }
  for (const std::string& l : (*p)->report)
    for (const char* word : {"%", "KL", "top-1", "median", "points", "problems", "measured"}) CHECK(l.find(word) == std::string::npos);
  const Status s = FolderServer::start(std::move(p).value(), *dev).status();
  CHECK(has(s, "fp16+int8") && has(s, "not offered on " + dev->info().arch) && has(s, "gfx1201, gfx1151"));
}

TEST(folder_plan_refusals) {
  Quiet q;
  const std::string d = folder().path;
  // the two allow flags
  const Folder other(true);  // another size
  CHECK(has(plan_status(other.path, {}, false), "--allow-untested-model"));
  CHECK(has(plan_status(other.path, {"--allow-untested-model"}, false), "--allow-unknown-template"));
  CHECK(has(plan_status(other.path, {"--allow-unknown-template"}, false), "not tested"));
  CHECK(has(plan_status(d, {}, false), "--allow-unknown-template"));  // a tested model
  CHECK_OK(plan_status(d, {"--allow-unknown-template"}, false));
  CHECK_OK(plan_status(d));
  // flags
  CHECK_OK(plan_status(d, {"--prefix-cache-headroom=0"}));
  CHECK(has(plan_status(d, {"--prefix-cache-headroom=-1"}), "0..16777216"));
  CHECK(has(plan_status(d, {"--max-context=40961"}), "64..40960"));  // never above the model
  CHECK(has(plan_status(d, {"--kv-dtype=int8"}), "int8"));
  CHECK(has(plan_status(d, {"--kv-dtype=nonsense"}), "unknown KV type"));
  CHECK(has(plan_status(d, {"--kv-dtype=fp8"}), "has no kernels"));
  CHECK(has(plan_status(d, {"--kv-dtype=int8"}), "has no kernels"));
  for (const char* t : {"fp16", "fp16+int8", "int8-pair", "fp16+int4s", "fp16+nvfp4s"}) CHECK_OK(plan_status(d, {std::string("--kv-dtype=") + t}));
  CHECK_OK(plan_status(d, {"--vision=true"}));
  CHECK(has(plan_status(d, {"--drafter=x"}), "no meaning"));
  CHECK(has(plan_status(d, {"--tokenizer-dir=/x"}), "no meaning"));
  CHECK(has(plan_status(d, {"--alow-untested-model"}), "unknown flag"));
  CHECK(has(plan_status(d, {"--max-seqs=0"}), "max-seqs"));
  CHECK(has(plan_status(d, {"--default-top-p=0"}), "top_p"));
  CHECK(has(plan_status(d, {"--default-temperature=x"}), "default-temperature"));
  CHECK(has(plan_status(d, {"--default-reasoning=maybe"}), "default-reasoning"));
  CHECK(!plan_status(d + "/none").is_ok());
  // no family in this program
  CHECK(has(plan_folder(flags(d), {}).status(), "no family 'qwen3'"));
  // files
  Folder f;
  f.write("tokenizer.json", tokenizer_json(151660));
  CHECK(has(plan_status(f.path), "tokenizer"));
  f.write("tokenizer.json", "{}");
  CHECK(has(plan_status(f.path), "loading the tokenizer"));
  f.write("tokenizer.json", tokenizer_json());
  f.write("chat_template.jinja", "another one");
  CHECK(has(plan_status(f.path), "two different chat templates"));
  f.write("tokenizer_config.json", "{\"chat_template\":[{\"name\":\"default\",\"template\":\"x\"}]}");
  CHECK(has(plan_status(f.path), "supported: one text"));
  f.write("tokenizer_config.json", "{");
  CHECK(has(plan_status(f.path), "tokenizer_config.json"));
  f.write("tokenizer_config.json", "{}");
  CHECK_OK(plan_status(f.path));  // chat_template.jinja alone
  ::unlink((f.path + "/chat_template.jinja").c_str());
  CHECK(has(plan_status(f.path, {"--allow-untested-model"}, false), "no chat template"));
  CHECK_OK(plan_status(f.path));
  f.write("generation_config.json", "{\"unheard_of\":1}");
  CHECK(has(plan_status(f.path), "unheard_of"));
  f.write("generation_config.json", "{\"eos_token_id\":151645,\"max_new_tokens\":99,\"temperature\":0.3}");
  const auto fam = families();
  auto r = plan_folder(flags(f.path), fam);
  REQUIRE_OK(r.status());
  CHECK_EQ((*r)->server.default_max_tokens, 99);
  CHECK_NEAR((*r)->server.sampling_defaults.thinking.temperature, 0.3, 1e-6);
  CHECK(any_line((*r)->report, "template MISSING"));
  CHECK_EQ((*r)->engine.scheduler.info.reply.end_of_turn.size(), 1u);
}

// Nothing is put on a device before the folder is accepted, and no device code is an error there.
TEST(folder_start_failures) {
  Quiet q;
  auto dev = backend::host::create_host_device();
  const std::vector<family::Family> none = {family::qwen3_dense_family(nullptr)};
  auto p = plan_folder(flags(folder().path), none);
  REQUIRE_OK(p.status());
  auto s = FolderServer::start(std::move(p).value(), *dev);
  CHECK(has(s.status(), "no device code"));
  CHECK_EQ(dev->allocations().size(), 0u);
  const auto fam = families();
  auto p2 = plan_folder(flags(folder().path, {"--kv-gb=100"}), fam);
  REQUIRE_OK(p2.status());
  CHECK(FolderServer::start(std::move(p2).value(), *dev).status().code() == StatusCode::kResourceExhausted);
  CHECK_EQ(dev->live_buffers(), 0u);
}

TEST(folder_models_listing_and_health) {
  Served s(reply_script(ids_of("x")), {"--served-model-name=qwen-test", "--max-context=2048"});
  const json::Value list = s.call("GET", "/v1/models");
  REQUIRE(list.find("data")->size() == 1u);
  const json::Value& m = list.find("data")->as_array()[0];
  CHECK_EQ(m.find("id")->as_string(), "qwen-test");
  CHECK_EQ(m.find("max_model_len")->as_double(), 2048.0);
  CHECK_EQ(s.call("GET", "/v1/models/qwen-test").find("id")->as_string(), "qwen-test");
  s.call("GET", "/v1/models/other", "", 404);
  s.call("GET", "/health");
  s.call("POST", "/v1/chat/completions", "{\"model\":\"other\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}", 404);
  // images: a text model
  s.call("POST", "/v1/chat/completions",
         "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,AAAA\"}}]}]}", 400);
}

TEST(folder_chat_thinking_answer_and_off) {
  const std::vector<int32_t> think = cat(cat({151667, 198}, ids_of("why")), {198, 151668, 271});
  Served s(reply_script(cat(think, ids_of("Hello."))));
  json::Value r = s.chat("");
  CHECK_EQ(message(r).find("content")->as_string(), "Hello.");
  CHECK_EQ(message(r).find("reasoning_content")->as_string(), "why");
  CHECK_EQ(r.find("choices")->as_array()[0].find("finish_reason")->as_string(), "stop");
  CHECK_EQ(r.find("usage")->find("completion_tokens")->as_double(), static_cast<double>(think.size() + 6));
  CHECK_GT(r.find("usage")->find("completion_tokens_details")->find("reasoning_tokens")->as_double(), 0.0);
  // streamed: the same text
  auto h = testing::http_request(s.server->port(), "POST", "/v1/chat/completions",
                                 s.with_model("{\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}"));
  std::string content, reasoning;
  for (const std::string& d : testing::sse_data(h.body)) {
    auto v = json::parse(d);
    if (!v.is_ok() || !v->find("choices") || v->find("choices")->size() == 0) continue;
    const json::Value* delta = v->find("choices")->as_array()[0].find("delta");
    if (const json::Value* c = delta->find("content"); c && c->is_string()) content += c->as_string();
    if (const json::Value* c = delta->find("reasoning_content"); c && c->is_string()) reasoning += c->as_string();
  }
  CHECK_EQ(content, "Hello.");
  CHECK_EQ(reasoning, "why");
}

TEST(folder_chat_off_prompt_and_ban) {
  // The model would think whatever the prompt says: off bans <think>, so its next choice comes.
  Served s([](const test_lm::Hist& h) -> std::vector<int32_t> {
    if (h.back() == 271) return {151667, 'o'};
    if (h.back() == 'o') return {'k'};
    return {151645};
  });
  for (const char* off : {",\"reasoning_effort\":\"none\"", ",\"thinking\":{\"type\":\"disabled\"}", ",\"chat_template_kwargs\":{\"enable_thinking\":false}"}) {
    const json::Value r = s.chat(off);
    CHECK_EQ(message(r).find("content")->as_string(), "ok");
    const json::Value* rc = message(r).find("reasoning_content");
    CHECK(!rc || rc->is_null() || rc->as_string().empty());
  }
}

TEST(folder_completions_stop_on_every_end_id) {
  Served s([](const test_lm::Hist& h) -> std::vector<int32_t> {
    if (h.back() == 'z') return {151643};  // the second end id
    return {'z'};
  });
  const json::Value r = s.call("POST", "/v1/completions", "{\"prompt\":\"ab\",\"max_tokens\":9}");
  CHECK_EQ(r.find("choices")->as_array()[0].find("text")->as_string(), "z");
  CHECK_EQ(r.find("choices")->as_array()[0].find("finish_reason")->as_string(), "stop");
  const json::Value n = s.call("POST", "/v1/completions", "{\"prompt\":[97],\"max_tokens\":5,\"ignore_eos\":true}");  // a one-token prompt
  CHECK_EQ(n.find("usage")->find("prompt_tokens")->as_double(), 1.0);
  CHECK_EQ(n.find("usage")->find("completion_tokens")->as_double(), 5.0);
}

TEST(folder_tool_call_and_json) {
  const std::vector<int32_t> call = cat(cat({151657, 198}, ids_of("{\"name\": \"f\", \"arguments\": {\"a\": 1}}")), {198, 151658});
  Served s(reply_script(call));
  const std::string tools =
      ",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}}}}}]";
  const json::Value r = s.chat(tools);
  const json::Value* calls = message(r).find("tool_calls");
  REQUIRE(calls && calls->size() == 1u);
  CHECK_EQ(calls->as_array()[0].find("function")->find("name")->as_string(), "f");
  CHECK_EQ(r.find("choices")->as_array()[0].find("finish_reason")->as_string(), "tool_calls");
  // constrained: the mask leaves one value
  const json::Value j = s.chat(",\"reasoning_effort\":\"none\",\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"n\",\"schema\":{\"enum\":[\"k\"]}}}");
  const auto doc = json::parse(message(j).find("content")->as_string());  // white space around it is allowed
  REQUIRE(doc.is_ok());
  CHECK_EQ(doc->as_string(), "k");
}

// The model's sampling defaults reach the engine, per mode; a request field replaces one value. Seen through the seed:
// the fake samples from (history, seed) at a temperature above 0 and greedily at 0.
TEST(folder_sampling_defaults_apply) {
  const std::string q = ",\"max_tokens\":8,\"seed\":5";
  Served warm(nullptr);
  const std::string a = message(warm.chat(q)).find("content")->as_string();
  const std::string g = message(warm.chat(q + ",\"temperature\":0")).find("content")->as_string();
  CHECK(a != g);  // 0.6 by default
  Served cold(nullptr, {"--default-temperature=0"});
  CHECK_EQ(message(cold.chat(q)).find("content")->as_string(), g);
  CHECK_EQ(message(cold.chat(q + ",\"temperature\":0.6")).find("content")->as_string(), a);
}

// A .2sw version 2 file packed from a folder serves like the folder; version 1 and other files are not for this path.
TEST(folder_serves_a_packed_file) {
  Quiet q;
  Folder f(true), empty(true);
  const std::string file = empty.path + "/m.2sw";  // not inside the folder it is packed from
  {
    weights::HfFolder h;
    REQUIRE_OK(h.open(f.path));
    weights::DetectOptions o;
    o.allow_untested = true;
    auto m = weights::detect_hf_model(h, o);
    REQUIRE_OK(m.status());
    REQUIRE_OK(weights::pack_model(h, *m, file, weights::PackOptions()));
  }
  CHECK(is_model_source(file));
  empty.write("v1.2sw", "not a model");
  CHECK(!is_model_source(empty.path + "/v1.2sw"));
  CHECK(!is_model_source(empty.path + "/none.2sw"));
  std::string text[2];
  for (int i = 0; i < 2; ++i) {
    Served s(nullptr, {}, i ? file : f.path);
    text[i] = message(s.chat(",\"max_tokens\":12,\"seed\":3,\"temperature\":0.8")).find("content")->as_string();
    CHECK_EQ(s.server->engine().model_info().id, "qwen3");
  }
  CHECK(!text[0].empty());
  CHECK_EQ(text[0], text[1]);
  CHECK(has(plan_status(file, {}, false), "--allow-untested-model"));
}

// Two turns of a thinking chat: the next prompt drops the old thinking, so the first turn's sequence is cut at its stable
// part and continued. The answer is that of a server without a cache.
TEST(folder_second_turn_reuses_a_truncated_prefix) {
  // Every reply depends on the whole history.
  Script script = [](const test_lm::Hist& h) -> std::vector<int32_t> {
    size_t start = h.size();
    while (start > 0 && h[start - 1] != 151644) --start;
    const size_t n = h.size() - start - 10;  // "assistant" LF
    if (n == 0) return {151667};
    if (n == 1) return {198};
    if (n < 5) return {static_cast<int32_t>('a' + test_lm::fake_hash(h) % 26)};
    if (n == 5) return {198};
    if (n == 6) return {151668};
    if (n == 7) return {271};
    if (n < 14) return {static_cast<int32_t>('a' + test_lm::fake_hash(h) % 26)};
    return {151645};
  };
  Served cached(script, {"--single-tenant"}), cold(script, {"--prefix-cache=false"});
  const std::string user = std::string(80, 'u');
  auto body = [&](const std::string& answer, const std::string& reasoning) {
    std::string m = "{\"messages\":[{\"role\":\"user\",\"content\":\"" + user + "\"}";
    if (!answer.empty())
      m += ",{\"role\":\"assistant\",\"content\":\"" + answer + "\",\"reasoning_content\":\"" + reasoning + "\"},{\"role\":\"user\",\"content\":\"more\"}";
    return m + "]}";
  };
  const json::Value a = cached.call("POST", "/v1/chat/completions", body("", ""));
  const std::string answer = message(a).find("content")->as_string(), why = message(a).find("reasoning_content")->as_string();
  CHECK_EQ(answer.size(), 6u);
  CHECK_EQ(message(cold.call("POST", "/v1/chat/completions", body("", ""))).find("content")->as_string(), answer);
  const json::Value b = cached.call("POST", "/v1/chat/completions", body(answer, why));
  const json::Value c = cold.call("POST", "/v1/chat/completions", body(answer, why));
  CHECK_EQ(message(b).find("content")->as_string(), message(c).find("content")->as_string());
  CHECK_EQ(message(b).find("reasoning_content")->as_string(), message(c).find("reasoning_content")->as_string());
  CHECK_GT(b.find("usage")->find("prompt_tokens_details")->find("cached_tokens")->as_double(), 80.0);
  CHECK_EQ(cached.server->engine().stats().prefix_cache_truncations, 1u);
}

// The assembled model behind the server, from the folder to a reply: the real recipe, upload, walker and sampler, with the
// blocks on the host. All weights are zero, so the greedy reply is id 0 again and again; nothing may be flagged.
TEST(folder_serves_the_assembled_model) {
  Quiet q;
  Folder f(true);
  auto dev = backend::host::create_host_device(test_lm::host_options());
  family::Qwen3BlockOptions b;
  b.attention = test_lm::host_attention();
  const std::vector<family::Family> fam = {family::qwen3_dense_family(family::qwen3_blocks(b))};
  auto p = plan_folder(flags(f.path, {"--kv-gb=0.2", "--warm-graphs=0", "--max-context=512", "--prefill-chunk=64"}), fam);
  REQUIRE_OK(p.status());
  auto s = FolderServer::start(std::move(p).value(), *dev);
  REQUIRE_OK(s.status());
  auto r = testing::http_request((*s)->port(), "POST", "/v1/completions", "{\"model\":\"qwen3\",\"prompt\":\"abc\",\"max_tokens\":4,\"temperature\":0}");
  CHECK_EQ(r.status, 200);
  auto v = json::parse(r.body);
  REQUIRE(v.is_ok());
  CHECK_EQ(v->find("usage")->find("completion_tokens")->as_double(), 4.0);
  CHECK_EQ(v->find("choices")->as_array()[0].find("text")->as_string(), std::string(4, '\0'));
  (*s)->stop();
  CHECK_EQ(dev->violations(), 0u);
}

// A program without attention kernels refuses before it loads anything.
TEST(folder_without_attention_kernels) {
  Quiet q;
  Folder f(true);
  auto dev = backend::host::create_host_device();
  const std::vector<family::Family> fam = {family::qwen3_dense_family(family::qwen3_blocks(family::Qwen3BlockOptions()))};
  auto p = plan_folder(flags(f.path), fam);
  REQUIRE_OK(p.status());
  CHECK(has(FolderServer::start(std::move(p).value(), *dev).status(), "no attention kernels"));
  CHECK_EQ(dev->allocations().size(), 0u);
}

TEST(folder_context_limits) {
  Served s(reply_script(ids_of("x")), {"--max-context=64"});
  const json::Value e = s.call("POST", "/v1/completions", "{\"prompt\":\"" + std::string(64, 'a') + "\"}", 400);
  CHECK(e.find("error")->find("message")->as_string().find("maximum context length is 64") != std::string::npos);
}

TEST(folder_real_06b_is_planned_without_allowing_its_template) {
  const char* dir = std::getenv("TWOSTROKE_QWEN06_DIR");
  if (!dir || !*dir) SKIP("TWOSTROKE_QWEN06_DIR is not set");
  Quiet q;
  const auto f = families();
  auto r = plan_folder(flags(dir, {}, false), f);  // a tested model with its own template: no flag at all
  REQUIRE_OK(r.status());
  CHECK(any_line((*r)->report, "template known"));
  CHECK(any_line((*r)->report, "tokenizer 151669 ids"));
  CHECK_EQ((*r)->tokenizer->vocab_size(), 151669u);
}

TEST(folder_real_06b_serves) {
  const char* dir = std::getenv("TWOSTROKE_QWEN06_DIR");
  if (!dir || !*dir) SKIP("TWOSTROKE_QWEN06_DIR is not set");
  Served s([](const test_lm::Hist& h) -> std::vector<int32_t> {
    return h.back() == 9707 ? std::vector<int32_t>{151645} : std::vector<int32_t>{9707};  // "Hello"
  }, {}, dir, false);
  CHECK_EQ(message(s.chat("")).find("content")->as_string(), "Hello");
}

// ---- host memory under soak traffic --------------------------------------------------------------------------------
#if defined(__GLIBC__) && !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
namespace {

// Bytes in use in every malloc arena (malloc_info's totals: what the system gave, less what is free), so the threads'
// arenas count too. -1 when it cannot be read.
int64_t heap_in_use() {
  char* buf = nullptr;
  size_t len = 0;
  FILE* f = open_memstream(&buf, &len);
  if (!f) return -1;
  const int r = malloc_info(0, f);
  std::fclose(f);
  const std::string x = buf ? std::string(buf, len) : std::string();
  std::free(buf);
  if (r != 0) return -1;
  // The totals follow the last </heap>.
  const size_t tail = x.rfind("</heap>");
  if (tail == std::string::npos) return -1;
  auto num = [&](const char* tag) -> int64_t {
    const size_t at = x.find(tag, tail);
    if (at == std::string::npos) return 0;  // a total that is zero is left out
    const size_t v = x.find("size=\"", at);
    return v == std::string::npos ? -1 : std::atoll(x.c_str() + v + 6);
  };
  const int64_t fast = num("<total type=\"fast\""), rest = num("<total type=\"rest\""), mmap = num("<total type=\"mmap\""),
                system = num("<system type=\"current\"");
  if (fast < 0 || rest < 0 || mmap < 0 || system <= 0) return -1;
  return system - fast - rest + mmap;
}

// The request kinds of the 2-hour soak (tests/engine/litellm_compat.py soak), with their weights 3 3 2 2 1 1 0.3.
enum class Kind { kChat, kStream, kJson, kTool, kLong, kCancel, kOverCap };
Kind kind_of(uint64_t r) {
  const uint64_t x = r % 123;  // weights x10
  if (x < 30) return Kind::kChat;
  if (x < 60) return Kind::kStream;
  if (x < 80) return Kind::kJson;
  if (x < 100) return Kind::kTool;
  if (x < 110) return Kind::kLong;
  if (x < 120) return Kind::kCancel;
  return Kind::kOverCap;
}

constexpr int kCap = 2048;
const char kFiller[] = "The quick brown fox jumps over the lazy dog while the river runs past old stone bridges and quiet fields of wheat. ";
const char kMovie[] =
    "{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"movie\",\"schema\":{\"type\":\"object\",\"properties\":{"
    "\"title\":{\"type\":\"string\",\"minLength\":1,\"maxLength\":80},\"year\":{\"type\":\"integer\",\"minimum\":1900,\"maximum\":2030},"
    "\"genres\":{\"type\":\"array\",\"items\":{\"type\":\"string\",\"enum\":[\"drama\",\"comedy\",\"action\",\"horror\",\"sci-fi\"]},"
    "\"minItems\":1,\"maxItems\":3},\"rating\":{\"type\":\"number\",\"minimum\":0,\"maximum\":10},"
    "\"catalog_code\":{\"type\":\"string\",\"pattern\":\"^[A-Z]{3}-[0-9]{4}$\"},\"sequel\":{\"type\":[\"string\",\"null\"],\"maxLength\":80}},"
    "\"required\":[\"title\",\"year\",\"genres\",\"rating\",\"catalog_code\",\"sequel\"]}}}";
const char kTools[] =
    "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Get the weather in a city.\",\"parameters\":"
    "{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"},\"unit\":{\"type\":\"string\",\"enum\":[\"c\",\"f\"]}},\"required\":[\"city\"]}}},"
    "{\"type\":\"function\",\"function\":{\"name\":\"get_time\",\"description\":\"Get the local time in a city.\",\"parameters\":"
    "{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}]";

std::string user_body(const std::string& model, const std::string& text, const std::string& more) {
  return "{\"model\":" + json::quote(model) + ",\"messages\":[{\"role\":\"user\",\"content\":" + json::quote(text) + "}]" + more + "}";
}

// One soak request; empty, or what was wrong.
std::string soak_request(int port, const std::string& model, int w, int i, uint64_t r) {
  const std::string tag = "Worker " + std::to_string(w) + " request " + std::to_string(i) + ". ";
  const std::string stream = ",\"stream\":true,\"stream_options\":{\"include_usage\":true}";
  const char* effort[] = {"none", "low", "medium"};
  auto post = [&](const std::string& body, int want) -> std::string {
    const auto h = testing::http_request(port, "POST", "/v1/chat/completions", body);
    if (h.ok && h.status == want) return "";
    return "kind " + std::to_string(static_cast<int>(kind_of(r))) + ": status " + std::to_string(h.status) + " " + h.body.substr(0, 200);
  };
  switch (kind_of(r)) {
    case Kind::kChat:
      return post(user_body(model, tag + "Give me one fun fact about octopuses.", ",\"max_tokens\":" + std::to_string(8 << (r / 7 % 3)) + ",\"temperature\":0.8"), 200);
    case Kind::kStream:
      return post(user_body(model, tag + "Write a short story about a lighthouse.",
                            stream + ",\"max_tokens\":" + std::to_string(r / 7 % 2 ? 24 : 64) + ",\"temperature\":0.9,\"reasoning_effort\":\"" + effort[r / 11 % 3] + "\""), 200);
    case Kind::kJson:
      return post(user_body(model, "Invent a science-fiction movie and describe it.", stream + ",\"max_tokens\":96,\"temperature\":0.9,\"response_format\":" + kMovie), 200);
    case Kind::kTool:
      return post(user_body(model, tag + "Weather and time in Lisbon, please.",
                            stream + ",\"max_tokens\":64,\"temperature\":0.8,\"tools\":" + kTools + ",\"tool_choice\":" +
                                (r / 7 % 2 ? "\"required\"" : "{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"}}")), 200);
    case Kind::kLong: {
      std::string text = tag;
      const size_t chars = kCap / 4 + r / 7 % (kCap / 2);  // the test tokenizer has a token a byte: a quarter to three quarters of the cap
      while (text.size() < chars) text += kFiller;
      return post(user_body(model, text + "\nSummarize the text above in one sentence.", stream + ",\"max_tokens\":8,\"reasoning_effort\":\"none\""), 200);
    }
    case Kind::kCancel: {
      testing::HttpClient c(port);
      const std::string body = user_body(model, tag + "Write a very long essay about rivers.", ",\"stream\":true,\"max_tokens\":1000,\"reasoning_effort\":\"none\"");
      if (!c.send_raw("POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\nContent-Type: application/json\r\nContent-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n" + body))
        return "cancel: not sent";
      const std::string got = c.read_until("data: ", 2 + static_cast<int>(r / 7 % 20));
      c.close();
      return got.compare(0, 12, "HTTP/1.1 200") == 0 ? "" : "cancel: " + got.substr(0, 200);
    }
    case Kind::kOverCap: {
      std::string text;
      while (text.size() < kCap + 16) text += kFiller;
      return post(user_body(model, text, ",\"max_tokens\":16"), 400);
    }
  }
  return "no kind";
}

}  // namespace

// The soak's mix of requests through the Qwen3 folder server on the host device (HTTP, chat template, tokenizer,
// constraints, scheduler, prefix cache, core, KV pool): after a warm round, the bytes in use do not grow with the requests.
// A slow leak in the host code shows here as a slope per request. The GPU runtime's command records, which grow per token
// read until the stream is replaced, are not part of this test.
TEST(folder_soak_traffic_keeps_host_memory_level) {
  const int rounds = 4, per_worker = static_cast<int>(env_int("TWOSTROKE_HEAP_SOAK_REQUESTS", 20)), workers = 6;
  Served s([](const test_lm::Hist& h) -> std::vector<int32_t> {
    // A reply of 1..48 letters after the prompt, then the end of the turn; masks pick another id when this one is not allowed.
    size_t start = h.size();
    while (start > 0 && h[start - 1] != 151644) --start;
    const size_t n = h.size() - start;
    if (n > 12 + test_lm::fake_hash(std::vector<int32_t>(h.begin(), h.begin() + static_cast<long>(start))) % 48) return {151645};
    return {static_cast<int32_t>('a' + test_lm::fake_hash(h) % 26)};
  }, {"--max-context=" + std::to_string(kCap), "--single-tenant", "--max-seqs=16"});
  const std::string model = s.server->engine().model_info().id;
  auto quiet = [&] {
    Timer t;
    while (t.elapsed_ms() < 20000) {
      const engine::EngineStats st = s.server->engine().stats();
      if (st.active_requests == 0 && st.queued_requests == 0) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1200));  // the HTTP server reaps finished connections each second
  };
  std::mutex mu;
  std::vector<std::string> bad;
  std::vector<int64_t> used;
  std::vector<uint64_t> tokens;
  for (int round = 0; round < rounds; ++round) {
    std::vector<std::thread> th;
    for (int w = 0; w < workers; ++w)
      th.emplace_back([&, w, round] {
        uint64_t x = 0x9E3779B97F4A7C15ull * static_cast<uint64_t>(1 + w + 7 * round);
        for (int i = 0; i < per_worker; ++i) {
          x ^= x << 13;
          x ^= x >> 7;
          x ^= x << 17;
          const std::string why = soak_request(s.server->port(), model, w, round * per_worker + i, x);
          std::lock_guard<std::mutex> lock(mu);
          if (!why.empty()) bad.push_back(why);
        }
      });
    for (auto& t : th) t.join();
    quiet();
    used.push_back(heap_in_use());
    REQUIRE(used.back() > 0);
    tokens.push_back(s.server->engine().stats().total_generated_tokens);
  }
  for (size_t i = 0; i < bad.size() && i < 3; ++i) std::fprintf(stderr, "    %s\n", bad[i].c_str());
  CHECK_EQ(bad.size(), 0u);
  const int64_t per_round = static_cast<int64_t>(workers) * per_worker;
  const int64_t grew = used.back() - used.front();
  std::printf("    heap in use after each round of %lld requests:", static_cast<long long>(per_round));
  for (int64_t u : used) std::printf(" %lld", static_cast<long long>(u));
  std::printf("; %+lld bytes after the first, over %llu generated tokens\n", static_cast<long long>(grew),
              static_cast<unsigned long long>(tokens.back() - tokens.front()));
  // Level runs move by less than 80 KB either way (idle histories, thread caches). 2 KB a request, the R9700 0.6B soak's
  // last hour, would be 720 KB over the three rounds after the first; the bar is about 550 bytes a request, or 16 bytes a
// generated token (about 12,000 in those rounds; the soak's replies are longer).
  // TWOSTROKE_HEAP_SOAK_REQUESTS (requests per worker and round) makes it finer.
  CHECK_LE(grew, int64_t{192} << 10);
}
#endif
