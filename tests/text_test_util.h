// Shared helpers for the text-module tests.
#pragma once

#include <cstdlib>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "text/chat.h"
#include "text/template_json.h"
#include "text/tokenizer.h"

namespace ts {
namespace text {
namespace testing {

// A tokenizer without a model: ids 0..255 are single bytes, and the 60 Inkling 2 Mini added
// tokens keep their real ids and names. Enough to drive the response parser and the decoders.
class ByteTokenizer final : public Tokenizer {
 public:
  ByteTokenizer() {
    for (int i = 0; i < 256; ++i) bytes_[i] = std::string(1, static_cast<char>(i));
    for (TokenId id = 199998; id <= 200057; ++id) {
      std::string name = id == 199998 ? "<|unused|>" : "<|unused_" + std::to_string(id) + "|>";
      static const std::unordered_map<TokenId, const char*> kNamed = {
          {199999, "<|endoftext|>"},       {200000, "<|message_user|>"},
          {200001, "<|message_model|>"},   {200002, "<|message_system|>"},
          {200003, "<|message_tool|>"},    {200004, "<|content_text|>"},
          {200005, "<|content_image|>"},   {200006, "<|content_model_end_sampling|>"},
          {200008, "<|content_thinking|>"}, {200010, "<|end_message|>"},
          {200022, "<|content_tool_error|>"}, {200024, "<|content_xml|>"},
          {200028, "<|begin_of_text|>"},   {200049, "<|content_invoke_tool_json|>"},
          {200057, "<|content_invoke_tool_text|>"}};
      const auto it = kNamed.find(id);
      if (it != kNamed.end()) name = it->second;
      special_[id] = name;
      by_name_[name] = id;
    }
  }
  // Bytes become ids 0..255; "<|...|>" names become their ids (always, for test convenience).
  std::vector<TokenId> encode(std::string_view text, const EncodeOptions& = EncodeOptions()) const override {
    std::vector<TokenId> out;
    size_t i = 0;
    while (i < text.size()) {
      bool matched = false;
      if (text.compare(i, 2, "<|") == 0) {
        const size_t e = text.find("|>", i);
        if (e != std::string_view::npos) {
          const auto it = by_name_.find(std::string(text.substr(i, e + 2 - i)));
          if (it != by_name_.end()) {
            out.push_back(it->second);
            i = e + 2;
            matched = true;
          }
        }
      }
      if (!matched) out.push_back(static_cast<uint8_t>(text[i++]));
    }
    return out;
  }
  std::string decode(Span<const TokenId> ids, const DecodeOptions& options = DecodeOptions()) const override {
    StreamingDecoder d(*this, options);
    std::string out;
    for (TokenId id : ids) out += d.push(id);
    return out + d.flush();
  }
  std::string_view token_bytes(TokenId id) const override {
    if (id >= 0 && id < 256) return bytes_[id];
    const auto it = special_.find(id);
    return it == special_.end() ? std::string_view() : std::string_view(it->second);
  }
  size_t vocab_size() const override { return 200058; }
  std::optional<TokenId> special_token_id(std::string_view name) const override {
    const auto it = by_name_.find(std::string(name));
    if (it == by_name_.end()) return std::nullopt;
    return it->second;
  }
  bool is_special(TokenId id) const override { return special_.count(id) != 0; }

 private:
  std::string bytes_[256];
  std::unordered_map<TokenId, std::string> special_;
  std::unordered_map<std::string, TokenId> by_name_;
};

inline std::string model_dir() {
  const char* env = std::getenv("TWOSTROKE_MODEL_DIR");
  return env && *env ? env : "/srv/models/inkling2-mini-hf";
}

inline bool file_exists(const std::string& path) { return std::ifstream(path).good(); }

inline std::string read_text_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

// The real tokenizer, loaded once; nullptr if the model directory is not there.
inline const Tokenizer* model_tokenizer() {
  static std::once_flag once;
  static std::unique_ptr<Tokenizer> tok;
  static std::string error;
  std::call_once(once, [] {
    if (!file_exists(model_dir() + "/tokenizer.json")) return;
    auto r = Tokenizer::load(model_dir());
    if (r.is_ok()) tok = std::move(r).value();
    else error = r.status().to_string();
  });
  if (!error.empty()) std::fprintf(stderr, "    tokenizer load failed: %s\n", error.c_str());
  return tok.get();
}

// the tokenizer vector file, parsed once; nullptr if absent.
inline const tjson::Value* vectors() {
  static std::once_flag once;
  static std::unique_ptr<tjson::Value> v;
  std::call_once(once, [] {
    const std::string path = std::string(TWOSTROKE_SOURCE_DIR) + "/tests/data/tokenizer-vectors.json";
    if (!file_exists(path)) return;
    auto r = tjson::parse(read_text_file(path));
    if (r.is_ok()) v = std::make_unique<tjson::Value>(std::move(r).value());
  });
  return v.get();
}

inline std::string from_hex(const std::string& hex) {
  std::string out;
  for (size_t i = 0; i + 1 < hex.size(); i += 2) out.push_back(static_cast<char>(std::stoi(hex.substr(i, 2), nullptr, 16)));
  return out;
}

inline std::vector<TokenId> int_array(const tjson::Value& v) {
  std::vector<TokenId> out;
  for (const auto& e : v.array) out.push_back(static_cast<TokenId>(std::stol(e.str)));
  return out;
}

inline std::string ids_text(const std::vector<TokenId>& ids) {
  std::string s = "[";
  for (size_t i = 0; i < ids.size(); ++i) s += (i ? ", " : "") + std::to_string(ids[i]);
  return s + "]";
}

}  // namespace testing
}  // namespace text
}  // namespace ts

#define REQUIRE_MODEL_TOKENIZER(var)                                              \
  const ::ts::text::Tokenizer* var = ::ts::text::testing::model_tokenizer();      \
  if (!var) SKIP("no tokenizer.json in " + ::ts::text::testing::model_dir())
