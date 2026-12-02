// The Inkling 2 Mini tokenizer and its constrain vocabulary, loaded once (TWOSTROKE_MODEL_DIR,
// default /srv/models/inkling2-mini-hf). Null when the model directory is absent.
#pragma once

#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "constrain/constrain.h"
#include "core/timer.h"
#include "text/tokenizer.h"

namespace ts {
namespace constrain {
namespace testutil {

struct RealVocab {
  std::unique_ptr<text::Tokenizer> tok;
  std::shared_ptr<const Vocabulary> vocab;
  std::vector<std::string> bytes;
  double build_ms = 0;
};

inline const RealVocab* real_vocab() {
  static std::unique_ptr<RealVocab> rv = []() -> std::unique_ptr<RealVocab> {
    const char* env = std::getenv("TWOSTROKE_MODEL_DIR");
    auto t = text::Tokenizer::load(env && *env ? env : "/srv/models/inkling2-mini-hf");
    if (!t.is_ok()) return nullptr;
    auto r = std::make_unique<RealVocab>();
    r->tok = std::move(t).value();
    Timer timer;
    auto v = Vocabulary::from_tokenizer(*r->tok);
    if (!v.is_ok()) return nullptr;
    r->build_ms = timer.elapsed_ms();
    r->vocab = v.value();
    for (size_t i = 0; i < r->tok->vocab_size(); ++i)
      r->bytes.push_back(std::string(r->tok->token_bytes(static_cast<text::TokenId>(i))));
    return r;
  }();
  return rv.get();
}

inline std::vector<TokenId> encode_plain(const RealVocab& rv, const std::string& s) {
  text::EncodeOptions o;
  o.allow_special = false;
  auto ids = rv.tok->encode(s, o);
  return std::vector<TokenId>(ids.begin(), ids.end());
}

}  // namespace testutil
}  // namespace constrain
}  // namespace ts
