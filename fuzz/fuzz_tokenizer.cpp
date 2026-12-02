// libFuzzer target: the tokenizers (src/text/tokenizer.h, nfc.h), on small synthetic files of the
// Inkling and the Qwen3 kind.
// The first byte chooses: 0 mod 4 loads the rest as a tokenizer.json, 1 mod 4 loads a good file with
// the rest inserted in its middle; otherwise the rest is text, cut into two parts by the first byte.
// Properties checked:
//  - loading never crashes and ends within its bounds;
//  - with matching off no added token comes out, whole or in parts;
//  - ids decode to the (normalized) bytes; streaming and full decoding agree;
//  - encode_parts does not depend on where untrusted text is cut;
//  - NFC is idempotent and at most triples the length.
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "text/nfc.h"
#include "text/pretokenizer.h"
#include "text/template_json.h"
#include "text/tokenizer.h"
#include "text/utf8.h"

using namespace ts::text;

namespace {

void require(bool ok) {
  if (!ok) std::abort();
}

std::string file(bool qwen, std::string_view extra = {}) {
  std::string j = "{\"normalizer\":";
  j += qwen ? "{\"type\":\"NFC\"}" : "null";
  j += ",\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Split\",\"pattern\":{\"Regex\":";
  tjson::write_string(qwen ? kQwen3SplitPattern : kSpecSplitPattern, &j);
  j += "},\"behavior\":\"Isolated\"},{\"type\":\"ByteLevel\",\"use_regex\":false}]},\"added_tokens\":["
       "{\"id\":300,\"content\":\"<|im_end|>\",\"special\":true},{\"id\":301,\"content\":\"<think>\",\"special\":false}";
  j += extra;
  j += "],\"model\":{\"type\":\"BPE\",\"ignore_merges\":";
  j += qwen ? "false" : "true";
  j += ",\"vocab\":{\"in\":256,\"th\":257,\"thin\":258";
  uint32_t next = 256;
  for (uint32_t b = 0; b < 256; ++b) {
    const bool plain = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE;
    std::string s;
    append_utf8(plain ? b : next++, &s);
    j += ",";
    tjson::write_string(s, &j);
    j += ":" + std::to_string(b);
  }
  return j + "},\"merges\":[[\"i\",\"n\"],[\"t\",\"h\"],[\"th\",\"in\"]]}}";
}

const Tokenizer& tokenizer(bool qwen) {
  static const std::unique_ptr<Tokenizer> t[2] = {Tokenizer::load_json(file(false)).value(),
                                                  Tokenizer::load_json(file(true)).value()};
  return *t[qwen];
}

void use(const Tokenizer& t, std::string_view text, size_t cut, bool qwen) {
  std::string storage;
  const std::string form(qwen ? normalize_nfc(text, &storage) : text);
  const auto off = t.encode(text, EncodeOptions{false});
  for (TokenId id : off) require(!t.is_added(id) && static_cast<size_t>(id) < t.vocab_size());
  require(t.decode(off) == utf8_lossy(form));
  const std::vector<TextPart> cut_parts = {{text.substr(0, cut), false}, {text.substr(cut), false}};
  require(t.encode_parts(cut_parts) == off);
  const auto on = t.encode(text);
  const std::vector<TextPart> whole = {{text, true}};
  require(t.encode_parts(whole) == on);
  for (bool skip : {false, true}) {
    DecodeOptions o;
    o.skip_special = skip;
    StreamingDecoder d(t, o);
    std::string streamed;
    for (TokenId id : on) {
      streamed += d.push(id);
      require(d.pending_bytes() <= 3);
    }
    streamed += d.flush();
    require(streamed == t.decode(on, o));
    require(is_valid_utf8(streamed));
  }
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  if (size == 0) return 0;
  const std::string_view rest(reinterpret_cast<const char*>(data) + 1, size - 1);
  const uint8_t mode = data[0] % 4;
  if (mode < 2) {
    auto r = Tokenizer::load_json(mode == 0 ? std::string(rest) : file(data[0] & 4, rest));
    if (r.is_ok()) use(**r, "thin <think>e\xCC\x81 12 <|im_end|>", 5, data[0] & 4);
    return 0;
  }
  std::string storage, again;
  const std::string_view n = normalize_nfc(rest, &storage);
  require(n.size() <= 3 * rest.size());
  require(normalize_nfc(n, &again) == n);
  if (nfc_quick_check(rest)) require(n == rest);
  use(tokenizer(mode == 3), rest, rest.empty() ? 0 : data[0] % rest.size(), mode == 3);
  return 0;
}
