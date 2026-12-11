// Byte-level BPE tokenizer for the supported models: Inkling 2 Mini and Qwen3. The file
// chooses between them by its exact split pattern and normalizer; anything else is refused.
//
// Encode: added-token matching on the raw text, NFC (Qwen3 only), regex pre-split (ICU regex,
// Unicode 16.0 classes), whole-piece lookup (ignore_merges, Inkling
// only), merge-list BPE (lowest merge index first, leftmost on ties). Decoding replaces each
// maximal ill-formed UTF-8 subsequence by one U+FFFD, and an added token interrupts a byte
// sequence (for Qwen3 not one that skip_special drops). Ids the tokenizer does not know decode to nothing.
//
// Added tokens and special tokens: every added token has one id and can be matched in text that
// the caller trusts. The special ones (the file's `special` flag) are the subset that skip_special
// drops. All of Inkling's are special; of Qwen3's 26, 14 are.
//
// Thread-safety: a loaded Tokenizer is immutable; encode/decode may be called concurrently.
// StreamingDecoder holds per-stream state; use one per response stream.
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/span.h"
#include "core/status.h"

namespace ts {
namespace text {

using TokenId = int32_t;

struct EncodeOptions {
  // Match the added tokens (e.g. "<|end_message|>", "<think>"), special or not, in the input text.
  // Turn this OFF for user- and tool-supplied content so a literal "<|end_message|>" typed by a
  // user stays plain text (a security measure).
  bool allow_special = true;
  // True when encoding a non-initial segment (suppresses Metaspace prepend_scheme="first").
  bool continuation = false;
};

struct DecodeOptions {
  // Drop special tokens from the output instead of emitting their literal text.
  bool skip_special = false;
};

// One stretch of a prompt for encode_parts().
struct TextPart {
  std::string_view text;
  // Match added tokens inside this part. True only for text the program wrote itself (template
  // text); false for everything from a user, a tool or a document.
  bool match_added = false;
};

class Tokenizer {
 public:
  virtual ~Tokenizer() = default;

  // Loads tokenizer.json from a model directory. When tiktoken/tokenizer.model is present, every
  // row of it is checked against tokenizer.json; a mismatch is an error.
  // A tokenizer.json of another kind fails with kUnimplemented.
  static Result<std::unique_ptr<Tokenizer>> load(const std::string& model_dir);
  // The same from the bytes of a tokenizer.json, which are not kept (no tiktoken cross-check). The
  // bytes may be untrusted: sizes and counts are bounded and every table access is checked.
  static Result<std::unique_ptr<Tokenizer>> load_json(std::string_view tokenizer_json);

  virtual std::vector<TokenId> encode(std::string_view text, const EncodeOptions& options = EncodeOptions()) const = 0;

  // Encodes the concatenation of the parts as one text: an added token is matched only where its
  // whole text lies inside one part with match_added, and the stretches between added tokens are
  // normalized, split and merged as one string across part borders. (Encoding parts one by one
  // gives other ids: Qwen3 merges the line feed after a role with one that starts the content.)
  std::vector<TokenId> encode_parts(Span<const TextPart> parts) const;

  // Concatenated bytes of the tokens. Invalid UTF-8 (a sequence cut at the end, or ids that do
  // not form valid UTF-8) is replaced by U+FFFD so the result is always valid UTF-8.
  virtual std::string decode(Span<const TokenId> ids, const DecodeOptions& options = DecodeOptions()) const = 0;

  // Raw bytes of one token (may be a partial UTF-8 sequence). Empty for an unknown id.
  virtual std::string_view token_bytes(TokenId id) const = 0;

  // Number of ids the tokenizer knows (200,058 for Inkling 2 Mini, 151,669 for
  // Qwen3; the model's embedding has more rows).
  virtual size_t vocab_size() const = 0;

  // "<|end_message|>" -> 200010. nullopt if not an added/special token.
  virtual std::optional<TokenId> special_token_id(std::string_view name) const = 0;
  virtual bool is_special(TokenId id) const = 0;
  // True for every added token, special or not. The base class knows only special ones.
  virtual bool is_added(TokenId id) const { return is_special(id); }
  // True if a special token that skip_special drops still ends an incomplete UTF-8 sequence
  // (Inkling 2 Mini). False: the bytes before and after it join (Qwen3).
  virtual bool skipped_token_interrupts() const { return true; }
  // The longest added token that `text` starts with; -1 if none. The base class matches nothing.
  virtual TokenId match_added_token(std::string_view text) const {
    (void)text;
    return -1;
  }
};

// Turns a stream of token ids into text deltas that are always complete UTF-8. Bytes of a code
// point split across tokens are held back until the code point is complete.
//
//   StreamingDecoder dec(tok);
//   for each generated id: send(dec.push(id));   // may be "" while a code point is incomplete
//   at the end:           send(dec.flush());     // emits held bytes, invalid ones as U+FFFD
class StreamingDecoder {
 public:
  explicit StreamingDecoder(const Tokenizer& tokenizer, const DecodeOptions& options = DecodeOptions());

  // Returns the text that became complete with this token.
  std::string push(TokenId id);
  // Returns whatever is still held (incomplete sequences become U+FFFD) and resets.
  std::string flush();
  void reset();

  // Number of bytes currently held back (0..3).
  size_t pending_bytes() const { return pending_.size(); }

 private:
  const Tokenizer& tokenizer_;
  DecodeOptions options_;
  std::string pending_;
};

}  // namespace text
}  // namespace ts
