// Byte-level BPE tokenizer for Inkling 2 Mini and Qwen3.
//
// Encode: added tokens are matched in the raw text first; each text run between them is
// normalized (Qwen3) and split by the ICU pre-tokenizer regex; each piece is looked up whole
// (Inkling: ignore_merges; Qwen3: only tokens that the merges build from their own bytes, so the
// lookup is a shortcut), else merged by BPE with the merge-list rule (lowest merge index first,
// leftmost on ties) starting from single bytes. Pieces that needed BPE are cached.
#include "text/tokenizer.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <queue>
#include <random>
#include <unordered_map>

#include "core/log.h"
#include "core/timer.h"
#include "text/nfc.h"
#include "text/pretokenizer.h"
#include "text/template_json.h"
#include "text/utf8.h"

namespace ts {
namespace text {
namespace {

constexpr uint32_t kNoRank = UINT32_MAX;

// Bounds on a tokenizer.json, far above the supported models' (26 MB, 1.5 M values, 200,058 ids,
// 60 added tokens). The file may come with a model of unknown origin.
constexpr size_t kMaxFileBytes = size_t{64} << 20;
constexpr size_t kMaxJsonValues = size_t{4} << 20;
constexpr size_t kMaxJsonDepth = 32;
constexpr long kMaxIds = 1L << 20;
constexpr size_t kMaxTokenBytes = 4096;
constexpr size_t kMaxAddedTokens = 1024;
constexpr size_t kMaxAddedBytes = 256;
// Longest probe in the hash tables: a file made to collide must not cost quadratic time.
constexpr size_t kMaxProbe = 1024;

uint64_t hash_bytes(const char* p, size_t n) {
  // 64-bit multiply-xorshift over 8-byte words (our own simple mix; quality is ample for a table
  // of 200k keys with linear probing).
  uint64_t h = 0x9E3779B97F4A7C15ull ^ (n * 0xC2B2AE3D27D4EB4Full);
  while (n >= 8) {
    uint64_t w;
    std::memcpy(&w, p, 8);
    h = (h ^ w) * 0xFF51AFD7ED558CCDull;
    h ^= h >> 32;
    p += 8;
    n -= 8;
  }
  uint64_t w = 0;
  std::memcpy(&w, p, n);
  h = (h ^ w) * 0xC4CEB9FE1A85EC53ull;
  h ^= h >> 29;
  h *= 0xFF51AFD7ED558CCDull;
  h ^= h >> 32;
  return h;
}

// Keyed hash for the piece cache, whose keys are the users' text: without the process's random
// keys nobody can choose texts that collide. Pairwise products of keyed words, summed in 128 bits
// (an almost universal family for a fixed number of words; shorter keys are padded and the length
// enters with its own key), then a keyed reduction to 64 bits. At most 64 bytes.
constexpr size_t kCacheMaxKey = 64;

struct CacheHashKeys {
  uint64_t k[12];
  CacheHashKeys() {
    std::random_device rd;
    for (uint64_t& x : k) x = static_cast<uint64_t>(rd()) << 32 | rd();
  }
};

uint64_t cache_hash(std::string_view s) {
  static const CacheHashKeys keys;
  __extension__ using U128 = unsigned __int128;
  const uint64_t* k = keys.k;
  const size_t n = s.size();
  U128 sum = static_cast<U128>(n + k[8]) * k[9];
  for (size_t i = 0; i < n; i += 16) {
    uint64_t w[2] = {0, 0};
    const size_t take = n - i < 16 ? n - i : 16;
    if (take == 16) std::memcpy(w, s.data() + i, 16);
    else std::memcpy(w, s.data() + i, take);
    const size_t p = i / 8;
    sum += static_cast<U128>(w[0] + k[p]) * (w[1] + k[p + 1]);
  }
  const U128 r = static_cast<U128>(static_cast<uint64_t>(sum)) * k[10] + static_cast<U128>(static_cast<uint64_t>(sum >> 64)) * k[11];
  return static_cast<uint64_t>(r >> 64);
}

uint64_t mix64(uint64_t x) {
  x ^= x >> 33;
  x *= 0xFF51AFD7ED558CCDull;
  x ^= x >> 33;
  x *= 0xC4CEB9FE1A85EC53ull;
  x ^= x >> 33;
  return x;
}

// GPT-2 style byte <-> symbol table: printable bytes map to themselves,
// the other 68 bytes, in increasing order, to U+0100, U+0101, ...
void byte_symbol_table(uint32_t byte_to_cp[256]) {
  uint32_t next = 256;
  for (uint32_t b = 0; b < 256; ++b) {
    const bool printable = (b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE);
    byte_to_cp[b] = printable ? b : next++;
  }
}

// Decodes a vocab/merge symbol string back to bytes. False on a symbol outside the table.
bool symbols_to_bytes(const std::string& sym, const std::unordered_map<uint32_t, uint8_t>& cp_to_byte,
                      std::string* out) {
  out->clear();
  size_t i = 0;
  const auto* p = reinterpret_cast<const uint8_t*>(sym.data());
  while (i < sym.size()) {
    uint32_t cp;
    int len;
    if (p[i] < 0x80) {
      cp = p[i];
      len = 1;
    } else if ((p[i] & 0xE0) == 0xC0 && i + 1 < sym.size()) {
      cp = ((p[i] & 0x1Fu) << 6) | (p[i + 1] & 0x3Fu);
      len = 2;
    } else {
      return false;  // every symbol is below U+0800
    }
    const auto it = cp_to_byte.find(cp);
    if (it == cp_to_byte.end()) return false;
    out->push_back(static_cast<char>(it->second));
    i += len;
  }
  return true;
}

bool base64_decode(std::string_view in, std::string* out) {
  out->clear();
  uint32_t acc = 0;
  int bits = 0;
  for (char c : in) {
    int v;
    if (c >= 'A' && c <= 'Z') v = c - 'A';
    else if (c >= 'a' && c <= 'z') v = c - 'a' + 26;
    else if (c >= '0' && c <= '9') v = c - '0' + 52;
    else if (c == '+') v = 62;
    else if (c == '/') v = 63;
    else if (c == '=') break;
    else return false;
    acc = (acc << 6) | static_cast<uint32_t>(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out->push_back(static_cast<char>((acc >> bits) & 0xFF));
    }
  }
  return true;
}

Result<std::string> read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return not_found("cannot open %s", path.c_str());
  // Not more than the bound, whatever the file claims to be (a device, a growing file).
  std::string s;
  char buf[1 << 16];
  while (f.read(buf, sizeof(buf)), f.gcount() > 0) {
    s.append(buf, static_cast<size_t>(f.gcount()));
    if (s.size() > kMaxFileBytes) return invalid_argument("%s is larger than %zu bytes", path.c_str(), kMaxFileBytes);
  }
  if (f.bad()) return io_error("cannot read %s", path.c_str());
  return s;
}

class BpeTokenizer final : public Tokenizer {
 public:
  static Result<std::unique_ptr<Tokenizer>> from_json(std::string_view json, const std::string& tiktoken_path);
  static Result<std::unique_ptr<Tokenizer>> from_tekken_json(const tjson::Value& root);

  std::vector<TokenId> encode(std::string_view text, const EncodeOptions& options) const override;
  std::string decode(Span<const TokenId> ids, const DecodeOptions& options) const override;
  std::string_view token_bytes(TokenId id) const override {
    if (id < 0 || static_cast<size_t>(id) >= vocab_size()) return {};
    return std::string_view(pool_.data() + offsets_[id], offsets_[id + 1] - offsets_[id]);
  }
  size_t vocab_size() const override { return offsets_.size() - 1; }
  std::optional<TokenId> special_token_id(std::string_view name) const override {
    const auto it = added_by_name_.find(std::string(name));
    if (it == added_by_name_.end()) return std::nullopt;
    return it->second;
  }
  bool is_special(TokenId id) const override {
    return id >= 0 && static_cast<size_t>(id) < flags_.size() && (flags_[id] & kSpecial);
  }
  bool is_added(TokenId id) const override {
    return id >= 0 && static_cast<size_t>(id) < flags_.size() && (flags_[id] & kAdded);
  }
  bool skipped_token_interrupts() const override { return !nfc_; }  // Qwen3 only
  TokenId match_added_token(std::string_view text) const override {
    if (text.empty()) return -1;
    for (TokenId id : added_by_first_byte_[static_cast<uint8_t>(text[0])]) {  // longest first
      const std::string_view s = token_bytes(id);
      if (text.compare(0, s.size(), s) == 0) return id;
    }
    return -1;
  }

 private:
  struct PairEntry {
    uint64_t key;  // left << 32 | right; 0 = empty (pair (0,0) is stored with key | 1<<63)
    uint32_t rank;
    TokenId result;
  };

  Status build_tables();
  // Whole-piece lookup among the normal (non-added) tokens; -1 if absent.
  std::string_view piece_bytes(TokenId id) const {
    if (sp_bpe_) {
      if (id < 0 || static_cast<size_t>(id) + 1 >= sp_offsets_.size()) return {};
      return std::string_view(sp_pool_.data() + sp_offsets_[id], sp_offsets_[id + 1] - sp_offsets_[id]);
    }
    return token_bytes(id);
  }
  TokenId lookup_piece(std::string_view bytes) const;
  void init_ids(std::string_view piece, std::vector<TokenId>* ids) const;
  // Merge rank and result of an adjacent pair; kNoRank if the pair is not a merge.
  uint32_t pair_rank(TokenId left, TokenId right, TokenId* result) const;
  void encode_text(std::string_view text, std::vector<TokenId>* out, bool at_start = false) const;
  void encode_piece(std::string_view piece, std::vector<TokenId>* out) const;
  void encode_run(std::string_view text, std::vector<TokenId>* out, bool at_start = false) const;
  void bpe(std::string_view piece, std::vector<TokenId>* out) const {
    if (tekken_bpe_) {
      if (piece.size() <= 128) bpe_tekken_small(piece, out);
      else bpe_tekken_large(piece, out);
    } else {
      if (piece.size() <= 128) bpe_small(piece, out);
      else bpe_large(piece, out);
    }
  }
  void bpe_small(std::string_view piece, std::vector<TokenId>* out) const;
  void bpe_large(std::string_view piece, std::vector<TokenId>* out) const;
  void bpe_tekken_small(std::string_view piece, std::vector<TokenId>* out) const;
  void bpe_tekken_large(std::string_view piece, std::vector<TokenId>* out) const;

  // Token bytes, concatenated; token i is pool_[offsets_[i], offsets_[i+1]).
  std::string pool_;
  std::vector<uint32_t> offsets_;
  // Raw SentencePiece symbols (with U+2581) when sp_bpe_ is true.
  std::string sp_pool_;
  std::vector<uint32_t> sp_offsets_;
  // Per id. kWhole: a piece with exactly these bytes is this one token.
  enum : uint8_t { kSpecial = 1, kAdded = 2, kWhole = 4 };
  std::vector<uint8_t> flags_;
  std::unordered_map<std::string, TokenId> added_by_name_;
  // Added tokens grouped by first byte, longest first, for leftmost-longest matching.
  std::vector<std::vector<TokenId>> added_by_first_byte_ = std::vector<std::vector<TokenId>>(256);
  bool ignore_merges_ = true;
  bool nfc_ = false;
  bool sp_bpe_ = false;
  bool sp_prepend_first_ = false;
  bool sp_prepend_always_ = false;
  bool tekken_bpe_ = false;
  TokenId byte_id_[256];

  std::vector<TokenId> piece_table_;  // open addressing, -1 = empty
  uint64_t piece_mask_ = 0;
  std::vector<PairEntry> pair_table_;
  uint64_t pair_mask_ = 0;
  // Raw merges (left, right) in rank order, until build_tables() indexes them.
  std::vector<std::pair<TokenId, TokenId>> merges_;

  std::unique_ptr<Pretokenizer> pretok_;

  // Cache of BPE results for pieces that were not whole tokens. Sharded, each shard cleared when
  // full; bounded key length; keyed hash (cache_hash).
  struct CacheKey {
    std::string bytes;
    uint64_t hash = 0;
    bool operator==(const CacheKey& o) const { return bytes == o.bytes; }
  };
  struct CacheKeyHash {
    size_t operator()(const CacheKey& k) const { return static_cast<size_t>(k.hash); }
  };
  static constexpr size_t kCacheShards = 16;
  static constexpr size_t kCacheEntriesPerShard = 8192;
  struct CacheShard {
    std::mutex mu;
    std::unordered_map<CacheKey, std::vector<TokenId>, CacheKeyHash> map;
  };
  mutable CacheShard cache_[kCacheShards];
};

Result<std::unique_ptr<Tokenizer>> BpeTokenizer::from_json(std::string_view json, const std::string& tiktoken_path) {
  Timer timer;
  if (json.size() > kMaxFileBytes) return invalid_argument("tokenizer.json: larger than %zu bytes", kMaxFileBytes);
  tjson::ParseLimits limits;
  limits.max_depth = kMaxJsonDepth;
  limits.max_values = kMaxJsonValues;
  TS_ASSIGN_OR_RETURN(tjson::Value root, tjson::parse(json, limits));
  if (!root.is_object()) return invalid_argument("tokenizer.json: not an object");

  // Detect Tekken JSON (config + vocab array + special_tokens array, no model key).
  if (!root.find("model")) {
    const tjson::Value* cfg = root.find("config");
    const tjson::Value* vocab = root.find("vocab");
    const tjson::Value* specials = root.find("special_tokens");
    if (cfg && cfg->is_object() && cfg->find("pattern") && cfg->find("default_num_special_tokens") &&
        vocab && vocab->is_array() && specials && specials->is_array()) {
      return from_tekken_json(root);
    }
  }

  // --- check that this is a tokenizer we implement ------------------------------------------
  const auto present = [](const tjson::Value* v) { return v && v->type != tjson::Type::kNull; };
  const auto has_type = [](const tjson::Value* v, const char* name) {
    const tjson::Value* type = v ? v->find("type") : nullptr;
    return type && type->str == name;
  };
  const tjson::Value* normalizer = root.find("normalizer");
  bool nfc = false;
  bool sp_bpe = false;
  bool sp_prepend_first = false;
  bool sp_prepend_always = false;
  if (present(normalizer)) {
    nfc = has_type(normalizer, "NFC") && normalizer->object.size() == 1;
    if (!nfc) {
      // SentencePiece BPE normalizer: Replace(" " -> U+2581)
      const tjson::Value* pat = normalizer->find("pattern");
      const tjson::Value* pat_str = pat ? pat->find("String") : nullptr;
      const tjson::Value* content = normalizer->find("content");
      if (has_type(normalizer, "Replace") && pat_str && pat_str->str == " " && content &&
          content->str == "\xE2\x96\x81") {
        sp_bpe = true;
      } else {
        return unimplemented("tokenizer.json: the normalizer is not supported");
      }
    }
  }
  const tjson::Value* pre = root.find("pre_tokenizer");
  const tjson::Value* list = has_type(pre, "Sequence") ? pre->find("pretokenizers") : nullptr;
  bool pre_ok = false;
  SplitKind kind = SplitKind::kInkling;
  if (sp_bpe) {
    const tjson::Value* pat = pre ? pre->find("pattern") : nullptr;
    const tjson::Value* pat_str = pat ? pat->find("String") : nullptr;
    pre_ok = has_type(pre, "Split") && pat_str && pat_str->str == " ";
  } else if (!present(normalizer) && has_type(pre, "Metaspace")) {
    // SentencePiece Metaspace BPE (e.g. Nanbeige4.3-3B LlamaTokenizer).
    const tjson::Value* rep = pre->find("replacement");
    const tjson::Value* scheme = pre->find("prepend_scheme");
    const tjson::Value* sp = pre->find("split");
    const bool rep_ok = rep && rep->is_string() && rep->str == "\xE2\x96\x81";
    const bool split_ok = sp && !sp->truthy();
    const bool scheme_ok = !scheme || (scheme->is_string() && (scheme->str == "first" || scheme->str == "always" ||
                                                                scheme->str == "never"));
    if (rep_ok && split_ok && scheme_ok) {
      sp_bpe = true;
      sp_prepend_always = !scheme || scheme->str == "always";
      sp_prepend_first = scheme && scheme->str == "first";
      pre_ok = true;
    }
  } else if (list && list->is_array() && list->array.size() == 2) {
    const tjson::Value& split = list->array[0];
    const tjson::Value& bl = list->array[1];
    const tjson::Value* pat = split.find("pattern");
    const tjson::Value* rx = pat ? pat->find("Regex") : nullptr;
    const tjson::Value* behavior = split.find("behavior");
    const tjson::Value* invert = split.find("invert");
    const tjson::Value* bl_regex = bl.find("use_regex");
    const tjson::Value* bl_space = bl.find("add_prefix_space");
    // The pattern text and the normalizer together name the model family.
    const bool inkling = rx && rx->str == kSpecSplitPattern && !nfc;
    const bool qwen3 = rx && rx->str == kQwen3SplitPattern && nfc;
    const bool qwen35 = rx && rx->str == kQwen35SplitPattern;  // Qwen3.5/3.8 (NFC) and Qwen4 (no normalizer)
    if (qwen3) kind = SplitKind::kQwen3;
    else if (qwen35) kind = SplitKind::kQwen35;
    pre_ok = (inkling || qwen3 || qwen35) && has_type(&split, "Split") && behavior && behavior->str == "Isolated" &&
             (!invert || !invert->truthy()) && has_type(&bl, "ByteLevel") && bl_regex && !bl_regex->truthy() &&
             (!bl_space || !bl_space->truthy());
  } else if (list && list->is_array() && list->array.size() == 3 && !nfc) {
    const tjson::Value& s0 = list->array[0];
    const tjson::Value& s1 = list->array[1];
    const tjson::Value& bl = list->array[2];
    const tjson::Value* p0 = s0.find("pattern");
    const tjson::Value* r0 = p0 ? p0->find("Regex") : nullptr;
    const tjson::Value* b0 = s0.find("behavior");
    const tjson::Value* i0 = s0.find("invert");
    const tjson::Value* p1 = s1.find("pattern");
    const tjson::Value* r1 = p1 ? p1->find("Regex") : nullptr;
    const tjson::Value* b1 = s1.find("behavior");
    const tjson::Value* i1 = s1.find("invert");
    const tjson::Value* bl_regex = bl.find("use_regex");
    const tjson::Value* bl_space = bl.find("add_prefix_space");
    if (has_type(&s0, "Split") && r0 && r0->str == "\\p{N}{1,3}" && b0 && b0->str == "Isolated" && (!i0 || !i0->truthy()) &&
        has_type(&s1, "Split") && r1 && r1->str == kMiniCpm5SplitPattern && b1 && b1->str == "Isolated" && (!i1 || !i1->truthy()) &&
        has_type(&bl, "ByteLevel") && bl_regex && !bl_regex->truthy() && (!bl_space || !bl_space->truthy())) {
      kind = SplitKind::kMiniCpm5;
      pre_ok = true;
    }
  }
  if (!pre_ok)
    return unimplemented("tokenizer.json: the normalizer and pre-tokenizer are not those of a supported model");
  if (!sp_bpe) {
    // Only ByteLevel stages, which add no tokens and no text, may follow the model.
    for (const char* key : {"post_processor", "decoder"}) {
      const tjson::Value* v = root.find(key);
      if (present(v) && !has_type(v, "ByteLevel")) {
        if (kind == SplitKind::kMiniCpm5 && std::strcmp(key, "post_processor") == 0 &&
            has_type(v, "TemplateProcessing")) {
          continue;  // BOS <s> is emitted by minicpm5_chat_format
        }
        return unimplemented("tokenizer.json: %s is not ByteLevel", key);
      }
    }
  }
  // Ignore "truncation" (context length is enforced by the scheduler); only refuse non-null padding.
  if (present(root.find("padding"))) return unimplemented("tokenizer.json: padding is not supported");

  const tjson::Value* model = root.find("model");
  if (!model || !model->is_object()) return invalid_argument("tokenizer.json: no model");
  const tjson::Value* mtype = model->find("type");
  if (!mtype || mtype->str != "BPE") return unimplemented("tokenizer.json: model type is not BPE");
  for (const char* key : {"continuing_subword_prefix", "end_of_word_suffix", "dropout"}) {
    const tjson::Value* v = model->find(key);
    if (v && v->truthy()) return unimplemented("tokenizer.json: model.%s is not supported", key);
  }
  if (!sp_bpe) {
    const tjson::Value* bf = model->find("byte_fallback");
    if (bf && bf->truthy()) return unimplemented("tokenizer.json: model.byte_fallback is not supported");
  }
  std::unique_ptr<BpeTokenizer> tok(new BpeTokenizer());
  const tjson::Value* ignore_merges = model->find("ignore_merges");
  tok->ignore_merges_ = ignore_merges && ignore_merges->truthy();
  tok->nfc_ = nfc;
  tok->sp_bpe_ = sp_bpe;
  tok->sp_prepend_first_ = sp_prepend_first;
  tok->sp_prepend_always_ = sp_prepend_always;
  for (int b = 0; b < 256; ++b) tok->byte_id_[b] = -1;
  if (tok->ignore_merges_ && kind == SplitKind::kQwen3)
    return unimplemented("tokenizer.json: ignore_merges with the Qwen3 split is not supported");
  if (nfc) {
    std::string storage;
    if (normalize_nfc("e\xCC\x81", &storage) != "\xC3\xA9") return internal_error("ICU normalization data not available");
  }

  // --- vocab --------------------------------------------------------------------------------
  uint32_t byte_to_cp[256];
  byte_symbol_table(byte_to_cp);
  std::unordered_map<uint32_t, uint8_t> cp_to_byte;
  for (uint32_t b = 0; b < 256; ++b) cp_to_byte[byte_to_cp[b]] = static_cast<uint8_t>(b);

  const tjson::Value* vocab = model->find("vocab");
  if (!vocab || !vocab->is_object()) return invalid_argument("tokenizer.json: model.vocab is not an object");
  std::vector<std::string> bytes_of;     // decoded bytes by id
  std::vector<std::string> sp_sym_of;    // raw SentencePiece symbol by id (when sp_bpe)
  std::unordered_map<std::string, TokenId> symbol_to_id;
  symbol_to_id.reserve(vocab->object.size() * 2);
  std::string tmp;
  auto parse_hex_byte = [](std::string_view s, uint8_t* out) -> bool {
    if (s.size() != 6 || s[0] != '<' || s[1] != '0' || s[2] != 'x' || s[5] != '>') return false;
    auto hex = [](char c) -> int {
      if (c >= '0' && c <= '9') return c - '0';
      if (c >= 'A' && c <= 'F') return c - 'A' + 10;
      if (c >= 'a' && c <= 'f') return c - 'a' + 10;
      return -1;
    };
    const int hi = hex(s[3]), lo = hex(s[4]);
    if (hi < 0 || lo < 0) return false;
    *out = static_cast<uint8_t>((hi << 4) | lo);
    return true;
  };
  for (const auto& kv : vocab->object) {
    if (kv.second.type != tjson::Type::kInt) return invalid_argument("tokenizer.json: vocab id is not an integer");
    const long id = std::strtol(kv.second.str.c_str(), nullptr, 10);
    if (id < 0 || id >= kMaxIds) return invalid_argument("tokenizer.json: vocab id %ld out of range", id);
    if (kv.first.empty() || kv.first.size() > kMaxTokenBytes)
      return invalid_argument("tokenizer.json: vocab entry for id %ld is empty or too long", id);
    if (sp_bpe) {
      uint8_t hb = 0;
      if (parse_hex_byte(kv.first, &hb)) {
        tmp.assign(1, static_cast<char>(hb));
        tok->byte_id_[hb] = static_cast<TokenId>(id);
      } else {
        tmp.clear();
        const std::string_view s = kv.first;
        for (size_t i = 0; i < s.size();) {
          if (i + 3 <= s.size() && static_cast<uint8_t>(s[i]) == 0xE2 && static_cast<uint8_t>(s[i + 1]) == 0x96 &&
              static_cast<uint8_t>(s[i + 2]) == 0x81) {
            tmp.push_back(' ');
            i += 3;
          } else {
            tmp.push_back(s[i++]);
          }
        }
      }
      if (static_cast<size_t>(id) >= sp_sym_of.size()) sp_sym_of.resize(id + 1);
      sp_sym_of[id] = kv.first;
    } else {
      if (!symbols_to_bytes(kv.first, cp_to_byte, &tmp))
        return invalid_argument("tokenizer.json: vocab entry for id %ld is not a byte-level symbol string", id);
    }
    if (static_cast<size_t>(id) >= bytes_of.size()) bytes_of.resize(id + 1);
    if (!bytes_of[id].empty()) return invalid_argument("tokenizer.json: vocab id %ld is used twice", id);
    bytes_of[id] = tmp;
    symbol_to_id.emplace(kv.first, static_cast<TokenId>(id));
  }

  // --- added tokens ---------------------------------------------------------------------------
  std::vector<uint8_t> flags(bytes_of.size(), 0);
  if (const tjson::Value* added = root.find("added_tokens")) {
    if (!added->is_array()) return invalid_argument("tokenizer.json: added_tokens is not an array");
    if (added->array.size() > kMaxAddedTokens)
      return invalid_argument("tokenizer.json: %zu added tokens, at most %zu", added->array.size(), kMaxAddedTokens);
    for (const tjson::Value& a : added->array) {
      const tjson::Value* idv = a.find("id");
      const tjson::Value* content = a.find("content");
      if (!idv || idv->type != tjson::Type::kInt || !content || !content->is_string() || content->str.empty())
        return invalid_argument("tokenizer.json: malformed added token");
      if (content->str.size() > kMaxAddedBytes || !is_valid_utf8(content->str))
        return invalid_argument("tokenizer.json: an added token is too long or not UTF-8");
      for (const char* flag : {"lstrip", "rstrip", "single_word", "normalized"}) {
        if ((kind == SplitKind::kMiniCpm5 || (sp_bpe && !nfc)) && std::strcmp(flag, "normalized") == 0) continue;
        const tjson::Value* v = a.find(flag);
        if (v && v->truthy())
          return unimplemented("tokenizer.json: added token %s has %s set", content->str.c_str(), flag);
      }
      const long id = std::strtol(idv->str.c_str(), nullptr, 10);
      if (id < 0 || id >= kMaxIds) return invalid_argument("tokenizer.json: added token id out of range");
      if (static_cast<size_t>(id) >= bytes_of.size()) bytes_of.resize(id + 1);
      if (sp_bpe && static_cast<size_t>(id) >= sp_sym_of.size()) sp_sym_of.resize(id + 1);
      flags.resize(bytes_of.size(), 0);
      const bool same_sp = (sp_bpe || kind == SplitKind::kMiniCpm5) && bytes_of[id] == content->str;
      if ((!bytes_of[id].empty() && !same_sp) ||
          !tok->added_by_name_.emplace(content->str, static_cast<TokenId>(id)).second)
        return invalid_argument("tokenizer.json: added token id %ld or its text is used twice", id);
      const tjson::Value* special = a.find("special");
      if (special && special->type != tjson::Type::kBool) return invalid_argument("tokenizer.json: malformed added token");
      bytes_of[id] = content->str;
      flags[id] = kAdded | (!special || special->boolean ? kSpecial : 0);
    }
  }
  flags.resize(bytes_of.size(), 0);

  tok->offsets_.reserve(bytes_of.size() + 1);
  tok->offsets_.push_back(0);
  for (const std::string& b : bytes_of) {
    tok->pool_ += b;
    tok->offsets_.push_back(static_cast<uint32_t>(tok->pool_.size()));
  }
  if (sp_bpe) {
    sp_sym_of.resize(bytes_of.size());
    tok->sp_offsets_.reserve(sp_sym_of.size() + 1);
    tok->sp_offsets_.push_back(0);
    for (const std::string& s : sp_sym_of) {
      tok->sp_pool_ += s;
      tok->sp_offsets_.push_back(static_cast<uint32_t>(tok->sp_pool_.size()));
    }
  }
  tok->flags_ = std::move(flags);
  for (const auto& kv : tok->added_by_name_)
    tok->added_by_first_byte_[static_cast<uint8_t>(kv.first[0])].push_back(kv.second);
  for (auto& list : tok->added_by_first_byte_)
    std::sort(list.begin(), list.end(), [&](TokenId a, TokenId b) {
      return tok->token_bytes(a).size() > tok->token_bytes(b).size();
    });

  // --- merges ---------------------------------------------------------------------------------
  const tjson::Value* merges = model->find("merges");
  if (!merges || !merges->is_array()) return invalid_argument("tokenizer.json: model.merges is not an array");
  tok->merges_.reserve(merges->array.size());
  for (const tjson::Value& m : merges->array) {
    std::string left, right;
    if (m.is_array() && m.array.size() == 2 && m.array[0].is_string() && m.array[1].is_string()) {
      left = m.array[0].str;
      right = m.array[1].str;
    } else if (m.is_string() && m.str.find(' ') != std::string::npos) {
      left = m.str.substr(0, m.str.find(' '));
      right = m.str.substr(m.str.find(' ') + 1);
    } else {
      return invalid_argument("tokenizer.json: malformed merge entry");
    }
    const auto l = symbol_to_id.find(left);
    const auto r = symbol_to_id.find(right);
    if (l == symbol_to_id.end() || r == symbol_to_id.end())
      return invalid_argument("tokenizer.json: merge (%s, %s) uses a token not in the vocab", left.c_str(),
                              right.c_str());
    tok->merges_.emplace_back(l->second, r->second);
  }

  TS_RETURN_IF_ERROR(tok->build_tables());
  if (!sp_bpe) {
    TS_ASSIGN_OR_RETURN(tok->pretok_, Pretokenizer::create(kind));
  }

  // --- optional cross-check against tiktoken/tokenizer.model -------------
  if (!tiktoken_path.empty()) {
    std::ifstream f(tiktoken_path);
    if (f) {
      std::string line, decoded;
      size_t rows = 0;
      while (std::getline(f, line)) {
        const size_t sp = line.find(' ');
        if (sp == std::string::npos) return invalid_argument("%s: malformed line", tiktoken_path.c_str());
        const long rank = std::strtol(line.c_str() + sp + 1, nullptr, 10);
        if (!base64_decode(std::string_view(line).substr(0, sp), &decoded))
          return invalid_argument("%s: bad base64", tiktoken_path.c_str());
        if (rank < 0 || static_cast<size_t>(rank) >= tok->vocab_size() || tok->token_bytes(rank) != decoded)
          return invalid_argument("%s: rank %ld does not match tokenizer.json", tiktoken_path.c_str(), rank);
        ++rows;
      }
      if (rows != tok->vocab_size())
        return invalid_argument("%s: %zu rows, tokenizer.json has %zu tokens", tiktoken_path.c_str(), rows,
                                tok->vocab_size());
    }
  }
  TS_LOG_DEBUG("tokenizer: %zu tokens, %zu merges, %zu added, loaded in %.0f ms", tok->vocab_size(),
               tok->merges_.size(), tok->added_by_name_.size(), timer.elapsed_ms());
  tok->merges_.clear();
  tok->merges_.shrink_to_fit();
  return std::unique_ptr<Tokenizer>(std::move(tok));
}

Result<std::unique_ptr<Tokenizer>> BpeTokenizer::from_tekken_json(const tjson::Value& root) {
  Timer timer;
  const tjson::Value* cfg = root.find("config");
  const tjson::Value* pat = cfg->find("pattern");
  const tjson::Value* num_sp_v = cfg->find("default_num_special_tokens");
  if (!pat || !pat->is_string()) return invalid_argument("tekken.json: config.pattern is not a string");
  if (pat->str != kTekkenSplitPattern)
    return unimplemented("tekken.json: split pattern is not the supported Tekken v15 pattern");
  if (!num_sp_v || num_sp_v->type != tjson::Type::kInt)
    return invalid_argument("tekken.json: config.default_num_special_tokens is not an integer");
  const long num_special = std::strtol(num_sp_v->str.c_str(), nullptr, 10);
  if (num_special < 0 || num_special >= kMaxIds)
    return invalid_argument("tekken.json: default_num_special_tokens %ld out of range", num_special);

  long max_vocab_ranks = -1;
  if (const tjson::Value* dvs = cfg->find("default_vocab_size")) {
    if (dvs->type != tjson::Type::kInt)
      return invalid_argument("tekken.json: config.default_vocab_size is not an integer");
    const long vocab_cap = std::strtol(dvs->str.c_str(), nullptr, 10);
    if (vocab_cap < num_special || vocab_cap > kMaxIds)
      return invalid_argument("tekken.json: default_vocab_size %ld out of range", vocab_cap);
    max_vocab_ranks = vocab_cap - num_special;
  }

  std::unique_ptr<BpeTokenizer> tok(new BpeTokenizer());
  tok->ignore_merges_ = true;
  tok->tekken_bpe_ = true;
  for (int b = 0; b < 256; ++b) tok->byte_id_[b] = -1;

  std::vector<std::string> bytes_of(static_cast<size_t>(num_special));
  std::vector<uint8_t> flags(static_cast<size_t>(num_special), 0);

  // --- special tokens (0 .. num_special - 1) -----------------------------------------------
  const tjson::Value* specials = root.find("special_tokens");
  if (specials->array.size() > kMaxAddedTokens)
    return invalid_argument("tekken.json: %zu special tokens, at most %zu", specials->array.size(), kMaxAddedTokens);
  for (const tjson::Value& a : specials->array) {
    if (!a.is_object()) return invalid_argument("tekken.json: malformed special token");
    const tjson::Value* rank_v = a.find("rank");
    if (!rank_v || rank_v->type != tjson::Type::kInt)
      return invalid_argument("tekken.json: special token rank is not an integer");
    const long rank = std::strtol(rank_v->str.c_str(), nullptr, 10);
    if (rank < 0 || rank >= num_special)
      return invalid_argument("tekken.json: special token rank %ld out of range [0, %ld)", rank, num_special);
    const tjson::Value* is_ctrl_v = a.find("is_control");
    if (is_ctrl_v && is_ctrl_v->type != tjson::Type::kBool)
      return invalid_argument("tekken.json: special token is_control is not a boolean");
    const bool is_control = !is_ctrl_v || is_ctrl_v->boolean;
    const tjson::Value* str_v = a.find("token_str");
    if (str_v && str_v->type != tjson::Type::kNull && !str_v->is_string())
      return invalid_argument("tekken.json: special token token_str is not a string");
    if (str_v && str_v->is_string() && !str_v->str.empty()) {
      if (str_v->str.size() > kMaxAddedBytes || !is_valid_utf8(str_v->str))
        return invalid_argument("tekken.json: special token %ld is too long or not UTF-8", rank);
      if (!bytes_of[rank].empty() || !tok->added_by_name_.emplace(str_v->str, static_cast<TokenId>(rank)).second)
        return invalid_argument("tekken.json: duplicate special token rank %ld or text", rank);
      bytes_of[rank] = str_v->str;
      flags[rank] = kAdded | (is_control ? kSpecial : 0);
    } else {
      flags[rank] = is_control ? kSpecial : 0;
    }
  }

  // --- vocab tokens (id = rank + num_special) ----------------------------------------------
  const tjson::Value* vocab = root.find("vocab");
  std::string decoded;
  for (const tjson::Value& v : vocab->array) {
    if (!v.is_object()) return invalid_argument("tekken.json: malformed vocab entry");
    const tjson::Value* rank_v = v.find("rank");
    const tjson::Value* tb_v = v.find("token_bytes");
    if (!rank_v || rank_v->type != tjson::Type::kInt || !tb_v || !tb_v->is_string())
      return invalid_argument("tekken.json: malformed vocab entry");
    const long rank = std::strtol(rank_v->str.c_str(), nullptr, 10);
    if (rank < 0) return invalid_argument("tekken.json: negative vocab rank %ld", rank);
    if (max_vocab_ranks >= 0 && rank >= max_vocab_ranks) continue;
    const long id = rank + num_special;
    if (id < num_special || id >= kMaxIds)
      return invalid_argument("tekken.json: vocab id %ld out of range", id);
    if (!base64_decode(tb_v->str, &decoded) || decoded.empty() || decoded.size() > kMaxTokenBytes)
      return invalid_argument("tekken.json: bad token_bytes for rank %ld", rank);
    if (static_cast<size_t>(id) >= bytes_of.size()) {
      bytes_of.resize(static_cast<size_t>(id) + 1);
      flags.resize(bytes_of.size(), 0);
    }
    if (!bytes_of[id].empty()) return invalid_argument("tekken.json: duplicate vocab rank %ld", rank);
    bytes_of[id] = decoded;
  }

  tok->offsets_.reserve(bytes_of.size() + 1);
  tok->offsets_.push_back(0);
  for (const std::string& b : bytes_of) {
    tok->pool_ += b;
    tok->offsets_.push_back(static_cast<uint32_t>(tok->pool_.size()));
  }
  tok->flags_ = std::move(flags);
  for (const auto& kv : tok->added_by_name_)
    tok->added_by_first_byte_[static_cast<uint8_t>(kv.first[0])].push_back(kv.second);
  for (auto& list : tok->added_by_first_byte_)
    std::sort(list.begin(), list.end(), [&](TokenId a, TokenId b) {
      return tok->token_bytes(a).size() > tok->token_bytes(b).size();
    });

  TS_RETURN_IF_ERROR(tok->build_tables());
  TS_ASSIGN_OR_RETURN(tok->pretok_, Pretokenizer::create(SplitKind::kTekken));
  TS_LOG_DEBUG("tokenizer (tekken): %zu tokens, %zu added, loaded in %.0f ms", tok->vocab_size(),
               tok->added_by_name_.size(), timer.elapsed_ms());
  return std::unique_ptr<Tokenizer>(std::move(tok));
}

Status BpeTokenizer::build_tables() {
  const size_t n = vocab_size();
  // Whole-piece table over the normal tokens.
  size_t cap = 1;
  while (cap < n * 2) cap <<= 1;
  piece_table_.assign(cap, -1);
  piece_mask_ = cap - 1;
  for (size_t id = 0; id < n; ++id) {
    if (flags_[id] & kAdded) continue;
    const std::string_view b = piece_bytes(static_cast<TokenId>(id));
    if (b.empty()) continue;
    if (lookup_piece(b) >= 0) return invalid_argument("tokenizer.json: two tokens have the same bytes (id %zu)", id);
    uint64_t h = hash_bytes(b.data(), b.size()) & piece_mask_;
    size_t probe = 0;
    while (piece_table_[h] >= 0) {
      if (++probe > kMaxProbe) return invalid_argument("tokenizer.json: degenerate vocabulary");
      h = (h + 1) & piece_mask_;
    }
    piece_table_[h] = static_cast<TokenId>(id);
  }
  if (!sp_bpe_) {
    for (int b = 0; b < 256; ++b) {
      const char c = static_cast<char>(b);
      byte_id_[b] = lookup_piece(std::string_view(&c, 1));
      if (byte_id_[b] < 0) return invalid_argument("tokenizer.json: byte 0x%02x has no token", b);
    }
  } else {
    for (int b = 0; b < 256; ++b) {
      if (byte_id_[b] < 0) return invalid_argument("tokenizer.json: byte fallback <0x%02X> has no token", b);
    }
  }
  // Pair table (unused for rank-based Tekken BPE).
  if (!tekken_bpe_) {
    cap = 1;
    while (cap < merges_.size() * 2 + 2) cap <<= 1;
    pair_table_.assign(cap, PairEntry{0, 0, 0});
    pair_mask_ = cap - 1;
    std::string joined;
    for (size_t rank = 0; rank < merges_.size(); ++rank) {
      const TokenId l = merges_[rank].first, r = merges_[rank].second;
      joined.assign(piece_bytes(l));
      joined.append(piece_bytes(r));
      const TokenId result = lookup_piece(joined);
      if (result < 0) return invalid_argument("tokenizer.json: merge %zu gives a string that is not a token", rank);
      const uint64_t key = ((static_cast<uint64_t>(l) << 32) | static_cast<uint32_t>(r)) | (1ull << 63);
      uint64_t h = mix64(key) & pair_mask_;
      bool dup = false;
      size_t probe = 0;
      while (pair_table_[h].key != 0) {
        if (++probe > kMaxProbe) return invalid_argument("tokenizer.json: degenerate merge list");
        if (pair_table_[h].key == key) {
          dup = true;  // a repeated pair keeps its first (lowest) rank
          break;
        }
        h = (h + 1) & pair_mask_;
      }
      if (!dup) pair_table_[h] = PairEntry{key, static_cast<uint32_t>(rank), result};
    }
  }
  // Pieces that are one token. With ignore_merges that is every vocabulary entry. Without, a piece
  // is always built by the merges; look up only the tokens that the merges do build, so that the
  // lookup changes the speed and never the ids.
  std::vector<TokenId> ids;
  for (size_t id = 0; id < n; ++id) {
    if ((flags_[id] & kAdded) || piece_bytes(static_cast<TokenId>(id)).empty()) continue;
    if (!ignore_merges_ && !sp_bpe_) {
      ids.clear();
      bpe(piece_bytes(static_cast<TokenId>(id)), &ids);
      if (ids.size() != 1 || ids[0] != static_cast<TokenId>(id)) continue;
    }
    if (!sp_bpe_) flags_[id] |= kWhole;
  }
  return Status::ok();
}

TokenId BpeTokenizer::lookup_piece(std::string_view bytes) const {
  uint64_t h = hash_bytes(bytes.data(), bytes.size()) & piece_mask_;
  while (true) {
    const TokenId id = piece_table_[h];
    if (id < 0) return -1;
    if (piece_bytes(id) == bytes) return id;
    h = (h + 1) & piece_mask_;
  }
}

void BpeTokenizer::init_ids(std::string_view piece, std::vector<TokenId>* ids) const {
  if (!sp_bpe_) {
    ids->resize(piece.size());
    for (size_t i = 0; i < piece.size(); ++i) (*ids)[i] = byte_id_[static_cast<uint8_t>(piece[i])];
    return;
  }
  ids->clear();
  ids->reserve(piece.size());
  for (size_t i = 0; i < piece.size();) {
    const uint8_t b0 = static_cast<uint8_t>(piece[i]);
    size_t len = 1;
    if ((b0 & 0xE0) == 0xC0 && i + 2 <= piece.size()) len = 2;
    else if ((b0 & 0xF0) == 0xE0 && i + 3 <= piece.size()) len = 3;
    else if ((b0 & 0xF8) == 0xF0 && i + 4 <= piece.size()) len = 4;
    const TokenId id = lookup_piece(piece.substr(i, len));
    if (id >= 0) {
      ids->push_back(id);
    } else {
      for (size_t j = 0; j < len; ++j) ids->push_back(byte_id_[static_cast<uint8_t>(piece[i + j])]);
    }
    i += len;
  }
}

uint32_t BpeTokenizer::pair_rank(TokenId left, TokenId right, TokenId* result) const {
  const uint64_t key = ((static_cast<uint64_t>(left) << 32) | static_cast<uint32_t>(right)) | (1ull << 63);
  uint64_t h = mix64(key) & pair_mask_;
  while (true) {
    const PairEntry& e = pair_table_[h];
    if (e.key == 0) return kNoRank;
    if (e.key == key) {
      *result = e.result;
      return e.rank;
    }
    h = (h + 1) & pair_mask_;
  }
}

// O(n^2) in the worst case, but with no allocation beyond two small vectors: the common case.
void BpeTokenizer::bpe_small(std::string_view piece, std::vector<TokenId>* out) const {
  std::vector<TokenId> ids;
  init_ids(piece, &ids);
  const size_t n = ids.size();
  // ranks[i], results[i]: the merge of (ids[i], ids[i+1]).
  std::vector<uint32_t> ranks(n > 0 ? n - 1 : 0);
  std::vector<TokenId> results(ranks.size());
  for (size_t i = 0; i + 1 < n; ++i) ranks[i] = pair_rank(ids[i], ids[i + 1], &results[i]);
  while (!ranks.empty()) {
    size_t best = 0;
    for (size_t i = 1; i < ranks.size(); ++i)
      if (ranks[i] < ranks[best]) best = i;  // strict: leftmost on equal rank
    if (ranks[best] == kNoRank) break;
    ids[best] = results[best];
    ids.erase(ids.begin() + best + 1);
    ranks.erase(ranks.begin() + best);
    results.erase(results.begin() + best);
    if (best > 0) ranks[best - 1] = pair_rank(ids[best - 1], ids[best], &results[best - 1]);
    if (best < ranks.size()) ranks[best] = pair_rank(ids[best], ids[best + 1], &results[best]);
  }
  out->insert(out->end(), ids.begin(), ids.end());
}

// O(n log n): a linked list of parts and a min-heap of candidate merges ordered by (rank, position),
// with stale entries skipped on pop. Gives the same result as bpe_small.
void BpeTokenizer::bpe_large(std::string_view piece, std::vector<TokenId>* out) const {
  std::vector<TokenId> init;
  init_ids(piece, &init);
  const size_t n = init.size();
  if (n == 0) return;
  struct Part {
    TokenId id;
    int32_t prev, next;  // -1 = none
  };
  std::vector<Part> parts(n);
  for (size_t i = 0; i < n; ++i)
    parts[i] = Part{init[i], static_cast<int32_t>(i) - 1,
                    i + 1 < n ? static_cast<int32_t>(i + 1) : -1};
  struct Cand {
    uint32_t rank;
    int32_t pos;  // the left part's index (original order is preserved, so it orders positions)
    TokenId left, right, result;
    bool operator>(const Cand& o) const { return rank != o.rank ? rank > o.rank : pos > o.pos; }
  };
  std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> heap;
  auto push = [&](int32_t pos) {
    const int32_t nx = parts[pos].next;
    if (nx < 0) return;
    TokenId result;
    const uint32_t rank = pair_rank(parts[pos].id, parts[nx].id, &result);
    if (rank != kNoRank) heap.push(Cand{rank, pos, parts[pos].id, parts[nx].id, result});
  };
  for (size_t i = 0; i + 1 < n; ++i) push(static_cast<int32_t>(i));
  std::vector<uint8_t> dead(n, 0);
  while (!heap.empty()) {
    const Cand c = heap.top();
    heap.pop();
    if (dead[c.pos]) continue;
    const int32_t nx = parts[c.pos].next;
    if (nx < 0 || parts[c.pos].id != c.left || parts[nx].id != c.right) continue;  // stale
    parts[c.pos].id = c.result;
    dead[nx] = 1;
    parts[c.pos].next = parts[nx].next;
    if (parts[nx].next >= 0) parts[parts[nx].next].prev = c.pos;
    if (parts[c.pos].prev >= 0) push(parts[c.pos].prev);
    push(c.pos);
  }
  for (int32_t i = 0; i >= 0; i = parts[i].next) out->push_back(parts[i].id);
}

// Rank-based byte-BPE for Tekken: repeatedly merge the adjacent pair whose byte concatenation
// has the lowest vocab rank (equivalently, lowest TokenId since id = rank + num_special), leftmost on ties.
void BpeTokenizer::bpe_tekken_small(std::string_view piece, std::vector<TokenId>* out) const {
  const size_t n = piece.size();
  if (n == 0) return;
  std::vector<TokenId> ids(n);
  std::vector<uint32_t> pos(n + 1);
  for (size_t i = 0; i < n; ++i) {
    ids[i] = byte_id_[static_cast<uint8_t>(piece[i])];
    pos[i] = static_cast<uint32_t>(i);
  }
  pos[n] = static_cast<uint32_t>(n);

  auto pair_id = [&](size_t i) -> TokenId {
    return lookup_piece(piece.substr(pos[i], pos[i + 2] - pos[i]));
  };
  std::vector<uint32_t> ranks(n - 1);
  std::vector<TokenId> results(n - 1);
  for (size_t i = 0; i + 1 < n; ++i) {
    const TokenId res = pair_id(i);
    results[i] = res;
    ranks[i] = res >= 0 ? static_cast<uint32_t>(res) : kNoRank;
  }
  while (!ranks.empty()) {
    size_t best = 0;
    for (size_t i = 1; i < ranks.size(); ++i)
      if (ranks[i] < ranks[best]) best = i;  // strict: leftmost on equal rank
    if (ranks[best] == kNoRank) break;
    ids[best] = results[best];
    ids.erase(ids.begin() + best + 1);
    pos.erase(pos.begin() + best + 1);
    ranks.erase(ranks.begin() + best);
    results.erase(results.begin() + best);
    if (best > 0) {
      const TokenId res = pair_id(best - 1);
      results[best - 1] = res;
      ranks[best - 1] = res >= 0 ? static_cast<uint32_t>(res) : kNoRank;
    }
    if (best < ranks.size()) {
      const TokenId res = pair_id(best);
      results[best] = res;
      ranks[best] = res >= 0 ? static_cast<uint32_t>(res) : kNoRank;
    }
  }
  out->insert(out->end(), ids.begin(), ids.end());
}

void BpeTokenizer::bpe_tekken_large(std::string_view piece, std::vector<TokenId>* out) const {
  const size_t n = piece.size();
  if (n == 0) return;
  struct Part {
    TokenId id;
    uint32_t begin, end;
    int32_t prev, next;
  };
  std::vector<Part> parts(n);
  for (size_t i = 0; i < n; ++i) {
    parts[i] = Part{byte_id_[static_cast<uint8_t>(piece[i])], static_cast<uint32_t>(i), static_cast<uint32_t>(i + 1),
                    static_cast<int32_t>(i) - 1, i + 1 < n ? static_cast<int32_t>(i + 1) : -1};
  }
  struct Cand {
    uint32_t rank;
    int32_t pos;
    TokenId left, right, result;
    bool operator>(const Cand& o) const { return rank != o.rank ? rank > o.rank : pos > o.pos; }
  };
  std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> heap;
  auto push = [&](int32_t pos) {
    const int32_t nx = parts[pos].next;
    if (nx < 0) return;
    const TokenId res = lookup_piece(piece.substr(parts[pos].begin, parts[nx].end - parts[pos].begin));
    if (res >= 0) heap.push(Cand{static_cast<uint32_t>(res), pos, parts[pos].id, parts[nx].id, res});
  };
  for (size_t i = 0; i + 1 < n; ++i) push(static_cast<int32_t>(i));
  std::vector<uint8_t> dead(n, 0);
  while (!heap.empty()) {
    const Cand c = heap.top();
    heap.pop();
    if (dead[c.pos]) continue;
    const int32_t nx = parts[c.pos].next;
    if (nx < 0 || parts[c.pos].id != c.left || parts[nx].id != c.right) continue;
    parts[c.pos].id = c.result;
    parts[c.pos].end = parts[nx].end;
    dead[nx] = 1;
    parts[c.pos].next = parts[nx].next;
    if (parts[nx].next >= 0) parts[parts[nx].next].prev = c.pos;
    if (parts[c.pos].prev >= 0) push(parts[c.pos].prev);
    push(c.pos);
  }
  for (int32_t i = 0; i >= 0; i = parts[i].next) out->push_back(parts[i].id);
}

void BpeTokenizer::encode_piece(std::string_view piece, std::vector<TokenId>* out) const {
  if (!sp_bpe_ && piece.size() == 1) {
    out->push_back(byte_id_[static_cast<uint8_t>(piece[0])]);
    return;
  }
  const TokenId id = lookup_piece(piece);
  if (id >= 0 && (flags_[id] & kWhole)) {
    out->push_back(id);
    return;
  }
  const bool cacheable = piece.size() <= kCacheMaxKey;
  CacheShard* shard = nullptr;
  CacheKey key;
  if (cacheable) {
    key.bytes.assign(piece);
    key.hash = cache_hash(piece);
    shard = &cache_[(key.hash >> 60) % kCacheShards];
    std::lock_guard<std::mutex> lock(shard->mu);
    const auto it = shard->map.find(key);
    if (it != shard->map.end()) {
      out->insert(out->end(), it->second.begin(), it->second.end());
      return;
    }
  }
  const size_t start = out->size();
  bpe(piece, out);
  if (cacheable) {
    std::lock_guard<std::mutex> lock(shard->mu);
    if (shard->map.size() >= kCacheEntriesPerShard) shard->map.clear();
    shard->map.emplace(std::move(key), std::vector<TokenId>(out->begin() + start, out->end()));
  }
}

void BpeTokenizer::encode_text(std::string_view text, std::vector<TokenId>* out, bool at_start) const {
  if (text.empty()) return;
  if (sp_bpe_) {
    std::string norm;
    norm.reserve(text.size() + text.size() / 4 + 3);
    const bool starts_with_sp = (text[0] == ' ') || (text.size() >= 3 && text.compare(0, 3, "\xE2\x96\x81") == 0);
    if ((sp_prepend_always_ || (sp_prepend_first_ && at_start)) && !starts_with_sp) {
      norm.append("\xE2\x96\x81", 3);
    }
    for (char c : text) {
      if (c == ' ') norm.append("\xE2\x96\x81", 3);
      else norm.push_back(c);
    }
    encode_piece(norm, out);
    return;
  }
  std::vector<PieceRange> pieces;
  pieces.reserve(text.size() / 4 + 4);
  const Status st = pretok_->split(text, &pieces);
  if (!st.is_ok()) {
    // Not expected (the matcher has no stack or time limit). Never drop bytes: encode the rest
    // of the text as one piece.
    TS_LOG_ERROR("tokenizer: %s; encoding the remaining %zu bytes without the split", st.to_string().c_str(),
                 text.size() - (pieces.empty() ? 0 : pieces.back().end));
    const uint32_t done = pieces.empty() ? 0 : pieces.back().end;
    pieces.push_back({done, static_cast<uint32_t>(text.size())});
  }
  for (const PieceRange& p : pieces) encode_piece(text.substr(p.begin, p.end - p.begin), out);
}

// A stretch without added tokens.
void BpeTokenizer::encode_run(std::string_view text, std::vector<TokenId>* out, bool at_start) const {
  if (!nfc_) return encode_text(text, out, at_start);
  std::string storage;
  encode_text(normalize_nfc(text, &storage), out, at_start);
}

std::vector<TokenId> BpeTokenizer::encode(std::string_view text, const EncodeOptions& options) const {
  std::vector<TokenId> out;
  out.reserve(text.size() / 3 + 4);
  if (!options.allow_special || added_by_name_.empty()) {
    encode_run(text, &out, !options.continuation);
    return out;
  }
  size_t run_start = 0;
  size_t i = 0;
  while (i < text.size()) {
    if (added_by_first_byte_[static_cast<uint8_t>(text[i])].empty()) {
      ++i;
      continue;
    }
    const TokenId match = match_added_token(text.substr(i));
    if (match < 0) {
      ++i;
      continue;
    }
    encode_run(text.substr(run_start, i - run_start), &out, !options.continuation && run_start == 0);
    out.push_back(match);
    i += token_bytes(match).size();
    run_start = i;
  }
  encode_run(text.substr(run_start), &out, !options.continuation && run_start == 0);
  return out;
}

std::string BpeTokenizer::decode(Span<const TokenId> ids, const DecodeOptions& options) const {
  std::string out, pending;
  for (TokenId id : ids) {
    if (is_added(id)) {
      const bool skipped = options.skip_special && is_special(id);
      if (skipped && !skipped_token_interrupts()) continue;
      decode_utf8_lossy(pending, true, &out);  // an added token interrupts a byte sequence
      pending.clear();
      if (!skipped) out.append(token_bytes(id));
    } else {
      pending.append(token_bytes(id));  // unknown ids have no bytes
    }
  }
  decode_utf8_lossy(pending, true, &out);
  return out;
}

}  // namespace

Result<std::unique_ptr<Tokenizer>> Tokenizer::load(const std::string& model_dir) {
  std::string tiktoken_path = model_dir + "/tiktoken/tokenizer.model";
  auto json = read_file(model_dir + "/tokenizer.json");
  if (!json.is_ok() && json.status().code() == StatusCode::kNotFound) {
    json = read_file(model_dir + "/tekken.json");
    tiktoken_path.clear();
  }
  TS_RETURN_IF_ERROR(json.status());
  auto r = BpeTokenizer::from_json(*json, tiktoken_path);
  if (!r.is_ok()) return r.status().with_context(model_dir);
  return r;
}

Result<std::unique_ptr<Tokenizer>> Tokenizer::load_json(std::string_view tokenizer_json) {
  return BpeTokenizer::from_json(tokenizer_json, "");
}

std::vector<TokenId> Tokenizer::encode_parts(Span<const TextPart> parts) const {
  std::vector<TokenId> out;
  std::string joined;  // the current stretch, when it is more than one view
  std::string_view run;
  bool in_joined = false;
  const auto append = [&](std::string_view s) {
    if (s.empty()) return;
    if (run.empty()) {
      run = s;
      return;
    }
    if (!in_joined) joined.assign(run);
    in_joined = true;
    joined.append(s);
    run = joined;
  };
  const auto flush = [&] {
    if (!run.empty()) {
      EncodeOptions eo;
      eo.allow_special = false;
      eo.continuation = !out.empty();
      const std::vector<TokenId> ids = encode(run, eo);
      out.insert(out.end(), ids.begin(), ids.end());
    }
    run = {};
    in_joined = false;
  };
  for (const TextPart& part : parts) {
    size_t start = 0;
    if (part.match_added) {
      for (size_t i = 0; i < part.text.size();) {
        const TokenId id = match_added_token(part.text.substr(i));
        if (id < 0) {
          ++i;
          continue;
        }
        append(part.text.substr(start, i - start));
        flush();
        out.push_back(id);
        i += token_bytes(id).size();
        start = i;
      }
    }
    append(part.text.substr(start));
  }
  flush();
  return out;
}

// ---- StreamingDecoder ---------------------------------------------------------------------------

StreamingDecoder::StreamingDecoder(const Tokenizer& tokenizer, const DecodeOptions& options)
    : tokenizer_(tokenizer), options_(options) {}

std::string StreamingDecoder::push(TokenId id) {
  std::string out;
  if (tokenizer_.is_added(id)) {
    const bool skipped = options_.skip_special && tokenizer_.is_special(id);
    if (skipped && !tokenizer_.skipped_token_interrupts()) return out;
    out = flush();
    if (!skipped) out.append(tokenizer_.token_bytes(id));
    return out;
  }
  const std::string_view bytes = tokenizer_.token_bytes(id);
  if (bytes.empty()) return out;
  pending_.append(bytes);
  const size_t used = decode_utf8_lossy(pending_, false, &out);
  pending_.erase(0, used);
  return out;
}

std::string StreamingDecoder::flush() {
  std::string out;
  decode_utf8_lossy(pending_, true, &out);
  pending_.clear();
  return out;
}

void StreamingDecoder::reset() { pending_.clear(); }

}  // namespace text
}  // namespace ts
