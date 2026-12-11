// The Qwen3 tokenizer: NFC, the split,
// the loader's checks on a small synthetic tokenizer.json, and, with the model's tokenizer.json
// (TWOSTROKE_QWEN3_MODEL_DIR) and the reference ids (TWOSTROKE_QWEN3_8B_GOLDEN_DIR), the real ids.
#include <unicode/uchar.h>

#include <algorithm>
#include <cstring>
#include <random>
#include <thread>

#include "core/test.h"
#include "core/timer.h"
#include "qwen3_ref_encoder.h"
#include "text/nfc.h"
#include "text/pretokenizer.h"
#include "text_test_util.h"

using namespace ts::text;
using namespace ts::text::testing;
namespace tj = ts::text::tjson;

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__) || !defined(__OPTIMIZE__)
constexpr double kSlow = 20.0;  // time limits are for optimized builds
#else
constexpr double kSlow = 1.0;
#endif

#define CHECK_IDS(actual, expected)                                                                     \
  do {                                                                                                  \
    const std::vector<TokenId> ts_a_ = (actual);                                                        \
    const std::vector<TokenId> ts_e_ = (expected);                                                      \
    if (ts_a_ != ts_e_)                                                                                 \
      ::ts::test::report_failure(__FILE__, __LINE__, "ids " + ids_text(ts_a_) + " vs " + ids_text(ts_e_)); \
  } while (0)

namespace {

using Ids = std::vector<TokenId>;

std::string u(std::initializer_list<uint32_t> cps) {
  std::string s;
  for (uint32_t c : cps) append_utf8(c, &s);
  return s;
}

std::string nfc(const std::string& s) {
  std::string storage;
  return std::string(normalize_nfc(s, &storage));
}

bool assigned16(uint32_t c) { return RefEncoder::assigned(c, 16, 0); }

// Characters where normalization does something: marks, decomposables, jamo and their neighbours.
const std::vector<uint32_t>& interesting() {
  static const std::vector<uint32_t> list = [] {
    std::vector<uint32_t> v;
    UErrorCode st = U_ZERO_ERROR;
    const UNormalizer2* n = unorm2_getNFCInstance(&st);
    for (uint32_t c = 0; c <= 0x10FFFF; ++c) {
      if (c >= 0xD800 && c <= 0xDFFF) continue;
      if (c >= 0xAC00 && c <= 0xD7A3 && c % 97 != 0) continue;
      const auto x = static_cast<UChar32>(c);
      UChar d[32];
      UErrorCode e = U_ZERO_ERROR;
      if (assigned16(c) && (u_getCombiningClass(x) != 0 || !unorm2_hasBoundaryBefore(n, x) || !unorm2_hasBoundaryAfter(n, x) ||
                            unorm2_getDecomposition(n, x, d, 32, &e) >= 0))
        v.push_back(c);
    }
    for (uint32_t c : {0x1100u, 0x1161u, 0x11A7u, 0x11A8u, 0x16D63u, 0x16D67u, 0x16D68u, 0x16D69u, 0x16D6Au, 0x105D2u})
      v.push_back(c);
    return v;
  }();
  return list;
}

std::string symbol(int b) {
  int cp = b;
  if (!((b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE)) {
    cp = 256;
    for (int x = 0; x < b; ++x) cp += !((x >= 0x21 && x <= 0x7E) || (x >= 0xA1 && x <= 0xAC) || x >= 0xAE);
  }
  return u({static_cast<uint32_t>(cp)});
}

// A small file of the Qwen3 kind: 256 bytes, "ab" (merge), "xyz" (no merge path), two added tokens.
struct File {
  std::string normalizer = "{\"type\":\"NFC\"}";
  std::string pattern = kQwen3SplitPattern;
  std::string bytelevel = "\"add_prefix_space\":false,\"use_regex\":false";
  std::string top;  // more members
  std::string added =
      "{\"id\":258,\"content\":\"<|end|>\",\"special\":true,\"normalized\":false},"
      "{\"id\":259,\"content\":\"<think>\",\"special\":false,\"normalized\":false}";
  std::string vocab;   // more entries
  std::string merges;  // more entries
  std::string ignore_merges = "false";

  std::string text() const {
    std::string j = "{" + top + "\"normalizer\":" + normalizer +
                    ",\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Split\",\"pattern\":{\"Regex\":";
    tj::write_string(pattern, &j);
    j += "},\"behavior\":\"Isolated\",\"invert\":false},{\"type\":\"ByteLevel\"," + bytelevel + "}]},\"added_tokens\":[" +
         added + "],\"model\":{\"type\":\"BPE\",\"ignore_merges\":" + ignore_merges + ",\"vocab\":{";
    for (int b = 0; b < 256; ++b) {
      tj::write_string(symbol(b), &j);
      j += ":" + std::to_string(b) + ",";
    }
    return j + "\"ab\":256,\"xyz\":257" + vocab + "},\"merges\":[[\"a\",\"b\"]" + merges + "]}}";
  }
};

ts::StatusCode load_code(const File& f) {
  auto r = Tokenizer::load_json(f.text());
  return r.is_ok() ? ts::StatusCode::kOk : r.status().code();
}

std::string qwen_dir() {
  const char* e = std::getenv("TWOSTROKE_QWEN3_MODEL_DIR");
  return e ? e : "";
}
std::string golden_dir() {
  const char* e = std::getenv("TWOSTROKE_QWEN3_8B_GOLDEN_DIR");
  return e ? e : "";
}

const tj::Value* qwen_json() {
  static const tj::Value* v = []() -> const tj::Value* {
    auto r = tj::parse(read_text_file(qwen_dir() + "/tokenizer.json"));
    return r.is_ok() ? new tj::Value(std::move(r).value()) : nullptr;
  }();
  return v;
}

const Tokenizer* qwen() {
  static const std::unique_ptr<Tokenizer> t = [] {
    std::unique_ptr<Tokenizer> none;
    if (qwen_dir().empty() || !file_exists(qwen_dir() + "/tokenizer.json")) return none;
    auto r = Tokenizer::load(qwen_dir());
    if (!r.is_ok()) {
      ts::test::report_failure(__FILE__, __LINE__, r.status().to_string());
      return none;
    }
    return std::move(r).value();
  }();
  return t.get();
}

const RefEncoder& ref() {
  static const RefEncoder r(*qwen(), *qwen_json());
  return r;
}

#define REQUIRE_QWEN(var)          \
  const Tokenizer* var = qwen();   \
  if (!var) SKIP("set TWOSTROKE_QWEN3_MODEL_DIR to a directory with Qwen3's tokenizer.json")

// A one-dimensional int32 .npy file.
bool read_npy(const std::string& path, std::vector<int32_t>* out) {
  const std::string s = read_text_file(path);
  if (s.size() < 10 || s.compare(0, 6, "\x93NUMPY") != 0 || s.find("'<i4'") == std::string::npos) return false;
  const size_t start = 10 + static_cast<uint8_t>(s[8]) + 256 * static_cast<size_t>(static_cast<uint8_t>(s[9]));
  if (s.size() < start || (s.size() - start) % 4 != 0) return false;
  out->resize((s.size() - start) / 4);
  if (!out->empty()) std::memcpy(out->data(), s.data() + start, out->size() * 4);
  return true;
}

// The reference ids of golden set `name`, one list per case.
bool golden(const std::string& name, std::vector<Ids>* out, const std::string& dir = golden_dir()) {
  std::vector<int32_t> ids, off;
  if (!read_npy(dir + "/" + name + ".ids.npy", &ids) || !read_npy(dir + "/" + name + ".offsets.npy", &off))
    return false;
  for (size_t i = 0; i + 1 < off.size(); ++i) {
    if (off[i] < 0 || off[i + 1] < off[i] || static_cast<size_t>(off[i + 1]) > ids.size()) return false;
    out->emplace_back(ids.begin() + off[i], ids.begin() + off[i + 1]);
  }
  return true;
}

std::string random_text(std::mt19937* rng) {
  static const char* bits[] = {" ", "  ", "\n", "\r\n", "\t", "'s", "'LL", "'", "a", "Hello", "12", "!", ".\n", "<|im_end|>", "<think>"};
  std::string s;
  for (int n = static_cast<int>((*rng)() % 24); n > 0; --n) {
    uint32_t c;
    switch ((*rng)() % 6) {
      case 0: c = (*rng)() % 0x110000; break;
      case 1: c = (*rng)() % 0x3100; break;
      case 2: c = interesting()[(*rng)() % interesting().size()]; break;
      case 3: c = 0x2000 + (*rng)() % 0x70; break;
      default: s += bits[(*rng)() % 15]; continue;
    }
    append_utf8(assigned16(c) && !(c >= 0xD800 && c <= 0xDFFF) ? c : 'q', &s);
  }
  return s;
}

}  // namespace

// ---- NFC ---------------------------------------------------------------------------------------

TEST(nfc_every_code_point_matches_icu) {
  const Rules nfc_rules;
  long changed = 0, bad = 0, below = 0;
  for (uint32_t c = 0; c <= 0x10FFFF; ++c) {
    if (c >= 0xD800 && c <= 0xDFFF) continue;
    const std::string s = u({c});
    // The quick check takes every character below U+0300 as done; the full one must agree.
    if (c < 0x300) below += RefEncoder::normalize(s, nfc_rules) == s && nfc_quick_check(s);
    const std::string want = RefEncoder::normalize(s, nfc_rules);
    changed += want != s;
    bad += nfc(s) != want;
  }
  CHECK_EQ(bad, 0L);
  CHECK_EQ(below, 0x300L);
  CHECK_GT(changed, 1000L);
}

TEST(nfc_random_sequences_match_icu) {
  const Rules nfc_rules;
  const auto& in = interesting();
  std::mt19937 rng(17);
  long changed = 0;
  for (int iter = 0; iter < 200000; ++iter) {
    std::string s;
    for (int n = 1 + static_cast<int>(rng() % 12); n > 0; --n) {
      switch (rng() % 8) {
        case 0: s += static_cast<char>('a' + rng() % 26); break;
        case 1: s += u({static_cast<uint32_t>(0x41 + rng() % 0x200)}); break;
        case 2: s += u({static_cast<uint32_t>(0x300 + rng() % 0x70)}); break;
        case 3: s += u({static_cast<uint32_t>(0x1100 + rng() % 0x100)}); break;
        case 4: s += u({static_cast<uint32_t>(0x16D63 + rng() % 8)}); break;
        default: s += u({in[rng() % in.size()]});
      }
    }
    const std::string want = RefEncoder::normalize(s, nfc_rules);
    const std::string got = nfc(s);
    changed += want != s;
    if (got != want || nfc(got) != got) {
      ts::test::report_failure(__FILE__, __LINE__, "differs on " + s);
      break;
    }
  }
  CHECK_GT(changed, 100000L);
}

// Characters that are newer than Unicode 15.1 are inert, whatever this ICU knows about them.
TEST(nfc_is_pinned_to_unicode_15_1) {
  int newer = 0;
  for (uint32_t c = 0x300; c <= 0x10FFFF; ++c) {
    if ((c >= 0xD800 && c <= 0xDFFF) || RefEncoder::assigned(c, 15, 1)) continue;
    UVersionInfo age;
    u_charAge(static_cast<UChar32>(c), age);
    if (age[0] == 0) continue;
    ++newer;
    // "a", a mark of class 230, c, a mark of class 220: reordering must not pass c.
    const std::string s = "a" + u({0x301, c, 0x323});
    const std::string want = u({0xE1, c, 0x323});
    if (nfc(s) != want) ts::test::report_failure(__FILE__, __LINE__, "U+" + std::to_string(c));
  }
  std::printf("    %d characters newer than Unicode 15.1 in this ICU\n", newer);
}

TEST(nfc_ill_formed_bytes_pass) {
  for (const std::string s : {"e\xCC", "\xFF\xCC\x81", "e\xFF\xCC\x81", "\xED\xA0\x80", "\xF4\x90\x80\x80", "\xC3", "\xE1\xBA"})
    CHECK_EQ(nfc(s), s);
  CHECK_EQ(nfc("e\xCC\x81\xFF" "e\xCC\x81"), "\xC3\xA9\xFF\xC3\xA9");
  CHECK_EQ(nfc("\xCC\x81\xFF\xCC\x81"), "\xCC\x81\xFF\xCC\x81");
  std::mt19937 rng(4);
  for (int iter = 0; iter < 100000; ++iter) {
    std::string s;
    for (int n = static_cast<int>(rng() % 20); n > 0; --n) s += rng() % 3 ? static_cast<char>(rng()) : "e\xCC\x81\xE1"[rng() % 4];
    const std::string got = nfc(s);
    CHECK(got.size() <= 3 * s.size());
    CHECK_EQ(nfc(got), got);
    if (nfc_quick_check(s)) CHECK_EQ(got, s);
  }
}

// Every input takes near linear time: marks in adverse order, characters that compose in chains.
TEST(nfc_adverse_input_time) {
  const std::vector<std::vector<uint32_t>> units = {
      {0x301, 0x323}, {0x16D67}, {0x16D63, 0x16D67}, {0xF73}, {0x344, 0x323}, {0x9C7, 0x9BE}, {0x1100, 0x1161, 0x11A8},
      {0x1E14D, 0x1D16D, 0x334}, {0x1D160}};
  for (const auto& unit : units) {
    std::string s = "a";
    while (s.size() < (1u << 20))
      for (uint32_t c : unit) append_utf8(c, &s);
    ts::Timer t;
    const std::string got = nfc(s);
    CHECK_LT(t.elapsed_s(), 1.0 * kSlow);
    CHECK(got.size() <= 3 * s.size());
    CHECK_EQ(nfc(got), got);
  }
}

// ---- split -------------------------------------------------------------------------------------

TEST(qwen3_split_matches_hand_written_matcher) {
  auto p = Pretokenizer::create(SplitKind::kQwen3);
  REQUIRE_OK(p);
  const auto split = [&](const std::string& s) {
    std::vector<PieceRange> r;
    std::vector<std::string> out;
    if (!(*p)->split(s, &r).is_ok()) return std::vector<std::string>{"error"};
    for (const auto& x : r) out.push_back(s.substr(x.begin, x.end - x.begin));
    return out;
  };
  CHECK(split("it's I'LL 12 3\xC2\xBD") ==
        (std::vector<std::string>{"it", "'s", " I", "'LL", " ", "1", "2", " ", "3", "\xC2\xBD"}));
  const Rules rules;
  std::mt19937 rng(8);
  for (int iter = 0; iter < 60000; ++iter) {
    const std::string s = random_text(&rng);
    if (split(s) != RefEncoder::split(s, rules)) {
      ts::test::report_failure(__FILE__, __LINE__, "split differs on \"" + s + "\"");
      break;
    }
  }
  // Every code point in four settings, the pin included.
  long letters = 0, numbers = 0, bad = 0;
  for (uint32_t c = 0; c <= 0x10FFFF; ++c) {
    if (c >= 0xD800 && c <= 0xDFFF) continue;
    const std::string x = u({c});
    for (const std::string& s : {" " + x + "a", "x" + x + x + "y", "'" + x + "a", " " + x + "\n"})
      bad += split(s) != RefEncoder::split(s, rules);
    letters += RefEncoder::letter(c, rules);
    numbers += RefEncoder::number(c, rules);
  }
  CHECK_EQ(bad, 0L);
  CHECK_EQ(letters, 141028L);
  CHECK_EQ(numbers, 1911L);
}

TEST(qwen3_split_long_runs) {
  auto p = Pretokenizer::create(SplitKind::kQwen3);
  REQUIRE_OK(p);
  for (const std::string unit : {"a", " ", "!", "\n", "7", "\xE4\xBD\xA0", " \n", "\n ", "'", "'s", " '", "\xCC\x81", "\xC2\xA0", "\r\n\t", "\xFF"})
    for (const std::string tail : {"", "x", "\n"}) {
      std::string s;
      while (s.size() < (1u << 20)) s += unit;
      s += tail;
      std::vector<PieceRange> r;
      ts::Timer t;
      REQUIRE_OK((*p)->split(s, &r));
      CHECK_LT(t.elapsed_s(), 2.0 * kSlow);
      uint32_t pos = 0;
      for (const auto& x : r) {
        CHECK_EQ(x.begin, pos);
        pos = x.end;
      }
      CHECK_EQ(pos, static_cast<uint32_t>(s.size()));
    }
}

// ---- loader ------------------------------------------------------------------------------------

TEST(qwen3_synthetic_rules) {
  auto r = Tokenizer::load_json(File().text());
  REQUIRE_OK(r);
  const Tokenizer& t = **r;
  CHECK_EQ(t.vocab_size(), 260u);
  CHECK_IDS(t.encode("ab"), (Ids{256}));
  CHECK_IDS(t.encode("xyz"), (Ids{'x', 'y', 'z'}));  // in the vocabulary, but the merges do not build it
  CHECK_IDS(t.encode("a<|end|>b<think>"), (Ids{'a', 258, 'b', 259}));
  CHECK_IDS(t.encode("e\xCC\x81"), (Ids{0xC3, 0xA9}));
  // Added against special.
  CHECK(t.is_added(258) && t.is_special(258));
  CHECK(t.is_added(259) && !t.is_special(259));
  CHECK(!t.is_added(256) && !t.is_added(-1) && !t.is_added(260));
  CHECK(t.special_token_id("<think>") == std::optional<TokenId>(259));
  DecodeOptions skip;
  skip.skip_special = true;
  const Ids ids = {'a', 258, 259, 'b'};
  CHECK_EQ(t.decode(ids, skip), "a<think>b");
  StreamingDecoder d(t, skip);
  std::string streamed;
  for (TokenId id : ids) streamed += d.push(id);
  CHECK_EQ(streamed + d.flush(), "a<think>b");
  // Added tokens are matched before NFC: the mark after one cannot change its '>'.
  CHECK_IDS(t.encode("<think>\xCC\xB8"), (Ids{259, 0xCC, 0xB8}));
  // No added token without permission.
  for (TokenId id : t.encode("<|end|><think>", EncodeOptions{false})) CHECK(!t.is_added(id));
}

TEST(qwen3_synthetic_parts) {
  auto r = Tokenizer::load_json(File().text());
  REQUIRE_OK(r);
  const Tokenizer& t = **r;
  const auto parts = [&](std::vector<TextPart> p) { return t.encode_parts(p); };
  CHECK_IDS(parts({}), Ids{});
  CHECK_IDS(parts({{"", true}, {"", false}}), Ids{});
  CHECK_IDS(parts({{"a", true}, {"b", false}}), (Ids{256}));  // merged across the border
  CHECK_IDS(parts({{"e", false}, {"\xCC\x81", true}}), (Ids{0xC3, 0xA9}));
  CHECK_IDS(parts({{"a<|end|>", true}, {"b", false}, {"<think>a", true}, {"b", true}}), (Ids{'a', 258, 'b', 259, 256}));
  CHECK_IDS(parts({{"<|end|>", false}}), t.encode("<|end|>", EncodeOptions{false}));
  // Never across a border, not even between two trusted parts or around an empty one.
  for (bool m : {false, true})
    for (size_t cut = 1; cut < 7; ++cut) {
      const std::string s = "<|end|>";
      for (TokenId id : parts({{std::string_view(s).substr(0, cut), true}, {"", m}, {std::string_view(s).substr(cut), m}}))
        CHECK(!t.is_added(id));
    }
  // A prompt made of template text and content: the content's tokens stay text.
  const Ids p = parts({{"<|end|>", true}, {"x<|end|><think>", false}, {"<|end|>", true}});
  CHECK_EQ(std::count_if(p.begin(), p.end(), [&](TokenId id) { return t.is_added(id); }), 2);
  CHECK_EQ(t.decode(p), "<|end|>x<|end|><think><|end|>");
}

TEST(qwen3_loader_refuses) {
  const auto kNo = ts::StatusCode::kUnimplemented;
  const auto kBad = ts::StatusCode::kInvalidArgument;
  CHECK(load_code(File()) == ts::StatusCode::kOk);
  File f;
  // The pattern and the normalizer must belong together.
  f = File(); f.normalizer = "null"; CHECK(load_code(f) == kNo);
  f = File(); f.pattern = kSpecSplitPattern; CHECK(load_code(f) == kNo);
  f.normalizer = "null"; CHECK(load_code(f) == ts::StatusCode::kOk);  // Inkling's pair
  f = File(); f.normalizer = "{\"type\":\"NFKC\"}"; CHECK(load_code(f) == kNo);
  f = File(); f.normalizer = "{\"type\":\"Sequence\",\"normalizers\":[]}"; CHECK(load_code(f) == kNo);
  f = File(); f.normalizer = "{\"type\":\"NFC\",\"x\":1}"; CHECK(load_code(f) == kNo);
  f = File(); f.normalizer = "\"NFC\""; CHECK(load_code(f) == kNo);
  f = File(); f.pattern += " "; CHECK(load_code(f) == kNo);
  f = File(); f.bytelevel = "\"add_prefix_space\":true,\"use_regex\":false"; CHECK(load_code(f) == kNo);
  f = File(); f.bytelevel = "\"use_regex\":true"; CHECK(load_code(f) == kNo);
  f = File(); f.ignore_merges = "true"; CHECK(load_code(f) == kNo);
  f = File(); f.top = "\"post_processor\":{\"type\":\"TemplateProcessing\"},"; CHECK(load_code(f) == kNo);
  f = File(); f.top = "\"truncation\":{},"; CHECK(load_code(f) == ts::StatusCode::kOk);
  f = File(); f.top = "\"padding\":{},"; CHECK(load_code(f) == kNo);
  f = File(); f.added += ",{\"id\":260,\"content\":\"<x>\",\"normalized\":true}"; CHECK(load_code(f) == kNo);
  f = File(); f.added += ",{\"id\":260,\"content\":\"<x>\",\"lstrip\":true}"; CHECK(load_code(f) == kNo);
  // An id or a text used twice, sparse or huge ids, oversized tokens, broken text.
  f = File(); f.vocab = ",\"abab\":256"; CHECK(load_code(f) == kBad);
  f = File(); f.vocab = ",\"abab\":16000000"; CHECK(load_code(f) == kBad);
  f = File(); f.vocab = ",\"abab\":99999999999999999999999"; CHECK(load_code(f) == kBad);
  f = File(); f.vocab = ",\"abab\":-1"; CHECK(load_code(f) == kBad);
  f = File(); f.vocab = ",\"abab\":1.5"; CHECK(load_code(f) == kBad);
  f = File(); f.vocab = ",\"\":260"; CHECK(load_code(f) == kBad);
  f = File(); f.vocab = ",\"" + std::string(5000, 'a') + "\":260"; CHECK(load_code(f) == kBad);
  f = File(); f.vocab = ",\"a b\":260"; CHECK(load_code(f) == kBad);
  f = File(); f.merges = ",[\"a\",\"nope\"]"; CHECK(load_code(f) == kBad);
  f = File(); f.merges = ",[\"b\",\"a\"]"; CHECK(load_code(f) == kBad);  // the product is not a token
  f = File(); f.merges = ",[\"a\"]"; CHECK(load_code(f) == kBad);
  f = File(); f.added += ",{\"id\":97,\"content\":\"<x>\"}"; CHECK(load_code(f) == kBad);
  f = File(); f.added += ",{\"id\":260,\"content\":\"<think>\"}"; CHECK(load_code(f) == kBad);
  f = File(); f.added += ",{\"id\":259,\"content\":\"<x>\"}"; CHECK(load_code(f) == kBad);
  f = File(); f.added += ",{\"id\":2000000,\"content\":\"<x>\"}"; CHECK(load_code(f) == kBad);
  f = File(); f.added += ",{\"id\":260,\"content\":\"\"}"; CHECK(load_code(f) == kBad);
  f = File(); f.added += ",{\"id\":260,\"content\":\"\xFF\"}"; CHECK(load_code(f) == kBad);
  f = File(); f.added += ",{\"id\":260,\"content\":\"<x>\",\"special\":\"no\"}"; CHECK(load_code(f) == kBad);
  f = File(); f.added += ",{\"id\":260,\"content\":\"" + std::string(300, 'x') + "\"}"; CHECK(load_code(f) == kBad);
  f = File();
  for (int i = 0; i < 1100; ++i) f.added += ",{\"id\":" + std::to_string(300 + i) + ",\"content\":\"<" + std::to_string(i) + ">\"}";
  CHECK(load_code(f) == kBad);
  f = File(); f.top = "\"x\":" + std::string(100, '[') + std::string(100, ']') + ","; CHECK(load_code(f) == kBad);
  std::string many = "\"x\":[0";
  for (int i = 0; i < (5 << 20); ++i) many += ",0";
  f = File(); f.top = many + "],"; CHECK(load_code(f) == kBad);
  CHECK(!Tokenizer::load_json(std::string((64u << 20) + 1, ' ')).is_ok());
  // Every truncation and many single-byte changes: an error or a tokenizer, never a crash.
  const std::string good = File().text();
  for (size_t n = 0; n < good.size(); n += 1 + n / 512) CHECK(!Tokenizer::load_json(good.substr(0, n)).is_ok());
  std::mt19937 rng(6);
  for (int i = 0; i < 2000; ++i) {
    std::string s = good;
    s[rng() % s.size()] = static_cast<char>(rng());
    auto r = Tokenizer::load_json(s);
    if (r.is_ok()) (void)(*r)->encode("ab<|end|>xyz e\xCC\x81 12");
  }
}

// ---- the real tokenizer ------------------------------------------------------------------------

TEST(qwen3_model_basics) {
  REQUIRE_QWEN(t);
  CHECK_EQ(t->vocab_size(), 151669u);
  CHECK_EQ(t->token_bytes(0), "!");
  CHECK_EQ(t->token_bytes(188), std::string(1, '\0'));
  CHECK_EQ(t->token_bytes(198), "\n");
  CHECK_EQ(t->token_bytes(187), "\xFF");
  CHECK_EQ(t->token_bytes(151669), "");
  const char* names[26] = {"<|endoftext|>",     "<|im_start|>",       "<|im_end|>",     "<|object_ref_start|>", "<|object_ref_end|>",
                           "<|box_start|>",     "<|box_end|>",        "<|quad_start|>", "<|quad_end|>",         "<|vision_start|>",
                           "<|vision_end|>",    "<|vision_pad|>",     "<|image_pad|>",  "<|video_pad|>",        "<tool_call>",
                           "</tool_call>",      "<|fim_prefix|>",     "<|fim_middle|>", "<|fim_suffix|>",       "<|fim_pad|>",
                           "<|repo_name|>",     "<|file_sep|>",       "<tool_response>", "</tool_response>",    "<think>",
                           "</think>"};
  DecodeOptions skip;
  skip.skip_special = true;
  for (TokenId k = 0; k < 26; ++k) {
    const TokenId id = 151643 + k;
    CHECK_EQ(t->token_bytes(id), names[k]);
    CHECK(t->special_token_id(names[k]) == std::optional<TokenId>(id));
    CHECK(t->is_added(id));
    CHECK_EQ(t->is_special(id), k < 14);
    CHECK_IDS(t->encode(names[k]), (Ids{id}));
    CHECK_EQ(t->decode(Ids{id}, skip), k < 14 ? "" : names[k]);
    // in user content it is text, alone, in words, next to each other, and in every half.
    for (const std::string& s : {std::string(names[k]), "a" + std::string(names[k]) + "b", std::string(names[k]) + names[(k + 1) % 26]}) {
      const Ids ids = t->encode(s, EncodeOptions{false});
      for (TokenId x : ids) CHECK_LT(x, 151643);
      CHECK_EQ(t->decode(ids), s);
      const std::vector<TextPart> parts = {{"<|im_start|>user\n", true}, {s, false}, {"<|im_end|>\n", true}};
      const Ids p = t->encode_parts(parts);
      CHECK_EQ(std::count_if(p.begin(), p.end(), [&](TokenId x) { return x >= 151643; }), 2);
      CHECK_EQ(t->decode(p), "<|im_start|>user\n" + s + "<|im_end|>\n");
    }
    const std::string name = names[k];
    for (size_t cut = 1; cut < name.size(); ++cut) {
      const std::vector<TextPart> parts = {{std::string_view(name).substr(0, cut), true}, {std::string_view(name).substr(cut), false}};
      for (TokenId x : t->encode_parts(parts)) CHECK_LT(x, 151643);
    }
  }
  for (TokenId id = 0; id < 151643; ++id) CHECK(!t->is_added(id) && !t->token_bytes(id).empty());
}

TEST(qwen3_model_bytes_equal_path) {
  REQUIRE_QWEN(t);
  std::string bytes = read_text_file(qwen_dir() + "/tokenizer.json");
  auto r = Tokenizer::load_json(bytes);
  REQUIRE_OK(r);
  std::fill(bytes.begin(), bytes.end(), 'x');  // the bytes are not kept
  CHECK_EQ((*r)->vocab_size(), t->vocab_size());
  for (TokenId id = 0; id < 151700; ++id) {
    if ((*r)->token_bytes(id) != t->token_bytes(id) || (*r)->is_special(id) != t->is_special(id)) {
      ts::test::report_failure(__FILE__, __LINE__, "id " + std::to_string(id));
      break;
    }
  }
  std::mt19937 rng(12);
  for (int i = 0; i < 2000; ++i) {
    const std::string s = random_text(&rng);
    CHECK_IDS((*r)->encode(s), t->encode(s));
  }
}

TEST(qwen3_golden_tokenizer_cases) {
  REQUIRE_QWEN(t);
  if (golden_dir().empty()) SKIP("set TWOSTROKE_QWEN3_8B_GOLDEN_DIR to the reference outputs");
  std::vector<Ids> want;
  REQUIRE(golden("tokenizer", &want));
  auto cases = tj::parse(read_text_file(golden_dir() + "/tokenizer.cases.json"));
  REQUIRE_OK(cases);
  REQUIRE(cases->array.size() == 60 && want.size() == 60);
  int equal = 0;
  const Rules rules;
  for (size_t i = 0; i < 60; ++i) {
    const std::string text = cases->array[i].find("text")->str;
    const Ids got = t->encode(text);
    equal += got == want[i];
    if (got != want[i])
      ts::test::report_failure(__FILE__, __LINE__, "case " + std::to_string(i) + ": " + ids_text(got) + " vs " + ids_text(want[i]));
    CHECK_EQ(t->decode(want[i]), nfc(text));
    CHECK_IDS(ref().encode(text, rules), want[i]);
  }
  std::printf("    %d of 60 cases equal\n", equal);
}

// The second reference set (TWOSTROKE_QWEN3_8B_GOLDEN2_DIR): 48 texts and 30 decodings.
TEST(qwen3_golden2) {
  REQUIRE_QWEN(t);
  const char* e = std::getenv("TWOSTROKE_QWEN3_8B_GOLDEN2_DIR");
  const std::string dir = e ? e : "";
  if (dir.empty()) SKIP("set TWOSTROKE_QWEN3_8B_GOLDEN2_DIR to the second reference set");
  std::vector<Ids> want;
  REQUIRE(golden("tokenizer2", &want, dir));
  auto cases = tj::parse(read_text_file(dir + "/tokenizer2.cases.json"));
  auto decodes = tj::parse(read_text_file(dir + "/decode2.json"));
  REQUIRE_OK(cases);
  REQUIRE_OK(decodes);
  REQUIRE(cases->array.size() == 48 && want.size() == 48 && decodes->array.size() == 30);
  int equal = 0, texts = 0;
  for (size_t i = 0; i < 48; ++i) {
    const tj::Value* text = cases->array[i].find("text");
    texts += text != nullptr;
    const std::string s = text ? text->str : t->decode(want[i]);  // two cases are chats, as ids only
    equal += t->encode(s) == want[i];
    CHECK_IDS(t->encode(s), want[i]);
    CHECK_IDS(ref().encode(s, Rules()), want[i]);
  }
  CHECK_EQ(texts, 46);
  int decoded = 0;
  for (const tj::Value& c : decodes->array) {
    const Ids ids = int_array(*c.find("ids"));
    for (bool skip : {false, true}) {
      DecodeOptions o;
      o.skip_special = skip;
      const std::string expect = c.find(skip ? "text_skip_special" : "text")->str;
      StreamingDecoder d(*t, o);
      std::string streamed;
      for (TokenId id : ids) streamed += d.push(id);
      streamed += d.flush();
      CHECK_EQ(streamed, expect);
      CHECK_EQ(t->decode(ids, o), expect);
      decoded += t->decode(ids, o) == expect;
    }
  }
  std::printf("    %d of 48 encode, %d of 60 decode results equal\n", equal, decoded);
}

// The chat cases come as ids only. Their decoded text, encoded again, must give them back; also
// when it is cut into parts anywhere outside an added token.
TEST(qwen3_golden_chat_texts) {
  REQUIRE_QWEN(t);
  if (golden_dir().empty()) SKIP("set TWOSTROKE_QWEN3_8B_GOLDEN_DIR to the reference outputs");
  std::vector<Ids> want;
  REQUIRE(golden("chat", &want));
  CHECK_EQ(want.size(), 15u);
  int equal = 0;
  std::mt19937 rng(31);
  for (size_t i = 0; i < want.size(); ++i) {
    const std::string text = t->decode(want[i]);
    equal += t->encode(text) == want[i];
    CHECK_IDS(t->encode(text), want[i]);
    CHECK_IDS(ref().encode(text, Rules()), want[i]);
    for (int iter = 0; iter < 50; ++iter) {
      std::vector<std::string> owned;
      std::string current;
      for (TokenId id : want[i]) {
        if (t->is_added(id)) {
          if (rng() % 2) {
            owned.push_back(current);
            current.clear();
          }
          current += t->token_bytes(id);
          if (rng() % 2) {
            owned.push_back(current);
            current.clear();
          }
        } else {
          for (char ch : t->token_bytes(id)) {  // cut inside words and characters too
            if (rng() % 8 == 0) {
              owned.push_back(current);
              current.clear();
            }
            current += ch;
          }
        }
      }
      owned.push_back(current);
      std::vector<TextPart> parts;
      // A part without added tokens may be untrusted without any change.
      for (const std::string& s : owned) {
        bool has = false;
        for (TokenId id : t->encode(s)) has |= t->is_added(id);
        parts.push_back({s, has || rng() % 2 == 0});
      }
      CHECK_IDS(t->encode_parts(parts), want[i]);
    }
  }
  std::printf("    %d of %zu chat texts equal\n", equal, want.size());
}

// The [vector] rows that no golden case contains.
TEST(qwen3_model_spec_vectors) {
  REQUIRE_QWEN(t);
  CHECK_IDS(t->encode("12345"), (Ids{16, 17, 18, 19, 20}));
  CHECK_IDS(t->encode("it's I'LL"), (Ids{275, 594, 358, 6, 4086}));
  CHECK_IDS(t->encode("e\xCC\x81"), (Ids{963}));
  CHECK_IDS(t->encode("\xC3\xA9"), (Ids{963}));
  CHECK_IDS(t->encode("  x\n\n  y"), (Ids{220, 856, 271, 220, 379}));
  CHECK_IDS(t->encode("\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E"), (Ids{101059, 102819}));
  CHECK_IDS(t->encode("a\xE2\x80\x8B" "b"), (Ids{64, 15692, 65}));
  CHECK_IDS(t->encode("<|im_start|>user\n\nHi<|im_end|>"), (Ids{151644, 872, 271, 13048, 151645}));
  CHECK_IDS(t->encode("<|im_start|>user\nHello /no_think<|im_end|>\n<|im_start|>assistant\n"),
            (Ids{151644, 872, 198, 9707, 608, 2152, 5854, 766, 151645, 198, 151644, 77091, 198}));
  CHECK_IDS(t->encode("<|im_start|>assistant\n<think>\nok\n</think>\n\nHello!<|im_end|>\n"),
            (Ids{151644, 77091, 198, 151667, 198, 562, 198, 151668, 271, 9707, 0, 151645, 198}));
}

// every vocabulary string that is one piece and in form C is built by the merges from its own
// bytes, so merge order and whole-piece lookup agree on all of them. The others are in the
// vocabulary but no text can give them: NFC changes their characters first.
TEST(qwen3_model_merge_reachability) {
  REQUIRE_QWEN(t);
  const Rules rules;
  int same = 0, unreachable = 0;
  for (TokenId id = 0; id < 151643; ++id) {
    const std::string s(t->token_bytes(id));
    if (!is_valid_utf8(s) || RefEncoder::split(s, rules).size() != 1) continue;
    if (nfc(s) != s) {
      ++unreachable;
      continue;
    }
    ++same;
    CHECK_IDS(t->encode(s, EncodeOptions{false}), (Ids{id}));
  }
  std::printf("    %d one-piece strings give their own id; %d are not in form C\n", same, unreachable);
}

TEST(qwen3_model_differential) {
  REQUIRE_QWEN(t);
  std::mt19937 rng(41);
  Rules on, off;
  off.match_added = false;
  int compared = 0;
  for (int iter = 0; iter < 40000; ++iter) {
    std::string s;
    if (iter % 2) {
      s = random_text(&rng);
    } else {
      for (int k = 1 + static_cast<int>(rng() % 4); k > 0; --k) s += t->token_bytes(static_cast<TokenId>(rng() % 151643));
      s = utf8_lossy(s);
      if (RefEncoder::normalize(s, on) != nfc(s)) continue;  // not expected
    }
    const Ids a = t->encode(s), b = t->encode(s, EncodeOptions{false});
    if (a != ref().encode(s, on) || b != ref().encode(s, off)) {
      ts::test::report_failure(__FILE__, __LINE__, "differs on \"" + s + "\"");
      break;
    }
    ++compared;
    const std::vector<TextPart> one = {{s, true}}, two = {{std::string_view(s).substr(0, s.size() / 2), false},
                                                        {std::string_view(s).substr(s.size() / 2), false}};
    CHECK_IDS(t->encode_parts(one), a);
    CHECK_IDS(t->encode_parts(two), b);
    CHECK_EQ(t->decode(b), nfc(s));
    for (TokenId id : b) CHECK_LT(id, 151643);
    StreamingDecoder d(*t);
    std::string streamed;
    for (TokenId id : a) streamed += d.push(id);
    CHECK_EQ(streamed + d.flush(), t->decode(a));
  }
  CHECK_GT(compared, 39000);
  // Long pieces (the heap path).
  const char* alphabet[] = {"a", "e", "r", "t", "s", "n", "\xE4\xBD\xA0", "\xE5\xA5\xBD", "\xC3\xA9", "q", "z"};
  for (int iter = 0; iter < 60; ++iter) {
    std::string s;
    for (int n = 100 + static_cast<int>(rng() % 900); n > 0; --n) s += alphabet[rng() % 11];
    CHECK_IDS(t->encode(s), ref().encode(s, on));
  }
}

TEST(qwen3_model_adverse_input_time) {
  REQUIRE_QWEN(t);
  for (const std::string unit :
       {"a", " ", "!", "\n", "7", "<", "<|im_", "<think", "<think>", "\xCC\x81\xCC\xA3", "\xF0\x96\xB5\xA7", "\xE4\xBD\xA0", " '", "ab "}) {
    std::string s;
    while (s.size() < (1u << 20)) s += unit;
    ts::Timer timer;
    const Ids a = t->encode(s);
    CHECK_LT(timer.elapsed_s(), 3.0 * kSlow);
    CHECK_EQ(t->decode(a), nfc(s));
  }
}

TEST(qwen3_model_concurrent_encode) {
  REQUIRE_QWEN(t);
  std::mt19937 rng(3);
  std::vector<std::string> texts;
  std::vector<Ids> expect;
  for (int i = 0; i < 400; ++i) texts.push_back(random_text(&rng) + random_text(&rng));
  for (const auto& s : texts) expect.push_back(t->encode(s));
  std::vector<int> failures(8, 0);
  std::vector<std::thread> threads;
  for (size_t th = 0; th < 8; ++th)
    threads.emplace_back([&, th] {
      for (size_t i = 0; i < 4 * texts.size(); ++i) failures[th] += t->encode(texts[(i + th) % texts.size()]) != expect[(i + th) % texts.size()];
    });
  for (auto& x : threads) x.join();
  for (int f : failures) CHECK_EQ(f, 0);
}

// Speed against Inkling's tokenizer on the same text; reported here, gated in a release build.
TEST(qwen3_model_throughput) {
  REQUIRE_QWEN(t);
  const Tokenizer* inkling = model_tokenizer();
  std::string text;
  for (const char* f : {"/docs/SERVING.md", "/docs/QUICKSTART.md", "/docs/BENCHMARKS.md", "/README.md", "/CHANGELOG.md"})
    text += read_text_file(std::string(TWOSTROKE_SOURCE_DIR) + f);
  REQUIRE(!text.empty());
  double q = 1e9, i = 1e9;
  for (int k = 0; k < 5; ++k) {
    ts::Timer a;
    (void)t->encode(text);
    q = std::min(q, a.elapsed_s());
    if (!inkling) continue;
    ts::Timer b;
    (void)inkling->encode(text);
    i = std::min(i, b.elapsed_s());
  }
  std::printf("    %.1f MB/s (Inkling on the same text: %.1f)\n", text.size() / q / 1e6, inkling ? text.size() / i / 1e6 : 0.0);
  if (inkling && kSlow == 1.0) CHECK_LT(q, 1.1 * i);
}
