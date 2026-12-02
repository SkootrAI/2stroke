// Tokenizer: BPE rules on a small synthetic tokenizer.json, and the real Inkling 2 Mini tokenizer
// against the reference examples and the tokenizer vector file.
#include <algorithm>
#include <random>
#include <thread>
#include <unordered_map>

#include "core/test.h"
#include "core/timer.h"
#include "text/pretokenizer.h"
#include "text/utf8.h"
#include "text_test_util.h"

using ts::text::DecodeOptions;
using ts::text::EncodeOptions;
using ts::text::TokenId;
using ts::text::Tokenizer;
using namespace ts::text::testing;
namespace tj = ts::text::tjson;

#define CHECK_IDS(actual, expected)                                                                     \
  do {                                                                                                  \
    const std::vector<TokenId> ts_a_ = (actual);                                                        \
    const std::vector<TokenId> ts_e_ = (expected);                                                      \
    if (ts_a_ != ts_e_)                                                                                 \
      ::ts::test::report_failure(__FILE__, __LINE__, "ids " + ids_text(ts_a_) + " vs " + ids_text(ts_e_)); \
  } while (0)

namespace {

// GPT-2 byte -> symbol, as a UTF-8 string (independent re-implementation for the test).
std::string byte_symbol(int b) {
  int cp = b;
  if (!((b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE)) {
    int n = 0;
    for (int x = 0; x < b; ++x)
      if (!((x >= 0x21 && x <= 0x7E) || (x >= 0xA1 && x <= 0xAC) || x >= 0xAE)) ++n;
    cp = 256 + n;
  }
  std::string s;
  ts::text::append_utf8(static_cast<uint32_t>(cp), &s);
  return s;
}

std::string symbols(const std::string& bytes) {
  std::string s;
  for (unsigned char c : bytes) s += byte_symbol(c);
  return s;
}

// A tiny tokenizer.json: the 256 bytes (id = byte value), a few merges, one added token.
std::string synthetic_json(bool ignore_merges, const std::string& pattern = ts::text::kSpecSplitPattern) {
  std::string j = "{\"normalizer\":null,\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":[{\"type\":\"Split\","
                  "\"pattern\":{\"Regex\":";
  tj::write_string(pattern, &j);
  j += "},\"behavior\":\"Isolated\",\"invert\":false},{\"type\":\"ByteLevel\",\"add_prefix_space\":false,"
       "\"trim_offsets\":true,\"use_regex\":false}]},";
  j += "\"added_tokens\":[{\"id\":300,\"content\":\"<|end|>\",\"single_word\":false,\"lstrip\":false,"
       "\"rstrip\":false,\"normalized\":false,\"special\":true}],";
  j += "\"model\":{\"type\":\"BPE\",\"dropout\":null,\"byte_fallback\":false,\"ignore_merges\":";
  j += ignore_merges ? "true" : "false";
  j += ",\"vocab\":{";
  for (int b = 0; b < 256; ++b) {
    tj::write_string(byte_symbol(b), &j);
    j += ":" + std::to_string(b) + ",";
  }
  const char* extra[] = {"ab", "bc", "abc", "xyz", "aa", " a"};
  for (int i = 0; i < 6; ++i) {
    tj::write_string(symbols(extra[i]), &j);
    j += ":" + std::to_string(256 + i) + (i < 5 ? "," : "");
  }
  j += "},\"merges\":[";
  // rank 0: b+c, 1: a+b, 2: a+bc, 3: a+a, 4: " "+a ("xyz" has no merge path)
  const char* merges[][2] = {{"b", "c"}, {"a", "b"}, {"a", "bc"}, {"a", "a"}, {" ", "a"}};
  for (int i = 0; i < 5; ++i) {
    j += "[";
    tj::write_string(symbols(merges[i][0]), &j);
    j += ",";
    tj::write_string(symbols(merges[i][1]), &j);
    j += i < 4 ? "]," : "]";
  }
  j += "]}}";
  return j;
}

TokenId b(char c) { return static_cast<uint8_t>(c); }

}  // namespace

TEST(tokenizer_synthetic_bpe_rules) {
  auto r = Tokenizer::load_json(synthetic_json(true));
  REQUIRE_OK(r);
  const Tokenizer& t = **r;
  CHECK_EQ(t.vocab_size(), 301u);
  CHECK_IDS(t.encode("abc"), (std::vector<TokenId>{258}));            // whole piece
  CHECK_IDS(t.encode("abcd"), (std::vector<TokenId>{258, b('d')}));   // b+c (rank 0), then a+bc
  CHECK_IDS(t.encode("xyz"), (std::vector<TokenId>{259}));            // only reachable whole
  CHECK_IDS(t.encode("xyzw"), (std::vector<TokenId>{b('x'), b('y'), b('z'), b('w')}));
  CHECK_IDS(t.encode("aaa"), (std::vector<TokenId>{260, b('a')}));    // leftmost on equal rank
  CHECK_IDS(t.encode("aaaaa"), (std::vector<TokenId>{260, 260, b('a')}));
  // " aaa": a+a (rank 3) beats " "+a (rank 4), so " a" never forms.
  CHECK_IDS(t.encode("x aaa"), (std::vector<TokenId>{b('x'), b(' '), 260, b('a')}));
  CHECK_IDS(t.encode("x a"), (std::vector<TokenId>{b('x'), 261}));
  CHECK_IDS(t.encode("a<|end|>bc"), (std::vector<TokenId>{b('a'), 300, 257}));
  EncodeOptions plain;
  plain.allow_special = false;
  CHECK(t.encode("<|end|>", plain).size() > 1);
  CHECK_EQ(t.decode(t.encode("abcd xyz<|end|>")), "abcd xyz<|end|>");
  // Without ignore_merges, "xyz" cannot be produced.
  auto r2 = Tokenizer::load_json(synthetic_json(false));
  REQUIRE_OK(r2);
  CHECK_IDS((*r2)->encode("xyz"), (std::vector<TokenId>{b('x'), b('y'), b('z')}));
  // Another split pattern is refused.
  auto r3 = Tokenizer::load_json(synthetic_json(true, "\\s+"));
  REQUIRE(!r3.is_ok());
  CHECK(r3.status().code() == ts::StatusCode::kUnimplemented);
  CHECK(!Tokenizer::load_json("{}").is_ok());
  CHECK(!Tokenizer::load_json("not json").is_ok());
}

// A piece longer than the small-path limit (128 bytes) takes the heap path; both must agree.
TEST(tokenizer_synthetic_long_piece) {
  auto r = Tokenizer::load_json(synthetic_json(true));
  REQUIRE_OK(r);
  std::mt19937 rng(7);
  for (int iter = 0; iter < 200; ++iter) {
    std::string w;
    const int n = 1 + static_cast<int>(rng() % 400);
    for (int i = 0; i < n; ++i) w.push_back("abcxyz"[rng() % 6]);
    const auto ids = (*r)->encode(w);
    // Reference: repeated lowest-rank leftmost merge over the 5 synthetic merges.
    std::vector<std::string> parts;
    for (char c : w) parts.emplace_back(1, c);
    const char* merges[][2] = {{"b", "c"}, {"a", "b"}, {"a", "bc"}, {"a", "a"}, {" ", "a"}};
    const std::unordered_map<std::string, TokenId> vocab = {{"ab", 256}, {"bc", 257}, {"abc", 258},
                                                            {"xyz", 259}, {"aa", 260}};
    std::vector<TokenId> expect;
    if (w == "abc" || w == "xyz" || w == "ab" || w == "bc" || w == "aa") {
      expect.push_back(vocab.at(w));
    } else {
      while (true) {
        int best = -1, best_rank = 99;
        for (size_t i = 0; i + 1 < parts.size(); ++i)
          for (int k = 0; k < 5; ++k)
            if (parts[i] == merges[k][0] && parts[i + 1] == merges[k][1] && k < best_rank) {
              best = static_cast<int>(i);
              best_rank = k;
            }
        if (best < 0) break;
        parts[best] += parts[best + 1];
        parts.erase(parts.begin() + best + 1);
      }
      for (const auto& p : parts) expect.push_back(p.size() == 1 ? b(p[0]) : vocab.at(p));
    }
    CHECK_IDS(ids, expect);
  }
}

// ---- the real tokenizer ------------------------------------------------------------------------

TEST(tokenizer_model_basics) {
  REQUIRE_MODEL_TOKENIZER(t);
  CHECK_EQ(t->vocab_size(), 200058u);
  CHECK_EQ(t->token_bytes(0), "!");
  CHECK_EQ(t->token_bytes(188), std::string(1, '\0'));
  CHECK_EQ(t->token_bytes(198), "\n");
  CHECK_EQ(t->token_bytes(220), " ");
  CHECK_EQ(t->token_bytes(187), "\xFF");
  CHECK_EQ(t->token_bytes(200010), "<|end_message|>");
  CHECK_EQ(t->token_bytes(200058), "");
  CHECK_EQ(t->token_bytes(-5), "");
  CHECK(t->special_token_id("<|end_message|>") == std::optional<TokenId>(200010));
  CHECK(t->special_token_id("<|unused|>") == std::optional<TokenId>(199998));
  CHECK(t->special_token_id("<|unused_200054|>") == std::optional<TokenId>(200054));
  CHECK(!t->special_token_id("<|nope|>"));
  int specials = 0;
  for (TokenId id = 0; id < 200058; ++id) specials += t->is_special(id);
  CHECK_EQ(specials, 60);
  CHECK(t->is_special(199998) && t->is_special(200057) && !t->is_special(199997));
}

// "Extra tokenization vectors" and the notes of examples 1-3.
TEST(tokenizer_model_spec_examples) {
  REQUIRE_MODEL_TOKENIZER(t);
  CHECK_IDS(t->encode("Hello world"), (std::vector<TokenId>{32269, 150770}));
  CHECK_IDS(t->encode("kwargs"), (std::vector<TokenId>{87550}));
  CHECK_IDS(t->encode(" kwargs"), (std::vector<TokenId>{194390}));
  CHECK_IDS(t->encode("I'm fine"), (std::vector<TokenId>{40, 6, 76, 151659}));
  CHECK_IDS(t->encode("Thinking"), (std::vector<TokenId>{34182, 279}));
  CHECK_IDS(t->encode(": 0.9"), (std::vector<TokenId>{25, 220, 15, 13, 24}));
  CHECK_IDS(t->encode(" 12345"), (std::vector<TokenId>{220, 70904, 68358}));
  CHECK_IDS(t->encode("What's"), (std::vector<TokenId>{1775, 6, 82}));
  CHECK_IDS(t->encode(""), std::vector<TokenId>{});
  // Special tokens are matched before the split, and only when allowed.
  CHECK_IDS(t->encode("<|end_message|>"), (std::vector<TokenId>{200010}));
  EncodeOptions plain;
  plain.allow_special = false;
  const auto p = t->encode("<|end_message|><|unused_200054|>", plain);
  for (TokenId id : p) CHECK(!t->is_special(id));
  CHECK_EQ(t->decode(p), "<|end_message|><|unused_200054|>");
}

TEST(tokenizer_vectors_encode_decode) {
  REQUIRE_MODEL_TOKENIZER(t);
  const tj::Value* v = vectors();
  if (!v) SKIP("tests/data/tokenizer-vectors.json is missing");
  const tj::Value* list = v->find("vectors");
  REQUIRE(list && list->is_array());
  CHECK_EQ(list->array.size(), 40u);
  int checked = 0;
  for (const tj::Value& c : list->array) {
    const std::string id = c.find("id")->str;
    const std::string text = from_hex(c.find("text_utf8_hex")->str);
    const auto expect = int_array(*c.find("ids"));
    const auto got = t->encode(text);
    if (got != expect)
      ts::test::report_failure(__FILE__, __LINE__, id + ": " + ids_text(got) + " vs " + ids_text(expect));
    CHECK_EQ(t->decode(expect), text);  // decode_roundtrip is true for all 40
    ++checked;
  }
  CHECK_EQ(checked, 40);
}

TEST(tokenizer_vectors_streaming) {
  REQUIRE_MODEL_TOKENIZER(t);
  const tj::Value* v = vectors();
  if (!v) SKIP("tests/data/tokenizer-vectors.json is missing");
  const tj::Value* list = v->find("streaming");
  REQUIRE(list && list->is_array());
  CHECK_EQ(list->array.size(), 8u);
  for (const tj::Value& c : list->array) {
    const std::string name = c.find("source")->str;
    const auto ids = int_array(*c.find("ids"));
    const std::string text = from_hex(c.find("text_utf8_hex")->str);
    CHECK_IDS(t->encode(text), ids);
    const tj::Value* hex = c.find("token_bytes_hex");
    for (size_t i = 0; i < ids.size(); ++i) CHECK_EQ(std::string(t->token_bytes(ids[i])), from_hex(hex->array[i].str));
    const tj::Value* deltas = c.find("expected_deltas");
    REQUIRE(deltas->array.size() == ids.size() + 1);
    ts::text::StreamingDecoder dec(*t);
    std::string all;
    for (size_t i = 0; i <= ids.size(); ++i) {
      const std::string d = i < ids.size() ? dec.push(ids[i]) : dec.flush();
      if (d != deltas->array[i].str)
        ts::test::report_failure(__FILE__, __LINE__, name + " delta " + std::to_string(i) + ": \"" + d + "\" vs \"" +
                                                         deltas->array[i].str + "\"");
      all += d;
    }
    CHECK_EQ(all, t->decode(ids));
    CHECK_EQ(all, text);
  }
}

TEST(tokenizer_vectors_lossy_decode) {
  REQUIRE_MODEL_TOKENIZER(t);
  const tj::Value* v = vectors();
  if (!v) SKIP("tests/data/tokenizer-vectors.json is missing");
  const tj::Value* list = v->find("lossy_decode");
  REQUIRE(list && list->is_array());
  CHECK_EQ(list->array.size(), 11u);
  for (const tj::Value& c : list->array) {
    const std::string name = c.find("case")->str;
    const auto ids = int_array(*c.find("ids"));
    const std::string expect = c.find("decoded")->str;
    const std::string full = t->decode(ids);
    if (full != expect) ts::test::report_failure(__FILE__, __LINE__, name + ": full decode \"" + full + "\"");
    ts::text::StreamingDecoder dec(*t);
    std::string streamed;
    for (TokenId id : ids) streamed += dec.push(id);
    streamed += dec.flush();
    if (streamed != expect) ts::test::report_failure(__FILE__, __LINE__, name + ": streamed \"" + streamed + "\"");
  }
}

// Independent reference encoder: the same split, whole-piece lookup, then a naive rule-(a) BPE
// over the merge list read straight from tokenizer.json.
TEST(tokenizer_model_differential_bpe) {
  REQUIRE_MODEL_TOKENIZER(t);
  auto json = tj::parse(read_text_file(model_dir() + "/tokenizer.json"));
  REQUIRE_OK(json);
  std::unordered_map<std::string, TokenId> by_bytes;
  for (TokenId id = 0; id < 199998; ++id) by_bytes.emplace(std::string(t->token_bytes(id)), id);
  // Inverse byte-symbol table.
  std::unordered_map<std::string, char> sym_to_byte;
  for (int x = 0; x < 256; ++x) sym_to_byte[byte_symbol(x)] = static_cast<char>(x);
  auto to_bytes = [&](const std::string& sym) {
    std::string out;
    for (size_t i = 0; i < sym.size();) {
      const size_t len = (static_cast<unsigned char>(sym[i]) < 0x80) ? 1 : 2;
      out.push_back(sym_to_byte.at(sym.substr(i, len)));
      i += len;
    }
    return out;
  };
  std::unordered_map<uint64_t, uint32_t> rank;
  const tj::Value& merges = *json->find("model")->find("merges");
  for (size_t r = 0; r < merges.array.size(); ++r) {
    const TokenId l = by_bytes.at(to_bytes(merges.array[r].array[0].str));
    const TokenId rr = by_bytes.at(to_bytes(merges.array[r].array[1].str));
    rank.emplace((static_cast<uint64_t>(l) << 32) | static_cast<uint32_t>(rr), static_cast<uint32_t>(r));
  }
  auto pretok = ts::text::Pretokenizer::create();
  REQUIRE_OK(pretok);
  auto reference = [&](const std::string& text) {
    std::vector<ts::text::PieceRange> pieces;
    (void)(*pretok)->split(text, &pieces);
    std::vector<TokenId> out;
    for (const auto& pr : pieces) {
      const std::string piece = text.substr(pr.begin, pr.end - pr.begin);
      const auto whole = by_bytes.find(piece);
      if (whole != by_bytes.end()) {
        out.push_back(whole->second);
        continue;
      }
      std::vector<std::string> parts;
      for (char c : piece) parts.emplace_back(1, c);
      while (true) {
        int best = -1;
        uint32_t best_rank = UINT32_MAX;
        for (size_t i = 0; i + 1 < parts.size(); ++i) {
          const auto it = rank.find((static_cast<uint64_t>(by_bytes.at(parts[i])) << 32) |
                                    static_cast<uint32_t>(by_bytes.at(parts[i + 1])));
          if (it != rank.end() && it->second < best_rank) {
            best_rank = it->second;
            best = static_cast<int>(i);
          }
        }
        if (best < 0) break;
        parts[best] += parts[best + 1];
        parts.erase(parts.begin() + best + 1);
      }
      for (const auto& p : parts) out.push_back(by_bytes.at(p));
    }
    return out;
  };
  std::mt19937 rng(99);
  int compared = 0;
  // Random concatenations of 1-4 vocab tokens (as in the reference check) ...
  for (int iter = 0; iter < 20000; ++iter) {
    std::string s;
    const int k = 1 + static_cast<int>(rng() % 4);
    for (int i = 0; i < k; ++i) s += t->token_bytes(static_cast<TokenId>(rng() % 199998));
    if (!ts::text::is_valid_utf8(s)) continue;
    const auto got = t->encode(s, EncodeOptions{false});
    const auto want = reference(s);
    if (got != want) {
      ts::test::report_failure(__FILE__, __LINE__, "differs on \"" + s + "\": " + ids_text(got) + " vs " + ids_text(want));
      break;
    }
    ++compared;
  }
  // ... and long pieces (heap path): runs of letters, CJK and digits-free punctuation.
  const char* alphabet[] = {"a", "e", "r", "t", "s", "n", "\xE4\xBD\xA0", "\xE5\xA5\xBD", "\xC3\xA9", "q", "z"};
  for (int iter = 0; iter < 200; ++iter) {
    std::string s;
    const int n = 100 + static_cast<int>(rng() % 900);
    for (int i = 0; i < n; ++i) s += alphabet[rng() % 11];
    const auto got = t->encode(s);
    const auto want = reference(s);
    if (got != want) {
      ts::test::report_failure(__FILE__, __LINE__, "long piece differs (" + std::to_string(s.size()) + " bytes)");
      break;
    }
    ++compared;
  }
  std::printf("    compared %d strings with the reference encoder\n", compared);
  CHECK_GT(compared, 10000);
}

// decode(encode(s)) == s for random valid UTF-8 from many scripts, specials matched or not.
TEST(tokenizer_model_random_roundtrip) {
  REQUIRE_MODEL_TOKENIZER(t);
  std::mt19937 rng(2024);
  const uint32_t ranges[][2] = {{0x20, 0x7E},     {0x09, 0x0D},     {0xA0, 0x24F},   {0x370, 0x52F},
                                {0x590, 0x6FF},   {0x900, 0x97F},   {0x1100, 0x11FF}, {0x2000, 0x206F},
                                {0x3000, 0x30FF}, {0x4E00, 0x9FFF}, {0xAC00, 0xD7A3}, {0x1F300, 0x1FAFF},
                                {0x10000, 0x10FFFF}, {0x0, 0x1F}};
  for (int iter = 0; iter < 3000; ++iter) {
    std::string s;
    const int n = static_cast<int>(rng() % 60);
    for (int i = 0; i < n; ++i) {
      const auto& r = ranges[rng() % 14];
      uint32_t c = r[0] + rng() % (r[1] - r[0] + 1);
      if (c >= 0xD800 && c <= 0xDFFF) c = 'x';
      ts::text::append_utf8(c, &s);
      if (rng() % 10 == 0) s += "<|end_message|>";
    }
    const auto ids = t->encode(s);
    const std::string back = t->decode(ids);
    if (back != s) {
      ts::test::report_failure(__FILE__, __LINE__, "round trip failed for \"" + s + "\"");
      break;
    }
    // Streaming decode gives the same text.
    ts::text::StreamingDecoder dec(*t);
    std::string streamed;
    for (TokenId id : ids) streamed += dec.push(id);
    streamed += dec.flush();
    CHECK_EQ(streamed, s);
    EncodeOptions plain;
    plain.allow_special = false;
    CHECK_EQ(t->decode(t->encode(s, plain)), s);
  }
}

// Random ids (any bytes): the streamed deltas are valid UTF-8 and concatenate to decode().
TEST(tokenizer_model_streaming_random_ids) {
  REQUIRE_MODEL_TOKENIZER(t);
  std::mt19937 rng(5);
  for (int iter = 0; iter < 2000; ++iter) {
    std::vector<TokenId> ids;
    const int n = static_cast<int>(rng() % 30);
    for (int i = 0; i < n; ++i) {
      const int kind = static_cast<int>(rng() % 10);
      // Mostly single-byte tokens (ids 0..255 hold the bytes in some order), some specials.
      ids.push_back(kind < 7 ? static_cast<TokenId>(rng() % 256)
                             : kind < 9 ? static_cast<TokenId>(rng() % 199998) : 199998 + static_cast<TokenId>(rng() % 60));
    }
    for (bool skip : {false, true}) {
      DecodeOptions opt;
      opt.skip_special = skip;
      ts::text::StreamingDecoder dec(*t, opt);
      std::string streamed;
      for (TokenId id : ids) {
        const std::string d = dec.push(id);
        CHECK(ts::text::is_valid_utf8(d));
        streamed += d;
      }
      streamed += dec.flush();
      CHECK_EQ(streamed, t->decode(ids, opt));
    }
  }
}

TEST(tokenizer_model_concurrent_encode) {
  REQUIRE_MODEL_TOKENIZER(t);
  std::vector<std::string> texts;
  std::mt19937 rng(3);
  for (int i = 0; i < 64; ++i) {
    std::string s;
    for (int k = 0; k < 200; ++k) s += t->token_bytes(static_cast<TokenId>(rng() % 199998));
    texts.push_back(ts::text::utf8_lossy(s));
  }
  std::vector<std::vector<TokenId>> expect;
  for (const auto& s : texts) expect.push_back(t->encode(s));
  std::vector<int> failures(8, 0);
  std::vector<std::thread> threads;
  for (int th = 0; th < 8; ++th) {
    threads.emplace_back([&, th] {
      for (int rep = 0; rep < 4; ++rep)
        for (size_t i = 0; i < texts.size(); ++i)
          if (t->encode(texts[(i + th) % texts.size()]) != expect[(i + th) % texts.size()]) ++failures[th];
    });
  }
  for (auto& th : threads) th.join();
  for (int f : failures) CHECK_EQ(f, 0);
}

// Throughput on the repository's own docs (English prose and tables); reported, loosely checked
// here (sanitizer builds are slow). tools/2stroke-tok bench gives the release number.
TEST(tokenizer_model_throughput) {
  REQUIRE_MODEL_TOKENIZER(t);
  std::string text;
  for (const char* f : {"/docs/SERVING.md", "/docs/QUICKSTART.md", "/docs/BENCHMARKS.md", "/README.md", "/CHANGELOG.md"})
    text += read_text_file(std::string(TWOSTROKE_SOURCE_DIR) + f);
  REQUIRE(!text.empty());
  ts::Timer timer;
  size_t tokens = 0;
  tokens = t->encode(text).size();
  const double s = timer.elapsed_s();
  std::printf("    %zu bytes -> %zu tokens in %.1f ms: %.1f MB/s\n", text.size(), tokens, s * 1e3, text.size() / s / 1e6);
  CHECK_GT(text.size() / s, 0.5e6);
}
