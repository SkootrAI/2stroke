// UTF-8 lossy decoding and the streaming decoder.
#include <random>

#include "core/test.h"
#include "text/utf8.h"
#include "text_test_util.h"

using ts::text::decode_utf8_lossy;
using ts::text::utf8_lossy;

namespace {

const std::string kFFFD = "\xEF\xBF\xBD";

std::string rep(int n) {
  std::string s;
  for (int i = 0; i < n; ++i) s += kFFFD;
  return s;
}

}  // namespace

// Every byte case of the lossy decoding rules.
TEST(utf8_spec_lossy_cases) {
  CHECK_EQ(utf8_lossy("\xE4\xBD"), rep(1));
  CHECK_EQ(utf8_lossy("\xF0\x9F\x98"), rep(1));
  CHECK_EQ(utf8_lossy("\x80"), rep(1));
  CHECK_EQ(utf8_lossy("\x80\x80"), rep(2));
  CHECK_EQ(utf8_lossy("\xE4\x41"), rep(1) + "A");
  CHECK_EQ(utf8_lossy("\xC0\xAF"), rep(2));
  CHECK_EQ(utf8_lossy("\xED\xA0\x80"), rep(3));
  CHECK_EQ(utf8_lossy("\xFF"), rep(1));
  CHECK_EQ(utf8_lossy("\xF4\x90\x80\x80"), rep(4));
  CHECK_EQ(utf8_lossy("a\xE4\xBD\xA0z"), "a\xE4\xBD\xA0z");  // 你
  CHECK_EQ(utf8_lossy(""), "");
}

TEST(utf8_incremental_holds_valid_prefix_only) {
  std::string out;
  CHECK_EQ(decode_utf8_lossy("ab\xF0\x9F", false, &out), 2u);  // F0 9F is a valid prefix
  CHECK_EQ(out, "ab");
  out.clear();
  CHECK_EQ(decode_utf8_lossy("\xF0\x8F", false, &out), 2u);  // F0 8F can never be valid
  CHECK_EQ(out, rep(2));
  out.clear();
  CHECK_EQ(decode_utf8_lossy("\xED\xA0", false, &out), 2u);  // ED A0 = surrogate: certain
  CHECK_EQ(out, rep(2));
  out.clear();
  CHECK_EQ(decode_utf8_lossy("x\xE0", false, &out), 1u);
  CHECK_EQ(out, "x");
}

TEST(utf8_valid_and_append) {
  CHECK(ts::text::is_valid_utf8("h\xC3\xA9llo \xF0\x9F\x98\x80"));
  CHECK(!ts::text::is_valid_utf8("\xC3"));
  CHECK(!ts::text::is_valid_utf8("\xED\xA0\x80"));
  CHECK(!ts::text::is_valid_utf8("\xC0\xAF"));
  std::string s;
  ts::text::append_utf8(0x1F600, &s);
  ts::text::append_utf8(0xE9, &s);
  ts::text::append_utf8(0xD800, &s);
  CHECK_EQ(s, "\xF0\x9F\x98\x80\xC3\xA9" + kFFFD);
}

// Random bytes: the incremental decode, fed in random chunks, gives the same text as the full
// decode (the 4.1 invariant), and the output is always valid UTF-8.
TEST(utf8_incremental_equals_full_random) {
  std::mt19937 rng(1234);
  for (int iter = 0; iter < 3000; ++iter) {
    std::string bytes;
    const int n = static_cast<int>(rng() % 40);
    for (int i = 0; i < n; ++i) {
      // Bias toward bytes that form and break sequences.
      static const uint8_t kPool[] = {'a', 0x80, 0xBF, 0x9F, 0xA0, 0x8F, 0x90, 0xC2, 0xDF, 0xE0,
                                      0xE4, 0xED, 0xEF, 0xF0, 0xF4, 0xF5, 0xFF, 0xC0, 0xBD};
      bytes.push_back(static_cast<char>(rng() % 3 == 0 ? rng() % 256 : kPool[rng() % sizeof(kPool)]));
    }
    const std::string full = utf8_lossy(bytes);
    CHECK(ts::text::is_valid_utf8(full));
    std::string pending, streamed;
    size_t i = 0;
    while (i < bytes.size()) {
      const size_t take = 1 + rng() % 4;
      pending += bytes.substr(i, take);
      i += take;
      const size_t used = decode_utf8_lossy(pending, false, &streamed);
      CHECK_LE(pending.size() - used, 3u);
      pending.erase(0, used);
    }
    decode_utf8_lossy(pending, true, &streamed);
    CHECK_EQ(streamed, full);
  }
}

TEST(streaming_decoder_byte_tokenizer) {
  ts::text::testing::ByteTokenizer tok;
  ts::text::StreamingDecoder dec(tok);
  // U+1F600 split into single bytes: nothing until the last byte.
  CHECK_EQ(dec.push(0xF0), "");
  CHECK_EQ(dec.push(0x9F), "");
  CHECK_EQ(dec.pending_bytes(), 2u);
  CHECK_EQ(dec.push(0x98), "");
  CHECK_EQ(dec.push(0x80), "\xF0\x9F\x98\x80");
  CHECK_EQ(dec.pending_bytes(), 0u);
  // A special token interrupts: E4, <|end_message|>, BD, A0 -> FFFD, literal, FFFD, FFFD.
  std::string all;
  all += dec.push(0xE4);
  all += dec.push(200010);
  all += dec.push(0xBD);
  all += dec.push(0xA0);
  all += dec.flush();
  CHECK_EQ(all, kFFFD + "<|end_message|>" + kFFFD + kFFFD);
  // Skipped specials still interrupt.
  ts::text::DecodeOptions skip;
  skip.skip_special = true;
  ts::text::StreamingDecoder dec2(tok, skip);
  std::string s = dec2.push(0xE4) + dec2.push(200010) + dec2.push(0xBD) + dec2.push(0xA0) + dec2.flush();
  CHECK_EQ(s, kFFFD + kFFFD + kFFFD);
  // Unknown ids produce nothing.
  CHECK_EQ(dec2.push(250000), "");
  CHECK_EQ(dec2.push(-1), "");
}
