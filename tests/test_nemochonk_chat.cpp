// Tekken v15 tokenizer and NemoChonk chat format / reply parser tests (self-contained).
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "core/test.h"
#include "text/nemochonk_chat.h"
#include "text/pretokenizer.h"
#include "text/template_json.h"
#include "text/tokenizer.h"

using namespace ts::text;

namespace {

std::string base64_encode(std::string_view in) {
  static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((in.size() + 2) / 3) * 4);
  for (size_t i = 0; i < in.size(); i += 3) {
    const uint32_t b0 = static_cast<uint8_t>(in[i]);
    const uint32_t b1 = (i + 1 < in.size()) ? static_cast<uint8_t>(in[i + 1]) : 0;
    const uint32_t b2 = (i + 2 < in.size()) ? static_cast<uint8_t>(in[i + 2]) : 0;
    const uint32_t v = (b0 << 16) | (b1 << 8) | b2;
    out.push_back(kTab[(v >> 18) & 63]);
    out.push_back(kTab[(v >> 12) & 63]);
    out.push_back((i + 1 < in.size()) ? kTab[(v >> 6) & 63] : '=');
    out.push_back((i + 2 < in.size()) ? kTab[v & 63] : '=');
  }
  return out;
}

std::string make_tekken_test_json(int num_special = 100, int default_vocab_size = -1) {
  std::string j = "{\"config\":{\"pattern\":";
  tjson::write_string(kTekkenSplitPattern, &j);
  j += ",\"default_num_special_tokens\":" + std::to_string(num_special);
  if (default_vocab_size > 0) {
    j += ",\"default_vocab_size\":" + std::to_string(default_vocab_size);
  }
  j += "},\"special_tokens\":[";

  struct Sp {
    int rank;
    const char* str;
    bool is_control;
  };
  const Sp specials[] = {
      {0, "<unk>", true},
      {1, "<s>", true},
      {2, "</s>", true},
      {3, "[INST]", true},
      {4, "[/INST]", true},
      {5, "[AVAILABLE_TOOLS]", true},
      {6, "[/AVAILABLE_TOOLS]", true},
      {7, "[TOOL_RESULTS]", true},
      {8, "[/TOOL_RESULTS]", true},
      {9, "[TOOL_CALLS]", true},
      {10, "[IMG]", true},
      {11, "<pad>", true},
      {12, "[IMG_BREAK]", true},
      {13, "[IMG_END]", true},
      {17, "[SYSTEM_PROMPT]", true},
      {18, "[/SYSTEM_PROMPT]", true},
      {32, "[ARGS]", true},
      {34, "[THINK]", false},
      {35, "[/THINK]", false},
      {36, "[MODEL_SETTINGS]", true},
      {37, "[/MODEL_SETTINGS]", true},
  };
  for (size_t i = 0; i < sizeof(specials) / sizeof(specials[0]); ++i) {
    if (i) j += ",";
    j += "{\"rank\":" + std::to_string(specials[i].rank) + ",\"token_str\":";
    tjson::write_string(specials[i].str, &j);
    j += ",\"is_control\":";
    j += specials[i].is_control ? "true}" : "false}";
  }
  j += "],\"vocab\":[";

  // 256 single-byte tokens at ranks 0..255.
  for (int b = 0; b < 256; ++b) {
    if (b) j += ",";
    const char c = static_cast<char>(b);
    j += "{\"rank\":" + std::to_string(b) + ",\"token_bytes\":\"" + base64_encode(std::string_view(&c, 1)) + "\"}";
  }

  // Multi-byte vocab entries at ranks 256+:
  // 256: "bc", 257: "ab", 258: "abc", 259: "aa", 260: "123", 261: "234", 262: "extra"
  const char* extra[] = {"bc", "ab", "abc", "aa", "123", "234", "extra"};
  for (int i = 0; i < 7; ++i) {
    j += ",{\"rank\":" + std::to_string(256 + i) + ",\"token_bytes\":\"" + base64_encode(extra[i]) + "\"}";
  }
  j += "]}";
  return j;
}

std::unique_ptr<Tokenizer> make_tekken_tokenizer() {
  auto r = Tokenizer::load_json(make_tekken_test_json(100));
  REQUIRE_OK(r);
  return std::move(*r);
}

Message msg(Role role, std::string content) {
  Message m;
  m.role = role;
  m.content = std::move(content);
  return m;
}

}  // namespace

TEST(tekken_tokenizer_bpe_and_specials) {
  auto tok = make_tekken_tokenizer();
  constexpr int kOff = 100;

  CHECK_EQ(tok->vocab_size(), static_cast<size_t>(kOff + 263));
  CHECK(tok->is_special(1));     // <s>
  CHECK(tok->is_added(1));
  CHECK(!tok->is_special(34));   // [THINK] is_control=false
  CHECK(tok->is_added(34));
  CHECK(!tok->is_special(35));   // [/THINK] is_control=false
  CHECK(tok->is_added(35));

  // skip_special=true drops control tokens (<s>, </s>) but keeps [THINK] and [/THINK].
  const std::vector<TokenId> seq = {1, 34, kOff + 'h', kOff + 'i', 35, kOff + '!', 2};
  CHECK_EQ(tok->decode(seq, DecodeOptions{false}), "<s>[THINK]hi[/THINK]!</s>");
  CHECK_EQ(tok->decode(seq, DecodeOptions{true}), "[THINK]hi[/THINK]!");

  // Whole piece lookup: "abc" -> rank 258 -> id 358.
  CHECK(tok->encode("abc") == (std::vector<TokenId>{kOff + 258}));
  // Rank-based BPE on "abcd": b+c (rank 256) < a+b (rank 257), then a+bc -> "abc" (rank 258), then 'd'.
  CHECK(tok->encode("abcd") == (std::vector<TokenId>{kOff + 258, kOff + 'd'}));
  // Leftmost on equal rank: "aaa" -> "aa" (rank 259) + "a".
  CHECK(tok->encode("aaa") == (std::vector<TokenId>{kOff + 259, kOff + 'a'}));
  // Long piece (> 128 bytes) exercises bpe_tekken_large: 130 'a's -> 65 copies of "aa".
  const std::string long_a(130, 'a');
  const std::vector<TokenId> long_ids = tok->encode(long_a);
  CHECK_EQ(long_ids.size(), 65u);
  for (TokenId id : long_ids) CHECK_EQ(id, kOff + 259);

  // Tekken v15 digit lookahead regex: "1234" splits as "1" + "234" (not "123" + "4").
  CHECK(tok->encode("1234") == (std::vector<TokenId>{kOff + '1', kOff + 261}));
  // "123456" splits as "123" + "456".
  const std::vector<TokenId> d6 = tok->encode("123456");
  CHECK(d6 == (std::vector<TokenId>{kOff + 260, kOff + '4', kOff + '5', kOff + '6'}));

  // Special token matching vs plain text.
  CHECK(tok->encode("[INST]hi[/INST]") == (std::vector<TokenId>{3, kOff + 'h', kOff + 'i', 4}));
  CHECK(tok->encode("[INST]", EncodeOptions{false}).size() == 6u);

  // Lossy UTF-8 decode replaces invalid byte sequence with U+FFFD.
  const std::vector<TokenId> bad_utf8 = {kOff + 0xFF};
  CHECK_EQ(tok->decode(bad_utf8), "\xEF\xBF\xBD");

  // default_vocab_size caps loaded vocab ranks.
  auto capped = Tokenizer::load_json(make_tekken_test_json(100, 100 + 260));
  REQUIRE_OK(capped);
  CHECK_EQ((*capped)->vocab_size(), 360u);
}

TEST(tekken_tokenizer_load_dir_fallback) {
  const std::string dir = "/tmp/ts_test_tekken_fallback";
  std::remove((dir + "/tekken.json").c_str());
  std::remove((dir + "/tokenizer.json").c_str());
  const std::string cmd = "mkdir -p " + dir;
  REQUIRE(std::system(cmd.c_str()) == 0);
  {
    std::ofstream f(dir + "/tekken.json", std::ios::binary);
    REQUIRE(f.good());
    f << make_tekken_test_json(100);
  }
  auto r = Tokenizer::load(dir);
  REQUIRE_OK(r);
  CHECK_EQ((*r)->special_token_id("[THINK]").value_or(-1), 34);
  std::remove((dir + "/tekken.json").c_str());
}

TEST(nemochonk_image_grid_and_markup) {
  const auto g1 = nemochonk_image_grid(56, 56);
  CHECK_EQ(g1.w_tok, 2);
  CHECK_EQ(g1.h_tok, 2);
  CHECK_EQ(g1.img_tokens(), 4);
  CHECK_EQ(g1.total_tokens(), 6);
  CHECK_EQ(nemochonk_chat_format().image_token_count(56, 56), 4);
  CHECK_EQ(nemochonk_image_markup(2, 2), "[IMG][IMG][IMG_BREAK][IMG][IMG][IMG_END]");

  // Image larger than max_size = 1540 is scaled down preserving aspect ratio.
  const auto g2 = nemochonk_image_grid(3080, 1540);
  CHECK_EQ(g2.w_tok, 55);
  CHECK_EQ(g2.h_tok, 28);
  CHECK_EQ(nemochonk_chat_format().image_token_count(3080, 1540), 55 * 28);
}

TEST(nemochonk_chat_render_and_effort) {
  auto tok = make_tekken_tokenizer();
  REQUIRE_OK(nemochonk_chat_format().check_tokenizer(*tok));
  CHECK_EQ(std::string(nemochonk_chat_format().name()), "nemochonk");
  CHECK(nemochonk_chat_format().is_markup(*tok, 34));  // [THINK]
  CHECK(nemochonk_chat_format().is_markup(*tok, 35));  // [/THINK]
  CHECK(nemochonk_chat_format().is_markup(*tok, 9));   // [TOOL_CALLS]
  CHECK(nemochonk_chat_format().is_markup(*tok, 32));  // [ARGS]

  ToolDef td;
  td.name = "get_weather";
  td.description = "Get weather";
  td.parameters_json = R"({"type":"object","properties":{"city":{"type":"string"}}})";

  Message a = msg(Role::kAssistant, "");
  a.reasoning_content = "Check weather.";
  a.tool_calls.push_back({"call_1", "get_weather", R"({"city":"Paris"})"});
  Message tr = msg(Role::kTool, "Sunny, 22C");

  RenderOptions opt;
  opt.thinking = true;
  opt.reasoning_effort = "max";
  auto r = nemochonk_chat_format().render(
      {msg(Role::kSystem, "Be helpful."), msg(Role::kUser, "Weather in Paris?"), a, tr}, {td}, opt, *tok);
  REQUIRE_OK(r);
  CHECK(r->start == ts::engine::ReplyStart::kFormat);
  const std::string text = tok->decode(r->ids);

  const std::string expected_prefix =
      "<s>[SYSTEM_PROMPT]Be helpful.[/SYSTEM_PROMPT]"
      "[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", "
      "\"description\": \"Get weather\", \"parameters\": {\"type\": \"object\", "
      "\"properties\": {\"city\": {\"type\": \"string\"}}}}}][/AVAILABLE_TOOLS]"
      "[MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS]"
      "[INST]Weather in Paris?[/INST]"
      "[THINK]Check weather.[/THINK]"
      "[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\"}</s>"
      "[TOOL_RESULTS]Sunny, 22C[/TOOL_RESULTS]";
  CHECK_EQ(text, expected_prefix);

  // Default effort is "high"; "none"/"off" omits [MODEL_SETTINGS].
  RenderOptions opt_def;
  auto r_def = nemochonk_chat_format().render({msg(Role::kUser, "Hi")}, {}, opt_def, *tok);
  REQUIRE_OK(r_def);
  CHECK_EQ(tok->decode(r_def->ids), "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Hi[/INST]");

  RenderOptions opt_off;
  opt_off.thinking = false;
  auto r_off = nemochonk_chat_format().render({msg(Role::kUser, "Hi")}, {}, opt_off, *tok);
  REQUIRE_OK(r_off);
  CHECK_EQ(tok->decode(r_off->ids), "<s>[INST]Hi[/INST][THINK][/THINK]");

  // Image grid expansion inside user turn.
  Message u_img;
  u_img.role = Role::kUser;
  u_img.content_is_parts = true;
  u_img.parts = {
      ContentPart{ContentPart::Type::kImage, "", 0},
      ContentPart{ContentPart::Type::kText, "What is this?", -1},
  };
  const NemoChonkImageGrid grids[] = {{2, 2}};
  const auto& fmt = static_cast<const NemoChonkChatFormat&>(nemochonk_chat_format());
  auto r_img = fmt.render({u_img}, {}, opt_off, *tok, grids);
  REQUIRE_OK(r_img);
  CHECK_EQ(tok->decode(r_img->ids), "<s>[INST][IMG][IMG][IMG_BREAK][IMG][IMG][IMG_END]What is this?[/INST][THINK][/THINK]");
}

TEST(nemochonk_reply_parser_think_and_multi_tool_calls) {
  auto tok = make_tekken_tokenizer();

  // 1. Thinking + plain answer.
  {
    auto parser = nemochonk_chat_format().make_parser(*tok, ParseOptions{});
    const std::vector<TokenId> ids = tok->encode("[THINK]step 1[/THINK]Final answer.</s>");
    for (TokenId id : ids) parser->feed(id);
    parser->finish();
    CHECK(!parser->result().malformed);
    CHECK_EQ(parser->result().reasoning_content, "step 1");
    CHECK_EQ(parser->result().content, "Final answer.");
    CHECK(parser->result().tool_calls.empty());
  }

  // 2. Thinking + multiple back-to-back [TOOL_CALLS] in one turn.
  {
    ParseOptions popt;
    popt.tool_id_seed = 42;
    auto parser = nemochonk_chat_format().make_parser(*tok, popt);
    const std::vector<TokenId> ids = tok->encode(
        "[THINK]need two tools[/THINK]"
        "[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\"}"
        "[TOOL_CALLS]get_time[ARGS]{\"tz\":\"CET\"}</s>");
    int begins = 0, ends = 0;
    std::string streamed_args[2];
    for (TokenId id : ids) {
      for (const ChatDelta& d : parser->feed(id)) {
        if (d.kind == ChatDelta::Kind::kToolCallBegin) ++begins;
        if (d.kind == ChatDelta::Kind::kToolCallArgs && d.tool_index >= 0 && d.tool_index < 2)
          streamed_args[d.tool_index] += d.text;
        if (d.kind == ChatDelta::Kind::kToolCallEnd) {
          CHECK(!d.incomplete);
          ++ends;
        }
      }
    }
    parser->finish();
    CHECK_EQ(begins, 2);
    CHECK_EQ(ends, 2);
    CHECK_EQ(streamed_args[0], "{\"city\":\"Paris\"}");
    CHECK_EQ(streamed_args[1], "{\"tz\":\"CET\"}");
    CHECK(!parser->result().malformed);
    CHECK_EQ(parser->result().reasoning_content, "need two tools");
    REQUIRE(parser->result().tool_calls.size() == 2u);
    CHECK_EQ(parser->result().tool_calls[0].name, "get_weather");
    CHECK_EQ(parser->result().tool_calls[0].arguments_json, "{\"city\":\"Paris\"}");
    CHECK_EQ(parser->result().tool_calls[1].name, "get_time");
    CHECK_EQ(parser->result().tool_calls[1].arguments_json, "{\"tz\":\"CET\"}");
  }

  // 3. Truncated tool call on finish() -> incomplete=true, malformed=true, not added to tool_calls.
  {
    auto parser = nemochonk_chat_format().make_parser(*tok, ParseOptions{});
    const std::vector<TokenId> ids = tok->encode("[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Par");
    for (TokenId id : ids) parser->feed(id);
    const std::vector<ChatDelta> tail = parser->finish();
    bool saw_incomplete = false;
    for (const ChatDelta& d : tail) {
      if (d.kind == ChatDelta::Kind::kToolCallEnd && d.incomplete) saw_incomplete = true;
    }
    CHECK(saw_incomplete);
    CHECK(parser->result().malformed);
    CHECK(parser->result().tool_calls.empty());
  }
}
