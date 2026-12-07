// Qwen4 chat format and XML tool-call parser tests (self-contained, no external model files).
#include <string>
#include <vector>

#include "core/test.h"
#include "text/pretokenizer.h"
#include "text/qwen3_chat.h"
#include "text/qwen4_chat.h"
#include "text/template_json.h"

using namespace ts::text;

namespace {

// Minimal byte-level BPE tokenizer with Qwen4 control tokens at IDs != Qwen3's 151657/151658.
std::unique_ptr<Tokenizer> make_qwen4_test_tokenizer() {
  // GPT-2 byte-to-unicode mapping for printable ASCII + newline + space.
  std::string vocab = "{";
  bool first = true;
  auto add = [&](const std::string& tok, int id) {
    if (!first) vocab += ",";
    first = false;
    tjson::write_string(tok, &vocab);
    vocab += ":" + std::to_string(id);
  };
  // Standard GPT-2 byte alphabet: 256 byte tokens (IDs 0..255).
  int extra = 256;
  for (int b = 0; b < 256; ++b) {
    uint32_t cp = 0;
    if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) {
      cp = static_cast<uint32_t>(b);
    } else {
      cp = static_cast<uint32_t>(extra++);
    }
    std::string u8;
    if (cp < 0x80) {
      u8.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
      u8.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      u8.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    add(u8, b);
  }
  // Control tokens at IDs 256..265 (deliberately different from Qwen3's 151657/151658).
  const std::vector<std::pair<std::string, int>> specials = {
      {"<|endoftext|>", 256}, {"<|im_start|>", 257}, {"<|im_end|>", 258},
      {"<think>", 259},       {"</think>", 260},     {"<tool_call>", 261},
      {"</tool_call>", 262},  {"<|vision_start|>", 263}, {"<|image_pad|>", 264},
      {"<|vision_end|>", 265},
  };
  vocab += "}";

  std::string added = "[";
  for (size_t i = 0; i < specials.size(); ++i) {
    if (i) added += ",";
    const bool sp = specials[i].first.find("|>") != std::string::npos;
    added += "{\"id\":" + std::to_string(specials[i].second) + ",\"content\":";
    tjson::write_string(specials[i].first, &added);
    added += ",\"single_word\":false,\"lstrip\":false,\"rstrip\":false,\"normalized\":false,\"special\":";
    added += sp ? "true}" : "false}";
  }
  added += "]";

  std::string json =
      "{\"version\":\"1.0\",\"normalizer\":{\"type\":\"NFC\"},"
      "\"pre_tokenizer\":{\"type\":\"Sequence\",\"pretokenizers\":["
      "{\"type\":\"Split\",\"pattern\":{\"Regex\":";
  tjson::write_string(kQwen3SplitPattern, &json);
  json +=
      "},\"behavior\":\"Isolated\",\"invert\":false},"
      "{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"use_regex\":false}]},"
      "\"decoder\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false,\"trim_offsets\":false,\"use_regex\":false},"
      "\"added_tokens\":" + added +
      ",\"model\":{\"type\":\"BPE\",\"ignore_merges\":false,\"vocab\":" + vocab + ",\"merges\":[]}}";
  auto tok = Tokenizer::load_json(json);
  REQUIRE_OK(tok);
  return std::move(*tok);
}

Message msg(Role role, std::string content) {
  Message m;
  m.role = role;
  m.content = std::move(content);
  return m;
}

}  // namespace

TEST(qwen4_render_prompt_and_xml_tools) {
  auto tok = make_qwen4_test_tokenizer();
  REQUIRE_OK(qwen4_chat_format().check_tokenizer(*tok));

  ToolDef td;
  td.name = "list_dir";
  td.description = "List directory entries";
  td.parameters_json = R"({"type":"object","properties":{"path":{"type":"string"}},"required":["path"]})";

  Message a = msg(Role::kAssistant, "");
  a.reasoning_content = "Let me check the files.";
  a.tool_calls.push_back({"call_1", "list_dir", R"({"path":".","depth":2,"recursive":false})"});
  Message tool_res = msg(Role::kTool, "README.md\nsrc/");
  tool_res.tool_call_id = "call_1";

  RenderOptions opt;
  opt.thinking = true;
  opt.reasoning_effort = "high";
  auto r = qwen4_chat_format().render(
      {msg(Role::kSystem, "Be concise."), msg(Role::kUser, "What is here?"), a, tool_res}, {td}, opt, *tok);
  REQUIRE_OK(r);
  CHECK(r->start == ts::engine::ReplyStart::kThinking);
  const std::string text = tok->decode(r->ids);

  // Initial system turn with reasoning effort and XML tools block.
  CHECK(text.find("<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n") == 0);
  CHECK(text.find("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n") != std::string::npos);
  // Caller system turn follows separately.
  CHECK(text.find("<|im_start|>system\nBe concise.<|im_end|>\n") != std::string::npos);
  // Assistant XML tool call history (raw string for path, JSON for depth/recursive).
  CHECK(text.find("<tool_call>\n<function=list_dir>\n<parameter=path>\n.\n</parameter>\n<parameter=depth>\n2\n</parameter>\n<parameter=recursive>\nfalse\n</parameter>\n</function>\n</tool_call><|im_end|>\n") != std::string::npos);
  // Tool result uses <|im_start|>tool\n...\n<|im_end|>\n.
  CHECK(text.find("<|im_start|>tool\nREADME.md\nsrc/\n<|im_end|>\n") != std::string::npos);
  // Generation prompt opens <think> when thinking is on.
  const std::string want_on = "<|im_start|>assistant\n<think>";
  CHECK(text.size() >= want_on.size() && text.substr(text.size() - want_on.size()) == want_on);

  // Effort off closes <think></think> and sets ReplyStart::kAnswer.
  RenderOptions off_opt;
  off_opt.thinking = false;
  auto r_off = qwen4_chat_format().render({msg(Role::kUser, "hi")}, {}, off_opt, *tok);
  REQUIRE_OK(r_off);
  CHECK(r_off->start == ts::engine::ReplyStart::kAnswer);
  const std::string text_off = tok->decode(r_off->ids);
  CHECK(text_off.find("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n") == 0);
  const std::string want_off = "<|im_start|>assistant\n<think></think>";
  CHECK(text_off.size() >= want_off.size() && text_off.substr(text_off.size() - want_off.size()) == want_off);
}

TEST(qwen4_parser_xml_tool_calls_and_types) {
  auto tok = make_qwen4_test_tokenizer();
  ParseOptions po;
  po.start = ts::engine::ReplyStart::kThinking;
  po.tool_id_seed = 42;
  Qwen4ReplyParser p(*tok, po);

  const std::string reply =
      "I will list the directory.</think>"
      "<tool_call>\n"
      "<function=list_dir>\n"
      "<parameter=path>\n.\n</parameter>\n"
      "<parameter=limit>\n25\n</parameter>\n"
      "<parameter=hidden>\ntrue\n</parameter>\n"
      "<parameter=tags>\n[\"a\", \"b\"]\n</parameter>\n"
      "<parameter=note>\nline1\nline2\n</parameter>\n"
      "</function>\n"
      "</tool_call>\n"
      "<tool_call>\n"
      "<function=ping>\n"
      "</function>\n"
      "</tool_call><|im_end|>";

  for (TokenId id : tok->encode(reply)) (void)p.feed(id);
  (void)p.finish();

  CHECK(!p.result().malformed);
  CHECK_EQ(p.result().reasoning_content, "I will list the directory.");
  CHECK_EQ(p.result().content, "");
  REQUIRE(p.result().tool_calls.size() == 2u);
  CHECK_EQ(p.result().tool_calls[0].name, "list_dir");
  auto args0 = tjson::parse(p.result().tool_calls[0].arguments_json);
  REQUIRE_OK(args0);
  REQUIRE(args0->is_object());
  CHECK_EQ(args0->find("path")->str, ".");
  CHECK(args0->find("limit")->type == tjson::Type::kInt);
  CHECK_EQ(args0->find("limit")->str, "25");
  CHECK_EQ(args0->find("hidden")->boolean, true);
  REQUIRE(args0->find("tags")->type == tjson::Type::kArray);
  CHECK_EQ(args0->find("tags")->array.size(), 2u);
  CHECK_EQ(args0->find("note")->str, "line1\nline2");

  CHECK_EQ(p.result().tool_calls[1].name, "ping");
  CHECK_EQ(p.result().tool_calls[1].arguments_json, "{}");
}

TEST(qwen4_parser_json_fallback_and_resolved_malformed_tokens) {
  auto tok = make_qwen4_test_tokenizer();

  // Constrained tool_choice JSON fallback still parses cleanly under Qwen4ReplyParser.
  {
    ParseOptions po;
    po.start = ts::engine::ReplyStart::kAnswer;
    po.tool_id_seed = 7;
    Qwen4ReplyParser p(*tok, po);
    for (TokenId id : tok->encode("<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"NYC\"}}\n</tool_call><|im_end|>"))
      (void)p.feed(id);
    (void)p.finish();
    CHECK(!p.result().malformed);
    REQUIRE(p.result().tool_calls.size() == 1u);
    CHECK_EQ(p.result().tool_calls[0].name, "get_weather");
    CHECK_EQ(p.result().tool_calls[0].arguments_json, "{\"city\":\"NYC\"}");
  }

  // Malformed tool call fallback must emit tokenizer-resolved <tool_call> / </tool_call> (never hardcoded 151657/151658).
  for (bool use_qwen4 : {true, false}) {
    ParseOptions po;
    po.start = ts::engine::ReplyStart::kAnswer;
    std::unique_ptr<ReplyParser> p =
        use_qwen4 ? std::unique_ptr<ReplyParser>(new Qwen4ReplyParser(*tok, po))
                  : std::unique_ptr<ReplyParser>(new Qwen3ReplyParser(*tok, po));
    for (TokenId id : tok->encode("<tool_call>\nnot valid xml or json\n</tool_call><|im_end|>")) (void)p->feed(id);
    (void)p->finish();
    CHECK(p->result().malformed);
    CHECK(p->result().tool_calls.empty());
    CHECK_EQ(p->result().content, "<tool_call>\nnot valid xml or json\n</tool_call>");
  }
}
