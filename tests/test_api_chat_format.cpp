// The server renders and parses with ApiServerOptions::chat_format.
#include <string>
#include <vector>

#include "core/test.h"
#include "server/api_server.h"
#include "support/capture_engine.h"
#include "support/http_client.h"
#include "support/stub_text.h"
#include "text/chat_format.h"

using namespace ts;
using namespace ts::server;

namespace {

class EchoParser final : public text::ReplyParser {
 public:
  std::vector<text::ChatDelta> feed(text::TokenId id) override {
    text::ChatDelta d;
    d.kind = id == 1 ? text::ChatDelta::Kind::kReasoning : text::ChatDelta::Kind::kContent;
    d.text = std::to_string(id) + ";";
    return {d};
  }
  std::vector<text::ChatDelta> finish() override { return {}; }
  const text::ParsedResponse& result() const override { return result_; }

 private:
  text::ParsedResponse result_;
};

class OtherFormat final : public text::ChatFormat {
 public:
  OtherFormat() {
    rules_.levels = {{"off", 0.0}, {"on", 1.0}};
    rules_.off = "off";
    rules_.default_level = "on";
    rules_.max_number = 0.5;
    rules_.max_number_text = "0.5";
  }
  const char* name() const override { return "other"; }
  Result<text::RenderedPrompt> render(const std::vector<text::Message>& messages, const std::vector<text::ToolDef>&,
                                      const text::RenderOptions& options, const text::Tokenizer&) const override {
    text::RenderedPrompt p;
    p.ids = {70, static_cast<text::TokenId>(messages.size()), options.thinking ? 1 : 0};
    p.stable_prefix = 2;
    return p;
  }
  std::unique_ptr<text::ReplyParser> make_parser(const text::Tokenizer&, const text::ParseOptions&) const override {
    return std::make_unique<EchoParser>();
  }
  std::vector<text::TokenId> tool_name_ids(const text::Tokenizer&, const std::string& name) const override {
    return {static_cast<text::TokenId>(name.size())};
  }
  bool is_markup(const text::Tokenizer&, text::TokenId id) const override { return id == 1; }
  const text::EffortRules& effort_rules() const override { return rules_; }

 private:
  text::EffortRules rules_;
};

}  // namespace

TEST(api_server_uses_its_chat_format) {
  engine::MockEngineOptions eo;
  eo.decode_interval_ms = 0;
  eo.script = {1, 2, 3, 200006};
  testing::CaptureEngine engine(eo);
  stub::StubTokenizer tok;
  OtherFormat format;
  ApiServerOptions so;
  so.http.host = "127.0.0.1";
  so.http.port = 0;
  so.accept_any_model = true;
  so.chat_format = &format;
  ApiServer server(engine, tok, so);
  REQUIRE_OK(server.start());
  auto post = [&](const std::string& extra) {
    return testing::http_request(server.port(), "POST", "/v1/chat/completions",
                                 "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]" + extra + "}");
  };
  auto r = post(",\"reasoning_effort\":\"on\",\"thinking_budget\":5,\"max_tokens\":100,"
                "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"abc\"}}]");
  CHECK_EQ(r.status, 200);
  auto body = json::parse(r.body);
  REQUIRE_OK(body);
  const json::Value& m = *body->find("choices")->as_array()[0].find("message");
  CHECK_EQ(m.find("content")->as_string(), std::string("2;3;"));
  CHECK_EQ(m.find("reasoning_content")->as_string(), std::string("1;"));
  CHECK(engine.last().prompt == (std::vector<engine::TokenId>{70, 1, 1}));
  CHECK(engine.last().reasoning.tool_names == (std::vector<std::vector<engine::TokenId>>{{3}}));
  r = post(",\"thinking\":{\"type\":\"disabled\"}");
  CHECK_EQ(r.status, 200);
  CHECK(engine.last().prompt == (std::vector<engine::TokenId>{70, 1, 0}));
  r = post(",\"reasoning_effort\":\"high\"");
  CHECK_EQ(r.status, 400);
  CHECK(r.body.find("must be off, on or a number in [0, 0.5]") != std::string::npos);
  server.stop();
}
