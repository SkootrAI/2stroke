// The real engine with the vision encoder and constrained decoding (Inkling2MiniEngineOptions::encoder / vocab) on
// the real model file. SKIP without the model file, the tokenizer, the golden files or a device. One
// fixture: the encoder is created before the model (the model sizes its KV pool from free memory), and the
// model's prefill chunk is 64 tokens, so the scheduler feeds a prompt in 64-token slices and an image's
// placeholders straddle slices.
//  - image_sliced: the golden image prompt (image.ids.npy + image.png) greedy through the engine against
//    the argmax of image.step_logits.npy (the golden greedy continuation).
//  - json_schema: a schema-constrained greedy answer next to an unconstrained stream in the same batch;
//    the answer parses and has the required fields with the right types and bounds.
//  - forced_tool: tool_choice of a named function: the response parses into a call of that function whose
//    arguments match its schema.
//  - off_*, budget_*: hard off and reasoning budgets with chat prompts rendered by the tokenizer:
//    plain, with declared tools, with a JSON schema and with a forced tool.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "backend/backend.h"
#include "constrain/constrain.h"
#include "core/env.h"
#include "core/test.h"
#include "core/timer.h"
#include "family/inkling2.h"
#include "ref/io.h"
#include "server/json.h"
#include "text/chat.h"
#include "text/tokenizer.h"
#include "vision/encoder.h"
#include "vision/image.h"
#include "weights/file.h"

using namespace ts;
using namespace ts::engine;

namespace {

constexpr TokenId kEos = 200006;

std::string golden() { return env_string("TWOSTROKE_GOLDEN_DIR", ""); }
bool exists(const std::string& p) {
  std::ifstream f(p);
  return f.good();
}

struct Fixture {
  std::unique_ptr<backend::Backend> be;
  std::unique_ptr<backend::Device> dev;
  weights::WeightFile file;
  std::unique_ptr<vision::Encoder> enc;
  std::unique_ptr<model::Inkling2MiniModel> model;
  std::unique_ptr<text::Tokenizer> tok;
  std::shared_ptr<const constrain::Vocabulary> vocab;
  std::string skip;
};

Fixture& fx() {
  static Fixture f;
  static bool done = false;
  if (done) return f;
  done = true;
  const std::string path = env_string("TWOSTROKE_2SW", "/srv/models/2stroke/inkling2-mini.2sw");
  const std::string tdir = env_string("TWOSTROKE_TOKENIZER_DIR", "/srv/models/inkling2-mini-hf");
  if (!exists(path)) return f.skip = "no model file " + path, f;
  auto tk = text::Tokenizer::load(tdir);
  if (!tk.is_ok()) return f.skip = "no tokenizer: " + tk.status().to_string(), f;
  f.tok = std::move(tk).value();
  auto v = constrain::Vocabulary::from_tokenizer(*f.tok);
  if (!v.is_ok()) return f.skip = v.status().to_string(), f;
  f.vocab = std::move(v).value();
  auto be = backend::create_default_backend();
  if (!be.is_ok() || be.value()->device_count() < 1) return f.skip = "no device", f;
  f.be = std::move(be).value();
  auto dv = f.be->open_device(0);
  if (!dv.is_ok()) return f.skip = dv.status().to_string(), f;
  f.dev = std::move(dv).value();
  Status s = f.file.open(path);
  if (!s.is_ok()) return f.skip = s.to_string(), f;
  vision::EncoderOptions eo;
  eo.max_image_tokens = 1024;
  auto enc = vision::Encoder::create(*f.dev, f.file, eo);
  if (!enc.is_ok()) return f.skip = enc.status().to_string(), f;
  f.enc = std::move(enc).value();
  model::Inkling2MiniOptions mo;
  mo.max_seqs = 4;
  mo.max_batch = 4;
  mo.max_context = 4096;
  mo.prefill_chunk = 64;
  mo.kv_gb = 2.0;
  auto m = model::Inkling2MiniModel::create(*f.dev, f.file, mo);
  if (!m.is_ok()) return f.skip = m.status().to_string(), f;
  f.model = std::move(m).value();
  return f;
}

Fixture& need() {
  Fixture& f = fx();
  if (!f.skip.empty()) SKIP(f.skip.c_str());
  return f;
}

std::unique_ptr<Engine> make_engine(Fixture& f) {
  Inkling2MiniEngineOptions eo;
  eo.scheduler.info.id = "test";
  eo.scheduler.info.end_of_turn = kEos;
  // Reply framing ids: hard reasoning off and reasoning budgets need them.
  eo.scheduler.info.message_model = text::token::kMessageModel;
  eo.scheduler.info.content_text = text::token::kContentText;
  eo.scheduler.info.content_thinking = text::token::kContentThinking;
  eo.scheduler.info.end_message = text::token::kEndMessage;
  eo.scheduler.max_seqs = 4;
  eo.scheduler.prefill_budget = 64;
  eo.scheduler.prefix_cache = false;
  eo.encoder = f.enc.get();
  eo.vocab = f.vocab;
  auto e = create_inkling2_mini_engine(*f.model, eo);
  REQUIRE_OK(e.status());
  return std::move(e).value();
}

struct Out {
  std::vector<TokenId> ids;
  Event last;
};

Out drain(const RequestHandle& h) {
  Out o;
  Event e;
  while (h.events->pop(&e, 120000)) {
    if (e.type == Event::Type::kToken) o.ids.push_back(e.token);
    if (e.terminal()) {
      o.last = e;
      break;
    }
  }
  return o;
}

std::vector<TokenId> render(Fixture& f, const std::string& text, const std::vector<text::ToolDef>& tools = {},
                            const char* effort = "none") {
  text::Message m;
  m.role = text::Role::kUser;
  m.content = text;
  text::RenderOptions ro;
  ro.reasoning_effort = effort;
  auto ids = text::render_tokens({m}, tools, ro, *f.tok);
  REQUIRE_OK(ids.status());
  return std::move(ids).value();
}

int argmax(const float* r) {
  int b = 0;
  for (int i = 1; i < model::kVocab; ++i)
    if (r[i] > r[b]) b = i;
  return b;
}

}  // namespace

TEST(mm_image_sliced) {
  Fixture& f = need();
  const std::string g = golden();
  for (const char* p : {"/image.png", "/image.ids.npy", "/image.step_logits.npy"})
    if (!exists(g + p)) SKIP(std::string("golden file missing: ") + p);
  std::ifstream pf(g + "/image.png", std::ios::binary);
  std::vector<uint8_t> png((std::istreambuf_iterator<char>(pf)), std::istreambuf_iterator<char>());
  auto img = vision::decode(Span<const uint8_t>(png.data(), png.size()));
  REQUIRE_OK(img.status());
  auto ids_a = ref::npy_load(g + "/image.ids.npy");
  auto stp = ref::npy_load(g + "/image.step_logits.npy");
  REQUIRE_OK(ids_a.status());
  REQUIRE_OK(stp.status());
  Request r;
  for (int64_t v : ids_a.value().i) r.prompt.push_back(static_cast<TokenId>(v));
  r.images.push_back(img.value());
  const int nsteps = static_cast<int>(stp.value().shape[0]);
  std::vector<TokenId> gen;
  for (int s = 0; s < nsteps; ++s) gen.push_back(argmax(stp.value().f.data() + static_cast<size_t>(s) * model::kVocab));
  r.sampling.temperature = 0.0f;
  r.sampling.ignore_eos = true;
  r.sampling.max_tokens = nsteps;
  auto e = make_engine(f);
  // An image too large for the encoder's cap, and a prompt whose placeholders do not match, fail at submit.
  {
    Request big = r;
    big.images[0].width = 2000;
    big.images[0].height = 2000;
    big.images[0].rgb.assign(2000u * 2000u * 3u, 0);
    CHECK(e->submit(big).status().code() == StatusCode::kInvalidArgument);
    Request mism = r;
    mism.prompt.pop_back();
    mism.prompt.erase(std::find(mism.prompt.begin(), mism.prompt.end(), model::kImageTokenId));
    CHECK(e->submit(mism).status().code() == StatusCode::kInvalidArgument);
  }
  Timer t;
  auto h = e->submit(r);
  REQUIRE_OK(h.status());
  Out o = drain(*h);
  CHECK(o.last.type == Event::Type::kFinished);
  int prefix = 0;
  while (prefix < static_cast<int>(std::min(o.ids.size(), gen.size())) && o.ids[prefix] == gen[prefix]) ++prefix;
  std::printf("  %zu-token image prompt in 64-token slices: greedy %d/%d tokens equal the golden continuation "
              "(%.0f ms, TTFT %.0f ms)\n",
              r.prompt.size(), prefix, nsteps, t.elapsed_ms(), o.last.usage.time_to_first_token_ms);
  CHECK_EQ(o.ids.size(), gen.size());
  CHECK_GE(prefix, 16);
}

TEST(mm_json_schema) {
  Fixture& f = need();
  const std::string schema =
      R"({"type":"object","properties":{"name":{"type":"string","minLength":1,"maxLength":40},)"
      R"("age":{"type":"integer","minimum":0,"maximum":40},"indoor":{"type":"boolean"},)"
      R"("colors":{"type":"array","items":{"type":"string","enum":["black","white","orange","grey","brown"]},)"
      R"("minItems":1,"maxItems":3}},"required":["name","age","indoor","colors"],"additionalProperties":false})";
  auto e = make_engine(f);
  Request c;
  c.prompt = render(f, "Describe a made-up house cat as JSON with its name, age, whether it lives indoors and its colors.");
  c.sampling.temperature = 0.0f;
  c.sampling.max_tokens = 1024;
  c.constraint.kind = ConstraintSpec::Kind::kJsonSchema;
  c.constraint.json_schema = schema;
  c.constraint.schema_name = "cat";
  Request u;
  u.prompt = render(f, "Write a short poem about the sea.");
  u.sampling.temperature = 0.0f;
  u.sampling.max_tokens = 200;
  auto hu = e->submit(u);
  auto hc = e->submit(c);
  REQUIRE_OK(hc.status());
  REQUIRE_OK(hu.status());
  Out oc = drain(*hc), ou = drain(*hu);
  CHECK(ou.last.type == Event::Type::kFinished);
  REQUIRE(oc.last.type == Event::Type::kFinished);
  CHECK(oc.last.finish_reason == FinishReason::kStop);
  auto parsed = text::parse_response(*f.tok, Span<const TokenId>(oc.ids.data(), oc.ids.size()));
  REQUIRE_OK(parsed.status());
  std::printf("  constrained (%zu tokens, beside an unconstrained stream of %zu): reasoning %zu chars, content %s\n",
              oc.ids.size(), ou.ids.size(), parsed.value().reasoning_content.size(), parsed.value().content.c_str());
  auto doc = json::parse(parsed.value().content);
  REQUIRE_OK(doc.status());
  const json::Value& d = doc.value();
  REQUIRE(d.is_object());
  CHECK_EQ(d.size(), 4u);
  const json::Value* name = d.find("name");
  const json::Value* age = d.find("age");
  const json::Value* indoor = d.find("indoor");
  const json::Value* colors = d.find("colors");
  REQUIRE(name && age && indoor && colors);
  CHECK(name->is_string() && !name->as_string().empty() && name->as_string().size() <= 40 * 4);
  int64_t a = -1;
  CHECK(age->get_int64(&a) && a >= 0 && a <= 40);
  CHECK(indoor->is_bool());
  CHECK(colors->is_array() && colors->size() >= 1 && colors->size() <= 3);
}

TEST(mm_forced_tool) {
  Fixture& f = need();
  text::ToolDef t;
  t.name = "get_weather";
  t.description = "Get the current weather for a city.";
  t.parameters_json =
      R"({"type":"object","properties":{"city":{"type":"string"},"unit":{"type":"string","enum":["celsius","fahrenheit"]}},"required":["city","unit"]})";
  text::ToolDef t2;
  t2.name = "get_time";
  t2.description = "Get the local time in a city.";
  t2.parameters_json = R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})";
  auto e = make_engine(f);
  Request r;
  r.prompt = render(f, "I am flying to Oslo tomorrow. Anything I should know?", {t, t2});
  r.sampling.temperature = 0.0f;
  r.sampling.max_tokens = 1024;
  r.constraint.kind = ConstraintSpec::Kind::kToolCall;
  r.constraint.tool_name = "get_weather";
  r.constraint.tools = {{t.name, t.parameters_json}, {t2.name, t2.parameters_json}};
  auto h = e->submit(r);
  REQUIRE_OK(h.status());
  Out o = drain(*h);
  REQUIRE(o.last.type == Event::Type::kFinished);
  CHECK(o.last.finish_reason == FinishReason::kStop);
  auto parsed = text::parse_response(*f.tok, Span<const TokenId>(o.ids.data(), o.ids.size()));
  REQUIRE_OK(parsed.status());
  REQUIRE(parsed.value().tool_calls.size() == 1u);
  const text::ToolCall& call = parsed.value().tool_calls[0];
  std::printf("  forced call: %s(%s), %zu tokens\n", call.name.c_str(), call.arguments_json.c_str(), o.ids.size());
  CHECK_EQ(call.name, std::string("get_weather"));
  auto args = json::parse(call.arguments_json);
  REQUIRE_OK(args.status());
  const json::Value* city = args.value().find("city");
  const json::Value* unit = args.value().find("unit");
  CHECK(city && city->is_string());
  CHECK(unit && unit->is_string() && (unit->as_string() == "celsius" || unit->as_string() == "fahrenheit"));
}

// ---- reasoning controls --------------------------------------------------------------------

namespace {

const char* const kPuzzle =
    "Three boxes are labelled apples, oranges and mixed, and every label is wrong. How many fruits must you draw to fix "
    "the labels?";  // 2stroke-spec's think-logic prompt
const char* const kCatSchema =
    R"({"type":"object","properties":{"name":{"type":"string","minLength":1,"maxLength":40},)"
    R"("age":{"type":"integer","minimum":0,"maximum":40}},"required":["name","age"],"additionalProperties":false})";
const char* const kCatPrompt = "Describe a made-up house cat as JSON with its name and age.";

text::ToolDef weather_tool() {
  text::ToolDef t;
  t.name = "get_weather";
  t.description = "Get current weather";
  t.parameters_json = R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})";
  return t;
}

Request chat(std::vector<TokenId> prompt, int max_tokens, uint64_t seed = 0) {  // seed 0: greedy, else T 0.7
  Request r;
  r.prompt = std::move(prompt);
  r.sampling.temperature = seed ? 0.7f : 0.0f;
  r.sampling.has_seed = seed != 0;
  r.sampling.seed = seed;
  r.sampling.max_tokens = max_tokens;
  r.reasoning.chat = true;
  return r;
}

void declare(Fixture& f, Request* r, const std::vector<text::ToolDef>& tools) {
  text::EncodeOptions plain;
  plain.allow_special = false;  // a name is text, as in the rendered prompt (and as the server does it)
  for (const text::ToolDef& t : tools) r->reasoning.tool_names.push_back(f.tok->encode(t.name, plain));
}

void cat_json(Request* r) {
  r->constraint.kind = ConstraintSpec::Kind::kJsonSchema;
  r->constraint.json_schema = kCatSchema;
  r->constraint.schema_name = "cat";
}

void force_tool(Request* r, const text::ToolDef& t) {
  r->constraint.kind = ConstraintSpec::Kind::kToolCall;
  r->constraint.tool_name = t.name;
  r->constraint.tools = {{t.name, t.parameters_json}};
}

text::ParsedResponse finish(Fixture& f, Engine& e, const Request& r, Out* out) {
  auto h = e.submit(r);
  REQUIRE_OK(h.status());
  *out = drain(*h);
  if (out->last.type != Event::Type::kFinished) std::printf("  error: %s\n", out->last.error.to_string().c_str());
  REQUIRE(out->last.type == Event::Type::kFinished);
  auto parsed = text::parse_response(*f.tok, Span<const TokenId>(out->ids.data(), out->ids.size()));
  REQUIRE_OK(parsed.status());
  return parsed.value();
}

// One line per reply, printed before the checks: a failed check then shows what the model did.
void show(const char* what, const Out& o) {
  std::printf("  %s: %zu tokens, %d reasoning tokens%s, %s, ids", what, o.ids.size(), o.last.usage.reasoning_tokens,
              o.last.usage.reasoning_budget_hit ? " (forced close)" : "", finish_reason_name(o.last.finish_reason));
  for (size_t i = 0; i < o.ids.size() && i < 12; ++i) std::printf(" %d", o.ids[i]);
  std::printf("\n");
}

void check_off(const Out& o, const text::ParsedResponse& p) {
  CHECK_EQ(std::count(o.ids.begin(), o.ids.end(), text::token::kContentThinking), 0);
  CHECK_EQ(o.last.usage.reasoning_tokens, 0);
  CHECK(p.reasoning_content.empty());
  CHECK(!p.content.empty() || !p.tool_calls.empty());
}

void check_budget(const Out& o, const text::ParsedResponse& p, int budget) {
  CHECK_LE(o.last.usage.reasoning_tokens, budget);
  if (o.last.usage.reasoning_budget_hit) CHECK_EQ(o.last.usage.reasoning_tokens, budget);
  CHECK(!p.content.empty() || !p.tool_calls.empty());
}

void check_cat(const text::ParsedResponse& p) {
  auto doc = json::parse(p.content);
  REQUIRE_OK(doc.status());
  REQUIRE(doc.value().is_object());
  const json::Value* name = doc.value().find("name");
  const json::Value* age = doc.value().find("age");
  REQUIRE(name && age);
  int64_t a = -1;
  CHECK(name->is_string() && !name->as_string().empty());
  CHECK(age->get_int64(&a) && a >= 0 && a <= 40);
}

void check_weather(const text::ParsedResponse& p) {
  REQUIRE(p.tool_calls.size() >= 1u);
  CHECK_EQ(p.tool_calls[0].name, std::string("get_weather"));
  auto args = json::parse(p.tool_calls[0].arguments_json);
  REQUIRE_OK(args.status());
  const json::Value* city = args.value().find("city");
  CHECK(city && city->is_string());
}

}  // namespace

TEST(mm_off_plain) {
  Fixture& f = need();
  auto e = make_engine(f);
  for (const char* effort : {"none", "high"}) {
    const auto prompt = render(f, kPuzzle, {}, effort);
    Out on;
    finish(f, *e, chat(prompt, 300), &on);
    for (uint64_t seed : {0u, 1u, 2u}) {
      Request r = chat(prompt, 300, seed);
      r.reasoning.mode = ReasoningSpec::Mode::kHardOff;
      Out o;
      const auto p = finish(f, *e, r, &o);
      check_off(o, p);
      CHECK(!p.content.empty());
      std::printf("  effort %s, %s: %zu tokens, no thinking (thinking allowed, greedy: %d reasoning tokens)\n", effort,
                  seed ? "T 0.7" : "greedy", o.ids.size(), on.last.usage.reasoning_tokens);
    }
  }
}

TEST(mm_off_tools) {
  Fixture& f = need();
  auto e = make_engine(f);
  const text::ToolDef t = weather_tool();
  const auto prompt = render(f, "What's the weather in Paris?", {t});
  for (uint64_t seed : {0u, 1u}) {
    Request r = chat(prompt, 512, seed);
    r.reasoning.mode = ReasoningSpec::Mode::kHardOff;
    declare(f, &r, {t});
    Out o;
    const auto p = finish(f, *e, r, &o);
    show(seed ? "declared tool, T 0.7" : "declared tool, greedy", o);
    check_off(o, p);
    std::printf("  declared tool, %s: %zu tokens, %zu calls, content \"%s\"\n", seed ? "T 0.7" : "greedy", o.ids.size(),
                p.tool_calls.size(), p.content.c_str());
    // No call is required: without thinking this model often announces the call and stops.
    if (p.tool_calls.empty()) std::printf("  declared tool: KNOWN LIMITATION, no call\n");
  }
}

// Forced: the guard's mask ANDed with the grammar's.
TEST(mm_off_forced_tool) {
  Fixture& f = need();
  auto e = make_engine(f);
  const text::ToolDef t = weather_tool();
  const auto prompt = render(f, "What's the weather in Paris?", {t});
  Request r = chat(prompt, 512);
  r.reasoning.mode = ReasoningSpec::Mode::kHardOff;
  declare(f, &r, {t});
  force_tool(&r, t);
  Out o;
  const auto p = finish(f, *e, r, &o);
  show("forced tool", o);
  check_off(o, p);
  CHECK(o.last.finish_reason == FinishReason::kStop);
  check_weather(p);
}

TEST(mm_off_json_schema) {
  Fixture& f = need();
  auto e = make_engine(f);
  for (uint64_t seed : {0u, 1u}) {
    Request r = chat(render(f, kCatPrompt), 512, seed);
    r.reasoning.mode = ReasoningSpec::Mode::kHardOff;
    cat_json(&r);
    Out o;
    const auto p = finish(f, *e, r, &o);
    check_off(o, p);
    CHECK(o.last.finish_reason == FinishReason::kStop);
    check_cat(p);
  }
}

TEST(mm_budget) {
  Fixture& f = need();
  auto e = make_engine(f);
  const text::ToolDef t = weather_tool();
  struct Case {
    const char* name;
    Request base;
    std::vector<int> budgets;
    int free_tokens = 0;  // reasoning tokens without a budget
    int hits = 0;
  };
  // The constrained cases get small budgets: any thinking then runs into the forced close under the grammar's mask.
  std::vector<Case> cases(3);
  cases[0] = {"plain", chat(render(f, kPuzzle, {}, "high"), 0), {4, 32, 256}};
  cases[1] = {"json_schema", chat(render(f, kCatPrompt, {}, "high"), 0), {1, 2, 4, 32, 256}};
  cat_json(&cases[1].base);
  cases[2] = {"forced tool", chat(render(f, "What's the weather in Paris?", {t}, "high"), 0), {1, 2, 4, 32, 256}};
  declare(f, &cases[2].base, {t});
  force_tool(&cases[2].base, t);
  for (Case& c : cases) {
    Out on;
    Request r = c.base;
    r.sampling.max_tokens = 1024;
    finish(f, *e, r, &on);
    c.free_tokens = on.last.usage.reasoning_tokens;
    show((std::string(c.name) + ", no budget").c_str(), on);
    for (int b : c.budgets) {
      Out o;
      r.sampling.max_tokens = b + 1024;
      r.reasoning.budget_tokens = b;
      const auto p = finish(f, *e, r, &o);
      show((std::string(c.name) + ", budget " + std::to_string(b)).c_str(), o);
      check_budget(o, p, b);
      c.hits += o.last.usage.reasoning_budget_hit;
      // Nothing steers the row before its B-th thinking token, so a free run that thinks that long forces the close.
      if (c.free_tokens >= b) CHECK(o.last.usage.reasoning_budget_hit);
      if (&c == &cases[0]) {
        CHECK(!p.content.empty());
        continue;
      }
      CHECK(o.last.finish_reason == FinishReason::kStop);
      if (&c == &cases[1]) check_cat(p);
      else check_weather(p);
    }
    if (c.hits == 0)
      std::printf("  %s: forced close NOT EXERCISED (%d reasoning tokens without a budget)\n", c.name, c.free_tokens);
  }
  // A puzzle at high effort is thought about (the reply's ids are printed above if it is not).
  CHECK_GT(cases[0].hits, 0);
}
