// Per-step mask cost on the real vocabulary: 2stroke-constrain-bench [walks-per-schema]
// (TWOSTROKE_MODEL_DIR selects the tokenizer). For each schema: the masks along canonical
// tokenizations of valid documents (what a model typically writes) and along random constrained
// walks (adversarial: odd tokens, long strings), with the mask cache off, so every step pays the
// full computation. Prints p50 / p99 / max in microseconds and the slowest state.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "constrain/real_vocab.h"
#include "constrain/test_util.h"
#include "core/timer.h"

using namespace ts::constrain;

namespace {

struct Bench {
  const char* name;
  const char* schema;  // nullptr = JSON mode
  std::vector<std::string> docs;
};

struct Dist {
  std::vector<double> us;
  double worst = 0;
  std::string worst_state;
  void add(double t, const std::string& state) {
    us.push_back(t);
    if (t > worst) {
      worst = t;
      worst_state = state.size() > 60 ? "..." + state.substr(state.size() - 60) : state;
    }
  }
  double pct(double p) {
    if (us.empty()) return 0;
    std::sort(us.begin(), us.end());
    return us[std::min(us.size() - 1, static_cast<size_t>(p * static_cast<double>(us.size())))];
  }
};

std::shared_ptr<const Constraint> compile(const Bench& b, const Options& o) {
  auto c = b.schema ? Constraint::json_schema(b.schema, o) : Constraint::json_object(o);
  if (!c.is_ok()) {
    std::fprintf(stderr, "%s: %s\n", b.name, c.status().message().c_str());
    std::exit(1);
  }
  return c.value();
}

}  // namespace

int main(int argc, char** argv) {
  const int walks = argc > 1 ? std::atoi(argv[1]) : 8;
  const auto* rv = testutil::real_vocab();
  if (!rv) {
    std::fprintf(stderr, "no tokenizer (set TWOSTROKE_MODEL_DIR)\n");
    return 1;
  }
  std::printf("vocabulary: %zu ids, index built in %.0f ms\n", rv->vocab->size(), rv->build_ms);
  const std::vector<Bench> benches = {
      {"json_object", nullptr,
       {R"({"answer":"The capital of France is Paris.","confidence":0.97,"sources":["wiki","atlas"]})"}},
      {"person", R"({"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer","minimum":0,"maximum":150},"email":{"type":"string","format":"email"}},"required":["name","age","email"],"additionalProperties":false})",
       {R"({"name":"Alice Smith","age":31,"email":"alice.smith@example.com"})"}},
      {"weather_tool_args", R"({"type":"object","properties":{"location":{"type":"string"},"unit":{"enum":["celsius","fahrenheit"]},"days":{"type":"integer","minimum":1,"maximum":14}},"required":["location","unit"]})",
       {R"({"location":"San Francisco, CA","unit":"fahrenheit","days":3})"}},
      {"order", R"({"type":"object","properties":{"id":{"type":"string","format":"uuid"},"created":{"type":"string","format":"date-time"},"items":{"type":"array","items":{"type":"object","properties":{"sku":{"type":"string","pattern":"^[A-Z]{3}-[0-9]{4}$"},"qty":{"type":"integer","minimum":1}},"required":["sku","qty"]},"minItems":1},"note":{"type":["string","null"],"maxLength":40}},"required":["id","created","items","note"]})",
       {R"({"id":"550e8400-e29b-41d4-a716-446655440000","created":"2024-05-01T12:30:00Z","items":[{"sku":"ABC-1234","qty":2},{"sku":"XYZ-0001","qty":1}],"note":"leave at the door"})"}},
      {"free_text_field", R"({"type":"object","properties":{"summary":{"type":"string"},"keywords":{"type":"array","items":{"type":"string"}}},"required":["summary","keywords"]})",
       {R"({"summary":"A long free-form paragraph about constrained decoding, with commas, \"quotes\" and unicode: café, 日本語.","keywords":["json","schema","decoding"]})"}},
      {"pattern_maxlen", R"({"type":"object","properties":{"s":{"type":"string","pattern":"^[^@]+$","maxLength":200}},"required":["s"]})",
       {R"({"s":"a fairly long sentence written into a bounded pattern string, token after token"})"}},
      {"wide_pattern", R"({"type":"object","properties":{"s":{"type":"string","pattern":"^[^@]+@[^@]+$"}},"required":["s"]})",
       {R"({"s":"some long local part with spaces@and a long domain part"})"}},
  };
  const bool cache = argc > 2 && std::string(argv[2]) == "cache";
  std::printf("matcher mask cache: %s (pass 'cache' as the second argument to turn it on)\n", cache ? "on (64)" : "off");
  Options o;
  o.max_mask_cache = cache ? 64 : 0;
  Options raw = o;
  raw.framing = Options::Framing::kRaw;
  raw.end_ids = {ControlIds().end_sampling};
  std::string state;
  std::printf("%-18s %-9s %7s %9s %9s %9s  slowest state\n", "schema", "path", "masks", "p50 us", "p99 us", "max us");
  for (const Bench& b : benches) {
    // Canonical tokenizations.
    {
      auto c = compile(b, raw);
      Dist d;
      for (const std::string& doc : b.docs) {
        Matcher m(c, rv->vocab);
        for (TokenId id : testutil::encode_plain(*rv, doc)) {
          ts::Timer t;
          (void)m.mask();
          d.add(t.elapsed_us(), m.body());
          if (!m.advance(id).is_ok()) {
            std::fprintf(stderr, "%s: canonical token rejected\n", b.name);
            return 1;
          }
        }
      }
      std::printf("%-18s %-9s %7zu %9.1f %9.1f %9.1f  %s\n", b.name, "canonical", d.us.size(), d.pct(0.5), d.pct(0.99),
                  d.worst, d.worst_state.c_str());
    }
    // Random walks (chat framing, the thinking segment excluded from the numbers).
    {
      auto c = compile(b, o);
      Dist d;
      for (int w = 0; w < walks; ++w) {
        testutil::WalkOptions wo;
        wo.seed = static_cast<uint64_t>(w + 1);
        wo.soft_budget = 60;
        wo.hard_cap = 6000;
        auto r = testutil::random_walk(c, rv->vocab, rv->bytes, wo);
        if (!r.finished) {
          std::fprintf(stderr, "%s: walk failed: %s\n", b.name, r.error.c_str());
          return 1;
        }
        Matcher m(c, rv->vocab);
        bool in_body = false;
        for (TokenId id : r.tokens) {
          ts::Timer t;
          (void)m.mask();
          const double us = t.elapsed_us();
          if (in_body) d.add(us, m.body());
          if (!m.advance(id).is_ok()) return 1;
          if (id == ControlIds().content_text) in_body = true;
          if (id == ControlIds().end_message && in_body) in_body = false;
        }
      }
      std::printf("%-18s %-9s %7zu %9.1f %9.1f %9.1f  %s\n", b.name, "random", d.us.size(), d.pct(0.5), d.pct(0.99),
                  d.worst, d.worst_state.c_str());
    }
  }
  return 0;
}
