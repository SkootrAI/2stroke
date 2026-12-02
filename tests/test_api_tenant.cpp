// The prefix-cache tenant of a request (server::resolve_tenant): from the configured
// header (any case), else the OpenAI `user` field, else none; and that both endpoints pass it to the
// engine. Against MockEngine (wrapped to record the tenant) and the stub tokenizer.
#include <mutex>
#include <string>
#include <vector>

#include "core/test.h"
#include "engine/mock_engine.h"
#include "server/api_server.h"
#include "support/http_client.h"
#include "support/stub_text.h"

using namespace ts;
using namespace ts::server;
using ts::testing::HttpResponse;
using ts::testing::http_request;

namespace {

// MockEngine that records the tenant of every submitted request.
class RecordingEngine final : public engine::Engine {
 public:
  engine::MockEngine inner;
  std::mutex mu;
  std::vector<std::string> tenants;

  RecordingEngine() : inner(options()) {}
  static engine::MockEngineOptions options() {
    engine::MockEngineOptions o;
    o.decode_interval_ms = 0.5;
    o.prefill_tokens_per_s = 1e6;
    return o;
  }
  const engine::ModelInfo& model_info() const override { return inner.model_info(); }
  Result<engine::RequestHandle> submit(engine::Request r) override {
    {
      std::lock_guard<std::mutex> l(mu);
      tenants.push_back(r.tenant);
    }
    return inner.submit(std::move(r));
  }
  using engine::Engine::cancel;
  void cancel(engine::RequestId id) override { inner.cancel(id); }
  engine::EngineStats stats() const override { return inner.stats(); }
  void shutdown() override { inner.shutdown(); }
  std::string last() {
    std::lock_guard<std::mutex> l(mu);
    return tenants.empty() ? std::string("<none>") : tenants.back();
  }
};

HttpRequest with_headers(std::vector<std::pair<std::string, std::string>> h) {
  HttpRequest r;
  r.headers = std::move(h);
  return r;
}

}  // namespace

TEST(tenant_resolution_rules) {
  ApiServerOptions o;
  // header (configured in any case; HttpRequest names are lower case) wins over `user`
  CHECK_EQ(resolve_tenant(with_headers({{"x-2stroke-tenant", "team-a"}}), "alice", o), std::string("h:team-a"));
  CHECK_EQ(resolve_tenant(with_headers({}), "alice", o), std::string("u:alice"));
  CHECK_EQ(resolve_tenant(with_headers({}), "", o), std::string());
  // an empty header value counts as absent
  CHECK_EQ(resolve_tenant(with_headers({{"x-2stroke-tenant", ""}}), "bob", o), std::string("u:bob"));
  // the header twice (a forwarded client copy next to the gateway's): no tenant, and no fallback to `user`
  CHECK_EQ(resolve_tenant(with_headers({{"x-2stroke-tenant", "victim"}, {"x-2stroke-tenant", "team-a"}}), "alice", o),
           std::string());
  CHECK_EQ(resolve_tenant(with_headers({{"x-2stroke-tenant", ""}, {"x-2stroke-tenant", "team-a"}}), "", o), std::string());
  // a `user` equal to a header tenant's value is still another tenant
  CHECK(resolve_tenant(with_headers({{"x-2stroke-tenant", "team-a"}}), "", o) !=
        resolve_tenant(with_headers({}), "team-a", o));
  // `user` can be switched off (a gateway that always sets the header)
  o.tenant_from_user = false;
  CHECK_EQ(resolve_tenant(with_headers({}), "alice", o), std::string());
  // another header name
  o.tenant_header = "X-LiteLLM-Team";
  CHECK_EQ(resolve_tenant(with_headers({{"x-litellm-team", "t1"}, {"x-2stroke-tenant", "t2"}}), "", o), std::string("h:t1"));
  o.tenant_header.clear();
  CHECK_EQ(resolve_tenant(with_headers({{"x-litellm-team", "t1"}}), "", o), std::string());
  // long values are hashed (bounded size, still distinct)
  o = ApiServerOptions();
  const std::string long_a(300, 'a'), long_b = std::string(299, 'a') + "b";
  const std::string ta = resolve_tenant(with_headers({}), long_a, o), tb = resolve_tenant(with_headers({}), long_b, o);
  CHECK_EQ(ta.size(), 2u + 1u + 64u);
  CHECK(ta != tb);
  CHECK_EQ(ta, resolve_tenant(with_headers({}), long_a, o));
}

TEST(tenant_reaches_the_engine) {
  RecordingEngine eng;
  stub::StubTokenizer tok;
  ApiServerOptions so;
  so.http.host = "127.0.0.1";
  so.http.port = 0;
  so.event_poll_ms = 10;
  ApiServer api(eng, tok, so);
  REQUIRE_OK(api.start());
  const int port = api.port();
  const std::string chat = R"({"model":"2stroke-mock","messages":[{"role":"user","content":"hi"}],"max_tokens":3)";
  HttpResponse r = http_request(port, "POST", "/v1/chat/completions", chat + "}", {});
  CHECK_EQ(r.status, 200);
  CHECK_EQ(eng.last(), std::string());
  r = http_request(port, "POST", "/v1/chat/completions", chat + R"(,"user":"alice"})", {});
  CHECK_EQ(r.status, 200);
  CHECK_EQ(eng.last(), std::string("u:alice"));
  r = http_request(port, "POST", "/v1/chat/completions", chat + R"(,"user":"alice"})", {{"X-2stroke-Tenant", "team-a"}});
  CHECK_EQ(r.status, 200);
  CHECK_EQ(eng.last(), std::string("h:team-a"));
  r = http_request(port, "POST", "/v1/completions", R"({"model":"2stroke-mock","prompt":"hi","max_tokens":2,"user":"carol"})", {});
  CHECK_EQ(r.status, 200);
  CHECK_EQ(eng.last(), std::string("u:carol"));
  api.stop(1000);
  eng.shutdown();
}
