// The OpenAI-compatible API on top of HttpServer, an Engine and the text module.
//
//   GET  /health                 {"status": "ok"} (503 while shutting down); no auth
//   GET  /metrics                Prometheus text (auth unless metrics_require_auth is false)
//   GET  /v1/models[/<id>]
//   POST /v1/chat/completions    stream and non-stream
//   POST /v1/completions         stream and non-stream (legacy text completions)
//
// Streaming is the primary path: the server drains the request's EventQueue, feeds each token to
// the chat format's text::ReplyParser (chat) or text::StreamingDecoder (completions), passes content through
// a text::StopStringMatcher, and writes one SSE event per delta. A non-streaming response is the
// same deltas accumulated. A client that disconnects (seen as EOF on its socket between events,
// or as a failed write) gets its request cancelled; the server still drains the engine's events
// until the terminal one.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "core/status.h"
#include "engine/engine.h"
#include "server/debug_log.h"
#include "server/http_server.h"
#include "server/json.h"
#include "server/metrics.h"
#include "server/openai.h"
#include "text/tokenizer.h"
#include "vision/image.h"
#include "vision/video_decode.h"

namespace ts {
namespace text {
class ChatFormat;
}
namespace server {

// Fetches the bytes of an http(s) image URL (only called when allow_image_urls is set).
using ImageFetcher = std::function<Result<std::string>(const std::string& url, size_t max_bytes)>;

struct ApiServerOptions {
  HttpServerOptions http;
  // Bearer token required on /v1/* (and /metrics). Empty: no authentication.
  std::string api_key;
  bool metrics_require_auth = true;
  // Model names accepted in requests besides the engine's model id.
  std::vector<std::string> model_aliases;
  bool accept_any_model = false;
  // Allow http:// image URLs (https:// always fails: no TLS). Off by default (SSRF risk).
  bool allow_image_urls = false;
  int image_fetch_timeout_ms = 10000;
  ImageFetcher fetch_image;  // default: http_fetch()
  vision::ImageLimits image_limits;
  vision::VideoDecoderMode video_decoder = vision::VideoDecoderMode::kAuto;
  vision::VideoDecodeLimits video_limits;
  MappingLimits mapping;           // vocab_size is filled from the engine
  json::ParseOptions json_limits;  // max_bytes follows http.limits.max_body_bytes
  // Per-request context cap passed to the engine (0: the engine's default).
  int max_context = 0;
  // Chat requests without max_tokens may generate up to the context cap, limited by this (0: no
  // extra limit).
  int default_max_tokens = 0;
  // How long the server waits for an engine event before checking the client socket again.
  int event_poll_ms = 25;
  // Prefix-cache tenant (see resolve_tenant): the request header a gateway sets (any case;
  // empty: none), and whether the OpenAI `user` field names the tenant when that header is absent.
  std::string tenant_header = "X-2stroke-Tenant";
  bool tenant_from_user = true;
  // --debug-log=content: records request and reply bodies. Null (the default): nothing is recorded.
  std::shared_ptr<ContentLog> content_log;
  // Reasoning fields: defaults, precedence mode and budget limits (reasoning_config_from_flags).
  ReasoningConfig reasoning;
  // The model's sampling defaults (not set: the API's).
  SamplingDefaults sampling_defaults;
  // How prompts are rendered and replies parsed. Null: Inkling's. Must outlive the server.
  const text::ChatFormat* chat_format = nullptr;
  // Serve the built-in browser chat UI on GET /.
  bool serve_ui = true;
};

// The prefix-cache tenant of a request (engine::Request::tenant): the value of the tenant header if
// it is present and not empty ("h:" + value), else the `user` field when tenant_from_user ("u:" +
// user), else "" (no tenant: not cached across requests). The header more than once: "" (which copy
// the gateway set is unknown). The prefixes keep a client-chosen `user`
// from ever naming a header tenant. Values over 128 bytes are replaced by their SHA-256 (hex).
std::string resolve_tenant(const HttpRequest& request, const std::string& user, const ApiServerOptions& options);

class ApiServer {
 public:
  // engine and tokenizer must outlive the server.
  ApiServer(engine::Engine& engine, const text::Tokenizer& tokenizer, ApiServerOptions options);
  ~ApiServer();

  Status start();
  int port() const;
  // Stops accepting; waits up to drain_ms for requests in progress. Does not shut down the engine
  // (the owner does, before or after; requests alive at engine shutdown end with an error event).
  void stop(int drain_ms = 5000);

  Metrics& metrics() { return metrics_; }
  // The request handler (exposed for tests).
  void handle(const HttpRequest& request, ResponseWriter& writer);

  // Reads an API key file: the first line, surrounding whitespace removed; empty is an error.
  static Result<std::string> read_api_key_file(const std::string& path);

 private:
  struct Exchange;
  void route(Exchange& ex);
  void handle_models(Exchange& ex, const std::string& id);
  void handle_metrics(Exchange& ex);
  void handle_chat(Exchange& ex);
  void handle_completions(Exchange& ex);
  bool authorized(const HttpRequest& request) const;
  bool parse_body(Exchange& ex, json::Value* out);
  bool check_model(Exchange& ex, const std::string& model);
  bool load_images(Exchange& ex, const std::vector<ImageRef>& refs, std::vector<text::Message>* messages,
                   std::vector<vision::Image>* images);
  void send_error(Exchange& ex, const ApiError& error);
  void send_json(Exchange& ex, int status, const json::Value& body);
  int context_cap() const;

  engine::Engine& engine_;
  const text::Tokenizer& tokenizer_;
  ApiServerOptions options_;
  const text::ChatFormat& format_;
  Metrics metrics_;
  std::unique_ptr<HttpServer> http_;
  int64_t created_ = 0;  // unix time of start, for /v1/models
};

// Constant-time comparison (for API keys).
bool secure_equals(const std::string& a, const std::string& b);

}  // namespace server
}  // namespace ts
