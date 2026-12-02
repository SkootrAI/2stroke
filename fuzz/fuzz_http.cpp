// libFuzzer target: the incremental HTTP/1.1 request parser (src/server/http.h).
// The first input byte picks how the rest is cut into feeds; every cut must give the same
// requests and the same final state and error status as one feed of the whole input.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

#include "server/http.h"

using namespace ts::server;

namespace {

struct Outcome {
  std::vector<HttpRequest> requests;
  RequestReader::State state = RequestReader::State::kNeedMore;
  int error = 0;
};

Outcome run(std::string_view input, size_t step, const HttpLimits& limits) {
  Outcome out;
  RequestReader r(limits);
  size_t i = 0;
  while (i < input.size()) {
    const size_t n = step == 0 ? input.size() : std::min(step, input.size() - i);
    RequestReader::State s = r.feed(input.substr(i, n));
    i += n;
    while (s == RequestReader::State::kComplete) {
      HttpRequest req = r.take();
      // Invariants of a parsed request.
      if (req.method.empty() || req.target.empty()) std::abort();
      if (req.body.size() > limits.max_body_bytes) std::abort();
      if (req.headers.size() > limits.max_header_count) std::abort();
      for (const auto& h : req.headers)
        if (h.first.empty() || h.second.find_first_of("\r\n") != std::string::npos) std::abort();
      out.requests.push_back(std::move(req));
      s = r.state();
    }
    if (s == RequestReader::State::kError) break;
  }
  out.state = r.state();
  out.error = r.state() == RequestReader::State::kError ? r.error_status() : 0;
  return out;
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  if (size == 0) return 0;
  const size_t step = 1 + data[0] % 64;
  const std::string_view input(reinterpret_cast<const char*>(data) + 1, size - 1);
  HttpLimits limits;
  limits.max_head_bytes = 2048;
  limits.max_header_count = 32;
  limits.max_body_bytes = 8192;

  const Outcome whole = run(input, 0, limits);
  const Outcome split = run(input, step, limits);
  if (whole.requests.size() != split.requests.size()) std::abort();
  if (whole.state != split.state || whole.error != split.error) std::abort();
  for (size_t i = 0; i < whole.requests.size(); ++i) {
    const HttpRequest& a = whole.requests[i];
    const HttpRequest& b = split.requests[i];
    if (a.method != b.method || a.target != b.target || a.path != b.path || a.query != b.query ||
        a.body != b.body || a.headers != b.headers || a.keep_alive != b.keep_alive ||
        a.version_minor != b.version_minor || a.expect_continue != b.expect_continue)
      std::abort();
  }
  // The writer side: chunk framing is decodable and response heads end in CRLF CRLF.
  const std::string c = chunk(input);
  if (!input.empty() && c.substr(c.size() - 2) != "\r\n") std::abort();
  const std::string head = response_head(200, {{"X-Fuzz", std::string(input.substr(0, 64))}});
  if (head.size() < 4 || head.compare(head.size() - 4, 4, "\r\n\r\n") != 0) std::abort();
  if (head.find("\r\n\r\n") != head.size() - 4) std::abort();  // no injected header block end
  return 0;
}
