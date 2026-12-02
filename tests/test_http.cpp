// HTTP/1.1 request parsing and response writing (src/server/http.h).
#include <string>
#include <vector>

#include "core/test.h"
#include "server/http.h"

using namespace ts::server;
using State = RequestReader::State;

namespace {

struct Parsed {
  State state = State::kNeedMore;
  int error = 0;
  std::vector<HttpRequest> requests;
};

// Feeds `raw` in pieces of `step` bytes (0: all at once) and collects complete requests.
Parsed parse_all(const std::string& raw, size_t step = 0, HttpLimits limits = HttpLimits()) {
  Parsed out;
  RequestReader r(limits);
  size_t i = 0;
  const size_t n = step == 0 ? raw.size() : step;
  while (i < raw.size()) {
    State s = r.feed(std::string_view(raw).substr(i, n));
    i += n;
    while (s == State::kComplete) {
      out.requests.push_back(r.take());
      s = r.state();
    }
    if (s == State::kError) break;
  }
  out.state = r.state();
  out.error = r.error_status();
  return out;
}

int error_of(const std::string& raw, HttpLimits limits = HttpLimits()) {
  Parsed p = parse_all(raw, 0, limits);
  return p.state == State::kError ? p.error : 0;
}

const char kGet[] = "GET /v1/models HTTP/1.1\r\nHost: x\r\n\r\n";

}  // namespace

TEST(http_simple_get) {
  Parsed p = parse_all(kGet);
  REQUIRE(p.requests.size() == 1);
  const HttpRequest& r = p.requests[0];
  CHECK_EQ(r.method, std::string("GET"));
  CHECK_EQ(r.target, std::string("/v1/models"));
  CHECK_EQ(r.path, std::string("/v1/models"));
  CHECK_EQ(r.version_minor, 1);
  CHECK(r.keep_alive);
  CHECK(r.body.empty());
  REQUIRE(r.header("host") != nullptr);
  CHECK_EQ(*r.header("host"), std::string("x"));
  CHECK(r.header("Host") == nullptr);  // names are stored lower-cased; lookups use lower case
  CHECK(p.state == State::kNeedMore);
}

TEST(http_query_and_absolute_form) {
  Parsed p = parse_all("GET /health?verbose=1&x HTTP/1.1\r\nHost: x\r\n\r\n");
  REQUIRE(p.requests.size() == 1);
  CHECK_EQ(p.requests[0].path, std::string("/health"));
  CHECK_EQ(p.requests[0].query, std::string("verbose=1&x"));
  p = parse_all("GET http://example.com:8080/v1/models?a HTTP/1.1\r\nHost: example.com\r\n\r\n");
  REQUIRE(p.requests.size() == 1);
  CHECK_EQ(p.requests[0].path, std::string("/v1/models"));
  CHECK_EQ(p.requests[0].query, std::string("a"));
  p = parse_all("GET http://example.com HTTP/1.1\r\nHost: example.com\r\n\r\n");
  REQUIRE(p.requests.size() == 1);
  CHECK_EQ(p.requests[0].path, std::string("/"));
  p = parse_all("OPTIONS * HTTP/1.1\r\nHost: x\r\n\r\n");
  REQUIRE(p.requests.size() == 1);
  CHECK_EQ(p.requests[0].path, std::string("*"));
  CHECK_EQ(error_of("GET example.com:443 HTTP/1.1\r\nHost: x\r\n\r\n"), 400);  // authority-form
  CHECK_EQ(error_of("GET ftp://x/ HTTP/1.1\r\nHost: x\r\n\r\n"), 400);
}

TEST(http_header_values_trimmed_and_lowercased) {
  Parsed p = parse_all("POST /x HTTP/1.1\r\nHOST:  a.b  \r\nX-Custom:\tv1 v2\t\r\nEmpty:\r\nContent-Length: 0\r\n\r\n");
  REQUIRE(p.requests.size() == 1);
  const HttpRequest& r = p.requests[0];
  CHECK_EQ(*r.header("host"), std::string("a.b"));
  CHECK_EQ(*r.header("x-custom"), std::string("v1 v2"));
  CHECK_EQ(*r.header("empty"), std::string(""));
  // Non-ASCII bytes (obs-text) are allowed in values.
  p = parse_all("GET / HTTP/1.1\r\nHost: x\r\nX-Name: caf\xC3\xA9\r\n\r\n");
  REQUIRE(p.requests.size() == 1);
  CHECK_EQ(*p.requests[0].header("x-name"), std::string("caf\xC3\xA9"));
}

TEST(http_content_length_body) {
  const std::string raw = "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 11\r\n\r\nhello world";
  for (size_t step : {0, 1, 2, 3, 7, 13}) {
    Parsed p = parse_all(raw, step);
    REQUIRE(p.requests.size() == 1);
    CHECK_EQ(p.requests[0].body, std::string("hello world"));
  }
  // Incomplete body: still waiting.
  Parsed p = parse_all(raw.substr(0, raw.size() - 1));
  CHECK(p.requests.empty());
  CHECK(p.state == State::kNeedMore);
  // Repeated identical Content-Length (also as a list) is accepted.
  p = parse_all("POST / HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\nContent-Length: 2, 2\r\n\r\nok");
  REQUIRE(p.requests.size() == 1);
  CHECK_EQ(p.requests[0].body, std::string("ok"));
}

TEST(http_content_length_errors) {
  CHECK_EQ(error_of("POST / HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\nContent-Length: 3\r\n\r\nabc"), 400);
  CHECK_EQ(error_of("POST / HTTP/1.1\r\nHost: x\r\nContent-Length: 2, 3\r\n\r\nabc"), 400);
  CHECK_EQ(error_of("POST / HTTP/1.1\r\nHost: x\r\nContent-Length: -1\r\n\r\n"), 400);
  CHECK_EQ(error_of("POST / HTTP/1.1\r\nHost: x\r\nContent-Length: +5\r\n\r\n"), 400);
  CHECK_EQ(error_of("POST / HTTP/1.1\r\nHost: x\r\nContent-Length: 0x10\r\n\r\n"), 400);
  CHECK_EQ(error_of("POST / HTTP/1.1\r\nHost: x\r\nContent-Length: 1 2\r\n\r\n"), 400);
  CHECK_EQ(error_of("POST / HTTP/1.1\r\nHost: x\r\nContent-Length:\r\n\r\n"), 400);
  // Overflow and limits.
  CHECK_EQ(error_of("POST / HTTP/1.1\r\nHost: x\r\nContent-Length: 99999999999999999999999999\r\n\r\n"), 413);
  HttpLimits small;
  small.max_body_bytes = 10;
  CHECK_EQ(error_of("POST / HTTP/1.1\r\nHost: x\r\nContent-Length: 11\r\n\r\n", small), 413);
  CHECK_EQ(error_of("POST / HTTP/1.1\r\nHost: x\r\nContent-Length: 10\r\n\r\n0123456789", small), 0);
  HttpLimits tiny;
  tiny.max_body_bytes = 5;
  CHECK_EQ(error_of("POST / HTTP/1.1\r\nHost: x\r\nContent-Length: 99999999999999999999999\r\n\r\n", tiny), 413);
}

TEST(http_chunked_body) {
  const std::string raw =
      "POST /x HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n"
      "5\r\nhello\r\n6;ext=1;flag\r\n world\r\nA\r\n0123456789\r\n0\r\nX-Trailer: t\r\n\r\n";
  for (size_t step : {0, 1, 2, 5, 9}) {
    Parsed p = parse_all(raw, step);
    REQUIRE(p.requests.size() == 1);
    CHECK_EQ(p.requests[0].body, std::string("hello world0123456789"));
    CHECK(p.state == State::kNeedMore);
  }
  // Case-insensitive coding name; uppercase hex; leading zeros.
  Parsed p = parse_all("POST /x HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: Chunked\r\n\r\n000b\r\nhello world\r\n0\r\n\r\n");
  REQUIRE(p.requests.size() == 1);
  CHECK_EQ(p.requests[0].body, std::string("hello world"));
}

TEST(http_chunked_errors) {
  const std::string head = "POST /x HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n";
  CHECK_EQ(error_of(head + "g\r\n"), 400);                    // not hex
  CHECK_EQ(error_of(head + "\r\n"), 400);                     // empty size
  CHECK_EQ(error_of(head + "5\r\nhelloXX"), 400);             // missing CRLF after data
  CHECK_EQ(error_of(head + "5 x\r\nhello\r\n"), 400);         // junk after size
  CHECK_EQ(error_of(head + "5;\x01\r\nhello\r\n"), 400);      // control char in extension
  CHECK_EQ(error_of(head + "0\r\nbad trailer\r\n\r\n"), 400); // trailer without colon
  CHECK_EQ(error_of(head + "ffffffffffffffffffffff\r\n"), 413);  // overflow
  CHECK_EQ(error_of(head + std::string(5000, '0') + "1\r\n"), 400);  // size line too long
  HttpLimits small;
  small.max_body_bytes = 8;
  CHECK_EQ(error_of(head + "5\r\nhello\r\n5\r\nworld\r\n0\r\n\r\n", small), 413);
  // Smuggling defences.
  CHECK_EQ(error_of("POST / HTTP/1.1\r\nHost: x\r\nContent-Length: 5\r\nTransfer-Encoding: chunked\r\n\r\n"), 400);
  CHECK_EQ(error_of("POST / HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: gzip, chunked\r\n\r\n"), 501);
  CHECK_EQ(error_of("POST / HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\nTransfer-Encoding: chunked\r\n\r\n"), 501);
  CHECK_EQ(error_of("POST / HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: identity\r\n\r\n"), 501);
  CHECK_EQ(error_of("POST / HTTP/1.0\r\nTransfer-Encoding: chunked\r\n\r\n"), 400);
}

TEST(http_request_line_errors) {
  CHECK_EQ(error_of("GET /\r\n\r\n"), 400);
  CHECK_EQ(error_of("GET  / HTTP/1.1\r\nHost: x\r\n\r\n"), 400);   // double space
  CHECK_EQ(error_of("GET / HTTP/1.1 \r\nHost: x\r\n\r\n"), 400);   // trailing space
  CHECK_EQ(error_of("G(T / HTTP/1.1\r\nHost: x\r\n\r\n"), 400);    // bad method char
  CHECK_EQ(error_of(" GET / HTTP/1.1\r\nHost: x\r\n\r\n"), 400);
  CHECK_EQ(error_of("GET / HTTP/2.0\r\nHost: x\r\n\r\n"), 505);
  CHECK_EQ(error_of("GET / HTTP/1\r\nHost: x\r\n\r\n"), 400);
  CHECK_EQ(error_of("GET / http/1.1\r\nHost: x\r\n\r\n"), 400);
  CHECK_EQ(error_of("GET / HTTP/1.10\r\nHost: x\r\n\r\n"), 400);
  CHECK_EQ(error_of("GET /a\x01 HTTP/1.1\r\nHost: x\r\n\r\n"), 400);
  CHECK_EQ(error_of("GET /caf\xC3\xA9 HTTP/1.1\r\nHost: x\r\n\r\n"), 400);
  CHECK_EQ(error_of(std::string("GET /\0 HTTP/1.1\r\nHost: x\r\n\r\n", 28)), 400);
  // HTTP/1.2 is treated as 1.1.
  Parsed p = parse_all("GET / HTTP/1.2\r\nHost: x\r\n\r\n");
  REQUIRE(p.requests.size() == 1);
  CHECK_EQ(p.requests[0].version_minor, 1);
}

TEST(http_header_errors) {
  CHECK_EQ(error_of("GET / HTTP/1.1\r\nHost: x\r\nBad Name: v\r\n\r\n"), 400);
  CHECK_EQ(error_of("GET / HTTP/1.1\r\nHost: x\r\nName : v\r\n\r\n"), 400);  // space before colon
  CHECK_EQ(error_of("GET / HTTP/1.1\r\nHost: x\r\n: v\r\n\r\n"), 400);
  CHECK_EQ(error_of("GET / HTTP/1.1\r\nHost: x\r\nNoColon\r\n\r\n"), 400);
  CHECK_EQ(error_of("GET / HTTP/1.1\r\nHost: x\r\nA: b\r\n folded\r\n\r\n"), 400);
  CHECK_EQ(error_of("GET / HTTP/1.1\r\nHost: x\r\nA: b\x01\r\n\r\n"), 400);
  CHECK_EQ(error_of("GET / HTTP/1.1\r\nHost: x\r\nA: b\x7F\r\n\r\n"), 400);
  CHECK_EQ(error_of("GET / HTTP/1.1\r\nHost: x\r\nA: b\rc\r\n\r\n"), 400);  // bare CR
  CHECK_EQ(error_of("GET / HTTP/1.1\r\nHost: x\nA: b\r\n\r\n"), 400);       // bare LF
  CHECK_EQ(error_of("GET / HTTP/1.1\r\n\r\n"), 400);                         // no Host
  CHECK_EQ(error_of("GET / HTTP/1.1\r\nHost: a\r\nHost: b\r\n\r\n"), 400);   // two Hosts
  CHECK_EQ(error_of("GET / HTTP/1.0\r\n\r\n"), 0);                           // 1.0 needs no Host
  CHECK_EQ(error_of("POST / HTTP/1.1\r\nHost: x\r\nExpect: something\r\n\r\n"), 417);
}

TEST(http_head_limits) {
  HttpLimits l;
  l.max_head_bytes = 256;
  l.max_header_count = 4;
  std::string big = "GET / HTTP/1.1\r\nHost: x\r\nA: " + std::string(300, 'a') + "\r\n\r\n";
  CHECK_EQ(error_of(big, l), 431);
  // Without the terminating blank line the limit still triggers.
  CHECK_EQ(error_of("GET / HTTP/1.1\r\nHost: x\r\nA: " + std::string(300, 'a'), l), 431);
  CHECK_EQ(error_of("GET / HTTP/1.1\r\nHost: x\r\nA: 1\r\nB: 2\r\nC: 3\r\nD: 4\r\n\r\n", l), 431);
  CHECK_EQ(error_of("GET / HTTP/1.1\r\nHost: x\r\nA: 1\r\nB: 2\r\nC: 3\r\n\r\n", l), 0);
  // Default: 64 KiB.
  CHECK_EQ(error_of("GET / HTTP/1.1\r\nHost: x\r\nA: " + std::string(70000, 'a') + "\r\n\r\n"), 431);
  // A trailer section counts against the head limit too.
  std::string chunked = "POST / HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n";
  for (int i = 0; i < 20; ++i) chunked += "T" + std::to_string(i) + ": " + std::string(20, 'v') + "\r\n";
  CHECK_EQ(error_of(chunked + "\r\n", l), 431);
}

TEST(http_keep_alive_rules) {
  auto ka = [](const std::string& raw) {
    Parsed p = parse_all(raw);
    return !p.requests.empty() && p.requests[0].keep_alive;
  };
  CHECK(ka("GET / HTTP/1.1\r\nHost: x\r\n\r\n"));
  CHECK(!ka("GET / HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n"));
  CHECK(!ka("GET / HTTP/1.1\r\nHost: x\r\nConnection: Upgrade, CLOSE\r\n\r\n"));
  CHECK(!ka("GET / HTTP/1.0\r\n\r\n"));
  CHECK(ka("GET / HTTP/1.0\r\nConnection: keep-alive\r\n\r\n"));
}

TEST(http_expect_continue) {
  RequestReader r;
  CHECK(r.feed("POST /x HTTP/1.1\r\nHost: x\r\nExpect: 100-continue\r\nContent-Length: 4\r\n\r\n") == State::kNeedMore);
  CHECK(r.wants_continue());
  CHECK(r.head_parsed());
  CHECK(r.feed("ab") == State::kNeedMore);
  CHECK(r.feed("cd") == State::kComplete);
  CHECK(!r.wants_continue());
  HttpRequest req = r.take();
  CHECK(req.expect_continue);
  CHECK_EQ(req.body, std::string("abcd"));
  // No body: no 100 needed.
  RequestReader r2;
  r2.feed("GET /x HTTP/1.1\r\nHost: x\r\nExpect: 100-continue\r\n\r\n");
  CHECK(r2.state() == State::kComplete);
  CHECK(!r2.wants_continue());
}

TEST(http_pipelining_and_idle) {
  const std::string two = std::string(kGet) + "POST /b HTTP/1.1\r\nHost: x\r\nContent-Length: 3\r\n\r\nxyz" + kGet;
  for (size_t step : {0, 1, 4, 17}) {
    Parsed p = parse_all(two, step);
    REQUIRE(p.requests.size() == 3);
    CHECK_EQ(p.requests[1].path, std::string("/b"));
    CHECK_EQ(p.requests[1].body, std::string("xyz"));
    CHECK_EQ(p.requests[2].path, std::string("/v1/models"));
  }
  RequestReader r;
  CHECK(r.idle());
  r.feed("GET / HT");
  CHECK(!r.idle());
  r.feed("TP/1.1\r\nHost: x\r\n\r\n");
  REQUIRE(r.state() == State::kComplete);
  r.take();
  CHECK(r.idle());
  // Leading empty lines are skipped.
  Parsed p = parse_all(std::string("\r\n\r\n") + kGet);
  CHECK_EQ(p.requests.size(), 1u);
}

TEST(http_error_is_sticky) {
  RequestReader r;
  CHECK(r.feed("BAD\r\n\r\n") == State::kError);
  CHECK_EQ(r.error_status(), 400);
  CHECK(!r.error_message().empty());
  CHECK(r.feed(kGet) == State::kError);
}

TEST(http_response_writing) {
  const std::string h = response_head(200, {{"Content-Type", "application/json"}, {"Content-Length", "2"}});
  CHECK_EQ(h, std::string("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n"));
  CHECK_EQ(response_head(404, {}, 0), std::string("HTTP/1.0 404 Not Found\r\n\r\n"));
  // Header injection is impossible: fields with CR/LF are dropped.
  const std::string bad = response_head(200, {{"X-A", "ok"}, {"X-B", "evil\r\nSet-Cookie: x"}, {"X:\r\n", "v"}});
  CHECK_EQ(bad, std::string("HTTP/1.1 200 OK\r\nX-A: ok\r\n\r\n"));
  CHECK_EQ(chunk("hello"), std::string("5\r\nhello\r\n"));
  CHECK_EQ(chunk(std::string(255, 'a')).substr(0, 4), std::string("ff\r\n"));
  CHECK_EQ(chunk(""), std::string());
  CHECK_EQ(std::string(kLastChunk), std::string("0\r\n\r\n"));
  CHECK_EQ(std::string(reason_phrase(429)), std::string("Too Many Requests"));
  CHECK_EQ(std::string(reason_phrase(299)), std::string("Unknown"));
  CHECK(iequals("Content-Length", "content-LENGTH"));
  CHECK(!iequals("abc", "abcd"));
}

TEST(http_split_points_agree_with_one_shot) {
  // Every split of a mixed pipeline into two feeds gives the same requests as one feed.
  const std::string raw = std::string(kGet) +
                          "POST /c HTTP/1.1\r\nHost: y\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n0\r\n\r\n" +
                          "POST /d HTTP/1.1\r\nHost: z\r\nContent-Length: 2\r\n\r\nhi";
  const Parsed whole = parse_all(raw);
  REQUIRE(whole.requests.size() == 3);
  for (size_t cut = 1; cut < raw.size(); ++cut) {
    RequestReader r;
    std::vector<HttpRequest> got;
    for (std::string_view part : {std::string_view(raw).substr(0, cut), std::string_view(raw).substr(cut)}) {
      State s = r.feed(part);
      while (s == State::kComplete) {
        got.push_back(r.take());
        s = r.state();
      }
    }
    REQUIRE(got.size() == 3);
    for (size_t i = 0; i < 3; ++i) {
      CHECK_EQ(got[i].path, whole.requests[i].path);
      CHECK_EQ(got[i].body, whole.requests[i].body);
    }
  }
}
