// HTTP/1.1 message parsing and writing (RFC 9110 / 9112), without sockets, so it can be unit
// tested and fuzzed on its own. The socket layer is in server/http_server.h.
//
// RequestReader is incremental: feed it bytes as they arrive; it reports kNeedMore, kComplete or
// kError (with the HTTP status to answer). Bytes after a complete request (pipelining) are kept
// for the next one. Untrusted input rules:
//  - The head (request line + header fields) is limited (default 64 KiB) and so is the number of
//    fields. Lines must end in CRLF; bare CR or LF, obsolete line folding, whitespace before a
//    colon, control characters in values, and malformed request lines are errors (400).
//  - Content-Length must be digits only; several Content-Length fields must agree; a request with
//    both Content-Length and Transfer-Encoding is rejected (request smuggling). Only "chunked"
//    transfer coding is supported (others: 501). Bodies above the limit: 413.
//  - HTTP/1.1 requests need exactly one Host field.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ts {
namespace server {

struct HttpLimits {
  size_t max_head_bytes = 64u << 10;   // request line + headers (and chunked trailers)
  size_t max_header_count = 128;
  size_t max_body_bytes = 32u << 20;
};

struct HttpRequest {
  std::string method;  // "GET", "POST", ... (case-sensitive per RFC 9110)
  std::string target;  // as sent, e.g. "/v1/models?x=1"
  std::string path;    // target without query (absolute-form targets reduced to their path)
  std::string query;   // after '?', without it
  int version_minor = 1;  // HTTP/1.<minor>
  std::vector<std::pair<std::string, std::string>> headers;  // names lower-cased, values trimmed
  std::string body;    // de-chunked
  bool keep_alive = true;
  bool expect_continue = false;

  // First value of a header (name in lower case), or nullptr.
  const std::string* header(std::string_view lower_name) const;
};

class RequestReader {
 public:
  enum class State { kNeedMore, kComplete, kError };

  explicit RequestReader(const HttpLimits& limits = HttpLimits());

  // Appends bytes and parses as far as possible. After kComplete, call take() before feeding
  // the next request's bytes (feeding more is allowed; they are buffered).
  State feed(std::string_view data);
  State state() const { return state_; }

  // True once the head is parsed and the client asked for "100-continue" and the body is not
  // complete yet. The server then sends "100 Continue" (once).
  bool wants_continue() const { return state_ == State::kNeedMore && head_done_ && request_.expect_continue; }

  // True once the request line and header fields are parsed (the body may still be arriving).
  bool head_parsed() const { return head_done_ && state_ == State::kNeedMore; }

  // True when nothing of a next request has been received (idle keep-alive connection).
  bool idle() const { return state_ == State::kNeedMore && !head_done_ && buffer_.size() == pos_; }

  // The completed request; resets the reader for the next one and parses buffered bytes.
  HttpRequest take();

  // For kError: the HTTP status to send (400, 413, 431, 501, 505, ...) and a short reason.
  int error_status() const { return error_status_; }
  const std::string& error_message() const { return error_message_; }

  // Bytes buffered but not yet consumed by a request.
  size_t buffered() const { return buffer_.size() - pos_; }

 private:
  State advance();
  State fail(int status, std::string message);
  bool parse_head(std::string_view head);
  State parse_chunked();

  HttpLimits limits_;
  State state_ = State::kNeedMore;
  std::string buffer_;
  size_t pos_ = 0;        // start of unconsumed bytes
  size_t scan_ = 0;       // where to resume searching for the end of the head
  bool head_done_ = false;
  bool chunked_ = false;
  size_t content_length_ = 0;
  // chunked decoding state
  enum class ChunkState { kSize, kData, kDataEnd, kTrailers, kDone };
  ChunkState chunk_state_ = ChunkState::kSize;
  size_t chunk_remaining_ = 0;
  size_t trailer_bytes_ = 0;
  HttpRequest request_;
  int error_status_ = 0;
  std::string error_message_;
};

// "OK", "Not Found", ... ("Unknown" for codes this server does not use).
const char* reason_phrase(int status);

// Builds a response head: status line, the given fields, CRLF CRLF. Field values must not
// contain CR or LF (they are dropped if they do).
std::string response_head(int status, const std::vector<std::pair<std::string, std::string>>& headers,
                          int version_minor = 1);

// One chunk of a chunked body ("<hex>\r\n<data>\r\n"); empty data gives nothing (use
// kLastChunk to end the body).
std::string chunk(std::string_view data);
extern const char kLastChunk[];  // "0\r\n\r\n"

// Case-insensitive ASCII comparison.
bool iequals(std::string_view a, std::string_view b);

}  // namespace server
}  // namespace ts
