// A small blocking HTTP/1.1 client for server tests (loopback only).
#pragma once

#include <string>
#include <utility>
#include <vector>

#include "server/json.h"

namespace ts {
namespace testing {

struct HttpResponse {
  int status = 0;
  std::vector<std::pair<std::string, std::string>> headers;  // names lower-cased
  std::string body;  // de-chunked
  bool ok = false;   // a complete response was read
  const std::string* header(const std::string& lower_name) const;
};

class HttpClient {
 public:
  explicit HttpClient(int port);
  ~HttpClient();
  HttpClient(const HttpClient&) = delete;
  HttpClient& operator=(const HttpClient&) = delete;

  bool connected() const { return fd_ >= 0; }
  bool send_raw(const std::string& data);
  // Reads one response (Content-Length, chunked, or until close). head_only: no body (HEAD).
  HttpResponse read_response(int timeout_ms = 5000, bool head_only = false);
  // Reads raw bytes until `marker` has been seen `count` times (or timeout). Returns all bytes.
  std::string read_until(const std::string& marker, int count, int timeout_ms = 5000);
  // True if the server closed the connection (EOF) within timeout_ms.
  bool wait_closed(int timeout_ms);
  void close();

  // One request on this connection.
  HttpResponse request(const std::string& method, const std::string& path, const std::string& body = std::string(),
                       const std::vector<std::pair<std::string, std::string>>& headers = {});

 private:
  bool fill(int timeout_ms);  // reads more into buffer_
  int fd_ = -1;
  std::string buffer_;
};

// One request on a fresh connection.
HttpResponse http_request(int port, const std::string& method, const std::string& path,
                          const std::string& body = std::string(),
                          const std::vector<std::pair<std::string, std::string>>& headers = {});

// Splits an SSE body into the payloads of its "data: " lines.
std::vector<std::string> sse_data(const std::string& body);

}  // namespace testing
}  // namespace ts
