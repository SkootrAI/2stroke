#include "support/http_client.h"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cstring>

#include "core/timer.h"

namespace ts {
namespace testing {

const std::string* HttpResponse::header(const std::string& lower_name) const {
  for (const auto& h : headers)
    if (h.first == lower_name) return &h.second;
  return nullptr;
}

HttpClient::HttpClient(int port) {
#if defined(SOCK_CLOEXEC)
  fd_ = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
#else
  fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd_ >= 0) ::fcntl(fd_, F_SETFD, FD_CLOEXEC);
#endif
  if (fd_ < 0) return;
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (::connect(fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    ::close(fd_);
    fd_ = -1;
    return;
  }
  const int one = 1;
  setsockopt(fd_, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
}

HttpClient::~HttpClient() { close(); }

void HttpClient::close() {
  if (fd_ >= 0) ::close(fd_);
  fd_ = -1;
}

bool HttpClient::send_raw(const std::string& data) {
  size_t done = 0;
  while (done < data.size()) {
    const ssize_t n = ::send(fd_, data.data() + done, data.size() - done, MSG_NOSIGNAL);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return false;
    }
    done += static_cast<size_t>(n);
  }
  return true;
}

bool HttpClient::fill(int timeout_ms) {
  if (fd_ < 0) return false;
  pollfd p{fd_, POLLIN, 0};
  const int r = ::poll(&p, 1, timeout_ms);
  if (r <= 0) return false;
  char buf[65536];
  const ssize_t n = ::recv(fd_, buf, sizeof(buf), 0);
  if (n <= 0) return false;
  buffer_.append(buf, static_cast<size_t>(n));
  return true;
}

bool HttpClient::wait_closed(int timeout_ms) {
  const int64_t deadline = now_ns() + static_cast<int64_t>(timeout_ms) * 1000000;
  while (now_ns() < deadline) {
    pollfd p{fd_, POLLIN, 0};
    if (::poll(&p, 1, 50) <= 0) continue;
    char buf[4096];
    const ssize_t n = ::recv(fd_, buf, sizeof(buf), 0);
    if (n == 0 || (n < 0 && errno != EAGAIN && errno != EINTR)) return true;
  }
  return false;
}

std::string HttpClient::read_until(const std::string& marker, int count, int timeout_ms) {
  const int64_t deadline = now_ns() + static_cast<int64_t>(timeout_ms) * 1000000;
  for (;;) {
    int seen = 0;
    for (size_t at = buffer_.find(marker); at != std::string::npos; at = buffer_.find(marker, at + marker.size())) ++seen;
    if (seen >= count) break;
    const int64_t left = (deadline - now_ns()) / 1000000;
    if (left <= 0 || !fill(static_cast<int>(left))) break;
  }
  std::string out;
  out.swap(buffer_);
  return out;
}

HttpResponse HttpClient::read_response(int timeout_ms, bool head_only) {
  HttpResponse r;
  const int64_t deadline = now_ns() + static_cast<int64_t>(timeout_ms) * 1000000;
  auto more = [&]() {
    const int64_t left = (deadline - now_ns()) / 1000000;
    return left > 0 && fill(static_cast<int>(left));
  };
  size_t head_end;
  for (;;) {
    head_end = buffer_.find("\r\n\r\n");
    if (head_end != std::string::npos) {
      // Skip interim 1xx responses.
      if (buffer_.compare(0, 9, "HTTP/1.1 ") == 0 && buffer_[9] == '1') {
        buffer_.erase(0, head_end + 4);
        continue;
      }
      break;
    }
    if (!more()) return r;
  }
  const std::string head = buffer_.substr(0, head_end);
  buffer_.erase(0, head_end + 4);
  if (head.size() < 12) return r;
  r.status = std::atoi(head.c_str() + 9);
  size_t pos = head.find("\r\n");
  while (pos != std::string::npos) {
    const size_t next = head.find("\r\n", pos + 2);
    const std::string line = head.substr(pos + 2, next == std::string::npos ? std::string::npos : next - pos - 2);
    const size_t colon = line.find(':');
    if (colon != std::string::npos) {
      std::string name = line.substr(0, colon);
      for (char& c : name) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
      std::string value = line.substr(colon + 1);
      while (!value.empty() && value.front() == ' ') value.erase(value.begin());
      r.headers.emplace_back(name, value);
    }
    pos = next;
  }
  if (head_only || r.status == 204 || r.status == 304) {
    r.ok = true;
    return r;
  }
  const std::string* te = r.header("transfer-encoding");
  const std::string* cl = r.header("content-length");
  if (te && *te == "chunked") {
    for (;;) {
      size_t eol;
      while ((eol = buffer_.find("\r\n")) == std::string::npos)
        if (!more()) return r;
      const size_t size = std::stoul(buffer_.substr(0, eol), nullptr, 16);
      while (buffer_.size() < eol + 2 + size + 2)
        if (!more()) return r;
      r.body.append(buffer_, eol + 2, size);
      buffer_.erase(0, eol + 2 + size + 2);
      if (size == 0) break;
    }
  } else if (cl) {
    const size_t n = std::stoul(*cl);
    while (buffer_.size() < n)
      if (!more()) return r;
    r.body = buffer_.substr(0, n);
    buffer_.erase(0, n);
  } else {
    while (more()) {
    }
    r.body.swap(buffer_);
  }
  r.ok = true;
  return r;
}

HttpResponse HttpClient::request(const std::string& method, const std::string& path, const std::string& body,
                                 const std::vector<std::pair<std::string, std::string>>& headers) {
  std::string req = method + " " + path + " HTTP/1.1\r\nHost: test\r\n";
  bool has_ct = false;
  for (const auto& h : headers) {
    req += h.first + ": " + h.second + "\r\n";
    if (h.first == "Content-Type") has_ct = true;
  }
  if (!body.empty() || method == "POST") {
    if (!has_ct) req += "Content-Type: application/json\r\n";
    req += "Content-Length: " + std::to_string(body.size()) + "\r\n";
  }
  req += "\r\n" + body;
  if (!send_raw(req)) return HttpResponse();
  return read_response(10000, method == "HEAD");
}

HttpResponse http_request(int port, const std::string& method, const std::string& path, const std::string& body,
                          const std::vector<std::pair<std::string, std::string>>& headers) {
  HttpClient c(port);
  if (!c.connected()) return HttpResponse();
  return c.request(method, path, body, headers);
}

std::vector<std::string> sse_data(const std::string& body) {
  std::vector<std::string> out;
  size_t pos = 0;
  while (pos < body.size()) {
    const size_t end = body.find("\n\n", pos);
    const std::string event = body.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
    if (event.compare(0, 6, "data: ") == 0) out.push_back(event.substr(6));
    if (end == std::string::npos) break;
    pos = end + 2;
  }
  return out;
}

}  // namespace testing
}  // namespace ts
