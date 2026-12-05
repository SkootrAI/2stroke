#include "server/media.h"

#include <fcntl.h>
#include <netdb.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>

#include "core/timer.h"
#include "server/http.h"

namespace ts {
namespace server {

namespace {

int b64_value(unsigned char c) {
  if (c >= 'A' && c <= 'Z') return c - 'A';
  if (c >= 'a' && c <= 'z') return c - 'a' + 26;
  if (c >= '0' && c <= '9') return c - '0' + 52;
  if (c == '+') return 62;
  if (c == '/') return 63;
  return -1;
}

}  // namespace

Result<std::string> base64_decode(std::string_view in, size_t max_bytes) {
  // Strip padding (at most two '=' at the very end).
  size_t len = in.size();
  size_t pad = 0;
  while (len > 0 && in[len - 1] == '=' && pad < 2) {
    --len;
    ++pad;
  }
  if (pad > 0 && (len + pad) % 4 != 0) return invalid_argument("base64: bad padding");
  if (len % 4 == 1) return invalid_argument("base64: truncated input");
  const size_t out_size = len / 4 * 3 + (len % 4 == 0 ? 0 : len % 4 - 1);
  if (out_size > max_bytes) return resource_exhausted("decoded data is %zu bytes; the limit is %zu", out_size, max_bytes);
  std::string out;
  out.reserve(out_size);
  uint32_t acc = 0;
  int bits = 0;
  for (size_t i = 0; i < len; ++i) {
    const int v = b64_value(static_cast<unsigned char>(in[i]));
    if (v < 0) return invalid_argument("base64: invalid character at offset %zu", i);
    acc = (acc << 6) | static_cast<uint32_t>(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(static_cast<char>((acc >> bits) & 0xFF));
    }
  }
  // Leftover bits must be zero (canonical encoding).
  if (bits > 0 && (acc & ((1u << bits) - 1)) != 0) return invalid_argument("base64: non-zero trailing bits");
  return out;
}

std::string base64_encode(std::string_view in) {
  static const char kAlphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve((in.size() + 2) / 3 * 4);
  size_t i = 0;
  for (; i + 3 <= in.size(); i += 3) {
    const uint32_t v = (static_cast<uint8_t>(in[i]) << 16) | (static_cast<uint8_t>(in[i + 1]) << 8) |
                       static_cast<uint8_t>(in[i + 2]);
    out.push_back(kAlphabet[(v >> 18) & 63]);
    out.push_back(kAlphabet[(v >> 12) & 63]);
    out.push_back(kAlphabet[(v >> 6) & 63]);
    out.push_back(kAlphabet[v & 63]);
  }
  if (in.size() - i == 1) {
    const uint32_t v = static_cast<uint8_t>(in[i]) << 16;
    out.push_back(kAlphabet[(v >> 18) & 63]);
    out.push_back(kAlphabet[(v >> 12) & 63]);
    out += "==";
  } else if (in.size() - i == 2) {
    const uint32_t v = (static_cast<uint8_t>(in[i]) << 16) | (static_cast<uint8_t>(in[i + 1]) << 8);
    out.push_back(kAlphabet[(v >> 18) & 63]);
    out.push_back(kAlphabet[(v >> 12) & 63]);
    out.push_back(kAlphabet[(v >> 6) & 63]);
    out += "=";
  }
  return out;
}

Result<DataUrl> parse_data_url(std::string_view url, size_t max_bytes) {
  if (url.size() < 5 || !iequals(url.substr(0, 5), "data:")) return invalid_argument("not a data: URL");
  const size_t comma = url.find(',');
  if (comma == std::string_view::npos) return invalid_argument("data: URL without ','");
  std::string_view meta = url.substr(5, comma - 5);
  const std::string_view payload = url.substr(comma + 1);
  bool base64 = false;
  if (meta.size() >= 7 && iequals(meta.substr(meta.size() - 7), ";base64")) {
    base64 = true;
    meta.remove_suffix(7);
  }
  if (!base64) return invalid_argument("data: URL must be base64-encoded");
  DataUrl out;
  const size_t semi = meta.find(';');
  out.media_type.assign(meta.substr(0, semi));
  for (char& c : out.media_type)
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  // The encoded size bounds the decoded size; reject early before decoding.
  if (payload.size() / 4 * 3 > max_bytes + 3)
    return resource_exhausted("data: URL payload too large (limit %zu bytes)", max_bytes);
  auto bytes = base64_decode(payload, max_bytes);
  if (!bytes.is_ok()) return bytes.status();
  out.data = std::move(bytes).value();
  return out;
}

Result<std::string> http_fetch(const std::string& url, size_t max_bytes, int timeout_ms) {
  const int64_t deadline = now_ns() + static_cast<int64_t>(timeout_ms) * 1000000;
  auto left_ms = [&] { return static_cast<int>(std::max<int64_t>(0, (deadline - now_ns()) / 1000000)); };
  if (url.size() >= 8 && iequals(std::string_view(url).substr(0, 8), "https://"))
    return unimplemented("https image URLs are not supported (2stroke links no TLS library); use a data: URL");
  if (url.size() < 7 || !iequals(std::string_view(url).substr(0, 7), "http://"))
    return invalid_argument("image URL must start with data:, http:// or https://");
  const std::string rest = url.substr(7);
  const size_t slash = rest.find_first_of("/?#");
  std::string authority = rest.substr(0, slash);
  std::string path = slash == std::string::npos ? "/" : rest.substr(slash);
  if (path[0] != '/') path = "/" + path;
  const size_t hash = path.find('#');
  if (hash != std::string::npos) path.resize(hash);
  if (authority.empty() || authority.find('@') != std::string::npos)
    return invalid_argument("image URL has no host (or has user info)");
  for (char c : path + authority) {
    const unsigned char u = static_cast<unsigned char>(c);
    if (u <= 0x20 || u >= 0x7F) return invalid_argument("image URL contains invalid characters");
  }
  std::string host = authority, port = "80";
  if (!authority.empty() && authority[0] == '[') {
    const size_t close = authority.find(']');
    if (close == std::string::npos) return invalid_argument("bad IPv6 literal in image URL");
    host = authority.substr(1, close - 1);
    if (close + 1 < authority.size()) {
      if (authority[close + 1] != ':') return invalid_argument("bad image URL authority");
      port = authority.substr(close + 2);
    }
  } else {
    const size_t colon = authority.rfind(':');
    if (colon != std::string::npos) {
      host = authority.substr(0, colon);
      port = authority.substr(colon + 1);
    }
  }
  if (port.empty() || port.size() > 5 || port.find_first_not_of("0123456789") != std::string::npos)
    return invalid_argument("bad port in image URL");

  addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_flags = AI_NUMERICSERV;
  addrinfo* res = nullptr;
  const int gai = getaddrinfo(host.c_str(), port.c_str(), &hints, &res);
  if (gai != 0) return io_error("cannot resolve image host %s: %s", host.c_str(), gai_strerror(gai));
  int fd = -1;
  for (addrinfo* ai = res; ai && fd < 0; ai = ai->ai_next) {
#if defined(__APPLE__)
    fd = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
    if (fd >= 0) {
      ::fcntl(fd, F_SETFD, FD_CLOEXEC);
      const int fl = ::fcntl(fd, F_GETFL, 0);
      if (fl >= 0) ::fcntl(fd, F_SETFL, fl | O_NONBLOCK);
    }
#else
    fd = ::socket(ai->ai_family, ai->ai_socktype | SOCK_CLOEXEC | SOCK_NONBLOCK, ai->ai_protocol);
#endif
    if (fd < 0) continue;
    if (::connect(fd, ai->ai_addr, ai->ai_addrlen) != 0) {
      bool ok = false;
      if (errno == EINPROGRESS) {
        pollfd p{fd, POLLOUT, 0};
        if (::poll(&p, 1, left_ms()) == 1) {
          int err = 0;
          socklen_t len = sizeof(err);
          ok = getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &len) == 0 && err == 0;
        }
      }
      if (!ok) {
        ::close(fd);
        fd = -1;
      }
    }
  }
  freeaddrinfo(res);
  if (fd < 0) return io_error("cannot connect to image host %s:%s", host.c_str(), port.c_str());

  struct Closer {
    int fd;
    ~Closer() { ::close(fd); }
  } closer{fd};
  const std::string request =
      "GET " + path + " HTTP/1.0\r\nHost: " + authority + "\r\nUser-Agent: 2stroke\r\nAccept: image/*\r\nConnection: close\r\n\r\n";
  size_t sent = 0;
  while (sent < request.size()) {
    const ssize_t n = ::send(fd, request.data() + sent, request.size() - sent, MSG_NOSIGNAL);
    if (n > 0) {
      sent += static_cast<size_t>(n);
      continue;
    }
    if (n < 0 && (errno == EAGAIN || errno == EINTR)) {
      pollfd p{fd, POLLOUT, 0};
      if (::poll(&p, 1, left_ms()) <= 0) return make_status(StatusCode::kDeadlineExceeded, "image fetch timed out");
      continue;
    }
    return io_error("image fetch: send failed");
  }
  constexpr size_t kMaxHead = 64u << 10;
  std::string data;
  char buf[16384];
  for (;;) {
    if (data.size() > max_bytes + kMaxHead) return resource_exhausted("image is larger than %zu bytes", max_bytes);
    const int left = left_ms();
    if (left <= 0) return make_status(StatusCode::kDeadlineExceeded, "image fetch timed out");
    pollfd p{fd, POLLIN, 0};
    const int r = ::poll(&p, 1, left);
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) return make_status(StatusCode::kDeadlineExceeded, "image fetch timed out");
    const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n == 0) break;
    if (n < 0) {
      if (errno == EAGAIN || errno == EINTR) continue;
      return io_error("image fetch: receive failed");
    }
    data.append(buf, static_cast<size_t>(n));
  }
  const size_t head_end = data.find("\r\n\r\n");
  if (head_end == std::string::npos || head_end > kMaxHead) return io_error("image fetch: malformed response");
  // Status line: HTTP/1.x SP 3DIGIT ...
  if (data.compare(0, 7, "HTTP/1.") != 0 || data.size() < 12 || data[8] != ' ')
    return io_error("image fetch: malformed status line");
  const std::string code = data.substr(9, 3);
  if (code != "200") return io_error("image fetch: HTTP status %s", code.c_str());
  const std::string_view head(data.data(), head_end);
  // A chunked response to an HTTP/1.0 request is a protocol error.
  size_t line = head.find("\r\n");
  long content_length = -1;
  while (line != std::string_view::npos && line < head.size()) {
    const size_t next = head.find("\r\n", line + 2);
    const std::string_view field = head.substr(line + 2, (next == std::string_view::npos ? head.size() : next) - line - 2);
    const size_t colon = field.find(':');
    if (colon != std::string_view::npos) {
      const std::string_view name = field.substr(0, colon);
      std::string_view value = field.substr(colon + 1);
      while (!value.empty() && (value.front() == ' ' || value.front() == '\t')) value.remove_prefix(1);
      if (iequals(name, "transfer-encoding")) return io_error("image fetch: unexpected transfer coding");
      if (iequals(name, "content-length")) {
        if (value.empty() || value.size() > 12 || value.find_first_not_of("0123456789") != std::string_view::npos)
          return io_error("image fetch: bad Content-Length");
        content_length = std::stol(std::string(value));
      }
    }
    line = next;
  }
  std::string body = data.substr(head_end + 4);
  if (content_length >= 0 && static_cast<size_t>(content_length) != body.size())
    return io_error("image fetch: truncated body");
  if (body.size() > max_bytes) return resource_exhausted("image is larger than %zu bytes", max_bytes);
  return body;
}

}  // namespace server
}  // namespace ts
