#include "server/http.h"

#include <algorithm>
#include <cstdio>

namespace ts {
namespace server {

namespace {

bool is_tchar(unsigned char c) {
  if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')) return true;
  switch (c) {
    case '!': case '#': case '$': case '%': case '&': case '\'': case '*': case '+': case '-': case '.':
    case '^': case '_': case '`': case '|': case '~':
      return true;
    default:
      return false;
  }
}

bool is_token(std::string_view s) {
  if (s.empty()) return false;
  for (char c : s)
    if (!is_tchar(static_cast<unsigned char>(c))) return false;
  return true;
}

// Field-value characters: HTAB, SP, VCHAR, obs-text.
bool is_field_char(unsigned char c) { return c == '\t' || (c >= 0x20 && c != 0x7F); }

char lower(char c) { return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c; }

std::string_view trim_ows(std::string_view s) {
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
  return s;
}

// Splits a comma-separated field value into trimmed elements (empty elements dropped).
std::vector<std::string_view> split_list(std::string_view v) {
  std::vector<std::string_view> out;
  size_t start = 0;
  while (start <= v.size()) {
    size_t comma = v.find(',', start);
    if (comma == std::string_view::npos) comma = v.size();
    std::string_view item = trim_ows(v.substr(start, comma - start));
    if (!item.empty()) out.push_back(item);
    start = comma + 1;
  }
  return out;
}

int hex_digit(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

}  // namespace

bool iequals(std::string_view a, std::string_view b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i)
    if (lower(a[i]) != lower(b[i])) return false;
  return true;
}

const std::string* HttpRequest::header(std::string_view lower_name) const {
  for (const auto& h : headers)
    if (h.first == lower_name) return &h.second;
  return nullptr;
}

RequestReader::RequestReader(const HttpLimits& limits) : limits_(limits) {}

RequestReader::State RequestReader::fail(int status, std::string message) {
  state_ = State::kError;
  error_status_ = status;
  error_message_ = std::move(message);
  return state_;
}

RequestReader::State RequestReader::feed(std::string_view data) {
  if (state_ == State::kError) return state_;
  buffer_.append(data.data(), data.size());
  if (state_ == State::kComplete) return state_;
  return advance();
}

HttpRequest RequestReader::take() {
  HttpRequest out = std::move(request_);
  request_ = HttpRequest();
  buffer_.erase(0, pos_);
  pos_ = 0;
  scan_ = 0;
  head_done_ = false;
  chunked_ = false;
  content_length_ = 0;
  chunk_state_ = ChunkState::kSize;
  chunk_remaining_ = 0;
  trailer_bytes_ = 0;
  if (state_ == State::kComplete) {
    state_ = State::kNeedMore;
    advance();
  }
  return out;
}

RequestReader::State RequestReader::advance() {
  if (!head_done_) {
    // Ignore empty lines before the request line (RFC 9112 section 2.2).
    while (buffer_.size() - pos_ >= 2 && buffer_[pos_] == '\r' && buffer_[pos_ + 1] == '\n') pos_ += 2;
    if (pos_ > limits_.max_head_bytes) return fail(400, "too many empty lines before the request");
    if (scan_ < pos_) scan_ = pos_;
    const size_t end = buffer_.find("\r\n\r\n", scan_);
    if (end == std::string::npos) {
      if (buffer_.size() - pos_ > limits_.max_head_bytes) return fail(431, "request header section too large");
      scan_ = buffer_.size() >= 3 ? std::max(pos_, buffer_.size() - 3) : pos_;
      return State::kNeedMore;
    }
    if (end + 4 - pos_ > limits_.max_head_bytes) return fail(431, "request header section too large");
    const std::string_view head(buffer_.data() + pos_, end + 2 - pos_);  // lines, each ending in CRLF
    if (!parse_head(head)) return state_;
    pos_ = end + 4;
    head_done_ = true;
  }

  if (chunked_) return parse_chunked();

  if (buffer_.size() - pos_ < content_length_) return State::kNeedMore;
  request_.body.assign(buffer_, pos_, content_length_);
  pos_ += content_length_;
  state_ = State::kComplete;
  return state_;
}

bool RequestReader::parse_head(std::string_view head) {
  // Split into lines; every line ends in CRLF, and CR or LF anywhere else is an error.
  std::vector<std::string_view> lines;
  size_t start = 0;
  for (size_t i = 0; i < head.size(); ++i) {
    const char c = head[i];
    if (c == '\r') {
      if (i + 1 >= head.size() || head[i + 1] != '\n') {
        fail(400, "bare CR in request head");
        return false;
      }
      lines.push_back(head.substr(start, i - start));
      ++i;
      start = i + 1;
    } else if (c == '\n') {
      fail(400, "bare LF in request head");
      return false;
    }
  }
  if (lines.empty()) {
    fail(400, "empty request");
    return false;
  }

  // Request line: method SP request-target SP HTTP-version.
  const std::string_view line = lines[0];
  const size_t sp1 = line.find(' ');
  const size_t sp2 = sp1 == std::string_view::npos ? sp1 : line.find(' ', sp1 + 1);
  if (sp1 == std::string_view::npos || sp2 == std::string_view::npos || line.find(' ', sp2 + 1) != std::string_view::npos) {
    fail(400, "malformed request line");
    return false;
  }
  const std::string_view method = line.substr(0, sp1);
  const std::string_view target = line.substr(sp1 + 1, sp2 - sp1 - 1);
  const std::string_view version = line.substr(sp2 + 1);
  if (!is_token(method)) {
    fail(400, "invalid method");
    return false;
  }
  if (target.empty()) {
    fail(400, "empty request target");
    return false;
  }
  for (char c : target) {
    const unsigned char u = static_cast<unsigned char>(c);
    if (u <= 0x20 || u >= 0x7F) {
      fail(400, "invalid character in request target");
      return false;
    }
  }
  if (version.size() != 8 || version.compare(0, 5, "HTTP/") != 0 || version[6] != '.' || version[5] < '0' ||
      version[5] > '9' || version[7] < '0' || version[7] > '9') {
    fail(400, "malformed HTTP version");
    return false;
  }
  if (version[5] != '1') {
    fail(505, "only HTTP/1.x is supported");
    return false;
  }
  request_.method.assign(method);
  request_.target.assign(target);
  request_.version_minor = version[7] - '0';
  if (request_.version_minor > 1) request_.version_minor = 1;

  // Target forms: origin-form ("/path?query"), absolute-form ("http://host/path"), asterisk.
  std::string_view path_and_query;
  if (target[0] == '/') {
    path_and_query = target;
  } else if (target == "*") {
    path_and_query = "*";
  } else {
    const size_t scheme_end = target.find("://");
    if (scheme_end == std::string_view::npos ||
        !(iequals(target.substr(0, scheme_end), "http") || iequals(target.substr(0, scheme_end), "https"))) {
      fail(400, "unsupported request target form");
      return false;
    }
    const size_t slash = target.find('/', scheme_end + 3);
    path_and_query = slash == std::string_view::npos ? std::string_view("/") : target.substr(slash);
  }
  const size_t q = path_and_query.find('?');
  if (q == std::string_view::npos) {
    request_.path.assign(path_and_query);
  } else {
    request_.path.assign(path_and_query.substr(0, q));
    request_.query.assign(path_and_query.substr(q + 1));
  }

  // Header fields.
  if (lines.size() - 1 > limits_.max_header_count) {
    fail(431, "too many header fields");
    return false;
  }
  for (size_t i = 1; i < lines.size(); ++i) {
    const std::string_view f = lines[i];
    if (f.empty()) continue;  // cannot happen (the head ends at the first empty line)
    if (f[0] == ' ' || f[0] == '\t') {
      fail(400, "obsolete line folding is not allowed");
      return false;
    }
    const size_t colon = f.find(':');
    if (colon == std::string_view::npos || colon == 0) {
      fail(400, "malformed header field");
      return false;
    }
    const std::string_view name = f.substr(0, colon);
    if (!is_token(name)) {
      fail(400, "invalid header field name");  // also covers whitespace before the colon
      return false;
    }
    const std::string_view value = trim_ows(f.substr(colon + 1));
    for (char c : value) {
      if (!is_field_char(static_cast<unsigned char>(c))) {
        fail(400, "invalid character in header field value");
        return false;
      }
    }
    std::string lname(name);
    for (char& c : lname) c = lower(c);
    request_.headers.emplace_back(std::move(lname), std::string(value));
  }

  // Semantics.
  int host_count = 0;
  bool have_length = false, have_te = false, close = false, keep_alive_token = false;
  size_t length = 0;
  for (const auto& h : request_.headers) {
    const std::string& name = h.first;
    const std::string& value = h.second;
    if (name == "host") {
      ++host_count;
    } else if (name == "content-length") {
      const auto items = split_list(value);
      if (items.empty()) {
        fail(400, "empty Content-Length");
        return false;
      }
      for (std::string_view item : items) {
        size_t v = 0;
        for (char c : item) {
          if (c < '0' || c > '9') {
            fail(400, "invalid Content-Length");
            return false;
          }
          const size_t d = static_cast<size_t>(c - '0');
          if (d > limits_.max_body_bytes || v > (limits_.max_body_bytes - d) / 10) {
            fail(413, "request body too large");
            return false;
          }
          v = v * 10 + d;
        }
        if (have_length && v != length) {
          fail(400, "conflicting Content-Length values");
          return false;
        }
        have_length = true;
        length = v;
      }
    } else if (name == "transfer-encoding") {
      const auto items = split_list(value);
      for (std::string_view item : items) {
        if (!iequals(item, "chunked") || have_te) {
          fail(501, "unsupported transfer coding");
          return false;
        }
        have_te = true;
      }
      if (items.empty()) {
        fail(400, "empty Transfer-Encoding");
        return false;
      }
    } else if (name == "connection") {
      for (std::string_view item : split_list(value)) {
        if (iequals(item, "close")) close = true;
        else if (iequals(item, "keep-alive")) keep_alive_token = true;
      }
    } else if (name == "expect") {
      if (!iequals(value, "100-continue")) {
        fail(417, "unsupported expectation");
        return false;
      }
      request_.expect_continue = request_.version_minor >= 1;
    }
  }
  if (request_.version_minor >= 1 && host_count != 1) {
    fail(400, host_count == 0 ? "missing Host header" : "multiple Host headers");
    return false;
  }
  if (have_te && have_length) {
    fail(400, "both Content-Length and Transfer-Encoding");
    return false;
  }
  if (have_te && request_.version_minor == 0) {
    fail(400, "Transfer-Encoding in an HTTP/1.0 request");
    return false;
  }
  if (have_length && length > limits_.max_body_bytes) {
    fail(413, "request body too large");
    return false;
  }
  chunked_ = have_te;
  content_length_ = have_length ? length : 0;
  request_.keep_alive = !close && (request_.version_minor >= 1 || keep_alive_token);
  if (!chunked_ && content_length_ == 0) request_.expect_continue = false;
  return true;
}

RequestReader::State RequestReader::parse_chunked() {
  constexpr size_t kMaxChunkLine = 4096;
  for (;;) {
    switch (chunk_state_) {
      case ChunkState::kSize: {
        const size_t eol = buffer_.find("\r\n", pos_);
        if (eol == std::string::npos) {
          if (buffer_.size() - pos_ > kMaxChunkLine) return fail(400, "chunk size line too long");
          return State::kNeedMore;
        }
        if (eol - pos_ > kMaxChunkLine) return fail(400, "chunk size line too long");
        const std::string_view line(buffer_.data() + pos_, eol - pos_);
        size_t i = 0, size = 0;
        while (i < line.size() && hex_digit(line[i]) >= 0) {
          const size_t d = static_cast<size_t>(hex_digit(line[i]));
          if (d > limits_.max_body_bytes || size > (limits_.max_body_bytes - d) / 16) return fail(413, "request body too large");
          size = size * 16 + d;
          ++i;
        }
        if (i == 0) return fail(400, "invalid chunk size");
        // Optional chunk extensions: BWS ";" ...; ignored, but must be clean.
        std::string_view rest = line.substr(i);
        while (!rest.empty() && (rest.front() == ' ' || rest.front() == '\t')) rest.remove_prefix(1);
        if (!rest.empty()) {
          if (rest.front() != ';') return fail(400, "invalid chunk size line");
          for (char c : rest) {
            const unsigned char u = static_cast<unsigned char>(c);
            if (u < 0x20 && u != '\t') return fail(400, "invalid character in chunk extension");
            if (u == 0x7F) return fail(400, "invalid character in chunk extension");
          }
        }
        if (request_.body.size() + size > limits_.max_body_bytes) return fail(413, "request body too large");
        pos_ = eol + 2;
        if (size == 0) {
          chunk_state_ = ChunkState::kTrailers;
        } else {
          chunk_remaining_ = size;
          chunk_state_ = ChunkState::kData;
        }
        break;
      }
      case ChunkState::kData: {
        const size_t avail = buffer_.size() - pos_;
        const size_t n = avail < chunk_remaining_ ? avail : chunk_remaining_;
        request_.body.append(buffer_, pos_, n);
        pos_ += n;
        chunk_remaining_ -= n;
        // Drop consumed bytes now and then so a large body is not held twice.
        if (pos_ >= (1u << 20)) {
          buffer_.erase(0, pos_);
          pos_ = 0;
        }
        if (chunk_remaining_ > 0) return State::kNeedMore;
        chunk_state_ = ChunkState::kDataEnd;
        break;
      }
      case ChunkState::kDataEnd: {
        if (buffer_.size() - pos_ < 2) return State::kNeedMore;
        if (buffer_[pos_] != '\r' || buffer_[pos_ + 1] != '\n') return fail(400, "missing CRLF after chunk data");
        pos_ += 2;
        chunk_state_ = ChunkState::kSize;
        break;
      }
      case ChunkState::kTrailers: {
        const size_t eol = buffer_.find("\r\n", pos_);
        if (eol == std::string::npos) {
          if (trailer_bytes_ + (buffer_.size() - pos_) > limits_.max_head_bytes)
            return fail(431, "trailer section too large");
          return State::kNeedMore;
        }
        const std::string_view line(buffer_.data() + pos_, eol - pos_);
        trailer_bytes_ += line.size() + 2;
        if (trailer_bytes_ > limits_.max_head_bytes) return fail(431, "trailer section too large");
        pos_ = eol + 2;
        if (line.empty()) {
          chunk_state_ = ChunkState::kDone;
          state_ = State::kComplete;
          return state_;
        }
        // Trailer fields are discarded, but must be well-formed.
        const size_t colon = line.find(':');
        if (colon == std::string_view::npos || !is_token(line.substr(0, colon))) return fail(400, "malformed trailer field");
        for (char c : line.substr(colon + 1))
          if (!is_field_char(static_cast<unsigned char>(c))) return fail(400, "invalid character in trailer field");
        break;
      }
      case ChunkState::kDone:
        state_ = State::kComplete;
        return state_;
    }
  }
}

const char* reason_phrase(int status) {
  switch (status) {
    case 100: return "Continue";
    case 200: return "OK";
    case 204: return "No Content";
    case 400: return "Bad Request";
    case 401: return "Unauthorized";
    case 403: return "Forbidden";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 408: return "Request Timeout";
    case 411: return "Length Required";
    case 413: return "Content Too Large";
    case 415: return "Unsupported Media Type";
    case 417: return "Expectation Failed";
    case 422: return "Unprocessable Content";
    case 429: return "Too Many Requests";
    case 431: return "Request Header Fields Too Large";
    case 500: return "Internal Server Error";
    case 501: return "Not Implemented";
    case 503: return "Service Unavailable";
    case 504: return "Gateway Timeout";
    case 505: return "HTTP Version Not Supported";
    default: return "Unknown";
  }
}

std::string response_head(int status, const std::vector<std::pair<std::string, std::string>>& headers,
                          int version_minor) {
  std::string out = version_minor >= 1 ? "HTTP/1.1 " : "HTTP/1.0 ";
  out += std::to_string(status);
  out += ' ';
  out += reason_phrase(status);
  out += "\r\n";
  for (const auto& h : headers) {
    if (h.first.find_first_of("\r\n:") != std::string::npos || h.second.find_first_of("\r\n") != std::string::npos)
      continue;
    out += h.first;
    out += ": ";
    out += h.second;
    out += "\r\n";
  }
  out += "\r\n";
  return out;
}

const char kLastChunk[] = "0\r\n\r\n";

std::string chunk(std::string_view data) {
  if (data.empty()) return std::string();
  char size[32];
  std::snprintf(size, sizeof(size), "%zx\r\n", data.size());
  std::string out(size);
  out.append(data.data(), data.size());
  out += "\r\n";
  return out;
}

}  // namespace server
}  // namespace ts
