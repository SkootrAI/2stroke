// Getting image bytes out of an OpenAI image_url: data: URLs (RFC 2397, base64 only) and, when
// the operator enables it, plain http:// URLs. https:// is not supported: it needs a TLS
// library, and 2stroke links none.
#pragma once

#include <cstddef>
#include <string>
#include <string_view>

#include "core/status.h"

namespace ts {
namespace server {

// Standard base64 (RFC 4648 section 4) with optional '=' padding; no whitespace, no URL-safe
// alphabet. kInvalidArgument on bad input, kResourceExhausted if the output would exceed
// max_bytes.
Result<std::string> base64_decode(std::string_view in, size_t max_bytes);
std::string base64_encode(std::string_view in);

struct DataUrl {
  std::string media_type;  // e.g. "image/png" ("" if none given)
  std::string data;        // decoded bytes
};

// "data:[<mediatype>][;param=value]*;base64,<data>". Only base64 payloads are accepted.
Result<DataUrl> parse_data_url(std::string_view url, size_t max_bytes);

// GET over plain HTTP/1.0 ("http://host[:port]/path"). No redirects; only status 200 is
// accepted; the body is capped at max_bytes; the whole exchange is bounded by timeout_ms.
// "https://" fails with kUnimplemented.
Result<std::string> http_fetch(const std::string& url, size_t max_bytes, int timeout_ms);

}  // namespace server
}  // namespace ts
