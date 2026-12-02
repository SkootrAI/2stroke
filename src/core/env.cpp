#include "core/env.h"

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>

#include "core/log.h"

namespace ts {
namespace {

std::string lower(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) out += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return out;
}

std::string_view trim(std::string_view s) {
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
  return s;
}

}  // namespace

Result<int64_t> parse_int64(std::string_view text) {
  const std::string s(trim(text));
  if (s.empty()) return invalid_argument("empty integer");
  errno = 0;
  char* end = nullptr;
  const long long v = std::strtoll(s.c_str(), &end, 10);
  if (errno == ERANGE) return out_of_range("integer out of range: '%s'", s.c_str());
  if (end != s.c_str() + s.size()) return invalid_argument("not an integer: '%s'", s.c_str());
  return static_cast<int64_t>(v);
}

Result<double> parse_double(std::string_view text) {
  const std::string s(trim(text));
  if (s.empty()) return invalid_argument("empty number");
  errno = 0;
  char* end = nullptr;
  const double v = std::strtod(s.c_str(), &end);
  if (errno == ERANGE && std::isinf(v)) return out_of_range("number out of range: '%s'", s.c_str());
  if (end != s.c_str() + s.size()) return invalid_argument("not a number: '%s'", s.c_str());
  return v;
}

Result<bool> parse_bool(std::string_view text) {
  const std::string s = lower(trim(text));
  if (s == "1" || s == "true" || s == "yes" || s == "on") return true;
  if (s == "0" || s == "false" || s == "no" || s == "off") return false;
  return invalid_argument("not a boolean: '%s'", s.c_str());
}

Result<int64_t> parse_size(std::string_view text) {
  std::string_view s = trim(text);
  size_t digits = 0;
  while (digits < s.size() && std::isdigit(static_cast<unsigned char>(s[digits]))) ++digits;
  if (digits == 0) return invalid_argument("not a size: '%.*s'", static_cast<int>(s.size()), s.data());
  TS_ASSIGN_OR_RETURN(int64_t n, parse_int64(s.substr(0, digits)));
  const std::string unit = lower(trim(s.substr(digits)));
  int shift = 0;
  if (unit.empty() || unit == "b") shift = 0;
  else if (unit == "k" || unit == "kb" || unit == "kib") shift = 10;
  else if (unit == "m" || unit == "mb" || unit == "mib") shift = 20;
  else if (unit == "g" || unit == "gb" || unit == "gib") shift = 30;
  else if (unit == "t" || unit == "tb" || unit == "tib") shift = 40;
  else return invalid_argument("unknown size unit: '%s'", unit.c_str());
  if (shift > 0 && n > (INT64_MAX >> shift)) return out_of_range("size too large");
  return n << shift;
}

std::optional<std::string> env_get(const char* name) {
  const char* v = std::getenv(name);
  if (!v) return std::nullopt;
  return std::string(v);
}

std::string env_string(const char* name, const std::string& fallback) {
  auto v = env_get(name);
  return v ? *v : fallback;
}

int64_t env_int(const char* name, int64_t fallback) {
  auto v = env_get(name);
  if (!v) return fallback;
  auto r = parse_int64(*v);
  if (!r) {
    TS_LOG_WARN("ignoring %s: %s", name, r.status().to_string().c_str());
    return fallback;
  }
  return *r;
}

double env_double(const char* name, double fallback) {
  auto v = env_get(name);
  if (!v) return fallback;
  auto r = parse_double(*v);
  if (!r) {
    TS_LOG_WARN("ignoring %s: %s", name, r.status().to_string().c_str());
    return fallback;
  }
  return *r;
}

bool env_bool(const char* name, bool fallback) {
  auto v = env_get(name);
  if (!v) return fallback;
  auto r = parse_bool(*v);
  if (!r) {
    TS_LOG_WARN("ignoring %s: %s", name, r.status().to_string().c_str());
    return fallback;
  }
  return *r;
}

Result<Config> Config::from_args(int argc, const char* const* argv) {
  Config cfg;
  for (int i = 1; i < argc; ++i) {
    std::string_view arg(argv[i]);
    if (arg.size() < 3 || arg.substr(0, 2) != "--") {
      cfg.positional_.emplace_back(arg);
      continue;
    }
    arg.remove_prefix(2);
    const size_t eq = arg.find('=');
    if (eq != std::string_view::npos) {
      if (eq == 0) return invalid_argument("empty option name in '%s'", argv[i]);
      cfg.values_[std::string(arg.substr(0, eq))] = std::string(arg.substr(eq + 1));
    } else if (i + 1 < argc && std::string_view(argv[i + 1]).substr(0, 2) != "--") {
      cfg.values_[std::string(arg)] = argv[++i];
    } else {
      cfg.values_[std::string(arg)] = "true";
    }
  }
  return cfg;
}

std::optional<std::string> Config::get(const std::string& key) const {
  auto it = values_.find(key);
  if (it == values_.end()) return std::nullopt;
  return it->second;
}

std::string Config::get_string(const std::string& key, const std::string& fallback) const {
  auto v = get(key);
  return v ? *v : fallback;
}

Result<int64_t> Config::get_int(const std::string& key, int64_t fallback) const {
  auto v = get(key);
  if (!v) return fallback;
  auto r = parse_int64(*v);
  if (!r) return r.status().with_context("--" + key);
  return r;
}

Result<double> Config::get_double(const std::string& key, double fallback) const {
  auto v = get(key);
  if (!v) return fallback;
  auto r = parse_double(*v);
  if (!r) return r.status().with_context("--" + key);
  return r;
}

Result<bool> Config::get_bool(const std::string& key, bool fallback) const {
  auto v = get(key);
  if (!v) return fallback;
  auto r = parse_bool(*v);
  if (!r) return r.status().with_context("--" + key);
  return r;
}

}  // namespace ts
