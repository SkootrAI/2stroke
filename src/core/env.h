// Environment-variable and configuration helpers.
//
// Strict parsers (parse_int64 / parse_double / parse_bool) reject trailing junk and overflow.
// env_* helpers return the default when the variable is unset, and log a warning and return the
// default when it is set but malformed.
//
// Config is a flat string map built from "--key=value" / "--key value" / "--flag" command-line
// arguments; values are parsed on access.
#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/status.h"

namespace ts {

Result<int64_t> parse_int64(std::string_view text);
Result<double> parse_double(std::string_view text);
// true: 1/true/yes/on, false: 0/false/no/off (case-insensitive).
Result<bool> parse_bool(std::string_view text);
// "123", "64k", "512M", "2G" (binary units, also "KiB"/"MiB"/"GiB") -> bytes.
Result<int64_t> parse_size(std::string_view text);

std::optional<std::string> env_get(const char* name);
std::string env_string(const char* name, const std::string& fallback);
int64_t env_int(const char* name, int64_t fallback);
double env_double(const char* name, double fallback);
bool env_bool(const char* name, bool fallback);

class Config {
 public:
  Config() = default;

  // Parses argv[1..]. "--key=value", "--key value" (when the next arg does not start with "--"),
  // and "--flag" (value "true"). Non-option arguments are collected in positional().
  static Result<Config> from_args(int argc, const char* const* argv);

  void set(const std::string& key, const std::string& value) { values_[key] = value; }
  bool has(const std::string& key) const { return values_.count(key) != 0; }
  std::optional<std::string> get(const std::string& key) const;

  std::string get_string(const std::string& key, const std::string& fallback) const;
  // These return an error if the key is present but malformed (so typos in values are not silent).
  Result<int64_t> get_int(const std::string& key, int64_t fallback) const;
  Result<double> get_double(const std::string& key, double fallback) const;
  Result<bool> get_bool(const std::string& key, bool fallback) const;

  const std::vector<std::string>& positional() const { return positional_; }
  const std::map<std::string, std::string>& values() const { return values_; }

 private:
  std::map<std::string, std::string> values_;
  std::vector<std::string> positional_;
};

}  // namespace ts
