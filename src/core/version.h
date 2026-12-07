// The 2stroke version: YYYY.MM.DD, with a letter from 'b' for a later release on the same day.
// This is the only place to edit for a release. Stored without the leading 'v'. CMake's project version cannot
// hold the letter and is not user-facing.
#pragma once

#include <cstdio>
#include <cstring>

namespace ts {

inline constexpr const char kVersion[] = "2026.12.07b";

// True (and prints "<tool> v<version>") when --version is the only argument.
inline bool print_version(int argc, char** argv, const char* tool) {
  if (argc != 2 || std::strcmp(argv[1], "--version") != 0) return false;
  std::printf("%s v%s\n", tool, kVersion);
  return true;
}

}  // namespace ts
