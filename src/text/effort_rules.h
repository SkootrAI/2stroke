// The thinking-effort values a chat format takes, as data. Header-only (the request parser uses it without the text
// library).
#pragma once

#include <string>
#include <vector>

namespace ts {
namespace text {

struct EffortRules {
  struct Level {
    const char* name;
    double value;
  };
  std::vector<Level> levels;          // the names a request may send, lowercase, in the order errors list them
  const char* off = "none";           // the level an off request renders as
  const char* default_level = "high"; // when nothing is set
  double max_number = 0.99;           // numbers in [0, max_number] are accepted
  const char* max_number_text = "0.99";

  const Level* find(const std::string& name) const {
    for (const Level& l : levels)
      if (name == l.name) return &l;
    return nullptr;
  }
  // "none, minimal, ..., max or a number in [0, 0.99]"
  std::string allowed() const {
    std::string s;
    for (const Level& l : levels) s += (s.empty() ? "" : ", ") + std::string(l.name);
    return s + " or a number in [0, " + max_number_text + "]";
  }
};

// Inkling 2 (render() has the same levels).
inline const EffortRules& inkling_effort_rules() {
  static const EffortRules rules = [] {
    EffortRules r;
    r.levels = {{"none", 0.0}, {"minimal", 0.1}, {"low", 0.2}, {"medium", 0.7},
                {"high", 0.9}, {"xhigh", 0.99},  {"max", 0.99}};
    return r;
  }();
  return rules;
}

}  // namespace text
}  // namespace ts
