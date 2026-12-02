// Stop strings on streamed text.
#include <algorithm>

#include "text/chat.h"

namespace ts {
namespace text {

StopStringMatcher::StopStringMatcher(std::vector<std::string> stops) {
  for (std::string& s : stops)
    if (!s.empty()) stops_.push_back(std::move(s));  // an empty stop string never matches
}

StopStringMatcher::Output StopStringMatcher::push(std::string_view text) {
  Output out;
  if (stopped_) {
    out.stopped = true;
    return out;
  }
  held_.append(text);
  // The earliest occurrence of any stop string wins; at the same position, the lower index.
  size_t best = std::string::npos;
  int best_index = -1;
  for (size_t k = 0; k < stops_.size(); ++k) {
    const size_t pos = held_.find(stops_[k]);
    if (pos != std::string::npos && pos < best) {
      best = pos;
      best_index = static_cast<int>(k);
    }
  }
  if (best_index >= 0) {
    out.text = held_.substr(0, best);
    out.stopped = true;
    out.stop_index = best_index;
    stopped_ = true;
    held_.clear();
    return out;
  }
  // Hold back the longest suffix that is a proper prefix of some stop string. Stop strings and
  // the incoming text are complete UTF-8, so the cut is always at a character boundary.
  size_t keep = 0;
  for (const std::string& stop : stops_) {
    const size_t max_len = std::min(stop.size() - 1, held_.size());
    for (size_t len = max_len; len > keep; --len) {
      if (held_.compare(held_.size() - len, len, stop, 0, len) == 0) {
        keep = len;
        break;
      }
    }
  }
  out.text = held_.substr(0, held_.size() - keep);
  held_.erase(0, held_.size() - keep);
  return out;
}

std::string StopStringMatcher::flush() {
  std::string out;
  if (!stopped_) out.swap(held_);
  held_.clear();
  return out;
}

}  // namespace text
}  // namespace ts
