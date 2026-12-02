// Server metrics in the Prometheus text exposition format (version 0.0.4). Thread-safe.
#pragma once

#include <atomic>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace ts {
namespace server {

// A cumulative histogram with fixed upper bounds (seconds or any unit).
class Histogram {
 public:
  explicit Histogram(std::vector<double> bounds);
  void observe(double value);
  // Appends "<name>_bucket{le=...}", "<name>_sum", "<name>_count" lines.
  void render(const std::string& name, std::string* out) const;
  uint64_t count() const;
  double sum() const;

 private:
  std::vector<double> bounds_;
  mutable std::mutex mutex_;
  std::vector<uint64_t> counts_;  // per bucket (non-cumulative), plus +Inf
  double sum_ = 0;
  uint64_t count_ = 0;
};

struct GaugeValues {
  int queued_requests = 0;
  int active_requests = 0;
  int open_connections = 0;
  int streams_in_flight = 0;
  double decode_tokens_per_s = 0;
  double prefill_tokens_per_s = 0;
  int kv_blocks_used = 0;
  int kv_blocks_total = 0;
  uint64_t reasoning_forced_closes = 0;
  uint64_t reasoning_tokens = 0;
  uint64_t spec_rounds_skipped_reasoning = 0;
  std::string version;  // twostroke_build_info; empty: not shown
};

class Metrics {
 public:
  Metrics();

  // One finished HTTP request: route label (e.g. "/v1/chat/completions" or "other") and status.
  void count_http(const std::string& route, int status);
  void add_tokens(uint64_t prompt, uint64_t completion);
  void count_finish(const std::string& reason);  // stop, length, tool_calls, cancelled, error
  // One accepted chat request: reasoning mode (on, off, hard-off) and whether it has a budget.
  void count_reasoning(const std::string& mode, bool budget);
  void count_disconnect() { disconnects_.fetch_add(1); }
  void observe_ttft(double seconds) { ttft_.observe(seconds); }
  void observe_inter_token(double seconds) { itl_.observe(seconds); }
  void observe_request(double seconds) { e2e_.observe(seconds); }
  void stream_started() { streams_.fetch_add(1); }
  void stream_ended() { streams_.fetch_sub(1); }
  int streams_in_flight() const { return streams_.load(); }

  uint64_t prompt_tokens() const { return prompt_tokens_.load(); }
  uint64_t completion_tokens() const { return completion_tokens_.load(); }
  uint64_t disconnects() const { return disconnects_.load(); }
  uint64_t finishes(const std::string& reason) const;
  const Histogram& ttft() const { return ttft_; }
  const Histogram& inter_token() const { return itl_; }

  std::string render(const GaugeValues& gauges) const;

 private:
  mutable std::mutex mutex_;
  std::map<std::pair<std::string, int>, uint64_t> http_;
  std::map<std::string, uint64_t> finish_;
  std::map<std::pair<std::string, bool>, uint64_t> reasoning_;
  std::atomic<uint64_t> prompt_tokens_{0};
  std::atomic<uint64_t> completion_tokens_{0};
  std::atomic<uint64_t> disconnects_{0};
  std::atomic<int> streams_{0};
  Histogram ttft_;
  Histogram itl_;
  Histogram e2e_;
};

}  // namespace server
}  // namespace ts
