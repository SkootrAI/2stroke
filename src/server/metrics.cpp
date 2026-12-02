#include "server/metrics.h"

#include <cstdio>

#include "server/json.h"

namespace ts {
namespace server {

namespace {

std::string num(double v) {
  // Prometheus accepts Go float syntax; the JSON shortest form is a subset.
  return json::format_double(v);
}

// Label values: backslash, double quote and newline are escaped.
std::string label(const std::string& v) {
  std::string out;
  for (char c : v) {
    if (c == '\\') out += "\\\\";
    else if (c == '"') out += "\\\"";
    else if (c == '\n') out += "\\n";
    else out.push_back(c);
  }
  return out;
}

void header(std::string* out, const char* name, const char* type, const char* help) {
  *out += "# HELP ";
  *out += name;
  *out += ' ';
  *out += help;
  *out += "\n# TYPE ";
  *out += name;
  *out += ' ';
  *out += type;
  *out += '\n';
}

void gauge(std::string* out, const char* name, const char* help, double v) {
  header(out, name, "gauge", help);
  *out += name;
  *out += ' ';
  *out += num(v);
  *out += '\n';
}

void counter(std::string* out, const char* name, const char* help, uint64_t v) {
  header(out, name, "counter", help);
  *out += name;
  *out += ' ';
  *out += std::to_string(v);
  *out += '\n';
}

}  // namespace

Histogram::Histogram(std::vector<double> bounds) : bounds_(std::move(bounds)), counts_(bounds_.size() + 1, 0) {}

void Histogram::observe(double value) {
  size_t i = 0;
  while (i < bounds_.size() && value > bounds_[i]) ++i;
  std::lock_guard<std::mutex> lock(mutex_);
  ++counts_[i];
  sum_ += value;
  ++count_;
}

uint64_t Histogram::count() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return count_;
}

double Histogram::sum() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return sum_;
}

void Histogram::render(const std::string& name, std::string* out) const {
  std::lock_guard<std::mutex> lock(mutex_);
  uint64_t cum = 0;
  for (size_t i = 0; i < bounds_.size(); ++i) {
    cum += counts_[i];
    *out += name + "_bucket{le=\"" + num(bounds_[i]) + "\"} " + std::to_string(cum) + "\n";
  }
  cum += counts_.back();
  *out += name + "_bucket{le=\"+Inf\"} " + std::to_string(cum) + "\n";
  *out += name + "_sum " + num(sum_) + "\n";
  *out += name + "_count " + std::to_string(count_) + "\n";
}

Metrics::Metrics()
    : ttft_({0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60}),
      itl_({0.001, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05, 0.1, 0.25, 0.5, 1}),
      e2e_({0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600}) {}

void Metrics::count_http(const std::string& route, int status) {
  std::lock_guard<std::mutex> lock(mutex_);
  ++http_[{route, status}];
}

void Metrics::add_tokens(uint64_t prompt, uint64_t completion) {
  prompt_tokens_.fetch_add(prompt);
  completion_tokens_.fetch_add(completion);
}

void Metrics::count_finish(const std::string& reason) {
  std::lock_guard<std::mutex> lock(mutex_);
  ++finish_[reason];
}

void Metrics::count_reasoning(const std::string& mode, bool budget) {
  std::lock_guard<std::mutex> lock(mutex_);
  ++reasoning_[{mode, budget}];
}

uint64_t Metrics::finishes(const std::string& reason) const {
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = finish_.find(reason);
  return it == finish_.end() ? 0 : it->second;
}

std::string Metrics::render(const GaugeValues& g) const {
  std::string out;
  if (!g.version.empty()) {
    header(&out, "twostroke_build_info", "gauge", "The 2stroke version of this server.");
    out += "twostroke_build_info{version=\"" + label(g.version) + "\"} 1\n";
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    header(&out, "twostroke_http_requests_total", "counter", "HTTP requests by route and status code.");
    for (const auto& kv : http_) {
      out += "twostroke_http_requests_total{route=\"" + label(kv.first.first) + "\",code=\"" +
             std::to_string(kv.first.second) + "\"} " + std::to_string(kv.second) + "\n";
    }
    header(&out, "twostroke_requests_finished_total", "counter",
           "Generation requests by finish reason (stop, length, tool_calls, cancelled, error).");
    for (const auto& kv : finish_)
      out += "twostroke_requests_finished_total{reason=\"" + label(kv.first) + "\"} " + std::to_string(kv.second) + "\n";
    header(&out, "twostroke_reasoning_requests_total", "counter",
           "Accepted chat requests by reasoning mode (on, off, hard-off) and whether they have a budget.");
    for (const auto& kv : reasoning_)
      out += "twostroke_reasoning_requests_total{mode=\"" + label(kv.first.first) + "\",budget=\"" +
             (kv.first.second ? "1" : "0") + "\"} " + std::to_string(kv.second) + "\n";
  }
  counter(&out, "twostroke_prompt_tokens_total", "Prompt tokens of finished requests.", prompt_tokens_.load());
  counter(&out, "twostroke_completion_tokens_total", "Generated tokens of finished requests.", completion_tokens_.load());
  counter(&out, "twostroke_client_disconnects_total", "Requests cancelled because the client went away.",
          disconnects_.load());
  counter(&out, "twostroke_reasoning_tokens_total", "Thinking-body tokens of finished chat requests.", g.reasoning_tokens);
  counter(&out, "twostroke_reasoning_forced_close_total", "Thinking segments a reasoning budget closed.",
          g.reasoning_forced_closes);
  counter(&out, "twostroke_spec_rounds_skipped_reasoning_total",
          "Speculative rounds not run because of a reasoning guard, forced close or budget.", g.spec_rounds_skipped_reasoning);
  header(&out, "twostroke_time_to_first_token_seconds", "histogram",
         "Time from receiving the request to the first generated token.");
  ttft_.render("twostroke_time_to_first_token_seconds", &out);
  header(&out, "twostroke_inter_token_latency_seconds", "histogram", "Time between consecutive generated tokens.");
  itl_.render("twostroke_inter_token_latency_seconds", &out);
  header(&out, "twostroke_request_duration_seconds", "histogram", "Time from receiving the request to its last byte.");
  e2e_.render("twostroke_request_duration_seconds", &out);
  gauge(&out, "twostroke_queue_depth", "Requests accepted by the engine and waiting for a slot.", g.queued_requests);
  gauge(&out, "twostroke_active_requests", "Requests the engine is running (prefill or decode).", g.active_requests);
  gauge(&out, "twostroke_open_connections", "Open HTTP connections.", g.open_connections);
  gauge(&out, "twostroke_streams_in_flight", "Generation requests the server is waiting on.", g.streams_in_flight);
  gauge(&out, "twostroke_decode_tokens_per_second", "Aggregate decode rate over the last seconds.",
        g.decode_tokens_per_s);
  gauge(&out, "twostroke_prefill_tokens_per_second", "Aggregate prefill rate over the last seconds.",
        g.prefill_tokens_per_s);
  gauge(&out, "twostroke_kv_blocks_used", "KV cache blocks in use.", g.kv_blocks_used);
  gauge(&out, "twostroke_kv_blocks_total", "KV cache blocks in total.", g.kv_blocks_total);
  return out;
}

}  // namespace server
}  // namespace ts
