#include "engine/mock_engine.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <map>
#include <mutex>
#include <thread>

#include "core/log.h"
#include "core/timer.h"
#include "engine/reasoning_tracker.h"

namespace ts {
namespace engine {
namespace {

constexpr TokenId kMessageModel = 200001;
constexpr TokenId kContentText = 200004;
constexpr TokenId kContentThinking = 200008;
constexpr TokenId kEndMessage = 200010;
constexpr TokenId kFirstMockId = 1000;

const std::vector<std::string>& mock_pieces() {
  static const std::vector<std::string> pieces = {
      // reasoning
      "The", " user", " wants", " a", " streamed", " reply", ".",
      // answer; "é" (C3 A9) and the scooter emoji (F0 9F 9B B5) are split across tokens
      "Hello", "!", " This", " is", " the", " 2stroke", " mock", " engine", ",", " streaming", " one", " token",
      " at", " a", " time", " from", " a", " caf", "\xC3", "\xA9", " on", " a", " scooter", " \xF0\x9F", "\x9B\xB5",
      "."};
  return pieces;
}

struct SpecialName {
  TokenId id;
  const char* text;
};
const SpecialName kSpecials[] = {
    {199999, "<|endoftext|>"},       {200000, "<|message_user|>"},
    {200001, "<|message_model|>"},   {200002, "<|message_system|>"},
    {200003, "<|message_tool|>"},    {200004, "<|content_text|>"},
    {200005, "<|content_image|>"},   {200006, "<|content_model_end_sampling|>"},
    {200008, "<|content_thinking|>"}, {200010, "<|end_message|>"},
    {200022, "<|content_tool_error|>"}, {200049, "<|content_invoke_tool_json|>"},
};

int64_t ms_to_ns(double ms) { return static_cast<int64_t>(ms * 1e6); }
double ns_to_ms(int64_t ns) { return static_cast<double>(ns) * 1e-6; }

}  // namespace

const std::vector<TokenId>& MockEngine::default_script() {
  static const std::vector<TokenId> script = [] {
    std::vector<TokenId> s;
    const TokenId reasoning_pieces = 7;
    s.push_back(kMessageModel);
    s.push_back(kContentThinking);
    for (TokenId i = 0; i < reasoning_pieces; ++i) s.push_back(kFirstMockId + i);
    s.push_back(kEndMessage);
    s.push_back(kMessageModel);
    s.push_back(kContentText);
    for (TokenId i = reasoning_pieces; i < static_cast<TokenId>(mock_pieces().size()); ++i)
      s.push_back(kFirstMockId + i);
    s.push_back(kEndMessage);
    s.push_back(kEndOfTurn);
    return s;
  }();
  return script;
}

std::string MockEngine::token_text(TokenId id) {
  for (const auto& s : kSpecials)
    if (s.id == id) return s.text;
  const auto& pieces = mock_pieces();
  if (id >= kFirstMockId && id < kFirstMockId + static_cast<TokenId>(pieces.size()))
    return pieces[static_cast<size_t>(id - kFirstMockId)];
  return std::string();
}

bool MockEngine::is_special(TokenId id) {
  for (const auto& s : kSpecials)
    if (s.id == id) return true;
  return false;
}

struct MockEngine::Impl {
  struct Live {
    RequestId id = 0;
    Request request;
    std::shared_ptr<EventQueue> queue;
    int cap = 0;                 // context cap
    int64_t submit_ns = 0;
    int64_t start_ns = 0;        // admitted (prefill starts)
    int64_t first_token_ns = 0;
    int64_t last_token_ns = 0;
    int64_t due_ns = 0;          // next token due
    bool admitted = false;
    bool cancelled = false;
    std::vector<TokenId> reply;  // the script
    size_t step = 0;             // index into the reply
    ReasoningTracker rt;         // segments, counts and the reasoning steps
    bool forcing = false;        // inside a forced close
    int generated = 0;
  };

  explicit Impl(MockEngineOptions o) : options(std::move(o)) {
    info.id = options.model_id;
    info.max_context = options.max_context;
    info.vocab_size = 201024;
    info.end_of_turn = kEndOfTurn;
    info.supports_images = true;
    info.message_model = kMessageModel;
    info.content_text = kContentText;
    info.content_thinking = kContentThinking;
    info.end_message = kEndMessage;
    worker = std::thread([this] { run(); });
  }

  MockEngineOptions options;
  ModelInfo info;

  // Called with the lock held.
  int64_t clock() const { return options.virtual_time ? virtual_now : now_ns(); }
  int64_t virtual_now = 1;  // 0 means "not yet" in Live

  mutable std::mutex mutex;
  std::condition_variable cv;
  std::map<RequestId, Live> live;  // ordered by id = submit order (FIFO admission)
  RequestId next_id = 1;
  bool stopping = false;
  bool faulted = false;
  std::string fault_message;
  std::mutex join_mutex;  // serializes concurrent shutdown() calls
  std::thread worker;

  // stats
  uint64_t total_requests = 0, total_prompt = 0, total_generated = 0, finished_with_token = 0;
  uint64_t total_reasoning = 0, forced_closes = 0;
  double sum_ttft_ms = 0;
  std::deque<int64_t> recent_tokens;  // emission times, last ~2 s
  std::deque<std::pair<int64_t, int>> recent_prefill;  // (time, prompt tokens)

  std::vector<TokenId> reply_for(const Request& r) const {
    if (options.echo_prompt) return r.prompt;
    if (options.script_for) {
      std::vector<TokenId> s = options.script_for(r);
      if (!s.empty()) return s;
    }
    return options.script.empty() ? MockEngine::default_script() : options.script;
  }

  // Drops the rest of the script's thinking segment, its <|end_message|> included; an end of turn stays.
  static void skip_segment(Live& r) {
    while (r.step < r.reply.size() && !ReasoningTracker::is_end_of_turn(r.reply[r.step]))
      if (r.reply[r.step++] == kEndMessage) return;
  }
  static void skip_message_model(Live& r) {
    if (r.step < r.reply.size() && r.reply[r.step] == kMessageModel) ++r.step;
  }

  // The next reply token under the request's reasoning controls (see mock_engine.h). False: the script ran out.
  static bool next_token(Live& r, TokenId* out) {
    const ReasoningStep st = r.rt.next_step();
    if (st.kind == ReasoningStep::Kind::kForce) {
      if (!r.forcing) {
        skip_segment(r);
        skip_message_model(r);
      }
      r.forcing = true;
      *out = st.force;
      return true;
    }
    r.forcing = false;
    while (r.step < r.reply.size()) {
      const TokenId t = r.reply[r.step];
      if (r.rt.allows(t)) {
        ++r.step;
        *out = t;
        return true;
      }
      if (t == kContentThinking) {  // banned
        ++r.step;
        skip_segment(r);
        if (r.rt.state() == ReasoningTracker::State::kHeader) skip_message_model(r);
        continue;
      }
      // Not in the header guard's allow set.
      if (r.rt.state() != ReasoningTracker::State::kBetween) ++r.step;
      *out = st.allow[0];
      return true;
    }
    return false;
  }

  Result<RequestHandle> submit(Request req) {
    TS_RETURN_IF_ERROR(validate_sampling(req.sampling));
    if (req.prompt.empty()) return invalid_argument("empty prompt");
    if (req.reasoning.budget_tokens < 0) return invalid_argument("negative reasoning budget");
    int cap = req.max_context > 0 ? std::min(req.max_context, options.max_context) : options.max_context;
    if (static_cast<int64_t>(req.prompt.size()) >= cap)
      return invalid_argument("prompt has %zu tokens; the context cap is %d", req.prompt.size(), cap);
    for (TokenId id : req.prompt)
      if (id < 0 || id >= info.vocab_size) return invalid_argument("prompt token id %d out of range", id);

    RequestHandle handle;
    std::lock_guard<std::mutex> lock(mutex);
    if (stopping) return unavailable("engine is shutting down");
    if (faulted) return internal_error("mock engine faulted: %s", fault_message.c_str());
    size_t queued = 0;
    for (const auto& kv : live)
      if (!kv.second.admitted) ++queued;
    if (queued >= static_cast<size_t>(options.max_queued)) return resource_exhausted("request queue is full");

    handle.id = next_id++;
    Live r;
    r.id = handle.id;
    r.cap = cap;
    r.submit_ns = clock();
    if (!req.on_event) {
      r.queue = std::make_shared<EventQueue>();
      handle.events = r.queue;
    }
    r.reply = reply_for(req);
    r.rt = ReasoningTracker::for_spec(req.reasoning);
    if (req.reasoning.chat && !req.sampling.ignore_eos) req.sampling.stop_ids.push_back(reply_ids::kEndOfText);
    r.request = std::move(req);
    ++total_requests;
    total_prompt += r.request.prompt.size();
    live.emplace(handle.id, std::move(r));
    cv.notify_all();
    return handle;
  }

  void cancel(RequestId id) {
    std::lock_guard<std::mutex> lock(mutex);
    auto it = live.find(id);
    if (it == live.end()) return;
    it->second.cancelled = true;
    cv.notify_all();
  }

  void shutdown() {
    std::lock_guard<std::mutex> join_lock(join_mutex);
    {
      std::lock_guard<std::mutex> lock(mutex);
      if (stopping && !worker.joinable()) return;
      stopping = true;
      for (auto& kv : live) kv.second.cancelled = true;
    }
    cv.notify_all();
    if (worker.joinable()) worker.join();
  }

  static void deliver(const Live& r, Event ev) {
    ev.request = r.id;
    if (r.request.on_event) {
      r.request.on_event(ev);
    } else {
      r.queue->push(std::move(ev));
    }
  }

  Event finished_event(const Live& r, FinishReason reason, TokenId stop_token, int64_t now) const {
    Event ev;
    ev.type = Event::Type::kFinished;
    ev.finish_reason = reason;
    ev.stop_token = stop_token;
    Usage& u = ev.usage;
    u.prompt_tokens = static_cast<int>(r.request.prompt.size());
    u.completion_tokens = r.generated;
    if (r.request.reasoning.chat || r.rt.controls()) {
      u.reasoning_tokens = r.rt.body_tokens();
      u.reasoning_budget_hit = r.rt.budget_hit();
    }
    u.queue_ms = r.admitted ? ns_to_ms(r.start_ns - r.submit_ns) : ns_to_ms(now - r.submit_ns);
    u.time_to_first_token_ms = r.first_token_ns ? ns_to_ms(r.first_token_ns - r.submit_ns) : 0.0;
    u.total_ms = ns_to_ms(now - r.submit_ns);
    if (r.generated > 1 && r.last_token_ns > r.first_token_ns)
      u.decode_tokens_per_s = (r.generated - 1) / (static_cast<double>(r.last_token_ns - r.first_token_ns) * 1e-9);
    return ev;
  }

  Event token_event(const Live& r, TokenId token) const {
    Event ev;
    ev.type = Event::Type::kToken;
    ev.token = token;
    if (r.request.sampling.logprobs) {
      // Deterministic, plausible-looking numbers: the chosen token is always the most likely.
      ev.logprob = -0.05f * static_cast<float>(r.generated % 7);
      for (int k = 0; k < r.request.sampling.top_logprobs; ++k) {
        TokenLogprob lp;
        lp.id = k == 0 ? token : kFirstMockId + ((token + k) % 997);
        lp.logprob = k == 0 ? ev.logprob : ev.logprob - 1.5f * static_cast<float>(k);
        ev.top_logprobs.push_back(lp);
      }
    }
    return ev;
  }

  // One pass: admit, emit due tokens / terminal events. Called with the lock held; releases it
  // around callbacks. Returns the next wake-up time (0: nothing scheduled).
  int64_t step(std::unique_lock<std::mutex>& lock) {
    const int64_t now = clock();

    // Admit in submit order while slots are free (cancelled ones are finished below anyway).
    int active = 0;
    for (const auto& kv : live)
      if (kv.second.admitted) ++active;
    for (auto& kv : live) {
      if (active >= options.max_active) break;
      Live& r = kv.second;
      if (r.admitted || r.cancelled) continue;
      r.admitted = true;
      r.start_ns = now;
      const double prefill_ms = 1e3 * static_cast<double>(r.request.prompt.size()) / options.prefill_tokens_per_s;
      r.due_ns = now + ms_to_ns(prefill_ms);
      recent_prefill.emplace_back(now, static_cast<int>(r.request.prompt.size()));
      ++active;
    }

    // Collect work for due requests, then deliver outside the lock.
    struct Out {
      RequestId id;
      Event event;
    };
    std::vector<Out> out;
    for (auto it = live.begin(); it != live.end();) {
      Live& r = it->second;
      bool finish = false;
      if (r.cancelled) {
        out.push_back({r.id, finished_event(r, FinishReason::kCancelled, -1, now)});
        finish = true;
      } else if (r.admitted && r.due_ns <= now && options.fail_after_tokens >= 0 &&
                 r.generated >= options.fail_after_tokens) {
        Event ev;
        ev.type = Event::Type::kError;
        ev.error = internal_error("mock engine: injected failure after %d tokens", r.generated);
        out.push_back({r.id, std::move(ev)});
        finish = true;
      } else if (r.admitted && r.due_ns <= now) {
        const auto& stops = r.request.sampling.stop_ids;
        TokenId t = -1;
        if (!next_token(r, &t)) {
          out.push_back({r.id, finished_event(r, FinishReason::kStop, -1, now)});
          finish = true;
        } else {
          (void)r.rt.advance(t);
          if ((t == kEndOfTurn && !r.request.sampling.ignore_eos) ||
              std::find(stops.begin(), stops.end(), t) != stops.end()) {
            out.push_back({r.id, finished_event(r, FinishReason::kStop, t, now)});
            finish = true;
          } else {
            out.push_back({r.id, token_event(r, t)});
            ++r.generated;
            ++total_generated;
            if (!r.first_token_ns) r.first_token_ns = now;
            r.last_token_ns = now;
            recent_tokens.push_back(now);
            r.due_ns += ms_to_ns(options.decode_interval_ms);
            if (r.due_ns < now) r.due_ns = now;  // do not burst after a stall
            if (r.generated >= r.request.sampling.max_tokens) {
              out.push_back({r.id, finished_event(r, FinishReason::kLength, -1, now)});
              finish = true;
            } else if (static_cast<int>(r.request.prompt.size()) + r.generated >= r.cap) {
              out.push_back({r.id, finished_event(r, FinishReason::kContextLimit, -1, now)});
              finish = true;
            } else if (r.step >= r.reply.size() && !r.rt.needs_guard()) {
              // The reply ran out without an end-of-turn token (echo mode, custom scripts).
              out.push_back({r.id, finished_event(r, FinishReason::kStop, -1, now)});
              finish = true;
            }
          }
        }
      }
      if (finish) {
        if (r.first_token_ns) {
          ++finished_with_token;
          sum_ttft_ms += ns_to_ms(r.first_token_ns - r.submit_ns);
        }
        if (r.request.reasoning.chat || r.rt.controls()) {
          total_reasoning += static_cast<uint64_t>(r.rt.body_tokens());
          forced_closes += r.rt.budget_hit() ? 1 : 0;
        }
        // Move the request out so its callback/queue survive until delivery.
        finished.push_back(std::move(r));
        it = live.erase(it);
      } else {
        ++it;
      }
    }
    while (!recent_tokens.empty() && recent_tokens.front() < now - ms_to_ns(2000)) recent_tokens.pop_front();
    while (!recent_prefill.empty() && recent_prefill.front().first < now - ms_to_ns(2000)) recent_prefill.pop_front();

    if (!out.empty()) {
      // Only this thread erases from `live`, and std::map insertions by submit() do not move
      // existing nodes, so these pointers stay valid while the lock is released.
      std::vector<std::pair<const Live*, Event>> todo;
      todo.reserve(out.size());
      for (auto& o : out) todo.emplace_back(find_target(o.id), std::move(o.event));
      lock.unlock();
      for (auto& t : todo) deliver(*t.first, std::move(t.second));
      lock.lock();
      finished.clear();
    }

    int64_t next = 0;
    int admitted = 0;
    bool waiting = false;
    for (const auto& kv : live) {
      const Live& r = kv.second;
      if (r.cancelled) return now;  // handle right away
      if (r.admitted) {
        ++admitted;
        if (next == 0 || r.due_ns < next) next = r.due_ns;
      } else {
        waiting = true;
      }
    }
    // Requests finished in this step freed slots: admit queued ones right away (otherwise they
    // would wait for the next submit when every running request ended in the same step).
    if (waiting && admitted < options.max_active) return clock();
    return next;
  }

  std::deque<Live> finished;  // finished during the current step, delivered then dropped

  const Live* find_target(RequestId id) const {
    auto it = live.find(id);
    if (it != live.end()) return &it->second;
    for (const Live& r : finished)
      if (r.id == id) return &r;
    return nullptr;
  }

  void run() {
    auto handle_fatal = [&](const char* msg) {
      TS_LOG_ERROR("mock_engine: uncaught exception in worker: %s", msg);
      std::vector<Live> failed;
      {
        std::lock_guard<std::mutex> lock(mutex);
        faulted = true;
        try {
          fault_message = msg;
        } catch (...) {
        }
        for (auto& kv : live) failed.push_back(std::move(kv.second));
        live.clear();
        for (auto& r : finished) failed.push_back(std::move(r));
        finished.clear();
      }
      const Status err = internal_error("mock engine exception: %s", msg);
      for (const Live& r : failed) {
        try {
          Event e;
          e.type = Event::Type::kError;
          e.request = r.id;
          e.error = err;
          deliver(r, std::move(e));
        } catch (...) {
        }
      }
    };

    try {
      std::unique_lock<std::mutex> lock(mutex);
      for (;;) {
        const int64_t next = step(lock);
        if (stopping && live.empty()) return;
        if (next == 0) {
          cv.wait(lock);
        } else if (options.virtual_time) {
          virtual_now = std::max(virtual_now, next);
        } else {
          const int64_t wait = next - now_ns();
          if (wait > 0) cv.wait_for(lock, std::chrono::nanoseconds(wait));
        }
      }
    } catch (const std::exception& e) {
      handle_fatal(e.what());
    } catch (...) {
      handle_fatal("unknown exception");
    }
  }

  EngineStats stats() const {
    std::lock_guard<std::mutex> lock(mutex);
    EngineStats s;
    for (const auto& kv : live) {
      if (kv.second.admitted) ++s.active_requests;
      else ++s.queued_requests;
    }
    s.total_requests = total_requests;
    s.total_prompt_tokens = total_prompt;
    s.total_generated_tokens = total_generated;
    s.reasoning_tokens = total_reasoning;
    s.reasoning_forced_closes = forced_closes;
    s.decode_tokens_per_s = static_cast<double>(recent_tokens.size()) / 2.0;
    int prefill = 0;
    for (const auto& p : recent_prefill) prefill += p.second;
    s.prefill_tokens_per_s = prefill / 2.0;
    s.mean_time_to_first_token_ms = finished_with_token ? sum_ttft_ms / static_cast<double>(finished_with_token) : 0.0;
    return s;
  }
};

MockEngine::MockEngine(MockEngineOptions options) : impl_(new Impl(std::move(options))) {}

MockEngine::~MockEngine() { shutdown(); }

const ModelInfo& MockEngine::model_info() const { return impl_->info; }

Result<RequestHandle> MockEngine::submit(Request request) { return impl_->submit(std::move(request)); }

void MockEngine::cancel(RequestId id) { impl_->cancel(id); }

EngineStats MockEngine::stats() const { return impl_->stats(); }

void MockEngine::shutdown() { impl_->shutdown(); }

}  // namespace engine
}  // namespace ts
