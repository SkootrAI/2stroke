// ReasoningTracker: follows the segments of a chat reply by token id, counts thinking-body tokens and
// says what the next sample must be. Header-only, engine types only. The scheduler, MockEngine and
// the server share it.
//
// The FSM mirrors text::ResponseParser (response_parser.cpp): Between, Header (name ids pending),
// ThinkBody, OtherBody, Done. A content-type id opens a body from Between or Header; <|end_message|>
// closes a body; 200006 and 199999 end the turn. Control ids are the ids in [kFirstControl, kControlEnd)
// (the real tokenizer's specials are exactly 199998..200057).
//
// The ids come from a ReplyFormat (kSegments); the ones named here are Inkling 2's, the default.
//
// kInlineThink (Qwen3) has a simpler FSM over the same states: Between (nothing but the start of the reply), ThinkBody,
// OtherBody (the answer, tool calls included), Done. ReasoningSpec::start gives the first state. Only the first
// think_open of a reply, outside a tool call, opens a thinking body; later ones are text. A hard off is the ban alone:
// the prompt holds the empty thinking block, so no header can go wrong. A budget of B allows B thinking-body tokens in all,
// the ones of the forced close included, and bans think_open once the answer began.
//
// Controls (kSegments):
//  - Hard off: the ban (wants_ban) from the start, and a first-header guard. The guard is an allow-list
//    for the samples until a content-type id opens a body:
//      Between (start of reply)  {200001}
//      Header                    {200004} + the ids that continue a declared tool name, and 200049 after a
//                                complete one
//    So the header ends after the longest declared name at the latest, always in a text body or in a call of
//    a declared tool. 200004 after a part of a name opens a text body (the parser drops a text name).
//    Later headers of the reply are not guarded.
//  - Budget B > 0: when the B-th thinking-body token is in, the next two samples are forced to
//    <|end_message|> and <|message_model|>, then the header guard runs, and the ban holds for the rest of
//    the request (no second thinking segment).
// The forced ids are real samples: the caller turns next_step() into a one-bit (force) or allow-list
// (guard) mask and feeds every sampled id to advance().
#pragma once

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "engine/engine.h"

namespace ts {
namespace engine {

// True when the reasoning controls (hard off, budgets) work with this model: its reply format is one the tracker
// follows, and ModelInfo carries that format's framing ids.
inline bool framing_matches(const ModelInfo& info) {
  const ReplyFormat& f = info.reply;
  if (f.kind == ReplyFormat::Kind::kInlineThink)
    return f.think_open >= 0 && f.think_close >= 0 && info.vocab_size > f.max_id() &&
           std::find(f.forced_close.begin(), f.forced_close.end(), f.think_close) != f.forced_close.end();
  return f.kind == ReplyFormat::Kind::kSegments && info.message_model >= 0 && info.content_text >= 0 &&
         info.content_thinking >= 0 && info.end_message >= 0 && info.message_model == f.message_model &&
         info.content_text == f.content_text && info.content_thinking == f.think_open &&
         info.end_message == f.think_close && info.vocab_size > f.max_id();
}

// What the next sample of a request must be.
struct ReasoningStep {
  enum class Kind {
    kFree,   // no reasoning mask (the ban may still hold)
    kForce,  // exactly `force`
    kGuard,  // one of `allow` (never empty)
  };
  Kind kind = Kind::kFree;
  TokenId force = -1;
  std::vector<TokenId> allow;  // allow[0] is the control id that always ends the step well
};

class ReasoningTracker {
 public:
  enum class State { kBetween, kHeader, kThinkBody, kOtherBody, kDone };

  ReasoningTracker() = default;  // counting only (no ban, no guard, no budget)
  explicit ReasoningTracker(ReplyFormat format, ReplyStart start = ReplyStart::kFormat) : format_(std::move(format)) {
    begin(start);
  }
  ReasoningTracker(bool hard_off, int budget, std::vector<std::vector<TokenId>> tool_names = {},
                   ReplyFormat format = inkling_reply_format(), ReplyStart start = ReplyStart::kFormat)
      : format_(std::move(format)), hard_off_(hard_off), budget_(budget > 0 ? budget : 0),
        tool_names_(std::move(tool_names)), guard_(hard_off_ && !is_inline()) {
    init_close_seq();
    begin(start);
  }
  static ReasoningTracker for_spec(const ReasoningSpec& s, ReplyFormat format = inkling_reply_format()) {
    return ReasoningTracker(s.mode == ReasoningSpec::Mode::kHardOff, s.budget_tokens, s.tool_names, std::move(format), s.start);
  }

  const ReplyFormat& format() const { return format_; }

  // The Inkling 2 ids (for the mock engine and tests; the tracker itself asks its format).
  static bool is_control(TokenId id) { return id >= reply_ids::kFirstControl && id < reply_ids::kControlEnd; }
  static bool is_content_type(TokenId id) {
    return id == reply_ids::kContentThinking || id == reply_ids::kContentText || id == reply_ids::kContentToolError ||
           id == reply_ids::kInvokeToolText || id == reply_ids::kInvokeToolJson;
  }
  static bool is_end_of_turn(TokenId id) { return id == reply_ids::kEndSampling || id == reply_ids::kEndOfText; }

  // True when the request needs masks (a guard or a forced close can happen).
  bool controls() const { return hard_off_ || budget_ > 0; }
  // The next sample: free, forced or guarded.
  ReasoningStep next_step() const {
    ReasoningStep st;
    if (state_ == State::kDone) return st;
    if (pending_ > 0) {
      st.kind = ReasoningStep::Kind::kForce;
      st.force = close_seq_[close_seq_.size() - pending_];
      return st;
    }
    if (!guard_) return st;
    if (state_ == State::kBetween) {
      st.kind = ReasoningStep::Kind::kGuard;
      st.allow.push_back(format_.message_model);
    } else if (state_ == State::kHeader) {
      st.kind = ReasoningStep::Kind::kGuard;
      st.allow.push_back(format_.content_text);
      for (const std::vector<TokenId>& n : tool_names_) {
        if (n.size() < name_.size() || n.empty() || !std::equal(name_.begin(), name_.end(), n.begin())) continue;
        const TokenId next = n.size() == name_.size() ? format_.invoke_tool_json : n[name_.size()];
        if (std::find(st.allow.begin(), st.allow.end(), next) == st.allow.end()) st.allow.push_back(next);
      }
    }
    return st;
  }
  // A forced or guarded sample comes next (spec rounds are declined then).
  bool needs_guard() const {
    if (state_ == State::kDone) return false;
    return pending_ > 0 || (guard_ && (state_ == State::kBetween || state_ == State::kHeader));
  }
  // think_open must never be sampled again: hard off, after a forced close, and for kInlineThink with a budget also
  // when the answer began (the budget covers one block).
  bool wants_ban() const {
    return hard_off_ || budget_hit_ || (is_inline() && budget_ > 0 && state_ == State::kOtherBody);
  }
  bool budget_hit() const { return budget_hit_; }
  int budget() const { return budget_; }
  // Thinking-body tokens before the budget forces a close (INT_MAX: no budget, or already closed).
  int budget_left() const { return budget_ > 0 && !budget_hit_ ? budget_ - close_lead() - body_ : INT_MAX; }
  // The longest draft whose round (at most k + 1 tokens) cannot reach the budget. From a text or tool body
  // (OtherBody) the model must first emit <|end_message|> and <|content_thinking|>; a bare <|content_thinking|>
  // opens a thinking body from Between, so nothing is assumed there. May be <= 0: no round is safe.
  int max_safe_draft() const {
    const int left = budget_left();
    if (left == INT_MAX || state_ == State::kDone) return INT_MAX;
    return state_ == State::kOtherBody ? left : left - 2;
  }
  int body_tokens() const { return body_; }
  State state() const { return state_; }
  // Whether the id given to the last advance() was a thinking-body token.
  bool last_was_body() const { return last_body_; }

  // Whether `id` may be sampled next (next_step() and the ban).
  bool allows(TokenId id) const {
    if (wants_ban() && id == format_.think_open) return false;
    const ReasoningStep st = next_step();
    switch (st.kind) {
      case ReasoningStep::Kind::kFree: return true;
      case ReasoningStep::Kind::kForce: return id == st.force;
      case ReasoningStep::Kind::kGuard: return std::find(st.allow.begin(), st.allow.end(), id) != st.allow.end();
    }
    return true;
  }

  // Consumes a sampled id. Returns false when the id was not allowed (the caller's mask or ban failed);
  // the FSM follows the id anyway.
  bool advance(TokenId id) {
    const bool ok = allows(id);
    last_body_ = false;
    if (pending_ > 0) --pending_;
    if (is_inline()) {
      advance_inline(id);
      return ok;
    }
    const bool control = format_.is_control(id);
    switch (state_) {
      case State::kDone:
        break;
      case State::kBetween:
        if (!control) break;  // text outside a segment
        if (id == format_.message_model) {
          state_ = State::kHeader;
          name_.clear();
        } else if (format_.is_content_type(id)) {
          open(id);
        } else if (format_.is_end_of_turn(id)) {
          state_ = State::kDone;
        }
        break;  // <|end_message|> and other control ids keep Between
      case State::kHeader:
        if (!control) {
          if (guard_) name_.push_back(id);
        } else if (id == format_.message_model) {
          name_.clear();
        } else if (format_.is_content_type(id)) {
          open(id);
        } else if (format_.is_end_of_turn(id)) {
          state_ = State::kDone;
        } else {
          state_ = State::kBetween;  // <|end_message|>, or a control id where the grammar has none
        }
        break;
      case State::kThinkBody:
      case State::kOtherBody:
        if (id == format_.think_close) {
          state_ = State::kBetween;
        } else if (format_.is_end_of_turn(id)) {
          state_ = State::kDone;
        } else if (state_ == State::kThinkBody) {
          ++body_;
          last_body_ = true;
          if (budget_ > 0 && !budget_hit_ && body_ >= budget_ - close_lead()) {
            budget_hit_ = true;  // forced close: optional wrap-up prefix, 200010, 200001, then the header guard
            pending_ = close_seq_.size();
            guard_ = true;
          }
        }
        break;
    }
    return ok;
  }

  // ANDs the step's allow set into a mask row (bit id & 31 of word id >> 5; ids >= vocab are cleared).
  static void and_mask(const ReasoningStep& st, uint32_t* mask, size_t words, int vocab) {
    if (st.kind == ReasoningStep::Kind::kFree) return;
    std::vector<std::pair<size_t, uint32_t>> keep;
    auto add = [&](TokenId id) {
      if (id < 0 || id >= vocab || (static_cast<size_t>(id) >> 5) >= words) return;
      const size_t w = static_cast<size_t>(id) >> 5;
      keep.emplace_back(w, mask[w] & (1u << (id & 31)));
    };
    if (st.kind == ReasoningStep::Kind::kForce) add(st.force);
    for (TokenId id : st.allow) add(id);
    std::fill(mask, mask + words, 0u);
    for (const auto& k : keep) mask[k.first] |= k.second;
  }

 private:
  void open(TokenId type) {
    state_ = type == format_.think_open ? State::kThinkBody : State::kOtherBody;
    name_.clear();
    guard_ = false;  // the guard ends when a body opens
  }

  bool is_inline() const { return format_.kind == ReplyFormat::Kind::kInlineThink; }

  void init_close_seq() {
    close_seq_.clear();
    close_prefix_len_ = 0;
    if (!hard_off_ && budget_ > 0 && !format_.budget_close_prefix.empty()) {
      const auto bare_at = std::find(format_.forced_close.begin(), format_.forced_close.end(), format_.think_close);
      const int bare_lead =
          (is_inline() && bare_at != format_.forced_close.end())
              ? static_cast<int>(bare_at - format_.forced_close.begin())
              : 0;
      const int prefix_len = static_cast<int>(format_.budget_close_prefix.size());
      // Only prepend the graceful wrap-up phrase when the budget leaves room for actual thinking first.
      if (budget_ > prefix_len + bare_lead + 8) {
        close_seq_.reserve(format_.budget_close_prefix.size() + format_.forced_close.size());
        close_seq_.insert(close_seq_.end(), format_.budget_close_prefix.begin(), format_.budget_close_prefix.end());
        close_prefix_len_ = prefix_len;
      }
    }
    close_seq_.insert(close_seq_.end(), format_.forced_close.begin(), format_.forced_close.end());
  }

  void begin(ReplyStart start) {
    if (!is_inline()) return;  // a segment reply has one start
    if (start == ReplyStart::kAnswer) state_ = State::kOtherBody;
    if (start == ReplyStart::kThinking) state_ = State::kThinkBody;
    thought_ = start != ReplyStart::kFormat;
    if (hard_off_ && state_ == State::kThinkBody) {  // no thinking wanted, but the prompt opened it: close at once
      budget_hit_ = true;
      pending_ = close_seq_.size();
    }
    check_budget();
  }

  // Forced ids before think_close; they are thinking-body tokens too.
  int close_lead() const {
    if (!is_inline()) return close_prefix_len_;
    const auto at = std::find(close_seq_.begin(), close_seq_.end(), format_.think_close);
    return (at != close_seq_.end()) ? static_cast<int>(at - close_seq_.begin()) : 0;
  }

  // kInlineThink: forces the close when only its own body tokens fit in the budget.
  void check_budget() {
    if (state_ != State::kThinkBody || budget_ <= 0 || budget_hit_) return;
    if (budget_ - close_lead() > body_) return;
    budget_hit_ = true;
    pending_ = close_seq_.size();
  }

  void advance_inline(TokenId id) {
    if (state_ == State::kDone) return;
    if (format_.is_end_of_turn(id)) {
      state_ = State::kDone;
      pending_ = 0;
      return;
    }
    if (state_ == State::kThinkBody) {
      if (id == format_.think_close) {
        state_ = State::kOtherBody;
      } else {
        ++body_;
        last_body_ = true;
        check_budget();
      }
      return;
    }
    if (in_tool_) {
      in_tool_ = id != format_.tool_close;
    } else if (id == format_.think_open && !thought_) {
      thought_ = true;
      state_ = State::kThinkBody;
      check_budget();
    } else {
      state_ = State::kOtherBody;
      in_tool_ = id >= 0 && id == format_.tool_open;
    }
  }

  ReplyFormat format_ = inkling_reply_format();
  std::vector<TokenId> close_seq_;
  int close_prefix_len_ = 0;
  bool hard_off_ = false;
  int budget_ = 0;
  std::vector<std::vector<TokenId>> tool_names_;  // the declared tool names, as ids
  State state_ = State::kBetween;
  std::vector<TokenId> name_;  // name ids of a guarded header
  int body_ = 0;         // thinking-body tokens, summed over segments
  size_t pending_ = 0;   // forced ids left (the last pending_ of format_.forced_close)
  bool guard_ = false;   // the header allow-list is on until a body opens
  bool budget_hit_ = false;
  bool last_body_ = false;
  bool thought_ = false;  // kInlineThink: the thinking block was opened (or the prompt settled it)
  bool in_tool_ = false;  // kInlineThink: between tool_open and tool_close
};

}  // namespace engine
}  // namespace ts
