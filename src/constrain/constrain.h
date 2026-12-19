// Structured output: JSON mode, JSON-schema constrained decoding and forced tool calls.
//
// Three objects, from long-lived to per-step:
//
//   Vocabulary   built once per tokenizer (~45 ms, ~7 MB for Inkling's 200,058 ids): a byte trie
//                over every normal token, plus precomputed masks for the inside of a JSON string.
//                Immutable, thread-safe.
//   Constraint   compiled once per request shape (a schema, or a tool list + forced name): a
//                byte-level pushdown grammar and the Inkling segment framing around it.
//                Thread-safe; the engine should cache it by schema text (it also keeps the
//                pattern/format string masks it has computed, see or_dfa_mask).
//   Matcher      one per request: the incremental state. Per decoding step the engine calls
//                mask() (or fill_mask()) before sampling and advance(token) after it.
//
//   auto vocab = constrain::Vocabulary::from_tokenizer(tok).value();
//   auto c = constrain::Constraint::compile(spec, tools, options).value();   // or json_schema(...)
//   constrain::Matcher m(c, vocab);
//   loop: m.fill_mask(host_row, kMaskWords);   // -> hipMemcpyAsync to SampleArgs::allow_mask row,
//         sample with kSampleUseMask;          //    set the flag in that row's SampleParams
//         m.advance(sampled_id);               //    error = the sampler ignored the mask (a bug)
//         if (m.done()) stop;                  //    done after <|content_model_end_sampling|>
//
// The mask has bit (id & 31) of word (id >> 5) set when id is allowed; the layout is
// kernels/sampling's allow mask (layout.h kMaskWords = 6252 words per row). Ids the
// vocabulary does not have, and control ids the framing does not allow, are clear. A mask is
// never empty in a reachable state (tests check this); mask() returns nullptr only after done().
//
// What is generated (docs: src/constrain/README.md):
//  - JSON mode / schema, chat framing: <|message_model|> [<|content_thinking|> text
//    <|end_message|> <|message_model|>] <|content_text|> JSON <|end_message|> EOS.
//  - Tool call: <|message_model|> [thinking segment <|message_model|>] NAME <|content_invoke_tool_json|>
//    {"name":"NAME","args":ARGS} <|end_message|> EOS, where ARGS matches NAME's parameters schema;
//    with several tools allowed (tool_choice "required") the header name picks the schema.
//  - kInlineThink (Qwen3/Qwen4), with the reply's start (Options::start): [<think> text </think>] then up to two LF,
//    then JSON and an end id; or, for a tool call, <tool_call> LF {"name": "NAME", "arguments": ARGS} LF </tool_call>
//    and an end id, the JSON spaced as the model writes it. Parallel calls are separated by one LF.
//    When tool_args >= 0 (Tekken v15 / NemoChonk, with tool_close < 0), a tool call is
//    [TOOL_CALLS] NAME [ARGS] ARGS, ended by an end id or (when parallel_tool_calls is true) another [TOOL_CALLS].
//  - Raw framing (tests, completions): JSON, then one of Options::end_ids.
// The language is a subset of what the schema accepts: whitespace runs are bounded (none in
// tool arguments), number lengths are capped, no escapes in object keys or pattern strings,
// properties not declared are not generated when properties are declared and
// additionalProperties is absent, and nesting is capped (Options::max_depth). Every
// generated document parses with ts::json::parse and validates against the schema; schema
// keywords that cannot be enforced are rejected at compile time with kInvalidArgument naming
// the keyword and its JSON pointer.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "core/status.h"
#include "engine/reply_start.h"

namespace ts {
namespace text {
class Tokenizer;
}
namespace engine {
struct ConstraintSpec;
struct ReplyFormat;
}

namespace constrain {

using TokenId = int32_t;

// Control ids of the Inkling 2 Mini segment grammar (text/chat.h token::*).
struct ControlIds {
  TokenId message_model = 200001;
  TokenId content_text = 200004;
  TokenId end_sampling = 200006;  // EOS
  TokenId content_thinking = 200008;
  TokenId end_message = 200010;
  TokenId invoke_tool_json = 200049;
};

// The ids of Options::Framing::kInlineThink (engine::ReplyFormat).
struct InlineThinkIds {
  TokenId think_open = -1;
  TokenId think_close = -1;
  TokenId tool_open = -1;
  TokenId tool_close = -1;
  TokenId tool_args = -1;  // Tekken v15: [TOOL_CALLS]name[ARGS]json (with tool_close == -1)
};

namespace detail {
struct VocabIndex;
struct Grammar;
class Machine;
}  // namespace detail

class Vocabulary {
 public:
  // token_bytes[id] = the id's raw bytes; special[id] != 0 for control/added tokens (they are only
  // ever allowed by the framing, never as JSON text). Ids with empty bytes are never allowed.
  static Result<std::shared_ptr<const Vocabulary>> build(const std::vector<std::string>& token_bytes,
                                                         const std::vector<uint8_t>& special);
  static Result<std::shared_ptr<const Vocabulary>> from_tokenizer(const text::Tokenizer& tokenizer);
  ~Vocabulary();

  size_t size() const;                // ids covered (mask bits used)
  size_t mask_words() const { return (size() + 31) / 32; }
  const detail::VocabIndex& index() const { return *index_; }

 private:
  Vocabulary() = default;
  std::unique_ptr<detail::VocabIndex> index_;
};

struct ToolSpec {
  std::string name;
  std::string parameters_json;  // JSON schema object text; empty = no parameters ("args":{})
};

struct Options {
  enum class Framing {
    kChat,         // segments (ControlIds)
    kRaw,
    kInlineThink,  // <think> .. </think> and tool calls between two ids
  };
  Framing framing = Framing::kChat;
  ControlIds ids;
  InlineThinkIds inline_ids;     // kInlineThink
  std::vector<TokenId> end_ids;  // kRaw, kInlineThink: tokens allowed once the JSON is complete (at least one)
  bool allow_thinking = true;    // kChat, kInlineThink: one thinking segment or block may come first
  engine::ReplyStart start = engine::ReplyStart::kFormat;  // kInlineThink: where the prompt leaves the reply
  bool parallel_tool_calls = false;  // tool calls: after a call, another call may follow before EOS
  // Longest whitespace run between JSON tokens of response_format output (0 = compact). Tool-call
  // arguments are always compact (the chat template re-renders history compactly).
  int max_whitespace = 8;
  int max_depth = 32;           // nesting of arrays/objects (ts::json::parse allows 128)
  int max_mask_cache = 64;      // masks a Matcher keeps, keyed by its full automaton state (0 = off)
};

// Sets the framing, its ids and its end ids from a model's reply format (the default Options are Inkling's).
void set_framing(const engine::ReplyFormat& format, Options* options);

class Constraint {
 public:
  // {"type":"json_object"}: any JSON object.
  static Result<std::shared_ptr<const Constraint>> json_object(const Options& options = Options());
  // A JSON schema (the "schema" member of response_format.json_schema), as JSON text.
  static Result<std::shared_ptr<const Constraint>> json_schema(std::string_view schema_json,
                                                               const Options& options = Options());
  // A forced tool call: forced_name names one of `tools`, or "" for any of them.
  static Result<std::shared_ptr<const Constraint>> tool_call(const std::vector<ToolSpec>& tools,
                                                             std::string_view forced_name,
                                                             const Options& options = Options());
  // From the engine request. engine::ConstraintSpec does not carry the tool schemas, so the
  // caller passes the request's tools (text::ToolDef name + parameters_json). kNone -> nullptr
  // value (no constraint).
  static Result<std::shared_ptr<const Constraint>> from_spec(const engine::ConstraintSpec& spec,
                                                             const std::vector<ToolSpec>& tools,
                                                             const Options& options = Options());
  ~Constraint();

  const Options& options() const { return options_; }
  // ORs into out the plain-byte tokens a pattern/format string can take from DFA state `state`.
  // Computed once per (vocabulary, dfa, state) and kept (up to kDfaMaskCache masks, then
  // recomputed); thread-safe. Internal (Matcher).
  void or_dfa_mask(const Vocabulary& vocab, int32_t dfa, int32_t state, uint32_t* out, uint64_t* steps) const;
  static constexpr size_t kDfaMaskCache = 256;
  const detail::Grammar& grammar() const { return *grammar_; }
  bool is_tool_call() const { return is_tool_; }
  const std::vector<std::string>& tool_names() const { return tool_names_; }

 private:
  Constraint() = default;
  Options options_;
  std::unique_ptr<detail::Grammar> grammar_;
  bool is_tool_ = false;
  std::vector<std::string> tool_names_;  // index = name literal value
  std::vector<std::string> tool_heads_;  // the literals of name_seq_ (kInlineThink: up to the arguments' colon)
  std::vector<int> tool_seq_;            // per tool: the body sequence in grammar_
  int json_seq_ = -1;                    // json body sequence
  struct DfaCache;
  std::unique_ptr<DfaCache> dfa_cache_;
  int name_seq_ = -1;                    // tool name sequence
  friend class Matcher;
  friend class ByteAcceptor;
};

// Byte-level acceptor for one Constraint's JSON body (tests, validation tools): feed bytes, ask
// whether the document may end. For a tool call it checks the body of tools[tool].
class ByteAcceptor {
 public:
  explicit ByteAcceptor(std::shared_ptr<const Constraint> constraint, int tool = 0);
  ~ByteAcceptor();
  bool feed(std::string_view bytes);  // false (and the state unchanged) if a byte is rejected
  bool can_end() const;
  void reset();

 private:
  std::shared_ptr<const Constraint> c_;
  int seq_ = -1;
  std::unique_ptr<detail::Machine> m_;
  int32_t top_ = -1;
};

struct MatcherStats {
  uint64_t masks = 0;        // mask computations requested
  uint64_t cache_hits = 0;
  uint64_t trie_steps = 0;   // automaton byte steps spent computing masks
  double mask_us = 0;        // total time in mask()
  double max_mask_us = 0;
};

class Matcher {
 public:
  Matcher(std::shared_ptr<const Constraint> constraint, std::shared_ptr<const Vocabulary> vocab);
  ~Matcher();
  Matcher(const Matcher&) = delete;
  Matcher& operator=(const Matcher&) = delete;

  // The allowed ids for the next token: vocab.mask_words() words, valid until the next advance()
  // or reset(). nullptr once done().
  const uint32_t* mask();
  // Copies the mask into out[0..words) (words >= vocab.mask_words(); extra words are zeroed).
  Status fill_mask(uint32_t* out, size_t words);
  // Is this id allowed now (no mask needed; costs one token's bytes of automaton steps).
  bool allowed(TokenId id) const;
  // Consumes the sampled id. kInvalidArgument if it is not allowed (state unchanged).
  Status advance(TokenId id);
  // After the final EOS: the request is complete.
  bool done() const;
  // In the JSON body (or tool name) and the bytes so far are a complete document.
  bool can_end() const;
  void reset();

  // Bytes of the current JSON body consumed so far (the tool name, during it).
  const std::string& body() const { return body_; }
  const MatcherStats& stats() const { return stats_; }

 private:
  enum Phase : uint8_t { kHeader, kKind, kThink, kName, kBody, kAfterBody, kDone };
  void start_body(int seq);
  void start_name();
  void compute_mask(uint32_t* out);
  void walk(int32_t top, uint32_t* out);
  bool thinking_allowed() const;
  bool inline_framing() const { return c_->options().framing == Options::Framing::kInlineThink; }
  bool split_inline_tool() const { return inline_framing() && c_->options().inline_ids.tool_args >= 0; }
  bool is_lf(TokenId id, size_t max_len) const;  // an id that is one or two LF, at most max_len
  // kInlineThink: line feeds may still come before the body (after </think>).
  bool lf_allowed() const { return inline_framing() && after_think_ && lf_ < 2; }
  void answer_start();
  bool step_token(TokenId id, int32_t* top) const;
  void commit(int32_t top);

  std::shared_ptr<const Constraint> c_;
  std::shared_ptr<const Vocabulary> v_;
  std::unique_ptr<detail::Machine> m_;
  Phase phase_ = kHeader;
  bool thought_ = false;
  bool after_think_ = false;  // kInlineThink: </think> was the last framing id
  int lf_ = 0;                // and this many LF followed
  int calls_ = 0;  // tool calls completed
  int32_t top_ = -1;
  std::string body_;
  std::vector<uint32_t> mask_;
  bool mask_valid_ = false;
  struct Cache;
  std::unique_ptr<Cache> cache_;
  MatcherStats stats_;
};

}  // namespace constrain
}  // namespace ts
