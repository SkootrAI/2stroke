// Regex pre-split of the supported tokenizers, on ICU's regex engine (internal header):
// Inkling 2 Mini and Qwen3.
//
// Each pattern is the model's published pattern with two version pins written out, so the result does not
// depend on the system ICU version:
//  - \s / \S are written as \p{White_Space} / \P{White_Space} (the definition measured on the reference);
//  - the letter, mark and number classes are intersected with \p{Age=16.0}, because the
//    reference follows Unicode 16.0 exactly and newer ICU releases know newer characters.
#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "core/status.h"

struct URegularExpression;

namespace ts {
namespace text {

// The Inkling pattern exactly as stored in tokenizer.json (after JSON string decoding).
extern const char kSpecSplitPattern[];
// The same pattern in ICU syntax with the version pins described above.
extern const char kIcuSplitPattern[];
// The same two for Qwen3 (the ICU form is rearranged for speed; split() gives the pattern's pieces).
extern const char kQwen3SplitPattern[];
extern const char kIcuQwen3SplitPattern[];
extern const char kQwen35SplitPattern[];
extern const char kIcuQwen35SplitPattern[];
extern const char kMiniCpm5SplitPattern[];
extern const char kIcuMiniCpm5SplitPattern[];
extern const char kTekkenSplitPattern[];
extern const char kIcuTekkenSplitPattern[];

enum class SplitKind { kInkling, kQwen3, kQwen35, kMiniCpm5, kTekken };

struct PieceRange {
  uint32_t begin;
  uint32_t end;
};

class Pretokenizer {
 public:
  static Result<std::unique_ptr<Pretokenizer>> create(SplitKind kind = SplitKind::kInkling);
  ~Pretokenizer();

  // Splits `text` (UTF-8, at most 4 GiB) into consecutive pieces that cover every byte. Text the
  // regex does not match (not expected for this pattern) becomes its own piece. Thread-safe.
  Status split(std::string_view text, std::vector<PieceRange>* pieces) const;

 private:
  Pretokenizer() = default;
  URegularExpression* acquire(URegularExpression* proto, std::vector<URegularExpression*>& pool) const;
  void release(URegularExpression* re, std::vector<URegularExpression*>& pool) const;

  URegularExpression* prototype_ = nullptr;
  URegularExpression* stage1_prototype_ = nullptr;
  bool split_digits_ = false;
  mutable std::mutex mu_;
  mutable std::vector<URegularExpression*> free_;
  mutable std::vector<URegularExpression*> stage1_free_;
};

}  // namespace text
}  // namespace ts
