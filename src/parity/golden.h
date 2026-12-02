// Reference numbers on disk: one folder of .npy files, for each prompt NAME the ids (NAME.ids.npy, i4 [T]) and the logits of
// every position (NAME.logits.npy, f4 [T, V]) or of the last ones (NAME.logits_lastN.npy, f4 [N, V]). The files are data from outside:
// header, type, shape and size are checked. Rows are read one at a time; a whole file is never in memory.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/status.h"

namespace ts {
namespace parity {

// A C-order little-endian .npy file of i4 or f4 with one or two dimensions.
class NpyFile {
 public:
  static Result<std::unique_ptr<NpyFile>> open(const std::string& path, const char* descr);
  ~NpyFile();
  NpyFile(const NpyFile&) = delete;
  NpyFile& operator=(const NpyFile&) = delete;
  int64_t rows() const { return rows_; }
  int64_t cols() const { return cols_; }  // 1 for one dimension
  Status read_row(int64_t row, void* out) const;

 private:
  NpyFile() = default;
  int fd_ = -1;
  uint64_t data_ = 0;
  int64_t rows_ = 0, cols_ = 0;
  std::string path_;
};

enum class RowSource { kGolden, kAdded };  // the reference run, or our CPU reference checked against it

// Logit rows [first, first + rows) of a prompt: row r follows the first r + 1 ids.
struct GoldenPiece {
  RowSource source = RowSource::kGolden;
  int first = 0, rows = 0;
  std::string file;                 // its name, without a folder
  std::unique_ptr<NpyFile> logits;  // [rows, vocab]
};

struct GoldenCase {
  std::string name;
  std::vector<int32_t> ids;
  bool natural = true;              // natural text; other prompts are scored but not pooled
  std::vector<GoldenPiece> pieces;  // ascending, no overlap
  std::vector<int> positions() const;
  // The piece that holds a position, or null.
  const GoldenPiece* piece_of(int position) const;
};

struct GoldenSet {
  std::vector<GoldenCase> cases;  // by name
  int vocab = 0;
  bool manifest = false;  // natural text is known (add_score_rows)
};

// Every prompt of the folder that has logits. An error if there is none, or if two disagree on the vocabulary.
Result<GoldenSet> open_golden_set(const std::string& dir);

// Adds the rows of a score folder: MANIFEST.json, which lists every piece (the golden ones too) with its source and whether its
// prompt is natural text, and NAME.rowsA-B.cpuref_logits.npy (f4 [B - A + 1, V], A and B inclusive). Refused: a row that the
// golden files or another piece already have, a file or range that is not what the manifest says, a file the manifest does
// not list, a golden piece it leaves out, totals that do not add up, an unknown key.
Status add_score_rows(const std::string& dir, GoldenSet* set);

// Positions whose ids up to and including it no earlier one had (prompts may share their first words).
int distinct_prefixes(const GoldenSet& set, bool natural_only);

}  // namespace parity
}  // namespace ts
