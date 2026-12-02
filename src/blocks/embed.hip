#include "blocks/embed_device.h"

namespace ts {
namespace blocks {
namespace embed_detail {

Status plan(const EmbedArgs& a, Params* p) {
  using kernels::dense::DType;
  const auto al = [](const void* q) { return reinterpret_cast<uintptr_t>(q) % 16 == 0; };
  if (!a.table || !a.step.input_ids || !a.x || a.table_rows <= 0 || a.step.tokens <= 0) return invalid_argument("embed: bad arguments");
  if (a.x_type != DType::kBF16 && a.x_type != DType::kF32) return invalid_argument("embed: the residual is bf16 or f32");
  if (a.width <= 0 || a.width % 8 != 0 || a.ldx < a.width || a.ldx % 8 != 0)
    return invalid_argument("embed: width %d and ldx %d must be multiples of 8, ldx >= width", a.width, a.ldx);
  if (!al(a.table) || !al(a.x) || !al(a.embed_table)) return invalid_argument("embed: tables and x must be 16-byte aligned");
  if (a.step.embed_row && (!a.embed_table || a.embed_rows <= 0 || a.embed_ld < a.width || a.embed_ld % 8 != 0))
    return invalid_argument("embed: embed_row needs an embedding table of the host");
  if (a.table_q8_0 && a.width % 32 != 0)
    return invalid_argument("embed: width %d must be a multiple of 32 for Q8_0 table", a.width);
  if (a.step.tok_row && !a.step.row_seq) return invalid_argument("embed: tok_row needs row_seq");
  *p = Params{a.table, a.table_rows, a.width, a.step.tokens, a.step.input_ids, a.step.embed_row, static_cast<const char*>(a.embed_table),
              a.embed_rows, a.embed_ld, static_cast<char*>(a.x), a.x_type == DType::kF32, a.table_q8_0 ? 1 : 0, a.ldx,
              token_rows(a.step, a.seqs)};
  return Status::ok();
}

}  // namespace embed_detail

Status embed(backend::Stream& s, const EmbedArgs& a) {
  embed_detail::Params p;
  TS_RETURN_IF_ERROR(embed_detail::plan(a, &p));
  return embed_detail::launch<dev::RuntimeShape>(s, p);
}

}  // namespace blocks
}  // namespace ts
