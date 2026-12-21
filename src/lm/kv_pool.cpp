#include "lm/kv_pool.h"

#include <algorithm>
#include <limits>

#include "core/log.h"

namespace ts {
namespace lm {

namespace {
int div_up(int n, int d) { return n / d + (n % d != 0); }
}  // namespace

Status KvPool::init_tables(backend::Device& device, backend::Stream& stream, const blocks::KvLayout& layout,
                           const KvPoolOptions& options) {
  if (options.max_seqs < 1 || options.max_context < 1)
    return invalid_argument("KV pool: %d sequences, context %d", options.max_seqs, options.max_context);
  if (layout.layers < 0 || (layout.layers > 0 && (layout.block_tokens < 1 || layout.block_bytes == 0)))
    return invalid_argument("KV pool: layout '%s' with %d layers, %d tokens and %zu bytes a block", layout.format.c_str(),
                            layout.layers, layout.block_tokens, layout.block_bytes);
  if (layout.block_bytes % 256 != 0)
    return invalid_argument("KV pool: a block of %zu bytes is not a multiple of 256", layout.block_bytes);
  layout_ = layout;
  opt_ = options;
  held_.assign(static_cast<size_t>(options.max_seqs), {});
  if (layout.layers == 0) return Status::ok();
  blocks_per_seq_ = div_up(options.max_context, layout.block_tokens);
  if (static_cast<int64_t>(blocks_per_seq_) * layout.layers > std::numeric_limits<int32_t>::max())
    return invalid_argument("KV pool: too many blocks a sequence");
  const size_t entries = static_cast<size_t>(options.max_seqs) * layout.layers * blocks_per_seq_;
  TS_ASSIGN_OR_RETURN(table_, device.alloc((entries * 4 + 255) / 256 * 256));
  TS_RETURN_IF_ERROR(device.fill_bytes_async(table_, 0, 0xff, table_.size(), stream));
  view_.table = table_.as<int32_t>();
  view_.max_seqs = options.max_seqs;
  view_.layers = layout.layers;
  view_.blocks_per_seq = blocks_per_seq_;
  view_.block_tokens = layout.block_tokens;
  view_.block_bytes = layout.block_bytes;
  view_.codec = layout.codec;
  view_.heads = layout.heads;
  view_.head_dim = layout.head_dim;
  return Status::ok();
}

Status KvPool::init_pool(backend::Device& device, backend::Stream* stream) {
  if (layout_.layers == 0) return Status::ok();
  size_t want = opt_.bytes;
  if (want == 0) {
    size_t free_b = 0, total_b = 0;
    TS_RETURN_IF_ERROR(device.memory_usage(&free_b, &total_b));
    const size_t eff_margin =
        (total_b >= (size_t{1} << 30))
            ? ((total_b <= (size_t{6} << 30)) ? std::min(opt_.margin, size_t{384} << 20)
                                             : std::min(opt_.margin, total_b / 5))
            : opt_.margin;
    if (free_b > eff_margin) {
      want = free_b - eff_margin;
    } else if (free_b > (size_t{512} << 20)) {
      want = free_b - (size_t{384} << 20);
    } else if (free_b > (size_t{256} << 20)) {
      want = free_b - (size_t{192} << 20);
    } else if (device.info().integrated && device.info().arch.rfind("apple", 0) == 0) {
      // On Apple unified memory, recommendedMaxWorkingSetSize is a soft budget; weights
      // (e.g. with --spec on 64 GB Macs) can slightly exceed it, reporting free_b == 0.
      // Allow a bounded small KV pool so the engine starts cleanly without blowing wired RAM.
      want = size_t{96} << 20;
    } else {
      want = 0;
    }
    if (opt_.auto_limit > 0) want = std::min(want, opt_.auto_limit);
    // More than every slot at full length is never used.
    const size_t most = static_cast<size_t>(opt_.max_seqs) * layout_.layers * blocks_per_seq_;
    want = std::min(want, most * layout_.block_bytes);
  }
  const size_t n = std::min<size_t>(want / layout_.block_bytes, std::numeric_limits<int32_t>::max());
  if (n < static_cast<size_t>(layout_.layers))
    return resource_exhausted("no room for a KV pool: %zu bytes hold %zu blocks, one position needs %d", want, n, layout_.layers);
  TS_ASSIGN_OR_RETURN(pool_, device.alloc(n * layout_.block_bytes));
  if (stream) {
    TS_RETURN_IF_ERROR(device.fill_bytes_async(pool_, 0, 0, pool_.size(), *stream));
  } else {
    TS_ASSIGN_OR_RETURN(std::unique_ptr<backend::Stream> zs, device.create_stream());
    TS_RETURN_IF_ERROR(device.fill_bytes_async(pool_, 0, 0, pool_.size(), *zs));
    Status sync_st = zs->synchronize();
    if (!sync_st.is_ok()) {
      (void)zs->synchronize();
      return sync_st;
    }
  }
  num_blocks_ = static_cast<int>(n);
  view_.pool = pool_.data();
  view_.num_blocks = num_blocks_;
  free_.clear();
  free_.reserve(n);
  for (int i = num_blocks_ - 1; i >= 0; --i) free_.push_back(i);
  if (longest_sequence() < opt_.max_context)
    TS_LOG_WARN("KV pool: %.2f GB (%s) hold one sequence of at most %d of the model's %d positions; longer requests are refused",
                n * static_cast<double>(layout_.block_bytes) / 1e9, layout_.format.c_str(), longest_sequence(), opt_.max_context);
  return Status::ok();
}

int KvPool::blocks_for_cap(int cap) const {
  if (layout_.layers == 0 || cap <= 0) return 0;
  return div_up(cap, layout_.block_tokens) * layout_.layers;
}

int KvPool::longest_sequence() const {
  if (layout_.layers == 0) return opt_.max_context;
  return static_cast<int>(std::min<int64_t>(opt_.max_context,
                                            static_cast<int64_t>(num_blocks_ / layout_.layers) * layout_.block_tokens));
}

Status KvPool::reserve(backend::Device& device, int seq, int cap) {
  if (seq < 0 || seq >= opt_.max_seqs || cap < 1 || cap > opt_.max_context)
    return invalid_argument("KV pool: slot %d, cap %d", seq, cap);
  if (layout_.layers == 0) return Status::ok();
  std::vector<int32_t>& held = held_[static_cast<size_t>(seq)];
  if (!held.empty()) return internal_error("KV pool: slot %d already holds blocks", seq);
  const int need = blocks_for_cap(cap);
  if (need > blocks_free()) return resource_exhausted("cap %d needs %d KV blocks, %d free", cap, need, blocks_free());
  const int nb = need / layout_.layers;
  std::vector<int32_t> table(static_cast<size_t>(layout_.layers) * blocks_per_seq_, -1);
  held.reserve(static_cast<size_t>(need));
  for (int l = 0; l < layout_.layers; ++l)
    for (int j = 0; j < nb; ++j) {
      const int32_t b = free_.back();
      free_.pop_back();
      held.push_back(b);
      table[static_cast<size_t>(l) * blocks_per_seq_ + j] = b;
    }
  Status s = device.copy_to_device(table_, static_cast<size_t>(seq) * table.size() * 4, table.data(), table.size() * 4);
  if (!s.is_ok()) release(seq);
  return s;
}

Status KvPool::clear_layer(backend::Device& device, backend::Stream& stream, int seq, int layer) {
  if (seq < 0 || seq >= opt_.max_seqs || layer < 0 || layer >= layout_.layers)
    return invalid_argument("KV pool: slot %d, layer %d", seq, layer);
  const auto& held = held_[static_cast<size_t>(seq)];
  const size_t count = held.size() / static_cast<size_t>(layout_.layers);
  if (!count) return invalid_argument("KV pool: slot %d has no reservation", seq);
  const size_t end = (layer + 1) * count;
  for (size_t i = end - count; i < end;) {
    size_t j = i + 1;
    while (j < end && held[j] == held[j - 1] + 1) ++j;
    TS_RETURN_IF_ERROR(device.fill_bytes_async(pool_, static_cast<size_t>(held[i]) * layout_.block_bytes, 0,
                                               (j - i) * layout_.block_bytes, stream));
    i = j;
  }
  return Status::ok();
}

void KvPool::release(int seq) {
  std::vector<int32_t>& held = held_[static_cast<size_t>(seq)];
  free_.insert(free_.end(), held.rbegin(), held.rend());
  held.clear();
}

}  // namespace lm
}  // namespace ts
