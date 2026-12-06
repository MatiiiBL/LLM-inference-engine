// PagedKeys: one KV head of one layer of a paged sequence as a key source
// for the attention kernel (attention_kernel.h). paged_attention.cpp builds
// one per KV head. Private to src/attention/ and tests/paged_kv/, which
// checks the runs it hands out.
//
// The pool's layout, [n_layers, n_blocks, block_size, n_kv_heads, head_dim]
// (paged_kv_cache.h), puts slot 0 of block b + 1 exactly slot_floats past
// the last slot of block b. So wherever a block table lists blocks that
// follow each other in the pool (table[i + 1] == table[i] + 1), their keys
// are one strided run, just like a contiguous view's, and for_each_run hands
// the whole stretch to the kernel at once. Only where the table jumps does
// the kernel start a new run, and so reload the tile's query or output
// slices. A sequence that took its blocks from a fresh pool holds ascending
// ids (BlockAllocator queues them so) and costs nothing extra. erase() and
// truncate() release a sequence's blocks last first, though, so a sequence
// that takes over a whole erased table holds it in descending order, which
// cannot merge.
//
// The runs decide only where values are loaded from: the kernel
// (attend_keys()) sums every score and every output element over the same
// keys in the same order whatever the runs are, so merging them changes no
// bit of the result.

#ifndef MINILLM_SRC_ATTENTION_PAGED_KEYS_H
#define MINILLM_SRC_ATTENTION_PAGED_KEYS_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

#include "minillm/paged_kv_cache.h"

namespace minillm::paged_detail {

/// One KV head's keys and values in one layer of a paged sequence: key j is
/// slot j % block_size of block table[j / block_size].
struct PagedKeys {
  const float* k;  ///< this KV head's row in slot 0 of block 0 of the layer
  const float* v;
  std::span<const BlockId> table;
  std::int64_t block_size;
  std::int64_t slot_floats;   ///< n_kv_heads * head_dim: consecutive slots
  std::int64_t block_floats;  ///< block_size * slot_floats: consecutive blocks

  /// The key source protocol of attention_detail::ContiguousKeys: calls
  /// f(offset, k, k_stride, v, v_stride, count) for runs that together
  /// cover keys [begin, begin + n) in increasing order. Each run is as long
  /// as the pool allows: it ends at key begin + n or where the next key is
  /// not slot_floats past the previous one, i.e. at a block boundary where
  /// the table does not continue with the next block id.
  ///
  /// Requires 0 <= begin, n > 0 and begin + n <= block_size * table.size().
  template <class F>
  void for_each_run(std::int64_t begin, std::int64_t n, F&& f) const {
    for (std::int64_t done = 0; done < n;) {
      const std::int64_t j = begin + done;
      auto b = static_cast<std::size_t>(j / block_size);
      const std::int64_t slot = j % block_size;
      const std::int64_t at = std::int64_t{table[b]} * block_floats + slot * slot_floats;
      // To the end of block b, then whole blocks while the table goes on
      // with the block that follows in the pool. A run that stops short of
      // n stops at the end of block b, so key begin + done + run is slot 0
      // of block b + 1, which the table therefore holds.
      std::int64_t run = std::min(block_size - slot, n - done);
      while (done + run < n && std::int64_t{table[b + 1]} == std::int64_t{table[b]} + 1) {
        ++b;
        run = std::min(run + block_size, n - done);
      }
      f(done, k + at, slot_floats, v + at, slot_floats, run);
      done += run;
    }
  }
};

}  // namespace minillm::paged_detail

#endif  // MINILLM_SRC_ATTENTION_PAGED_KEYS_H
