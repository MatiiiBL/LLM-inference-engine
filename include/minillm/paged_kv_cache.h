// minillm — paged_kv_cache.h
//
// A vLLM-style paged KV cache (Kwon et al., "Efficient Memory Management for
// Large Language Model Serving with PagedAttention", SOSP 2023). Keys and
// values live in fixed-size blocks of block_size positions, drawn from one
// pool allocated up front. Each sequence maps its positions to blocks through
// a block table, so it holds ceil(length / block_size) blocks rather than a
// max_seq_len reservation, and sequences with a common prefix share its
// blocks:
//
//   position p of a sequence  ->  block block_table[p / block_size],
//                                 slot  p % block_size
//
// Sharing is by reference count. fork() hands a new sequence its parent's
// blocks and copies nothing. A block with more than one reference is never
// written: the first append() that would write into one copies it first
// (copy-on-write), and since appends only ever write at the end, only the
// last, partly filled block of a sequence can need that copy. With prefix
// caching on, full blocks are also indexed by the tokens they hold, so a new
// sequence whose prompt begins like an earlier one reuses that one's blocks
// (create_with_prefix): vLLM's automatic prefix caching.
//
// Model::forward(PagedKVCache&, ...) (model.h) runs a pass against one
// sequence. The model's own contiguous KVCache (kv_cache.h) stays the
// default path; the two compute the same logits.
//
// THIS HEADER IS FROZEN. See docs/ARCHITECTURE.md.

#ifndef MINILLM_PAGED_KV_CACHE_H
#define MINILLM_PAGED_KV_CACHE_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

#include "minillm/config.h"
#include "minillm/tensor.h"

namespace minillm {

/// Index of a block in the pool, in [0, n_blocks).
using BlockId = std::int32_t;

/// Handle of a sequence in a PagedKVCache. Handed out in increasing order
/// from 0 and never reused within one cache, so a stale handle cannot
/// silently name a newer sequence.
using SeqId = std::int64_t;

/// Reference counts and the free list for a pool of n_blocks blocks. Knows
/// nothing about what the blocks hold.
///
/// The free list is a queue: allocate() hands out the block that has been
/// free longest, and release() puts a block at the back. Initially the
/// blocks are queued in ascending id order, so allocation order is
/// deterministic. Under prefix caching a released block keeps its cached
/// contents until it is handed out again, so the queue makes eviction
/// least-recently-released first.
///
/// Every operation is O(1).
class BlockAllocator {
 public:
  /// An empty allocator: no blocks.
  BlockAllocator();
  /// Every block free, refcount 0. Throws std::invalid_argument unless
  /// 0 < n_blocks <= INT32_MAX.
  explicit BlockAllocator(std::int64_t n_blocks);
  ~BlockAllocator();

  BlockAllocator(BlockAllocator&&) noexcept;
  BlockAllocator& operator=(BlockAllocator&&) noexcept;
  BlockAllocator(const BlockAllocator&) = delete;
  BlockAllocator& operator=(const BlockAllocator&) = delete;

  std::int64_t n_blocks() const;
  /// Blocks with refcount 0, cached ones included.
  std::int64_t free_blocks() const;
  /// Blocks with refcount > 0: n_blocks() - free_blocks().
  std::int64_t used_blocks() const;

  /// Takes the block at the front of the free list; its refcount becomes 1.
  /// Throws std::runtime_error if no block is free.
  BlockId allocate();
  /// Takes one particular free block off the free list, refcount 1: how a
  /// prefix cache revives a released block whose contents it still trusts.
  /// Throws std::out_of_range for an id outside [0, n_blocks), and
  /// std::logic_error if the block is not free.
  void acquire(BlockId id);
  /// One more reference to a block in use. Throws std::out_of_range for an
  /// id outside [0, n_blocks), std::logic_error if the block is free.
  void retain(BlockId id);
  /// Drops one reference. Returns true if that was the last one: the block
  /// is then free, at the back of the free list. Throws like retain().
  bool release(BlockId id);

  /// References to `id`; 0 when it is free. Throws std::out_of_range.
  std::int32_t refcount(BlockId id) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/// A snapshot of how a PagedKVCache uses its pool. Counts are exact; the
/// byte figures count K and V for every layer.
struct PagedKVCacheStats {
  std::int64_t block_size = 0;     ///< positions per block
  std::int64_t n_blocks = 0;       ///< blocks in the pool
  std::int64_t used_blocks = 0;    ///< blocks some sequence references
  std::int64_t free_blocks = 0;    ///< n_blocks - used_blocks
  std::int64_t cached_blocks = 0;  ///< free blocks the prefix cache still holds
  std::int64_t shared_blocks = 0;  ///< used blocks referenced more than once
  std::int64_t sequences = 0;      ///< live sequences
  /// Sum of length(seq) over every live sequence: the positions a cache
  /// without sharing would have to store.
  std::int64_t logical_tokens = 0;
  /// Distinct (block, slot) pairs that hold a valid position of at least one
  /// sequence. A slot shared by several sequences counts once.
  std::int64_t slots_used = 0;
  /// used_blocks * block_size.
  std::int64_t slots_allocated = 0;
  /// 2 * n_layers * block_size * n_kv_heads * head_dim * sizeof(float).
  std::size_t bytes_per_block = 0;
  /// n_blocks * bytes_per_block: the pool, allocated at construction.
  std::size_t bytes_pool = 0;
  /// used_blocks * bytes_per_block.
  std::size_t bytes_used = 0;
  /// Blocks copied by copy-on-write since construction.
  std::int64_t cow_copies = 0;
  /// Positions create_with_prefix() took from the prefix cache instead of
  /// leaving them to be computed, since construction.
  std::int64_t prefix_hit_tokens = 0;

  /// Internal fragmentation: the share of allocated slots that hold no valid
  /// position, 1 - slots_used / slots_allocated; 0 when nothing is
  /// allocated. Only a sequence's last block can be partly empty, so this
  /// stays below block_size / (positions per sequence).
  double internal_fragmentation() const;
  /// logical_tokens / slots_used: positions served per stored slot, 1
  /// without sharing; 0 when nothing is stored.
  double sharing_factor() const;
};

/// Paged K/V storage for any number of sequences, one model geometry.
///
/// Layout: K and V are each one F32 pool of shape
///   [n_layers, n_blocks, block_size, n_kv_heads, head_dim]
/// allocated (uninitialized) at construction and never resized. Block b of
/// layer l is one contiguous [block_size, n_kv_heads, head_dim] run, laid out
/// like the same positions of a KVCache layer, so position p of a sequence
/// is the n_kv_heads * head_dim floats at slot p % block_size of block
/// block_table[p / block_size]. A block id stands for the same block in
/// every layer: one allocation covers all of them.
///
/// Invariants, after every call that returns normally:
///   1. block_table(seq).size() == ceil(length(seq) / block_size): no
///      sequence holds a block its positions do not reach.
///   2. A block's refcount is the number of block-table entries, over every
///      sequence, that name it. A block is free exactly when no table does.
///   3. A block is written only while its refcount is 1 and it is not in the
///      prefix cache. append() makes that true for every block it will
///      write, copying a shared or cached one first.
///   4. A block in the prefix cache is full, and holds the keys and values
///      of exactly the token prefix it is indexed under; nothing ever writes
///      it again.
///   5. Positions [0, length(seq)) of a sequence are its tokens(seq), in
///      order, once the pass that appended them has written them.
///
/// The write protocol, which Model's paged overloads follow:
///   cache.append(seq, start, tokens);    // positions [start, start + n) exist
///   k_slot / v_slot(seq, layer, pos);    // every layer, every new pos: write
///   cache.commit(seq);                   // written: full blocks may be cached
///
/// Not thread-safe: one call at a time, as for Model.
class PagedKVCache {
 public:
  /// An empty cache: no pool, no sequences.
  PagedKVCache();

  /// Allocates both pools. Throws std::invalid_argument if any extent is
  /// <= 0, n_blocks > INT32_MAX, or the pools' size does not fit int64
  /// elements.
  PagedKVCache(std::int64_t n_layers, std::int64_t n_kv_heads, std::int64_t head_dim,
               std::int64_t block_size, std::int64_t n_blocks, bool prefix_caching = false);

  /// The geometry of `cfg` (num_hidden_layers, num_key_value_heads,
  /// head_dim). Throws like the constructor.
  static PagedKVCache for_model(const ModelConfig& cfg, std::int64_t block_size,
                                std::int64_t n_blocks, bool prefix_caching = false);

  ~PagedKVCache();
  PagedKVCache(PagedKVCache&&) noexcept;
  PagedKVCache& operator=(PagedKVCache&&) noexcept;
  PagedKVCache(const PagedKVCache&) = delete;
  PagedKVCache& operator=(const PagedKVCache&) = delete;

  std::int64_t n_layers() const;
  std::int64_t n_kv_heads() const;
  std::int64_t head_dim() const;
  std::int64_t block_size() const;
  std::int64_t n_blocks() const;
  bool prefix_caching() const;
  /// Blocks an append() may take: free blocks, cached ones included.
  std::int64_t free_blocks() const;

  // ---- Sequences -----------------------------------------------------------

  /// A new empty sequence.
  SeqId create();

  /// A new sequence that starts with the longest prefix of `tokens` the
  /// prefix cache holds: its first m positions reuse cached blocks (their
  /// references go up; nothing is copied or computed), and length(seq) == m,
  /// tokens(seq) == tokens[0, m). The caller computes the rest with
  /// Model::forward(cache, seq, tokens.subspan(m), m).
  ///
  /// The match runs whole blocks from position 0, each compared token for
  /// token with what the cached block holds (never by hash alone), and m is
  /// the matched blocks' positions capped at tokens.size() - 1, so at least
  /// one token is always left to compute: the pass that produces the next
  /// token's logits. When the cap bites, the sequence ends partway into a
  /// cached block, and the next append() copies it before writing there.
  /// Without prefix caching, or without a match, m is 0, as for create().
  ///
  /// Throws std::invalid_argument if tokens is empty.
  SeqId create_with_prefix(std::span<const std::int32_t> tokens);

  /// A new sequence identical to `parent`: the same length and tokens, and
  /// the same blocks, each with one more reference. Copies no keys or
  /// values; whichever of the two next writes a shared block copies it then.
  /// Throws std::out_of_range if parent is not a live sequence.
  SeqId fork(SeqId parent);

  /// Ends a sequence, dropping its reference to each of its blocks. A block
  /// whose last reference goes is free again, and with prefix caching keeps
  /// its contents (if it is in the cache) until allocate() hands it out.
  /// Throws std::out_of_range if seq is not a live sequence.
  void erase(SeqId seq);

  bool contains(SeqId seq) const;

  /// Positions the sequence holds. Throws std::out_of_range for an unknown
  /// seq, as do all the per-sequence accessors below.
  std::int64_t length(SeqId seq) const;
  /// The token id at each position, [length(seq)]. Valid until the next
  /// non-const call.
  std::span<const std::int32_t> tokens(SeqId seq) const;
  /// The sequence's blocks in position order, [ceil(length / block_size)].
  /// Valid until the next non-const call.
  std::span<const BlockId> block_table(SeqId seq) const;

  // ---- Writing ---------------------------------------------------------------

  /// Blocks append(seq, start, n tokens) would allocate, a copy on write
  /// included. Blocks its truncation to `start` would free are not
  /// subtracted, so blocks_needed(...) <= free_blocks() guarantees the append
  /// succeeds (it can also succeed with less). For admission control.
  /// Throws std::out_of_range for an unknown seq or start outside
  /// [0, length(seq)], std::invalid_argument if n <= 0 or start + n does not
  /// fit int64.
  std::int64_t blocks_needed(SeqId seq, std::int64_t start, std::int64_t n) const;

  /// Makes positions [start, start + n) of `seq` exist for a pass to write,
  /// n = tokens.size(): positions from `start` on are dropped first (as
  /// truncate(seq, start) — this is how a pass rewinds), blocks are
  /// appended until the sequence reaches start + n positions, and the block
  /// holding `start` is copied first if it is shared or cached (invariant
  /// 3). The copy carries the block's first start % block_size slots in
  /// every layer. Afterwards length(seq) == start + n, tokens(seq) ends with
  /// `tokens`, and the new positions' keys and values are unspecified until
  /// written.
  ///
  /// All or nothing: throws std::out_of_range for an unknown seq or start
  /// outside [0, length(seq)], std::invalid_argument if tokens is empty, and
  /// std::runtime_error if the pool cannot supply the blocks — each before
  /// changing anything.
  void append(SeqId seq, std::int64_t start, std::span<const std::int32_t> tokens);

  /// Declares every position of `seq` written. With prefix caching, each of
  /// its full blocks not yet in the cache is entered under its token prefix
  /// (invariant 4); without, it does nothing. Idempotent. Throws
  /// std::out_of_range for an unknown seq.
  void commit(SeqId seq);

  /// Drops positions [len, length(seq)): length(seq) becomes len, and blocks
  /// past ceil(len / block_size) lose this sequence's reference. Rolling
  /// back rejected draft tokens is exactly this. The block now holding the
  /// last position stays shared or cached if it was; the next append()
  /// copies it. Throws std::out_of_range for an unknown seq or len outside
  /// [0, length(seq)].
  void truncate(SeqId seq, std::int64_t len);

  /// Writable pointer to position `pos` of `seq` in `layer`: n_kv_heads *
  /// head_dim contiguous floats, [kv_head][head_dim]. Throws
  /// std::out_of_range for an unknown seq, a layer outside [0, n_layers) or
  /// pos outside [0, length(seq)), and std::logic_error if the block holding
  /// pos may not be written (invariant 3): writing it would change another
  /// sequence's keys, or a cached prefix.
  float* k_slot(SeqId seq, std::int64_t layer, std::int64_t pos);
  float* v_slot(SeqId seq, std::int64_t layer, std::int64_t pos);

  // ---- Reading ---------------------------------------------------------------

  /// Non-owning view [block_size, n_kv_heads, head_dim] of one block of one
  /// layer, contiguous. Throws std::out_of_range for a layer or block out of
  /// range.
  Tensor k_block(std::int64_t layer, BlockId block) const;
  Tensor v_block(std::int64_t layer, BlockId block) const;

  /// Copies positions [0, length(seq)) of one layer into k_out and v_out,
  /// which must be F32 contiguous [length(seq), n_kv_heads, head_dim]: the
  /// view KVCache::k(layer, length) would give for the same sequence. The
  /// reference against which paged reads are tested. Throws
  /// std::out_of_range for an unknown seq or layer, std::invalid_argument for
  /// a wrong output shape or dtype.
  void gather(SeqId seq, std::int64_t layer, Tensor& k_out, Tensor& v_out) const;

  /// How the pool is used right now. O(total blocks in every block table).
  PagedKVCacheStats stats() const;
  /// The reference counts.
  const BlockAllocator& allocator() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/// ops::attention for one layer of one sequence, reading keys and values
/// through its block table instead of from a contiguous view. The result is
/// that of
///
///   cache.gather(seq, layer, k, v);
///   ops::attention(q, k, v, start_pos, scale, out);
///
/// without the copy: within tol::kAttention of ref::attention on the
/// gathered tensors, and independent of the thread count.
///
///   q          [n_tokens, n_q_heads, head_dim]  F32 contiguous, RoPE'd
///   start_pos  absolute position of q row 0; row t attends to positions
///              [0, start_pos + t], so start_pos + n_tokens <= length(seq)
///   out        [n_tokens, n_q_heads, head_dim]  F32 contiguous, overwritten
///
/// Throws std::out_of_range for an unknown seq or a layer out of range, and
/// std::invalid_argument for a shape or dtype ops::attention would reject
/// (head_dim not the cache's, n_q_heads not a multiple of its n_kv_heads),
/// a negative start_pos, or start_pos + n_tokens > length(seq).
void paged_attention(const Tensor& q, const PagedKVCache& cache, SeqId seq, std::int64_t layer,
                     std::int64_t start_pos, float scale, Tensor& out);

}  // namespace minillm

#endif  // MINILLM_PAGED_KV_CACHE_H
