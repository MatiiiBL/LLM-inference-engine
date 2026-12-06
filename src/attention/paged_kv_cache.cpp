// PagedKVCache — owned by the paged-KV workflow.
//
// Block tables over one K and one V pool, with reference-counted sharing,
// copy-on-write and optional prefix caching (paged_kv_cache.h, and
// design/spec-decoding-and-paged-kv.md §3 for the invariants).
//
// Storage: each pool is one F32 Tensor of shape
// [n_layers * n_blocks, block_size, n_kv_heads, head_dim] (Tensor stops at
// rank 4; this is the header's 5-d layout with the first two dimensions
// merged), so row(layer * n_blocks + block) is one block of one layer. The
// tensors view storage the cache allocates itself with new float[], which
// leaves it uninitialized (Tensor::empty would zero every byte, making the
// whole pool resident at construction). Nothing touches a block until a pass
// writes it, and on macOS and Linux a large allocation's pages cost memory
// only once written: a pool sized for the worst case costs, at first, only
// the blocks in use. Not for long under churn, though: the free list hands
// out the block free longest, so a cache that keeps taking and releasing
// blocks writes every block in turn, and the whole pool becomes resident.
// The memory a paged cache saves is in the pool it needs, the blocks in use
// at the peak (stats().used_blocks), not in what an oversized pool leaves
// untouched.
//
// Sequences: a token list and a block table each. A sequence's blocks always
// form a chain from position 0 (truncation drops whole blocks from the end,
// and appends add them at the end), which is what makes the prefix cache
// below exact.
//
// Prefix caching. A block that commit() finds full is entered into an index
// under key = hash(parent's key, its block_size tokens), the parent being the
// sequence's previous block (paged_detail::kRootKey for the first). Each
// cached block records its tokens, its parent's id, and the parent's
// generation at that moment; a block's generation goes up whenever it leaves
// the cache. create_with_prefix() walks the prompt a block at a time and
// accepts a candidate only if it is cached, its tokens equal the prompt's,
// and it was cached as the child of exactly the block matched one step
// before, in that block's current generation. By induction the matched
// blocks hold the keys and values of exactly the prompt's prefix, computed
// by the very passes that computed them for the sequence that cached them,
// so a hit changes no bit of any later logit. The hash only finds
// candidates: a collision costs a token comparison, never a wrong match.
//
// Eviction is the allocator's free list: allocate() hands out the block free
// longest, and if that block is cached, it leaves the index (and its
// generation goes up, which strands its cached children: they stay in the
// index, unreachable, until they are evicted in turn). Sequences release
// their blocks last block first, so of one sequence's blocks the deepest are
// evicted first and the shared beginnings of prompts last.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "minillm/paged_kv_cache.h"
#include "paged_kv_cache_detail.h"

namespace minillm {
namespace paged_detail {
namespace {

BlockHashFn g_hash_for_new_caches = nullptr;

std::uint64_t mix64(std::uint64_t x) {
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return x;
}

}  // namespace

std::uint64_t block_hash(std::uint64_t parent_key, std::span<const std::int32_t> tokens) {
  std::uint64_t h = mix64(parent_key + 0x9e3779b97f4a7c15ULL);
  for (const std::int32_t t : tokens) h = mix64(h ^ static_cast<std::uint32_t>(t));
  return h;
}

BlockHashFn set_block_hash_for_testing(BlockHashFn fn) {
  const BlockHashFn previous = g_hash_for_new_caches;
  g_hash_for_new_caches = fn;
  return previous;
}

}  // namespace paged_detail

namespace {

constexpr BlockId kNone = -1;

[[noreturn]] void bad_argument(const std::string& message) {
  throw std::invalid_argument("PagedKVCache: " + message);
}

[[noreturn]] void out_of_range(const std::string& message) {
  throw std::out_of_range("PagedKVCache: " + message);
}

/// ceil(a / b) for a >= 0 and b > 0, without forming a + b - 1, which
/// overflows for a near INT64_MAX.
std::int64_t ceil_div(std::int64_t a, std::int64_t b) { return a / b + (a % b != 0 ? 1 : 0); }

/// a * b, or -1 if it does not fit int64 (both non-negative).
std::int64_t checked_mul(std::int64_t a, std::int64_t b) {
  if (a < 0 || b < 0) return -1;
  if (a != 0 && b > std::numeric_limits<std::int64_t>::max() / a) return -1;
  return a * b;
}

std::string str(std::int64_t v) { return std::to_string(v); }

/// True if `inner` points into `v`'s storage: a caller may hand append() a
/// span of the very sequence's tokens (to recompute positions from them),
/// which growing the sequence would free.
bool points_into(std::span<const std::int32_t> inner, const std::vector<std::int32_t>& v) {
  if (inner.empty() || v.capacity() == 0) return false;
  const std::less<const std::int32_t*> before;
  return !before(inner.data(), v.data()) && before(inner.data(), v.data() + v.capacity());
}

}  // namespace

double PagedKVCacheStats::internal_fragmentation() const {
  if (slots_allocated == 0) return 0.0;
  return 1.0 - static_cast<double>(slots_used) / static_cast<double>(slots_allocated);
}

double PagedKVCacheStats::sharing_factor() const {
  if (slots_used == 0) return 0.0;
  return static_cast<double>(logical_tokens) / static_cast<double>(slots_used);
}

struct PagedKVCache::Impl {
  struct Sequence {
    std::vector<std::int32_t> tokens;  ///< [length]
    std::vector<BlockId> table;        ///< [ceil(length / block_size)]
  };

  /// What the prefix cache knows about one block.
  struct CacheEntry {
    bool cached = false;
    std::uint64_t key = 0;
    BlockId parent = kNone;          ///< the block before it when it was cached
    std::uint64_t parent_gen = 0;    ///< that block's generation then
    std::uint64_t gen = 0;           ///< goes up each time this block leaves the cache
  };

  std::int64_t n_layers = 0;
  std::int64_t n_kv_heads = 0;
  std::int64_t head_dim = 0;
  std::int64_t block_size = 0;
  std::int64_t n_blocks = 0;
  bool prefix_caching = false;
  std::int64_t slot_floats = 0;   ///< n_kv_heads * head_dim: one position of one layer
  std::int64_t block_floats = 0;  ///< block_size * slot_floats: one block of one layer

  std::unique_ptr<float[]> k_storage;  ///< uninitialized; see the file comment
  std::unique_ptr<float[]> v_storage;
  Tensor k_pool;  ///< views of the storage: [n_layers * n_blocks, block_size, n_kv_heads, head_dim]
  Tensor v_pool;
  BlockAllocator alloc;

  std::unordered_map<SeqId, Sequence> seqs;
  SeqId next_id = 0;

  // Prefix caching; empty without it.
  paged_detail::BlockHashFn hash = paged_detail::block_hash;
  std::vector<CacheEntry> entries;                               ///< [n_blocks]
  std::vector<std::int32_t> cached_tokens;                       ///< [n_blocks * block_size]
  std::unordered_map<std::uint64_t, std::vector<BlockId>> index;  ///< key -> cached blocks
  std::int64_t n_cached = 0;

  std::int64_t cow_copies = 0;
  std::int64_t prefix_hit_tokens = 0;

  Sequence& sequence(SeqId id, const char* fn) {
    const auto it = seqs.find(id);
    if (it == seqs.end()) out_of_range(std::string(fn) + ": no live sequence " + str(id));
    return it->second;
  }
  const Sequence& sequence(SeqId id, const char* fn) const {
    return const_cast<Impl*>(this)->sequence(id, fn);
  }

  void check_layer(std::int64_t layer, const char* fn) const {
    if (layer < 0 || layer >= n_layers) {
      out_of_range(std::string(fn) + ": layer " + str(layer) + " outside [0, " + str(n_layers) +
                   ")");
    }
  }

  /// Blocks that hold `positions` positions. An empty cache (no pool, block
  /// size 0) counts a block per position, none of which it can supply.
  std::int64_t blocks_for(std::int64_t positions) const {
    return block_size == 0 ? positions : ceil_div(positions, block_size);
  }

  bool is_cached(BlockId b) const {
    return prefix_caching && entries[static_cast<std::size_t>(b)].cached;
  }

  /// Invariant 3: only a block this sequence alone holds, outside the prefix
  /// cache, may be written.
  bool writable(BlockId b) const { return alloc.refcount(b) == 1 && !is_cached(b); }

  /// 1 if appending at `start` must first copy the block holding it.
  std::int64_t cow_needed(const Sequence& s, std::int64_t start) const {
    if (block_size == 0 || start % block_size == 0) return 0;
    return writable(s.table[static_cast<std::size_t>(start / block_size)]) ? 0 : 1;
  }

  /// Floats from the start of a pool to slot `slot` of block `b` in `layer`.
  std::int64_t offset(std::int64_t layer, BlockId b, std::int64_t slot) const {
    return (layer * n_blocks + b) * block_floats + slot * slot_floats;
  }

  /// offset() of position `pos` of sequence `id` in `layer`, after every
  /// check k_slot() and v_slot() document.
  std::int64_t write_offset(SeqId id, std::int64_t layer, std::int64_t pos, const char* fn) const {
    const Sequence& s = sequence(id, fn);
    check_layer(layer, fn);
    const auto len = static_cast<std::int64_t>(s.tokens.size());
    if (pos < 0 || pos >= len) {
      out_of_range(std::string(fn) + ": position " + str(pos) + " outside [0, " + str(len) +
                   ") of sequence " + str(id));
    }
    const BlockId b = s.table[static_cast<std::size_t>(pos / block_size)];
    const std::int32_t refs = alloc.refcount(b);
    if (refs != 1 || is_cached(b)) {
      throw std::logic_error(
          "PagedKVCache: " + std::string(fn) + ": block " + str(b) + ", which holds position " +
          str(pos) + " of sequence " + str(id) + ", may not be written: " +
          (refs != 1 ? "it is shared (refcount " + str(refs) + ")" : "it is in the prefix cache") +
          "; append() copies such a block before a pass writes there");
    }
    return offset(layer, b, pos % block_size);
  }

  void uncache(BlockId b) {
    CacheEntry& e = entries[static_cast<std::size_t>(b)];
    std::vector<BlockId>& bucket = index[e.key];
    bucket.erase(std::find(bucket.begin(), bucket.end(), b));
    if (bucket.empty()) index.erase(e.key);
    e.cached = false;
    ++e.gen;
    --n_cached;
  }

  /// allocate(), evicting the block from the prefix cache if it was there.
  BlockId take_block() {
    const BlockId b = alloc.allocate();
    if (is_cached(b)) uncache(b);
    return b;
  }

  /// Drops the sequence's blocks from index `keep` on, the last one first.
  void drop_blocks(Sequence& s, std::size_t keep) {
    while (s.table.size() > keep) {
      alloc.release(s.table.back());
      s.table.pop_back();
    }
  }

  /// The cached block holding `tokens` (block_size of them) right after
  /// `parent` (kNone: at position 0), under `key`; kNone if there is none.
  BlockId find_cached(std::uint64_t key, std::span<const std::int32_t> tokens,
                      BlockId parent) const {
    const auto it = index.find(key);
    if (it == index.end()) return kNone;
    for (const BlockId b : it->second) {
      const CacheEntry& e = entries[static_cast<std::size_t>(b)];
      if (!e.cached || e.key != key || e.parent != parent) continue;
      if (parent != kNone && e.parent_gen != entries[static_cast<std::size_t>(parent)].gen) {
        continue;
      }
      const std::int32_t* held = cached_tokens.data() + b * block_size;
      if (std::equal(tokens.begin(), tokens.end(), held)) return b;
    }
    return kNone;
  }
};

PagedKVCache::PagedKVCache() : impl_(std::make_unique<Impl>()) {}

PagedKVCache::PagedKVCache(std::int64_t n_layers, std::int64_t n_kv_heads, std::int64_t head_dim,
                           std::int64_t block_size, std::int64_t n_blocks, bool prefix_caching)
    : impl_(std::make_unique<Impl>()) {
  if (n_layers <= 0 || n_kv_heads <= 0 || head_dim <= 0 || block_size <= 0 || n_blocks <= 0) {
    bad_argument("all extents must be positive, got n_layers=" + str(n_layers) +
                 " n_kv_heads=" + str(n_kv_heads) + " head_dim=" + str(head_dim) +
                 " block_size=" + str(block_size) + " n_blocks=" + str(n_blocks));
  }
  if (n_blocks > std::numeric_limits<BlockId>::max()) {
    bad_argument("n_blocks " + str(n_blocks) + " exceeds the largest BlockId, " +
                 str(std::numeric_limits<BlockId>::max()));
  }
  const std::int64_t slot = checked_mul(n_kv_heads, head_dim);
  const std::int64_t block = checked_mul(block_size, slot);
  const std::int64_t rows = checked_mul(n_layers, n_blocks);
  const std::int64_t total = checked_mul(rows, block);
  if (slot < 0 || block < 0 || rows < 0 || total < 0) {
    bad_argument("a pool of " + str(n_layers) + " x " + str(n_blocks) + " x " + str(block_size) +
                 " x " + str(n_kv_heads) + " x " + str(head_dim) +
                 " floats does not fit int64 elements");
  }

  Impl& c = *impl_;
  c.n_layers = n_layers;
  c.n_kv_heads = n_kv_heads;
  c.head_dim = head_dim;
  c.block_size = block_size;
  c.n_blocks = n_blocks;
  c.prefix_caching = prefix_caching;
  c.slot_floats = slot;
  c.block_floats = block;
  const Shape pool{rows, block_size, n_kv_heads, head_dim};
  c.k_storage.reset(new float[static_cast<std::size_t>(total)]);
  c.v_storage.reset(new float[static_cast<std::size_t>(total)]);
  c.k_pool = Tensor::wrap(c.k_storage.get(), pool, DType::F32);
  c.v_pool = Tensor::wrap(c.v_storage.get(), pool, DType::F32);
  c.alloc = BlockAllocator(n_blocks);
  if (prefix_caching) {
    if (paged_detail::g_hash_for_new_caches != nullptr) {
      c.hash = paged_detail::g_hash_for_new_caches;
    }
    c.entries.resize(static_cast<std::size_t>(n_blocks));
    c.cached_tokens.resize(static_cast<std::size_t>(checked_mul(n_blocks, block_size)));
  }
}

PagedKVCache PagedKVCache::for_model(const ModelConfig& cfg, std::int64_t block_size,
                                     std::int64_t n_blocks, bool prefix_caching) {
  return PagedKVCache(cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim, block_size,
                      n_blocks, prefix_caching);
}

PagedKVCache::~PagedKVCache() = default;
PagedKVCache::PagedKVCache(PagedKVCache&&) noexcept = default;
PagedKVCache& PagedKVCache::operator=(PagedKVCache&&) noexcept = default;

std::int64_t PagedKVCache::n_layers() const { return impl_->n_layers; }
std::int64_t PagedKVCache::n_kv_heads() const { return impl_->n_kv_heads; }
std::int64_t PagedKVCache::head_dim() const { return impl_->head_dim; }
std::int64_t PagedKVCache::block_size() const { return impl_->block_size; }
std::int64_t PagedKVCache::n_blocks() const { return impl_->n_blocks; }
bool PagedKVCache::prefix_caching() const { return impl_->prefix_caching; }
std::int64_t PagedKVCache::free_blocks() const { return impl_->alloc.free_blocks(); }

// ---------------------------------------------------------------------------
// Sequences
// ---------------------------------------------------------------------------

SeqId PagedKVCache::create() {
  const SeqId id = impl_->next_id;
  impl_->seqs.emplace(id, Impl::Sequence{});
  ++impl_->next_id;
  return id;
}

SeqId PagedKVCache::create_with_prefix(std::span<const std::int32_t> tokens) {
  Impl& c = *impl_;
  if (tokens.empty()) bad_argument("create_with_prefix: tokens is empty");
  const SeqId id = create();
  if (!c.prefix_caching) return id;

  // Whole blocks from position 0, each the cached child of the one before.
  const auto bs = static_cast<std::size_t>(c.block_size);
  std::vector<BlockId> matched;
  BlockId parent = kNone;
  std::uint64_t parent_key = paged_detail::kRootKey;
  for (std::size_t at = 0; at + bs <= tokens.size(); at += bs) {
    const std::span<const std::int32_t> chunk = tokens.subspan(at, bs);
    const std::uint64_t key = c.hash(parent_key, chunk);
    const BlockId hit = c.find_cached(key, chunk, parent);
    if (hit == kNone) break;
    matched.push_back(hit);
    parent = hit;
    parent_key = key;
  }

  // At least one token is left for the caller's pass to compute.
  const std::int64_t m = std::min(static_cast<std::int64_t>(matched.size()) * c.block_size,
                                  static_cast<std::int64_t>(tokens.size()) - 1);
  matched.resize(static_cast<std::size_t>(c.blocks_for(m)));
  Impl::Sequence& s = c.seqs.at(id);
  s.tokens.assign(tokens.begin(), tokens.begin() + m);
  s.table = matched;
  for (const BlockId b : matched) {
    if (c.alloc.refcount(b) == 0) {
      c.alloc.acquire(b);  // free, but still cached: revive it
    } else {
      c.alloc.retain(b);
    }
  }
  c.prefix_hit_tokens += m;
  return id;
}

SeqId PagedKVCache::fork(SeqId parent) {
  Impl& c = *impl_;
  Impl::Sequence copy = c.sequence(parent, "fork");
  for (const BlockId b : copy.table) c.alloc.retain(b);
  const SeqId id = c.next_id;
  c.seqs.emplace(id, std::move(copy));
  ++c.next_id;
  return id;
}

void PagedKVCache::erase(SeqId seq) {
  Impl& c = *impl_;
  c.drop_blocks(c.sequence(seq, "erase"), 0);
  c.seqs.erase(seq);
}

bool PagedKVCache::contains(SeqId seq) const { return impl_->seqs.count(seq) != 0; }

std::int64_t PagedKVCache::length(SeqId seq) const {
  return static_cast<std::int64_t>(impl_->sequence(seq, "length").tokens.size());
}

std::span<const std::int32_t> PagedKVCache::tokens(SeqId seq) const {
  return impl_->sequence(seq, "tokens").tokens;
}

std::span<const BlockId> PagedKVCache::block_table(SeqId seq) const {
  return impl_->sequence(seq, "block_table").table;
}

// ---------------------------------------------------------------------------
// Writing
// ---------------------------------------------------------------------------

std::int64_t PagedKVCache::blocks_needed(SeqId seq, std::int64_t start, std::int64_t n) const {
  const Impl& c = *impl_;
  const Impl::Sequence& s = c.sequence(seq, "blocks_needed");
  const auto len = static_cast<std::int64_t>(s.tokens.size());
  if (start < 0 || start > len) {
    out_of_range("blocks_needed: start " + str(start) + " outside [0, " + str(len) + "]");
  }
  if (n <= 0) bad_argument("blocks_needed: n must be positive, got " + str(n));
  // Written as a subtraction so that a huge n cannot overflow.
  if (n > std::numeric_limits<std::int64_t>::max() - start) {
    bad_argument("blocks_needed: start " + str(start) + " + n " + str(n) +
                 " positions does not fit int64");
  }
  return c.blocks_for(start + n) - c.blocks_for(start) + c.cow_needed(s, start);
}

void PagedKVCache::append(SeqId seq, std::int64_t start, std::span<const std::int32_t> tokens) {
  Impl& c = *impl_;
  Impl::Sequence& s = c.sequence(seq, "append");
  const auto len = static_cast<std::int64_t>(s.tokens.size());
  if (start < 0 || start > len) {
    out_of_range("append: start " + str(start) + " outside [0, " + str(len) + "]");
  }
  if (tokens.empty()) bad_argument("append: tokens is empty");
  std::vector<std::int32_t> own_copy;
  if (points_into(tokens, s.tokens)) {
    own_copy.assign(tokens.begin(), tokens.end());
    tokens = own_copy;
  }

  const std::int64_t new_len = start + static_cast<std::int64_t>(tokens.size());
  const std::int64_t keep = c.blocks_for(start);
  const std::int64_t target = c.blocks_for(new_len);
  const std::int64_t needed = target - keep + c.cow_needed(s, start);
  // What dropping positions [start, len) would return to the pool.
  std::int64_t freed = 0;
  for (std::size_t i = static_cast<std::size_t>(keep); i < s.table.size(); ++i) {
    if (c.alloc.refcount(s.table[i]) == 1) ++freed;
  }
  if (needed > c.alloc.free_blocks() + freed) {
    throw std::runtime_error("PagedKVCache: append: " + str(needed) + " block(s) needed for " +
                             str(static_cast<std::int64_t>(tokens.size())) +
                             " position(s) at " + str(start) + " of sequence " + str(seq) +
                             ", but only " + str(c.alloc.free_blocks() + freed) + " of " +
                             str(c.n_blocks) + " can be freed or are free");
  }
  // The only other way to fail, before anything changes.
  s.table.reserve(static_cast<std::size_t>(target));
  s.tokens.reserve(static_cast<std::size_t>(new_len));

  c.drop_blocks(s, static_cast<std::size_t>(keep));
  s.tokens.resize(static_cast<std::size_t>(start));
  if (c.cow_needed(s, start) != 0) {
    // Copy-on-write: the slots before `start` in every layer, then this
    // sequence's reference moves to the copy.
    BlockId& b = s.table[static_cast<std::size_t>(keep - 1)];
    const BlockId copy = c.take_block();
    const auto bytes =
        static_cast<std::size_t>((start % c.block_size) * c.slot_floats) * sizeof(float);
    for (std::int64_t l = 0; l < c.n_layers; ++l) {
      std::memcpy(c.k_pool.f32() + c.offset(l, copy, 0), c.k_pool.f32() + c.offset(l, b, 0), bytes);
      std::memcpy(c.v_pool.f32() + c.offset(l, copy, 0), c.v_pool.f32() + c.offset(l, b, 0), bytes);
    }
    c.alloc.release(b);
    b = copy;
    ++c.cow_copies;
  }
  while (static_cast<std::int64_t>(s.table.size()) < target) s.table.push_back(c.take_block());
  s.tokens.insert(s.tokens.end(), tokens.begin(), tokens.end());
}

void PagedKVCache::commit(SeqId seq) {
  Impl& c = *impl_;
  const Impl::Sequence& s = c.sequence(seq, "commit");
  if (!c.prefix_caching) return;

  const auto bs = static_cast<std::size_t>(c.block_size);
  const std::size_t full = s.tokens.size() / bs;
  BlockId parent = kNone;
  std::uint64_t parent_key = paged_detail::kRootKey;
  for (std::size_t i = 0; i < full; ++i) {
    const BlockId b = s.table[i];
    Impl::CacheEntry& e = c.entries[static_cast<std::size_t>(b)];
    // A block already cached is this sequence's block i by construction: it
    // was cached by this sequence or one it shares the block with, or
    // matched by create_with_prefix, all with the same tokens and parent.
    //
    // A block not yet cached is entered even if another block already
    // holds the same tokens under the same parent: the copy a capped hit
    // makes of a block-aligned prompt's last block, or two requests that
    // computed the same prompt at once. As vLLM keeps blocks of equal hash,
    // the duplicate stays: find_cached() returns the oldest, the duplicate
    // costs no pool capacity (a cached block is a free block), and it
    // serves, with any children cached under it, once the older one is
    // evicted. Its bits may differ from the original's in the last place
    // (a pass over other rows), so neither may stand in as the other's
    // parent.
    if (!e.cached) {
      const std::span<const std::int32_t> chunk(s.tokens.data() + i * bs, bs);
      e.cached = true;
      e.key = c.hash(parent_key, chunk);
      e.parent = parent;
      e.parent_gen = parent == kNone ? 0 : c.entries[static_cast<std::size_t>(parent)].gen;
      std::copy(chunk.begin(), chunk.end(), c.cached_tokens.begin() + b * c.block_size);
      c.index[e.key].push_back(b);
      ++c.n_cached;
    }
    parent = b;
    parent_key = e.key;
  }
}

void PagedKVCache::truncate(SeqId seq, std::int64_t len) {
  Impl& c = *impl_;
  Impl::Sequence& s = c.sequence(seq, "truncate");
  const auto old_len = static_cast<std::int64_t>(s.tokens.size());
  if (len < 0 || len > old_len) {
    out_of_range("truncate: length " + str(len) + " outside [0, " + str(old_len) + "]");
  }
  c.drop_blocks(s, static_cast<std::size_t>(c.blocks_for(len)));
  s.tokens.resize(static_cast<std::size_t>(len));
}

float* PagedKVCache::k_slot(SeqId seq, std::int64_t layer, std::int64_t pos) {
  return impl_->k_pool.f32() + impl_->write_offset(seq, layer, pos, "k_slot");
}

float* PagedKVCache::v_slot(SeqId seq, std::int64_t layer, std::int64_t pos) {
  return impl_->v_pool.f32() + impl_->write_offset(seq, layer, pos, "v_slot");
}

// ---------------------------------------------------------------------------
// Reading
// ---------------------------------------------------------------------------

Tensor PagedKVCache::k_block(std::int64_t layer, BlockId block) const {
  const Impl& c = *impl_;
  c.check_layer(layer, "k_block");
  if (block < 0 || block >= c.n_blocks) {
    out_of_range("k_block: block " + str(block) + " outside [0, " + str(c.n_blocks) + ")");
  }
  return c.k_pool.row(layer * c.n_blocks + block);
}

Tensor PagedKVCache::v_block(std::int64_t layer, BlockId block) const {
  const Impl& c = *impl_;
  c.check_layer(layer, "v_block");
  if (block < 0 || block >= c.n_blocks) {
    out_of_range("v_block: block " + str(block) + " outside [0, " + str(c.n_blocks) + ")");
  }
  return c.v_pool.row(layer * c.n_blocks + block);
}

void PagedKVCache::gather(SeqId seq, std::int64_t layer, Tensor& k_out, Tensor& v_out) const {
  const Impl& c = *impl_;
  const Impl::Sequence& s = c.sequence(seq, "gather");
  c.check_layer(layer, "gather");
  const auto len = static_cast<std::int64_t>(s.tokens.size());
  const Shape expected{len, c.n_kv_heads, c.head_dim};
  for (const Tensor* t : {&k_out, &v_out}) {
    if (t->dtype() != DType::F32 || t->shape() != expected || !t->is_contiguous()) {
      bad_argument("gather: " + std::string(t == &k_out ? "k_out" : "v_out") +
                   " must be f32 contiguous " + expected.to_string() + ", got " + t->to_string());
    }
  }
  if (len == 0) return;
  const float* k_pool = c.k_pool.f32();
  const float* v_pool = c.v_pool.f32();
  float* k = k_out.f32();
  float* v = v_out.f32();
  for (std::int64_t i = 0; i * c.block_size < len; ++i) {
    const std::int64_t from = c.offset(layer, s.table[static_cast<std::size_t>(i)], 0);
    const std::int64_t n = std::min(c.block_size, len - i * c.block_size);
    const auto bytes = static_cast<std::size_t>(n * c.slot_floats) * sizeof(float);
    std::memcpy(k + i * c.block_floats, k_pool + from, bytes);
    std::memcpy(v + i * c.block_floats, v_pool + from, bytes);
  }
}

PagedKVCacheStats PagedKVCache::stats() const {
  const Impl& c = *impl_;
  PagedKVCacheStats st;
  st.block_size = c.block_size;
  st.n_blocks = c.n_blocks;
  st.used_blocks = c.alloc.used_blocks();
  st.free_blocks = c.alloc.free_blocks();
  st.sequences = static_cast<std::int64_t>(c.seqs.size());

  // Per used block, the most slots any sequence holds valid in it: slots are
  // filled from 0, so that is the block's distinct valid slots.
  std::unordered_map<BlockId, std::int64_t> valid;
  for (const auto& [id, s] : c.seqs) {
    const auto len = static_cast<std::int64_t>(s.tokens.size());
    st.logical_tokens += len;
    for (std::size_t i = 0; i < s.table.size(); ++i) {
      const std::int64_t n =
          std::min(c.block_size, len - static_cast<std::int64_t>(i) * c.block_size);
      std::int64_t& v = valid[s.table[i]];
      v = std::max(v, n);
    }
  }
  std::int64_t cached_in_use = 0;
  for (const auto& [b, n] : valid) {
    st.slots_used += n;
    if (c.alloc.refcount(b) > 1) ++st.shared_blocks;
    if (c.is_cached(b)) ++cached_in_use;
  }
  st.cached_blocks = c.n_cached - cached_in_use;
  st.slots_allocated = st.used_blocks * c.block_size;
  st.bytes_per_block = 2 * static_cast<std::size_t>(c.n_layers * c.block_floats) * sizeof(float);
  st.bytes_pool = static_cast<std::size_t>(c.n_blocks) * st.bytes_per_block;
  st.bytes_used = static_cast<std::size_t>(st.used_blocks) * st.bytes_per_block;
  st.cow_copies = c.cow_copies;
  st.prefix_hit_tokens = c.prefix_hit_tokens;
  return st;
}

const BlockAllocator& PagedKVCache::allocator() const { return impl_->alloc; }

}  // namespace minillm
