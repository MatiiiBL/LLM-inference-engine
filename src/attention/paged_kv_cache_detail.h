// PagedKVCache internals that tests reach into. Private to src/attention/
// and tests/paged_kv/.
//
// Prefix caching indexes each full block under a hash of its parent block's
// key and its own tokens (paged_kv_cache.cpp). A lookup never trusts the
// hash: it compares the block's tokens and checks that the block was cached
// as the child of exactly the block matched before it. So the hash decides
// only how fast a lookup is, never what it finds, and the tests check that
// by swapping in a hash under which every block collides.

#ifndef MINILLM_SRC_ATTENTION_PAGED_KV_CACHE_DETAIL_H
#define MINILLM_SRC_ATTENTION_PAGED_KV_CACHE_DETAIL_H

#include <cstdint>
#include <span>

namespace minillm::paged_detail {

/// A block's prefix-cache key from its parent's key (kRootKey for the first
/// block of a sequence) and the block_size tokens it holds.
using BlockHashFn = std::uint64_t (*)(std::uint64_t parent_key,
                                      std::span<const std::int32_t> tokens);

/// The parent key of a sequence's first block.
inline constexpr std::uint64_t kRootKey = 0;

/// The hash every PagedKVCache uses unless a test replaced it: splitmix64's
/// finalizer folded over the parent key and each token.
std::uint64_t block_hash(std::uint64_t parent_key, std::span<const std::int32_t> tokens);

/// Makes PagedKVCaches constructed from now on hash with `fn` (nullptr:
/// block_hash again) and returns the previous setting. A cache keeps the
/// hash it was constructed with. Tests only; not thread-safe.
BlockHashFn set_block_hash_for_testing(BlockHashFn fn);

}  // namespace minillm::paged_detail

#endif  // MINILLM_SRC_ATTENTION_PAGED_KV_CACHE_DETAIL_H
