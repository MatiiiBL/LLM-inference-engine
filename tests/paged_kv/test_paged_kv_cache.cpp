// The paged KV cache — the allocator, block tables, sharing, prefix caching,
// paged attention, and the model's passes through it.
//
// Owned by the paged-KV workflow. What this suite has to prove
// (design/spec-decoding-and-paged-kv.md §4.2):
//
//   * BlockAllocator: FIFO order, refcounts, acquire() from the middle of
//     the free list, and every misuse rejected.
//   * PagedKVCache: the five invariants of paged_kv_cache.h after every
//     operation of a fixed-seed random sequence of create / fork / append /
//     truncate / commit / erase / create_with_prefix calls, checked against
//     a naive model that copies every sequence's K/V in full.
//   * Copy-on-write: a write after fork() never changes the other sequence;
//     only the shared last block is copied, and only once.
//   * Prefix caching: a hit reuses blocks matched token for token, a hash
//     collision or an evicted parent never matches, at least one token is
//     always left to compute.
//   * paged_attention: within tol::kAttention of ref::attention on gather()'s
//     copy, for block sizes that do and do not divide the length.
//   * Model::forward(PagedKVCache&, ...): the logits and hidden states of the
//     model's own cache, tiny model and SmolLM2 (the oracle's 64 greedy ids),
//     including forked sequences that diverge after a shared prompt.
//   * The stats: fragmentation and sharing figures for hand-computed cases.
//
// Until then, the cases below hold the header commit's contract.

#include <doctest/doctest.h>

#include <stdexcept>

#include "minillm/paged_kv_cache.h"

using namespace minillm;

TEST_CASE("PagedKVCacheStats: fragmentation and sharing, and 0 when empty") {
  PagedKVCacheStats s;
  CHECK(s.internal_fragmentation() == 0.0);
  CHECK(s.sharing_factor() == 0.0);
  // Two sequences of 20 positions sharing their first 16: blocks of 16, one
  // shared full block and one tail block each, 4 of 16 slots used in each.
  s.block_size = 16;
  s.used_blocks = 3;
  s.slots_allocated = 48;
  s.slots_used = 16 + 4 + 4;
  s.logical_tokens = 40;
  CHECK(s.internal_fragmentation() == doctest::Approx(0.5));
  CHECK(s.sharing_factor() == doctest::Approx(40.0 / 24.0));
}

TEST_CASE("header commit: the paged KV stubs say they are not implemented") {
  CHECK_THROWS_AS(BlockAllocator(4), std::logic_error);
  CHECK_THROWS_AS(PagedKVCache(2, 2, 4, 16, 8), std::logic_error);
}
